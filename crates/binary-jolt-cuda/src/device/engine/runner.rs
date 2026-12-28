//! Device batch lifecycle runner: single command/data/state upload, unified
//! launch submission, grind/op/fused/tail helpers, and one batch-boundary receipt readback.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ops::{Range, RangeInclusive};
use std::ptr;

use binary_jolt_transcript::schedule::{EndState, Run, Values};
use jolt_field::F128;

use super::decl::BatchDecl;
use super::error::EngineError;
use super::ffi::{
    ops, BatchState, EngineCommand, EqJob, FusedRoundArgs, MemberState, RoundSink, ScheduleOpsArgs,
    TailArgs, ABSENT, MAX_POINT_BITS, SINK_DEG2_CACHED,
};
use super::plan::{LoweredSchedule, PositiveGrind, RoundOpPlan, MAX_BLOCKS};
use crate::device::{DeviceTable, ProofContext, RegionLease, Shape, TableId};

/// Fields reserved in the shared partials scratch (`9 * MAX_BLOCKS` covers 9-moment scans).
pub const ENGINE_PARTIALS_FIELDS: usize = 9 * MAX_BLOCKS as usize;

/// Execution telemetry returned by one batch run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineMetrics {
    pub launches: usize,
    pub kernels: usize,
    pub readbacks: usize,
    pub tail_rounds: usize,
}

fn kernel_count_for(call: &str) -> usize {
    match call {
        "bje_ram_addr_radix" | "bje_ram_cycle_prepare" => 3,
        "bje_reg_checkpoints" | "bje_ram_addr_checkpoints" => 2,
        _ => 1,
    }
}

/// Arena table IDs shared by every batch execution on the engine.
#[derive(Clone, Copy, Debug)]
pub struct CoreStorage {
    pub(crate) commands: TableId<EngineCommand>,
    pub(crate) data: TableId<F128>,
    pub(crate) state: TableId<BatchState>,
    pub(crate) partials: TableId<F128>,
}

impl CoreStorage {
    /// Declares the four core engine regions in `shape`.
    pub fn declare(
        shape: &mut Shape,
        lowered: &LoweredSchedule,
        live: RangeInclusive<u32>,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            commands: shape.table(lowered.commands.len(), live.clone())?,
            data: shape.table(lowered.data_len, live.clone())?,
            state: shape.table(1, live.clone())?,
            partials: shape.table(ENGINE_PARTIALS_FIELDS, live)?,
        })
    }
}

/// Active device session for one batch invocation.
pub(crate) struct BatchSession<'a> {
    ctx: &'a ProofContext,
    lowered: &'a LoweredSchedule,
    commands: DeviceTable<EngineCommand>,
    data: DeviceTable<F128>,
    state: DeviceTable<BatchState>,
    partials: DeviceTable<F128>,
    launches: usize,
    kernels: usize,
}

impl<'a> BatchSession<'a> {
    /// Uploads commands, encoded input `data`, and initial `BatchState` once for the batch.
    pub(crate) fn start(
        ctx: &'a ProofContext,
        storage: CoreStorage,
        decl: &BatchDecl,
        lowered: &'a LoweredSchedule,
        start: &EndState,
        values: &Values,
    ) -> Result<Self, EngineError> {
        let (host_data, initial_claims) = lowered.encode_input(start, values)?;
        let initial_state = lowered.initial_batch_state(decl, &initial_claims)?;
        let commands = DeviceTable::from_host(ctx, storage.commands, &lowered.commands)?;
        let data = DeviceTable::from_host(ctx, storage.data, &host_data)?;
        let state = DeviceTable::from_host(ctx, storage.state, &[initial_state])?;
        let partials = ctx.reserve(storage.partials, ENGINE_PARTIALS_FIELDS)?;
        Ok(Self {
            ctx,
            lowered,
            commands,
            data,
            state,
            partials,
            launches: 0,
            kernels: 0,
        })
    }

    pub(crate) fn lowered(&self) -> &'a LoweredSchedule {
        self.lowered
    }

    pub(crate) fn ops_ptr(&self) -> *const c_void {
        self.commands.device()
    }

    pub(crate) fn data_ptr(&self) -> *mut c_void {
        self.data.device_mut()
    }

    pub(crate) fn state_ptr(&self) -> *mut c_void {
        self.state.device_mut()
    }

    pub(crate) fn member_pw_ptr(&self, member_idx: usize) -> *mut c_void {
        let base = offset_of!(BatchState, members)
            + member_idx * size_of::<MemberState>()
            + offset_of!(MemberState, pw);
        self.state.device_mut().wrapping_byte_add(base)
    }

    pub(crate) fn member_base_val_ptr(&self, member_idx: usize) -> *const c_void {
        let base = offset_of!(BatchState, members)
            + member_idx * size_of::<MemberState>()
            + offset_of!(MemberState, base_val);
        self.state.device().wrapping_byte_add(base)
    }

    pub(crate) fn partials_ptr(&self) -> *mut c_void {
        self.partials.device_mut()
    }

    pub(crate) fn core_leases(&self) -> [&RegionLease; 4] {
        [
            &self.commands.lease,
            &self.data.lease,
            &self.state.lease,
            &self.partials.lease,
        ]
    }

    /// Submits one kernel with core + caller leases and increments the launch counter.
    pub(crate) fn submit(
        &mut self,
        call: &'static str,
        extra_leases: &[&RegionLease],
        kernel: impl FnOnce(*mut c_void) -> i32,
    ) -> Result<(), EngineError> {
        let mut all: Vec<&RegionLease> = Vec::with_capacity(4 + extra_leases.len());
        all.extend_from_slice(&self.core_leases());
        all.extend_from_slice(extra_leases);
        self.ctx.launch_leases(call, all.iter().copied(), kernel)?;
        self.launches += 1;
        self.kernels += kernel_count_for(call);
        Ok(())
    }

    /// Runs the schedule prefix ops (and any prefix grinds) before round 0.
    pub(crate) fn run_prefix(&mut self) -> Result<(), EngineError> {
        if self.lowered.prefix_end > 0 {
            self.run_ops(0..self.lowered.prefix_end, 0)?;
        }
        let grinds = self.lowered.prefix_grinds.clone();
        self.run_grinds(&grinds, 0)
    }

    /// Runs any positive grinds that follow a completed round's `RoundSink` span.
    pub(crate) fn run_round_grinds(&mut self, plan: &RoundOpPlan) -> Result<(), EngineError> {
        if plan.grinds.is_empty() {
            return Ok(());
        }
        let grinds = plan.grinds.clone();
        self.run_grinds(&grinds, u32::from(plan.joint_degree))
    }

    /// Runs the schedule postfix ops (`Op::Absorb` of computed outputs through `Finish`).
    pub(crate) fn run_post(&mut self) -> Result<(), EngineError> {
        let total = self.lowered.commands.len() as u32;
        let first_stop = self
            .lowered
            .post_grinds
            .first()
            .map_or(total, |(g, _)| g.op_index);
        if self.lowered.post_begin < first_stop {
            self.run_ops(self.lowered.post_begin..first_stop, 0)?;
        }
        let grinds = self.lowered.post_grinds.clone();
        self.run_grinds(&grinds, 0)
    }

    /// Runs plain schedule ops `[ops_range.start, ops_range.end)`.
    pub(crate) fn run_ops(
        &mut self,
        ops_range: Range<u32>,
        native_width: u32,
    ) -> Result<(), EngineError> {
        if ops_range.is_empty() {
            return Ok(());
        }
        let args = ScheduleOpsArgs {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            cached_sink: self.empty_sink(),
            op_begin: ops_range.start,
            op_end: ops_range.end,
            native_width,
            has_cached_sink: 0,
        };
        self.submit("bje_schedule_ops", &[], |stream| {
            // SAFETY: core leases cover ops, data, and state for this stream submission.
            unsafe { ops::bje_schedule_ops(&raw const args, stream) }
        })
    }

    /// Runs a cached 2-bit odd address round through `bje_schedule_ops` (zero scan).
    pub(crate) fn run_cached_deg2_round(&mut self, mut sink: RoundSink) -> Result<(), EngineError> {
        sink.mode = SINK_DEG2_CACHED;
        let args = ScheduleOpsArgs {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            cached_sink: sink,
            op_begin: 0,
            op_end: 0,
            native_width: sink.joint_degree,
            has_cached_sink: 1,
        };
        self.submit("bje_schedule_ops_cached", &[], |stream| {
            // SAFETY: core leases cover ops, data, state, and cached_sink pointers.
            unsafe { ops::bje_schedule_ops(&raw const args, stream) }
        })
    }

    /// Builds either a split point table (`mode == 0`) or concatenated suffix windows (`mode == 1`).
    #[expect(clippy::too_many_arguments, reason = "unified eq builder parameters")]
    pub(crate) fn build_eq(
        &mut self,
        coords_table: Option<(&DeviceTable<F128>, usize)>,
        draw_slots: Option<&[u32]>,
        out: &DeviceTable<F128>,
        bits: u32,
        lo_bits: u32,
        mode: u32,
        protection: Option<(&DeviceTable<F128>, &DeviceTable<F128>, u32, *mut c_void)>,
    ) -> Result<(), EngineError> {
        let mut slots = [0u32; MAX_POINT_BITS];
        let (coords_ptr, indirect) = if let Some(ds) = draw_slots {
            if ds.len() > MAX_POINT_BITS {
                return Err(EngineError::Shape("draw slot count exceeds MAX_POINT_BITS"));
            }
            for (dst, &src) in slots.iter_mut().zip(ds) {
                *dst = src;
            }
            (self.data.device(), 1u32)
        } else {
            let (tbl, offset) =
                coords_table.ok_or(EngineError::Shape("missing eq coordinate table"))?;
            if offset + bits as usize > tbl.len() {
                return Err(EngineError::Shape("eq coordinate slice out of bounds"));
            }
            (
                tbl.device().wrapping_byte_add(offset * size_of::<F128>()),
                0u32,
            )
        };
        let (ranges_ptr, gamma_ptr, range_count, pw_out) = match protection {
            Some((r, g, cnt, pw)) => (r.device(), g.device(), cnt, pw),
            None => (ptr::null(), ptr::null(), 0u32, ptr::null_mut()),
        };
        let job = EqJob {
            coords: coords_ptr,
            out: out.device_mut(),
            ranges: ranges_ptr,
            gamma: gamma_ptr,
            pw_out,
            bits,
            lo_bits,
            mode,
            indirect,
            range_count,
            reserved: 0,
            draw_slots: slots,
        };
        let mut extra: Vec<&RegionLease> = vec![&out.lease];
        if let Some((c, _)) = coords_table {
            extra.push(&c.lease);
        }
        if let Some((r, g, _, _)) = protection {
            extra.push(&r.lease);
            extra.push(&g.lease);
        }
        self.submit("bje_eq_build", &extra, |stream| {
            // SAFETY: all referenced device pointers are covered by the submitted leases.
            unsafe { ops::bje_eq_build(&raw const job, stream) }
        })
    }

    /// Launches one generic fused bind-and-evaluate round (`bje_round_fused`).
    pub(crate) fn run_fused_round(
        &mut self,
        args: &FusedRoundArgs,
        extra_leases: &[&RegionLease],
    ) -> Result<(), EngineError> {
        self.submit("bje_round_fused", extra_leases, |stream| {
            // SAFETY: caller leases cover banks, eq, tau, and core engine tables.
            unsafe { ops::bje_round_fused(ptr::from_ref(args), stream) }
        })
    }

    /// Launches the universal single-CTA tail kernel (`bje_tail_run`).
    pub(crate) fn run_tail(
        &mut self,
        args: &TailArgs,
        extra_leases: &[&RegionLease],
    ) -> Result<(), EngineError> {
        self.submit("bje_tail_run", extra_leases, |stream| {
            // SAFETY: caller leases cover member banks, eq, tau, and core engine tables.
            unsafe { ops::bje_tail_run(ptr::from_ref(args), stream) }
        })
    }

    /// Builds a `RoundSink` populated with core pointers and schedule op bounds.
    #[expect(clippy::too_many_arguments, reason = "explicit RoundSink fields")]
    pub(crate) fn make_sink(
        &self,
        tau: *const c_void,
        member_idx: usize,
        local_round: usize,
        batch_round: usize,
        member_degree: u8,
        mode: u32,
        flags: u32,
        blocks: u32,
    ) -> RoundSink {
        let plan = &self.lowered.rounds[batch_round];
        let prev_challenge_slot = batch_round
            .checked_sub(1)
            .and_then(|prev| self.lowered.rounds[prev].challenge_slot)
            .unwrap_or(ABSENT);
        RoundSink {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            partials: self.partials_ptr(),
            tau,
            member_idx: member_idx as u32,
            local_round: local_round as u32,
            batch_round: batch_round as u32,
            joint_degree: u32::from(plan.joint_degree),
            member_degree: u32::from(member_degree),
            prev_challenge_slot,
            op_begin: plan.op_begin,
            op_end: plan.op_end,
            mode,
            flags,
            blocks,
            reserved: 0,
        }
    }

    /// Performs the single batch-boundary receipt readback (no per-round host readbacks)
    /// and decodes the [`Run`] + [`EngineMetrics`].
    pub(crate) fn finish(self, tail_rounds: usize) -> Result<(Run, EngineMetrics), EngineError> {
        let receipt = self.data.to_host_prefix(self.data.len())?;
        let run = self.lowered.decode_receipt(&receipt)?;
        Ok((
            run,
            EngineMetrics {
                launches: self.launches,
                kernels: self.kernels,
                readbacks: 1,
                tail_rounds,
            },
        ))
    }

    fn run_grinds(
        &mut self,
        grinds: &[(PositiveGrind, Range<u32>)],
        native_width: u32,
    ) -> Result<(), EngineError> {
        for &(grind, ref after) in grinds {
            let ops_ptr = self.commands.device().cast::<EngineCommand>();
            let data_ptr = self.data_ptr();
            let state_ptr = self.state_ptr();
            let scratch_ptr = self.partials_ptr();
            let sms = self.ctx.device().multiprocessors;
            self.submit("bje_schedule_grind", &[], |stream| {
                // SAFETY: core leases cover ops/data/state and ctx owns the grind scratch.
                unsafe {
                    ops::bje_schedule_grind(
                        ops_ptr,
                        grind.op_index,
                        grind.op_index,
                        data_ptr,
                        state_ptr,
                        native_width,
                        scratch_ptr,
                        sms,
                        grind.bits,
                        stream,
                    )
                }
            })?;
            if !after.is_empty() {
                self.run_ops(after.clone(), native_width)?;
            }
        }
        Ok(())
    }

    fn empty_sink(&self) -> RoundSink {
        RoundSink {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            partials: self.partials_ptr(),
            tau: ptr::null(),
            member_idx: 0,
            local_round: 0,
            batch_round: 0,
            joint_degree: 0,
            member_degree: 0,
            prev_challenge_slot: ABSENT,
            op_begin: 0,
            op_end: 0,
            mode: 0,
            flags: 0,
            blocks: 1,
            reserved: 0,
        }
    }
}
