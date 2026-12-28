//! Device batch lifecycle runner: single command/data/state upload, unified
//! launch submission, grind/op/fused/tail helpers, and one batch-boundary receipt readback.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ops::{Range, RangeInclusive};
use std::ptr;

use binary_jolt_transcript::schedule::{EndState, Run, Values};
use jolt_field::F128;

use super::decl::{BatchDecl, MAX_MEMBERS};
use super::error::EngineError;
use super::ffi::{
    ops, BatchState, EngineCommand, EqJob, FusedRoundArgs, MemberState, RoundSink, ScheduleOpsArgs,
    TailArgs, TailMember, ABSENT, MAX_POINT_BITS, MAX_TAIL_ROUNDS, SINK_DEG2_CACHED,
};
use super::plan::{suffix_fields, LoweredSchedule, PositiveGrind, RoundOpPlan, MAX_BLOCKS};
use crate::device::telemetry;
use crate::device::{DeviceTable, ProofContext, RegionLease, Shape, TableId};

/// Fields reserved in the shared partials scratch (`9 * MAX_BLOCKS` covers 9-moment scans).
pub const ENGINE_PARTIALS_FIELDS: usize = 9 * MAX_BLOCKS as usize;

/// Arena table IDs shared by every batch execution on the engine.
#[derive(Clone, Copy, Debug)]
pub struct CoreStorage {
    commands: TableId<EngineCommand>,
    data: TableId<F128>,
    state: TableId<BatchState>,
    partials: TableId<F128>,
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

/// Borrows the arena lease of any typed [`DeviceTable`] for [`BatchSession`] submission.
#[derive(Clone, Copy)]
pub struct TableLease<'a>(pub(crate) &'a RegionLease);

impl<'a> TableLease<'a> {
    pub fn of<T>(table: &'a DeviceTable<T>) -> Self {
        Self(&table.lease)
    }
}

/// Source coordinates for [`BatchSession::build_eq`].
#[derive(Clone, Copy)]
pub enum EqSource<'a> {
    /// Contiguous slice `table[offset..offset + bits]`.
    Table {
        table: &'a DeviceTable<F128>,
        offset: usize,
    },
    /// Indirect indices into the session's device `data` buffer.
    Draws(&'a [u32]),
}

/// Output layout produced by [`BatchSession::build_eq`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqMode {
    /// Single split point table (`lo_bits`, `bits - lo_bits`).
    SplitPoint { lo_bits: u32 },
    /// Concatenated split suffix windows for rounds `0..bits`.
    SuffixWindows,
}

/// Optional protected-range weight computation paired with [`EqMode::SplitPoint`].
#[derive(Clone, Copy)]
pub struct EqProtection<'a> {
    pub ranges: &'a DeviceTable<F128>,
    pub gamma: &'a DeviceTable<F128>,
    pub range_count: u32,
    pub pw_out: *mut c_void,
}

/// Active device session for one batch invocation.
pub struct BatchSession<'a> {
    ctx: &'a ProofContext,
    lowered: &'a LoweredSchedule,
    commands: DeviceTable<EngineCommand>,
    data: DeviceTable<F128>,
    state: DeviceTable<BatchState>,
    partials: DeviceTable<F128>,
}

impl<'a> BatchSession<'a> {
    /// Uploads commands, encoded input `data`, and initial [`BatchState`] once for the batch.
    pub fn start(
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
        })
    }

    pub fn lowered(&self) -> &'a LoweredSchedule {
        self.lowered
    }

    pub fn ops_ptr(&self) -> *const c_void {
        self.commands.device()
    }

    pub fn data_ptr(&self) -> *mut c_void {
        self.data.device_mut()
    }

    pub fn state_ptr(&self) -> *mut c_void {
        self.state.device_mut()
    }

    pub fn partials_ptr(&self) -> *mut c_void {
        self.partials.device_mut()
    }

    pub fn member_pw_ptr(&self, member_idx: usize) -> Result<*mut c_void, EngineError> {
        if member_idx >= MAX_MEMBERS {
            return Err(EngineError::Shape("member index out of bounds"));
        }
        let base = offset_of!(BatchState, members)
            + member_idx * size_of::<MemberState>()
            + offset_of!(MemberState, pw);
        Ok(self.state.device_mut().wrapping_byte_add(base))
    }

    pub fn member_base_val_ptr(&self, member_idx: usize) -> Result<*const c_void, EngineError> {
        if member_idx >= MAX_MEMBERS {
            return Err(EngineError::Shape("member index out of bounds"));
        }
        let base = offset_of!(BatchState, members)
            + member_idx * size_of::<MemberState>()
            + offset_of!(MemberState, base_val);
        Ok(self.state.device().wrapping_byte_add(base))
    }

    /// Submits one kernel with core + caller leases and records the launch in telemetry.
    pub fn submit(
        &mut self,
        call: &'static str,
        extra_leases: &[TableLease<'_>],
        kernel: impl FnOnce(*mut c_void) -> i32,
    ) -> Result<(), EngineError> {
        let mut all: Vec<&RegionLease> = Vec::with_capacity(4 + extra_leases.len());
        all.extend_from_slice(&self.core_leases());
        all.extend(extra_leases.iter().map(|lease| lease.0));
        self.ctx.launch_leases(call, all.iter().copied(), kernel)?;
        telemetry::called(call);
        Ok(())
    }

    /// Runs the schedule prefix ops (and any prefix cooperative grinds) before round 0.
    pub fn run_prefix(&mut self) -> Result<(), EngineError> {
        if self.lowered.prefix_end > 0 {
            self.run_ops(0..self.lowered.prefix_end, 0)?;
        }
        let grinds = self.lowered.prefix_grinds.clone();
        self.run_grinds(&grinds, 0)
    }

    /// Runs any cooperative grinds that follow a completed round's `RoundSink` span.
    pub fn run_round_grinds(&mut self, plan: &RoundOpPlan) -> Result<(), EngineError> {
        if plan.grinds.is_empty() {
            return Ok(());
        }
        let grinds = plan.grinds.clone();
        self.run_grinds(&grinds, u32::from(plan.joint_degree))
    }

    /// Runs the schedule postfix ops (`Op::Absorb` of computed outputs through `Finish`).
    pub fn run_post(&mut self) -> Result<(), EngineError> {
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
    pub fn run_ops(&mut self, ops_range: Range<u32>, native_width: u32) -> Result<(), EngineError> {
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
    pub fn run_cached_deg2_round(&mut self, mut sink: RoundSink) -> Result<(), EngineError> {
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

    /// Builds either a split point table or concatenated suffix windows via `bje_eq_build`.
    pub fn build_eq(
        &mut self,
        source: EqSource<'_>,
        out: &DeviceTable<F128>,
        bits: u32,
        mode: EqMode,
        protection: Option<EqProtection<'_>>,
    ) -> Result<(), EngineError> {
        if bits as usize > MAX_POINT_BITS {
            return Err(EngineError::Shape("eq bit count exceeds MAX_POINT_BITS"));
        }
        let (mode_code, lo_bits) = match mode {
            EqMode::SplitPoint { lo_bits } => {
                if lo_bits > bits {
                    return Err(EngineError::Shape("eq lo_bits exceeds bits"));
                }
                let needed = (1usize << lo_bits) + (1usize << (bits - lo_bits));
                if out.len() < needed {
                    return Err(EngineError::Shape(
                        "eq output table shorter than split layout",
                    ));
                }
                (0u32, lo_bits)
            }
            EqMode::SuffixWindows => {
                if protection.is_some() {
                    return Err(EngineError::Shape(
                        "eq protection is only supported for SplitPoint mode",
                    ));
                }
                if out.len() < suffix_fields(bits as usize) {
                    return Err(EngineError::Shape(
                        "eq output table shorter than suffix windows",
                    ));
                }
                (1u32, 0u32)
            }
        };

        let mut slots = [0u32; MAX_POINT_BITS];
        let mut extra = vec![TableLease::of(out)];
        let (coords_ptr, indirect) = match source {
            EqSource::Draws(ds) => {
                if ds.len() < bits as usize || ds.len() > MAX_POINT_BITS {
                    return Err(EngineError::Shape("invalid draw slot count for eq build"));
                }
                for (dst, &src) in slots.iter_mut().zip(ds) {
                    *dst = src;
                }
                (self.data.device(), 1u32)
            }
            EqSource::Table { table, offset } => {
                if offset
                    .checked_add(bits as usize)
                    .is_none_or(|end| end > table.len())
                {
                    return Err(EngineError::Shape("eq coordinate slice out of bounds"));
                }
                extra.push(TableLease::of(table));
                (
                    table.device().wrapping_byte_add(offset * size_of::<F128>()),
                    0u32,
                )
            }
        };
        let (ranges_ptr, gamma_ptr, range_count, pw_out) = match protection {
            Some(prot) => {
                extra.push(TableLease::of(prot.ranges));
                extra.push(TableLease::of(prot.gamma));
                (
                    prot.ranges.device(),
                    prot.gamma.device(),
                    prot.range_count,
                    prot.pw_out,
                )
            }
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
            mode: mode_code,
            indirect,
            range_count,
            reserved: 0,
            draw_slots: slots,
        };
        self.submit("bje_eq_build", &extra, |stream| {
            // SAFETY: all referenced device pointers are covered by the submitted leases.
            unsafe { ops::bje_eq_build(&raw const job, stream) }
        })
    }

    /// Launches one generic fused bind-and-evaluate round (`bje_round_fused`).
    pub fn run_fused_round(
        &mut self,
        args: &FusedRoundArgs,
        extra_leases: &[TableLease<'_>],
    ) -> Result<(), EngineError> {
        self.submit("bje_round_fused", extra_leases, |stream| {
            // SAFETY: caller leases cover banks, eq, tau, and core engine tables.
            unsafe { ops::bje_round_fused(ptr::from_ref(args), stream) }
        })
    }

    /// Launches the universal single-CTA tail kernel (`bje_tail_run`).
    pub fn run_tail(
        &mut self,
        args: &TailArgs,
        extra_leases: &[TableLease<'_>],
    ) -> Result<(), EngineError> {
        self.submit("bje_tail_run", extra_leases, |stream| {
            // SAFETY: caller leases cover member banks, eq, tau, and core engine tables.
            unsafe { ops::bje_tail_run(ptr::from_ref(args), stream) }
        })
    }

    /// Builds a [`RoundSink`] populated with core pointers and schedule op bounds.
    #[expect(clippy::too_many_arguments, reason = "explicit RoundSink fields")]
    pub fn make_sink(
        &self,
        tau: *const c_void,
        member_idx: usize,
        local_round: usize,
        batch_round: usize,
        member_degree: u8,
        mode: u32,
        flags: u32,
        blocks: u32,
    ) -> Result<RoundSink, EngineError> {
        if member_idx >= MAX_MEMBERS {
            return Err(EngineError::Shape("member index out of bounds"));
        }
        let plan = self
            .lowered
            .rounds
            .get(batch_round)
            .ok_or(EngineError::Shape("batch round out of bounds"))?;
        let prev_challenge_slot = batch_round
            .checked_sub(1)
            .and_then(|prev| self.lowered.rounds[prev].challenge_slot)
            .unwrap_or(ABSENT);
        Ok(RoundSink {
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
        })
    }

    /// Populates [`TailArgs`] for rounds `start_batch_round..total_rounds`, optionally
    /// appending post-round ops and `Finish` inline.
    pub fn make_tail_args(
        &self,
        start_batch_round: usize,
        members: [TailMember; MAX_MEMBERS],
        inline_post: bool,
    ) -> Result<TailArgs, EngineError> {
        let total_rounds = self.lowered.rounds.len();
        if start_batch_round > total_rounds {
            return Err(EngineError::Shape("tail start exceeds total rounds"));
        }
        let num_tail_rounds = total_rounds - start_batch_round;
        if num_tail_rounds > MAX_TAIL_ROUNDS {
            return Err(EngineError::Shape(
                "tail round count exceeds MAX_TAIL_ROUNDS",
            ));
        }
        if inline_post && !self.lowered.can_inline_post() {
            return Err(EngineError::Shape(
                "cannot inline post-round ops that include cooperative grinds",
            ));
        }

        let mut round_op_begin = [0u32; MAX_TAIL_ROUNDS];
        let mut round_op_end = [0u32; MAX_TAIL_ROUNDS];
        let mut round_joint_degree = [0u32; MAX_TAIL_ROUNDS];
        let mut round_prev_challenge = [ABSENT; MAX_TAIL_ROUNDS];
        for step in 0..num_tail_rounds {
            let br = start_batch_round + step;
            let plan = &self.lowered.rounds[br];
            if !plan.grinds.is_empty() {
                return Err(EngineError::Shape(
                    "tail rounds cannot include cooperative grinds",
                ));
            }
            round_op_begin[step] = plan.op_begin;
            round_op_end[step] = plan.op_end;
            round_joint_degree[step] = u32::from(plan.joint_degree);
            round_prev_challenge[step] = br
                .checked_sub(1)
                .and_then(|prev| self.lowered.rounds[prev].challenge_slot)
                .unwrap_or(ABSENT);
        }
        let final_challenge_slot = self
            .lowered
            .rounds
            .last()
            .and_then(|plan| plan.challenge_slot)
            .unwrap_or(ABSENT);
        let (post_op_begin, post_op_end) = if inline_post {
            (self.lowered.post_begin(), self.lowered.command_count())
        } else {
            (0, 0)
        };
        Ok(TailArgs {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            members,
            round_op_begin,
            round_op_end,
            round_joint_degree,
            round_prev_challenge,
            start_batch_round: start_batch_round as u32,
            num_tail_rounds: num_tail_rounds as u32,
            final_challenge_slot,
            post_op_begin,
            post_op_end,
            reserved: 0,
        })
    }

    /// Performs the single batch-boundary receipt readback and decodes the [`Run`].
    pub fn finish(self) -> Result<Run, EngineError> {
        let receipt = self.data.to_host_prefix(self.data.len())?;
        self.lowered.decode_receipt(&receipt)
    }

    fn core_leases(&self) -> [&RegionLease; 4] {
        [
            &self.commands.lease,
            &self.data.lease,
            &self.state.lease,
            &self.partials.lease,
        ]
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
                // SAFETY: core leases cover ops/data/state and partials holds the grind scratch.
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
