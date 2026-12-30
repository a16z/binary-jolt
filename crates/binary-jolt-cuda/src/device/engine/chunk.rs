//! Device-resident chunk transcript, sticky fault latch, and single-readback receipt queue.
//!
//! Consecutive [`BatchSession`](super::BatchSession) executions and device-side bound checks
//! chain their Keccak sponge and append receipts into one contiguous arena buffer on the
//! compute stream, reading back all batch receipts, auxiliary outputs, and the sticky fault
//! word in one blocking transfer at chunk flush.

use jolt_field::F128;

use super::ffi::ChunkState;
use crate::device::{PlanError, Shape, TableId};

/// Arena table handles for one device-resident chunk transcript (`ChunkState` + receipt buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkStorage {
    pub(crate) state: TableId<ChunkState>,
    pub(crate) receipt: TableId<F128>,
}

impl ChunkStorage {
    /// Ensures `shape` declares the shared `0..=u32::MAX` chunk transcript tables with room for
    /// at least `min_receipt_fields` fields (inclusive of the trailing 1-field fault word).
    pub fn declare(shape: &mut Shape, min_receipt_fields: usize) -> Result<Self, PlanError> {
        shape.ensure_chunk_storage(min_receipt_fields)
    }
}

#[cfg(feature = "cuda")]
mod runtime {
    use std::mem::size_of;
    use std::ops::Range;
    use std::ptr;

    use binary_jolt_transcript::schedule::Run;
    use jolt_field::F128;

    use super::ChunkStorage;
    use crate::device::engine::decl::shape_error;
    use crate::device::engine::ffi::{
        ops, ChunkState, RoundSink, ScheduleOpsArgs, ABSENT, ACTION_CHECK_U128_BOUND,
        ACTION_CHUNK_FINALIZE, ACTION_CHUNK_LOAD, ACTION_CHUNK_STORE, CHUNK_FAULT_SCHEDULE,
        CHUNK_STORE_WRITE_TRAILER,
    };
    use crate::device::engine::plan::LoweredSchedule;
    use crate::device::engine::runner::{BatchSession, MemberHooks};
    use crate::device::schedule::ScheduleError;
    use crate::device::{telemetry, DeviceTable, ProofContext};

    /// Decoded batch runs and optional per-batch auxiliary slices returned by [`ChunkTranscript::flush`].
    #[derive(Debug)]
    pub struct ChunkReceipt {
        pub runs: Vec<Run>,
        pub extras: Vec<Vec<F128>>,
    }

    struct PendingBatch<'a> {
        lowered: &'a LoweredSchedule,
        data_range: Range<usize>,
        extra_range: Option<Range<usize>>,
    }

    fn zero_sink() -> RoundSink {
        RoundSink {
            ops: ptr::null(),
            data: ptr::null_mut(),
            state: ptr::null_mut(),
            partials: ptr::null_mut(),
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

    fn empty_args(action: u32, chunk: *mut ChunkState) -> ScheduleOpsArgs {
        ScheduleOpsArgs {
            ops: ptr::null(),
            data: ptr::null_mut(),
            state: ptr::null_mut(),
            src: ptr::null(),
            dst: ptr::null_mut(),
            chunk,
            direct_sink: zero_sink(),
            limit: 0,
            op_begin: 0,
            op_end: 0,
            native_width: 0,
            action,
            aux: 0,
            reserved: 0,
        }
    }

    /// Live device-resident transcript and receipt accumulator for a sequence of batches.
    pub struct ChunkTranscript<'a> {
        ctx: &'a ProofContext,
        state: DeviceTable<ChunkState>,
        receipt: DeviceTable<F128>,
        cursor: usize,
        active_sponge: bool,
        has_fault_check: bool,
        trailer_written_at: Option<usize>,
        pending: Vec<PendingBatch<'a>>,
    }

    impl<'a> ChunkTranscript<'a> {
        /// Reserves the chunk transcript tables and zeroes `ChunkState` asynchronously on device.
        pub fn begin(ctx: &'a ProofContext, storage: ChunkStorage) -> Result<Self, ScheduleError> {
            let receipt_cap = ctx.table_capacity(storage.receipt)?;
            if receipt_cap == 0 {
                return Err(shape_error(
                    "chunk receipt buffer capacity must be non-zero",
                ));
            }
            let state = ctx.reserve(storage.state, 1)?;
            let receipt = ctx.reserve(storage.receipt, receipt_cap)?;
            ctx.zero_table(&state)?;
            Ok(Self {
                ctx,
                state,
                receipt,
                cursor: 0,
                active_sponge: false,
                has_fault_check: false,
                trailer_written_at: None,
                pending: Vec::new(),
            })
        }

        fn state_ptr(&self) -> *mut ChunkState {
            self.state.device_mut().cast::<ChunkState>()
        }

        /// Checks on device that `value[offset]` satisfies `hi == 0 && lo <= limit`, latching
        /// `fault_bit` into `ChunkState::fault` without blocking the host stream.
        pub fn check_u128_bound(
            &mut self,
            value: &DeviceTable<F128>,
            offset: usize,
            limit: u64,
            fault_bit: u32,
        ) -> Result<(), ScheduleError> {
            if !self.ctx.same_context(&value.ctx) {
                return Err(shape_error("foreign device table in chunk bound check"));
            }
            if offset >= value.len() {
                return Err(shape_error("chunk bound check offset out of bounds"));
            }
            if fault_bit == 0 || (fault_bit & CHUNK_FAULT_SCHEDULE) != 0 {
                return Err(shape_error("invalid non-schedule chunk fault bit"));
            }
            let src = value.device().wrapping_byte_add(offset * size_of::<F128>());
            let args = ScheduleOpsArgs {
                src,
                limit,
                aux: fault_bit,
                ..empty_args(ACTION_CHECK_U128_BOUND, self.state_ptr())
            };
            let leases = [&self.state.lease, &value.lease];
            self.ctx
                .launch_leases("bje_chunk_check_u128_bound", leases.into_iter(), |s| {
                    // SAFETY: `self.state` and `value` are leased and disjoint (`ChunkState` vs caller table).
                    unsafe { ops::bje_schedule_ops(&raw const args, s) }
                })?;
            telemetry::called("bje_chunk_check_u128_bound");
            self.has_fault_check = true;
            self.trailer_written_at = None;
            Ok(())
        }

        /// Executes `session` over `hooks` on this chunk transcript without reading back to host,
        /// saving the resulting sponge, receipt data, and optional `extra` fields on device.
        ///
        /// Set `write_trailer = true` on the final batch before [`Self::flush`] to pack the fault
        /// trailer inside the same kernel launch and save a separate finalize launch.
        pub fn execute_batch<H: MemberHooks>(
            &mut self,
            mut session: BatchSession<'a>,
            hooks: &mut H,
            extra: Option<(&DeviceTable<F128>, usize)>,
            write_trailer: bool,
        ) -> Result<(), H::Error> {
            if !self.ctx.same_context(session.ctx()) {
                return Err(shape_error("batch session belongs to another proof context").into());
            }
            if !session.has_host_seed() && !self.active_sponge {
                return Err(shape_error("chained batch requires an active chunk sponge").into());
            }
            let data_len = session.lowered().data_len();
            let extra_len = match extra {
                Some((tbl, len)) => {
                    if !self.ctx.same_context(&tbl.ctx) || len > tbl.len() {
                        return Err(shape_error("invalid extra receipt table slice").into());
                    }
                    len
                }
                None => 0,
            };
            let next_cursor = self
                .cursor
                .checked_add(data_len)
                .and_then(|n| n.checked_add(extra_len))
                .ok_or_else(|| shape_error("chunk receipt cursor overflow"))?;
            if next_cursor
                .checked_add(1)
                .is_none_or(|need| need > self.receipt.len())
            {
                return Err(shape_error("chunk receipt buffer capacity exceeded").into());
            }
            let (cursor_u32, data_u32, extra_u32) = (
                u32::try_from(self.cursor),
                u32::try_from(data_len),
                u32::try_from(extra_len),
            );
            let (Ok(cursor_u32), Ok(data_u32), Ok(extra_u32)) = (cursor_u32, data_u32, extra_u32)
            else {
                return Err(shape_error("chunk receipt slice exceeds u32").into());
            };

            if !session.has_host_seed() || self.has_fault_check {
                let args = ScheduleOpsArgs {
                    chunk: self.state_ptr(),
                    aux: u32::from(!session.has_host_seed()),
                    ..session.ops_args(ACTION_CHUNK_LOAD)
                };
                // SAFETY: `self.state` is live for `0..=u32::MAX` (disjoint from `session` core tables).
                unsafe {
                    session.submit_raw("bje_chunk_load", &[&self.state.lease], |s| {
                        ops::bje_schedule_ops(&raw const args, s)
                    })?;
                }
            }

            if let Err(err) = session.execute_body(hooks) {
                let _ = self.ctx.sync();
                return Err(err);
            }

            let src = match extra {
                Some((tbl, len)) if len > 0 => tbl.device(),
                _ => ptr::null(),
            };
            let args = ScheduleOpsArgs {
                src,
                dst: self.receipt.device_mut(),
                chunk: self.state_ptr(),
                op_begin: data_u32,
                op_end: extra_u32,
                native_width: cursor_u32,
                aux: if write_trailer {
                    CHUNK_STORE_WRITE_TRAILER
                } else {
                    0
                },
                ..session.ops_args(ACTION_CHUNK_STORE)
            };
            let mut leases = Vec::with_capacity(3);
            leases.push(&self.state.lease);
            leases.push(&self.receipt.lease);
            if let Some((tbl, len)) = extra {
                if len > 0 {
                    leases.push(&tbl.lease);
                }
            }
            // SAFETY: `self.state` and `self.receipt` (`0..=u32::MAX`) are disjoint from `session`
            // core tables and `extra`; lengths are verified against `self.receipt.len()`.
            unsafe {
                session.submit_raw("bje_chunk_store", &leases, |s| {
                    ops::bje_schedule_ops(&raw const args, s)
                })?;
            }

            let lowered = session.lowered();
            let data_range = self.cursor..self.cursor + data_len;
            let extra_range =
                extra.map(|_| self.cursor + data_len..self.cursor + data_len + extra_len);
            self.pending.push(PendingBatch {
                lowered,
                data_range,
                extra_range,
            });
            self.cursor = next_cursor;
            self.active_sponge = true;
            self.trailer_written_at = write_trailer.then_some(self.cursor);
            Ok(())
        }

        /// Performs the single host readback for all queued batches and checks.
        ///
        /// Returns `Ok(Err(fault_mask))` when any non-schedule device fault bit was latched,
        /// preserving exact schedule errors for schedule-only faults.
        pub fn flush_with_faults(self) -> Result<Result<ChunkReceipt, u32>, ScheduleError> {
            if self.trailer_written_at != Some(self.cursor) {
                let Ok(cursor_u32) = u32::try_from(self.cursor) else {
                    return Err(shape_error("chunk receipt cursor exceeds u32"));
                };
                let args = ScheduleOpsArgs {
                    dst: self.receipt.device_mut(),
                    op_begin: cursor_u32,
                    ..empty_args(ACTION_CHUNK_FINALIZE, self.state_ptr())
                };
                let leases = [&self.state.lease, &self.receipt.lease];
                self.ctx
                    .launch_leases("bje_chunk_finalize", leases.into_iter(), |s| {
                        // SAFETY: `self.cursor < self.receipt.len()` was enforced before queuing.
                        unsafe { ops::bje_schedule_ops(&raw const args, s) }
                    })?;
                telemetry::called("bje_chunk_finalize");
            }
            let raw = self.receipt.to_host_prefix(self.cursor + 1)?;
            let trailer = raw
                .get(self.cursor)
                .ok_or_else(|| shape_error("missing chunk fault trailer"))?
                .to_raw();
            let fault_mask =
                u32::try_from(trailer).map_err(|_| shape_error("corrupt chunk fault trailer"))?;
            if (fault_mask & !CHUNK_FAULT_SCHEDULE) != 0 {
                return Ok(Err(fault_mask));
            }
            let mut runs = Vec::with_capacity(self.pending.len());
            let mut extras = Vec::with_capacity(self.pending.len());
            for item in self.pending {
                let data = raw
                    .get(item.data_range)
                    .ok_or_else(|| shape_error("chunk receipt slice out of bounds"))?;
                runs.push(item.lowered.decode_receipt(data)?);
                let extra = match item.extra_range {
                    Some(range) => raw
                        .get(range)
                        .ok_or_else(|| shape_error("chunk extra slice out of bounds"))?
                        .to_vec(),
                    None => Vec::new(),
                };
                extras.push(extra);
            }
            Ok(Ok(ChunkReceipt { runs, extras }))
        }

        /// Flushes all queued batches and checks, failing closed on any latched device fault.
        pub fn flush(self) -> Result<ChunkReceipt, ScheduleError> {
            self.flush_with_faults()?
                .map_err(|_| shape_error("device chunk fault latched"))
        }
    }
}

#[cfg(feature = "cuda")]
pub use runtime::{ChunkReceipt, ChunkTranscript};
