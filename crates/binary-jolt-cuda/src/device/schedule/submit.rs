use std::ffi::c_void;
use std::mem::size_of;
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use binary_jolt_transcript::schedule::{EndState, Failure, Op, Run, Schedule, ValueRange, Values};
use jolt_field::F128;

use super::compile::{Step, FIELDS};
use super::{PreparedSchedule, ScheduleError, SchedulePlan, TailMode};
use crate::device::context::{CachedStep, GraphCacheKey};
#[cfg(feature = "test-utils")]
use crate::device::ffi::vram;
use crate::device::ffi::{
    bjg_schedule, bjg_schedule_grind, cuda_graph_destroy, cuda_graph_exec_destroy,
    cuda_graph_instantiate, cuda_graph_launch, cuda_stream_begin_capture, cuda_stream_end_capture,
    Handle, Status, SUCCESS,
};
use crate::device::plan::{SCRATCH_PARTIALS, SPONGE_OFFSET};
use crate::device::{telemetry, DeviceTable, DeviceTelemetry, ProofContext, Scalar};

mod timing;
#[cfg(any(test, feature = "test-utils"))]
pub use self::timing::receipts;

// A certificate worker may grind between the next trace's NTT basis upload
// and its transform. Keep both 16-byte GrindMinimum slots (schedule.cuh) in
// the padding after the reduction counter, outside the entire partials bank.
const MINIMA_BYTES: usize = 2 * size_of::<[u64; 2]>();
const MINIMA_OFFSET: usize = SPONGE_OFFSET as usize - MINIMA_BYTES;
const _: () = assert!(
    MINIMA_OFFSET >= SCRATCH_PARTIALS as usize * size_of::<F128>() + size_of::<u32>()
        && MINIMA_OFFSET.is_multiple_of(16)
);

struct ScheduleScratch {
    sponge: Handle,
    minima: Handle,
}

impl ScheduleScratch {
    fn new(base: Handle) -> Self {
        Self {
            sponge: base.wrapping_byte_add(SPONGE_OFFSET as usize),
            minima: base.wrapping_byte_add(MINIMA_OFFSET),
        }
    }
}

/// Enqueues work for the scheduled round and computed field producers.
pub trait Producer {
    /// All extra tables used by the enqueued work, including its scratch outputs.
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &[]
    }

    /// Refuses a schedule this producer cannot run. [`PreparedSchedule::run`]
    /// calls it before it enqueues anything.
    fn check_schedule(&self, _: &Schedule) -> Result<(), ScheduleError> {
        Ok(())
    }

    /// Enqueue this step's kernels, in order, on the supplied stream; stream
    /// order makes each launch see its predecessors' writes. Return the first
    /// failing CUDA status, or success, and the unpadded compressed width for a
    /// round (zero for computed fields). A round writes its omitted coefficient
    /// after its compressed coefficients. Use the supplied leases and stream.
    /// Do not submit through the context or synchronize.
    fn enqueue(&self, _: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        Err(Failure::UnsetValue)
    }
}

impl Producer for () {}

/// Leased device arguments for a single producer op. Pointers are valid only
/// for kernels enqueued on this step's stream during the callback.
pub struct ProducerStep<'a> {
    index: usize,
    op: Op,
    stream: Handle,
    out: Handle,
    data: &'a DeviceTable<F128>,
    value_slots: u32,
    challenges: &'a [u32],
    inputs: &'a [&'a DeviceTable<F128>],
}

impl<'a> ProducerStep<'a> {
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn op(&self) -> Op {
        self.op
    }

    /// Returns a prior draw in schedule order.
    pub fn challenge(&self, draw: usize) -> Option<Scalar<'a>> {
        self.challenges
            .get(draw)
            .map(|&slot| Scalar::Device(self.data, slot as usize))
    }

    /// Addresses the live field slots, in schedule order. The producer's
    /// plan must establish that the earlier operations initialized them.
    pub(super) fn value_slots(&self, range: ValueRange) -> Result<*const c_void, Failure> {
        if range.len == 0
            || range
                .start
                .checked_add(range.len)
                .is_none_or(|end| end > self.value_slots)
        {
            return Err(Failure::ValueRange(range));
        }
        let offset = (FIELDS + range.start) as usize * size_of::<F128>();
        Ok(self.data.device().wrapping_byte_add(offset))
    }

    /// The schedule's status field, field 0 of its data table. A kernel that
    /// finds this op's inputs inconsistent writes `(index + 1, kind)` there
    /// while it is still zero. The interpreter then stops before the next op,
    /// and the receipt at the batch boundary reports the failure at this op.
    pub(crate) fn status(&self) -> *mut c_void {
        self.data.device().cast_mut()
    }

    /// Output address and compute stream. A round may write 256 fields including its linear term.
    pub fn destination(&self) -> (*mut c_void, *mut c_void) {
        (self.out, self.stream)
    }

    /// Context reduction scratch (`SCRATCH_PARTIALS` entries followed by its reset counter).
    pub(crate) fn scratch(&self) -> Handle {
        self.data.ctx.scratch()
    }

    pub fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        self.inputs
            .iter()
            .any(|input| ptr::eq(*input, table))
            .then(|| table.device())
            .ok_or(Failure::Sink)
    }

    pub fn scalar(&self, scalar: Scalar<'_>) -> Result<(*const c_void, u64, u64), Failure> {
        if let Scalar::Device(table, index) = scalar {
            if ptr::eq(table, self.data) {
                if !u32::try_from(index)
                    .is_ok_and(|slot| self.challenges.binary_search(&slot).is_ok())
                {
                    return Err(Failure::UnsetValue);
                }
            } else {
                let _ = self.input(table)?;
            }
        }
        scalar.prepare().map_err(|_| Failure::Sink)
    }
}

impl SchedulePlan {
    /// Accounts for one BitZ launcher in the active stream capture or submission.
    pub(crate) fn bitz_launch(symbol: &'static str, submit: impl FnOnce() -> i32) -> i32 {
        telemetry::called(symbol);
        submit()
    }

    fn graph_key(
        &self,
        commands_addr: usize,
        data_addr: usize,
        multiprocessors: u32,
    ) -> Result<GraphCacheKey, ScheduleError> {
        let mut spans = Vec::with_capacity(self.spans.len());
        for span in &self.spans {
            let step = match span.step {
                Step::Interpret => CachedStep::Interpret,
                Step::Grind(bits) => CachedStep::Grind(bits),
                Step::Produce { .. } => {
                    return Err(ScheduleError::at(span.ops.start as usize, Failure::Sink))
                }
            };
            spans.push((span.ops.start, span.ops.end, step));
        }
        Ok(GraphCacheKey {
            commands_addr,
            data_addr,
            round_at: self.round_at,
            multiprocessors,
            spans,
        })
    }

    fn dispatch(&self, mode: TailMode) -> TailMode {
        if self.has_producer || matches!(mode, TailMode::PerRound) {
            TailMode::PerRound
        } else if self.has_grind || matches!(mode, TailMode::Graph) {
            TailMode::Graph
        } else {
            TailMode::Persistent
        }
    }
}

type Initialize<'a> = dyn FnMut(Handle, Handle) -> Status + 'a;
type Finalize<'a> = dyn Fn(&DeviceTable<F128>, &[u32], Handle) -> Status + 'a;

/// An enqueued device schedule whose receipt has not yet been read back.
///
/// Dropping an unfinished handle drains the context so caller-held device
/// tables stay valid until the card finishes reading them.
pub(super) struct PendingSchedule<'a> {
    plan: &'a SchedulePlan,
    data: Option<DeviceTable<F128>>,
    whir: bool,
}

impl Drop for PendingSchedule<'_> {
    fn drop(&mut self) {
        if let Some(data) = self.data.take() {
            let _ = data.ctx.sync();
        }
    }
}

impl PendingSchedule<'_> {
    pub(super) fn finish(self) -> Result<Run, ScheduleError> {
        self.readback(None, None).map(|(run, _)| run)
    }

    pub(super) fn finish_with_inputs(
        self,
        range: ValueRange,
        inputs: &mut [F128],
    ) -> Result<Run, ScheduleError> {
        self.readback(None, Some((range, inputs)))
            .map(|(run, _)| run)
    }

    fn readback(
        mut self,
        overflow: Option<(u64, &mut [F128])>,
        inputs: Option<(ValueRange, &mut [F128])>,
    ) -> Result<(Run, DeviceTable<F128>), ScheduleError> {
        let Some(data) = self.data.as_ref() else {
            return Err(ScheduleError::at(0, Failure::Sink));
        };
        let ctx = &data.ctx;
        let plan = self.plan;
        let decode = |values: &[F128]| {
            let run = plan.receipt(values)?;
            if let Some((range, dest)) = inputs {
                let first = FIELDS as usize + range.start as usize;
                let source = values
                    .get(first..first + range.len as usize)
                    .filter(|fields| fields.len() == dest.len())
                    .ok_or_else(|| ScheduleError::at(0, Failure::ClaimShape))?;
                dest.copy_from_slice(source);
            }
            Ok::<_, ScheduleError>(run)
        };
        let receipt = if self.whir {
            // The leased data table was ordered by ctx.launch. Queue the receipt
            // on that stream before the one compute fence for this window.
            let mut values = vec![F128::default(); data.len()];
            let offset = ctx.device().plan.tables[plan.data_id.index].offset;
            let receipt = (offset, values.as_mut_slice());
            if let Some(overflow) = overflow {
                ctx.whir_download(&mut [receipt, overflow])?;
            } else {
                ctx.whir_download(&mut [receipt])?;
            }
            #[cfg(feature = "test-utils")]
            vram::mark("whir_complete", ctx.device().compute.addr(), 0, 0);
            decode(&values)
        } else {
            decode(&data.to_host()?)
        }?;
        let Some(data) = self.data.take() else {
            return Err(ScheduleError::at(0, Failure::Sink));
        };
        Ok((receipt, data))
    }
}

struct WhirTail<'a> {
    finalize: &'a Finalize<'a>,
    overflow: Option<(u64, &'a mut [F128])>,
}

impl PreparedSchedule<'_> {
    /// Compute launches submitted by the host, counting a captured tail once.
    pub fn launches(
        &self,
        producer: &impl Producer,
        mode: TailMode,
    ) -> Result<usize, ScheduleError> {
        producer.check_schedule(&self.plan.schedule)?;
        Ok(if matches!(self.plan.dispatch(mode), TailMode::PerRound) {
            self.plan.spans.len()
        } else {
            1
        })
    }

    /// Runs the commands on the compute stream. Only the batch boundary reads back.
    pub fn run(
        &self,
        start: &EndState,
        values: &Values,
        producer: &impl Producer,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        self.submit_async(start, values, producer, mode)?.finish()
    }

    /// Retain the contiguous squeeze slots of a draw-only schedule for the next producer.
    pub(crate) fn draws(
        &self,
        start: &EndState,
        count: u32,
    ) -> Result<(Run, DeviceTable<F128>, usize), ScheduleError> {
        let expected = Op::Squeeze {
            into: ValueRange {
                start: 0,
                len: count,
            },
        };
        if self.plan.schedule.ops().last() != Some(&expected)
            || self.plan.schedule.slot_counts().0 != count
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let inputs = Values::new(vec![None; count as usize], Vec::new());
        let (run, data) = self.execute(start, &inputs, &(), TailMode::Auto, None)?;
        Ok((run, data.into_read_only(), FIELDS as usize))
    }

    pub(in crate::device) fn run_whir(
        &self,
        start: &EndState,
        values: &Values,
        producer: &impl Producer,
        finalize: &Finalize<'_>,
        overflow: Option<(u64, &mut [F128])>,
    ) -> Result<Run, ScheduleError> {
        if !self.plan.is_whir(&self.commands.ctx) {
            return Err(ScheduleError::ForeignSchedule);
        }
        let window = WhirTail { finalize, overflow };
        self.execute(start, values, producer, TailMode::PerRound, Some(window))
            .map(|(run, _)| run)
    }

    pub(super) fn submit_router_cycles<'a>(
        &'a self,
        start: &EndState,
        values: &Values,
        producer: &'a impl Producer,
        mode: TailMode,
        initialize: &mut Initialize<'_>,
    ) -> Result<PendingSchedule<'a>, ScheduleError> {
        self.submit_async_inner(start, values, producer, mode, Some(initialize), None)
    }

    fn execute(
        &self,
        start: &EndState,
        values: &Values,
        producer: &impl Producer,
        mode: TailMode,
        window: Option<WhirTail<'_>>,
    ) -> Result<(Run, DeviceTable<F128>), ScheduleError> {
        let finalize = window.as_ref().map(|tail| tail.finalize);
        self.submit_async_inner(start, values, producer, mode, None, finalize)?
            .readback(window.and_then(|tail| tail.overflow), None)
    }

    pub(super) fn submit_async<'a>(
        &'a self,
        start: &EndState,
        values: &Values,
        producer: &'a impl Producer,
        mode: TailMode,
    ) -> Result<PendingSchedule<'a>, ScheduleError> {
        self.submit_async_inner(start, values, producer, mode, None, None)
    }

    fn submit_async_inner<'a>(
        &'a self,
        start: &EndState,
        values: &Values,
        producer: &'a impl Producer,
        mode: TailMode,
        initialize: Option<&mut Initialize<'_>>,
        finalize: Option<&Finalize<'_>>,
    ) -> Result<PendingSchedule<'a>, ScheduleError> {
        let ctx = &self.commands.ctx;
        let plan = self.plan;
        producer.check_schedule(&plan.schedule)?;
        let dispatch = if finalize.is_some() {
            TailMode::PerRound
        } else {
            plan.dispatch(mode)
        };
        let input = plan.input(start, values)?;
        let data = plan.upload(ctx, plan.data_id, &input)?;
        let inputs = producer.inputs();
        let leases = [&self.commands.lease, &data.lease]
            .into_iter()
            .chain(inputs.iter().map(|table| &table.lease));
        let mut outcome = Ok(SUCCESS);
        let mut evicted = None;
        let whir = plan.is_whir(ctx);
        #[cfg(feature = "test-utils")]
        vram::mark(
            if whir { "whir_submit" } else { "submit" },
            ctx.device().compute.addr(),
            0,
            0,
        );
        ctx.launch_leases("CUDA schedule", leases, |stream| {
            let ops = self.commands.device().cast();
            let state = data.device_mut();
            let at = |slot| state.wrapping_add(slot as usize * size_of::<F128>());
            let ScheduleScratch { sponge, minima } = ScheduleScratch::new(ctx.scratch());
            if let Some(initialize) = initialize {
                let status = initialize(at(FIELDS), stream);
                if status != SUCCESS {
                    return status;
                }
            }
            let staging = at(plan.round_at);
            let launch_schedule = |span: Range<u32>, width: u8| {
                // SAFETY: lowering bounds offsets and producers on this stream
                // write the staged messages before consumption.
                unsafe {
                    bjg_schedule(
                        ops,
                        span.start,
                        span.end,
                        state,
                        sponge,
                        staging,
                        u32::from(width),
                        stream,
                    )
                }
            };
            let enqueue = || -> Result<Status, ScheduleError> {
                let mut width = 0;
                for span in &plan.spans {
                    let status = match span.step {
                        Step::Interpret => launch_schedule(span.ops.clone(), width),
                        Step::Grind(bits) => {
                            // SAFETY: the compute stream orders all uses of the two
                            // minima and sponge. The prefix reads the staged message
                            // as an interpreter launch would.
                            unsafe {
                                bjg_schedule_grind(
                                    ops,
                                    span.ops.start,
                                    span.ops.end - 1,
                                    state,
                                    sponge,
                                    staging,
                                    u32::from(width),
                                    minima,
                                    ctx.device().multiprocessors,
                                    bits,
                                    stream,
                                )
                            }
                        }
                        Step::Produce { op, draws } => {
                            let index = span.ops.start as usize;
                            let round = matches!(op, Op::AbsorbRound { .. });
                            let step = ProducerStep {
                                index,
                                op,
                                stream,
                                out: if round {
                                    staging
                                } else {
                                    at(plan.commands[index].out)
                                },
                                data: &data,
                                value_slots: plan.schedule.slot_counts().0,
                                challenges: &plan.challenges[..draws],
                                inputs,
                            };
                            let (status, native_width) =
                                catch_unwind(AssertUnwindSafe(|| producer.enqueue(step)))
                                    .unwrap_or(Err(Failure::Sink))
                                    .map_err(|kind| ScheduleError::at(index, kind))?;
                            width = native_width;
                            status
                        }
                    };
                    if status != SUCCESS {
                        return Ok(status);
                    }
                }
                Ok(SUCCESS)
            };
            outcome = match dispatch {
                TailMode::PerRound => enqueue().map(|status| match finalize {
                    Some(finalize) if status == SUCCESS => {
                        finalize(&data, &plan.challenges, stream)
                    }
                    _ => status,
                }),
                TailMode::Graph => plan
                    .graph_key(ops.addr(), state.addr(), ctx.device().multiprocessors)
                    .and_then(|key| launch_graph(ctx, key, stream, &mut evicted, enqueue)),
                TailMode::Persistent | TailMode::Auto => {
                    Ok(launch_schedule(0..plan.commands.len() as u32, 0))
                }
            };
            outcome.as_ref().copied().unwrap_or(SUCCESS)
        })?;
        if let Some(handle) = evicted {
            ctx.destroy_graph(handle);
        }
        let _ = outcome?;
        Ok(PendingSchedule {
            plan,
            data: Some(data),
            whir,
        })
    }
}

fn launch_graph(
    ctx: &ProofContext,
    key: GraphCacheKey,
    stream: Handle,
    evicted: &mut Option<Handle>,
    enqueue: impl FnOnce() -> Result<Status, ScheduleError>,
) -> Result<Status, ScheduleError> {
    const THREAD_LOCAL: i32 = 1;
    if let Some(status) = ctx.try_launch_cached_graph(&key, stream) {
        return Ok(status);
    }
    let mut graph = ptr::null_mut();
    let mut exec = ptr::null_mut();
    // SAFETY: the context locks submission and selects this stream's device.
    unsafe {
        #[cfg(feature = "test-utils")]
        let capture = vram::capture(stream);
        let status = cuda_stream_begin_capture(stream, THREAD_LOCAL);
        if status != SUCCESS {
            return Ok(status);
        }
        let before_nodes = DeviceTelemetry::local().graph_nodes;
        let queued = telemetry::capturing(enqueue);
        let captured_launches = DeviceTelemetry::local()
            .graph_nodes
            .saturating_sub(before_nodes);
        let ended = cuda_stream_end_capture(stream, &raw mut graph);
        #[cfg(feature = "test-utils")]
        drop(capture);
        let mut status = queued.as_ref().copied().unwrap_or(SUCCESS);
        if status == SUCCESS {
            status = ended;
        }
        if status == SUCCESS && queued.is_ok() {
            status = cuda_graph_instantiate(&raw mut exec, graph, 0);
        }
        if !graph.is_null() {
            let destroyed = cuda_graph_destroy(graph);
            if status == SUCCESS {
                status = destroyed;
            }
        }
        if status == SUCCESS && !exec.is_null() {
            status = cuda_graph_launch(exec, stream);
            if status == SUCCESS {
                telemetry::graph_executed(captured_launches);
            }
        }
        if status == SUCCESS && !exec.is_null() {
            *evicted = ctx.store_cached_graph(key, exec, captured_launches);
        } else if !exec.is_null() {
            let destroyed = cuda_graph_exec_destroy(exec);
            if status == SUCCESS {
                status = destroyed;
            }
        }
        if status == SUCCESS {
            queued
        } else {
            Ok(status)
        }
    }
}
