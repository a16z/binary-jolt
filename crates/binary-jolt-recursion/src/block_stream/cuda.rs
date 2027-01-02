use binary_jolt_arith::{Configuration, Layout, TraceExponent};
#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
use binary_jolt_cuda::device::telemetry::ProofExecution;
#[cfg(feature = "test-utils")]
use binary_jolt_cuda::CudaSession;
use binary_jolt_cuda::{
    continuation_plan::{AdvisedCut, ReleaseOracles, ReleaseStream, WorkingCut, SNAPSHOT_SLOTS},
    device::execute::{ExecChunkInput, ExecProgram, ExecRecordDomains},
    strict_release_configuration_capability, ContinuationPlanError, CudaBackend, CudaError,
    DeviceHandles, MemoryWork,
};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    continuation::{
        scheduler::{self, Capacity, Lease, Series, Task},
        ChunkAssembler, ChunkSealer, ChunkingError, OverlappedStream, PlannedChunk, RecordBudget,
        ScoutTimings, StagedDeviceChunk, StreamChunk,
    },
    error::BinaryJoltProverError,
    prover::{ClearSends, ProverPreprocessing, ProvingBackend},
};
use binary_jolt_tracer::{segment::SegmentData, BinaryJoltProgram, WorkerPanicContext};
use binary_jolt_verifier::{
    admission::{Admission, AdmissionError, ContinuationPolicy, DescriptorPolicy},
    advice::{check_context, AdviceRegion},
    continuation::{Continuation, Role},
    statement::Statement,
    whir::{params::ParameterSet, WhirBits},
};
use common::jolt_device::MemoryLayout;
#[cfg(unix)]
use libc::{clock_gettime, timespec, CLOCK_THREAD_CPUTIME_ID};
#[cfg(feature = "test-utils")]
use serde_json::Value;
use std::{
    any::Any,
    cell::Cell,
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{channel, Receiver, Sender},
        Arc, Mutex, PoisonError,
    },
    thread::{self, JoinHandle, Scope, ScopedJoinHandle},
    time::{Duration, Instant},
};

#[cfg(feature = "test-utils")]
use super::ChunkCut;
use super::{
    check_guest_layout, check_stream_thread, monotonic_ns, AdmittedBlockProgram, BaseCounters,
    BlockProgram, BlockSource, CutPlanner, PreStartedScout, PreparedBlock, PreparedProgram,
    ProgramRequest, RamPlan, ReadyCut, ScoutSource, ScoutWorkerPanic, StreamEvent, StreamPurpose,
    StreamResult,
};
#[cfg(feature = "test-utils")]
use super::{BlockChunkTiming, BlockChunkWire, ScoutedBlock};
use crate::{tree::check_chunks, PipelineResult};

const STREAM_MAX_SNAPSHOT_LOG_WORDS: u8 = 25;

struct JoinOnDrop<T>(Option<JoinHandle<T>>);

impl<T> JoinOnDrop<T> {
    const fn new(handle: JoinHandle<T>) -> Self {
        Self(Some(handle))
    }

    fn join(mut self) -> Result<T, Box<dyn Any + Send>> {
        match self.0.take() {
            Some(handle) => handle.join(),
            None => Err(Box::new("thread handle already joined")),
        }
    }
}

impl<T> Drop for JoinOnDrop<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            let _ = handle.join();
        }
    }
}

/// A failed live proof may have already delivered a prefix to the wire observer.
#[cfg(feature = "test-utils")]
#[derive(Debug)]
pub struct ReleaseStreamError {
    pub published: usize,
    pub source: Box<dyn Error>,
}

#[cfg(feature = "test-utils")]
impl Display for ReleaseStreamError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "stream failed after {} publications: {}",
            self.published, self.source
        )
    }
}

#[cfg(feature = "test-utils")]
impl Error for ReleaseStreamError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.source.as_ref())
    }
}

#[derive(Default)]
pub(crate) struct ExecProgramCache(Mutex<BoundPrograms>);

#[derive(Default)]
struct BoundPrograms {
    domains: Option<ExecRecordDomains>,
    programs: Vec<([u8; 32], Layout, Arc<ExecProgram>)>,
}

impl ExecProgramCache {
    pub(crate) fn take_scout_slab(&self) -> Option<SegmentData> {
        // A sibling may still be binding its program. Never stall the scout for a spare.
        self.0
            .try_lock()
            .ok()?
            .programs
            .iter()
            .rev()
            .find_map(|(_, _, program)| program.take_scout_slab())
    }

    pub(crate) fn get(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        layout: &Layout,
        domains: impl FnOnce() -> StreamResult<ExecRecordDomains>,
    ) -> StreamResult<Arc<ExecProgram>> {
        let digest = *preprocessing.program().binding_digest();
        let mut cache = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, _, existing)) = cache
            .programs
            .iter()
            .find(|(d, l, _)| *d == digest && l == layout)
        {
            return Ok(Arc::clone(existing));
        }
        let domains = if let Some(domains) = &cache.domains {
            domains
        } else {
            cache.domains.insert(domains()?)
        };
        let built = Arc::new(ExecProgram::build_bound(preprocessing, layout, domains)?);
        cache
            .programs
            .push((digest, layout.clone(), Arc::clone(&built)));
        Ok(built)
    }
}

struct CutSpec {
    index: usize,
    role: Role,
    descriptor: AdvisedCut,
}

impl CutSpec {
    fn reserve(
        session: &ReleaseStream<'_>,
        preprocessing: &ProverPreprocessing<WhirBits>,
        genesis: &Statement,
        trace: TraceExponent,
        cut: &PlannedChunk,
    ) -> StreamResult<Self> {
        let index = cut.index();
        let role = cut.geometry().role;
        let families = cut.family_descriptor(preprocessing, genesis, trace)?;
        let refusal = |error: Box<dyn Error>| ContinuationPlanError::StreamCut {
            index,
            reason: error.to_string(),
        };
        let descriptor =
            AdvisedCut::new(&families, cut.snapshot_out_log_words()?).map_err(refusal)?;
        session
            .prepare_snapshot_slots(role, &descriptor)
            .map_err(refusal)?;
        Ok(Self {
            index,
            role,
            descriptor,
        })
    }

    fn compile(
        self,
        session: &ReleaseStream<'_>,
        preprocessing: &ProverPreprocessing<WhirBits>,
        trace: TraceExponent,
    ) -> StreamResult<WorkingCut> {
        let _span = tracing::info_span!("continuation.cut.plan", chunk = self.index).entered();
        session
            .plan_cut(
                preprocessing,
                trace.get(),
                self.index,
                self.role,
                &self.descriptor,
            )
            .map_err(|error| {
                ContinuationPlanError::StreamCut {
                    index: self.index,
                    reason: error.to_string(),
                }
                .into()
            })
    }
}

struct PlanInput {
    spec: CutSpec,
    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
    wait: Option<Receiver<()>>,
}

pub(super) struct PendingPlan {
    index: usize,
    result: Receiver<StreamResult<WorkingCut>>,
    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
    release: Option<Sender<()>>,
}

struct CutPlans<'a> {
    session: &'a ReleaseStream<'a>,
    trace: TraceExponent,
    queue: Series<'a, PlanInput, StreamResult<WorkingCut>>,
    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
    hold_plan_until_assemble: bool,
}

impl CutPlans<'_> {
    fn schedule(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        genesis: &Statement,
        cut: &PlannedChunk,
    ) -> StreamResult<PendingPlan> {
        let spec = CutSpec::reserve(self.session, preprocessing, genesis, self.trace, cut)?;
        #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
        let (release, wait) = self.hold_plan_until_assemble.then(channel::<()>).unzip();
        let result = self.queue.schedule(PlanInput {
            spec,
            #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
            wait,
        })?;
        Ok(PendingPlan {
            index: cut.index(),
            result,
            #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
            release,
        })
    }
}

pub(super) struct Streaming<'a> {
    plans: Arc<CutPlans<'a>>,
    exec_programs: Arc<ExecProgramCache>,
    snapshots: Arc<Capacity>,
    incoming: Mutex<Option<Lease>>,
    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
    executions: Mutex<Vec<ProofExecution>>,
}

impl<'a> Streaming<'a> {
    fn new(
        session: &'a ReleaseStream<'a>,
        trace: TraceExponent,
        plans: Series<'a, PlanInput, StreamResult<WorkingCut>>,
    ) -> Self {
        Self {
            plans: Arc::new(CutPlans {
                session,
                trace,
                queue: plans,
                #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
                hold_plan_until_assemble: HOLD_PLAN_UNTIL_ASSEMBLE.get(),
            }),
            exec_programs: Arc::default(),
            snapshots: Capacity::new(SNAPSHOT_SLOTS as u64),
            incoming: Mutex::default(),
            #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
            executions: Mutex::new(Vec::new()),
        }
    }

    #[cfg(feature = "test-utils")]
    pub(super) fn prove(
        &self,
        request: ProgramRequest<'_>,
        prepared: PreparedBlock<'_>,
        admission: &Admission,
        (run, workload, route): (&str, &str, &str),
        mut observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
        emit_marker: impl FnMut(Value) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        let mut published = 0;
        request
            .prove_markers_inner(
                Some(prepared),
                admission,
                (self.plans.session.oracles(), self),
                run,
                workload,
                route,
                |timing, wire| {
                    observe(timing, wire)?;
                    published += 1;
                    Ok(())
                },
                emit_marker,
            )
            .map_err(|source| ReleaseStreamError { published, source }.into())
    }
}

pub(super) struct PreparedCut {
    outgoing: Option<Lease>,
    staged: StagedDeviceChunk,
    program: Arc<ExecProgram>,
    input: ExecChunkInput,
}

impl CutPlanner for Streaming<'_> {
    type Pending = PendingPlan;
    type Plan = WorkingCut;
    type Chunk = PreparedCut;
    const OWNS_RAM: bool = true;

    fn chunk_statement(chunk: &Self::Chunk) -> &Statement {
        chunk.staged.statement()
    }

    fn resolve(pending: PendingPlan) -> StreamResult<WorkingCut> {
        tracing::info_span!("continuation.cut.join_plan", chunk = pending.index)
            .in_scope(|| pending.result.recv())
            .map_err(|_| "cut planning thread panicked")?
    }

    fn on_stream_closed(&self) {
        self.plans.session.begin_async_release();
    }

    fn plan_and_assemble(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        genesis: &Statement,
        ReadyCut { cut, pending }: ReadyCut,
        assembler: &mut ChunkAssembler<'_, WhirBits>,
        release: &mut dyn FnMut(),
    ) -> StreamResult<(PendingPlan, PreparedCut)> {
        let index = cut.index();
        let pending = match pending {
            Some(pending) => pending,
            None => self.plans.schedule(preprocessing, genesis, &cut)?,
        };
        // An outgoing slot stays live through the next seal. Reserve before
        // taking a CPU permit so the certificate can finish under pressure.
        let outgoing = (!cut.is_terminal()).then(|| self.snapshots.reserve(1));
        let assemble = |cut: PlannedChunk| -> StreamResult<PreparedCut> {
            let mut staged =
                assembler.prepare_device_planned(cut.into_device_segments(), release)?;
            let program = self.exec_programs.get(preprocessing, staged.layout(), || {
                let raw = RecordBudget::scout_domains_for(preprocessing, self.plans.trace.get())?;
                Ok(ExecRecordDomains::from_record_domains(&raw))
            })?;
            let _pack = tracing::info_span!("cuda.exec.pack", chunk = index).entered();
            let input = ExecChunkInput::from_device_planned(
                &program,
                preprocessing.bytecode(),
                staged.plan()?,
                staged.cycles(),
            )?;
            staged.release_plan();
            Ok(PreparedCut {
                outgoing,
                staged,
                program,
                input,
            })
        };
        let witness = catch_unwind(AssertUnwindSafe(|| {
            scheduler::run(Task::WitnessPack, || assemble(cut))
        }))
        .unwrap_or_else(|_| Err("chunk assembly panicked".into()));
        #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
        let pending = {
            let mut pending = pending;
            drop(pending.release.take());
            pending
        };
        match witness {
            Ok(witness) => Ok((pending, witness)),
            Err(error) => {
                let _ = Self::resolve(pending)?;
                Err(error)
            }
        }
    }

    fn push(
        &self,
        plan: WorkingCut,
        preprocessing: &ProverPreprocessing<WhirBits>,
        stream: &mut OverlappedStream,
        sealer: &mut ChunkSealer<'_, WhirBits, impl ProvingBackend<Sink = ClearSends>>,
        PreparedCut {
            outgoing,
            staged,
            program,
            input,
        }: PreparedCut,
        #[cfg(feature = "test-utils")] cut: Option<&mut ChunkCut>,
        counters: Option<&BaseCounters>,
    ) -> StreamResult<Option<StreamChunk>> {
        let has_input = staged
            .statement()
            .continuation
            .as_ref()
            .is_some_and(Continuation::has_input);
        self.plans
            .session
            .with_cut(plan, preprocessing, |session| {
                if let Some(counters) = counters {
                    counters.record_seal_start();
                }
                let output =
                    session.execute_device_segments(preprocessing, &staged, &program, input)?;
                let assembled = staged.finish(preprocessing, output)?;
                #[cfg(feature = "test-utils")]
                if let Some(cut) = cut {
                    cut.count_port_flags(assembled.witness().port_kinds())?;
                }
                let ready =
                    sealer.with_cut_backend(session, |cut| stream.push_device(cut, assembled))?;
                // The sealer has marked its incoming snapshot as retiring. The
                // device registry waits for the actual release before reuse.
                *self.incoming.lock().unwrap_or_else(PoisonError::into_inner) = outgoing;
                let (completions, work, fallbacks) = (
                    session.strict_release_completions(),
                    session.memory_work(),
                    session.memory_fallbacks(),
                );
                let expected = MemoryWork {
                    read: 1,
                    image: usize::from(!has_input),
                    value: 1,
                    bytecode: 1,
                };
                if completions.generation != 1
                    || !completions.published
                    || work != expected
                    || fallbacks != MemoryWork::default()
                {
                    return Err(CudaChunkError::Incomplete {
                        expected_chunks: 1,
                        generation: completions.generation,
                        published: completions.published,
                        work,
                        fallbacks,
                    }
                    .into());
                }
                #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
                self.executions
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .extend(session.executions());
                Ok(ready)
            })?
    }
}

#[cfg(unix)]
fn thread_cpu_ns() -> u64 {
    let mut stamp = timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `stamp` is a writable, properly aligned `timespec` on the stack.
    if unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &raw mut stamp) } != 0 {
        return 0;
    }
    let secs = u64::try_from(stamp.tv_sec).unwrap_or(0);
    let nanos = u64::try_from(stamp.tv_nsec).unwrap_or(0);
    secs.saturating_mul(1_000_000_000).saturating_add(nanos)
}

#[cfg(not(unix))]
fn thread_cpu_ns() -> u64 {
    0
}

pub(super) struct PrestartedScoutInput<'a> {
    pub(super) scout: &'a BlockProgram,
    pub(super) genesis: &'a Statement,
    pub(super) parameters: &'a ParameterSet,
    pub(super) advice: &'a [u8],
    pub(super) ram: RamPlan<'a>,
    pub(super) chunk_cap: u32,
    pub(super) log_t: u8,
    pub(super) native_scout: ScoutSource<'a>,
    pub(super) stream_started: Instant,
    pub(super) cancel: Arc<AtomicBool>,
}

#[cfg(all(
    test,
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn run_prestarted_scout(
    input: PrestartedScoutInput<'_>,
    send: Sender<PlannedChunk>,
) -> StreamResult<()> {
    run_prestarted_scout_checked(input, send, None, &ExecProgramCache::default()).0
}

fn run_prestarted_scout_checked(
    input: PrestartedScoutInput<'_>,
    send: Sender<PlannedChunk>,
    counters: Option<&BaseCounters>,
    programs: &ExecProgramCache,
) -> (StreamResult<()>, Option<&'static str>) {
    let PrestartedScoutInput {
        scout: scout_ref,
        genesis,
        parameters,
        advice,
        ram,
        chunk_cap,
        log_t,
        native_scout: scout_source,
        stream_started,
        cancel,
    } = input;
    let scout_spawned = Instant::now();
    let _span =
        tracing::info_span!("continuation.block.trace", start_ns = monotonic_ns()).entered();
    let preprocessing = &scout_ref.preprocessing;
    let source = BlockSource {
        genesis,
        source: &scout_ref.source,
        preprocessing,
        memory: scout_ref.memory,
        protected: &scout_ref.protected,
        advice,
        native_scout: scout_source,
    };
    let body_result = thread::scope(|scope| -> StreamResult<()> {
        let load = |domains| -> StreamResult<_> {
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            let panic_context = WorkerPanicContext::current();
            let loader = &source;
            Ok(scheduler::spawn(scope, Task::NativeLoad, move || {
                panic_context.in_scope(|| {
                    tracing::dispatcher::with_default(&dispatch, || {
                        loader
                            .prepare_scout(&domains)
                            .map(|program| (program, domains))
                    })
                })
            })?)
        };
        let builder = scheduler::run(Task::Genesis, || {
            tracing::info_span!("continuation.block.pre.scout_builder")
                .in_scope(|| ram.builder(preprocessing, genesis, log_t, parameters))
        })?;
        let logs = builder.log_capacity();
        let native_scout = Cell::new(false);
        let chunk_start = Cell::new(Instant::now());
        let chunk_cpu_start = Cell::new(0_u64);
        let builder_ms = Cell::new(0.0_f64);
        let native_load_ms = Cell::new(0.0_f64);
        let interp_start_ms = Cell::new(0.0_f64);
        let mut exec_elapsed = Duration::ZERO;
        let mut total_cpu_ns = 0_u64;
        let mut total_timings = ScoutTimings::default();
        let _ = builder.plan_advised_scout_with_loader(
            advice,
            chunk_cap,
            Arc::clone(&cancel),
            (load, |prepare, image| {
                let b_ms = scout_spawned.elapsed().as_secs_f64() * 1e3;
                builder_ms.set(b_ms);
                if cancel.load(Ordering::Acquire) {
                    return Err("scout cancelled".into());
                }
                let (prepared, domains) = tracing::info_span!("continuation.block.pre.scout_join")
                    .in_scope(|| prepare.join())
                    .map_err(|_| "block scout loader panicked")??;
                programs
                    .0
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .domains = Some(ExecRecordDomains::from_record_domains(&domains));
                let (scout, status) = source.start_prepared(prepared, domains, image)?;
                if let Some(counters) = counters {
                    counters.record_execution_start();
                }
                native_scout.set(status.used_native);
                native_load_ms.set(status.load_ms);
                interp_start_ms.set(status.interp_ms);
                tracing::info_span!(
                    "continuation.block.pre.native_scout",
                    used_native = status.used_native,
                    reason = status.reason,
                    builder_ms = b_ms,
                    load_ms = status.load_ms,
                    interp_ms = status.interp_ms,
                    since_stream_ms = stream_started.elapsed().as_secs_f64() * 1e3
                )
                .in_scope(|| {});
                chunk_start.set(Instant::now());
                chunk_cpu_start.set(thread_cpu_ns());
                Ok(scout)
            }),
            |scout| source.check_halt(scout, None),
            |mut cut| {
                let chunk_elapsed = chunk_start.get().elapsed();
                let chunk_cpu_ns = thread_cpu_ns().saturating_sub(chunk_cpu_start.get());
                exec_elapsed += chunk_elapsed;
                total_cpu_ns = total_cpu_ns.saturating_add(chunk_cpu_ns);
                let timings = cut.scout_timings();
                total_timings.cut_state_ms += timings.cut_state_ms;
                total_timings.next_seg_ms += timings.next_seg_ms;
                total_timings.try_seg_ms += timings.try_seg_ms;
                total_timings.boundary_ms += timings.boundary_ms;
                total_timings.publish_ms += timings.publish_ms;
                total_timings.segments += timings.segments;
                total_timings.boundary_replays += timings.boundary_replays;
                let (chunk_idx, chunk_rows, total_rows, is_last) = (
                    cut.index(),
                    cut.admitted_rows() as u64,
                    cut.geometry().end,
                    cut.is_terminal(),
                );
                if let Some(counters) = counters {
                    counters.record_cut_ready(chunk_rows);
                }
                let cps = |rows: u64, elapsed: Duration| {
                    if elapsed.is_zero() {
                        0.0
                    } else {
                        rows as f64 / elapsed.as_secs_f64()
                    }
                };
                let chunk_cps = cps(chunk_rows, chunk_elapsed);
                let since_stream_ms = stream_started.elapsed().as_secs_f64() * 1e3;
                let is_native = native_scout.get();
                tracing::info_span!(
                    "continuation.block.pre.trace_chunk",
                    chunk = chunk_idx,
                    last = is_last,
                    rows = chunk_rows,
                    total_rows,
                    chunk_trace_ms = chunk_elapsed.as_secs_f64() * 1e3,
                    cpu_ms = chunk_cpu_ns as f64 / 1e6,
                    cut_state_ms = timings.cut_state_ms,
                    next_seg_ms = timings.next_seg_ms,
                    try_seg_ms = timings.try_seg_ms,
                    boundary_ms = timings.boundary_ms,
                    publish_ms = timings.publish_ms,
                    segments = timings.segments,
                    boundary_replays = timings.boundary_replays,
                    cycles_per_sec = chunk_cps,
                    mips = chunk_cps / 1e6,
                    since_stream_ms,
                    native_scout = is_native,
                    end_ns = monotonic_ns()
                )
                .in_scope(|| {});
                if is_last {
                    let total_cps = cps(total_rows, exec_elapsed);
                    tracing::info_span!(
                        "continuation.block.pre.trace_done",
                        chunks = chunk_idx + 1,
                        rows = total_rows,
                        trace_exec_ms = exec_elapsed.as_secs_f64() * 1e3,
                        trace_wall_ms = scout_spawned.elapsed().as_secs_f64() * 1e3,
                        cpu_ms = total_cpu_ns as f64 / 1e6,
                        builder_ms = builder_ms.get(),
                        load_ms = native_load_ms.get(),
                        interp_ms = interp_start_ms.get(),
                        cut_state_ms = total_timings.cut_state_ms,
                        next_seg_ms = total_timings.next_seg_ms,
                        try_seg_ms = total_timings.try_seg_ms,
                        boundary_ms = total_timings.boundary_ms,
                        publish_ms = total_timings.publish_ms,
                        segments = total_timings.segments,
                        boundary_replays = total_timings.boundary_replays,
                        cycles_per_sec = total_cps,
                        mips = total_cps / 1e6,
                        since_stream_ms,
                        native_scout = is_native,
                        end_ns = monotonic_ns()
                    )
                    .in_scope(|| {});
                }
                tracing::info_span!(
                    "continuation.block.trace_wait",
                    chunk = chunk_idx,
                    start_ns = monotonic_ns()
                )
                .in_scope(|| {
                    cut.queue(&logs);
                    send.send(cut).map_err(|_| "chunk assembler stopped")
                })?;
                chunk_start.set(Instant::now());
                chunk_cpu_start.set(thread_cpu_ns());
                Ok::<_, Box<dyn Error + Send + Sync>>(true)
            },
        )?;
        Ok(())
    });
    let worker_panic = body_result
        .as_ref()
        .err()
        .and_then(|error| error.downcast_ref::<ScoutWorkerPanic>())
        .map(|panic| panic.0);
    drop(send);
    (body_result, worker_panic)
}

fn combine_worker_panic<T, E: Display + From<&'static str> + From<String>>(
    result: Result<T, E>,
    worker_panic: Result<(), &'static str>,
) -> Result<T, E> {
    match (result, worker_panic) {
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(msg)) => Err(msg.into()),
        (Err(error), Ok(())) => Err(error),
        (Err(error), Err(msg)) => {
            if error.to_string().contains(msg) {
                Err(error)
            } else {
                Err(format!("{error}; {msg}").into())
            }
        }
    }
}

fn with_cut_coordinator<T>(
    forward: impl FnOnce() + Send,
    drive: impl FnOnce() -> PipelineResult<T>,
) -> PipelineResult<T> {
    thread::scope(|scope| {
        let worker = scheduler::spawn(scope, Task::Coordinate, forward)?;
        let result = drive();
        combine_worker_panic(
            result,
            worker.join().map_err(|_| "cut coordinator panicked"),
        )
    })
}

fn finish_fresh_release_stream<T>(
    run_result: PipelineResult<T>,
    scout_join: Result<Option<&'static str>, Box<dyn Any + Send>>,
    prebuilt: Result<(), &'static str>,
) -> PipelineResult<T> {
    let scout_result = match scout_join {
        Ok(None) => Ok(()),
        Ok(Some(msg)) => Err(msg),
        Err(_) => Err("block scout thread panicked"),
    };
    let result = combine_worker_panic(run_result, scout_result);
    combine_worker_panic(result, prebuilt)
}

fn run_with_oracles<T>(
    oracles: ReleaseOracles,
    preprocessing: &ProverPreprocessing<WhirBits>,
    handles: DeviceHandles,
    trace: TraceExponent,
    release_working: bool,
    run: impl FnOnce(Streaming<'_>, &ReleaseStream<'_>) -> PipelineResult<T>,
) -> PipelineResult<(T, Option<CudaBackend>)> {
    let (run_result, session_finish) = match oracles.stream(handles) {
        Ok(session) => {
            let session = if release_working {
                session.release_after_chunks()
            } else {
                session
            };
            let run_result = thread::scope(|scope| -> PipelineResult<T> {
                let plans = Series::start(scope, Task::CutPlan, |input: PlanInput| {
                    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
                    if let Some(wait) = input.wait {
                        let _ = wait.recv();
                    }
                    input.spec.compile(&session, preprocessing, trace)
                })?;
                run(Streaming::new(&session, trace, plans), &session)
            });
            let session_finish =
                tracing::info_span!("continuation.block.teardown", part = "device")
                    .in_scope(|| session.finish());
            (run_result, session_finish)
        }
        Err(error) => (Err(error.into()), Ok(None)),
    };
    let oracles_finish = tracing::info_span!("continuation.block.teardown", part = "oracles")
        .in_scope(|| oracles.finish());
    match (run_result, session_finish, oracles_finish) {
        (Ok(value), Ok(backend), Ok(())) => Ok((value, backend)),
        (run_result, session_finish, oracles_finish) => {
            let session_err = match session_finish {
                Ok(Some(backend)) => {
                    let _ = backend.finish_idle();
                    Ok(())
                }
                Ok(None) => Ok(()),
                Err(error) => Err(error),
            };
            let value = run_result?;
            session_err?;
            oracles_finish?;
            Ok((value, None))
        }
    }
}

struct BaseStart<'scope> {
    scout: Arc<BlockProgram>,
    genesis: Arc<Statement>,
    region: AdviceRegion,
    trace: TraceExponent,
    max_log_words: u8,
    programs: Arc<ExecProgramCache>,
    receive: Receiver<PlannedChunk>,
    submit: Sender<StreamResult<ReadyCut>>,
    prestarted: PreStartedScout,
    scout_handle: ScopedJoinHandle<'scope, Option<&'static str>>,
    committed: Result<StreamResult<ProverPreprocessing<WhirBits>>, &'static str>,
}

fn start_base<'scope>(
    scope: &'scope Scope<'scope, '_>,
    request: &ProgramRequest<'scope>,
    admission: &Admission,
    max_log_words: Option<u8>,
    counters: Option<&'scope BaseCounters>,
    stream_started: Instant,
) -> StreamResult<BaseStart<'scope>> {
    let log_t = request.log_T;
    let (scout_program, pending) = tracing::info_span!("continuation.block.pre.admit_program")
        .in_scope(|| -> StreamResult<(BlockProgram, _)> {
            let elf = request.program.clone();
            let memory = request.memory;
            let ((), (scout, pending, admitted)) = {
                let elf_ref = &elf;
                scheduler::join(
                    (
                        Task::Layout,
                        "guest layout check thread panicked",
                        move || check_guest_layout(elf_ref, memory),
                    ),
                    (Task::Decode, "advice scout preparation panicked", || {
                        ProverPreprocessing::<WhirBits>::prepare_advice_scout(
                            elf_ref,
                            memory,
                            DecodeMode::DataHoles,
                            request.configuration.ap(),
                            request.configuration,
                            admission,
                        )
                        .map_err(Into::into)
                    }),
                )?
            };
            let _span = tracing::info_span!("continuation.block.pre.program").entered();
            let (mut decoded, memory, protected) = admitted.into_parts();
            decoded.memory_init = Vec::new();
            let source = BinaryJoltProgram::from_predecoded_with_mode(
                elf,
                decoded,
                scout.bytecode().configuration().source_profile(),
                DecodeMode::DataHoles,
            );
            Ok((
                BlockProgram {
                    source,
                    preprocessing: scout,
                    memory,
                    protected,
                },
                pending,
            ))
        })?;
    let prechecked = (|| -> StreamResult<_> {
        let layout = MemoryLayout::try_new(&scout_program.memory)?;
        let region = AdviceRegion::new(&layout, u64::try_from(request.advice.len())?)?;
        let trace = TraceExponent::try_from(u64::from(log_t))?;
        let genesis = scout_program.genesis(
            request.public_input.clone(),
            request.expected_output.clone(),
        )?;
        let parameters = scout_program.preprocessing.registered_parameters()?;
        if request.chunk_cap == 0 {
            return Err(ChunkingError::Dimension.into());
        }
        check_context(scout_program.preprocessing.verifier(), &genesis, trace)
            .map_err(|error| ChunkingError::from(BinaryJoltProverError::from(error)))?;
        let max_log_words = match max_log_words {
            Some(words) => words,
            None => u8::try_from(genesis.device.memory_layout.max_ram_k()?.ilog2())?
                .clamp(5, STREAM_MAX_SNAPSHOT_LOG_WORDS),
        };
        Ok((region, trace, genesis, parameters, max_log_words))
    })();
    let (region, trace, genesis, parameters, max_log_words) = match prechecked {
        Ok(prechecked) => prechecked,
        Err(error) => {
            return combine_worker_panic(
                Err(error),
                scout_program.source.join_prebuilt_segment_source(),
            );
        }
    };
    let (send, receive) = channel();
    let (done_tx, done) = channel();
    let (submit, ready) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let prestarted = PreStartedScout {
        receive: ready,
        cancel: Arc::clone(&cancel),
        done,
    };
    let scout = Arc::new(scout_program);
    let genesis = Arc::new(genesis);
    let programs = Arc::new(ExecProgramCache::default());
    let scout_handle = {
        let scout = Arc::clone(&scout);
        let genesis = Arc::clone(&genesis);
        let programs = Arc::clone(&programs);
        let panic_context = WorkerPanicContext::current();
        let advice = request.advice;
        let ram = request.ram;
        let chunk_cap = request.chunk_cap;
        let native_scout = ScoutSource::from_dir(request.native_scout);
        scheduler::spawn(scope, Task::Scout, move || {
            panic_context.in_scope(|| {
                let input = PrestartedScoutInput {
                    scout: &scout,
                    genesis: &genesis,
                    parameters: &parameters,
                    advice,
                    ram,
                    chunk_cap,
                    log_t,
                    native_scout,
                    stream_started,
                    cancel,
                };
                let (result, worker_panic) =
                    run_prestarted_scout_checked(input, send, counters, &programs);
                let _ = done_tx.send(result);
                worker_panic
            })
        })?
    };
    // Return the scout handle even on a key failure so the caller can cancel
    // publication before joining the scout and reporting both failures.
    let committed = catch_unwind(AssertUnwindSafe(|| {
        scheduler::run(Task::BaseKey, || -> StreamResult<_> {
            let _key = tracing::info_span!("recursion.base_key").entered();
            Ok(pending.finish(admission)?)
        })
    }))
    .map_err(|_| "base key worker panicked");
    Ok(BaseStart {
        scout,
        genesis,
        region,
        trace,
        max_log_words,
        programs,
        receive,
        submit,
        prestarted,
        scout_handle,
        committed,
    })
}

fn run_fresh_release_stream<T, S>(
    request: ProgramRequest<'_>,
    admission: &Admission,
    max_log_words: Option<u8>,
    release_working: bool,
    counters: Option<&BaseCounters>,
    setup: impl FnOnce() -> PipelineResult<S>,
    run: impl FnOnce(
        S,
        ProgramRequest<'_>,
        PreparedBlock<'_>,
        Streaming<'_>,
        &ReleaseStream<'_>,
    ) -> PipelineResult<T>,
) -> PipelineResult<(T, Option<CudaBackend>)> {
    // The caller joins workers that can themselves need the Rayon pool.
    check_stream_thread()?;
    let stream_started = Instant::now();
    let log_t = request.log_T;
    let warmup = JoinOnDrop::new(scheduler::submit(Task::Context, move || {
        DeviceHandles::for_log_t(0, log_t)
    })?);
    thread::scope(|scope| {
        // Only setup needs the thread-affine node backend. The base worker
        // admits the program and starts its scout and key while setup runs.
        let panic_context = WorkerPanicContext::current();
        let base = scheduler::spawn(scope, Task::Coordinate, move || {
            let started = panic_context.in_scope(|| {
                start_base(
                    scope,
                    &request,
                    admission,
                    max_log_words,
                    counters,
                    stream_started,
                )
            });
            (request, started)
        })?;
        let state = setup();
        let (request, started) = base.join().map_err(|_| "base startup panicked")?;
        let BaseStart {
            scout: scout_ref,
            genesis,
            region,
            trace,
            max_log_words,
            programs,
            receive,
            submit,
            prestarted,
            scout_handle,
            committed,
        } = started.map_err(|error| -> Box<dyn Error> { error })?;
        let run_result = (|| -> PipelineResult<(T, Option<CudaBackend>)> {
            let state = match state {
                Ok(state) => state,
                Err(error) => return combine_worker_panic(Err(error), committed.map(drop)),
            };
            let preprocessing = committed?.map_err(|error| -> Box<dyn Error> { error })?;
            let program = AdmittedBlockProgram {
                program: BlockProgram {
                    source: scout_ref.source.clone(),
                    preprocessing,
                    memory: scout_ref.memory,
                    protected: scout_ref.protected.clone(),
                },
                requested_memory: request.memory,
                configuration: request.configuration,
            };
            let handles = warmup
                .join()
                .map_err(|_| -> Box<dyn Error> { "CUDA device warmup thread panicked".into() })??;
            let oracles = tracing::info_span!("continuation.block.pre.oracles")
                .in_scope(|| ReleaseOracles::new(program.preprocessing(), region, max_log_words))?;
            run_with_oracles(
                oracles,
                program.preprocessing(),
                handles,
                trace,
                release_working,
                |mut planner, session| {
                    planner.exec_programs = programs;
                    let prepared = PreparedBlock {
                        admitted: PreparedProgram::Borrowed(&program),
                        prestarted: Some(prestarted),
                    };
                    // The scout can finish a cut during advice commitment.
                    // Send the cut and its own completion to the packer together.
                    let plans = Arc::clone(&planner.plans);
                    let preprocessing = program.preprocessing();
                    let genesis = &genesis;
                    with_cut_coordinator(
                        move || {
                            for cut in receive {
                                let next =
                                    plans.schedule(preprocessing, genesis, &cut).map(|pending| {
                                        ReadyCut {
                                            cut,
                                            pending: Some(pending),
                                        }
                                    });
                                let failed = next.is_err();
                                if submit.send(next).is_err() || failed {
                                    break;
                                }
                            }
                        },
                        || run(state, request, prepared, planner, session),
                    )
                },
            )
        })();
        let (run_result, backend) = match run_result {
            Ok((value, backend)) => (Ok(value), backend),
            Err(error) => (Err(error), None),
        };
        let result = finish_fresh_release_stream(
            run_result,
            scout_handle.join(),
            scout_ref.source.join_prebuilt_segment_source(),
        );
        match result {
            Ok(value) => Ok((value, backend)),
            Err(error) => {
                if let Some(backend) = backend {
                    let _ = backend.finish_idle();
                }
                Err(error)
            }
        }
    })
}

#[cfg(feature = "test-utils")]
impl ProgramRequest<'_> {
    /// Supply a live block and its oracle backend to the flat runner. Both are
    /// scoped to this request, even when a later cut fails after publication.
    pub fn with_release_stream<T>(
        self,
        admission: &Admission,
        max_log_words: u8,
        run: impl FnOnce(ScoutedBlock<'_>, &CudaSession<'_>) -> PipelineResult<T>,
    ) -> PipelineResult<T> {
        let _block = scheduler::block();
        let (value, backend) = if self.replay_cuts.is_some() {
            let log_t = self.log_T;
            let warmup = JoinOnDrop::new(scheduler::submit(Task::Context, move || {
                DeviceHandles::for_log_t(0, log_t)
            })?);
            let program =
                tracing::info_span!("continuation.block.pre.admit_program").in_scope(|| {
                    AdmittedBlockProgram::admit(
                        self.program.clone(),
                        self.memory,
                        self.configuration,
                        admission,
                    )
                })?;
            let layout = MemoryLayout::try_new(&program.program.memory)?;
            let region = AdviceRegion::new(&layout, u64::try_from(self.advice.len())?)?;
            let handles = warmup
                .join()
                .map_err(|_| "CUDA device warmup thread panicked")??;
            let oracles = tracing::info_span!("continuation.block.pre.oracles")
                .in_scope(|| ReleaseOracles::new(program.preprocessing(), region, max_log_words))?;
            let trace = TraceExponent::try_from(u64::from(log_t))?;
            run_with_oracles(
                oracles,
                program.preprocessing(),
                handles,
                trace,
                true,
                |planner, session| {
                    let block = ScoutedBlock {
                        streaming: planner,
                        request: self,
                        prepared: PreparedBlock {
                            admitted: PreparedProgram::Borrowed(&program),
                            prestarted: None,
                        },
                    };
                    run(block, session.oracles())
                },
            )?
        } else {
            run_fresh_release_stream(
                self,
                admission,
                Some(max_log_words),
                true,
                None,
                || Ok(()),
                |(), request, prepared, planner, session| {
                    let block = ScoutedBlock {
                        streaming: planner,
                        request,
                        prepared,
                    };
                    run(block, session.oracles())
                },
            )?
        };
        if let Some(backend) = backend {
            tracing::info_span!("continuation.block.teardown", part = "device")
                .in_scope(|| backend.finish_idle())?;
        }
        Ok(value)
    }
}

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(super) fn check_seam(request: ProgramRequest<'_>, admission: &Admission) -> PipelineResult<()> {
    use binary_jolt_prover::prover::CpuBackend;

    let mut expected = Vec::new();
    request
        .clone()
        .prove_with_backend_wire(admission, &CpuBackend, |_, wire| {
            expected.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
            Ok(())
        })?;
    assert_eq!(expected.len(), 2);
    let mut wrong = request.clone();
    wrong.expected_output.clear();
    let mut expected = expected.into_iter();
    request.with_release_stream(admission, 16, |block, proving| {
        block.prove_with_backend_markers(
            admission,
            proving,
            "stream",
            "advice",
            "strict_release_cuda_stream",
            |_, wire| {
                let (proof, certificate) = expected.next().ok_or("unexpected chunk")?;
                assert_eq!(wire.proof, proof.as_slice());
                assert_eq!(wire.certificate, certificate.as_deref());
                Ok(())
            },
            |_| Ok(()),
        )
    })?;
    assert!(expected.next().is_none());

    let mut prefix = Vec::new();
    let mut failed = false;
    let result = wrong.with_release_stream(admission, 16, |block, proving| {
        block.prove_with_backend_markers(
            admission,
            proving,
            "stream",
            "wrong_output",
            "strict_release_cuda_stream",
            |timing, wire| {
                prefix.push((timing.index, wire.certificate.is_some()));
                Ok(())
            },
            |row| {
                if row["kind"] == "runner_failure" {
                    assert_eq!(row["cut"], 1);
                    assert_eq!(row["published_chunks"], 1);
                    assert_eq!(row["released"].as_bool(), Some(false));
                    failed = true;
                }
                assert_ne!(row["kind"], "exclusive_summary");
                Ok(())
            },
        )
    });
    let Err(error) = result else {
        return Err("accepted unexpected terminal output".into());
    };
    let error = error.downcast::<ReleaseStreamError>()?;
    assert_eq!(
        error.source.to_string(),
        "trace public I/O differs from statement"
    );
    assert_eq!(error.published, 1);
    assert_eq!(prefix, [(0, false)]);
    assert!(failed);
    Ok(())
}

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(super) fn check_seam_with_late_plan(
    request: ProgramRequest<'_>,
    admission: &Admission,
) -> PipelineResult<()> {
    struct ResetHold(bool);
    impl Drop for ResetHold {
        fn drop(&mut self) {
            HOLD_PLAN_UNTIL_ASSEMBLE.set(self.0);
        }
    }
    let _reset = ResetHold(HOLD_PLAN_UNTIL_ASSEMBLE.replace(true));
    check_seam(request, admission)
}

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
type ExecutionCheck = fn(&[ProofExecution]);

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
thread_local! {
    pub(crate) static CHECK_EXECUTIONS: Cell<Option<ExecutionCheck>> = const { Cell::new(None) };
    static HOLD_PLAN_UNTIL_ASSEMBLE: Cell<bool> = const { Cell::new(false) };
}

/// Typed refusal for strict release CUDA chunk proving before or after device execution.
#[derive(Debug, PartialEq, Eq)]
pub enum CudaChunkError {
    UnsupportedSource(&'static str),
    Incomplete {
        expected_chunks: usize,
        generation: u64,
        published: bool,
        work: MemoryWork,
        fallbacks: MemoryWork,
    },
}

impl Display for CudaChunkError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::UnsupportedSource(source) => {
                write!(f, "strict CUDA chunk proving does not support {source}")
            }
            Self::Incomplete {
                expected_chunks,
                generation,
                published,
                work,
                fallbacks,
            } => write!(
                f,
                "incomplete strict CUDA chunk stream: expected {expected_chunks} chunks, \
                 generation {generation}, published {published}, work {work:?}, \
                 fallbacks {fallbacks:?}"
            ),
        }
    }
}

impl Error for CudaChunkError {}

/// Re-admits the caller's base descriptor under `DescriptorPolicy::release()`
/// so strict CUDA chunk planning checks certification before scouting or device setup.
fn strict_release_admission(
    admission: &Admission,
    configuration: Configuration,
) -> PipelineResult<Admission> {
    strict_release_configuration_capability(configuration)?;
    let row = admission
        .continuation_advice_row(configuration)
        .ok_or(CudaError::Configuration { configuration })?;
    Ok(Admission::admit(
        DescriptorPolicy::release(),
        &row.encode(),
    )?)
}

/// Checks source, configuration, and release-policy preconditions before guest build or CUDA setup.
fn validate_request(
    request: &ProgramRequest<'_>,
    purpose: &StreamPurpose<'_>,
    admission: &Admission,
) -> PipelineResult<Admission> {
    if request.replay_cuts.is_some() {
        return Err(CudaChunkError::UnsupportedSource("replay cuts").into());
    }
    if matches!(purpose, StreamPurpose::Profiled(_)) {
        return Err(CudaChunkError::UnsupportedSource("profiled streams").into());
    }
    let continuation = admission.policy().continuation;
    if matches!(purpose, StreamPurpose::Recursive) {
        check_chunks(request.chunk_cap as usize)?;
        if continuation == ContinuationPolicy::RequireCertified {
            return Err(AdmissionError::ContinuationNotCertified.into());
        }
    }
    if !continuation.allows_horizon(request.chunk_cap) {
        return Err(match continuation {
            ContinuationPolicy::Experimental { chunk_cap: limit } => {
                AdmissionError::ChunkCapExceeded {
                    cap: request.chunk_cap,
                    limit,
                }
            }
            ContinuationPolicy::RequireCertified => AdmissionError::ContinuationNotCertified,
        }
        .into());
    }
    strict_release_admission(admission, request.configuration)
}

/// Streams, plans, and proves every chunk in one pass on CUDA `ordinal`,
/// verifying strict completion with zero fallbacks on each cut, releasing the
/// chunk session and oracle storage before emitting `StreamEvent::Released`,
/// and returning the idle [`CudaBackend`] so node proving can replan it.
pub(crate) fn run_strict_release_stream_with_counters<S>(
    ordinal: usize,
    request: ProgramRequest<'_>,
    admission: &Admission,
    purpose: StreamPurpose<'_>,
    counters: Option<&BaseCounters>,
    setup: impl FnOnce() -> PipelineResult<S>,
    mut publish: impl FnMut(&mut S, StreamEvent<'_>) -> PipelineResult<()>,
) -> PipelineResult<(S, CudaBackend)> {
    if ordinal != 0 {
        return Err(CudaChunkError::UnsupportedSource("non-zero CUDA ordinals").into());
    }
    let release_admission = validate_request(&request, &purpose, admission)?;
    let mut saw_released = false;
    let (mut state, backend) = run_fresh_release_stream(
        request,
        &release_admission,
        None,
        false,
        counters,
        setup,
        |mut state, request, prepared, planner, session| {
            request.run_stream(
                Some(prepared),
                &release_admission,
                (session.oracles(), &planner),
                purpose,
                counters,
                |event| match event {
                    StreamEvent::Chunk(chunk) => publish(&mut state, StreamEvent::Chunk(chunk)),
                    StreamEvent::Released => {
                        saw_released = true;
                        Ok(())
                    }
                },
            )?;
            #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
            if let Some(check) = CHECK_EXECUTIONS.take() {
                check(
                    &planner
                        .executions
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner),
                );
            }
            Ok(state)
        },
    )?;
    let backend = backend.ok_or("strict CUDA stream completed without a reusable backend")?;
    if saw_released {
        if let Err(error) = publish(&mut state, StreamEvent::Released) {
            let _ = backend.finish_idle();
            return Err(error);
        }
    }
    Ok((state, backend))
}

#[cfg(test)]
mod tests {
    use super::{finish_fresh_release_stream, scheduler, with_cut_coordinator, StreamResult, Task};
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        },
        thread,
    };

    // keep: (a) fresh release stream surfaces prebuild, scout, key-prep, and warmup panics
    #[test]
    #[expect(clippy::panic, reason = "test injects scoped worker panics")]
    fn fresh_release_stream_reports_worker_panics() {
        let prebuilt_err = finish_fresh_release_stream(
            Ok(7_usize),
            Ok(None),
            Err("scout prebuild thread panicked"),
        );
        assert_eq!(
            prebuilt_err.err().map(|err| err.to_string()).as_deref(),
            Some("scout prebuild thread panicked")
        );

        let key_prep_err = finish_fresh_release_stream(
            Ok(7_usize),
            Ok(Some("native key-prep thread panicked")),
            Ok(()),
        );
        assert_eq!(
            key_prep_err.err().map(|err| err.to_string()).as_deref(),
            Some("native key-prep thread panicked")
        );

        let loader_err =
            finish_fresh_release_stream(Ok(7_usize), Ok(Some("native loader panicked")), Ok(()));
        assert_eq!(
            loader_err.err().map(|err| err.to_string()).as_deref(),
            Some("native loader panicked")
        );

        let dedup_err = finish_fresh_release_stream(
            Err::<usize, _>("native loader panicked".into()),
            Ok(Some("native loader panicked")),
            Ok(()),
        );
        assert_eq!(
            dedup_err.err().map(|err| err.to_string()).as_deref(),
            Some("native loader panicked")
        );

        let scout_join = thread::spawn(|| -> Option<&'static str> {
            panic!("injected scout panic");
        })
        .join();
        let scout_err = finish_fresh_release_stream(Ok(7_usize), scout_join, Ok(()));
        assert_eq!(
            scout_err.err().map(|err| err.to_string()).as_deref(),
            Some("block scout thread panicked")
        );
    }

    // keep: (b) a reservation panic must return to session cleanup after the driver exits
    #[test]
    #[expect(clippy::panic, reason = "inject a cut coordinator panic")]
    fn cut_coordinator_panic_preserves_driver_error() {
        let result = with_cut_coordinator(
            || panic!("failed to reserve cut"),
            || Err::<(), _>("missing cut".into()),
        );
        assert_eq!(
            result.err().map(|error| error.to_string()).as_deref(),
            Some("missing cut; cut coordinator panicked")
        );
    }

    // keep: (b) scoped pair joins its background worker before converting panics into errors
    #[test]
    #[expect(clippy::panic, reason = "regression test injects worker panics")]
    fn scoped_pair_converts_panics_after_worker_cleanup() {
        let barrier = Barrier::new(2);
        let worker_finished = AtomicBool::new(false);
        let result = scheduler::join(
            (Task::Layout, "bg panicked", || {
                let _ = barrier.wait();
                worker_finished.store(true, Ordering::Release);
                Ok(())
            }),
            (Task::Decode, "fg panicked", || -> StreamResult<()> {
                let _ = barrier.wait();
                panic!("injected foreground panic");
            }),
        );
        assert!(worker_finished.load(Ordering::Acquire));
        assert_eq!(
            result.err().map(|error| error.to_string()).as_deref(),
            Some("fg panicked")
        );

        let both = scheduler::join(
            (Task::Layout, "bg panicked", || -> StreamResult<()> {
                panic!("injected background panic")
            }),
            (Task::Decode, "fg panicked", || -> StreamResult<()> {
                panic!("injected foreground panic")
            }),
        );
        assert_eq!(
            both.err().map(|error| error.to_string()).as_deref(),
            Some("bg panicked")
        );
    }
}
