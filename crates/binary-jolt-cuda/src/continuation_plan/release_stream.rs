//! Strict release continuation stream planning for mask-63
//! (`Configuration::ALL_ON.with(Addon::Xbigint)`) and the strict release ladder
//! (`17 -> 19 -> 51 -> 63`) under `DescriptorPolicy::release()`, returning a
//! direct device [`CudaSession`] with zero CPU fallback.

use std::{
    error::Error,
    mem, slice,
    sync::{Arc, Mutex, PoisonError},
    thread::{Builder, JoinHandle},
};

#[cfg(feature = "cuda")]
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::Configuration;
#[cfg(feature = "cuda")]
use binary_jolt_prover::continuation::{CompactIngressSource, PrecomputedExpandInput};
use binary_jolt_prover::{continuation::AssembledChunk, prover::ProverPreprocessing};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DescriptorDigest},
        DescriptorPolicy,
    },
    advice::AdviceRegion,
    commitment::StaticGeometry,
    continuation::Role,
    key::ProgramKey,
    proof,
    statement::FamilyDescriptor,
    whir::{params::ParameterSet, WhirBits},
    HashSuite,
};

use super::{trace_commits, AdvisedCut};
#[cfg(feature = "cuda")]
use crate::device::{
    whir::{PendingIngress, ReduceGate, StageAbort, StagedIngressTarget},
    DeviceInner,
};
use crate::{
    backend::continuation::finish_snapshot_contexts,
    capability::{strict_release_configuration_capability, RELEASE_CONFIGURATION},
    device::{
        device_free_bytes, whir, ArenaPlan, CudaFault, DeviceHandles, ExpandCapacity,
        StreamArtifacts, StreamInputs, ALIGN, DEVICE_BYTES,
    },
    fits, virtual_operand_capability, CapabilityMiss, ContinuationPlanError, CudaBackend,
    CudaSession, GpuError, Refusal, Shape,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkingLifetime {
    Chunks,
    ThroughNodes,
}

// Headroom below DEVICE_BYTES for CUDA context, modules, streams, and graphs (~701 MiB on 5090).
const STREAM_WORKING_HEADROOM: u64 = 1536 << 20;
// Former headroom ceiling for mid-block growth so no streamed block that fit on main is refused.
const STREAM_GROWTH_HEADROOM: u64 = 1 << 30;
// Free VRAM kept below live cudaMemGetInfo after snapshot pre-allocation.
const STREAM_FREE_RESERVE: u64 = 512 << 20;

fn aligned_cap(budget_cap: u64, device_free: Option<u64>) -> u64 {
    let cap = device_free.map_or(budget_cap, |free| {
        budget_cap.min(free.saturating_sub(STREAM_FREE_RESERVE))
    });
    cap - (cap % ALIGN)
}

pub(crate) fn working_envelope_bytes(
    plan_bytes: u64,
    oracle_bytes: u64,
    has_output: bool,
    device_free: Option<u64>,
) -> u64 {
    if !has_output {
        return plan_bytes;
    }
    let budget_cap = (DEVICE_BYTES - STREAM_WORKING_HEADROOM).saturating_sub(oracle_bytes);
    let cap_aligned = aligned_cap(budget_cap, device_free);
    let target = plan_bytes.saturating_add((plan_bytes / 10).clamp(1536 << 20, 2 << 30));
    let target_aligned = target
        .checked_next_multiple_of(ALIGN)
        .unwrap_or(cap_aligned);
    target_aligned.min(cap_aligned).max(plan_bytes)
}

pub(crate) fn working_growth_cap_bytes(
    oracle_bytes: u64,
    current_capacity: u64,
    device_free: Option<u64>,
) -> u64 {
    let budget_cap = (DEVICE_BYTES - STREAM_GROWTH_HEADROOM).saturating_sub(oracle_bytes);
    let available_free = device_free.map(|free| free.saturating_add(current_capacity));
    aligned_cap(budget_cap, available_free)
}

// Excludes index, role, and snapshot, which are validated per cut without changing the working layout.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CutPlanKey {
    program: [u8; 32],
    descriptor: DescriptorDigest,
    suite: HashSuite,
    configuration: Configuration,
    geometry: StaticGeometry,
    bytecode_rows: usize,
    log_t: u8,
    oracle_bytes: u64,
    families: FamilyDescriptor,
}

#[derive(Debug)]
pub(crate) struct CompiledCut {
    pub(crate) shape: Shape,
    pub(crate) arena: ArenaPlan,
    #[cfg(feature = "cuda")]
    rects: Vec<Rect>,
    #[cfg(feature = "cuda")]
    stage_expand: bool,
}

#[derive(Debug, Default)]
pub(crate) struct CutPlanCache {
    entries: Vec<(CutPlanKey, Arc<CompiledCut>)>,
    artifacts: StreamArtifacts,
}

impl CutPlanCache {
    pub(crate) fn plan_working(
        &mut self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        log_t: u8,
        index: usize,
        role: Role,
        cut: &AdvisedCut,
        oracle_bytes: u64,
    ) -> Result<Arc<CompiledCut>, Box<dyn Error>> {
        let key = validated_key(preprocessing)?;
        validate_cut(log_t, preprocessing, key, index, role, cut)?;
        let verifier = preprocessing.verifier();
        let configuration = preprocessing.bytecode().configuration();
        let plan_key = CutPlanKey {
            program: *verifier.program().binding_digest(),
            descriptor: key.descriptor_digest(),
            suite: verifier.hash_suite(),
            configuration,
            geometry: key.metadata().geometry,
            bytecode_rows: preprocessing.bytecode().rows().len(),
            log_t,
            oracle_bytes,
            families: cut.families.clone(),
        };
        if let Some((_, compiled)) = self.entries.iter().find(|(entry, _)| *entry == plan_key) {
            return Ok(Arc::clone(compiled));
        }
        let compiled = Arc::new(compile_working(
            log_t,
            preprocessing,
            key,
            cut,
            oracle_bytes,
            &mut self.artifacts,
        )?);
        self.entries.push((plan_key, Arc::clone(&compiled)));
        Ok(compiled)
    }
}

fn validated_key(
    preprocessing: &ProverPreprocessing<WhirBits>,
) -> Result<&ProgramKey<WhirBits>, Box<dyn Error>> {
    check_program(preprocessing)?;
    preprocessing
        .verifier()
        .key()
        .map(Arc::as_ref)
        .ok_or_else(|| CapabilityMiss::Continuation.into())
}

fn check_program(preprocessing: &ProverPreprocessing<WhirBits>) -> Result<(), Box<dyn Error>> {
    let verifier = preprocessing.verifier();
    let configuration = preprocessing.bytecode().configuration();
    strict_release_configuration_capability(configuration)?;
    if *verifier.admission().policy() != DescriptorPolicy::release() {
        return Err(CapabilityMiss::Configuration { configuration }.into());
    }
    if configuration == RELEASE_CONFIGURATION {
        let expected = rows::scoped_eth_block_for(RELEASE_CONFIGURATION, verifier.hash_suite())?;
        if verifier.registration()? != Some(&expected) {
            return Err(CapabilityMiss::Configuration { configuration }.into());
        }
    }
    Ok(())
}

fn validate_cut(
    log_t: u8,
    preprocessing: &ProverPreprocessing<WhirBits>,
    key: &ProgramKey<WhirBits>,
    index: usize,
    role: Role,
    cut: &AdvisedCut,
) -> Result<(), Box<dyn Error>> {
    let verifier = preprocessing.verifier();
    let configuration = preprocessing.bytecode().configuration();
    if cut.families.layout().configuration() != configuration
        || cut.families.log_T() != usize::from(log_t)
        || cut.families.registration_digest() != Some(key.descriptor_digest())
        || cut.families.layout().log_K_bytecode() != key.metadata().geometry.log_K_bytecode()
        || role.has_input() != (index != 0)
        || cut.snapshot.is_some() != role.has_output()
    {
        return Err(ContinuationPlanError::CutGeometry { index }.into());
    }
    proof::check_staged_frontend(verifier.program().shape(), &cut.families, role)?;
    Ok(())
}

fn compile_working(
    log_t: u8,
    preprocessing: &ProverPreprocessing<WhirBits>,
    key: &ProgramKey<WhirBits>,
    cut: &AdvisedCut,
    oracle_bytes: u64,
    artifacts: &mut StreamArtifacts,
) -> Result<CompiledCut, Box<dyn Error>> {
    let verifier = preprocessing.verifier();
    let configuration = preprocessing.bytecode().configuration();
    let commits = trace_commits(
        slice::from_ref(cut),
        key.metadata().geometry,
        ParameterSet::default(),
        verifier.hash_suite(),
    )?;
    let sheet_bits = cut
        .log_rows()
        .checked_sub(usize::from(log_t))
        .ok_or(CapabilityMiss::Continuation)?;
    let sheets = 1_u32
        .checked_shl(u32::try_from(sheet_bits)?)
        .ok_or(CapabilityMiss::Continuation)?;
    let mut shape = Shape::new(u32::from(log_t), sheets, Vec::new());
    shape.commit_shapes_with_artifacts(&commits, Some(artifacts))?;
    shape.external_oracles(oracle_bytes);
    let cut_families = [&cut.families];
    let capacity = ExpandCapacity::for_stream_descriptors(
        u32::from(log_t),
        configuration.zicclsm(),
        preprocessing.bytecode().rows().len(),
        &cut_families,
    );
    shape.outer(1 << log_t.saturating_sub(12).max(6))?;
    shape.declare_strict_release_stream(
        &cut_families,
        preprocessing.bytecode(),
        *verifier.program().binding_digest(),
        Some(key.descriptor_digest()),
        verifier.hash_suite(),
        configuration,
        artifacts,
    )?;
    shape.expand(capacity)?;
    shape.memory_image(key.metadata().geometry.log_image_words())?;
    let arena = fits(&shape)?;
    if commits.iter().any(|commit| !whir::admits(&arena, commit)) {
        return Err(CapabilityMiss::Continuation.into());
    }
    Ok(CompiledCut {
        #[cfg(feature = "cuda")]
        stage_expand: shape.commit_expand_layout(&cut.families, true).is_some(),
        shape,
        arena,
        #[cfg(feature = "cuda")]
        rects: cut.families.placement().rects().to_vec(),
    })
}

/// Request-local advice and seam storage, independent of the working trace.
pub struct ReleaseOracles {
    shape: Shape,
    backend: CudaBackend,
    max_log_words: u8,
}

impl ReleaseOracles {
    pub fn new(
        preprocessing: &ProverPreprocessing<WhirBits>,
        advice: AdviceRegion,
        max_log_words: u8,
    ) -> Result<Self, Box<dyn Error>> {
        check_program(preprocessing)?;
        let shape = Shape::release_oracles(preprocessing, advice)?;
        let backend = CudaBackend::new(0, &shape)?;
        Ok(Self {
            shape,
            backend,
            max_log_words,
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn session(&self) -> Result<CudaSession<'_>, GpuError> {
        self.backend.session(&self.shape)
    }

    pub fn stream(&self, handles: DeviceHandles) -> Result<ReleaseStream<'_>, GpuError> {
        Ok(ReleaseStream {
            lifetime: WorkingLifetime::ThroughNodes,
            pending_release: BackgroundTask::default(),
            snapshot_init: BackgroundTask::default(),
            #[cfg(feature = "cuda")]
            staging: IngressStagingSlot::default(),
            working: Mutex::new(WorkingArena::Handles(handles)),
            plans: Mutex::default(),
            oracles: self.backend.session(&self.shape)?,
            oracle_bytes: self.backend.arena_bytes(),
            max_log_words: self.max_log_words,
        })
    }

    /// Consumes the oracle storage and verifies that no `ProofContext` clone
    /// survived past stream teardown and that the oracle device drained cleanly.
    pub fn finish(self) -> Result<(), GpuError> {
        self.backend.finish_idle()
    }
}

#[cfg(feature = "cuda")]
struct ActiveArena {
    chunk: usize,
    device: Arc<DeviceInner>,
    plan_bytes: u64,
    open_high_water: u64,
    gate: Arc<ReduceGate>,
    prior_expand: Option<Arc<ReduceGate>>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct StagingState {
    active: Option<ActiveArena>,
    pending: Option<Result<PendingIngress, StageAbort>>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct IngressStagingSlot(Mutex<StagingState>);

#[cfg(feature = "cuda")]
impl IngressStagingSlot {
    fn install_active(&self, active: ActiveArena) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(prev) = state.active.replace(active) {
            prev.gate.cancel();
            if let Some(expand) = prev.prior_expand {
                expand.cancel();
            }
        }
    }

    fn finish_active(&self, ok: bool) -> Option<Result<PendingIngress, StageAbort>> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(active) = state.active.take() {
            if ok {
                active.gate.mark_uncontended();
                active.gate.cancel_if_waiting();
                if let Some(expand) = active.prior_expand {
                    expand.cancel_if_waiting();
                }
            } else {
                active.gate.cancel();
                if let Some(expand) = active.prior_expand {
                    expand.cancel();
                }
            }
        }
        if ok {
            None
        } else {
            state.pending.take()
        }
    }

    fn take_pending(&self, cancel_active: bool) -> Option<Result<PendingIngress, StageAbort>> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if cancel_active {
            if let Some(active) = state.active.take() {
                active.gate.cancel();
                if let Some(expand) = active.prior_expand {
                    expand.cancel();
                }
            }
        }
        state.pending.take()
    }

    fn spawn_if_matching(
        &self,
        cut: &WorkingCut,
        source: CompactIngressSource,
        expand: Option<Arc<PrecomputedExpandInput>>,
    ) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if state.pending.is_some() {
            return;
        }
        let Some(active) = state.active.as_ref() else {
            return;
        };
        if active.chunk.checked_add(1) != Some(cut.index) {
            return;
        }
        let capacity = active.device.arena_capacity() as u64;
        let required = cut.compiled.arena.bytes();
        if required > capacity {
            let limit = working_growth_cap_bytes(cut.oracle_bytes, capacity, device_free_bytes(0));
            if required <= limit {
                // Only the unmapped suffix changes. The active cut and all
                // previously issued transfers retain their addresses.
                if let Err(error) = active.device.extend_stream(required as usize) {
                    active.device.record_fault(error);
                    return;
                }
            }
        }
        let rects = if source.has_family() {
            cut.compiled.rects.clone()
        } else {
            Vec::new()
        };
        let target = StagedIngressTarget {
            chunk: cut.index,
            device: Arc::clone(&active.device),
            plan_bytes: active.plan_bytes,
            open_high_water: active.open_high_water,
            gate: Arc::clone(&active.gate),
            prior_expand: active.prior_expand.clone(),
        };
        state.pending = whir::spawn_staged_ingress(
            target,
            source,
            expand,
            rects,
            cut.compiled.arena.upload_bytes(),
        );
    }
}

#[cfg(feature = "cuda")]
impl Drop for IngressStagingSlot {
    fn drop(&mut self) {
        drop(self.take_pending(true));
    }
}

#[cfg(feature = "cuda")]
struct ActiveArenaGuard<'a> {
    slot: &'a IngressStagingSlot,
    ok: bool,
}

#[cfg(feature = "cuda")]
impl<'a> ActiveArenaGuard<'a> {
    fn new(slot: &'a IngressStagingSlot, active: ActiveArena) -> Self {
        slot.install_active(active);
        Self { slot, ok: false }
    }

    fn mark_ok(&mut self) {
        self.ok = true;
    }
}

#[cfg(feature = "cuda")]
impl Drop for ActiveArenaGuard<'_> {
    fn drop(&mut self) {
        drop(self.slot.finish_active(self.ok));
    }
}

#[derive(Default)]
struct BackgroundTaskState {
    handle: Option<JoinHandle<Result<(), GpuError>>>,
    first_error: Option<GpuError>,
}

#[derive(Default)]
struct BackgroundTask(Mutex<BackgroundTaskState>);

impl BackgroundTask {
    fn spawn<F>(&self, thread_name: &str, panic_call: &'static str, work: F)
    where
        F: FnOnce() -> Result<(), GpuError> + Send + 'static,
    {
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let fallback = Arc::new(Mutex::new(Some(work)));
        let slot = Arc::clone(&fallback);
        let task = move || {
            let Some(work) = slot.lock().unwrap_or_else(PoisonError::into_inner).take() else {
                return Ok(());
            };
            tracing::dispatcher::with_default(&dispatch, work)
        };
        if let Ok(handle) = Builder::new().name(thread_name.into()).spawn(task) {
            let prev = self
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .handle
                .replace(handle);
            if let Some(prev) = prev {
                if let Err(error) = Self::join_handle(prev, panic_call) {
                    self.record_error(error);
                }
            }
        } else {
            let work = fallback
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(work) = work {
                if let Err(error) = work() {
                    self.record_error(error);
                }
            }
        }
    }

    fn record_error(&self, error: GpuError) {
        let _ = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .first_error
            .get_or_insert(error);
    }

    fn join_handle(
        handle: JoinHandle<Result<(), GpuError>>,
        panic_call: &'static str,
    ) -> Result<(), GpuError> {
        match handle.join() {
            Ok(result) => result,
            Err(_) => Err(GpuError::Device(CudaFault {
                call: panic_call,
                code: -1,
                name: "stream worker panicked".to_owned(),
            })),
        }
    }

    fn join(&self, panic_call: &'static str) -> Result<(), GpuError> {
        let state = mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner));
        let mut first_error = state.first_error;
        if let Some(handle) = state.handle {
            if let Err(error) = Self::join_handle(handle, panic_call) {
                let _ = first_error.get_or_insert(error);
            }
        }
        match first_error {
            None => Ok(()),
            Some(error) => Err(error),
        }
    }

    fn finish(self, panic_call: &'static str) -> Result<(), GpuError> {
        self.join(panic_call)
    }
}

impl Drop for BackgroundTask {
    fn drop(&mut self) {
        if let Some(handle) = self
            .0
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .handle
            .take()
        {
            let _ = handle.join();
        }
    }
}

pub struct ReleaseStream<'a> {
    lifetime: WorkingLifetime,
    // Join background teardown and snapshot-init workers before dropping
    // `staging`, `working`, or `oracles`.
    pending_release: BackgroundTask,
    snapshot_init: BackgroundTask,
    #[cfg(feature = "cuda")]
    staging: IngressStagingSlot,
    working: Mutex<WorkingArena>,
    plans: Mutex<CutPlanCache>,
    oracles: CudaSession<'a>,
    oracle_bytes: u64,
    max_log_words: u8,
}

enum WorkingArena {
    Handles(DeviceHandles),
    Parked(CudaBackend),
    Closed(Option<GpuError>),
}

impl WorkingArena {
    fn record_fault(&mut self, error: &GpuError) {
        if !matches!(self, Self::Closed(Some(_))) {
            *self = Self::Closed(Some(error.clone()));
        }
    }

    fn close_live(&mut self, live: LiveWorking) -> Result<(), GpuError> {
        if let Err(error) = live.close() {
            self.record_fault(&error);
            return Err(error);
        }
        Ok(())
    }
}

enum LiveWorking {
    Handles(DeviceHandles),
    Parked(CudaBackend),
}

impl LiveWorking {
    fn close(self) -> Result<(), GpuError> {
        match self {
            Self::Handles(handles) => {
                drop(handles);
                Ok(())
            }
            Self::Parked(backend) => backend.finish_idle(),
        }
    }
}

pub struct WorkingCut {
    index: usize,
    role: Role,
    compiled: Arc<CompiledCut>,
    oracle_bytes: u64,
    inputs: Option<Arc<StreamInputs>>,
}

impl WorkingCut {
    /// Install single-pass replay inputs emitted during `trace.expand`.
    /// Returns `false` if a scout input was missing or rejected so the caller
    /// skips background ingress staging before commit surfaces the typed error.
    pub fn prepare_expansion(&self, chunk: &AssembledChunk) -> bool {
        let (Some(inputs), Some(layout)) = (&self.inputs, self.compiled.shape.expand_layout())
        else {
            return true;
        };
        inputs
            .install_scout_chunk(layout, self.compiled.arena.upload_bytes(), chunk)
            .is_ok()
    }
}

impl ReleaseStream<'_> {
    /// Release the working arena when no node prover needs it after the stream.
    #[must_use]
    pub fn release_after_chunks(mut self) -> Self {
        self.lifetime = WorkingLifetime::Chunks;
        self
    }

    pub fn oracles(&self) -> &CudaSession<'_> {
        &self.oracles
    }

    /// Releases the rotating snapshot arenas (and the parked working arena on
    /// flat runs) sequentially on one background thread after the stream and
    /// certificate worker drop, overlapping CUDA cleanup with final publication
    /// and join without concurrent driver-lock contention.
    pub fn begin_async_release(&self) {
        if let Err(error) = self.snapshot_init.join("cudaSnapshotInit") {
            self.pending_release.record_error(error);
        }
        #[cfg(feature = "cuda")]
        drop(self.staging.take_pending(true));
        let working_backend = if self.lifetime == WorkingLifetime::Chunks {
            let mut working = self.working.lock().unwrap_or_else(PoisonError::into_inner);
            if matches!(&*working, WorkingArena::Parked(_)) {
                match mem::replace(&mut *working, WorkingArena::Closed(None)) {
                    WorkingArena::Parked(backend) => Some(backend),
                    other => {
                        *working = other;
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        self.oracles.clear_early_prebuild();
        let snapshot_contexts = self.oracles.snapshots().take_rotating_contexts();
        if working_backend.is_some() || !snapshot_contexts.is_empty() {
            self.pending_release
                .spawn("cuda-stream-teardown", "cudaStreamTeardown", move || {
                    let mut first_error = None;
                    if let Some(backend) = working_backend {
                        let result = tracing::info_span!(
                            "continuation.cuda.release_async",
                            part = "working"
                        )
                        .in_scope(|| backend.finish_idle());
                        if let Err(error) = result {
                            let _ = first_error.get_or_insert(error);
                        }
                    }
                    if !snapshot_contexts.is_empty() {
                        let result = tracing::info_span!(
                            "continuation.cuda.release_async",
                            part = "snapshots"
                        )
                        .in_scope(|| finish_snapshot_contexts(snapshot_contexts));
                        if let Err(error) = result {
                            let _ = first_error.get_or_insert(error);
                        }
                    }
                    match first_error {
                        None => Ok(()),
                        Some(error) => Err(error),
                    }
                });
        }
    }

    /// Releases the request-local oracle session and returns any healthy idle
    /// working backend so callers can reuse it or close it explicitly.
    pub fn finish(self) -> Result<Option<CudaBackend>, GpuError> {
        let Self {
            pending_release,
            snapshot_init,
            #[cfg(feature = "cuda")]
            staging,
            working,
            oracles,
            ..
        } = self;
        #[cfg(feature = "cuda")]
        drop(staging);
        oracles.clear_early_prebuild();
        let mut first_error = snapshot_init.finish("cudaSnapshotInit").err();
        if let Err(error) = pending_release.finish("cudaStreamTeardown") {
            let _ = first_error.get_or_insert(error);
        }
        let (mut parked, working_error) =
            match working.into_inner().unwrap_or_else(PoisonError::into_inner) {
                WorkingArena::Handles(handles) => {
                    drop(handles);
                    (None, None)
                }
                WorkingArena::Parked(backend) => (Some(backend), None),
                WorkingArena::Closed(error) => (None, error),
            };
        if let Some(error) = working_error {
            let _ = first_error.get_or_insert(error);
        }
        let snapshots = oracles.snapshots();
        drop(oracles);
        if let Err(error) = snapshots.finish_checked() {
            let _ = first_error.get_or_insert(error);
        }
        drop(snapshots);
        if let Some(error) = first_error {
            if let Some(backend) = parked.take() {
                let _ = backend.finish_idle();
            }
            return Err(error);
        }
        Ok(parked)
    }

    fn oracle_budget(&self, role: Role) -> Result<u64, GpuError> {
        let (snapshots, init) = self
            .oracles
            .snapshots()
            .begin_stream_slots(role, self.max_log_words)?;
        if let Some(init) = init {
            self.snapshot_init
                .spawn("cuda-snapshot-init", "cudaSnapshotInit", move || init.run());
        }
        self.oracle_bytes
            .checked_add(snapshots)
            .ok_or_else(|| Refusal::Overflow.into())
    }

    fn checked_oracle_budget(&self, role: Role, cut: &AdvisedCut) -> Result<u64, Box<dyn Error>> {
        virtual_operand_capability(&cut.families)?;
        if let Some(words) = cut.snapshot.filter(|&n| n > self.max_log_words) {
            return Err(format!(
                "snapshot exponent {words} exceeds the streaming limit {}",
                self.max_log_words
            )
            .into());
        }
        self.oracle_budget(role).map_err(Into::into)
    }

    /// Start allocation for the first seam before cut planning and assembly diverge.
    pub fn prepare_snapshot_slots(
        &self,
        role: Role,
        cut: &AdvisedCut,
    ) -> Result<(), Box<dyn Error>> {
        let _ = self.checked_oracle_budget(role, cut)?;
        Ok(())
    }

    pub fn plan_cut(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        log_t: u8,
        index: usize,
        role: Role,
        cut: &AdvisedCut,
    ) -> Result<WorkingCut, Box<dyn Error>> {
        let oracle_bytes = self.checked_oracle_budget(role, cut)?;
        let compiled = self
            .plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .plan_working(preprocessing, log_t, index, role, cut, oracle_bytes)?;
        let inputs = self.oracles.working_inputs(&compiled.shape);
        let _ = self.oracles.early_prebuild_slot();
        Ok(WorkingCut {
            index,
            role,
            compiled,
            oracle_bytes,
            inputs,
        })
    }

    /// Packs and DMAs `chunk`'s compact ingress into the dead tail of the
    /// preceding cut's working arena while that cut finishes on the device.
    pub fn prepare_ingress(&self, cut: &WorkingCut, chunk: &AssembledChunk) {
        let _ = (cut, chunk);
        #[cfg(feature = "cuda")]
        {
            if cut.index == 0 {
                return;
            }
            if let Some(source) = chunk.compact_ingress_source() {
                self.staging.spawn_if_matching(
                    cut,
                    source,
                    chunk
                        .precomputed_expand_input()
                        .filter(|_| cut.compiled.stage_expand && cut.inputs.is_some())
                        .cloned(),
                );
            }
        }
    }

    /// Retain the working allocation only after a successful seal and session teardown.
    /// The inner result belongs to the sealer.
    pub fn with_cut<T, E>(
        &self,
        cut: WorkingCut,
        preprocessing: &ProverPreprocessing<WhirBits>,
        seal: impl FnOnce(&CudaSession<'_>) -> Result<T, E>,
    ) -> Result<Result<T, E>, Box<dyn Error + Send + Sync>> {
        let setup = tracing::info_span!("continuation.cut.setup", chunk = cut.index).entered();
        self.snapshot_init.join("cudaSnapshotInit")?;
        let mut working = self
            .working
            .try_lock()
            .map_err(|_| GpuError::Busy { ordinal: 0 })?;
        let live = match mem::replace(&mut *working, WorkingArena::Closed(None)) {
            WorkingArena::Handles(handles) => LiveWorking::Handles(handles),
            WorkingArena::Parked(backend) => LiveWorking::Parked(backend),
            WorkingArena::Closed(Some(error)) => {
                *working = WorkingArena::Closed(Some(error.clone()));
                return Err(error.into());
            }
            WorkingArena::Closed(None) => {
                return Err(ContinuationPlanError::StreamCut {
                    index: cut.index,
                    reason: "release stream is closed".to_owned(),
                }
                .into());
            }
        };
        #[cfg(feature = "cuda")]
        let staged = match self
            .staging
            .take_pending(false)
            .map(|pending| pending?.join())
            .transpose()
        {
            Ok(staged) => staged,
            Err(error) => {
                working.close_live(live)?;
                return Err(error.into());
            }
        };
        let oracle_budget = match self.oracle_budget(cut.role) {
            Ok(budget) => budget,
            Err(error) => {
                working.close_live(live)?;
                return Err(error.into());
            }
        };
        if cut.oracle_bytes != oracle_budget {
            working.close_live(live)?;
            return Err(CapabilityMiss::Continuation.into());
        }
        let backend = match live {
            LiveWorking::Parked(mut backend) => {
                let capacity = backend.arena_capacity();
                let max_capacity = if cut.compiled.arena.bytes() > capacity {
                    working_growth_cap_bytes(cut.oracle_bytes, capacity, device_free_bytes(0))
                } else {
                    capacity
                };
                backend
                    .replan_in_place(
                        &cut.compiled.shape,
                        cut.compiled.arena.clone(),
                        max_capacity,
                    )
                    .map(|()| backend)
            }
            LiveWorking::Handles(handles) => {
                let envelope = working_envelope_bytes(
                    cut.compiled.arena.bytes(),
                    cut.oracle_bytes,
                    cut.role.has_output(),
                    device_free_bytes(0),
                );
                CudaBackend::from_handles_with_plan(
                    handles,
                    &cut.compiled.shape,
                    cut.compiled.arena.clone(),
                    envelope,
                )
            }
        }
        .inspect_err(|error| {
            working.record_fault(error);
        })?;
        enum CutRun<T, E> {
            Ran {
                result: Result<T, E>,
                finish: Result<(), GpuError>,
            },
            SessionFault(GpuError),
            StageImage,
        }
        let run = (|| {
            let session = match backend.session_with_oracles(
                &cut.compiled.shape,
                Some(&cut.compiled.arena),
                Some(&self.oracles),
                cut.inputs,
            ) {
                Ok(session) => session,
                Err(error) => return CutRun::SessionFault(error),
            };
            if !session.stage_image(preprocessing) {
                return CutRun::StageImage;
            }
            #[cfg(feature = "cuda")]
            let expand_gate = {
                let expand_gate = (staged.is_some() && cut.role.has_output())
                    .then(|| Arc::new(ReduceGate::new()));
                session.set_staged_ingress(staged, expand_gate.clone());
                expand_gate
            };
            #[cfg(feature = "cuda")]
            let active_guard = if cut.role.has_output() {
                let gate = Arc::new(ReduceGate::new());
                session.set_reduce_gate(Some(Arc::clone(&gate)));
                Some(ActiveArenaGuard::new(
                    &self.staging,
                    ActiveArena {
                        chunk: cut.index,
                        device: session.context().device_inner(),
                        plan_bytes: backend.arena_bytes(),
                        open_high_water: backend.open_high_water(),
                        gate,
                        prior_expand: expand_gate,
                    },
                ))
            } else {
                None
            };
            drop(setup);
            // All non-single roles reserve the same snapshot rotation, even on a smaller cut.
            let capacity = session.context().arena_capacity();
            let arenas = tracing::info_span!(
                "continuation.cut.arenas",
                chunk = cut.index,
                advice_bytes = self.oracle_bytes,
                oracle_budget_bytes = cut.oracle_bytes,
                working_bytes = backend.arena_bytes(),
                working_capacity_bytes = capacity,
                admitted_peak_bytes = cut.oracle_bytes + capacity,
            )
            .entered();
            let result = seal(&session);
            drop(arenas);
            #[cfg(feature = "cuda")]
            if let Some(mut guard) = active_guard {
                if result.is_ok() {
                    guard.mark_ok();
                }
            }
            let _teardown =
                tracing::info_span!("continuation.cut.teardown", chunk = cut.index).entered();
            let context = session.context().clone();
            drop(session);
            CutRun::Ran {
                result,
                finish: context.finish_cut(),
            }
        })();
        match run {
            CutRun::Ran { result, finish } if result.is_ok() && finish.is_ok() => {
                *working = WorkingArena::Parked(backend);
                Ok(result)
            }
            CutRun::Ran { result, finish } => {
                #[cfg(feature = "cuda")]
                drop(self.staging.take_pending(true));
                let released = backend.finish_idle();
                if let Err(error) = finish {
                    working.record_fault(&error);
                    return Err(error.into());
                }
                if let Err(error) = released {
                    working.record_fault(&error);
                    return Err(error.into());
                }
                Ok(result)
            }
            CutRun::SessionFault(error) => {
                #[cfg(feature = "cuda")]
                drop(self.staging.take_pending(true));
                working.record_fault(&error);
                let _ = backend.finish_idle();
                Err(error.into())
            }
            CutRun::StageImage => {
                #[cfg(feature = "cuda")]
                drop(self.staging.take_pending(true));
                if let Err(error) = backend.finish_idle() {
                    working.record_fault(&error);
                    return Err(error.into());
                }
                Err(CapabilityMiss::Stage {
                    stage: "memory.image",
                }
                .into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BackgroundTask;
    use crate::GpuError;

    #[cfg(feature = "cuda")]
    use super::{
        Arc, CompiledCut, DeviceHandles, PendingIngress, ProverPreprocessing, ReduceGate,
        ReleaseOracles, Role, StageAbort, WhirBits, WorkingCut,
    };

    #[cfg(feature = "cuda")]
    impl ReleaseOracles {
        // keep: (b) a failed worker must stop the next cut before its seal can upload rows
        #[expect(
            clippy::unwrap_used,
            reason = "the device fixture checks the exact worker failure"
        )]
        pub(crate) fn check_failed_staging(
            &self,
            pre: &ProverPreprocessing<WhirBits>,
            compiled: &Arc<CompiledCut>,
        ) {
            let stream = self
                .stream(DeviceHandles::for_log_t(0, 14).unwrap())
                .unwrap();
            let cut = |index, role| WorkingCut {
                index,
                role,
                compiled: Arc::clone(compiled),
                oracle_bytes: stream.oracle_bytes,
                inputs: stream.oracles.working_inputs(&compiled.shape),
            };
            stream
                .with_cut(cut(0, Role::Single), pre, |_| Ok::<_, ()>(()))
                .unwrap()
                .unwrap();
            let failure = StageAbort::Failed("injected packing failure");
            let worker =
                PendingIngress::spawn(Arc::new(ReduceGate::new()), None, move || Err(failure))
                    .unwrap();
            stream.staging.0.lock().unwrap().pending = Some(Ok(worker));
            let mut entered = false;
            let error = stream
                .with_cut(cut(1, Role::Last), pre, |_| {
                    entered = true;
                    Ok::<_, ()>(())
                })
                .unwrap_err();
            assert_eq!(error.downcast_ref(), Some(&failure));
            assert!(!entered);
            assert!(stream.finish().unwrap().is_none());
        }
    }

    // keep: (b) BackgroundTask joins worker errors, preserves first error, and reports panics
    #[test]
    #[expect(clippy::panic, reason = "regression test injects stream worker panic")]
    fn background_task_joins_errors_and_panics() {
        let task = BackgroundTask::default();
        task.spawn("test-err", "cudaStreamTeardown", || {
            Err(GpuError::Busy { ordinal: 0 })
        });
        task.spawn("test-panic", "cudaStreamTeardown", || {
            panic!("injected teardown panic")
        });
        assert!(matches!(
            task.finish("cudaStreamTeardown"),
            Err(GpuError::Busy { ordinal: 0 })
        ));

        let panicked = BackgroundTask::default();
        panicked.spawn("test-panic", "cudaStreamTeardown", || {
            panic!("injected teardown panic")
        });
        assert!(matches!(
            panicked.finish("cudaStreamTeardown"),
            Err(GpuError::Device(_))
        ));
    }
}
