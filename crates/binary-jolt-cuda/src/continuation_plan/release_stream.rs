//! Strict release continuation stream planning for mask-63
//! (`Configuration::ALL_ON.with(Addon::Xbigint)`) and the strict release ladder
//! (`17 -> 19 -> 51 -> 63`) under `DescriptorPolicy::release()`, returning a
//! direct device [`CudaSession`] with zero CPU fallback.

use std::{
    error::Error,
    mem, slice,
    sync::{Arc, Mutex, PoisonError},
};

use binary_jolt_arith::Configuration;
use binary_jolt_prover::prover::ProverPreprocessing;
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
use crate::{
    capability::{strict_release_configuration_capability, RELEASE_CONFIGURATION},
    device::{
        device_free_bytes, whir, ArenaPlan, DeviceHandles, ExpandCapacity, StreamArtifacts,
        StreamInputs, ALIGN, DEVICE_BYTES,
    },
    fits, virtual_operand_capability, CapabilityMiss, ContinuationPlanError, CudaBackend,
    CudaSession, GpuError, Refusal, Shape,
};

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

#[cfg(test)]
impl CutPlanCache {
    pub(crate) fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn artifact_counts(&self) -> (usize, usize, usize) {
        self.artifacts.counts()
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
    Ok(CompiledCut { shape, arena })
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
            oracles: self.backend.session(&self.shape)?,
            oracle_bytes: self.backend.arena_bytes(),
            max_log_words: self.max_log_words,
            plans: Mutex::default(),
            working: Mutex::new(WorkingArena::Handles(handles)),
        })
    }

    /// Consumes the oracle storage and verifies that no `ProofContext` clone
    /// survived past stream teardown and that the oracle device drained cleanly.
    pub fn finish(self) -> Result<(), GpuError> {
        self.backend.finish_idle()
    }
}

pub struct ReleaseStream<'a> {
    oracles: CudaSession<'a>,
    oracle_bytes: u64,
    max_log_words: u8,
    plans: Mutex<CutPlanCache>,
    working: Mutex<WorkingArena>,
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

impl ReleaseStream<'_> {
    pub fn oracles(&self) -> &CudaSession<'_> {
        &self.oracles
    }

    /// Releases the request-local oracle session and returns any healthy idle
    /// working backend so callers can reuse it or close it explicitly.
    pub fn finish(self) -> Result<Option<CudaBackend>, GpuError> {
        let Self {
            oracles, working, ..
        } = self;
        oracles.clear_early_prebuild();
        let (mut parked, mut first_error) =
            match working.into_inner().unwrap_or_else(PoisonError::into_inner) {
                WorkingArena::Handles(handles) => {
                    drop(handles);
                    (None, None)
                }
                WorkingArena::Parked(backend) => (Some(backend), None),
                WorkingArena::Closed(error) => (None, error),
            };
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
        let snapshots = self
            .oracles
            .stream_snapshot_budget(role, self.max_log_words)?;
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

    /// Validates the cut's streaming limits and installs the stream's rotating
    /// snapshot arenas up front so later chunks never allocate mid-block.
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

    /// Retain the working allocation only after a successful seal and session teardown.
    /// The inner result belongs to the sealer.
    pub fn with_cut<T, E>(
        &self,
        cut: WorkingCut,
        preprocessing: &ProverPreprocessing<WhirBits>,
        seal: impl FnOnce(&CudaSession<'_>) -> Result<T, E>,
    ) -> Result<Result<T, E>, Box<dyn Error + Send + Sync>> {
        let setup = tracing::info_span!("continuation.cut.setup", chunk = cut.index).entered();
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
                working.record_fault(&error);
                let _ = backend.finish_idle();
                Err(error.into())
            }
            CutRun::StageImage => {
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
