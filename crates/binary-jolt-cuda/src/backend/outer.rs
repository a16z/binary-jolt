//! Batch `spartan.outer` on the `device::engine` batch runner and `ChunkTranscript`.

mod resident;
pub(crate) mod sparse;

use std::sync::Arc;

use binary_jolt_arith::bytecode::BytecodeRow;
use binary_jolt_arith::{Configuration, Layout};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::{HostedOutcome, HostedProver, HostedRecorder};
use binary_jolt_transcript::schedule::{
    extract, Channel, ClaimChannels, EndState, Failure, Output as WireOutput, Run, Schedule, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::hosted::boolean_rounds;
use binary_jolt_verifier::stages::reduce::cycles::columns::PARTIALS;
use binary_jolt_verifier::stages::spartan::lane::verify::{expand, LaneValues};
use binary_jolt_verifier::stages::spartan::lane::{
    Output, SpartanLaneBatchChallenges, SpartanLaneBatchInputClaims, SpartanLaneBatchOutputPoints,
    SpartanLaneBatchSumchecks, SpartanOuterOutputClaims, LANE_ROW_VARIABLES,
};
use binary_jolt_verifier::stages::wire::Plan;
use binary_jolt_verifier::verifier::outer_plan;
use jolt_field::{One, Zero, F128};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::{CompressedSumcheckProof, SumcheckError};
use jolt_transcript::{protocol_tag, ProverState};
use thiserror::Error;

use self::resident::{Buffers, Descriptor, DescriptorWords};
use self::sparse::{
    finish_hosted_replay, joint_member_specs, run_outer_engine_batch, JointBatch, SparseWriter,
    MAX_ROUNDS as SPARSE_MAX_ROUNDS, REPLY_FIELDS,
};
use crate::device::engine::{
    outer_member_spec, replay_run, row_fields, ChunkStorage, CoreStorage, LoweredSchedule,
    OuterTables, RowPatches, OUTER_ROW_VARS, ROW_PATCH_FIELDS,
};
#[cfg(feature = "cuda")]
use crate::device::engine::{
    BatchSession, ChunkTranscript, OuterRunTables, OuterStepper, StandaloneOuterHooks,
    CHUNK_FAULT_OUTER_STATUS,
};
use crate::device::schedule::bytecode::hosted::RecordSchedule;
use crate::device::schedule::router_slots::CrossingMaps;
use crate::device::schedule::ScheduleError;
use crate::device::whir;
use crate::device::{
    DeviceTable, ExpandedTrace, GpuError, PlanError, ProofContext, Shape, StaticInput,
    StreamInputs, TableId, OUTER,
};

const OUTPUTS: usize = 3;

#[derive(Debug)]
pub(crate) struct ResidentOuterLayout {
    descriptor: TableId<F128>,
    descriptor_fields: usize,
    status: TableId<F128>,
}

impl ResidentOuterLayout {
    pub(crate) fn declare(shape: &mut Shape, bytecode_rows: usize) -> Result<Self, PlanError> {
        let descriptor_fields = Descriptor::capacity(bytecode_rows)
            .ok_or(PlanError::Overflow)?
            .div_ceil(2);
        let descriptor = shape.static_input(
            StaticInput::OuterDescriptor,
            descriptor_fields,
            OUTER..=OUTER,
        )?;
        let status = shape.table(1, OUTER..=OUTER)?;
        Ok(Self {
            descriptor,
            descriptor_fields,
            status,
        })
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.descriptor_fields as u64 + 1).saturating_mul(size_of::<F128>() as u64)
    }
}

pub(super) struct ResidentOuter<'a> {
    pub(super) stream: Option<&'a StreamInputs>,
    pub(super) trace: &'a ExpandedTrace,
    pub(super) planned: &'a ResidentOuterLayout,
    pub(super) layout: &'a Layout,
    pub(super) bytecode: &'a [BytecodeRow],
    pub(super) crossings: Option<(CrossingMaps, u64)>,
}

pub(super) fn prepare_descriptor(cache: &StreamInputs, layout: &Layout, bytecode: &[BytecodeRow]) {
    let configuration = layout.configuration();
    let _ = cache.prepared_for_configuration(configuration, bytecode, || {
        descriptor_words(configuration, bytecode)
    });
}

fn descriptor_words(
    configuration: Configuration,
    bytecode: &[BytecodeRow],
) -> Option<DescriptorWords> {
    tracing::info_span!(
        "cuda.outer.resident.descriptor",
        bytecode_rows = bytecode.len() as u64
    )
    .in_scope(|| DescriptorWords::new(configuration, bytecode))
}

impl ResidentOuter<'_> {
    #[expect(
        unsafe_code,
        reason = "launch over leased tables and admission of device flags"
    )]
    fn prepare(
        self,
        ctx: &ProofContext,
        cycles: usize,
        words: &DeviceTable<F128>,
        [flag_id, patch_id]: [TableId<F128>; 2],
        (flag_fields, patch_capacity): (usize, usize),
    ) -> Result<Option<(RowPatches, usize)>, OuterError> {
        if !cfg!(feature = "cuda") {
            return Ok(None);
        }
        let _span = tracing::info_span!("cuda.outer.resident").entered();
        let plan = &ctx.device().plan;
        let Some(rows) = self
            .trace
            .rows()
            .filter(|rows| rows.claim.belongs_to(ctx.whir_workspace()))
        else {
            return Ok(None);
        };
        let Some(offset) = whir::rows_offset(plan, rows.claim.rows()) else {
            return Ok(None);
        };
        let Some(address) = (ctx.device().arena.addr() as u64).checked_add(offset) else {
            return Err(OuterError::Relation);
        };
        let trace_words = if self.layout.configuration().zicclsm() {
            if self.crossings.is_none() {
                return Ok(None);
            }
            8
        } else {
            6
        };
        if rows.origin.layout != *self.layout
            || rows.native < cycles
            || self.trace.index().len() < cycles
            || self.trace.words().len() != trace_words
            || self.trace.words().iter().any(|table| table.len() < cycles)
            || u32::try_from(cycles).is_err()
            || words.len() < cycles + cycles.div_ceil(2)
        {
            return Err(OuterError::Relation);
        }
        let configuration = self.layout.configuration();
        let build = || descriptor_words(configuration, self.bytecode);
        let shared = match self.stream {
            Some(cache) => cache.prepared_for_configuration(configuration, self.bytecode, build),
            None => build().map(Arc::new),
        };
        let Some(descriptor) =
            shared.and_then(|shared| Descriptor::from_words(shared, self.layout))
        else {
            return Ok(None);
        };
        let cycles = self
            .trace
            .repeated_inputs()
            .and_then(|suffix| descriptor.zero_suffix(suffix))
            .map_or(cycles, |prefix| prefix.min(cycles));
        let patch_capacity = patch_capacity.min(cycles);
        let fields = descriptor.words().len().div_ceil(2);
        if fields > self.planned.descriptor_fields {
            return Ok(None);
        }
        let (input, status) = {
            let _span = tracing::info_span!("cuda.outer.resident.upload").entered();
            let upload = |id| {
                let input = ctx.reserve(id, fields)?;
                ctx.stage_table(&input, descriptor.words())?;
                Ok::<_, GpuError>(input)
            };
            let id = self.planned.descriptor;
            let input = match self.stream {
                Some(cache) => cache.fields_with_digest(
                    ctx,
                    id,
                    fields,
                    descriptor.words(),
                    descriptor.digest(),
                )?,
                None => upload(id)?,
            };
            let status = ctx.reserve(self.planned.status, 1)?;
            (input, status)
        };
        let flags = ctx.reserve(flag_id, flag_fields)?;
        let fields = patch_capacity
            .checked_mul(ROW_PATCH_FIELDS)
            .ok_or(OuterError::Relation)?;
        let patches = ctx.reserve(patch_id, fields)?;
        let mut trace = [0; 8];
        for (address, table) in trace.iter_mut().zip(self.trace.words()) {
            *address = table.device().addr() as u64;
        }
        let mut args = descriptor.args(
            Buffers {
                rows: address,
                trace,
                index: self.trace.index().device().addr() as u64,
                descriptor: input.device().addr() as u64,
                words: words.device().addr() as u64,
                flags: flags.device().addr() as u64,
                status: status.device().addr() as u64,
                patches: patches.device().addr() as u64,
            },
            cycles,
            patch_capacity,
        );
        let crossing_leases = if let Some((ref maps, expected_invocation)) = self.crossings {
            args.bind_crossing_maps(ctx, maps, self.trace, expected_invocation)?
        } else {
            Vec::new()
        };
        {
            let _span =
                tracing::info_span!("cuda.outer.resident.submit", cycles = cycles as u64).entered();
            ctx.launch(
                "bj_outer_resident",
                [&input, words, &flags, &status, &patches]
                    .into_iter()
                    .chain(&crossing_leases),
                |stream| {
                    // SAFETY: the expanded columns, committed rows, and crossing
                    // bitmap/fault tables stay leased here. The planned outer
                    // tables hold the descriptor, outputs and status.
                    unsafe { resident::launch(&args, stream) }
                },
            )?;
        }
        // SAFETY: `bje_outer_rows` and `bje_outer_decode` read the emitted patch
        // count from `status` clamped to `patch_capacity`, and `ChunkTranscript`
        // latches a sticky fault if `status > patch_capacity` before any proof
        // bytes are accepted.
        let patches = unsafe {
            RowPatches::on_device_deferred(flags, patches, status, cycles, patch_capacity)
        }?;
        Ok(Some((patches, cycles)))
    }
}

/// A device outer run that failed after it may have advanced the transcript.
#[derive(Debug, Error)]
pub(crate) enum OuterError {
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F128>),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("the device receipt fails replay at schedule op {0}")]
    Replay(usize),
    #[error("the replayed claim differs from the device's output claims")]
    Relation,
}

/// The engine `spartan.outer` tables and lowered schedule declared on a [`Shape`].
#[derive(Debug)]
pub(crate) struct OuterLayout {
    log_t: usize,
    patches: usize,
    schedule: Schedule,
    lowered: LoweredSchedule,
    core: CoreStorage,
    tables: OuterTables,
    reply: TableId<F128>,
    hosted_core_caps: (usize, usize, usize),
}

impl OuterLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_t: usize,
        patches: usize,
    ) -> Result<Self, ScheduleError> {
        let shape_error = || ScheduleError::Op {
            op_index: 0,
            kind: Failure::TableShape,
        };
        let geometry = SpartanLaneBatchSumchecks::for_geometry(log_t).map_err(|_| shape_error())?;
        let tag = protocol_tag(b"spartan.outer geometry");
        let challenges = geometry
            .draw_challenges(&mut ProverState::<LaneKeccak>::new_with_seed(
                &tag.into(),
                &0_u64,
                [0; 32],
            ))
            .map_err(|_| shape_error())?;
        let schedule = schedule(&geometry, &challenges)?;
        let lowered = LoweredSchedule::lower(&schedule, &[outer_member_spec(0, log_t)])?;
        let native_degrees = geometry.degree_schedule().map_err(|_| shape_error())?;
        let aux_rounds = (OUTER_ROW_VARS + log_t).max(SPARSE_MAX_ROUNDS);
        let aux_degrees = vec![2usize; aux_rounds];
        let aux_schedule = RecordSchedule::from_windows(
            &boolean_rounds(&native_degrees),
            OUTPUTS,
            &[aux_degrees.as_slice()],
            &[PARTIALS],
        )?;
        let aux_specs = joint_member_specs(log_t, &aux_schedule);
        let aux_lowered = LoweredSchedule::lower(aux_schedule.schedule(), &aux_specs)?;
        let core_caps = (
            aux_lowered.command_count() as usize,
            aux_lowered.data_len(),
            aux_lowered.member_count(),
        );
        if core_caps.0 < lowered.command_count() as usize
            || core_caps.1 < lowered.data_len()
            || core_caps.2 < lowered.member_count()
        {
            return Err(shape_error());
        }
        let core = CoreStorage::declare(shape, &aux_lowered, OUTER..=OUTER)?;
        let tables = OuterTables::declare_for_log_t(shape, log_t, patches, OUTER..=OUTER)?;
        let reply = shape.table(REPLY_FIELDS, OUTER..=OUTER)?;
        let receipt_fields = aux_lowered
            .data_len()
            .checked_add(1)
            .ok_or(PlanError::Overflow)?;
        let _ = ChunkStorage::declare(shape, receipt_fields)?;
        Ok(Self {
            log_t,
            patches,
            schedule,
            lowered,
            core,
            tables,
            reply,
            hosted_core_caps: core_caps,
        })
    }

    pub(super) fn holds(
        &self,
        batch: &SpartanLaneBatchSumchecks<F128>,
        challenges: &SpartanLaneBatchChallenges<F128>,
        cycles: usize,
    ) -> Result<bool, OuterError> {
        Ok(
            batch.spartan_outer.tau().len() == LANE_ROW_VARIABLES + self.log_t
                && cycles == 1_usize << self.log_t
                && schedule(batch, challenges)? == self.schedule,
        )
    }

    /// Proves batch `spartan.outer` after its draws on `ctx`, advancing
    /// `transcript` past the batch. Returns `None` without touching the
    /// transcript when this layout does not hold the batch or its resident
    /// lanes.
    #[expect(
        clippy::too_many_arguments,
        reason = "the resident lane and hosted members share one transcript"
    )]
    pub(super) fn prove(
        &self,
        ctx: &ProofContext,
        batch: &SpartanLaneBatchSumchecks<F128>,
        challenges: &SpartanLaneBatchChallenges<F128>,
        plan: &Plan,
        cycles: usize,
        transcript: &mut ProverState<LaneKeccak>,
        resident: ResidentOuter<'_>,
        members: &mut Vec<Box<dyn HostedProver>>,
        sparse: Option<SparseWriter<'_>>,
        products: Option<&JointBatch>,
        out: &mut WireOutput,
    ) -> Result<Option<DeviceOuterProof>, OuterError> {
        let tau = batch.spartan_outer.tau();
        let held = {
            let _span = tracing::info_span!("cuda.outer.schedule").entered();
            let joint = sparse.as_ref().map(SparseWriter::joint).or(products);
            let hosted = joint.map(JointBatch::windows).or_else(|| {
                members
                    .iter()
                    .map(|member| window(member.as_ref()))
                    .collect()
            });
            hosted.is_some_and(|hosted| translate(batch, plan, &hosted))
                && self.holds(batch, challenges, cycles)?
        };
        if !held {
            return Ok(None);
        }
        let [_, word_fields, flag_fields, _] =
            row_fields(self.log_t, 0).ok_or(OuterError::Relation)?;
        // The resident producer uses the third word per cycle for its scan.
        let words = ctx.reserve(self.tables.words, word_fields)?;
        let Some((patches, active)) = resident.prepare(
            ctx,
            cycles,
            &words,
            [self.tables.flags, self.tables.patches],
            (flag_fields, self.patches.min(cycles)),
        )?
        else {
            return Ok(None);
        };
        if let Some(joint) = sparse.as_ref().map(SparseWriter::joint).or(products) {
            return joint
                .prove(
                    ctx,
                    &self.tables,
                    self.log_t,
                    &words,
                    &patches,
                    active,
                    sparse,
                    std::mem::take(members),
                    batch,
                    challenges,
                    transcript,
                    out,
                )
                .map(Some);
        }
        if !members.is_empty() {
            return self
                .prove_hosted(
                    ctx,
                    &words,
                    &patches,
                    active,
                    std::mem::take(members),
                    batch,
                    transcript,
                    out,
                )
                .map(Some);
        }
        let values = self.values().ok_or(OuterError::Relation)?;
        let start = EndState::capture(transcript)
            .map_err(|kind| ScheduleError::Op { op_index: 0, kind })?;
        let run = {
            let _span = tracing::info_span!("cuda.outer.run").entered();
            Self::run_standalone(self, ctx, &words, &patches, active, tau, &start, &values)?
        };
        let _span = tracing::info_span!("cuda.outer.replay").entered();
        let proof = finish_and_replay(self, &values, run, tau, transcript, out)?;
        Ok(Some(DeviceOuterProof {
            proof,
            outcomes: Vec::new(),
        }))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "standalone engine execution takes prepared resident inputs and transcript start"
    )]
    fn run_standalone(
        layout: &Self,
        ctx: &ProofContext,
        words: &DeviceTable<F128>,
        patches: &RowPatches,
        active: usize,
        tau: &[F128],
        start: &EndState,
        values: &Values,
    ) -> Result<Run, OuterError> {
        if layout.lowered.member_count() == 0 {
            return Err(OuterError::Relation);
        }
        let _ = (layout, ctx, words, patches, active, tau, start, values);
        #[cfg(feature = "cuda")]
        if cfg!(feature = "cuda") {
            let run_tables =
                OuterRunTables::prepare(ctx, &layout.tables, layout.log_t, tau, active)?;
            let stepper = OuterStepper::new(&run_tables, words, patches, 0)?;
            let chunk_storage = ctx
                .device()
                .plan
                .chunk_storage()
                .ok_or(OuterError::Relation)?;
            let mut chunk = ChunkTranscript::begin(ctx, chunk_storage)?;
            if let Some(status) = patches.status() {
                chunk.check_u128_bound(
                    status,
                    0,
                    patches.patch_limit() as u64,
                    CHUNK_FAULT_OUTER_STATUS,
                )?;
            }
            let session = BatchSession::start(ctx, layout.core, &layout.lowered, start, values)?;
            let mut hooks = StandaloneOuterHooks { stepper };
            chunk.execute_batch(session, &mut hooks, None, true)?;
            let mut receipt = chunk
                .flush_with_faults()?
                .map_err(|_| OuterError::Relation)?;
            return receipt.runs.pop().ok_or(OuterError::Relation);
        }
        Err(OuterError::Relation)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the native lane and sparse-free resident auxiliary share one transcript"
    )]
    fn prove_hosted(
        &self,
        ctx: &ProofContext,
        words: &DeviceTable<F128>,
        patches: &RowPatches,
        active_cycles: usize,
        mut hosted_members: Vec<Box<dyn HostedProver>>,
        batch: &SpartanLaneBatchSumchecks<F128>,
        transcript: &mut ProverState<LaneKeccak>,
        out: &mut WireOutput,
    ) -> Result<DeviceOuterProof, OuterError> {
        if hosted_members.is_empty()
            || !hosted_members.iter().all(|member| {
                matches!(
                    member.device_spec(),
                    Some(HostedDeviceSpec::ResidentAuxiliary)
                ) && !member.absorbs_input()
                    && !member.exits()
            })
        {
            return Err(OuterError::Relation);
        }
        let windows = hosted_members
            .iter()
            .map(|member| window(member.as_ref()))
            .collect::<Option<Vec<_>>>()
            .ok_or(OuterError::Relation)?;
        let degree_slices: Vec<&[usize]> = windows.iter().map(|(d, _)| d.as_slice()).collect();
        let widths: Vec<usize> = windows.iter().map(|(_, w)| *w).collect();
        let native = batch.degree_schedule().map_err(|_| OuterError::Relation)?;
        let schedule = RecordSchedule::from_windows(
            &boolean_rounds(&native),
            OUTPUTS,
            &degree_slices,
            &widths,
        )?;
        let specs = joint_member_specs(self.log_t, &schedule);
        let lowered = LoweredSchedule::lower(schedule.schedule(), &specs)?;
        let (max_cmds, max_data, max_members) = self.hosted_core_caps;
        if lowered.command_count() as usize > max_cmds
            || lowered.data_len() > max_data
            || lowered.member_count() > max_members
        {
            return Err(OuterError::Relation);
        }
        let inputs: Vec<F128> = hosted_members.iter().map(|m| m.input_claim()).collect();
        let mut values = schedule.values(F128::default(), &inputs)?;
        let (run, _, hosted_final_claims) = {
            let mut hosted_refs: Vec<&mut dyn HostedProver> = hosted_members
                .iter_mut()
                .map(|m| m.as_mut() as &mut dyn HostedProver)
                .collect();
            run_outer_engine_batch(
                ctx,
                self.core,
                &lowered,
                &schedule,
                &self.tables,
                self.log_t,
                None,
                self.reply,
                words,
                patches,
                active_cycles,
                batch.spartan_outer.tau(),
                None,
                None,
                &mut hosted_refs,
                &[],
                transcript,
                &values,
            )?
        };
        finish_hosted_replay(
            &schedule,
            &mut values,
            run,
            hosted_final_claims,
            batch.spartan_outer.tau(),
            hosted_members,
            Vec::new(),
            transcript,
            out,
        )
    }
}

/// Whether `plan` is the one a route replays for `hosted`, each member's
/// degrees and output width in member order. The routes mark every input
/// derived and send every output.
pub(super) fn translate(
    batch: &SpartanLaneBatchSumchecks<F128>,
    plan: &Plan,
    hosted: &[(Vec<usize>, usize)],
) -> bool {
    let device = outer_plan(
        batch,
        hosted.iter().map(|(degrees, width)| (&degrees[..], *width)),
    );
    device.is_ok_and(|device| device == *plan)
}

/// A queued member's degrees and output width, lowered or not.
pub(super) fn window(member: &dyn HostedProver) -> Option<(Vec<usize>, usize)> {
    let width = match member.outer_member() {
        Some(member) => member.window().1,
        None => member.outer_product().map(|_| 4)?,
    };
    Some((member.degrees().to_vec(), width))
}

pub(super) struct DeviceOuterProof {
    pub(super) proof: (BatchProof<LaneValues>, Output),
    pub(super) outcomes: Vec<HostedOutcome>,
}

impl OuterLayout {
    /// The schedule's values: the batch's input claim, which is zero.
    fn values(&self) -> Option<Values> {
        let mut fields = vec![None; self.schedule.slot_counts().0 as usize];
        let input = self.schedule.batch_claim()?.inputs.start;
        *fields.get_mut(input as usize)? = Some(F128::zero());
        let mut values = Values::new(fields, Vec::new());
        values
            .mark_derived(self.schedule.batch_claim()?.inputs)
            .ok()?;
        Some(values)
    }
}

/// The schedule of batch `spartan.outer` as the CPU prover absorbs it.
fn schedule(
    batch: &SpartanLaneBatchSumchecks<F128>,
    challenges: &SpartanLaneBatchChallenges<F128>,
) -> Result<Schedule, ScheduleError> {
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let degrees = batch.degree_schedule().map_err(|_| ScheduleError::Op {
        op_index: 0,
        kind: Failure::TableShape,
    })?;
    let recorder = HostedRecorder::new(ClaimRecorder::default(), Vec::new());
    extract(
        recorder,
        channels,
        &degrees,
        &[F128::one(); OUTPUTS],
        |rec, tape| {
            batch
                .begin_batch(&inputs, challenges, rec, tape)
                .map(|(head, _)| head)
        },
    )
    .map_err(|error| ScheduleError::Op {
        op_index: error.op_index,
        kind: error.kind,
    })
}

/// Replays `run` into `transcript`, checks the reduced claim against the output
/// claims, and returns the batch's wire and output.
fn finish_and_replay(
    layout: &OuterLayout,
    values: &Values,
    run: Run,
    tau: &[F128],
    transcript: &mut ProverState<LaneKeccak>,
    out: &mut WireOutput,
) -> Result<(BatchProof<LaneValues>, Output), OuterError> {
    let rounds = run.records.rounds.clone();
    let pow_nonces: Vec<u64> = run.records.nonces.iter().flatten().copied().collect();
    let outputs: [F128; OUTPUTS] = run
        .records
        .computed
        .clone()
        .try_into()
        .map_err(|_| OuterError::Relation)?;
    let coefficient = *run.records.squeezed.first().ok_or(OuterError::Relation)?;
    let (reduced, _) = replay_run(&layout.schedule, transcript, &mut values.clone(), run, out)
        .map_err(|err| match err {
            ScheduleError::Op { op_index, .. } => OuterError::Replay(op_index),
            other => OuterError::from(other),
        })?;
    let eq: F128 = (tau.iter().zip(&reduced.point))
        .map(|(t, r)| F128::one() + *t + *r)
        .product();
    let [az, bz, cz] = outputs;
    if reduced.point.len() != tau.len() || reduced.value != coefficient * eq * (az * bz + cz) {
        return Err(OuterError::Relation);
    }
    let values = SpartanOuterOutputClaims { az, bz, cz };
    let point = reduced.point;
    let proof = BatchProof {
        rounds: CompressedSumcheckProof {
            round_polynomials: (rounds.iter())
                .map(|m| CompressedPoly::new(m.compressed.clone()))
                .collect(),
            pow_nonces,
        },
        values: values.clone(),
    };
    let output = Output {
        claims: expand(&values).into(),
        points: SpartanLaneBatchOutputPoints {
            spartan_outer: SpartanOuterOutputClaims {
                az: point.clone(),
                bz: point.clone(),
                cz: point,
            },
        },
    };
    Ok((proof, output))
}

#[cfg(test)]
pub(super) mod tests;
