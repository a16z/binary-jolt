//! `spartan.outer` backend entry, resident lane descriptor, and mask-63 joint
//! BitZ sparse/product orchestration over `crate::device::engine`.

use std::ffi::c_void;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::ops::Range;
#[cfg(feature = "cuda")]
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use binary_jolt_arith::bytecode::BytecodeRow;
use binary_jolt_arith::column::CONTROL_RESIDUAL_BITS;
use binary_jolt_arith::decode::CrossingControl;
use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_arith::integer::{Key, MOpcode, Record, RecordWord};
use binary_jolt_arith::{
    load_form_for, shift_form, store_form_for, Chunk, Layout, Rails, ShortForm, Source, Term,
    Variant, BRANCH_FORM, MAX_CHUNKS,
};
use binary_jolt_kernels::source::layout::TraceLayout;
#[cfg(feature = "cuda")]
use binary_jolt_prover::bitz::front::IntegerRun;
use binary_jolt_prover::bitz::front::{PlacedGeometry, PlacedOutcome, PlacedOutcomes};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::device::{
    DeviceCompletion, DeviceMemberTerminal, HostedDeviceSpec,
};
use binary_jolt_prover::stages::hosted::{HostedOutcome, HostedProver, HostedRecorder};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::{
    extract, replay_stream, Channel, ClaimChannels, EndState, Failure, Op, Output as WireOutput,
    ReducedClaim, Run, Schedule, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::bitz::auxiliary::{reduce::AuxDraw, AuxSource};
use binary_jolt_verifier::bitz::bridge::weights::MAX_TERMS;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::bitz::leaves::BoundPiece;
use binary_jolt_verifier::bitz::leaves::{rectangle_low_log, AuxiliaryEndpoint, PieceClass};
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::plan::BitzPlan;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::bitz::sparse::{DecoderSource, DecoderWeights};
use binary_jolt_verifier::bitz::sparse::{
    EndpointValues, MemberShape, SparseGeometry, SparsePrologue,
};
use binary_jolt_verifier::error::ProofDecodeError;
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::engine::{verify, Decoded, Hosted, Instance};
use binary_jolt_verifier::stages::hosted::boolean_rounds;
use binary_jolt_verifier::stages::hosted::gf::{self, ProductHost};
use binary_jolt_verifier::stages::reduce::cycles::columns::PARTIALS;
use binary_jolt_verifier::stages::spartan::lane::verify::{expand, LaneValues};
use binary_jolt_verifier::stages::spartan::lane::{
    Output, SpartanLaneBatchChallenges, SpartanLaneBatchInputClaims, SpartanLaneBatchOutputPoints,
    SpartanLaneBatchSumchecks, SpartanOuterOutputClaims, LANE_ROW_VARIABLES,
};
use binary_jolt_verifier::stages::wire::Plan;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::verifier::{outer_plan, Outer, OuterShape as VerifierOuterShape};
use jolt_field::{One, F128};
use jolt_poly::CompressedPoly;
#[cfg(feature = "cuda")]
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{CompressedSumcheckProof, SumcheckError};
use jolt_transcript::{protocol_tag, ClearDomain, ProverState};
use rayon::prelude::*;
use thiserror::Error;

use crate::backend::bitz::{resident_fault, BitzError};
use crate::backend::memory::replay_verifier;
use crate::backend::CudaSession;
#[cfg(feature = "cuda")]
use crate::bitz::aux_reduce::records_projection::PlacedM;
use crate::bitz::aux_reduce::records_projection::{PlacedRows, ScatterRows};
use crate::bitz::aux_reduce::FoldedReduction;
use crate::bitz::compact::{CompactLayout, CompactSource, FoldedRecordLayout};
use crate::device::encoding::{from_limbs, limbs};
#[cfg(feature = "cuda")]
use crate::device::engine::{
    compute_tail_start, outer_omitted_to_sink, outer_sparse_sink, run_spartan_outer, BatchSession,
    DirectRoundSpec, ExternalLaunch, ExternalSinkMode, ExternalSinkSpec, OuterInputs, OuterStepper,
    OuterTables, PolyInput, TableAccess,
};
use crate::device::engine::{
    row_fields, spartan_outer_decl, spartan_outer_member, BatchDecl, CoreStorage, EngineError,
    EvalDecl, LoweredSchedule, MemberDecl, OuterShape, PhaseDecl, PhaseKind, RowPatches,
    MAX_DEGREE, OUTER_OUTPUTS, OUTER_ROW_VARS, ROW_PATCH_FIELDS,
};
use crate::device::schedule::bytecode::hosted::{RecordSchedule, Source as ScheduleSource};
#[cfg(feature = "cuda")]
use crate::device::schedule::hosted_records::{Cuda, RecordCore, RecordStep};
use crate::device::schedule::hosted_records::{RecordBuffers, RecordIds, RecordImage};
#[cfg(feature = "cuda")]
use crate::device::schedule::outer::Slots;
use crate::device::schedule::ram::batch::Member as ScheduledMember;
use crate::device::schedule::router_slots::CrossingMaps;
#[cfg(feature = "cuda")]
use crate::device::schedule::{cuda_memcpy_async, MEMCPY_DEVICE_TO_DEVICE, SUCCESS};
use crate::device::schedule::{ScheduleError, SchedulePlan};
use crate::device::whir::{self, RowsClaim};
#[cfg(feature = "cuda")]
use crate::device::Handle;
use crate::device::{
    ConstantSuffix, DeviceTable, ExpandedTrace, GpuError, PlanError, ProofContext, Shape,
    StreamInputs, TableId, OUTER,
};

const OUTPUTS: usize = 3;
const REPLY_FIELDS: usize = if PARTIALS > MAX_DEGREE + 1 {
    PARTIALS
} else {
    MAX_DEGREE + 1
};

#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "CUDA C ABI launches for resident lane packing and BitZ sparse kernels"
)]
unsafe extern "C" {
    fn bjg_outer_resident(args: *const ResidentArgs, stream: *mut c_void) -> i32;
    fn binary_jolt_launch_bitz_sparse_placed(
        stream: *mut c_void,
        args: *const SparseArgs,
        placed: *const PlacedM,
        first: u64,
        pointers: u64,
        terminal: *const Terminal,
        plan: *const FactorPlan,
    ) -> i32;
    fn binary_jolt_launch_bitz_sparse_step(
        stream: *mut c_void,
        args: *const SparseArgs,
        placed: *const PlacedM,
        terminal: *const Terminal,
        draw: *const c_void,
    ) -> i32;
}

/// A device outer run that failed after it may have advanced the transcript.
#[derive(Debug, Error)]
pub(crate) enum OuterError {
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Engine(#[from] EngineError),
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F128>),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("the device receipt fails replay at schedule op {0}")]
    Replay(usize),
    #[error("the replayed claim differs from the device's output claims")]
    Relation,
}

pub(super) struct DeviceOuterProof {
    pub(super) proof: (BatchProof<LaneValues>, Output),
    pub(super) outcomes: Vec<HostedOutcome>,
}

/// The engine `spartan.outer` tables and lowered schedule declared on a [`Shape`].
#[derive(Debug)]
pub(crate) struct OuterLayout {
    log_t: usize,
    patches: usize,
    schedule: Schedule,
    lowered: LoweredSchedule,
    shape: OuterShape,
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
        let schedule = outer_schedule(&geometry, &challenges)?;
        let decl = spartan_outer_decl(log_t);
        let lowered = LoweredSchedule::lower(&schedule, &decl).map_err(|_| shape_error())?;
        let native_degrees = geometry.degree_schedule().map_err(|_| shape_error())?;
        let aux_rounds = (OUTER_ROW_VARS + log_t).max(SPARSE_MAX_ROUNDS);
        let aux_degrees = vec![2usize; aux_rounds];
        let aux_schedule = RecordSchedule::from_windows(
            &boolean_rounds(&native_degrees),
            OUTPUTS,
            &[aux_degrees.as_slice()],
            &[PARTIALS],
        )?;
        let aux_decl = joint_batch_decl(log_t, &aux_schedule, "spartan.outer.hosted")?;
        let aux_lowered = LoweredSchedule::lower(aux_schedule.schedule(), &aux_decl)
            .map_err(|_| shape_error())?;
        if aux_lowered.commands.len() < lowered.commands.len()
            || aux_lowered.data_len < lowered.data_len
            || aux_lowered.member_count < lowered.member_count
        {
            return Err(shape_error());
        }
        let outer_shape = OuterShape::declare(shape, &aux_lowered, log_t, patches, OUTER..=OUTER)
            .map_err(|_| shape_error())?;
        let reply = shape.table(REPLY_FIELDS, OUTER..=OUTER)?;
        Ok(Self {
            log_t,
            patches,
            schedule,
            lowered,
            shape: outer_shape,
            reply,
            hosted_core_caps: (
                aux_lowered.commands.len(),
                aux_lowered.data_len,
                aux_lowered.member_count,
            ),
        })
    }

    /// The bytes of the engine outer tables, all live together at OUTER.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn bytes(&self) -> u64 {
        self.shape
            .bytes()
            .saturating_add((REPLY_FIELDS as u64).saturating_mul(size_of::<F128>() as u64))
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
                && outer_schedule(batch, challenges)? == self.schedule,
        )
    }

    /// The schedule's values: the batch's input claim, which is zero.
    fn values(&self) -> Option<Values> {
        let mut fields = vec![None; self.schedule.slot_counts().0 as usize];
        let input = self.schedule.batch_claim()?.inputs.start;
        *fields.get_mut(input as usize)? = Some(F128::default());
        let mut values = Values::new(fields, Vec::new());
        values
            .mark_derived(self.schedule.batch_claim()?.inputs)
            .ok()?;
        Some(values)
    }

    /// Proves batch `spartan.outer` after its draws on `ctx`, advancing
    /// `transcript` past the batch. Returns `None` without touching the
    /// transcript when this layout does not hold the batch or its resident
    /// lanes.
    #[expect(
        clippy::too_many_arguments,
        reason = "the resident lane and joint members share one transcript"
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
                    .map(|member| member_window(member.as_ref()))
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
        let words = ctx.reserve(self.shape.words, word_fields)?;
        let Some((patches, active)) = resident.prepare(
            ctx,
            cycles,
            &words,
            [self.shape.flags, self.shape.patches],
            (flag_fields, self.patches.min(cycles)),
        )?
        else {
            return Ok(None);
        };
        if let Some(joint) = sparse.as_ref().map(SparseWriter::joint).or(products) {
            return joint
                .prove(
                    ctx,
                    &self.shape,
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
            #[cfg(feature = "cuda")]
            {
                let inputs = OuterInputs {
                    words: &words,
                    patches: &patches,
                    active_cycles: active,
                    tau,
                };
                run_spartan_outer(ctx, &self.shape, &self.lowered, &start, &values, &inputs)
                    .map_err(OuterError::from)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (&words, &patches, active, &start, &self.lowered);
                Err::<Run, OuterError>(OuterError::Relation)
            }
        }?;
        let _span = tracing::info_span!("cuda.outer.replay").entered();
        finish_and_replay(self, &values, &run, tau, transcript, out).map(|proof| {
            Some(DeviceOuterProof {
                proof,
                outcomes: Vec::new(),
            })
        })
    }

    /// Proves `spartan.outer` jointly with sparse-free resident auxiliary member(s)
    /// (such as a MUL-only / Xbigint auxiliary cut with no sparse members and no
    /// binary product families) on `crate::device::engine::BatchSession`.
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
            .map(|member| member_window(member.as_ref()))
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
        let decl = joint_batch_decl(self.log_t, &schedule, "spartan.outer.hosted")?;
        let lowered = LoweredSchedule::lower(schedule.schedule(), &decl)?;
        let (max_cmds, max_data, max_members) = self.hosted_core_caps;
        if lowered.commands.len() > max_cmds
            || lowered.data_len > max_data
            || lowered.member_count > max_members
        {
            return Err(OuterError::Relation);
        }
        let inputs: Vec<F128> = hosted_members.iter().map(|m| m.input_claim()).collect();
        let mut values = schedule.values(F128::default(), &inputs)?;
        let (run, hosted_final_claims) = {
            let mut hosted_refs: Vec<&mut dyn HostedProver> = hosted_members
                .iter_mut()
                .map(|m| m.as_mut() as &mut dyn HostedProver)
                .collect();
            run_outer_engine_batch(
                ctx,
                self.shape.core,
                &decl,
                &lowered,
                &self.shape,
                None,
                self.reply,
                words,
                patches,
                active_cycles,
                batch.spartan_outer.tau(),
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
/// degrees and output width in member order.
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

fn member_window(member: &dyn HostedProver) -> Option<(Vec<usize>, usize)> {
    let width = match member.outer_member() {
        Some(member) => member.window().1,
        None => member.outer_product().map(|_| 4)?,
    };
    Some((member.degrees().to_vec(), width))
}

fn outer_schedule(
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

fn finish_and_replay(
    layout: &OuterLayout,
    values: &Values,
    run: &Run,
    tau: &[F128],
    transcript: &mut ProverState<LaneKeccak>,
    out: &mut WireOutput,
) -> Result<(BatchProof<LaneValues>, Output), OuterError> {
    let rounds = &run.records.rounds;
    let wire: Vec<_> = rounds.iter().flat_map(|m| m.compressed.clone()).collect();
    let outputs: [F128; OUTER_OUTPUTS] = run
        .records
        .computed
        .clone()
        .try_into()
        .map_err(|_| OuterError::Relation)?;
    let mut computed = layout.schedule.computed_slots().zip(outputs);
    let reduced = replay_stream(
        &layout.schedule,
        transcript,
        &mut values.clone(),
        run,
        &wire,
        |slot, _| {
            let (at, value) = computed.next().ok_or(Failure::UnsetValue)?;
            (slot == at).then_some(value).ok_or(Failure::UnsetValue)
        },
        out,
    )
    .map_err(|mismatch| OuterError::Replay(mismatch.0.op_index))?
    .ok_or(OuterError::Relation)?;
    let eq: F128 = (tau.iter().zip(&reduced.point))
        .map(|(t, r)| F128::one() + *t + *r)
        .product();
    let [az, bz, cz] = outputs;
    let coefficient = run.records.squeezed.first().ok_or(OuterError::Relation)?;
    if reduced.point.len() != tau.len() || reduced.value != *coefficient * eq * (az * bz + cz) {
        return Err(OuterError::Relation);
    }
    let values = SpartanOuterOutputClaims { az, bz, cz };
    let point = reduced.point;
    let proof = BatchProof {
        rounds: CompressedSumcheckProof {
            round_polynomials: (rounds.iter())
                .map(|m| CompressedPoly::new(m.compressed.clone()))
                .collect(),
            pow_nonces: run.records.nonces.iter().flatten().copied().collect(),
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

const BYTECODE_WORDS: usize = 5;
const LINE_WORDS: usize = 9;
const FORM_WORDS: usize = 65_536;
const VALID: u64 = 1 << 2;
const STORE: u64 = 1 << 3;
const BRANCH: u64 = 1 << 4;
const STORE_FORM: u64 = 1 << 5;
const DIRECT_PC: u64 = 1 << 6;
const IDENTITY_RD: u64 = 1 << 7;
const IDENTITY_NEXT_PC: u64 = 1 << 8;
const STATIC_NEXT_PC_SHIFT: u32 = 9;
const NEEDS_POSITION: u64 = 1 << 11;
const CROSSING_MASK_SHIFT: u32 = 12;
const DIRECT_FORM: u64 = 1 << 63;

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
        let live = if shape.requires_device() {
            0..=u32::MAX
        } else {
            OUTER..=OUTER
        };
        let descriptor = shape.table(descriptor_fields, live)?;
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
    if let Ok(origin) = cache.origin(layout, bytecode) {
        let _ = cache.prepared(&origin, || descriptor(layout, bytecode));
    }
}

fn descriptor(layout: &Layout, bytecode: &[BytecodeRow]) -> Option<Descriptor> {
    tracing::info_span!(
        "cuda.outer.resident.descriptor",
        bytecode_rows = bytecode.len() as u64
    )
    .in_scope(|| Descriptor::new(layout, bytecode))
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
        let build = || descriptor(self.layout, self.bytecode);
        let descriptor = match self.stream {
            Some(cache) => cache.prepared(&rows.origin, build),
            None => build().map(Arc::new),
        };
        let Some(descriptor) = descriptor else {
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
                Some(cache) => cache.fields(ctx, id, fields, descriptor.words())?,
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
            ResidentBuffers {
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
                    unsafe { launch_resident(&args, stream) }
                },
            )?;
        }
        let receipt =
            tracing::info_span!("cuda.outer.resident.status").in_scope(|| status.read_prefix(1))?;
        let count = resident_count(&receipt).ok_or(OuterError::Relation)?;
        if count > patch_capacity {
            return Ok(None);
        }
        // SAFETY: the receipt waits for patch emission. Tile and block offsets
        // plus in-block ranks enumerate the flagged cycles exactly once.
        let patches = unsafe { RowPatches::on_device(flags, patches, cycles, count) }?;
        Ok(Some((patches, cycles)))
    }
}

struct Descriptor {
    words: Vec<u64>,
    bytecode_rows: u64,
    lowest_address: u64,
    branch: u64,
    delayed: u32,
    keys_differ: u32,
    should_branch: u32,
    jalr_low_bit: u32,
    ram_chunks: u32,
    ram: [u32; MAX_CHUNKS],
    pos: [u32; 2],
}

impl Descriptor {
    fn capacity(bytecode_rows: usize) -> Option<usize> {
        bytecode_rows
            .checked_mul(BYTECODE_WORDS)?
            .checked_add(FORM_WORDS)
    }

    fn new(layout: &Layout, bytecode: &[BytecodeRow]) -> Option<Self> {
        let capacity = Self::capacity(bytecode.len())?;
        if bytecode.is_empty() || u32::try_from(capacity).is_err() {
            return None;
        }
        let ram_chunks = layout.ram_ra();
        let pos = layout.pos_ra();
        let mut ram = [0; MAX_CHUNKS];
        if ram_chunks.len() > ram.len() || pos.iter().any(|chunk| chunk.bits() != 3) {
            return None;
        }
        for (encoded, &chunk) in ram.iter_mut().zip(ram_chunks) {
            *encoded = chunk_word(chunk);
        }
        let configuration = layout.configuration();
        let mut rows = Vec::with_capacity(capacity.div_ceil(BYTECODE_WORDS));
        bytecode
            .par_iter()
            .with_min_len(1024)
            .map(|row| {
                let variant = row.variant.map_or(0, |variant| variant.index() as u64 + 1);
                [
                    variant << 1 | u64::from(configuration.ap() && row.exit),
                    row.imm,
                    row.fall_through_pc,
                    row.pc_plus_imm,
                    row.pc,
                ]
            })
            .collect_into_vec(&mut rows);
        let mut words = rows.into_flattened();
        let lines = words.len();
        words.resize(lines + Variant::COUNT * LINE_WORDS, 0);
        let branch = append_form(&mut words, BRANCH_FORM);
        for variant in Variant::ALL {
            let line = variant.line_for(configuration);
            let (kind, forms) = match line.rails {
                Rails::None => (0, [&[][..]; 3]),
                Rails::Adder { left, right, sum } => (1, [left, right, sum]),
                Rails::And { left, right, out } => (2, [left, right, out]),
                Rails::Compare { keys, less_than } => {
                    let (left, right) = keys.keys();
                    (3, [left, right, less_than])
                }
            };
            if variant.key_kind().is_some() != (kind == 3) {
                return None;
            }
            let mut tags = kind | VALID;
            tags |= if variant.binds_store_value() {
                STORE
            } else {
                0
            };
            tags |= if line.branch.is_some() { BRANCH } else { 0 };
            let next_pc_source = full_word(line.next_pc_expected);
            if tags == VALID
                && line.rd_expected.is_empty()
                && line.control.is_empty()
                && next_pc_source == Some(Source::PC)
                && line.shift.is_none()
                && line.access.is_none()
            {
                tags |= DIRECT_PC;
            }
            let rd_source = full_word(line.rd_expected);
            if rd_source == Some(Source::RdWriteValue)
                || (tags & STORE != 0 && rd_source == Some(Source::RdPreValue))
            {
                tags |= IDENTITY_RD;
            }
            tags |= match next_pc_source {
                Some(Source::NextPC) => IDENTITY_NEXT_PC,
                Some(Source::FallThroughPC) => 1 << STATIC_NEXT_PC_SHIFT,
                Some(Source::PCPlusImm) => 2 << STATIC_NEXT_PC_SHIFT,
                Some(Source::PC) => 3 << STATIC_NEXT_PC_SHIFT,
                _ => 0,
            };
            let [left, right, out] = forms.map(|form| append_form(&mut words, form));
            let rd = append_form(&mut words, line.rd_expected);
            let next_pc = append_form(&mut words, line.next_pc_expected);
            let control = append_form(&mut words, line.control);
            let shift = match line.shift {
                Some(shift) => {
                    append_positions(&mut words, 64, |pos| shift_form(shift.kind, pos).ok())?
                }
                None => 0,
            };
            let access = match line.access.and_then(|access| access.kind) {
                Some(access) if access.is_store() => {
                    tags |= STORE_FORM;
                    append_positions(&mut words, 8, |pos| {
                        store_form_for(access, pos, configuration).ok()
                    })?
                }
                Some(access) => append_positions(&mut words, 8, |pos| {
                    load_form_for(access, pos, configuration).ok()
                })?,
                None => 0,
            };
            if let Some(control) = line.crossing_control {
                for pos in 0..8 {
                    tags |=
                        u64::from(control.evaluate(1 << pos) != 0) << (pos + CROSSING_MASK_SHIFT);
                }
            }
            if line.crossing_control.is_some()
                || kind == 3
                || shift != 0
                || access != 0
                || forms
                    .into_iter()
                    .chain([line.rd_expected, line.next_pc_expected, line.control])
                    .flatten()
                    .any(|term| matches!(term.source(), Source::Pos | Source::RamAddress))
            {
                tags |= NEEDS_POSITION;
            }
            let record = lines + variant.index() * LINE_WORDS;
            words
                .get_mut(record..record + LINE_WORDS)?
                .copy_from_slice(&[tags, left, right, out, rd, next_pc, control, shift, access]);
        }
        (words.len() <= capacity).then_some(Self {
            words,
            bytecode_rows: bytecode.len() as u64,
            lowest_address: layout.lowest_address(),
            branch,
            delayed: u32::from(configuration.zicclsm()),
            keys_differ: u32::try_from(layout.keys_differ()).ok()?,
            should_branch: u32::try_from(layout.should_branch()).ok()?,
            jalr_low_bit: u32::try_from(layout.jalr_low_bit()).ok()?,
            ram_chunks: ram_chunks.len() as u32,
            ram,
            pos: pos.map(chunk_word),
        })
    }

    fn zero_suffix(&self, suffix: ConstantSuffix) -> Option<usize> {
        if self.delayed != 0 {
            return None;
        }
        let index = suffix.index as usize;
        if index >= self.bytecode_rows as usize {
            return None;
        }
        let row = index * BYTECODE_WORDS;
        let code = *self.words.get(row)?;
        let variant = usize::try_from(code >> 1).ok()?.checked_sub(1)?;
        let line = self.bytecode_rows as usize * BYTECODE_WORDS + variant * LINE_WORDS;
        (code & 1 == 0
            && self.words.get(line)? & DIRECT_PC != 0
            && suffix.words[TraceLayout::rd_pre_value()] == suffix.words[TraceLayout::inc_word()]
            && suffix.words[TraceLayout::next_pc()] == *self.words.get(row + 4)?)
        .then_some(suffix.start)
    }

    fn words(&self) -> &[u64] {
        &self.words
    }

    fn args(&self, buffers: ResidentBuffers, cycles: usize, patch_limit: usize) -> ResidentArgs {
        ResidentArgs {
            buffers,
            cycles: cycles as u64,
            bytecode_rows: self.bytecode_rows,
            lowest_address: self.lowest_address,
            branch: self.branch,
            control_mask: (1 << CONTROL_RESIDUAL_BITS) - 1,
            delayed: self.delayed,
            keys_differ: self.keys_differ,
            should_branch: self.should_branch,
            jalr_low_bit: self.jalr_low_bit,
            ram_chunks: self.ram_chunks,
            ram: self.ram,
            pos: self.pos,
            patch_limit: u32::try_from(patch_limit).unwrap_or(u32::MAX),
            variants: Variant::COUNT as u32,
            descriptor_words: self.words.len() as u32,
            crossing_bit: 1 << CrossingControl::BIT,
            crossings_bound: 0,
            crossings: [0; 2],
            history_fault: 0,
        }
    }
}

fn chunk_word(chunk: Chunk) -> u32 {
    u32::from(chunk.start()) | (u32::from(chunk.bits()) << 16)
}

fn full_word(form: &[Term]) -> Option<Source> {
    let [term] = form else { return None };
    (term.from() == 0 && term.to() == 0 && term.length() == 64 && !term.fill())
        .then_some(term.source())
}

fn append_form(words: &mut Vec<u64>, form: &[Term]) -> u64 {
    if form.is_empty() {
        return 0;
    }
    if let Some(source) = full_word(form) {
        return DIRECT_FORM | source as u64;
    }
    let start = words.len() as u64;
    words.extend(form.iter().map(|term| {
        term.source() as u64
            | (u64::from(term.from()) << 8)
            | (u64::from(term.to()) << 16)
            | (u64::from(term.length()) << 24)
            | (u64::from(term.fill()) << 32)
    }));
    start | ((form.len() as u64) << 32)
}

fn append_positions(
    words: &mut Vec<u64>,
    count: u8,
    form_at: impl Fn(u8) -> Option<ShortForm>,
) -> Option<u64> {
    let start = words.len();
    words.resize(start + usize::from(count), 0);
    for position in 0..count {
        let form = append_form(words, form_at(position)?.terms());
        *words.get_mut(start + usize::from(position))? = form;
    }
    Some(start as u64)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ResidentBuffers {
    rows: u64,
    trace: [u64; 8],
    index: u64,
    descriptor: u64,
    words: u64,
    flags: u64,
    status: u64,
    patches: u64,
}

impl ResidentBuffers {
    fn matches_trace(&self, index: &DeviceTable<u32>, words: &[DeviceTable<u64>]) -> bool {
        self.index == index.device().addr() as u64
            && self.trace.len() == words.len()
            && self
                .trace
                .iter()
                .zip(words)
                .all(|(&ptr, word)| ptr == word.device().addr() as u64)
    }
}

#[repr(C)]
struct ResidentArgs {
    buffers: ResidentBuffers,
    cycles: u64,
    bytecode_rows: u64,
    lowest_address: u64,
    branch: u64,
    control_mask: u64,
    delayed: u32,
    keys_differ: u32,
    should_branch: u32,
    jalr_low_bit: u32,
    ram_chunks: u32,
    ram: [u32; MAX_CHUNKS],
    pos: [u32; 2],
    patch_limit: u32,
    variants: u32,
    descriptor_words: u32,
    crossing_bit: u32,
    crossings_bound: u32,
    crossings: [u64; 2],
    history_fault: u64,
}

const _: () = assert!(size_of::<ResidentArgs>() == 280);

impl ResidentArgs {
    fn bind_crossing_maps(
        &mut self,
        ctx: &ProofContext,
        maps: &CrossingMaps,
        trace: &ExpandedTrace,
        expected_invocation: u64,
    ) -> Result<Vec<DeviceTable<F128>>, OuterError> {
        let log_t = self.cycles.trailing_zeros() as usize;
        if self.delayed == 0
            || self.crossings_bound != 0
            || !self.cycles.is_power_of_two()
            || !self.buffers.matches_trace(trace.index(), trace.words())
            || !maps.matches_trace(ctx, trace, log_t, expected_invocation)
            || maps.fault_address.is_null()
        {
            return Err(OuterError::Relation);
        }
        self.crossings_bound = 1;
        self.crossings = [maps.addresses[0] as u64, maps.addresses[1] as u64];
        self.history_fault = maps.fault_address as u64;
        let mut leases = Vec::with_capacity(4 + trace.words().len());
        leases.extend(maps.maps.iter().flatten().cloned());
        leases.push(maps.fault.clone());
        leases.push(trace.index().ordered_fields());
        leases.extend(trace.words().iter().map(DeviceTable::ordered_fields));
        Ok(leases)
    }

    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
    fn bind_maps(
        &mut self,
        ctx: &ProofContext,
        records: [Option<(usize, usize)>; 2],
        maps: [Option<&DeviceTable<u64>>; 2],
        fault: &DeviceTable<u32>,
    ) -> Result<Vec<DeviceTable<F128>>, OuterError> {
        if self.delayed == 0
            || self.crossings_bound != 0
            || !self.cycles.is_power_of_two()
            || fault.is_empty()
            || !fault.is_read_only()
            || !ctx.same_context(&fault.ctx)
        {
            return Err(OuterError::Relation);
        }
        let words = self.cycles.div_ceil(64) as usize;
        let mut remaining = self.cycles as usize;
        for (record, map) in records.into_iter().zip(maps) {
            match (record, map) {
                (None, None) => {}
                (Some((log, live)), Some(map))
                    if log <= self.cycles.ilog2() as usize
                        && (1..=1usize << log).contains(&live)
                        && live <= remaining
                        && map.len() == words
                        && map.is_read_only()
                        && !map.lease.same_claim(&fault.lease)
                        && ctx.same_context(&map.ctx) =>
                {
                    remaining -= live;
                }
                _ => return Err(OuterError::Relation),
            }
        }
        if let [Some(load), Some(store)] = maps {
            if load.lease.same_claim(&store.lease) {
                return Err(OuterError::Relation);
            }
        }
        self.crossings = maps.map(|map| map.map_or(0, |table| table.device().addr() as u64));
        self.history_fault = fault.device().addr() as u64;
        self.crossings_bound = 1;
        Ok(maps
            .into_iter()
            .flatten()
            .map(DeviceTable::ordered_fields)
            .chain([fault.ordered_fields()])
            .collect())
    }
}

fn resident_count(receipt: &[F128]) -> Option<usize> {
    let [status] = receipt else { return None };
    u32::try_from(status.to_raw())
        .ok()
        .map(|count| count as usize)
}

#[cfg(feature = "cuda")]
#[expect(unsafe_code, reason = "CUDA C ABI launch over leased resident tables")]
unsafe fn launch_resident(args: &ResidentArgs, stream: *mut c_void) -> i32 {
    crate::device::resident_launch_called("bjg_outer_resident");
    // SAFETY: caller leases all inputs, outputs, crossing maps, and status.
    unsafe { bjg_outer_resident(args, stream) }
}

#[cfg(not(feature = "cuda"))]
#[expect(unsafe_code, reason = "matches the CUDA launcher signature")]
unsafe fn launch_resident(_: &ResidentArgs, _: *mut c_void) -> i32 {
    crate::device::resident_unlinked()
}

const SPARSE_THREADS: usize = 256;
const SPARSE_MAX_ROUNDS: usize = 44;
const SPARSE_NODES: usize = 8;
const SPARSE_TABLES: usize = 8;

#[derive(Clone, Copy)]
#[repr(C)]
struct SparseArgs {
    pointers: [u64; SPARSE_TABLES],
    member: [u64; 7],
    tiles: u64,
    history: u64,
    round: u64,
    op: u64,
    point: [[u64; 2]; SPARSE_MAX_ROUNDS],
    dummy: [u64; 5],
}
const _: () = assert!(size_of::<SparseArgs>() == 896);

#[derive(Clone, Copy)]
pub(in crate::backend) enum Records<'a> {
    Placed(&'a PlacedLease),
}

pub(in crate::backend) struct SparseReplay<'a> {
    pub(in crate::backend) rows: ScatterRows<'a>,
    pub(in crate::backend) writer: Option<Arc<JointOuter>>,
}

#[derive(Debug)]
pub(in crate::backend) struct PlacedLease {
    pub(in crate::backend) rows: PlacedRows,
    pub(in crate::backend) writer: Option<Arc<JointOuter>>,
}

#[derive(Debug)]
pub(in crate::backend) struct PlacedCarry {
    proof: ProofScope,
    claim: RowsClaim,
    slab: DeviceTable<F128>,
}

impl PlacedCarry {
    pub(in crate::backend) fn retired(&self) -> bool {
        self.claim.retired()
    }
}

impl CudaSession<'_> {
    pub(in crate::backend) fn retain_placed(&self, lease: PlacedLease) -> Result<(), BitzError> {
        let mut slot = self
            .placed_carry
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_some() || lease.rows.rows.retired() {
            return Err(BitzError::Shape);
        }
        *slot = Some(PlacedCarry {
            proof: lease.rows.proof(),
            claim: lease.rows.rows,
            slab: lease.rows.slab,
        });
        Ok(())
    }

    pub(in crate::backend) fn placed_for_reduction(
        &self,
        proof: ProofScope,
    ) -> Result<Option<PlacedCarry>, BitzError> {
        let mut slot = self
            .placed_carry
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.as_ref().is_some_and(|carry| {
            carry.proof != proof
                || carry.retired()
                || !carry.claim.belongs_to(self.context.whir_workspace())
                || !carry.slab.ctx.same_context(&self.context)
                || !carry.slab.is_read_only()
        }) {
            return Err(BitzError::Shape);
        }
        Ok(slot.take())
    }

    pub(in crate::backend) fn install_placed_sparse<R>(
        &self,
        input: SparseReplay<'_>,
        layout: &FoldedRecordLayout,
        slab: &DeviceTable<F128>,
        submit: impl FnOnce(&PlacedRows) -> Result<R, BitzError>,
    ) -> Result<R, BitzError> {
        let SparseReplay { rows, writer } = input;
        self.bind_scope(rows.proof).map_err(|_| BitzError::Shape)?;
        let rows = PlacedRows::bind(&self.context, rows, layout, slab)
            .map_err(|error| BitzError::Device(Box::new(error)))?;
        let mut slot = self
            .placed_sparse
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_some()
            || rows.rows.retired()
            || self
                .placed_carry
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_some()
        {
            return Err(BitzError::Shape);
        }
        let result = submit(&rows)?;
        if rows.rows.retired() {
            return Err(BitzError::Shape);
        }
        *slot = Some(PlacedLease { rows, writer });
        Ok(result)
    }
}

type Stamp = [u64; 6];
const STAMP_FIELDS: usize = size_of::<Stamp>() / size_of::<F128>();

#[derive(Clone, Copy)]
#[repr(C)]
struct Terminal {
    destination: u64,
    ticket: u64,
    source: u64,
    generation: u64,
    completed: u64,
}

impl Terminal {
    fn new(destination: u64, source: CompactSource) -> Result<Self, OuterError> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let ticket = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| OuterError::Relation)?;
        Ok(Self {
            destination,
            ticket,
            source: source.source_id,
            generation: source.epoch,
            completed: 0,
        })
    }

    fn publish<T>(
        self,
        members: usize,
        fault: u64,
        returned: Stamp,
        result: T,
    ) -> Result<T, OuterError> {
        if self.completed == 0
            || self.completed != members as u64
            || returned[..5]
                != [
                    self.ticket,
                    self.source,
                    self.generation,
                    fault,
                    self.completed,
                ]
        {
            return Err(OuterError::Relation);
        }
        if returned[5] != 0 {
            let code = u32::try_from(returned[5]).map_err(|_| OuterError::Relation)?;
            return Err(OuterError::Sumcheck(SumcheckError::backend(
                resident_fault(code),
            )));
        }
        Ok(result)
    }
}

#[derive(Debug)]
pub(crate) struct SparseLayout {
    pub(in crate::backend) member: MemberShape,
    first: usize,
    descriptor: [u64; 7],
    plan: Box<FactorPlan>,
    tables: [TableId<F128>; SPARSE_TABLES - 1],
    completion: Option<Box<JointLayout>>,
    lengths: [usize; SPARSE_TABLES],
}

impl SparseLayout {
    pub(crate) fn placed(
        shape: &mut Shape,
        geometry: &PlacedGeometry<'_>,
        classes: &[PieceClass],
        windows: &[[u64; 10]],
    ) -> Result<Vec<Self>, BitzError> {
        let integer = geometry.layout;
        if geometry.sparse.members().is_empty() {
            return Ok(Vec::new());
        }
        let mut completion = Some(Box::new(JointLayout::new(
            shape,
            geometry.sparse,
            geometry.auxiliary,
        )?));
        let catalogue = Catalogue {
            compact: CompactLayout::new(integer).map_err(|_| BitzError::Shape)?,
            plan: geometry.plan,
            classes,
            windows,
        };
        geometry
            .sparse
            .members()
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, member)| {
                let descriptor = sparse_descriptor(&member)?;
                let factors = FactorPlan::new(index, member.opcode(), descriptor, &catalogue)?;
                let lengths = factors.lengths(descriptor);
                Self::allocate(
                    shape,
                    integer,
                    member,
                    descriptor,
                    lengths,
                    Box::new(factors),
                    completion.take(),
                )
            })
            .collect()
    }

    fn allocate(
        shape: &mut Shape,
        integer: &IntegerLayout,
        member: MemberShape,
        descriptor: [u64; 7],
        lengths: [usize; SPARSE_TABLES],
        plan: Box<FactorPlan>,
        completion: Option<Box<JointLayout>>,
    ) -> Result<Self, BitzError> {
        let member_opcode = member.opcode();
        let mut table = |index: usize| shape.table(lengths[index], OUTER..=OUTER);
        Ok(Self {
            completion,
            member,
            first: integer
                .m_blocks()
                .take_while(|(opcode, _)| *opcode != member_opcode)
                .map(|(_, block)| block.records as usize)
                .sum(),
            descriptor,
            lengths,
            plan,
            tables: [
                table(1)?,
                table(2)?,
                table(3)?,
                table(4)?,
                table(5)?,
                table(6)?,
                table(7)?,
            ],
        })
    }
}

fn key_code(key: Key) -> u64 {
    let index = |word| match word {
        RecordWord::Rs1 => 0_u64,
        RecordWord::Rs2 => 1,
        RecordWord::Rd => 2,
        RecordWord::Advice => 3,
    };
    match key {
        Key::Word(word) => index(word),
        Key::Complement { word, sign } => index(word) | (index(sign) << 2) | 16,
    }
}

fn sparse_descriptor(member: &MemberShape) -> Result<[u64; 7], BitzError> {
    let block = member.block();
    let opcode = member.opcode();
    if block.records == 0
        || member.degrees().len() > SPARSE_MAX_ROUNDS
        || block.records > 1 << block.log_capacity
    {
        return Err(BitzError::Shape);
    }
    let (kind, left, right) = if let EndpointValues::Decoder(_) = member.endpoint() {
        (2, 0, 0)
    } else {
        let c = opcode.class().comparison().ok_or(BitzError::Shape)?;
        (
            u64::from(matches!(
                member.endpoint(),
                EndpointValues::SignedComparison(_)
            )),
            key_code(c.left),
            key_code(c.right),
        )
    };
    Ok([
        kind,
        member.bit_rounds() as u64,
        block.log_capacity as u64,
        block.records,
        u64::from(opcode.width().bits()),
        left,
        right,
    ])
}

struct Catalogue<'a> {
    compact: CompactLayout,
    plan: &'a BitzPlan,
    classes: &'a [PieceClass],
    windows: &'a [[u64; 10]],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct FactorWindow {
    base: u64,
    first_rank: u32,
    height_log: u8,
    start: u8,
    width: u8,
    stride_log: u8,
    low_log: u8,
    gap: u8,
    reserved: [u8; 6],
}

#[derive(Debug)]
#[repr(C)]
struct FactorPlan {
    ordinal: u64,
    row_log: u64,
    column_log: u64,
    pieces: [u64; 2],
    count: u64,
    windows: [FactorWindow; 2 * MAX_TERMS],
}
const _: () = assert!(size_of::<FactorPlan>() == 3120);

impl FactorPlan {
    fn new(
        ordinal: usize,
        opcode: MOpcode,
        member: [u64; 7],
        catalogue: &Catalogue<'_>,
    ) -> Result<Self, BitzError> {
        let [kind, _, log, _, width, ..] = member;
        let mut out = Self {
            ordinal: ordinal as u64,
            row_log: 0,
            column_log: 0,
            pieces: [0; 2],
            count: 0,
            windows: [FactorWindow::default(); 2 * MAX_TERMS],
        };
        if kind != 2 {
            return Ok(out);
        }
        let Catalogue {
            compact,
            plan,
            classes,
            windows,
        } = catalogue;
        let level = plan.schedule.levels.first().ok_or(BitzError::Shape)?;
        out.row_log = u64::from(level.r());
        out.column_log = u64::from(level.column_log());
        for (gap, class) in [PieceClass::Quotient(opcode), PieceClass::Gap(opcode)]
            .into_iter()
            .enumerate()
        {
            let piece = classes
                .iter()
                .position(|c| *c == class)
                .ok_or(BitzError::Shape)? as u64;
            out.pieces[gap] = piece;
            let mut seen = vec![0u64; compact.blocks().len()];
            for &[_, _, r, _, _, _, logical, start, n, step] in
                windows.iter().filter(|w| w[0] == piece)
            {
                let rect = compact.rectangles.get(r as usize).ok_or(BitzError::Shape)?;
                let block = compact.block(rect.block).ok_or(BitzError::Shape)?;
                let height = block.log_capacity;
                if n == 0
                    || start + n > width
                    || step != 1
                    || rect.log_size != rect.log_width + height
                    || height > log as usize
                    || block.opcode() != Some(opcode)
                {
                    return Err(BitzError::Shape);
                }
                let mask = (u64::MAX >> (64 - n)) << start;
                let covered = seen.get_mut(rect.block).ok_or(BitzError::Shape)?;
                if mask & *covered != 0 {
                    return Err(BitzError::Shape);
                }
                *covered |= mask;
                let stride_log = rect.log_width as u64;
                let low_log = rectangle_low_log(out.row_log as usize, rect.log_width, height);
                let window = out
                    .windows
                    .get_mut(out.count as usize)
                    .ok_or(BitzError::Shape)?;
                *window = FactorWindow {
                    base: rect.offset + (logical - u64::from(rect.first_bit)),
                    first_rank: u32::try_from(
                        compact.rank_start(rect.block).ok_or(BitzError::Shape)?,
                    )
                    .map_err(|_| BitzError::Shape)?,
                    height_log: height as u8,
                    start: start as u8,
                    width: n as u8,
                    stride_log: stride_log as u8,
                    low_log: low_log as u8,
                    gap: gap as u8,
                    reserved: [0; 6],
                };
                out.count += 1;
            }
            let expected = u64::MAX >> (64 - width + gap as u64);
            if compact
                .blocks()
                .zip(seen)
                .any(|(block, covered)| block.opcode() == Some(opcode) && covered != expected)
            {
                return Err(BitzError::Shape);
            }
        }
        Ok(out)
    }

    fn lengths(&self, member: [u64; 7]) -> [usize; SPARSE_TABLES] {
        let log = member[2] as usize;
        let (metadata, fields) = if member[0] != 2 {
            (0, log + 192)
        } else {
            (
                3 + 8 * self.count as usize,
                self.windows[..self.count as usize]
                    .iter()
                    .map(|w| usize::from(w.height_log - w.low_log) + 1 + (64usize << w.low_log))
                    .sum(),
            )
        };
        let mut lengths = Program::sizes(member, metadata, fields);
        lengths[4] += 4;
        lengths
    }
}

struct Program;

impl Program {
    #[cfg(feature = "cuda")]
    fn decoder(width: u64, weights: &DecoderWeights) -> Result<(Vec<u64>, Vec<F128>), BitzError> {
        let mut metadata = Vec::new();
        let mut fields = Vec::new();
        let rows = weights.bit_rows().map_err(|_| BitzError::Shape)?;
        let factors = rows.record_supports();
        let groups = rows.coefficient_groups();
        metadata.extend([width, factors.len() as u64, groups.len() as u64]);
        for factor in factors {
            metadata.extend([
                factor.start as u64,
                factor.low_log as u64,
                factor.point.len() as u64,
                fields.len() as u64,
            ]);
            fields.extend_from_slice(factor.point);
        }
        for group in groups {
            let offset = fields.len() as u64;
            metadata.extend([
                group.factor as u64,
                u64::from(group.source == DecoderSource::Gap),
                offset,
                offset + 1,
            ]);
            fields.push(group.coefficient);
            fields.extend_from_slice(group.rows.as_flattened());
        }
        Ok((metadata, fields))
    }

    fn sizes(descriptor: [u64; 7], metadata: usize, fields: usize) -> [usize; SPARSE_TABLES] {
        let [kind, _, log, live, ..] = descriptor;
        let live = live as usize;
        let history = if kind == 2 {
            128 * 64
        } else {
            3 * 64 * 16 * 16 + 64 * 8
        };
        let bank = if log == 0 {
            1
        } else if kind == 2 {
            4 * live
        } else {
            8 * live.div_ceil(2)
        };
        [
            (live * 5).div_ceil(2),
            metadata.div_ceil(2).max(1),
            fields.max(1),
            1,
            history,
            bank,
            SPARSE_NODES * live.div_ceil(SPARSE_THREADS),
            SPARSE_NODES,
        ]
    }
}

fn pack(words: &[u64]) -> Vec<F128> {
    words
        .chunks(2)
        .map(|pair| from_limbs([pair[0], pair.get(1).copied().unwrap_or(0)]))
        .collect()
}

fn raw_record(r: Record) -> [u64; 5] {
    [
        r.rs1,
        r.rs2,
        r.rd,
        r.advice,
        u64::from(r.position)
            | (u64::from(r.zero_divisor) << 8)
            | (u64::from(r.overflow) << 9)
            | (u64::from(r.keys_differ) << 10),
    ]
}

#[derive(Debug, thiserror::Error)]
#[error("placed sparse members require the shared outer device writer")]
struct MissingSparseWriter;

struct SparseMember<'a> {
    plan: &'a FactorPlan,
    first: u64,
    pointers: u64,
    tables: Vec<DeviceTable<F128>>,
    args: SparseArgs,
    shape: &'a MemberShape,
}

impl<'a> SparseMember<'a> {
    fn reserve(
        ctx: &ProofContext,
        layout: &'a SparseLayout,
        first: u64,
        pointers: u64,
    ) -> Result<Self, OuterError> {
        let plan = &layout.plan;
        let lengths = layout.lengths;
        let descriptor = layout.descriptor;
        let mut args = SparseArgs {
            pointers: [0; SPARSE_TABLES],
            member: descriptor,
            tiles: 0,
            history: lengths[4] as u64,
            round: 0,
            op: 0,
            point: [[0; 2]; SPARSE_MAX_ROUNDS],
            dummy: raw_record(if descriptor[0] == 2 {
                Record::default()
            } else {
                layout.member.opcode().dummy()
            }),
        };
        let mut tables = Vec::with_capacity(SPARSE_TABLES - 1);
        for (i, id) in (1..SPARSE_TABLES).zip(layout.tables) {
            let table = ctx.reserve(id, lengths[i])?;
            args.pointers[i] = table.device().addr() as u64;
            tables.push(table);
        }
        Ok(Self {
            plan,
            first,
            pointers,
            tables,
            args,
            shape: &layout.member,
        })
    }

    fn attach(
        &mut self,
        ctx: &ProofContext,
        slots: &SparseSlots,
        draws: &DeviceTable<F128>,
        start: usize,
        decoder: Option<&Decoder>,
        claim: F128,
    ) -> Result<(), OuterError> {
        let inputs = ctx.reserve(
            slots.inputs,
            4 + slots.draws.len() + if decoder.is_some() { 3 } else { 0 },
        )?;
        let point = ctx.reserve(slots.point, self.shape.degrees().len() + 1)?;
        if let Some(d) = decoder {
            ctx.write_host_at(&self.tables[0], 0, &pack(&d.metadata))?;
            ctx.write_host_at(&self.tables[1], 0, &d.fields)?;
            ctx.write_host_at(
                &inputs,
                4 + slots.draws.len(),
                &[from_limbs(self.plan.pieces), d.values[0], d.values[1]],
            )?;
        }
        self.args.point[0] = [inputs.device().addr() as u64, inputs.len() as u64];
        self.args.point[1] = [self.plan.ordinal, 0];
        self.args.point[2] = [
            draws
                .device()
                .cast::<F128>()
                .wrapping_add(start + slots.draws.start)
                .addr() as u64,
            slots.draws.len() as u64,
        ];
        self.args.point[3] = limbs(claim);
        self.args.pointers[0] = point.device().addr() as u64;
        self.tables.extend([inputs, point]);
        Ok(())
    }
}

pub(in crate::backend) fn lower<'a>(
    ctx: &ProofContext,
    members: &mut [Box<dyn HostedProver>],
    layouts: &'a [SparseLayout],
    records: Option<Records<'a>>,
) -> Result<Option<SparseWriter<'a>>, OuterError> {
    if let (Some(Records::Placed(lease)), Some(first)) = (records, layouts.first()) {
        let writer = lease
            .writer
            .as_deref()
            .ok_or_else(|| OuterError::Sumcheck(SumcheckError::backend(MissingSparseWriter)))?;
        let plan = first.completion.as_deref().ok_or(OuterError::Relation)?;
        if !plan.joint.accepts(members) {
            return Err(OuterError::Relation);
        }
        return SparseWriter::new(ctx, &lease.rows, writer, layouts, plan).map(Some);
    }
    if !layouts.is_empty() {
        return Err(OuterError::Relation);
    }
    Ok(None)
}

#[derive(Debug)]
pub(crate) struct JointBatch {
    schedule: RecordSchedule,
    decl: BatchDecl,
    lowered: LoweredSchedule,
    core: CoreStorage,
    unit: TableId<F128>,
    reply: TableId<F128>,
    products: Vec<ProductSlot>,
    records: RecordEntries,
}

#[derive(Debug)]
struct ProductSlot {
    capacity: usize,
    degrees: Vec<usize>,
    ids: RecordIds,
}

#[derive(Debug)]
struct JointLayout {
    joint: Arc<JointBatch>,
    completion: TableId<F128>,
    slots: Vec<SparseSlots>,
    prologue: SchedulePlan,
}

#[derive(Debug)]
struct SparseSlots {
    point: TableId<F128>,
    inputs: TableId<F128>,
    draws: Range<usize>,
}

fn placed_windows(geometry: &SparseGeometry) -> impl Iterator<Item = (&[usize], usize)> {
    let widths = geometry
        .members()
        .iter()
        .map(|m| m.endpoint().values().len())
        .chain([PARTIALS]);
    geometry.degrees().zip(widths)
}

fn plain_phases(degrees: &[u8]) -> Vec<PhaseDecl> {
    let mut phases: Vec<PhaseDecl> = Vec::new();
    for &degree in degrees {
        if let Some(last) = phases.last_mut().filter(|p| p.degree == degree) {
            last.rounds += 1;
        } else {
            phases.push(PhaseDecl {
                name: "hosted",
                rounds: 1,
                degree,
                kind: PhaseKind::Plain { summand: None },
                expr: None,
            });
        }
    }
    phases
}

fn joint_batch_decl(
    log_t: usize,
    schedule: &RecordSchedule,
    name: &'static str,
) -> Result<BatchDecl, ScheduleError> {
    let malformed = || ScheduleError::at(0, Failure::TableShape);
    let mut scheduled = schedule.members();
    let (_, native_member) = scheduled.next().ok_or_else(malformed)?;
    if native_member.degrees.len() != OUTER_ROW_VARS + log_t
        || native_member.outputs != OUTER_OUTPUTS
    {
        return Err(malformed());
    }
    let mut decl_members = vec![spartan_outer_member(log_t, native_member.offset)];
    for (_, member) in scheduled {
        decl_members.push(MemberDecl {
            name: "hosted",
            offset: member.offset,
            phases: plain_phases(&member.degrees),
            eval: EvalDecl {
                name: "hosted",
                count: member.outputs,
            },
            initial_claim_known: false,
        });
    }
    Ok(BatchDecl {
        name,
        members: decl_members,
    })
}

impl JointBatch {
    pub(crate) fn new(
        shape: &mut Shape,
        geometry: Option<&SparseGeometry>,
        records: Option<&RecordEntries>,
        _placed: bool,
    ) -> Result<Self, BitzError> {
        let log_t = shape.log_t() as usize;
        let native = SpartanLaneBatchSumchecks::<F128>::for_geometry(log_t)
            .map_err(|_| BitzError::Shape)?
            .degree_schedule()
            .map_err(|_| BitzError::Shape)?;
        let mut products = Vec::new();
        if let Some(records) = records {
            for (family, rounds) in gf::rounds(records) {
                let capacity = usize::try_from(records.family_capacity(family))
                    .map_err(|_| BitzError::Shape)?;
                products.push(ProductSlot {
                    capacity,
                    degrees: gf::degrees(rounds),
                    ids: RecordIds::outer_product(shape, rounds, capacity, OUTER..=OUTER)?,
                });
            }
        }
        let (degrees, widths): (Vec<_>, Vec<_>) = geometry
            .into_iter()
            .flat_map(placed_windows)
            .chain(products.iter().map(|p| (p.degrees.as_slice(), 4)))
            .unzip();
        let schedule =
            RecordSchedule::from_windows(&boolean_rounds(&native), OUTPUTS, &degrees, &widths)?;
        let decl = joint_batch_decl(log_t, &schedule, "spartan.outer.joint")?;
        let lowered =
            LoweredSchedule::lower(schedule.schedule(), &decl).map_err(|_| BitzError::Shape)?;
        let core =
            CoreStorage::declare(shape, &lowered, OUTER..=OUTER).map_err(|_| BitzError::Shape)?;
        let unit = shape.table(1, OUTER..=OUTER)?;
        let reply = shape.table(REPLY_FIELDS, OUTER..=OUTER)?;
        Ok(Self {
            schedule,
            decl,
            lowered,
            core,
            unit,
            reply,
            products,
            records: records.cloned().unwrap_or_default(),
        })
    }

    pub(in crate::backend) fn accepts(&self, members: &[Box<dyn HostedProver>]) -> bool {
        let non_products = members
            .iter()
            .take_while(|member| member.outer_product().is_none())
            .count();
        let Some((other, products)) = members.split_at_checked(non_products) else {
            return false;
        };
        products.len() == self.products.len()
            && other.iter().all(|member| {
                matches!(
                    member.device_spec(),
                    Some(HostedDeviceSpec::Sparse(_) | HostedDeviceSpec::ResidentAuxiliary)
                )
            })
            && products.iter().zip(&self.products).all(|(member, slot)| {
                member.outer_product().is_some_and(|product| {
                    product.rows.len() <= slot.capacity
                        && product.tau.len() == slot.degrees.len()
                        && member.degrees() == slot.degrees.as_slice()
                        && member.num_rounds() == slot.degrees.len()
                        && !member.exits()
                        && !member.absorbs_input()
                        && member.input_claim() == F128::default()
                })
            })
    }

    fn windows(&self) -> Vec<(Vec<usize>, usize)> {
        let window = |(_, m): (_, &ScheduledMember)| {
            (
                m.degrees.iter().map(|&d| usize::from(d)).collect(),
                m.outputs,
            )
        };
        self.schedule.members().skip(1).map(window).collect()
    }
}

impl JointLayout {
    fn new(
        shape: &mut Shape,
        geometry: &SparseGeometry,
        auxiliary: Option<&AuxSource>,
    ) -> Result<Self, BitzError> {
        if geometry.degrees().count() != geometry.members().len() + usize::from(auxiliary.is_some())
        {
            return Err(BitzError::Shape);
        }
        let joint = match &shape.outer_products {
            Some(products) => Arc::clone(products),
            None => Arc::new(JointBatch::new(shape, Some(geometry), None, true)?),
        };
        let mut planned = joint.schedule.members().skip(1);
        for (degrees, width) in placed_windows(geometry) {
            let (_, member) = planned.next().ok_or(BitzError::Shape)?;
            let rounds = member.degrees.iter().copied().map(usize::from);
            if member.outputs != width || !rounds.eq(degrees.iter().copied()) {
                return Err(BitzError::Shape);
            }
        }
        if planned.count() != joint.products.len() {
            return Err(BitzError::Shape);
        }
        let mut slots = Vec::with_capacity(geometry.members().len());
        for (member, draws) in geometry.member_draws() {
            let decoder = matches!(member.endpoint(), EndpointValues::Decoder(_));
            slots.push(SparseSlots {
                point: shape.table(member.degrees().len() + 1, OUTER..=OUTER)?,
                inputs: shape
                    .table(4 + draws.len() + if decoder { 3 } else { 0 }, OUTER..=OUTER)?,
                draws,
            });
        }
        let count =
            u32::try_from(geometry.prologue_draws(auxiliary)).map_err(|_| BitzError::Shape)?;
        let mut builder = Schedule::builder(count, 0, 1);
        let bits = geometry.prologue_bits().map_err(|_| BitzError::Shape)?;
        builder
            .push(Op::Grind { bits, nonce: 0 })
            .map_err(|_| BitzError::Shape)?;
        builder
            .push(Op::Squeeze {
                into: ValueRange {
                    start: 0,
                    len: count,
                },
            })
            .map_err(|_| BitzError::Shape)?;
        let prologue =
            SchedulePlan::new(shape, builder.build(None).map_err(|_| BitzError::Shape)?)?;
        Ok(Self {
            joint,
            completion: shape.table(STAMP_FIELDS, OUTER..=OUTER)?,
            slots,
            prologue,
        })
    }
}

struct Auxiliary {
    source: AuxSource,
    claims: Vec<AuxiliaryEndpoint>,
    before: BinaryJoltTranscript,
    rows: DeviceTable<[u64; 4]>,
    reduction: FoldedReduction,
    input: F128,
    gamma_start: usize,
}

struct Bound {
    prologue: SparsePrologue,
    draws: DeviceTable<F128>,
    start: usize,
    pieces: Vec<Option<Decoder>>,
    auxiliary: Option<Auxiliary>,
    publish: PlacedOutcomes,
}

struct Decoder {
    metadata: Vec<u64>,
    fields: Vec<F128>,
    values: [F128; 2],
}

#[cfg(feature = "cuda")]
impl Decoder {
    fn new(member: &MemberShape, pieces: &[BoundPiece]) -> Result<Self, BitzError> {
        use binary_jolt_verifier::bitz::{
            leaves::{PieceClass, PieceWeight},
            sparse::DecoderWeights,
        };
        let opcode = member.opcode();
        let mut terms = pieces.iter().filter(|p| {
            matches!(p.piece.class, PieceClass::Quotient(op) | PieceClass::Gap(op) if op == opcode)
        });
        let q = terms.next().ok_or(BitzError::Shape)?;
        let g = terms.next().ok_or(BitzError::Shape)?;
        if q.piece.class != PieceClass::Quotient(opcode)
            || g.piece.class != PieceClass::Gap(opcode)
            || terms.next().is_some()
        {
            return Err(BitzError::Shape);
        }
        let (PieceWeight::Original(qw), PieceWeight::Original(gw)) =
            (&q.piece.weight, &g.piece.weight)
        else {
            return Err(BitzError::Shape);
        };
        let width = opcode.width().bits();
        let weights = DecoderWeights::new(
            qw.clone(),
            gw.clone(),
            width as usize,
            member.block().log_capacity,
        )
        .map_err(|_| BitzError::Shape)?;
        let (metadata, fields) = Program::decoder(u64::from(width), &weights)?;
        Ok(Self {
            metadata,
            fields,
            values: [q.value, g.value],
        })
    }
}

#[derive(Default)]
pub(in crate::backend) struct JointOuter(Mutex<Option<Bound>>);
impl Debug for JointOuter {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("JointOuter").finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
impl JointOuter {
    pub(in crate::backend) fn bind(
        &self,
        ctx: &ProofContext,
        run: IntegerRun,
        prepared: PlacedGeometry<'_>,
        transcript: &mut impl PreparedTranscript,
        reduction: Option<&FoldedReduction>,
        layouts: &[SparseLayout],
    ) -> Result<IntegerRun, BitzError> {
        use crate::backend::pcs::CudaAuxiliaryCommitted;
        use binary_jolt_verifier::bitz::sparse::PROLOGUE_TAG;
        use jolt_transcript::Transcript;
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let layout = layouts
            .first()
            .and_then(|l| l.completion.as_deref())
            .ok_or(BitzError::Shape)?;
        if slot.is_some() || layout.slots.len() != layouts.len() {
            return Err(BitzError::Shape);
        }
        let mut before = replay_verifier(transcript.integer_prover_transcript());
        if prepared.sparse.prologue_loss() != 0 {
            before.append_bytes(PROLOGUE_TAG);
        }
        let initial = EndState::capture(&before).map_err(|_| BitzError::ScheduleReceipt)?;
        let (receipt, draws, start) = layout
            .prologue
            .prepare(ctx)?
            .draws(&initial, layout.prologue.value_count())?;
        let mut pieces = Vec::with_capacity(layouts.len());
        for l in layouts {
            if l.descriptor[0] != 2 {
                pieces.push(None);
                continue;
            }
            let decoder = Decoder::new(&l.member, run.placed_decoder())?;
            if decoder.metadata.len().div_ceil(2) > l.lengths[1]
                || decoder.fields.len() > l.lengths[2]
            {
                return Err(BitzError::Shape);
            }
            pieces.push(Some(decoder));
        }
        let nonce = *receipt
            .records
            .nonces
            .first()
            .ok_or(BitzError::ScheduleReceipt)?;
        let run = run
            .with_placed_outer(prepared, nonce, transcript)
            .map_err(|e| BitzError::Device(Box::new(e)))?;
        let (prologue, publish) = run.placed_outer().ok_or(BitzError::Shape)?;
        if !layouts
            .iter()
            .map(|l| &l.member)
            .eq(prologue.members().iter().map(|m| m.shape()))
        {
            return Err(BitzError::Shape);
        }
        let before = replay_verifier(transcript.integer_prover_transcript());
        let auxiliary = match (
            run.placed_auxiliary(transcript)
                .map_err(|e| BitzError::Device(Box::new(e)))?,
            reduction,
        ) {
            (Some(aux), Some(reduction)) => {
                let oracle = &aux
                    .state
                    .downcast_ref::<CudaAuxiliaryCommitted>()
                    .ok_or(BitzError::Shape)?
                    .oracle;
                let gamma_start = prepared.sparse.sparse_coordinates();
                if receipt.records.squeezed.get(gamma_start..) != Some(aux.gammas.as_slice()) {
                    return Err(BitzError::ScheduleReceipt);
                }
                Some(Auxiliary {
                    source: aux.source.clone(),
                    claims: aux.claims.to_vec(),
                    before,
                    rows: oracle.rows().clone(),
                    reduction: reduction.clone(),
                    input: aux.input,
                    gamma_start: start + gamma_start,
                })
            }
            (None, None) => None,
            _ => return Err(BitzError::Shape),
        };
        if EndState::capture(transcript.integer_prover_transcript())
            .map_err(|_| BitzError::ScheduleReceipt)?
            != receipt.end_state
        {
            return Err(BitzError::ScheduleReceipt);
        }
        *slot = Some(Bound {
            prologue: prologue.clone(),
            draws,
            start,
            pieces,
            auxiliary,
            publish,
        });
        Ok(run)
    }
}

pub(in crate::backend) struct SparseWriter<'a> {
    rows: &'a PlacedRows,
    plan: &'a JointLayout,
    bound: Bound,
    producers: Vec<SparseMember<'a>>,
    completion: DeviceTable<F128>,
}

impl<'a> SparseWriter<'a> {
    fn new(
        ctx: &ProofContext,
        rows: &'a PlacedRows,
        writer: &JointOuter,
        layouts: &'a [SparseLayout],
        plan: &'a JointLayout,
    ) -> Result<Self, OuterError> {
        let bound = writer
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or(OuterError::Relation)?;
        if !rows.slab.is_read_only()
            || !rows.slab.ctx.same_context(ctx)
            || !rows.rows.belongs_to(ctx.whir_workspace())
            || rows.rows.retired()
            || !bound.draws.is_read_only()
            || !bound.draws.ctx.same_context(ctx)
            || bound.start + plan.prologue.value_count() as usize > bound.draws.len()
            || bound.pieces.len() != layouts.len()
            || plan.slots.len() != layouts.len()
        {
            return Err(OuterError::Relation);
        }
        let mut producers = Vec::with_capacity(layouts.len());
        for (((l, slots), decoder), member) in layouts
            .iter()
            .zip(&plan.slots)
            .zip(&bound.pieces)
            .zip(bound.prologue.members())
        {
            let (first, pointers) = rows
                .span(l.member.opcode(), l.descriptor[3])
                .ok_or(OuterError::Relation)?;
            if first != l.first as u64
                || !rows.reader().contains_class(
                    rows.slab.device().addr() as u64,
                    rows.slab.len(),
                    first,
                    pointers,
                    l.descriptor[3],
                )
            {
                return Err(OuterError::Relation);
            }
            let mut p = SparseMember::reserve(ctx, l, first, pointers)?;
            p.attach(
                ctx,
                slots,
                &bound.draws,
                bound.start,
                decoder.as_ref(),
                member.input_claim(),
            )?;
            producers.push(p);
        }
        Ok(Self {
            rows,
            plan,
            bound,
            producers,
            completion: ctx.reserve(plan.completion, STAMP_FIELDS)?,
        })
    }

    fn joint(&self) -> &'a JointBatch {
        &self.plan.joint
    }

    fn validate_stamp(&self, terminal: Terminal) -> Result<(), OuterError> {
        let stamp = self
            .completion
            .to_host()?
            .into_iter()
            .flat_map(limbs)
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| OuterError::Relation)?;
        terminal.publish(
            self.producers.len(),
            self.rows.fault().device().addr() as u64,
            stamp,
            (),
        )?;
        if self.rows.rows.retired() {
            return Err(OuterError::Relation);
        }
        Ok(())
    }
}

struct Product {
    image: RecordImage,
    buffers: RecordBuffers,
}

impl ProductSlot {
    fn upload(&self, ctx: &ProofContext, member: &dyn HostedProver) -> Result<Product, OuterError> {
        let product = member.outer_product().ok_or(OuterError::Relation)?;
        let image = RecordImage::outer_product(product.tau, product.rows)
            .map_err(SumcheckError::backend)?;
        let buffers = RecordBuffers::upload(ctx, &image, &self.ids)?;
        Ok(Product { image, buffers })
    }
}

impl JointBatch {
    #[expect(
        clippy::too_many_arguments,
        reason = "the native lane, placed writer and queued products share one transcript"
    )]
    fn prove(
        &self,
        ctx: &ProofContext,
        outer_shape: &OuterShape,
        words: &DeviceTable<F128>,
        patches: &RowPatches,
        active_cycles: usize,
        mut writer: Option<SparseWriter<'_>>,
        queued: Vec<Box<dyn HostedProver>>,
        batch: &SpartanLaneBatchSumchecks<F128>,
        challenges: &SpartanLaneBatchChallenges<F128>,
        transcript: &mut BinaryJoltTranscript,
        out: &mut WireOutput,
    ) -> Result<DeviceOuterProof, OuterError> {
        if !self.accepts(&queued) {
            return Err(OuterError::Relation);
        }
        let non_products = queued
            .iter()
            .take_while(|member| member.outer_product().is_none())
            .count();
        let mut hosted_members = queued;
        let product_members = hosted_members.split_off(non_products);
        if product_members.len() != self.products.len() {
            return Err(OuterError::Relation);
        }
        let products = product_members
            .iter()
            .zip(&self.products)
            .map(|(member, slot)| slot.upload(ctx, member.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        if writer.is_none() {
            if !hosted_members.iter().all(|member| {
                matches!(
                    member.device_spec(),
                    Some(HostedDeviceSpec::ResidentAuxiliary)
                ) && !member.absorbs_input()
                    && !member.exits()
            }) {
                return Err(OuterError::Relation);
            }
            let actual_windows = hosted_members
                .iter()
                .chain(&product_members)
                .map(|member| member_window(member.as_ref()))
                .collect::<Option<Vec<_>>>()
                .ok_or(OuterError::Relation)?;
            if actual_windows != self.windows() {
                return Err(OuterError::Relation);
            }
            let inputs: Vec<F128> = hosted_members
                .iter()
                .map(|m| m.input_claim())
                .chain(std::iter::repeat_n(F128::default(), products.len()))
                .collect();
            let mut values = self.schedule.values(F128::default(), &inputs)?;
            let (run, hosted_final_claims) = {
                let mut hosted_refs: Vec<&mut dyn HostedProver> = hosted_members
                    .iter_mut()
                    .map(|m| m.as_mut() as &mut dyn HostedProver)
                    .collect();
                run_outer_engine_batch(
                    ctx,
                    self.core,
                    &self.decl,
                    &self.lowered,
                    outer_shape,
                    Some(self.unit),
                    self.reply,
                    words,
                    patches,
                    active_cycles,
                    batch.spartan_outer.tau(),
                    None,
                    &mut hosted_refs,
                    &products,
                    transcript,
                    &values,
                )?
            };
            return finish_hosted_replay(
                &self.schedule,
                &mut values,
                run,
                hosted_final_claims,
                batch.spartan_outer.tau(),
                hosted_members,
                product_members,
                transcript,
                out,
            );
        }
        if !hosted_members.is_empty() {
            return Err(OuterError::Relation);
        }
        let mut inputs = writer
            .iter()
            .flat_map(|w| w.bound.prologue.members())
            .map(|m| m.input_claim())
            .collect::<Vec<_>>();
        let mut auxiliary = writer
            .as_ref()
            .and_then(|w| w.bound.auxiliary.as_ref().map(|aux| (w, aux)))
            .map(|(w, aux)| {
                aux.reduction
                    .joint_member(
                        &aux.rows,
                        &aux.source,
                        &aux.claims,
                        (&w.bound.draws, aux.gamma_start),
                        aux.input,
                    )
                    .map_err(SumcheckError::backend)
            })
            .transpose()?;
        let stamp = if let Some(w) = &writer {
            let base = Terminal::new(w.completion.device().addr() as u64, w.rows.source())?;
            let expected = Terminal {
                completed: w.producers.len() as u64,
                ..base
            };
            Some((w, base, expected))
        } else {
            None
        };
        if let Some(aux) = &auxiliary {
            inputs.push(aux.input_claim());
        }
        let placed = inputs.len();
        for _ in &products {
            inputs.push(F128::default());
        }
        let mut values = self.schedule.values(F128::default(), &inputs)?;
        let mut verifier = replay_verifier(transcript);
        let (run, _) = {
            let mut aux_refs: Vec<&mut dyn HostedProver> = auxiliary
                .as_mut()
                .map(|m| m as &mut dyn HostedProver)
                .into_iter()
                .collect();
            run_outer_engine_batch(
                ctx,
                self.core,
                &self.decl,
                &self.lowered,
                outer_shape,
                Some(self.unit),
                self.reply,
                words,
                patches,
                active_cycles,
                batch.spartan_outer.tau(),
                stamp.as_ref().map(|&(w, base, _)| (w, base)),
                &mut aux_refs,
                &products,
                transcript,
                &values,
            )?
        };
        let (reduced, rounds) =
            replay_outer_run(&self.schedule, &mut values, run, transcript, out)?;
        if let Some((w, _, expected)) = stamp {
            w.validate_stamp(expected)?;
        }
        let wire = self.schedule.outputs(ScheduleSource::Native, &values)?;
        let [az, bz, cz] = wire.try_into().map_err(|_| OuterError::Relation)?;
        let lane = SpartanOuterOutputClaims { az, bz, cz };
        let claims = expand(&lane);
        let wires = (0..inputs.len())
            .map(|i| self.schedule.outputs(ScheduleSource::Record(i), &values))
            .collect::<Result<Vec<_>, _>>()?;
        let (placed_wires, product_wires) = wires.split_at(placed);
        let (prologue, aux) = match &mut writer {
            Some(w) => (Some(&w.bound.prologue), w.bound.auxiliary.as_mut()),
            None => (None, None),
        };
        let draw = aux
            .map(|aux| AuxDraw::new(&aux.source, &aux.claims, &mut aux.before))
            .transpose()
            .map_err(SumcheckError::backend)?;
        let taus = product_members
            .iter()
            .map(|member| Some(member.outer_product()?.tau.to_vec()))
            .collect::<Option<Vec<_>>>()
            .ok_or(OuterError::Relation)?;
        let shape = VerifierOuterShape {
            sparse: prologue.map_or(&[][..], SparsePrologue::members),
            auxiliary: draw.as_ref(),
            records: &self.records,
        };
        let outer = Outer::new(batch.clone(), challenges.clone(), taus, shape)
            .map_err(SumcheckError::backend)?;
        let fields = [az, bz, cz]
            .into_iter()
            .chain(wires.iter().flat_map(|w| w.iter().copied()))
            .collect();
        let mut evidence = Decoded::hosted("spartan.outer", &mut verifier, &rounds, fields);
        let instance = Instance::new(&outer).map_err(SumcheckError::backend)?;
        let checked =
            verify(instance, &mut evidence, &mut ClearDomain).map_err(SumcheckError::backend)?;
        let state = |t: &BinaryJoltTranscript| {
            EndState::capture(t).map_err(|kind| ScheduleError::at(0, kind))
        };
        if state(&verifier)? != state(transcript)? || checked.endpoints.len() != wires.len() {
            return Err(OuterError::Relation);
        }
        let slots = self
            .schedule
            .schedule()
            .batch_claim()
            .ok_or(OuterError::Relation)?;
        let positions = self
            .schedule
            .members()
            .map(|(source, _)| source)
            .collect::<Vec<_>>();
        let coefficient = |index: usize| {
            let position = positions
                .iter()
                .position(|&s| s == ScheduleSource::Record(index));
            let slot = u32::try_from(position.ok_or(OuterError::Relation)?)
                .map_err(|_| OuterError::Relation)?;
            values
                .read_field(slots.coefficients.start + slot)
                .map_err(|kind| OuterError::from(ScheduleError::at(0, kind)))
        };
        let mut endpoints = checked.endpoints;
        let outcomes = endpoints
            .drain(placed..)
            .zip(product_members)
            .zip(product_wires)
            .enumerate()
            .map(|(index, ((endpoint, member), wire))| {
                let outcome = complete_product_member(
                    member,
                    wire.to_vec(),
                    coefficient(placed + index)?,
                    &endpoint.point,
                    &reduced.point,
                )?;
                if outcome.coefficient * outcome.scale != endpoint.weight {
                    return Err(OuterError::Relation);
                }
                Ok(outcome)
            })
            .collect::<Result<Vec<_>, OuterError>>()?;
        let outputs = endpoints;
        let points = checked.points;
        if let Some(w) = writer {
            let placed = outputs
                .into_iter()
                .zip(placed_wires)
                .map(|(o, w)| PlacedOutcome {
                    point: o.point,
                    output_claims: w.to_vec(),
                })
                .collect();
            w.bound
                .publish
                .set(placed)
                .map_err(|_| OuterError::Relation)?;
        }
        Ok(DeviceOuterProof {
            proof: (
                BatchProof {
                    rounds,
                    values: lane,
                },
                Output {
                    claims: claims.into(),
                    points,
                },
            ),
            outcomes,
        })
    }
}

fn replay_outer_run(
    schedule: &RecordSchedule,
    values: &mut Values,
    run: Run,
    transcript: &mut BinaryJoltTranscript,
    out: &mut WireOutput,
) -> Result<(ReducedClaim, CompressedSumcheckProof<F128>), OuterError> {
    let reduced = {
        let _span = tracing::info_span!("cuda.outer.joint.replay").entered();
        let wire = run
            .records
            .rounds
            .iter()
            .flat_map(|round| round.compressed.iter().copied())
            .collect::<Vec<_>>();
        let mut computed = schedule
            .schedule()
            .computed_slots()
            .zip(run.records.computed.iter().copied());
        replay_stream(
            schedule.schedule(),
            transcript,
            values,
            &run,
            &wire,
            |slot, _| {
                let (at, value) = computed.next().ok_or(Failure::UnsetValue)?;
                (slot == at).then_some(value).ok_or(Failure::UnsetValue)
            },
            out,
        )
        .map_err(|mismatch| OuterError::Replay(mismatch.0.op_index))?
        .ok_or(OuterError::Relation)?
    };
    let rounds = CompressedSumcheckProof {
        round_polynomials: run
            .records
            .rounds
            .into_iter()
            .map(|round| CompressedPoly::new(round.compressed))
            .collect(),
        pow_nonces: run.records.nonces.into_iter().flatten().collect(),
    };
    Ok((reduced, rounds))
}

fn complete_product_member(
    member: Box<dyn HostedProver>,
    wire: Vec<F128>,
    coefficient: F128,
    point: &[F128],
    reduced_point: &[F128],
) -> Result<HostedOutcome, OuterError> {
    let product = member.outer_product().ok_or(OuterError::Relation)?;
    let host = ProductHost {
        tau: product.tau,
        degrees: &[],
        index: 0,
    };
    let final_claim =
        Hosted::<ClearDomain, (), Vec<F128>>::terminal(&host, &wire, point, &mut ClearDomain)
            .and_then(|sum| sum.ok_or_else(|| ProofDecodeError::ProofShape.into()))
            .map_err(SumcheckError::backend)?
            .affine;
    let outcome = DeviceMemberTerminal {
        coefficient,
        final_claim,
        output_claims: wire,
        completion: DeviceCompletion::Wire,
    }
    .complete(member, reduced_point, None)?;
    if outcome.point != point {
        return Err(OuterError::Relation);
    }
    Ok(outcome)
}

/// Replays a joint `spartan.outer` engine run whose non-native members are
/// hosted auxiliary and/or GF/carryless products, verifies the reduced sumcheck
/// claim, and completes every member's [`HostedOutcome`].
#[expect(
    clippy::too_many_arguments,
    reason = "replays one joint outer batch and completes every hosted member outcome"
)]
fn finish_hosted_replay(
    schedule: &RecordSchedule,
    values: &mut Values,
    run: Run,
    hosted_final_claims: Vec<F128>,
    tau: &[F128],
    hosted_members: Vec<Box<dyn HostedProver>>,
    product_members: Vec<Box<dyn HostedProver>>,
    transcript: &mut BinaryJoltTranscript,
    out: &mut WireOutput,
) -> Result<DeviceOuterProof, OuterError> {
    if hosted_final_claims.len() != hosted_members.len() {
        return Err(OuterError::Relation);
    }
    let (reduced, rounds) = replay_outer_run(schedule, values, run, transcript, out)?;
    let slots = schedule
        .schedule()
        .batch_claim()
        .ok_or(OuterError::Relation)?;
    let members_meta: Vec<(ScheduleSource, &ScheduledMember)> = schedule.members().collect();
    if members_meta.len() != 1 + hosted_members.len() + product_members.len() {
        return Err(OuterError::Relation);
    }
    let coeff = |source: ScheduleSource| -> Result<F128, OuterError> {
        let pos = members_meta
            .iter()
            .position(|&(s, _)| s == source)
            .ok_or(OuterError::Relation)?;
        let slot = u32::try_from(pos).map_err(|_| OuterError::Relation)?;
        values
            .read_field(slots.coefficients.start + slot)
            .map_err(|kind| OuterError::from(ScheduleError::at(0, kind)))
    };

    let native_wire = schedule.outputs(ScheduleSource::Native, values)?;
    let [az, bz, cz] = native_wire.try_into().map_err(|_| OuterError::Relation)?;
    let native_offset = members_meta[0].1.offset;
    let (native_idle, native_point) = reduced
        .point
        .split_at_checked(native_offset)
        .ok_or(OuterError::Relation)?;
    if native_point.len() != tau.len() {
        return Err(OuterError::Relation);
    }
    let native_scale: F128 = native_idle.iter().map(|&r| F128::one() - r).product();
    let eq: F128 = tau
        .iter()
        .zip(native_point)
        .map(|(&t, &r)| F128::one() + t + r)
        .product();
    let mut expected = coeff(ScheduleSource::Native)? * native_scale * eq * (az * bz + cz);

    let mut outcomes = Vec::with_capacity(hosted_members.len() + product_members.len());
    for (idx, (member, final_claim)) in hosted_members
        .into_iter()
        .zip(hosted_final_claims)
        .enumerate()
    {
        let output_claims = schedule
            .outputs(ScheduleSource::Record(idx), values)?
            .to_vec();
        let coefficient = coeff(ScheduleSource::Record(idx))?;
        let outcome = DeviceMemberTerminal {
            coefficient,
            final_claim,
            output_claims,
            completion: DeviceCompletion::Wire,
        }
        .complete(member, &reduced.point, None)?;
        expected += outcome.coefficient * outcome.scale * outcome.final_claim;
        outcomes.push(outcome);
    }

    let product_offset = outcomes.len();
    for (p_idx, member) in product_members.into_iter().enumerate() {
        let record_idx = product_offset + p_idx;
        let member_offset = members_meta
            .get(1 + record_idx)
            .ok_or(OuterError::Relation)?
            .1
            .offset;
        let point = reduced
            .point
            .get(member_offset..)
            .ok_or(OuterError::Relation)?;
        let outcome = complete_product_member(
            member,
            schedule
                .outputs(ScheduleSource::Record(record_idx), values)?
                .to_vec(),
            coeff(ScheduleSource::Record(record_idx))?,
            point,
            &reduced.point,
        )?;
        expected += outcome.coefficient * outcome.scale * outcome.final_claim;
        outcomes.push(outcome);
    }

    if expected != reduced.value {
        return Err(OuterError::Relation);
    }

    let lane = SpartanOuterOutputClaims { az, bz, cz };
    let claims = expand(&lane);
    let native_point = native_point.to_vec();
    Ok(DeviceOuterProof {
        proof: (
            BatchProof {
                rounds,
                values: lane,
            },
            Output {
                claims: claims.into(),
                points: SpartanLaneBatchOutputPoints {
                    spartan_outer: SpartanOuterOutputClaims {
                        az: native_point.clone(),
                        bz: native_point.clone(),
                        cz: native_point,
                    },
                },
            },
        ),
        outcomes,
    })
}

#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "copies one verified challenge field into a checked scratch table"
)]
fn read_session_challenge(
    session: &mut BatchSession<'_>,
    reply: &DeviceTable<F128>,
    batch_round: usize,
) -> Result<F128, OuterError> {
    let accesses = [TableAccess::write(reply)];
    // SAFETY: `challenge_ptr` is within session `data` and `reply` is verified writable with len >= 1.
    unsafe {
        session.launch_external("bje_outer_hosted_challenge", None, &accesses, |ext| {
            let src = ext.challenge_ptr(batch_round)?;
            let dst = ext.output(reply)?;
            Ok(cuda_memcpy_async(
                dst,
                src,
                size_of::<F128>(),
                MEMCPY_DEVICE_TO_DEVICE,
                ext.stream(),
            ))
        })?;
    }
    let out = reply.read_prefix(1)?;
    out.first().copied().ok_or(OuterError::Relation)
}

#[cfg(feature = "cuda")]
struct HostedStep<'a> {
    member: &'a mut dyn HostedProver,
    member_idx: usize,
    offset: usize,
    rounds: usize,
    first_output: usize,
    output_len: usize,
    prev_poly: Option<UnivariatePoly<F128>>,
}

#[cfg(feature = "cuda")]
impl HostedStep<'_> {
    fn run_round(
        &mut self,
        ctx: &ProofContext,
        session: &mut BatchSession<'_>,
        reply: &DeviceTable<F128>,
        batch_round: usize,
        reset_wire: bool,
        finish_round: bool,
    ) -> Result<(), OuterError> {
        let local = batch_round
            .checked_sub(self.offset)
            .ok_or(OuterError::Relation)?;
        let (bind, prev_claim) = if local == 0 {
            (None, self.member.input_claim())
        } else {
            let r = read_session_challenge(session, reply, batch_round - 1)?;
            let prev = self.prev_poly.as_ref().ok_or(OuterError::Relation)?;
            (Some(r), prev.evaluate(r))
        };
        let poly = self.member.prove_round(bind, local, prev_claim)?;
        let deg = *self
            .member
            .degrees()
            .get(local)
            .ok_or(OuterError::Relation)?;
        let src = poly.coefficients();
        if deg == 0 || deg > MAX_DEGREE || src.len() > deg + 1 {
            return Err(OuterError::Relation);
        }
        let mut coeffs = vec![F128::default(); deg + 1];
        coeffs[..src.len()].copy_from_slice(src);
        ctx.write_host(reply, &coeffs)?;
        session.run_direct_round(&DirectRoundSpec {
            member_idx: self.member_idx,
            batch_round,
            poly: PolyInput::Monomials {
                coeffs: reply,
                offset: 0,
                degree: u8::try_from(deg).map_err(|_| OuterError::Relation)?,
            },
            reset_wire,
            finish_round,
        })?;
        self.prev_poly = Some(poly);
        Ok(())
    }

    fn finish_terminal(
        self,
        ctx: &ProofContext,
        session: &mut BatchSession<'_>,
        reply: &DeviceTable<F128>,
    ) -> Result<F128, OuterError> {
        let final_claim = if self.rounds == 0 {
            self.member.input_claim()
        } else {
            let r = read_session_challenge(session, reply, self.offset + self.rounds - 1)?;
            self.member.finish_rounds(r)?;
            let prev = self.prev_poly.as_ref().ok_or(OuterError::Relation)?;
            prev.evaluate(r)
        };
        let outputs = self.member.output_claims()?;
        if outputs.len() != self.output_len || outputs.len() > reply.len() {
            return Err(OuterError::Relation);
        }
        ctx.write_host(reply, &outputs)?;
        session.write_output_from_table(self.first_output, reply, 0, self.output_len)?;
        Ok(final_claim)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the native lane, placed sparse producers, hosted auxiliary, and products share one engine session"
)]
fn run_outer_engine_batch(
    ctx: &ProofContext,
    core: CoreStorage,
    decl: &BatchDecl,
    lowered: &LoweredSchedule,
    outer_shape: &OuterShape,
    unit_id: Option<TableId<F128>>,
    reply_id: TableId<F128>,
    words: &DeviceTable<F128>,
    patches: &RowPatches,
    active_cycles: usize,
    tau: &[F128],
    writer: Option<(&SparseWriter<'_>, Terminal)>,
    hosted: &mut [&mut dyn HostedProver],
    products: &[Product],
    transcript: &BinaryJoltTranscript,
    values: &Values,
) -> Result<(Run, Vec<F128>), OuterError> {
    let _span = tracing::info_span!("cuda.outer.joint").entered();
    let sparse_count = writer.map_or(0, |(w, _)| w.producers.len());
    let hosted_start = 1 + sparse_count;
    let product_start = hosted_start + hosted.len();
    let expected_members = product_start + products.len();
    if decl.members.len() != expected_members {
        return Err(OuterError::Relation);
    }
    #[cfg(not(feature = "cuda"))]
    {
        if let Some((w, base)) = writer {
            let _ = base;
            for p in &w.producers {
                let _ = (p.first, p.pointers);
            }
            let _ = (w.rows.source(), w.rows.leases().count());
        }
        for p in products {
            let _ = (&p.image, &p.buffers);
        }
        let _ = (
            ctx,
            core,
            lowered,
            outer_shape,
            unit_id,
            reply_id,
            words,
            patches,
            active_cycles,
            tau,
            hosted.len(),
            transcript,
            values,
        );
        Err(OuterError::Relation)
    }
    #[cfg(feature = "cuda")]
    {
        let native_offset = decl.members[0].offset;
        let tables = OuterTables::prepare(ctx, outer_shape, tau, active_cycles)?;
        let mut stepper = OuterStepper::new(&tables, words, patches, native_offset)?;
        let unit = if products.is_empty() {
            None
        } else {
            let id = unit_id.ok_or(OuterError::Relation)?;
            Some(DeviceTable::from_host(ctx, id, &[F128::one()])?.into_read_only())
        };
        let reply = ctx.reserve(reply_id, REPLY_FIELDS)?;
        let start = EndState::capture(transcript).map_err(|kind| ScheduleError::at(0, kind))?;

        let mut session = BatchSession::start(ctx, core, decl, lowered, &start, values)?;
        session.run_prefix()?;
        stepper.prepare_eq(&mut session)?;

        let mut output_offsets = Vec::with_capacity(decl.members.len());
        let mut cursor = 0usize;
        for m in &decl.members {
            output_offsets.push(cursor);
            cursor += m.eval.count;
        }

        let mut hosted_steps: Vec<HostedStep<'_>> = hosted
            .iter_mut()
            .enumerate()
            .map(|(h_idx, member)| {
                let mi = hosted_start + h_idx;
                let decl_m = &decl.members[mi];
                HostedStep {
                    member: *member,
                    member_idx: mi,
                    offset: decl_m.offset,
                    rounds: decl_m.total_rounds(),
                    first_output: output_offsets[mi],
                    output_len: decl_m.eval.count,
                    prev_poly: None,
                }
            })
            .collect();

        let total = decl.total_rounds();
        let mut ready_rounds = vec![total; decl.members.len()];
        let mut gruen_rounds = vec![0; decl.members.len()];
        ready_rounds[0] = stepper.bank_ready_round();
        gruen_rounds[0] = stepper.active_gruen_rounds();
        let tail_start = compute_tail_start(decl, lowered, &ready_rounds, &gruen_rounds);

        for batch_round in 0..tail_start {
            let active: Vec<usize> = decl
                .members
                .iter()
                .enumerate()
                .filter_map(|(mi, m)| {
                    (batch_round >= m.offset && batch_round < m.end()).then_some(mi)
                })
                .collect();
            for (pos, &mi) in active.iter().enumerate() {
                let reset_wire = pos == 0;
                let finish_round = pos + 1 == active.len();
                if mi == 0 {
                    stepper.run_round(&mut session, batch_round, reset_wire, finish_round)?;
                } else if mi <= sparse_count {
                    let (w, base) = writer.ok_or(OuterError::Relation)?;
                    let idx = mi - 1;
                    let producer = &w.producers[idx];
                    let member = &decl.members[mi];
                    let local = batch_round - member.offset;
                    let deg = *producer
                        .shape
                        .degrees()
                        .get(local)
                        .ok_or(OuterError::Relation)?;
                    let terminal = Terminal {
                        completed: idx as u64,
                        ..base
                    };
                    producer.launch_round(
                        &mut session,
                        w,
                        terminal,
                        mi,
                        batch_round,
                        local,
                        deg,
                        reset_wire,
                        finish_round,
                    )?;
                } else if mi < product_start {
                    hosted_steps[mi - hosted_start].run_round(
                        ctx,
                        &mut session,
                        &reply,
                        batch_round,
                        reset_wire,
                        finish_round,
                    )?;
                } else {
                    let product = &products[mi - product_start];
                    let member = &decl.members[mi];
                    let local = batch_round - member.offset;
                    let unit = unit.as_ref().ok_or(OuterError::Relation)?;
                    product.launch_round(
                        &mut session,
                        unit,
                        &reply,
                        mi,
                        member.offset,
                        batch_round,
                        local,
                        reset_wire,
                        finish_round,
                    )?;
                }
            }
            session.run_round_grinds(batch_round)?;
        }

        if tail_start < total {
            stepper.run_tail(&mut session, tail_start, false)?;
        } else {
            stepper.run_terminal(&mut session, 0)?;
        }

        if let Some((w, base)) = writer {
            for (idx, producer) in w.producers.iter().enumerate() {
                let mi = 1 + idx;
                let terminal = Terminal {
                    completed: idx as u64,
                    ..base
                };
                producer.launch_terminal(
                    &mut session,
                    w,
                    terminal,
                    decl.members[mi].offset,
                    output_offsets[mi],
                )?;
            }
        }

        let mut hosted_final_claims = Vec::with_capacity(hosted_steps.len());
        for step in hosted_steps {
            hosted_final_claims.push(step.finish_terminal(ctx, &mut session, &reply)?);
        }

        for (p_idx, product) in products.iter().enumerate() {
            let mi = product_start + p_idx;
            let unit = unit.as_ref().ok_or(OuterError::Relation)?;
            product.launch_terminal(
                &mut session,
                unit,
                decl.members[mi].offset,
                output_offsets[mi],
            )?;
        }

        session.run_post()?;
        Ok((session.finish()?, hosted_final_claims))
    }
}

#[cfg(feature = "cuda")]
struct EngineSlots<'a, 'b> {
    ext: &'a ExternalLaunch<'b>,
    unit: &'a DeviceTable<F128>,
    member_offset: usize,
    dst: *mut c_void,
}

#[cfg(feature = "cuda")]
impl Slots<&DeviceTable<F128>> for EngineSlots<'_, '_> {
    fn index(&self) -> usize {
        0
    }

    fn op(&self) -> Op {
        Op::Label(&[0; 32])
    }

    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        if draw == 0 {
            self.ext.input(self.unit).map_err(|_| Failure::TableShape)
        } else {
            self.ext
                .challenge_ptr(self.member_offset + draw - 1)
                .map_err(|_| Failure::UnsetValue)
        }
    }

    fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        self.ext.input(table).map_err(|_| Failure::TableShape)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (self.dst, self.ext.stream())
    }
}

#[cfg(feature = "cuda")]
impl SparseMember<'_> {
    fn check_ready(&self, w: &SparseWriter<'_>, terminal: Terminal) -> Result<(), OuterError> {
        if w.rows.rows.retired()
            || terminal.completed != self.plan.ordinal
            || self.shape.degrees().is_empty()
            || !w.rows.reader().contains_class(
                w.rows.slab.device().addr() as u64,
                w.rows.slab.len(),
                self.first,
                self.pointers,
                self.args.member[3],
            )
        {
            return Err(OuterError::Relation);
        }
        Ok(())
    }

    fn accesses<'b>(&'b self, w: &'b SparseWriter<'_>) -> Vec<TableAccess<'b>> {
        let mut out = Vec::with_capacity(self.tables.len() + 12);
        out.extend(self.tables.iter().map(TableAccess::write));
        out.extend(w.rows.leases().map(|t| {
            if ptr::eq(t, w.rows.fault()) {
                TableAccess::write(t)
            } else {
                TableAccess::read(t)
            }
        }));
        out.push(TableAccess::read(&w.bound.draws));
        out.push(TableAccess::write(&w.completion));
        out
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "engine external launch binding for one sparse round"
    )]
    #[expect(
        unsafe_code,
        reason = "launches placed BitZ sparse kernels and direct sink through checked BatchSession leases"
    )]
    fn launch_round(
        &self,
        session: &mut BatchSession<'_>,
        w: &SparseWriter<'_>,
        terminal: Terminal,
        member_idx: usize,
        batch_round: usize,
        local: usize,
        deg: usize,
        reset_wire: bool,
        finish_round: bool,
    ) -> Result<(), OuterError> {
        self.check_ready(w, terminal)?;
        let matrix = sparse_matrix(deg).map_err(|kind| ScheduleError::at(0, kind))?;
        let accesses = self.accesses(w);
        let sink_spec = ExternalSinkSpec {
            member_idx,
            batch_round,
            member_degree: u8::try_from(deg).map_err(|_| OuterError::Relation)?,
            mode: ExternalSinkMode::DirectPoly,
            reset_wire,
            finish_round,
            blocks: 1,
        };
        let reader = w.rows.reader();
        let outputs = self.shape.endpoint().values().len();
        // SAFETY: every device table read or written by the sparse kernels is in `accesses`.
        unsafe {
            session.launch_external(
                "bje_outer_sparse_round",
                Some(sink_spec),
                &accesses,
                |ext| {
                    let draw = if local == 0 {
                        ext.coeff_ptr(member_idx)?
                    } else {
                        ext.challenge_ptr(batch_round - 1)?
                    };
                    let mut args = self.args;
                    args.round = local as u64;
                    let stream = ext.stream();
                    let status =
                        SchedulePlan::bitz_launch("binary_jolt_launch_bitz_sparse_step", || {
                            binary_jolt_launch_bitz_sparse_step(
                                stream,
                                &raw const args,
                                reader,
                                &raw const terminal,
                                draw,
                            )
                        });
                    if status != SUCCESS {
                        return Ok(status);
                    }
                    let descriptor = args.member;
                    let mut launch = |op, work: usize| {
                        args.op = op;
                        args.tiles = work.div_ceil(SPARSE_THREADS) as u64;
                        let s = SchedulePlan::bitz_launch(
                            "binary_jolt_launch_bitz_sparse_placed",
                            || {
                                binary_jolt_launch_bitz_sparse_placed(
                                    stream,
                                    &raw const args,
                                    reader,
                                    self.first,
                                    self.pointers,
                                    &raw const terminal,
                                    self.plan,
                                )
                            },
                        );
                        if s == SUCCESS {
                            Ok(())
                        } else {
                            Err(s)
                        }
                    };
                    if local == 0 {
                        let work = if descriptor[0] == 2 {
                            self.tables[1].len()
                        } else {
                            descriptor[3] as usize + 1
                        };
                        if let Err(s) = launch(4, 1).and_then(|()| launch(0, work)) {
                            return Ok(s);
                        }
                    }
                    if let Err(s) = sparse_run_step(descriptor, Some(deg), outputs, local, launch) {
                        return Ok(s);
                    }
                    let src = ext.input(&self.tables[SPARSE_TABLES - 2])?;
                    outer_sparse_sink(ext, src, matrix)
                },
            )?;
        }
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "launches placed BitZ sparse terminal finish and copies outputs into checked schedule slots"
    )]
    fn launch_terminal(
        &self,
        session: &mut BatchSession<'_>,
        w: &SparseWriter<'_>,
        terminal: Terminal,
        member_offset: usize,
        first_output: usize,
    ) -> Result<(), OuterError> {
        self.check_ready(w, terminal)?;
        let n = self.shape.degrees().len();
        let outputs = self.shape.endpoint().values().len();
        let accesses = self.accesses(w);
        let reader = w.rows.reader();
        // SAFETY: every table touched by sparse finish and output copy is in `accesses` or `ext`.
        unsafe {
            session.launch_external("bje_outer_sparse_terminal", None, &accesses, |ext| {
                let draw = ext.challenge_ptr(member_offset + n - 1)?;
                let mut args = self.args;
                args.round = n as u64;
                let stream = ext.stream();
                let status =
                    SchedulePlan::bitz_launch("binary_jolt_launch_bitz_sparse_step", || {
                        binary_jolt_launch_bitz_sparse_step(
                            stream,
                            &raw const args,
                            reader,
                            &raw const terminal,
                            draw,
                        )
                    });
                if status != SUCCESS {
                    return Ok(status);
                }
                let descriptor = args.member;
                let launch = |op, work: usize| {
                    args.op = op;
                    args.tiles = work.div_ceil(SPARSE_THREADS) as u64;
                    let s =
                        SchedulePlan::bitz_launch("binary_jolt_launch_bitz_sparse_placed", || {
                            binary_jolt_launch_bitz_sparse_placed(
                                stream,
                                &raw const args,
                                reader,
                                self.first,
                                self.pointers,
                                &raw const terminal,
                                self.plan,
                            )
                        });
                    if s == SUCCESS {
                        Ok(())
                    } else {
                        Err(s)
                    }
                };
                if let Err(s) = sparse_run_step(descriptor, None, outputs, n, launch) {
                    return Ok(s);
                }
                let src = ext.input(&self.tables[SPARSE_TABLES - 2])?;
                let dst = ext.output_slot_ptr(first_output, outputs)?;
                Ok(cuda_memcpy_async(
                    dst,
                    src,
                    std::mem::size_of_val(self.shape.endpoint().values()),
                    MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                ))
            })?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Product {
    #[expect(
        clippy::too_many_arguments,
        reason = "engine external launch binding for one GF/carryless product round"
    )]
    #[expect(
        unsafe_code,
        reason = "launches RecordCore and omitted-to-sink through checked BatchSession leases"
    )]
    fn launch_round(
        &self,
        session: &mut BatchSession<'_>,
        unit: &DeviceTable<F128>,
        reply: &DeviceTable<F128>,
        member_idx: usize,
        member_offset: usize,
        batch_round: usize,
        local: usize,
        reset_wire: bool,
        finish_round: bool,
    ) -> Result<(), OuterError> {
        let regions = self.buffers.regions();
        let core = RecordCore::for_batch(&self.image, regions)?;
        let deg = *self
            .image
            .degrees()
            .get(local)
            .ok_or(OuterError::Relation)?;
        let accesses = [
            TableAccess::read(regions.inputs),
            TableAccess::read(regions.meta),
            TableAccess::write(regions.levels),
            TableAccess::write(regions.scratch),
            TableAccess::read(unit),
            TableAccess::write(reply),
        ];
        let sink_spec = ExternalSinkSpec {
            member_idx,
            batch_round,
            member_degree: u8::try_from(deg).map_err(|_| OuterError::Relation)?,
            mode: ExternalSinkMode::DirectPoly,
            reset_wire,
            finish_round,
            blocks: 1,
        };
        // SAFETY: `RecordCore` tables, `unit`, and `reply` are verified in `accesses`.
        unsafe {
            session.launch_external(
                "bje_outer_product_round",
                Some(sink_spec),
                &accesses,
                |ext| {
                    let dst = ext.output(reply)?;
                    let slots = EngineSlots {
                        ext,
                        unit,
                        member_offset,
                        dst,
                    };
                    let (status, _) = core
                        .emit(
                            &slots,
                            &Cuda,
                            RecordStep::Round {
                                round: local,
                                degree: deg,
                            },
                        )
                        .map_err(|kind| EngineError::op(0, kind))?;
                    if status != SUCCESS {
                        return Ok(status);
                    }
                    outer_omitted_to_sink(ext, dst.cast_const())
                },
            )?;
        }
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "launches RecordCore terminal endpoint directly into checked schedule output slots"
    )]
    fn launch_terminal(
        &self,
        session: &mut BatchSession<'_>,
        unit: &DeviceTable<F128>,
        member_offset: usize,
        first_output: usize,
    ) -> Result<(), OuterError> {
        let regions = self.buffers.regions();
        let core = RecordCore::for_batch(&self.image, regions)?;
        let accesses = [
            TableAccess::read(regions.inputs),
            TableAccess::read(regions.meta),
            TableAccess::write(regions.levels),
            TableAccess::write(regions.scratch),
            TableAccess::read(unit),
        ];
        // SAFETY: `RecordCore` tables and `unit` are verified in `accesses`; outputs in `ext`.
        unsafe {
            session.launch_external("bje_outer_product_terminal", None, &accesses, |ext| {
                let dst = ext.output_slot_ptr(first_output, 4)?;
                let slots = EngineSlots {
                    ext,
                    unit,
                    member_offset,
                    dst,
                };
                let (status, _) = core
                    .emit(&slots, &Cuda, RecordStep::Terminal { first: 0, len: 4 })
                    .map_err(|kind| EngineError::op(0, kind))?;
                Ok(status)
            })?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
type SparseMatrix = [[[u64; 2]; MAX_DEGREE + 1]; MAX_DEGREE + 1];

#[cfg(feature = "cuda")]
fn sparse_run_step<E>(
    descriptor: [u64; 7],
    degree: Option<usize>,
    endpoint: usize,
    round: usize,
    mut launch: impl FnMut(u64, usize) -> Result<(), E>,
) -> Result<usize, E> {
    let [kind, bits, _, live, ..] = descriptor;
    let bits = bits as usize;
    let records = bits + 6;
    if kind == 2 && (bits..=records).contains(&round) {
        launch(1, 128 << (records - round))?;
    } else if kind != 2 && round == records {
        launch(1, 533)?;
    }
    let Some(degree) = degree else {
        tracing::info_span!("bitz.sparse.finish").in_scope(|| launch(3, 1))?;
        return Ok(endpoint);
    };
    let work = if round >= records {
        (live as usize).div_ceil(1 << (round - records + 1))
    } else if kind == 2 {
        live as usize
    } else {
        SPARSE_THREADS
    };
    launch(2, work)?;
    Ok(degree + 1)
}

#[cfg(feature = "cuda")]
fn sparse_matrix(degree: usize) -> Result<&'static SparseMatrix, Failure> {
    use std::sync::OnceLock;
    static MATRICES: [OnceLock<SparseMatrix>; MAX_DEGREE + 1] =
        [const { OnceLock::new() }; MAX_DEGREE + 1];
    if degree == 0 {
        return Err(Failure::RoundWidth);
    }
    Ok(MATRICES
        .get(degree)
        .ok_or(Failure::RoundWidth)?
        .get_or_init(|| {
            let mut basis = [F128::default(); MAX_DEGREE + 1];
            let mut result = [[[0; 2]; MAX_DEGREE + 1]; MAX_DEGREE + 1];
            for j in 0..=degree {
                basis[j] = F128::from_raw(1);
                let samples = basis[..=degree]
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| (F128::from_raw(i as u128), x))
                    .collect::<Vec<_>>();
                let polynomial = UnivariatePoly::interpolate(&samples);
                for (row, &coefficient) in result.iter_mut().zip(polynomial.coefficients()) {
                    row[j] = limbs(coefficient);
                }
                basis[j] = F128::default();
            }
            result
        }))
}

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "device parity test failures fail the test"
    )]

    use std::error::Error;
    use std::sync::{Arc, Weak};
    use std::thread;

    use binary_jolt_arith::column::CONTROL_RESIDUAL;
    use binary_jolt_arith::family::capacity::{RecordEntry, RecordType};
    use binary_jolt_arith::integer::placement::RecordPlacement;
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_arith::{Addon, BaseWords, BitsRow, Configuration, LaneWitness, Variant};
    use binary_jolt_kernels::outer::lane_rows::{
        irregular_rows, LaneSplit, OuterLaneRowsCore, IRREGULAR,
    };
    use binary_jolt_prover::bitz::sparse::{fixture_members, prologue};
    use binary_jolt_prover::prover::backend::CpuBackend;
    use binary_jolt_prover::recorder::Steps;
    use binary_jolt_prover::stages::hosted::OuterProduct;
    use binary_jolt_verifier::bitz::prepared::PinnedArithmetic;
    use jolt_sumcheck::{prove_batch, round_pow_bits, ProveRounds, SequentialRounds};

    use super::*;
    use crate::backend::bitz::native::{oracle, writer::submit::Input, BitzLayouts};
    use crate::backend::{CudaBackend, ProofBinding};
    use crate::bitz::aux_reduce::records_projection::split_catalogue;
    use crate::bitz::compact::test_support::SOURCE;
    use crate::device::telemetry::ProofExecution;
    use crate::device::{bytes_of, Device, DeviceTelemetry, BITZ_FRONT};

    // keep: (d) standalone engine spartan.outer matches CPU across resident patches, Zicclsm crossings, and a fused zero tau coordinate.
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn engine_spartan_outer_matches_cpu_with_patches_crossings_and_zero_tau() {
        check_resident_patches::<{ 1 << 15 }>();
        check_resident_patches::<{ 1 << 18 }>();
        check_crossing_and_engine_parity();
    }

    #[expect(unsafe_code, reason = "leases every resident launch argument")]
    fn check_resident_patches<const CYCLES: usize>() {
        let configuration = Configuration::RV64I;
        let layout =
            Layout::new_with_configuration(4, configuration.min_log_ram(), 0, configuration)
                .unwrap();
        let bytecode =
            [Variant::ADD, Variant::SLTU, Variant::SD, Variant::BEQ].map(|variant| BytecodeRow {
                variant: Some(variant),
                ..BytecodeRow::default()
            });
        let descriptor = Descriptor::new(&layout, &bytecode).unwrap();
        let mut bits = vec![[0; 4]; CYCLES];
        let mut values = vec![0; CYCLES];
        let mut indices = vec![0_u32; CYCLES];
        let mut expected = Vec::new();
        const LANE_ZERO: u8 = 8;
        let mut expected_flags = vec![LANE_ZERO; CYCLES];
        let mut exceptions = vec![0, 31, 32, 33, 127, 128, 16_383, 16_384];
        if CYCLES > 65_536 {
            exceptions.extend([65_535, 65_536, 131_071, 131_072, 196_608]);
        }
        exceptions.push(CYCLES - 1);
        for (i, &cycle) in exceptions.iter().enumerate() {
            let index = i % bytecode.len();
            indices[cycle] = index as u32;
            let code = &bytecode[index];
            let value = 0xbadc_0ffe_0000_0001 | ((i as u64) << 1);
            values[cycle] = value;
            bits[cycle][0] = value;
            let base = BaseWords {
                rs1_value: value,
                rs2_value: value,
                rd_write_value: if code.variant.unwrap().is_store() {
                    value
                } else {
                    0
                },
                rd_pre_value: value,
                ram_read_value: value,
                next_pc: value,
                ..BaseWords::default()
            };
            let lane = LaneWitness::compute(&layout, code, &base, &bits[cycle]).lane_values();
            assert!(!lane.holds());
            expected_flags[cycle] = IRREGULAR;
            expected.push(F128::from_raw(cycle as u128));
            expected.extend(irregular_rows(cycle, &lane).1.into_iter().flatten());
        }
        let mut shape = Shape::new(CYCLES.ilog2(), 1, Vec::new());
        let lengths = [
            2 * CYCLES,
            CYCLES / 4,
            CYCLES / 2,
            descriptor.words().len().div_ceil(2),
            3 * CYCLES / 2,
            CYCLES / 16,
            expected.len(),
            1,
        ];
        let tables = lengths.map(|n| (shape.table::<F128>(n, OUTER..=OUTER).unwrap(), n));
        let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
        let tables = tables.map(|(id, n)| ctx.reserve(id, n).unwrap());
        let [rows, index, trace, input, words, flags, patches, status] = &tables;
        ctx.stage_table(rows, &bits).unwrap();
        ctx.stage_table(index, &indices).unwrap();
        ctx.stage_table(trace, &values).unwrap();
        ctx.stage_table(input, descriptor.words()).unwrap();
        let buffers = ResidentBuffers {
            rows: rows.device().addr() as u64,
            trace: [trace.device().addr() as u64; 8],
            index: index.device().addr() as u64,
            descriptor: input.device().addr() as u64,
            words: words.device().addr() as u64,
            flags: flags.device().addr() as u64,
            status: status.device().addr() as u64,
            patches: patches.device().addr() as u64,
        };
        let run = |capacity| {
            let args = descriptor.args(buffers, CYCLES, capacity);
            let before = DeviceTelemetry::local();
            ctx.launch("bj_outer_resident", tables.iter(), |stream| {
                // SAFETY: all tables are live and sized for CYCLES and patch capacity.
                unsafe { launch_resident(&args, stream) }
            })
            .unwrap();
            let receipt = status.to_host().unwrap();
            let traffic = DeviceTelemetry::local().since(before);
            assert_eq!((traffic.h2d_bytes, traffic.d2h_bytes), (0, 16));
            resident_count(&receipt)
        };
        assert_eq!(run(exceptions.len()), Some(exceptions.len()));
        assert_eq!(bytes_of(&flags.to_host().unwrap()), expected_flags);
        assert_eq!(patches.to_host().unwrap(), expected);
        assert_eq!(run(exceptions.len() - 1), Some(exceptions.len()));
        assert_eq!(run(0), Some(exceptions.len()));
        let mut malformed = descriptor.words().to_vec();
        malformed[0] = u64::MAX;
        ctx.stage_table(input, &malformed).unwrap();
        assert_eq!(run(exceptions.len()), None);
        ctx.stage_table(input, descriptor.words()).unwrap();
        indices[32] = bytecode.len() as u32;
        ctx.stage_table(index, &indices).unwrap();
        assert_eq!(run(exceptions.len()), None);
    }

    #[expect(unsafe_code, reason = "leases resident crossing inputs and outputs")]
    fn check_crossing_and_engine_parity() {
        const T: usize = 1 << 15;
        let cfg = Configuration::RV64I.with(Addon::Zicclsm);
        let layout =
            Layout::new_with_configuration(T.ilog2() as usize, cfg.min_log_ram(), 0, cfg).unwrap();
        let mut code = vec![
            BytecodeRow {
                variant: Some(Variant::SUCCESS),
                ..BytecodeRow::default()
            };
            T
        ];
        let mut bit_rows: Vec<BitsRow> = vec![[0; 4]; T];
        let mut rs2 = vec![0_u64; T];
        let mut masks = [vec![0_u64; T / 64], vec![0_u64; T / 64]];
        for ((family, mask), first) in Family::ALL.into_iter().zip(&mut masks).zip([20, 60]) {
            for (i, pair) in family.pairs().iter().enumerate() {
                let c = first + i;
                code[c].variant = Variant::ALL
                    .into_iter()
                    .find(|v| v.line_for(cfg).access.and_then(|a| a.kind) == Some(pair.kind));
                code[c].imm = 1;
                rs2[c] = u64::from(pair.offset - 1);
                layout.pos_ra()[0]
                    .write_digit(&mut bit_rows[c], pair.offset)
                    .unwrap();
                mask[c / 64] |= 1 << (c % 64);
            }
        }
        let d = Descriptor::new(&layout, &code).unwrap();
        let mut shape = Shape::new(T.ilog2(), 1, Vec::new());
        shape.outer(2).unwrap();
        let ids = [T * 2, d.words().len().div_ceil(2), 1]
            .map(|n| (shape.table::<F128>(n, OUTER..=OUTER).unwrap(), n));
        let index_id = shape.table::<u32>(T, OUTER..=OUTER).unwrap();
        let other_index_id = shape.table::<u32>(1, OUTER..=OUTER).unwrap();
        let zero_id = shape.table::<u64>(T, OUTER..=OUTER).unwrap();
        let rs2_id = shape.table::<u64>(T, OUTER..=OUTER).unwrap();
        let other_word_id = shape.table::<u64>(1, OUTER..=OUTER).unwrap();
        let map_ids = [(); 2].map(|()| shape.table::<u64>(T / 64, OUTER..=OUTER).unwrap());
        let fault_id = shape.table::<u32>(4, OUTER..=OUTER).unwrap();
        let outer_layout = shape.outer_layout().unwrap();
        let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
        let inputs = ids.map(|(id, n)| ctx.reserve(id, n).unwrap());
        let [rows, code_dev, status] = &inputs;
        let index = DeviceTable::from_host(&ctx, index_id, &(0..T as u32).collect::<Vec<_>>())
            .unwrap()
            .into_read_only();
        let other_index = ctx.reserve(other_index_id, 1).unwrap().into_read_only();
        let zero = DeviceTable::from_host(&ctx, zero_id, &vec![0_u64; T])
            .unwrap()
            .into_read_only();
        let rs2_dev = DeviceTable::from_host(&ctx, rs2_id, &rs2)
            .unwrap()
            .into_read_only();
        let other_word = ctx.reserve(other_word_id, 1).unwrap().into_read_only();
        let words = ctx.reserve(outer_layout.shape.words, 3 * T / 2).unwrap();
        let flags = ctx.reserve(outer_layout.shape.flags, T / 16).unwrap();
        let patches = ctx
            .reserve(outer_layout.shape.patches, 2 * ROW_PATCH_FIELDS)
            .unwrap();
        ctx.stage_table(rows, &bit_rows).unwrap();
        ctx.stage_table(code_dev, d.words()).unwrap();
        let trace_views: [DeviceTable<u64>; 8] = std::array::from_fn(|i| {
            if i == 1 {
                rs2_dev.clone()
            } else {
                zero.clone()
            }
        });
        let buffers = ResidentBuffers {
            rows: rows.device().addr() as u64,
            trace: std::array::from_fn(|i| trace_views[i].device().addr() as u64),
            index: index.device().addr() as u64,
            descriptor: code_dev.device().addr() as u64,
            words: words.device().addr() as u64,
            flags: flags.device().addr() as u64,
            status: status.device().addr() as u64,
            patches: patches.device().addr() as u64,
        };
        assert!(buffers.matches_trace(&index, &trace_views));
        assert!(!buffers.matches_trace(&other_index, &trace_views));
        for i in 0..8 {
            let mut swapped = trace_views.clone();
            swapped[i] = other_word.clone();
            assert!(!buffers.matches_trace(&index, &swapped));
        }
        let trace_leases = [
            index.ordered_fields(),
            zero.ordered_fields(),
            rs2_dev.ordered_fields(),
        ];
        let submit = |masks: Option<&[Vec<u64>; 2]>, failed: u32, capacity| {
            let maps: [Option<DeviceTable<u64>>; 2] = std::array::from_fn(|i| {
                masks.map(|m| {
                    DeviceTable::from_host(&ctx, map_ids[i], &m[i])
                        .unwrap()
                        .into_read_only()
                })
            });
            let fault = DeviceTable::from_host(&ctx, fault_id, &[failed, 0, 0, 0])
                .unwrap()
                .into_read_only();
            let mut args = d.args(buffers, T, capacity);
            let records = masks.map_or([None; 2], |_| [Some((5, 26)), Some((4, 11))]);
            let leases = args
                .bind_maps(&ctx, records, maps.each_ref().map(Option::as_ref), &fault)
                .unwrap();
            let tables = inputs
                .iter()
                .chain(&trace_leases)
                .chain([&words, &flags, &patches])
                .chain(&leases);
            // SAFETY: every buffer covers T cycles and includes masks and fault.
            ctx.launch("bj_outer_resident", tables, |stream| unsafe {
                launch_resident(&args, stream)
            })
            .unwrap();
            resident_count(&status.to_host().unwrap())
        };
        let no_crossings = Descriptor::new(&layout, &vec![code[0]; T]).unwrap();
        ctx.stage_table(code_dev, no_crossings.words()).unwrap();
        for capacity in [0, 2] {
            assert_eq!(submit(None, 1, capacity), None);
            assert_eq!(submit(None, 0, capacity), Some(0));
        }
        ctx.stage_table(code_dev, d.words()).unwrap();
        assert_eq!(submit(Some(&masks), 1, 2), None);
        let mut overlap = masks.clone();
        overlap[1][0] |= 1 << 31;
        assert_eq!(submit(Some(&overlap), 0, 2), None);
        let mut wrong = masks;
        wrong[1][0] ^= 1 << 63;
        wrong[0][1] ^= 1 << 63;
        assert_eq!(submit(Some(&wrong), 0, 2), Some(2));
        // Exercise non-zero patches AND a fused zero tau coordinate (SINK_AT_ONE) above the tail limit.
        // SAFETY: receipt certified T cycles and 2 irregular patches.
        let row_patches = unsafe { RowPatches::on_device(flags, patches, T, 2) }.unwrap();
        let mut tau: Vec<_> = (0..outer_layout.log_t + LANE_ROW_VARIABLES)
            .map(|i| F128::from_raw(321 + 37 * i as u128))
            .collect();
        tau[LANE_ROW_VARIABLES + 2] = F128::default();
        let tag = protocol_tag(b"crossing outer");
        let tape = ProverState::<LaneKeccak>::new_with_seed(&tag.into(), &7u64, [0; 32]);
        let start = EndState::capture(&tape).unwrap();
        let run = run_spartan_outer(
            &ctx,
            &outer_layout.shape,
            &outer_layout.lowered,
            &start,
            &outer_layout.values().unwrap(),
            &OuterInputs {
                words: &words,
                patches: &row_patches,
                active_cycles: T,
                tau: &tau,
            },
        )
        .unwrap();
        let split = LaneSplit::collect(T, |c| {
            let base = BaseWords {
                rs2_value: rs2[c],
                ..BaseWords::default()
            };
            let mut lane = LaneWitness::compute(&layout, &code[c], &base, &bit_rows[c]);
            for mask in &wrong {
                let placed = (mask[c / 64] >> (c % 64)) & 1;
                lane.0[0] ^= placed << (CONTROL_RESIDUAL + CrossingControl::BIT);
            }
            Ok::<_, ()>(lane.lane_values())
        })
        .unwrap();
        let mut cpu =
            OuterLaneRowsCore::from_words(split.words, split.flags, split.irregular, &tau).unwrap();
        let draws = &run.records.squeezed;
        let mut claim = F128::default();
        assert_eq!(run.records.rounds.len(), cpu.num_rounds());
        for (r, message) in run.records.rounds.iter().enumerate() {
            let poly = cpu
                .prove_round((r != 0).then_some(draws[r]), r, claim)
                .unwrap();
            let coeff =
                |i: usize| poly.coefficients().get(i).copied().unwrap_or_default() * draws[0];
            assert_eq!(message.compressed, [coeff(0), coeff(2), coeff(3)]);
            assert_eq!(message.omitted, coeff(1));
            claim = poly.evaluate(draws[r + 1]);
        }
        cpu.finish_rounds(*draws.last().unwrap()).unwrap();
        assert_eq!(run.records.computed, cpu.final_values().unwrap());
    }

    // keep: (d) both start orders publish signed comparison, decoder and auxiliary outcomes from one engine batch.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn native_bitz_joint_outer() -> Result<(), Box<dyn Error>> {
        joint_outer(None)
    }

    fn products(
        records: &RecordEntries,
        points: &[Vec<F128>],
    ) -> Result<Vec<Box<dyn HostedProver>>, Box<dyn Error>> {
        let mut members = Vec::new();
        for ((family, rounds), tau) in gf::rounds(records).zip(points) {
            assert_eq!(tau.len(), rounds);
            let live = records.class_tiles(family)?.live();
            let rows = (0..live)
                .map(|i| {
                    let a = F128::from_raw(u128::from(i) + 7);
                    let b = F128::from_raw(u128::from(i) + 11);
                    let h = F128::from_raw((u128::from(i) + 1) << 64);
                    [a, b, a * b + h, h]
                })
                .collect::<Vec<_>>();
            members.push(OuterProduct { rows: &rows, tau }.fixture_member()?);
        }
        Ok(members)
    }

    // keep: (d) GF and carryless products (including zero-round capacity-1) match CPU in one engine batch.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn native_binary_bitz_joint_outer() -> Result<(), Box<dyn Error>> {
        let gf = RecordEntry::new(RecordType::GfMultiply(0), 1, Some(1))?;
        let gf_extra = RecordEntry::new(RecordType::GfMultiply(2), 2, Some(2))?;
        let cl = RecordEntry::new(RecordType::CarrylessMultiply(0), 5, Some(3))?;
        let reserved = RecordEntry::new(RecordType::GfMultiply(1), 5, Some(0))?;
        for entries in [
            vec![gf],
            vec![cl],
            vec![gf, cl],
            vec![gf, cl, gf_extra],
            vec![cl, reserved],
        ] {
            joint_outer(Some(&RecordEntries::new(entries)?))?;
        }
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "admits resident test words and flags for joint outer"
    )]
    fn joint_outer(records: Option<&RecordEntries>) -> Result<(), Box<dyn Error>> {
        for (log, levels, x_count) in [(3usize, 1, 1), (9, 2, 2)] {
            let case = oracle::case(x_count, true, false, levels)?;
            let integer = &case.layout;
            let plan = &case.plan;
            let pinned = PinnedArithmetic::from_layout(integer.clone(), plan.clone())?;
            let geometry = SparseGeometry::new(
                integer,
                pinned.leaves.decoder_count,
                case.source.as_ref().map(AuxSource::variables),
            )?;
            let (windows, _) = split_catalogue(integer, plan)?;
            let prepared = PlacedGeometry {
                layout: integer,
                plan,
                sparse: &geometry,
                auxiliary: case.source.as_ref(),
            };
            let (layout, mut rows) = case.sheet()?;
            let placement = RecordPlacement::new(&layout, log as u32, &case.witness.counts(), &[])?;
            let cycles = 1usize << log;
            let source = CompactSource {
                trace_rows: cycles as u64,
                ..SOURCE
            };
            let sheets = placement.geometry().committed_sheets() as u32;
            let mut shape = Shape::new(log as u32, sheets, vec![]);
            if records.is_some() {
                let joint = JointBatch::new(&mut shape, Some(&geometry), records, true)?;
                shape.outer_products = Some(Arc::new(joint));
            }
            let sparse = SparseLayout::placed(
                &mut shape,
                &prepared,
                &pinned.leaves.combined_classes,
                &windows,
            )?;
            assert_eq!(sparse.len(), 2);
            let layouts =
                BitzLayouts::arithmetic(&mut shape, integer, plan, prepared.auxiliary, sparse)?;
            let lane = OuterLayout::declare(&mut shape, log, 1)?;
            let words = (0..6)
                .map(|_| shape.table(2, BITZ_FRONT..=OUTER))
                .collect::<Result<Vec<_>, _>>()?;
            let index = shape.table(2, BITZ_FRONT..=OUTER)?;
            let flag = shape.table(1, BITZ_FRONT..=OUTER)?;
            let backend = CudaBackend::new(0, &shape)?;
            let mut session = backend.session(&shape)?;
            let proof = ProofScope::fixture()?;
            let binding = Arc::new(ProofBinding {
                ram_ports: Default::default(),
                compact_ports: Default::default(),
                proof: 0,
                diagnostic: session.diagnostic(),
                admission: Weak::new(),
                rows: Some(Arc::downgrade(&Arc::from([]))),
                thread: thread::current().id(),
                program: [0; 32],
                history: Arc::downgrade(&session.proofs),
            });
            {
                let mut history = session
                    .proofs
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                history.proofs.push(ProofExecution {
                    session: session.session_id(),
                    proof: 0,
                    cut: None,
                    scope: None,
                    integer: true,
                    image: false,
                    diagnostic: binding.diagnostic,
                    events: vec![],
                });
                history.bindings.push(Arc::downgrade(&binding));
            }
            session.binding = Some(binding);
            let ctx = session.context();
            rows.resize(cycles * sheets as usize, [0; 4]);
            let offset =
                whir::rows_offset(&ctx.device().plan, rows.len()).ok_or(BitzError::Shape)?;
            let claim = whir::stage_rows(ctx, offset, rows.len(), rows.as_flattened())?;
            let words = words
                .into_iter()
                .enumerate()
                .map(|(i, slot)| {
                    let data = case
                        .native
                        .iter()
                        .map(|r| [r.rs1, r.rs2, 0, 0, 0, r.rd][i])
                        .collect::<Vec<_>>();
                    DeviceTable::from_host(ctx, slot, &data)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let trace =
                ExpandedTrace::from_tables(words, DeviceTable::from_host(ctx, index, &[0; 2])?)
                    .with_fixture_rows(&layout, cycles, claim.share())
                    .bind_proof(proof);
            let fault = ctx.reserve(flag, 1)?;
            let (_, mut scatter) = case.scatter(&layouts, ctx, source)?;
            let mut cpu = case.final_state;
            let mut reference = case.run;
            let (nonce, prologue) =
                prologue(integer, &geometry, reference.placed_decoder(), &mut cpu)?;
            let mut members = fixture_members(&prologue, &case.witness)?;
            members.extend(reference.fixture_bind_outer(nonce, prologue, &mut cpu)?);
            let mut device = case.seed;
            let mut submit = |t: &mut BinaryJoltTranscript| {
                layouts.submit_placed(
                    ctx,
                    Some(Input {
                        source,
                        native: Some((
                            &session,
                            ScatterRows {
                                trace: &trace,
                                proof,
                                placement: &placement,
                                source,
                                active: 2,
                                fault: &fault,
                            },
                            prepared,
                        )),
                        transcript: t,
                        scatter: scatter.as_mut(),
                        keccak: None,
                        vectors: None,
                        wire: &mut Default::default(),
                    }),
                )
            };
            ctx.write_host(&fault, &[F128::default()])?;
            let run = submit(&mut device)?;
            let joint = session
                .placed_sparse
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
                .and_then(|lease| lease.writer.clone())
                .ok_or(BitzError::Shape)?;
            let mut run = joint.bind(
                ctx,
                run,
                prepared,
                &mut device,
                layouts.auxiliary_reduction(),
                &layouts.sparse,
            )?;
            let (_, published) = run.placed_outer().ok_or(BitzError::Shape)?;
            let lease = session
                .placed_sparse
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .ok_or(BitzError::Shape)?;
            let placed = members.len();
            let mut queued = Vec::new();
            if let Some(records) = records {
                let points = gf::rounds(records)
                    .enumerate()
                    .map(|(i, (_, n))| {
                        (0..n)
                            .map(|j| F128::from_raw((i * 32 + j + 17) as u128))
                            .collect()
                    })
                    .collect::<Vec<_>>();
                members.extend(products(records, &points)?);
                queued = products(records, &points)?;
            }
            let writer = lower(
                ctx,
                &mut queued,
                &layouts.sparse,
                Some(Records::Placed(&lease)),
            )?
            .ok_or(BitzError::Shape)?;
            let tau: Vec<_> = (0..LANE_ROW_VARIABLES + log)
                .map(|i| F128::from_raw(i as u128 + 2))
                .collect();
            let batch = SpartanLaneBatchSumchecks::new(log, tau.clone())?;
            let challenges = batch.draw_challenges(&mut cpu)?;
            let device_challenges = batch.draw_challenges(&mut device)?;
            let mut recorder = HostedRecorder::new(
                ClaimRecorder::new(Steps::skip_inputs("spartan.outer", 1)),
                members,
            );
            let inputs = SpartanLaneBatchInputClaims {
                spartan_outer: Default::default(),
            };
            let (head, _) = batch.begin_batch(&inputs, &challenges, &mut recorder, &mut cpu)?;
            recorder.schedule(&head, &mut cpu)?;

            let lane_rows: Vec<_> = (0..cycles as u64)
                .map(|a| [a, a + 5, a & (a + 5)])
                .collect();
            let mut core =
                OuterLaneRowsCore::from_words(lane_rows.clone(), vec![0; cycles], vec![], &tau)?;
            let _ = prove_batch(
                &head,
                &mut [&mut core],
                &mut SequentialRounds,
                &mut recorder,
                &mut cpu,
            )?;
            let expected = core.final_values()?;
            let (recorded, mut outcomes) = recorder.finish_hosted(&expected, &mut cpu)?;
            let ab_words: Vec<_> = lane_rows
                .iter()
                .map(|&[a, b, _]| from_limbs([a, b]))
                .collect();
            let words_dev = DeviceTable::from_host(ctx, lane.shape.words, &ab_words)?;
            let mut flag_bytes = vec![0u8; cycles];
            for (dst, &[a, b, _]) in flag_bytes.iter_mut().zip(&lane_rows) {
                *dst = if (a | b) == 0 {
                    8
                } else {
                    u8::from(a == 0 || a == u64::MAX) * 16 + u8::from(b == 0 || b == u64::MAX) * 32
                };
            }
            let packed_flags: Vec<_> = flag_bytes
                .chunks(16)
                .map(|chunk| {
                    let mut bytes = [0u8; 16];
                    bytes[..chunk.len()].copy_from_slice(chunk);
                    from_limbs([
                        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
                        u64::from_le_bytes(bytes[8..].try_into().unwrap()),
                    ])
                })
                .collect();
            let flags_dev = DeviceTable::from_host(ctx, lane.shape.flags, &packed_flags)?;
            let patches_dev = ctx.reserve(lane.shape.patches, 0)?;
            // SAFETY: `ab_words` satisfies `C = A & B`, `flag_bytes` holds exact resident flags,
            // and there are zero irregular patches.
            let patches = unsafe { RowPatches::on_device(flags_dev, patches_dev, cycles, 0) }?;
            let mut device_wire = WireOutput::default();
            let actual = writer.joint().prove(
                ctx,
                &lane.shape,
                &words_dev,
                &patches,
                cycles,
                Some(writer),
                queued,
                &batch,
                &device_challenges,
                &mut device,
                &mut device_wire,
            )?;
            let mut cpu_wire = WireOutput::default();
            let mut nonces = recorded.proof.pow_nonces.iter();
            for round in &recorded.proof.round_polynomials {
                let coefficients = round.coeffs_except_linear_term();
                cpu_wire.fields("spartan.outer", coefficients);
                if round_pow_bits::<F128, BinaryJoltTranscript>(coefficients.len())? != 0 {
                    let nonce = nonces.next().ok_or(BitzError::Shape)?;
                    cpu_wire.append("spartan.outer", "nonce", &nonce.to_le_bytes());
                }
            }
            assert!(nonces.next().is_none());
            cpu_wire.fields("spartan.outer", &expected);
            for outcome in &outcomes {
                cpu_wire.fields("spartan.outer", &outcome.output_claims);
            }
            assert_eq!(device_wire.into_bytes(), cpu_wire.into_bytes());
            let expected_products = outcomes.split_off(placed);
            assert_eq!(actual.outcomes.len(), expected_products.len());
            for (gpu, host) in actual.outcomes.iter().zip(expected_products) {
                assert_eq!(gpu.point, host.point);
                assert_eq!(gpu.output_claims, host.output_claims);
                assert_eq!(gpu.coefficient, host.coefficient);
                assert_eq!(gpu.scale, host.scale);
                assert_eq!(gpu.final_claim, host.final_claim);
            }
            let values = actual.proof.0.values;
            assert_eq!([values.az, values.bz, values.cz], expected);
            let rounds = actual.proof.0.rounds;
            assert_eq!(rounds.pow_nonces, recorded.proof.pow_nonces);
            assert_eq!(
                rounds.round_polynomials.len(),
                recorded.proof.round_polynomials.len()
            );
            for (gpu, host) in rounds
                .round_polynomials
                .iter()
                .zip(recorded.proof.round_polynomials)
            {
                assert_eq!(
                    gpu.coeffs_except_linear_term(),
                    host.coeffs_except_linear_term()
                );
            }
            assert_eq!(EndState::capture(&cpu), EndState::capture(&device));
            let outputs = published.get().ok_or(BitzError::Shape)?;
            assert_eq!(outputs.len(), outcomes.len());
            for (actual, expected) in outputs.iter().zip(&outcomes) {
                assert_eq!(actual.point, expected.point);
                assert_eq!(actual.output_claims, expected.output_claims);
            }
            drop(published);
            run.fixture_finish_outer(Vec::new())?;
            reference.fixture_finish_outer(outcomes)?;
            let expected = reference.open(&CpuBackend, &mut cpu)?;
            let actual = run.open(&session, &mut device)?;
            assert_eq!(expected, actual);
            session.retain_placed(lease)?;
            assert!(session.placed_for_reduction(proof)?.is_some());
        }
        Ok(())
    }
}
