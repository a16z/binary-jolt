//! Joint `spartan.outer` engine execution for placed BitZ sparse members, placed
//! auxiliary reduction, sparse-free hosted auxiliary, and GF/carryless products.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_prover::bitz::front::{PlacedOutcome, PlacedOutcomes};
use binary_jolt_prover::stages::hosted::device::{
    DeviceCompletion, DeviceMemberTerminal, HostedDeviceSpec,
};
use binary_jolt_prover::stages::hosted::{HostedOutcome, HostedProver};
use binary_jolt_transcript::schedule::{
    EndState, Op, Output as WireOutput, ReducedClaim, Run, Schedule, ValueRange, Values,
};
use binary_jolt_verifier::bitz::auxiliary::{reduce::AuxDraw, AuxSource};
use binary_jolt_verifier::bitz::leaves::AuxiliaryEndpoint;
use binary_jolt_verifier::bitz::sparse::{SparseGeometry, SparsePrologue};
use binary_jolt_verifier::error::ProofDecodeError;
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::engine::{verify, Decoded, Hosted, Instance};
use binary_jolt_verifier::stages::hosted::boolean_rounds;
use binary_jolt_verifier::stages::hosted::gf::{self, ProductHost};
use binary_jolt_verifier::stages::reduce::cycles::columns::PARTIALS;
use binary_jolt_verifier::stages::spartan::lane::{
    verify::expand, Output, SpartanLaneBatchChallenges, SpartanLaneBatchOutputPoints,
    SpartanLaneBatchSumchecks, SpartanOuterOutputClaims,
};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::verifier::{Outer, OuterShape};
use jolt_field::{One, F128};
use jolt_sumcheck::{CompressedSumcheckProof, SumcheckError};
use jolt_transcript::ClearDomain;

use super::super::{window, DeviceOuterProof, OuterError, OUTPUTS};
use super::{
    pack, EndpointValues, PlacedRows, ResidentMember, SparseLayout, Terminal, STAMP_FIELDS,
};
use crate::backend::bitz::BitzError;
use crate::backend::memory::replay_verifier;
use crate::bitz::aux_reduce::AuxMember;
use crate::bitz::aux_reduce::FoldedReduction;
use crate::device::encoding::{from_limbs, limbs};
use crate::device::engine::{
    outer_member_spec, replay_run, ChunkStorage, CoreStorage, LoweredSchedule, MemberSpec,
    OuterTables, RowPatches, MAX_DEGREE,
};
use crate::device::schedule::bytecode::hosted::{RecordSchedule, Source};
use crate::device::schedule::hosted_records::{RecordBuffers, RecordIds, RecordImage};
use crate::device::schedule::ram::batch::Member as ScheduledMember;
use crate::device::schedule::{ScheduleError, SchedulePlan};
use crate::device::{DeviceTable, PlanError, ProofContext, Shape, TableId, OUTER};

#[cfg(feature = "cuda")]
use {
    super::{MemberShape, Program},
    binary_jolt_prover::bitz::front::{IntegerRun, PlacedGeometry},
    binary_jolt_verifier::bitz::leaves::BoundPiece,
    binary_jolt_verifier::transcript::PreparedTranscript,
};

pub(in crate::backend::outer) const REPLY_FIELDS: usize = if PARTIALS > MAX_DEGREE + 1 {
    PARTIALS
} else {
    MAX_DEGREE + 1
};

#[derive(Debug)]
pub(crate) struct JointBatch {
    schedule: RecordSchedule,
    lowered: LoweredSchedule,
    core: CoreStorage,
    unit: TableId<F128>,
    reply: TableId<F128>,
    prefix: usize,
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
pub(super) struct Layout {
    pub(super) joint: Arc<JointBatch>,
    completion: TableId<F128>,
    slots: Vec<Slots>,
    prologue: SchedulePlan,
}

#[derive(Debug)]
struct Slots {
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

/// Builds engine [`MemberSpec`]s directly from a `spartan.outer` [`RecordSchedule`].
pub(in crate::backend::outer) fn joint_member_specs(
    log_t: usize,
    schedule: &RecordSchedule,
) -> Vec<MemberSpec> {
    schedule
        .members()
        .enumerate()
        .map(|(idx, (_, m))| {
            if idx == 0 {
                outer_member_spec(m.offset, log_t)
            } else {
                MemberSpec::plain(m.offset, m.degrees.len()).with_degrees(m.degrees.clone())
            }
        })
        .collect()
}

impl JointBatch {
    pub(crate) fn new(
        shape: &mut Shape,
        geometry: Option<&SparseGeometry>,
        records: Option<&RecordEntries>,
        placed: bool,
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
        let prefix = geometry.map_or(0, |sparse| {
            if !placed || sparse.members().is_empty() {
                sparse.degrees().count()
            } else {
                0
            }
        });
        let (degrees, widths): (Vec<_>, Vec<_>) = geometry
            .into_iter()
            .flat_map(placed_windows)
            .chain(products.iter().map(|p| (p.degrees.as_slice(), 4)))
            .unzip();
        let schedule =
            RecordSchedule::from_windows(&boolean_rounds(&native), OUTPUTS, &degrees, &widths)?;
        let specs = joint_member_specs(log_t, &schedule);
        let lowered = LoweredSchedule::lower(schedule.schedule(), &specs)?;
        let core = CoreStorage::declare(shape, &lowered, OUTER..=OUTER)?;
        let unit = shape.table(1, OUTER..=OUTER)?;
        let reply = shape.table(REPLY_FIELDS, OUTER..=OUTER)?;
        let receipt_fields = lowered
            .data_len()
            .checked_add(STAMP_FIELDS)
            .and_then(|n| n.checked_add(1))
            .ok_or(PlanError::Overflow)?;
        let _ = ChunkStorage::declare(shape, receipt_fields)?;
        Ok(Self {
            schedule,
            lowered,
            core,
            unit,
            reply,
            prefix,
            products,
            records: records.cloned().unwrap_or_default(),
        })
    }

    pub(in crate::backend) fn accepts(&self, members: &[Box<dyn HostedProver>]) -> bool {
        let Some((other, products)) = members.split_at_checked(self.prefix) else {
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

    /// Each hosted member the engine driver replays, as its degrees and output
    /// width in member order.
    pub(in crate::backend) fn windows(&self) -> Vec<(Vec<usize>, usize)> {
        self.schedule
            .members()
            .skip(1)
            .map(|(_, m)| {
                (
                    m.degrees.iter().map(|&d| usize::from(d)).collect(),
                    m.outputs,
                )
            })
            .collect()
    }
}

impl Layout {
    pub(super) fn new(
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
        if joint.prefix != 0 {
            return Err(BitzError::Shape);
        }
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
            slots.push(Slots {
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
pub(super) struct Decoder {
    pub(super) metadata: Vec<u64>,
    pub(super) fields: Vec<F128>,
    values: [F128; 2],
}

#[cfg(feature = "cuda")]
impl Decoder {
    pub(super) fn new(member: &MemberShape, pieces: &[BoundPiece]) -> Result<Self, BitzError> {
        use binary_jolt_verifier::bitz::{
            leaves::{PieceClass, PieceWeight},
            sparse::DecoderWeights,
        };
        let opcode = member.opcode();
        let mut terms = pieces.iter().filter(
            |p| matches!(p.piece.class,PieceClass::Quotient(op)|PieceClass::Gap(op) if op==opcode),
        );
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
    plan: &'a Layout,
    bound: Bound,
    producers: Vec<ResidentMember<'a>>,
    completion: DeviceTable<F128>,
}

impl<'a> SparseWriter<'a> {
    pub(super) fn new(
        ctx: &ProofContext,
        rows: &'a PlacedRows,
        writer: &JointOuter,
        layouts: &'a [SparseLayout],
        plan: &'a Layout,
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
            let mut p = ResidentMember::reserve(ctx, l, first, pointers)?;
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

    pub(in crate::backend) fn joint(&self) -> &'a JointBatch {
        &self.plan.joint
    }

    fn validate_stamp_fields(&self, terminal: Terminal, fields: &[F128]) -> Result<(), OuterError> {
        let stamp = fields
            .iter()
            .copied()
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

pub(in crate::backend::outer) struct Product {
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
    pub(in crate::backend) fn prove(
        &self,
        ctx: &ProofContext,
        outer_tables: &OuterTables,
        log_t: usize,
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
                .map(|member| window(member.as_ref()))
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
            let (run, _, hosted_final_claims) = {
                let mut hosted_refs: Vec<&mut dyn HostedProver> = hosted_members
                    .iter_mut()
                    .map(|m| m.as_mut() as &mut dyn HostedProver)
                    .collect();
                run_outer_engine_batch(
                    ctx,
                    self.core,
                    &self.lowered,
                    &self.schedule,
                    outer_tables,
                    log_t,
                    Some(self.unit),
                    self.reply,
                    words,
                    patches,
                    active_cycles,
                    batch.spartan_outer.tau(),
                    None,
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
        let auxiliary = writer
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
        let (run, stamp_fields, _) = run_outer_engine_batch(
            ctx,
            self.core,
            &self.lowered,
            &self.schedule,
            outer_tables,
            log_t,
            Some(self.unit),
            self.reply,
            words,
            patches,
            active_cycles,
            batch.spartan_outer.tau(),
            stamp.as_ref().map(|&(w, base, _)| (w, base)),
            auxiliary.as_ref(),
            &mut [],
            &products,
            transcript,
            &values,
        )?;
        let (reduced, rounds) =
            replay_outer_run(&self.schedule, &mut values, run, transcript, out)?;
        if let Some((w, _, expected)) = stamp {
            w.validate_stamp_fields(expected, &stamp_fields)?;
        }
        let wire = self.schedule.outputs(Source::Native, &values)?;
        let [az, bz, cz] = wire.try_into().map_err(|_| OuterError::Relation)?;
        let lane = SpartanOuterOutputClaims { az, bz, cz };
        let claims = expand(&lane);
        let wires = (0..inputs.len())
            .map(|i| self.schedule.outputs(Source::Record(i), &values))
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
        let reservations = self.records.reservations();
        let shape = OuterShape {
            sparse: prologue.map_or(&[][..], SparsePrologue::members),
            auxiliary: draw.as_ref(),
            records: &reservations,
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
            let position = positions.iter().position(|&s| s == Source::Record(index));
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
    let _span = tracing::info_span!("cuda.outer.joint.replay").entered();
    replay_run(schedule.schedule(), transcript, values, run, out).map_err(|err| match err {
        ScheduleError::Op { op_index, .. } => OuterError::Replay(op_index),
        other => OuterError::from(other),
    })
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
/// sparse-free hosted auxiliary and/or GF/carryless products.
#[expect(
    clippy::too_many_arguments,
    reason = "replays one joint outer batch and completes every hosted member outcome"
)]
pub(in crate::backend::outer) fn finish_hosted_replay(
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
    let members_meta: Vec<(Source, &ScheduledMember)> = schedule.members().collect();
    if members_meta.len() != 1 + hosted_members.len() + product_members.len() {
        return Err(OuterError::Relation);
    }
    let coeff = |source: Source| -> Result<F128, OuterError> {
        let pos = members_meta
            .iter()
            .position(|&(s, _)| s == source)
            .ok_or(OuterError::Relation)?;
        let slot = u32::try_from(pos).map_err(|_| OuterError::Relation)?;
        values
            .read_field(slots.coefficients.start + slot)
            .map_err(|kind| OuterError::from(ScheduleError::at(0, kind)))
    };

    let native_wire = schedule.outputs(Source::Native, values)?;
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
    let mut expected = coeff(Source::Native)? * native_scale * eq * (az * bz + cz);

    let mut outcomes = Vec::with_capacity(hosted_members.len() + product_members.len());
    for (idx, (member, final_claim)) in hosted_members
        .into_iter()
        .zip(hosted_final_claims)
        .enumerate()
    {
        let output_claims = schedule.outputs(Source::Record(idx), values)?.to_vec();
        let coefficient = coeff(Source::Record(idx))?;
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
                .outputs(Source::Record(record_idx), values)?
                .to_vec(),
            coeff(Source::Record(record_idx))?,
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

#[expect(
    clippy::too_many_arguments,
    reason = "joint spartan.outer engine runner binds native, sparse, auxiliary, hosted, and product members"
)]
pub(in crate::backend::outer) fn run_outer_engine_batch(
    ctx: &ProofContext,
    core: CoreStorage,
    lowered: &LoweredSchedule,
    schedule: &RecordSchedule,
    outer_tables: &OuterTables,
    log_t: usize,
    unit_id: Option<TableId<F128>>,
    reply_id: TableId<F128>,
    words: &DeviceTable<F128>,
    patches: &RowPatches,
    active_cycles: usize,
    tau: &[F128],
    writer: Option<(&SparseWriter<'_>, Terminal)>,
    placed_aux: Option<&AuxMember>,
    hosted: &mut [&mut dyn HostedProver],
    products: &[Product],
    transcript: &BinaryJoltTranscript,
    values: &Values,
) -> Result<(Run, Vec<F128>, Vec<F128>), OuterError> {
    if let Some((w, _)) = writer {
        for producer in &w.producers {
            let _ = (producer.first, producer.pointers);
        }
    }
    for product in products {
        let _ = (&product.image, &product.buffers);
    }
    let _ = (
        ctx,
        core,
        lowered,
        schedule,
        outer_tables,
        log_t,
        unit_id,
        reply_id,
        words,
        patches,
        active_cycles,
        tau,
        &writer,
        placed_aux,
        &hosted,
        products,
        transcript,
        values,
    );
    #[cfg(feature = "cuda")]
    if cfg!(feature = "cuda") {
        return runtime::run_outer_engine_batch_cuda(
            ctx,
            core,
            lowered,
            schedule,
            outer_tables,
            log_t,
            unit_id,
            reply_id,
            words,
            patches,
            active_cycles,
            tau,
            writer,
            placed_aux,
            hosted,
            products,
            transcript,
            values,
        );
    }
    Err(OuterError::Relation)
}

#[cfg(all(test, feature = "test-utils", feature = "cuda"))]
pub(super) use runtime::binary_jolt_launch_bitz_sparse_placed;

#[cfg(feature = "cuda")]
mod runtime {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr;

    use binary_jolt_prover::stages::hosted::HostedProver;
    use binary_jolt_transcript::schedule::{EndState, Failure, Op, Run, Values};
    use binary_jolt_verifier::bitz::auxiliary::reduce::DEGREE as AUX_DEGREE;
    use binary_jolt_verifier::stages::reduce::cycles::columns::PARTIALS;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use jolt_field::{One, F128};
    use jolt_poly::UnivariatePoly;

    use super::{AuxMember, Product, SparseWriter, REPLY_FIELDS};
    use crate::backend::outer::sparse::{
        run_step, Args, FactorPlan, ResidentMember, Terminal, STAMP_FIELDS, TABLES, THREADS,
    };
    use crate::backend::outer::OuterError;
    use crate::bitz::aux_reduce::records_projection::PlacedM;
    use crate::device::engine::{
        compute_tail_start, BatchSession, ChunkTranscript, CoreStorage, DirectRoundSpec,
        ExternalLaunch, LoweredSchedule, MemberHooks, OuterRunTables, OuterStepper, OuterTables,
        PolyInput, RoundStep, RowPatches, TableAccess, CHUNK_FAULT_OUTER_STATUS, MAX_DEGREE,
    };
    use crate::device::schedule::bytecode::hosted::RecordSchedule;
    use crate::device::schedule::hosted_records::{Cuda, RecordCore, RecordStep};
    use crate::device::schedule::outer::Slots as OuterSlots;
    use crate::device::schedule::ram::batch::LocalStep;
    use crate::device::schedule::{
        cuda_memcpy_async, ScheduleError, SchedulePlan, MEMCPY_DEVICE_TO_DEVICE, SUCCESS,
    };
    use crate::device::{DeviceTable, Handle, ProofContext, TableId};

    #[expect(
        unsafe_code,
        reason = "sparse members bind the checked scratch and row leases"
    )]
    unsafe extern "C" {
        pub(in crate::backend::outer::sparse) fn binary_jolt_launch_bitz_sparse_placed(
            stream: *mut c_void,
            args: *const Args,
            placed: *const PlacedM,
            first: u64,
            pointers: u64,
            terminal: *const Terminal,
            plan: *const FactorPlan,
        ) -> i32;
        fn binary_jolt_launch_bitz_sparse_step(
            stream: *mut c_void,
            args: *const Args,
            placed: *const PlacedM,
            terminal: *const Terminal,
            draw: *const c_void,
        ) -> i32;
    }

    struct EngineSlots<'a, 'b> {
        ext: &'a ExternalLaunch<'b>,
        unit: &'a DeviceTable<F128>,
        member_offset: usize,
        dst: *mut c_void,
    }

    impl OuterSlots<&DeviceTable<F128>> for EngineSlots<'_, '_> {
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
        // SAFETY: `challenge_ptr` is within session `data` and `reply` is writable with len >= 1.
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

    struct HostedStep<'a> {
        member: &'a mut dyn HostedProver,
        member_idx: usize,
        offset: usize,
        rounds: usize,
        first_output: usize,
        output_len: usize,
        prev_poly: Option<UnivariatePoly<F128>>,
    }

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
                preweighted: false,
                reset_wire,
                finish_round,
            })?;
            self.prev_poly = Some(poly);
            Ok(())
        }

        fn finish_terminal(
            &mut self,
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

    impl ResidentMember<'_> {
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
            reason = "launches placed BitZ sparse kernels through checked BatchSession leases"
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
            let outputs = self.shape.endpoint().values().len();
            let mut args = self.args;
            args.round = local as u64;
            let accesses = self.accesses(w);
            // SAFETY: all tables, row leases, draws, and completion stamp are checked by `session`.
            unsafe {
                session.launch_external("bitz_sparse_round", None, &accesses, |ext| {
                    let draw = if local == 0 {
                        ext.coeff_ptr(member_idx)?
                    } else {
                        ext.challenge_ptr(batch_round - 1)?
                    };
                    let stream = ext.stream();
                    let status =
                        SchedulePlan::bitz_launch("binary_jolt_launch_bitz_sparse_step", || {
                            binary_jolt_launch_bitz_sparse_step(
                                stream,
                                &raw const args,
                                w.rows.reader(),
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
                        args.tiles = work.div_ceil(THREADS) as u64;
                        let st = SchedulePlan::bitz_launch(
                            "binary_jolt_launch_bitz_sparse_placed",
                            || {
                                binary_jolt_launch_bitz_sparse_placed(
                                    stream,
                                    &raw const args,
                                    w.rows.reader(),
                                    self.first,
                                    self.pointers,
                                    &raw const terminal,
                                    self.plan,
                                )
                            },
                        );
                        if st == SUCCESS {
                            Ok(())
                        } else {
                            Err(st)
                        }
                    };
                    if local == 0 {
                        let work = if descriptor[0] == 2 {
                            self.tables[1].len()
                        } else {
                            descriptor[3] as usize + 1
                        };
                        if let Err(st) = launch(4, 1).and_then(|()| launch(0, work)) {
                            return Ok(st);
                        }
                    }
                    if let Err(st) = run_step(descriptor, Some(deg), outputs, local, launch) {
                        return Ok(st);
                    }
                    Ok(SUCCESS)
                })?;
            }
            session.run_direct_round(&DirectRoundSpec {
                member_idx,
                batch_round,
                poly: PolyInput::SampleEval {
                    samples: &self.tables[TABLES - 2],
                    offset: 0,
                    degree: u8::try_from(deg).map_err(|_| OuterError::Relation)?,
                },
                preweighted: false,
                reset_wire,
                finish_round,
            })?;
            Ok(())
        }

        #[expect(
            unsafe_code,
            reason = "copies sparse terminal outputs into checked BatchSession output slots"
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
            let mut args = self.args;
            args.round = n as u64;
            let accesses = self.accesses(w);
            // SAFETY: all tables, challenge slot, and output destination are checked by `session`.
            unsafe {
                session.launch_external("bitz_sparse_terminal", None, &accesses, |ext| {
                    let draw = ext.challenge_ptr(member_offset + n - 1)?;
                    let dst = ext.output_slot_ptr(first_output, outputs)?;
                    let stream = ext.stream();
                    let status =
                        SchedulePlan::bitz_launch("binary_jolt_launch_bitz_sparse_step", || {
                            binary_jolt_launch_bitz_sparse_step(
                                stream,
                                &raw const args,
                                w.rows.reader(),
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
                        args.tiles = work.div_ceil(THREADS) as u64;
                        let st = SchedulePlan::bitz_launch(
                            "binary_jolt_launch_bitz_sparse_placed",
                            || {
                                binary_jolt_launch_bitz_sparse_placed(
                                    stream,
                                    &raw const args,
                                    w.rows.reader(),
                                    self.first,
                                    self.pointers,
                                    &raw const terminal,
                                    self.plan,
                                )
                            },
                        );
                        if st == SUCCESS {
                            Ok(())
                        } else {
                            Err(st)
                        }
                    };
                    if let Err(st) = run_step(descriptor, None, outputs, n, launch) {
                        return Ok(st);
                    }
                    let reply = ext.input(&self.tables[TABLES - 2])?;
                    Ok(cuda_memcpy_async(
                        dst,
                        reply,
                        size_of_val(self.shape.endpoint().values()),
                        MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ))
                })?;
            }
            Ok(())
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "launches placed BitZ auxiliary round through checked BatchSession leases"
    )]
    #[expect(
        unsafe_code,
        reason = "launches BitZ auxiliary kernels through checked BatchSession leases"
    )]
    fn launch_aux_round(
        aux: &AuxMember,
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
        let mut accesses = Vec::with_capacity(9);
        for t in aux.tables() {
            accesses.push(if t.is_read_only() {
                TableAccess::read(t)
            } else {
                TableAccess::write(t)
            });
        }
        accesses.push(TableAccess::read(unit));
        accesses.push(TableAccess::write(reply));
        // SAFETY: `aux` tables, `unit`, `reply`, and challenge slots are checked by `session`.
        unsafe {
            session.launch_external("bitz_aux_round", None, &accesses, |ext| {
                let dst = ext.output(reply)?;
                let slots = EngineSlots {
                    ext,
                    unit,
                    member_offset,
                    dst,
                };
                let (status, _) = aux
                    .emit_with_slots(&slots, LocalStep::Round(local))
                    .map_err(|kind| ScheduleError::at(0, kind))?;
                Ok(status)
            })?;
        }
        session.run_direct_round(&DirectRoundSpec {
            member_idx,
            batch_round,
            poly: PolyInput::OmittedLinear {
                coeffs: reply,
                offset: 0,
                degree: AUX_DEGREE as u8,
            },
            preweighted: false,
            reset_wire,
            finish_round,
        })?;
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "launches BitZ auxiliary terminal projection into checked BatchSession output slots"
    )]
    fn launch_aux_terminal(
        aux: &AuxMember,
        session: &mut BatchSession<'_>,
        unit: &DeviceTable<F128>,
        member_offset: usize,
        first_output: usize,
    ) -> Result<(), OuterError> {
        let mut accesses = Vec::with_capacity(8);
        for t in aux.tables() {
            accesses.push(if t.is_read_only() {
                TableAccess::read(t)
            } else {
                TableAccess::write(t)
            });
        }
        accesses.push(TableAccess::read(unit));
        // SAFETY: `aux` tables, `unit`, challenge slots, and output slots are checked by `session`.
        unsafe {
            session.launch_external("bitz_aux_terminal", None, &accesses, |ext| {
                let dst = ext.output_slot_ptr(first_output, PARTIALS)?;
                let slots = EngineSlots {
                    ext,
                    unit,
                    member_offset,
                    dst,
                };
                let (status, _) = aux
                    .emit_with_slots(
                        &slots,
                        LocalStep::Outputs {
                            first: 0,
                            len: PARTIALS,
                        },
                    )
                    .map_err(|kind| ScheduleError::at(0, kind))?;
                Ok(status)
            })?;
        }
        Ok(())
    }

    impl Product {
        #[expect(
            clippy::too_many_arguments,
            reason = "engine external launch binding for one outer product round"
        )]
        #[expect(
            unsafe_code,
            reason = "launches RecordCore product kernel through checked BatchSession leases"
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
            // SAFETY: all record tables, `unit`, `reply`, and challenge slots are checked by `session`.
            unsafe {
                session.launch_external("outer_product_round", None, &accesses, |ext| {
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
                        .map_err(|kind| ScheduleError::at(0, kind))?;
                    Ok(status)
                })?;
            }
            session.run_direct_round(&DirectRoundSpec {
                member_idx,
                batch_round,
                poly: PolyInput::OmittedLinear {
                    coeffs: reply,
                    offset: 0,
                    degree: u8::try_from(deg).map_err(|_| OuterError::Relation)?,
                },
                preweighted: false,
                reset_wire,
                finish_round,
            })?;
            Ok(())
        }

        #[expect(
            unsafe_code,
            reason = "launches RecordCore terminal bind into checked BatchSession output slots"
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
            // SAFETY: all record tables, `unit`, challenge slots, and output slots are checked.
            unsafe {
                session.launch_external("outer_product_terminal", None, &accesses, |ext| {
                    let dst = ext.output_slot_ptr(first_output, 4)?;
                    let slots = EngineSlots {
                        ext,
                        unit,
                        member_offset,
                        dst,
                    };
                    let (status, _) = core
                        .emit(&slots, &Cuda, RecordStep::Terminal { first: 0, len: 4 })
                        .map_err(|kind| ScheduleError::at(0, kind))?;
                    Ok(status)
                })?;
            }
            Ok(())
        }
    }

    struct JointOuterHooks<'a, 'b> {
        ctx: &'a ProofContext,
        stepper: OuterStepper<'a>,
        unit: Option<&'a DeviceTable<F128>>,
        reply: &'a DeviceTable<F128>,
        writer: Option<(&'a SparseWriter<'a>, Terminal)>,
        placed_aux: Option<&'a AuxMember>,
        hosted_steps: Vec<HostedStep<'b>>,
        products: &'a [Product],
        sparse_count: usize,
        aux_index: Option<usize>,
        hosted_start: usize,
        product_start: usize,
        output_offsets: Vec<usize>,
        hosted_final_claims: Vec<F128>,
    }

    impl MemberHooks for JointOuterHooks<'_, '_> {
        type Error = OuterError;

        fn prepare(&mut self, session: &mut BatchSession<'_>) -> Result<(), OuterError> {
            self.stepper.prepare_eq(session)?;
            Ok(())
        }

        fn tail_start(&self, session: &BatchSession<'_>) -> usize {
            let total = session.lowered().total_rounds();
            let member_count = session.lowered().member_count();
            let mut ready = vec![total; member_count];
            let mut active = vec![0usize; member_count];
            ready[0] = self.stepper.bank_ready_round();
            active[0] = self.stepper.active_gruen_rounds();
            compute_tail_start(session.lowered(), &ready, &active)
        }

        fn has_external_terminals(&self) -> bool {
            true
        }

        fn run_round(
            &mut self,
            session: &mut BatchSession<'_>,
            step: RoundStep,
        ) -> Result<(), OuterError> {
            let mi = step.member_idx;
            if mi == 0 {
                self.stepper.run_round(
                    session,
                    step.batch_round,
                    step.reset_wire,
                    step.finish_round,
                )?;
                return Ok(());
            }
            if mi <= self.sparse_count {
                let (w, base) = self.writer.ok_or(OuterError::Relation)?;
                let idx = mi - 1;
                let producer = w.producers.get(idx).ok_or(OuterError::Relation)?;
                let deg = *producer
                    .shape
                    .degrees()
                    .get(step.local_round)
                    .ok_or(OuterError::Relation)?;
                let terminal = Terminal {
                    completed: idx as u64,
                    ..base
                };
                producer.launch_round(
                    session,
                    w,
                    terminal,
                    mi,
                    step.batch_round,
                    step.local_round,
                    deg,
                    step.reset_wire,
                    step.finish_round,
                )?;
                return Ok(());
            }
            if self.aux_index == Some(mi) {
                let aux = self.placed_aux.ok_or(OuterError::Relation)?;
                let unit = self.unit.ok_or(OuterError::Relation)?;
                let member_offset = session.lowered().members()[mi].offset;
                launch_aux_round(
                    aux,
                    session,
                    unit,
                    self.reply,
                    mi,
                    member_offset,
                    step.batch_round,
                    step.local_round,
                    step.reset_wire,
                    step.finish_round,
                )?;
                return Ok(());
            }
            if mi < self.product_start {
                self.hosted_steps[mi - self.hosted_start].run_round(
                    self.ctx,
                    session,
                    self.reply,
                    step.batch_round,
                    step.reset_wire,
                    step.finish_round,
                )?;
                return Ok(());
            }
            let product = self
                .products
                .get(mi - self.product_start)
                .ok_or(OuterError::Relation)?;
            let unit = self.unit.ok_or(OuterError::Relation)?;
            let member_offset = session.lowered().members()[mi].offset;
            product.launch_round(
                session,
                unit,
                self.reply,
                mi,
                member_offset,
                step.batch_round,
                step.local_round,
                step.reset_wire,
                step.finish_round,
            )
        }

        fn run_tail(
            &mut self,
            session: &mut BatchSession<'_>,
            tail_start: usize,
            inline_post: bool,
        ) -> Result<(), OuterError> {
            self.stepper.run_tail(session, tail_start, inline_post)?;
            Ok(())
        }

        fn on_terminal(&mut self, session: &mut BatchSession<'_>) -> Result<(), OuterError> {
            if !session.tail_ran() {
                self.stepper.run_terminal(session, 0)?;
            }
            if let Some((w, base)) = self.writer {
                for (idx, producer) in w.producers.iter().enumerate() {
                    let mi = 1 + idx;
                    let member_offset = session.lowered().members()[mi].offset;
                    let terminal = Terminal {
                        completed: idx as u64,
                        ..base
                    };
                    producer.launch_terminal(
                        session,
                        w,
                        terminal,
                        member_offset,
                        self.output_offsets[mi],
                    )?;
                }
            }
            if let (Some(mi), Some(aux)) = (self.aux_index, self.placed_aux) {
                let unit = self.unit.ok_or(OuterError::Relation)?;
                let member_offset = session.lowered().members()[mi].offset;
                launch_aux_terminal(aux, session, unit, member_offset, self.output_offsets[mi])?;
            }
            self.hosted_final_claims.clear();
            for step in &mut self.hosted_steps {
                let claim = step.finish_terminal(self.ctx, session, self.reply)?;
                self.hosted_final_claims.push(claim);
            }
            for (p_idx, product) in self.products.iter().enumerate() {
                let mi = self.product_start + p_idx;
                let unit = self.unit.ok_or(OuterError::Relation)?;
                let member_offset = session.lowered().members()[mi].offset;
                product.launch_terminal(session, unit, member_offset, self.output_offsets[mi])?;
            }
            Ok(())
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "joint spartan.outer engine runner binds native, sparse, auxiliary, hosted, and product members"
    )]
    pub(super) fn run_outer_engine_batch_cuda(
        ctx: &ProofContext,
        core: CoreStorage,
        lowered: &LoweredSchedule,
        schedule: &RecordSchedule,
        outer_tables: &OuterTables,
        log_t: usize,
        unit_id: Option<TableId<F128>>,
        reply_id: TableId<F128>,
        words: &DeviceTable<F128>,
        patches: &RowPatches,
        active_cycles: usize,
        tau: &[F128],
        writer: Option<(&SparseWriter<'_>, Terminal)>,
        placed_aux: Option<&AuxMember>,
        hosted: &mut [&mut dyn HostedProver],
        products: &[Product],
        transcript: &BinaryJoltTranscript,
        values: &Values,
    ) -> Result<(Run, Vec<F128>, Vec<F128>), OuterError> {
        let _span = tracing::info_span!("cuda.outer.joint").entered();
        let sparse_count = writer.map_or(0, |(w, _)| w.producers.len());
        let aux_index = placed_aux.map(|_| 1 + sparse_count);
        let hosted_start = 1 + sparse_count + usize::from(placed_aux.is_some());
        let product_start = hosted_start + hosted.len();
        let expected_members = product_start + products.len();
        if lowered.member_count() != expected_members {
            return Err(OuterError::Relation);
        }
        let native_offset = lowered.members()[0].offset;
        let run_tables = OuterRunTables::prepare(ctx, outer_tables, log_t, tau, active_cycles)?;
        let stepper = OuterStepper::new(&run_tables, words, patches, native_offset)?;
        let needs_unit = placed_aux.is_some() || !products.is_empty();
        let unit = if needs_unit {
            let id = unit_id.ok_or(OuterError::Relation)?;
            Some(DeviceTable::from_host(ctx, id, &[F128::one()])?.into_read_only())
        } else {
            None
        };
        let reply = ctx.reserve(reply_id, REPLY_FIELDS)?;
        let start = EndState::capture(transcript).map_err(|kind| ScheduleError::at(0, kind))?;

        let mut output_offsets = Vec::with_capacity(expected_members);
        let mut cursor = 0usize;
        for (_, m) in schedule.members() {
            output_offsets.push(cursor);
            cursor += m.outputs;
        }
        if output_offsets.len() != expected_members {
            return Err(OuterError::Relation);
        }

        let hosted_steps: Vec<HostedStep<'_>> = hosted
            .iter_mut()
            .enumerate()
            .map(|(h_idx, member)| {
                let mi = hosted_start + h_idx;
                let spec = &lowered.members()[mi];
                let width = if mi + 1 < output_offsets.len() {
                    output_offsets[mi + 1] - output_offsets[mi]
                } else {
                    cursor - output_offsets[mi]
                };
                HostedStep {
                    member: *member,
                    member_idx: mi,
                    offset: spec.offset,
                    rounds: spec.rounds,
                    first_output: output_offsets[mi],
                    output_len: width,
                    prev_poly: None,
                }
            })
            .collect();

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
        let session = BatchSession::start(ctx, core, lowered, &start, values)?;
        let mut hooks = JointOuterHooks {
            ctx,
            stepper,
            unit: unit.as_ref(),
            reply: &reply,
            writer,
            placed_aux,
            hosted_steps,
            products,
            sparse_count,
            aux_index,
            hosted_start,
            product_start,
            output_offsets,
            hosted_final_claims: Vec::new(),
        };
        let extra = writer.map(|(w, _)| (&w.completion, STAMP_FIELDS));
        chunk.execute_batch(session, &mut hooks, extra, true)?;
        let mut receipt = chunk
            .flush_with_faults()?
            .map_err(|_| OuterError::Relation)?;
        let run = receipt.runs.pop().ok_or(OuterError::Relation)?;
        let stamp_fields = receipt.extras.pop().unwrap_or_default();
        Ok((run, stamp_fields, hooks.hosted_final_claims))
    }
}

impl ResidentMember<'_> {
    fn attach(
        &mut self,
        ctx: &ProofContext,
        slots: &Slots,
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

#[cfg(all(test, feature = "test-utils", feature = "cuda"))]
mod tests;
