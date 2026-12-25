//! Verifies the address batch and computes the five public folds for batch `reduce.cycles`.

use super::{
    BytecodeReadAddress, BytecodeReadAddressInputClaims, BytecodeReadAddressOutputClaims,
    BytecodeReadPoints, MemoryBytecodeBatchChallenges, MemoryBytecodeBatchInputClaims,
    MemoryBytecodeBatchInputPoints, MemoryBytecodeBatchOutputClaims,
    MemoryBytecodeBatchOutputPoints, MemoryBytecodeBatchSumchecks,
};
use crate::bitz::bigint::BigintClassPlacement;
use crate::bitz::bridge::bigint_record::BigintRecordReduction;
use crate::bitz::bridge::certificate::PointerCertificate;
use crate::bitz::bridge::coverage::RecordReduction as IntegerReduction;
use crate::bitz::bridge::records::RecordRelation;
use crate::claims::bytecode_read::FamilyOccupancy;
use crate::commitment::{BitsCommitmentScheme, Face, FaceClaim};
use crate::continuation::Continuation;
use crate::domain::{clear, clear_ref, StageDomain, Sum};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::RoundBatch;
use crate::hosting::{bigint_record_bits, Hosting};
use crate::points::PointsError;
use crate::program::Program;
use crate::public::bytecode::{packed_bytecode_columns, BytecodeView, HaltSuccessor};
use crate::stages::engine::{self, Batch, Endpoint, Evidence, Hosted, Instance, Members, Wire};
use crate::stages::link::binary::gf::RecordReduction as ProductReduction;
use crate::stages::link::binary::{self, BinaryRecordShape};
use crate::stages::link::keccak_port::link::{LinkCheck, LinkMember, LinkOutput, LINK_MEMBER_COUNT};
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::stages::link::record::RecordRelation as Relation;
use crate::stages::memory::read::Output as MemoryReadBatchOutput;
use crate::stages::memory::value::Output as MemoryValueBatchOutput;
use crate::stages::reduce::ports::PortFamilies;
use crate::stages::router::cycles::Output as RouterCyclesBatchOutput;
use crate::stages::router::slots::Output as RouterSlotsBatchOutput;
use crate::stages::wire::Part;
use crate::statement::{CheckedInputs, FamilyDescriptor};
use crate::transcript::static_columns;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_transcript::event::{Action, EventId};
use jolt_field::F128;
use jolt_sumcheck::BatchPrelude;
use jolt_transcript::{ClaimDomain, ClearDomain, FieldTranscript};
use jolt_verifier::VerifierError;
use std::borrow::Cow;

/// Verified address cells consumed by batch `reduce.cycles` at a low-variable-first bytecode point.
pub struct Output<V = F128> {
    /// The address claim consumed by batch `reduce.cycles`.
    pub claims: BytecodeReadAddressOutputClaims<V>,
    /// The bytecode address point consumed by batch `reduce.cycles`.
    pub points: MemoryBytecodeBatchOutputPoints<F128>,
    /// The bytecode folds in cycle-weight order, consumed by batch `reduce.cycles`.
    pub bytecode_folds: BytecodeFolds<V>,
    /// The static column point of a committed program's bytecode face.
    pub column_point: Option<Vec<F128>>,
}

/// The five bytecode folds: coefficients of a public program's rows, or
/// domain values, the affine folds of a committed program's sent columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BytecodeFolds<V> {
    Public([F128; 5]),
    Sent([V; 5]),
}

impl<V: Clone> BytecodeFolds<V> {
    /// The folds as domain values.
    pub fn values(&self, domain: &impl ClaimDomain<F128, Value = V>) -> [V; 5] {
        match self {
            Self::Public(folds) => folds.map(|fold| domain.constant(fold)),
            Self::Sent(folds) => folds.clone(),
        }
    }
}

impl Output {
    /// Borrows a committed program's checked bytecode face for the joint opening request.
    pub fn face_claim(&self) -> Option<FaceClaim<'_>> {
        self.column_point.as_ref().map(|column_point| FaceClaim {
            row_point: &self.points.bytecode_read_address.address_claim,
            column_point,
            columns: &self.claims.columns,
        })
    }
}

/// Concrete address member and consumed cells at their earlier low-variable-first points.
pub struct Inputs {
    pub batch: MemoryBytecodeBatchSumchecks<F128>,
    pub claims: MemoryBytecodeBatchInputClaims<F128>,
    pub points: MemoryBytecodeBatchInputPoints<F128>,
}

/// The bytecode batch's input claims in a claim domain, at the points of [`Inputs`].
pub struct AddressInputs<'a, V> {
    pub batch: &'a MemoryBytecodeBatchSumchecks<F128>,
    pub claims: &'a BytecodeReadAddressInputClaims<V>,
    pub points: &'a MemoryBytecodeBatchInputPoints<F128>,
    pub straddle: Option<&'a V>,
}

impl<V> Clone for AddressInputs<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for AddressInputs<'_, V> {}

/// Bigint's lane evaluation at the router cycle point and its tag when it owns the wire.
#[derive(Clone, Copy)]
pub struct BigintLaneClaims {
    pub lane: F128,
    pub owned_tag: Option<F128>,
}

/// Converts the upstream outputs and optional bigint lane claims into checked bytecode inputs.
pub fn from_upstream<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    bigint_lanes: Option<BigintLaneClaims>,
) -> Result<Inputs, BinaryJoltVerifierError> {
    let upstream = (router_slots, router_cycles, memory_read, memory_value);
    let (batch, bytecode_read_address) = upstream_cells(checked, upstream, bigint_lanes)?;
    let claims = MemoryBytecodeBatchInputClaims {
        bytecode_read_address,
    };
    Ok(Inputs::assemble(batch, claims))
}

/// [`from_upstream`]'s batch and address cells over any value domain.
pub(crate) fn upstream_cells<S: BitsCommitmentScheme, V: Clone + 'static>(
    checked: &CheckedInputs<'_, S>,
    (router_slots, router_cycles, memory_read, memory_value): (
        &RouterSlotsBatchOutput<V>,
        &RouterCyclesBatchOutput<V>,
        &MemoryReadBatchOutput<V>,
        &MemoryValueBatchOutput<V>,
    ),
    bigint_lanes: Option<BigintLaneClaims>,
) -> Result<
    (
        MemoryBytecodeBatchSumchecks<F128>,
        BytecodeReadAddressInputClaims<V>,
    ),
    BinaryJoltVerifierError,
> {
    let configuration = checked.bytecode_view()?.configuration();
    let points = BytecodeReadPoints::configured(
        configuration,
        &router_slots.x,
        memory_read
            .a_reg(configuration)
            .map_err(term_error)?
            .to_vec(),
        router_cycles.r_3().to_vec(),
        memory_read.r_4().map_err(term_error)?.to_vec(),
        memory_value.r_5().to_vec(),
    )
    .map_err(term_error)?;
    let variant = &router_cycles.claims.variant;
    let read = &memory_read.claims.registers_read_checking;
    let update = &memory_value.claims.registers_val_evaluation;
    let occupancy = FamilyOccupancy {
        advice: variant.advice.is_some(),
        bigint: checked.families().occupied_bigint().is_some(),
        pair: read.pair.is_some(),
    };
    let tag_from_bigint = bigint_lanes.and_then(|claims| claims.owned_tag);
    if bigint_lanes.is_some() != occupancy.bigint || tag_from_bigint.is_some() != occupancy.bigint {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let claims = BytecodeReadAddressInputClaims {
        imm: variant.imm.clone(),
        fall_through_pc: variant.fall_through_pc.clone(),
        pc_plus_imm: variant.pc_plus_imm.clone(),
        pc: variant.pc.clone(),
        next_pc: variant.next_pc.clone(),
        variant: variant.variant.clone(),
        shift_kind: router_cycles.claims.shift.shift_kind.clone(),
        access_kind: router_cycles.claims.memory.access_kind.clone(),
        key_kind: router_cycles.claims.compare.key_kind.clone(),
        branch: router_cycles.claims.branch.branch.clone(),
        rs1_ra: read.rs1_ra.clone(),
        rs2_ra: read.rs2_ra.clone(),
        rd_wa_read: read.rd_wa.clone(),
        rd_wa_write: update.rd_wa.clone(),
        store: update.store.clone(),
        exit: router_cycles.claims.branch.exit.clone(),
        advice: variant.advice.clone(),
        pair: read.pair.clone(),
        rs1_reflected: read.rs1_reflected.clone(),
        rs2_reflected: read.rs2_reflected.clone(),
        rd_read_reflected: read.rd_reflected.clone(),
        rd_write_reflected: update.rd_reflected.clone(),
    };
    let mut batch = batch_from_points(checked, points, occupancy)?;
    let straddle = (router_cycles.straddle.as_ref()).and_then(|(_, values)| values.cells.as_ref());
    if let Some([kind, _]) = straddle {
        let kind = *clear_ref(kind, "straddle kind")?;
        batch.bytecode_read_address = batch.bytecode_read_address.with_straddle(kind);
    }
    Ok((batch, claims))
}

impl Inputs {
    fn assemble(
        batch: MemoryBytecodeBatchSumchecks<F128>,
        claims: MemoryBytecodeBatchInputClaims<F128>,
    ) -> Self {
        let points = input_points(&batch);
        Self {
            batch,
            claims,
            points,
        }
    }

    /// The clear inputs as a view in [`ClearDomain`].
    pub fn view(&self) -> AddressInputs<'_, F128> {
        AddressInputs {
            batch: &self.batch,
            claims: &self.claims.bytecode_read_address,
            points: &self.points,
            straddle: self.batch.bytecode_read_address.straddle(),
        }
    }
}

impl<'a, V: 'static> AddressInputs<'a, V> {
    /// The address inputs over `claims`; a straddle kind needs clear values.
    pub(crate) fn new(
        batch: &'a MemoryBytecodeBatchSumchecks<F128>,
        claims: &'a BytecodeReadAddressInputClaims<V>,
        points: &'a MemoryBytecodeBatchInputPoints<F128>,
    ) -> Read<Self> {
        let straddle = (batch.bytecode_read_address.straddle())
            .map(|kind| clear_ref(kind, "straddle kind"))
            .transpose()?;
        Ok(Self {
            batch,
            claims,
            points,
            straddle,
        })
    }
}

/// The address member's input points.
pub(crate) fn input_points(
    batch: &MemoryBytecodeBatchSumchecks<F128>,
) -> MemoryBytecodeBatchInputPoints<F128> {
    MemoryBytecodeBatchInputPoints {
        bytecode_read_address: batch.bytecode_read_address.input_points(),
    }
}

/// Constructs the same address member for independently evaluated batch-local inputs.
/// Points use bit, kind or address variables before cycle variables; malformed dimensions fail.
pub fn from_points<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    points: BytecodeReadPoints<F128>,
    claims: MemoryBytecodeBatchInputClaims<F128>,
) -> Result<Inputs, BinaryJoltVerifierError> {
    let batch = batch_from_points(checked, points, FamilyOccupancy::EMPTY)?;
    Ok(Inputs::assemble(batch, claims))
}

pub fn batch_from_points<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    points: BytecodeReadPoints<F128>,
    occupancy: FamilyOccupancy,
) -> Result<MemoryBytecodeBatchSumchecks<F128>, BinaryJoltVerifierError> {
    if points.r_3.len() != checked.log_T() {
        return Err(term_error(PointsError::Dimension {
            expected: checked.log_T(),
            actual: points.r_3.len(),
        })
        .into());
    }
    let view = checked.bytecode_view()?;
    let mut batch = MemoryBytecodeBatchSumchecks {
        bytecode_read_address: BytecodeReadAddress::new(
            view.pc_base(),
            view.log_K(),
            points,
            checked.entry_pc(),
            checked
                .continuation()
                .and_then(Continuation::pc_out)
                .unwrap_or(checked.final_pc()),
            view.configuration(),
            view.extent(),
        )?
        .with_occupancy(occupancy),
    };
    if !checked.role().has_output()
        && matches!(checked.preprocessing().program(), Program::Committed(_))
    {
        batch.bytecode_read_address = batch
            .bytecode_read_address
            .with_halt_check(checked.statement().device.panic);
    }
    if let Some(block) = checked.continuation() {
        if let (Some(t_c), Some(pc_out)) = (block.t_c(), block.pc_out()) {
            if t_c < (1_u64 << checked.log_T()) {
                batch.bytecode_read_address =
                    batch
                        .bytecode_read_address
                        .with_cut(checked.final_pc(), t_c, pc_out)?;
            }
        }
    }
    Ok(batch)
}

/// Checks that the terminal successor of a public-program proof is the halt its
/// panic bit claims.
pub fn check_public_halt<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    inputs: &MemoryBytecodeBatchSumchecks<F128>,
) -> Result<(), BinaryJoltVerifierError> {
    let view = checked.bytecode_view()?;
    let Some(rows) = view.rows() else {
        return Ok(());
    };
    if !checked.role().has_output()
        && !rows
            .get(inputs.bytecode_read_address.final_index()?)
            .is_some_and(|row| {
                HaltSuccessor::matches_encoded(
                    view.configuration(),
                    checked.statement().device.panic,
                    row,
                )
            })
    {
        return Err(BinaryJoltVerifierError::FinalPcNotHalt {
            final_pc: checked.final_pc(),
        });
    }
    Ok(())
}

/// Checks a public program's halt successor and draws the native coefficients.
pub fn draw_host_challenges<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    batch: &MemoryBytecodeBatchSumchecks<F128>,
    transcript: &mut impl FieldTranscript<F128>,
) -> Result<MemoryBytecodeBatchChallenges<F128>, BinaryJoltVerifierError> {
    check_public_halt(checked, batch)?;
    Ok(batch.draw_challenges(transcript)?)
}

/// Computes the public folds after an accepted address batch. The verifier and
/// the prover's batch `memory.bytecode` both call it, under every prover registry.
pub fn finish<S: BitsCommitmentScheme, D: ClaimDomain<F128, Value: 'static>>(
    domain: &D,
    checked: &CheckedInputs<'_, S>,
    batch: &MemoryBytecodeBatchSumchecks<F128>,
    (claims, points): (BytecodeReadAddressOutputClaims<D::Value>, MemoryBytecodeBatchOutputPoints<F128>),
    challenges: &MemoryBytecodeBatchChallenges<F128>,
    column_point: Option<Vec<F128>>,
) -> Result<Output<D::Value>, BinaryJoltVerifierError> {
    let view = checked.bytecode_view()?;
    let point = &points.bytecode_read_address.address_claim;
    let weights = (batch.bytecode_read_address)
        .public_weights(&challenges.bytecode_read_address)
        .map_err(term_error)?;
    let bytecode_folds = if let Some(rows) = view.rows() {
        // A domain whose values are not field elements holds the rows'
        // columns as constants; the folds need them as coefficients.
        let columns = if let Ok(columns) = clear_ref::<_, Vec<F128>>(&claims.columns, "") {
                Cow::Borrowed(columns.as_slice())
            } else {
                let columns = packed_bytecode_columns(rows, point, view.configuration());
                Cow::Owned(columns.map_err(term_error)?)
            };
        let folds = weights.fold_columns_in(&ClearDomain, &columns, view.codec(), point);
        BytecodeFolds::Public(folds.map_err(term_error)?)
    } else {
        let folds = weights.fold_columns_in(domain, &claims.columns, view.codec(), point);
        BytecodeFolds::Sent(folds.map_err(term_error)?)
    };
    Ok(Output {
        claims,
        points,
        bytecode_folds,
        column_point,
    })
}

pub(super) fn term_error(error: PointsError) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "BytecodeReadAddress".to_owned(),
        reason: error.to_string(),
    }
}

/// A family whose members batch `memory.bytecode` hosts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Family {
    Keccak(KeccakPartition),
    IntegerM,
    Binary { kind: u16 },
    BigintRecord { class: usize },
    Port { id: usize },
}

/// A hosted member's identity: its family, the relation it checks and its
/// round degrees. An integer, binary or bigint record family hosts one
/// check, which names no relation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Member {
    pub family: Family,
    pub relation: Option<Relation>,
    pub degrees: Vec<usize>,
}

/// One family's hosted members in member order: their round degrees and
/// relations, the member that sends the family's outputs, and how many
/// fields it sends.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Group {
    pub family: Family,
    pub degrees: Vec<Vec<usize>>,
    pub relations: Vec<Option<Relation>>,
    pub sender: usize,
    pub fields: usize,
}

impl Group {
    /// Each member's identity, in member order.
    pub fn members(&self) -> impl Iterator<Item = Member> + '_ {
        let members = self.relations.iter().zip(&self.degrees);
        members.map(|(&relation, degrees)| Member {
            family: self.family,
            relation,
            degrees: degrees.clone(),
        })
    }

    /// The fields each member sends.
    pub fn widths(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.degrees.len()).map(|i| if i == self.sender { self.fields } else { 0 })
    }

    /// The groups before the bigint records, in member order: each Keccak
    /// partition, the integer records, then each binary record shape.
    pub fn records<'a>(
        keccak: impl IntoIterator<Item = &'a KeccakPortShape>,
        integer: Option<&RecordPlacement>,
        binary: &[BinaryRecordShape],
    ) -> Result<Vec<Self>, ProofDecodeError> {
        let shape = |_| ProofDecodeError::ProofShape;
        let mut groups = Vec::new();
        // The Keccak GroupFlags check sends last. Every other group sends first.
        for keccak in keccak {
            let checks = keccak.link_checks().map_err(shape)?;
            let (relations, degrees) = checks.into_iter().map(|(r, d)| (Some(r), d)).unzip();
            groups.push(Self {
                family: Family::Keccak(keccak.partition()),
                degrees,
                relations,
                sender: LINK_MEMBER_COUNT - 1,
                fields: keccak.link_outputs().len(),
            });
        }
        if let Some((placement, (pointer, rounds))) =
            integer.and_then(|p| Some((p, p.pointer().zip(p.log_records())?)))
        {
            let degree = RecordRelation::new(pointer.widths().len())
                .map_err(shape)?
                .masked_degree();
            groups.push(Self::sending(
                Family::IntegerM,
                vec![vec![degree; rounds as usize]],
                PointerCertificate::planned_read_count(placement),
            ));
        }
        for binary in binary {
            groups.push(Self::sending(
                Family::Binary { kind: binary.kind() },
                binary.degrees().map_err(shape)?,
                binary.record_outputs(),
            ));
        }
        Ok(groups)
    }

    pub(crate) fn bigint(class: &BigintClassPlacement) -> Result<Self, ProofDecodeError> {
        let height = 1u64
            .checked_shl(bigint_record_bits(class)?)
            .filter(|&height| class.live() <= height)
            .ok_or(ProofDecodeError::ProofShape)?;
        let pointer = class.pointer().ok_or(ProofDecodeError::ProofShape)?;
        let degrees = BigintRecordReduction::degrees_for(height, pointer.pointer())
            .map_err(|_| ProofDecodeError::ProofShape)?;
        Ok(Self::sending(
            Family::BigintRecord {
                class: class.ordinal(),
            },
            vec![degrees],
            BigintRecordReduction::planned_read_count(class),
        ))
    }

    /// The groups of a checked statement, which the prover's queued members follow.
    pub fn for_checked<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
    ) -> Result<Vec<Self>, ProofDecodeError> {
        let hosting = checked.hosting()?;
        Self::for_descriptor(checked.families(), &hosting, checked.port_families())
    }

    /// Every hosted group of a statement's batch `memory.bytecode` in member
    /// order, with each member's degrees taken from `hosting`: the
    /// [`records`](Self::records), each bigint record class, then each port
    /// family with the relations of its admitted plan.
    pub fn for_descriptor(
        descriptor: &FamilyDescriptor,
        hosting: &Hosting,
        ports: &PortFamilies,
    ) -> Result<Vec<Self>, ProofDecodeError> {
        let shape = |_| ProofDecodeError::ProofShape;
        let keccak = descriptor.keccak_ports().iter().map(|table| &table.shape);
        let binary = binary::shapes(descriptor).map_err(shape)?;
        let mut groups = Self::records(keccak, descriptor.integer_placement(), &binary)?;
        for class in descriptor.bigint_placement().map_or(&[][..], |p| p.classes()) {
            groups.push(Self::bigint(class)?);
        }
        let families = ports.families().iter().zip(ports.relations());
        for ((geometry, relations), &fields) in families.zip(&ports.schedule().fields) {
            let degrees = vec![Vec::new(); relations.len()];
            groups.push(Self {
                relations: relations.into_iter().map(Some).collect(),
                ..Self::sending(Family::Port { id: geometry.id }, degrees, fields)
            });
        }
        let mut profiles = hosting.members(RoundBatch::Bytecode);
        for degrees in groups.iter_mut().flat_map(|group| &mut group.degrees) {
            *degrees = profiles.next().ok_or(ProofDecodeError::ProofShape)?.to_vec();
        }
        if profiles.next().is_some() || ports.families().len() != ports.schedule().fields.len() {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(groups)
    }

    /// A family whose first member sends `fields` and whose members name no relation.
    pub fn sending(family: Family, degrees: Vec<Vec<usize>>, fields: usize) -> Self {
        Self {
            family,
            relations: vec![None; degrees.len()],
            degrees,
            sender: 0,
            fields,
        }
    }
}

/// A family that batch `memory.bytecode` hosts: members that share one sent
/// span, each with its degrees, its input claim and its terminal over the
/// span. The Keccak, integer, bigint and port families evaluate in the clear,
/// so they host only for a domain whose values are field elements.
pub trait Sender<D: StageDomain> {
    /// The fields the family sends.
    fn width(&self) -> usize;
    /// Each member's round degrees, in member order.
    fn degrees(&self) -> Vec<&[usize]>;
    fn input(&self, member: usize, domain: &mut D) -> Read<D::Value>;
    fn terminal(
        &self,
        member: usize,
        span: &[D::Value],
        point: &[F128],
        domain: &mut D,
    ) -> Read<Sum<D::Value>>;
}

type Read<T> = Result<T, BinaryJoltVerifierError>;
type ReadSum<D> = Read<Sum<<D as ClaimDomain<F128>>::Value>>;

const KECCAK: &str = "Keccak record link";
const INTEGER: &str = "M record reduction";
const BIGINT: &str = "Xbigint record reduction";

/// A family terminal over clear cells, for a domain whose values are field elements.
pub(crate) fn clear_terminal<V: Clone + 'static>(
    span: &[V],
    check: &'static str,
    terminal: impl FnOnce(Vec<F128>) -> Read<F128>,
) -> Read<Sum<V>> {
    Ok(Sum::new(clear(terminal(clear(span.to_vec(), check)?)?, check)?))
}

impl<D: StageDomain, S: Sender<D> + ?Sized> Sender<D> for &S {
    fn width(&self) -> usize {
        (**self).width()
    }
    fn degrees(&self) -> Vec<&[usize]> {
        (**self).degrees()
    }
    fn input(&self, member: usize, domain: &mut D) -> Read<D::Value> {
        (**self).input(member, domain)
    }
    fn terminal(
        &self,
        member: usize,
        span: &[D::Value],
        point: &[F128],
        domain: &mut D,
    ) -> Read<Sum<D::Value>> {
        (**self).terminal(member, span, point, domain)
    }
}

/// One Keccak partition: its sent outputs in wire order and its early
/// members with their degrees and inputs.
pub type Partition<'h> = (&'h [LinkOutput], Vec<(&'h LinkMember, &'h [usize], F128)>);

impl<D: StageDomain> Sender<D> for Partition<'_> {
    fn width(&self) -> usize {
        self.0.len()
    }
    fn degrees(&self) -> Vec<&[usize]> {
        self.1.iter().map(|&(_, degrees, _)| degrees).collect()
    }
    fn input(&self, member: usize, _: &mut D) -> Read<D::Value> {
        clear(self.1.get(member).ok_or(ProofDecodeError::ProofShape)?.2, KECCAK)
    }
    fn terminal(&self, member: usize, span: &[D::Value], point: &[F128], _: &mut D) -> ReadSum<D> {
        let &(member, _, input) = self.1.get(member).ok_or(ProofDecodeError::ProofShape)?;
        clear_terminal(span, KECCAK, |span| {
            Ok(LinkCheck::new(member.clone(), input, &span, self.0)?.terminal(point)?)
        })
    }
}

impl<D: StageDomain> Sender<D> for IntegerReduction {
    fn width(&self) -> usize {
        self.certificate().read_count()
    }
    fn degrees(&self) -> Vec<&[usize]> {
        vec![IntegerReduction::degrees(self)]
    }
    fn input(&self, _: usize, _: &mut D) -> Read<D::Value> {
        clear(self.input_claim(), INTEGER)
    }
    fn terminal(&self, _: usize, span: &[D::Value], point: &[F128], _: &mut D) -> ReadSum<D> {
        clear_terminal(span, INTEGER, |span| Ok(self.member(span)?.terminal(point)?))
    }
}

impl<D: StageDomain> Sender<D> for BigintRecordReduction {
    fn width(&self) -> usize {
        self.read_count()
    }
    fn degrees(&self) -> Vec<&[usize]> {
        vec![BigintRecordReduction::degrees(self)]
    }
    fn input(&self, _: usize, _: &mut D) -> Read<D::Value> {
        clear(self.input_claim(), BIGINT)
    }
    fn terminal(&self, _: usize, span: &[D::Value], point: &[F128], _: &mut D) -> ReadSum<D> {
        clear_terminal(span, BIGINT, |span| Ok(self.member(span)?.expected_final_claim(point)?))
    }
}

impl<D: StageDomain> Sender<D> for ProductReduction<D::Value> {
    fn width(&self) -> usize {
        self.read_count()
    }
    fn degrees(&self) -> Vec<&[usize]> {
        vec![ProductReduction::degrees(self)]
    }
    fn input(&self, _: usize, _: &mut D) -> Read<D::Value> {
        Ok(self.input_claim())
    }
    fn terminal(
        &self,
        _: usize,
        span: &[D::Value],
        point: &[F128],
        domain: &mut D,
    ) -> Read<Sum<D::Value>> {
        self.terminal(span, domain, point)
    }
}

/// The hosted families of batch `memory.bytecode` in member order: each
/// Keccak partition's early members, the integer, binary and bigint records,
/// then the port families.
pub struct Shape<'h, D: StageDomain> {
    pub senders: Vec<Box<dyn Sender<D> + 'h>>,
    /// How many static columns a structured proof carries, if any. The
    /// batch checks their presence against the program mode after the
    /// rounds and keeps their count through the terminal and the fold. The
    /// stream's plan fixes them, so it leaves this `None`.
    pub columns: Option<Option<usize>>,
}

impl<D: StageDomain> Default for Shape<'_, D> {
    fn default() -> Self {
        Self {
            senders: Vec::new(),
            columns: None,
        }
    }
}

impl<D: StageDomain> Shape<'_, D> {
    /// Each member's family index, family, index in its family and degrees,
    /// in member order.
    pub fn members(&self) -> impl Iterator<Item = (usize, &dyn Sender<D>, usize, &[usize])> {
        (self.senders.iter().enumerate()).flat_map(|(index, sender)| {
            let sender = sender.as_ref();
            (sender.degrees().into_iter().enumerate())
                .map(move |(member, degrees)| (index, sender, member, degrees))
        })
    }
}

/// The batch's native claims and each family's decoded span.
pub struct Outputs<V> {
    claims: BytecodeReadAddressOutputClaims<V>,
    spans: Vec<Vec<V>>,
}

enum Slot<'h, D: StageDomain> {
    /// The `member`-th member of the `index`-th family.
    Sent {
        sender: &'h dyn Sender<D>,
        degrees: &'h [usize],
        index: usize,
        member: usize,
    },
    /// A public group's member, for a plan that runs no checks.
    Planned(&'h [usize]),
}

impl<D: StageDomain> Hosted<D, (), Outputs<D::Value>> for Slot<'_, D> {
    fn degrees(&self) -> &[usize] {
        match self {
            Self::Sent { degrees, .. } | Self::Planned(degrees) => degrees,
        }
    }

    fn input(&self, &(): &(), domain: &mut D) -> Read<D::Value> {
        match self {
            Self::Sent { sender, member, .. } => sender.input(*member, domain),
            Self::Planned(_) => Err(ProofDecodeError::ProofShape.into()),
        }
    }

    fn terminal(
        &self,
        outputs: &Outputs<D::Value>,
        point: &[F128],
        domain: &mut D,
    ) -> Read<Option<Sum<D::Value>>> {
        let Self::Sent {
            sender,
            index,
            member,
            ..
        } = self
        else {
            return Err(ProofDecodeError::ProofShape.into());
        };
        let span = outputs.spans.get(*index).ok_or(ProofDecodeError::ProofShape)?;
        sender.terminal(*member, span, point, domain).map(Some)
    }
}

struct Bytecode<'h, D: StageDomain> {
    inputs: AddressInputs<'h, D::Value>,
    challenges: &'h MemoryBytecodeBatchChallenges<F128>,
    view: BytecodeView<'h>,
    input: D::Value,
    shape: &'h Shape<'h, D>,
    planned: &'h [Group],
}

impl<'h, D: StageDomain> Bytecode<'h, D> {
    /// Computes the native input claim in `domain`, which can fail, before
    /// the engine admits the rounds.
    fn new<S: BitsCommitmentScheme>(
        checked: &'h CheckedInputs<'_, S>,
        (inputs, challenges): (AddressInputs<'h, D::Value>, &'h MemoryBytecodeBatchChallenges<F128>),
        shape: &'h Shape<'h, D>,
        planned: &'h [Group],
        domain: &D,
    ) -> Read<Self> {
        let batch = &inputs.batch.bytecode_read_address;
        let draws = &challenges.bytecode_read_address;
        let input = batch.input_in(domain, inputs.claims, inputs.straddle, draws)?;
        Ok(Self {
            inputs,
            challenges,
            view: checked.bytecode_view()?,
            input,
            shape,
            planned,
        })
    }

    /// The static columns the proof sends, which a public program derives.
    fn columns(&self) -> usize {
        let committed = self.view.rows().is_none();
        let sent = self.shape.columns.map_or(SHEET_COLUMNS, Option::unwrap_or_default);
        if committed {
            sent
        } else {
            0
        }
    }

    fn widths(&self) -> Vec<usize> {
        let planned = self.planned.iter().flat_map(Group::widths);
        let sent = self.shape.senders.iter().map(|sender| sender.width());
        sent.chain(planned).collect()
    }

    fn slots(&self) -> impl Iterator<Item = Slot<'_, D>> {
        let sent = (self.shape.members()).map(|(index, sender, member, degrees)| Slot::Sent {
            sender,
            degrees,
            index,
            member,
        });
        let planned = (self.planned.iter().flat_map(|group| &group.degrees))
            .map(|degrees| Slot::Planned(degrees));
        sent.chain(planned)
    }
}

impl<D: StageDomain> Batch<D> for Bytecode<'_, D> {
    const STAGE: &'static str = "memory.bytecode";
    type Inputs = ();
    type Points = MemoryBytecodeBatchOutputPoints<F128>;
    type Outputs = Outputs<D::Value>;

    fn prelude(&self) -> Read<BatchPrelude<F128>> {
        Ok(self.inputs.batch.geometry()?)
    }

    fn parts(&self) -> Read<(Part, Part)> {
        let hosted = self.slots().count();
        let sent: usize = self.widths().iter().sum();
        let mut reads = vec![1];
        reads.extend(Some(self.columns()).filter(|&width| width > 0));
        reads.extend(self.widths().into_iter().filter(|&width| width > 0));
        let events = if self.view.rows().is_none() {
            vec![(Action::Send, 1 + self.columns() + sent)]
        } else {
            let hosted = (sent > 0).then_some((Action::Send, sent));
            [(Action::Send, 1), (Action::Skip, SHEET_COLUMNS)]
                .into_iter()
                .chain(hosted)
                .collect()
        };
        let inputs = [(Action::Skip, 1)]
            .into_iter()
            .chain((hosted > 0).then_some((Action::Skip, hosted)));
        Ok((
            Part {
                reads: Vec::new(),
                events: inputs.collect(),
            },
            Part { reads, events },
        ))
    }

    fn hosted(&self) -> Read<Members<'_, Self, D>> {
        Ok(self
            .slots()
            .map(|slot| Box::new(slot) as Box<dyn Hosted<_, _, _> + '_>)
            .collect())
    }

    fn inputs<E: Evidence<D>>(&self, _: &mut Wire<'_, D, E>) -> Read<((), Vec<D::Value>)> {
        record!(bytecode(&self.challenges.bytecode_read_address));
        Ok(((), vec![self.input.clone()]))
    }

    fn points(&self, native_point: &[F128]) -> Read<MemoryBytecodeBatchOutputPoints<F128>> {
        let inputs = self.inputs;
        Ok(inputs
            .batch
            .derive_opening_points(native_point, inputs.points)?)
    }

    fn outputs<E: Evidence<D>>(
        &self,
        wire: &mut Wire<'_, D, E>,
        &(): &(),
        points: &MemoryBytecodeBatchOutputPoints<F128>,
    ) -> Read<Outputs<D::Value>> {
        let committed = self.view.rows().is_none();
        if (self.shape.columns).is_some_and(|sent| sent.is_some() != committed) {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "BytecodeReadAddress".to_owned(),
                reason: "static columns differ from the program mode".to_owned(),
            }
            .into());
        }
        let address_claim = *wire.read(1)?.first().ok_or(ProofDecodeError::ProofShape)?;
        let [address] = wire.decode_array()?;
        let point = &points.bytecode_read_address.address_claim;
        let columns = match self.view.rows() {
            Some(rows) => packed_bytecode_columns(rows, point, self.view.configuration())
                .map_err(term_error)?,
            None if self.columns() > 0 => wire.read(self.columns())?.to_vec(),
            None => Vec::new(),
        };
        let claims = MemoryBytecodeBatchOutputClaims {
            bytecode_read_address: BytecodeReadAddressOutputClaims {
                address_claim,
                columns,
            },
        };
        // Structured columns keep their length until the terminal and the fold
        // check it, as the hosted entry always has.
        if self.shape.columns.is_none() {
            let batch = &self.inputs.batch;
            batch.validate_output_claims(&claims)?;
            batch.validate_aliases(&claims)?;
        }
        record!(openings(&claims, points));
        let columns = if committed {
            wire.decode(self.columns())?
        } else {
            let public = claims.bytecode_read_address.columns;
            wire.domain().public_vector(public).values
        };
        let mut spans = Vec::with_capacity(self.shape.senders.len());
        for sender in &self.shape.senders {
            let width = sender.width();
            if width > 0 {
                let _ = wire.read(width)?;
            }
            spans.push(wire.decode(width)?);
        }
        let claims = BytecodeReadAddressOutputClaims {
            address_claim: address,
            columns,
        };
        Ok(Outputs { claims, spans })
    }

    fn native_terminal(
        &self,
        outputs: &Outputs<D::Value>,
        points: &MemoryBytecodeBatchOutputPoints<F128>,
        domain: &mut D,
    ) -> Read<Vec<Sum<D::Value>>> {
        let claims = &outputs.claims;
        let term = self.inputs.batch.bytecode_read_address.expected_in(
            domain,
            &claims.address_claim,
            &claims.columns,
            &points.bytecode_read_address.address_claim,
            &self.challenges.bytecode_read_address,
        )?;
        domain.record_scalar("claim.output", &term);
        Ok(vec![Sum::new(term)])
    }
}

/// The output claims and points of batch `memory.bytecode`, each hosted
/// family's decoded span, and every hosted endpoint in member order.
pub type Reduced<V> = (
    BytecodeReadAddressOutputClaims<V>,
    MemoryBytecodeBatchOutputPoints<F128>,
    Vec<Vec<V>>,
    Vec<Endpoint<V>>,
);

/// Verifies batch `memory.bytecode` after [`draw_host_challenges`].
pub fn verify_batch<'h, S: BitsCommitmentScheme, D: StageDomain, E: Evidence<D>>(
    checked: &'h CheckedInputs<'_, S>,
    inputs: AddressInputs<'h, D::Value>,
    challenges: &'h MemoryBytecodeBatchChallenges<F128>,
    shape: &'h Shape<'h, D>,
    (evidence, domain): (&mut E, &mut D),
) -> Read<Reduced<D::Value>> {
    let batch = Bytecode::new(checked, (inputs, challenges), shape, &[], domain)?;
    let reduced = engine::verify(Instance::new(&batch)?, evidence, domain)?;
    let Outputs { claims, spans } = reduced.outputs;
    Ok((claims, reduced.points, spans, reduced.endpoints))
}

/// The plan of batch `memory.bytecode` for the public `groups`, which the
/// prover's steps follow.
pub fn events<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    inputs: &Inputs,
    challenges: &MemoryBytecodeBatchChallenges<F128>,
    groups: &[Group],
) -> Read<Vec<(Action, EventId<'static>)>> {
    let shape = Shape::<ClearDomain>::default();
    let batch = Bytecode::new(checked, (inputs.view(), challenges), &shape, groups, &ClearDomain)?;
    let events = Instance::new(&batch)?.plan().events().collect();
    Ok(events)
}

/// The output, each hosted family's span and every hosted endpoint.
pub type Verified<V> = (Output<V>, Vec<Vec<V>>, Vec<Endpoint<V>>);

/// Verifies batch `memory.bytecode` by [`verify_batch`], then draws a
/// committed program's static column point and computes the folds.
pub fn verify<'h, S: BitsCommitmentScheme, D: StageDomain, E: Evidence<D>>(
    checked: &'h CheckedInputs<'_, S>,
    inputs: AddressInputs<'h, D::Value>,
    challenges: &'h MemoryBytecodeBatchChallenges<F128>,
    shape: &'h Shape<'h, D>,
    (evidence, domain): (&mut E, &mut D),
) -> Read<Verified<D::Value>> {
    let (claims, points, spans, endpoints) =
        verify_batch(checked, inputs, challenges, shape, (&mut *evidence, &mut *domain))?;
    let column_point = (checked.preprocessing().program().key())
        .map(|_| static_columns(evidence.transcript(), Face::Bytecode))
        .transpose()?;
    let output = finish(
        domain,
        checked,
        inputs.batch,
        (claims, points),
        challenges,
        column_point,
    )?;
    Ok((output, spans, endpoints))
}

#[cfg(test)]
mod tests {
    use super::{verify, AddressInputs, Output, ProductReduction, Shape};
    use crate::error::BinaryJoltVerifierError;
    use crate::proof::stream::ProofChannel;
    use crate::stages::memory::bytecode::MemoryBytecodeBatchChallenges;
    use crate::statement::CheckedInputs;
    use crate::transcript::RecordedTranscript;
    use crate::verifier::outer::tests::{Counts, Value};
    use crate::whir::verify::WhirBits;
    use jolt_field::F128;

    // keep: (c) batch `memory.bytecode`, its opaque input claims and its binary
    // records verify over a domain whose values have no extraction, arithmetic
    // or equality
    #[test]
    fn bytecode_compiles_for_an_opaque_domain() {
        fn entry(
            checked: &CheckedInputs<'_, WhirBits>,
            (inputs, challenges): (AddressInputs<'_, Value>, &MemoryBytecodeBatchChallenges<F128>),
            records: &[ProductReduction<Value>],
            channel: &mut ProofChannel<'_, RecordedTranscript>,
        ) -> Result<Output<Value>, BinaryJoltVerifierError> {
            let senders = records.iter().map(|record| Box::new(record) as _);
            let shape = Shape {
                senders: senders.collect(),
                columns: None,
            };
            let domain = &mut Counts::default();
            Ok(verify(checked, inputs, challenges, &shape, (channel, domain))?.0)
        }
        let _ = entry;
    }
}
