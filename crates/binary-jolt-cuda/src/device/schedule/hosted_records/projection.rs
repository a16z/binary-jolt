//! `ProjectionPlan` / `ResidentProjection` implementation for `Family::Keccak`
//! and `Family::Binary` groups inside `RecordBytecodeLayout`, executing
//! directly on `cuda/device/hosted_records.cu` via [`RecordImage::lower_strict`]
//! and [`RecordCore`].

use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::link::keccak::port_link::link_member_columns;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::stages::link::binary::gf::RecordReduction;
use binary_jolt_verifier::stages::link::binary::shapes as binary_shapes;
use binary_jolt_verifier::stages::link::keccak_port::link::KeccakPortLinkDraw;
use binary_jolt_verifier::stages::link::pointer::{MirrorCoefficients, PointerLayout};
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::F128;

use super::super::bytecode::projection::{
    Family, Group, Operation, Piece, ProjectionPlan, ResidentProjection, Sources, Step,
};
use super::lower::{binary_equality_chunks, InputSlices, LeafShape, MemberShape, OutputShape};
use super::{Cuda, RecordCaps, RecordCore, RecordImage, RecordRegions, RecordStep};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, GpuError, Shape, TableId};

const ZERO: F128 = F128::from_raw(0);

fn invalid() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

fn device_err(msg: &'static str) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(msg.into())
}

fn zero_mirror(layout: &PointerLayout) -> Vec<MirrorCoefficients> {
    layout
        .chunks()
        .iter()
        .map(|chunk| MirrorCoefficients {
            mirror: layout.needs_mirror(chunk).then_some(ZERO),
            padding: ZERO,
        })
        .collect()
}

/// Arena plan for one `Keccak` or `Binary` group inside `RecordBytecodeLayout`.
#[derive(Debug)]
pub struct HostedRecordProjectionPlan {
    group: Group,
    inputs: TableId<F128>,
    meta: TableId<F128>,
    levels: TableId<F128>,
    scratch: TableId<F128>,
    caps: RecordCaps,
}

impl HostedRecordProjectionPlan {
    /// Bounds [`RecordImage::lower_strict`] with full prefixes and all terms.
    /// Short prefixes reduce input and fold storage. Zero columns can also
    /// remove terms and their metadata.
    fn family_caps(
        group: &Group,
        descriptor: &FamilyDescriptor,
    ) -> Result<RecordCaps, ScheduleError> {
        if group.degrees.is_empty() || group.sender >= group.degrees.len() {
            return Err(invalid());
        }
        match group.family {
            Family::Keccak(partition) => {
                let table = descriptor
                    .keccak_ports()
                    .iter()
                    .find(|table| table.shape.partition() == partition)
                    .ok_or_else(invalid)?;
                let shape = &table.shape;
                let rounds = shape.record_bits();
                let domain = 1_usize
                    .checked_shl(u32::try_from(rounds).map_err(|_| invalid())?)
                    .ok_or_else(invalid)?;
                let draw = KeccakPortLinkDraw {
                    rho: [ZERO; 2],
                    prefix: ZERO,
                    certificate: zero_mirror(shape.cycle_layout()),
                };
                let members = shape
                    .link_template(&draw, ZERO, ZERO)
                    .map_err(|_| invalid())?;
                let wire = shape.link_outputs();
                if members.len() != group.degrees.len() || wire.len() != group.fields {
                    return Err(invalid());
                }
                let mut leaves = Vec::new();
                let mut columns = 0;
                let mut terms = 0;
                let mut term_factors = 0;
                for (index, (member, degrees)) in members.iter().zip(&group.degrees).enumerate() {
                    let check = member.check();
                    let sends = check.relation() == RecordRelation::GroupFlags;
                    if check.rounds() != rounds
                        || degrees.len() != rounds
                        || sends != (index == group.sender)
                    {
                        return Err(invalid());
                    }
                    for column in link_member_columns(member, &wire) {
                        columns += 1;
                        if !leaves.contains(&column) {
                            leaves.push(column);
                        }
                    }
                    terms += check.terms().len();
                    term_factors += check
                        .terms()
                        .iter()
                        .map(|term| term.factors.len())
                        .sum::<usize>();
                }
                MemberShape {
                    rounds,
                    leaves: vec![LeafShape::dense(rounds, domain); leaves.len()],
                    columns,
                    terms,
                    term_factors,
                    outputs: OutputShape::Columns(wire.len()),
                }
                .caps()
                .map_err(|_| invalid())
            }
            Family::Binary { kind } => {
                let (entry_index, shape) = binary_shapes(descriptor)
                    .map_err(|_| invalid())?
                    .into_iter()
                    .enumerate()
                    .find(|(_, shape)| shape.kind() == kind)
                    .ok_or_else(invalid)?;
                let rounds = shape.rounds();
                let domain = 1_usize
                    .checked_shl(u32::try_from(rounds).map_err(|_| invalid())?)
                    .ok_or_else(invalid)?;
                let rects = descriptor
                    .binary()
                    .get(entry_index)
                    .map(|entry| entry.rects.clone())
                    .ok_or_else(invalid)?;
                let r_cycle = vec![ZERO; descriptor.log_T()];
                let mirror = vec![ZERO; MirrorCoefficients::draws(shape.pointer())];
                let reduction = RecordReduction::new(
                    shape.clone(),
                    rects,
                    0,
                    (&[ZERO; 6], &r_cycle, &r_cycle),
                    (Omega::default(), ZERO, ZERO),
                    ZERO,
                    vec![ZERO; rounds],
                    &mirror,
                )
                .map_err(|_| invalid())?;
                let output_count = reduction.read_count();
                let [degrees] = group.degrees.as_slice() else {
                    return Err(invalid());
                };
                if reduction.degrees() != degrees.as_slice()
                    || output_count != group.fields
                    || group.sender != 0
                {
                    return Err(invalid());
                }
                let full_columns = (RecordReduction::PUBLIC - 1) + output_count;
                let mut leaves: Vec<_> = binary_equality_chunks(rounds)
                    .map(|range| LeafShape::dense(range.len(), 1_usize << range.len()))
                    .collect();
                // A full RecordColumn stores its last value in the tail.
                leaves.resize(
                    leaves.len() + full_columns,
                    LeafShape::dense(rounds, domain - 1),
                );
                let terms = reduction.terms();
                let caps = MemberShape {
                    rounds,
                    leaves,
                    columns: RecordReduction::PUBLIC + output_count,
                    terms: terms.len(),
                    term_factors: terms.iter().map(|term| term.factors.len()).sum(),
                    outputs: OutputShape::Columns(output_count),
                }
                .caps()
                .map_err(|_| invalid())?;
                Ok(caps)
            }
            _ => Err(invalid()),
        }
    }

    /// Declares transient `stage..=stage` tables in `shape` for `group`.
    pub fn declare(
        shape: &mut Shape,
        group: &Group,
        descriptor: &FamilyDescriptor,
        stage: u32,
    ) -> Result<Self, ScheduleError> {
        let caps = Self::family_caps(group, descriptor)?;
        let live = stage..=stage;
        shape.declaring(|shape| {
            Ok(Self {
                group: group.clone(),
                inputs: shape.table(caps.inputs, live.clone())?,
                meta: shape.table(caps.meta, live.clone())?,
                levels: shape.table(caps.levels, live.clone())?,
                scratch: shape.table(caps.scratch, live)?,
                caps,
            })
        })
    }
}

struct ResidentHostedRecordProjection<'a> {
    check: Piece<'a>,
    image: RecordImage,
    inputs: DeviceTable<F128>,
    meta: DeviceTable<F128>,
    levels: DeviceTable<F128>,
    scratch: DeviceTable<F128>,
}

impl ProjectionPlan for HostedRecordProjectionPlan {
    fn scratch_fields(&self) -> usize {
        self.caps.scratch
    }

    fn prepare<'a>(
        &'a self,
        sources: Sources<'a>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError> {
        let _span = tracing::info_span!("cuda.memory.bytecode.record_check.upload.hosted_records")
            .entered();
        if members.len() != self.group.degrees.len() {
            return Err(device_err("hosted record member count mismatch"));
        }
        let ctx = sources.context;
        let to_err = |e: GpuError| BinaryJoltProverError::Device(Box::new(e));
        let upload = |image: RecordImage,
                      input_slices: &InputSlices<'_>,
                      check: Piece<'a>|
         -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError> {
            let actual = image.caps();
            if !self.caps.fits(actual) {
                return Err(device_err(
                    "lowered hosted record exceeds declared arena caps",
                ));
            }
            let inputs = if input_slices.len() == 0 {
                DeviceTable::from_host(ctx, self.inputs, std::slice::from_ref(&ZERO))
                    .map_err(to_err)?
            } else {
                let table = ctx
                    .reserve(self.inputs, input_slices.len())
                    .map_err(to_err)?;
                ctx.stage_with(&table, input_slices.len(), |first, dst| {
                    input_slices.copy_into(first, dst);
                    Ok::<_, GpuError>(())
                })
                .map_err(to_err)?;
                table
            }
            .into_read_only();
            let meta_slice = if image.meta.is_empty() {
                std::slice::from_ref(&ZERO)
            } else {
                &image.meta
            };
            let meta = DeviceTable::from_host(ctx, self.meta, meta_slice)
                .map_err(to_err)?
                .into_read_only();
            let levels = ctx.reserve(self.levels, actual.levels).map_err(to_err)?;
            let scratch = ctx.reserve(self.scratch, actual.scratch).map_err(to_err)?;
            Ok(Box::new(ResidentHostedRecordProjection {
                image,
                inputs,
                meta,
                levels,
                check,
                scratch,
            }))
        };
        let map_err = |e| BinaryJoltProverError::Device(Box::new(e));
        match self.group.family {
            Family::Keccak(partition) => {
                let mut links = Vec::with_capacity(members.len());
                let mut early = Vec::with_capacity(members.len());
                let mut wire = None;
                for (member, degrees) in members.iter().zip(&self.group.degrees) {
                    let Some(HostedDeviceSpec::KeccakLink(link)) = member.device_spec() else {
                        return Err(device_err("missing keccak link"));
                    };
                    let (link_member, link_wire) = link
                        .check
                        .ok_or_else(|| device_err("keccak link spec missing verifier check"))?;
                    if link.partition != Some(partition)
                        || *wire.get_or_insert(link_wire) != link_wire
                    {
                        return Err(device_err(
                            "keccak members disagree on the partition or wire",
                        ));
                    }
                    early.push((link_member, &degrees[..], member.input_claim()));
                    links.push(link);
                }
                let (image, inputs) = RecordImage::link_group(
                    &links,
                    &self.group.degrees,
                    self.group.sender,
                    self.group.fields,
                )
                .map_err(map_err)?;
                let wire = wire.ok_or_else(|| device_err("empty keccak link"))?;
                upload(image, &inputs, Piece::Keccak((wire, early)))
            }
            Family::Binary { kind } => {
                let [member] = members else {
                    return Err(device_err("binary record group expects one member"));
                };
                let spec = member
                    .device_spec()
                    .ok_or_else(|| device_err("missing binary record"))?;
                let HostedDeviceSpec::BinaryRecord(bin) = &spec else {
                    return Err(device_err("missing binary reduction"));
                };
                if bin.reduction.shape().kind() != kind
                    || bin.first_output != RecordReduction::PUBLIC
                    || bin.reduction.read_count() != self.group.fields
                    || bin.reduction.input_claim() != member.input_claim()
                {
                    return Err(device_err(
                        "binary member disagrees with the verifier reduction",
                    ));
                }
                RecordImage::lower_with_inputs(
                    &spec,
                    &self.group.degrees[0],
                    map_err,
                    |image, inputs| upload(image, inputs, Piece::Binary(bin.reduction)),
                )
            }
            _ => Err(device_err("hosted record spec family mismatch")),
        }
    }
}

impl ResidentProjection for ResidentHostedRecordProjection<'_> {
    fn inputs(&self) -> Vec<&DeviceTable<F128>> {
        vec![&self.inputs, &self.meta, &self.levels, &self.scratch]
    }

    fn enqueue(&self, member: usize, step: Step<'_>) -> Result<i32, Failure> {
        let local = match step.operation {
            Operation::Round { round, degree } => RecordStep::Round {
                round,
                degree: usize::from(degree),
            },
            Operation::Outputs { fields } => RecordStep::Terminal {
                first: 0,
                len: fields,
            },
        };
        let regions = RecordRegions {
            inputs: &self.inputs,
            meta: &self.meta,
            levels: &self.levels,
            scratch: &self.scratch,
        };
        let core = RecordCore::for_member(&self.image, regions, member)
            .map_err(|_| Failure::TableShape)?;
        core.emit(step.slots, &Cuda, local)
            .map(|(status, _)| status)
    }

    fn piece(&self) -> Result<Piece<'_>, BinaryJoltProverError> {
        Ok(match &self.check {
            Piece::Keccak((wire, early)) => Piece::Keccak((*wire, early.clone())),
            &Piece::Binary(reduction) => Piece::Binary(reduction),
            Piece::Bigint(_) | Piece::Ports(_) => {
                return Err(device_err("unsupported family in hosted record projection"))
            }
        })
    }
}
