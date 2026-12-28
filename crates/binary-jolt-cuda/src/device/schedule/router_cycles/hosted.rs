mod image;

use std::ops::RangeInclusive;

use binary_jolt_arith::{BitLinearMap, BytecodeRow, LOG_T_MAX, ROW_WORDS, SHEET_COLUMNS};
use binary_jolt_kernels::router::cycle::{CycleColumnStorage, SparseCycleColumn};
use binary_jolt_prover::stages::hosted::device::{
    CycleColumnSpec, CycleProjectionSpec, CycleTermsSpec, DeviceCompletion, DeviceMemberTerminal,
    NativeCyclesSpec,
};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::claims::{SourceId, SourceShape};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use jolt_field::{Zero, F128};

use self::image::{
    Builder, Image, AFFINE, BIT, CONST_ONE, DENSE_WEIGHT, EMBED, FETCHED, LIFT, ONE_HOT, POSITION,
    PROJECTED, SOURCE_ENDPOINT, STRADDLE_ADDRESS, STRADDLE_CODE, WEIGHTED, WEIGHT_ENDPOINT, WORD,
    ZERO,
};
use super::bridge::ProjectedCycleWeights;
use super::{RouterCyclesResident, MAX_WORDS};
use crate::device::ffi::{Handle, Status};
use crate::device::schedule::outer::equality;
use crate::device::schedule::{ProducerStep, ScheduleError};
use crate::device::{
    whir, DeviceTable, ExpandedTrace, ProofContext, Shape, StaticInput, StreamInputs, TableId,
};

const THREADS: usize = 128;
const ROUND_BLOCKS: usize = 4096;
const END_BLOCKS: usize = 128;
const DECODED_ROUNDS: usize = 5;
// Only M, GF and carryless register a cached coverage endpoint.
const MAX_COVERAGE: usize = 3;
const MAX_GROUP_MEMBERS: usize = 16;
const MAX_GROUP_SOURCES: usize = 64;
const NO_SRC: u8 = u8::MAX;
const NO_JOB: u32 = u32::MAX;

const SRC_GROUP_WORD: u8 = 0;
const SRC_GROUP_INDEX: u8 = 1;
const SRC_GROUP_SHEET0: u8 = 2;
const SRC_GROUP_CONST_ONE: u8 = 3;
const SRC_GROUP_GENERIC: u8 = 4;

const SRC_FLAG_OWNER_NIBBLE: u8 = 1 << 0;
const SRC_FLAG_HAS_SUFFIX: u8 = 1 << 1;

const COL_FLAG_CARRYLESS: u8 = 1 << 0;
const COL_FLAG_PROJECTED: u8 = 1 << 1;
const COL_FLAG_ZERO_WT: u8 = 1 << 2;

const JOB_DESC: u8 = 0;
const JOB_CANONICAL_SRC: u8 = 1;
const JOB_WEIGHT_EP: u8 = 2;
const JOB_CONST: u8 = 3;
const JOB_PROJ_SPARSE: u8 = 4;

const MODE_EARLY: u32 = 0;
const MODE_CLAIM: u32 = 1;
const MODE_SCATTER_EVAL: u32 = 2;
const MODE_MATERIALIZE: u32 = 3;
const MODE_FOLD_SPLIT: u32 = 4;
const MODE_FOLD_PACKED: u32 = 5;

const ROUND_FLAG_HAS_NIBBLE: u32 = 1 << 0;
const ROUND_FLAG_HAS_EARLY_SPARSE: u32 = 1 << 1;
const ROUND_FLAG_HAS_PROJECTED: u32 = 1 << 2;
const ROUND_FLAG_LINEAR_W: u32 = 1 << 3;
const ROUND_FLAG_SCATTER_FIRST: u32 = 1 << 4;
const ROUND_FLAG_WRITE_W: u32 = 1 << 5;
const ROUND_FLAG_STREAM: u32 = 1 << 6;

const EP_PHASE_FINALIZE_SOURCES: u32 = 0;
const EP_PHASE_ENDPOINTS: u32 = 1;

#[derive(Clone, Copy, Debug)]
pub struct HostedCyclesCapacity {
    pub columns: usize,
    pub input_fields: usize,
    pub wire_fields: usize,
    pub resident_wire_fields: usize,
}

impl HostedCyclesCapacity {
    /// Declares a hosted cycle slot backed solely by a resident device producer
    /// (zero generic cycle-group tables) with `wire_fields` terminal outputs.
    pub fn resident(wire_fields: usize) -> Self {
        Self {
            columns: 0,
            input_fields: 0,
            wire_fields: 0,
            resident_wire_fields: wire_fields,
        }
    }

    /// Declares a joined slot whose host-backed portion requires `native` and
    /// whose resident device portion emits `resident_wire_fields` terminal outputs.
    pub fn joined(native: Self, resident_wire_fields: usize) -> Self {
        Self {
            columns: native.columns,
            input_fields: native.input_fields,
            wire_fields: native.wire_fields,
            resident_wire_fields,
        }
    }

    /// Total wire fields emitted by this slot (host-backed plus resident).
    pub fn total_wire_fields(self) -> usize {
        self.wire_fields.saturating_add(self.resident_wire_fields)
    }

    /// Whether this slot is backed solely by a resident producer and needs no
    /// generic cycle-group tables.
    pub fn is_resident_only(self) -> bool {
        self.columns == 0 && self.input_fields == 0 && self.wire_fields == 0
    }

    /// Packed bucket index fields needed for `count` sparse cycle entries over `cycles`.
    pub fn bucket_fields(cycles: usize, count: usize) -> usize {
        image::bucket_fields(cycles, count)
    }

    /// Measures the arena requirements of a registered cycle member.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn from_member(
        member: NativeCyclesSpec<'_>,
        terms: CycleTermsSpec<'_>,
        log_t: usize,
        bytecode: &[BytecodeRow],
    ) -> Result<Self, ScheduleError> {
        let program = HostedCyclesProgram::compile_with_projected(
            member, terms, log_t, bytecode, None, None,
        )?;
        Ok(Self {
            columns: program.geometry.columns,
            input_fields: program.image.len(),
            wire_fields: program.wire_fields(),
            resident_wire_fields: 0,
        })
    }
}

/// Arena reservation for all non-resident hosted cycle members sharing one bank pair.
#[derive(Debug)]
pub(crate) struct CycleGroupLayout {
    capacities: Vec<HostedCyclesCapacity>,
    u_cap: usize,
    log_t: usize,
    inputs: Vec<TableId<F128>>,
    fetched: TableId<F128>,
    banks: [TableId<F128>; 2],
    work: TableId<F128>,
    cache: TableId<F128>,
    meta: TableId<F128>,
}

/// A compiled member. Its image borrows the member's host data until
/// [`CycleGroupLayout::prepare`] uploads it.
#[derive(Debug)]
pub struct HostedCyclesProgram<'a> {
    image: Image<'a>,
    bytecode: &'a [BytecodeRow],
    geometry: Geometry,
    r_bit: Option<[F128; 6]>,
}

#[derive(Clone, Copy, Debug)]
struct Geometry {
    log_t: usize,
    columns: usize,
    before_last: usize,
    wire_fields: usize,
    coverage: usize,
    words: usize,
    sheets: usize,
    relation: Relation,
    wire_completion: bool,
    straddle_load: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Relation {
    Link = 0,
    Straddle = 1,
    PortLink = 2,
    #[cfg(test)]
    Carryless = 3,
    Projected = 4,
}

impl Relation {
    fn uses_factored_weights(self) -> bool {
        match self {
            Self::Straddle | Self::PortLink => true,
            #[cfg(test)]
            Self::Carryless => true,
            Self::Link | Self::Projected => false,
        }
    }
}

fn shape_error() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

fn unsupported(op: &'static str) -> ScheduleError {
    ScheduleError::Unsupported { op_index: 0, op }
}

fn packed(lo: u64, hi: u64) -> F128 {
    F128::from_raw(u128::from(lo) | (u128::from(hi) << 64))
}

fn weight_is_empty(weight: &SparseCycleColumn) -> bool {
    match weight.storage() {
        CycleColumnStorage::Sparse(support) => {
            support.segments().all(|(indices, _)| indices.is_empty())
        }
        CycleColumnStorage::Dense(values) => values.iter().all(F128::is_zero),
    }
}

pub(crate) type CycleProjections<'a> = (
    &'a [Option<CycleProjectionSpec<'a>>],
    &'a [(usize, &'a SparseCycleColumn)],
);

impl<'a> HostedCyclesProgram<'a> {
    pub(crate) fn compile_with_projected(
        member: NativeCyclesSpec<'a>,
        terms: CycleTermsSpec<'a>,
        log_t: usize,
        bytecode: &'a [BytecodeRow],
        projected: Option<&ProjectedCycleWeights>,
        projections: Option<CycleProjections<'a>>,
    ) -> Result<Self, ScheduleError> {
        let _span = tracing::info_span!("cuda.router.cycles.hosted.prepare").entered();
        if terms.group_key != member.group_key
            || terms.columns.len() != terms.weights.len()
            || !(1..=LOG_T_MAX as usize).contains(&log_t)
            || terms.r_bit.len() != 6
        {
            return Err(shape_error());
        }
        let compact = match projections {
            Some((regs, unprojected)) => {
                if regs.len() != 1 + member.joined.len() {
                    return Err(shape_error());
                }
                regs.iter()
                    .any(Option::is_some)
                    .then_some((regs, unprojected))
            }
            None => None,
        };
        let r_bit: [F128; 6] = terms.r_bit.try_into().map_err(|_| shape_error())?;
        let weights: [F128; 64] = equality(&r_bit).try_into().map_err(|_| shape_error())?;
        let lift = BitLinearMap::new(&weights).tables().as_flattened().to_vec();
        let mut image = Builder::new(1 << log_t, lift, bytecode.len());
        let mut read_projections = Vec::with_capacity(terms.read_columns.len());
        for column in terms.read_columns {
            let flags = if column.read == Read::Inc {
                LIFT
            } else {
                EMBED
            };
            read_projections.push(image.projection(column.values.device_view(), flags)?);
        }
        let reads = terms
            .read_order
            .iter()
            .map(|&i| read_projections.get(i).copied().ok_or_else(shape_error))
            .collect::<Result<Vec<_>, _>>()?;

        if let Some(compact) = compact {
            let sources: Vec<_> = terms
                .columns
                .iter()
                .map(|column| (column.source, column.values.device_view()))
                .collect();
            let program = Self::compile_compact(
                image,
                member,
                terms.r_bit,
                sources,
                &reads,
                compact,
                bytecode,
            )?;
            if read_projections.iter().any(Option::is_none) {
                return Err(unsupported("a dense hosted cycle projection"));
            }
            return Ok(program);
        }

        if let Some(projected) = projected {
            let has_combined = terms
                .columns
                .iter()
                .any(|source| projected.combined_addr(source.source).is_some());
            let has_unscaled =
                (0..member.first.pushed_reads.len()).any(|i| projected.unscaled_addr(i).is_some());
            if has_combined || has_unscaled {
                return Err(shape_error());
            }
        }
        let mut projections = Vec::with_capacity(terms.columns.len() * 2);
        for (source, weight) in terms.columns.iter().zip(terms.weights) {
            let flags = match source.source.shape() {
                SourceShape::Word => LIFT,
                SourceShape::Scalar if source.source == SourceId::GlobalTag => 0,
                SourceShape::Scalar => EMBED,
            };
            projections.push(image.projection(source.values.device_view(), flags)?);
            projections.push(Some(image.weights(weight)?));
        }
        let columns = terms.columns.len() + terms.extra_weights.len();
        for (slot, weight) in terms.extra_weights {
            if *slot >= terms.columns.len() {
                return Err(shape_error());
            }
            projections.push(projections[2 * slot]);
            projections.push(Some(image.weights(weight)?));
        }
        let mut endpoints = Vec::new();
        let mut cached = Vec::new();
        let mut start = 0;
        let mut before_last = 0;
        let groups = std::iter::once(&member.first).chain(member.joined.iter().map(|(_, g)| g));
        let ends = member
            .joined
            .iter()
            .map(|(end, _)| *end)
            .chain([reads.len()]);
        for (group, end) in groups.zip(ends) {
            let slice = reads.get(start..end).ok_or_else(shape_error)?;
            before_last = endpoints.len();
            cached.extend(image.endpoints(group, slice, &mut endpoints, columns)?);
            start = end;
        }
        Self::finish_program(
            image,
            bytecode,
            projections,
            endpoints,
            cached,
            &read_projections,
            (log_t, columns, before_last, Relation::Link),
            Some(r_bit),
        )
    }

    fn compile_compact(
        mut image: Builder<'a>,
        member: NativeCyclesSpec<'a>,
        r_bit: &[F128],
        sources: Vec<(SourceId, CycleColumnSpec<'a>)>,
        reads: &[Option<F128>],
        (regs, unprojected): CycleProjections<'a>,
        bytecode: &'a [BytecodeRow],
    ) -> Result<Self, ScheduleError> {
        let log_t = image.cycles.trailing_zeros() as usize;
        let columns = sources.len();
        let source_ids: Vec<SourceId> = sources.iter().map(|(id, _)| *id).collect();
        let empty_source: Vec<bool> = sources
            .iter()
            .map(|(_, view)| matches!(view, CycleColumnSpec::Sparse { entries: [], .. }))
            .collect();
        let mut col_has_projected = vec![false; columns];
        let groups = std::iter::once(&member.first).chain(member.joined.iter().map(|(_, g)| g));
        // Compile all gather tables before pushing sparse sources or cycle maps so
        // every 26-bit folded/split-eq offset stays below `OFFSET26_LIMIT`.
        let mut precompiled = Vec::with_capacity(regs.len());
        for (group, reg_proj) in groups.clone().zip(regs.iter()) {
            let Some(spec) = reg_proj else {
                precompiled.push(None);
                continue;
            };
            if spec.gathers.len() != spec.alphas.len()
                || spec.gathers.len() != group.pushed_reads.len()
            {
                return Err(shape_error());
            }
            let live = spec.record_cycles.len();
            let mut compiled_gathers = Vec::with_capacity(spec.gathers.len());
            for (gather, &alpha) in spec.gathers.iter().zip(spec.alphas) {
                let col_idx = source_ids
                    .iter()
                    .position(|&id| id == gather.source)
                    .ok_or_else(shape_error)?;
                let active_col = (!alpha.is_zero() && !empty_source[col_idx]).then_some(col_idx);
                let compiled =
                    image.compile_projected_gather(gather, alpha, r_bit, live, active_col)?;
                if let Some(col) = active_col.filter(|_| compiled.contributes()) {
                    col_has_projected[col] = true;
                }
                compiled_gathers.push(compiled);
            }
            precompiled.push(Some((spec.record_cycles, compiled_gathers)));
        }
        let mut source_descs = Vec::with_capacity(columns);
        for (source_id, view) in sources {
            let flags = match source_id.shape() {
                SourceShape::Word => LIFT,
                SourceShape::Scalar if source_id == SourceId::GlobalTag => 0,
                SourceShape::Scalar => EMBED,
            };
            source_descs.push(image.projection(view, flags)?);
        }
        let mut endpoints = Vec::new();
        let mut cached = Vec::new();
        let mut start = 0;
        let mut before_last = 0;
        let ends = member
            .joined
            .iter()
            .map(|(end, _)| *end)
            .chain([reads.len()]);
        for ((group, end), compiled_reg) in groups.zip(ends).zip(precompiled) {
            let slice = reads.get(start..end).ok_or_else(shape_error)?;
            before_last = endpoints.len();
            if let Some((record_cycles, compiled_gathers)) = compiled_reg {
                let cycles_off =
                    image.pushed_cycles(record_cycles, vec![(0, record_cycles.len())])?;
                for compiled in compiled_gathers {
                    endpoints.push(Some(image.finish_projected_gather(compiled, cycles_off)?));
                }
                endpoints.extend_from_slice(slice);
                for &slot in group.scalar_slots {
                    endpoints.push(Some(image::source_endpoint(slot, columns)?));
                }
                for coverage in group.coverage {
                    endpoints.push(Some(image.pushed(coverage)?));
                }
                if let Some(cycles) = group.cached_coverage_cycles {
                    cached.push(image.unit_weights(cycles)?);
                }
            } else {
                cached.extend(image.endpoints(group, slice, &mut endpoints, columns)?);
            }
            start = end;
        }
        let mut col_sparse: Vec<Vec<&SparseCycleColumn>> = vec![Vec::new(); columns];
        for &(slot, weight) in unprojected {
            if slot >= columns {
                return Err(shape_error());
            }
            if !weight_is_empty(weight) {
                col_sparse[slot].push(weight);
            }
        }
        let mut projections = Vec::with_capacity(columns * 2);
        let mut any_projected_weight = false;
        for ((src_desc, &has_proj), sparse_weights) in source_descs
            .into_iter()
            .zip(&col_has_projected)
            .zip(&col_sparse)
        {
            projections.push(src_desc);
            let weight_desc = if !has_proj && sparse_weights.is_empty() {
                image::zero_descriptor()
            } else if !has_proj && sparse_weights.len() == 1 {
                image.weights(sparse_weights[0])?
            } else {
                let mut sparse_descs = Vec::with_capacity(sparse_weights.len());
                for &weight in sparse_weights {
                    sparse_descs.push(image.weights(weight)?);
                }
                any_projected_weight = true;
                image.projected_weight(sparse_descs)?
            };
            projections.push(Some(weight_desc));
        }
        let relation = if any_projected_weight {
            Relation::Projected
        } else {
            Relation::Link
        };
        let r_bit: Option<[F128; 6]> = r_bit.try_into().ok();
        Self::finish_program(
            image,
            bytecode,
            projections,
            endpoints,
            cached,
            &[],
            (log_t, columns, before_last, relation),
            r_bit,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "finalizes compiled program fields into Geometry and Image"
    )]
    fn finish_program(
        image: Builder<'a>,
        bytecode: &'a [BytecodeRow],
        projections: Vec<Option<F128>>,
        mut endpoints: Vec<Option<F128>>,
        cached: Vec<F128>,
        read_projections: &[Option<F128>],
        (log_t, columns, before_last, relation): (usize, usize, usize, Relation),
        r_bit: Option<[F128; 6]>,
    ) -> Result<Self, ScheduleError> {
        let wire_fields = endpoints.len();
        let coverage = cached.len();
        if coverage > MAX_COVERAGE {
            return Err(shape_error());
        }
        endpoints.extend(cached.into_iter().map(Some));
        if wire_fields == 0 || endpoints.len() > usize::from(u16::MAX) {
            return Err(shape_error());
        }
        if projections
            .iter()
            .chain(read_projections)
            .any(Option::is_none)
        {
            return Err(unsupported("a dense hosted cycle projection"));
        }
        let geometry = Geometry {
            log_t,
            columns,
            before_last,
            wire_fields,
            coverage,
            words: image.words,
            sheets: image.sheets,
            relation,
            wire_completion: false,
            straddle_load: false,
        };
        let image = image.finish(
            projections.into_iter().flatten().collect(),
            endpoints.into_iter().flatten().collect(),
            wire_fields,
        );
        Ok(Self {
            image,
            bytecode,
            geometry,
            r_bit,
        })
    }

    pub fn wire_fields(&self) -> usize {
        self.geometry.wire_fields
    }

    pub fn before_last(&self) -> usize {
        self.geometry.before_last
    }
}

#[derive(Clone, PartialEq, Eq)]
enum CanonicalKey {
    Word {
        flags: u32,
        word: u32,
        owner: Option<usize>,
    },
    Bit {
        flags: u32,
        col: u32,
        owner: Option<usize>,
    },
    Fetched {
        flags: u32,
        field: u32,
        owner: Option<usize>,
    },
    StraddleCode {
        flags: u32,
        owner: Option<usize>,
    },
    StraddleAddress {
        flags: u32,
        spec: Vec<u32>,
        owner: Option<usize>,
    },
    ConstOne {
        flags: u32,
        owner: Option<usize>,
    },
    Affine {
        flags: u32,
        word: u32,
        hi: u64,
        owner: Option<usize>,
    },
    Position {
        kind_flags: u32,
        col: u32,
        hi: u64,
        owner: Option<usize>,
    },
    Local {
        owner: usize,
        lo: u64,
        hi: u64,
    },
}

struct SourceEntry {
    key: CanonicalKey,
    desc: F128,
    owner: u8,
    group_kind: u8,
    src_flags: u8,
    aux: u32,
}

fn desc_lo_hi(desc: F128) -> (u64, u64) {
    let raw = desc.to_raw();
    (raw as u64, (raw >> 64) as u64)
}

fn is_native_trace_kind(kind: u32) -> bool {
    matches!(
        kind,
        WORD | BIT | AFFINE | FETCHED | POSITION | ONE_HOT | STRADDLE_CODE | STRADDLE_ADDRESS
    )
}

fn read_straddle_address_spec(
    image: &Image<'_>,
    offset: u64,
) -> Result<(Vec<u32>, bool), ScheduleError> {
    let at = usize::try_from(offset).map_err(|_| shape_error())?;
    let mut head = [F128::zero(); 1];
    image.read_fields(at, &mut head)?;
    let (h_lo, _) = desc_lo_hi(head[0]);
    let ram_count = (h_lo >> 32) as u32;
    if ram_count > 32 {
        return Err(shape_error());
    }
    let words_len = 2 + ram_count as usize;
    let fields_len = words_len.div_ceil(4);
    let mut fields = vec![F128::zero(); fields_len];
    image.read_fields(at, &mut fields)?;
    let mut spec = Vec::with_capacity(words_len);
    for field in fields {
        let raw = field.to_raw();
        for lane in 0..4 {
            if spec.len() < words_len {
                spec.push((raw >> (32 * lane)) as u32);
            }
        }
    }
    let chunk_sheet0 = |chunk: u32| -> bool {
        let col = chunk & 0xffff;
        let bits = chunk >> 16;
        bits > 0 && bits <= 6 && col + ((1u32 << bits) - 1) <= SHEET_COLUMNS as u32
    };
    let all_sheet0 = chunk_sheet0(spec[0]) && spec[2..].iter().copied().all(chunk_sheet0);
    Ok((spec, all_sheet0))
}

fn classify_source(
    member_idx: usize,
    program: &HostedCyclesProgram<'_>,
    desc: F128,
    canonical_r_bit: Option<[F128; 6]>,
    shared_bytecode: bool,
) -> Result<(CanonicalKey, u8, u8, u32), ScheduleError> {
    let (lo, hi) = desc_lo_hi(desc);
    let kind = (lo & 255) as u32;
    let flags = (lo & (LIFT as u64 | EMBED as u64)) as u32;
    let param = (lo >> 32) as u32;
    let needs_lift = (flags & LIFT) != 0;
    let shares_nibble =
        !needs_lift || (program.image.has_nibble() && program.r_bit == canonical_r_bit);
    let owner_key = (!shares_nibble).then_some(member_idx);
    let mut src_flags = if needs_lift && !shares_nibble {
        SRC_FLAG_OWNER_NIBBLE
    } else {
        0
    };
    if is_native_trace_kind(kind) {
        src_flags |= SRC_FLAG_HAS_SUFFIX;
    }
    match kind {
        WORD => Ok((
            CanonicalKey::Word {
                flags,
                word: param,
                owner: owner_key,
            },
            SRC_GROUP_WORD,
            src_flags,
            param,
        )),
        BIT => {
            let group_kind = if param < SHEET_COLUMNS as u32 {
                SRC_GROUP_SHEET0
            } else {
                SRC_GROUP_GENERIC
            };
            Ok((
                CanonicalKey::Bit {
                    flags,
                    col: param,
                    owner: owner_key,
                },
                group_kind,
                src_flags,
                param,
            ))
        }
        FETCHED => {
            let owner = (owner_key.is_some() || !shared_bytecode).then_some(member_idx);
            Ok((
                CanonicalKey::Fetched {
                    flags,
                    field: param,
                    owner,
                },
                SRC_GROUP_INDEX,
                src_flags,
                param,
            ))
        }
        STRADDLE_CODE => {
            let owner = (owner_key.is_some() || !shared_bytecode).then_some(member_idx);
            Ok((
                CanonicalKey::StraddleCode { flags, owner },
                SRC_GROUP_INDEX,
                src_flags,
                u32::MAX,
            ))
        }
        STRADDLE_ADDRESS => {
            let (spec, all_sheet0) = read_straddle_address_spec(&program.image, hi)?;
            let group_kind = if all_sheet0 {
                SRC_GROUP_SHEET0
            } else {
                SRC_GROUP_GENERIC
            };
            Ok((
                CanonicalKey::StraddleAddress {
                    flags,
                    spec,
                    owner: owner_key,
                },
                group_kind,
                src_flags,
                u32::MAX,
            ))
        }
        CONST_ONE => {
            let (key_flags, key_owner, group_kind) = if !needs_lift {
                (0, None, SRC_GROUP_CONST_ONE)
            } else {
                (flags, owner_key, SRC_GROUP_GENERIC)
            };
            Ok((
                CanonicalKey::ConstOne {
                    flags: key_flags,
                    owner: key_owner,
                },
                group_kind,
                src_flags,
                0,
            ))
        }
        AFFINE => Ok((
            CanonicalKey::Affine {
                flags,
                word: param,
                hi,
                owner: owner_key,
            },
            SRC_GROUP_GENERIC,
            src_flags,
            0,
        )),
        POSITION | ONE_HOT => Ok((
            CanonicalKey::Position {
                kind_flags: (lo & 0xffff_ffff) as u32,
                col: param,
                hi,
                owner: owner_key,
            },
            SRC_GROUP_GENERIC,
            src_flags,
            0,
        )),
        _ => Ok((
            CanonicalKey::Local {
                owner: member_idx,
                lo,
                hi,
            },
            SRC_GROUP_GENERIC,
            src_flags,
            0,
        )),
    }
}

fn weight_descriptor_is_zero(wt_desc: F128) -> bool {
    let (lo, _) = desc_lo_hi(wt_desc);
    let kind = (lo & 255) as u32;
    kind == ZERO || (kind == WEIGHTED && (lo >> 32) == 0)
}

impl CycleGroupLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_t: usize,
        live: RangeInclusive<u32>,
        capacities: &[HostedCyclesCapacity],
        bytecode_rows: usize,
    ) -> Result<Self, ScheduleError> {
        if !(1..=LOG_T_MAX as usize).contains(&log_t)
            || capacities.is_empty()
            || capacities.len() > MAX_GROUP_MEMBERS
        {
            return Err(shape_error());
        }
        let u_cap = capacities
            .iter()
            .try_fold(0_usize, |acc, cap| acc.checked_add(cap.columns))
            .ok_or_else(shape_error)?;
        if u_cap == 0 || u_cap > MAX_GROUP_SOURCES {
            return Err(shape_error());
        }
        let wire_cap = capacities
            .iter()
            .try_fold(0_usize, |acc, cap| acc.checked_add(cap.wire_fields))
            .ok_or_else(shape_error)?;
        let cov_cap = capacities
            .len()
            .checked_mul(MAX_COVERAGE)
            .ok_or_else(shape_error)?;
        let total_jobs_cap = wire_cap
            .checked_add(cov_cap)
            .and_then(|n| n.checked_add(u_cap))
            .ok_or_else(shape_error)?;
        let meta_cap = u_cap
            .checked_mul(4)
            .and_then(|n| n.checked_add(total_jobs_cap.checked_mul(2)?))
            .and_then(|n| n.checked_add(capacities.len()))
            .ok_or_else(shape_error)?;
        let work_cap = group_work_fields(total_jobs_cap, u_cap)?;
        let cache_cap = capacities
            .len()
            .checked_mul(1 + MAX_COVERAGE)
            .ok_or_else(shape_error)?;
        let [a, b] = bank_fields(log_t);
        let bank_len = |stride: usize| {
            stride
                .checked_mul(u_cap)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(shape_error)
        };
        let bank_a = bank_len(a)?.max(1);
        let bank_b = bank_len(b)?.max(1);

        shape.declaring(|shape| {
            let fetched =
                shape.static_input(StaticInput::Fetched, bytecode_rows.max(1), live.clone())?;
            let mut table = |len| shape.table::<F128>(len, live.clone());
            let mut inputs = Vec::with_capacity(capacities.len());
            for cap in capacities {
                inputs.push(table(cap.input_fields.max(1))?);
            }
            let banks = [table(bank_a)?, table(bank_b)?];
            let work = table(work_cap)?;
            let cache = table(cache_cap)?;
            let meta = table(meta_cap.max(1))?;
            Ok(Self {
                capacities: capacities.to_vec(),
                u_cap,
                log_t,
                inputs,
                fetched,
                banks,
                work,
                cache,
                meta,
            })
        })
    }

    pub(crate) fn accepts_member(&self, index: usize, program: &HostedCyclesProgram<'_>) -> bool {
        let Some(&cap) = self.capacities.get(index) else {
            return false;
        };
        let geometry = &program.geometry;
        self.log_t == geometry.log_t
            && cap.columns >= geometry.columns
            && cap.input_fields >= program.image.len()
            && cap.wire_fields >= geometry.wire_fields
    }

    /// Uploads every group member's image and builds the canonical source map
    /// and metadata table, after which nothing borrows host member data.
    pub(crate) fn prepare(
        &self,
        ctx: &ProofContext,
        programs: &[&HostedCyclesProgram<'_>],
        stream: Option<&StreamInputs>,
    ) -> Result<CycleGroup, ScheduleError> {
        let _span = tracing::info_span!("cuda.router_cycles.hosted_upload").entered();
        if programs.len() != self.capacities.len() {
            return Err(shape_error());
        }
        for (i, &program) in programs.iter().enumerate() {
            if !self.accepts_member(i, program) {
                return Err(shape_error());
            }
        }
        let first_bytecode = programs[0].bytecode;
        let bytecode_rows = first_bytecode.len();
        let fetched = if let Some(cache) = stream {
            cache.fetched(ctx, self.fetched, first_bytecode, image::fetched)?
        } else {
            let table = ctx.reserve(self.fetched, bytecode_rows)?;
            ctx.stage_with(&table, bytecode_rows, |first, fields| {
                for (field, row) in fields.iter_mut().zip(&first_bytecode[first..]) {
                    *field = image::fetched(row);
                }
                Ok::<_, ScheduleError>(())
            })?;
            table
        };

        let mut inputs = Vec::with_capacity(programs.len());
        let mut max_words = 0_usize;
        let mut max_sheets = 0_usize;
        let mut nibble_owner: Option<usize> = None;
        let mut canonical_r_bit: Option<[F128; 6]> = None;
        for (m, &program) in programs.iter().enumerate() {
            let table = ctx.reserve(self.inputs[m], program.image.len())?;
            ctx.stage_with(&table, program.image.len(), |first, fields: &mut [F128]| {
                program.image.fill(first, fields)
            })?;
            inputs.push(table);
            max_words = max_words.max(program.geometry.words);
            max_sheets = max_sheets.max(program.geometry.sheets);
            if nibble_owner.is_none() && program.image.has_nibble() && program.r_bit.is_some() {
                nibble_owner = Some(m);
                canonical_r_bit = program.r_bit;
            }
        }

        // Two-pass canonical source assignment:
        // Pass 1 registers all non-split sources so Pass 2 can split
        // `Affine(w1, w2, is_bit=false, LIFT)` into `(Word(w1), Word(w2))`
        // whenever both words fit inside `self.u_cap`.
        let mut sources: Vec<SourceEntry> = Vec::with_capacity(self.u_cap);
        let intern_source =
            |sources: &mut Vec<SourceEntry>, entry: SourceEntry| -> Result<u8, ScheduleError> {
                if let Some(pos) = sources.iter().position(|s| s.key == entry.key) {
                    return u8::try_from(pos).map_err(|_| shape_error());
                }
                if sources.len() >= self.u_cap || sources.len() >= MAX_GROUP_SOURCES {
                    return Err(shape_error());
                }
                let idx = u8::try_from(sources.len()).map_err(|_| shape_error())?;
                sources.push(entry);
                Ok(idx)
            };

        struct PendingCol {
            member: u8,
            local_col: u32,
            src_desc: F128,
            wt_desc: F128,
            src0: u8,
            src1: u8,
            col_flags: u8,
            split_words: Option<(u32, u32)>,
            col_wt_job: u32,
        }

        let mut cols: Vec<PendingCol> = Vec::new();
        let mut member_col_ranges: Vec<(usize, usize)> = Vec::with_capacity(programs.len());
        let mut splittable_count = 0_usize;
        for (m, &program) in programs.iter().enumerate() {
            let shared_bc = std::ptr::eq(program.bytecode.as_ptr(), first_bytecode.as_ptr())
                && program.bytecode.len() == first_bytecode.len();
            let shares_nibble = program.image.has_nibble() && program.r_bit == canonical_r_bit;
            let proj = program.image.projections();
            if proj.len() != program.geometry.columns * 2 {
                return Err(shape_error());
            }
            let col_start = cols.len();
            let carryless_flag = if program.geometry.relation.uses_factored_weights() {
                COL_FLAG_CARRYLESS
            } else {
                0
            };
            for lc in 0..program.geometry.columns {
                let src_desc = proj[2 * lc];
                let wt_desc = proj[2 * lc + 1];
                let (slo, shi) = desc_lo_hi(src_desc);
                let skind = (slo & 255) as u32;
                let sflags = (slo & (LIFT as u64 | EMBED as u64)) as u32;
                let (wlo, _) = desc_lo_hi(wt_desc);
                let wkind = (wlo & 255) as u32;
                let mut col_flags = carryless_flag;
                if wkind == PROJECTED {
                    col_flags |= COL_FLAG_PROJECTED;
                } else if weight_descriptor_is_zero(wt_desc) {
                    col_flags |= COL_FLAG_ZERO_WT;
                }
                let is_splittable_affine =
                    skind == AFFINE && sflags == LIFT && (shi & 1) == 0 && shares_nibble;
                if skind == ZERO {
                    cols.push(PendingCol {
                        member: m as u8,
                        local_col: lc as u32,
                        src_desc,
                        wt_desc,
                        src0: NO_SRC,
                        src1: NO_SRC,
                        col_flags,
                        split_words: None,
                        col_wt_job: NO_JOB,
                    });
                } else if is_splittable_affine {
                    let w1 = (slo >> 32) as u32;
                    let w2 = (shi >> 1) as u32;
                    splittable_count += 1;
                    cols.push(PendingCol {
                        member: m as u8,
                        local_col: lc as u32,
                        src_desc,
                        wt_desc,
                        src0: NO_SRC,
                        src1: NO_SRC,
                        col_flags,
                        split_words: Some((w1, w2)),
                        col_wt_job: NO_JOB,
                    });
                } else {
                    let (key, group_kind, src_flags, aux) =
                        classify_source(m, program, src_desc, canonical_r_bit, shared_bc)?;
                    let src0 = intern_source(
                        &mut sources,
                        SourceEntry {
                            key,
                            desc: src_desc,
                            owner: m as u8,
                            group_kind,
                            src_flags,
                            aux,
                        },
                    )?;
                    cols.push(PendingCol {
                        member: m as u8,
                        local_col: lc as u32,
                        src_desc,
                        wt_desc,
                        src0,
                        src1: NO_SRC,
                        col_flags,
                        split_words: None,
                        col_wt_job: NO_JOB,
                    });
                }
            }
            member_col_ranges.push((col_start, program.geometry.columns));
        }

        let mut remaining_splittable = splittable_count;
        for col in &mut cols {
            let Some((w1, w2)) = col.split_words else {
                continue;
            };
            remaining_splittable -= 1;
            if w1 == w2 {
                // `word ^ word == 0` identically, so the lifted source is zero.
                col.src0 = NO_SRC;
                col.src1 = NO_SRC;
                continue;
            }
            let k1 = CanonicalKey::Word {
                flags: LIFT,
                word: w1,
                owner: None,
            };
            let k2 = CanonicalKey::Word {
                flags: LIFT,
                word: w2,
                owner: None,
            };
            let has1 = sources.iter().any(|s| s.key == k1);
            let has2 = sources.iter().any(|s| s.key == k2);
            let need = usize::from(!has1) + usize::from(!has2);
            let can_split = sources.len() + need + remaining_splittable <= self.u_cap
                && sources.len() + need <= MAX_GROUP_SOURCES;
            if can_split {
                let owner = nibble_owner.unwrap_or(usize::from(col.member)) as u8;
                let word_entry = |w: u32, key: CanonicalKey| SourceEntry {
                    key,
                    desc: packed(u64::from(WORD | LIFT) | (u64::from(w) << 32), 0),
                    owner,
                    group_kind: SRC_GROUP_WORD,
                    src_flags: SRC_FLAG_HAS_SUFFIX,
                    aux: w,
                };
                col.src0 = intern_source(&mut sources, word_entry(w1, k1))?;
                col.src1 = intern_source(&mut sources, word_entry(w2, k2))?;
            } else {
                let m = usize::from(col.member);
                let shared_bc =
                    std::ptr::eq(programs[m].bytecode.as_ptr(), first_bytecode.as_ptr())
                        && programs[m].bytecode.len() == first_bytecode.len();
                let (key, group_kind, src_flags, aux) =
                    classify_source(m, programs[m], col.src_desc, canonical_r_bit, shared_bc)?;
                col.src0 = intern_source(
                    &mut sources,
                    SourceEntry {
                        key,
                        desc: col.src_desc,
                        owner: col.member,
                        group_kind,
                        src_flags,
                        aux,
                    },
                )?;
            }
        }

        // Sort canonical sources by `group_kind` so each trace-table group is contiguous.
        let num_sources = sources.len();
        let mut order: Vec<usize> = (0..num_sources).collect();
        order.sort_by_key(|&i| sources[i].group_kind);
        let mut remap = vec![0_u8; num_sources];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            remap[old_idx] = new_idx as u8;
        }
        let mut sorted_sources: Vec<Option<SourceEntry>> = sources.into_iter().map(Some).collect();
        let sources: Vec<SourceEntry> = order
            .into_iter()
            .filter_map(|old_idx| sorted_sources[old_idx].take())
            .collect();
        for col in &mut cols {
            if col.src0 != NO_SRC {
                col.src0 = remap[usize::from(col.src0)];
            }
            if col.src1 != NO_SRC {
                col.src1 = remap[usize::from(col.src1)];
            }
        }

        let mut group_counts = [0_u32; 5];
        let mut word_slots = [u32::MAX; MAX_WORDS];
        for (u, src) in sources.iter().enumerate() {
            group_counts[usize::from(src.group_kind)] += 1;
            if let CanonicalKey::Word {
                flags,
                word,
                owner: None,
            } = src.key
            {
                if flags == LIFT && (word as usize) < MAX_WORDS {
                    word_slots[word as usize] = u as u32;
                }
            }
        }
        let n_word = group_counts[0];
        let n_index_end = n_word + group_counts[1];
        let n_sheet0_end = n_index_end + group_counts[2];
        let n_const1_end = n_sheet0_end + group_counts[3];
        let const_one_slot = if n_const1_end > n_sheet0_end {
            n_sheet0_end
        } else {
            u32::MAX
        };

        // Build endpoint jobs: wire + cached for every member, then non-zero column weight jobs.
        struct JobEntry {
            desc: F128,
            member: u8,
            job_kind: u8,
            src0: u8,
            src1: u8,
            aux: u32,
        }

        let mut ep_jobs: Vec<JobEntry> = Vec::new();
        let mut member_info: Vec<MemberInfo> = Vec::with_capacity(programs.len());
        let mut cache_out_off = 0_usize;
        for (m, &program) in programs.iter().enumerate() {
            let shared_bc = std::ptr::eq(program.bytecode.as_ptr(), first_bytecode.as_ptr())
                && program.bytecode.len() == first_bytecode.len();
            let (col_start, col_count) = member_col_ranges[m];
            let wire_fields = program.geometry.wire_fields;
            let cached_count = program.geometry.coverage;
            let all_eps = program.image.endpoints();
            if all_eps.len() != wire_fields + cached_count {
                return Err(shape_error());
            }
            let carryless_bit = u32::from(program.geometry.relation.uses_factored_weights());
            let wire_job_base = ep_jobs.len();
            let shares_nibble = program.image.has_nibble() && program.r_bit == canonical_r_bit;
            for &ep_desc in &all_eps[..wire_fields] {
                let (elo, ehi) = desc_lo_hi(ep_desc);
                let ekind = (elo & 255) as u32;
                let eparam = (elo >> 32) as u32;
                let job = match ekind {
                    SOURCE_ENDPOINT => {
                        if !eparam.is_multiple_of(2) || (eparam / 2) as usize >= col_count {
                            return Err(shape_error());
                        }
                        let col = &cols[col_start + (eparam / 2) as usize];
                        JobEntry {
                            desc: ep_desc,
                            member: m as u8,
                            job_kind: JOB_CANONICAL_SRC,
                            src0: col.src0,
                            src1: col.src1,
                            aux: 0,
                        }
                    }
                    WEIGHT_ENDPOINT => {
                        if eparam.is_multiple_of(2) || (eparam / 2) as usize >= col_count {
                            return Err(shape_error());
                        }
                        let gcol = col_start + (eparam / 2) as usize;
                        JobEntry {
                            desc: ep_desc,
                            member: m as u8,
                            job_kind: JOB_WEIGHT_EP,
                            src0: NO_SRC,
                            src1: NO_SRC,
                            aux: gcol as u32,
                        }
                    }
                    ZERO | CONST_ONE => JobEntry {
                        desc: ep_desc,
                        member: m as u8,
                        job_kind: JOB_CONST,
                        src0: NO_SRC,
                        src1: NO_SRC,
                        aux: 0,
                    },
                    k if is_native_trace_kind(k) => {
                        let split_pair = if k == AFFINE
                            && (elo & (LIFT as u64 | EMBED as u64)) == u64::from(LIFT)
                            && (ehi & 1) == 0
                            && shares_nibble
                        {
                            let w1 = eparam;
                            let w2 = (ehi >> 1) as u32;
                            if w1 == w2 {
                                Some((NO_SRC, NO_SRC))
                            } else {
                                let k1 = CanonicalKey::Word {
                                    flags: LIFT,
                                    word: w1,
                                    owner: None,
                                };
                                let k2 = CanonicalKey::Word {
                                    flags: LIFT,
                                    word: w2,
                                    owner: None,
                                };
                                match (
                                    sources.iter().position(|s| s.key == k1),
                                    sources.iter().position(|s| s.key == k2),
                                ) {
                                    (Some(u1), Some(u2)) => Some((u1 as u8, u2 as u8)),
                                    _ => None,
                                }
                            }
                        } else {
                            None
                        };
                        if let Some((s0, s1)) = split_pair {
                            JobEntry {
                                desc: ep_desc,
                                member: m as u8,
                                job_kind: JOB_CANONICAL_SRC,
                                src0: s0,
                                src1: s1,
                                aux: 0,
                            }
                        } else {
                            let (key, _, _, _) =
                                classify_source(m, program, ep_desc, canonical_r_bit, shared_bc)?;
                            if let Some(u) = sources.iter().position(|s| s.key == key) {
                                JobEntry {
                                    desc: ep_desc,
                                    member: m as u8,
                                    job_kind: JOB_CANONICAL_SRC,
                                    src0: u as u8,
                                    src1: NO_SRC,
                                    aux: 0,
                                }
                            } else {
                                JobEntry {
                                    desc: ep_desc,
                                    member: m as u8,
                                    job_kind: JOB_DESC,
                                    src0: NO_SRC,
                                    src1: NO_SRC,
                                    aux: carryless_bit,
                                }
                            }
                        }
                    }
                    _ => JobEntry {
                        desc: ep_desc,
                        member: m as u8,
                        job_kind: JOB_DESC,
                        src0: NO_SRC,
                        src1: NO_SRC,
                        aux: carryless_bit,
                    },
                };
                ep_jobs.push(job);
            }
            let cache_job_base = ep_jobs.len();
            for &cov_desc in &all_eps[wire_fields..] {
                ep_jobs.push(JobEntry {
                    desc: cov_desc,
                    member: m as u8,
                    job_kind: JOB_DESC,
                    src0: NO_SRC,
                    src1: NO_SRC,
                    aux: carryless_bit,
                });
            }
            member_info.push(MemberInfo {
                geometry: program.geometry,
                col_start,
                col_count,
                wire_job_base,
                cache_job_base,
                cache_out_off,
            });
            cache_out_off += cached_count;
        }

        for col in &mut cols {
            if (col.col_flags & COL_FLAG_ZERO_WT) != 0 {
                continue;
            }
            let (wlo, _) = desc_lo_hi(col.wt_desc);
            let wkind = (wlo & 255) as u32;
            if wkind == PROJECTED {
                let sparse_count = (wlo >> 32) as u32;
                if sparse_count > 0 {
                    col.col_wt_job = ep_jobs.len() as u32;
                    ep_jobs.push(JobEntry {
                        desc: col.wt_desc,
                        member: col.member,
                        job_kind: JOB_PROJ_SPARSE,
                        src0: NO_SRC,
                        src1: NO_SRC,
                        aux: 0,
                    });
                }
            } else if wkind == WEIGHTED || wkind == DENSE_WEIGHT {
                col.col_wt_job = ep_jobs.len() as u32;
                ep_jobs.push(JobEntry {
                    desc: col.wt_desc,
                    member: col.member,
                    job_kind: JOB_DESC,
                    src0: NO_SRC,
                    src1: NO_SRC,
                    aux: u32::from((col.col_flags & COL_FLAG_CARRYLESS) != 0),
                });
            } else {
                return Err(shape_error());
            }
        }

        let has_early_sparse = cols
            .iter()
            .any(|c| (c.col_flags & (COL_FLAG_PROJECTED | COL_FLAG_ZERO_WT)) == 0);
        let has_projected = programs
            .iter()
            .any(|p| p.geometry.relation == Relation::Projected);

        // Pack metadata table: sources, cols, ep_jobs, members.
        let cols_off = 2 * sources.len();
        let ep_jobs_off = cols_off + 2 * cols.len();
        let members_off = ep_jobs_off + 2 * ep_jobs.len();
        let meta_len = members_off + member_info.len();
        let mut meta_fields = Vec::with_capacity(meta_len);
        for src in &sources {
            meta_fields.push(src.desc);
            let lo = u64::from(src.owner)
                | (u64::from(src.group_kind) << 8)
                | (u64::from(src.src_flags) << 16)
                | (u64::from(src.aux) << 32);
            meta_fields.push(packed(lo, 0));
        }
        for col in &cols {
            meta_fields.push(col.wt_desc);
            let lo = u64::from(col.member)
                | (u64::from(col.src0) << 8)
                | (u64::from(col.src1) << 16)
                | (u64::from(col.col_flags) << 24)
                | (u64::from(col.local_col) << 32);
            meta_fields.push(packed(lo, u64::from(col.col_wt_job)));
        }
        for job in &ep_jobs {
            meta_fields.push(job.desc);
            let lo = u64::from(job.member)
                | (u64::from(job.job_kind) << 8)
                | (u64::from(job.src0) << 16)
                | (u64::from(job.src1) << 24)
                | (u64::from(job.aux) << 32);
            meta_fields.push(packed(lo, 0));
        }
        for info in &member_info {
            let mflags = u16::from(info.geometry.relation.uses_factored_weights())
                | (u16::from(info.geometry.relation == Relation::Projected) << 1);
            let lo = u64::from(info.col_start as u16)
                | (u64::from(info.col_count as u16) << 16)
                | (u64::from(info.wire_job_base as u16) << 32)
                | (u64::from(info.geometry.wire_fields as u16) << 48);
            let hi = u64::from(info.cache_job_base as u16)
                | (u64::from(info.geometry.coverage as u16) << 16)
                | (u64::from(info.cache_out_off as u16) << 32)
                | (u64::from(mflags) << 48);
            meta_fields.push(packed(lo, hi));
        }

        let meta = ctx.reserve(self.meta, meta_fields.len().max(1))?;
        ctx.stage_table(&meta, &meta_fields)?;

        let [a, b] = bank_fields(self.log_t);
        let bank_u = sources.len().max(1);
        let banks = [
            ctx.reserve(self.banks[0], (2 * bank_u * a).max(1))?,
            ctx.reserve(self.banks[1], (2 * bank_u * b).max(1))?,
        ];
        let total_jobs = ep_jobs.len();
        let work = ctx.reserve(self.work, group_work_fields(total_jobs, sources.len())?)?;
        let cache = ctx.reserve(self.cache, programs.len() + cache_out_off)?;

        Ok(CycleGroup {
            log_t: self.log_t,
            bytecode_rows,
            max_words,
            max_sheets,
            members: member_info,
            sources_len: sources.len(),
            cols_len: cols.len(),
            total_jobs,
            cols_off: cols_off as u32,
            ep_jobs_off: ep_jobs_off as u32,
            members_off: members_off as u32,
            n_word,
            n_index_end,
            n_sheet0_end,
            n_const1_end,
            const_one_slot,
            nibble_owner,
            canonical_r_bit,
            word_slots,
            has_early_sparse,
            has_projected,
            inputs,
            fetched,
            banks,
            work,
            cache,
            meta,
        })
    }
}

fn group_work_fields(total_jobs: usize, sources: usize) -> Result<usize, ScheduleError> {
    total_jobs
        .checked_mul(END_BLOCKS + 1)
        .and_then(|fields| fields.checked_add(sources))
        .map(|fields| fields.max(ROUND_BLOCKS * 3))
        .ok_or_else(shape_error)
}

fn equality_fields(log_t: usize) -> usize {
    (1 << (log_t / 2)) + (1 << log_t.div_ceil(2))
}

fn bank_fields(log_t: usize) -> [usize; 2] {
    let first = DECODED_ROUNDS.min(log_t - 1);
    let pairs = 1 << (log_t - first);
    [pairs, (pairs / 2).max(2)]
}

#[derive(Clone, Copy, Debug)]
struct MemberInfo {
    geometry: Geometry,
    col_start: usize,
    col_count: usize,
    wire_job_base: usize,
    cache_job_base: usize,
    cache_out_off: usize,
}

pub(crate) struct CycleGroup {
    log_t: usize,
    bytecode_rows: usize,
    max_words: usize,
    max_sheets: usize,
    members: Vec<MemberInfo>,
    sources_len: usize,
    cols_len: usize,
    total_jobs: usize,
    cols_off: u32,
    ep_jobs_off: u32,
    members_off: u32,
    n_word: u32,
    n_index_end: u32,
    n_sheet0_end: u32,
    n_const1_end: u32,
    const_one_slot: u32,
    nibble_owner: Option<usize>,
    canonical_r_bit: Option<[F128; 6]>,
    word_slots: [u32; MAX_WORDS],
    has_early_sparse: bool,
    has_projected: bool,
    inputs: Vec<DeviceTable<F128>>,
    fetched: DeviceTable<F128>,
    banks: [DeviceTable<F128>; 2],
    work: DeviceTable<F128>,
    cache: DeviceTable<F128>,
    meta: DeviceTable<F128>,
}

#[repr(C)]
struct TraceArgs {
    words: [u64; MAX_WORDS],
    index: u64,
    rows: u64,
    cycles: u64,
    prefix: u64,
    fetched: u64,
    bytecode_rows: u64,
}

#[repr(C)]
struct RoundArgs {
    trace: TraceArgs,
    inputs: [u64; MAX_GROUP_MEMBERS],
    coefficients: [u64; MAX_GROUP_MEMBERS],
    meta: u64,
    work: u64,
    read: u64,
    read_w: u64,
    write: u64,
    read_stride: u64,
    write_stride: u64,
    out: u64,
    nibble_input: u64,
    draws: [u64; DECODED_ROUNDS],
    pairs: u64,
    cols_off: u32,
    members_off: u32,
    members: u32,
    sources: u32,
    cols: u32,
    n_word: u32,
    n_index_end: u32,
    n_sheet0_end: u32,
    n_const1_end: u32,
    const_one_slot: u32,
    bound: u32,
    blocks: u32,
    degree: u32,
    mode: u32,
    flags: u32,
    single_member: u32,
}

#[repr(C)]
struct EndpointArgs {
    trace: TraceArgs,
    inputs: [u64; MAX_GROUP_MEMBERS],
    meta: u64,
    work: u64,
    cache: u64,
    resident_endpoint: u64,
    bank: u64,
    bank_stride: u64,
    nibble_input: u64,
    draws: [u64; LOG_T_MAX as usize],
    sources_off: u64,
    cols_off: u32,
    ep_jobs_off: u32,
    members_off: u32,
    members: u32,
    sources: u32,
    cols: u32,
    total_jobs: u32,
    const_one_slot: u32,
    bank_slot_step: u32,
    log_t: u32,
    phase: u32,
    skip_word_mask: u32,
    has_nibble: u32,
    pad: u32,
    word_slots: [u32; MAX_WORDS],
}

#[repr(C)]
struct CopyArgs {
    work: u64,
    out: u64,
    count: u32,
    first: u32,
    offset: u32,
    total_jobs: u32,
    job_base: u32,
    pad: u32,
}

const _: () = {
    assert!(ROW_WORDS == 4 && SHEET_COLUMNS == 256);
    assert!(size_of::<TraceArgs>() == (MAX_WORDS + 6) * 8);
    assert!(
        size_of::<RoundArgs>()
            == size_of::<TraceArgs>() + (2 * MAX_GROUP_MEMBERS + 10 + DECODED_ROUNDS) * 8 + 16 * 4
    );
    assert!(
        size_of::<EndpointArgs>()
            == size_of::<TraceArgs>()
                + (MAX_GROUP_MEMBERS + 8 + LOG_T_MAX as usize) * 8
                + (14 + MAX_WORDS) * 4
    );
    assert!(size_of::<CopyArgs>() == 2 * 8 + 6 * 4);
};

impl CycleGroup {
    pub(crate) fn member_count(&self) -> usize {
        self.members.len()
    }

    pub(crate) fn member_wire_fields(&self, member: usize) -> usize {
        self.members[member].geometry.wire_fields
    }

    pub(crate) fn member_is_straddle_load(&self, member: usize) -> bool {
        self.members[member].geometry.straddle_load
    }

    /// Bitmask of trace word indices `w` whose canonical `Word(w, LIFT)` slot in
    /// this group matches `r_bit`, so native endpoint scans can skip those words.
    pub(crate) fn skip_word_mask_for(&self, r_bit: &[F128; 6]) -> u32 {
        if self.canonical_r_bit != Some(*r_bit) {
            return 0;
        }
        let mut mask = 0_u32;
        for (w, &slot) in self.word_slots.iter().enumerate() {
            if slot != u32::MAX {
                mask |= 1_u32 << w;
            }
        }
        mask
    }

    pub(crate) fn inputs(&self) -> impl Iterator<Item = &DeviceTable<F128>> {
        self.inputs.iter().chain([
            &self.fetched,
            &self.banks[0],
            &self.banks[1],
            &self.work,
            &self.cache,
            &self.meta,
        ])
    }

    fn trace(&self, resident: RouterCyclesResident) -> Result<TraceArgs, Failure> {
        if resident.cycles != 1 << self.log_t
            || !resident.prefix.is_power_of_two()
            || resident.prefix > resident.cycles
            || self.max_words > resident.word_count
            || self.max_sheets > resident.sheets
            || resident
                .words
                .get(..self.max_words)
                .is_none_or(|words| words.contains(&0))
            || (self.max_sheets != 0 && resident.rows == 0)
        {
            return Err(Failure::TableShape);
        }
        Ok(TraceArgs {
            words: resident.words,
            index: resident.index,
            rows: resident.rows,
            cycles: resident.cycles as u64,
            prefix: resident.prefix as u64,
            fetched: self.fetched.device().addr() as u64,
            bytecode_rows: self.bytecode_rows as u64,
        })
    }

    fn input_addrs(&self, step: &ProducerStep<'_>) -> Result<[u64; MAX_GROUP_MEMBERS], Failure> {
        let mut addrs = [0_u64; MAX_GROUP_MEMBERS];
        for (slot, table) in addrs.iter_mut().zip(&self.inputs) {
            *slot = step.input(table)?.addr() as u64;
        }
        Ok(addrs)
    }

    fn raw_input_addrs(&self) -> [u64; MAX_GROUP_MEMBERS] {
        let mut addrs = [0_u64; MAX_GROUP_MEMBERS];
        for (slot, table) in addrs.iter_mut().zip(&self.inputs) {
            *slot = table.device().addr() as u64;
        }
        addrs
    }

    /// Evaluates one member's initial sumcheck claim `z_link = q(0) + q(1)` directly
    /// on the device from `trace`. `rc_cg_combine_kernel` stores
    /// `[q(0), q(0) + q(1) + leading, leading]` in `self.work[0..3]`.
    pub(crate) fn compute_member_input_claim(
        &self,
        member: usize,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
    ) -> Result<F128, ScheduleError> {
        let info = self.members.get(member).ok_or_else(shape_error)?;
        let cycles = 1_usize << self.log_t;
        if trace.words().len() < info.geometry.words || trace.index().len() < cycles {
            return Err(shape_error());
        }
        let mut words = [0_u64; MAX_WORDS];
        for (slot, table) in words.iter_mut().zip(trace.words()) {
            *slot = table.device().addr() as u64;
        }
        let rows = if info.geometry.sheets != 0 {
            let committed = trace.rows().ok_or_else(shape_error)?;
            let offset = whir::rows_offset(&ctx.device().plan, committed.claim.rows())
                .ok_or_else(shape_error)?;
            (ctx.device().arena.addr() as u64)
                .checked_add(offset)
                .ok_or_else(shape_error)?
        } else {
            0
        };
        let trace_args = TraceArgs {
            words,
            index: trace.index().device().addr() as u64,
            rows,
            cycles: cycles as u64,
            prefix: cycles as u64,
            fetched: self.fetched.device().addr() as u64,
            bytecode_rows: self.bytecode_rows as u64,
        };
        let input_addrs = self.raw_input_addrs();
        let nibble_input = self.nibble_owner.map_or(0, |owner| input_addrs[owner]);
        let pairs = cycles >> 1;
        let blocks = pairs.div_ceil(THREADS).min(ROUND_BLOCKS);
        let args = RoundArgs {
            trace: trace_args,
            inputs: input_addrs,
            coefficients: [0; MAX_GROUP_MEMBERS],
            meta: self.meta.device().addr() as u64,
            work: self.work.device().addr() as u64,
            read: 0,
            read_w: 0,
            write: 0,
            read_stride: 0,
            write_stride: 0,
            out: 0,
            nibble_input,
            draws: [0; DECODED_ROUNDS],
            pairs: pairs as u64,
            cols_off: self.cols_off,
            members_off: self.members_off,
            members: self.members.len() as u32,
            sources: self.sources_len as u32,
            cols: self.cols_len as u32,
            n_word: self.n_word,
            n_index_end: self.n_index_end,
            n_sheet0_end: self.n_sheet0_end,
            n_const1_end: self.n_const1_end,
            const_one_slot: self.const_one_slot,
            bound: 0,
            blocks: blocks as u32,
            degree: 2,
            mode: MODE_CLAIM,
            flags: u32::from(nibble_input != 0) * ROUND_FLAG_HAS_NIBBLE,
            single_member: member as u32,
        };
        let ordered_words: Vec<_> = trace
            .words()
            .iter()
            .map(DeviceTable::ordered_fields)
            .collect();
        let ordered_index = trace.index().ordered_fields();
        let tables = ordered_words
            .iter()
            .chain(std::iter::once(&ordered_index))
            .chain(self.inputs.iter())
            .chain([&self.fetched, &self.meta, &self.work]);
        ctx.launch("bjg_router_cycles_group_claim", tables, |stream| {
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_group_round");
            // SAFETY: every table is leased in `ctx` and `bound == 0` reads no draw pointers.
            unsafe { raw::round(&raw const args, stream) }
        })?;
        let head = DeviceTable::<F128>::new(ctx.clone(), self.work.lease.clone(), 3);
        let sums = head.to_host()?;
        Ok(sums[1] + sums[2])
    }

    pub(crate) fn enqueue_round(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
        coefficient_draws: &[usize],
        degree: u8,
    ) -> Result<Status, Failure> {
        if round >= self.log_t || degree < 2 || coefficient_draws.len() != self.members.len() {
            return Err(Failure::TableShape);
        }
        let first = DECODED_ROUNDS.min(self.log_t - 1);
        let [a, b] = bank_fields(self.log_t);
        let u = self.sources_len.max(1);
        let bank0 = step.input(&self.banks[0])?.addr() as u64;
        let bank1 = step.input(&self.banks[1])?.addr() as u64;
        let bank0_hi = bank0 + ((u * a) * size_of::<F128>()) as u64;

        let pairs = (1_usize << self.log_t) >> (round + 1);
        let blocks = pairs.div_ceil(THREADS).min(ROUND_BLOCKS);
        let input_addrs = self.input_addrs(step)?;
        let nibble_input = self.nibble_owner.map_or(0, |owner| input_addrs[owner]);
        let mut coefficients = [0_u64; MAX_GROUP_MEMBERS];
        for (slot, &draw_idx) in coefficients.iter_mut().zip(coefficient_draws) {
            *slot = draw(step, draw_idx)?;
        }

        let mut flags = 0_u32;
        if nibble_input != 0 {
            flags |= ROUND_FLAG_HAS_NIBBLE;
        }
        if self.has_early_sparse {
            flags |= ROUND_FLAG_HAS_EARLY_SPARSE;
        }
        if self.has_projected {
            flags |= ROUND_FLAG_HAS_PROJECTED;
        }
        if round + 1 < self.log_t {
            flags |= ROUND_FLAG_WRITE_W;
        }
        if pairs >= (1_usize << 16) {
            flags |= ROUND_FLAG_STREAM;
        }

        let mut draws = [0_u64; DECODED_ROUNDS];
        let (mode, bound, read, read_w, write, read_stride, write_stride);
        if first > 0 && round + 1 < first {
            mode = MODE_EARLY;
            bound = round;
            read = 0;
            read_w = 0;
            write = 0;
            read_stride = 0;
            write_stride = 0;
            for (i, slot) in draws.iter_mut().take(bound).enumerate() {
                *slot = draw(step, first_round_draw + i)?;
            }
        } else if first > 0 && round + 1 == first {
            mode = MODE_SCATTER_EVAL;
            bound = round;
            read = bank0;
            read_w = 0;
            write = bank0;
            read_stride = (2 * a) as u64;
            write_stride = (2 * a) as u64;
            flags |= ROUND_FLAG_LINEAR_W;
            for (i, slot) in draws.iter_mut().take(bound).enumerate() {
                *slot = draw(step, first_round_draw + i)?;
            }
        } else if round == first {
            mode = MODE_MATERIALIZE;
            bound = round;
            if first == 0 {
                // `log_t == 1`: scatter W_0 directly into `banks[1]`, then materialize S_0 into `A0`.
                flags |= ROUND_FLAG_SCATTER_FIRST;
                read = bank1;
                read_w = 0;
                write = bank0;
                read_stride = a as u64;
                write_stride = a as u64;
            } else {
                // Bind linear W_{first-1} (`banks[0]`, stride `2*a`) -> swizzled W_{first} (`banks[1]`, stride `a`),
                // then materialize S_{first} into `A0` (`banks[0]`, stride `a`).
                read = bank1;
                read_w = bank0;
                write = bank0;
                read_stride = a as u64;
                write_stride = a as u64;
                for (i, slot) in draws.iter_mut().take(bound).enumerate() {
                    *slot = draw(step, first_round_draw + i)?;
                }
            }
        } else if round == first + 1 {
            mode = MODE_FOLD_SPLIT;
            bound = 1;
            read = bank0;
            read_w = bank1;
            write = bank0_hi;
            read_stride = a as u64;
            write_stride = b as u64;
            draws[0] = draw(step, first_round_draw + round - 1)?;
        } else {
            mode = MODE_FOLD_PACKED;
            bound = 1;
            let fold_step = round - first;
            if fold_step.is_multiple_of(2) {
                read = bank0_hi;
                write = bank1;
            } else {
                read = bank1;
                write = bank0_hi;
            }
            read_w = 0;
            read_stride = b as u64;
            write_stride = b as u64;
            draws[0] = draw(step, first_round_draw + round - 1)?;
        }

        let (out, stream) = step.destination();
        let args = RoundArgs {
            trace: self.trace(resident)?,
            inputs: input_addrs,
            coefficients,
            meta: step.input(&self.meta)?.addr() as u64,
            work: step.input(&self.work)?.addr() as u64,
            read,
            read_w,
            write,
            read_stride,
            write_stride,
            out: out.addr() as u64,
            nibble_input,
            draws,
            pairs: pairs as u64,
            cols_off: self.cols_off,
            members_off: self.members_off,
            members: self.members.len() as u32,
            sources: self.sources_len as u32,
            cols: self.cols_len as u32,
            n_word: self.n_word,
            n_index_end: self.n_index_end,
            n_sheet0_end: self.n_sheet0_end,
            n_const1_end: self.n_const1_end,
            const_one_slot: self.const_one_slot,
            bound: bound as u32,
            blocks: blocks as u32,
            degree: u32::from(degree),
            mode,
            flags,
            single_member: 0,
        };
        #[cfg(feature = "cuda")]
        crate::device::telemetry::called("bjg_router_cycles_group_round");
        // SAFETY: every table is leased in the producer and `step` owns this round's destination.
        Ok(unsafe { raw::round(&raw const args, stream) })
    }

    fn endpoint_args(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
        phase: u32,
        skip_word_mask: u32,
    ) -> Result<EndpointArgs, Failure> {
        if resident.endpoint == 0 {
            return Err(Failure::TableShape);
        }
        let mut draws = [0_u64; LOG_T_MAX as usize];
        for (i, slot) in draws.iter_mut().take(self.log_t).enumerate() {
            *slot = draw(step, first_round_draw + i)?;
        }
        let first = DECODED_ROUNDS.min(self.log_t - 1);
        let [a, b] = bank_fields(self.log_t);
        let u = self.sources_len.max(1);
        let bank0 = step.input(&self.banks[0])?.addr() as u64;
        let bank1 = step.input(&self.banks[1])?.addr() as u64;
        let bank0_hi = bank0 + ((u * a) * size_of::<F128>()) as u64;
        let last_round = self.log_t - 1;
        let (bank, bank_stride, bank_slot_step) = if last_round == first {
            (bank0, a as u64, 1_u32)
        } else if !(last_round - first).is_multiple_of(2) {
            (bank0_hi, b as u64, 2_u32)
        } else {
            (bank1, b as u64, 2_u32)
        };
        let input_addrs = self.input_addrs(step)?;
        let nibble_input = self.nibble_owner.map_or(0, |owner| input_addrs[owner]);
        Ok(EndpointArgs {
            trace: self.trace(resident)?,
            inputs: input_addrs,
            meta: step.input(&self.meta)?.addr() as u64,
            work: step.input(&self.work)?.addr() as u64,
            cache: step.input(&self.cache)?.addr() as u64,
            resident_endpoint: resident.endpoint,
            bank,
            bank_stride,
            nibble_input,
            draws,
            sources_off: (self.total_jobs * (END_BLOCKS + 1)) as u64,
            cols_off: self.cols_off,
            ep_jobs_off: self.ep_jobs_off,
            members_off: self.members_off,
            members: self.members.len() as u32,
            sources: self.sources_len as u32,
            cols: self.cols_len as u32,
            total_jobs: self.total_jobs as u32,
            const_one_slot: self.const_one_slot,
            bank_slot_step,
            log_t: self.log_t as u32,
            phase,
            skip_word_mask,
            has_nibble: u32::from(nibble_input != 0),
            pad: 0,
            word_slots: self.word_slots,
        })
    }

    pub(crate) fn enqueue_finalize_sources(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
        skip_word_mask: u32,
    ) -> Result<Status, Failure> {
        let (_, stream) = step.destination();
        let args = self.endpoint_args(
            step,
            resident,
            first_round_draw,
            EP_PHASE_FINALIZE_SOURCES,
            skip_word_mask,
        )?;
        #[cfg(feature = "cuda")]
        crate::device::telemetry::called("bjg_router_cycles_group_endpoints");
        // SAFETY: all group tables and `resident.endpoint` are leased for this batch.
        Ok(unsafe { raw::endpoints(&raw const args, stream) })
    }

    pub(crate) fn enqueue_endpoints(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
    ) -> Result<Status, Failure> {
        let (_, stream) = step.destination();
        let args = self.endpoint_args(step, resident, first_round_draw, EP_PHASE_ENDPOINTS, 0)?;
        #[cfg(feature = "cuda")]
        crate::device::telemetry::called("bjg_router_cycles_group_endpoints");
        // SAFETY: all group tables and `resident.endpoint` are leased for this batch.
        Ok(unsafe { raw::endpoints(&raw const args, stream) })
    }

    pub(crate) fn enqueue_copy(
        &self,
        step: &ProducerStep<'_>,
        member: usize,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<Status, Failure> {
        let info = self.members.get(member).ok_or(Failure::TableShape)?;
        if len == 0
            || first
                .checked_add(len)
                .is_none_or(|end| end > info.geometry.wire_fields)
        {
            return Err(Failure::TableShape);
        }
        let (out, stream) = step.destination();
        let args = CopyArgs {
            work: step.input(&self.work)?.addr() as u64,
            out: out.addr() as u64,
            count: len as u32,
            first: first as u32,
            offset: offset as u32,
            total_jobs: self.total_jobs as u32,
            job_base: info.wire_job_base as u32,
            pad: 0,
        };
        #[cfg(feature = "cuda")]
        crate::device::telemetry::called("bjg_router_cycles_group_copy");
        // SAFETY: `enqueue_endpoints` already filled `work` results and `step` owns `out`.
        Ok(unsafe { raw::copy(&raw const args, stream) })
    }

    pub(crate) fn read_cache(&self) -> Result<Vec<F128>, ScheduleError> {
        Ok(tracing::info_span!("cuda.router_cycles.hosted_d2h")
            .in_scope(|| self.cache.to_host())?)
    }

    pub(crate) fn member_terminal(
        &self,
        member: usize,
        cache: &[F128],
        coefficient: F128,
        wire: &[F128],
    ) -> Result<DeviceMemberTerminal, ScheduleError> {
        let info = self.members.get(member).ok_or_else(shape_error)?;
        if wire.len() != info.geometry.wire_fields {
            return Err(shape_error());
        }
        let output_len = wire
            .len()
            .checked_sub(usize::from(info.geometry.straddle_load))
            .ok_or_else(shape_error)?;
        let final_claim = *cache.get(member).ok_or_else(shape_error)?;
        let completion = if info.geometry.wire_completion {
            DeviceCompletion::Wire
        } else {
            let start = self.members.len() + info.cache_out_off;
            let end = start + info.geometry.coverage;
            DeviceCompletion::NativeCycles {
                coverage: cache.get(start..end).ok_or_else(shape_error)?.to_vec(),
            }
        };
        Ok(DeviceMemberTerminal {
            coefficient,
            final_claim,
            output_claims: wire[..output_len].to_vec(),
            completion,
        })
    }
}

fn draw(step: &ProducerStep<'_>, index: usize) -> Result<u64, Failure> {
    let scalar = step.challenge(index).ok_or(Failure::UnsetValue)?;
    let (address, _, _) = step.scalar(scalar)?;
    Ok(address.addr() as u64)
}

#[cfg(feature = "cuda")]
mod raw {
    use super::{CopyArgs, EndpointArgs, Handle, RoundArgs, Status};

    extern "C" {
        #[link_name = "bjg_router_cycles_group_round"]
        pub(super) fn round(args: *const RoundArgs, stream: Handle) -> Status;
        #[link_name = "bjg_router_cycles_group_endpoints"]
        pub(super) fn endpoints(args: *const EndpointArgs, stream: Handle) -> Status;
        #[link_name = "bjg_router_cycles_group_copy"]
        pub(super) fn copy(args: *const CopyArgs, stream: Handle) -> Status;
    }
}

#[cfg(not(feature = "cuda"))]
mod raw {
    use super::{CopyArgs, EndpointArgs, Handle, RoundArgs, Status};

    pub(super) unsafe fn round(_: *const RoundArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
    pub(super) unsafe fn endpoints(_: *const EndpointArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
    pub(super) unsafe fn copy(_: *const CopyArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
}
