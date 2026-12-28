mod image;

use std::collections::HashMap;
use std::mem::size_of;
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex};

use binary_jolt_arith::{BitLinearMap, BytecodeRow, LOG_T_MAX, ROW_WORDS, SHEET_COLUMNS};
use binary_jolt_kernels::router::cycle::{CycleColumnStorage, SparseCycleColumn};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::stages::hosted::device::{
    CycleColumnSpec, CycleProjectionSpec, CycleTermsSpec, DeviceCompletion, DeviceMemberTerminal,
    NativeCyclesSpec,
};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::claims::{SourceId, SourceShape};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use jolt_field::{Zero, F128};

use self::image::{
    Builder, Image, AFFINE, BIT, CONST_ONE, EMBED, FETCHED, LIFT, ONE_HOT, POSITION, PROJECTED,
    PROJECTED_GATHER, SOURCE_ENDPOINT, SPARSE_WORD, STRADDLE_ADDRESS, STRADDLE_CODE, WORD, ZERO,
};
use super::bridge::ProjectedCycleWeights;
use super::{RouterCyclesResident, MAX_WORDS};
use crate::backend::ResidentCycleProducer;
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::schedule::outer::equality;
use crate::device::schedule::{ProducerStep, ScheduleError};
use crate::device::{
    whir, DeviceTable, ExpandedTrace, ProofContext, Shape, StaticInput, StreamInputs, TableId,
};

const THREADS: usize = 128;
const ROUND_BLOCKS: usize = 4096;
const END_BLOCKS: usize = 128;
const DECODED_ROUNDS: usize = 5;
const BIGINT_DENSE_ROUND: usize = 4;
// Matches `kScannedFields = kMaxWords + kBytecodeWords + 3` in `router_cycles.cu`.
const SCANNED_FIELDS: usize = MAX_WORDS + 4 + 3;
// Only M, GF and carryless register a cached coverage endpoint.
pub(crate) const MAX_COVERAGE: usize = 3;
pub(crate) const CG_MAX_SLOTS: usize = 64;
const HEAVY_M_THRESHOLD: usize = 500_000;

#[derive(Clone, Copy, Debug)]
pub struct HostedCyclesCapacity {
    pub columns: usize,
    pub input_fields: usize,
    pub wire_fields: usize,
    pub resident_wire_fields: usize,
}

impl HostedCyclesCapacity {
    /// Declares a hosted cycle slot backed solely by a resident device producer
    /// (zero generic `HostedCyclesLayout` tables) with `wire_fields` terminal outputs.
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
    /// generic `HostedCyclesLayout` tables.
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

#[derive(Debug)]
pub(crate) struct HostedCyclesLayout {
    capacity: HostedCyclesCapacity,
    log_t: usize,
    input: TableId<F128>,
    fetched: TableId<F128>,
    work: TableId<F128>,
    cache: TableId<F128>,
}

#[derive(Debug)]
pub(crate) struct CycleGroupLayout {
    log_t: usize,
    max_slots: usize,
    meta_fields: usize,
    banks: [TableId<F128>; 2],
    meta: TableId<F128>,
    final_sources: TableId<F128>,
    partials: TableId<F128>,
}

/// A compiled member. Its image borrows the member's host data until
/// [`HostedCyclesLayout::prepare`] uploads it.
#[derive(Debug)]
pub struct HostedCyclesProgram<'a> {
    image: Image<'a>,
    bytecode: &'a [BytecodeRow],
    geometry: Geometry,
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
        let weights: [F128; 64] = equality(terms.r_bit)
            .try_into()
            .map_err(|_| shape_error())?;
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
        Self::finish_program(
            image,
            bytecode,
            projections,
            endpoints,
            cached,
            &[],
            (log_t, columns, before_last, relation),
        )
    }

    fn finish_program(
        image: Builder<'a>,
        bytecode: &'a [BytecodeRow],
        projections: Vec<Option<F128>>,
        mut endpoints: Vec<Option<F128>>,
        cached: Vec<F128>,
        read_projections: &[Option<F128>],
        (log_t, columns, before_last, relation): (usize, usize, usize, Relation),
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
        })
    }

    pub fn wire_fields(&self) -> usize {
        self.geometry.wire_fields
    }

    pub fn before_last(&self) -> usize {
        self.geometry.before_last
    }

    fn descriptors_base(&self) -> usize {
        self.image.read_at(0).to_raw() as u64 as usize
    }

    fn endpoints_base(&self) -> usize {
        self.image.read_at(1).to_raw() as u64 as usize
    }

    fn column_descriptors(&self, col: usize) -> (F128, F128) {
        let base = self.descriptors_base();
        (
            self.image.read_at(base + 2 * col),
            self.image.read_at(base + 2 * col + 1),
        )
    }

    fn endpoint_descriptor(&self, ep: usize) -> F128 {
        self.image.read_at(self.endpoints_base() + ep)
    }

    fn projected_live(&self) -> usize {
        if self.geometry.relation != Relation::Projected {
            return 0;
        }
        let ep_base = self.endpoints_base();
        let mut max_end = 0usize;
        for ep in 0..self.geometry.wire_fields {
            let desc = self.image.read_at(ep_base + ep);
            let lo = desc.to_raw() as u64;
            if (lo & 255) as u32 != PROJECTED_GATHER {
                continue;
            }
            let hi = (desc.to_raw() >> 64) as u64;
            let terms_count = ((lo >> 8) & 0xff_ffff) as usize;
            let terms_off = (hi as u32) as usize;
            for t in 0..terms_count {
                let w0 = self.image.read_at(terms_off + 2 * t).to_raw() as u64;
                let end = (w0 as u32 as usize).saturating_add((w0 >> 32) as u32 as usize);
                max_end = max_end.max(end);
            }
        }
        max_end
    }
}

impl Geometry {
    fn cache_fields(&self) -> usize {
        1 + self.coverage
    }
}

impl HostedCyclesLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_t: usize,
        live: RangeInclusive<u32>,
        capacity: HostedCyclesCapacity,
        bytecode_rows: usize,
    ) -> Result<Self, ScheduleError> {
        if !(1..=LOG_T_MAX as usize).contains(&log_t) {
            return Err(shape_error());
        }
        shape.declaring(|shape| {
            let fetched =
                shape.static_input(StaticInput::Fetched, bytecode_rows.max(1), live.clone())?;
            let mut table = |len| shape.table::<F128>(len, live.clone());
            let input = table(capacity.input_fields.max(1))?;
            let work = table(work_fields(capacity.wire_fields)?)?;
            let cache = table(1 + MAX_COVERAGE)?;
            Ok(Self {
                capacity,
                log_t,
                input,
                fetched,
                work,
                cache,
            })
        })
    }

    pub(crate) fn accepts(&self, program: &HostedCyclesProgram<'_>) -> bool {
        let geometry = &program.geometry;
        // Internal-consistency check against the arena reservation bounded by `fits(&shape)`.
        self.log_t == geometry.log_t
            && self.capacity.columns >= geometry.columns
            && self.capacity.input_fields >= program.image.len()
            && self.capacity.wire_fields >= geometry.wire_fields
    }

    fn upload(
        &self,
        ctx: &ProofContext,
        program: &HostedCyclesProgram<'_>,
        stream: Option<&StreamInputs>,
    ) -> Result<UploadedMember, ScheduleError> {
        let _span = tracing::info_span!("cuda.router_cycles.hosted_upload").entered();
        if !self.accepts(program) {
            return Err(shape_error());
        }
        let HostedCyclesProgram {
            image,
            bytecode,
            geometry,
        } = program;
        let fetched = if let Some(cache) = stream {
            cache.fetched(ctx, self.fetched, bytecode, image::fetched)?
        } else {
            let table = ctx.reserve(self.fetched, bytecode.len())?;
            ctx.stage_with(&table, bytecode.len(), |first, fields| {
                for (field, row) in fields.iter_mut().zip(&bytecode[first..]) {
                    *field = image::fetched(row);
                }
                Ok::<_, ScheduleError>(())
            })?;
            table
        };
        let input = ctx.reserve(self.input, image.len())?;
        ctx.stage_with(&input, image.len(), |first, fields: &mut [F128]| {
            image.fill(first, fields)
        })?;
        let work = ctx.reserve(self.work, work_fields(geometry.wire_fields)?)?;
        let cache = ctx.reserve(self.cache, geometry.cache_fields())?;
        Ok(UploadedMember {
            geometry: *geometry,
            input,
            fetched,
            work,
            cache,
        })
    }
}

struct UploadedMember {
    geometry: Geometry,
    input: DeviceTable<F128>,
    fetched: DeviceTable<F128>,
    work: DeviceTable<F128>,
    cache: DeviceTable<F128>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CanonKey {
    Word(u32, u32),
    Bit(u32, u32),
    Fetched(u32, u32),
    ConstOne(u32),
    Affine(u32, u64, u32),
    Position(u32, u64, u32),
    OneHot(u32, u64, u32),
    Private(usize, usize),
}

fn canon_key(desc: F128, owner: Option<(usize, usize)>) -> Option<CanonKey> {
    let raw = desc.to_raw();
    let lo = raw as u64;
    let hi = (raw >> 64) as u64;
    let kind = (lo & 255) as u32;
    let flags = ((lo >> 8) & 0xff_ffff) as u32;
    let param = (lo >> 32) as u32;
    match kind {
        ZERO => None,
        WORD => Some(CanonKey::Word(param, flags)),
        BIT => Some(CanonKey::Bit(param, flags)),
        FETCHED => Some(CanonKey::Fetched(param, flags)),
        CONST_ONE => Some(CanonKey::ConstOne(flags)),
        AFFINE => Some(CanonKey::Affine(param, hi, flags)),
        POSITION => Some(CanonKey::Position(param, hi, flags)),
        ONE_HOT => Some(CanonKey::OneHot(param, hi, flags)),
        STRADDLE_CODE | STRADDLE_ADDRESS | SPARSE_WORD => {
            owner.map(|(m, col)| CanonKey::Private(m, col))
        }
        _ => None,
    }
}

fn push_u32s(meta: &mut Vec<F128>, values: &[u32]) -> usize {
    let off = meta.len();
    for chunk in values.chunks(4) {
        let mut raw = 0u128;
        for (i, &v) in chunk.iter().enumerate() {
            raw |= u128::from(v) << (32 * i);
        }
        meta.push(F128::from_raw(raw));
    }
    off
}

fn field_addr(base: u64, field_offset: usize) -> u64 {
    base + (field_offset as u64) * (size_of::<F128>() as u64)
}

#[derive(Clone, Copy)]
struct CgFoldBanks {
    read_s_bank: usize,
    read_s_off: usize,
    read_w_bank: usize,
    read_w_off: usize,
    write_s_bank: usize,
    write_s_off: usize,
    write_w_bank: Option<(usize, usize)>,
}

/// Single-owner ping-pong bank layout for `CycleGroup` fold rounds (`round > first`, `log_t >= 7`).
fn cg_fold_banks(log_t: usize, first: usize, num_slots: usize, round: usize) -> CgFoldBanks {
    let a = 1_usize << (log_t - first);
    let read_stride = 1_usize << (log_t - round + 1);
    let write_stride = 1_usize << (log_t - round);
    let final_round = round + 1 == log_t;
    if round == first + 1 {
        let s_off = num_slots * a;
        let w_off = s_off + num_slots * write_stride;
        CgFoldBanks {
            read_s_bank: 0,
            read_s_off: 0,
            read_w_bank: 1,
            read_w_off: 0,
            write_s_bank: 0,
            write_s_off: s_off,
            write_w_bank: (!final_round).then_some((0, w_off)),
        }
    } else if round == first + 2 {
        let rs_off = num_slots * a;
        let rw_off = rs_off + num_slots * read_stride;
        CgFoldBanks {
            read_s_bank: 0,
            read_s_off: rs_off,
            read_w_bank: 0,
            read_w_off: rw_off,
            write_s_bank: 1,
            write_s_off: 0,
            write_w_bank: (!final_round).then_some((1, num_slots * write_stride)),
        }
    } else {
        let write_bank = round & 1;
        let read_bank = 1 - write_bank;
        CgFoldBanks {
            read_s_bank: read_bank,
            read_s_off: 0,
            read_w_bank: read_bank,
            read_w_off: num_slots * read_stride,
            write_s_bank: write_bank,
            write_s_off: 0,
            write_w_bank: (!final_round).then_some((write_bank, num_slots * write_stride)),
        }
    }
}

/// Single-owner final `S` bank location `(bank_idx, field_offset)` at pre-terminal (`stride == 2`).
fn cg_final_s_bank(log_t: usize, first: usize, num_slots: usize) -> (usize, usize) {
    let last = log_t - 1;
    if last <= first {
        (0, 0)
    } else if last == first + 1 {
        let a = 1_usize << (log_t - first);
        (0, num_slots * a)
    } else {
        (last & 1, 0)
    }
}

impl CycleGroupLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_t: usize,
        live: RangeInclusive<u32>,
        max_slots: usize,
        meta_fields: usize,
    ) -> Result<Self, ScheduleError> {
        if !(1..=LOG_T_MAX as usize).contains(&log_t) {
            return Err(shape_error());
        }
        let max_slots = max_slots.clamp(1, CG_MAX_SLOTS);
        let first = DECODED_ROUNDS.min(log_t - 1);
        let a = 1_usize << (log_t - first);
        let bank0 = max_slots
            .checked_mul(a)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(shape_error)?
            .max(1);
        let bank1 = max_slots.checked_mul(a).ok_or_else(shape_error)?.max(1);
        let meta_fields = meta_fields.max(1);
        shape.declaring(|shape| {
            let mut table = |len| shape.table::<F128>(len, live.clone());
            let banks = [table(bank0)?, table(bank1)?];
            let meta = table(meta_fields)?;
            let final_sources = table(max_slots)?;
            let partials = table(ROUND_BLOCKS * 3)?;
            Ok(Self {
                log_t,
                max_slots,
                meta_fields,
                banks,
                meta,
                final_sources,
                partials,
            })
        })
    }

    pub(crate) fn prepare(
        &self,
        ctx: &ProofContext,
        hosted_specs: &[(&HostedCyclesProgram<'_>, &HostedCyclesLayout)],
        resident_producers: &[Arc<dyn ResidentCycleProducer>],
        stream: Option<&StreamInputs>,
    ) -> Result<(Arc<CycleGroup>, Vec<HostedCycles>), ScheduleError> {
        let mut uploaded = Vec::with_capacity(hosted_specs.len());
        for (program, arena) in hosted_specs {
            uploaded.push(arena.upload(ctx, program, stream)?);
        }

        let log_t = self.log_t;
        let first = DECODED_ROUNDS.min(log_t - 1);
        let a = 1_usize << (log_t - first);

        // Bigint dense rounds start at DENSE_ROUND = 4, so absorb only when `log_t > 4`.
        let absorbed_bigint = if log_t > BIGINT_DENSE_ROUND {
            resident_producers
                .iter()
                .find(|leader| leader.absorb_into_cycle_group())
                .cloned()
        } else {
            None
        };

        let mut canon_map: HashMap<CanonKey, u32> = HashMap::new();
        let mut canon_entries: Vec<(F128, u64, u64)> = Vec::new();
        let mut register_slot = |key: CanonKey,
                                 desc: F128,
                                 owner_in: u64,
                                 owner_fe: u64|
         -> Result<u32, ScheduleError> {
            if let Some(&slot) = canon_map.get(&key) {
                if owner_in != 0 && canon_entries[slot as usize].1 == 0 {
                    canon_entries[slot as usize].1 = owner_in;
                }
                if owner_fe != 0 && canon_entries[slot as usize].2 == 0 {
                    canon_entries[slot as usize].2 = owner_fe;
                }
                return Ok(slot);
            }
            let slot = canon_entries.len();
            if slot >= self.max_slots || slot >= CG_MAX_SLOTS {
                return Err(shape_error());
            }
            let slot_u32 = slot as u32;
            let _ = canon_map.insert(key, slot_u32);
            canon_entries.push((desc, owner_in, owner_fe));
            Ok(slot_u32)
        };

        let mut member_col_maps: Vec<Vec<u32>> = Vec::with_capacity(hosted_specs.len());
        let mut max_words = 0usize;
        let mut max_sheets = 0usize;
        let mut heavy_m: Option<(usize, Vec<u32>, Vec<u32>)> = None;

        for (m, ((program, _), up)) in hosted_specs.iter().zip(&uploaded).enumerate() {
            let own_in = up.input.device().addr() as u64;
            let own_fe = up.fetched.device().addr() as u64;
            max_words = max_words.max(up.geometry.words);
            max_sheets = max_sheets.max(up.geometry.sheets);
            let mut col_map = Vec::with_capacity(up.geometry.columns);
            for col in 0..up.geometry.columns {
                let (src_desc, _) = program.column_descriptors(col);
                let slot = match canon_key(src_desc, Some((m, col))) {
                    Some(key) => register_slot(key, src_desc, own_in, own_fe)?,
                    None => u32::MAX,
                };
                col_map.push(slot);
            }
            if heavy_m.is_none()
                && log_t >= 6
                && up.geometry.relation == Relation::Projected
                && program.projected_live() > HEAVY_M_THRESHOLD
            {
                let mut m_slots = Vec::new();
                let mut m_col_map = vec![u32::MAX; up.geometry.columns];
                for (col, &u) in col_map.iter().enumerate() {
                    if u == u32::MAX {
                        continue;
                    }
                    let (_, wt_desc) = program.column_descriptors(col);
                    if (wt_desc.to_raw() as u64 & 255) as u32 == PROJECTED {
                        let k =
                            if let Some(pos) = m_slots.iter().position(|&existing| existing == u) {
                                pos as u32
                            } else {
                                let pos = m_slots.len() as u32;
                                m_slots.push(u);
                                pos
                            };
                        m_col_map[col] = k;
                    }
                }
                if !m_slots.is_empty() && 2 * m_slots.len() <= self.max_slots {
                    heavy_m = Some((m, m_slots, m_col_map));
                }
            }
            member_col_maps.push(col_map);
        }

        let mut bigint_dst_slots = [u32::MAX; 6];
        if absorbed_bigint.is_some() {
            let bigint_sources: [(u32, u32); 6] = [
                (WORD | LIFT, TraceLayout::inc_word() as u32),
                (WORD | LIFT, TraceLayout::rs1_value() as u32),
                (WORD | LIFT, TraceLayout::rs2_value() as u32),
                (WORD | LIFT, TraceLayout::rd_pre_value() as u32),
                (FETCHED | EMBED, 2),
                (FETCHED | LIFT, 0),
            ];
            max_words = max_words.max(TraceLayout::inc_word() + 1);
            for (i, &(kind_flags, param)) in bigint_sources.iter().enumerate() {
                let desc = packed(u64::from(kind_flags) | (u64::from(param) << 32), 0);
                let key = canon_key(desc, None).ok_or_else(shape_error)?;
                bigint_dst_slots[i] = register_slot(key, desc, 0, 0)?;
            }
        }

        let num_slots = canon_entries.len();
        let mut skip_word_mask = 0u32;
        for &(desc, _, _) in &canon_entries {
            let lo = desc.to_raw() as u64;
            if (lo & 255) as u32 == WORD && (lo & u64::from(LIFT)) != 0 {
                let w = (lo >> 32) as u32;
                if (w as usize) < MAX_WORDS {
                    skip_word_mask |= 1u32 << w;
                }
            }
        }

        let mut meta_host = Vec::with_capacity(self.meta_fields);
        for &(desc, own_in, own_fe) in &canon_entries {
            meta_host.push(desc);
            meta_host.push(packed(own_in, own_fe));
        }

        let (heavy_m_member, m_slots_off, m_slots_count, heavy_m_col_map_off) =
            if let Some((m, m_slots, m_col_map)) = heavy_m {
                let slots_off = push_u32s(&mut meta_host, &m_slots);
                let map_off = push_u32s(&mut meta_host, &m_col_map);
                (Some(m), slots_off, m_slots.len(), map_off)
            } else {
                (None, 0, 0, 0)
            };

        let mut group_members = Vec::with_capacity(uploaded.len());
        for (m, ((program, _), up)) in hosted_specs.iter().zip(&uploaded).enumerate() {
            let col_map = &member_col_maps[m];
            let col_map_off = push_u32s(&mut meta_host, col_map);
            let total_eps = up.geometry.wire_fields + up.geometry.coverage;
            let mut ep_canon = vec![u32::MAX; total_eps];
            for (ep, dst) in ep_canon.iter_mut().enumerate() {
                let desc = program.endpoint_descriptor(ep);
                let lo = desc.to_raw() as u64;
                let kind = (lo & 255) as u32;
                if kind == SOURCE_ENDPOINT {
                    let slot = ((lo >> 32) as usize) / 2;
                    *dst = col_map.get(slot).copied().unwrap_or(u32::MAX);
                } else if let Some(key) = canon_key(desc, None) {
                    if let Some(&u) = canon_map.get(&key) {
                        *dst = u;
                    }
                }
            }
            let ep_canon_off = push_u32s(&mut meta_host, &ep_canon);
            group_members.push(CycleGroupMember {
                input: up.input.clone(),
                fetched: up.fetched.clone(),
                columns: up.geometry.columns,
                relation: up.geometry.relation,
                col_map_off,
                ep_canon_off,
                heavy_m_col_map_off: (heavy_m_member == Some(m)).then_some(heavy_m_col_map_off),
            });
        }

        if meta_host.is_empty() {
            meta_host.push(F128::zero());
        }
        if meta_host.len() > self.meta_fields {
            return Err(shape_error());
        }

        let bank0_len = (2 * num_slots.max(1))
            .max(4 * m_slots_count)
            .min(2 * self.max_slots)
            * a;
        let bank1_len = num_slots.max(1).max(2 * m_slots_count).min(self.max_slots) * a;
        let banks = [
            ctx.reserve(self.banks[0], bank0_len.max(1))?,
            ctx.reserve(self.banks[1], bank1_len.max(1))?,
        ];
        let meta = ctx.reserve(self.meta, meta_host.len())?;
        ctx.stage_table(&meta, &meta_host)?;
        let final_sources = ctx.reserve(self.final_sources, num_slots.max(1))?;
        let partials = ctx.reserve(self.partials, ROUND_BLOCKS * 3)?;

        let member_count = uploaded.len();
        let group = Arc::new(CycleGroup {
            log_t,
            first,
            num_slots,
            max_words,
            max_sheets,
            skip_word_mask,
            banks,
            meta,
            final_sources,
            partials,
            heavy_m_member,
            m_slots_off,
            m_slots_count,
            members: group_members,
            coeff_draws: Mutex::new(vec![None; member_count]),
            bigint: absorbed_bigint.map(|leader| (leader, bigint_dst_slots)),
        });

        let hosted = uploaded
            .into_iter()
            .enumerate()
            .map(|(member_idx, up)| HostedCycles {
                member_idx,
                is_group_leader: false,
                group: Arc::clone(&group),
                geometry: up.geometry,
                input: up.input,
                fetched: up.fetched,
                work: up.work,
                cache: up.cache,
            })
            .collect();

        Ok((group, hosted))
    }
}

fn work_fields(wire: usize) -> Result<usize, ScheduleError> {
    wire.checked_add(MAX_COVERAGE)
        .and_then(|fields| fields.checked_mul(END_BLOCKS + 1))
        .map(|fields| fields.max(ROUND_BLOCKS * 3))
        .ok_or_else(shape_error)
}

pub(super) fn equality_fields(log_t: usize) -> usize {
    (1 << (log_t / 2)) + (1 << log_t.div_ceil(2))
}

struct CycleGroupMember {
    input: DeviceTable<F128>,
    fetched: DeviceTable<F128>,
    columns: usize,
    relation: Relation,
    col_map_off: usize,
    ep_canon_off: usize,
    heavy_m_col_map_off: Option<usize>,
}

pub(crate) struct CycleGroup {
    log_t: usize,
    first: usize,
    num_slots: usize,
    max_words: usize,
    max_sheets: usize,
    skip_word_mask: u32,
    banks: [DeviceTable<F128>; 2],
    meta: DeviceTable<F128>,
    final_sources: DeviceTable<F128>,
    partials: DeviceTable<F128>,
    heavy_m_member: Option<usize>,
    m_slots_off: usize,
    m_slots_count: usize,
    members: Vec<CycleGroupMember>,
    coeff_draws: Mutex<Vec<Option<usize>>>,
    bigint: Option<(Arc<dyn ResidentCycleProducer>, [u32; 6])>,
}

pub(crate) struct HostedCycles {
    member_idx: usize,
    is_group_leader: bool,
    group: Arc<CycleGroup>,
    geometry: Geometry,
    input: DeviceTable<F128>,
    fetched: DeviceTable<F128>,
    work: DeviceTable<F128>,
    cache: DeviceTable<F128>,
}

#[repr(C)]
struct TraceArgs {
    words: [u64; MAX_WORDS],
    index: u64,
    rows: u64,
    cycles: u64,
    prefix: u64,
    fetched: u64,
    image: u64,
    image_bytes: u64,
    image_endpoints: u64,
    row_count: u64,
}

#[repr(C)]
struct RoundArgs {
    trace: TraceArgs,
    input: u64,
    work: u64,
    out: u64,
    coefficient: u64,
    draws: [u64; DECODED_ROUNDS],
    pairs: u64,
    columns: u32,
    bound: u32,
    blocks: u32,
    degree: u32,
    relation: Relation,
    skip_projected: u32,
}

#[repr(C)]
struct EndpointArgs {
    trace: TraceArgs,
    input: u64,
    work: u64,
    cache: u64,
    equality: u64,
    final_sources: u64,
    col_map: u64,
    ep_canon: u64,
    draws: [u64; LOG_T_MAX as usize],
    log_t: u32,
    wire_fields: u32,
    cached: u32,
    columns: u32,
    relation: Relation,
    pad: u32,
}

#[repr(C)]
struct CopyArgs {
    work: u64,
    out: u64,
    count: u32,
    first: u32,
    offset: u32,
    total: u32,
}

#[repr(C)]
struct CgScatterArgs {
    input: u64,
    w_bank: u64,
    col_map: u64,
    coefficient: u64,
    draws: [u64; DECODED_ROUNDS],
    stride: u64,
    cycles: u64,
    columns: u32,
    bound: u32,
    relation: u32,
    mode: u32,
}

#[repr(C)]
struct CgBindArgs {
    src: u64,
    dst: u64,
    slot_map: u64,
    challenge: u64,
    src_stride: u64,
    dst_stride: u64,
    num_slots: u32,
    extra_count: u32,
    mode: u32,
    pad: u32,
}

#[repr(C)]
struct CgRoundArgs {
    trace: TraceArgs,
    slots_meta: u64,
    slot_filter: u64,
    read_s: u64,
    read_w: u64,
    write_s: u64,
    write_w: u64,
    partials: u64,
    out: u64,
    draws: [u64; DECODED_ROUNDS],
    read_stride: u64,
    write_stride: u64,
    pairs: u64,
    num_slots: u32,
    bound: u32,
    blocks: u32,
    degree: u32,
    mode: u32,
    pad: u32,
}

#[repr(C)]
struct CgFinalizeArgs {
    slots_meta: u64,
    s_bank: u64,
    final_sources: u64,
    endpoint: u64,
    last_draw: u64,
    num_slots: u32,
    write_words_mask: u32,
}

const _: () = {
    assert!(ROW_WORDS == 4 && SHEET_COLUMNS == 256);
    assert!(size_of::<TraceArgs>() == (MAX_WORDS + 9) * 8);
    assert!(size_of::<RoundArgs>() == size_of::<TraceArgs>() + (5 + DECODED_ROUNDS) * 8 + 6 * 4);
    assert!(
        size_of::<EndpointArgs>() == size_of::<TraceArgs>() + (7 + LOG_T_MAX as usize) * 8 + 6 * 4
    );
    assert!(size_of::<CopyArgs>() == 2 * 8 + 4 * 4);
    assert!(size_of::<CgScatterArgs>() == (6 + DECODED_ROUNDS) * 8 + 4 * 4);
    assert!(size_of::<CgBindArgs>() == 6 * 8 + 4 * 4);
    assert!(size_of::<CgRoundArgs>() == size_of::<TraceArgs>() + (11 + DECODED_ROUNDS) * 8 + 6 * 4);
    assert!(size_of::<CgFinalizeArgs>() == 5 * 8 + 2 * 4);
};

fn build_trace(
    resident: RouterCyclesResident,
    log_t: usize,
    words: usize,
    sheets: usize,
    fetched: u64,
) -> Result<TraceArgs, Failure> {
    if resident.cycles != 1 << log_t
        || !resident.prefix.is_power_of_two()
        || resident.prefix > resident.cycles
        || words > resident.word_count
        || sheets > resident.sheets
        || resident.words.get(..words).is_none_or(|ws| ws.contains(&0))
        || (sheets != 0 && resident.rows == 0)
    {
        return Err(Failure::TableShape);
    }
    Ok(TraceArgs {
        words: resident.words,
        index: resident.index,
        rows: resident.rows,
        cycles: resident.cycles as u64,
        prefix: resident.prefix as u64,
        fetched,
        image: resident.image,
        image_bytes: resident.image_bytes,
        image_endpoints: resident.image_endpoints,
        row_count: resident.row_count,
    })
}

impl CycleGroup {
    pub(crate) fn collect_inputs<'a>(&'a self, inputs: &mut Vec<&'a DeviceTable<F128>>) {
        inputs.push(&self.banks[0]);
        inputs.push(&self.banks[1]);
        inputs.push(&self.meta);
        inputs.push(&self.final_sources);
        inputs.push(&self.partials);
    }

    pub(crate) fn pre_terminal_skip_words(&self) -> u32 {
        if self.num_slots == 0 {
            0
        } else {
            self.skip_word_mask
        }
    }

    fn bind_member_draw(&self, member_idx: usize, draw_slot: usize) -> Result<(), Failure> {
        let mut guard = self.coeff_draws.lock().map_err(|_| Failure::TableShape)?;
        let slot = guard.get_mut(member_idx).ok_or(Failure::TableShape)?;
        *slot = Some(draw_slot);
        Ok(())
    }

    fn trace(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
    ) -> Result<TraceArgs, Failure> {
        let fetched = match self.members.first() {
            Some(m) => step.input(&m.fetched)?.addr() as u64,
            None => 0,
        };
        build_trace(
            resident,
            self.log_t,
            self.max_words,
            self.max_sheets,
            fetched,
        )
    }

    fn zero_bank(stream: Handle, dst: u64, num_slots: usize, stride: usize) -> Status {
        let args = CgBindArgs {
            src: 0,
            dst,
            slot_map: 0,
            challenge: 0,
            src_stride: 0,
            dst_stride: stride as u64,
            num_slots: num_slots as u32,
            extra_count: 0,
            mode: 3,
            pad: 0,
        };
        #[cfg(feature = "cuda")]
        crate::device::telemetry::called("bjg_router_cycles_cg_bind");
        // SAFETY: `dst` references a leased bank slice of `num_slots * stride` fields on `stream`.
        unsafe { raw::cg_bind(&raw const args, stream) }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards scatter target, bound draws, and mode to the CUDA scatter kernel"
    )]
    fn scatter_member(
        &self,
        step: &ProducerStep<'_>,
        stream: Handle,
        member_idx: usize,
        w_bank: u64,
        stride: usize,
        col_map_off: usize,
        draws: [u64; DECODED_ROUNDS],
        bound: usize,
        mode: u32,
    ) -> Result<Status, Failure> {
        let m = &self.members[member_idx];
        if m.columns == 0 {
            return Ok(SUCCESS);
        }
        let coeff_slot = {
            let guard = self.coeff_draws.lock().map_err(|_| Failure::TableShape)?;
            guard
                .get(member_idx)
                .copied()
                .flatten()
                .ok_or(Failure::ClaimShape)?
        };
        let meta_base = step.input(&self.meta)?.addr() as u64;
        let args = CgScatterArgs {
            input: step.input(&m.input)?.addr() as u64,
            w_bank,
            col_map: field_addr(meta_base, col_map_off),
            coefficient: draw(step, coeff_slot)?,
            draws,
            stride: stride as u64,
            cycles: 1u64 << self.log_t,
            columns: m.columns as u32,
            bound: bound as u32,
            relation: m.relation as u32,
            mode,
        };
        #[cfg(feature = "cuda")]
        crate::device::telemetry::called("bjg_router_cycles_cg_scatter");
        // SAFETY: member input, meta col_map, draw pointers, and target bank are leased on `stream`.
        Ok(unsafe { raw::cg_scatter(&raw const args, stream) })
    }

    pub(crate) fn enqueue_group_round(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
        degree: u8,
    ) -> Result<Status, Failure> {
        if self.num_slots == 0 {
            return Ok(SUCCESS);
        }
        if round >= self.log_t || degree < 2 {
            return Err(Failure::TableShape);
        }
        let (out, stream) = step.destination();
        let bank0 = step.input(&self.banks[0])?.addr() as u64;
        let bank1 = step.input(&self.banks[1])?.addr() as u64;
        let bank_addrs = [bank0, bank1];
        let meta_base = step.input(&self.meta)?.addr() as u64;
        let partials = step.input(&self.partials)?.addr() as u64;
        let a = 1_usize << (self.log_t - self.first);

        // Small traces (`log_t <= 5`): scatter at `round == first` into banks[1] (stride 2)
        // and materialize `S_first` into banks[0] (stride 2) in one kernel.
        if self.log_t <= DECODED_ROUNDS {
            if round < self.first {
                return Ok(SUCCESS);
            }
            let status = Self::zero_bank(stream, bank1, self.num_slots, 2);
            if status != SUCCESS {
                return Ok(status);
            }
            let mut draws = [0u64; DECODED_ROUNDS];
            for (i, slot) in draws.iter_mut().take(self.first).enumerate() {
                *slot = draw(step, first_round_draw + i)?;
            }
            for m_idx in 0..self.members.len() {
                let status = self.scatter_member(
                    step,
                    stream,
                    m_idx,
                    bank1,
                    2,
                    self.members[m_idx].col_map_off,
                    draws,
                    self.first,
                    0,
                )?;
                if status != SUCCESS {
                    return Ok(status);
                }
            }
            if let Some((ref leader, dst_slots)) = self.bigint {
                let status = leader.enqueue_cycle_group_scatter(
                    step,
                    bank1,
                    2,
                    first_round_draw,
                    dst_slots,
                )?;
                if status != SUCCESS {
                    return Ok(status);
                }
            }
            let args = CgRoundArgs {
                trace: self.trace(step, resident)?,
                slots_meta: meta_base,
                slot_filter: 0,
                read_s: 0,
                read_w: bank1,
                write_s: bank0,
                write_w: 0,
                partials,
                out: out.addr() as u64,
                draws,
                read_stride: 2,
                write_stride: 2,
                pairs: 1,
                num_slots: self.num_slots as u32,
                bound: self.first as u32,
                blocks: 1,
                degree: u32::from(degree),
                mode: 3,
                pad: 0,
            };
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_cg_round");
            // SAFETY: all banks, metadata, trace buffers, and output are leased on `stream`.
            return Ok(unsafe { raw::cg_round(&raw const args, stream) });
        }

        // Standard traces (`log_t >= 6`, `first == 5`):
        // Round 3: optional heavy-M scatter into W_3 (banks[0], stride 4*a) + coalesced eval.
        if round == 3 {
            let Some(m_idx) = self.heavy_m_member else {
                return Ok(SUCCESS);
            };
            let stride_r3 = 4 * a;
            let status = Self::zero_bank(stream, bank0, self.m_slots_count, stride_r3);
            if status != SUCCESS {
                return Ok(status);
            }
            let mut draws = [0u64; DECODED_ROUNDS];
            for (i, slot) in draws.iter_mut().take(3).enumerate() {
                *slot = draw(step, first_round_draw + i)?;
            }
            let col_map_off = self.members[m_idx]
                .heavy_m_col_map_off
                .ok_or(Failure::TableShape)?;
            let status = self.scatter_member(
                step,
                stream,
                m_idx,
                bank0,
                stride_r3,
                col_map_off,
                draws,
                3,
                1,
            )?;
            if status != SUCCESS {
                return Ok(status);
            }
            let pairs = 2 * a;
            let blocks = pairs.div_ceil(16).min(ROUND_BLOCKS);
            let args = CgRoundArgs {
                trace: self.trace(step, resident)?,
                slots_meta: meta_base,
                slot_filter: field_addr(meta_base, self.m_slots_off),
                read_s: 0,
                read_w: bank0,
                write_s: 0,
                write_w: 0,
                partials,
                out: out.addr() as u64,
                draws,
                read_stride: stride_r3 as u64,
                write_stride: 0,
                pairs: pairs as u64,
                num_slots: self.m_slots_count as u32,
                bound: 3,
                blocks: blocks as u32,
                degree: u32::from(degree),
                mode: 0,
                pad: 0,
            };
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_cg_round");
            // SAFETY: all banks, metadata, trace buffers, and output are leased on `stream`.
            return Ok(unsafe { raw::cg_round(&raw const args, stream) });
        }

        // Round 4: bind heavy-M W_3 -> W_4 (or zero W_4), scatter remaining hosted + Bigint, eval R4.
        if round == 4 {
            let stride_r4 = 2 * a;
            if self.heavy_m_member.is_some() {
                let bind_to_temp = CgBindArgs {
                    src: bank0,
                    dst: bank1,
                    slot_map: 0,
                    challenge: draw(step, first_round_draw + 3)?,
                    src_stride: (4 * a) as u64,
                    dst_stride: stride_r4 as u64,
                    num_slots: self.m_slots_count as u32,
                    extra_count: 0,
                    mode: 0,
                    pad: 0,
                };
                #[cfg(feature = "cuda")]
                crate::device::telemetry::called("bjg_router_cycles_cg_bind");
                // SAFETY: bank0 and bank1 hold W_3 and W_4_temp extents on `stream`.
                let status = unsafe { raw::cg_bind(&raw const bind_to_temp, stream) };
                if status != SUCCESS {
                    return Ok(status);
                }
                let expand = CgBindArgs {
                    src: bank1,
                    dst: bank0,
                    slot_map: field_addr(meta_base, self.m_slots_off),
                    challenge: 0,
                    src_stride: stride_r4 as u64,
                    dst_stride: stride_r4 as u64,
                    num_slots: self.num_slots as u32,
                    extra_count: self.m_slots_count as u32,
                    mode: 1,
                    pad: 0,
                };
                #[cfg(feature = "cuda")]
                crate::device::telemetry::called("bjg_router_cycles_cg_bind");
                // SAFETY: bank1, bank0, and m_slots are leased on `stream`.
                let status = unsafe { raw::cg_bind(&raw const expand, stream) };
                if status != SUCCESS {
                    return Ok(status);
                }
            } else {
                let status = Self::zero_bank(stream, bank0, self.num_slots, stride_r4);
                if status != SUCCESS {
                    return Ok(status);
                }
            }
            let mut draws = [0u64; DECODED_ROUNDS];
            for (i, slot) in draws.iter_mut().take(4).enumerate() {
                *slot = draw(step, first_round_draw + i)?;
            }
            for m_idx in 0..self.members.len() {
                let mode = if self.heavy_m_member == Some(m_idx) {
                    2
                } else {
                    0
                };
                let status = self.scatter_member(
                    step,
                    stream,
                    m_idx,
                    bank0,
                    stride_r4,
                    self.members[m_idx].col_map_off,
                    draws,
                    4,
                    mode,
                )?;
                if status != SUCCESS {
                    return Ok(status);
                }
            }
            if let Some((ref leader, dst_slots)) = self.bigint {
                let status = leader.enqueue_cycle_group_scatter(
                    step,
                    bank0,
                    stride_r4 as u64,
                    first_round_draw,
                    dst_slots,
                )?;
                if status != SUCCESS {
                    return Ok(status);
                }
            }
            let pairs = a;
            let blocks = pairs.div_ceil(8).min(ROUND_BLOCKS);
            let args = CgRoundArgs {
                trace: self.trace(step, resident)?,
                slots_meta: meta_base,
                slot_filter: 0,
                read_s: 0,
                read_w: bank0,
                write_s: 0,
                write_w: 0,
                partials,
                out: out.addr() as u64,
                draws,
                read_stride: stride_r4 as u64,
                write_stride: 0,
                pairs: pairs as u64,
                num_slots: self.num_slots as u32,
                bound: 4,
                blocks: blocks as u32,
                degree: u32::from(degree),
                mode: 1,
                pad: 0,
            };
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_cg_round");
            // SAFETY: all banks, metadata, trace buffers, and output are leased on `stream`.
            return Ok(unsafe { raw::cg_round(&raw const args, stream) });
        }

        // Round 5: bind linear W_4 -> swizzled W_5 (banks[1]), then spill-free materialize S_5 -> banks[0]+0.
        if round == self.first {
            let bind_w5 = CgBindArgs {
                src: bank0,
                dst: bank1,
                slot_map: 0,
                challenge: draw(step, first_round_draw + 4)?,
                src_stride: (2 * a) as u64,
                dst_stride: a as u64,
                num_slots: self.num_slots as u32,
                extra_count: 0,
                mode: 2,
                pad: 0,
            };
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_cg_bind");
            // SAFETY: bank0 (W_4) and bank1 (W_5) remain leased on `stream`.
            let status = unsafe { raw::cg_bind(&raw const bind_w5, stream) };
            if status != SUCCESS {
                return Ok(status);
            }
            let mut draws = [0u64; DECODED_ROUNDS];
            for (i, slot) in draws.iter_mut().enumerate() {
                *slot = draw(step, first_round_draw + i)?;
            }
            let tiles = a.div_ceil(32);
            let blocks = tiles.div_ceil(4).min(ROUND_BLOCKS);
            let args = CgRoundArgs {
                trace: self.trace(step, resident)?,
                slots_meta: meta_base,
                slot_filter: 0,
                read_s: 0,
                read_w: bank1,
                write_s: bank0,
                write_w: 0,
                partials,
                out: out.addr() as u64,
                draws,
                read_stride: a as u64,
                write_stride: a as u64,
                pairs: (a / 2) as u64,
                num_slots: self.num_slots as u32,
                bound: DECODED_ROUNDS as u32,
                blocks: blocks as u32,
                degree: u32::from(degree),
                mode: 2,
                pad: 0,
            };
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_cg_round");
            // SAFETY: all banks, metadata, trace buffers, and output are leased on `stream`.
            return Ok(unsafe { raw::cg_round(&raw const args, stream) });
        }

        // Rounds 6..log_t-1: coalesced bank fold with zero-weight skip.
        if round > self.first {
            let fold = cg_fold_banks(self.log_t, self.first, self.num_slots, round);
            let read_stride = 1_usize << (self.log_t - round + 1);
            let write_stride = 1_usize << (self.log_t - round);
            let pairs = write_stride >> 1;
            let blocks = pairs.div_ceil(THREADS).min(ROUND_BLOCKS);
            let mut draws = [0u64; DECODED_ROUNDS];
            draws[0] = draw(step, first_round_draw + round - 1)?;
            let args = CgRoundArgs {
                trace: self.trace(step, resident)?,
                slots_meta: meta_base,
                slot_filter: 0,
                read_s: field_addr(bank_addrs[fold.read_s_bank], fold.read_s_off),
                read_w: field_addr(bank_addrs[fold.read_w_bank], fold.read_w_off),
                write_s: field_addr(bank_addrs[fold.write_s_bank], fold.write_s_off),
                write_w: fold
                    .write_w_bank
                    .map_or(0, |(b, off)| field_addr(bank_addrs[b], off)),
                partials,
                out: out.addr() as u64,
                draws,
                read_stride: read_stride as u64,
                write_stride: write_stride as u64,
                pairs: pairs as u64,
                num_slots: self.num_slots as u32,
                bound: 1,
                blocks: blocks as u32,
                degree: u32::from(degree),
                mode: 4,
                pad: 0,
            };
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_cg_round");
            // SAFETY: disjoint ping-pong bank slices and output remain leased on `stream`.
            return Ok(unsafe { raw::cg_round(&raw const args, stream) });
        }

        Ok(SUCCESS)
    }

    pub(crate) fn enqueue_pre_terminal(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
    ) -> Result<Status, Failure> {
        if self.num_slots == 0 {
            return Ok(SUCCESS);
        }
        let (_, stream) = step.destination();
        let (s_bank_idx, s_off) = cg_final_s_bank(self.log_t, self.first, self.num_slots);
        let s_bank = field_addr(step.input(&self.banks[s_bank_idx])?.addr() as u64, s_off);
        let args = CgFinalizeArgs {
            slots_meta: step.input(&self.meta)?.addr() as u64,
            s_bank,
            final_sources: step.input(&self.final_sources)?.addr() as u64,
            endpoint: resident.endpoint,
            last_draw: draw(step, first_round_draw + self.log_t - 1)?,
            num_slots: self.num_slots as u32,
            write_words_mask: if resident.endpoint != 0 {
                self.skip_word_mask
            } else {
                0
            },
        };
        #[cfg(feature = "cuda")]
        crate::device::telemetry::called("bjg_router_cycles_cg_finalize");
        // SAFETY: final S bank, metadata, final_sources, and endpoint remain leased on `stream`.
        Ok(unsafe { raw::cg_finalize(&raw const args, stream) })
    }
}

impl HostedCycles {
    pub(crate) fn set_group_leader(&mut self) {
        self.is_group_leader = true;
    }

    pub fn wire_fields(&self) -> usize {
        self.geometry.wire_fields
    }

    pub(crate) fn is_straddle_load(&self) -> bool {
        self.geometry.straddle_load
    }

    pub(crate) fn bind_coefficient_draw(&self, draw_slot: usize) -> Result<(), Failure> {
        self.group.bind_member_draw(self.member_idx, draw_slot)
    }

    pub(crate) fn collect_inputs<'a>(&'a self, inputs: &mut Vec<&'a DeviceTable<F128>>) {
        inputs.push(&self.input);
        inputs.push(&self.fetched);
        inputs.push(&self.work);
        inputs.push(&self.cache);
        if self.is_group_leader {
            self.group.collect_inputs(inputs);
        }
    }

    pub(crate) fn pre_terminal_skip_words(&self) -> u32 {
        if self.is_group_leader {
            self.group.pre_terminal_skip_words()
        } else {
            0
        }
    }

    pub(crate) fn enqueue_pre_terminal(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
    ) -> Result<Status, Failure> {
        if self.is_group_leader {
            self.group
                .enqueue_pre_terminal(step, resident, first_round_draw)
        } else {
            Ok(SUCCESS)
        }
    }

    fn trace(&self, resident: RouterCyclesResident) -> Result<TraceArgs, Failure> {
        build_trace(
            resident,
            self.geometry.log_t,
            self.geometry.words,
            self.geometry.sheets,
            self.fetched.device().addr() as u64,
        )
    }

    /// Evaluates this member's initial sumcheck claim `z_link = q(0) + q(1)`
    /// directly on the device from `trace` (zero host witness materialization).
    /// In characteristic two, `rc_hosted_combine_kernel` stores
    /// `[q(0), q(0) + q(1) + leading, leading]` in `self.work[0..3]`, so
    /// `z_link = work[1] + work[2]`.
    pub(crate) fn compute_input_claim(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
    ) -> Result<F128, ScheduleError> {
        let log_t = self.geometry.log_t;
        let cycles = 1_usize << log_t;
        if trace.words().len() < self.geometry.words || trace.index().len() < cycles {
            return Err(shape_error());
        }
        let mut words = [0_u64; MAX_WORDS];
        for (slot, table) in words.iter_mut().zip(trace.words()) {
            *slot = table.device().addr() as u64;
        }
        let rows = if self.geometry.sheets != 0 {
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
            image: 0,
            image_bytes: 0,
            image_endpoints: 0,
            row_count: 0,
        };
        ctx.zero_table(&self.cache)?;
        let pairs = cycles >> 1;
        let blocks = pairs
            .div_ceil(THREADS)
            .max(self.geometry.columns.max(1))
            .min(ROUND_BLOCKS);
        let args = RoundArgs {
            trace: trace_args,
            input: self.input.device().addr() as u64,
            work: self.work.device().addr() as u64,
            // `coefficient` reads zero from `self.cache[0]`, so targeting `self.work[0..3]`
            // keeps `out[0..3]` strictly in-bounds and leaves `work[0..3]` unchanged.
            out: self.work.device().addr() as u64,
            coefficient: self.cache.device().addr() as u64,
            draws: [0; DECODED_ROUNDS],
            pairs: pairs as u64,
            columns: self.geometry.columns as u32,
            bound: 0,
            blocks: blocks as u32,
            degree: 2,
            relation: self.geometry.relation,
            skip_projected: 0,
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
            .chain([&self.input, &self.fetched, &self.work, &self.cache]);
        ctx.launch("bjg_router_cycles_hosted_claim", tables, |stream| {
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_hosted_round");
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
        coefficient_draw: usize,
        degree: u8,
    ) -> Result<Status, Failure> {
        if round >= self.geometry.log_t || degree < 2 {
            return Err(Failure::TableShape);
        }
        if round == 0 {
            self.group
                .bind_member_draw(self.member_idx, coefficient_draw)?;
        }
        let first = DECODED_ROUNDS.min(self.geometry.log_t - 1);
        let decoded_cutoff = if self.geometry.log_t <= DECODED_ROUNDS {
            first
        } else {
            4
        };
        if round < decoded_cutoff {
            let pairs = (1_usize << self.geometry.log_t) >> (round + 1);
            let blocks = pairs
                .div_ceil(THREADS)
                .max(self.geometry.columns.max(1))
                .min(ROUND_BLOCKS);
            let mut draws = [0; DECODED_ROUNDS];
            for (i, slot) in draws.iter_mut().take(round).enumerate() {
                *slot = draw(step, first_round_draw + i)?;
            }
            let skip_projected =
                u32::from(round == 3 && self.group.heavy_m_member == Some(self.member_idx));
            let (out, stream) = step.destination();
            let args = RoundArgs {
                trace: self.trace(resident)?,
                input: step.input(&self.input)?.addr() as u64,
                work: step.input(&self.work)?.addr() as u64,
                out: out.addr() as u64,
                coefficient: draw(step, coefficient_draw)?,
                draws,
                pairs: pairs as u64,
                columns: self.geometry.columns as u32,
                bound: round as u32,
                blocks: blocks as u32,
                degree: u32::from(degree),
                relation: self.geometry.relation,
                skip_projected,
            };
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_hosted_round");
            // SAFETY: the producer leases every table and the step owns this round's destination.
            let status = unsafe { raw::round(&raw const args, stream) };
            if status != SUCCESS {
                return Ok(status);
            }
        }
        if self.is_group_leader {
            return self
                .group
                .enqueue_group_round(step, resident, round, first_round_draw, degree);
        }
        Ok(SUCCESS)
    }

    pub(crate) fn enqueue_terminal(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<Status, Failure> {
        if len == 0
            || first
                .checked_add(len)
                .is_none_or(|end| end > self.geometry.wire_fields)
            || resident.endpoint == 0
        {
            return Err(Failure::TableShape);
        }
        let log_t = self.geometry.log_t;
        let (out, stream) = step.destination();
        let work = step.input(&self.work)?.addr() as u64;
        if first == 0 {
            let mut draws = [0; LOG_T_MAX as usize];
            for (i, slot) in draws.iter_mut().take(log_t).enumerate() {
                *slot = draw(step, first_round_draw + i)?;
            }
            let meta_base = step.input(&self.group.meta)?.addr() as u64;
            let gm = &self.group.members[self.member_idx];
            let args = EndpointArgs {
                trace: self.trace(resident)?,
                input: step.input(&self.input)?.addr() as u64,
                work,
                cache: step.input(&self.cache)?.addr() as u64,
                equality: field_addr(resident.endpoint, SCANNED_FIELDS),
                final_sources: step.input(&self.group.final_sources)?.addr() as u64,
                col_map: field_addr(meta_base, gm.col_map_off),
                ep_canon: field_addr(meta_base, gm.ep_canon_off),
                draws,
                log_t: log_t as u32,
                wire_fields: self.geometry.wire_fields as u32,
                cached: (self.geometry.cache_fields() - 1) as u32,
                columns: self.geometry.columns as u32,
                relation: self.geometry.relation,
                pad: 0,
            };
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_router_cycles_hosted_endpoints");
            // SAFETY: expanded rows, CycleGroup final_sources, and native split eq remain leased.
            let status = unsafe { raw::endpoints(&raw const args, stream) };
            if status != SUCCESS {
                return Ok(status);
            }
        }
        let args = CopyArgs {
            work,
            out: out.addr() as u64,
            count: len as u32,
            first: first as u32,
            offset: offset as u32,
            total: (self.geometry.wire_fields + self.geometry.cache_fields() - 1) as u32,
        };
        #[cfg(feature = "cuda")]
        crate::device::telemetry::called("bjg_router_cycles_hosted_copy");
        // SAFETY: the prior endpoint launches filled the receipt table and the schedule owns the destination.
        Ok(unsafe { raw::copy(&raw const args, stream) })
    }

    pub(crate) fn terminal(
        &self,
        coefficient: F128,
        wire: &[F128],
    ) -> Result<DeviceMemberTerminal, ScheduleError> {
        if wire.len() != self.geometry.wire_fields {
            return Err(shape_error());
        }
        let cache = tracing::info_span!("cuda.router_cycles.hosted_d2h")
            .in_scope(|| self.cache.to_host())?;
        // The host checks the extra load `Inc` against memory before publishing
        // the non-aliased cells to `straddle::output`.
        let output_len = wire
            .len()
            .checked_sub(usize::from(self.geometry.straddle_load))
            .ok_or_else(shape_error)?;
        let completion = if self.geometry.wire_completion {
            DeviceCompletion::Wire
        } else {
            DeviceCompletion::NativeCycles {
                coverage: cache.get(1..).ok_or_else(shape_error)?.to_vec(),
            }
        };
        Ok(DeviceMemberTerminal {
            coefficient,
            final_claim: *cache.first().ok_or_else(shape_error)?,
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
    use super::{
        CgBindArgs, CgFinalizeArgs, CgRoundArgs, CgScatterArgs, CopyArgs, EndpointArgs, Handle,
        RoundArgs, Status,
    };

    extern "C" {
        #[link_name = "bjg_router_cycles_hosted_round"]
        pub(super) fn round(args: *const RoundArgs, stream: Handle) -> Status;
        #[link_name = "bjg_router_cycles_cg_scatter"]
        pub(super) fn cg_scatter(args: *const CgScatterArgs, stream: Handle) -> Status;
        #[link_name = "bjg_router_cycles_cg_bind"]
        pub(super) fn cg_bind(args: *const CgBindArgs, stream: Handle) -> Status;
        #[link_name = "bjg_router_cycles_cg_round"]
        pub(super) fn cg_round(args: *const CgRoundArgs, stream: Handle) -> Status;
        #[link_name = "bjg_router_cycles_cg_finalize"]
        pub(super) fn cg_finalize(args: *const CgFinalizeArgs, stream: Handle) -> Status;
        #[link_name = "bjg_router_cycles_hosted_endpoints"]
        pub(super) fn endpoints(args: *const EndpointArgs, stream: Handle) -> Status;
        #[link_name = "bjg_router_cycles_hosted_copy"]
        pub(super) fn copy(args: *const CopyArgs, stream: Handle) -> Status;
    }
}

#[cfg(not(feature = "cuda"))]
mod raw {
    use super::{
        CgBindArgs, CgFinalizeArgs, CgRoundArgs, CgScatterArgs, CopyArgs, EndpointArgs, Handle,
        RoundArgs, Status,
    };

    pub(super) unsafe fn round(_: *const RoundArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
    pub(super) unsafe fn cg_scatter(_: *const CgScatterArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
    pub(super) unsafe fn cg_bind(_: *const CgBindArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
    pub(super) unsafe fn cg_round(_: *const CgRoundArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
    pub(super) unsafe fn cg_finalize(_: *const CgFinalizeArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
    pub(super) unsafe fn endpoints(_: *const EndpointArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
    pub(super) unsafe fn copy(_: *const CopyArgs, _: Handle) -> Status {
        crate::device::ffi::unlinked()
    }
}
