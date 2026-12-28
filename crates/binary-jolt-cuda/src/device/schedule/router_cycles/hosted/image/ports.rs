//! Degree-2 quadratic straddle and port cycle links sharing the grouped sparse
//! weight representation in `router_cycles/hosted.cuh`.

use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::{
    BitLinearMap, BytecodeRow, Chunk, Configuration, Layout, LOG_T_MAX, SHEET_COLUMNS,
};
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::bitz::bridge::sources::{Fetched, NativeKind};
use binary_jolt_prover::stages::hosted::device::{CycleWeightOpening, LinkGroup};
use binary_jolt_verifier::claims::router_cycle::ports::{
    FlagLink, LinkOutput, LinkSource, PortRegister,
};
use binary_jolt_verifier::stages::router::cycles::straddle::LinkDraws;
use jolt_field::{Field, One, Zero, F128};
use rayon::prelude::*;
use std::borrow::Cow;

use super::super::{
    equality, equality_fields, shape_error, Geometry, HostedCyclesCapacity, HostedCyclesProgram,
    Relation,
};
use super::{
    bucket_count, bucket_fields, buckets, descriptor, narrow, Builder, CycleList, Source, BUCKETED,
    CONST_ONE, EMBED, LANES, LIFT, META_FIELDS, SOURCE_ENDPOINT, STRADDLE_ADDRESS, STRADDLE_CODE,
};
use crate::device::schedule::ScheduleError;

const PER_FIELD: usize = 64;
const MAX_FLAVOURS: usize = 4;
const PARALLEL_ENTRIES: usize = 4096;

fn factored_record_fields(
    log_t: usize,
    records: usize,
    flavours: usize,
    columns: usize,
    wire_fields: usize,
    extra_fields: usize,
) -> Result<HostedCyclesCapacity, ScheduleError> {
    if !(1..=LOG_T_MAX as usize).contains(&log_t)
        || !records.is_power_of_two()
        || records > 1 << log_t
        || !(1..=MAX_FLAVOURS).contains(&flavours)
        || columns == 0
        || wire_fields == 0
    {
        return Err(shape_error());
    }
    let bucket_fields = bucket_fields(1 << log_t, records);
    let weight_descriptors = columns + flavours;
    let factored_fields = META_FIELDS
        + 8 * 256
        + records.div_ceil(LANES)
        + bucket_fields
        + records.div_ceil(PER_FIELD)
        + equality_fields(records.ilog2() as usize)
        + weight_descriptors * (1 + flavours)
        + 2 * columns
        + wire_fields
        + extra_fields;
    let per_sparse_support = records.div_ceil(LANES) + bucket_fields;
    let grouped_sparse_fields = META_FIELDS
        + 8 * 256
        + extra_fields
        + columns
            .checked_mul(records + per_sparse_support)
            .ok_or_else(shape_error)?
        + (flavours + 1)
            .checked_mul(per_sparse_support)
            .ok_or_else(shape_error)?
        + 2 * records
        + 2 * columns
        + wire_fields;
    let input_fields = factored_fields.max(grouped_sparse_fields);
    let _ = narrow(input_fields)?;
    Ok(HostedCyclesCapacity {
        columns,
        input_fields,
        wire_fields,
        resident_wire_fields: 0,
    })
}

impl HostedCyclesProgram<'_> {
    pub(crate) fn straddle_codes(
        configuration: Configuration,
        bytecode: &[BytecodeRow],
    ) -> Vec<F128> {
        bytecode
            .chunks(16)
            .map(|chunk| {
                let mut raw = [0_u8; 16];
                for (byte, row) in raw.iter_mut().zip(chunk) {
                    *byte = row
                        .variant
                        .and_then(|variant| variant.line_for(configuration).access)
                        .and_then(|access| access.kind)
                        .and_then(kind_code)
                        .unwrap_or(0);
                }
                F128::from_raw(u128::from_le_bytes(raw))
            })
            .collect()
    }
}

fn pack_straddle_codes<'a>(
    image: &mut Builder<'a>,
    configuration: Configuration,
    bytecode: &[BytecodeRow],
    prepared: Option<&'a [F128]>,
) -> F128 {
    let fields = match prepared {
        Some(fields) => Cow::Borrowed(fields),
        None => Cow::Owned(HostedCyclesProgram::straddle_codes(configuration, bytecode)),
    };
    let offset = image.push(Source::Fields(fields)) as u64;
    descriptor(STRADDLE_CODE, 0, offset)
}

fn pack_chunk(image: &mut Builder<'_>, chunk: Chunk) -> Result<u32, ScheduleError> {
    let bits = u32::from(chunk.bits());
    let start = usize::from(chunk.start());
    let indicators = chunk.indicators();
    if bits == 0 || bits > 6 || (start % SHEET_COLUMNS) + indicators > SHEET_COLUMNS {
        return Err(shape_error());
    }
    image.sheets = image
        .sheets
        .max((start + indicators - 1) / SHEET_COLUMNS + 1);
    Ok(u32::from(chunk.start()) | (bits << 16))
}

fn pack_straddle_address(
    image: &mut Builder<'_>,
    layout: &Layout,
) -> Result<(F128, Vec<u32>), ScheduleError> {
    let [pos, _] = layout.pos_ra();
    if pos.bits() != 3 {
        return Err(shape_error());
    }
    let ram = layout.ram_ra();
    let in_sheet0 = |chunk: Chunk| usize::from(chunk.start()) + chunk.indicators() <= SHEET_COLUMNS;
    let all_sheet0 = in_sheet0(pos) && ram.iter().copied().all(in_sheet0);
    let mut words = Vec::with_capacity(2 + ram.len());
    words.push(pack_chunk(image, pos)?);
    words.push(narrow(ram.len())?);
    for &chunk in ram {
        words.push(pack_chunk(image, chunk)?);
    }
    let fields: Vec<F128> = words
        .chunks(4)
        .map(|chunk| {
            let mut raw = 0_u128;
            for (i, &w) in chunk.iter().enumerate() {
                raw |= u128::from(w) << (32 * i);
            }
            F128::from_raw(raw)
        })
        .collect();
    let offset = image.push(Source::Fields(fields.into())) as u64;
    Ok((
        descriptor(STRADDLE_ADDRESS | LIFT, u32::from(all_sheet0), offset),
        words,
    ))
}

fn link_source_descriptor(
    image: &mut Builder<'_>,
    source: Option<LinkSource>,
    straddle_cells: Option<(F128, F128)>,
) -> Result<F128, ScheduleError> {
    match source {
        None => Ok(descriptor(CONST_ONE | EMBED, 0, 0)),
        Some(LinkSource::Register(PortRegister::Rs1)) => {
            image.native(NativeKind::Word(TraceLayout::rs1_value()), LIFT)
        }
        Some(LinkSource::Register(PortRegister::Rs2)) => {
            image.native(NativeKind::Word(TraceLayout::rs2_value()), LIFT)
        }
        Some(LinkSource::Register(PortRegister::RdPre)) => {
            image.native(NativeKind::Word(TraceLayout::rd_pre_value()), LIFT)
        }
        Some(LinkSource::Inc) => image.native(NativeKind::Word(TraceLayout::inc_word()), LIFT),
        Some(LinkSource::Advice) => image.native(NativeKind::Fetched(Fetched::Advice), EMBED),
        Some(LinkSource::Imm) => image.native(NativeKind::Fetched(Fetched::Imm), LIFT),
        Some(LinkSource::Code) => straddle_cells.map(|(code, _)| code).ok_or_else(shape_error),
        Some(LinkSource::Address) => straddle_cells.map(|(_, addr)| addr).ok_or_else(shape_error),
    }
}

impl HostedCyclesCapacity {
    /// Arena capacity for one occupied Zicclsm straddle link member.
    pub fn straddle(
        log_t: usize,
        bytecode_rows: usize,
        records: usize,
        _family: Family,
        first: bool,
        ram_chunks: usize,
    ) -> Result<Self, ScheduleError> {
        if bytecode_rows == 0 {
            return Err(shape_error());
        }
        let columns = 2;
        let wire_fields = LinkDraws::output_slots(first).len();
        let extra = bytecode_rows.div_ceil(16) + (2 + ram_chunks).div_ceil(4);
        factored_record_fields(log_t, records, 1, columns, wire_fields, extra)
    }

    /// Arena capacity for one occupied advice port flag link member (`LinkCycle_P`).
    pub fn port_flag(
        log_t: usize,
        bytecode_rows: usize,
        records: usize,
        link: &FlagLink,
    ) -> Result<Self, ScheduleError> {
        if bytecode_rows == 0 {
            return Err(shape_error());
        }
        let columns = link.registers().len() + 4;
        let wire_fields = link.output_slots().len();
        factored_record_fields(log_t, records, link.flavours.len(), columns, wire_fields, 0)
    }
}

impl<'a> HostedCyclesProgram<'a> {
    /// Compiles an attached `LinkGroup` (port flag, port class, or straddle link)
    /// into a quadratic hosted program using the group's sparse cycle supports.
    pub(crate) fn from_link_group(
        log_t: usize,
        (layout, bytecode): (&Layout, &'a [BytecodeRow]),
        r_bit: &[F128],
        group: &'a LinkGroup,
        codes: Option<&'a [F128]>,
    ) -> Result<Self, ScheduleError> {
        if !(1..=LOG_T_MAX as usize).contains(&log_t) || r_bit.len() != 6 || bytecode.is_empty() {
            return Err(shape_error());
        }
        let cycles = 1_usize << log_t;
        let weights: [F128; 64] = equality(r_bit).try_into().map_err(|_| shape_error())?;
        let lift = BitLinearMap::new(&weights).tables().as_flattened().to_vec();
        let mut image = Builder::new(cycles, lift, bytecode.len());
        let needs_straddle = group.straddle.is_some()
            || group
                .terms
                .iter()
                .any(|t| matches!(t.source, Some(LinkSource::Code | LinkSource::Address)))
            || group.outputs.iter().any(|o| {
                matches!(
                    o,
                    LinkOutput::Source(LinkSource::Code | LinkSource::Address)
                )
            });
        let (straddle_cells, straddle_layout) = if needs_straddle {
            let code = pack_straddle_codes(&mut image, layout.configuration(), bytecode, codes);
            let (addr, spec) = pack_straddle_address(&mut image, layout)?;
            (Some((code, addr)), Some((layout.configuration(), spec)))
        } else {
            (None, None)
        };

        let push_support = |image: &mut Builder<'a>,
                            support_idx: usize,
                            scale: F128|
         -> Result<F128, ScheduleError> {
            let support = group.weights.get(support_idx).ok_or_else(shape_error)?;
            let indices = CycleList::new(support.segments().map(|(idx, _)| idx));
            let len = indices.len;
            let _ = narrow(len)?;
            let (cycles_at, flags) = image.sorted_indices(indices)?;
            let values_at = image.len;
            for (_, vals) in support.segments() {
                let source = if scale == F128::one() {
                    Source::Fields(vals.into())
                } else {
                    Source::Scaled(vals, scale)
                };
                let _ = image.push(source);
            }
            Builder::weighted(len, cycles_at, values_at, flags)
        };

        // Cache packed cycle indices and buckets per distinct sorted support-index set.
        let mut merged_cache: Vec<(Vec<usize>, Vec<u32>, u32, u32)> = Vec::new();
        let pack_cycles =
            |image: &mut Builder<'a>, cycles: &[u32]| -> Result<(u32, u32), ScheduleError> {
                let len = cycles.len();
                let _ = narrow(len)?;
                let pack_chunk = |chunk: &[u32]| {
                    F128::from_raw(
                        chunk
                            .iter()
                            .enumerate()
                            .fold(0_u128, |acc, (i, &c)| acc | (u128::from(c) << (32 * i))),
                    )
                };
                let packed_indices: Vec<F128> = if len >= PARALLEL_ENTRIES {
                    cycles.par_chunks(LANES).map(pack_chunk).collect()
                } else {
                    cycles.chunks(LANES).map(pack_chunk).collect()
                };
                let cycles_at = narrow(image.push(Source::Fields(packed_indices.into())))?;
                let offsets = buckets(bucket_count(image.cycles, len), cycles, |&cycle| {
                    cycle as usize
                });
                let flags = if offsets.is_empty() { 0 } else { BUCKETED };
                let _ = image.push(Source::Fields(offsets.into()));
                Ok((cycles_at, flags))
            };

        // Preserve the source slot even if every term in it cancels.
        let mut distinct_sources: Vec<Option<LinkSource>> = Vec::new();
        for term in &group.terms {
            if !distinct_sources.contains(&term.source) {
                distinct_sources.push(term.source);
            }
        }
        if distinct_sources.is_empty() {
            return Err(shape_error());
        }

        let mut projections = Vec::with_capacity(2 * distinct_sources.len());
        let mut source_slots: Vec<(Option<LinkSource>, u32)> =
            Vec::with_capacity(distinct_sources.len());
        let mut single_weight_slots: Vec<(usize, usize, F128)> = Vec::new();
        for source in distinct_sources {
            let mut active_terms: Vec<(usize, F128)> = Vec::new();
            for term in group.terms.iter().filter(|t| t.source == source) {
                if term.coefficient == F128::zero() {
                    continue;
                }
                if term.weight >= group.weights.len() {
                    return Err(shape_error());
                }
                if let Some((_, coeff)) = active_terms
                    .iter_mut()
                    .find(|(weight, _)| *weight == term.weight)
                {
                    *coeff += term.coefficient;
                } else {
                    active_terms.push((term.weight, term.coefficient));
                }
            }
            active_terms.retain(|&(_, coeff)| coeff != F128::zero());
            active_terms.sort_unstable_by_key(|&(support_idx, _)| support_idx);
            let column = projections.len() / 2;
            let slot = narrow(projections.len())?;
            source_slots.push((source, slot));
            projections.push(link_source_descriptor(&mut image, source, straddle_cells)?);
            let weight_desc = match active_terms.as_slice() {
                [] => Builder::weighted(0, narrow(image.len)?, image.len, 0)?,
                [(support_idx, coeff)] => {
                    if let Some(inverse) = coeff.inverse() {
                        single_weight_slots.push((*support_idx, column, inverse));
                    }
                    push_support(&mut image, *support_idx, *coeff)?
                }
                terms => {
                    let key: Vec<usize> = terms.iter().map(|&(idx, _)| idx).collect();
                    let cache_pos = if let Some(pos) =
                        merged_cache.iter().position(|(cached, ..)| *cached == key)
                    {
                        pos
                    } else {
                        let supports: Vec<&CycleSupport> = key
                            .iter()
                            .map(|&idx| group.weights.get(idx).ok_or_else(shape_error))
                            .collect::<Result<_, _>>()?;
                        let cycles = union_support_cycles(&supports);
                        let (cycles_at, flags) = pack_cycles(&mut image, &cycles)?;
                        merged_cache.push((key, cycles, cycles_at, flags));
                        merged_cache.len() - 1
                    };
                    let (_, ref cycles, cycles_at, flags) = merged_cache[cache_pos];
                    let mut vals = vec![F128::zero(); cycles.len()];
                    for &(support_idx, coeff) in terms {
                        let support = group.weights.get(support_idx).ok_or_else(shape_error)?;
                        accumulate_support_into(cycles, &mut vals, support, coeff);
                    }
                    let values_at = image.push(Source::Fields(vals.into()));
                    Builder::weighted(cycles.len(), cycles_at, values_at, flags)?
                }
            };
            projections.push(weight_desc);
        }
        let columns = projections.len() / 2;

        let mut endpoints = Vec::with_capacity(group.outputs.len());
        for &output in &group.outputs {
            let desc = match output {
                LinkOutput::Weight(slot) => {
                    let support = group.weights.get(slot).ok_or_else(shape_error)?;
                    let nonempty = support.segments().any(|(_, vals)| !vals.is_empty());
                    if let Some(&(_, column, inverse)) = nonempty
                        .then(|| single_weight_slots.iter().find(|(idx, _, _)| *idx == slot))
                        .flatten()
                    {
                        image.weight_endpoint(CycleWeightOpening { column, inverse }, columns)?
                    } else {
                        push_support(&mut image, slot, F128::one())?
                    }
                }
                LinkOutput::Source(source) => {
                    if let Some(&(_, slot)) = source_slots.iter().find(|(s, _)| *s == Some(source))
                    {
                        descriptor(SOURCE_ENDPOINT, slot, 0)
                    } else {
                        link_source_descriptor(&mut image, Some(source), straddle_cells)?
                    }
                }
            };
            endpoints.push(desc);
        }
        let wire_fields = endpoints.len();
        let geometry = Geometry {
            log_t,
            columns,
            before_last: wire_fields,
            wire_fields,
            coverage: 0,
            words: image.words,
            sheets: image.sheets,
            relation: Relation::Link,
            wire_completion: true,
            straddle_load: false,
        };
        let image = image.finish(projections, endpoints, wire_fields);
        let r_bit: [F128; 6] = r_bit.try_into().map_err(|_| shape_error())?;
        Ok(Self {
            image,
            bytecode,
            geometry,
            r_bit: Some(r_bit),
            straddle_layout,
        })
    }
}

fn union_support_cycles(supports: &[&CycleSupport]) -> Vec<u32> {
    let mut union: Vec<u32> = Vec::new();
    for support in supports {
        let right_len: usize = support.segments().map(|(c, _)| c.len()).sum();
        if right_len == 0 {
            continue;
        }
        if union.is_empty() {
            union.reserve(right_len);
            for (r_cycles, _) in support.segments() {
                union.extend_from_slice(r_cycles);
            }
            continue;
        }
        let mut next = Vec::with_capacity(union.len() + right_len);
        let mut li = 0_usize;
        for (r_cycles, _) in support.segments() {
            for &rc in r_cycles {
                while li < union.len() && union[li] < rc {
                    next.push(union[li]);
                    li += 1;
                }
                if li < union.len() && union[li] == rc {
                    li += 1;
                }
                next.push(rc);
            }
        }
        next.extend_from_slice(&union[li..]);
        union = next;
    }
    union
}

fn accumulate_support_into(
    union_cycles: &[u32],
    vals: &mut [F128],
    support: &CycleSupport,
    scale: F128,
) {
    let mut pos = 0_usize;
    for (r_cycles, r_vals) in support.segments() {
        for (&rc, &raw_v) in r_cycles.iter().zip(r_vals) {
            while pos < union_cycles.len() && union_cycles[pos] < rc {
                pos += 1;
            }
            if pos < union_cycles.len() && union_cycles[pos] == rc {
                vals[pos] += scale * raw_v;
                pos += 1;
            }
        }
    }
}
