//! Degree-2 quadratic straddle and port cycle links sharing the factored
//! split-equality weight representation in `router_cycles/hosted.cuh`.

use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::{
    BitLinearMap, BytecodeRow, Chunk, Configuration, Layout, LOG_T_MAX, SHEET_COLUMNS,
};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::bitz::bridge::sources::{Fetched, NativeKind};
use binary_jolt_prover::stages::hosted::device::{CycleWeightOpening, RankedCall, RankedLink};
use binary_jolt_verifier::claims::router_cycle::ports::{
    FlagLink, LinkOutput, LinkSource, LinkTerm, PortRegister,
};
use binary_jolt_verifier::stages::router::cycles::straddle::LinkDraws;
use jolt_field::{One, Zero, F128};
use rayon::prelude::*;
use std::borrow::Cow;

use super::super::{
    equality, equality_fields, packed, shape_error, Geometry, HostedCyclesCapacity,
    HostedCyclesProgram, Relation,
};
use super::{
    bucket_count, bucket_fields, buckets, descriptor, narrow, Builder, RankSource, Source,
    BUCKETED, CONST_ONE, EMBED, FILL, LANES, LIFT, META_FIELDS, SOURCE_ENDPOINT, STRADDLE_ADDRESS,
    STRADDLE_CODE, UNIT_WEIGHTS,
};
use crate::device::schedule::ScheduleError;

const MAX_FLAVOURS: usize = 4;
const SHARED_RANK: u32 = 1 << 11;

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
        + records.div_ceil(LANES)
        + equality_fields(records.ilog2() as usize)
        + weight_descriptors * (1 + flavours)
        + 2 * columns
        + wire_fields
        + extra_fields;
    let input_fields = factored_fields;
    let _ = narrow(input_fields)?;
    Ok(HostedCyclesCapacity {
        columns,
        input_fields,
        wire_fields,
        resident_wire_fields: 0,
    })
}

fn pack_factored_records(
    image: &mut Builder<'_>,
    cycles: usize,
    point: &[F128],
    calls: &[RankedCall],
    flavours: usize,
    placed: Option<(Family, usize)>,
) -> Result<(u32, u32, F128), ScheduleError> {
    let (indices, flags, ranks) = if let Some((family, n)) = placed {
        let stride = n.next_multiple_of(LANES);
        let at = image.reserve_map(RankSource::Calls(family as usize), stride * 2)?;
        (at, 0, narrow(at as usize + stride / LANES)?)
    } else {
        let fields = calls.len().div_ceil(LANES);
        let mut indices = vec![F128::zero(); fields];
        let mut ranks = vec![F128::zero(); fields];
        indices
            .par_iter_mut()
            .zip_eq(ranks.par_iter_mut())
            .zip_eq(calls.par_chunks(LANES))
            .enumerate()
            .with_min_len(FILL)
            .try_for_each(|(field, ((indices, ranks), chunk))| {
                // The first call in each field also checks the previous field's last cycle.
                let mut previous = calls[(field * LANES).saturating_sub(1)].cycle;
                let mut packed_cycles = 0;
                let mut packed_ranks = 0;
                for (lane, call) in chunk.iter().enumerate() {
                    if call.cycle < previous
                        || call.cycle as usize >= cycles
                        || call.rank as usize >= 1 << point.len()
                        || call.rank >> 30 != 0
                        || usize::from(call.flavour) >= flavours
                    {
                        return Err(shape_error());
                    }
                    previous = call.cycle;
                    packed_cycles |= u128::from(call.cycle) << (32 * lane);
                    let rank = call.rank | (u32::from(call.flavour) << 30);
                    packed_ranks |= u128::from(rank) << (32 * lane);
                }
                *indices = F128::from_raw(packed_cycles);
                *ranks = F128::from_raw(packed_ranks);
                Ok(())
            })?;
        let indices = narrow(image.push(Source::Fields(indices.into())))?;
        let offsets = buckets(bucket_count(cycles, calls.len()), |first| {
            calls.partition_point(|entry| (entry.cycle as usize) < first)
        });
        let flags = if offsets.is_empty() { 0 } else { BUCKETED };
        let _ = image.push(Source::Fields(offsets.into()));
        let ranks = narrow(image.push(Source::Fields(ranks.into())))?;
        (indices, flags, ranks)
    };
    let low = point.len() / 2;
    let eq = image.push(Source::Fields(equality(&point[..low]).into()));
    let _ = image.push(Source::Fields(equality(&point[low..]).into()));
    let meta = packed(low as u64 | (u64::from(ranks) << 32), eq as u64);
    Ok((indices, flags, meta))
}

fn push_factored_weight(
    image: &mut Builder<'_>,
    calls_len: usize,
    indices: u32,
    flags: u32,
    meta: F128,
    coeffs: &[F128],
) -> Result<F128, ScheduleError> {
    let mut fields = Vec::with_capacity(1 + coeffs.len());
    fields.push(meta);
    fields.extend_from_slice(coeffs);
    let at = image.push(Source::Fields(fields.into()));
    Builder::weighted(calls_len, indices, at, flags)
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

fn pack_straddle_address(image: &mut Builder<'_>, layout: &Layout) -> Result<F128, ScheduleError> {
    let [pos, _] = layout.pos_ra();
    if pos.bits() != 3 {
        return Err(shape_error());
    }
    let ram = layout.ram_ra();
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
    Ok(descriptor(STRADDLE_ADDRESS | LIFT, 0, offset))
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

struct LinkSpec<'a, 'b> {
    log_t: usize,
    bytecode: &'a [BytecodeRow],
    r_bit: &'b [F128],
    point: &'b [F128],
    flavours: usize,
    calls: &'b [RankedCall],
    placed: Option<(Family, usize, usize)>,
    codes: Option<&'a [F128]>,
    terms: &'b [LinkTerm],
    outputs: &'b [LinkOutput],
    straddle_layout: Option<&'b Layout>,
    relation: Relation,
}

/// Groups verifier `LinkTerm`s by distinct source so each distinct source gets
/// one quadratic column paired with a per-flavour factored weight vector.
fn compile_link_terms<'a>(
    spec: LinkSpec<'a, '_>,
) -> Result<HostedCyclesProgram<'a>, ScheduleError> {
    let LinkSpec {
        log_t,
        bytecode,
        r_bit,
        point,
        flavours,
        calls,
        placed,
        terms,
        outputs,
        straddle_layout,
        codes,
        relation,
    } = spec;
    if point.len() > LOG_T_MAX as usize || r_bit.len() != 6 || bytecode.is_empty() {
        return Err(shape_error());
    }
    let cycles = 1_usize << log_t;
    let records = 1_usize << point.len();
    if !(1..=MAX_FLAVOURS).contains(&flavours) || calls.len() > records {
        return Err(shape_error());
    }

    let weights: [F128; 64] = equality(r_bit).try_into().map_err(|_| shape_error())?;
    let lift = BitLinearMap::new(&weights).tables().as_flattened().to_vec();
    let mut image = Builder::new(cycles, lift, bytecode.len());
    let straddle_cells = match straddle_layout {
        Some(layout) => Some((
            pack_straddle_codes(&mut image, layout.configuration(), bytecode, codes),
            pack_straddle_address(&mut image, layout)?,
        )),
        None => None,
    };
    let live = if let Some((_, ranks, live)) = placed {
        if !calls.is_empty() || live > ranks || ranks > records || ranks > cycles || flavours != 1 {
            return Err(shape_error());
        }
        live
    } else {
        calls.len()
    };
    let (indices, flags, meta) = pack_factored_records(
        &mut image,
        cycles,
        point,
        calls,
        flavours,
        placed.map(|(family, n, _)| (family, n)),
    )?;

    // Preserve first-appearance order of distinct sources and sum coefficients per flavour.
    let mut grouped: Vec<(Option<LinkSource>, Vec<F128>)> = Vec::new();
    for term in terms {
        if term.weight >= flavours {
            return Err(shape_error());
        }
        if let Some((_, coeffs)) = grouped.iter_mut().find(|(src, _)| *src == term.source) {
            coeffs[term.weight] += term.coefficient;
        } else {
            let mut coeffs = vec![F128::zero(); flavours];
            coeffs[term.weight] = term.coefficient;
            grouped.push((term.source, coeffs));
        }
    }
    if grouped.is_empty() {
        return Err(shape_error());
    }

    let mut projections = Vec::with_capacity(2 * grouped.len());
    let mut source_slots: Vec<(Option<LinkSource>, u32)> = Vec::with_capacity(grouped.len());
    for (source, coeffs) in &grouped {
        let slot = narrow(projections.len())?;
        source_slots.push((*source, slot));
        projections.push(link_source_descriptor(&mut image, *source, straddle_cells)?);
        projections.push(push_factored_weight(
            &mut image,
            live,
            indices,
            if flavours == 1 {
                flags | SHARED_RANK
            } else {
                flags
            },
            meta,
            coeffs,
        )?);
    }

    let mut endpoints = Vec::with_capacity(outputs.len());
    for &output in outputs {
        let desc = match output {
            // The unscaled rank column survives even a zero link challenge.
            LinkOutput::Weight(0) if flavours == 1 => image.weight_endpoint(
                CycleWeightOpening {
                    column: 0,
                    inverse: F128::one(),
                },
                grouped.len(),
            )?,
            LinkOutput::Weight(slot) if slot < flavours => {
                let mut unit = vec![F128::zero(); flavours];
                unit[slot] = F128::one();
                push_factored_weight(&mut image, live, indices, flags, meta, &unit)?
            }
            // Flag links use `Weight(flavours)` for `count_P(r_3) = Σ_{g live} eq(r_3, σ(g))`.
            LinkOutput::Weight(slot) if slot == flavours => {
                descriptor(UNIT_WEIGHTS, narrow(live)?, u64::from(indices))
            }
            LinkOutput::Weight(_) => return Err(shape_error()),
            LinkOutput::Source(source) => {
                if let Some(&(_, slot)) = source_slots.iter().find(|(s, _)| *s == Some(source)) {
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
        columns: grouped.len(),
        before_last: wire_fields,
        wire_fields,
        coverage: 0,
        words: image.words,
        sheets: image.sheets,
        relation,
        wire_completion: true,
    };
    let mut image = image.finish(projections, endpoints, wire_fields);
    image.link_sources = source_slots;
    Ok(HostedCyclesProgram {
        image,
        bytecode,
        geometry,
    })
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
    pub(crate) fn from_ranked_link(
        log_t: usize,
        (layout, bytecode): (&Layout, &'a [BytecodeRow]),
        r_bit: &[F128],
        group: &RankedLink,
        codes: Option<&'a [F128]>,
    ) -> Result<Self, ScheduleError> {
        compile_link_terms(LinkSpec {
            log_t,
            bytecode,
            r_bit,
            point: &group.point,
            flavours: group.flavours,
            calls: &group.calls,
            placed: group
                .placed
                .map(|(ranks, live)| {
                    group
                        .straddle
                        .map(|family| (family, ranks, live))
                        .ok_or_else(shape_error)
                })
                .transpose()?,
            terms: &group.terms,
            outputs: &group.outputs,
            straddle_layout: group.straddle.map(|_| layout),
            codes,
            relation: if group.straddle.is_some() {
                Relation::Straddle
            } else {
                Relation::PortLink
            },
        })
    }
}

// keep: (e) a descending cycle between packed fields or an invalid rank must reject the link
#[test]
fn reject_invalid_ranked_link() {
    let accepts = |calls: &[RankedCall]| {
        let mut image = Builder::new(8, Vec::new(), 1);
        pack_factored_records(&mut image, 8, &[F128::zero(); 3], calls, 1, None).is_ok()
    };
    let mut calls = [RankedCall {
        cycle: 3,
        rank: 0,
        flavour: 0,
    }; 5];
    assert!(accepts(&calls));
    calls[4].cycle = 2;
    assert!(!accepts(&calls));
    calls[4].cycle = 4;
    calls[4].rank = 8;
    assert!(!accepts(&calls));
}
