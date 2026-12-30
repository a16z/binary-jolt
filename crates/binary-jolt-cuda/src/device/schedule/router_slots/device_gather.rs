//! Device-side prefix bit-sum gather for `router.slots` over device-resident
//! native trace columns (`bjg_gather_prefix_bit_sums`), writing directly into
//! `fields_dev` without downloading per-record native source words to the host.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

use binary_jolt_arith::{Bytecode, Layout, Variant};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::stages::hosted::device::DevicePrefixGatherSpec;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::claims::{SourceId, SourceShape};
use binary_jolt_verifier::bitz::bridge::weights::{OmegaTensor, TableBits};
use binary_jolt_verifier::points::{eq_index, equality_table};
use jolt_field::{One, Zero, F128};

use crate::device::ffi::bjg_gather_prefix_bit_sums;
use crate::device::schedule::ScheduleError;
use crate::device::{whir, DeviceTable, ExpandedTrace, ProofContext};

pub(crate) const DEVICE_GATHER_TILE: usize = 1 << 15;
const WORD_LEN: usize = u64::BITS as usize;
const FAULT_WORDS: usize = 2;

const KIND_WORD: u32 = 0;
const KIND_BIT: u32 = 1;
const KIND_AFFINE_WORD_XOR: u32 = 2;
const KIND_POSITION: u32 = 4;
const KIND_FETCHED: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy)]
struct GatherPrefixBitSumsArgs {
    record_cycles: *const u32,
    record_weights: *const c_void,
    words_a: *const u64,
    words_b: *const u64,
    index: *const u32,
    bits: *const u64,
    fetched_lut: *const u64,
    fetched_valid: *const u64,
    out: *mut c_void,
    fault: *mut u32,
    count: u32,
    cycles: u32,
    sheets: u32,
    bytecode_len: u32,
    kind: u32,
    is_scalar: u32,
    param0: u32,
    param1: u32,
    param2: u32,
    pad: u32,
}

const _: () = assert!(size_of::<GatherPrefixBitSumsArgs>() == 120);

/// Number of `u64` scratch words needed for tiled device prefix bit-sum gathers.
pub(crate) fn gather_scratch_words(bytecode_rows: usize) -> usize {
    let lut_words = bytecode_rows.max(1);
    let valid_words = bytecode_rows.div_ceil(WORD_LEN).max(1);
    DEVICE_GATHER_TILE / 2 + DEVICE_GATHER_TILE * 2 + FAULT_WORDS + lut_words + valid_words
}

/// Borrowed device trace and scratch buffers for accumulating native prefix
/// gather tables directly into `router.slots`'s `fields_dev` buffer.
pub(crate) struct DeviceGatherContext<'a> {
    pub(crate) scratch: &'a DeviceTable<u64>,
    pub(crate) trace: &'a ExpandedTrace,
    pub(crate) rows_offset: u64,
    pub(crate) trace_layout: &'a Layout,
    pub(crate) bytecode: &'a Bytecode,
}

impl<'a> DeviceGatherContext<'a> {
    /// Validates the live committed rows claim and scratch capacity on `ctx`.
    pub(crate) fn new(
        ctx: &ProofContext,
        scratch: &'a DeviceTable<u64>,
        trace: &'a ExpandedTrace,
        trace_layout: &'a Layout,
        bytecode: &'a Bytecode,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let rows = trace
            .rows()
            .filter(|r| !r.claim.retired() && r.claim.belongs_to(ctx.whir_workspace()))
            .ok_or_else(refuse)?;
        let rows_offset =
            whir::rows_offset(&ctx.device().plan, rows.claim.rows()).ok_or_else(refuse)?;
        let sheets = 1_usize
            .checked_shl(u32::try_from(trace_layout.log_sheets()).map_err(|_| refuse())?)
            .ok_or_else(refuse)?;
        let cycles = trace.index().len();
        if rows.native < cycles.saturating_mul(sheets)
            || scratch.len() < gather_scratch_words(bytecode.rows().len())
            || !ctx.same_context(&scratch.ctx)
            || !ctx.same_context(&trace.index().ctx)
        {
            return Err(refuse());
        }
        Ok(Self {
            scratch,
            trace,
            rows_offset,
            trace_layout,
            bytecode,
        })
    }
}

/// One device accumulation job writing into `right[0..64]` of pair `local_slot`.
pub(crate) struct DeviceGatherJob<'a> {
    pub(crate) local_slot: usize,
    pub(crate) is_scalar: bool,
    pub(crate) tensor: &'a OmegaTensor,
    pub(crate) low_row: Option<usize>,
}

/// Planned pair left-halves and GPU accumulation jobs for one `DevicePrefixGatherSpec`.
pub(crate) struct PlannedDeviceGather<'a> {
    pub(crate) pairs: Vec<[F128; WORD_LEN]>,
    pub(crate) jobs: Vec<DeviceGatherJob<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FetchedField {
    Branch,
    Advice,
    Imm,
}

enum SourceTarget<'a> {
    Word(&'a DeviceTable<u64>),
    AffineWordXor(&'a DeviceTable<u64>, &'a DeviceTable<u64>),
    Bit { column: u32 },
    Position { start: u32, bits: u32, one_hot: u32 },
    Fetched(&'a DeviceTable<u32>, FetchedField),
}

fn bit_zero_array() -> [F128; WORD_LEN] {
    let mut table = [F128::zero(); WORD_LEN];
    table[0] = F128::one();
    table
}

fn point_domain(point: &[F128]) -> Result<usize, ScheduleError> {
    u32::try_from(point.len())
        .ok()
        .and_then(|bits| 1_usize.checked_shl(bits))
        .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))
}

fn strided_high_count(live: usize, start: usize, low_log: usize, low_row: usize) -> usize {
    if low_log >= usize::BITS as usize || low_row >= (1_usize << low_log) {
        return 0;
    }
    let span = live.saturating_sub(start);
    if span <= low_row {
        0
    } else {
        ((span - 1 - low_row) >> low_log) + 1
    }
}

fn equality_prefix(point: &[F128], count: usize) -> Result<Vec<F128>, ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    if count == 0 {
        return Ok(Vec::new());
    }
    if count >= point_domain(point)? {
        return equality_table(point).map_err(|_| refuse());
    }
    let bits = (count - 1).bit_width() as usize;
    let (low, high) = point.split_at(bits);
    let scale = eq_index(high, 0).map_err(|_| refuse())?;
    let mut weights = Vec::new();
    weights.try_reserve_exact(count).map_err(|_| refuse())?;
    weights.push(scale);
    for &coordinate in low {
        let width = weights.len();
        for i in 0..width {
            let upper = weights[i] * coordinate;
            weights[i] -= upper;
            if weights.len() < count {
                weights.push(upper);
            }
        }
    }
    Ok(weights)
}

/// Plans pair left-halves and GPU accumulation jobs matching CPU `Projection`
/// (`bit_tables` deduplication per member and scalar `bit_zero` pairs).
pub(crate) fn plan_device_gather<'a>(
    spec: &DevicePrefixGatherSpec<'a>,
) -> Result<PlannedDeviceGather<'a>, ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    let shape = spec.gather.source.shape();
    let is_word = shape == SourceShape::Word;
    let mut pairs = Vec::new();
    let mut jobs = Vec::new();
    let mut bit_rows: HashMap<usize, usize> = HashMap::new();
    for tensor in spec.gather.omega.table_tensors() {
        if is_word != (tensor.bits() == TableBits::Word) {
            return Err(refuse());
        }
        let domain = point_domain(tensor.point())?;
        let _ = domain
            .checked_mul(tensor.low_records())
            .and_then(|len| tensor.start().checked_add(len))
            .ok_or_else(refuse)?;
        if is_word {
            for (low_row, bits) in tensor.bit_tables().enumerate() {
                let local_slot = match bit_rows.entry(bits.as_ptr() as usize) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let slot = pairs.len();
                        let row: [F128; WORD_LEN] = bits.try_into().map_err(|_| refuse())?;
                        pairs.push(row);
                        *entry.insert(slot)
                    }
                };
                jobs.push(DeviceGatherJob {
                    local_slot,
                    is_scalar: false,
                    tensor,
                    low_row: Some(low_row),
                });
            }
        } else {
            let local_slot = pairs.len();
            pairs.push(bit_zero_array());
            jobs.push(DeviceGatherJob {
                local_slot,
                is_scalar: true,
                tensor,
                low_row: None,
            });
        }
    }
    Ok(PlannedDeviceGather { pairs, jobs })
}

fn resolve_source_target<'a>(
    source: SourceId,
    trace: &'a ExpandedTrace,
    trace_layout: &Layout,
    cycles: usize,
) -> Result<SourceTarget<'a>, ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    let word_table = |idx: usize| -> Result<&'a DeviceTable<u64>, ScheduleError> {
        trace
            .words()
            .get(idx)
            .filter(|table| table.len() == cycles)
            .ok_or_else(refuse)
    };
    match source {
        SourceId::Rs1Value => Ok(SourceTarget::Word(word_table(TraceLayout::rs1_value())?)),
        SourceId::Rs2Value => Ok(SourceTarget::Word(word_table(TraceLayout::rs2_value())?)),
        SourceId::RdPreValue => Ok(SourceTarget::Word(word_table(TraceLayout::rd_pre_value())?)),
        SourceId::RamPre => Ok(SourceTarget::Word(word_table(
            TraceLayout::ram_read_value(),
        )?)),
        SourceId::RdOut => Ok(SourceTarget::AffineWordXor(
            word_table(TraceLayout::rd_pre_value())?,
            word_table(TraceLayout::inc_word())?,
        )),
        SourceId::RamPost => Ok(SourceTarget::AffineWordXor(
            word_table(TraceLayout::ram_read_value())?,
            word_table(TraceLayout::inc_word())?,
        )),
        SourceId::ShouldBranch => Ok(SourceTarget::Bit {
            column: u32::try_from(trace_layout.should_branch()).map_err(|_| refuse())?,
        }),
        SourceId::JalrLowBit => Ok(SourceTarget::Bit {
            column: u32::try_from(trace_layout.jalr_low_bit()).map_err(|_| refuse())?,
        }),
        SourceId::KeysDiffer => Ok(SourceTarget::Bit {
            column: u32::try_from(trace_layout.keys_differ()).map_err(|_| refuse())?,
        }),
        SourceId::Position(u) | SourceId::PositionOneHot(u) => {
            let chunk = trace_layout
                .pos_ra()
                .get(u.get())
                .copied()
                .ok_or_else(refuse)?;
            Ok(SourceTarget::Position {
                start: u32::from(chunk.start()),
                bits: u32::from(chunk.bits()),
                one_hot: u32::from(matches!(source, SourceId::PositionOneHot(_))),
            })
        }
        SourceId::Branch => Ok(SourceTarget::Fetched(trace.index(), FetchedField::Branch)),
        SourceId::Advice => Ok(SourceTarget::Fetched(trace.index(), FetchedField::Advice)),
        SourceId::Imm => Ok(SourceTarget::Fetched(trace.index(), FetchedField::Imm)),
        SourceId::GlobalTag
        | SourceId::BigintLane
        | SourceId::Rs1Hi
        | SourceId::Rs2Hi
        | SourceId::RdPreHi => Err(ScheduleError::Unsupported {
            op_index: 0,
            op: "unsupported device prefix gather source",
        }),
    }
}

/// Accumulates every planned device gather's `right[0..64]` directly into
/// `fields_dev` on the GPU, reading back only the 4-byte `fault` latch.
pub(crate) fn launch_device_gathers<'a>(
    ctx: &ProofContext,
    gather_ctx: &DeviceGatherContext<'_>,
    fields_dev: &DeviceTable<F128>,
    header_fields: usize,
    pair_stride: usize,
    members: &[(usize, &DevicePrefixGatherSpec<'a>, PlannedDeviceGather<'a>)],
) -> Result<(), ScheduleError> {
    if members.is_empty() {
        return Ok(());
    }
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    if !ctx.same_context(&fields_dev.ctx) || !ctx.same_context(&gather_ctx.scratch.ctx) {
        return Err(refuse());
    }
    let cycles = gather_ctx.trace.index().len();
    let cycles_u32 = u32::try_from(cycles).map_err(|_| refuse())?;
    let sheets = 1_u32
        .checked_shl(u32::try_from(gather_ctx.trace_layout.log_sheets()).map_err(|_| refuse())?)
        .ok_or_else(refuse)?;
    let bytecode_rows = gather_ctx.bytecode.rows();
    let bytecode_len = u32::try_from(bytecode_rows.len()).map_err(|_| refuse())?;
    let scratch = gather_ctx.scratch;
    if scratch.len() < gather_scratch_words(bytecode_rows.len()) {
        return Err(refuse());
    }

    let weights_byte_off = (DEVICE_GATHER_TILE / 2) * size_of::<u64>();
    let fault_byte_off = weights_byte_off + (DEVICE_GATHER_TILE * 2) * size_of::<u64>();
    let lut_byte_off = fault_byte_off + FAULT_WORDS * size_of::<u64>();
    let valid_byte_off = lut_byte_off + bytecode_rows.len().max(1) * size_of::<u64>();

    let record_cycles_dev = scratch.device().cast::<u32>();
    let record_weights_dev = scratch.device().wrapping_byte_add(weights_byte_off);
    let fault_dev = scratch
        .device_mut()
        .wrapping_byte_add(fault_byte_off)
        .cast::<u32>();
    let fetched_lut_dev = scratch
        .device()
        .wrapping_byte_add(lut_byte_off)
        .cast::<u64>();
    let fetched_valid_dev = scratch
        .device()
        .wrapping_byte_add(valid_byte_off)
        .cast::<u64>();
    let rows_off_usize = usize::try_from(gather_ctx.rows_offset).map_err(|_| refuse())?;
    let bits_ptr = ctx
        .device()
        .arena
        .wrapping_byte_add(rows_off_usize)
        .cast::<u64>()
        .cast_const();

    let mut prefixes: Vec<(&[F128], usize)> = Vec::new();
    let mut job_eq: Vec<Vec<(usize, usize)>> = Vec::with_capacity(members.len());
    for (_, spec, planned) in members {
        if spec.trace_cycles != cycles {
            return Err(refuse());
        }
        let live = spec.record_cycles.len();
        let mut eq_for_member = Vec::with_capacity(planned.jobs.len());
        for job in &planned.jobs {
            let domain = point_domain(job.tensor.point())?;
            let count = if let Some(low_row) = job.low_row {
                strided_high_count(live, job.tensor.start(), job.tensor.low_log(), low_row)
                    .min(domain)
            } else {
                let end = domain
                    .checked_mul(job.tensor.low_records())
                    .and_then(|len| job.tensor.start().checked_add(len))
                    .ok_or_else(refuse)?
                    .min(live);
                if end <= job.tensor.start() {
                    0
                } else {
                    (((end - job.tensor.start() - 1) >> job.tensor.low_log()) + 1).min(domain)
                }
            };
            let eq_idx = if let Some(idx) = prefixes
                .iter()
                .position(|(point, _)| *point == job.tensor.point())
            {
                prefixes[idx].1 = prefixes[idx].1.max(count);
                idx
            } else {
                prefixes.push((job.tensor.point(), count));
                prefixes.len() - 1
            };
            eq_for_member.push((eq_idx, count));
        }
        job_eq.push(eq_for_member);
    }

    let eq_cache = prefixes
        .into_iter()
        .map(|(point, count)| equality_prefix(point, count))
        .collect::<Result<Vec<_>, _>>()?;

    ctx.write_host_bytes_at(scratch, fault_byte_off, &[0_u8; 4])?;

    let mut uploaded_valid = false;
    let mut uploaded_lut: Option<FetchedField> = None;
    let mut cycles_bytes: Vec<u8> = Vec::new();
    let mut weights_bytes: Vec<u8> = Vec::new();
    let mut launched_any = false;

    for ((pair_base, spec, planned), eq_indices) in members.iter().zip(&job_eq) {
        let target = resolve_source_target(
            spec.gather.source,
            gather_ctx.trace,
            gather_ctx.trace_layout,
            cycles,
        )?;
        if let SourceTarget::Fetched(_, field) = target {
            if !uploaded_valid {
                let mut valid_bytes = vec![0_u8; bytecode_rows.len().div_ceil(WORD_LEN).max(1) * 8];
                for (i, row) in bytecode_rows.iter().enumerate() {
                    if row.variant.is_some() {
                        valid_bytes[i >> 3] |= 1_u8 << (i & 7);
                    }
                }
                ctx.write_host_bytes_at(scratch, valid_byte_off, &valid_bytes)?;
                uploaded_valid = true;
            }
            if uploaded_lut != Some(field) {
                let mut lut_bytes = Vec::with_capacity(bytecode_rows.len() * size_of::<u64>());
                for row in bytecode_rows {
                    let val = match field {
                        FetchedField::Branch => {
                            u64::from(row.variant.is_some_and(|v| v.branch().is_some()))
                        }
                        FetchedField::Advice => u64::from(row.variant == Some(Variant::ADVICE)),
                        FetchedField::Imm => row.imm,
                    };
                    lut_bytes.extend_from_slice(&val.to_le_bytes());
                }
                if !lut_bytes.is_empty() {
                    ctx.write_host_bytes_at(scratch, lut_byte_off, &lut_bytes)?;
                }
                uploaded_lut = Some(field);
            }
        }

        let live = spec.record_cycles.len();
        for (job, &(eq_idx, eq_count)) in planned.jobs.iter().zip(eq_indices) {
            if eq_count == 0 {
                continue;
            }
            let eq = &eq_cache[eq_idx];
            let global_slot = pair_base.checked_add(job.local_slot).ok_or_else(refuse)?;
            let out_field_off = header_fields
                .checked_add(global_slot.checked_mul(pair_stride).ok_or_else(refuse)?)
                .and_then(|base| base.checked_add(2 + WORD_LEN))
                .ok_or_else(refuse)?;
            if out_field_off
                .checked_add(WORD_LEN)
                .is_none_or(|end| end > fields_dev.len())
            {
                return Err(refuse());
            }
            let out_ptr = fields_dev
                .device_mut()
                .wrapping_byte_add(out_field_off * size_of::<F128>());

            let mut launch_tile = |cycles_buf: &[u8],
                                   weights_buf: &[u8],
                                   count: usize|
             -> Result<(), ScheduleError> {
                if count == 0 {
                    return Ok(());
                }
                ctx.write_host_bytes_at(scratch, 0, cycles_buf)?;
                ctx.write_host_bytes_at(scratch, weights_byte_off, weights_buf)?;
                let mut args = GatherPrefixBitSumsArgs {
                    record_cycles: record_cycles_dev,
                    record_weights: record_weights_dev,
                    words_a: ptr::null(),
                    words_b: ptr::null(),
                    index: ptr::null(),
                    bits: ptr::null(),
                    fetched_lut: ptr::null(),
                    fetched_valid: ptr::null(),
                    out: out_ptr,
                    fault: fault_dev,
                    count: u32::try_from(count).map_err(|_| refuse())?,
                    cycles: cycles_u32,
                    sheets,
                    bytecode_len,
                    kind: 0,
                    is_scalar: u32::from(job.is_scalar),
                    param0: 0,
                    param1: 0,
                    param2: 0,
                    pad: 0,
                };
                match target {
                    SourceTarget::Word(table) => {
                        args.kind = KIND_WORD;
                        args.words_a = table.device().cast::<u64>();
                        ctx.launch_leases(
                            "bjg_gather_prefix_bit_sums",
                            [&scratch.lease, &fields_dev.lease, &table.lease].into_iter(),
                            |stream| {
                                // SAFETY: `scratch`, `fields_dev`, and `table` leases cover every device read/write.
                                unsafe {
                                    bjg_gather_prefix_bit_sums((&raw const args).cast(), stream)
                                }
                            },
                        )?;
                    }
                    SourceTarget::AffineWordXor(table_a, table_b) => {
                        args.kind = KIND_AFFINE_WORD_XOR;
                        args.words_a = table_a.device().cast::<u64>();
                        args.words_b = table_b.device().cast::<u64>();
                        ctx.launch_leases(
                            "bjg_gather_prefix_bit_sums",
                            [
                                &scratch.lease,
                                &fields_dev.lease,
                                &table_a.lease,
                                &table_b.lease,
                            ]
                            .into_iter(),
                            |stream| {
                                // SAFETY: `scratch`, `fields_dev`, `table_a`, and `table_b` leases cover every access.
                                unsafe {
                                    bjg_gather_prefix_bit_sums((&raw const args).cast(), stream)
                                }
                            },
                        )?;
                    }
                    SourceTarget::Bit { column } => {
                        args.kind = KIND_BIT;
                        args.bits = bits_ptr;
                        args.param0 = column;
                        ctx.launch_leases(
                            "bjg_gather_prefix_bit_sums",
                            [&scratch.lease, &fields_dev.lease].into_iter(),
                            |stream| {
                                // SAFETY: `scratch`, `fields_dev`, and caller's live rows claim cover every access.
                                unsafe {
                                    bjg_gather_prefix_bit_sums((&raw const args).cast(), stream)
                                }
                            },
                        )?;
                    }
                    SourceTarget::Position {
                        start,
                        bits,
                        one_hot,
                    } => {
                        args.kind = KIND_POSITION;
                        args.bits = bits_ptr;
                        args.param0 = start;
                        args.param1 = bits;
                        args.param2 = one_hot;
                        ctx.launch_leases(
                            "bjg_gather_prefix_bit_sums",
                            [&scratch.lease, &fields_dev.lease].into_iter(),
                            |stream| {
                                // SAFETY: `scratch`, `fields_dev`, and caller's live rows claim cover every access.
                                unsafe {
                                    bjg_gather_prefix_bit_sums((&raw const args).cast(), stream)
                                }
                            },
                        )?;
                    }
                    SourceTarget::Fetched(index_table, _) => {
                        args.kind = KIND_FETCHED;
                        args.index = index_table.device().cast::<u32>();
                        args.fetched_lut = fetched_lut_dev;
                        args.fetched_valid = fetched_valid_dev;
                        ctx.launch_leases(
                            "bjg_gather_prefix_bit_sums",
                            [&scratch.lease, &fields_dev.lease, &index_table.lease].into_iter(),
                            |stream| {
                                // SAFETY: `scratch`, `fields_dev`, and `index_table` leases cover every access.
                                unsafe {
                                    bjg_gather_prefix_bit_sums((&raw const args).cast(), stream)
                                }
                            },
                        )?;
                    }
                }
                launched_any = true;
                Ok(())
            };

            let start = job.tensor.start();
            let low_log = job.tensor.low_log();
            let coeff = job.tensor.coefficient;
            if let Some(low_row) = job.low_row {
                for h_start in (0..eq_count).step_by(DEVICE_GATHER_TILE) {
                    let h_end = (h_start + DEVICE_GATHER_TILE).min(eq_count);
                    let count = h_end - h_start;
                    cycles_bytes.clear();
                    weights_bytes.clear();
                    cycles_bytes.reserve(count * size_of::<u32>());
                    weights_bytes.reserve(count * size_of::<F128>());
                    for (h, &eq_w) in (h_start..h_end).zip(&eq[h_start..h_end]) {
                        let rec = start + (h << low_log) + low_row;
                        let cycle = *spec.record_cycles.get(rec).ok_or_else(refuse)?;
                        if cycle >= cycles {
                            return Err(refuse());
                        }
                        let cycle_u32 = u32::try_from(cycle).map_err(|_| refuse())?;
                        cycles_bytes.extend_from_slice(&cycle_u32.to_le_bytes());
                        let w = coeff * eq_w;
                        weights_bytes.extend_from_slice(&w.to_raw().to_le_bytes());
                    }
                    launch_tile(&cycles_bytes, &weights_bytes, count)?;
                }
            } else {
                let low = job.tensor.low_records();
                let domain = point_domain(job.tensor.point())?;
                let end = domain
                    .checked_mul(low)
                    .and_then(|len| start.checked_add(len))
                    .ok_or_else(refuse)?
                    .min(live);
                let low_table = job.tensor.table();
                let low_mask = low - 1;
                for rec_start in (start..end).step_by(DEVICE_GATHER_TILE) {
                    let rec_end = (rec_start + DEVICE_GATHER_TILE).min(end);
                    let count = rec_end - rec_start;
                    cycles_bytes.clear();
                    weights_bytes.clear();
                    cycles_bytes.reserve(count * size_of::<u32>());
                    weights_bytes.reserve(count * size_of::<F128>());
                    for rec in rec_start..rec_end {
                        let rel = rec - start;
                        let h = rel >> low_log;
                        let low_row = rel & low_mask;
                        let cycle = *spec.record_cycles.get(rec).ok_or_else(refuse)?;
                        if cycle >= cycles {
                            return Err(refuse());
                        }
                        let cycle_u32 = u32::try_from(cycle).map_err(|_| refuse())?;
                        cycles_bytes.extend_from_slice(&cycle_u32.to_le_bytes());
                        let w = coeff * low_table[low_row] * eq[h];
                        weights_bytes.extend_from_slice(&w.to_raw().to_le_bytes());
                    }
                    launch_tile(&cycles_bytes, &weights_bytes, count)?;
                }
            }
        }
    }

    if launched_any {
        let mut fault_bytes = [0_u8; 4];
        ctx.read_host_bytes_at(scratch, fault_byte_off, &mut fault_bytes)?;
        if u32::from_le_bytes(fault_bytes) != 0 {
            return Err(refuse());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "test assertions verify exact parity and geometry"
    )]

    use binary_jolt_verifier::bitz::bridge::claims::SourceGather;
    use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, TableBits, WORD_BITS};

    use super::*;

    fn elem(seed: u64) -> F128 {
        F128::from_raw(
            u128::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) ^ 0x55,
        )
    }

    fn vertex(index: usize, len: usize) -> Vec<F128> {
        (0..len)
            .map(|b| {
                if (index >> b) & 1 != 0 {
                    F128::one()
                } else {
                    F128::zero()
                }
            })
            .collect()
    }

    // keep: (c) host device-gather planner matches Omega defining sums and deduplicates shared bit-factor rows
    #[test]
    fn plan_device_gather_matches_cpu_projection_layout() {
        let table_128: Vec<F128> = (0..128_u64).map(|k| elem(100 + k)).collect();
        let t0 = OmegaTensor::new(0, vec![elem(1), elem(2)], TableBits::Word, table_128)
            .unwrap()
            .scaled(elem(7));
        // Clone shares the underlying Arc bit table so both tensors hit the same pair slots.
        let t1 = t0.clone().scaled(elem(9));
        let word_gather = SourceGather {
            source: SourceId::Rs1Value,
            omega: Omega::tensors(vec![t0, t1]).unwrap(),
            value: F128::zero(),
        };
        let scalar_gather = SourceGather {
            source: SourceId::ShouldBranch,
            omega: Omega::tensors(vec![
                OmegaTensor::scalar_window(0, vec![elem(11), elem(12)])
                    .unwrap()
                    .scaled(elem(13)),
                OmegaTensor::scalar_window(4, vec![elem(14)])
                    .unwrap()
                    .scaled(elem(15)),
            ])
            .unwrap(),
            value: F128::zero(),
        };

        let record_cycles = [0_usize, 3, 2, 1, 5, 7, 4, 6];
        let word_spec = DevicePrefixGatherSpec {
            gather: &word_gather,
            record_cycles: &record_cycles,
            trace_cycles: 8,
        };
        let scalar_spec = DevicePrefixGatherSpec {
            gather: &scalar_gather,
            record_cycles: &record_cycles,
            trace_cycles: 8,
        };

        let word_plan = plan_device_gather(&word_spec).unwrap();
        let scalar_plan = plan_device_gather(&scalar_spec).unwrap();

        assert_eq!(word_plan.pairs.len(), 2);
        assert_eq!(word_plan.jobs.len(), 4);
        assert_eq!(word_plan.jobs[0].local_slot, 0);
        assert_eq!(word_plan.jobs[1].local_slot, 1);
        assert_eq!(word_plan.jobs[2].local_slot, 0);
        assert_eq!(word_plan.jobs[3].local_slot, 1);
        assert_eq!(scalar_plan.pairs.len(), 2);
        assert_eq!(scalar_plan.jobs.len(), 2);

        // Verify planned (pairs, jobs) reproduce the exact Omega defining sum for word & scalar.
        let words: Vec<u64> = (0..8_u64)
            .map(|c| c.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xdead_beef)
            .collect();
        let scalars: Vec<u64> = vec![1, 0, 1, 1, 0, 1, 0, 0];

        let mut word_from_plan = F128::zero();
        for job in &word_plan.jobs {
            let low_row = job.low_row.unwrap();
            let start = job.tensor.start();
            let low_log = job.tensor.low_log();
            let count = strided_high_count(record_cycles.len(), start, low_log, low_row)
                .min(point_domain(job.tensor.point()).unwrap());
            let eq = equality_prefix(job.tensor.point(), count).unwrap();
            let mut sums = [F128::zero(); 64];
            for (h, &eq_w) in eq.iter().enumerate() {
                let rec = start + (h << low_log) + low_row;
                let v = words[record_cycles[rec]];
                let w = job.tensor.coefficient * eq_w;
                for (b, slot) in sums.iter_mut().enumerate() {
                    if (v >> b) & 1 != 0 {
                        *slot += w;
                    }
                }
            }
            for (bit_w, sum) in word_plan.pairs[job.local_slot].iter().zip(&sums) {
                word_from_plan += *bit_w * *sum;
            }
        }
        let mut word_expected = F128::zero();
        for (rec, &cyc) in record_cycles.iter().enumerate() {
            let v = words[cyc];
            for b in 0..64 {
                if (v >> b) & 1 != 0 {
                    word_expected += word_gather
                        .omega
                        .evaluate(&vertex(rec, 3), &vertex(b, WORD_BITS))
                        .unwrap();
                }
            }
        }
        assert_eq!(word_from_plan, word_expected);

        let mut scalar_from_plan = F128::zero();
        for job in &scalar_plan.jobs {
            let start = job.tensor.start();
            let low_log = job.tensor.low_log();
            let low = job.tensor.low_records();
            let domain = point_domain(job.tensor.point()).unwrap();
            let end = (start + domain * low).min(record_cycles.len());
            let eq = equality_prefix(job.tensor.point(), domain).unwrap();
            let low_table = job.tensor.table();
            let mut acc = F128::zero();
            for rec in start..end {
                let rel = rec - start;
                let w = job.tensor.coefficient * low_table[rel & (low - 1)] * eq[rel >> low_log];
                if scalars[record_cycles[rec]] & 1 != 0 {
                    acc += w;
                }
            }
            for bit_w in &scalar_plan.pairs[job.local_slot] {
                scalar_from_plan += *bit_w * acc;
            }
        }
        let mut scalar_expected = F128::zero();
        for (rec, &cyc) in record_cycles.iter().enumerate() {
            if scalars[cyc] & 1 != 0 {
                for b in 0..64 {
                    scalar_expected += scalar_gather
                        .omega
                        .evaluate(&vertex(rec, 3), &vertex(b, WORD_BITS))
                        .unwrap();
                }
            }
        }
        assert_eq!(scalar_from_plan, scalar_expected);
        assert_eq!(gather_scratch_words(0) % 2, 0);
        assert!(gather_scratch_words(1024) > DEVICE_GATHER_TILE * 2);
    }

    // keep: (c) GPU bjg_gather_prefix_bit_sums matches CPU bit sums across AffineWordXor and Fetched sources and latches fault on invalid bytecode
    #[cfg(feature = "cuda")]
    #[test]
    fn device_prefix_bit_sums_matches_cpu_all_kinds_and_faults_invalid_bytecode() {
        use std::env;

        use binary_jolt_arith::{BytecodeRow, Configuration};
        use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
        use binary_jolt_verifier::program::ProgramMode;
        use binary_jolt_verifier::whir::WhirBits;

        use crate::device::{GpuError, ROUTER_SLOTS};
        use crate::{CudaBackend, Shape};

        let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::ByteCopy,
            8,
            Program::ByteCopy.words(),
            3,
            ProgramMode::Committed,
            Configuration::from_mask(63).unwrap(),
        );
        let cycles = witness.cycle_count();
        let layout = witness.layout();
        let bytecode = witness.bytecode();

        let mut shape = Shape::new(8, 16, Vec::new());
        let scratch_id = shape
            .table::<u64>(
                gather_scratch_words(bytecode.rows().len()),
                ROUTER_SLOTS..=ROUTER_SLOTS,
            )
            .unwrap();
        let out_id = shape
            .table::<F128>(64, ROUTER_SLOTS..=ROUTER_SLOTS)
            .unwrap();
        let word_a_id = shape
            .table::<u64>(cycles, ROUTER_SLOTS..=ROUTER_SLOTS)
            .unwrap();
        let word_b_id = shape
            .table::<u64>(cycles, ROUTER_SLOTS..=ROUTER_SLOTS)
            .unwrap();
        let index_id = shape
            .table::<u32>(cycles, ROUTER_SLOTS..=ROUTER_SLOTS)
            .unwrap();
        #[expect(
            clippy::panic,
            reason = "test fails on unexpected CUDA initialization error"
        )]
        let backend = match CudaBackend::new(0, &shape) {
            Ok(backend) => backend,
            Err(GpuError::NoDevice(_)) if env::var_os("BINARY_JOLT_REQUIRE_GPU").is_none() => {
                return;
            }
            Err(err) => panic!("CudaBackend::new failed: {err}"),
        };
        let session = backend.session(&shape).unwrap();
        let ctx = session.context();
        let scratch = ctx
            .reserve(scratch_id, gather_scratch_words(bytecode.rows().len()))
            .unwrap();
        let mut words_a_host = vec![0_u64; cycles];
        let mut words_b_host = vec![0_u64; cycles];
        let mut index_host = vec![0_u32; cycles];
        for c in 0..cycles {
            words_a_host[c] =
                (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_0000_0001;
            words_b_host[c] =
                (c as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x8000_0000_0000_0003;
            index_host[c] = (c % bytecode.rows().len()) as u32;
        }
        let valid_row = bytecode
            .rows()
            .iter()
            .position(|r: &BytecodeRow| r.variant.is_some())
            .unwrap() as u32;
        for slot in &mut index_host {
            if bytecode.rows()[*slot as usize].variant.is_none() {
                *slot = valid_row;
            }
        }
        let words_a = DeviceTable::from_host(ctx, word_a_id, &words_a_host).unwrap();
        let words_b = DeviceTable::from_host(ctx, word_b_id, &words_b_host).unwrap();
        let _index_dev = DeviceTable::from_host(ctx, index_id, &index_host).unwrap();

        let record_cycles: Vec<usize> = (0..13).map(|i| (i * 19 + 5) % cycles).collect();
        let weights: Vec<F128> = (0..record_cycles.len())
            .map(|i| elem(500 + i as u64))
            .collect();
        let mut cycles_bytes = Vec::new();
        let mut weights_bytes = Vec::new();
        for (&c, &w) in record_cycles.iter().zip(&weights) {
            cycles_bytes.extend_from_slice(&(c as u32).to_le_bytes());
            weights_bytes.extend_from_slice(&w.to_raw().to_le_bytes());
        }
        let weights_byte_off = (DEVICE_GATHER_TILE / 2) * size_of::<u64>();
        let fault_byte_off = weights_byte_off + (DEVICE_GATHER_TILE * 2) * size_of::<u64>();
        let lut_byte_off = fault_byte_off + FAULT_WORDS * size_of::<u64>();
        let valid_byte_off = lut_byte_off + bytecode.rows().len().max(1) * size_of::<u64>();

        ctx.write_host_bytes_at(&scratch, 0, &cycles_bytes).unwrap();
        ctx.write_host_bytes_at(&scratch, weights_byte_off, &weights_bytes)
            .unwrap();
        ctx.write_host_bytes_at(&scratch, fault_byte_off, &[0_u8; 4])
            .unwrap();

        let out = DeviceTable::from_host(ctx, out_id, &[F128::zero(); 64]).unwrap();
        let args = GatherPrefixBitSumsArgs {
            record_cycles: scratch.device().cast::<u32>(),
            record_weights: scratch.device().wrapping_byte_add(weights_byte_off),
            words_a: words_a.device().cast::<u64>(),
            words_b: words_b.device().cast::<u64>(),
            index: ptr::null(),
            bits: ptr::null(),
            fetched_lut: ptr::null(),
            fetched_valid: ptr::null(),
            out: out.device_mut(),
            fault: scratch
                .device_mut()
                .wrapping_byte_add(fault_byte_off)
                .cast::<u32>(),
            count: record_cycles.len() as u32,
            cycles: cycles as u32,
            sheets: 1_u32 << layout.log_sheets(),
            bytecode_len: bytecode.rows().len() as u32,
            kind: KIND_AFFINE_WORD_XOR,
            is_scalar: 0,
            param0: 0,
            param1: 0,
            param2: 0,
            pad: 0,
        };
        ctx.launch_leases(
            "bjg_gather_prefix_bit_sums",
            [&scratch.lease, &out.lease, &words_a.lease, &words_b.lease].into_iter(),
            |stream| {
                // SAFETY: all pointers in `args` come from leased tables on `ctx`.
                unsafe { bjg_gather_prefix_bit_sums((&raw const args).cast(), stream) }
            },
        )
        .unwrap();
        let gpu_sums = out.to_host().unwrap();
        let mut cpu_sums = [F128::zero(); 64];
        for (&c, &w) in record_cycles.iter().zip(&weights) {
            let v = words_a_host[c] ^ words_b_host[c];
            for (b, slot) in cpu_sums.iter_mut().enumerate() {
                if (v >> b) & 1 != 0 {
                    *slot += w;
                }
            }
        }
        assert_eq!(gpu_sums.as_slice(), cpu_sums.as_slice());
        let mut fault_bytes = [0_u8; 4];
        ctx.read_host_bytes_at(&scratch, fault_byte_off, &mut fault_bytes)
            .unwrap();
        assert_eq!(u32::from_le_bytes(fault_bytes), 0);

        // Negative check: out-of-range bytecode index with zero weight still latches fault.
        drop(_index_dev);
        let mut bad_index = index_host;
        bad_index[record_cycles[0]] = bytecode.rows().len() as u32;
        let bad_index_dev = DeviceTable::from_host(ctx, index_id, &bad_index).unwrap();
        let zero_weights = vec![0_u8; record_cycles.len() * size_of::<F128>()];
        ctx.write_host_bytes_at(&scratch, weights_byte_off, &zero_weights)
            .unwrap();
        let valid_bytes = vec![0xff_u8; bytecode.rows().len().div_ceil(WORD_LEN).max(1) * 8];
        let lut_bytes = vec![0_u8; bytecode.rows().len().max(1) * 8];
        ctx.write_host_bytes_at(&scratch, lut_byte_off, &lut_bytes)
            .unwrap();
        ctx.write_host_bytes_at(&scratch, valid_byte_off, &valid_bytes)
            .unwrap();
        let bad_args = GatherPrefixBitSumsArgs {
            index: bad_index_dev.device().cast::<u32>(),
            fetched_lut: scratch
                .device()
                .wrapping_byte_add(lut_byte_off)
                .cast::<u64>(),
            fetched_valid: scratch
                .device()
                .wrapping_byte_add(valid_byte_off)
                .cast::<u64>(),
            kind: KIND_FETCHED,
            is_scalar: 1,
            words_a: ptr::null(),
            words_b: ptr::null(),
            ..args
        };
        ctx.launch_leases(
            "bjg_gather_prefix_bit_sums",
            [&scratch.lease, &out.lease, &bad_index_dev.lease].into_iter(),
            |stream| {
                // SAFETY: all pointers in `bad_args` come from leased tables on `ctx`.
                unsafe { bjg_gather_prefix_bit_sums((&raw const bad_args).cast(), stream) }
            },
        )
        .unwrap();
        ctx.read_host_bytes_at(&scratch, fault_byte_off, &mut fault_bytes)
            .unwrap();
        assert_ne!(u32::from_le_bytes(fault_bytes), 0);
    }
}
