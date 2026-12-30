//! Xbigint 21-word event packing, prebound count validation on device, and
//! compact word-major gather into [`BigintPayloadLayout`].

use std::ffi::c_void;
use std::mem::size_of;

use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::BitsRow;
use binary_jolt_isa::{BigintFlavour, BigintOperation};
use binary_jolt_verifier::bitz::bigint::pointer::BigintPointer;
use binary_jolt_verifier::bitz::bigint::{BigintClassPlacement, BigintPlacement};
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::bitz::plan::IntegerClass;
use jolt_field::F128;

use super::{check_disjoint_device_ranges, PackError};
use crate::bitz::compact::BigintPayloadLayout;
use crate::device::schedule::bigint::ResidentBigintPortView;
use crate::device::whir;
#[cfg(feature = "cuda")]
use crate::device::{binary_jolt_x_ingress_launch, binary_jolt_x_pack_replay_launch, SUCCESS};
use crate::device::{binary_jolt_x_scatter_bands_launch, DeviceTable, ProofContext, RegionLease};

pub(crate) const X_EVENT_WORDS: usize = 21;
pub(crate) const X_PORT_SIDE_WORDS: usize = 6;
const X_MAX_LOGICAL_WORDS: usize = 21;
const X_TILE: usize = 256;
const X_FAILURE_BIT: u32 = 1 << 12;
const X_SCATTER_FAILURE_BIT: u32 = 1 << 13;

/// Checked device ABI matching `x_ingress::Launch` in `cuda/bitz/pack/x_ingress.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct XIngressLaunch {
    events: u64,
    wide_slab: u64,
    port_side: u64,
    tile_counts: u64,
    failure_latch: u64,
    live: u64,
    events_words: u64,
    tile_count_words: u64,
    active_rows: u64,
    wide_bytes: u64,
    prebound_counts: [u32; BIGINT_CLASSES],
    class_logical_offset: [u32; BIGINT_CLASSES],
    class_pointer_offset: [u32; BIGINT_CLASSES],
    class_words: [u32; BIGINT_CLASSES],
    class_excess_mask: [u64; BIGINT_CLASSES],
    class_moduli: [[u64; 4]; BIGINT_CLASSES],
    class_is_inv: [u8; BIGINT_CLASSES],
    class_slack_shift: [u8; BIGINT_CLASSES],
    failure_bit: u32,
}

const _: () = assert!(size_of::<XIngressLaunch>() == 664);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ReplayBigintStream {
    headers: u64,
    old_words: u64,
    deltas: u64,
    offset: u64,
    count: u32,
    cls: u32,
    old_stride: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PackReplayArgs {
    streams: [ReplayBigintStream; BIGINT_CLASSES],
    events: u64,
    events_words: u64,
    active_rows: u64,
    failure_latch: u64,
    stream_count: u32,
    failure_bit: u32,
}

const _: () = {
    assert!(size_of::<ReplayBigintStream>() == 48);
    assert!(size_of::<PackReplayArgs>() == 520);
};

/// Checked Xbigint event packing plan backed by [`BigintPayloadLayout`].
#[derive(Clone, Debug)]
pub(crate) struct XIngressPlan {
    active_rows: u64,
    live: u64,
    counts: [u32; BIGINT_CLASSES],
    wide_bytes: usize,
    logical_offsets: [u32; BIGINT_CLASSES],
    pointer_offsets: [u32; BIGINT_CLASSES],
    class_words: [u32; BIGINT_CLASSES],
    excess_masks: [u64; BIGINT_CLASSES],
    class_moduli: [[u64; 4]; BIGINT_CLASSES],
    class_is_inv: [u8; BIGINT_CLASSES],
    class_slack_shift: [u8; BIGINT_CLASSES],
}

impl XIngressPlan {
    pub(crate) fn for_cut(
        trace_rows: u64,
        active_rows: u64,
        counts: BigintCounts,
    ) -> Result<Self, PackError> {
        if !trace_rows.is_power_of_two() || trace_rows > (1 << 26) || active_rows > trace_rows {
            return Err(PackError::LaunchGeometry);
        }
        let layout = BigintPayloadLayout::new(&counts).map_err(|_| PackError::LaunchGeometry)?;
        let mut narrow = [0u32; BIGINT_CLASSES];
        let mut logical_offsets = [0u32; BIGINT_CLASSES];
        let mut pointer_offsets = [0u32; BIGINT_CLASSES];
        let mut class_words = [0u32; BIGINT_CLASSES];
        let mut excess_masks = [0u64; BIGINT_CLASSES];
        let mut class_moduli = [[0u64; 4]; BIGINT_CLASSES];
        let mut class_is_inv = [0u8; BIGINT_CLASSES];
        let mut class_slack_shift = [0u8; BIGINT_CLASSES];
        let mut live = 0u64;
        for (ordinal, &count) in counts.iter().enumerate() {
            let class =
                IntegerClass::bigint_arithmetic(ordinal).ok_or(PackError::LaunchGeometry)?;
            let bits = class.logical_bits();
            let words = bits.div_ceil(u64::BITS);
            if words == 0 || words as usize > X_MAX_LOGICAL_WORDS {
                return Err(PackError::LaunchGeometry);
            }
            class_words[ordinal] = words;
            let rem = bits % u64::BITS;
            excess_masks[ordinal] = if rem == 0 { 0 } else { !((1u64 << rem) - 1) };
            class_moduli[ordinal] = class.flavour().modulus();
            class_is_inv[ordinal] =
                u8::from(class.flavour().operation() == BigintOperation::InvMod);
            let views = class.views();
            let slack_bits = views
                .len()
                .checked_sub(2)
                .and_then(|idx| views.get(idx))
                .map(|v| v.width)
                .ok_or(PackError::LaunchGeometry)?;
            class_slack_shift[ordinal] = u8::try_from(256u32.saturating_sub(slack_bits))
                .map_err(|_| PackError::LaunchGeometry)?;
            narrow[ordinal] = u32::try_from(count).map_err(|_| PackError::LaunchGeometry)?;
            live = live.checked_add(count).ok_or(PackError::LaunchGeometry)?;
            if let Some((logical, pointers, span_words, _)) = layout.span_info(ordinal) {
                if span_words != words as usize {
                    return Err(PackError::LaunchGeometry);
                }
                logical_offsets[ordinal] =
                    u32::try_from(logical).map_err(|_| PackError::LaunchGeometry)?;
                pointer_offsets[ordinal] =
                    u32::try_from(pointers).map_err(|_| PackError::LaunchGeometry)?;
            }
        }
        if live > active_rows {
            return Err(PackError::LaunchGeometry);
        }
        let _ = Self::required_tile_words(live)?;
        Ok(Self {
            active_rows,
            live,
            counts: narrow,
            wide_bytes: layout.bytes(),
            logical_offsets,
            pointer_offsets,
            class_words,
            excess_masks,
            class_moduli,
            class_is_inv,
            class_slack_shift,
        })
    }

    pub(crate) fn required_tile_words(actual_live: u64) -> Result<usize, PackError> {
        let tiles = usize::try_from(actual_live.div_ceil(X_TILE as u64))
            .map_err(|_| PackError::LaunchGeometry)?;
        tiles
            .checked_mul(BIGINT_CLASSES)
            .ok_or(PackError::LaunchGeometry)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the flat XIngressLaunch pointer and extent table"
    )]
    fn build_launch(
        &self,
        actual_live: u64,
        events_addr: u64,
        events_words: u64,
        wide_slab_addr: u64,
        port_side_addr: u64,
        tile_counts_addr: u64,
        tile_count_words: u64,
        failure_latch_addr: u64,
    ) -> Result<XIngressLaunch, PackError> {
        if failure_latch_addr == 0 {
            return Err(PackError::LaunchGeometry);
        }
        let needed_events = actual_live
            .checked_mul(X_EVENT_WORDS as u64)
            .ok_or(PackError::LaunchGeometry)?;
        let needed_tiles = Self::required_tile_words(actual_live)? as u64;
        if events_words < needed_events
            || tile_count_words < needed_tiles
            || (actual_live != 0 && (events_addr == 0 || tile_counts_addr == 0))
        {
            return Err(PackError::LaunchGeometry);
        }
        Ok(XIngressLaunch {
            events: events_addr,
            wide_slab: wide_slab_addr,
            port_side: port_side_addr,
            tile_counts: tile_counts_addr,
            failure_latch: failure_latch_addr,
            live: actual_live,
            events_words,
            tile_count_words,
            active_rows: self.active_rows,
            wide_bytes: self.wide_bytes as u64,
            prebound_counts: self.counts,
            class_logical_offset: self.logical_offsets,
            class_pointer_offset: self.pointer_offsets,
            class_words: self.class_words,
            class_excess_mask: self.excess_masks,
            class_moduli: self.class_moduli,
            class_is_inv: self.class_is_inv,
            class_slack_shift: self.class_slack_shift,
            failure_bit: X_FAILURE_BIT,
        })
    }

    /// Packs device-resident Bigint port views into `wide_slab` (`DeviceTable<F128>`).
    #[expect(
        clippy::too_many_arguments,
        reason = "resident device input/scratch/output tables for pack_replay + x_ingress"
    )]
    pub(crate) fn launch_on_device(
        &self,
        ctx: &ProofContext,
        streams_in: &[DeviceBigintStream<'_>],
        events: &DeviceTable<u64>,
        wide_slab: &DeviceTable<F128>,
        port_side: &DeviceTable<u64>,
        tile_counts: &DeviceTable<u32>,
        fault: &DeviceTable<F128>,
    ) -> Result<(), PackError> {
        if streams_in.len() > BIGINT_CLASSES {
            return Err(PackError::LaunchGeometry);
        }
        let mut streams = [ReplayBigintStream::default(); BIGINT_CLASSES];
        let mut actual_live = 0u64;
        let mut seen_counts = [0u32; BIGINT_CLASSES];
        let mut readonly_ranges = Vec::with_capacity(streams_in.len() * 3);
        for (slot, s) in streams_in.iter().enumerate() {
            if s.cls as usize >= BIGINT_CLASSES
                || !matches!(s.old_stride, 8 | 12)
                || !s.headers.len().is_multiple_of(4)
            {
                return Err(PackError::LaunchGeometry);
            }
            let count = s.headers.len() / 4;
            let expected_deltas = count.checked_mul(4).ok_or(PackError::LaunchGeometry)?;
            let expected_old = count
                .checked_mul(s.old_stride as usize)
                .ok_or(PackError::LaunchGeometry)?;
            if s.deltas.len() != expected_deltas || s.old_words.len() != expected_old {
                return Err(PackError::LaunchGeometry);
            }
            let count_u32 = u32::try_from(count).map_err(|_| PackError::LaunchGeometry)?;
            seen_counts[s.cls as usize] = seen_counts[s.cls as usize]
                .checked_add(count_u32)
                .ok_or(PackError::LaunchGeometry)?;
            streams[slot] = ReplayBigintStream {
                headers: s.headers.device().addr() as u64,
                old_words: s.old_words.device().addr() as u64,
                deltas: s.deltas.device().addr() as u64,
                offset: actual_live,
                count: count_u32,
                cls: s.cls,
                old_stride: s.old_stride,
                pad: 0,
            };
            readonly_ranges.push((
                s.headers.device().addr() as u64,
                s.headers.len().saturating_mul(size_of::<u32>()),
                &s.headers.ctx,
            ));
            readonly_ranges.push((
                s.old_words.device().addr() as u64,
                s.old_words.len().saturating_mul(size_of::<u64>()),
                &s.old_words.ctx,
            ));
            readonly_ranges.push((
                s.deltas.device().addr() as u64,
                s.deltas.len().saturating_mul(size_of::<u64>()),
                &s.deltas.ctx,
            ));
            actual_live = actual_live
                .checked_add(u64::from(count_u32))
                .ok_or(PackError::LaunchGeometry)?;
        }
        if seen_counts != self.counts || actual_live != self.live {
            return Err(PackError::LaunchGeometry);
        }
        let needed_events = actual_live
            .checked_mul(X_EVENT_WORDS as u64)
            .ok_or(PackError::LaunchGeometry)?;
        let needed_tiles = Self::required_tile_words(actual_live)?;
        let needed_ports = usize::try_from(actual_live)
            .ok()
            .and_then(|n| n.checked_mul(X_PORT_SIDE_WORDS))
            .ok_or(PackError::LaunchGeometry)?;
        if (events.len() as u64) < needed_events
            || wide_slab.len().saturating_mul(size_of::<F128>()) < self.wide_bytes
            || port_side.len() < needed_ports
            || tile_counts.len() < needed_tiles
            || fault.is_empty()
        {
            return Err(PackError::LaunchGeometry);
        }
        check_disjoint_device_ranges(
            ctx,
            &readonly_ranges,
            &[
                (
                    events.device_mut().addr() as u64,
                    events.len().saturating_mul(size_of::<u64>()),
                    events.is_read_only(),
                    &events.ctx,
                ),
                (
                    wide_slab.device_mut().addr() as u64,
                    wide_slab.len().saturating_mul(size_of::<F128>()),
                    wide_slab.is_read_only(),
                    &wide_slab.ctx,
                ),
                (
                    port_side.device_mut().addr() as u64,
                    port_side.len().saturating_mul(size_of::<u64>()),
                    port_side.is_read_only(),
                    &port_side.ctx,
                ),
                (
                    tile_counts.device_mut().addr() as u64,
                    tile_counts.len().saturating_mul(size_of::<u32>()),
                    tile_counts.is_read_only(),
                    &tile_counts.ctx,
                ),
                (
                    fault.device_mut().addr() as u64,
                    fault.len().saturating_mul(size_of::<F128>()),
                    fault.is_read_only(),
                    &fault.ctx,
                ),
            ],
        )?;
        ctx.zero_table(wide_slab)
            .map_err(|_| PackError::LaunchGeometry)?;
        let pack_args = PackReplayArgs {
            streams,
            events: events.device_mut().addr() as u64,
            events_words: events.len() as u64,
            active_rows: self.active_rows,
            failure_latch: fault.device_mut().addr() as u64,
            stream_count: streams_in.len() as u32,
            failure_bit: X_FAILURE_BIT,
        };
        let launch = self.build_launch(
            actual_live,
            events.device().addr() as u64,
            events.len() as u64,
            wide_slab.device_mut().addr() as u64,
            port_side.device_mut().addr() as u64,
            tile_counts.device_mut().addr() as u64,
            tile_counts.len() as u64,
            fault.device_mut().addr() as u64,
        )?;
        #[cfg(feature = "cuda")]
        {
            let mut tables = vec![
                events.ordered_fields(),
                wide_slab.ordered_fields(),
                port_side.ordered_fields(),
                tile_counts.ordered_fields(),
                fault.ordered_fields(),
            ];
            for s in streams_in {
                tables.push(s.headers.ordered_fields());
                tables.push(s.old_words.ordered_fields());
                tables.push(s.deltas.ordered_fields());
            }
            ctx.launch("cuda.x.ingress", tables.iter(), |stream| {
                #[expect(
                    unsafe_code,
                    reason = "all input/scratch/output tables belong to ctx, are verified disjoint, and are ordered on stream"
                )]
                // SAFETY: all input, scratch, and output tables belong to `ctx`, are verified disjoint, and are ordered on `stream`.
                let code = unsafe {
                    binary_jolt_x_pack_replay_launch(
                        (&raw const pack_args).cast::<c_void>(),
                        stream,
                    )
                };
                if code != SUCCESS {
                    return code;
                }
                #[expect(
                    unsafe_code,
                    reason = "events was populated on stream by pack_replay_launch"
                )]
                // SAFETY: `events` was populated on `stream` by `binary_jolt_x_pack_replay_launch` and all tables are verified disjoint.
                unsafe {
                    binary_jolt_x_ingress_launch((&raw const launch).cast::<c_void>(), stream)
                }
            })
            .map_err(|_| PackError::LaunchGeometry)?;
            let fault_host = fault.to_host().map_err(|_| PackError::LaunchGeometry)?;
            let fault_bits = fault_host[0].to_raw() as u32;
            if fault_bits != 0 {
                return Err(PackError::KernelFlags { flags: fault_bits });
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (pack_args, launch);
            Err(PackError::LaunchGeometry)
        }
    }
}

/// Borrowed device-resident Bigint stream passed to [`XIngressPlan::launch_on_device`].
#[derive(Clone, Copy)]
pub(crate) struct DeviceBigintStream<'a> {
    pub(crate) cls: u32,
    pub(crate) old_stride: u32,
    pub(crate) headers: &'a DeviceTable<u32>,
    pub(crate) old_words: &'a DeviceTable<u64>,
    pub(crate) deltas: &'a DeviceTable<u64>,
}

/// Checked device ABI matching `x_ingress::AdviceRectDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AdviceRectDesc {
    row: u64,
    start: u32,
    end: u32,
    first_bit: u32,
    width: u32,
    column: u16,
    log_columns: u16,
    pad: u32,
}

/// Checked device ABI matching `x_ingress::PtrBlockDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PtrBlockDesc {
    row: u64,
    start: u32,
    end: u32,
    col_first: u32,
    col_end: u32,
    column: u16,
    log_columns: u16,
    digit_start: u16,
    digit_count: u8,
    source_slot: u8,
}

/// Checked device ABI matching `x_ingress::PtrDigitDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PtrDigitDesc {
    shift: u32,
    mask: u32,
    ind_start: u32,
    pad: u32,
}

/// Checked device ABI matching `x_ingress::DeltaSpanDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DeltaSpanDesc {
    row: u64,
    start: u32,
    end: u32,
    column: u16,
    log_columns: u16,
    lane_shift: u32,
    pad0: u32,
    pad1: u32,
}

/// Checked device ABI matching `x_ingress::ScatterClassArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ScatterClassArgs {
    committed_rows: u64,
    headers: u64,
    old_words: u64,
    deltas: u64,
    fault: u64,
    advice_rects: u64,
    ptr_blocks: u64,
    ptr_digits: u64,
    delta_spans: u64,
    total_rows: u64,
    excess_mask: u64,
    mod_words: [u64; 4],
    source_max: [u64; 4],
    live: u32,
    old_stride: u32,
    words: u32,
    advice_count: u32,
    ptr_block_count: u32,
    delta_span_count: u32,
    failure_bit: u32,
    is_inv: u8,
    slack_shift: u8,
    expected_flavour: u8,
    accessors: u8,
}

const _: () = {
    assert!(size_of::<AdviceRectDesc>() == 32);
    assert!(size_of::<PtrBlockDesc>() == 32);
    assert!(size_of::<PtrDigitDesc>() == 16);
    assert!(size_of::<DeltaSpanDesc>() == 32);
    assert!(size_of::<ScatterClassArgs>() == 184);
};

#[derive(Debug)]
struct ClassScatterPlan {
    advice_rects: Vec<AdviceRectDesc>,
    ptr_blocks: Vec<PtrBlockDesc>,
    ptr_digits: Vec<PtrDigitDesc>,
    delta_spans: Vec<DeltaSpanDesc>,
    mod_words: [u64; 4],
    source_max: [u64; 4],
    excess_mask: u64,
    live: u32,
    old_stride: u32,
    words: u32,
    is_inv: u8,
    slack_shift: u8,
    expected_flavour: u8,
    accessors: u8,
}

fn push_pointer_blocks(
    total_rows: usize,
    live: usize,
    source_slot: u8,
    pointer: &BigintPointer,
    blocks_out: &mut Vec<PtrBlockDesc>,
    digits_out: &mut Vec<PtrDigitDesc>,
) -> Result<u64, PackError> {
    if (live as u64) > pointer.capacity() {
        return Err(PackError::LaunchGeometry);
    }
    let geometry = pointer.pointer();
    let max_value = 1_u64
        .checked_shl(geometry.log_t())
        .ok_or(PackError::LaunchGeometry)?;
    let widths = geometry.widths();
    let mut digit_specs = Vec::with_capacity(widths.len());
    let mut shift = 0_u32;
    let mut first_ind = 0_usize;
    for &width in widths {
        let mask = (1_u32 << width) - 1;
        let count = (1_usize << width) - 1;
        digit_specs.push((shift, mask, first_ind, first_ind + count));
        shift = shift.checked_add(width).ok_or(PackError::LaunchGeometry)?;
        first_ind = first_ind
            .checked_add(count)
            .ok_or(PackError::LaunchGeometry)?;
    }
    for block in pointer.blocks() {
        let rec_range = block.records();
        let start = usize::try_from(rec_range.start).map_err(|_| PackError::LaunchGeometry)?;
        let end = usize::try_from(rec_range.end)
            .map_err(|_| PackError::LaunchGeometry)?
            .min(live);
        if start >= end {
            continue;
        }
        let span_len = end - start;
        let col_range = block.columns();
        let col_first = col_range.start;
        let col_end = col_range.end;
        let stride = col_end
            .checked_sub(col_first)
            .filter(|&s| s != 0 && s.is_power_of_two())
            .ok_or(PackError::LaunchGeometry)?;
        let rect = block.rect();
        if rect.log_columns > 8 || rect.column + (1_usize << rect.log_columns) > 256 {
            return Err(PackError::LaunchGeometry);
        }
        let total_bits = span_len
            .checked_mul(stride)
            .ok_or(PackError::LaunchGeometry)?;
        let needed_rows = total_bits.div_ceil(1_usize << rect.log_columns);
        let end_row = usize::try_from(rect.row)
            .ok()
            .and_then(|r| r.checked_add(needed_rows))
            .ok_or(PackError::LaunchGeometry)?;
        if end_row > total_rows {
            return Err(PackError::LaunchGeometry);
        }
        let digit_start = u16::try_from(digits_out.len()).map_err(|_| PackError::LaunchGeometry)?;
        for &(s, m, ind_start, ind_end) in &digit_specs {
            if ind_start < col_end && ind_end > col_first {
                digits_out.push(PtrDigitDesc {
                    shift: s,
                    mask: m,
                    ind_start: u32::try_from(ind_start).map_err(|_| PackError::LaunchGeometry)?,
                    pad: 0,
                });
            }
        }
        let digit_count = u8::try_from(digits_out.len() - usize::from(digit_start))
            .map_err(|_| PackError::LaunchGeometry)?;
        blocks_out.push(PtrBlockDesc {
            row: rect.row,
            start: u32::try_from(start).map_err(|_| PackError::LaunchGeometry)?,
            end: u32::try_from(end).map_err(|_| PackError::LaunchGeometry)?,
            col_first: u32::try_from(col_first).map_err(|_| PackError::LaunchGeometry)?,
            col_end: u32::try_from(col_end).map_err(|_| PackError::LaunchGeometry)?,
            column: u16::try_from(rect.column).map_err(|_| PackError::LaunchGeometry)?,
            log_columns: u16::try_from(rect.log_columns).map_err(|_| PackError::LaunchGeometry)?,
            digit_start,
            digit_count,
            source_slot,
        });
    }
    Ok(max_value)
}

fn build_class_scatter_plan(
    total_rows: usize,
    class: &BigintClassPlacement,
) -> Result<ClassScatterPlan, PackError> {
    let ordinal = class.ordinal();
    let flavour = u8::try_from(ordinal)
        .ok()
        .and_then(BigintFlavour::from_index)
        .ok_or(PackError::LaunchGeometry)?;
    let arith = IntegerClass::bigint_arithmetic(ordinal).ok_or(PackError::LaunchGeometry)?;
    let tiles = class.ports().ok_or(PackError::LaunchGeometry)?;
    let cycle_ptr = class.pointer().ok_or(PackError::LaunchGeometry)?;
    let is_inv = flavour.is_inverse();
    let expected_accessors = if is_inv { 2_usize } else { 3_usize };
    let expected_writer = expected_accessors - 1;
    if tiles.words() != BigintFlavour::WORDS
        || tiles.bases().len() != expected_accessors
        || tiles.writer() != expected_writer
    {
        return Err(PackError::LaunchGeometry);
    }
    let live = usize::try_from(class.live()).map_err(|_| PackError::LaunchGeometry)?;
    let live_u32 = u32::try_from(live).map_err(|_| PackError::LaunchGeometry)?;
    let capacity = class.capacity();
    let spans = capacity.count_ones() as usize;
    if (live as u64) > capacity || spans == 0 || !class.rects().len().is_multiple_of(spans) {
        return Err(PackError::LaunchGeometry);
    }

    let bits = arith.logical_bits();
    let logical_words = bits.div_ceil(u64::BITS);
    if logical_words == 0 || logical_words as usize > X_MAX_LOGICAL_WORDS {
        return Err(PackError::LaunchGeometry);
    }
    let rem = bits % u64::BITS;
    let excess_mask = if rem == 0 { 0 } else { !((1_u64 << rem) - 1) };
    let views = arith.views();
    let slack_bits = views
        .len()
        .checked_sub(2)
        .and_then(|idx| views.get(idx))
        .map(|v| v.width)
        .ok_or(PackError::LaunchGeometry)?;
    let slack_shift =
        u8::try_from(256_u32.saturating_sub(slack_bits)).map_err(|_| PackError::LaunchGeometry)?;

    let mut advice_rects = Vec::new();
    for group in class.rects().chunks_exact(spans) {
        for (&(first, rect), (start, log)) in group.iter().zip(ranges(capacity)) {
            let start_idx = usize::try_from(start).map_err(|_| PackError::LaunchGeometry)?;
            let span_len = (1_usize << log).min(live.saturating_sub(start_idx));
            if span_len == 0 {
                continue;
            }
            if rect.log_columns > 8 || rect.column + (1_usize << rect.log_columns) > 256 {
                return Err(PackError::LaunchGeometry);
            }
            let log_width = (rect.log_columns + rect.log_rows)
                .checked_sub(log)
                .ok_or(PackError::LaunchGeometry)?;
            let width = 1_usize
                .checked_shl(log_width)
                .ok_or(PackError::LaunchGeometry)?;
            let total_bits = span_len
                .checked_mul(width)
                .ok_or(PackError::LaunchGeometry)?;
            let needed_rows = total_bits.div_ceil(1_usize << rect.log_columns);
            let end_row = usize::try_from(rect.row)
                .ok()
                .and_then(|r| r.checked_add(needed_rows))
                .ok_or(PackError::LaunchGeometry)?;
            if end_row > total_rows {
                return Err(PackError::LaunchGeometry);
            }
            advice_rects.push(AdviceRectDesc {
                row: rect.row,
                start: u32::try_from(start_idx).map_err(|_| PackError::LaunchGeometry)?,
                end: u32::try_from(start_idx + span_len).map_err(|_| PackError::LaunchGeometry)?,
                first_bit: first,
                width: u32::try_from(width).map_err(|_| PackError::LaunchGeometry)?,
                column: u16::try_from(rect.column).map_err(|_| PackError::LaunchGeometry)?,
                log_columns: u16::try_from(rect.log_columns)
                    .map_err(|_| PackError::LaunchGeometry)?,
                pad: 0,
            });
        }
    }

    let mut ptr_blocks = Vec::new();
    let mut ptr_digits = Vec::new();
    let mut source_max = [0_u64; 4];
    source_max[0] = push_pointer_blocks(
        total_rows,
        live,
        0,
        cycle_ptr,
        &mut ptr_blocks,
        &mut ptr_digits,
    )?;
    for (p, base) in tiles.bases().iter().enumerate() {
        source_max[1 + p] = push_pointer_blocks(
            total_rows,
            live,
            (1 + p) as u8,
            base,
            &mut ptr_blocks,
            &mut ptr_digits,
        )?;
    }

    let lane_shift = 6_u32
        .checked_add(tiles.lane_bits())
        .ok_or(PackError::LaunchGeometry)?;
    let mut delta_spans = Vec::new();
    for (span, (start, log)) in ranges(capacity).enumerate() {
        let start_idx = usize::try_from(start).map_err(|_| PackError::LaunchGeometry)?;
        let end_idx = (start_idx + (1_usize << log)).min(live);
        if start_idx >= end_idx {
            continue;
        }
        let span_len = end_idx - start_idx;
        let rect = *tiles.deltas().get(span).ok_or(PackError::LaunchGeometry)?;
        if rect.log_columns > 8 || rect.column + (1_usize << rect.log_columns) > 256 {
            return Err(PackError::LaunchGeometry);
        }
        let width = 1_usize
            .checked_shl(lane_shift)
            .ok_or(PackError::LaunchGeometry)?;
        let total_bits = span_len
            .checked_mul(width)
            .ok_or(PackError::LaunchGeometry)?;
        let needed_rows = total_bits.div_ceil(1_usize << rect.log_columns);
        let end_row = usize::try_from(rect.row)
            .ok()
            .and_then(|r| r.checked_add(needed_rows))
            .ok_or(PackError::LaunchGeometry)?;
        if end_row > total_rows {
            return Err(PackError::LaunchGeometry);
        }
        delta_spans.push(DeltaSpanDesc {
            row: rect.row,
            start: u32::try_from(start_idx).map_err(|_| PackError::LaunchGeometry)?,
            end: u32::try_from(end_idx).map_err(|_| PackError::LaunchGeometry)?,
            column: u16::try_from(rect.column).map_err(|_| PackError::LaunchGeometry)?,
            log_columns: u16::try_from(rect.log_columns).map_err(|_| PackError::LaunchGeometry)?,
            lane_shift,
            pad0: 0,
            pad1: 0,
        });
    }

    Ok(ClassScatterPlan {
        advice_rects,
        ptr_blocks,
        ptr_digits,
        delta_spans,
        mod_words: flavour.modulus(),
        source_max,
        excess_mask,
        live: live_u32,
        old_stride: (expected_accessors * BigintFlavour::WORDS) as u32,
        words: BigintFlavour::WORDS as u32,
        is_inv: u8::from(is_inv),
        slack_shift,
        expected_flavour: flavour.index(),
        accessors: expected_accessors as u8,
    })
}

fn append_advice_descs(buf: &mut Vec<u8>, descs: &[AdviceRectDesc]) -> u64 {
    let off = buf.len() as u64;
    for d in descs {
        buf.extend_from_slice(&d.row.to_le_bytes());
        buf.extend_from_slice(&d.start.to_le_bytes());
        buf.extend_from_slice(&d.end.to_le_bytes());
        buf.extend_from_slice(&d.first_bit.to_le_bytes());
        buf.extend_from_slice(&d.width.to_le_bytes());
        buf.extend_from_slice(&d.column.to_le_bytes());
        buf.extend_from_slice(&d.log_columns.to_le_bytes());
        buf.extend_from_slice(&d.pad.to_le_bytes());
    }
    off
}

fn append_ptr_blocks(buf: &mut Vec<u8>, descs: &[PtrBlockDesc]) -> u64 {
    let off = buf.len() as u64;
    for d in descs {
        buf.extend_from_slice(&d.row.to_le_bytes());
        buf.extend_from_slice(&d.start.to_le_bytes());
        buf.extend_from_slice(&d.end.to_le_bytes());
        buf.extend_from_slice(&d.col_first.to_le_bytes());
        buf.extend_from_slice(&d.col_end.to_le_bytes());
        buf.extend_from_slice(&d.column.to_le_bytes());
        buf.extend_from_slice(&d.log_columns.to_le_bytes());
        buf.extend_from_slice(&d.digit_start.to_le_bytes());
        buf.push(d.digit_count);
        buf.push(d.source_slot);
    }
    off
}

fn append_ptr_digits(buf: &mut Vec<u8>, descs: &[PtrDigitDesc]) -> u64 {
    let off = buf.len() as u64;
    for d in descs {
        buf.extend_from_slice(&d.shift.to_le_bytes());
        buf.extend_from_slice(&d.mask.to_le_bytes());
        buf.extend_from_slice(&d.ind_start.to_le_bytes());
        buf.extend_from_slice(&d.pad.to_le_bytes());
    }
    off
}

fn append_delta_spans(buf: &mut Vec<u8>, descs: &[DeltaSpanDesc]) -> u64 {
    let off = buf.len() as u64;
    for d in descs {
        buf.extend_from_slice(&d.row.to_le_bytes());
        buf.extend_from_slice(&d.start.to_le_bytes());
        buf.extend_from_slice(&d.end.to_le_bytes());
        buf.extend_from_slice(&d.column.to_le_bytes());
        buf.extend_from_slice(&d.log_columns.to_le_bytes());
        buf.extend_from_slice(&d.lane_shift.to_le_bytes());
        buf.extend_from_slice(&d.pad0.to_le_bytes());
        buf.extend_from_slice(&d.pad1.to_le_bytes());
    }
    off
}

/// Derives Xbigint logical advice and scatters advice, cycle pointer, RAM base
/// pointer, and delta bands directly into device-resident `committed_rows` from
/// device-resident [`ResidentBigintPortView`]s, then checks every view's fault latch.
pub(crate) fn scatter_bigint_bands_on_device(
    ctx: &ProofContext,
    rows_offset: u64,
    total_rows: usize,
    placement: &BigintPlacement,
    views: &[ResidentBigintPortView],
    scratch: &DeviceTable<u64>,
) -> Result<(), PackError> {
    if !cfg!(feature = "cuda") {
        return Err(PackError::LaunchGeometry);
    }
    if whir::rows_offset(&ctx.device().plan, total_rows) != Some(rows_offset) {
        return Err(PackError::LaunchGeometry);
    }
    let committed_bytes = total_rows
        .checked_mul(size_of::<BitsRow>())
        .ok_or(PackError::LaunchGeometry)?;
    let end = rows_offset
        .checked_add(committed_bytes as u64)
        .ok_or(PackError::LaunchGeometry)?;
    if end > ctx.device().plan.bytes() {
        return Err(PackError::LaunchGeometry);
    }
    let rows_off_usize = usize::try_from(rows_offset).map_err(|_| PackError::LaunchGeometry)?;
    let committed_addr = ctx.device().arena.wrapping_byte_add(rows_off_usize).addr() as u64;
    scatter_bigint_bands_at_addr(
        ctx,
        committed_addr,
        total_rows,
        placement,
        views,
        scratch,
        None,
    )
}

fn scatter_bigint_bands_at_addr(
    ctx: &ProofContext,
    committed_addr: u64,
    total_rows: usize,
    placement: &BigintPlacement,
    views: &[ResidentBigintPortView],
    scratch: &DeviceTable<u64>,
    rows_lease: Option<&RegionLease>,
) -> Result<(), PackError> {
    if !cfg!(feature = "cuda") {
        return Err(PackError::LaunchGeometry);
    }
    let committed_bytes = total_rows
        .checked_mul(size_of::<BitsRow>())
        .ok_or(PackError::LaunchGeometry)?;
    if !ctx.same_context(&scratch.ctx) || scratch.is_read_only() {
        return Err(PackError::LaunchGeometry);
    }
    let scratch_addr = scratch.device().addr() as u64;
    let scratch_bytes = scratch
        .len()
        .checked_mul(size_of::<u64>())
        .ok_or(PackError::LaunchGeometry)?;
    let scratch_disjoint = scratch_addr.saturating_add(scratch_bytes as u64) <= committed_addr
        || committed_addr.saturating_add(committed_bytes as u64) <= scratch_addr;
    if !scratch_disjoint {
        return Err(PackError::LaunchGeometry);
    }

    let classes = placement.classes();
    if views.len() != classes.len() {
        return Err(PackError::LaunchGeometry);
    }
    let mut matched = Vec::with_capacity(classes.len());
    let mut used = vec![false; views.len()];
    for class in classes {
        let idx = views
            .iter()
            .enumerate()
            .position(|(i, v)| !used[i] && v.ordinal() == class.ordinal())
            .ok_or(PackError::LaunchGeometry)?;
        used[idx] = true;
        let view = &views[idx];
        if view.live() as u64 != class.live() {
            return Err(PackError::LaunchGeometry);
        }
        matched.push((class, view));
    }

    let mut desc_bytes = Vec::new();
    let mut launches = Vec::with_capacity(matched.len());
    for &(class, view) in &matched {
        if class.live() == 0 {
            continue;
        }
        let plan = build_class_scatter_plan(total_rows, class)?;
        let old = view.old().ok_or(PackError::LaunchGeometry)?;
        let headers = view.headers();
        let deltas = view.deltas();
        let fault = view.fault();
        let live = plan.live as usize;
        let expected_old = live
            .checked_mul(plan.old_stride as usize)
            .ok_or(PackError::LaunchGeometry)?;
        let expected_hdr = live.checked_mul(4).ok_or(PackError::LaunchGeometry)?;
        if headers.len() != expected_hdr
            || old.len() != expected_old
            || deltas.len() != expected_hdr
            || fault.is_empty()
        {
            return Err(PackError::LaunchGeometry);
        }
        check_disjoint_device_ranges(
            ctx,
            &[
                (
                    headers.device().addr() as u64,
                    headers.len().saturating_mul(size_of::<u32>()),
                    &headers.ctx,
                ),
                (
                    old.device().addr() as u64,
                    old.len().saturating_mul(size_of::<u64>()),
                    &old.ctx,
                ),
                (
                    deltas.device().addr() as u64,
                    deltas.len().saturating_mul(size_of::<u64>()),
                    &deltas.ctx,
                ),
            ],
            &[
                (
                    scratch.device_mut().addr() as u64,
                    scratch_bytes,
                    scratch.is_read_only(),
                    &scratch.ctx,
                ),
                (
                    fault.device_mut().addr() as u64,
                    fault.len().saturating_mul(size_of::<u32>()),
                    fault.is_read_only(),
                    &fault.ctx,
                ),
            ],
        )?;
        for (addr, bytes) in [
            (
                headers.device().addr() as u64,
                headers.len().saturating_mul(size_of::<u32>()),
            ),
            (
                old.device().addr() as u64,
                old.len().saturating_mul(size_of::<u64>()),
            ),
            (
                deltas.device().addr() as u64,
                deltas.len().saturating_mul(size_of::<u64>()),
            ),
            (
                fault.device().addr() as u64,
                fault.len().saturating_mul(size_of::<u32>()),
            ),
        ] {
            let disjoint = addr.saturating_add(bytes as u64) <= committed_addr
                || committed_addr.saturating_add(committed_bytes as u64) <= addr;
            if !disjoint {
                return Err(PackError::LaunchGeometry);
            }
        }
        let advice_off = append_advice_descs(&mut desc_bytes, &plan.advice_rects);
        let ptr_blocks_off = append_ptr_blocks(&mut desc_bytes, &plan.ptr_blocks);
        let ptr_digits_off = append_ptr_digits(&mut desc_bytes, &plan.ptr_digits);
        let delta_spans_off = append_delta_spans(&mut desc_bytes, &plan.delta_spans);
        let args = ScatterClassArgs {
            committed_rows: committed_addr,
            headers: headers.device().addr() as u64,
            old_words: old.device().addr() as u64,
            deltas: deltas.device().addr() as u64,
            fault: fault.device_mut().addr() as u64,
            advice_rects: if plan.advice_rects.is_empty() {
                0
            } else {
                scratch_addr + advice_off
            },
            ptr_blocks: if plan.ptr_blocks.is_empty() {
                0
            } else {
                scratch_addr + ptr_blocks_off
            },
            ptr_digits: if plan.ptr_digits.is_empty() {
                0
            } else {
                scratch_addr + ptr_digits_off
            },
            delta_spans: if plan.delta_spans.is_empty() {
                0
            } else {
                scratch_addr + delta_spans_off
            },
            total_rows: total_rows as u64,
            excess_mask: plan.excess_mask,
            mod_words: plan.mod_words,
            source_max: plan.source_max,
            live: plan.live,
            old_stride: plan.old_stride,
            words: plan.words,
            advice_count: u32::try_from(plan.advice_rects.len())
                .map_err(|_| PackError::LaunchGeometry)?,
            ptr_block_count: u32::try_from(plan.ptr_blocks.len())
                .map_err(|_| PackError::LaunchGeometry)?,
            delta_span_count: u32::try_from(plan.delta_spans.len())
                .map_err(|_| PackError::LaunchGeometry)?,
            failure_bit: X_SCATTER_FAILURE_BIT,
            is_inv: plan.is_inv,
            slack_shift: plan.slack_shift,
            expected_flavour: plan.expected_flavour,
            accessors: plan.accessors,
        };
        launches.push((view, old, args));
    }

    if !desc_bytes.is_empty() {
        if desc_bytes.len() > scratch_bytes {
            return Err(PackError::LaunchGeometry);
        }
        ctx.write_host_bytes_at(scratch, 0, &desc_bytes)
            .map_err(|_| PackError::LaunchGeometry)?;
    }

    for &(view, old, ref args) in &launches {
        let headers = view.headers();
        let deltas = view.deltas();
        let fault = view.fault();
        let mut leases = vec![
            &scratch.lease,
            &headers.lease,
            &old.lease,
            &deltas.lease,
            &fault.lease,
        ];
        if let Some(lease) = rows_lease {
            leases.push(lease);
        }
        ctx.launch_leases(
            "binary_jolt_x_scatter_bands_launch",
            leases.into_iter(),
            |stream| {
                #[expect(
                    unsafe_code,
                    reason = "all descriptor, port-view, and committed-row ranges are validated on ctx and disjoint"
                )]
                // SAFETY: `args` points into leased `scratch`, `view` tables, and the caller's live committed rows claim.
                unsafe {
                    binary_jolt_x_scatter_bands_launch((&raw const *args).cast::<c_void>(), stream)
                }
            },
        )
        .map_err(|_| PackError::LaunchGeometry)?;
    }

    for &(view, _, _) in &launches {
        view.check_fault().map_err(|_| PackError::KernelFlags {
            flags: X_SCATTER_FAILURE_BIT,
        })?;
    }
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "unit tests assert exact descriptor packing and GPU scatter parity"
)]
mod tests {
    #[cfg(feature = "cuda")]
    use std::array;
    #[cfg(feature = "cuda")]
    use std::env;

    #[cfg(feature = "cuda")]
    use binary_jolt_arith::integer::bigint::{BigintInput, BigintOutputs};
    use binary_jolt_arith::{Addon, Configuration, TraceExponent};
    #[cfg(feature = "cuda")]
    use binary_jolt_prover::bitz::piop::BigintRows;
    use binary_jolt_prover::commitment::transparent::TransparentBits;
    use binary_jolt_prover::plane::BinaryJoltWitness;
    #[cfg(feature = "cuda")]
    use binary_jolt_prover::prover::bigint::ports::write as write_ports_cpu;
    use binary_jolt_prover::prover::ProverPreprocessing;
    #[cfg(feature = "cuda")]
    use binary_jolt_prover::stages::link::ports::PortRecord;
    #[cfg(feature = "cuda")]
    use binary_jolt_prover::state::ProofScope;
    use binary_jolt_prover::test_programs::{program_fixture_under, Program};
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::program::ProgramMode;
    #[cfg(feature = "cuda")]
    use binary_jolt_verifier::stages::reduce::ports::WordSource;
    use binary_jolt_verifier::statement::{CheckedInputs, Statement};
    #[cfg(feature = "cuda")]
    use binary_jolt_verifier::HashSuite;
    #[cfg(feature = "cuda")]
    use common::constants::RAM_START_ADDRESS;

    use super::*;
    #[cfg(feature = "cuda")]
    use crate::device::schedule::ram::ports::history::HistoryIdentity;
    #[cfg(feature = "cuda")]
    use crate::device::schedule::ram::ports::FamilyHistory;
    #[cfg(feature = "cuda")]
    use crate::device::{GpuError, EXPAND};
    #[cfg(feature = "cuda")]
    use crate::{CudaBackend, Shape};

    fn checked_mul_inv(
        mul_live: u64,
        inv_live: u64,
    ) -> (
        Statement,
        ProverPreprocessing<TransparentBits>,
        BinaryJoltWitness,
        BigintHeader,
    ) {
        let config = Configuration::RV64I.with(Addon::Xbigint);
        let (statement, pp, witness) =
            program_fixture_under(Program::CountingLoop, 6, ProgramMode::Committed, config);
        let mut counts = [0_u64; BIGINT_CLASSES];
        counts[0] = mul_live;
        counts[1] = inv_live;
        (
            statement,
            pp,
            witness,
            BigintHeader {
                counts,
                integer_counts: Default::default(),
            },
        )
    }

    // keep: (c) Host Xbigint scatter descriptor planner covers MulMod and InvMod advice, pointer, and delta placements within total_rows
    #[test]
    fn scatter_class_plan_matches_placement_geometry() {
        let (statement, pp, witness, header) = checked_mul_inv(5, 3);
        let checked = CheckedInputs::of_statement(
            pp.verifier(),
            &statement,
            TraceExponent::literal::<8>(),
            witness.layout().log_K_ram() as u8,
            witness.final_pc(),
        )
        .unwrap()
        .with_key_bigint_counts(header)
        .unwrap();
        let placement = checked.families().bigint_placement().unwrap();
        let total_rows = 1_usize << checked.families().placement().log_rows();
        assert_eq!(placement.classes().len(), 2);

        let mul_plan = build_class_scatter_plan(total_rows, &placement.classes()[0]).unwrap();
        assert_eq!(mul_plan.live, 5);
        assert_eq!(mul_plan.old_stride, 12);
        assert_eq!(mul_plan.accessors, 3);
        assert_eq!(mul_plan.is_inv, 0);
        assert_ne!(mul_plan.advice_rects.len(), 0);
        assert_ne!(mul_plan.ptr_blocks.len(), 0);
        assert_ne!(mul_plan.ptr_digits.len(), 0);
        assert_ne!(mul_plan.delta_spans.len(), 0);

        let inv_plan = build_class_scatter_plan(total_rows, &placement.classes()[1]).unwrap();
        assert_eq!(inv_plan.live, 3);
        assert_eq!(inv_plan.old_stride, 8);
        assert_eq!(inv_plan.accessors, 2);
        assert_eq!(inv_plan.is_inv, 1);
        assert_ne!(inv_plan.advice_rects.len(), 0);
        assert_ne!(inv_plan.ptr_blocks.len(), 0);
        assert_ne!(inv_plan.delta_spans.len(), 0);
    }

    // keep: (c) GPU Xbigint band scatter writes advice, cycle/base pointers, and deltas bit-exact with CPU ports::write and latches fault on corrupted delta
    #[cfg(feature = "cuda")]
    #[test]
    fn scatter_bigint_bands_matches_cpu_and_faults_on_bad_delta() {
        let mul = BigintFlavour::from_index(0).unwrap();
        let inv = BigintFlavour::from_index(1).unwrap();
        let (statement, pp, witness, header) = checked_mul_inv(4, 2);
        let log_t = 8_u32;
        let checked = CheckedInputs::of_statement(
            pp.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(log_t)).unwrap(),
            witness.layout().log_K_ram() as u8,
            witness.final_pc(),
        )
        .unwrap()
        .with_key_bigint_counts(header)
        .unwrap();
        let placement = checked.families().bigint_placement().unwrap();
        let log_rows = checked.families().placement().log_rows();
        let total_rows = 1_usize << log_rows;

        let mut rows_arr = BigintRows::fixture_classes();
        let mut mul_headers = Vec::new();
        let mut mul_old = Vec::new();
        let mut mul_deltas = Vec::new();
        let mut mul_port_records = Vec::new();
        let mul_class = IntegerClass::bigint_arithmetic(0).unwrap();
        for i in 0..4_u64 {
            let a = [10 + i * 7, 1, 0, 0];
            let b = [20 + i * 11, 2, 0, 0];
            let c_old = [0x1111_0000 + i, 0x2222, 0, 0];
            let c_new = BigintOutputs::result_from_words(mul, BigintInput::MulMod { a: &a, b: &b })
                .unwrap();
            let delta: [u64; 4] = array::from_fn(|k| c_old[k] ^ c_new[k]);
            let enc = mul_class.encode_mulmod_words(&a, &b).unwrap();
            rows_arr[0].push(enc.logical_words()).unwrap();
            let cycle = (5 + i * 9) as u32;
            let bases = [i as u32 * 4, 4 + i as u32 * 4, 8 + i as u32 * 4];
            mul_headers.extend_from_slice(&[cycle, bases[0], bases[1], bases[2]]);
            mul_old.extend_from_slice(&a);
            mul_old.extend_from_slice(&b);
            mul_old.extend_from_slice(&c_old);
            mul_deltas.extend_from_slice(&delta);
            mul_port_records.push(PortRecord {
                flavour: Some(0),
                cycle: cycle as usize,
                bases: bases.iter().map(|&x| x as usize).collect(),
                words: vec![(WordSource::Increment(2), delta.to_vec().into())],
            });
        }

        let mut inv_headers = Vec::new();
        let mut inv_old = Vec::new();
        let mut inv_deltas = Vec::new();
        let mut inv_port_records = Vec::new();
        let inv_class = IntegerClass::bigint_arithmetic(1).unwrap();
        for i in 0..2_u64 {
            let b = [3 + i * 4, 0, 0, 0];
            let c_old = [0x3333_0000 + i, 0x4444, 0, 0];
            let c_new =
                BigintOutputs::result_from_words(inv, BigintInput::InvMod { b: &b }).unwrap();
            let delta: [u64; 4] = array::from_fn(|k| c_old[k] ^ c_new[k]);
            let enc = inv_class.encode_invmod_words(&b).unwrap();
            rows_arr[1].push(enc.logical_words()).unwrap();
            let cycle = (7 + i * 13) as u32;
            let bases = [4_u32 + i as u32 * 4, 12 + i as u32 * 4];
            inv_headers.extend_from_slice(&[cycle | (1_u32 << 26), bases[0], bases[1], 0]);
            inv_old.extend_from_slice(&b);
            inv_old.extend_from_slice(&c_old);
            inv_deltas.extend_from_slice(&delta);
            inv_port_records.push(PortRecord {
                flavour: Some(0),
                cycle: cycle as usize,
                bases: bases.iter().map(|&x| x as usize).collect(),
                words: vec![(WordSource::Increment(1), delta.to_vec().into())],
            });
        }

        let mut records_arr: Vec<Vec<PortRecord>> = vec![Vec::new(); BIGINT_CLASSES];
        records_arr[0] = mul_port_records;
        records_arr[1] = inv_port_records;
        let mut expected = vec![[0_u64; 4]; total_rows];
        write_ports_cpu(&mut expected, placement, &rows_arr, &records_arr).unwrap();

        let mut shape = Shape::new(log_t, 16, Vec::new());
        let rows_id = shape
            .table::<[u64; 4]>(total_rows, EXPAND..=EXPAND)
            .unwrap();
        let scratch_id = shape.table::<u64>(65_536, EXPAND..=EXPAND).unwrap();
        let id_mh = shape
            .table::<u32>(mul_headers.len(), EXPAND..=EXPAND)
            .unwrap();
        let id_mo = shape.table::<u64>(mul_old.len(), EXPAND..=EXPAND).unwrap();
        let id_md = shape
            .table::<u64>(mul_deltas.len(), EXPAND..=EXPAND)
            .unwrap();
        let id_mf = shape.table::<u32>(2, EXPAND..=EXPAND).unwrap();
        let id_ih = shape
            .table::<u32>(inv_headers.len(), EXPAND..=EXPAND)
            .unwrap();
        let id_io = shape.table::<u64>(inv_old.len(), EXPAND..=EXPAND).unwrap();
        let id_id = shape
            .table::<u64>(inv_deltas.len(), EXPAND..=EXPAND)
            .unwrap();
        let id_if = shape.table::<u32>(2, EXPAND..=EXPAND).unwrap();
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
        let rows_dev = DeviceTable::from_host(ctx, rows_id, &vec![[0_u64; 4]; total_rows]).unwrap();
        let scratch = ctx.reserve(scratch_id, 65_536).unwrap();
        let id = HistoryIdentity {
            proof: ProofScope::fixture().unwrap(),
            cut: 0,
            generation: 1,
            statement: [1; 32],
            program: [2; 32],
            descriptor: [3; 32],
            suite: HashSuite::Sha3_256,
            incoming: [0; 32],
            lowest_address: RAM_START_ADDRESS,
            address_bits: witness.layout().log_K_ram() as u32,
            log_t,
        };
        let views = vec![
            ResidentBigintPortView::from_history(
                id,
                1,
                &placement.classes()[0],
                FamilyHistory::Bigint {
                    headers: DeviceTable::from_host(ctx, id_mh, &mul_headers).unwrap(),
                    old: DeviceTable::from_host(ctx, id_mo, &mul_old).unwrap(),
                    deltas: DeviceTable::from_host(ctx, id_md, &mul_deltas).unwrap(),
                },
                DeviceTable::from_host(ctx, id_mf, &[0_u32, 0]).unwrap(),
            )
            .unwrap(),
            ResidentBigintPortView::from_history(
                id,
                1,
                &placement.classes()[1],
                FamilyHistory::Bigint {
                    headers: DeviceTable::from_host(ctx, id_ih, &inv_headers).unwrap(),
                    old: DeviceTable::from_host(ctx, id_io, &inv_old).unwrap(),
                    deltas: DeviceTable::from_host(ctx, id_id, &inv_deltas).unwrap(),
                },
                DeviceTable::from_host(ctx, id_if, &[0_u32, 0]).unwrap(),
            )
            .unwrap(),
        ];

        // Launch directly onto `rows_dev` via `scatter_into_address` parity path.
        let rows_addr = rows_dev.device_mut().addr() as u64;
        scatter_bigint_bands_at_addr(
            ctx,
            rows_addr,
            total_rows,
            placement,
            &views,
            &scratch,
            Some(&rows_dev.lease),
        )
        .unwrap();
        let actual = rows_dev.to_host().unwrap();
        assert_eq!(actual, expected);

        // Negative check: flipping 1 bit in MulMod delta latches device fault and fails closed.
        let mut bad_deltas = mul_deltas;
        bad_deltas[0] ^= 1;
        ctx.write_host(views[0].deltas(), &bad_deltas).unwrap();
        assert!(matches!(
            scatter_bigint_bands_at_addr(
                ctx,
                rows_addr,
                total_rows,
                placement,
                &views,
                &scratch,
                Some(&rows_dev.lease),
            ),
            Err(PackError::KernelFlags { .. })
        ));
    }
}
