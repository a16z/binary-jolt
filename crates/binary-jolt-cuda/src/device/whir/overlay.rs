//! Device-resident growth-sheet zeroing and sparse family-rectangle overlays
//! onto committed WHIR rows.

use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::BitsRow;
use binary_jolt_prover::family::BandJob;
use rayon::prelude::*;

use super::{rows_offset, FoldedWhirError};
use crate::device::context::ProofContext;
use crate::device::ffi::{bjg_ingress_fill_row, bjg_ingress_overlay_rect};
use crate::device::table::DeviceTable;

pub(super) const MAX_OVERLAY_STRIP_ROWS: usize = 1 << 22;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct IngressFillArgs {
    pub(super) dst: u64,
    pub(super) count: u64,
    pub(super) row: [u64; 4],
}

const _: () = assert!(size_of::<IngressFillArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct IngressOverlayArgs {
    pub(super) dst: u64,
    pub(super) src: u64,
    pub(super) count: u64,
    pub(super) column: u32,
    pub(super) width: u32,
}

const _: () = assert!(size_of::<IngressOverlayArgs>() == 32);

pub(super) fn overlay_strip_capacity(width: usize, slot_bytes: usize) -> usize {
    let slot_words = slot_bytes / 8;
    if width <= 64 {
        let rows_per_word = 64 / width;
        let max_rows = slot_words
            .saturating_mul(rows_per_word)
            .min(MAX_OVERLAY_STRIP_ROWS);
        (max_rows / rows_per_word).max(1) * rows_per_word
    } else {
        let words_per_row = width / 64;
        (slot_words / words_per_row).max(1)
    }
}

pub(super) fn overlay_packed_bytes(width: usize, count: usize) -> usize {
    if width <= 64 {
        let rows_per_word = 64 / width;
        count.div_ceil(rows_per_word) * 8
    } else {
        count * (width / 64) * 8
    }
}

/// Packs `strip` rows of `rect` into `dst` (little-endian `u64` words) and
/// reports whether any bit was non-zero.
fn pack_rect_strip(strip: &[BitsRow], rect: &Rect, dst: &mut [u8]) -> bool {
    const WORDS_PER_TASK: usize = 4096;
    let width = 1_usize << rect.log_columns;
    let nonzero = AtomicBool::new(false);
    if width <= 64 {
        let word_idx = rect.column / 64;
        let bit_off = rect.column % 64;
        let mask = u64::MAX >> (64 - width);
        let rows_per_word = 64 / width;
        let packed_words = strip.len().div_ceil(rows_per_word);
        let out = &mut dst[..packed_words * 8];
        out.par_chunks_mut(WORDS_PER_TASK * 8)
            .enumerate()
            .for_each(|(chunk_idx, bytes)| {
                let first_word = chunk_idx * WORDS_PER_TASK;
                let mut chunk_or = 0_u64;
                for (offset, slot) in bytes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let w = first_word + offset;
                    let base = w * rows_per_word;
                    let end = (base + rows_per_word).min(strip.len());
                    let mut acc = 0_u64;
                    for (slot_i, row) in strip[base..end].iter().enumerate() {
                        let bits = (row[word_idx] >> bit_off) & mask;
                        acc |= bits << (slot_i * width);
                    }
                    chunk_or |= acc;
                    slot.copy_from_slice(&acc.to_le_bytes());
                }
                if chunk_or != 0 {
                    nonzero.store(true, Ordering::Relaxed);
                }
            });
    } else if width == 128 {
        let word_idx = rect.column / 64;
        let out = &mut dst[..strip.len() * 16];
        out.par_chunks_mut(WORDS_PER_TASK * 16)
            .zip(strip.par_chunks(WORDS_PER_TASK))
            .for_each(|(bytes, rows)| {
                let mut chunk_or = 0_u64;
                for (slot, row) in bytes.as_chunks_mut::<16>().0.iter_mut().zip(rows) {
                    let v0 = row[word_idx];
                    let v1 = row[word_idx + 1];
                    chunk_or |= v0 | v1;
                    slot[..8].copy_from_slice(&v0.to_le_bytes());
                    slot[8..16].copy_from_slice(&v1.to_le_bytes());
                }
                if chunk_or != 0 {
                    nonzero.store(true, Ordering::Relaxed);
                }
            });
    } else {
        let out = &mut dst[..strip.len() * 32];
        out.par_chunks_mut(WORDS_PER_TASK * 32)
            .zip(strip.par_chunks(WORDS_PER_TASK))
            .for_each(|(bytes, rows)| {
                let mut chunk_or = 0_u64;
                for (slot, row) in bytes.as_chunks_mut::<32>().0.iter_mut().zip(rows) {
                    chunk_or |= row[0] | row[1] | row[2] | row[3];
                    slot[..8].copy_from_slice(&row[0].to_le_bytes());
                    slot[8..16].copy_from_slice(&row[1].to_le_bytes());
                    slot[16..24].copy_from_slice(&row[2].to_le_bytes());
                    slot[24..32].copy_from_slice(&row[3].to_le_bytes());
                }
                if chunk_or != 0 {
                    nonzero.store(true, Ordering::Relaxed);
                }
            });
    }
    nonzero.load(Ordering::Relaxed)
}

/// Packs a narrow (`width <= 16`) rect strip and trims leading/trailing all-zero
/// `u64` words so padded tails are neither DMA'd nor overlaid.
pub(super) fn pack_narrow_rect_trimmed(
    strip: &[BitsRow],
    column: usize,
    log_columns: u32,
    dst: &mut [u8],
) -> Option<(usize, usize, usize)> {
    let rect = Rect {
        column,
        row: 0,
        log_columns,
        log_rows: 0,
    };
    let width = 1_usize << log_columns;
    let rows_per_word = 64 / width;
    let packed_words = strip.len().div_ceil(rows_per_word);
    if !pack_rect_strip(strip, &rect, dst) {
        return None;
    }
    let chunks = dst[..packed_words * 8].as_chunks::<8>().0;
    let first_w = chunks.iter().position(|c| *c != [0; 8])?;
    let last_w = chunks.iter().rposition(|c| *c != [0; 8])?;
    let trimmed_bytes = (last_w + 1 - first_w) * 8;
    if first_w != 0 {
        dst.copy_within(first_w * 8..(last_w + 1) * 8, 0);
    }
    let first_row = first_w * rows_per_word;
    let end_row = ((last_w + 1) * rows_per_word).min(strip.len());
    Some((first_row, end_row - first_row, trimmed_bytes))
}

/// Zeroes growth sheets `[native_rows .. total_rows)` directly in device-resident
/// `committed rows`.
pub(crate) fn zero_committed_tail(
    ctx: &ProofContext,
    offset: u64,
    native_rows: usize,
    total_rows: usize,
) -> Result<(), FoldedWhirError> {
    if rows_offset(&ctx.device().plan, total_rows) != Some(offset) || native_rows > total_rows {
        return Err(FoldedWhirError::Binding);
    }
    if total_rows == native_rows {
        return Ok(());
    }
    let row_byte_offset = native_rows
        .checked_mul(size_of::<BitsRow>())
        .and_then(|bytes| offset.checked_add(bytes as u64))
        .ok_or(FoldedWhirError::Geometry)?;
    let end = total_rows
        .checked_mul(size_of::<BitsRow>())
        .and_then(|bytes| offset.checked_add(bytes as u64))
        .ok_or(FoldedWhirError::Geometry)?;
    if end > ctx.device().plan.bytes() {
        return Err(FoldedWhirError::Geometry);
    }
    let dst_off = usize::try_from(row_byte_offset).map_err(|_| FoldedWhirError::Geometry)?;
    let fill_args = IngressFillArgs {
        dst: ctx.device().arena.wrapping_byte_add(dst_off).addr() as u64,
        count: (total_rows - native_rows) as u64,
        row: [0; 4],
    };
    ctx.launch_leases("bjg_ingress_fill_row", std::iter::empty(), |stream| {
        // SAFETY: `fill_args.dst` spans `[native_rows .. total_rows)` in `committed rows`.
        unsafe { bjg_ingress_fill_row((&raw const fill_args).cast(), stream) }
    })
    .map_err(FoldedWhirError::from)
}

/// Zeroes growth sheets above `native_rows` (when `zero_tail`) and overlays rendered
/// family `BandJob`s directly onto device-resident `committed rows` using `scratch`
/// as a disjoint double-buffered upload staging slab.
pub(crate) fn overlay_band_jobs(
    ctx: &ProofContext,
    offset: u64,
    native_rows: usize,
    total_rows: usize,
    scratch: &DeviceTable<u64>,
    jobs: &[BandJob<'_>],
    zero_tail: bool,
) -> Result<(), FoldedWhirError> {
    if rows_offset(&ctx.device().plan, total_rows) != Some(offset) || native_rows > total_rows {
        return Err(FoldedWhirError::Binding);
    }
    let total_bytes = total_rows
        .checked_mul(size_of::<BitsRow>())
        .ok_or(FoldedWhirError::Geometry)?;
    let scratch_bytes = scratch
        .len()
        .checked_mul(size_of::<u64>())
        .ok_or(FoldedWhirError::Geometry)?;
    let slot_bytes = (scratch_bytes / 2).min(ctx.device().upload_slot_bytes()) & !255;
    if slot_bytes == 0 {
        return Err(FoldedWhirError::Geometry);
    }

    let mut pipe = ctx.begin_overlay_ingress(offset, total_bytes, scratch, slot_bytes)?;
    if zero_tail && total_rows > native_rows {
        let fill_args = IngressFillArgs {
            dst: pipe.row_addr(native_rows)?,
            count: (total_rows - native_rows) as u64,
            row: [0; 4],
        };
        pipe.launch_compute("bjg_ingress_fill_row", |stream| {
            // SAFETY: `fill_args.dst` spans `[native_rows .. total_rows)` in `committed rows`.
            unsafe { bjg_ingress_fill_row((&raw const fill_args).cast(), stream) }
        })?;
    }

    let mut strip_buf: Vec<BitsRow> = Vec::new();
    for job in jobs {
        let live_rows = job.live_rows();
        if live_rows == 0 {
            continue;
        }
        let rect = job.rect();
        if rect.log_columns > 8 || job.rect_end() > total_rows {
            return Err(FoldedWhirError::Geometry);
        }
        let width = 1_usize << rect.log_columns;
        let rpr = job.rows_per_record();
        let cap = overlay_strip_capacity(width, slot_bytes);
        let target = cap.min(rpr.max(262_144));
        let strip_rows = (target / rpr) * rpr;
        if strip_rows == 0 {
            return Err(FoldedWhirError::Geometry);
        }
        // `rpr` is a power of two, so `rpr.max(16_384)` is always a multiple of `rpr`.
        let sub_chunk = rpr.max(16_384);
        let mut local_row = 0;
        while local_row < live_rows {
            let count = strip_rows.min(live_rows - local_row);
            if strip_buf.len() < count {
                strip_buf.resize(count, [0; 4]);
            }
            let slice = &mut strip_buf[..count];
            if count <= sub_chunk {
                slice.fill([0; 4]);
                job.render_strip(slice, local_row)
                    .map_err(|_| FoldedWhirError::Geometry)?;
            } else {
                slice
                    .par_chunks_mut(sub_chunk)
                    .enumerate()
                    .try_for_each(|(chunk_idx, sub)| {
                        sub.fill([0; 4]);
                        job.render_strip(sub, local_row + chunk_idx * sub_chunk)
                            .map_err(|_| FoldedWhirError::Geometry)
                    })?;
            }
            let base_dst = pipe.row_addr(job.rect_start() + local_row)?;
            let bytes = overlay_packed_bytes(width, count);
            if width <= 16 {
                pipe.send_packed_and_compute(
                    |slot| {
                        Ok(pack_narrow_rect_trimmed(
                            slice,
                            rect.column,
                            rect.log_columns,
                            &mut slot[..bytes],
                        )
                        .map(
                            |(first_row, trimmed_count, trimmed_bytes)| {
                                (trimmed_bytes, (first_row, trimmed_count))
                            },
                        ))
                    },
                    "bjg_ingress_overlay_rect",
                    |dev_slot, (first_row, trimmed_count), stream| {
                        let args = IngressOverlayArgs {
                            dst: base_dst + (first_row as u64) * 32,
                            src: dev_slot,
                            count: trimmed_count as u64,
                            column: rect.column as u32,
                            width: width as u32,
                        };
                        // SAFETY: `dev_slot` holds trimmed rect words and `dst` spans `trimmed_count` rows.
                        unsafe { bjg_ingress_overlay_rect((&raw const args).cast(), stream) }
                    },
                )?;
            } else {
                pipe.send_and_compute(
                    bytes,
                    |slot| Ok(pack_rect_strip(slice, &rect, slot)),
                    "bjg_ingress_overlay_rect",
                    |dev_slot, stream| {
                        let args = IngressOverlayArgs {
                            dst: base_dst,
                            src: dev_slot,
                            count: count as u64,
                            column: rect.column as u32,
                            width: width as u32,
                        };
                        // SAFETY: `dev_slot` holds packed rect words and `dst` spans `count` rows.
                        unsafe { bjg_ingress_overlay_rect((&raw const args).cast(), stream) }
                    },
                )?;
            }
            local_row += count;
        }
    }
    Ok(())
}
