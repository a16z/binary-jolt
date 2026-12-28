//! Flat chunk-major pointer read tables over a port family's local lanes.

use super::tables::TableKey;
use super::{port, port_error};
use crate::stages::link::RecordPrepareError;
use binary_jolt_arith::WORD_BYTES;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::link::pointer::{AuxRead, PointerChunk, PointerLayout};
use binary_jolt_verifier::stages::reduce::ports::{
    CarryKind, CyclePoint, Functional, PortFamily, PortPoints, PortReads, StraddlePoint,
    StraddleRead,
};
use jolt_field::{One, Zero, F128};
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq)]
enum EqSource {
    Ram,
    Cycle(CyclePoint),
    Straddle,
}

/// Per-family equality-table cache shared across pointer tables.
#[derive(Default)]
pub(super) struct PointerCache {
    eqs: Vec<((EqSource, usize, usize), Vec<F128>)>,
    bit_weights: Option<[F128; 64]>,
}

impl PointerCache {
    fn eq(
        &mut self,
        source: EqSource,
        point: &[F128],
        bits: Range<usize>,
    ) -> Result<&[F128], RecordPrepareError> {
        let key = (source, bits.start, bits.end);
        if let Some(pos) = self.eqs.iter().position(|(k, _)| *k == key) {
            return Ok(&self.eqs[pos].1);
        }
        let slice = point
            .get(bits)
            .ok_or_else(|| port_error("pointer chunk exceeds point dimension"))?;
        let table = equality_table(slice)?;
        self.eqs.push((key, table));
        Ok(&self.eqs[self.eqs.len() - 1].1)
    }

    fn bit_weights(&mut self, r_bit: &[F128]) -> Result<&[F128; 64], RecordPrepareError> {
        if let Some(ref weights) = self.bit_weights {
            return Ok(weights);
        }
        let weights: [F128; 64] = equality_table(r_bit)?
            .try_into()
            .map_err(|_| port_error("r_bit must have 6 coordinates"))?;
        Ok(self.bit_weights.insert(weights))
    }
}

/// Maps `Functional::Head { port, entry }` to `(chunk_index, incoming, outgoing)`
/// matching `PointerFactorPlan::new(layout, lane_bits)`.
fn head_entry(
    layout: &PointerLayout,
    lane_bits: usize,
    entry: usize,
) -> Option<(usize, usize, usize)> {
    let mut count = 0;
    let mut can_carry = false;
    for (chunk_idx, chunk) in layout.chunks().iter().enumerate() {
        let varies = chunk.bits.start < lane_bits;
        for incoming in 0..2 {
            if incoming == 1 && !can_carry {
                continue;
            }
            for outgoing in 0..2 {
                if outgoing == 1 && (chunk.bits.end == layout.bits() || (incoming == 0 && !varies))
                {
                    continue;
                }
                if count == entry {
                    return Some((chunk_idx, incoming, outgoing));
                }
                count += 1;
            }
        }
        can_carry |= varies;
    }
    None
}

fn broadcast(vals: Vec<F128>, width: usize) -> Vec<F128> {
    if width == 1 {
        return vals;
    }
    let mut out = Vec::with_capacity(vals.len() * width);
    for v in vals {
        out.resize(out.len() + width, v);
    }
    out
}

/// Flat chunk-major pointer read across all local lanes of one pointer column.
/// Active chunks are stored contiguously as `[digit * width + lane]`, with the
/// constant vector folded into the first active chunk when any chunk is active.
pub(super) struct PointerTable {
    bits: usize,
    width: usize,
    constant: Vec<F128>,
    chunks: Vec<(usize, usize, usize)>,
    digits: Vec<F128>,
}

impl PointerTable {
    pub(super) fn new(
        layout: &PointerLayout,
        key: &TableKey,
        family: &PortFamily,
        points: &PortPoints,
        functional: Functional,
        reads: &PortReads,
        cache: &mut PointerCache,
    ) -> Result<Self, RecordPrepareError> {
        let read = (reads.read(family, functional).map_err(port)?)
            .ok_or_else(|| port_error("a pointer functional without a read"))?;
        let width = 1usize << key.width();
        let chunk_at = |idx: usize| -> Result<&PointerChunk, RecordPrepareError> {
            layout
                .chunks()
                .get(idx)
                .ok_or_else(|| port_error("pointer chunk out of bounds"))
        };
        let straddle_r3 = || -> Result<&[F128], RecordPrepareError> {
            Ok(&points
                .straddle
                .as_ref()
                .ok_or_else(|| port_error("missing straddle points"))?
                .r_3)
        };
        let eq_table = |cache: &mut PointerCache,
                        source: EqSource,
                        point: &[F128],
                        chunk_idx: usize,
                        mirrored: bool|
         -> Result<Self, RecordPrepareError> {
            let chunk = chunk_at(chunk_idx)?;
            let eq = cache.eq(source, point, chunk.bits.clone())?;
            let mask = eq.len() - 1;
            let vals = if mirrored {
                (0..eq.len()).map(|d| eq[d ^ mask]).collect()
            } else {
                eq.to_vec()
            };
            Ok(Self::from_single_chunk(
                layout,
                chunk,
                width,
                broadcast(vals, width),
            ))
        };
        match functional {
            Functional::Head { port, entry } => {
                let port_lanes = family.port_lane_bits(port);
                let (chunk_idx, incoming, outgoing) = head_entry(layout, port_lanes, entry)
                    .ok_or_else(|| port_error("a head read outside its entries"))?;
                let chunk = chunk_at(chunk_idx)?;
                let radix = layout.radix(chunk);
                let eq = cache.eq(EqSource::Ram, &points.a_ram, chunk.bits.clone())?;
                let (lo, hi) = (chunk.bits.start, chunk.bits.end.min(port_lanes));
                let lane_mask = if lo < hi {
                    (1usize << (hi - lo)) - 1
                } else {
                    0
                };
                let mut digits = vec![F128::zero(); radix * width];
                for lane_idx in 0..width {
                    let shift = incoming + ((key.lane(lane_idx) >> lo) & lane_mask);
                    if outgoing == 0 {
                        for (d, &v) in eq[shift..].iter().enumerate() {
                            digits[d * width + lane_idx] = v;
                        }
                    } else {
                        let start = radix - shift;
                        for (i, &v) in eq[..shift].iter().enumerate() {
                            digits[(start + i) * width + lane_idx] = v;
                        }
                    }
                }
                Ok(Self::from_single_chunk(layout, chunk, width, digits))
            }
            Functional::Carry {
                chunk,
                kind,
                addend,
                ..
            } => {
                let chunk = chunk_at(chunk)?;
                let radix = layout.radix(chunk);
                let mut vals = vec![F128::zero(); radix];
                match kind {
                    CarryKind::Generate => vals[radix.saturating_sub(addend)..].fill(F128::one()),
                    CarryKind::Propagate => {
                        if let Some(slot) = (radix - 1)
                            .checked_sub(addend)
                            .and_then(|idx| vals.get_mut(idx))
                        {
                            *slot = F128::one();
                        }
                    }
                }
                Ok(Self::from_single_chunk(
                    layout,
                    chunk,
                    width,
                    broadcast(vals, width),
                ))
            }
            Functional::Address { chunk, delta, .. } => {
                let chunk = chunk_at(chunk)?;
                let radix = layout.radix(chunk);
                let bit_weights = cache.bit_weights(&points.r_bit)?;
                let bit_start = WORD_BYTES.ilog2() as usize + chunk.bits.start;
                let mut lifts = vec![F128::zero(); radix];
                for b in 0..chunk.bits.len() {
                    let w = bit_weights.get(bit_start + b).copied().unwrap_or_default();
                    let half = 1usize << b;
                    let (lo, hi) = lifts[..2 * half].split_at_mut(half);
                    for (dst, &src) in hi.iter_mut().zip(lo.iter()) {
                        *dst = src + w;
                    }
                }
                let mask = radix - 1;
                let addend = (((family.ram.lowest_address() / WORD_BYTES) >> chunk.bits.start)
                    & mask as u64) as usize;
                let vals = (0..radix)
                    .map(|d| {
                        let base = d + addend;
                        if delta {
                            lifts[(base + 1) & mask] + lifts[base & mask]
                        } else {
                            lifts[base & mask]
                        }
                    })
                    .collect();
                Ok(Self::from_single_chunk(
                    layout,
                    chunk,
                    width,
                    broadcast(vals, width),
                ))
            }
            Functional::Direct { chunk, .. } => {
                eq_table(cache, EqSource::Ram, &points.a_ram, chunk, false)
            }
            Functional::Mirror { chunk, .. } => {
                eq_table(cache, EqSource::Ram, &points.a_ram, chunk, true)
            }
            Functional::Cycle { point, chunk } => eq_table(
                cache,
                EqSource::Cycle(point),
                points.cycle(point),
                chunk,
                false,
            ),
            Functional::Straddle(StraddleRead::Cycle {
                point: StraddlePoint::Link,
                chunk,
            }) => eq_table(cache, EqSource::Straddle, straddle_r3()?, chunk, false),
            Functional::Straddle(StraddleRead::Mirror { chunk }) => {
                eq_table(cache, EqSource::Straddle, straddle_r3()?, chunk, true)
            }
            Functional::Padding { .. }
            | Functional::Straddle(StraddleRead::Padding | StraddleRead::Base) => {
                Ok(Self::from_dense(layout, width, &read))
            }
            Functional::Word(_) | Functional::Flag(_) => {
                Err(port_error("a pointer functional without a read"))
            }
        }
    }

    fn from_single_chunk(
        layout: &PointerLayout,
        chunk: &PointerChunk,
        width: usize,
        digits: Vec<F128>,
    ) -> Self {
        let active = if layout.is_affine() {
            digits[width..]
                .chunks_exact(width)
                .any(|row| row != &digits[..width])
        } else {
            digits.iter().any(|v| !v.is_zero())
        };
        let (constant, chunks, digits) = if active {
            (
                Vec::new(),
                vec![(chunk.bits.start, layout.radix(chunk) - 1, 0)],
                digits,
            )
        } else {
            let c = if layout.is_affine() {
                digits[..width].to_vec()
            } else {
                vec![F128::zero(); width]
            };
            (c, Vec::new(), Vec::new())
        };
        Self {
            bits: layout.bits(),
            width,
            constant,
            chunks,
            digits,
        }
    }

    fn from_dense(layout: &PointerLayout, width: usize, read: &AuxRead) -> Self {
        let constant = read.constant();
        let weights = read.weights();
        let mut chunks = Vec::new();
        let mut digits = Vec::new();
        for chunk in layout.chunks() {
            let slice = weights.get(chunk.columns.clone()).unwrap_or_default();
            if slice.iter().all(Zero::is_zero) {
                continue;
            }
            let radix = layout.radix(chunk);
            let offset = digits.len();
            let base = if chunks.is_empty() {
                constant
            } else {
                F128::zero()
            };
            digits.reserve(radix * width);
            for digit in 0..radix {
                let weight = digit
                    .checked_sub(layout.first_digit())
                    .and_then(|index| slice.get(index).copied())
                    .unwrap_or_default();
                digits.resize(digits.len() + width, base + weight);
            }
            chunks.push((chunk.bits.start, radix - 1, offset));
        }
        Self {
            bits: layout.bits(),
            width,
            constant: if chunks.is_empty() {
                vec![constant; width]
            } else {
                Vec::new()
            },
            chunks,
            digits,
        }
    }

    pub(super) fn bits(&self) -> usize {
        self.bits
    }

    /// Returns `(shift, mask, radix, dict)` when the pointer read depends on a
    /// single chunk whose radix fits in `u8` (`<= 256`), enabling dictionary storage.
    pub(super) fn single_chunk(&self) -> Option<(usize, usize, usize, &[F128])> {
        let &[(shift, mask, offset)] = self.chunks.as_slice() else {
            return None;
        };
        let radix = mask + 1;
        if radix > 256 || offset != 0 || self.digits.len() != radix * self.width {
            return None;
        }
        Some((shift, mask, radix, &self.digits))
    }

    /// Returns the constant lane row when the pointer read touches no chunks.
    pub(super) fn constant_row(&self) -> Option<&[F128]> {
        self.chunks.is_empty().then_some(self.constant.as_slice())
    }

    pub(super) fn into_constant(self) -> Vec<F128> {
        self.constant
    }

    pub(super) fn into_digits(self) -> Vec<F128> {
        self.digits
    }

    /// Iterates active chunks as `(shift, mask, radix, dict)` in layout order,
    /// with `dict` stored digit-major (`radix * width` entries) and the read's
    /// constant folded once into the first active chunk.
    pub(super) fn chunks(&self) -> impl ExactSizeIterator<Item = (usize, usize, usize, &[F128])> {
        self.chunks.iter().map(|&(shift, mask, offset)| {
            let radix = mask + 1;
            let len = radix * self.width;
            (shift, mask, radix, &self.digits[offset..offset + len])
        })
    }

    #[inline]
    pub(super) fn fill(&self, value: usize, lanes: &mut [F128]) -> Result<(), RecordPrepareError> {
        if value >> self.bits != 0 {
            return Err(port_error("a pointer outside its layout"));
        }
        match self.chunks.as_slice() {
            [] => lanes.copy_from_slice(&self.constant),
            &[(shift, mask, offset)] => {
                let start = offset + ((value >> shift) & mask) * self.width;
                lanes.copy_from_slice(&self.digits[start..start + self.width]);
            }
            chunks if self.width == 1 => {
                let mut sum = F128::zero();
                for &(shift, mask, offset) in chunks {
                    sum += self.digits[offset + ((value >> shift) & mask)];
                }
                lanes[0] = sum;
            }
            [(shift0, mask0, offset0), rest @ ..] => {
                let start0 = offset0 + ((value >> shift0) & mask0) * self.width;
                lanes.copy_from_slice(&self.digits[start0..start0 + self.width]);
                for &(shift, mask, offset) in rest {
                    let start = offset + ((value >> shift) & mask) * self.width;
                    for (dst, &src) in lanes
                        .iter_mut()
                        .zip(&self.digits[start..start + self.width])
                    {
                        *dst += src;
                    }
                }
            }
        }
        Ok(())
    }
}
