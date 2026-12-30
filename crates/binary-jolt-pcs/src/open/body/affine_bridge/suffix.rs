//! Fold the constant suffix of a clear bridge as a single group.
//! Inside a constant region the two neighbors of every affine gather
//! cancel. Each fold can move the boundary right by at most one group.
//! Keep that margin, sum the remaining weights into the last retained
//! group, and recover the individual folded weights at the level boundary.

use super::{PhiTables, RoundState, SampleWeight};
use crate::rounds::MAX_AFFINE_BLOCK_LEN;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::whir::error::{try_vec, WhirError, WhirPart};
use jolt_field::F128;
use rayon::prelude::*;

const WEIGHTS: WhirPart = WhirPart::CyclePoint;
const ZERO: F128 = F128::from_raw(0);

/// Index a pair by its lane, then the rest of the low equality table,
/// then its high index. Summing out any of those indices leaves exactly
/// the equality weights on the other two, even for Boolean coordinates.
pub(super) struct Suffix {
    pub(super) pairs: usize,
    pub(super) extra: Vec<F128>,
    pub(super) point: Vec<F128>,
    columns: Vec<F128>,
    middle: Vec<F128>,
    high: Vec<F128>,
    samples: Vec<(Vec<F128>, Vec<F128>)>,
}

fn copied(x: &[F128]) -> Result<Vec<F128>, WhirError> {
    let mut out = try_vec(WEIGHTS, x.len())?;
    out.extend_from_slice(x);
    Ok(out)
}

fn group_sum(x: &[F128], stride: usize) -> Result<Vec<F128>, WhirError> {
    let mut sums = try_vec(WEIGHTS, stride)?;
    sums.resize(stride, ZERO);
    for group in x.chunks_exact(stride) {
        for (d, s) in sums.iter_mut().zip(group) {
            *d += *s;
        }
    }
    Ok(sums)
}

fn dot(a: &[F128], b: &[F128]) -> F128 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

impl Suffix {
    pub(super) fn plan(
        rows: &[[u64; 4]],
        phi: &PhiTables,
        low: &[F128],
        high: &[F128],
        samples: &[SampleWeight],
        k: usize,
    ) -> Result<Option<Self>, WhirError> {
        let n = rows.len();
        if k < 2 || n < 1 << 18 || rows[n - n / 16] != rows[n - 1] {
            return Ok(None);
        }
        let lanes = 1usize << k;
        let half = lanes / 2;
        const TILE: usize = 4096;
        let last = rows[n - 1];
        let first = rows
            .par_chunks_exact(TILE)
            .enumerate()
            .find_last(|(_, slab)| slab.iter().any(|x| *x != last))
            .map_or(0, |(i, _)| (i + 1) * TILE);
        // The pass and the fold can run on different pools. Every
        // legal block length divides this alignment.
        let align = MAX_AFFINE_BLOCK_LEN.max(low.len());
        let pairs = (first + (k + 1) * half).next_multiple_of(align);
        if pairs > n - n / 16 {
            return Ok(None);
        }
        let high = &high[pairs / low.len()..];
        let high_sum = high.iter().copied().sum::<F128>();
        let lane = group_sum(low, half)?;
        let mut middle = try_vec(WEIGHTS, low.len() / half)?;
        middle.extend(
            low.chunks_exact(half)
                .map(|g| g.iter().copied().sum::<F128>()),
        );
        let project = |x| {
            let [d, b] = phi.evaluate(x);
            [d + b, b]
        };
        let mut extra = try_vec(WEIGHTS, lanes)?;
        for &w in &lane {
            extra.extend(project(w * high_sum));
        }
        let mut kept = try_vec(WEIGHTS, samples.len())?;
        for sample in samples {
            let (lo, hi) = sample.tables();
            let hi = &hi[2 * pairs / lo.len()..];
            let scale = hi.iter().copied().sum::<F128>();
            for (w, x) in extra.iter_mut().zip(group_sum(lo, lanes)?) {
                *w += x * scale;
            }
            kept.push((copied(lo)?, copied(hi)?));
        }
        // Phi is binary linear. Store its values on the 128 basis
        // inputs at each lane. After the draws we only need one map.
        let mut columns = try_vec(WEIGHTS, 128 * lanes)?;
        for bit in 0..128 {
            let e = F128::from_raw(1u128 << bit);
            for &w in &lane {
                columns.extend(project(w * e));
            }
        }
        Ok(Some(Self {
            pairs,
            extra,
            point: try_vec(WEIGHTS, k)?,
            columns,
            middle,
            high: copied(high)?,
            samples: kept,
        }))
    }

    pub(super) fn restore(self, state: &mut RoundState) -> Result<(), WhirError> {
        let beta =
            equality_table(&self.point).map_err(|_| WhirError::Allocation { part: WEIGHTS })?;
        let lanes = beta.len();
        let start = state.message.len();
        for (actual, expected) in [
            (lanes, self.extra.len()),
            (start, self.pairs / (self.extra.len() / 2)),
            (state.weight.len(), start),
        ] {
            if actual != expected {
                return Err(WhirError::Shape {
                    part: WEIGHTS,
                    expected,
                    actual,
                });
            }
        }
        let mut table = try_vec(WEIGHTS, 16 * 256)?;
        for byte in self.columns.chunks_exact(8 * lanes) {
            let base = table.len();
            table.push(ZERO);
            for bits in byte.chunks_exact(lanes) {
                let x = dot(bits, &beta);
                for i in base..table.len() {
                    table.push(table[i] + x);
                }
            }
        }
        let mut samples = try_vec(WEIGHTS, self.samples.len())?;
        for (lo, hi) in self.samples {
            let mut collapsed = try_vec(WEIGHTS, lo.len() / lanes)?;
            collapsed.extend(lo.chunks_exact(lanes).map(|v| dot(v, &beta)));
            samples.push((collapsed, hi));
        }

        let constant = state.message[start - 1];
        let groups = self.high.len() * self.middle.len();
        for output in [&mut state.message, &mut state.weight] {
            output
                .try_reserve_exact(groups)
                .map_err(|_| WhirError::Allocation {
                    part: WhirPart::FinalValues,
                })?;
        }
        state.weight[start - 1] += dot(&self.extra, &beta);
        state.message.resize(start + groups, constant);
        state.weight.resize(start + groups, ZERO);
        state.weight[start..]
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, dst)| {
                let e = self.middle[i % self.middle.len()] * self.high[i / self.middle.len()];
                let mut w = ZERO;
                for (j, byte) in e.to_raw().to_le_bytes().into_iter().enumerate() {
                    w += table[j * 256 + usize::from(byte)];
                }
                for (lo, hi) in &samples {
                    w += lo[i % lo.len()] * hi[i / lo.len()];
                }
                *dst = w;
            });
        Ok(())
    }
}
