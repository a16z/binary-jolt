//! Univariate out-of-domain samples (`docs/book/src/02-commitment.md`).
//! A message `g` in `μ_g` variables is read as `ĝ(X) = Σ_t g[t]·X_t(X)`,
//! and its sample at `z ∈ H` is the linear claim with weight `X_t(z)`.

use super::challenge::draw_element;
use super::code::STEPS;
use super::error::{try_vec, WhirError, WhirPart};
use super::field::OpeningElement;
use super::lanes::SamplePrefix;
use jolt_field::{One, Ring, Zero, F128};
use jolt_transcript::FieldTranscript;
use std::ops::Range;

/// `Ŵ_0(z), …, Ŵ_{m−1}(z)` into `y` of length `m <= 33` at any `z ∈ H`,
/// from `Ŵ_0(z) = z` by the recurrence `Ŵ_{l+1} = κ_l·(Ŵ_l^2 + Ŵ_l)`: two
/// products per step and no table.
pub fn sample_coordinates(z: OpeningElement, y: &mut [OpeningElement]) {
    let Some((first, rest)) = y.split_first_mut() else {
        return;
    };
    let mut w = z;
    *first = w;
    for (slot, kappa) in rest.iter_mut().zip(&STEPS) {
        w = OpeningElement::from_raw(*kappa) * (w.square() + w);
        *slot = w;
    }
}

/// `W~_z(ξ) = Π_{l<μ} (1 + ξ_l + ξ_l·Ŵ_l(z))`: the multilinear extension of
/// the sample weight `t ↦ X_t(z)` at `ξ`, with `μ = ξ.len()`. One product
/// per variable after the coordinates. `None` past 33 variables.
pub fn sample_weight(z: OpeningElement, xi: &[OpeningElement]) -> Option<OpeningElement> {
    let mut w = [OpeningElement::zero(); 33];
    let w = w.get_mut(..xi.len())?;
    sample_coordinates(z, w);
    Some(
        xi.iter()
            .zip(w.iter())
            .fold(OpeningElement::one(), |acc, (&x, &w)| {
                acc * (OpeningElement::one() + x + x * w)
            }),
    )
}

/// `ĝ(z) = Σ_t g[t]·X_t(z)` for a message `g` of `2^m` values, `m <= 33`, by
/// folding one variable at a time, low first: `g'[t] = g[2t] + Ŵ_l(z)·g[2t+1]`.
/// About `2^m` products; a reference for tests and the prover's split form.
/// `None` when the length is not a power of two of at most 33 variables.
#[cfg(any(test, feature = "test-utils"))]
pub fn sample_value(z: OpeningElement, g: &[OpeningElement]) -> Option<OpeningElement> {
    if !g.len().is_power_of_two() {
        return None;
    }
    let m = g.len().trailing_zeros() as usize;
    let mut w = [OpeningElement::zero(); 33];
    let w = w.get_mut(..m)?;
    sample_coordinates(z, w);
    let mut folded = g.to_vec();
    for &wl in w.iter() {
        folded = folded
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[even, odd]| even + wl * odd)
            .collect();
    }
    folded.first().copied()
}

/// Adds `scale·X_t` to `out[i]` for `t = from + i`, where `X_t = Π_(l ∈ bits(t), l < |w|)
/// w[l]`: one product per entry after a table of the low ten bits.
pub(crate) fn add_basis_run(
    w: &[OpeningElement],
    scale: OpeningElement,
    from: u64,
    out: &mut [OpeningElement],
) {
    let (low, high) = w.split_at(w.len().min(10));
    let mut table = vec![scale];
    for &w in low {
        let doubled = table.iter().map(|&x| x * w).collect::<Vec<_>>();
        table.extend(doubled);
    }
    let mask = (table.len() - 1) as u64;
    let bits = low.len() as u32;
    let mut at = (u64::MAX, OpeningElement::zero());
    for (t, slot) in (from..).zip(out.iter_mut()) {
        if t >> bits != at.0 {
            let set = high
                .iter()
                .enumerate()
                .filter(|&(l, _)| (t >> bits) >> l & 1 == 1);
            at = (
                t >> bits,
                set.fold(OpeningElement::one(), |acc, (_, &w)| acc * w),
            );
        }
        *slot += at.1 * table.get((t & mask) as usize).copied().unwrap_or_default();
    }
}

/// A weight of product form on a level's flat coordinates: `scale·Π_l factors[l][x_l]`
/// on `at + x` for `x < len`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub at: u64,
    pub len: u64,
    pub scale: OpeningElement,
    pub factors: Vec<[OpeningElement; 2]>,
}

impl Run {
    /// [`add_basis_run`]'s weight `scale·X_t` on `t ∈ range`, one run per block that
    /// starts at a multiple of a power of two at least its length, where
    /// `X_(s+x) = X_s·X_x`: a single run from a power of two `from >= len`.
    pub fn basis(w: &[OpeningElement], scale: OpeningElement, range: Range<u64>) -> Vec<Self> {
        let one = OpeningElement::one();
        let (mut runs, Range { start: mut at, end }) = (Vec::new(), range);
        while at < end {
            let len = (end - at).min(1u64.checked_shl(at.trailing_zeros()).unwrap_or(u64::MAX));
            let set = w
                .iter()
                .take(64)
                .enumerate()
                .filter(|&(l, _)| at >> l & 1 == 1);
            let bits = (len - 1).bit_width() as usize;
            runs.push(Self {
                at,
                len,
                scale: set.fold(scale, |acc, (_, &w)| acc * w),
                factors: (0..bits)
                    .map(|l| [one, w.get(l).copied().unwrap_or(one)])
                    .collect(),
            });
            at += len;
        }
        runs
    }

    /// `ClosingIdentityMismatch` unless the factors span the length: `len <= 2^|factors|`.
    pub fn check(&self) -> Result<(), WhirError> {
        let bits = u32::try_from(self.factors.len()).ok();
        let high = |bits| self.len.saturating_sub(1).checked_shr(bits);
        if bits.is_none_or(|bits| high(bits).is_none_or(|high| high == 0)) {
            Ok(())
        } else {
            Err(WhirError::ClosingIdentityMismatch)
        }
    }

    /// The weights on `at..at + len`, after [`Self::check`]; a length past memory is a
    /// typed error.
    pub fn values(&self) -> Result<Vec<OpeningElement>, WhirError> {
        self.check()?;
        let part = WhirPart::Levels;
        let len = usize::try_from(self.len).map_err(|_| WhirError::LengthOverflow { part })?;
        let mut values = try_vec(part, len.max(1))?;
        values.push(self.scale);
        for &[f0, f1] in &self.factors {
            let n = values.len();
            values.extend_from_within(..n.min(len.saturating_sub(n)));
            let (low, high) = values.split_at_mut(n);
            for (high, &low) in high.iter_mut().zip(low.iter()) {
                *high = low * f1;
            }
            if f0 != OpeningElement::one() {
                for low in low {
                    *low *= f0;
                }
            }
        }
        values.truncate(len);
        Ok(values)
    }
}

/// Attempts at an invertible pad matrix before the draw fails.
const MATRIX_ATTEMPTS: usize = 4;

/// The two samples of a private root at `z_1, z_2`:
/// `y_j = Σ_(t<N) X_t(z_j)·v[t] + Σ_h J[j,h]·R_h`, where `v` is the lanes'
/// flat vector (`t = l·s + u` for lane `u` and row `s`) and the pads
/// `R_1, R_2` sit at flat positions `N` and `N + 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaddedSamples {
    coordinates: [[OpeningElement; 33]; 2],
    matrix: [[OpeningElement; 2]; 2],
    prefix: SamplePrefix,
}

impl PaddedSamples {
    /// Draws `z_1, z_2`, then the four entries of `J` in row order, drawing
    /// the whole matrix again while its determinant is zero.
    pub fn draw<T: FieldTranscript<F128>>(
        transcript: &mut T,
        prefix: SamplePrefix,
    ) -> Result<Self, WhirError> {
        let mut coordinates = [[OpeningElement::zero(); 33]; 2];
        for coordinates in &mut coordinates {
            sample_coordinates(draw_element(transcript)?, coordinates);
        }
        for _ in 0..MATRIX_ATTEMPTS {
            let mut row =
                || Ok::<_, WhirError>([draw_element(transcript)?, draw_element(transcript)?]);
            let matrix = [row()?, row()?];
            let [[a, b], [c, d]] = matrix;
            if a * d != b * c {
                return Ok(Self {
                    coordinates,
                    matrix,
                    prefix,
                });
            }
        }
        Err(WhirError::Transcript)
    }

    /// `N`: the pads sit at flat positions `N` and `N + 1`.
    pub fn prefix(&self) -> u64 {
        self.prefix.get()
    }

    /// `z_1, z_2`.
    pub fn points(&self) -> [OpeningElement; 2] {
        self.coordinates.map(|coordinates| coordinates[0])
    }

    /// `J`, by rows.
    pub fn matrix(&self) -> [[OpeningElement; 2]; 2] {
        self.matrix
    }

    /// The product factors `(1, Ŵ_l(z_j))` of sample `j`'s weight below `N` on its first
    /// `n` bits, for [`shifted_sum`](crate::points::shifted_sum).
    pub fn factors(&self, j: usize, n: usize) -> Vec<[OpeningElement; 2]> {
        let coordinates = self.coordinates.get(j).map_or(&[][..], |c| c.as_slice());
        let one = OpeningElement::one();
        let w = coordinates
            .iter()
            .map(|&w| [one, w])
            .chain(std::iter::repeat([one, OpeningElement::zero()]));
        w.take(n).collect()
    }

    /// Sample `j`'s weight times `scale` from flat coordinate `from` on: [`Run`]s of
    /// `X_t(z_j)` below `N`, then the cells `J[j,h]` of the pads at or after `from`.
    pub fn tail(
        &self,
        j: usize,
        scale: OpeningElement,
        from: u64,
    ) -> (Vec<Run>, Vec<(u64, OpeningElement)>) {
        let (Some(coordinates), Some(row)) = (self.coordinates.get(j), self.matrix.get(j)) else {
            return (Vec::new(), Vec::new());
        };
        let prefix = self.prefix.get();
        let runs = Run::basis(coordinates, scale, from..prefix.max(from));
        let pads = (prefix..).zip(row).filter(|&(t, _)| t >= from);
        (runs, pads.map(|(t, &entry)| (t, scale * entry)).collect())
    }

    /// Adds `scale` times sample `j`'s weight on flat coordinate `t = from + i` to `out[i]`:
    /// `X_t(z_j)` below `N`, `J[j,h]` on pad `h`, and zero on the masks, seeds and slack.
    pub fn add_run(&self, j: usize, scale: OpeningElement, from: u64, out: &mut [OpeningElement]) {
        let (Some(coordinates), Some(row)) = (self.coordinates.get(j), self.matrix.get(j)) else {
            return;
        };
        let below = usize::try_from(self.prefix.get().saturating_sub(from)).unwrap_or(usize::MAX);
        let (samples, pads) = out.split_at_mut(below.min(out.len()));
        add_basis_run(coordinates, scale, from, samples);
        let skipped = usize::try_from(from.saturating_sub(self.prefix.get())).unwrap_or(usize::MAX);
        for (slot, entry) in pads.iter_mut().zip(row.iter().skip(skipped)) {
            *slot += scale * entry;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (e) a sample over a non-power-of-two coefficient length is refused
    #[test]
    fn sample_value_rejects_three_coefficients() {
        let (z, g) = (OpeningElement::from_raw(0x1234), [OpeningElement::one(); 3]);
        assert_eq!(sample_value(z, &g[..1]), g.first().copied());
        assert_eq!(sample_value(z, &g), None);
    }
}
