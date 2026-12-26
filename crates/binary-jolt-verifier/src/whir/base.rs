//! The base case at the last private level (`specs/zk-whir.md`, "Affine base
//! case and closing"): what the prover binds and the restricted draw of
//! `(a_star, b_star)` between them, shared by the prover and the verifier.

use super::challenge::{append_elements, draw_element};
use super::code::Domain;
use super::error::WhirError;
use super::field::OpeningElement;
use super::fold::FoldChallenges;
use super::mask::{absorb_labelled, ATTEMPTS};
use super::projection::Projection;
use jolt_field::{Field, One, Zero, F128};
use jolt_transcript::FieldTranscript;

/// `D(base-scalars)` and `D(base-vector)` of `specs/zk-formats.md`.
const SCALARS: &[u8] = b"binary-jolt/zk/base-scalars/v1";
const VECTOR: &[u8] = b"binary-jolt/zk/base-vector/v1";

/// What the prover sends at the base case: the last level's overflow, the
/// scalars `μ_star = ⟨m_star, w_f⟩` and `e_star = ⟨N_D(m_star), w_f⟩`, the
/// base site's nonce, then `m*` of `D` coefficients and `h_star`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseClose {
    pub overflow: Vec<OpeningElement>,
    pub scalars: [OpeningElement; 2],
    pub nonce: Option<u32>,
    pub masked: Vec<OpeningElement>,
    pub h: OpeningElement,
}

/// Binds the terminal overflow as raw fields, then
/// `New(base-scalars, [μ_star, e_star])`.
pub fn bind_scalars<T: FieldTranscript<F128>>(
    transcript: &mut T,
    overflow: &[OpeningElement],
    scalars: [OpeningElement; 2],
) -> Result<(), WhirError> {
    append_elements(transcript, overflow)?;
    absorb_labelled(transcript, SCALARS, scalars)
}

/// Binds `New(base-vector, m* ‖ h_star)`.
pub fn bind_vector<T: FieldTranscript<F128>>(
    transcript: &mut T,
    masked: &[OpeningElement],
    h: OpeningElement,
) -> Result<(), WhirError> {
    absorb_labelled(transcript, VECTOR, masked.iter().copied().chain([h]))
}

/// Draws `(a_star, b_star)` as complete candidates, at most [`ATTEMPTS`],
/// and accepts the first with `a_star ≠ 1`, `b_star ≠ 0` and `a_star/b_star`
/// outside `S_ceil(log2 D)`, the last level's domain of `2^d` points and
/// `{1/b_j : a_j = 1, b_j ≠ 0}` over its fold pairs `rounds`.
pub fn draw_pair<T: FieldTranscript<F128>>(
    transcript: &mut T,
    coefficients: usize,
    domain: (Domain, usize),
    rounds: &[FoldChallenges],
) -> Result<[OpeningElement; 2], WhirError> {
    for _ in 0..ATTEMPTS {
        let pair = [draw_element(transcript)?, draw_element(transcript)?];
        if admissible(pair, coefficients, domain, rounds) {
            return Ok(pair);
        }
    }
    Err(WhirError::Transcript)
}

fn admissible(
    [a, b]: [OpeningElement; 2],
    coefficients: usize,
    (domain, d): (Domain, usize),
    rounds: &[FoldChallenges],
) -> bool {
    let one = OpeningElement::one();
    let below = |value: OpeningElement, bits: u32| value.to_raw().checked_shr(bits) == Some(0);
    let span = coefficients.next_power_of_two().trailing_zeros();
    let shift = OpeningElement::from_raw(domain.offset_bits().into());
    let Some(ratio) = b.inverse().map(|inverse| a * inverse) else {
        return false;
    };
    let pole = rounds.iter().any(|round| match *round {
        FoldChallenges::Affine { a, b } => a == one && b * ratio == one,
        FoldChallenges::Scalar { .. } => false,
    });
    let excluded = below(ratio, span) || d <= 32 && below(ratio + shift, d as u32);
    a != one && !excluded && !pole
}

/// `N_D(v)` with the carry `C_tz(D)·v[D−1]`, by
/// [`Projection`].
pub fn project(
    values: &[OpeningElement],
) -> Result<(Vec<OpeningElement>, OpeningElement), WhirError> {
    let projection = Projection::<OpeningElement>::new(values.len())?;
    let at = |s: usize| values.get(s).copied().unwrap_or_else(OpeningElement::zero);
    let projected = (0..values.len()).map(|s| {
        projection.gather(s).map_or_else(OpeningElement::zero, |g| {
            g.scale * (at(g.previous) + at(g.partner))
        })
    });
    let carry = projection.carry() * at(values.len().wrapping_sub(1));
    Ok((projected.collect(), carry))
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (e) the base pair excludes `a = 1`, `b = 0` and a ratio in the
    // span, in the last level's domain or at a pole of the fold pairs
    #[test]
    fn base_pairs_exclude_the_poles() {
        let e = |raw: u128| OpeningElement::from_raw(raw);
        let (b, large) = (e(7 << 80), e(3 << 90));
        let shift = e(Domain::Shifted.offset_bits().into());
        let rounds = [FoldChallenges::Affine { a: e(1), b: e(5) }];
        let accepts = |a: OpeningElement, b| admissible([a, b], 40, (Domain::Shifted, 8), &rounds);
        assert!(accepts(large * b, b));
        let inverse = |x: OpeningElement| x.inverse().unwrap_or_else(OpeningElement::zero);
        for (a, b) in [
            (e(1), inverse(large)),
            (large, e(0)),
            (e(63) * b, b),
            ((shift + e(100)) * b, b),
            (inverse(e(5)) * b, b),
        ] {
            assert!(!accepts(a, b));
        }
    }
}
