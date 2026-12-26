//! The prover's entry of a private level (`specs/zk-whir.md`, "Affine
//! opening at a private level"): it binds the mask claim, answers the entry
//! site, draws the entry challenges and adds the sample and mask weights they
//! scale.

use crate::sample::SampleWeight;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::whir::challenge::draw_element;
use binary_jolt_verifier::whir::code::Domain;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::lanes::LaneDimensions;
use binary_jolt_verifier::whir::mask::{absorb_claim, draw_nonzero};
use binary_jolt_verifier::whir::sample::PaddedSamples;
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use rayon::prelude::*;

/// A private level's entry: its mask claim `μ`, the entry site's nonce and
/// the challenges `γ`, `ε`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivateEntry {
    pub mask: F128,
    pub nonce: Option<u32>,
    pub gamma: F128,
    pub epsilon: F128,
}

/// The previous private level's lanes and the positions opened on its tree,
/// whose folded values a later level's entry batches by powers of `λ`.
#[derive(Clone, Copy)]
pub struct Queried<'a> {
    pub lanes: &'a LaneDimensions,
    pub positions: &'a [usize],
}

/// Enters a private level from its coefficients `Z` and weight in flat
/// order `t = l·s + u`: binds `μ = ⟨Z, ω⟩`, grinds the entry site at
/// difficulty `bits`, draws `λ` after a `queried` level, then `γ` and a
/// nonzero `ε`, and adds `Σ_h λ^(h+1)·X_t(x_h) + γ·s_1 + γ²·s_2 + ε·ω` to the
/// weight, where `X_t(x_h)` weighs the queried level's `D` coefficients and
/// `s_j` is sample `j`'s functional ([`PaddedSamples::weight`]). A private
/// level is Johnson, so its samples are required, and they and both slices
/// must match the lanes.
pub fn enter_private_level<T: FieldTranscript<F128> + ProverTranscript>(
    transcript: &mut T,
    lanes: &LaneDimensions,
    bits: Option<GrindBits>,
    message: &[F128],
    weight: &mut [F128],
    samples: Option<&PaddedSamples>,
    queried: Option<Queried<'_>>,
) -> Result<PrivateEntry, WhirError> {
    let shape = |part, expected, actual| WhirError::Shape {
        part,
        expected,
        actual,
    };
    let samples = samples.ok_or(shape(WhirPart::CommitSamples, 2, 0))?;
    let size = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
    let prefix = size(samples.prefix());
    if samples.prefix() != lanes.prefix().get() {
        return Err(shape(
            WhirPart::CommitSamples,
            size(lanes.prefix().get()),
            prefix,
        ));
    }
    for len in [message.len(), weight.len()] {
        if len != lanes.values() {
            return Err(shape(WhirPart::LaneValues, lanes.values(), len));
        }
    }
    let mask = lanes.mask().claim(message)?;
    absorb_claim(transcript, mask)?;
    let nonce = grind(transcript, bits)?;
    if let Some(queried) = queried {
        add_queries(weight, queried, draw_element(transcript)?)?;
    }
    let gamma = draw_element(transcript)?;
    add_samples(weight, samples, prefix, gamma)?;
    let epsilon = draw_nonzero(transcript)?;
    for (t, omega) in lanes.mask().entries() {
        *weight
            .get_mut(t)
            .ok_or(shape(WhirPart::LaneValues, t + 1, lanes.values()))? += epsilon * omega;
    }
    Ok(PrivateEntry {
        mask,
        nonce,
        gamma,
        epsilon,
    })
}

/// Answers a grind site at difficulty `bits` with its nonce, if positive.
pub(crate) fn grind<T: ProverTranscript>(
    transcript: &mut T,
    bits: Option<GrindBits>,
) -> Result<Option<u32>, WhirError> {
    transcript
        .public_grind(bits.map_or(0, |bits| u32::from(bits.get())))
        .map_err(|_| WhirError::Transcript)?
        .map(u32::try_from)
        .transpose()
        .map_err(|_| WhirError::Transcript)
}

/// Adds `λ^(h+1)·X_t(x_h)` on the queried level's `D` coefficients for its
/// `h`-th position `x_h`.
fn add_queries(weight: &mut [F128], queried: Queried<'_>, lambda: F128) -> Result<(), WhirError> {
    let (len, actual) = (queried.lanes.coefficients(), weight.len());
    let head = weight.get_mut(..len).ok_or(WhirError::Shape {
        part: WhirPart::LaneValues,
        expected: len,
        actual,
    })?;
    let mut scale = lambda;
    for &x in queried.positions {
        let functional = SampleWeight::new(
            Domain::Shifted.point(x)?,
            scale,
            queried.lanes.transform_log(),
        )?;
        head.par_iter_mut()
            .enumerate()
            .for_each(|(t, w)| *w += functional.at(t));
        scale *= lambda;
    }
    Ok(())
}

/// Adds `γ^(j+1)` times sample `j`'s functional: `X_t(z_j)` on the flat
/// prefix `t < N`, then `J[j][h]` on the pad at `N + h`.
fn add_samples(
    weight: &mut [F128],
    samples: &PaddedSamples,
    prefix: usize,
    gamma: F128,
) -> Result<(), WhirError> {
    let shape = WhirError::Shape {
        part: WhirPart::CommitSamples,
        expected: prefix,
        actual: weight.len(),
    };
    let (main, pads) = weight.split_at_mut_checked(prefix).ok_or(shape.clone())?;
    let pads = pads.get_mut(..2).ok_or(shape)?;
    let variables = prefix.next_power_of_two().trailing_zeros() as usize;
    let mut scale = gamma;
    for (z, row) in samples.points().into_iter().zip(samples.matrix()) {
        let functional = SampleWeight::new(z, scale, variables)?;
        main.par_iter_mut()
            .enumerate()
            .for_each(|(t, w)| *w += functional.at(t));
        for (pad, entry) in pads.iter_mut().zip(row) {
            *pad += scale * entry;
        }
        scale *= gamma;
    }
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
#[path = "entry_tests.rs"]
mod tests;
