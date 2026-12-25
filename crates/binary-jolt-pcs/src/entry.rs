//! The prover's entry of a private level (`specs/zk-whir.md`, "Affine
//! opening at a private level"): it binds the mask claim, draws the entry
//! challenges and adds the sample and mask weights they scale.

use crate::sample::SampleWeight;
use binary_jolt_verifier::whir::challenge::draw_element;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::lanes::LaneDimensions;
use binary_jolt_verifier::whir::mask::{absorb_claim, draw_nonzero};
use binary_jolt_verifier::whir::sample::PaddedSamples;
use jolt_field::{Zero, F128};
use jolt_transcript::FieldTranscript;
use rayon::prelude::*;

/// A private level's entry: its mask claim `μ` and the challenges `γ`, `ε`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivateEntry {
    pub mask: F128,
    pub gamma: F128,
    pub epsilon: F128,
}

/// Enters private level 0 from its coefficients `Z` and weight in flat
/// order `t = l·s + u`: binds `μ = ⟨Z, ω⟩`, draws `γ` when the level has
/// commit samples and a nonzero `ε`, and adds `γ·s_1 + γ²·s_2 + ε·ω` to the
/// weight, where `s_j` is sample `j`'s functional
/// ([`PaddedSamples::weight`]). The claim grows by `γ·y_1 + γ²·y_2 + ε·μ`.
pub fn enter_private_level<T: FieldTranscript<F128>>(
    transcript: &mut T,
    lanes: &LaneDimensions,
    message: &[F128],
    weight: &mut [F128],
    samples: Option<&PaddedSamples>,
) -> Result<PrivateEntry, WhirError> {
    let len = weight.len();
    let shape = || WhirError::Shape {
        part: WhirPart::LaneValues,
        expected: message.len(),
        actual: len,
    };
    if len != message.len() {
        return Err(shape());
    }
    let mask = lanes.mask().claim(message)?;
    absorb_claim(transcript, mask)?;
    let gamma = match samples {
        Some(samples) => {
            let gamma = draw_element(transcript)?;
            add_samples(weight, samples, gamma)?;
            gamma
        }
        None => F128::zero(),
    };
    let epsilon = draw_nonzero(transcript)?;
    for (t, omega) in lanes.mask().entries() {
        *weight.get_mut(t).ok_or_else(shape)? += epsilon * omega;
    }
    Ok(PrivateEntry {
        mask,
        gamma,
        epsilon,
    })
}

/// Adds `γ^(j+1)` times sample `j`'s functional: `X_t(z_j)` on the flat
/// prefix `t < N`, then `J[j][h]` on the pad at `N + h`.
fn add_samples(weight: &mut [F128], samples: &PaddedSamples, gamma: F128) -> Result<(), WhirError> {
    let shape = WhirError::Shape {
        part: WhirPart::CommitSamples,
        expected: usize::try_from(samples.prefix()).unwrap_or(usize::MAX),
        actual: weight.len(),
    };
    let prefix = usize::try_from(samples.prefix()).map_err(|_| shape.clone())?;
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
