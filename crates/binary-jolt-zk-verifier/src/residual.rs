//! The affine batch and the residual zero-check: from the intermediate block
//! to the ordered equations on the private coordinates that the opening must
//! prove. Each equation is an affine row `b + ⟨a, p⟩ = 0`, and the residual
//! cells follow the stage sends and intermediate slots (`Cells`).

use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::sumcheck::round;
use binary_jolt_verifier::transcript::SessionTranscript;
use binary_jolt_verifier::{ClearDomain, WireFormat};
use binary_jolt_zk_common::residual::{eq_table, mask_term, row_variables, Tables, DEGREE};
use binary_jolt_zk_common::rows::{affine_batch, combine, ObligationId, RowError};
use binary_jolt_zk_common::{AffineRow, PadIndex, ResidualVar, F128};
use thiserror::Error;

use crate::rows::Recorded;

/// Draws of each covered coordinate before the sampler gives up.
pub const COVER_ATTEMPTS: usize = 4;

const ONE: F128 = F128::from_raw(1);

/// The transmitted fields, from the intermediate block to the endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidualProof {
    pub intermediates: Vec<F128>,
    pub mask_sum: F128,
    /// Each round's constant term, then its coefficients of degree two to `d`.
    pub rounds: Vec<[F128; DEGREE]>,
    /// `(a, b, c)`.
    pub endpoint: [F128; 3],
}

/// An equation of the residual suffix of the opening list, in list order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Equation {
    AffineBatch,
    MaskSum,
    /// `A(α) + ξ_A (α_1² − α_1) = a`.
    CoverA,
    /// `B(α) + ξ_B (α_2² − α_2) = b`.
    CoverB,
    /// `C(α) + π_C = c`.
    Target,
    /// `U(α) + q π_C = v − q (a b − c)`.
    Combined,
}

/// The stage obligations, then the residual suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opening {
    pub obligations: Vec<(ObligationId, AffineRow<F128>)>,
    pub equations: [(Equation, AffineRow<F128>); 6],
}

#[derive(Debug, Error)]
pub enum ResidualError {
    #[error(transparent)]
    Rows(#[from] RowError),
    #[error("the residual sends {got} rounds where its layout has {expected}")]
    Rounds { expected: usize, got: usize },
    #[error("the send sink returns {got} fields for an event of width {expected}")]
    Width { expected: usize, got: usize },
    #[error("no draw of covered coordinate {0} fell outside {{0, 1}}")]
    Exhausted(usize),
    #[error(transparent)]
    Transcript(#[from] BinaryJoltVerifierError),
}

/// The draws after the intermediate block: `ρ`, then `τ` over `rows` rows.
pub fn batch_draws<T: SessionTranscript>(
    transcript: &mut T,
    rows: usize,
) -> Result<(F128, Vec<F128>), ResidualError> {
    let rho = draw(transcript)?;
    let tau = (0..row_variables(rows)).map(|_| draw(transcript));
    Ok((rho, tau.collect::<Result<_, _>>()?))
}

/// The challenge of residual round `round`, outside `{0, 1}` for the two
/// covered coordinates.
pub fn round_challenge<T: SessionTranscript>(
    transcript: &mut T,
    round: usize,
) -> Result<F128, ResidualError> {
    match round {
        0 | 1 => outside_boolean(round, || draw(transcript)),
        _ => draw(transcript),
    }
}

/// The first of [`COVER_ATTEMPTS`] draws that is neither zero nor one.
pub fn outside_boolean(
    coordinate: usize,
    mut draw: impl FnMut() -> Result<F128, ResidualError>,
) -> Result<F128, ResidualError> {
    for _ in 0..COVER_ATTEMPTS {
        let value = draw()?;
        if value != F128::default() && value != ONE {
            return Ok(value);
        }
    }
    Err(ResidualError::Exhausted(coordinate))
}

pub fn draw<T: SessionTranscript>(transcript: &mut T) -> Result<F128, ResidualError> {
    let value = transcript
        .challenge()
        .map_err(BinaryJoltVerifierError::from)?;
    Ok(value)
}

/// `X² − X` at a covered coordinate.
pub fn cover(x: F128) -> F128 {
    x * x + x
}

/// Binds the residual's sends and returns the equations that the opening
/// must prove. It accepts nothing by itself, and it checks the slot and round
/// counts before it binds anything.
pub fn verify<T: SessionTranscript>(
    recorded: &Recorded,
    proof: &ResidualProof,
    transcript: &mut T,
) -> Result<Opening, ResidualError> {
    recorded.check_slots(&proof.intermediates)?;
    let cells = recorded.cells();
    if proof.rounds.len() != cells.k {
        return Err(ResidualError::Rounds {
            expected: cells.k,
            got: proof.rounds.len(),
        });
    }
    let resolved = recorded.resolve(&proof.intermediates)?;
    let relation = &resolved.relation;
    transcript.append_values(&proof.intermediates);
    let (rho, tau) = batch_draws(transcript, relation.products.len())?;
    let zero = AffineRow::constant(F128::default());
    let tables = Tables::new(&relation.products, &tau, zero, |row| {
        Ok::<_, RowError>(row.clone())
    })?;
    transcript.append_values(&[proof.mask_sum]);
    let epsilon = draw(transcript)?;
    let (mut claim, mut alpha) = (proof.mask_sum, Vec::with_capacity(cells.k));
    for (index, message) in proof.rounds.iter().enumerate() {
        transcript.append_values(message);
        let challenge = round_challenge(transcript, index)?;
        let format = WireFormat::Compressed;
        claim = round::evaluate(&ClearDomain, format, message, &claim, challenge)
            .ok_or(RowError::Overflow)?;
        alpha.push(challenge);
    }
    transcript.append_values(&proof.endpoint);

    let [a, b, c] = proof.endpoint;
    let at = eq_table(&alpha);
    let q = epsilon * at.iter().zip(&tables.w).map(|(x, w)| *x * *w).sum::<F128>();
    let pad = |index| ResidualVar::Pad(PadIndex(index));
    let masks = |constant, weight: &dyn Fn(usize, usize) -> F128| {
        let mut form = AffineRow::constant(constant);
        for i in 0..=cells.k {
            let terms = (0..DEGREE).map(|e| (pad(cells.mask(i, e)), weight(i, e)));
            form.terms.extend(terms);
        }
        form
    };
    let factor = |table: &[AffineRow<F128>], cell, coefficient, sent| {
        let mut form = combine(at.iter().copied().zip(table));
        form.terms.push((pad(cell), coefficient));
        form.constant += sent;
        form
    };
    let [first, second] = [0, 1].map(|j| alpha.get(j).map_or(ONE, |&x| cover(x)));
    let mut combined = masks(claim + q * (a * b + c), &|i, e| {
        mask_term(i, e, cells.k, &alpha)[0]
    });
    combined.terms.push((pad(cells.target()), q));
    let mask_sum = |i, e| mask_term(i, e, cells.k, &[]).iter().skip(1).copied().sum();
    Ok(Opening {
        equations: [
            (Equation::AffineBatch, affine_batch(&relation.affine, rho)),
            (Equation::MaskSum, masks(proof.mask_sum, &mask_sum)),
            (
                Equation::CoverA,
                factor(&tables.a, cells.cover_a(), first, a),
            ),
            (
                Equation::CoverB,
                factor(&tables.b, cells.cover_b(), second, b),
            ),
            (Equation::Target, factor(&tables.c, cells.target(), ONE, c)),
            (Equation::Combined, combined),
        ],
        obligations: resolved.obligations,
    })
}
