//! The prime-field residual of a ZK proof (`specs/zk-bitz.md`, "The
//! prime-field residual"): it checks the outer terminal
//! `sum_e eta_e A_e B_e = s + sum_e eta_e C_e` on hidden triples by four
//! sum-check rounds over the 16 cells `A'[e] = eta_e A_e` and `B'[e] = B_e`.
//! Cells 14 and 15 are the free cells `(P_a, 0)` and `(0, P_b)` of MORPS.

use binary_jolt_integer::{ProofPrime, Residue};
use jolt_transcript::{grind_bits_for_loss, ChallengeSetSize, FieldTranscript, SECURITY_BITS};

use super::claims::eq_at_index;
use super::rounds::{reduce_stream, Format, Rounds};
use super::PiopError;
use crate::domain::PrimeDomain;
use crate::error::BinaryJoltVerifierError;
use crate::proof::stream::Stream;
use crate::transcript::{absorb, Integers128};

/// The rounds over the 16 cells.
pub const RESIDUAL_ROUNDS: usize = 4;
/// The cells of `(P_a, 0)` and `(0, P_b)`.
pub const FREE_CELLS: [usize; 2] = [14, 15];
/// The most product slots the cells below the free cells hold.
pub const RESIDUAL_SLOTS: usize = 12;
/// The loss of a residual round's draw.
const RESIDUAL_LOSS: u64 = 2;

/// Proof-of-work bits of a residual round, whose challenge has the support
/// `q - 2` of [`restricted_challenge`].
pub fn restricted_bits(fq: &ProofPrime<'_>) -> Result<u32, PiopError> {
    let support = fq.modulus().value().checked_sub(2);
    let support = support
        .and_then(|support| ChallengeSetSize::field_order(support, 1).ok())
        .ok_or(PiopError::Difficulty)?;
    grind_bits_for_loss(RESIDUAL_LOSS, support, SECURITY_BITS).map_err(|_| PiopError::Difficulty)
}

/// A residual round's challenge: uniform in `Fq` outside zero and one, from
/// at most two draws.
pub fn restricted_challenge<'q, T: FieldTranscript<Residue<'q>>>(
    fq: &ProofPrime<'q>,
    transcript: &mut T,
) -> Result<Residue<'q>, PiopError> {
    for _ in 0..2 {
        let r = transcript.challenge().map_err(|_| PiopError::Transcript)?;
        if r != fq.zero() && r != fq.one() {
            return Ok(r);
        }
    }
    Err(PiopError::ChallengeExhausted)
}

/// The outer terminal the residual checks.
pub(super) struct Terminal<'a, 'q, V> {
    pub eta: &'a [Residue<'q>],
    pub claims: &'a [V],
    /// `s`, the zerocheck's output claim.
    pub output: V,
    /// `P_a` and `P_b`.
    pub free: [V; 2],
}

/// Runs the residual rounds from `s + sum_e eta_e C_e`, reads the endpoints
/// `(a, d)` and records `s_res = a d` and both endpoint equations.
pub(super) fn verify<'q, T: FieldTranscript<Residue<'q>>, P: PrimeDomain<'q>>(
    fq: &ProofPrime<'q>,
    stream: &mut Stream<'_>,
    transcript: &mut T,
    domain: &mut P,
    terminal: Terminal<'_, 'q, P::Value>,
) -> Result<(), BinaryJoltVerifierError> {
    let (triples, []) = terminal.claims.as_chunks::<3>() else {
        return Err(PiopError::ClaimCount.into());
    };
    if triples.len() > RESIDUAL_SLOTS {
        return Err(PiopError::ResidualSlots.into());
    }
    let slots = triples.iter().zip(terminal.eta);
    let claim = slots
        .clone()
        .fold(terminal.output, |sum, ([_, _, c], &eta)| {
            domain.add(&sum, &domain.scale(c, eta))
        });
    let (point, claim) = reduce_stream(
        fq,
        Rounds::Body(stream),
        transcript,
        (claim, &mut *domain),
        RESIDUAL_ROUNDS,
        Format::Residual,
    )?;
    let endpoints = stream.residues(fq, 2)?;
    let &[a, d] = endpoints.as_slice() else {
        return Err(PiopError::ClaimCount.into());
    };
    let wire = [a, d].map(|end| fq.to_canonical(end));
    absorb(
        transcript,
        &Integers128::new(&wire, 2).map_err(|_| PiopError::ClaimCount)?,
    );
    let [pa, pb] = terminal.free;
    let [a_cell, b_cell] = FREE_CELLS.map(|cell| eq_at_index(fq, &point, cell as u64));
    let (mut a_form, mut d_form) = (domain.scale(&pa, a_cell), domain.scale(&pb, b_cell));
    for (cell, ([x, y, _], &eta)) in (0..).zip(slots) {
        let weight = eq_at_index(fq, &point, cell);
        a_form = domain.add(&a_form, &domain.scale(x, fq.mul(weight, eta)));
        d_form = domain.add(&d_form, &domain.scale(y, weight));
    }
    let mismatch = |error| P::error(error, || PiopError::ResidualCheck.into());
    domain
        .check_constant(&claim, fq.mul(a, d))
        .map_err(mismatch)?;
    domain.check_constant(&a_form, a).map_err(mismatch)?;
    domain.check_constant(&d_form, d).map_err(mismatch)
}
