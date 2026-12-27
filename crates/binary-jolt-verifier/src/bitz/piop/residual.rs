//! The prime-field residual of a ZK proof (`specs/zk-bitz.md`, "The
//! prime-field residual"): it checks the outer terminal
//! `sum_e eta_e A_e B_e = s + sum_e eta_e C_e` on hidden triples by four
//! sum-check rounds over the 16 cells `A'[e] = eta_e A_e` and `B'[e] = B_e`.
//! Cells 14 and 15 are the free cells `(P_a, 0)` and `(0, P_b)` of MORPS.

use binary_jolt_integer::{ProofPrime, Residue};
use jolt_transcript::FieldTranscript;

use super::claims::eq_at_index;
use super::rounds::{reduce_stream, Format, Rounds};
use super::sampler::WindowDraw;
use super::{PiopError, PiopSend};
use crate::domain::PrimeDomain;
use crate::error::BinaryJoltVerifierError;
use crate::proof::stream::Stream;
use crate::transcript::{absorb_send, absorb_tag};

/// The rounds over the 16 cells.
pub const RESIDUAL_ROUNDS: usize = 4;
/// The cells of `(P_a, 0)` and `(0, P_b)`.
pub const FREE_CELLS: [usize; 2] = [14, 15];
/// The spec's limit on product slots, which fill cells from zero.
pub const RESIDUAL_SLOTS: usize = 12;
/// The soundness loss of a residual round's draw.
pub const RESIDUAL_LOSS: u64 = 2;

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
    (transcript, window): (&mut T, WindowDraw<T>),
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
    absorb_tag(transcript, "prime-residual");
    let (point, claim) = reduce_stream(
        fq,
        Rounds::Body(stream),
        (&mut *transcript, Some(window)),
        (claim, &mut *domain),
        RESIDUAL_ROUNDS,
        Format::Residual,
    )?;
    let endpoints = stream.residues(fq, 2)?;
    let &[a, d] = endpoints.as_slice() else {
        return Err(PiopError::ClaimCount.into());
    };
    domain.receive(PiopSend::Endpoint);
    absorb_send(transcript, &[a, d].map(|end| fq.to_canonical(end)));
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
