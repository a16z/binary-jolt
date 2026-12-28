//! The prover of a zero-knowledge row's stall host, after the endpoint lookup.

use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::{BitsRow, Layout};
use binary_jolt_kernels::round::{DenseProducts, ProductTerm};
use binary_jolt_transcript::event::{Encoding, Message, Numbered, Sends};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::memory::bytecode::stall::{draw, exit_event, DEGREE, STAGE};
use binary_jolt_verifier::stages::memory::bytecode::verify::final_index;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{absorb_send, PreparedTranscript};
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_prover::ProverError;
use jolt_sumcheck::{compressed_wire, grind_round, SumcheckError};

/// The stall column `p_j = [x(j) = h]` of the one-sheet trace `rows`, where `h`
/// is the bytecode index of the final PC.
pub fn column<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    layout: &Layout,
    rows: &[BitsRow],
) -> Result<Vec<bool>, BinaryJoltProverError> {
    let h = final_index(checked)?;
    if rows.len() != 1 << checked.log_T() {
        return Err(shape());
    }
    Ok(rows
        .iter()
        .map(|row| layout.bytecode_index(row) == h)
        .collect())
}

/// `p(point) = Σ_j eq(point, j) p_j`.
pub(crate) fn read(column: &[bool], point: &[F128]) -> Result<F128, BinaryJoltProverError> {
    let eq = equality_table(point)?;
    Ok(eq
        .iter()
        .zip(column)
        .filter(|(_, &p)| p)
        .map(|(w, _)| *w)
        .sum())
}

/// Sends `log_T` rounds of `eq(τ,·) [a p(1 + p) + b p(1 + p⁺) + c p Inc]`,
/// low variable first, then the exit `p(ρ), p⁺(ρ), Inc(ρ)`. `p` is [`column`].
pub(super) fn prove<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    p: &[bool],
    (layout, rows): (&Layout, &[BitsRow]),
    (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
    sends: &mut impl Sends<F128>,
) -> Result<(), BinaryJoltProverError> {
    let bit = |on: bool| if on { F128::one() } else { F128::zero() };
    let next = p.iter().skip(1).copied().chain([true]).map(bit).collect();
    let inc = rows
        .iter()
        .map(|row| F128::from_raw(u128::from(layout.inc(row))));
    let (tau, [a, b, c]) = draw(transcript, checked.log_T())?;
    let eq = equality_table(&tau)?;
    let tables = vec![
        eq,
        p.iter().copied().map(bit).collect(),
        next,
        inc.collect(),
    ];
    let term = |coefficient, factors: &[usize]| ProductTerm {
        coefficient,
        factors: factors.to_vec(),
    };
    let terms = vec![
        term(a + b, &[0, 1]),
        term(a, &[0, 1, 1]),
        term(b, &[0, 1, 2]),
        term(c, &[0, 1, 3]),
    ];
    let products = DenseProducts::<{ DEGREE + 1 }>::new(tables, terms, checked.log_T());
    let mut products = products
        .map_err(SumcheckError::backend)
        .map_err(ProverError::from)?;
    let (mut events, mut nonce) = (Numbered::new(STAGE), Vec::new());
    for round in 0..checked.log_T() {
        let message = UnivariatePoly::new(products.message());
        let coefficients = compressed_wire(&message, DEGREE).map_err(ProverError::from)?;
        let event = events.next(Message::Round, Encoding::Vector, DEGREE);
        let sent = sends.send(&event, &coefficients);
        wire.fields(STAGE, &sent);
        absorb_send(transcript, &sent);
        nonce.clear();
        grind_round::<F128, _>(DEGREE, round, &mut nonce, transcript).map_err(ProverError::from)?;
        if let Some(word) = nonce.first() {
            wire.append(STAGE, "nonce", &word.to_le_bytes());
        }
        let challenge = transcript
            .challenge()
            .map_err(BinaryJoltVerifierError::from)?;
        let bound = products.bind(challenge).map_err(SumcheckError::backend);
        bound.map_err(ProverError::from)?;
    }
    let exit = products.values().get(1..).ok_or_else(shape)?.to_vec();
    let sent = sends.send(&exit_event(), &exit);
    wire.fields(STAGE, &sent);
    absorb_send(transcript, &sent);
    Ok(())
}
