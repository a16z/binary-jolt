//! The prover of a zero-knowledge First or Middle chunk's cut host, after the
//! stall host.

use super::lookup::{grind, send_round};
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::{BitsRow, Layout};
use binary_jolt_kernels::round::{DenseProducts, ProductTerm};
use binary_jolt_transcript::event::{Numbered, Sends};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::continuation::Continuation;
use binary_jolt_verifier::points::equality_table;
pub(super) use binary_jolt_verifier::stages::memory::cut::host;
use binary_jolt_verifier::stages::memory::cut::{draw, exit_event, loss, DEGREE, STAGE};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{absorb_send, PreparedTranscript};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_prover::ProverError;
use jolt_sumcheck::{compressed_wire, SumcheckError};

/// The cut columns `d_j = [j ≥ t_c]` and `e_j = [j = t_c − 1]` and the
/// increment words of the one-sheet trace `rows` of a row that runs the host.
pub(super) fn columns<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    layout: &Layout,
    rows: &[BitsRow],
) -> Result<[Vec<F128>; 3], BinaryJoltProverError> {
    let t_c = checked.continuation().and_then(Continuation::t_c);
    let full = host(checked).is_some_and(|log_T| rows.len() == 1 << log_T);
    let t_c = t_c.filter(|_| full).ok_or_else(shape)?;
    let bit = |on: bool| F128::from_raw(u128::from(on));
    let cycles = 0..rows.len() as u64;
    let d = cycles.clone().map(|j| bit(j >= t_c)).collect();
    let e = cycles.map(|j| bit(j + 1 == t_c)).collect();
    let inc = rows
        .iter()
        .map(|row| F128::from_raw(u128::from(layout.inc(row))));
    Ok([d, e, inc.collect()])
}

/// Grinds the initial group, then sends `log_T` rounds of `eq(τ,·)` times the
/// combined cut checks, low variable first, then the exit `d(ρ), d⁺(ρ), e(ρ), Inc(ρ)`.
pub(super) fn prove(
    [d, e, inc]: [Vec<F128>; 3],
    (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
    sends: &mut impl Sends<F128>,
) -> Result<(), BinaryJoltProverError> {
    let log_T = d.len().trailing_zeros() as usize;
    grind(STAGE, (loss(log_T), 0), (transcript, wire))?;
    let (tau, [c0, c1, c2, c3, c4, c5]) = draw(transcript, log_T)?;
    let next = d
        .iter()
        .skip(1)
        .copied()
        .chain([F128::from_raw(1)])
        .collect();
    let first = (0..d.len())
        .map(|j| F128::from_raw(u128::from(j == 0)))
        .collect();
    let tables = vec![equality_table(&tau)?, d, next, e, inc, first];
    let term = |coefficient, factors: &[usize]| ProductTerm {
        coefficient,
        factors: factors.to_vec(),
    };
    let terms = vec![
        term(c0 + c2, &[0, 1]),
        term(c0, &[0, 1, 1]),
        term(c1, &[0, 5, 1]),
        term(c2 + c4, &[0, 1, 2]),
        term(c5, &[0, 1, 4]),
        term(c3 + c4, &[0, 3]),
        term(c3, &[0, 3, 3]),
        term(c4, &[0, 2]),
    ];
    let products = DenseProducts::<{ DEGREE + 1 }>::new(tables, terms, log_T);
    let mut products = products
        .map_err(SumcheckError::backend)
        .map_err(ProverError::from)?;
    let mut events = Numbered::new(STAGE);
    for round in 0..log_T {
        let message = UnivariatePoly::new(products.message());
        let coefficients = compressed_wire(&message, DEGREE).map_err(ProverError::from)?;
        let at = (&mut events, DEGREE, round);
        let challenge = send_round(at, &coefficients, (transcript, wire), sends)?;
        let bound = products.bind(challenge).map_err(SumcheckError::backend);
        bound.map_err(ProverError::from)?;
    }
    let values = products.values();
    let exit = values.get(1..5).ok_or_else(shape)?;
    let sent = sends.send(&exit_event(), exit);
    wire.fields(STAGE, &sent);
    absorb_send(transcript, &sent);
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "a panic is how a test fails")]
mod tests {
    use super::*;
    use binary_jolt_transcript::event::ClearSends;
    use binary_jolt_verifier::error::BinaryJoltVerifierError;
    use binary_jolt_verifier::proof::stream::{ProofChannel, Stream};
    use binary_jolt_verifier::stages::memory::cut::verify_stream;
    use binary_jolt_verifier::transcript::recorded_fixture;
    use jolt_transcript::ClearDomain;
    use jolt_verifier::VerifierError;

    // keep: (e) the verifier accepts a short cut and a full chunk at T = 8 and rejects
    // columns that break each check: a non-Boolean `d`, a cut at row 0, a gap in the
    // suffix, a non-Boolean `e`, a misplaced edge and an increment on the suffix
    #[test]
    fn the_cut_host_accepts_a_cut_and_rejects_each_broken_check() {
        let run = |[d, e, inc]: [[u128; 8]; 3]| {
            let lane = |lane: [u128; 8]| lane.map(F128::from_raw).to_vec();
            let (mut prover, mut wire) = (recorded_fixture(b"cut"), Wire::default());
            let columns = [lane(d), lane(e), lane(inc)];
            prove(columns, (&mut prover, &mut wire), &mut ClearSends).unwrap();
            let bytes = wire.into_bytes();
            let mut channel = ProofChannel {
                stream: Stream::new(&bytes, 0),
                transcript: recorded_fixture(b"cut"),
            };
            verify_stream(Some(3), &mut channel, &mut ClearDomain)?;
            channel.stream.finish().unwrap();
            assert_eq!(channel.transcript.events(), prover.events());
            Ok::<_, BinaryJoltVerifierError>(bytes.len())
        };
        let inc = [5, 6, 7, 8, 9, 0, 0, 0];
        let cut = [[0, 0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 0, 0, 0], inc];
        let full = [[0; 8], [0, 0, 0, 0, 0, 0, 0, 1], [3; 8]];
        let sizes = [cut, full].map(|columns| run(columns).unwrap());
        // A nonce for loss 4, three rounds of three fields and a nonce each, the exit.
        assert_eq!(sizes, [8 + 3 * (3 * 16 + 8) + 4 * 16; 2]);
        let broken = [
            [[0, 0, 0, 0, 0, 2, 1, 1], cut[1], inc],
            [[1; 8], [0; 8], [0; 8]],
            [[0, 0, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 1, 0, 1, 0], inc],
            [cut[0], [0, 0, 0, 0, 1, 0, 0, 2], inc],
            [cut[0], [0, 0, 0, 1, 0, 0, 0, 0], inc],
            [cut[0], cut[1], [5, 6, 7, 8, 9, 0, 4, 0]],
        ];
        for columns in broken {
            assert!(matches!(
                run(columns),
                Err(BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed {
                    stage, reason
                })) if stage == STAGE && reason == "the cut host's final claim disagrees"
            ));
        }
    }
}
