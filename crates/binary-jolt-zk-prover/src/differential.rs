//! The recorded rows of an honest clear proof, checked on its clear values.

use crate::residual::intermediates;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::{prove, ProverPreprocessing};
use binary_jolt_prover::test_programs::{asm, program_words_fixture_with_facts, Program};
use binary_jolt_verifier::domain::StageDomain;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::RecordedTranscript;
use binary_jolt_verifier::verifier::{replay_stages_in, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::ClearDomain;
use binary_jolt_zk_common::F128;
use binary_jolt_zk_verifier::rows::Recorded;
use binary_jolt_zk_verifier::{Counting, Recording};

/// The stages of `proof` over `domain`, through the last draw before the openings.
fn replay<D: StageDomain>(
    preprocessing: &ProverPreprocessing<TransparentBits>,
    statement: &Statement,
    proof: &[u8],
    domain: &mut D,
) -> RecordedTranscript {
    let verifier = preprocessing.verifier();
    let admission = ByteAdmission::Execution;
    let request = VerifyRequest::bytes(verifier, statement, proof, admission, Single::default());
    replay_stages_in::<RecordedTranscript, _, _>(request, domain).unwrap()
}

/// The rows that fail at `pads`, with the intermediates those pads give.
fn false_rows(recorded: &Recorded, pads: &[F128]) -> usize {
    let block = intermediates(recorded, pads).unwrap();
    let relation = recorded.relation();
    let affine = relation.affine.iter().map(|row| row.evaluate(pads, &block));
    let products = relation
        .products
        .iter()
        .map(|row| row.evaluate(pads, &block));
    let zero = F128::from_raw(0);
    affine
        .chain(products)
        .filter(|value| *value.as_ref().unwrap() != zero)
        .count()
}

// keep: (c) on an honest public RV64I proof the counting and recording passes
// agree on every count and on the clear replay's transcript, every recorded row
// holds on the clear values with zero pads, a changed send breaks a row, and
// the send pads tile `[0, G)` in tape order.
#[test]
fn recorded_rows_hold_on_a_clear_proof() {
    let words = vec![asm::addi(5, 0, 1), asm::jolt_success()];
    let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
        Program::ShiftXor,
        1,
        words,
        0,
        ProgramMode::Public,
        Default::default(),
    );
    let proof = prove(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let clear = replay(&preprocessing, &statement, &proof, &mut ClearDomain);
    let mut counting = Counting::default();
    let counted = replay(&preprocessing, &statement, &proof, &mut counting);
    let plan = counting.finish().unwrap();
    let mut recording = Recording::new(&plan).unwrap();
    let recorded = replay(&preprocessing, &statement, &proof, &mut recording);
    let recorded_rows = recording.finish().unwrap();
    assert_eq!([counted.events(), recorded.events()], [clear.events(); 2]);

    let layout = plan.layout().unwrap();
    let runs = plan.runs().unwrap();
    assert!(runs.windows(2).all(|pair| pair[0].1.end == pair[1].1.start));
    assert_eq!(runs.first().map(|(_, run)| run.start), Some(0));
    assert_eq!(
        runs.last().map(|(_, run)| run.end),
        Some(layout.auxiliary.start)
    );

    let mut pads = vec![F128::from_raw(0); layout.num_pads];
    assert_eq!(false_rows(&recorded_rows, &pads), 0);
    pads[0] = F128::from_raw(1);
    assert!(false_rows(&recorded_rows, &pads) > 0);

    let relation = recorded_rows.relation();
    let pairs: usize = relation
        .products
        .iter()
        .map(|row| row.pairs().count())
        .sum();
    println!(
        "send events {} | send pads {} | affine rows {} | product rows {} | pairs {} | intermediates {} | rounds {}",
        runs.len(),
        layout.auxiliary.start,
        relation.affine.len(),
        relation.products.len(),
        pairs,
        relation.num_witness,
        plan.rounds(),
    );
}
