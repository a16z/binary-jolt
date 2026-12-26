//! A real stage proof, clear and padded, against the rows its replay records.

use crate::pads::{pads, Padding};
use crate::residual::{cells, intermediates, prove};
use crate::seed::{Seed, Streams};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{self, prove_with_sends, ProverPreprocessing};
use binary_jolt_prover::test_programs::{asm, program_words_fixture_with_facts, Program};
use binary_jolt_verifier::admission::descriptor::DescriptorDigest;
use binary_jolt_verifier::domain::StageDomain;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::RecordedTranscript;
use binary_jolt_verifier::verifier::{replay_stages_in, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::ClearDomain;
use binary_jolt_zk_common::rows::Event;
use binary_jolt_zk_common::{ClearSends, EventId, Role, Sends, F128};
use binary_jolt_zk_verifier::residual::{draw, verify, Grinds};
use binary_jolt_zk_verifier::rows::{Plan, Recorded};
use binary_jolt_zk_verifier::{Counting, Recording};
use std::borrow::Cow;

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

/// The proof of `witness` with every send passed through `sends`.
fn prove_through<E: Sends<F128>>(
    (preprocessing, statement): (&ProverPreprocessing<TransparentBits>, &Statement),
    witness: &BinaryJoltWitness,
    sends: &mut E,
) -> Vec<u8> {
    let backend = BinaryJoltBackend::optimized();
    prove_with_sends(preprocessing, statement, witness, &backend, sends).unwrap()
}

/// The rows of `proof` recorded against `plan`, and the transcript after them.
fn record(
    (preprocessing, statement): (&ProverPreprocessing<TransparentBits>, &Statement),
    plan: &Plan,
    proof: &[u8],
) -> (Recorded, RecordedTranscript) {
    let mut recording = Recording::new(plan).unwrap();
    let transcript = replay(preprocessing, statement, proof, &mut recording);
    let recorded = recording.finish().unwrap();
    let relation = recorded.relation();
    assert!(!relation.affine.is_empty() && !relation.products.is_empty());
    (recorded, transcript)
}

/// The rows that fail at `pads`, with the intermediates those pads give.
fn false_rows(recorded: &Recorded, pads: &[F128]) -> usize {
    let block = intermediates(recorded, pads).unwrap();
    let relation = recorded.relation();
    let affine = relation.affine.iter().map(|row| row.evaluate(pads, &block));
    let products = (relation.products.iter()).map(|row| row.evaluate(pads, &block));
    let zero = F128::from_raw(0);
    affine
        .chain(products)
        .filter(|value| *value.as_ref().unwrap() != zero)
        .count()
}

/// Logs each send with its fields and what `sink` returns for them, and
/// passes every skip and absorb on to `sink`.
struct Log<S>(S, Vec<(Event, Vec<F128>, Vec<F128>)>);

impl<S: Sends<F128>> Sends<F128> for Log<S> {
    fn send<'f>(&mut self, event: &EventId<'_>, fields: &'f [F128]) -> Cow<'f, [F128]> {
        let sent = self.0.send(event, fields);
        self.1.push((event.into(), fields.to_vec(), sent.to_vec()));
        sent
    }
    fn absorb(&mut self, event: &EventId<'_>) {
        self.0.absorb(event);
    }
    fn skip(&mut self, event: &EventId<'_>) {
        self.0.skip(event);
    }
}

// keep: (c) on public RV64I the clear sink keeps the clear bytes, and the
// shape replay plans the pads that the recorder adds: the padded proof sends
// the same events, each field plus the next nonzero pad, replays to the same
// plan, records rows that hold at its pads and a residual that verifies, and
// fails a row once a pad changes. Zero pads on the clear proof hold too.
#[test]
fn padded_stage_proof_records_rows_that_hold() {
    let words = vec![asm::addi(5, 0, 1), asm::jolt_success()];
    let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
        Program::ShiftXor,
        1,
        words,
        0,
        ProgramMode::Public,
        Default::default(),
    );
    let fixture = (&preprocessing, &statement);
    let backend = BinaryJoltBackend::optimized();
    let mut clear = Log(ClearSends, Vec::new());
    let proof = prove_through(fixture, &witness, &mut clear);
    assert_eq!(
        proof,
        prover::prove(&preprocessing, &statement, &witness, &backend).unwrap()
    );
    let replayed = replay(&preprocessing, &statement, &proof, &mut ClearDomain);
    let mut counting = Counting::default();
    let counted = replay(&preprocessing, &statement, &proof, &mut counting);
    let plan = counting.finish().unwrap();
    let (rows, recorded) = record(fixture, &plan, &proof);
    assert_eq!(
        [counted.events(), recorded.events()],
        [replayed.events(); 2]
    );
    let layout = plan.layout().unwrap();
    assert_eq!(layout.auxiliary.start, 381);
    let zeros = vec![F128::from_raw(0); layout.num_pads];
    assert_eq!(false_rows(&rows, &zeros), 0);

    let streams = Streams::new(Seed::new([7; 32]), DescriptorDigest([0; 32]));
    let mut session = streams.session(Role::Single, 0).unwrap();
    let pads = pads(&plan, &mut session).unwrap();
    let mut padded = Log(Padding::new(&plan, &pads), Vec::new());
    let padded_proof = prove_through(fixture, &witness, &mut padded);
    let Log(padding, padded) = padded;
    padding.finish().unwrap();
    let events = |log: &[(Event, _, _)]| log.iter().map(|(e, ..)| e.clone()).collect::<Vec<_>>();
    assert_eq!(events(&padded), events(&clear.1));
    let zero = F128::from_raw(0);
    assert!(pads[..layout.auxiliary.start]
        .iter()
        .all(|pad| *pad != zero));
    let mut base = 0;
    for (_, input, output) in &padded {
        assert_eq!(input.len(), output.len());
        for (j, (input, output)) in input.iter().zip(output).enumerate() {
            assert_eq!(*output, *input + pads[base + j]);
        }
        base += input.len();
    }
    assert_eq!(base, layout.auxiliary.start);

    let mut recount = Counting::default();
    let mut verifier = replay(&preprocessing, &statement, &padded_proof, &mut recount);
    assert_eq!(recount.finish().unwrap(), plan);
    let (rows, mut prover) = record(fixture, &plan, &padded_proof);
    assert_eq!(false_rows(&rows, &pads), 0);
    let cells = cells(&plan, &session).unwrap();
    let bits = GrindBits::new(8);
    let grinds = Grinds {
        rho: bits,
        tau: bits,
        epsilon: bits,
        round: bits,
    };
    let residual = prove(&rows, &pads, &cells, &grinds, &mut prover, &mut ClearSends).unwrap();
    let opening = verify(&rows, &residual, &grinds, &mut verifier).unwrap();
    assert_eq!(draw(&mut prover).unwrap(), draw(&mut verifier).unwrap());
    let private = [&pads[..], &cells].concat();
    for (_, equation) in &opening.equations {
        assert_eq!(equation.evaluate(&private, &[]).unwrap(), zero);
    }

    let mut changed = pads;
    changed[0] += F128::from_raw(1);
    assert!(false_rows(&rows, &changed) > 0);
}
