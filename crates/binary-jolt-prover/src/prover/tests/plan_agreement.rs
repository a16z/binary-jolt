//! The stream prover's sends against the reads of each planned batch's verifier.
use super::fixture::{self, Prepared};
use super::sends::{finish, prove, prove_statement, request, Offsets, Selected, Unpad};
use super::{admit, zbc_singleton};
use crate::continuation::{chunk_execution, committed_program};
use crate::stages::memory::advice::prove_stream;
use crate::witness_fixtures::asm;
use binary_jolt_arith::{Configuration, ROW_WORDS};
use binary_jolt_transcript::event::{Action, Checked, ClearSends, EventId};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::advice::reduction::{
    advice_columns_event, advice_evaluation_event, advice_round_event, verify_stream, DEGREE, STAGE,
};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::continuation::snapshot_event;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::stream::{ProofChannel, Stream};
use binary_jolt_verifier::stages::engine::Instance;
use binary_jolt_verifier::stages::memory::image::verify::Inputs;
use binary_jolt_verifier::stages::memory::image::{
    ImageInitEval, MemoryImageBatchInputPoints, MemoryImageBatchSumchecks,
};
use binary_jolt_verifier::stages::spartan::lane::SpartanLaneBatchSumchecks;
use binary_jolt_verifier::statement::TraceExponent;
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use binary_jolt_verifier::verifier::{
    outer_groups, outer_plan, replay_bytes_in, replay_chunk_bytes, verify, Chunk, OuterMember,
    VerifyRequest,
};
use jolt_field::{Zero, F128};
use jolt_transcript::ClearDomain;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// The `memory.image` plan events of `prepared`'s image size.
fn image_events(prepared: &Prepared) -> Vec<(Action, EventId<'static>)> {
    let program = prepared.preprocessing.verifier().program();
    let m = program.metadata().geometry.log_image_words();
    let relation = ImageInitEval::new(vec![F128::zero(); m], vec![F128::zero(); 6], 0, m);
    let relation = relation.unwrap();
    let inputs = Inputs {
        points: MemoryImageBatchInputPoints {
            image_init_eval: relation.input_points(),
        },
        batch: MemoryImageBatchSumchecks {
            image_init_eval: relation,
        },
    };
    let instance = Instance::<_, ClearDomain>::new(&inputs).unwrap();
    instance.plan().events().collect()
}

/// The `spartan.outer` plan events of the groups `prepared`'s statement hosts.
fn outer_events(prepared: &Prepared) -> Vec<(Action, EventId<'static>)> {
    let statement = &prepared.statement;
    let (checked, ..) = admit(&prepared.preprocessing, statement, &prepared.witness).unwrap();
    let groups = outer_groups(checked.sparse_geometry(), checked.records().unwrap());
    let batch = SpartanLaneBatchSumchecks::for_geometry(checked.log_T()).unwrap();
    let plan = outer_plan(&batch, groups.iter().flatten().map(OuterMember::window));
    plan.unwrap().events().collect()
}

/// What a program's planned batch did: the prover's events and the
/// verifier's receives and operations, without values.
type Work = (
    Vec<(Action, String, usize)>,
    Vec<(String, usize, usize, usize)>,
    Vec<(&'static str, usize)>,
);

/// Proves `prepared` with the plan's events checked and offset, and verifies
/// the proof only through the unpadding domain.
fn agree(prepared: &Prepared, stage: &'static str, expected: &[(Action, EventId<'_>)]) -> Work {
    let (reference, _) = prove(prepared, &mut ClearSends);
    let offsets = Offsets {
        stage,
        ..Offsets::default()
    };
    let mut sends = Selected(&[stage], Checked::new(offsets, expected));
    let (proof, prover) = prove(prepared, &mut sends);
    let offsets = finish(sends);
    assert_ne!(proof, reference, "{stage}");
    let mut unpad = Unpad {
        stage,
        ..Unpad::default()
    };
    let verifier =
        replay_bytes_in::<RecordedTranscript, _, _>(request(prepared, &proof), &mut unpad).unwrap();
    assert_eq!(verifier.events(), prover.events(), "{stage}");
    assert!(verify(request(prepared, &proof)).is_err(), "{stage}");

    check_reads(expected, &offsets, &unpad);
    (offsets.log, unpad.log, unpad.ops)
}

/// Checks that the verifier received exactly the sends of `expected`, each
/// read in full at the cursor where the prover sent it.
fn check_reads(expected: &[(Action, EventId<'_>)], offsets: &Offsets, unpad: &Unpad) {
    let sent = (expected.iter()).filter(|(action, _)| *action == Action::Send);
    let receives: Vec<_> = (unpad.log.iter())
        .map(|(id, _, width, reads)| {
            assert_eq!(width, reads, "{id}");
            id.clone()
        })
        .collect();
    assert_eq!(
        receives,
        sent.map(|(_, id)| format!("{id:?}")).collect::<Vec<_>>()
    );
    let cursors = |log: &[(Action, String, usize)]| {
        (log.iter())
            .filter(|(action, ..)| *action == Action::Send)
            .map(|(_, id, cursor)| (id.clone(), *cursor))
            .collect::<Vec<_>>()
    };
    let read: Vec<_> = (unpad.log.iter())
        .map(|(id, cursor, ..)| (id.clone(), *cursor))
        .collect();
    assert_eq!(read, cursors(&offsets.log), "{}", offsets.stage);
    assert_eq!(unpad.lanes, offsets.lanes, "{}", offsets.stage);
}

/// A committed RV64I program whose shape does not depend on `value`.
fn program(value: i32) -> Prepared {
    let words = [
        asm::addi(5, 0, value),
        asm::addi(6, 5, 1),
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    fixture::prepare_elf(&elf, Configuration::RV64I, ProgramMode::Committed, &[])
}

// keep: (c) under an offset sink, the image batch produces exactly its plan's
// events, the verifier receives exactly its plan's sends at the same cursors,
// only the unpadding verifier accepts, and two programs of one shape do the
// same work
#[test]
fn planned_batches_send_what_their_plans_read() {
    let stage = "memory.image";
    let work = |value| {
        let prepared = program(value);
        agree(&prepared, stage, &image_events(&prepared))
    };
    let three = work(3);
    assert!(!three.1.is_empty(), "{stage}");
    assert_eq!(work(9), three, "{stage}");
}

// keep: (c) under an offset sink, the outer batch with a hosted GF(2) product
// produces exactly the plan the verifier builds from the public shape
#[test]
fn outer_batch_sends_what_its_plan_reads() {
    let (prepared, stage) = (zbc_singleton(2), "spartan.outer");
    let expected = outer_events(&prepared);
    assert!(expected.iter().any(|(_, id)| id.member > 0));
    assert!(!agree(&prepared, stage, &expected).1.is_empty(), "{stage}");
}

// keep: (c) under an offset sink, the advice evaluation, each round and the
// columns go out under their identities, and only the unpadding verifier accepts
#[test]
fn advice_bindings_send_what_the_verifier_reads() {
    let region = AdviceRegion::opening_domain().next().unwrap();
    let rows = vec![[0x8137; ROW_WORDS]; 1 << region.geometry().log_rows];
    let address = vec![F128::from_raw(3); usize::from(region.log_words())];
    let bit = [F128::from_raw(5); 6];
    let mut expected = vec![advice_evaluation_event()];
    expected.extend((0..address.len()).map(|round| advice_round_event(round, DEGREE)));
    expected.push(advice_columns_event());
    let offsets = Offsets {
        stage: STAGE,
        ..Offsets::default()
    };
    let mut sends = Checked::new(offsets, &expected);
    let (mut prover, mut wire) = (recorded_fixture(b"advice"), Output::default());
    let sink = (&mut prover, &mut wire, &mut sends);
    let reduced = prove_stream(&region, &rows, &address, &bit, sink);
    let (offsets, bytes) = (sends.finish().unwrap(), wire.into_bytes());
    let channel = || ProofChannel {
        stream: Stream::new(&bytes, 72),
        transcript: recorded_fixture(b"advice"),
    };
    let mut unpad = Unpad {
        stage: STAGE,
        ..Unpad::default()
    };
    let mut padded = channel();
    let verified = verify_stream(&region, &address, &bit, &mut padded, &mut unpad);
    assert_eq!(verified.unwrap(), reduced.unwrap());
    assert_eq!(padded.transcript.events(), prover.events());
    assert!(verify_stream(&region, &address, &bit, &mut channel(), &mut ClearDomain).is_err());
    check_reads(&expected, &offsets, &unpad);
}

// keep: (c) each chunk sends its present snapshot vector under its fixed
// ordinal, the first chunk's output with occurrence 1 and nothing at 0
#[test]
fn snapshots_send_what_the_chunk_verifier_reads() {
    let mut words = vec![asm::addi(5, 0, 1); 20];
    words.push(asm::jolt_success());
    let (preprocessing, statement, facts) = committed_program(&words, Configuration::RV64I, None);
    let (log_T, parameters) = (TraceExponent::literal::<4>(), Default::default());
    let chunks = chunk_execution(&preprocessing, &statement, log_T, &facts, None, &parameters);
    let chunks = chunks.unwrap().chunks;
    assert_eq!(chunks.len(), 2);
    for (chunk, occurrence) in chunks.iter().zip([1, 0]) {
        let (action, mut event) = snapshot_event(occurrence == 0);
        event.occurrence = occurrence;
        let (expected, stage) = ([(action, event)], "memory.snapshot");
        let offsets = Offsets {
            stage,
            ..Offsets::default()
        };
        let mut sends = Selected(&[stage], Checked::new(offsets, &expected));
        let (proof, prover) =
            prove_statement(&preprocessing, &chunk.statement, &chunk.witness, &mut sends);
        let offsets = finish(sends);
        let verifier = preprocessing.verifier();
        let request =
            || VerifyRequest::chunk_bytes(verifier, &chunk.statement, &proof, Chunk::default());
        let mut unpad = Unpad {
            stage,
            ..Unpad::default()
        };
        let replayed = replay_chunk_bytes::<RecordedTranscript, _, _>(request(), &mut unpad);
        assert_eq!(replayed.unwrap().events(), prover.events());
        assert!(verify(request()).is_err());
        check_reads(&expected, &offsets, &unpad);
    }
}
