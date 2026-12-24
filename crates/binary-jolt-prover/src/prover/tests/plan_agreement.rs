//! The stream prover's sends against the reads of each planned batch's verifier.
use super::fixture::{self, Prepared};
use super::sends::{finish, prove, request, Offsets, Selected, Unpad};
use crate::witness_fixtures::asm;
use binary_jolt_arith::Configuration;
use binary_jolt_transcript::event::{Action, Checked, ClearSends, EventId};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::engine::Instance;
use binary_jolt_verifier::stages::memory::image::verify::Inputs;
use binary_jolt_verifier::stages::memory::image::{
    ImageInitEval, MemoryImageBatchInputPoints, MemoryImageBatchSumchecks,
};
use binary_jolt_verifier::transcript::RecordedTranscript;
use binary_jolt_verifier::verifier::{replay_bytes_in, verify};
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

/// What a program's planned batch did: the prover's events and the
/// verifier's receives and operations, without values.
type Work = (
    Vec<(Action, String, usize)>,
    Vec<(String, usize, usize, usize)>,
    Vec<(&'static str, usize)>,
);

/// Proves `prepared` with the plan's events checked and offset, and verifies
/// the proof only through the unpadding domain.
fn agree(prepared: &Prepared, stage: &'static str) -> Work {
    let expected = image_events(prepared);
    let (reference, _) = prove(prepared, &mut ClearSends);
    let offsets = Offsets {
        stage,
        ..Offsets::default()
    };
    let mut sends = Selected(&[stage], Checked::new(offsets, &expected));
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
    assert_eq!(read, cursors(&offsets.log), "{stage}");
    assert_eq!(unpad.lanes, offsets.lanes, "{stage}");
    (offsets.log, unpad.log, unpad.ops)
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
    let work = agree(&program(3), stage);
    assert!(!work.1.is_empty(), "{stage}");
    assert_eq!(agree(&program(9), stage), work, "{stage}");
}
