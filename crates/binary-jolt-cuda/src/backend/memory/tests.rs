#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::Cell;

use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProvingBackend};
use binary_jolt_transcript::schedule::{EndState, Output as WireOutput};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use jolt_field::{Zero, F128};
use jolt_transcript::ProverState;

use super::bytecode::replay_verifier;
#[cfg(not(feature = "cuda"))]
use crate::device::schedule::ScheduleError;
use crate::device::{fits, Shape, DEVICE_BYTES};

fn mask_63() -> Configuration {
    Configuration::from_mask(63).unwrap()
}

// keep: (a) at log T 26, the RV64I and mask-63 one-sheet shapes with the commit, outer tables and the largest admitted image fit the 31 GiB arena
#[test]
fn image_tables_fit_at_log_t_26() {
    let log_t = 26_u32;
    for (name, domains) in [("rv64i", Vec::new()), ("mask 63", vec![log_t - 2])] {
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: log_t as usize,
            },
            ParameterSet::trace(1).unwrap(),
            TraceOpening::Public,
        )
        .unwrap();
        let mut shape = Shape::new(log_t, 1, domains);
        shape.commit(&commit).unwrap();
        shape.outer(1 << (log_t - 12)).unwrap();
        let before = fits(&shape).unwrap().bytes();
        // The benchmark rows admit a 2^22-word image.
        shape.memory_image(22).unwrap();
        let image = shape.memory_image_bytes().unwrap();
        let plan = fits(&shape).unwrap();
        assert!(plan.bytes() <= DEVICE_BYTES, "{name}: {}", plan.bytes());
        assert!(
            plan.bytes() <= before + image,
            "{name}: the image tables overlap"
        );
    }
}

// keep: (a) native memory declarations admit the reference T26 shapes within the arena cap
#[test]
fn native_memory_layouts_fit_t26() {
    for (configuration, families) in [(Configuration::RV64I, vec![]), (mask_63(), vec![24])] {
        let layout = Layout::new_with_configuration(16, 25, 0, configuration).unwrap();
        let mut shape = Shape::new(26, 1, families);
        shape.memory_read(&layout).unwrap();
        shape.memory_value(&layout).unwrap();
        shape.memory_bytecode(layout.log_K_bytecode()).unwrap();
        shape.memory_image(22).unwrap();
        let bytes = fits(&shape).unwrap().bytes();
        assert!(
            bytes <= DEVICE_BYTES,
            "{configuration:?} memory arena: {bytes} bytes"
        );
    }
}

// keep: (b) bytecode receipt verification initializes its replay tag and copies the live sponge
#[test]
fn memory_bytecode_replay_initializes_on_host() {
    let transcript = ProverState::<LaneKeccak>::new_with_seed(&[1; 32].into(), &2_u64, [3; 32]);
    let verifier = replay_verifier(&transcript);
    assert_eq!(
        EndState::capture(&verifier).unwrap(),
        EndState::capture(&transcript).unwrap()
    );
}

mod hosted_bytecode;
