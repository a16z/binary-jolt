use std::sync::Arc;

use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_prover::bitz::bridge::{memory_words, PortedProvider};
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_prover::test_programs::{program_fixture_under, Program};
use binary_jolt_verifier::bitz::bigint::{BigintHeader, BigintPlacement};
use binary_jolt_verifier::bitz::bridge::bigint::{
    log_class_records, record_phase, registration_phase, BigintCycleValues, RegisteredBigint,
};
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::claims::{PendingCycleClaim, SourceId};
use binary_jolt_verifier::bitz::bridge::ports::prefix::PortExit;
use binary_jolt_verifier::bitz::bridge::ports::{
    OffsetGather, PortGeometry, PortPrefix, PortProvider, PortView,
};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor};
use binary_jolt_verifier::bitz::leaves::BigintNativeEndpoint;
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::claims::router_cycle::ports::PortCells;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::points::{eq_index, WordLift};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::reduce::ports::{
    FamilyDraws, PortGeometry as ReducePortGeometry,
};
use binary_jolt_verifier::stages::router::cycles::ports::{ClassLink, ClassLinkDraw};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::HashSuite;
use common::constants::RAM_START_ADDRESS;
use jolt_field::{Field, Zero, F128};
use jolt_transcript::ClearDomain;

use super::bridge::{
    assemble_port_exit, build_prefix_packet, eval_class_prefix, eval_class_ram_claims,
    ResidentBridgeRun,
};
use super::bytecode::{
    eval_committed_indicators, expected_bigint_port_relations, BigintRecordProjectionPlan,
};
use super::cycles::eval_class_link_target;
use super::view::{PortScheduleHandlesInput, ResidentBigintPortView};
use super::BigintScheduleError;
use crate::device::schedule::bytecode::projection::{Family, Group};
use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::ram::ports::{FamilyHistory, Prefix};
use crate::device::{Device, DeviceTable, ProofContext, Shape};

fn f(x: u128) -> F128 {
    F128::from_raw(x)
}

fn test_context(shape: &Shape) -> ProofContext {
    Device::new(0, shape).expect("device").begin().expect("ctx")
}

fn fresh_transcript(seed: u8) -> BinaryJoltTranscript {
    BinaryJoltTranscript::new_with_seed(&[seed; 32].into(), &0u64, [0; 32])
}

fn reg_vectors(placement: &BigintPlacement) -> VectorProver {
    let phases = PhaseTable::for_phases([registration_phase(placement)]).expect("phases");
    VectorProver::for_statement(phases.planned_phases())
}

fn identity(log_t: u32, address_bits: u32) -> HistoryIdentity {
    HistoryIdentity {
        proof: ProofScope::fixture().expect("scope"),
        cut: 1,
        generation: 7,
        statement: [1; 32],
        program: [2; 32],
        descriptor: [3; 32],
        suite: HashSuite::Sha3_256,
        incoming: [4; 32],
        lowest_address: RAM_START_ADDRESS,
        address_bits,
        log_t,
    }
}

fn ported_checked(
    classes: &[(BigintFlavour, u64)],
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
    BigintHeader,
) {
    let config = Configuration::RV64I.with(Addon::Xbigint);
    let (statement, pp, witness) =
        program_fixture_under(Program::CountingLoop, 6, ProgramMode::Committed, config);
    let mut counts = [0u64; BIGINT_CLASSES];
    for &(flavour, live) in classes {
        counts[usize::from(flavour.index())] = live;
    }
    let header = BigintHeader {
        counts,
        integer_counts: Default::default(),
    };
    (statement, pp, witness, header)
}

fn build_checked<'a>(
    statement: &'a Statement,
    pp: &'a ProverPreprocessing<TransparentBits>,
    witness: &BinaryJoltWitness,
    header: BigintHeader,
) -> CheckedInputs<'a, TransparentBits> {
    CheckedInputs::of_statement(
        pp.verifier(),
        statement,
        witness.trace_exponent().expect("trace exponent"),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .expect("checked statement")
    .with_key_bigint_counts(header)
    .expect("with key bigint counts")
}

fn sample_native_endpoints(placement: &BigintPlacement) -> Vec<BigintNativeEndpoint> {
    let mut endpoints = Vec::new();
    for class in placement.classes() {
        let log_rec = log_class_records(class);
        let omega = Omega::tensors(vec![
            OmegaTensor::scalar_window(0, vec![f(3); log_rec]).expect("tensor")
        ])
        .expect("omega");
        endpoints.push(BigintNativeEndpoint {
            ordinal: class.ordinal(),
            source: SourceId::RamPre,
            weights: vec![(0, omega.clone())],
            value: f(11 + class.ordinal() as u128),
        });
        let post_offset = if class.ports().is_some_and(|t| t.bases().len() == 3) {
            8
        } else {
            4
        };
        endpoints.push(BigintNativeEndpoint {
            ordinal: class.ordinal(),
            source: SourceId::RamPost,
            weights: vec![(post_offset, omega)],
            value: f(29 + class.ordinal() as u128),
        });
    }
    endpoints
}

mod projections;

// keep: (e) malformed exits, missing Keccak prefix, foreign view identity/invocation, and device faults fail closed
#[test]
#[ignore = "device suite: requires CUDA GPU"]
fn malformed_exits_keccak_prefix_join_binding_and_device_faults() {
    let mul = BigintFlavour::from_index(0).expect("mul");
    let (statement, pp, witness, header) = ported_checked(&[(mul, 1)]);
    let checked = build_checked(&statement, &pp, &witness, header);
    let placement = checked.families().bigint_placement().expect("placement");
    let plan = checked.port_plan();

    // Malformed exit (wrong delta count) rejected.
    assert!(assemble_port_exit(placement, f(1), &[], &[]).is_err());
    let mut t = fresh_transcript(14);
    let mut v = reg_vectors(placement);
    let reg = RegisteredBigint::register(
        &ClearDomain,
        placement,
        &sample_native_endpoints(placement),
        (&mut t, &mut v),
    )
    .expect("reg");
    let pending = PendingCycleClaim {
        r_bit: vec![f(1); 6],
        alphas: vec![f(1); reg.gathers().len()],
        residual: f(0),
    };
    let bad_exit = PortExit {
        memory: Some(f(1)),
        deltas: vec![f(1), f(2)],
    };
    assert!(build_prefix_packet(plan, placement, &reg, &pending, &bad_exit, None, 0).is_err());

    // Omitting Keccak PortPrefix when `keccak_ported > 0` fails closed; supplying it joins cleanly.
    let ok_exit_with_k = PortExit {
        memory: Some(f(1)),
        deltas: vec![f(2), f(3)],
    };
    assert!(
        build_prefix_packet(plan, placement, &reg, &pending, &ok_exit_with_k, None, 1).is_err()
    );
    let mut k_gather = OffsetGather::new(SourceId::RamPre);
    let k_r_bit: [F128; 6] = [f(1); 6];
    let k_omega = Omega::tensors(vec![
        OmegaTensor::word_window(0, vec![], &k_r_bit).expect("w")
    ])
    .expect("o");
    let k_prov = PortProvider::Keccak(KeccakPartition::Short);
    k_gather
        .add_port_weight(k_prov, 0, f(5), &k_omega)
        .expect("k weight");
    let k_prefix = PortPrefix::new(
        [PortGeometry {
            provider: k_prov,
            ports: 1,
            words: 1,
            lane_bits: 0,
            records: 0,
        }]
        .into_iter(),
        [(&k_gather, f(7))],
        &pending.r_bit,
        &[f(3)],
    )
    .expect("k pref");
    // Joining X + Keccak through verifier's PortPrefix::join succeeds cleanly when both are supplied.
    assert!(build_prefix_packet(
        plan,
        placement,
        &reg,
        &pending,
        &ok_exit_with_k,
        k_prefix,
        1
    )
    .expect("joined prefix")
    .is_some());

    // Foreign identity, wrong invocation, and out-of-range header base fail closed with mandatory fault latch.
    let mut shape = Shape::new(6, 12, Vec::new());
    let id_h = shape.table::<u32>(4, 0..=10).expect("h");
    let id_o = shape.table::<u64>(12, 0..=10).expect("o");
    let id_d = shape.table::<u64>(4, 0..=10).expect("d");
    let id_f = shape.table::<u32>(2, 0..=10).expect("f");
    let id_rb = shape.table::<F128>(6, 0..=10).expect("rb");
    let id_a = shape.table::<F128>(3, 0..=10).expect("a");
    let id_eq = shape.table::<F128>(2, 0..=10).expect("eq");
    let id_part = shape.table::<F128>(2, 0..=10).expect("part");
    let id_out = shape.table::<F128>(1, 0..=10).expect("out");
    let ctx = test_context(&shape);

    let bad_headers = [5u32, 255, 0, 0]; // base 255 + 4 > 2^8!
    let fault = DeviceTable::from_host(&ctx, id_f, &[0u32, 0]).expect("fault");
    let active_id = identity(6, 8);
    let view = ResidentBigintPortView::from_history(
        active_id,
        1,
        &placement.classes()[0],
        FamilyHistory::Bigint {
            headers: DeviceTable::from_host(&ctx, id_h, &bad_headers).expect("h"),
            old: DeviceTable::from_host(&ctx, id_o, &[0u64; 12]).expect("o"),
            deltas: DeviceTable::from_host(&ctx, id_d, &[0u64; 4]).expect("d"),
        },
        fault.clone(),
    )
    .expect("view");
    let rb = DeviceTable::from_host(&ctx, id_rb, &[f(2); 6]).expect("rb");
    let a = DeviceTable::from_host(&ctx, id_a, &[f(3); 3]).expect("a");

    // Foreign identity or invocation fails closed BEFORE launching.
    let mut foreign_id = active_id;
    foreign_id.generation = 99;
    assert!(matches!(
        eval_class_link_target(&ctx, foreign_id, 1, &view, &rb, None, &a, id_eq, id_part, id_out),
        Err(BigintScheduleError::GenerationMismatch)
    ));
    assert!(matches!(
        eval_class_link_target(&ctx, active_id, 2, &view, &rb, None, &a, id_eq, id_part, id_out),
        Err(BigintScheduleError::GenerationMismatch)
    ));
    assert_eq!(fault.to_host().expect("fault")[0], 0);

    // Matching identity launches and latches device fault on out-of-range base.
    assert!(matches!(
        eval_class_link_target(&ctx, active_id, 1, &view, &rb, None, &a, id_eq, id_part, id_out),
        Err(BigintScheduleError::DeviceFault)
    ));
    assert_ne!(fault.to_host().expect("fault")[0], 0);
}
