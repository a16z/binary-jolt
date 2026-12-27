use std::error::Error;

use binary_jolt_arith::{Addon, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::bitz::piop::BigintRows;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::backend::{BitzInput, ProvingBackend};
use binary_jolt_prover::prover::{ProverPreprocessing, WitnessAdmission};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_prover::test_programs::{asm, Program};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};
use binary_jolt_verifier::bitz::leaves::{
    AdviceEndpoint, AdviceKind, NormalizedLeaves, PieceClass,
};
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
use binary_jolt_verifier::HashSuite;
use common::jolt_device::MemoryConfig;
use jolt_field::F128;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::*;
use crate::backend::bitz::ResidentFault;
use crate::bitz::compact::test_support::SOURCE;
use crate::device::BITZ_FRONT;
use crate::CudaBackend;

fn capture(t: &BinaryJoltTranscript) -> Result<EndState, BitzError> {
    EndState::capture(t).map_err(|_| BitzError::ScheduleReceipt)
}

type XbigintFixture = (
    Statement,
    ProverPreprocessing<WhirBits>,
    BinaryJoltWitness,
    BigintHeader,
);

fn build_xbigint_checked_words(
    config: Configuration,
    mode: ProgramMode,
    suite: HashSuite,
    counts: [u64; BIGINT_CLASSES],
    log_t: u8,
    mut words: Vec<u32>,
) -> Result<XbigintFixture, Box<dyn Error>> {
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mode_id = match mode {
        ProgramMode::Public => 1,
        ProgramMode::Committed => 2,
    };
    let row = rows::fixture_for(config, mode_id, suite)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: None,
    };
    let program = preprocess_with_configuration(&elf, memory, DecodeMode::Strict, config)?;
    let prep = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: mode,
            ..Default::default()
        },
        (),
        row.digest(),
        &admission,
        program.entry_pc,
    )?;
    let mut output = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        prep.bytecode(),
        &prep.image(),
        program.entry_pc,
    )?;
    let target_len = 1usize << log_t.max(output.trace.log_T());
    if output.trace.facts.len() < target_len {
        let stall =
            CycleFacts::stall(prep.bytecode(), output.trace.final_pc()).ok_or(BitzError::Shape)?;
        output.trace.facts.resize(target_len, stall);
    }
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let checked = CheckedInputs::of_statement(
        prep.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(log_t.max(output.trace.log_T())))?,
        output.trace.log_K_ram,
        output.trace.final_pc(),
    )?;
    let witness = BinaryJoltWitness::from_facts(
        checked.layout().clone(),
        prep.statics().bytecode.clone(),
        &output.trace.facts,
        prep.initial_ram(&checked),
    )?;
    let header = BigintHeader {
        counts,
        integer_counts: Default::default(),
    };
    Ok((statement, prep, witness, header))
}

fn build_xbigint_checked(
    config: Configuration,
    mode: ProgramMode,
    suite: HashSuite,
    counts: [u64; BIGINT_CLASSES],
    log_t: u8,
) -> Result<XbigintFixture, Box<dyn Error>> {
    build_xbigint_checked_words(
        config,
        mode,
        suite,
        counts,
        log_t,
        Program::CountingLoop.words(),
    )
}

fn commit_shape(
    checked: &CheckedInputs<'_, WhirBits>,
) -> Result<CheckedCommitShape, Box<dyn Error>> {
    let geometry = BitsGeometry {
        log_rows: checked.families().placement().log_rows(),
    };
    Ok(
        CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())?
            .with_hash_suite(checked.preprocessing().hash_suite()),
    )
}

fn build_normalized(
    checked: &CheckedInputs<'_, WhirBits>,
    admitted: &AdmittedArithmetic<'_>,
) -> Result<NormalizedLeaves, Box<dyn Error>> {
    let placement = checked
        .families()
        .bigint_placement()
        .ok_or(BitzError::Shape)?;
    let mut normalized = NormalizedLeaves::default();
    for piece in &admitted
        .shape()
        .ok_or(BitzError::Shape)?
        .leaves
        .combined_classes
    {
        let PieceClass::BigintAdvice {
            ordinal,
            first_bit,
            bits,
        } = *piece
        else {
            continue;
        };
        let class = placement
            .classes()
            .iter()
            .find(|class| class.ordinal() == ordinal)
            .ok_or(BitzError::Shape)?;
        let log_rec = class.live().next_power_of_two().ilog2() as usize;
        let point = vec![F128::from_raw(5); log_rec];
        let tensor = match bits {
            TableBits::Scalar => OmegaTensor::scalar_window(0, point)?,
            TableBits::Word => OmegaTensor::word_window(
                0,
                point,
                &std::array::from_fn(|b| F128::from_raw(17 + b as u128)),
            )?,
        };
        normalized.advice.push(AdviceEndpoint {
            kind: AdviceKind::Bigint {
                ordinal,
                first_bit,
                bits,
            },
            omega: Omega::tensors(vec![tensor])?,
            value: F128::from_raw(7),
        });
    }
    Ok(normalized)
}

fn declare_live_reduce_cycles(
    shape: &mut Shape,
    checked: &CheckedInputs<'_, WhirBits>,
    admitted: &AdmittedArithmetic<'_>,
    suite: HashSuite,
) -> Result<(), Box<dyn Error>> {
    let layout = admitted.layout().ok_or(BitzError::Shape)?;
    let normalized = build_normalized(checked, admitted)?;
    let mut cap_t =
        BinaryJoltTranscript::new_with_seed(&[suite.id() as u8; 32].into(), &0_u64, [0; 32]);
    let cap = bigint_family_capacity(
        checked.families(),
        layout,
        &normalized,
        Vec::new(),
        &mut cap_t,
    )?;
    shape.reduce_cycles(checked.layout(), Some(cap))?;
    Ok(())
}

// keep: (e) Missing, stale, replayed, faulted, mixed-native, and empty-X strict bindings fail closed before CPU dispatch.
#[test]
fn strict_xbigint_rejects_missing_stale_and_empty_bindings() -> Result<(), Box<dyn Error>> {
    let config = Configuration::RV64I.with(Addon::Xbigint);
    let mut live_counts = [0u64; BIGINT_CLASSES];
    live_counts[0] = 2;
    let (statement, prep, witness, header) = build_xbigint_checked(
        config,
        ProgramMode::Public,
        HashSuite::Sha3_256,
        live_counts,
        7,
    )?;
    let checked = CheckedInputs::of_statement(
        prep.verifier(),
        &statement,
        witness.trace_exponent()?,
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )?
    .with_key_bigint_counts(header)?;
    let admitted = AdmittedArithmetic::from_checked(&checked)?;
    let commit = commit_shape(&checked)?;
    let mut shape = Shape::new(
        checked.log_T() as u32,
        1 << checked.families().placement().log_committed_sheets(),
        Vec::new(),
    );
    shape.commit(&commit)?;
    let shape_arith = admitted.shape().ok_or(BitzError::Shape)?;
    let placed_geo = admitted.placed_geometry().ok_or(BitzError::Shape)?;
    shape.declare_bigint_bitz(&placed_geo, &shape_arith.leaves.combined_classes, 0, true)?;
    declare_live_reduce_cycles(&mut shape, &checked, &admitted, HashSuite::Sha3_256)?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let empty_rows: [BigintRows; BIGINT_CLASSES] = BigintRows::fixture_classes();
    let mut transcript = BinaryJoltTranscript::new_with_seed(&[9; 32].into(), &0_u64, [0; 32]);
    let before = capture(&transcript)?;
    let err = session.prove_bitz(
        &checked,
        BitzInput::Bigint {
            rows: &empty_rows,
            witness: &witness,
        },
        &mut transcript,
    );
    assert!(matches!(err, Err(BinaryJoltProverError::Device(e)) if e.is::<MissingPlacement>()));
    assert_eq!(session.bitz_runs(), 0);
    assert_eq!(capture(&transcript)?, before);

    // Stale/mismatched duplex token invalidates binding without touching transcript.
    let proof = ProofScope::fixture()?;
    let wrong_seed = BinaryJoltTranscript::new_with_seed(&[77; 32].into(), &0_u64, [0; 32]);
    let source = CompactSource {
        trace_rows: 1u64 << checked.log_T(),
        ..SOURCE
    };
    let binding = StrictBigintBinding::from_checked(
        &checked,
        proof,
        source,
        commit.clone(),
        capture(&wrong_seed)?,
        None,
        Some(Box::new(|_, _| {
            Err(BitzError::Resident(ResidentFault::InvalidCycle))
        })),
    )?;
    session.install_strict_bigint(&checked, binding)?;
    assert!(session.finish_strict_bigint(proof).is_err());

    let stale_binding = StrictBigintBinding::from_checked(
        &checked,
        proof,
        source,
        commit.clone(),
        capture(&wrong_seed)?,
        None,
        Some(Box::new(|_, _| {
            Err(BitzError::Resident(ResidentFault::InvalidCycle))
        })),
    )?;
    session.install_strict_bigint(&checked, stale_binding)?;
    assert!(session
        .prove_bitz(
            &checked,
            BitzInput::Bigint {
                rows: &empty_rows,
                witness: &witness,
            },
            &mut transcript,
        )
        .is_err());
    assert_eq!(capture(&transcript)?, before);
    assert!(session.finish_strict_bigint(proof).is_err());

    // Scatter fault latch fails closed, invalidates binding, and leaves transcript untouched.
    let fault_binding = StrictBigintBinding::from_checked(
        &checked,
        proof,
        source,
        commit.clone(),
        before.clone(),
        None,
        Some(Box::new(|_, _| {
            Err(BitzError::Resident(ResidentFault::InvalidCycle))
        })),
    )?;
    session.install_strict_bigint(&checked, fault_binding)?;
    assert!(session
        .prove_bitz(
            &checked,
            BitzInput::Bigint {
                rows: &empty_rows,
                witness: &witness,
            },
            &mut transcript,
        )
        .is_err());
    assert_eq!(capture(&transcript)?, before);
    assert!(session.finish_strict_bigint(proof).is_err());

    // Mixed M+X requires StrictNativeBinding and fails closed without resident expansion.
    let mixed_cfg = Configuration::RV64I.with(Addon::M).with(Addon::Xbigint);
    let (m_stmt, m_prep, m_wit, mut m_hdr) = build_xbigint_checked(
        mixed_cfg,
        ProgramMode::Public,
        HashSuite::Sha3_256,
        live_counts,
        7,
    )?;
    m_hdr.integer_counts[0] = 1;
    let m_checked = CheckedInputs::of_statement(
        m_prep.verifier(),
        &m_stmt,
        m_wit.trace_exponent()?,
        m_wit.layout().log_K_ram() as u8,
        m_wit.final_pc(),
    )?
    .with_key_bigint_counts(m_hdr)?;
    let m_admitted = AdmittedArithmetic::from_checked(&m_checked)?;
    let m_commit = commit_shape(&m_checked)?;
    let mut m_shape = Shape::new(
        m_checked.log_T() as u32,
        1 << m_checked.families().placement().log_committed_sheets(),
        Vec::new(),
    );
    m_shape.commit(&m_commit)?;
    let m_arith = m_admitted.shape().ok_or(BitzError::Shape)?;
    let m_geo = m_admitted.placed_geometry().ok_or(BitzError::Shape)?;
    m_shape.declare_bigint_bitz(&m_geo, &m_arith.leaves.combined_classes, 0, true)?;
    declare_live_reduce_cycles(&mut m_shape, &m_checked, &m_admitted, HashSuite::Sha3_256)?;
    let fault_slot = m_shape.table(1, BITZ_FRONT..=BITZ_FRONT)?;
    let m_backend = CudaBackend::emulated(&m_shape)?;
    let m_session = m_backend.session(&m_shape)?;
    let m_source = CompactSource {
        trace_rows: 1u64 << m_checked.log_T(),
        ..SOURCE
    };
    assert!(StrictBigintBinding::from_checked(
        &m_checked,
        proof,
        m_source,
        m_commit.clone(),
        before.clone(),
        None,
        None,
    )
    .is_err());
    let fault_table = m_session.context().reserve(fault_slot, 1)?;
    let m_binding = StrictBigintBinding::from_checked(
        &m_checked,
        proof,
        m_source,
        m_commit,
        before.clone(),
        Some(StrictNativeBinding {
            active: m_wit.cycle_count(),
            fault: fault_table,
        }),
        Some(Box::new(|_, _| {
            Err(BitzError::Resident(ResidentFault::InvalidCycle))
        })),
    )?;
    m_session.install_strict_bigint(&m_checked, m_binding)?;
    assert!(m_session
        .prove_bitz(
            &m_checked,
            BitzInput::Bigint {
                rows: &empty_rows,
                witness: &m_wit,
            },
            &mut transcript,
        )
        .is_err());
    assert_eq!(capture(&transcript)?, before);
    assert!(m_session.finish_strict_bigint(proof).is_err());

    let (e_stmt, e_prep, e_wit, e_hdr) = build_xbigint_checked(
        config,
        ProgramMode::Public,
        HashSuite::Keccak256,
        [0u64; BIGINT_CLASSES],
        7,
    )?;
    let e_checked = CheckedInputs::of_statement(
        e_prep.verifier(),
        &e_stmt,
        e_wit.trace_exponent()?,
        e_wit.layout().log_K_ram() as u8,
        e_wit.final_pc(),
    )?
    .with_key_bigint_counts(e_hdr)?;
    let e_admitted = AdmittedArithmetic::from_checked(&e_checked)?;
    assert!(e_admitted.is_bigint_route() && !e_admitted.has_live_arithmetic());
    let e_commit = commit_shape(&e_checked)?;
    let mut e_shape = Shape::new(
        e_checked.log_T() as u32,
        1 << e_checked.families().placement().log_committed_sheets(),
        Vec::new(),
    );
    e_shape.commit(&e_commit)?;
    check_whir_close(&e_checked, &e_admitted, &e_commit, &e_shape)?;
    let e_backend = CudaBackend::emulated(&e_shape)?;
    let e_session = e_backend.session(&e_shape)?;
    let e_proof = ProofScope::fixture()?;
    let mut e_transcript = BinaryJoltTranscript::new_with_seed(&[3; 32].into(), &0_u64, [0; 32]);
    let e_binding = StrictBigintBinding::from_checked(
        &e_checked,
        e_proof,
        CompactSource {
            trace_rows: 1u64 << e_checked.log_T(),
            ..SOURCE
        },
        e_commit.clone(),
        capture(&e_transcript)?,
        None,
        None,
    )?;
    e_session.install_strict_bigint(&e_checked, e_binding)?;
    let empty_run = e_session.prove_bitz(
        &e_checked,
        BitzInput::Bigint {
            rows: &empty_rows,
            witness: &e_wit,
        },
        &mut e_transcript,
    )?;
    empty_run.validate_front(None, None)?;
    assert_eq!(e_session.bitz_runs(), 0);
    // Native-only empty-X expects zero family reductions and proof-bound WHIR close.
    e_session.check_strict_bigint_whir_close(Some(&e_commit), Some(e_proof))?;
    e_session.record_strict_bigint_whir_close(Some(e_proof))?;
    let counts = e_session.finish_strict_bigint(e_proof)?;
    assert_eq!(
        counts,
        StrictCompletionCounts {
            whir_close: 1,
            ..StrictCompletionCounts::default()
        }
    );
    Ok(())
}
