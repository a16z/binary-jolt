use std::io::{stdout, Write};
use std::sync::Arc;

use crate::capability::{
    strict_release_configuration_capability, strict_release_proof_capability, RELEASE_CONFIGURATION,
};
use crate::continuation_plan::{AdvisedCut, CompiledCut, CutPlanCache, ReleaseOracles};
use crate::device::fits;
use crate::device::{ExpandCapacity, Rv64iPlanError, Shape, StrictReleaseCapacities};
use crate::CudaError;
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, TraceExponent};
use binary_jolt_arith::{CycleFacts, FamilyKind};
use binary_jolt_isa::DecodeMode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{
    admit_resident_statement, ProverPreprocessing, ResidentAdmissionSpec,
};
use binary_jolt_prover::prover::{prove_with_untrusted_advice_in, CpuBackend};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_trace::trace_adapt;
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::proof::{self, LinkPresence};
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::whir::params::ParameterSet;
use binary_jolt_verifier::whir::WhirBits;
use binary_jolt_verifier::HashSuite;
use common::jolt_device::MemoryConfig;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn release_mask63_fixture(
    suite: HashSuite,
    policy: DescriptorPolicy,
) -> (ProverPreprocessing<WhirBits>, Statement, u64, u8) {
    let row = rows::scoped_eth_block_for(RELEASE_CONFIGURATION, suite).unwrap();
    let admission = Admission::admit(policy, &row.encode()).unwrap();
    let words = vec![asm::addi(10, 0, 7), asm::jolt_success()];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: Some(4096),
    };
    let (pre, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        DecodeMode::Strict,
        (),
        true,
        RELEASE_CONFIGURATION,
        &admission,
    )
    .unwrap();
    let entry_pc = admitted.image().entry_address;
    let out = trace_adapt(
        &elf,
        &[],
        &admitted.memory_config(),
        DecodeMode::Strict,
        pre.bytecode(),
        &pre.image(),
        entry_pc,
    )
    .unwrap();
    let statement = Statement {
        continuation: None,
        device: out.device,
    };
    (pre, statement, out.trace.final_pc(), out.trace.log_K_ram)
}

fn bigint_header(mul: u64) -> BigintHeader {
    BigintHeader {
        integer_counts: MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL) * mul),
        counts: [0; 10],
    }
}

fn strict_shape_for(
    pre: &ProverPreprocessing<WhirBits>,
    checked: &CheckedInputs<'_, WhirBits>,
    require_release_policy: bool,
) -> Result<Shape, Rv64iPlanError> {
    let geometry = BitsGeometry {
        log_rows: checked.families().placement().log_rows(),
    };
    let commit =
        CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
            .unwrap()
            .with_hash_suite(pre.hash_suite());
    let capacity = ExpandCapacity::for_descriptor(checked.families(), pre.bytecode().rows().len());
    let capacities = StrictReleaseCapacities::from_checked(checked)?;
    Shape::strict_release(
        pre,
        checked,
        &commit,
        capacity,
        64,
        capacities,
        require_release_policy,
    )
}

// keep: (a) the strict release policy admits only mask 63 and rejects other masks
#[test]
fn strict_release_policy_gates() {
    assert_eq!(
        RELEASE_CONFIGURATION,
        Configuration::ALL_ON.with(Addon::Xbigint)
    );
    assert_eq!(
        strict_release_configuration_capability(RELEASE_CONFIGURATION),
        Ok(())
    );
    for unsupported in [0_u16, 1, 2, 4, 5, 8, 17, 19, 32, 51] {
        let cfg = Configuration::from_mask(unsupported).unwrap();
        assert!(strict_release_configuration_capability(cfg).is_err());
    }

    for suite in HashSuite::ALL {
        let (pre, statement, final_pc, log_ram) =
            release_mask63_fixture(suite, DescriptorPolicy::release());
        let admit = |mul| {
            admit_resident_statement(
                &pre,
                ResidentAdmissionSpec {
                    statement: &statement,
                    log_T: TraceExponent::literal::<8>(),
                    log_K_ram: log_ram,
                    exponents: &[0; 8],
                    final_pc,
                    integer_counts: None,
                    bigint_header: Some(bigint_header(mul)),
                    require_release_policy: true,
                },
            )
            .unwrap()
        };
        let checked = admit(0);
        let cap = strict_release_proof_capability(&checked, checked.chains().unwrap(), true);
        assert_eq!(cap, Ok(()));
        let shape = strict_shape_for(&pre, &checked, true).unwrap();
        assert!(shape.is_strict_release() && shape.requires_device());
        assert_eq!(shape.check_strict_release_binding(&checked), Ok(()));
        let bad = shape.check_strict_release_binding(&admit(1));
        assert_eq!(bad, Err(CudaError::Continuation));
    }

    let (pre_rel, stmt_rel, final_pc, _) =
        release_mask63_fixture(HashSuite::Sha3_256, DescriptorPolicy::release());
    for bad_ram in [27_u8, 28] {
        let refused = CheckedInputs::of_header(
            pre_rel.verifier(),
            &stmt_rel,
            TraceExponent::literal::<8>(),
            bad_ram,
            &[0; 8],
            final_pc,
        );
        assert!(refused.is_err());
    }

    let (pre_exp, stmt_exp, final_pc_exp, log_ram_exp) =
        release_mask63_fixture(HashSuite::Sha3_256, DescriptorPolicy::experimental());
    let exp_spec = ResidentAdmissionSpec {
        statement: &stmt_exp,
        log_T: TraceExponent::literal::<8>(),
        log_K_ram: log_ram_exp,
        exponents: &[0; 8],
        final_pc: final_pc_exp,
        integer_counts: None,
        bigint_header: Some(bigint_header(0)),
        require_release_policy: true,
    };
    assert!(admit_resident_statement(&pre_exp, exp_spec).is_err());
}

#[derive(Clone, Copy)]
enum Population {
    Binary,
    BinaryDirect,
    Crossings,
    Mixed,
    MulOnly,
    Joint,
    BinaryJoint,
}

impl Population {
    fn binary(self) -> bool {
        matches!(self, Self::Binary | Self::BinaryDirect | Self::BinaryJoint)
    }
}

fn build_mask63_elf(population: Population) -> Vec<u8> {
    use binary_jolt_isa::{BigintFlavour, KeccakCall};

    if matches!(population, Population::Crossings) {
        let mut words = vec![asm::auipc(10, 2), asm::addi(7, 0, 7)];
        crossings(&mut words);
        words.push(asm::jolt_success());
        return build_elf64(&words, &[], StrtabOrder::GnuLd);
    }
    let mut words = vec![asm::auipc(10, 2), asm::addi(5, 0, 7), asm::addi(6, 0, 11)];
    for lane in 0..8 {
        words.push(asm::sd(10, 5, lane * 8));
    }
    if matches!(population, Population::BinaryDirect | Population::Mixed) {
        words.push(0x0262_83b3);
    } else if !matches!(population, Population::MulOnly) {
        // MUL, DIV and REM on x5 and x6 exercise both sparse members.
        words.extend([0x0262_83b3, 0x0262_c833, 0x0262_e8b3]);
    }
    if population.binary() {
        words.push(0x0a62_9433);
        // Unaligned straddle store + load at offset +3 (scratch buffer x10 + 192).
        words.push(asm::addi(9, 10, 192));
        words.push(asm::sd(9, 7, 3));
        words.push(asm::ld(13, 9, 3));
        // Xgf128 reads x2:x3 and x4:x5 and overwrites x8:x9 after the crossing.
        words.extend([
            asm::addi(2, 0, 7),
            asm::addi(3, 0, 11),
            asm::addi(4, 0, 11),
            (0x60 << 25) | (4 << 20) | (2 << 15) | (8 << 7) | 0x0b,
        ]);
        if !matches!(population, Population::BinaryDirect) {
            words.extend([asm::addi(14, 9, 1), asm::addi(15, 9, 2)]);
        }
    } else if matches!(population, Population::Mixed) {
        crossings(&mut words);
    }
    if matches!(
        population,
        Population::MulOnly | Population::Joint | Population::BinaryJoint
    ) {
        // 8,192 MULs plus MULMOD cross the auxiliary WHIR threshold.
        const UNROLL: i32 = 32;
        words.push(asm::addi(13, 0, 256));
        words.extend(std::iter::repeat_n(0x0262_83b3, UNROLL as usize));
        words.push(asm::addi(13, 13, -1));
        words.push(asm::bne(13, 0, -4 * (UNROLL + 1)));
    }
    // Xbigint 256-bit MULMOD uses x10 and x11 as inputs and x12 as output.
    words.push(asm::addi(11, 10, 64));
    words.push(asm::addi(12, 10, 128));
    for lane in 0..4 {
        words.push(asm::sd(11, 6, lane * 8));
    }
    words.push(BigintFlavour::from_slot(0, false).unwrap().word());
    words.push(KeccakCall::Sha3_256_64.word());
    words.push(asm::jolt_success());
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}

fn crossings(words: &mut Vec<u32>) {
    // Interleaved classes, five ranks and nonzero deltas in both words.
    for offset in [199, 195, 199, 195, 199] {
        words.push(asm::addi(7, 7, -17));
        words.push(asm::sd(10, 7, offset));
        words.push(asm::ld(13, 10, offset));
    }
}

struct Occupied {
    pre: ProverPreprocessing<WhirBits>,
    statement: Statement,
    witness: BinaryJoltWitness,
    cpu_proof: Vec<u8>,
    advice: AdviceRegion,
    compiled: Arc<CompiledCut>,
    families: FamilyDescriptor,
}

fn occupied(suite: HashSuite, population: Population) -> Occupied {
    let elf = build_mask63_elf(population);
    let binary = population.binary();
    let straddles = binary || matches!(population, Population::Crossings | Population::Mixed);
    let providers = !matches!(population, Population::Crossings);
    let advice_bytes = [0u8; 8];
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: Some(4096),
    };
    let row = rows::scoped_eth_block_for(RELEASE_CONFIGURATION, suite).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let (pre, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        DecodeMode::Strict,
        (),
        true,
        RELEASE_CONFIGURATION,
        &admission,
    )
    .unwrap();
    let entry_pc = admitted.image().entry_address;
    let mut out = trace_adapt(
        &elf,
        &[],
        &admitted.memory_config(),
        DecodeMode::Strict,
        pre.bytecode(),
        &pre.image(),
        entry_pc,
    )
    .unwrap();
    if binary {
        let records = out.trace.precompile_records.as_ref().unwrap();
        assert_eq!(records.gf.len(), 1);
        assert_eq!(records.carryless.len(), 1);
        assert_eq!(out.trace.gf_pairs.len(), 1);
        let pair = out.trace.gf_pairs[0];
        assert_eq!((pair.rs1_hi, pair.rs2_hi), (11, 7));
        assert_ne!(pair.rd_hi_pre, pair.rd_hi_post);
        assert!(out
            .trace
            .straddles
            .iter()
            .map(|s| s.words.xor_deltas.is_some())
            .eq([true, false]));
    }
    let stall = CycleFacts::stall(pre.bytecode(), out.trace.final_pc()).unwrap();
    out.trace
        .facts
        .resize(out.trace.facts.len().max(1 << 14), stall);
    let statement = Statement {
        continuation: None,
        device: out.device,
    };
    let log_t = out.trace.log_T();
    let base_checked = CheckedInputs::of_statement(
        &pre,
        &statement,
        TraceExponent::try_from(u64::from(log_t)).unwrap(),
        out.trace.log_K_ram,
        out.trace.final_pc(),
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_captured_facts(
        base_checked.layout().clone(),
        pre.statics().bytecode.clone(),
        &out.trace.facts,
        pre.initial_ram(&base_checked),
        &statement.device.memory_layout,
        &out.trace.ports,
        &out.trace.straddles,
        out.trace.precompile_records,
        binary.then_some(out.trace.gf_pairs.as_slice()),
    )
    .unwrap();
    let cpu_proof = prove_with_untrusted_advice_in(
        &pre,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        &advice_bytes,
        SourcePreparation::Cpu,
    )
    .unwrap();
    let checked = proof::inspect_checked(&cpu_proof, pre.verifier(), &statement).unwrap();
    if binary {
        assert!(LinkPresence::of_families(checked.families()).gf);
        for kind in [FamilyKind::GfMultiply, FamilyKind::CarrylessMultiply] {
            assert!(checked
                .families()
                .binary()
                .iter()
                .any(|record| record.kind == kind.code()));
        }
    } else {
        assert_eq!(checked.families().binary(), []);
        assert_eq!(out.trace.straddles.len(), if straddles { 10 } else { 0 });
    }
    for family in checked.families().straddle_records() {
        assert_eq!(family.is_some(), straddles);
    }
    assert_eq!(checked.families().has_bigint_records(), providers);
    assert_eq!(!checked.families().keccak_ports().is_empty(), providers);
    assert_eq!(checked.families().has_integer_records(), providers);
    if providers {
        assert!(checked.chains().unwrap().has_shared_ticks());
    }
    let advice = AdviceRegion::new(&statement.device.memory_layout, 8).unwrap();
    let oracle_bytes = fits(&Shape::release_oracles(&pre, advice).unwrap())
        .unwrap()
        .bytes();
    let cut = AdvisedCut::new(checked.families(), None).unwrap();
    let compiled = CutPlanCache::default()
        .plan_working(&pre, log_t, 0, Role::Single, &cut, oracle_bytes)
        .unwrap();
    let memory = compiled.shape.memory_layouts_for(checked.families());
    assert!(memory.covers_hosted_ports(&checked));
    let families = checked.families().clone();
    Occupied {
        pre,
        statement,
        witness,
        cpu_proof,
        advice,
        compiled,
        families,
    }
}

fn prove_and_check_parity(case: Occupied, replan: bool) {
    use crate::{backend::MemoryWork, CudaBackend};
    use binary_jolt_prover::error::BinaryJoltProverError;
    use binary_jolt_verifier::verifier::{verify, VerifyRequest};

    let Occupied {
        pre,
        statement,
        witness,
        cpu_proof,
        advice,
        compiled,
        ..
    } = case;
    let oracles = ReleaseOracles::new(&pre, advice, 5).unwrap();
    let oracle_session = oracles.session().unwrap();
    let backend = if replan {
        use crate::device::{BudgetError, DeviceHandles, GpuError};

        let small = Shape::new(8, 2, Vec::new());
        let handles = DeviceHandles::for_log_t(0, 8).unwrap();
        let mut grown =
            CudaBackend::from_handles_with_plan(handles, &small, fits(&small).unwrap(), 0).unwrap();
        let target = &compiled.arena;
        let initial_cap = grown.arena_capacity();
        let initial_gen = grown.arena_generation();
        assert!(matches!(
            grown.replan_in_place(&compiled.shape, target.clone(), initial_cap),
            Err(GpuError::Budget(BudgetError::Exceeds { .. }))
        ));
        assert_eq!(grown.arena_generation(), initial_gen);
        grown
            .replan_in_place(&compiled.shape, target.clone(), target.bytes())
            .unwrap();
        let grown_gen = grown.arena_generation();
        assert_ne!(grown_gen, initial_gen);
        grown
            .replan_in_place(&compiled.shape, target.clone(), grown.arena_capacity())
            .unwrap();
        assert_eq!(grown.arena_generation(), grown_gen);
        grown
    } else {
        CudaBackend::new(0, &compiled.shape).unwrap()
    };
    let session = backend
        .session_with_oracles(
            &compiled.shape,
            Some(&compiled.arena),
            Some(&oracle_session),
            oracle_session.working_inputs(&compiled.shape),
        )
        .unwrap();
    assert!(session.stage_image(&pre));
    let miss = CudaError::Stage { stage: "ingress" };
    let r = session.stage_ingress_compact(witness.bits(), None, &[]);
    assert!(matches!(r, Err(BinaryJoltProverError::Device(e)) if e.downcast_ref() == Some(&miss)));
    for cuts in 1..=2 {
        let gpu_proof = prove_with_untrusted_advice_in(
            &pre,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            &session,
            &[0u8; 8],
            SourcePreparation::Cpu,
        )
        .unwrap();
        assert_eq!(session.device_work().outer, cuts);
        if !case.families.binary().is_empty() {
            let snap = session.strict_release_completions();
            assert_eq!(snap.keccak_layers, 12);
            assert!(
                snap.published
                    && snap.front >= 1
                    && snap.shared_ticks >= 1
                    && snap.whir_commit >= 1
                    && snap.whir_open >= 1
            );
        }
        assert_eq!(session.router_slots_work(), cuts);
        assert_eq!(session.router_cycles_work(), cuts);
        assert_eq!(session.memory_fallbacks(), MemoryWork::default());
        assert_eq!(
            session.memory_work(),
            MemoryWork {
                read: cuts,
                image: cuts,
                value: cuts,
                bytecode: cuts,
            }
        );
        assert_eq!(gpu_proof, cpu_proof);
        let _ = verify(VerifyRequest::required_bytes(
            pre.verifier(),
            &statement,
            &gpu_proof,
        ))
        .unwrap();
    }
    drop(session);
    drop(oracle_session);
    backend.finish_idle().unwrap();
    oracles.finish().unwrap();
}

// keep: (b) a joint outer proof must authenticate the streamed auxiliary opening.
#[test]
fn joint_auxiliary_stream_rejects_tampering() {
    use binary_jolt_verifier::proof::stream::{ProofReads, ReadSection};
    use binary_jolt_verifier::verifier::{verify, VerifyRequest};

    for suite in HashSuite::ALL {
        for population in [Population::Joint, Population::BinaryJoint] {
            let case = occupied(suite, population);
            let check = |bytes: &[u8]| {
                verify(VerifyRequest::required_bytes(
                    case.pre.verifier(),
                    &case.statement,
                    bytes,
                ))
                .map(drop)
            };
            let mut proof = case.cpu_proof;
            let reads = ProofReads::capture(|| check(&proof)).unwrap();
            let start = reads.section_start(ReadSection::AuxiliaryOpening).unwrap();
            assert!(check(&proof[..start]).is_err());
            proof[start] ^= 1;
            assert!(check(&proof).is_err());
        }
    }
}

// keep: (d) native CUDA mask-63 strict release matches CPU proof bytes across both Sha3_256 and Keccak256
#[test]
#[ignore = "requires CUDA"]
fn strict_release_mask63_cuda_matches_cpu_both_suites() {
    for suite in HashSuite::ALL {
        for population in [
            Population::Binary,
            Population::Joint,
            Population::BinaryJoint,
        ] {
            let case = occupied(suite, population);
            let bitz = case
                .compiled
                .shape
                .bitz_layouts_for(&case.families)
                .unwrap();
            assert!(!bitz.sparse.is_empty());
            if !matches!(population, Population::Binary) {
                assert!(bitz.auxiliary_whir().is_some());
            }
            prove_and_check_parity(case, false);
        }
        let direct = occupied(suite, Population::BinaryDirect);
        prove_and_check_parity(direct, suite == HashSuite::Sha3_256);
        writeln!(
            stdout().lock(),
            "{suite:?} mask63 sparse and direct verified"
        )
        .unwrap();
    }
    strict_release_straddle_ports_both_suites();
}

// keep: (b) a hosted auxiliary holds OUTER leases until the caller consumes the outcome
#[test]
fn mul_only_auxiliary_placement() {
    use crate::device::telemetry::Stage;
    use crate::device::ProofContext;

    for suite in HashSuite::ALL {
        let case = occupied(suite, Population::MulOnly);
        let shape = &case.compiled.shape;
        let bitz = shape.bitz_layouts_for(&case.families).unwrap();
        assert!(bitz.sparse.is_empty());
        let auxiliary = bitz.auxiliary_reduction().unwrap();
        let slots = shape
            .router_layouts_for(&case.families)
            .slots
            .as_ref()
            .unwrap();
        let ctx = ProofContext::for_lease_test(case.compiled.arena.clone());
        let reserve = |id| ctx.reserve(id, ctx.table_capacity(id).unwrap()).unwrap();
        let hosted = auxiliary.member_tables().map(reserve);
        let stage = shape.slots_fold_stage(&case.families);
        if stage == Stage::Slots {
            drop(hosted);
        }
        let _fold = slots.native.fold_tables().map(reserve);
        assert_eq!(stage, Stage::Slots);

        let joint = occupied(suite, Population::Joint);
        assert_eq!(
            joint.compiled.shape.slots_fold_stage(&joint.families),
            Stage::Outer
        );
    }
}

// keep: (b) placed M with no sparse members and an auxiliary oracle proves byte-equal on CUDA and refuses host-row auxiliary commits
#[test]
#[ignore = "requires CUDA"]
fn strict_release_mul_only_auxiliary_matches_cpu() {
    for suite in HashSuite::ALL {
        let case = occupied(suite, Population::MulOnly);
        let bitz = case
            .compiled
            .shape
            .bitz_layouts_for(&case.families)
            .unwrap();
        assert!(bitz.sparse.is_empty());
        assert!(bitz.auxiliary_whir().is_some());
        prove_and_check_parity(case, false);
    }
    use crate::CudaBackend;
    use binary_jolt_prover::{
        error::BinaryJoltProverError,
        prover::{FrontOp, ProvingBackend},
    };
    use binary_jolt_verifier::bitz::auxiliary::AuxSource;
    use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion, Levels};
    use binary_jolt_verifier::transcript::recorded_fixture;
    let levels = Levels::checked(11, &[8, 8], &BitzVersion::DEFAULT).unwrap();
    let root = AuxRoot::at_rate(&levels, 5).unwrap().unwrap();
    let source = AuxSource::new(&levels, Some(&root)).unwrap().unwrap();
    let rows = vec![[1, 0, 0, 0]; 1 << source.geometry().log_rows].into();
    let (shape, mut tx) = (Shape::new(12, 1, Vec::new()), recorded_fixture(b"host-aux"));
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let r = session.front::<WhirBits, _, u64>(FrontOp::CommitBitzAuxiliary {
        source: &source,
        rows,
        transcript: &mut tx,
    });
    let stage = "bitz.auxiliary.host_rows";
    let miss = CudaError::Stage { stage };
    assert!(matches!(r, Err(BinaryJoltProverError::Device(e)) if e.downcast_ref() == Some(&miss)));
    assert_eq!(tx.events(), recorded_fixture(b"host-aux").events());
}

fn strict_release_straddle_ports_both_suites() {
    for suite in HashSuite::ALL {
        for population in [Population::Crossings, Population::Mixed] {
            prove_and_check_parity(occupied(suite, population), false);
        }
        writeln!(
            stdout().lock(),
            "{suite:?} straddle crossings and mixed verified"
        )
        .unwrap();
    }
}
