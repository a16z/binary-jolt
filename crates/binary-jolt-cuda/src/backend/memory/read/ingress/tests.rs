use std::cell::{Cell, OnceCell};
use std::sync::Arc;

use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::{Addon, BitsRow, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, KeccakCall};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::{BitsCommitmentProver, PcsDispatchError};
use binary_jolt_prover::continuation::capacity::{CapacityPolicy, CapacityProfile};
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{
    commit_cpu_trace, open_cpu_trace, prove_admitted_in, BatchOp, BatchOut, ClearSends, CpuBackend,
    LinearTraceRequest, ProverPreprocessing, ProvingBackend, TraceCommitInput,
};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_field::F128;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::*;
use crate::backend::StagedRows;
use crate::device::ExpandCapacity;
use crate::CudaBackend;

struct CompactProbe<'a> {
    witness: &'a BinaryJoltWitness,
    committed: OnceCell<Arc<[BitsRow]>>,
    log_t: u32,
    log_k_ram: u8,
    live: usize,
    cap: u32,
    expected_slots: usize,
    checked: Cell<bool>,
}

#[expect(clippy::unwrap_used, reason = "fixed valid RV64I test programs")]
fn check_session_ingress<S: BitsCommitmentScheme, D: DigitWord>(
    probe: &CompactProbe<'_>,
    checked: &CheckedInputs<'_, S>,
    kernels: &CpuKernels<'_, D>,
    inputs: &MemoryReadInputs<'_>,
    (plan, ports): (&RamPortPlan, &PortFamilies),
) {
    let sheets = 1 << checked.families().placement().log_committed_sheets();
    let used = ExpandCapacity::of_witness(probe.witness).unwrap();
    let prefix_fields = inputs.port_prefix.map_or(0, |weights| {
        Prefix::new(plan, &weights.as_prefix())
            .unwrap()
            .field_count()
    });
    let mut shape = Shape::new(probe.log_t, sheets, Vec::new());
    shape
        .memory_read_for_families(checked.families(), plan, ports, prefix_fields)
        .unwrap();
    shape.memory_value(checked.layout()).unwrap();
    let default = ExpandCapacity::for_trace(probe.log_t, used.zicclsm, used.bytecode_rows);
    shape
        .expand(ExpandCapacity {
            tape: default.tape.max(used.tape),
            patches: default.patches.max(used.patches),
            ..default
        })
        .unwrap();
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let read = shape.memory_layouts().read.as_ref().unwrap();
    let port_layout = read.ports.as_ref().unwrap();
    let scope = kernels.session().proof_scope();

    let proof = {
        let resident = session
            .track_ingress(checked, || {
                session.stage_ingress(probe.committed.get().unwrap())
            })
            .unwrap();
        let proof = session.proofs.lock().unwrap().commit(&resident).unwrap();
        let expanded = session
            .expand_trace(
                kernels,
                inputs.witness,
                inputs.witness.bits().unwrap(),
                StagedRows::new(&resident),
                None,
            )
            .unwrap()
            .unwrap();
        *session.expanded.lock().unwrap() = Some(expanded.bind_proof(scope));
        proof
    };

    let (lease, compact_lease) = read
        .stage_ports(&session, kernels, inputs)
        .unwrap()
        .unwrap();
    let (id, inv) = session
        .compact_port_reservation(checked.families(), scope)
        .unwrap();
    // Not published yet -> take must fail.
    assert!(session
        .take_compact_port_ingress(checked.families(), id, inv)
        .is_err());

    let bit = &inputs.router_slots.x[..6];
    let prepared = session
        .with_expanded_trace(|expanded| {
            let live_src = port_layout.source(scope).unwrap().unwrap();
            port_layout
                .prepare_build(session.context(), live_src, expanded, bit, read.lift)
                .unwrap()
                .unwrap()
        })
        .unwrap();
    let addr = vec![F128::from_raw(2); usize::from(probe.log_k_ram)];
    let built = prepared.launch().unwrap();
    port_layout.publish(scope, &built, &addr).unwrap();
    drop(built);

    // Wrong generation or invocation must fail without consuming the entry.
    let mut wrong_gen = id;
    wrong_gen.generation += 1;
    assert!(session
        .take_compact_port_ingress(checked.families(), wrong_gen, inv)
        .is_err());
    assert!(session
        .take_compact_port_ingress(checked.families(), id, inv + 1)
        .is_err());

    // Drop PortLease (as memory.value does): CompactPortIngress must survive into memory.bytecode.
    drop(lease);

    if probe.live != 4 {
        // Take consumes the ingress once; validation succeeds and a second take fails.
        let taken = session
            .take_compact_port_ingress(checked.families(), id, inv)
            .unwrap();
        assert_eq!(taken.invocation(), inv);
        assert_eq!(taken.slots().len(), probe.expected_slots);
        assert!(taken.prefix().is_some());
        let validated = taken.validate(id, inv, ports).unwrap();
        assert_eq!(validated.slots().len(), probe.expected_slots);
        for vslot in validated.slots() {
            assert_eq!(vslot.live, probe.live);
            assert_eq!(vslot.capacity, probe.cap as usize);
        }
        assert!(session
            .take_compact_port_ingress(checked.families(), id, inv)
            .is_err());
        drop(validated);
        drop(taken);
    }
    // On live == 4, leave CompactPortIngress unconsumed on Shape so Drop cleans it.
    drop(proof);
    drop(session);
    drop(compact_lease);
    let _reopened = backend.session(&shape).unwrap();
}

#[expect(clippy::unwrap_used, reason = "fixed valid RV64I test programs")]
impl ProvingBackend for CompactProbe<'_> {
    type Sink = ClearSends;
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        self.committed.set(Arc::clone(input.rows)).unwrap();
        commit_cpu_trace(input.commit, input.rows, transcript, input.defer)
    }

    fn open_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: S::DispatchState,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
        _: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError> {
        open_cpu_trace(setup, oracle, request, transcript, wire)
    }

    fn prove_batch<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        op: BatchOp<'_, '_, '_, S, T, D, Self::Sink>,
    ) -> Result<BatchOut, BinaryJoltProverError> {
        match op {
            BatchOp::MemoryRead {
                checked,
                kernels,
                transcript,
                vectors,
                wire,
                inputs,
                sends,
            } => {
                let (plan, _links, ports) = checked.families().staged_ports().unwrap();
                check_session_ingress(self, checked, kernels, &inputs, (&plan, &ports));
                self.checked.set(true);
                CpuBackend.prove_batch(BatchOp::MemoryRead {
                    checked,
                    kernels,
                    transcript,
                    vectors,
                    wire,
                    inputs,
                    sends,
                })
            }
            other => CpuBackend.prove_batch(other),
        }
    }
}

#[expect(clippy::unwrap_used, reason = "fixed valid RV64I test programs")]
fn run_guest(live: usize, explicit_cap: Option<u32>, include_straddles: bool) {
    let log_t: u32 = 8;
    let mut configuration = Configuration::RV64I.with(Addon::Xkeccak);
    if include_straddles {
        configuration = configuration.with(Addon::Zicclsm);
    }
    let mut words = vec![
        asm::auipc(9, 1),
        asm::addi(5, 0, -17),
        asm::addi(10, 9, 64),
        asm::addi(11, 9, 320),
        asm::addi(12, 9, 512),
        // Seed non-zero pre-words for Keccak inputs and straddles.
        asm::sd(10, 5, 0),
        asm::sd(11, 5, 0),
        asm::sd(9, 5, 0),
        asm::sd(9, 5, 8),
    ];
    for i in 0..live {
        if i % 2 == 0 {
            words.push(KeccakCall::KeccakF.word());
            words.push(KeccakCall::Sha3_256_64.word());
        } else {
            words.push(KeccakCall::KeccakFXor.word());
            words.push(KeccakCall::Keccak256_64.word());
        }
        match i % 4 {
            0 => {
                words.push(asm::sd(9, 5, 5));
                words.push(asm::ld(6, 9, 5));
            }
            1 => {
                words.push(asm::sw(9, 5, 6));
                words.push(asm::lw(7, 9, 6));
            }
            2 => {
                words.push(asm::sh(9, 5, 7));
                words.push(asm::lh(6, 9, 7));
            }
            _ => {
                words.push(asm::sd(9, 5, 3));
                words.push(asm::lhu(7, 9, 7));
            }
        }
        // Shift bases slightly on subsequent iterations so bases vary across records.
        words.push(asm::addi(10, 10, 8));
        words.push(asm::addi(11, 11, 8));
        words.push(asm::addi(12, 12, 8));
    }
    words.push(asm::jolt_success());

    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mem = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65_536,
        heap_size: 0x4000,
        program_size: None,
    };
    let program =
        preprocess_with_configuration(&elf, mem, DecodeMode::Strict, configuration).unwrap();
    let preprocessing = ProverPreprocessing::<WhirBits>::new(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        program.entry_pc,
    )
    .unwrap();
    let meta = preprocessing.verifier().program().metadata();
    let image_end = meta.image_start + (1_u64 << meta.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - meta.lowest_address) / 8;
    let memory = MemoryConfig {
        program_size: Some(
            program
                .memory_config
                .program_size
                .unwrap_or(0)
                .max(8 * (image_end - ram_start)),
        ),
        ..program.memory_config
    };
    let mut output = trace_adapt(
        &elf,
        &[],
        &memory,
        DecodeMode::Strict,
        preprocessing.bytecode(),
        &preprocessing.image(),
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    let final_pc = output.trace.final_pc();
    let stall = CycleFacts::stall(preprocessing.bytecode(), final_pc).unwrap();
    assert!(output.trace.facts.len() <= 1 << log_t);
    output.trace.facts.resize(1 << log_t, stall);
    let log_k_ram = output
        .trace
        .log_K_ram
        .max((image_end - 1).bit_width() as u8);
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(log_t)).unwrap(),
        log_k_ram,
        final_pc,
    )
    .unwrap();
    let cap = explicit_cap.unwrap_or(live.max(1) as u32);
    let mut entries = vec![
        (RecordType::Keccak(KeccakPartition::Short), cap),
        (RecordType::Keccak(KeccakPartition::Sponge), cap),
    ];
    if include_straddles {
        for family in StraddleFamily::ALL {
            let mut spare = cap - live as u32;
            for &pair in family.pairs() {
                let count = output
                    .trace
                    .straddles
                    .iter()
                    .filter(|s| s.pair == pair)
                    .count();
                if count > 0 || live == 0 {
                    entries.push((RecordType::straddle(pair).unwrap(), count as u32 + spare));
                    spare = 0;
                    if live == 0 {
                        break;
                    }
                }
            }
        }
    }
    let profile = CapacityProfile::from_capacities(entries).unwrap();
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &output.trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &output.trace.ports,
        &output.trace.straddles,
        output.trace.precompile_records,
    )
    .unwrap()
    .with_capacity_policy(CapacityPolicy::Profile(profile));

    let probe = CompactProbe {
        witness: &witness,
        committed: OnceCell::new(),
        log_t,
        log_k_ram,
        live,
        cap,
        expected_slots: if include_straddles { 4 } else { 2 },
        checked: Cell::new(false),
    };
    let proof = prove_admitted_in(
        &preprocessing,
        &statement,
        &witness,
        None,
        &BinaryJoltBackend::optimized(),
        &probe,
        &ParameterSet::default(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap();
    assert!(probe.checked.get());
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
}

// keep: (e) CUDA compact port ingress refuses pre-publish, stale generation/invocation and double takes, validates once across empty and occupied cuts, and clears unconsumed entries on session drop
#[test]
#[ignore = "requires a CUDA device"]
fn native_compact_scatter_ingress_lifecycle() {
    run_guest(0, Some(2), false);
    for (live, cap) in [
        (0, Some(2)),
        (1, None),
        (3, Some(4)),
        (3, Some(3)),
        (4, None),
    ] {
        run_guest(live, cap, true);
    }
}
