#![expect(clippy::unwrap_used, reason = "fixed ELF and proof parity assertions")]

use std::cell::{OnceCell, RefCell};
use std::error::Error as StdError;
use std::sync::Arc;

use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::kind_code;
use binary_jolt_arith::{Addon, BitsRow, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, KeccakCall, PortCall};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::{BitsCommitmentProver, PcsDispatchError};
use binary_jolt_prover::continuation::capacity::{CapacityPolicy, CapacityProfile};
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::backend::{BatchOp, BatchOut, MemoryValueInputs};
use binary_jolt_prover::prover::{
    commit_cpu_trace, open_cpu_trace, prove_admitted_in, CpuBackend, LinearTraceRequest,
    ProverPreprocessing, ProvingBackend, TraceCommitInput,
};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::stages::memory::value::Output as ValueOutput;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::*;
use crate::backend::{CudaResidentRows, ProofBinding, StagedRows};
use crate::device::schedule::ram::ports::{CallCounts, PortBinding, Prefix};
use crate::device::whir;
use crate::device::{ExpandCapacity, MEMORY_BYTECODE};
use crate::{CudaBackend, CudaError, MemoryWork};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Missing {
    Deltas,
    LastDelta,
}

#[derive(Clone, Copy)]
struct Tables {
    events: TableId<u64>,
    deltas: Option<TableId<u64>>,
}

struct Probe<'a> {
    witness: &'a BinaryJoltWitness,
    committed: OnceCell<Arc<[BitsRow]>>,
    events: &'a [[u64; 6]],
    missing: Option<Missing>,
    shape: RefCell<Option<(Shape, Tables)>>,
    device: Option<(&'a CudaSession<'a>, Tables)>,
    proof: RefCell<Option<Arc<ProofBinding>>>,
    binding: RefCell<Option<PortBinding<'a>>>,
}

impl ProvingBackend for Probe<'_> {
    type Sink = ClearSends;
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        // Admission may recode the address indicators before the CPU commits the rows.
        self.committed.set(Arc::clone(input.host_rows()?)).unwrap();
        let rows = input.host_rows()?;
        commit_cpu_trace(input.commit, rows, transcript, input.defer)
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
                let output = self.probe_memory_read(
                    checked,
                    kernels,
                    (transcript, vectors, wire),
                    inputs,
                    sends,
                )?;
                Ok(BatchOut::MemoryRead(Box::new(output)))
            }
            BatchOp::MemoryValue {
                checked,
                kernels,
                transcript,
                wire,
                inputs,
                sends,
            } => {
                let output =
                    self.probe_memory_value(checked, kernels, (transcript, wire), inputs, sends)?;
                Ok(BatchOut::MemoryValue(Box::new(output)))
            }
            other => CpuBackend.prove_batch(other),
        }
    }
}

impl Probe<'_> {
    fn probe_memory_read<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut WireOutput),
        inputs: MemoryReadInputs<'_>,
        sends: &mut ClearSends,
    ) -> Result<Output, BinaryJoltProverError> {
        let witness = inputs.witness;
        let call = !self.witness.port_calls().is_empty();
        let prefix = if let Some(weights) = inputs.port_prefix {
            Prefix::new(checked.port_plan(), &weights.as_prefix()).unwrap()
        } else {
            Prefix::default()
        };
        if let Some((session, tables)) = self.device {
            let ctx = session.context();
            let scope = kernels.session().proof_scope();
            let layouts = session.shape.memory_layouts_for(checked.families());
            let layout = layouts.read.as_ref().unwrap();
            let ports = layout.ports.as_ref().unwrap();
            // The probe commits on the CPU. Retain the proof binding through
            // Value just as the CUDA oracle would for a complete device run.
            let resident = session.track_ingress(checked, || {
                let host = self.committed.get().unwrap();
                let offset = whir::rows_offset(&ctx.device().plan, host.len()).unwrap();
                let claimed = whir::stage_rows(ctx, offset, host.len(), host.as_flattened())
                    .map_err(device_error)?;
                Ok(CudaResidentRows {
                    proof: None,
                    claimed,
                    host: Some(Arc::clone(host)),
                    row_count: host.len(),
                })
            })?;
            let proof = session.proofs.lock().unwrap().commit(&resident).unwrap();
            assert!(self.proof.replace(proof).is_none());
            let reader = kernels.session().cycle_reader(witness).unwrap();
            use crate::device::{ExpandedTrace, TraceOrigin, TraceRows as DeviceTraceRows};
            let rows_info = DeviceTraceRows {
                stream: None,
                native: witness.bits().unwrap().len(),
                origin: TraceOrigin::new(witness.layout(), witness.bytecode().rows()),
                claim: StagedRows::new(&resident).claim,
            };
            let expanded =
                ExpandedTrace::from_host_reader(ctx, session.shape, &reader, rows_info).unwrap();
            *session.expanded.lock().unwrap() = Some(expanded.bind_proof(scope));
            let events = self.events.as_flattened();
            let (head, tail) = events.split_at(events.len() / 2);
            let mut source = ResidentPorts {
                events: ingress::upload(ctx, tables.events, head, tail).unwrap(),
                calls: CallCounts::default(),
                call_deltas: None,
                prefix,
            };
            if let Some(deltas) = tables.deltas {
                source.calls =
                    CallCounts::new(&[(PortCall::Keccak(KeccakCall::KeccakF), 1)]).unwrap();
                {
                    let mut full = source.clone();
                    full.call_deltas = Some(DeviceTable::from_host(ctx, deltas, &[0; 25]).unwrap());
                    let _control = ports.bind(scope, full).unwrap();
                    assert!(paired_source(session, ports, checked, scope)?.is_some());
                }
                if self.missing == Some(Missing::LastDelta) {
                    source.call_deltas =
                        Some(DeviceTable::from_host(ctx, deltas, &[0; 24]).unwrap());
                }
            }
            let _ = self
                .binding
                .replace(Some(ports.bind(scope, source).unwrap()));
            if self.missing.is_some() {
                let before = transcript.device_duplex().unwrap().unwrap();
                assert!(admit(session, layout, checked, scope, transcript, &inputs)?.is_none());
                assert_eq!(transcript.device_duplex().unwrap(), Some(before));
                assert!(paired_source(session, ports, checked, scope)?.is_none());
            }
            session
                .prove_batch(BatchOp::MemoryRead {
                    checked,
                    kernels,
                    transcript,
                    vectors,
                    wire,
                    inputs,
                    sends,
                })?
                .into_memory_read()
        } else {
            let log_t = witness.cycle_count().ilog2();
            let sheets = 1 << checked.families().placement().log_committed_sheets();
            let mut shape = Shape::new(log_t, sheets, Vec::new());
            shape
                .expand(ExpandCapacity::for_trace(
                    log_t,
                    self.witness.layout().configuration().zicclsm(),
                    self.witness.bytecode().rows().len(),
                ))
                .unwrap();
            let groups = self.events.len();
            let calls = usize::from(call);
            let crossings = groups - calls;
            let stores = self
                .events
                .iter()
                .filter(|e| (e[0] >> 63) == 0 && ((e[0] >> 32) & 255) >= 9)
                .count();
            let counts = RamPortCounts {
                groups,
                cycles: groups,
                occurrences: crossings * 2 + 25 * calls,
                writers: stores * 2 + 25 * calls,
                writer_groups: stores + calls,
                families: checked.port_plan().families().len(),
                writer_families: checked.port_plan().writers().count(),
                protected: true,
            };
            shape
                .memory_read_with_ports(checked, counts, prefix.field_count())
                .unwrap();
            let mut table = |words| shape.table(words, MEMORY_READ..=MEMORY_BYTECODE).unwrap();
            let tables = Tables {
                events: table(groups * 6),
                deltas: call.then(|| table(25)),
            };
            let _ = self.shape.replace(Some((shape, tables)));
            CpuBackend
                .prove_batch(BatchOp::MemoryRead {
                    checked,
                    kernels,
                    transcript,
                    vectors,
                    wire,
                    inputs,
                    sends,
                })?
                .into_memory_read()
        }
    }

    fn probe_memory_value<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, wire): (&mut T, &mut WireOutput),
        inputs: MemoryValueInputs<'_>,
        sends: &mut ClearSends,
    ) -> Result<ValueOutput, BinaryJoltProverError> {
        let op = BatchOp::MemoryValue {
            checked,
            kernels,
            transcript,
            wire,
            inputs,
            sends,
        };
        if let Some((session, _)) = self.device {
            session.prove_batch(op)?.into_memory_value()
        } else {
            CpuBackend.prove_batch(op)?.into_memory_value()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Mixed,
    SameRegister,
    ProjectedStores,
    CallAndStraddles,
    ReservedKeccak,
    ReservedEmptyStore,
}

struct Fixture {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    layout: Layout,
    witness: BinaryJoltWitness,
    trace: Execution,
}

fn build_fixture(words: &[u32], configuration: Configuration, log_t: u32, wide: bool) -> Fixture {
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let mem = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65_536,
        heap_size: if wide { 8 << 22 } else { 0x4000 },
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
    assert!(output.trace.source_rows <= 1 << log_t);
    output.trace.facts.resize(1 << log_t, stall);
    let log_k_ram = output
        .trace
        .log_K_ram
        .max((image_end - 1).bit_width() as u8)
        .max(if wide { 22 } else { 0 });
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
    let layout = checked.layout().clone();
    let precompile_records = output.trace.precompile_records.take();
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        layout.clone(),
        preprocessing.statics().bytecode.clone(),
        &output.trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &output.trace.ports,
        &output.trace.straddles,
        precompile_records,
    )
    .unwrap();
    Fixture {
        preprocessing,
        statement,
        layout,
        witness,
        trace: output.trace,
    }
}

fn run(discard: bool, case: Case, log_t: u32) {
    let mut configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let mut words = match case {
        Case::ReservedEmptyStore => vec![
            asm::auipc(9, 1),
            asm::addi(5, 0, -17),
            asm::sd(9, 5, 0),
            asm::sd(9, 5, 8),
            asm::ld(6, 9, 5),
            asm::lw(7, 9, 6),
        ],
        _ => vec![
            asm::auipc(9, 1),
            asm::addi(5, 0, -17),
            asm::sd(9, 5, 5),
            asm::ld(6, 9, 5),
            asm::sd(9, 5, 5),
            asm::lw(if discard { 0 } else { 7 }, 9, 7),
        ],
    };
    if case == Case::SameRegister {
        drop(words.splice(0..0, [asm::addi(5, 5, 1); 32]));
    }
    if case == Case::ProjectedStores {
        words.extend([asm::sd(9, 5, 16); 2]);
    }
    let call = case == Case::CallAndStraddles;
    if call || case == Case::ReservedKeccak {
        configuration = configuration.with(Addon::Xkeccak);
    }
    if call {
        words.extend([
            asm::auipc(10, 2),
            asm::addi(10, 10, -4 * (words.len() as i32)),
            KeccakCall::KeccakF.word(),
        ]);
    }
    words.push(asm::jolt_success());
    let Fixture {
        preprocessing,
        statement,
        layout,
        witness,
        trace,
    } = build_fixture(&words, configuration, log_t, case == Case::ProjectedStores);
    let meta = preprocessing.verifier().program().metadata();
    let witness = if matches!(case, Case::ReservedKeccak | Case::ReservedEmptyStore) {
        let mut counts = [0u32; RecordType::COUNT];
        if case == Case::ReservedKeccak {
            counts[usize::from(RecordType::Keccak(KeccakPartition::Sponge).id())] = 1;
            counts[usize::from(RecordType::StraddleLoad(0).id())] = 1;
        }
        counts[usize::from(RecordType::StraddleStore(0).id())] = 1;
        for s in &trace.straddles {
            counts[usize::from(RecordType::straddle(s.pair).unwrap().id())] += 1;
        }
        let entries = counts
            .into_iter()
            .enumerate()
            .filter(|&(_, cap)| cap > 0)
            .map(|(id, cap)| (RecordType::from_id(id as u8).unwrap(), cap));
        let profile = CapacityProfile::from_capacities(entries).unwrap();
        witness.with_capacity_policy(CapacityPolicy::Profile(profile))
    } else {
        witness
    };
    let mut events: Vec<_> = trace
        .straddles
        .iter()
        .map(|e| {
            let delta = e.words.xor_deltas.as_deref().unwrap_or(&[0, 0]);
            [
                e.cycle as u64
                    | (u64::from(kind_code(e.pair.kind).unwrap()) << 32)
                    | (u64::from(e.pair.offset) << 40),
                (e.words.first_address - meta.lowest_address) / 8,
                e.words.pre_words[0],
                e.words.pre_words[1],
                delta[0],
                delta[1],
            ]
        })
        .collect();
    if call {
        let record = &trace.ports[0];
        let tag = record.cycle as u64 | (u64::from(record.call.advice_code()) << 32) | (1 << 63);
        let base = (record.ports[0].first_address - meta.lowest_address) / 8;
        events.push([tag, base, 0, 0, 0, 0]);
    }
    let prove_result = |probe: &Probe<'_>| {
        prove_admitted_in(
            &preprocessing,
            &statement,
            &witness,
            None,
            &BinaryJoltBackend::optimized(),
            probe,
            &ParameterSet::default(),
            SourcePreparation::Cpu,
            |_| {},
        )
    };
    let prove = |probe: &Probe<'_>| {
        let proof = prove_result(probe).unwrap();
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
        proof
    };
    let cpu = Probe {
        witness: &witness,
        committed: OnceCell::new(),
        events: &events,
        missing: None,
        shape: RefCell::default(),
        device: None,
        proof: RefCell::default(),
        binding: RefCell::default(),
    };
    let bytes = prove(&cpu);
    let (mut shape, id) = cpu.shape.take().unwrap();
    shape.memory_value(&layout).unwrap();
    if call {
        for missing in [Missing::Deltas, Missing::LastDelta] {
            let backend = CudaBackend::new(0, &shape).unwrap();
            let session = backend.session(&shape).unwrap();
            let device = Probe {
                witness: &witness,
                committed: OnceCell::new(),
                events: &events,
                missing: Some(missing),
                shape: RefCell::default(),
                device: Some((&session, id)),
                proof: RefCell::default(),
                binding: RefCell::default(),
            };
            let error = prove_result(&device).unwrap_err();
            let cause = std::iter::successors(Some(&error as &dyn StdError), |&e| e.source())
                .find_map(|e| e.downcast_ref::<CudaError>());
            assert_eq!(
                cause,
                Some(&CudaError::Stage {
                    stage: "memory.read",
                }),
                "{error:?}"
            );
            assert_eq!(session.memory_work(), MemoryWork::default());
            assert_eq!(session.memory_fallbacks(), MemoryWork::default());
        }
        return;
    }
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let device = Probe {
        witness: &witness,
        committed: OnceCell::new(),
        events: &events,
        missing: None,
        shape: RefCell::default(),
        device: Some((&session, id)),
        proof: RefCell::default(),
        binding: RefCell::default(),
    };
    let actual = prove(&device);
    assert_eq!(bytes, actual);
    let miss = CudaError::Stage { stage: "ingress" };
    let result = session.require_exec_rows(None);
    assert!(
        matches!(result, Err(BinaryJoltProverError::Device(e)) if e.downcast_ref() == Some(&miss))
    );
    assert_eq!(
        (session.memory_work(), session.memory_fallbacks()),
        (
            MemoryWork {
                read: 1,
                value: 1,
                ..MemoryWork::default()
            },
            MemoryWork::default()
        )
    );
}

// keep: (b) Inline store deltas cannot supply a missing or short KeccakF table.
#[test]
#[ignore = "requires a CUDA device"]
fn mixed_ports_refuse_missing_and_short_deltas() {
    run(true, Case::CallAndStraddles, 8);
}

// keep: (d) occupied Read and Value must reproduce the CPU prover's complete verified transcript
#[test]
#[ignore = "requires a CUDA device"]
fn native_straddle_read_value_transcript() {
    for log_t in [4, 7, 8, 12, 15, 18] {
        run(true, Case::Mixed, log_t);
    }
    run(true, Case::SameRegister, 8);
    run(true, Case::ProjectedStores, 15);
    run(true, Case::ReservedKeccak, 8);
    run(false, Case::ReservedEmptyStore, 8);
}
