#![expect(clippy::unwrap_used, reason = "fixed ELF and proof parity assertions")]

use std::cell::RefCell;
use std::error::Error as StdError;
use std::sync::Arc;

use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::{Addon, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, KeccakCall};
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
use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
use binary_jolt_verifier::stages::memory::value::Output as ValueOutput;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::{params::ParameterSet, WhirBits};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::*;
use crate::backend::{CudaResidentRows, ProofBinding};
use crate::device::execute::{ExecChunkInput, ExecProgram, ExecRecordDomains};
use crate::device::schedule::ram::ports::{CompactPortLease, Prefix};
use crate::device::{ExpandCapacity, StreamArtifacts};
use crate::{CudaBackend, CudaError, DeviceExecTarget, MemoryWork};
use binary_jolt_prover::continuation::RecordBudget;
use binary_jolt_prover::plane::{DeviceChunkInputs, DeviceChunkWitness};
use binary_jolt_prover::prover::WitnessAdmission;
use binary_jolt_tracer::segment::Scout;
use binary_jolt_tracer::BinaryJoltProgram;
use jolt_program::execution::TraceInputs;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Missing {
    Deltas,
    LastDelta,
}

#[derive(Clone, Copy)]
struct Lifecycle {
    live: usize,
    cap: u32,
    expected_slots: usize,
}

struct Probe<'a> {
    fixture: &'a Fixture,
    missing: Option<Missing>,
    lifecycle: Option<Lifecycle>,
    shape: RefCell<Option<Shape>>,
    device: Option<&'a CudaSession<'a>>,
    proof: RefCell<Option<Arc<ProofBinding>>>,
    compact: RefCell<Option<CompactPortLease>>,
}

impl ProvingBackend for Probe<'_> {
    type Sink = ClearSends;
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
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
        if let Some(session) = self.device {
            let scope = kernels.session().proof_scope();
            let (device, proof) = self.fixture.execute(session, checked, scope)?;
            assert!(self.proof.replace(Some(proof)).is_none());
            let resident = MemoryReadInputs {
                witness: device.view(),
                // Resident ports supply the word weights, but still need the bridge's c_mem.
                memory: inputs.memory.as_ref().map(|claim| RamMemoryRead {
                    words: Vec::new(),
                    ..*claim
                }),
                ..inputs
            };
            let read = session
                .shape
                .memory_layouts_for(checked.families())
                .read
                .as_ref()
                .unwrap();
            if let Some(probe) = self.lifecycle {
                assert!(self
                    .compact
                    .replace(probe.check(session, checked, kernels, read, &resident))
                    .is_none());
            } else {
                let before = if let Some(missing) = self.missing {
                    let ports = read.ports.as_ref().unwrap();
                    let before = transcript.device_duplex().unwrap().unwrap();
                    let mut history = session
                        .with_expanded_trace(|trace| {
                            trace.exec_history.lock().unwrap().clone().unwrap()
                        })
                        .unwrap();
                    {
                        let _control = read.stage_ports(session, kernels, &resident)?.unwrap();
                        assert!(paired_source(session, ports, checked, scope)?.is_some());
                    }
                    drop(history.deltas.take());
                    if missing == Missing::LastDelta {
                        let id = read.ingress.as_ref().unwrap().deltas.unwrap();
                        history.deltas =
                            Some(session.context().reserve(id, history.writers - 1).unwrap());
                    }
                    let restore = || {
                        session
                            .with_expanded_trace(|trace| {
                                *trace.exec_history.lock().unwrap() = Some(history.clone());
                            })
                            .unwrap();
                    };
                    restore();
                    {
                        let _invalid = read.stage_ports(session, kernels, &resident)?.unwrap();
                        assert!(
                            admit(session, read, checked, scope, transcript, &resident)?.is_none()
                        );
                        assert!(paired_source(session, ports, checked, scope)?.is_none());
                    }
                    restore();
                    Some(before)
                } else {
                    None
                };
                let result = session.prove_batch(BatchOp::MemoryRead {
                    checked,
                    kernels,
                    transcript,
                    vectors,
                    wire,
                    inputs: resident,
                    sends,
                });
                if let Some(before) = before {
                    assert_eq!(transcript.device_duplex().unwrap(), Some(before));
                }
                return result?.into_memory_read();
            }
        } else {
            let log_t = witness.cycle_count().ilog2();
            let sheets = 1 << checked.families().placement().log_committed_sheets();
            let mut shape = Shape::new(log_t, sheets, Vec::new());
            shape
                .expand(ExpandCapacity::for_trace(
                    log_t,
                    checked.layout().configuration().zicclsm(),
                    witness.bytecode().rows().len(),
                ))
                .unwrap();
            let mut artifacts = StreamArtifacts::default();
            artifacts.bind_program(
                *checked.preprocessing().program().binding_digest(),
                witness.bytecode(),
            );
            shape
                .router_slots_for_families(
                    checked.layout(),
                    witness.bytecode(),
                    checked.families(),
                    0,
                    0,
                    0,
                    &mut artifacts,
                )
                .unwrap();
            let prefix = inputs
                .port_prefix
                .map(|weights| Prefix::new(checked.port_plan(), &weights.as_prefix()).unwrap())
                .unwrap_or_default();
            shape
                .memory_read_for_families(
                    checked.families(),
                    checked.port_plan(),
                    checked.port_families(),
                    prefix.field_count(),
                )
                .unwrap();
            shape.memory_value(checked.layout()).unwrap();
            assert!(self.shape.replace(Some(shape)).is_none());
        }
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
        if let Some(session) = self.device.filter(|_| self.lifecycle.is_none()) {
            session.prove_batch(op)?.into_memory_value()
        } else {
            CpuBackend.prove_batch(op)?.into_memory_value()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    program: ExecProgram,
    chunk: ExecChunkInput,
    policy: CapacityPolicy,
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
    let domains = RecordBudget::scout_domains_for(&preprocessing, log_t as u8).unwrap();
    let program = ExecProgram::build_bound(
        &preprocessing,
        &layout,
        &ExecRecordDomains::from_record_domains(&domains),
    )
    .unwrap();
    let guest = BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    let mut scout = Scout::for_program(
        &guest,
        preprocessing.bytecode(),
        DecodeMode::Strict,
        None,
        TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory),
        domains,
        &preprocessing.image(),
    )
    .unwrap();
    let mut segments = Vec::new();
    while let Some(segment) = scout.next_segment().unwrap() {
        segments.push(segment);
    }
    let chunk = ExecChunkInput::from_segment_data(
        &program,
        preprocessing.bytecode(),
        &segments,
        scout.take_data(),
        1 << log_t,
        final_pc,
    )
    .unwrap();
    Fixture {
        preprocessing,
        statement,
        program,
        chunk,
        policy: CapacityPolicy::default(),
        witness,
        trace: output.trace,
    }
}

impl Fixture {
    fn execute<S: BitsCommitmentScheme>(
        &self,
        session: &CudaSession<'_>,
        checked: &CheckedInputs<'_, S>,
        scope: ProofScope,
    ) -> Result<(DeviceChunkWitness, Arc<ProofBinding>), BinaryJoltProverError> {
        let pre = &self.preprocessing;
        let cycles = self.trace.facts.len();
        let total = 1 << checked.families().placement().log_rows();
        let target =
            DeviceExecTarget::single_chunk(*pre.program().binding_digest(), 0, cycles, total);
        let out =
            session.execute_device_segments(pre, target, &self.program, self.chunk.clone())?;
        let device = DeviceChunkWitness::from_device_sidecars(DeviceChunkInputs {
            layout: checked.layout().clone(),
            bytecode: pre.shared_bytecode().clone(),
            cycles,
            constant_tail: (self.trace.source_rows < cycles).then_some(self.trace.source_rows),
            initial_ram: Arc::new(self.witness.initial_ram().to_vec()),
            initial_registers: self.witness.initial_registers().to_vec(),
            final_registers: self.witness.final_registers().to_vec(),
            final_ram: Arc::new(self.witness.final_ram().to_vec()),
            final_pc: self.witness.final_pc(),
            capacity_policy: self.policy.clone(),
            io: self.statement.device.memory_layout.clone(),
            post_words: out.post_words,
            sidecars: out.sidecars,
            exec_id: Some(out.exec_id),
        })
        .unwrap();
        let (_, admission) =
            WitnessAdmission::admit_device_chunk(pre, &self.statement, &device, None)?;
        let resident = session.track_ingress(checked, || {
            let mut pending = session
                .staged
                .lock()
                .unwrap()
                .pending_device_exec
                .take()
                .unwrap();
            session.place_replay(
                checked,
                scope,
                device.view(),
                admission.family_witness(),
                (&mut pending.arena, &mut pending.expanded),
                (pending.rows_offset, pending.native_rows, pending.total_rows),
            )?;
            // The CPU has already completed both router stages in this probe.
            drop(pending.expanded.crossing_input.get_mut().unwrap().take());
            *pending.expanded.rank_maps.get_mut().unwrap() = Default::default();
            pending.claimed.mark_staged();
            *session.expanded.lock().unwrap() = Some(pending.expanded.bind_proof(scope));
            Ok(CudaResidentRows {
                proof: None,
                claimed: pending.claimed,
                host: None,
                row_count: pending.total_rows,
            })
        })?;
        let proof = session
            .proofs
            .lock()
            .unwrap()
            .commit(&resident)
            .unwrap()
            .unwrap();
        Ok((device, proof))
    }
}

impl Lifecycle {
    fn check<S: BitsCommitmentScheme, D: DigitWord>(
        self,
        session: &CudaSession<'_>,
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
        read: &ReadLayout,
        inputs: &MemoryReadInputs<'_>,
    ) -> Option<CompactPortLease> {
        let probe = self;
        let scope = kernels.session().proof_scope();
        let port_layout = read.ports.as_ref().unwrap();
        let ports = checked.port_families();
        let (lease, compact_lease) = {
            let scoped = session.for_proof(checked).unwrap();
            scoped.bind_scope(scope).unwrap();
            let leases = read.stage_ports(&scoped, kernels, inputs).unwrap().unwrap();
            assert!(read.stage_ports(&scoped, kernels, inputs).is_err());
            leases
        };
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
        let addr = vec![F128::from_raw(2); checked.layout().log_K_ram()];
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

        compact_lease
    }
}

#[expect(clippy::print_stderr, reason = "identify the failing CUDA fixture")]
fn run(discard: bool, case: Case, log_t: u32) {
    eprintln!("memory.read case={case:?} log_t={log_t} discard={discard}");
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
    let mut fixture = build_fixture(&words, configuration, log_t, case == Case::ProjectedStores);
    if matches!(case, Case::ReservedKeccak | Case::ReservedEmptyStore) {
        let mut counts = [0u32; RecordType::COUNT];
        if case == Case::ReservedKeccak {
            counts[usize::from(RecordType::Keccak(KeccakPartition::Sponge).id())] = 1;
            counts[usize::from(RecordType::StraddleLoad(0).id())] = 1;
        }
        counts[usize::from(RecordType::StraddleStore(0).id())] = 1;
        for s in &fixture.trace.straddles {
            counts[usize::from(RecordType::straddle(s.pair).unwrap().id())] += 1;
        }
        let entries = counts
            .into_iter()
            .enumerate()
            .filter(|&(_, cap)| cap > 0)
            .map(|(id, cap)| (RecordType::from_id(id as u8).unwrap(), cap));
        let profile = CapacityProfile::from_capacities(entries).unwrap();
        fixture.policy = CapacityPolicy::Profile(profile);
    }
    run_fixture(fixture, call, None);
}

fn run_fixture(mut fixture: Fixture, call: bool, lifecycle: Option<Lifecycle>) {
    fixture.witness = fixture.witness.with_capacity_policy(fixture.policy.clone());
    let Fixture {
        preprocessing,
        statement,
        witness,
        ..
    } = &fixture;
    let prove_result = |probe: &Probe<'_>| {
        prove_admitted_in(
            preprocessing,
            statement,
            witness,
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
            statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
        proof
    };
    let cpu = Probe {
        fixture: &fixture,
        lifecycle,
        missing: None,
        shape: RefCell::default(),
        device: None,
        proof: RefCell::default(),
        compact: RefCell::default(),
    };
    let bytes = prove(&cpu);
    let shape = cpu.shape.take().unwrap();
    if call {
        for missing in [Missing::Deltas, Missing::LastDelta] {
            let backend = CudaBackend::new(0, &shape).unwrap();
            let session = backend.session(&shape).unwrap();
            let device = Probe {
                device: Some(&session),
                missing: Some(missing),
                fixture: &fixture,
                lifecycle,
                shape: RefCell::default(),
                proof: RefCell::default(),
                compact: RefCell::default(),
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
        device: Some(&session),
        ..cpu
    };
    let actual = prove(&device);
    assert_eq!(bytes, actual);
    assert!(device.proof.borrow().is_some());
    if lifecycle.is_some() {
        let compact = device.compact.take().unwrap();
        drop(device);
        drop(session);
        drop(compact);
        let _reopened = backend.session(&shape).unwrap();
        return;
    }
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

    let mut fixture = build_fixture(&words, configuration, log_t, false);
    let cap = explicit_cap.unwrap_or(live.max(1) as u32);
    let mut entries = vec![
        (RecordType::Keccak(KeccakPartition::Short), cap),
        (RecordType::Keccak(KeccakPartition::Sponge), cap),
    ];
    if include_straddles {
        for family in StraddleFamily::ALL {
            let mut spare = cap - live as u32;
            for &pair in family.pairs() {
                let count = fixture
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
    fixture.policy = CapacityPolicy::Profile(profile);
    run_fixture(
        fixture,
        false,
        Some(Lifecycle {
            live,
            cap,
            expected_slots: if include_straddles { 4 } else { 2 },
        }),
    );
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
