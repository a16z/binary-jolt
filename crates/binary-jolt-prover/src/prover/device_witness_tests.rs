#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::too_many_arguments,
    reason = "test fixtures fail by panicking on unexpected errors"
)]

use super::admission::WitnessAdmission;
use super::backend::{
    ClearSends, CpuBackend, CpuKernels, DeviceCompletion, LinkWitness, MemoryBytecodeInputs,
    MemoryImageBatchOutput, MemoryReadInputs, MemoryValueInputs, ProvingBackend,
    ReduceCyclesInputs, ResidentRowHandle, TraceCommit,
};
use super::bigint::{
    ports::port_classes, ResidentBigintBridge, ResidentBigintFinished, ResidentBigintRun,
    SharedKeccakDriver,
};
use super::execution::ProofExecution;
use super::{prove_device_admitted_in, ProverPreprocessing};
use crate::backend::BinaryJoltBackend;
use crate::bitz::bridge::bigint::Run as HostBigintRun;
use crate::bitz::bridge::members::{BridgeMember, DevicePrefixGather, RecordCheck};
use crate::bitz::bridge::native::NativeColumns;
use crate::bitz::bridge::sources::{ColumnValues, GatherBatch, NativeKind, Pointers, PushedRead};
use crate::bitz::front::IntegerRun;
use crate::commitment::driver::BitsCommitmentDriver;
use crate::commitment::transparent::{
    TransparentBits, TransparentCommitment, TransparentError, TransparentOpening, TransparentState,
    TransparentStaticOpening, TransparentStaticState,
};
use crate::commitment::{BitsCommitmentProver, PcsDispatchError};
use crate::continuation::{ChunkBuilder, ChunkingError, DeviceChunkOutput};
use crate::error::BinaryJoltProverError;
use crate::family::{
    BigintRecords, DeviceBinaryOp, DeviceMOp, DevicePortCall, DeviceSelectorCounts, DeviceSidecars,
    DeviceStraddle, FamilyWitness, ResidentBigintSource,
};
use crate::optimized::routers::attached::{CycleCompletion, RegisterCycleTerms};
use crate::optimized::routers::CycleState;
use crate::plane::{
    BinaryJoltPlane, BinaryJoltWitness, BinaryWitnessView, CycleReader, DeviceChunkInputs,
    DeviceChunkWitness, DigitWord, ReplayInput, TraceRef, WitnessBits, WitnessTraceRef,
};
use crate::stages::hosted::device::{
    CycleOutputSpec, HostedDeviceSpec, RecordCheckSpec, ResidentBigintCycleSpec,
    ResidentJoinPosition, SymbolicPortFactor, SymbolicPortSpec, SymbolicPortTable,
};
use crate::stages::hosted::{gf::TakeForms, HostedOutcome, HostedProver};
use crate::stages::link::ports::{FactoredPortWeights, PortRecord};
use crate::stages::memory::{
    bytecode as memory_bytecode, image as memory_image, read as memory_read, value as memory_value,
};
use crate::stages::reduce::cycles as reduce_cycles;
use crate::stages::reduce::cycles::family::{prove_columns_stream, FamilyProver};
use crate::stages::router::cycles::{PortLinkRecord, PortLinkRecords};
use crate::stages::router::{cycles as router_cycles, slots as router_slots};
use crate::stages::spartan::lane as spartan_outer;
use crate::state::{
    BinaryProofState, CycleMembers, GatherSource, Host, HostCycles, HostMembers, MemberGroup,
    ProofScope, PublishGather, PublishHosted, QueuedMembers, TakeCycles, TakeGatherPiece,
    TakeHosted, TakeHostedOutcomes,
};
use crate::witness_fixtures::asm;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::{Addon, BitLinearMap, BitsRow, Configuration, KeccakCall, Layout};
use binary_jolt_isa::{BigintFlavour, DecodeMode, PortCall};
use binary_jolt_kernels::link::RecordProductNode;
use binary_jolt_kernels::memory::ports::RamPortAccess;
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::TraceGeometry;
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::admission::descriptor::rows::{self, RV64IM_ALL_XBIGINT};
use binary_jolt_verifier::admission::descriptor::DomainError;
use binary_jolt_verifier::admission::wire_bound::BackendWireBound;
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::bitz::bridge::bigint::{BigintCycleValues, RegisteredBigint};
use binary_jolt_verifier::bitz::bridge::claims::{PendingCycleClaim, SourceGather, SourceId};
use binary_jolt_verifier::bitz::bridge::ports::PortProvider;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
use binary_jolt_verifier::bitz::piop::BigintCounts;
use binary_jolt_verifier::commitment::{
    BitsCommitmentScheme, BitsGeometry, BitsOpening, CommittedInput, OpeningRequest,
    StaticGeometry, StaticOpening,
};
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::points::{eq_index, equality_table};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::stream::Stream;
use binary_jolt_verifier::proof::{BitsColumns, RouterCycleValues};
use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
use binary_jolt_verifier::stages::memory::bytecode::verify::Member as BytecodeMember;
use binary_jolt_verifier::stages::memory::bytecode::Output as MemoryBytecodeBatchOutput;
use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
use binary_jolt_verifier::stages::memory::read::Output as MemoryReadBatchOutput;
use binary_jolt_verifier::stages::memory::value::Output as MemoryValueBatchOutput;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::stages::reduce::cycles::family::{FamilyMember, TensorClaim};
use binary_jolt_verifier::stages::reduce::cycles::Output as ReduceCyclesBatchOutput;
use binary_jolt_verifier::stages::reduce::ports::{
    FlavourLowering, Functional, Pointer, PortFamily, PortPoints, PortReads,
};
use binary_jolt_verifier::stages::router::cycles::ports::{ClassLink, ClassLinkDraw};
use binary_jolt_verifier::stages::router::cycles::{
    CycleMember, Output as RouterCyclesBatchOutput,
};
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::stages::spartan::lane::Output as SpartanOuterBatchOutput;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor, Statement, TraceExponent};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use binary_jolt_verifier::verifier::{verify, Chunk, VerifyRequest};
use binary_jolt_verifier::whir::{merkle::MerkleScratch, params::TraceOpening, WhirBits};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_field::{One, Zero, F128};
use jolt_kernels::{ApplyState, KernelContext};
use jolt_poly::{TensorEqTable, UnivariatePoly};
use jolt_program::execution::TraceInputs;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_transcript::FieldTranscript;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

type VramKernels<'a> =
    KernelContext<'a, F128, BinaryJoltBackend<F128, u64>, BinaryJoltPlane, BinaryProofState<u64>>;

fn binary_word(opcode: u32, funct7: u32, funct3: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

/// Mask-63 ELF executing 6 full activity iterations so `log_T = 6` splits into
/// >= 2 continuation chunks, each with M, Xbigint, Keccak, straddle, Zbc, and Xgf128.
fn mask63_continuation_elf() -> (Vec<u8>, Vec<u8>, MemoryConfig) {
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    };
    let mut words = vec![
        asm::auipc(20, 1), // pc = RAM_START_ADDRESS -> x20 = RAM_START_ADDRESS + 0x1000 (8B aligned heap)
        asm::addi(10, 20, 0), // Port A base
        asm::addi(11, 20, 64), // Port B base
        asm::addi(12, 20, 128), // Port C base
        asm::addi(5, 0, 19),
        asm::addi(6, 0, 5),
        asm::sd(10, 5, 0),
        asm::sd(11, 6, 0),
        asm::addi(8, 0, 6),
    ];
    let loop_start = words.len();
    words.extend([
        BigintFlavour::from_slot(0, false).unwrap().word(),
        KeccakCall::Sha3_256_64.word(),
        binary_word(0x33, 1, 0, 7, 5, 6),     // mul x7, x5, x6
        binary_word(0x33, 1, 5, 9, 7, 6),     // divu x9, x7, x6
        binary_word(0x33, 5, 1, 16, 5, 6),    // clmul x16, x5, x6
        binary_word(0x0b, 0x60, 0, 18, 4, 6), // fmul128 x18, x4, x6
        asm::sd(20, 7, 263),                  // straddle store at offset 7 mod 8
        asm::ld(21, 20, 263),                 // straddle load at offset 7 mod 8
        asm::addi(5, 5, 1),
        asm::sd(10, 5, 0),
        asm::addi(8, 8, -1),
    ]);
    let back = -4 * i32::try_from(words.len() - loop_start).unwrap();
    words.push(asm::bne(8, 0, back));
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    (elf, Vec::new(), memory)
}

/// Extracts the locked `DeviceSidecars` and `post_words` from a dense witness
/// to simulate the device executor's compact output.
fn extract_device_sidecars(dense: &BinaryJoltWitness) -> (DeviceSidecars, Vec<u64>) {
    match dense.trace() {
        WitnessTraceRef::Narrow(trace_ref) => extract_device_sidecars_typed(dense, trace_ref),
        WitnessTraceRef::Wide(trace_ref) => extract_device_sidecars_typed(dense, trace_ref),
    }
}

fn extract_device_sidecars_typed<D: DigitWord>(
    dense: &BinaryJoltWitness,
    trace_ref: TraceRef<'_, D>,
) -> (DeviceSidecars, Vec<u64>) {
    let replay = trace_ref.replay();
    let trace_view = replay.host().unwrap();
    let slice = trace_view.as_slice();
    let reader = CycleReader::new(dense.view(), trace_view);
    let packed = slice.fields();
    let fields = packed.fields();
    let digits = slice.digits();

    let mut m_ops = Vec::new();
    if let Some(records) = dense.integer_records() {
        for opcode in MOpcode::ALL {
            for (&cycle, &advice) in records.cycles(opcode).iter().zip(records.advice(opcode)) {
                let c = cycle as usize;
                let bc_idx = packed.read(fields.bytecode_index(), digits[c]) as u32;
                m_ops.push(DeviceMOp {
                    advice,
                    cycle,
                    bc_idx,
                    opcode: opcode as u8,
                    _pad: [0; 7],
                });
            }
        }
        m_ops.sort_by_key(|op| op.cycle);
    }

    let mut port_calls = Vec::with_capacity(dense.port_calls.len());
    let mut port_pre_words = Vec::new();
    let mut post_words = Vec::new();
    for entry in dense.port_calls.iter() {
        let pre_off = port_pre_words.len() as u32;
        let post_start = post_words.len() as u32;
        let mut first_addr = [0_u64; 3];
        for (idx, (pw, abi)) in entry.ports.iter().zip(entry.call.ports()).enumerate() {
            first_addr[idx] = pw.first_address;
            port_pre_words.extend_from_slice(&pw.pre_words);
            if abi.access.writes() {
                let deltas = pw.xor_deltas.as_ref().unwrap();
                post_words.extend(pw.pre_words.iter().zip(deltas).map(|(&a, &d)| a ^ d));
            }
        }
        port_calls.push(DevicePortCall {
            first_addr,
            cycle: entry.cycle as u32,
            pre_off,
            post_start,
            advice_code: entry.call.advice_code() as u16,
            pre_len: (port_pre_words.len() - pre_off as usize) as u16,
            post_len: (post_words.len() - post_start as usize) as u16,
            port_count: entry.ports.len() as u8,
            _pad: [0; 5],
        });
    }

    let mut binary_ops = Vec::new();
    if let Some(positions) = dense.view().precompile_cycles() {
        for &(cycle, flavour) in positions.carryless() {
            binary_ops.push(DeviceBinaryOp {
                rs1: slice.word(TraceLayout::rs1_value(), cycle).unwrap(),
                rs2: slice.word(TraceLayout::rs2_value(), cycle).unwrap(),
                rd_pre: slice.word(TraceLayout::rd_pre_value(), cycle).unwrap(),
                inc: slice.word(TraceLayout::inc_word(), cycle).unwrap(),
                rs1_hi: 0,
                rs2_hi: 0,
                rd_hi_pre: 0,
                rd_hi_post: 0,
                cycle: cycle as u32,
                kind: 0,
                flavour,
                _pad: [0; 2],
            });
        }
        for (&(cycle, flavour), pair) in positions.gf().iter().zip(positions.gf_pairs()) {
            assert_eq!(pair.cycle as usize, cycle);
            binary_ops.push(DeviceBinaryOp {
                rs1: slice.word(TraceLayout::rs1_value(), cycle).unwrap(),
                rs2: slice.word(TraceLayout::rs2_value(), cycle).unwrap(),
                rd_pre: slice.word(TraceLayout::rd_pre_value(), cycle).unwrap(),
                inc: slice.word(TraceLayout::inc_word(), cycle).unwrap(),
                rs1_hi: pair.rs1_hi,
                rs2_hi: pair.rs2_hi,
                rd_hi_pre: pair.rd_hi_pre,
                rd_hi_post: pair.rd_hi_post,
                cycle: cycle as u32,
                kind: 1,
                flavour,
                _pad: [0; 2],
            });
        }
        binary_ops.sort_by_key(|op| op.cycle);
    }

    let load_id = StraddleFamily::StraddleLoad.ram_port_id();
    let store_id = StraddleFamily::StraddleStore.ram_port_id();
    let config = dense.layout.configuration();
    let mut straddles = Vec::new();
    for idx in 0..dense.ram_ports.record_count() {
        let Some((cycle, words)) = dense.ram_ports.record_at(idx) else {
            continue;
        };
        let Some(&first) = words.first() else {
            continue;
        };
        let is_store = if first.id.family == load_id {
            false
        } else if first.id.family == store_id {
            true
        } else {
            continue;
        };
        let (variant, pos, ram_index, rd_pre, inc) = reader.straddle_cycle(cycle).unwrap();
        let kind = variant
            .line_for(config)
            .access
            .and_then(|access| access.kind)
            .unwrap();
        let kind_code = if is_store {
            StraddleFamily::StraddleStore
                .kinds()
                .iter()
                .position(|&k| k == kind)
                .unwrap() as u8
                + 9
        } else {
            StraddleFamily::StraddleLoad
                .kinds()
                .iter()
                .position(|&k| k == kind)
                .unwrap() as u8
                + 1
        };
        let unpack = |access: RamPortAccess| match access {
            RamPortAccess::Read { old } => (old.unwrap_or(0), 0),
            RamPortAccess::Write { old, delta } => (old.unwrap_or(0), delta),
        };
        let (pre0, delta0) = unpack(words[0].access);
        let (pre1, delta1) = unpack(words[1].access);
        straddles.push(DeviceStraddle {
            ram_index,
            rd_pre,
            inc,
            pre: [pre0, pre1],
            delta: [delta0, delta1],
            cycle: cycle as u32,
            kind_code,
            offset: pos & 7,
            _pad: [0; 2],
        });
    }

    (
        DeviceSidecars {
            m_ops,
            port_calls,
            port_pre_words,
            straddles,
            binary_ops,
            selector_counts: DeviceSelectorCounts {
                counts: dense.variant_cycles,
            },
        },
        post_words,
    )
}

/// Clears every `BandJob` rectangle on `expected`, renders every strip from
/// `device_family`, and asserts bit-for-bit equality with `expected`.
fn render_and_verify_band_jobs(
    expected: &Arc<[BitsRow]>,
    device_family: &FamilyWitness,
    descriptor: &FamilyDescriptor,
) -> Arc<[BitsRow]> {
    let mut rows = expected.to_vec();
    let jobs = device_family.band_jobs(descriptor).unwrap();
    assert!(!jobs.is_empty(), "mask-63 chunk must emit family band jobs");
    for job in &jobs {
        let rect = job.rect();
        let col_start = rect.column;
        let col_end = col_start + (1_usize << rect.log_columns);
        for row in &mut rows[job.rect_start()..job.rect_end()] {
            for col in col_start..col_end {
                row[col / 64] &= !(1_u64 << (col % 64));
            }
        }
    }
    for job in &jobs {
        let live = job.live_rows();
        if live == 0 {
            continue;
        }
        let mut strip = vec![[0_u64; 4]; live];
        job.render_strip(&mut strip, 0).unwrap();
        for (dst, src) in rows[job.rect_start()..job.live_end()]
            .iter_mut()
            .zip(&strip)
        {
            for word in 0..4 {
                dst[word] |= src[word];
            }
        }
    }
    assert_eq!(rows.as_slice(), expected.as_ref());
    Arc::from(rows)
}

struct TakeCycleTerms;

impl<D: DigitWord> ApplyState<TakeCycleTerms> for BinaryProofState<D> {
    type Output = Option<Box<RegisterCycleTerms>>;
    fn apply_state(&mut self, _: TakeCycleTerms) -> Self::Output {
        match std::mem::replace(&mut self.cycle, CycleState::Unprepared) {
            CycleState::Registered(terms) => Some(terms),
            other => {
                self.cycle = other;
                None
            }
        }
    }
}

struct SwapProofState<'a, D: DigitWord>(&'a mut BinaryProofState<D>);

impl<D: DigitWord> ApplyState<SwapProofState<'_, D>> for BinaryProofState<D> {
    type Output = ();
    fn apply_state(&mut self, SwapProofState(other): SwapProofState<'_, D>) {
        std::mem::swap(self, other);
    }
}

#[derive(Default)]
struct SharedBigintBridgeSlots {
    pending_cycle: Mutex<Option<(RegisterCycleTerms, Box<dyn HostedProver>)>>,
    port_prefix: Mutex<HashMap<usize, FactoredPortWeights>>,
}

struct MockResidentCycleMember {
    degrees: Vec<usize>,
    input: F128,
    spec: ResidentBigintCycleSpec,
}

impl ProveRounds<F128> for MockResidentCycleMember {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }
    fn prove_round(
        &mut self,
        _: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(SumcheckError::MissingEvaluationSource {
            kind: "mock resident bigint cycle requires device execution",
        })
    }
    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Err(SumcheckError::MissingEvaluationSource {
            kind: "mock resident bigint cycle requires device execution",
        })
    }
}

impl HostedProver for MockResidentCycleMember {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::ResidentBigintCycle(self.spec))
    }
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Err(SumcheckError::MissingEvaluationSource {
            kind: "mock resident bigint cycle requires device execution",
        })
    }
}

struct MockResidentBigintRun {
    run: Option<HostBigintRun>,
    committed_rows: Arc<[BitsRow]>,
    slots: Arc<SharedBigintBridgeSlots>,
}

impl ResidentBigintRun for MockResidentBigintRun {
    fn registered(&self) -> &RegisteredBigint {
        self.run.as_ref().unwrap().registered()
    }

    fn prefix_members(&mut self) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
        self.run.as_mut().unwrap().take_prefix_members()
    }

    fn finish_prefix(
        &mut self,
        r_bit: &[F128],
        alphas: &[F128],
        exit: F128,
        exit_fields: Vec<F128>,
        residual: F128,
    ) -> Result<(), BinaryJoltProverError> {
        self.run.as_mut().unwrap().set_prefix_result(
            PendingCycleClaim {
                r_bit: r_bit.to_vec(),
                alphas: alphas.to_vec(),
                residual,
            },
            exit,
            exit_fields,
        );
        Ok(())
    }

    fn cycle_member(
        &mut self,
        families: &FamilyDescriptor,
    ) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
        let (terms, member, _reads) = self
            .run
            .as_mut()
            .unwrap()
            .cycle_registration(families)?
            .into_parts();
        let degrees = member.degrees().to_vec();
        let input = member.input_claim();
        let ported_classes = families
            .bigint_placement()
            .map_or(0, |p| p.ported().count());
        let spec = ResidentBigintCycleSpec {
            log_t: degrees.len(),
            ported_classes,
            sends_scalar_cells: BigintCycleValues::sends_scalar_cells(families),
        };
        *self.slots.pending_cycle.lock().unwrap() = Some((terms, member));
        Ok(Box::new(MockResidentCycleMember {
            degrees,
            input,
            spec,
        }))
    }

    fn memory(&self) -> Result<Option<RamMemoryRead<F128>>, BinaryJoltProverError> {
        self.run.as_ref().unwrap().memory(true)
    }

    fn prepare_records(
        mut self: Box<Self>,
        families: &FamilyDescriptor,
        cycle: BigintCycleValues,
        r_3: &[F128],
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<ResidentBigintFinished, BinaryJoltProverError> {
        let host_finished = self.run.take().unwrap().prepare_records(
            families,
            cycle,
            r_3,
            (transcript, vectors),
        )?;
        let mut factored_weights = HashMap::new();
        if let Some(placement) = families.bigint_placement() {
            if let Some(prefix) = host_finished.port_prefix(placement)? {
                for class in placement.ported() {
                    let family_id = PortProvider::Bigint(class.ordinal()).family();
                    if let Some(weights) = prefix.weights(family_id) {
                        let _ = factored_weights
                            .insert(family_id, FactoredPortWeights::from_port_weights(weights)?);
                    }
                }
            }
        }
        *self.slots.port_prefix.lock().unwrap() = factored_weights;
        host_finished.into_resident_with_rows(&self.committed_rows)
    }
}

struct MockResidentBigintBridge {
    records: Arc<BigintRecords>,
    committed_rows: Arc<[BitsRow]>,
    slots: Arc<SharedBigintBridgeSlots>,
}

impl Debug for MockResidentBigintBridge {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("MockResidentBigintBridge")
            .finish_non_exhaustive()
    }
}

impl ResidentBigintBridge for MockResidentBigintBridge {
    fn counts(&self) -> BigintCounts {
        self.records.counts()
    }

    fn prove_arithmetic(
        &self,
        _: &FamilyDescriptor,
        _: &mut BinaryJoltTranscript,
        _: &mut VectorProver,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        Err(BinaryJoltProverError::Prover(
            SumcheckError::MissingEvaluationSource {
                kind: "mock bridge routes prove_bigint_resident directly",
            }
            .into(),
        ))
    }

    fn register(
        &self,
        families: &FamilyDescriptor,
        leaves: &NormalizedLeaves,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
        let run = HostBigintRun::register(families, &self.records, leaves, (transcript, vectors))?;
        Ok(Box::new(MockResidentBigintRun {
            run: Some(run),
            committed_rows: Arc::clone(&self.committed_rows),
            slots: Arc::clone(&self.slots),
        }))
    }

    fn class_link_target(
        &self,
        _link: &ClassLink,
        _draw: &ClassLinkDraw,
        _r_bit: &[F128],
    ) -> Result<F128, BinaryJoltProverError> {
        Err(BinaryJoltProverError::Prover(
            SumcheckError::MissingEvaluationSource {
                kind: "mock backend lowers class links via PortLinkRecords::Host",
            }
            .into(),
        ))
    }
}

struct OwnedPushedRead {
    cycles: Vec<usize>,
    spans: Vec<(usize, Vec<F128>)>,
}

impl OwnedPushedRead {
    fn from_read(read: &PushedRead) -> Self {
        Self {
            cycles: read.cycles().to_vec(),
            spans: read
                .spans()
                .map(|(start, weights)| (start, weights.to_vec()))
                .collect(),
        }
    }

    fn evaluate_tensor(&self, equality: &TensorEqTable<F128>) -> F128 {
        let mut acc = F128::zero();
        for (start, weights) in &self.spans {
            for (offset, &weight) in weights.iter().enumerate() {
                if let Some(&cycle) = self.cycles.get(start + offset) {
                    acc += weight * equality.evaluate_index(cycle);
                }
            }
        }
        acc
    }
}

/// Owned snapshot of one `CycleOutputSpec` for `MockJoinedGatherProver`.
struct OwnedCycleOutput {
    pushed_reads: Vec<OwnedPushedRead>,
    scalar_slots: Vec<usize>,
    coverage: Vec<OwnedPushedRead>,
    cached_coverage_cycles: Option<Vec<usize>>,
}

impl OwnedCycleOutput {
    fn from_spec(spec: &CycleOutputSpec<'_>, slot_map: Option<&[usize]>) -> Self {
        let scalar_slots = match slot_map {
            Some(map) => spec.scalar_slots.iter().map(|&s| map[s]).collect(),
            None => spec.scalar_slots.to_vec(),
        };
        Self {
            pushed_reads: spec
                .pushed_reads
                .iter()
                .map(OwnedPushedRead::from_read)
                .collect(),
            scalar_slots,
            coverage: spec
                .coverage
                .iter()
                .map(OwnedPushedRead::from_read)
                .collect(),
            cached_coverage_cycles: spec.cached_coverage_cycles.map(<[usize]>::to_vec),
        }
    }

    fn evaluate(
        &self,
        completion: &CycleCompletion,
        reads: &[F128],
        cached_cov_out: &mut Vec<F128>,
    ) -> Result<Vec<F128>, SumcheckError<F128>> {
        let claims = completion.claims()?;
        let mut out: Vec<F128> = self
            .pushed_reads
            .iter()
            .map(|r| r.evaluate_tensor(&claims.equality))
            .collect();
        out.extend_from_slice(reads);
        let sources = completion.sources()?;
        for &slot in &self.scalar_slots {
            out.push(sources[slot]);
        }
        for cov in &self.coverage {
            out.push(cov.evaluate_tensor(&claims.equality));
        }
        if let Some(cycles) = &self.cached_coverage_cycles {
            cached_cov_out.push(
                cycles
                    .iter()
                    .map(|&c| claims.equality.evaluate_index(c))
                    .sum(),
            );
        }
        Ok(out)
    }
}

/// Runs the joined M + Xbigint + scalar cycle gather on `vram` and calls
/// `complete_from_device` on the original `JoinedResidentCycles` member.
struct MockJoinedGatherProver {
    completion: Arc<CycleCompletion>,
    degrees: Vec<usize>,
    input: F128,
    point: Vec<F128>,
    groups: Vec<(Range<usize>, OwnedCycleOutput)>,
    original: Box<dyn HostedProver>,
}

impl ProveRounds<F128> for MockJoinedGatherProver {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.point.extend(bind);
        self.completion.round(round, claim)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.point.push(bind);
        Ok(())
    }
}

impl HostedProver for MockJoinedGatherProver {
    fn absorbs_input(&self) -> bool {
        false
    }
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let claims = self.completion.claims()?;
        let mut wire = Vec::new();
        let mut coverage = Vec::new();
        for (read_range, group) in &self.groups {
            wire.extend(group.evaluate(
                &self.completion,
                &claims.reads[read_range.clone()],
                &mut coverage,
            )?);
        }
        self.original.complete_from_device(
            &claims.point,
            &wire,
            DeviceCompletion::NativeCycles { coverage },
        )?;
        Ok(wire)
    }
}

fn eval_symbolic_table(
    table: &SymbolicPortTable,
    records: &[PortRecord],
    live: usize,
    lift: &BitLinearMap<F128>,
    pushed: Option<&FactoredPortWeights>,
    lane: usize,
    g: usize,
) -> F128 {
    let width = table.local_lanes();
    let local_lane = (lane >> table.lane_start) & (width - 1);
    let ptr_val = |pointer: Pointer| -> usize {
        let Some(rec) = records.get(g) else {
            return 0;
        };
        match pointer {
            Pointer::Cycle => rec.cycle,
            Pointer::Base(p) => rec.bases.get(p).copied().unwrap_or(0),
        }
    };
    match &table.factor {
        SymbolicPortFactor::ConstOne => F128::one(),
        SymbolicPortFactor::ConstLane { values } => values[local_lane],
        SymbolicPortFactor::SplitEq {
            record_point,
            lane_weights,
        } => {
            let half = record_point.len() / 2;
            let lo = eq_index(&record_point[..half], g & ((1 << half) - 1)).unwrap();
            let hi = eq_index(&record_point[half..], g >> half).unwrap();
            let lw = lane_weights.as_ref().map_or(F128::one(), |w| w[local_lane]);
            lo * hi * lw
        }
        SymbolicPortFactor::JointTile { record_point, live } => {
            if g < *live {
                eq_index(record_point, g).unwrap()
            } else {
                F128::zero()
            }
        }
        SymbolicPortFactor::TraceWeight {
            weight,
            r_bit,
            records: rec_bits,
        } => {
            let pt: Vec<F128> = (0..*rec_bits)
                .map(|b| F128::from_raw(((g >> b) & 1) as u128))
                .collect();
            weight.evaluate(&pt, r_bit).unwrap()
        }
        SymbolicPortFactor::Tile { live: tl, .. } => F128::from_raw(u128::from(g < *tl)),
        SymbolicPortFactor::Pushed { port, view } => pushed.map_or(F128::zero(), |w| {
            w.evaluate_row(
                *port,
                *view,
                (g << table.slots) + (local_lane << table.lane_start),
            )
        }),
        SymbolicPortFactor::DictPtr {
            pointer,
            shift,
            mask,
            dict,
            ..
        } => {
            let d = if g < live {
                (ptr_val(*pointer) >> *shift) & *mask
            } else {
                0
            };
            dict[d * width + local_lane]
        }
        SymbolicPortFactor::MultiPtr {
            pointer, chunks, ..
        } => {
            let ptr = if g < live { ptr_val(*pointer) } else { 0 };
            chunks.iter().fold(F128::zero(), |acc, c| {
                acc + c.dict[((ptr >> c.shift) & c.mask) * width + local_lane]
            })
        }
        SymbolicPortFactor::Flag { flavour } => {
            let hit = g < live && records.get(g).and_then(|r| r.flavour) == Some(*flavour);
            F128::from_raw(u128::from(hit))
        }
        SymbolicPortFactor::Word { form } => {
            let ml = local_lane << table.lane_start;
            if g >= live || ml >= form.words {
                return F128::zero();
            }
            let word = records
                .get(g)
                .and_then(|r| r.words.iter().find(|(s, _)| *s == form.source))
                .and_then(|(_, w)| w.get(form.first + ml))
                .copied()
                .unwrap_or(0);
            if word == 0 {
                F128::zero()
            } else {
                lift.evaluate(word)
            }
        }
    }
}

fn poly_mul_f128(a: &[F128], b: &[F128]) -> Vec<F128> {
    let mut out = vec![F128::zero(); a.len() + b.len() - 1];
    for (i, &av) in a.iter().enumerate() {
        for (j, &bv) in b.iter().enumerate() {
            out[i + j] += av * bv;
        }
    }
    out
}

struct MockSymbolicSend {
    family: PortFamily,
    points: PortPoints,
    mirror: Vec<Vec<MirrorCoefficients>>,
    opened: BTreeMap<Functional, usize>,
}

/// Evaluates a `CarrierBody::Symbolic` port member directly from its public
/// `SymbolicPortSpec` on VRAM port records for `MockDeviceBackend`.
struct MockSymbolicPortProver {
    tables: Vec<Vec<F128>>,
    nodes: Vec<RecordProductNode>,
    terms: Vec<(F128, usize)>,
    degrees: Vec<usize>,
    input: F128,
    bound: Vec<F128>,
    bytecode_member: Option<BytecodeMember>,
    send: Option<MockSymbolicSend>,
}

impl MockSymbolicPortProver {
    fn new(
        spec: SymbolicPortSpec<'_>,
        send: Option<MockSymbolicSend>,
        bytecode_member: Option<BytecodeMember>,
        degrees: Vec<usize>,
        input: F128,
        records: &[PortRecord],
        r_bit: &[F128],
        pushed: Option<&FactoredPortWeights>,
    ) -> Self {
        let bit_weights: [F128; 64] = equality_table(r_bit).unwrap().try_into().unwrap();
        let lift = BitLinearMap::new(&bit_weights);
        let slots = spec.lanes - spec.offset;
        let calls = 1_usize << spec.records;
        let rows = calls << slots;
        let mut tables = vec![vec![F128::zero(); rows]; spec.tables.len()];
        for (ti, table) in spec.tables.iter().enumerate() {
            for g in 0..calls {
                for local_lane in 0..(1_usize << slots) {
                    let fam_lane = local_lane << spec.offset;
                    let row = (g << slots) + local_lane;
                    tables[ti][row] =
                        eval_symbolic_table(table, records, spec.live, &lift, pushed, fam_lane, g);
                }
            }
        }
        Self {
            tables,
            nodes: spec
                .nodes
                .iter()
                .map(|node| match node {
                    RecordProductNode::Column(c) => RecordProductNode::Column(*c),
                    RecordProductNode::Product2(a, b) => RecordProductNode::Product2(*a, *b),
                    RecordProductNode::Product(xs) => RecordProductNode::Product(xs.clone()),
                    RecordProductNode::Sum(xs) => RecordProductNode::Sum(xs.clone()),
                })
                .collect(),
            terms: spec.terms.to_vec(),
            degrees,
            input,
            bound: Vec::new(),
            bytecode_member,
            send,
        }
    }

    fn bind_var(&mut self, r: F128) {
        self.bound.push(r);
        for table in &mut self.tables {
            let half = table.len() / 2;
            let mut next = Vec::with_capacity(half);
            for i in 0..half {
                let lo = table[2 * i];
                let hi = table[2 * i + 1];
                next.push(lo + r * (hi + lo));
            }
            *table = next;
        }
    }
}

impl ProveRounds<F128> for MockSymbolicPortProver {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(r) = bind {
            self.bind_var(r);
        }
        let deg = self.degrees[round];
        let pairs = self.tables[0].len() / 2;
        let mut acc = vec![F128::zero(); deg + 1];
        let mut node_polys: Vec<Vec<F128>> = Vec::with_capacity(self.nodes.len());
        for i in 0..pairs {
            node_polys.clear();
            for node in &self.nodes {
                let poly = match node {
                    RecordProductNode::Column(c) => {
                        let lo = self.tables[*c][2 * i];
                        let hi = self.tables[*c][2 * i + 1];
                        vec![lo, lo + hi]
                    }
                    RecordProductNode::Product2(a, b) => {
                        poly_mul_f128(&node_polys[*a], &node_polys[*b])
                    }
                    RecordProductNode::Product(xs) => {
                        let mut p = vec![F128::one()];
                        for &x in xs {
                            p = poly_mul_f128(&p, &node_polys[x]);
                        }
                        p
                    }
                    RecordProductNode::Sum(xs) => {
                        let len = xs.iter().map(|&x| node_polys[x].len()).max().unwrap_or(1);
                        let mut p = vec![F128::zero(); len];
                        for &x in xs {
                            for (dst, &src) in p.iter_mut().zip(&node_polys[x]) {
                                *dst += src;
                            }
                        }
                        p
                    }
                };
                node_polys.push(poly);
            }
            for &(coeff, idx) in &self.terms {
                for (dst, &src) in acc.iter_mut().zip(&node_polys[idx]) {
                    *dst += coeff * src;
                }
            }
        }
        Ok(UnivariatePoly::new(acc))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.bind_var(bind);
        Ok(())
    }
}

impl HostedProver for MockSymbolicPortProver {
    fn absorbs_input(&self) -> bool {
        false
    }
    fn bytecode_member(&self) -> Option<BytecodeMember> {
        self.bytecode_member.clone()
    }
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let Some(send) = &self.send else {
            return Ok(Vec::new());
        };
        let lane = &self.bound[..send.family.lane_bits()];
        let reads = PortReads::compile(&send.family, &send.points, lane, Some(&send.mirror))
            .map_err(SumcheckError::backend)?;
        let fields = send
            .family
            .endpoint_from_reads(&reads)
            .map_err(SumcheckError::backend)?;
        Ok(fields
            .iter()
            .map(|field| {
                let (table, constant) = field
                    .functionals
                    .iter()
                    .find_map(|(f, c)| Some((*send.opened.get(f)?, *c)))
                    .unwrap();
                self.tables[table][0] + constant
            })
            .collect())
    }
}

struct VramChunk {
    witness: BinaryJoltWitness,
    committed_rows: Arc<[BitsRow]>,
    bigint_records: Arc<BigintRecords>,
    bridge_slots: Arc<SharedBigintBridgeSlots>,
}

struct VramSession {
    witness: BinaryJoltWitness,
    committed_rows: Arc<[BitsRow]>,
    bigint_records: Arc<BigintRecords>,
    bridge_slots: Arc<SharedBigintBridgeSlots>,
    active: Option<BinaryProofState<u64>>,
    straddle_present: [bool; 2],
    straddle_counts: Arc<[CycleSupport; 2]>,
}

#[derive(Default)]
struct MockCounters {
    prepare_batch_replay: AtomicUsize,
    commit_resident_trace: AtomicUsize,
    device_prefix_gathers: AtomicUsize,
    device_native_cycle_columns: AtomicUsize,
    resident_record_checks: AtomicUsize,
    resident_family_reductions: AtomicUsize,
    reduce_columns: AtomicUsize,
    stage_calls: AtomicUsize,
}

/// Test double for a device backend: proves device-only chunks from a VRAM copy
/// while keeping every sidecar-derived host structure from `DeviceChunkWitness` live.
struct MockDeviceBackend<'a> {
    preprocessing: &'a ProverPreprocessing<WhirBits>,
    cpu_backend: BinaryJoltBackend<F128, u64>,
    queue: Mutex<VecDeque<VramChunk>>,
    sessions: Mutex<Vec<(ProofScope, VramSession)>>,
    active_scope: Mutex<Option<ProofScope>>,
    counters: MockCounters,
}

struct VramLease {
    scope: ProofScope,
    witness: BinaryJoltWitness,
    committed_rows: Arc<[BitsRow]>,
    bigint_records: Arc<BigintRecords>,
    bridge_slots: Arc<SharedBigintBridgeSlots>,
    sp: [bool; 2],
    sc: Arc<[CycleSupport; 2]>,
}

impl<'a> MockDeviceBackend<'a> {
    fn new(preprocessing: &'a ProverPreprocessing<WhirBits>, chunks: Vec<VramChunk>) -> Self {
        Self {
            preprocessing,
            cpu_backend: BinaryJoltBackend::optimized(),
            queue: Mutex::new(chunks.into()),
            sessions: Mutex::new(Vec::new()),
            active_scope: Mutex::new(None),
            counters: MockCounters::default(),
        }
    }

    fn build_vram_state(
        &self,
        witness: &BinaryJoltWitness,
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        straddle_present: [bool; 2],
        straddle_counts: Arc<[CycleSupport; 2]>,
    ) -> BinaryProofState<u64> {
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            panic!("expected narrow VRAM trace");
        };
        let (_, shapes) = self
            .preprocessing
            .statics
            .route_shapes(
                trace.replay().layout(),
                checked.layout(),
                checked.families().has_straddle_load(),
            )
            .unwrap();
        let mut state = self
            .preprocessing
            .statics
            .proof_state_with_shapes(trace, shapes)
            .unwrap();
        state.straddle_present = straddle_present;
        state.straddle_counts = straddle_counts;
        state
    }

    fn enter_vram<S: BitsCommitmentScheme, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
    ) -> (VramLease, BinaryProofState<u64>) {
        assert!(
            !kernels.session().has_host_replay_trace(),
            "DeviceOnly run must never carry a host TraceView"
        );
        let _ = self.counters.stage_calls.fetch_add(1, Ordering::Relaxed);
        let scope = kernels.session().proof_scope();
        let sp = kernels.session().straddle_present;
        let sc = Arc::clone(&kernels.session().straddle_counts);
        let mut sessions = self.sessions.lock().unwrap();
        let session = sessions
            .iter_mut()
            .find(|(s, _)| *s == scope)
            .map(|(_, v)| v)
            .unwrap();
        session.straddle_present = sp;
        session.straddle_counts = Arc::clone(&sc);
        let state = session.active.take().unwrap_or_else(|| {
            self.build_vram_state(&session.witness, checked, sp, Arc::clone(&sc))
        });
        let lease = VramLease {
            scope,
            witness: session.witness.clone(),
            committed_rows: Arc::clone(&session.committed_rows),
            bigint_records: Arc::clone(&session.bigint_records),
            bridge_slots: Arc::clone(&session.bridge_slots),
            sp,
            sc,
        };
        (lease, state)
    }

    fn exit_vram<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        lease: &VramLease,
        mut vram: VramKernels<'_>,
    ) {
        let mut back =
            self.build_vram_state(&lease.witness, checked, lease.sp, Arc::clone(&lease.sc));
        vram.apply_state(SwapProofState(&mut back));
        vram.finish();
        let mut sessions = self.sessions.lock().unwrap();
        let session = sessions
            .iter_mut()
            .find(|(s, _)| *s == lease.scope)
            .map(|(_, v)| v)
            .unwrap();
        session.active = Some(back);
    }

    fn move_hosted_to_vram<D: DigitWord>(
        batch: Host,
        groups: &[MemberGroup],
        src: &mut CpuKernels<'_, D>,
        dst: &mut VramKernels<'_>,
        mut translate: impl FnMut(
            Box<dyn HostedProver>,
        ) -> Result<Box<dyn HostedProver>, BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        let lens: Vec<usize> = src
            .apply_state(QueuedMembers(batch, |_| ()))
            .into_iter()
            .map(|g| g.len())
            .collect();
        assert_eq!(lens.len(), groups.len());
        let mut taken = src.apply_state(TakeHosted(batch)).unwrap().into_iter();
        for (&group, len) in groups.iter().zip(lens) {
            let mut moved = Vec::with_capacity(len);
            for _ in 0..len {
                moved.push(translate(taken.next().unwrap())?);
            }
            if !moved.is_empty() {
                dst.apply_state(HostMembers {
                    group,
                    members: moved,
                });
            }
        }
        Ok(())
    }

    fn publish_hosted_from_vram<D: DigitWord>(
        batch: Host,
        groups: &[MemberGroup],
        src: &mut VramKernels<'_>,
        dst: &mut CpuKernels<'_, D>,
    ) {
        let mut outcomes: Vec<HostedOutcome> = Vec::new();
        for &group in groups {
            outcomes.extend(src.apply_state(TakeHostedOutcomes(group)));
        }
        dst.apply_state(PublishHosted { batch, outcomes }).unwrap();
    }
}

impl ProvingBackend for MockDeviceBackend<'_> {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();
    type Sink = ClearSends;

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        oracle: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(oracle)
    }

    fn prepare_batch_replay<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        witness: BinaryWitnessView<'_>,
        rows: Option<&Arc<[BitsRow]>>,
    ) -> Result<Option<ResidentRowHandle>, BinaryJoltProverError> {
        assert!(
            witness.bits.host().is_err(),
            "DeviceOnly witness must not expose host BitsRow"
        );
        assert!(rows.is_none(), "DeviceOnly replay must not pass host rows");
        let _ = self
            .counters
            .prepare_batch_replay
            .fetch_add(1, Ordering::Relaxed);
        let chunk = self.queue.lock().unwrap().pop_front().unwrap();
        let committed_rows = Arc::clone(&chunk.committed_rows);
        self.sessions.lock().unwrap().push((
            proof,
            VramSession {
                witness: chunk.witness,
                committed_rows: Arc::clone(&committed_rows),
                bigint_records: chunk.bigint_records,
                bridge_slots: chunk.bridge_slots,
                active: None,
                straddle_present: [false; 2],
                straddle_counts: Arc::default(),
            },
        ));
        *self.active_scope.lock().unwrap() = Some(proof);
        Ok(Some(ResidentRowHandle::new(committed_rows)))
    }

    fn commit_resident_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: ResidentRowHandle,
        transcript: &mut T,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        let _ = self
            .counters
            .commit_resident_trace
            .fetch_add(1, Ordering::Relaxed);
        let rows = rows
            .downcast::<Arc<[BitsRow]>>()
            .map_err(|_| PcsDispatchError::MissingResidentLease)?;
        <S as BitsCommitmentDriver>::commit_trace(commit, &rows, transcript)
    }

    fn prove_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        _bridge: &dyn ResidentBigintBridge,
        transcript: &mut T,
        vectors: &mut VectorProver,
        keccak: Option<&mut dyn SharedKeccakDriver>,
        wire: &mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let scope = self.active_scope.lock().unwrap().unwrap();
        let records = {
            let sessions = self.sessions.lock().unwrap();
            let session = sessions
                .iter()
                .find(|(s, _)| *s == scope)
                .map(|(_, v)| v)
                .unwrap();
            Arc::clone(&session.bigint_records)
        };
        if let Some(driver) = keccak {
            let mut result: Option<Result<IntegerRun, BinaryJoltProverError>> = None;
            driver.with_deferred_chain(&mut |chain, _sends| {
                let mut clear = ClearSends;
                result = Some(ProofExecution::prove_bigint(
                    checked,
                    &records,
                    &CpuBackend,
                    (transcript, wire, &mut clear),
                    Some((chain, vectors)),
                ));
                Ok(())
            })?;
            result.unwrap()
        } else {
            let mut clear = ClearSends;
            ProofExecution::prove_bigint(
                checked,
                &records,
                &CpuBackend,
                (transcript, wire, &mut clear),
                None,
            )
        }
    }

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut Output,
        sends: &mut Self::Sink,
    ) -> Result<SpartanOuterBatchOutput, BinaryJoltProverError> {
        let groups = [
            MemberGroup::Sparse,
            MemberGroup::Auxiliary,
            MemberGroup::Products,
        ];
        let (lease, state) = self.enter_vram(checked, kernels);
        let mut vram =
            KernelContext::with_plane(&self.cpu_backend, Box::new(lease.witness.view()), state);
        for forms in kernels.apply_state(TakeForms) {
            vram.apply_state(forms);
        }
        Self::move_hosted_to_vram(Host::Outer, &groups, kernels, &mut vram, Ok)?;
        let out = spartan_outer::prove_stream(checked, &mut vram, transcript, vectors, wire, sends);
        if out.is_ok() {
            let mut outcomes = Vec::new();
            for group in [MemberGroup::Sparse, MemberGroup::Auxiliary] {
                outcomes.extend(vram.apply_state(TakeHostedOutcomes(group)));
            }
            let product_outcomes = vram.apply_state(TakeHostedOutcomes(MemberGroup::Products));
            kernels
                .apply_state(PublishHosted {
                    batch: Host::Outer,
                    outcomes,
                })
                .unwrap();
            if !product_outcomes.is_empty() {
                let dummies: Vec<Box<dyn HostedProver>> = (0..product_outcomes.len())
                    .map(|_| Box::new(DummyOutcomeMember) as Box<dyn HostedProver>)
                    .collect();
                kernels.apply_state(HostMembers {
                    group: MemberGroup::Products,
                    members: dummies,
                });
                let _ = kernels.apply_state(TakeHosted(Host::Outer)).unwrap();
                kernels
                    .apply_state(PublishHosted {
                        batch: Host::Outer,
                        outcomes: product_outcomes,
                    })
                    .unwrap();
            }
        }
        self.exit_vram(checked, &lease, vram);
        out
    }

    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &SpartanOuterBatchOutput,
        wire: &mut Output,
        sends: &mut Self::Sink,
    ) -> Result<RouterSlotsBatchOutput, BinaryJoltProverError> {
        let groups = [
            MemberGroup::IntegerPrefix,
            MemberGroup::ProductPrefix,
            MemberGroup::BigintPrefix,
            MemberGroup::HashPrefix,
            MemberGroup::StraddlePrefix,
        ];
        let (lease, state) = self.enter_vram(checked, kernels);
        let mut vram =
            KernelContext::with_plane(&self.cpu_backend, Box::new(lease.witness.view()), state);
        Self::move_hosted_to_vram(Host::Slots, &groups, kernels, &mut vram, |member| {
            if let Some(HostedDeviceSpec::DevicePrefixGather(spec)) = member.device_spec() {
                let _ = self
                    .counters
                    .device_prefix_gathers
                    .fetch_add(1, Ordering::Relaxed);
                let native = NativeColumns::new(
                    &lease.witness,
                    checked.log_T(),
                    &[spec.gather.source],
                    &[],
                )?;
                let pointers = Pointers::new(spec.record_cycles.to_vec(), spec.trace_cycles)
                    .map_err(BinaryJoltVerifierError::from)?;
                let mut tables = GatherBatch::checked(
                    std::slice::from_ref(spec.gather),
                    &native.sources,
                    &[0],
                    &pointers,
                )
                .and_then(|batch| batch.tables())
                .map_err(BinaryJoltVerifierError::from)?;
                let table = tables.pop().unwrap();
                let rebuilt = BridgeMember::gather(table, spec.gather.source, spec.gather.value)
                    .map_err(BinaryJoltVerifierError::from)?;
                Ok(Box::new(rebuilt))
            } else {
                Ok(member)
            }
        })?;
        let out = router_slots::prove_stream(checked, &mut vram, transcript, outer, wire, sends);
        if out.is_ok() {
            Self::publish_hosted_from_vram(Host::Slots, &groups, &mut vram, kernels);
        }
        self.exit_vram(checked, &lease, vram);
        out
    }

    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        link_witness: LinkWitness<'_>,
        channels: (&mut T, &mut VectorProver, &mut Output),
        outer: &SpartanOuterBatchOutput,
        slots: &RouterSlotsBatchOutput,
        sends: &mut Self::Sink,
    ) -> Result<(RouterCycleValues, RouterCyclesBatchOutput), BinaryJoltProverError> {
        let (lease, state) = self.enter_vram(checked, kernels);
        let mut vram =
            KernelContext::with_plane(&self.cpu_backend, Box::new(lease.witness.view()), state);

        // Materialize Storage::DeviceNative columns on VRAM.
        let mut terms = kernels.apply_state(TakeCycleTerms);
        if let Some(t) = terms.as_deref_mut() {
            for col in &mut t.columns {
                if col.values.is_device_native() {
                    let _ = self
                        .counters
                        .device_native_cycle_columns
                        .fetch_add(1, Ordering::Relaxed);
                    let mut native =
                        NativeColumns::new(&lease.witness, checked.log_T(), &[col.source], &[])?;
                    col.values = native.sources.pop().unwrap().values;
                }
            }
            for read_col in &mut t.reads.columns {
                if read_col.values.is_device_native() {
                    let _ = self
                        .counters
                        .device_native_cycle_columns
                        .fetch_add(1, Ordering::Relaxed);
                    let mut native =
                        NativeColumns::new(&lease.witness, checked.log_T(), &[], &[read_col.read])?;
                    read_col.values = native.reads.columns.pop().unwrap().values;
                }
            }
        }

        // Translate JoinedResidentBigintCycle / ResidentBigintCycle using the saved bigint CycleRegistration.
        let mut queued = kernels.apply_state(TakeCycles);
        let bigint_reg = lease.bridge_slots.pending_cycle.lock().unwrap().take();
        if let Some((bigint_terms, bigint_member)) = bigint_reg {
            let bigint_output = match bigint_member.device_spec() {
                Some(HostedDeviceSpec::NativeCycles(spec)) => {
                    assert!(spec.joined.is_empty());
                    (
                        spec.first.pushed_reads.len(),
                        OwnedCycleOutput::from_spec(&spec.first, None),
                        spec,
                    )
                }
                _ => panic!("expected NativeCycles on bigint CycleRegistration"),
            };
            let _ = bigint_output.0;
            let bigint_spec_first = bigint_output.2.first;

            let identities = queued.identities().to_vec();
            let (members, reads) = queued.into_members();
            let mut pairs: Vec<(CycleMember, Box<dyn HostedProver>)> =
                identities.into_iter().zip(members).collect();
            let gather_pos = pairs
                .iter()
                .position(|(id, _)| *id == CycleMember::Gather)
                .unwrap();
            let (_, orig_gather) = pairs.remove(gather_pos);
            let (degrees, input, groups, combined_terms) = match orig_gather.device_spec() {
                Some(HostedDeviceSpec::JoinedResidentBigintCycle(native_spec, _, position)) => {
                    let mut host_terms = *terms.take().unwrap();
                    let completion = Arc::clone(&host_terms.completion);
                    let (slot_map, left_reads) = host_terms.join(bigint_terms).unwrap();
                    let total_reads = host_terms.reads.order.len();
                    let bigint_out =
                        OwnedCycleOutput::from_spec(&bigint_spec_first, Some(&slot_map));
                    let bigint_group = (left_reads..total_reads, bigint_out);

                    let mut native_groups = Vec::new();
                    let mut start = 0_usize;
                    let mut cur_spec = &native_spec.first;
                    for (split, next) in &native_spec.joined {
                        native_groups
                            .push((start..*split, OwnedCycleOutput::from_spec(cur_spec, None)));
                        start = *split;
                        cur_spec = next;
                    }
                    native_groups.push((
                        start..left_reads,
                        OwnedCycleOutput::from_spec(cur_spec, None),
                    ));

                    let ordered = match position {
                        ResidentJoinPosition::BeforeResident => {
                            native_groups.push(bigint_group);
                            native_groups
                        }
                        ResidentJoinPosition::AfterResident => {
                            let mut v = vec![bigint_group];
                            v.extend(native_groups);
                            v
                        }
                        ResidentJoinPosition::AroundResident => {
                            let scalar_tail = native_groups.pop().unwrap();
                            native_groups.push(bigint_group);
                            native_groups.push(scalar_tail);
                            native_groups
                        }
                    };
                    (
                        orig_gather.degrees().to_vec(),
                        orig_gather.input_claim(),
                        ordered,
                        (host_terms, completion),
                    )
                }
                Some(HostedDeviceSpec::ResidentBigintCycle(_)) => {
                    let completion = Arc::clone(&bigint_terms.completion);
                    let total_reads = bigint_terms.reads.order.len();
                    let bigint_out = OwnedCycleOutput::from_spec(&bigint_spec_first, None);
                    (
                        orig_gather.degrees().to_vec(),
                        orig_gather.input_claim(),
                        vec![(0..total_reads, bigint_out)],
                        (bigint_terms, completion),
                    )
                }
                _ => panic!("unexpected gather member with pending resident bigint registration"),
            };
            drop(bigint_output.1);
            let (combined_terms, completion) = combined_terms;
            vram.apply_state(combined_terms).unwrap();
            let mock_gather = Box::new(MockJoinedGatherProver {
                completion,
                degrees,
                input,
                point: Vec::new(),
                groups,
                original: orig_gather,
            });
            pairs.insert(gather_pos, (CycleMember::Gather, mock_gather));
            queued = CycleMembers::new(pairs, reads);
        } else if let Some(t) = terms {
            vram.apply_state(*t).unwrap();
        }
        vram.apply_state(HostCycles(queued)).unwrap();

        // Swap PortLinkRecords::Resident for VRAM host class link records.
        let records = link_witness
            .records
            .into_iter()
            .map(|rec| match rec {
                PortLinkRecords::Host(rows) => PortLinkRecords::Host(rows),
                PortLinkRecords::Resident { family_id, .. } => {
                    let ordinal = family_id - PortProvider::Bigint(0).family();
                    let cycles = &lease.bigint_records.pointers[ordinal];
                    PortLinkRecords::Host(
                        cycles
                            .iter()
                            .map(|&cycle| PortLinkRecord {
                                flavour: Some(0),
                                cycle,
                            })
                            .collect(),
                    )
                }
            })
            .collect();
        let vram_link_witness = LinkWitness {
            witness: lease.witness.view(),
            records,
            advice: link_witness.advice,
            straddles: link_witness.straddles,
            straddle_order: link_witness.straddle_order,
        };
        let out = router_cycles::prove_with_ports_stream(
            checked,
            &mut vram,
            channels,
            outer,
            slots,
            vram_link_witness,
            sends,
        );
        if out.is_ok() {
            let mut point = None;
            let mut pieces = [Vec::new(), Vec::new(), Vec::new()];
            for (idx, src) in [
                GatherSource::Integer,
                GatherSource::Bigint,
                GatherSource::Scalar,
            ]
            .into_iter()
            .enumerate()
            {
                if let Some((pt, vals)) = vram.apply_state(TakeGatherPiece(src)) {
                    point = Some(pt);
                    pieces[idx] = vals;
                }
            }
            if let Some(point) = point {
                kernels.apply_state(PublishGather { point, pieces });
            }
        }
        self.exit_vram(checked, &lease, vram);
        out
    }

    fn memory_read_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut VectorProver, &mut Output),
        inputs: MemoryReadInputs<'_>,
        sends: &mut Self::Sink,
    ) -> Result<MemoryReadBatchOutput, BinaryJoltProverError> {
        let (lease, state) = self.enter_vram(checked, kernels);
        let mut vram =
            KernelContext::with_plane(&self.cpu_backend, Box::new(lease.witness.view()), state);
        let vram_inputs = MemoryReadInputs {
            port_prefix: inputs.port_prefix,
            witness: lease.witness.view(),
            router_slots: inputs.router_slots,
            router_cycles: inputs.router_cycles,
            memory: inputs.memory,
        };
        let out = memory_read::prove_stream(checked, &mut vram, channels, vram_inputs, sends);
        self.exit_vram(checked, &lease, vram);
        out
    }

    fn memory_image_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        (transcript, wire): (&mut T, &mut Output),
        slots: &RouterSlotsBatchOutput,
        read: &MemoryReadBatchOutput,
        sends: &mut Self::Sink,
    ) -> Result<MemoryImageBatchOutput, BinaryJoltProverError> {
        let (lease, state) = self.enter_vram(checked, kernels);
        let mut vram =
            KernelContext::with_plane(&self.cpu_backend, Box::new(lease.witness.view()), state);
        let out =
            memory_image::prove_stream(checked, &mut vram, transcript, slots, read, wire, sends);
        self.exit_vram(checked, &lease, vram);
        out
    }

    fn memory_value_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Output),
        inputs: MemoryValueInputs<'_>,
        sends: &mut Self::Sink,
    ) -> Result<MemoryValueBatchOutput, BinaryJoltProverError> {
        let (lease, state) = self.enter_vram(checked, kernels);
        let mut vram =
            KernelContext::with_plane(&self.cpu_backend, Box::new(lease.witness.view()), state);
        let vram_inputs = MemoryValueInputs {
            witness: lease.witness.view(),
            router_slots: inputs.router_slots,
            memory_read: inputs.memory_read,
            memory_image: inputs.memory_image,
            snapshots: inputs.snapshots,
            advice: inputs.advice,
        };
        let out = memory_value::prove_stream(checked, &mut vram, channels, vram_inputs, sends);
        self.exit_vram(checked, &lease, vram);
        out
    }

    fn memory_bytecode_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Output),
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(
            &mut T,
            &mut CpuKernels<'_, D>,
            &mut Output,
            &mut Self::Sink,
        ) -> Result<(), BinaryJoltProverError>,
        sends: &mut Self::Sink,
    ) -> Result<MemoryBytecodeBatchOutput, BinaryJoltProverError> {
        let groups = [
            MemberGroup::Keccak,
            MemberGroup::M,
            MemberGroup::Binary,
            MemberGroup::Xbigint,
            MemberGroup::Ports,
        ];
        let (lease, state) = self.enter_vram(checked, kernels);
        let mut vram =
            KernelContext::with_plane(&self.cpu_backend, Box::new(lease.witness.view()), state);
        let vram_inputs = MemoryBytecodeInputs {
            witness: lease.witness.view(),
            router_slots: inputs.router_slots,
            router_cycles: inputs.router_cycles,
            memory_read: inputs.memory_read,
            memory_value: inputs.memory_value,
            bigint_lanes: inputs.bigint_lanes,
            stall: inputs.stall,
        };
        let port_prefix_guard = lease.bridge_slots.port_prefix.lock().unwrap();
        let bigint_port_records = checked
            .families()
            .bigint_placement()
            .map(|p| {
                let classes = port_classes(p).unwrap();
                lease.bigint_records.port_records(&classes).unwrap()
            })
            .unwrap_or_default();
        let mut symbolic_originals: Vec<(usize, Box<dyn HostedProver>)> = Vec::new();
        let mut ports_ordinal = 0_usize;
        let out = memory_bytecode::prove_stream(
            checked,
            &mut vram,
            channels,
            vram_inputs,
            |transcript, vram, wire, sends| {
                host(transcript, kernels, wire, sends)?;
                let mut current_sym_family: Option<(usize, usize, Vec<F128>)> = None;
                Self::move_hosted_to_vram(Host::Bytecode, &groups, kernels, vram, |member| {
                    match member.device_spec() {
                        Some(HostedDeviceSpec::ResidentRecordCheck(spec)) => {
                            let _ = self
                                .counters
                                .resident_record_checks
                                .fetch_add(1, Ordering::Relaxed);
                            assert_eq!(spec.row_count, lease.committed_rows.len());
                            let mut check = RecordCheck::resident(spec.reduction, spec.row_count);
                            assert!(check.prove_round(None, 0, F128::zero()).is_err());
                            assert!(check.finish_rounds(F128::zero()).is_err());
                            assert!(check.output_claims().is_err());
                            Ok(Box::new(RecordCheck::new(
                                spec.reduction,
                                &lease.committed_rows,
                            )))
                        }
                        Some(HostedDeviceSpec::RecordCheck(RecordCheckSpec { .. })) => {
                            panic!("DeviceOnly M check must emit ResidentRecordCheck")
                        }
                        Some(HostedDeviceSpec::PortCarrier(spec)) if spec.symbolic.is_some() => {
                            let sym = spec.symbolic.unwrap();
                            let send = spec.send.map(|s| {
                                let [FlavourLowering {
                                    call: PortCall::Bigint(flavour),
                                    ..
                                }] = s.family.lowering.flavours()
                                else {
                                    panic!("expected bigint symbolic port family");
                                };
                                let ordinal = usize::from(flavour.index());
                                let family_id = PortProvider::Bigint(ordinal).family();
                                current_sym_family =
                                    Some((family_id, ordinal, s.points.r_bit.clone()));
                                MockSymbolicSend {
                                    family: s.family.clone(),
                                    points: s.points.clone(),
                                    mirror: s.mirror.to_vec(),
                                    opened: s.opened.clone(),
                                }
                            });
                            let (family_id, ordinal, r_bit) = current_sym_family.as_ref().unwrap();
                            let pushed = port_prefix_guard.get(family_id);
                            let records = &bigint_port_records[*ordinal];
                            let rebuilt = MockSymbolicPortProver::new(
                                sym,
                                send,
                                member.bytecode_member(),
                                member.degrees().to_vec(),
                                member.input_claim(),
                                records,
                                r_bit,
                                pushed,
                            );
                            symbolic_originals.push((ports_ordinal, member));
                            ports_ordinal += 1;
                            Ok(Box::new(rebuilt))
                        }
                        Some(HostedDeviceSpec::PortCarrier(_)) => {
                            ports_ordinal += 1;
                            Ok(member)
                        }
                        _ => Ok(member),
                    }
                })
            },
            sends,
        );
        drop(port_prefix_guard);
        if out.is_ok() {
            let mut outcomes = Vec::new();
            for group in [
                MemberGroup::Keccak,
                MemberGroup::M,
                MemberGroup::Binary,
                MemberGroup::Xbigint,
            ] {
                outcomes.extend(vram.apply_state(TakeHostedOutcomes(group)));
            }
            let mut port_outcomes = vram.apply_state(TakeHostedOutcomes(MemberGroup::Ports));
            for (idx, orig) in symbolic_originals {
                let outcome = &mut port_outcomes[idx];
                orig.complete_from_device(
                    &outcome.point,
                    &outcome.output_claims,
                    DeviceCompletion::Wire,
                )
                .unwrap();
                outcome.member = orig;
            }
            outcomes.extend(port_outcomes);
            kernels
                .apply_state(PublishHosted {
                    batch: Host::Bytecode,
                    outcomes,
                })
                .unwrap();
        }
        self.exit_vram(checked, &lease, vram);
        out
    }

    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Output),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
        sends: &mut Self::Sink,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        let groups = [MemberGroup::Family];
        let (lease, state) = self.enter_vram(checked, kernels);
        let mut vram =
            KernelContext::with_plane(&self.cpu_backend, Box::new(lease.witness.view()), state);
        let vram_inputs = ReduceCyclesInputs {
            witness: lease.witness.view(),
            router_slots: inputs.router_slots,
            router_cycles: inputs.router_cycles,
            memory_read: inputs.memory_read,
            memory_value: inputs.memory_value,
            memory_bytecode: inputs.memory_bytecode,
            bridge: inputs.bridge,
        };
        let out = reduce_cycles::prove_stream(
            checked,
            &mut vram,
            channels,
            vram_inputs,
            families,
            |claims, transcript, vram| {
                host(claims, transcript, kernels)?;
                Self::move_hosted_to_vram(Host::Reduction, &groups, kernels, vram, |member| {
                    if let Some(HostedDeviceSpec::FamilyReduction(spec)) = member.device_spec() {
                        assert!(
                            spec.rows.is_none(),
                            "DeviceOnly family reduction must carry rows: None"
                        );
                        let _ = self
                            .counters
                            .resident_family_reductions
                            .fetch_add(1, Ordering::Relaxed);
                        let (family_member, _) = spec.recipes().unwrap();
                        Ok(Box::new(FamilyProver::new(
                            family_member,
                            &lease.committed_rows,
                        )?))
                    } else {
                        Ok(member)
                    }
                })
            },
            sends,
        );
        if out.is_ok() {
            Self::publish_hosted_from_vram(Host::Reduction, &groups, &mut vram, kernels);
        }
        self.exit_vram(checked, &lease, vram);
        out
    }

    fn reduce_columns<T: PreparedTranscript>(
        &self,
        member: &FamilyMember,
        point: &[F128],
        columns: &[F128],
        coefficient: F128,
        residual: F128,
        channels: (&mut T, &mut Output),
        sends: &mut Self::Sink,
    ) -> Result<Option<ColumnsClaim>, BinaryJoltProverError> {
        let _ = self.counters.reduce_columns.fetch_add(1, Ordering::Relaxed);
        let scope = self.active_scope.lock().unwrap().unwrap();
        let rows = {
            let sessions = self.sessions.lock().unwrap();
            Arc::clone(
                &sessions
                    .iter()
                    .find(|(s, _)| *s == scope)
                    .map(|(_, v)| v)
                    .unwrap()
                    .committed_rows,
            )
        };
        prove_columns_stream(
            member,
            &rows,
            point,
            columns,
            coefficient,
            residual,
            channels,
            sends,
        )
        .map(Some)
    }
}

struct DummyOutcomeMember;

impl ProveRounds<F128> for DummyOutcomeMember {
    fn num_rounds(&self) -> usize {
        0
    }
    fn prove_round(
        &mut self,
        _: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(SumcheckError::MissingEvaluationSource { kind: "dummy" })
    }
    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}

impl HostedProver for DummyOutcomeMember {
    fn degrees(&self) -> &[usize] {
        &[]
    }
    fn input_claim(&self) -> F128 {
        F128::zero()
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(Vec::new())
    }
}

// keep: (a) A mask-63 multi-chunk continuation proved via DeviceChunkWitness and locked sidecars matches the dense CPU proof byte-for-byte with zero host BitsRow or TraceView accesses.
#[test]
fn device_only_mask63_continuation_matches_dense_proof() {
    let config = RV64IM_ALL_XBIGINT;
    let row = rows::fixture(config, 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let (elf, input, memory) = mask63_continuation_elf();
    let program = preprocess_with_configuration(&elf, memory, DecodeMode::Strict, config).unwrap();
    let bytecode = program.bytecode.with_continuations().unwrap();
    let mem_layout = program.memory_config;
    let prep = ProverPreprocessing::<WhirBits>::new_descriptor(
        bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        row.digest(),
        &admission,
        program.entry_pc,
    )
    .unwrap();
    let statement = Statement {
        continuation: None,
        device: JoltDevice::new(&mem_layout),
    };
    let source = BinaryJoltProgram::from_elf_bytes_with_profile(elf, config.source_profile());
    let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
    let trace_inputs = TraceInputs::new(input, Vec::new(), Vec::new(), mem_layout);
    let params = prep.registered_parameters().unwrap();
    let trace_exp = TraceExponent::literal::<6>();
    let cpu_backend = BinaryJoltBackend::optimized();

    // Pass 1: Dense CPU continuation proof.
    let mut dense_proofs = Vec::new();
    let mut dense_vram = Vec::new();
    let mut chunk_sidecars = Vec::new();
    let (dense_builder, mut dense_sealer) =
        ChunkBuilder::new(&prep, &statement, trace_exp, None, &params)
            .unwrap()
            .admitting()
            .with_ram_exponent(12)
            .unwrap()
            .into_prover(&cpu_backend)
            .into_parts();
    let _ = dense_builder
        .plan_execution(
            |domains, ram_image| {
                tracer
                    .start_scout_with_ram(&source, trace_inputs.clone(), domains, Some(ram_image))
                    .map_err(ChunkingError::from)
            },
            |_| Ok(()),
            |assembler, plan| {
                let assembled = assembler.assemble_planned(plan, || {})?;
                let witness = assembled.witness().clone();
                let committed_rows = Arc::clone(assembled.committed_bits());
                let bigint_records = Arc::new(BigintRecords::place(&witness, None).unwrap());
                chunk_sidecars.push(extract_device_sidecars(&witness));
                dense_vram.push(VramChunk {
                    witness,
                    committed_rows,
                    bigint_records,
                    bridge_slots: Arc::new(SharedBigintBridgeSlots::default()),
                });
                let proven = dense_sealer.prove_assembled(assembled, None)?.finish()?;
                dense_proofs.push((proven.chunk.statement.clone(), proven.chunk.proof));
                Ok(true)
            },
        )
        .unwrap();
    assert!(
        dense_proofs.len() >= 2,
        "expected >= 2 chunks (continuation cut), got {}",
        dense_proofs.len()
    );

    // Pass 2: DeviceOnly continuation proof using locked sidecars, ResidentBigintBridge, and BandJob strips.
    let mut device_proofs = Vec::new();
    let mut band_verified_vram = Vec::new();
    let mut device_chunks = Vec::new();
    let mut sidecar_iter = chunk_sidecars.into_iter();
    let mut vram_iter = dense_vram.into_iter();
    let (device_builder, _) = ChunkBuilder::new(&prep, &statement, trace_exp, None, &params)
        .unwrap()
        .admitting()
        .with_ram_exponent(12)
        .unwrap()
        .into_prover(&cpu_backend)
        .into_parts();
    let _ = device_builder
        .plan_execution(
            |domains, ram_image| {
                tracer
                    .start_scout_with_ram(&source, trace_inputs.clone(), domains, Some(ram_image))
                    .map_err(ChunkingError::from)
            },
            |_| Ok(()),
            |assembler, plan| {
                let device_plan = plan.into_device_segments();
                assert!(device_plan.fragment_count() > 0);
                let _ = device_plan.fragment(0)?;
                let (sidecars, post_words) = sidecar_iter.next().unwrap();
                let mut vram = vram_iter.next().unwrap();
                let bridge = Arc::new(MockResidentBigintBridge {
                    records: Arc::clone(&vram.bigint_records),
                    committed_rows: Arc::clone(&vram.committed_rows),
                    slots: Arc::clone(&vram.bridge_slots),
                });
                let resident_bigint =
                    ResidentBigintSource::new(vram.bigint_records.counts(), bridge);
                let assembled = assembler.assemble_device_planned(
                    device_plan,
                    DeviceChunkOutput {
                        sidecars,
                        post_words,
                        resident_bigint: Some(resident_bigint),
                    },
                    || {},
                )?;
                let checked = assembled
                    .admission()
                    .unwrap()
                    .checked_device(&prep, assembled.statement(), assembled.witness(), false)
                    .unwrap();
                vram.committed_rows = render_and_verify_band_jobs(
                    &vram.committed_rows,
                    assembled.family_witness().unwrap(),
                    checked.families(),
                );
                band_verified_vram.push(vram);
                device_chunks.push(assembled);
                Ok(true)
            },
        )
        .unwrap();

    let mock_backend = MockDeviceBackend::new(&prep, band_verified_vram);
    let (_, mut device_sealer) = ChunkBuilder::new(&prep, &statement, trace_exp, None, &params)
        .unwrap()
        .admitting()
        .with_ram_exponent(12)
        .unwrap()
        .into_prover_with_backend(&cpu_backend, &mock_backend)
        .unwrap()
        .into_parts();
    for chunk in device_chunks {
        let proven = device_sealer
            .prove_device_chunk(chunk, None)
            .unwrap()
            .finish()
            .unwrap();
        let _ = verify(VerifyRequest::chunk_bytes(
            prep.verifier(),
            &proven.chunk.statement,
            &proven.chunk.proof,
            Chunk::default(),
        ))
        .unwrap();
        device_proofs.push((proven.chunk.statement, proven.chunk.proof));
    }

    assert_eq!(device_proofs.len(), dense_proofs.len());
    for (idx, ((dev_stmt, dev_bytes), (dense_stmt, dense_bytes))) in
        device_proofs.iter().zip(&dense_proofs).enumerate()
    {
        assert_eq!(dev_stmt, dense_stmt, "chunk {idx} statement mismatch");
        assert_eq!(
            dev_bytes, dense_bytes,
            "chunk {idx} DeviceOnly proof bytes differed from dense CPU proof"
        );
    }
    assert_eq!(
        mock_backend
            .counters
            .prepare_batch_replay
            .load(Ordering::Relaxed),
        device_proofs.len()
    );
    assert_eq!(
        mock_backend
            .counters
            .commit_resident_trace
            .load(Ordering::Relaxed),
        device_proofs.len()
    );
    assert!(
        mock_backend
            .counters
            .device_prefix_gathers
            .load(Ordering::Relaxed)
            > 0
    );
    assert!(
        mock_backend
            .counters
            .device_native_cycle_columns
            .load(Ordering::Relaxed)
            > 0
    );
    assert!(
        mock_backend
            .counters
            .resident_record_checks
            .load(Ordering::Relaxed)
            > 0
    );
    assert!(
        mock_backend
            .counters
            .resident_family_reductions
            .load(Ordering::Relaxed)
            > 0
    );
    assert!(mock_backend.counters.reduce_columns.load(Ordering::Relaxed) > 0);
    assert!(mock_backend.counters.stage_calls.load(Ordering::Relaxed) >= 7 * device_proofs.len());
}

/// Minimal test commitment scheme carrying `BACKEND_ID = Some(3)` (`ZK_BACKEND`)
/// so ZK rejection is exercised through `ProverPreprocessing` and `WitnessAdmission`.
#[derive(Clone, Copy, Debug, Default)]
struct ZkTestBits;

impl BitsCommitmentScheme for ZkTestBits {
    const BACKEND_ID: Option<u16> = Some(3);
    type VerifierSetup = ();
    type Commitment = TransparentCommitment;
    type VerifierState = (BitsGeometry, TransparentCommitment);
    type OpeningProof = TransparentOpening;
    type Error = TransparentError;
    type StaticKey = TransparentOpening<Arc<Vec<BitsRow>>>;
    type StaticState = TransparentStaticState;
    type StaticOpeningProof = TransparentStaticOpening;
    type CommittedOpeningProof = (TransparentOpening, TransparentStaticOpening);

    fn read_stream_commitment(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
        opening: TraceOpening,
        _: u8,
    ) -> Result<Self::Commitment, BinaryJoltVerifierError> {
        TransparentBits::read_stream_commitment(stream, geometry, opening, 1)
    }

    fn verify_trace_stream<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: Option<&Self::StaticState>,
        request: &OpeningRequest<'_>,
        stream: &mut Stream<'_>,
        session: (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        TransparentBits::verify_trace_stream(setup, state, static_state, request, stream, session)
    }

    fn trace_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        _: u8,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        TransparentBits::trace_backend_bound(geometry, statics, configuration, 1)
    }

    fn read_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &Self::Commitment,
    ) -> Option<Self::OpeningProof> {
        TransparentBits::read_opening(bytes, geometry, opening, commitment)
    }

    fn write_committed_opening(
        proof: &Self::CommittedOpeningProof,
        out: &mut Vec<u8>,
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &Self::Commitment,
    ) -> Result<(), Self::Error> {
        TransparentBits::write_committed_opening(
            proof,
            out,
            geometry,
            static_geometry,
            configuration,
            commitment,
        )
    }

    fn read_committed_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &Self::Commitment,
    ) -> Option<Self::CommittedOpeningProof> {
        TransparentBits::read_committed_opening(
            bytes,
            geometry,
            static_geometry,
            configuration,
            commitment,
        )
    }

    fn verify_committed_opening<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: &Self::StaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
    ) -> Option<Result<(), Self::Error>> {
        let CommittedInput::Owned(proof) = proof else {
            return None;
        };
        TransparentBits::verify_committed_opening(
            setup,
            state,
            static_state,
            opening,
            statics,
            CommittedInput::Owned(proof),
            transcript,
        )
    }

    fn verify_static_commit<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        suite: HashSuite,
        geometry: StaticGeometry,
        key: &Self::StaticKey,
        transcript: &mut T,
    ) -> Result<Self::StaticState, Self::Error> {
        TransparentBits::verify_static_commit(setup, suite, geometry, key, transcript)
    }

    fn verify_commit<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        suite: HashSuite,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<Self::VerifierState, Self::Error> {
        TransparentBits::verify_commit(
            setup,
            suite,
            geometry,
            trace_opening,
            commitment,
            transcript,
        )
    }

    fn verify_opening<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        opening: &BitsOpening<'_>,
        proof: &Self::OpeningProof,
        transcript: &mut T,
    ) -> Result<(), Self::Error> {
        TransparentBits::verify_opening(setup, state, opening, proof, transcript)
    }
}

impl BitsCommitmentProver for ZkTestBits {
    type ProverSetup = ();
    type TraceParameters = ();
    type ProverState = TransparentState;
    type DispatchState = TransparentState;
    type StaticProverState = TransparentStaticState;

    fn transcript_parameter_set(_: &Self::TraceParameters) -> u8 {
        128
    }
    fn verifier_setup(setup: &Self::ProverSetup) -> &Self::VerifierSetup {
        setup
    }
    fn commit_static<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        suite: HashSuite,
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        transcript: &mut T,
    ) -> Result<(Self::StaticKey, Self::StaticProverState), Self::Error> {
        <TransparentBits as BitsCommitmentProver>::commit_static(
            setup, suite, geometry, rows, transcript,
        )
    }
    fn open_static<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: &Self::StaticProverState,
        opening: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::StaticOpeningProof, Self::Error> {
        TransparentBits::open_static(setup, state, opening, transcript)
    }
    fn commit<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        suite: HashSuite,
        parameters: &Self::TraceParameters,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
    ) -> Result<(Self::Commitment, Self::ProverState), Self::Error> {
        TransparentBits::commit(
            setup,
            suite,
            parameters,
            geometry,
            trace_opening,
            bits,
            transcript,
        )
    }
    fn open<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::ProverState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::OpeningProof, Self::Error> {
        TransparentBits::open(setup, state, opening, transcript)
    }
    fn open_dispatched<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::OpeningProof, PcsDispatchError> {
        TransparentBits::open_dispatched(setup, state, opening, transcript)
    }
    fn open_committed_dispatched<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::CommittedOpeningProof, PcsDispatchError> {
        TransparentBits::open_committed_dispatched(
            setup,
            state,
            static_state,
            opening,
            statics,
            transcript,
        )
    }
    fn open_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        TransparentBits::open_dispatched_stream(setup, state, opening, transcript, wire)
    }
    fn open_committed_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        TransparentBits::open_committed_dispatched_stream(
            setup,
            state,
            static_state,
            opening,
            statics,
            transcript,
            wire,
        )
    }
}

fn minimal_device_fixture<S: BitsCommitmentProver<ProverSetup = ()>>(
    config: Configuration,
) -> (ProverPreprocessing<S>, Statement, DeviceChunkWitness)
where
    S::VerifierSetup: Clone,
{
    let admission = Admission::fixture::<S>(config, ProgramMode::Public);
    let words = [asm::addi(5, 0, 1), asm::jolt_success()];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x1000,
        program_size: Some(0x1000),
    };
    let program = preprocess_with_configuration(&elf, memory, DecodeMode::Strict, config).unwrap();
    let mem_layout = program.memory_config;
    let initial_ram = Arc::new(program.image.clone());
    let prep = ProverPreprocessing::<S>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Public,
            ..MachineConfig::default()
        },
        (),
        admission.selected_row().digest(),
        &admission,
        program.entry_pc,
    )
    .unwrap();
    let statement = Statement {
        continuation: None,
        device: JoltDevice::new(&mem_layout),
    };
    let log_T = TraceExponent::literal::<4>();
    let cycles = log_T.cycles();
    let layout = Layout::new_with_configuration(
        prep.bytecode().log_K(),
        8,
        prep.bytecode().lowest_address(),
        config,
    )
    .unwrap();
    let mut selector_counts = DeviceSelectorCounts::default();
    let first_variant = prep.bytecode().rows()[0].variant.unwrap();
    let sel = layout.configuration().selector(first_variant).unwrap();
    selector_counts.counts[sel] = cycles as u64;
    let witness = DeviceChunkWitness::from_device_sidecars(DeviceChunkInputs {
        layout,
        bytecode: prep.shared_bytecode().clone(),
        cycles,
        constant_tail: None,
        initial_ram,
        initial_registers: vec![0; 32],
        final_registers: vec![0; 32],
        final_ram: Arc::new(vec![0; 1 << 8]),
        final_pc: RAM_START_ADDRESS + 4,
        capacity_policy: Default::default(),
        post_words: Vec::new(),
        io: statement.device.memory_layout.clone(),
        sidecars: DeviceSidecars {
            selector_counts,
            ..Default::default()
        },
    })
    .unwrap();
    (prep, statement, witness)
}

// keep: (e) Zero-knowledge descriptors are rejected fail-closed at device witness admission.
#[test]
fn device_only_rejects_zero_knowledge() {
    let (prep, statement, witness) = minimal_device_fixture::<ZkTestBits>(Configuration::RV64I);
    let err = match WitnessAdmission::admit_device_chunk(&prep, &statement, &witness, None) {
        Err(err) => err,
        Ok(_) => panic!("expected ZK rejection at device admission"),
    };
    assert!(
        matches!(
            err,
            BinaryJoltProverError::Verifier(BinaryJoltVerifierError::Descriptor(
                DomainError::Context(_)
            ))
        ),
        "expected ZK context rejection, got {err:?}"
    );
}

// keep: (a) Every CPU-path DeviceOnly, DeviceNative, ResidentRecordCheck, and DevicePrefixGather arm returns a typed error rather than panicking.
#[test]
fn device_only_cpu_arms_return_errors() {
    // 1. WitnessBits::DeviceOnly
    let bits = WitnessBits::DeviceOnly { rows: 64 };
    assert!(bits.host().is_err());
    assert!(bits.host_rows().is_err());

    // 2. ColumnValues::device_native (Storage::DeviceNative)
    let mut col = ColumnValues::device_native(16, NativeKind::Word(0));
    assert!(col.is_device_native());
    assert!(col.try_host().is_err());
    assert!(col.word(0).is_err());
    assert!(col.as_slice().is_err());
    assert!(col.as_mut_slice().is_err());
    let mut gathered = [0_u64; 1];
    assert!(col.gather(&[0], &mut gathered).is_err());

    // 3. DevicePrefixGather CPU rounds/outputs
    let dummy_gather = SourceGather {
        source: SourceId::Rs1Value,
        value: F128::zero(),
        omega: Omega::tensors(Vec::new()).unwrap(),
    };
    let mut prefix = DevicePrefixGather::new(dummy_gather, Arc::new(vec![0]), 16);
    assert!(prefix.prove_round(None, 0, F128::zero()).is_err());
    assert!(prefix.finish_rounds(F128::zero()).is_err());
    assert!(prefix.output_claims().is_err());

    // 4. RV64I device witness: ReplayInput::DeviceOnly, TraceRef::device_only, CpuBackend commit refusal
    let (prep, statement, witness) = minimal_device_fixture::<WhirBits>(Configuration::RV64I);
    let trace_ref: TraceRef<'_, u64> = TraceRef::device_only(&witness);
    assert!(trace_ref.replay().host().is_err());
    assert!(trace_ref.host_trace().is_err());
    assert!(trace_ref.native_rows(witness.layout(), 16).is_err());
    let (_, admission) =
        WitnessAdmission::admit_device_chunk(&prep, &statement, &witness, None).unwrap();
    let params = prep.registered_parameters().unwrap();
    let cpu_err = prove_device_admitted_in(
        &prep,
        &statement,
        &witness,
        &admission,
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        &params,
        |_| {},
    )
    .unwrap_err();
    assert!(
        matches!(cpu_err, BinaryJoltProverError::Scheme(_)),
        "expected CpuBackend refusal on DeviceOnly commit, got {cpu_err:?}"
    );

    // 5. M-without-Xbigint rejection
    let (m_prep, m_stmt, m_witness) =
        minimal_device_fixture::<WhirBits>(Configuration::RV64I.with(Addon::M));
    let (_, m_adm) =
        WitnessAdmission::admit_device_chunk(&m_prep, &m_stmt, &m_witness, None).unwrap();
    let m_params = m_prep.registered_parameters().unwrap();
    let m_err = prove_device_admitted_in(
        &m_prep,
        &m_stmt,
        &m_witness,
        &m_adm,
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        &m_params,
        |_| {},
    )
    .unwrap_err();
    assert!(
        matches!(
            m_err,
            BinaryJoltProverError::Verifier(BinaryJoltVerifierError::Descriptor(
                DomainError::Context(_)
            ))
        ),
        "expected M-without-Xbigint rejection, got {m_err:?}"
    );

    // 6. Direct ReplayInput::DeviceOnly fails closed on host()
    let replay = ReplayInput::<u64>::DeviceOnly {
        layout: Arc::new(TraceLayout::new(witness.layout())),
        bytecode: Arc::clone(&witness.bytecode_view),
        cycles: witness.cycle_count(),
        decode_plan: witness.decode_plan.clone(),
    };
    assert!(replay.host().is_err());
}
