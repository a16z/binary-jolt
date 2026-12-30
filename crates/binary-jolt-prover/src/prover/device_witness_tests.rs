#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures fail by panicking on unexpected errors"
)]

use super::admission::WitnessAdmission;
use super::backend::{
    BackendHooks, CpuBackend, LinearTraceRequest, ProvingBackend, TraceCommitInput,
};
use super::{prove_device_admitted_in, ProverPreprocessing};
use crate::backend::BinaryJoltBackend;
use crate::bitz::bridge::members::DevicePrefixGather;
use crate::bitz::bridge::sources::{ColumnValues, NativeKind};
use crate::commitment::transparent::{
    TransparentBits, TransparentCommitment, TransparentError, TransparentOpening, TransparentState,
    TransparentStaticOpening, TransparentStaticState,
};
use crate::commitment::{BitsCommitmentProver, PcsDispatchError};
use crate::continuation::{
    ChunkBuilder, ChunkingError, ContinuationSnapshots, DeviceChunkOutput, DeviceExecId,
    ResidentSnapshot, SnapshotSlotSide,
};
use crate::error::BinaryJoltProverError;
use crate::family::{
    DeviceBigintClaim, DeviceBinaryOp, DeviceCrossings, DeviceMOp, DeviceMRecords, DevicePortCall,
    DeviceSelectorCounts, DeviceSidecars, DeviceStraddle, FamilyWitness,
};
use crate::plane::{
    BinaryJoltWitness, CycleReader, DeviceChunkInputs, DeviceChunkWitness, DigitWord, ReplayInput,
    TraceRef, WitnessBits, WitnessTraceRef,
};
use crate::stages::hosted::HostedProver;
use crate::witness_fixtures::asm;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::{Addon, BitsRow, Configuration, KeccakCall, Layout, SHEET_COLUMNS};
use binary_jolt_isa::PortCycle;
use binary_jolt_isa::{BigintFlavour, DecodeMode};
use binary_jolt_kernels::memory::ports::RamPortAccess;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_transcript::event::ClearSends;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::admission::descriptor::rows::{self, RV64IM_ALL_XBIGINT};
use binary_jolt_verifier::admission::descriptor::DomainError;
use binary_jolt_verifier::admission::wire_bound::BackendWireBound;
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::bitz::bridge::claims::{SourceGather, SourceId};
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::commitment::{
    BitsCommitmentScheme, BitsGeometry, BitsOpening, CommittedInput, OpeningRequest,
    StaticGeometry, StaticOpening,
};
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::stream::Stream;
use binary_jolt_verifier::snapshot::{
    SnapshotCertificate, SnapshotContext, SnapshotIdentity, SnapshotRequest,
};
use binary_jolt_verifier::statement::{FamilyDescriptor, Statement, TraceExponent};
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::{merkle::MerkleScratch, params::TraceOpening, WhirBits};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_field::{Zero, F128};
use jolt_program::execution::TraceInputs;
use jolt_sumcheck::ProveRounds;
use jolt_transcript::FieldTranscript;
use std::sync::Arc;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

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
pub(crate) fn extract_device_sidecars(dense: &BinaryJoltWitness) -> (DeviceSidecars, Vec<u64>) {
    match dense.trace() {
        WitnessTraceRef::Narrow(trace_ref) => extract_device_sidecars_typed(dense, trace_ref),
        WitnessTraceRef::Wide(trace_ref) => extract_device_sidecars_typed(dense, trace_ref),
    }
}

fn encode_calls(calls: &[PortCycle]) -> (Vec<DevicePortCall>, Vec<u64>, Vec<u64>) {
    let mut port_calls = Vec::with_capacity(calls.len());
    let mut port_pre_words = Vec::new();
    let mut post_words = Vec::new();
    for entry in calls {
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
            pad: [0; 5],
        });
    }

    (port_calls, port_pre_words, post_words)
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

    let (port_calls, port_pre_words, post_words) = encode_calls(&dense.port_calls);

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
            m_ops: DeviceMRecords::Retained(m_ops),
            resident_bigint_counts: Default::default(),
            resident_keccak_counts: None,
            port_calls,
            port_pre_words: port_pre_words.into(),
            straddles: DeviceCrossings::Retained(straddles),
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
///
/// When `descriptor.has_bigint_records()` is set, also checks that omitting or
/// mismatching `DeviceBigintClaim` fails closed before passing the matching claim.
fn render_and_verify_band_jobs(
    expected: &Arc<[BitsRow]>,
    device_family: &FamilyWitness,
    descriptor: &FamilyDescriptor,
    exec_id: Option<DeviceExecId>,
) -> Arc<[BitsRow]> {
    let bigint_claim = if descriptor.has_bigint_records() {
        let placement = descriptor.bigint_placement().unwrap();
        assert!(
            device_family.band_jobs(descriptor, None).is_err(),
            "device family with Xbigint placement must reject missing scatter claim"
        );
        let id = exec_id.unwrap();
        let mut wrong_counts = *placement.counts();
        wrong_counts[0] = wrong_counts[0].wrapping_add(1);
        assert!(
            device_family
                .band_jobs(descriptor, Some(&DeviceBigintClaim::new(id, wrong_counts)))
                .is_err(),
            "device family must reject mismatched Xbigint counts claim"
        );
        let wrong_id = DeviceExecId {
            plan_token: id.plan_token.wrapping_add(1),
            ..id
        };
        assert!(
            device_family
                .band_jobs(
                    descriptor,
                    Some(&DeviceBigintClaim::new(wrong_id, *placement.counts())),
                )
                .is_err(),
            "device family must reject mismatched Xbigint exec_id claim"
        );
        Some(DeviceBigintClaim::new(id, *placement.counts()))
    } else {
        None
    };
    let mut rows = expected.to_vec();
    let jobs = device_family
        .band_jobs(descriptor, bigint_claim.as_ref())
        .unwrap();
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

struct TestResidentSnapshot(Snapshot);

impl ResidentSnapshot for TestResidentSnapshot {
    fn identity(&self) -> SnapshotIdentity {
        self.0.identity()
    }

    fn prove_certificate(
        self: Box<Self>,
        context: &SnapshotContext,
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, ChunkingError> {
        Ok(self.0.prove_certificate(context, out, input, seals)?)
    }
}

struct TestSnapshotProvider;

impl ContinuationSnapshots for TestSnapshotProvider {
    fn commit(
        &self,
        image: &[u64],
        used_words: usize,
    ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
        Ok(Box::new(TestResidentSnapshot(Snapshot::commit_extent(
            image, used_words,
        )?)))
    }

    fn columns(
        &self,
        _: SnapshotIdentity,
        _: &[F128],
    ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
        Ok(None)
    }

    fn columns_for_cut(
        &self,
        _: u32,
        _: SnapshotSlotSide,
        _: SnapshotIdentity,
        _: &[F128],
    ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
        Ok(None)
    }
}

struct TestSnapshotBackend(TestSnapshotProvider);

impl ProvingBackend for TestSnapshotBackend {
    type Sink = ClearSends;
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;

    fn hooks(&self) -> BackendHooks<'_> {
        BackendHooks {
            snapshots: Some(&self.0),
            ..BackendHooks::default()
        }
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        CpuBackend.commit_trace(input, transcript)
    }

    fn open_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: S::DispatchState,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Output,
        sends: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError> {
        CpuBackend.open_trace(setup, oracle, request, transcript, wire, sends)
    }
}

// keep: (a) A mask-63 multi-chunk continuation built from DeviceSidecars via prepare_device_planned matches dense statements, admissions, and BandJob strips bit-for-bit.
#[test]
fn device_only_mask63_sidecars_and_band_jobs_match_dense_witness() {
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

    let mut dense_chunks = Vec::new();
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
                let sidecars = extract_device_sidecars(&witness);
                let proven = dense_sealer.prove_assembled(assembled, None)?.finish()?;
                dense_chunks.push((proven.chunk.statement, committed_rows, sidecars));
                Ok(true)
            },
        )
        .unwrap();
    assert!(
        dense_chunks.len() >= 2,
        "expected >= 2 chunks (continuation cut), got {}",
        dense_chunks.len()
    );

    let mut dense_iter = dense_chunks.into_iter();
    let snap_backend = TestSnapshotBackend(TestSnapshotProvider);
    let (device_builder, _) = ChunkBuilder::new(&prep, &statement, trace_exp, None, &params)
        .unwrap()
        .admitting()
        .with_ram_exponent(12)
        .unwrap()
        .into_prover_with_backend(&cpu_backend, &snap_backend)
        .unwrap()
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
                let (dense_stmt, expected_rows, (sidecars, post_words)) =
                    dense_iter.next().unwrap();
                let mut resident = sidecars.clone();
                let post = post_words.clone();
                let staged = assembler.prepare_device_planned(device_plan, || {})?;
                assert_eq!(staged.committed_rows(), expected_rows.len());
                let exec_id = DeviceExecId {
                    plan_token: staged.plan_token(),
                    cut: staged.cut_index(),
                    program: staged.program_digest(),
                    arena_generation: 1,
                };
                let assembled = staged.finish(
                    &prep,
                    DeviceChunkOutput {
                        exec_id,
                        sidecars,
                        post_words,
                        resident_bigint: None,
                    },
                )?;
                assert_eq!(assembled.witness().exec_id(), Some(exec_id));
                assert_eq!(assembled.statement(), &dense_stmt);
                let checked = assembled
                    .admission()
                    .unwrap()
                    .checked_device(&prep, assembled.statement(), assembled.witness(), false)
                    .unwrap();
                if let Some(placement) = checked
                    .families()
                    .integer_placement()
                    .filter(|p| p.live() > 0)
                {
                    let mut counts = [0_u64; MOpcode::ALL.len()];
                    for op in resident.m_ops.retained().unwrap() {
                        counts[usize::from(op.opcode)] += 1;
                    }
                    assert_eq!(&counts, placement.counts());
                    resident.m_ops = DeviceMRecords::Resident(counts);
                    let family = FamilyWitness::from_device_sidecars(
                        checked.families(),
                        &resident,
                        &post,
                        None,
                    )
                    .unwrap()
                    .unwrap();
                    assert!(family.host_integer_records().is_none());
                    assert_eq!(family.resident_integer(), Some(&resident.m_ops));
                    counts[0] += 1;
                    resident.m_ops = DeviceMRecords::Resident(counts);
                    assert!(FamilyWitness::from_device_sidecars(
                        checked.families(),
                        &resident,
                        &post,
                        None
                    )
                    .is_err());
                }
                let _ = render_and_verify_band_jobs(
                    &expected_rows,
                    assembled.family_witness().unwrap(),
                    checked.families(),
                    Some(exec_id),
                );
                Ok(true)
            },
        )
        .unwrap();
    assert!(dense_iter.next().is_none());
}

// keep: (b) A mask-63 cut with zero M operations and a live Keccak call builds FamilyWitness and band_jobs cleanly without missing BitZ records.
#[test]
fn device_only_mask63_zero_m_with_live_keccak_builds_band_jobs() {
    let config = RV64IM_ALL_XBIGINT;
    let row = rows::fixture(config, 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    };
    let words = [
        asm::auipc(20, 1),
        asm::addi(10, 20, 0),
        asm::addi(11, 20, 64),
        asm::addi(12, 20, 128),
        KeccakCall::Sha3_256_64.word(),
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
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
    let trace_inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), mem_layout);
    let params = prep.registered_parameters().unwrap();
    let trace_exp = TraceExponent::literal::<5>();
    let cpu_backend = BinaryJoltBackend::optimized();

    let mut dense_chunk = None;
    let (dense_builder, _) = ChunkBuilder::new(&prep, &statement, trace_exp, None, &params)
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
                let sidecars = extract_device_sidecars(assembled.witness());
                assert_eq!(sidecars.0.m_ops.retained().unwrap().len(), 0);
                assert_eq!(sidecars.0.port_calls.len(), 1);
                dense_chunk = Some((
                    assembled.statement().clone(),
                    Arc::clone(assembled.committed_bits()),
                    sidecars,
                ));
                Ok(true)
            },
        )
        .unwrap();
    let (dense_stmt, expected_rows, (sidecars, post_words)) = dense_chunk.unwrap();

    let snap_backend = TestSnapshotBackend(TestSnapshotProvider);
    let (device_builder, _) = ChunkBuilder::new(&prep, &statement, trace_exp, None, &params)
        .unwrap()
        .admitting()
        .with_ram_exponent(12)
        .unwrap()
        .into_prover_with_backend(&cpu_backend, &snap_backend)
        .unwrap()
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
                let staged =
                    assembler.prepare_device_planned(plan.into_device_segments(), || {})?;
                let exec_id = DeviceExecId {
                    plan_token: staged.plan_token(),
                    cut: staged.cut_index(),
                    program: staged.program_digest(),
                    arena_generation: 1,
                };
                let assembled = staged.finish(
                    &prep,
                    DeviceChunkOutput {
                        exec_id,
                        sidecars: sidecars.clone(),
                        post_words: post_words.clone(),
                        resident_bigint: None,
                    },
                )?;
                assert_eq!(assembled.statement(), &dense_stmt);
                let family = assembled.family_witness().unwrap();
                assert!(family.host_integer_records().unwrap().is_empty());
                let checked = assembled
                    .admission()
                    .unwrap()
                    .checked_device(&prep, assembled.statement(), assembled.witness(), false)
                    .unwrap();
                let _ = render_and_verify_band_jobs(
                    &expected_rows,
                    family,
                    checked.families(),
                    Some(exec_id),
                );
                Ok(true)
            },
        )
        .unwrap();
}

// keep: (e) Device chunk assembly rejects missing snapshot providers on outgoing boundaries and mismatched execution identities on finish.
#[test]
fn device_only_rejects_missing_snapshot_provider_and_bad_exec_id() {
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

    // 1. Outgoing boundary cut without ContinuationSnapshots must fail closed.
    let (no_snap_builder, _) = ChunkBuilder::new(&prep, &statement, trace_exp, None, &params)
        .unwrap()
        .admitting()
        .with_ram_exponent(12)
        .unwrap()
        .into_prover(&cpu_backend)
        .into_parts();
    let err = no_snap_builder
        .plan_execution(
            |domains, ram_image| {
                tracer
                    .start_scout_with_ram(&source, trace_inputs.clone(), domains, Some(ram_image))
                    .map_err(ChunkingError::from)
            },
            |_| Ok(()),
            |assembler, plan| {
                let _ = assembler.prepare_device_planned(plan.into_device_segments(), || {})?;
                Ok(false)
            },
        )
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            ChunkingError::Prover(BinaryJoltProverError::Verifier(
                BinaryJoltVerifierError::Descriptor(DomainError::Context(_))
            ))
        ),
        "expected snapshot-provider refusal, got {err:?}"
    );

    // 2. Mismatched execution identity on StagedDeviceChunk::finish must fail closed.
    let snap_backend = TestSnapshotBackend(TestSnapshotProvider);
    let (id_builder, _) = ChunkBuilder::new(&prep, &statement, trace_exp, None, &params)
        .unwrap()
        .admitting()
        .with_ram_exponent(12)
        .unwrap()
        .into_prover_with_backend(&cpu_backend, &snap_backend)
        .unwrap()
        .into_parts();
    let err = id_builder
        .plan_execution(
            |domains, ram_image| {
                tracer
                    .start_scout_with_ram(&source, trace_inputs.clone(), domains, Some(ram_image))
                    .map_err(ChunkingError::from)
            },
            |_| Ok(()),
            |assembler, plan| {
                let staged =
                    assembler.prepare_device_planned(plan.into_device_segments(), || {})?;
                let bad_id = DeviceExecId {
                    plan_token: staged.plan_token().wrapping_add(1),
                    cut: staged.cut_index(),
                    program: staged.program_digest(),
                    arena_generation: 1,
                };
                let _ = staged.finish(
                    &prep,
                    DeviceChunkOutput {
                        exec_id: bad_id,
                        sidecars: DeviceSidecars::default(),
                        post_words: Vec::new(),
                        resident_bigint: None,
                    },
                )?;
                Ok(false)
            },
        )
        .err()
        .unwrap();
    assert!(
        matches!(err, ChunkingError::Dimension),
        "expected Dimension refusal on mismatched exec_id, got {err:?}"
    );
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

    fn transcript_parameter_set(_params: &Self::TraceParameters) -> u8 {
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
        exec_id: None,
    })
    .unwrap();
    (prep, statement, witness)
}

// keep: (e) Zero-knowledge descriptors are rejected fail-closed at device witness admission.
#[test]
fn device_only_rejects_zero_knowledge() {
    let (prep, statement, witness) = minimal_device_fixture::<ZkTestBits>(Configuration::RV64I);
    let err = WitnessAdmission::admit_device_chunk(&prep, &statement, &witness, None)
        .err()
        .unwrap();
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

// keep: (c) parallel device sidecar builders match serial references across partition boundaries and reject collisions/misordering
#[test]
fn parallel_device_sidecar_builders_match_serial_and_reject_invalid() {
    use crate::continuation::port_events::port_word_events;
    use crate::error::PrecompileReplayError;
    use crate::family::{decode_device_sidecars, DeviceRecords};
    use crate::integer::IntegerRecords;
    use crate::plane::{build_device_ram_ports, PrecompileCycles};
    use crate::stages::link::ports::straddle::{straddle_counts, StraddleEvents};
    use binary_jolt_arith::records::KeccakRecord;
    use binary_jolt_isa::{PortCall, PortWords};
    use binary_jolt_kernels::memory::ports::{RamPortError, RamPortId, RamPortWord};
    use binary_jolt_kernels::memory::RamPortEvents;
    use binary_jolt_verifier::stages::memory::read::RamPortPlan;
    use common::jolt_device::MemoryLayout;
    use std::collections::BTreeMap;

    let io = MemoryLayout::new(&MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    });
    let cycles = 1_usize << 15;
    let ram_words = 1_usize << 14;
    let heap_base = RAM_START_ADDRESS + 0x1000;
    let bigint_call = PortCall::Bigint(BigintFlavour::from_slot(0, false).unwrap());
    let keccak_call = PortCall::Keccak(KeccakCall::Sha3_256_64);

    let make_port_cycle = |cycle: usize, call: PortCall, base: u64| -> PortCycle {
        let mut addr = base;
        let ports = call
            .ports()
            .map(|abi| {
                let first_address = addr;
                addr += (abi.words as u64) * 8;
                PortWords {
                    first_address,
                    pre_words: vec![cycle as u64; abi.words],
                    xor_deltas: abi.access.writes().then(|| vec![0x55; abi.words]),
                }
            })
            .collect();
        PortCycle { cycle, call, ports }
    };

    // 4,500 calls + 4,500 straddles cross both the port and family scan boundaries (4,096).
    let n = 4_500_usize;
    let port_calls: Vec<PortCycle> = (0..n)
        .map(|i| {
            let call = if i % 2 == 0 { bigint_call } else { keccak_call };
            make_port_cycle(4 * i + 1, call, heap_base)
        })
        .collect();
    let straddles: Vec<DeviceStraddle> = (0..n)
        .map(|i| {
            let is_store = i % 2 == 1;
            DeviceStraddle {
                ram_index: 64,
                rd_pre: i as u64,
                inc: 1,
                pre: [10, 20],
                delta: if is_store { [3, 5] } else { [0, 0] },
                cycle: (4 * i + 2) as u32,
                kind_code: if is_store { 9 } else { 1 },
                offset: 7,
                _pad: [0; 2],
            }
        })
        .collect();

    let compact = |calls: &[PortCycle]| {
        let (port_calls, port_pre_words, post) = encode_calls(calls);
        let sidecars = DeviceSidecars {
            port_calls,
            port_pre_words: port_pre_words.into(),
            ..DeviceSidecars::default()
        };
        let records = DeviceRecords::new(sidecars, post, cycles).unwrap();
        assert_eq!(records.decoded(), calls);
        records
    };
    // Refill each ABI with different inputs and reject a stale writer on reuse.
    let mut hashes = Vec::new();
    for flavour in KeccakCall::ALL.into_iter().cycle().take(8) {
        let mut call = make_port_cycle(hashes.len(), PortCall::Keccak(flavour), heap_base);
        let output = KeccakRecord::port_output(flavour, &call.ports);
        for port in &mut call.ports {
            if let Some(deltas) = &mut port.xor_deltas {
                for ((delta, old), new) in deltas.iter_mut().zip(&port.pre_words).zip(output) {
                    *delta = old ^ new;
                }
            }
        }
        hashes.push(call);
    }
    let decoded = decode_device_sidecars(cycles, false, &compact(&hashes)).unwrap();
    assert!(decoded.integer.is_none());
    assert!(decoded.calls.bigint_counts.iter().all(|&n| n == 0));
    let mut mixed = hashes.clone();
    mixed.push(make_port_cycle(hashes.len(), bigint_call, heap_base));
    let all = compact(&mixed);
    let dense = decode_device_sidecars(cycles, false, &all).unwrap();
    let mut sparse = (*compact(&hashes).sidecars).clone();
    sparse.resident_bigint_counts = dense.calls.bigint_counts.map(|n| n as u32);
    let mut duplicate = (*all.sidecars).clone();
    duplicate.resident_bigint_counts = sparse.resident_bigint_counts;
    assert!(DeviceRecords::new(duplicate, (*all.post).clone(), cycles).is_err());
    let counts = dense.calls.counts().keccak.map(|n| n as u32);
    sparse.resident_keccak_counts = Some(counts);
    let mut resident = DeviceRecords::new(sparse, (*all.post).clone(), cycles).unwrap();
    let live = decode_device_sidecars(cycles, false, &resident).unwrap();
    assert_eq!(live.calls.counts(), dense.calls.counts());
    assert_eq!(live.calls.bigint_counts, dense.calls.bigint_counts);
    assert_eq!(resident.decoded(), hashes);
    Arc::make_mut(&mut resident.sidecars).resident_keccak_counts = Some([counts[0] + 1, counts[1]]);
    assert!(decode_device_sidecars(cycles, false, &resident).is_err());

    hashes[7].ports[2].xor_deltas.as_mut().unwrap()[0] ^= 1;
    assert!(decode_device_sidecars(cycles, false, &compact(&hashes)).is_err());

    let indexed = |calls: &[PortCycle], crossings: &[DeviceStraddle]| {
        let mut records = compact(calls);
        Arc::make_mut(&mut records.sidecars).straddles =
            DeviceCrossings::Retained(crossings.to_vec());
        build_device_ram_ports(cycles, ram_words, &io, &Arc::new(records))
    };
    let par_ports = indexed(&port_calls, &straddles).unwrap();
    let mut ordinals = BTreeMap::<usize, usize>::new();
    let mut serial_events = Vec::new();
    for i in 0..n {
        let call = &port_calls[i];
        let family = RamPortPlan::family(call.call);
        let rec = *ordinals.entry(family).or_default();
        *ordinals.get_mut(&family).unwrap() = rec + 1;
        for (port, words) in call.ports.iter().enumerate() {
            let base = io.remapped_word_address(words.first_address).unwrap() as usize;
            serial_events
                .extend(port_word_events(family, rec, port, base, words).map(|w| (call.cycle, w)));
        }
        let st = &straddles[i];
        let is_store = st.kind_code >= 9;
        let family = if is_store {
            StraddleFamily::StraddleStore.ram_port_id()
        } else {
            StraddleFamily::StraddleLoad.ram_port_id()
        };
        let rec = *ordinals.entry(family).or_default();
        *ordinals.get_mut(&family).unwrap() = rec + 1;
        for lane in 0..2 {
            let access = if is_store {
                RamPortAccess::Write {
                    old: Some(st.pre[lane]),
                    delta: st.delta[lane],
                }
            } else {
                RamPortAccess::Read {
                    old: Some(st.pre[lane]),
                }
            };
            serial_events.push((
                st.cycle as usize,
                RamPortWord {
                    id: RamPortId {
                        family,
                        record: rec,
                        port: 0,
                        lane,
                    },
                    address: st.ram_index as usize + lane,
                    access,
                },
            ));
        }
    }
    let ser_ports = RamPortEvents::new(cycles, ram_words, serial_events).unwrap();
    assert_eq!(par_ports.record_count(), ser_ports.record_count());
    assert_eq!(par_ports.word_count(), ser_ports.word_count());
    let mut cursor = par_ports.group_cursor(0);
    for ((row, group), (cycle, words)) in par_ports.groups().zip(ser_ports.records()) {
        assert_eq!(row, cycle);
        assert!(group.words().eq(words.iter().copied()));
        assert!(cursor(row).words().eq(words.iter().copied()));
        assert!(par_ports.group_at(row).words().eq(words.iter().copied()));
        assert!(group
            .port_ids()
            .eq(words.iter().filter(|w| w.id.lane == 0).map(|w| w.id)));
        if group.runs().unwrap().iter().all(|r| r.values.width() != 2) {
            assert!(group
                .call_deltas()
                .eq(words.iter().filter_map(|w| w.access.delta())));
        }
    }
    for (a, b) in par_ports.records().zip(ser_ports.records()) {
        assert_eq!(a, b);
    }

    // Same-cycle colliding straddle store and port write must be rejected with Writers.
    let colliding_call = make_port_cycle(10, bigint_call, heap_base);
    let write_addr = colliding_call
        .ports
        .iter()
        .find(|p| p.xor_deltas.is_some())
        .unwrap()
        .first_address;
    let write_ram_idx = io.remapped_word_address(write_addr).unwrap();
    let colliding_straddle = DeviceStraddle {
        ram_index: write_ram_idx,
        rd_pre: 0,
        inc: 0,
        pre: [1, 2],
        delta: [7, 8],
        cycle: 10,
        kind_code: 9,
        offset: 7,
        _pad: [0; 2],
    };
    let read = DeviceStraddle {
        kind_code: 1,
        delta: [0; 2],
        ..colliding_straddle
    };
    let shared = indexed(std::slice::from_ref(&colliding_call), &[read]).unwrap();
    let width = colliding_call
        .ports
        .iter()
        .map(|p| p.pre_words.len())
        .sum::<usize>()
        + 2;
    assert_eq!((shared.record_count(), shared.word_count()), (1, width));
    assert_eq!(shared.group_at(10).words().count(), width);
    assert_eq!(shared.group_at(9).words().count(), 0);
    let mut cursor = shared.group_cursor(10);
    assert!(cursor(10).words().eq(shared.at(10).iter().copied()));
    assert_eq!(shared.record_at(0).unwrap().0, 10);
    assert!(shared.record_at(1).is_none());
    assert!(indexed(
        &[],
        &[DeviceStraddle {
            ram_index: ram_words as u64 - 1,
            ..read
        }]
    )
    .is_err());
    assert!(indexed(&[], &[read, read]).is_err());
    let collision_err = indexed(&[colliding_call], &[colliding_straddle]).unwrap_err();
    assert!(
        matches!(
            collision_err,
            BinaryJoltProverError::RamPort(RamPortError::Writers { cycle: 10, .. })
        ),
        "expected RamPortError::Writers on same-cycle collision, got {collision_err:?}"
    );

    // Parallel StraddleEvents across > 4,096 records preserves exact counts and rejects bad load delta.
    let par_straddles = StraddleEvents::from_device_sidecars(&straddles, cycles).unwrap();
    let counts = straddle_counts(&par_straddles);
    assert_eq!(counts.iter().sum::<u64>(), n as u64);
    let mut bad_straddle = straddles[0];
    bad_straddle.delta = [1, 0];
    assert!(StraddleEvents::from_device_sidecars(&[bad_straddle], cycles).is_err());

    // Parallel IntegerRecords::from_device_m_ops across > 1,024 records matches IntegerRecords::new.
    let m_ops: Vec<DeviceMOp> = (0..2_500_usize)
        .map(|i| DeviceMOp {
            advice: (i as u64).wrapping_mul(13),
            cycle: (4 * i) as u32,
            bc_idx: 0,
            opcode: (i % MOpcode::ALL.len()) as u8,
            _pad: [0; 7],
        })
        .collect();
    let tuples: Vec<_> = m_ops
        .iter()
        .map(|op| {
            (
                u64::from(op.cycle),
                MOpcode::ALL[usize::from(op.opcode)],
                op.advice,
            )
        })
        .collect();
    assert_eq!(
        IntegerRecords::from_device_m_ops(&m_ops, cycles).unwrap(),
        IntegerRecords::new(&tuples).unwrap()
    );
    let mut bad_m = m_ops[..2].to_vec();
    bad_m[1].cycle = bad_m[0].cycle;
    assert!(IntegerRecords::from_device_m_ops(&bad_m, cycles).is_err());

    // Cross-stream collisions must fail before any host reader requests the ordered union.
    let binary_ops = vec![DeviceBinaryOp {
        cycle: 3,
        kind: 0,
        flavour: 0,
        ..Default::default()
    }];
    let dev_ports: Vec<DevicePortCall> = (0..10_u32)
        .map(|i| DevicePortCall {
            cycle: 4 * i + 1,
            advice_code: bigint_call.advice_code() as u16,
            ..Default::default()
        })
        .collect();
    let mut sidecars = Arc::new(DeviceSidecars {
        m_ops: DeviceMRecords::Retained(m_ops[..10].to_vec()),
        port_calls: dev_ports,
        binary_ops,
        ..Default::default()
    });
    let precompiles = PrecompileCycles::from_device_sidecars(cycles, &sidecars).unwrap();
    let mut expected_advice: Vec<usize> = sidecars
        .m_ops
        .retained()
        .unwrap()
        .iter()
        .map(|op| op.cycle as usize)
        .chain(sidecars.binary_ops.iter().map(|op| op.cycle as usize))
        .chain(sidecars.port_calls.iter().map(|c| c.cycle as usize))
        .collect();
    expected_advice.sort_unstable();
    assert_eq!(precompiles.advice(), expected_advice.as_slice());

    for bad_cycle in [0, 1, 36, 37] {
        let mut bad = Arc::clone(&sidecars);
        Arc::make_mut(&mut bad).binary_ops[0].cycle = bad_cycle;
        assert!(matches!(
            PrecompileCycles::from_device_sidecars(cycles, &bad),
            Err(PrecompileReplayError::Order { .. })
        ));
    }
    let mut overlap = Arc::clone(&sidecars);
    Arc::make_mut(&mut overlap).port_calls[9].cycle = 36;
    assert!(matches!(
        PrecompileCycles::from_device_sidecars(cycles, &overlap),
        Err(PrecompileReplayError::Order { .. })
    ));
    let mut unordered = m_ops[..10].to_vec();
    unordered.swap(8, 9);
    Arc::make_mut(&mut sidecars).m_ops = DeviceMRecords::Retained(unordered);
    assert!(matches!(
        PrecompileCycles::from_device_sidecars(cycles, &sidecars),
        Err(PrecompileReplayError::Order { .. })
    ));
}
