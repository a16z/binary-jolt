#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::ptr;

use binary_jolt_arith::{BitsRow, Configuration};
#[cfg(feature = "test-utils")]
use binary_jolt_arith::{KeccakCall, TraceExponent};
#[cfg(feature = "test-utils")]
use binary_jolt_isa::DecodeMode;
#[cfg(feature = "test-utils")]
use binary_jolt_prover::continuation::{scout_elf_chunks, AssembledChunk};
use binary_jolt_prover::plane::{BinaryJoltWitness, TraceRef, WitnessTraceRef};
#[cfg(feature = "test-utils")]
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::state::BinaryProofState;
#[cfg(feature = "test-utils")]
use binary_jolt_prover::test_programs::asm;
use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program, PROGRAMS};
#[cfg(feature = "test-utils")]
use binary_jolt_trace::preprocess_with_configuration;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::admission::{
    descriptor::{rows, ContinuationScope, RegistrationDescriptor, ZBC_SLOT},
    Admission, DescriptorPolicy,
};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::program::MachineConfig;
use binary_jolt_verifier::program::ProgramMode;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::whir::WhirBits;
#[cfg(feature = "test-utils")]
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
#[cfg(feature = "test-utils")]
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::*;
use crate::device::{whir, Shape};
use crate::CudaBackend;

fn fixture(program: Program, configuration: Configuration, log_t: u8) -> BinaryJoltWitness {
    let mode = ProgramMode::Committed;
    let words = program.words();
    let (_, _, witness, _) =
        program_words_fixture_with_facts::<WhirBits>(program, log_t, words, 3, mode, configuration);
    witness
}

fn narrow(witness: &BinaryJoltWitness) -> TraceRef<'_, u64> {
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => trace,
        WitnessTraceRef::Wide(_) => unreachable!("every fixture layout fits 64-bit digits"),
    }
}

struct Truth {
    words: Vec<[u64; MAX_WORDS]>,
    index: Vec<u32>,
}

impl Truth {
    fn of(witness: &BinaryJoltWitness) -> Self {
        let trace = narrow(witness);
        let state = BinaryProofState::for_witness(trace).unwrap();
        let reader = state.cycle_reader(trace.plane_view()).unwrap();
        let rows = witness.bytecode().rows();
        let (words, index) = (0..witness.cycle_count())
            .map(|cycle| {
                let parts = reader.parts(cycle).unwrap();
                let base = parts.base;
                let index = rows
                    .iter()
                    .position(|row| ptr::eq(row, parts.fetched))
                    .unwrap();
                let words = [
                    base.rs1_value,
                    base.rs2_value,
                    base.rd_pre_value,
                    base.ram_read_value,
                    base.next_pc,
                    parts.sources.inc,
                    base.prev_address,
                    base.prev_ft2,
                ];
                (words, index as u32)
            })
            .unzip();
        Self { words, index }
    }

    fn get(&self, cycle: usize) -> Option<[u64; MAX_WORDS]> {
        self.words.get(cycle).copied()
    }
}

fn shape_with(witness: &BinaryJoltWitness, rows: usize, capacity: ExpandCapacity) -> Shape {
    let cycles = witness.cycle_count();
    let mut shape = Shape::new(cycles.ilog2(), (rows / cycles) as u32, Vec::new());
    shape.expand(capacity).unwrap();
    shape
}

fn shape_for(witness: &BinaryJoltWitness, capacity: ExpandCapacity) -> Shape {
    shape_with(witness, witness.bits().len(), capacity)
}

fn ample(witness: &BinaryJoltWitness) -> ExpandCapacity {
    ExpandCapacity {
        zicclsm: witness.layout().configuration().zicclsm(),
        bytecode_rows: witness.bytecode().rows().len(),
        tape: witness.cycle_count(),
        patches: witness.cycle_count() * MAX_WORDS,
    }
}

fn mask_63() -> Configuration {
    Configuration::from_mask(63).unwrap()
}

#[cfg(feature = "test-utils")]
const FMUL128_X8_X9: u32 = 0xc041_040b;

#[cfg(feature = "test-utils")]
const fn r_type_m(funct3: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
    (0x01 << 25)
        | ((rs2 as u32) << 20)
        | ((rs1 as u32) << 15)
        | (funct3 << 12)
        | ((rd as u32) << 7)
        | 0x33
}

#[cfg(feature = "test-utils")]
const fn clmul(rd: u8, rs1: u8, rs2: u8) -> u32 {
    (0x05 << 25)
        | ((rs2 as u32) << 20)
        | ((rs1 as u32) << 15)
        | (1 << 12)
        | ((rd as u32) << 7)
        | 0x33
}

#[cfg(feature = "test-utils")]
fn push_u32_const(words: &mut Vec<u32>, rd: u8, value: u64) {
    assert!(value <= u64::from(u32::MAX));
    let top = ((value >> 21) & 0x7ff) as i32;
    let mid = ((value >> 10) & 0x7ff) as i32;
    let bot = (value & 0x3ff) as i32;
    words.push(asm::addi(rd, 0, top));
    words.push(asm::slli(rd, rd, 11));
    words.push(asm::ori(rd, rd, mid));
    words.push(asm::slli(rd, rd, 10));
    words.push(asm::ori(rd, rd, bot));
}

#[cfg(feature = "test-utils")]
fn scout_words_with_row(
    words: &[u32],
    memory: MemoryConfig,
    row: &RegistrationDescriptor,
    log_t: u8,
) -> Vec<AssembledChunk> {
    let configuration = row.fields().configuration;
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
    let mem_cfg = program.memory_config;
    let bytecode = program.bytecode.with_continuations().unwrap();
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
        device: JoltDevice::new(&mem_cfg),
    };
    let trace = TraceExponent::try_from(u64::from(log_t)).unwrap();
    scout_elf_chunks(&prep, &statement, elf, mem_cfg, trace, None).unwrap()
}

#[cfg(feature = "test-utils")]
fn scout_words(
    words: &[u32],
    memory: MemoryConfig,
    configuration: Configuration,
    log_t: u8,
) -> Vec<AssembledChunk> {
    let row = rows::fixture_for_scope(
        configuration,
        ProgramMode::Committed,
        ContinuationScope::TestChunks,
    )
    .unwrap();
    scout_words_with_row(words, memory, &row, log_t)
}

#[cfg(feature = "test-utils")]
fn scout_edge_and_suffix_chunks() -> Vec<AssembledChunk> {
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 1 << 16,
        program_size: Some(4096),
    };
    let mem_layout = MemoryLayout::try_new(&memory).unwrap();
    assert_eq!(mem_layout.get_lowest_address(), mem_layout.output_start);
    let mut words = Vec::new();
    push_u32_const(&mut words, 6, mem_layout.output_start);
    words.push(asm::addi(14, 0, 0x555));
    words.extend([
        asm::addi(2, 0, 0x321),
        asm::addi(3, 0, 0x654),
        asm::addi(4, 0, 0x777),
        asm::addi(5, 0, 0x555),
        asm::addi(9, 0, 0x111),
        asm::addi(11, 0, 0x222),
        asm::addi(12, 0, 0x333),
        asm::sd(6, 11, 0),
        asm::ld(13, 6, 0),
        asm::addi(21, 0, 503),
        asm::addi(21, 21, -1),
        asm::bne(21, 0, -4),
        asm::addi(0, 0, 0),
        asm::sd(6, 12, 0),
        asm::addi(0, 0, 0),
        FMUL128_X8_X9,
        asm::addi(16, 9, 3),
        asm::addi(21, 0, 510),
        asm::addi(21, 21, -1),
        asm::bne(21, 0, -4),
        asm::addi(19, 14, 1),
        asm::addi(17, 9, 1),
        asm::addi(3, 3, 7),
        FMUL128_X8_X9,
        asm::addi(18, 9, 2),
        asm::addi(21, 0, 1050),
        asm::addi(21, 21, -1),
        asm::bne(21, 0, -4),
        asm::jolt_success(),
    ]);
    scout_words(&words, memory, mask_63(), 12)
}

#[cfg(feature = "test-utils")]
fn scout_growth_chunk() -> AssembledChunk {
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 1 << 17,
        program_size: None,
    };
    let words = vec![
        asm::auipc(10, 8),
        asm::addi(3, 0, 0x321),
        asm::addi(4, 0, 0x17),
        asm::addi(21, 0, 100),
        r_type_m(0, 5, 3, 4),
        r_type_m(5, 6, 5, 4),
        r_type_m(7, 7, 5, 4),
        KeccakCall::KeccakF.word(),
        asm::addi(3, 3, 1),
        asm::addi(21, 21, -1),
        asm::bne(21, 0, -24),
        asm::jolt_success(),
    ];
    let mut chunks = scout_words(&words, memory, mask_63(), 10);
    assert_eq!(chunks.len(), 1);
    chunks.remove(0)
}

#[cfg(feature = "test-utils")]
fn scout_cross_task_chunk() -> (AssembledChunk, usize) {
    let base = rows::fixture_for_scope(
        mask_63(),
        ProgramMode::Committed,
        ContinuationScope::TestChunks,
    )
    .unwrap();
    let mut fields = base.fields().clone();
    let mut narrowed = 0_usize;
    for domain in &mut fields.record_domains {
        if domain.key.component_slot == ZBC_SLOT {
            domain.present_log_rows = 1;
            domain.key_log_rows_max = 0;
            domain.max_real_records = 1;
            narrowed += 1;
        }
    }
    assert!(narrowed > 0, "expected Zbc domains in mask_63 descriptor");
    let row = RegistrationDescriptor::new(fields).unwrap();

    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 1 << 16,
        program_size: Some(4096),
    };
    let mem_layout = MemoryLayout::try_new(&memory).unwrap();
    assert_eq!(mem_layout.get_lowest_address(), mem_layout.output_start);
    let mut words = Vec::new();
    push_u32_const(&mut words, 6, mem_layout.output_start);
    words.extend([
        asm::addi(2, 0, 0x321),
        asm::addi(3, 0, 0x654),
        asm::addi(4, 0, 0x777),
        asm::addi(5, 0, 0x555),
        asm::addi(9, 0, 0x111),
        asm::addi(11, 0, 0x222),
        asm::addi(12, 0, 0x333),
        asm::sd(6, 11, 0),
        asm::ld(13, 6, 0),
        asm::addi(21, 0, 242),
        asm::addi(21, 21, -1),
        asm::bne(21, 0, -4),
        asm::addi(0, 0, 0),
        clmul(15, 2, 3),
        clmul(15, 2, 3),
    ]);
    push_u32_const(&mut words, 21, 32_513);
    words.extend([
        asm::addi(21, 21, -1),
        asm::bne(21, 0, -4),
        asm::addi(17, 9, 1),
        FMUL128_X8_X9,
        asm::sd(6, 12, 0),
        asm::addi(18, 9, 2),
        asm::addi(21, 0, 260),
        asm::addi(21, 21, -1),
        asm::bne(21, 0, -4),
        asm::jolt_success(),
    ]);

    let mut chunks = scout_words_with_row(&words, memory, &row, 17);
    assert_eq!(chunks.len(), 2, "expected 2 chunks from Zbc cap=1 cut");
    let chunk1 = chunks.pop().unwrap();
    let chunk0 = chunks.pop().unwrap();
    let t_c = chunk0
        .statement()
        .continuation
        .as_ref()
        .unwrap()
        .t_c()
        .unwrap() as usize;
    assert!(
        t_c > 0 && t_c < SEGMENT,
        "expected mid-segment cut in global segment 0, got t_c={t_c}"
    );
    let split = 64 * SEGMENT - t_c;
    assert_ne!(
        split % SEGMENT,
        0,
        "expected task 1 to start inside a 1,024-cycle segment, got split={split}"
    );
    let admitted = chunk1
        .constant_tail()
        .unwrap_or(chunk1.witness().cycle_count());
    assert!(
        admitted > split,
        "expected chunk 1 task 1 rows past split={split}, got admitted={admitted}"
    );
    (chunk1, split)
}

#[cfg(feature = "test-utils")]
fn native_len(witness: &BinaryJoltWitness) -> usize {
    witness.cycle_count() << witness.layout().log_sheets()
}

fn device_expansion(
    witness: &BinaryJoltWitness,
    rows: &[BitsRow],
    truth: &Truth,
    use_suffix: bool,
) -> (Vec<Vec<u64>>, Vec<u32>) {
    let mut shape = shape_for(witness, ample(witness));
    let ram_trace = shape.declare_memory_trace().unwrap();
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let ctx = session.context();
    let offset = whir::rows_offset(&ctx.device().plan, rows.len()).unwrap();
    let claimed = whir::stage_rows(ctx, offset, rows.len(), rows.as_flattened()).unwrap();
    let trace = narrow(witness);
    let state = BinaryProofState::for_witness(trace).unwrap();
    let reader = state.cycle_reader(trace.plane_view()).unwrap();
    let suffix = use_suffix.then(|| {
        let start = (reader.constant_tail().unwrap() + 2).next_power_of_two();
        assert!(start < witness.cycle_count());
        let poison = vec![F128::from_raw(u128::MAX); witness.cycle_count() / 2];
        drop(DeviceTable::from_host(ctx, ram_trace, &poison).unwrap());
        ConstantSuffix {
            start,
            words: truth.get(start).unwrap(),
            index: truth.index[start],
        }
    });
    let source = ExpandSource {
        layout: witness.layout(),
        bytecode: witness.bytecode().rows(),
        rows,
        claim: claimed.share(),
        cycles: witness.cycle_count(),
        ram_trace: Some(ram_trace),
        truth: &reader,
        suffix,
    };
    let expanded = expand(ctx, shape.expand_layout().unwrap(), source, None)
        .unwrap()
        .unwrap();
    let packed = expanded.ram_trace().unwrap().table().to_host().unwrap();
    let packed = packed.iter().flat_map(|field| {
        let bits = field.to_raw();
        [bits as u64, (bits >> 64) as u64]
    });
    for (cycle, word) in packed.enumerate() {
        let parts = reader.parts(cycle).unwrap();
        assert_eq!(word & !(1 << 63), parts.sources.ram_index, "cycle {cycle}");
        assert_eq!(word >> 63 != 0, parts.variant.is_store(), "cycle {cycle}");
    }
    let words = expanded
        .words
        .iter()
        .map(|table| table.to_host().unwrap())
        .collect();
    (words, expanded.index.to_host().unwrap())
}

#[cfg(feature = "test-utils")]
fn device_expansion_scout_chunk(chunk: &AssembledChunk) -> (Vec<Vec<u64>>, Vec<u32>) {
    let witness = chunk.witness();
    let committed = chunk.committed_bits();
    let native = native_len(witness);
    let mut shape = shape_with(witness, committed.len(), ample(witness));
    let ram_trace = shape.declare_memory_trace().unwrap();
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let ctx = session.context();
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let origin = TraceOrigin::new(witness.layout(), code);
    let stream = Arc::new(StreamInputs::new(Arc::from(code), &origin));
    stream
        .install_scout_chunk(layout, ctx.device().plan.upload_bytes(), chunk)
        .unwrap();
    let prepared = stream.take_prepared(committed).unwrap().unwrap();
    let _owner = stream.bind_prebuilt(prepared);

    let offset = whir::rows_offset(&ctx.device().plan, committed.len()).unwrap();
    let claimed = whir::stage_rows(ctx, offset, committed.len(), committed.as_flattened()).unwrap();
    let trace = narrow(witness);
    let state = BinaryProofState::for_witness(trace).unwrap();
    let reader = state.cycle_reader(trace.plane_view()).unwrap();
    let pre = chunk.precomputed_expand_input().unwrap();
    if pre.suffix.is_some() {
        let poison = vec![F128::from_raw(u128::MAX); witness.cycle_count() / 2];
        drop(DeviceTable::from_host(ctx, ram_trace, &poison).unwrap());
    }
    let source = ExpandSource {
        layout: witness.layout(),
        bytecode: code,
        rows: &committed[..native],
        claim: claimed.share(),
        cycles: witness.cycle_count(),
        ram_trace: Some(ram_trace),
        truth: &reader,
        suffix: ConstantSuffix::of_reader(&reader, witness.cycle_count()),
    };
    let expanded = expand(ctx, layout, source, Some(&stream)).unwrap().unwrap();
    assert!(stream.prebuilt_empty(), "expected prepared scout input hit");
    assert_eq!(
        expanded.constant_suffix(),
        pre.suffix.map(|suffix| suffix.start)
    );
    let packed = expanded.ram_trace().unwrap().table().to_host().unwrap();
    let packed = packed.iter().flat_map(|field| {
        let bits = field.to_raw();
        [bits as u64, (bits >> 64) as u64]
    });
    for (cycle, word) in packed.enumerate() {
        let parts = reader.parts(cycle).unwrap();
        assert_eq!(word & !(1 << 63), parts.sources.ram_index, "cycle {cycle}");
        assert_eq!(word >> 63 != 0, parts.variant.is_store(), "cycle {cycle}");
    }
    let words = expanded
        .words
        .iter()
        .map(|table| table.to_host().unwrap())
        .collect();
    (words, expanded.index.to_host().unwrap())
}

// keep: (c) device expansion matches CPU words, bytecode indices and RAM inputs for single-cut nodes and real scout chunks (edge cases, growth sheets, short suffixes)
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_expansion_matches_the_cpu_words() {
    for configuration in [Configuration::RV64I, mask_63()] {
        for (program, corrupt, use_suffix) in PROGRAMS.iter().map(|&p| (p, false, false)).chain([
            (Program::ByteCopy, true, false),
            (Program::ByteCopy, false, true),
        ]) {
            let witness = fixture(program, configuration, 12);
            let truth = Truth::of(&witness);
            let modified = corrupt.then(|| {
                let mut rows = witness.bits().to_vec();
                rows[5][0] ^= 1 << 7;
                rows
            });
            let rows = modified.as_deref().unwrap_or(witness.bits());
            let (words, index) = device_expansion(&witness, rows, &truth, use_suffix);
            let case = format!("{} {configuration:?} corrupt {corrupt}", program.name());
            for (word, values) in words.iter().enumerate() {
                for (cycle, &value) in values.iter().enumerate() {
                    assert_eq!(
                        value, truth.words[cycle][word],
                        "{case}: word {word} cycle {cycle}"
                    );
                }
            }
            assert_eq!(index, truth.index, "{case}");
        }
    }

    #[cfg(feature = "test-utils")]
    {
        let mut chunks = scout_edge_and_suffix_chunks();
        assert_eq!(chunks.len(), 2);
        let chunk1 = chunks.pop().unwrap();
        let chunk0 = chunks.pop().unwrap();
        let growth = scout_growth_chunk();
        let (cross_task, _) = scout_cross_task_chunk();
        for (label, chunk) in [
            ("scout.chunk0", &chunk0),
            ("scout.chunk1.suffix", &chunk1),
            ("scout.growth", &growth),
            ("scout.cross_task", &cross_task),
        ] {
            let truth = Truth::of(chunk.witness());
            let (words, index) = device_expansion_scout_chunk(chunk);
            assert_eq!(words.len(), MAX_WORDS, "{label}: expected 8 Zicclsm words");
            for (word, values) in words.iter().enumerate() {
                for (cycle, &value) in values.iter().enumerate() {
                    assert_eq!(
                        value, truth.words[cycle][word],
                        "{label}: word {word} cycle {cycle}"
                    );
                }
            }
            assert_eq!(index, truth.index, "{label}");
        }
    }
}
