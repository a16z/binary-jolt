#![cfg(feature = "transpile-experimental")]
#![expect(
    clippy::unwrap_used,
    reason = "fixture and scout failures fail the test"
)]

use binary_jolt_arith::{family::capacity::RecordType, Addon, Configuration, MemoryCall, Mode};
use binary_jolt_isa::{
    BigintFlavour, DecodeMode, KeccakCall, SourceExecutionError, SourceTraceError, Stride,
    INSTRUCTION_BYTES,
};
use binary_jolt_trace::{preprocess_with_configuration, Program};
use binary_jolt_tracer::{
    segment::{
        Fragment, RecordDomains, Scout, ScoutProducer, Segment, SegmentData, SegmentError,
        SEGMENT_ROWS,
    },
    transpile::{NativeSegmentOptions, NativeSegmentProgram, TranspileError},
    BinaryJoltProgram, SourceTracerBackend,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::{TraceError, TraceInputs};
use jolt_riscv::{RamAccess, EBREAK_WORD, JOLT_SUCCESS_WORD};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::ThreadPoolBuilder;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const MODE: DecodeMode = DecodeMode::Strict;

fn immediate(opcode: u32, funct3: u32, rd: u32, rs1: u32, value: i32) -> u32 {
    ((value as u32 & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn addi(rd: u32, rs1: u32, value: i32) -> u32 {
    immediate(0x13, 0, rd, rs1, value)
}

fn ld(rd: u32, rs1: u32, offset: i32) -> u32 {
    immediate(0x03, 3, rd, rs1, offset)
}

fn sd(rs2: u32, rs1: u32, offset: u32) -> u32 {
    store(3, rs2, rs1, offset)
}

fn store(width: u32, rs2: u32, rs1: u32, offset: u32) -> u32 {
    ((offset >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (width << 12) | ((offset & 31) << 7) | 0x23
}

struct Fixture {
    guest: BinaryJoltProgram,
    plan: Program,
    inputs: TraceInputs,
}

impl Fixture {
    fn new() -> Self {
        let memory = MemoryConfig {
            program_size: Some(0),
            heap_size: 8192,
            stack_size: 4096,
            max_input_size: 0,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 32,
        };
        let layout = MemoryLayout::try_new(&memory).unwrap();
        let io_pc = RAM_START_ADDRESS + 33 * INSTRUCTION_BYTES;
        let io_offset = |address| (address as i64 - io_pc as i64) as i32;
        let mut words = vec![
            (1 << 12) | (10 << 7) | 0x17, // auipc x10, 1
            addi(11, 10, 16),
            addi(12, 10, 64),
            addi(4, 0, -1),
            sd(4, 10, 8),
            addi(30, 0, (SEGMENT_ROWS as i32 - 8) / 2),
            addi(30, 30, -1),
            0xfe0f_1ee3, // bne x30, x0, -4
            addi(0, 0, 0),
            (0x60 << 25) | (4 << 20) | (4 << 15) | (2 << 7) | 0x0b, // fmul128 x2, x4, x4
            sd(3, 10, 8),
            ld(14, 10, 0),
            ld(14, 10, 0),
            ld(15, 10, 5),
            sd(4, 10, 13),
            sd(4, 10, 13),
            sd(4, 10, 0),
            addi(18, 0, 9),
            sd(18, 10, 32),
            sd(18, 10, 48),
            sd(4, 10, 56),
            ld(16, 10, 53),
            KeccakCall::KeccakFXor.word(),
            ld(16, 10, 0),
            ld(16, 10, 8),
            sd(18, 10, 48),
            addi(0, 0, 0),
            BigintFlavour::from_index(0).unwrap().word(),
            ld(16, 10, 0),
            ld(16, 10, 8),
            ld(16, 10, 0),
            ld(16, 10, 40),
            ld(16, 10, 40),
            (20 << 7) | 0x17, // auipc x20, 0
            addi(21, 20, io_offset(layout.untrusted_advice_start)),
            addi(20, 20, io_offset(layout.output_start)),
            ld(16, 21, 0),
            ld(16, 21, 5),
            immediate(0x03, 1, 23, 21, 7),
            immediate(0x03, 6, 24, 21, 6),
            ld(0, 21, 7),
            ld(25, 21, 15), // The last advice word has only one initialized byte.
            0x0040_006f,
            ld(15, 21, 8),
            ld(17, 21, 0),
            addi(26, 21, 9),
            ld(27, 26, -8),
            ld(28, 26, -8),
            addi(26, 21, 1),
            ld(27, 26, 0),
            ld(26, 26, 8), // Finish in the zero-padded word.
            addi(26, 21, 17),
            immediate(0x03, 4, 27, 26, -1),
            immediate(0x03, 0, 28, 26, -16),
            immediate(0x03, 1, 29, 26, -2),
            sd(4, 20, 0),
            addi(30, 0, SEGMENT_ROWS as i32 / 2),
            addi(30, 30, -1),
            0xfe0f_1ee3, // bne x30, x0, -4
            ld(16, 20, 0),
            ld(16, 10, 40),
            ld(16, 20, 0),
            ld(16, 10, 48),
            sd(18, 20, 0),
            ld(16, 20, 0),
            ld(16, 20, 0),
            ld(16, 21, 0),
            ld(16, 10, 40),
        ];
        words.push(addi(11, 10, 32));
        words.extend((0..8).map(|limb| sd(4, 10, limb * 8)));
        words.extend(
            BigintFlavour::all()
                .filter(|flavour| !flavour.is_inverse())
                .map(BigintFlavour::word),
        );
        // Leave 64-bit reads and writes outside the first, inlined 256-byte region.
        words.resize(words.len().max(64), addi(0, 0, 0));
        words.extend([ld(16, 10, 0), sd(18, 10, 0)]);
        words.extend([
            KeccakCall::Sha3_256_64.word(),
            KeccakCall::Keccak256_64.word(),
            EBREAK_WORD,
        ]);
        let configuration = Configuration::from_mask(63).unwrap();
        Self::from_words(&words, memory, configuration, (1..=17).collect())
    }

    fn from_words(
        words: &[u32],
        memory: MemoryConfig,
        configuration: Configuration,
        advice: Vec<u8>,
    ) -> Self {
        let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
        Self::from_elf(elf, memory, configuration, advice)
    }

    fn from_elf(
        elf: Vec<u8>,
        memory: MemoryConfig,
        configuration: Configuration,
        advice: Vec<u8>,
    ) -> Self {
        let plan = preprocess_with_configuration(&elf, memory, MODE, configuration).unwrap();
        let guest =
            BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
        let inputs = TraceInputs::new(Vec::new(), advice, Vec::new(), plan.memory_config);
        Self {
            guest,
            plan,
            inputs,
        }
    }

    fn record_starts(&self) -> Vec<(u64, Option<u8>)> {
        self.plan
            .bytecode
            .decoded_rows()
            .iter()
            .filter_map(|row| {
                let domain = match (row.mode, row.call) {
                    (_, Some(MemoryCall::Keccak(_))) => 0,
                    (_, Some(MemoryCall::Bigint(_))) => 1,
                    (Some(Mode::Gf(_)), _) if Stride::FULL.is_text_pc(row.pc) => 2,
                    _ => return None,
                };
                Some((row.pc, Some(domain)))
            })
            .collect()
    }

    fn backend(&self) -> SourceTracerBackend {
        SourceTracerBackend::for_bytecode(&self.plan.bytecode, MODE)
    }

    fn compile(
        &self,
        domains: &RecordDomains,
        hot_pcs: &[u64],
    ) -> Result<NativeSegmentProgram, TranspileError> {
        NativeSegmentProgram::compile(
            &self.guest,
            MODE,
            &self.plan.bytecode,
            None,
            domains,
            NativeSegmentOptions {
                hot_pcs,
                ..NativeSegmentOptions::default()
            },
        )
    }

    /// The interpreter scout and the native scout of the same run.
    fn scouts(&self, domains: RecordDomains, hot_pcs: &[u64]) -> (Scout, Scout) {
        let program = self.compile(&domains, hot_pcs).unwrap();
        let interpreter = self
            .backend()
            .start_scout(&self.guest, self.inputs.clone(), domains)
            .unwrap();
        (interpreter, program.start(self.inputs.clone()).unwrap())
    }
}

fn no_domains() -> RecordDomains {
    RecordDomains::new(Vec::new(), [0; RecordType::STRADDLE_CLASSES], 1).unwrap()
}

fn assert_data(native: &SegmentData, interpreter: &SegmentData) {
    assert_eq!(native.checkpoints, interpreter.checkpoints);
    assert_eq!(native.tape_origin, interpreter.tape_origin);
    assert_eq!(native.tape, interpreter.tape);
    assert_eq!(native.record_counts, interpreter.record_counts);
    assert_eq!(native.ports, interpreter.ports);
    assert_eq!(native.post_words, interpreter.post_words);
}

// keep: (c) the native RAM window resets at a checkpoint and covers both words of crossing accesses.
#[test]
fn native_segment_load_window_matches_interpreter() {
    let mut words = vec![
        (4 << 12) | (10 << 7) | 0x17, // auipc x10, 4
        addi(4, 0, -128),
        sd(4, 10, 0),
        sd(4, 10, 8),
        sd(0, 10, 8),
        sd(4, 10, 16),
        sd(4, 10, 24),
        sd(0, 10, 32),
        sd(0, 10, 16),
        sd(4, 10, 8),
        ld(5, 10, 512),
    ];
    let counted_load = RAM_START_ADDRESS + 4 * (words.len() as u64 - 1);
    // Read one live input before overwriting it, then observe both results in the tape.
    words.extend([
        addi(23, 0, 7),
        0x0040_006f,
        immediate(0x13, 1, 24, 23, 3),
        addi(23, 23, -3),
        (24 << 20) | (23 << 15) | (25 << 7) | 0x33, // add x25, x23, x24
        addi(24, 25, 1),
        sd(24, 10, 72),
        sd(23, 10, 88),
        ld(25, 10, 72),
        ld(26, 10, 88),
    ]);
    // Overlap in both directions, then force a crossing load in the same shape.
    for (src, dst, reverse) in [(0, 8, false), (8, 0, true), (1, 0, false)] {
        words.push(if reverse { sd(0, 10, 64) } else { sd(4, 10, 0) });
        words.extend([addi(11, 10, src), addi(12, 10, dst)]);
        for i in 0..8 {
            let offset = if reverse { 7 - i } else { i } * 8;
            words.extend([ld(7, 11, offset), sd(7, 12, offset as u32)]);
        }
    }
    // Shuffle mixed zero and nonzero words, then repeat across word boundaries.
    for i in 0..8 {
        words.extend([addi(11, 0, i), sd(11, 10, 128 + i as u32 * 8)]);
    }
    for shift in [0, 1] {
        words.extend([addi(11, 10, 128 + shift), 0x0040_006f]);
        for i in 0..8 {
            words.push(ld(17 + i, 11, (i * 8) as i32));
        }
        for i in 0..8 {
            words.push(sd(17 + i, 11, ((i + 3) % 8) * 8));
        }
    }
    // Even a zero-to-zero permutation must dirty its previously untouched page.
    let pc_offset = (words.len() * 4) as i32;
    words.extend([
        (12 << 12) | (11 << 7) | 0x17, // auipc x11, 12
        addi(11, 11, -pc_offset),
        0x0040_006f,
        ld(5, 11, 0),
        ld(6, 11, 8),
        sd(6, 11, 0),
        sd(5, 11, 8),
    ]);
    // Keep distinct register values across the checkpoint, preserving the base and store value.
    for rd in 1..=31 {
        if !matches!(rd, 4 | 10) {
            words.push(addi(rd, 0, rd as i32));
        }
    }
    // Force the checkpoint decoder through signed loads, x0 and crossing stores.
    words.resize(SEGMENT_ROWS - 6, addi(0, 0, 0));
    words.extend([
        sd(4, 10, 80),
        immediate(0x03, 0, 6, 10, 80),
        store(1, 6, 10, 87),
        ld(0, 10, 81),
        immediate(0x03, 5, 8, 10, 87),
        store(2, 8, 10, 82),
        ld(8, 10, 82),
        0x0040_006f, // jal x0, +4 returns the aligned run to native block entry.
        ld(6, 10, 8),
        ld(7, 10, 0),
        ld(0, 10, 8),
        ld(8, 10, 16),
        ld(8, 10, 24),
        ld(9, 10, 16),
        ld(0, 10, 24),
    ]);
    for width in 0..=6 {
        words.push(immediate(0x03, width, 11 + width, 10, 0));
        words.push(immediate(0x03, width, 18 + width, 10, 7));
    }
    for width in 0..=3 {
        for offset in 0..=8 {
            words.push(store(width, 4, 10, offset));
            words.push(ld(27, 10, 0));
            words.push(store(width, 0, 10, offset));
            words.push(ld(28, 10, 8));
        }
    }
    // Cross a fresh dirty-page boundary and read back both neighbors.
    let memory = MemoryConfig {
        program_size: Some(0),
        heap_size: 1 << 17,
        ..MemoryConfig::default()
    };
    let lowest = MemoryLayout::try_new(&memory).unwrap().get_lowest_address();
    let bias = (RAM_START_ADDRESS - lowest) % (32 * 1024);
    let displacement = (96 * 1024 - bias - 8) as i32 - (words.len() * 4) as i32;
    let upper = (displacement + 2048) & !4095;
    words.extend([
        upper as u32 | (11 << 7) | 0x17,
        addi(11, 11, displacement - upper),
        0x0040_006f,
        sd(4, 11, 7),
        ld(26, 11, 0),
        ld(27, 11, 8),
        sd(0, 11, 7),
    ]);
    words.extend([
        addi(25, 10, 8),
        ld(26, 25, -8),
        ld(25, 25, 0),
        sd(25, 10, 0),
        sd(26, 10, 8),
        ld(10, 10, 0),
        JOLT_SUCCESS_WORD,
    ]);
    let fixture = Fixture::from_words(
        &words,
        memory,
        Configuration::RV64I.with(Addon::Zicclsm),
        vec![],
    );
    let domains = RecordDomains::new(
        vec![(counted_load, Some(1))],
        std::array::from_fn(|i| 2 + i as u8),
        2 + RecordType::STRADDLE_CLASSES,
    )
    .unwrap();
    let (mut interpreter, mut native) = fixture.scouts(domains, &[]);
    let mut batch = [Segment::default(); 2];
    let mut total = 0;
    loop {
        let (produced, _) = native.next_segments_into(&mut batch).unwrap();
        if produced == 0 {
            break;
        }
        for &segment in &batch[..produced] {
            assert_eq!(interpreter.next_segment().unwrap(), Some(segment));
        }
        total += produced;
    }
    assert_eq!(total, 2);
    assert_eq!(native.data().record_counts.get(1), Some(&1));
    assert!(interpreter.next_segment().unwrap().is_none());
    assert_eq!(native.take_dirty_pages(), interpreter.take_dirty_pages());
    assert_data(native.data(), interpreter.data());
    assert_eq!(native.dimensions(), interpreter.dimensions());
}

// keep: (c) native segment scout matches the interpreter, including across slabs and an F128 pair
#[test]
fn native_segment_scout_parity() {
    let fixture = Fixture::new();
    let mut starts = fixture.record_starts();
    let pair = starts
        .iter()
        .find(|&&(_, domain)| domain == Some(2))
        .unwrap();
    let preceding_nop = pair.0 - 4;
    starts.push((preceding_nop, Some(5)));
    let domains = RecordDomains::new(
        starts,
        std::array::from_fn(|i| 6 + i as u8),
        6 + RecordType::STRADDLE_CLASSES,
    )
    .unwrap();
    let backend = fixture.backend();
    let reference = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| backend.trace_keccak(&fixture.guest, fixture.inputs.clone()))
        .unwrap();
    let (mut interpreter, mut native) = fixture.scouts(domains, &[RAM_START_ADDRESS]);
    let lowest = reference.device.memory_layout.get_lowest_address();
    let mut ports = reference.trace.ports.iter().peekable();
    let mut seconds = reference.trace.second_words.iter().peekable();
    let mut segments = 0;

    while let Some(segment) = interpreter.next_segment().unwrap() {
        assert_eq!(native.next_segment().unwrap(), Some(segment));
        assert_data(native.data(), interpreter.data());
        assert_eq!(native.cursor(), interpreter.cursor());
        assert_eq!(native.dimensions(), interpreter.dimensions());
        assert_eq!(native.keccak_counts(), interpreter.keccak_counts());
        assert_eq!(native.bigint_calls(), interpreter.bigint_calls());
        assert_eq!(native.terminal(), interpreter.terminal());
        assert_eq!(native.take_dirty_pages(), interpreter.take_dirty_pages());
        let start = native.segment_start().unwrap();
        assert_eq!(start.output_len, if segments < 2 { 0 } else { 8 });
        assert!(!start.panicked);

        let fragment = Fragment::from_segment(&segment, native.data()).unwrap();
        let first = fragment.entry.row as usize;
        let end = fragment.exit.row as usize;
        let mut tape_offset = fragment.entry.tape_cursor;
        let mut undo = Vec::new();
        let mut observe = |address, store| {
            if store {
                undo.push(((address - lowest) / 8, tape_offset));
            }
            tape_offset += 1;
        };
        for (cycle, row) in (first..end).zip(&reference.trace.rows[first..end]) {
            if let Some(call) = ports.next_if(|call| call.cycle == cycle) {
                for port in &call.ports {
                    for lane in 0..port.pre_words.len() {
                        observe(
                            port.first_address + lane as u64 * 8,
                            port.xor_deltas.is_some(),
                        );
                    }
                }
            }
            let (address, store) = match row.ram_access() {
                RamAccess::NoOp => continue,
                RamAccess::Read(read) => (read.address, false),
                RamAccess::Write(write) => (write.address, true),
            };
            observe(address, store);
            if seconds
                .next_if(|second| second.row == cycle as u64)
                .is_some()
            {
                observe(address + 8, store);
            }
        }
        assert_eq!(tape_offset, fragment.exit.tape_cursor);
        let stores = native.replay_stores(&segment).unwrap();
        assert_eq!(stores, interpreter.replay_stores(&segment).unwrap());
        assert!(stores
            .into_iter()
            .eq(undo.into_iter().map(|(word, cursor)| {
                (
                    word,
                    fragment.tape[(cursor - fragment.entry.tape_cursor) as usize],
                )
            })));

        if segments == 0 {
            assert_eq!(end, SEGMENT_ROWS);
            assert_ne!(fragment.exit.registers[3], 0);
            native.clear_data();
            interpreter.clear_data();
        }
        if end == reference.trace.rows.len() {
            assert!(segment.census.rows < SEGMENT_ROWS as u64);
        }
        segments += 1;
    }
    assert!(segments > 2);
    assert!(native.next_segment().unwrap().is_none());
    assert!(interpreter.panicked());
    assert!(native.panicked());
    assert_eq!(native.device().outputs, reference.device.outputs);
    assert!(ports.next().is_none());
    assert!(seconds.next().is_none());
}

// keep: (b) cache warming cannot switch a live run or reset cursors at a slab boundary.
#[test]
fn native_segment_cache_preserves_absolute_replay_positions() {
    let mut words = vec![(2 << 12) | (10 << 7) | 0x17, KeccakCall::KeccakF.word()];
    words.resize(SEGMENT_ROWS, addi(0, 0, 0));
    words.extend([KeccakCall::KeccakF.word(), JOLT_SUCCESS_WORD]);
    let fixture = Fixture::from_words(
        &words,
        MemoryConfig {
            heap_size: 1 << 16,
            ..MemoryConfig::default()
        },
        Configuration::RV64I.with(Addon::Xkeccak),
        vec![],
    );
    let start = |domains| {
        Scout::for_program(
            &fixture.guest,
            &fixture.plan.bytecode,
            MODE,
            None,
            fixture.inputs.clone(),
            domains,
            &fixture.plan.image,
        )
        .unwrap()
    };
    let domains = RecordDomains::new(
        fixture.record_starts(),
        std::array::from_fn(|i| if i < RecordType::LOAD_CLASSES { 1 } else { 2 }),
        3,
    )
    .unwrap();
    let mut cold = start(domains.clone());
    let _ = fixture.compile(&domains, &[]).unwrap();
    let mut warm = start(domains);
    assert_eq!(cold.producer(), ScoutProducer::Interpreter);
    assert_eq!(warm.producer(), ScoutProducer::Native);
    let changed = RecordDomains::new(
        fixture.record_starts(),
        std::array::from_fn(|i| if i < RecordType::LOAD_CLASSES { 2 } else { 1 }),
        3,
    )
    .unwrap();
    assert_eq!(start(changed).producer(), ScoutProducer::Interpreter);
    for scout in [&mut cold, &mut warm] {
        for count in 1..=2 {
            let segment = scout.next_segment().unwrap().unwrap();
            let end = scout.cursor();
            assert_eq!((end.port_cursor, end.post_cursor), (count, 25 * count));
            let mut row = end.checkpoint.row - segment.census.rows;
            scout
                .replay_boundary(&segment, |_, replay| {
                    row += 1;
                    if row == end.checkpoint.row {
                        let point = replay.cut_at(row)?;
                        assert_eq!(point.port_cursor(), 1);
                        assert_eq!(point.cursor(), end);
                    }
                    Ok::<_, SegmentError>(())
                })
                .unwrap()
                .unwrap();
            let (slab, _) = scout.take_boundary_data();
            assert_eq!(slab.ports[0].post_start, 0);
            assert_eq!(scout.cursor(), end);
        }
        assert!(scout.next_segment().unwrap().is_none());
    }
}

// keep: (c) native entry executes an F128 pair beyond the first inlined region
#[test]
fn native_segment_scout_starts_at_a_pair() {
    let configuration = Configuration::RV64I.with(Addon::Xgf128);
    let mut words = vec![addi(0, 0, 0); 64];
    words.push(0xc041_040b);
    let halt = RAM_START_ADDRESS + 4 * words.len() as u64;
    words.push(JOLT_SUCCESS_WORD);
    let mut fixture = Fixture::from_words(
        &words,
        MemoryConfig {
            heap_size: 4096,
            ..MemoryConfig::default()
        },
        configuration,
        vec![],
    );
    let pair = fixture
        .plan
        .bytecode
        .decoded_rows()
        .iter()
        .find(|row| Stride::FULL.is_text_pc(row.pc) && matches!(row.mode, Some(Mode::Gf(_))))
        .unwrap();
    let entry = pair.pc;
    let mut elf = fixture.guest.elf_bytes().to_vec();
    elf[24..32].copy_from_slice(&entry.to_le_bytes()); // ELF64 e_entry
    fixture.guest =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    let starts = [(entry, Some(0))];
    let domains = RecordDomains::new(
        starts.to_vec(),
        std::array::from_fn(|i| if i < RecordType::LOAD_CLASSES { 1 } else { 2 }),
        3,
    )
    .unwrap();
    let (mut interpreter, mut native) = fixture.scouts(domains, &[]);
    let segment = interpreter.next_segment().unwrap().unwrap();
    assert_eq!(native.next_segment().unwrap(), Some(segment));
    let fragment = Fragment::from_segment(&segment, native.data()).unwrap();
    assert_eq!(fragment.entry.pc, entry);
    assert_eq!(segment.census.rows, 1);
    assert_eq!(native.data().record_counts, [1, 0, 0]);
    assert_eq!(fragment.exit.pc, halt);
    assert_data(native.data(), interpreter.data());
    assert!(interpreter.next_segment().unwrap().is_none());
    assert!(native.next_segment().unwrap().is_none());
}

// keep: (c) a memory fault must expose only the completed prefix of the native block.
#[test]
fn native_segment_fault_preserves_the_interpreter_prefix() {
    let fixture = Fixture::from_words(
        &[
            (1 << 12) | (10 << 7) | 0x17, // auipc x10, 1
            addi(4, 0, 7),
            sd(4, 10, 0),
            ld(5, 10, 0),
            sd(5, 10, 1),
            ld(6, 10, 8),
            sd(6, 10, 16),
            JOLT_SUCCESS_WORD,
        ],
        MemoryConfig {
            heap_size: 8192,
            ..MemoryConfig::default()
        },
        Configuration::RV64I,
        vec![],
    );
    let (mut interpreter, mut native) = fixture.scouts(no_domains(), &[]);
    let prefix = interpreter.next_segment().unwrap().unwrap();
    assert_eq!(native.next_segment().unwrap(), Some(prefix));
    assert_data(native.data(), interpreter.data());
    let Err(SegmentError::Step(error @ SourceTraceError::MisalignedAccess { .. })) =
        interpreter.next_segment()
    else {
        unreachable!("unaligned store must fail without Zicclsm")
    };
    assert!(matches!(native.next_segment(), Err(SegmentError::Step(actual)) if actual == error));
    assert_data(native.data(), interpreter.data());
    assert_eq!(native.take_dirty_pages(), interpreter.take_dirty_pages());
}

// keep: (c) a refused port leaves the same completed segment prefix as the interpreter
#[test]
fn native_segment_scout_returns_prefix_before_a_bigint_refusal() {
    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let mulmod = BigintFlavour::from_slot(0, false).unwrap().word();
    let invmod = BigintFlavour::from_slot(0, true).unwrap().word();
    let mut words = vec![
        (1 << 12) | (10 << 7) | 0x17, // auipc x10, 1
        addi(11, 10, 32),
        addi(12, 10, 64),
        addi(4, 0, 7),
        sd(4, 10, 0),
        sd(4, 11, 0),
        mulmod,
    ];
    words.resize(33, addi(0, 0, 0));
    let refused_pc = RAM_START_ADDRESS + 4 * (words.len() as u64 + 1);
    words.extend([addi(10, 10, 96), invmod, JOLT_SUCCESS_WORD]);
    let fixture = Fixture::from_words(
        &words,
        MemoryConfig {
            program_size: Some(0),
            heap_size: 8192,
            ..MemoryConfig::default()
        },
        configuration,
        vec![],
    );
    let starts = fixture.record_starts();
    let domains = RecordDomains::new(
        starts,
        std::array::from_fn(|i| if i < RecordType::LOAD_CLASSES { 3 } else { 4 }),
        5,
    )
    .unwrap();
    let (mut interpreter, mut native) = fixture.scouts(domains, &[]);
    let segment = interpreter.next_segment().unwrap().unwrap();
    assert_eq!(native.next_segment().unwrap(), Some(segment));
    assert_eq!(segment.census.ports, 1);
    assert_data(native.data(), interpreter.data());
    let expected = SourceTraceError::NonInvertibleBigint { pc: refused_pc };
    assert!(
        matches!(interpreter.next_segment(), Err(SegmentError::Step(error)) if error == expected)
    );
    assert!(matches!(
        native.next_segment(),
        Err(SegmentError::Step(error)) if error == expected
    ));
    assert_data(native.data(), interpreter.data());
    assert_eq!(native.take_dirty_pages(), interpreter.take_dirty_pages());
}

// keep: (c) arbitrary program extents either initialize the scout or return a geometry error
#[test]
fn native_segment_scout_checks_program_geometry() {
    let fixture = Fixture::from_words(
        &[JOLT_SUCCESS_WORD],
        MemoryConfig {
            heap_size: 4096,
            ..MemoryConfig::default()
        },
        Configuration::RV64I,
        vec![],
    );
    let backend = fixture.backend();
    let program = fixture.compile(&no_domains(), &[]).unwrap();
    let mut rng = StdRng::seed_from_u64(26_437_503);
    for extent in [None, Some(0)].into_iter().chain((0..64).map(|_| {
        let sample = rng.gen::<u64>();
        Some(if sample.is_multiple_of(2) {
            sample % 4096
        } else {
            sample | (1 << 63)
        })
    })) {
        let mut input = fixture.inputs.clone();
        input.memory_config.program_size = extent;
        let expected = backend.start_scout(&fixture.guest, input.clone(), no_domains());
        let actual = program.start(input);
        match expected {
            Ok(_) => assert!(actual.is_ok(), "extent {extent:?}"),
            Err(SegmentError::Layout(_)) => {
                assert!(matches!(actual, Err(TranspileError::Layout(_))));
            }
            Err(SegmentError::Execution(_) | SegmentError::Geometry) => {
                assert!(matches!(actual, Err(TranspileError::TraceLog(_))));
            }
            Err(error) => unreachable!("fixture geometry: {error}"),
        }
    }
}

/// The trace backend error with which both scouts refuse the fixture's ELF.
fn elf_refusal(fixture: &Fixture) -> &'static str {
    let native = fixture.compile(&no_domains(), &[]);
    let inputs = fixture.inputs.clone();
    let interpreter = fixture
        .backend()
        .start_scout(&fixture.guest, inputs, no_domains());
    match (interpreter, native) {
        (
            Err(SegmentError::Execution(SourceExecutionError::Trace(TraceError::Backend(
                expected,
            )))),
            Err(TranspileError::Trace(SourceExecutionError::Trace(TraceError::Backend(actual)))),
        ) => {
            assert_eq!(expected, actual);
            actual
        }
        _ => unreachable!("a scout accepted the ELF or failed outside the trace backend"),
    }
}

// keep: (c) both scouts refuse an out-of-file symbol table and a section count without a table
#[test]
fn native_segment_scout_checks_elf_tables() {
    let valid = build_elf64(&[JOLT_SUCCESS_WORD], &[], StrtabOrder::GnuLd);
    let from_elf =
        |elf| Fixture::from_elf(elf, MemoryConfig::default(), Configuration::RV64I, vec![]);

    let mut elf = valid.clone();
    let sections = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let mut extra = elf[sections + 128..sections + 192].to_vec();
    extra[24..32].copy_from_slice(&((elf.len() + 64) as u64).to_le_bytes());
    elf[60..62].copy_from_slice(&6_u16.to_le_bytes());
    elf.extend(extra);
    let _ = elf_refusal(&from_elf(elf));

    let mut elf = valid[..64].to_vec();
    elf[40..48].fill(0);
    elf[60..62].copy_from_slice(&2_u16.to_le_bytes());
    let mut fixture = from_elf(valid);
    fixture.guest =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, Configuration::RV64I.source_profile());
    assert_eq!(elf_refusal(&fixture), "invalid ELF64 section header table");
}
