use std::mem::size_of;

use binary_jolt_arith::bytecode::{MemoryCall, Mode};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Bytecode, BytecodeRow, Configuration, Layout, Variant};
use binary_jolt_isa::{BigintFlavour, KeccakCall};

use super::{
    pack_expected_records, ExecArgs, ExecBitChunk, ExecBoundary, ExecCheckpoint, ExecChunkInput,
    ExecFault, ExecInst, ExecOp, ExecPadding, ExecPortRecord, ExecProgram, ExecRecordDomains,
    ExecRecordExpect, ExecRecordSpan, ExecRowClass, ExecSegment, ExecStats, NO_RECORD_DOMAIN,
};

// keep: (d) Rust and CUDA POD sizes must match `types.cuh` static_asserts byte-for-byte
#[test]
fn pod_sizes_match_cuda_header() {
    assert_eq!(size_of::<ExecInst>(), 16);
    assert_eq!(size_of::<ExecCheckpoint>(), 288);
    assert_eq!(size_of::<ExecPortRecord>(), 24);
    assert_eq!(size_of::<ExecRecordExpect>(), 4);
    assert_eq!(size_of::<ExecSegment>(), 32);
    assert_eq!(size_of::<ExecBitChunk>(), 4);
    assert_eq!(size_of::<ExecBoundary>(), 32);
    assert_eq!(size_of::<ExecFault>(), 24);
    assert_eq!(size_of::<ExecStats>(), 160);
    assert_eq!(size_of::<ExecPadding>(), 160);
    assert_eq!(size_of::<ExecArgs>(), 680);
}

// keep: (a) ExecProgram lowers RV64I, Zicclsm, RV64M, Zbc, Xgf128, and port calls without unsupported holes
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "unit test fixture builds valid bytecode rows and checks exact lowered opcodes"
)]
fn program_builder_lowers_all_supported_instruction_classes() {
    let config = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Zbc)
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let layout = Layout::new_with_configuration(5, 16, 0x8000_0000, config).unwrap();
    let base = 0x1000_u64;
    let mk = |idx: u64, variant: Variant, rs1: u8, rs2: u8, rd: u8, imm: u64| BytecodeRow {
        variant: Some(variant),
        pc: base + idx * 4,
        fall_through_pc: base + idx * 4 + 4,
        pc_plus_imm: base + idx * 4 + imm,
        imm,
        rs1,
        rs2,
        rd,
        ..BytecodeRow::default()
    };
    let mut rows = vec![
        mk(0, Variant::ADD, 1, 2, 3, 0),
        mk(1, Variant::BEQ, 1, 2, 0, 8),
        mk(2, Variant::JALR, 0, 5, 5, 0),
        mk(3, Variant::LD, 0, 2, 3, 0),
        mk(4, Variant::SD, 0, 2, 3, 0),
        BytecodeRow {
            variant: Some(Variant::ADVICE),
            mode: Some(Mode::Mul(MOpcode::DIVU)),
            pc: base + 20,
            fall_through_pc: base + 24,
            pc_plus_imm: base + 20,
            rs1: 1,
            rs2: 2,
            rd: 3,
            ..BytecodeRow::default()
        },
        BytecodeRow {
            variant: Some(Variant::ADVICE),
            mode: Some(Mode::Cl(1)),
            pc: base + 24,
            fall_through_pc: base + 28,
            pc_plus_imm: base + 24,
            rs1: 1,
            rs2: 2,
            rd: 3,
            ..BytecodeRow::default()
        },
        BytecodeRow {
            variant: Some(Variant::ADVICE),
            mode: Some(Mode::Gf(2)),
            pair: true,
            pc: base + 28,
            fall_through_pc: base + 32,
            pc_plus_imm: base + 28,
            rs1: 2,
            rs2: 4,
            rd: 6,
            ..BytecodeRow::default()
        },
        BytecodeRow {
            variant: Some(Variant::ADVICE),
            call: Some(MemoryCall::Keccak(KeccakCall::KeccakFXor)),
            pc: base + 32,
            fall_through_pc: base + 36,
            pc_plus_imm: base + 32,
            rs1: 10,
            rs2: 11,
            rd: 12,
            ..BytecodeRow::default()
        },
        BytecodeRow {
            variant: Some(Variant::ADVICE),
            call: Some(MemoryCall::Bigint(
                BigintFlavour::all().find(|f| f.is_inverse()).unwrap(),
            )),
            pc: base + 36,
            fall_through_pc: base + 40,
            pc_plus_imm: base + 36,
            rs1: 10,
            rs2: 11,
            rd: 12,
            ..BytecodeRow::default()
        },
    ];
    let bytecode = Bytecode::with_rows_for_test(std::mem::take(&mut rows), &layout);
    let domains = ExecRecordDomains {
        starts: vec![(base + 20, Some(3)), (base + 32, Some(7))],
        straddles: [1; RecordType::STRADDLE_CLASSES],
        count: 8,
    };
    let prog = ExecProgram::build(&bytecode, &layout, &domains).unwrap();
    assert_eq!(prog.instructions[0].op, ExecOp::Add as u8);
    assert_eq!(prog.instructions[1].op, ExecOp::Beq as u8);
    assert_eq!(prog.instructions[2].op, ExecOp::Jalr as u8);
    assert_ne!(prog.instructions[2].flags & (1 << 2), 0);
    assert_eq!(prog.instructions[3].op, ExecOp::Ld as u8);
    assert_ne!(prog.instructions[3].aux, 0);
    assert_eq!(prog.instructions[4].op, ExecOp::Sd as u8);
    assert_ne!(prog.instructions[4].flags & 1, 0);
    assert_eq!(prog.instructions[5].op, ExecOp::MulM as u8);
    assert_eq!(prog.instructions[5].aux, MOpcode::DIVU as u8);
    assert_eq!(prog.instructions[5].record_domain, 3);
    assert_eq!(prog.instructions[6].op, ExecOp::Clmul as u8);
    assert_eq!(prog.instructions[6].aux, 1);
    assert_eq!(prog.instructions[7].op, ExecOp::Gf128 as u8);
    assert_eq!(prog.instructions[7].aux, 2);
    assert_eq!(prog.instructions[8].op, ExecOp::PortCall as u8);
    assert_eq!(prog.instructions[8].aux, 1);
    assert_eq!(prog.instructions[8].record_domain, 7);
    assert_eq!(prog.instructions[9].op, ExecOp::PortCall as u8);
    assert_eq!(prog.instructions[9].aux, 3);
    assert_eq!(prog.instructions[0].record_domain, NO_RECORD_DOMAIN);
    assert_eq!(ExecRowClass::ALL.len(), 9);
}

// keep: (c) CSR record-count compression preserves every nonzero domain count and segment sum
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "unit test verifies deterministic CSR packing and H2D accounting"
)]
fn csr_record_packing_and_h2d_accounting() {
    let dense = [0, 3, 0, 5, 0, 0, 0, 2];
    let packed = pack_expected_records(&dense, &[0, 4], 4).unwrap();
    assert_eq!(
        packed.entries,
        vec![
            ExecRecordExpect {
                domain: 1,
                count: 3
            },
            ExecRecordExpect {
                domain: 3,
                count: 5
            },
            ExecRecordExpect {
                domain: 3,
                count: 2
            },
        ]
    );
    assert_eq!(
        packed.spans,
        vec![
            ExecRecordSpan {
                start: 0,
                end: 2,
                total: 8,
            },
            ExecRecordSpan {
                start: 2,
                end: 3,
                total: 2,
            },
        ]
    );

    let chunk = ExecChunkInput {
        checkpoints: vec![ExecCheckpoint::default(); 3],
        segments: vec![ExecSegment::default(); 2],
        tape: vec![0; 10],
        tape_origin: 0,
        ports: vec![ExecPortRecord::default(); 1],
        post_words: vec![0; 4],
        expected_records: packed.entries,
        word_zero_address: 0x8000_0000,
        admitted_rows: 16,
        cycles: 16,
        max_segment_rows: 1024,
        padding: ExecPadding::default(),
    };
    let h2d = chunk.h2d_breakdown(160);
    assert_eq!(
        h2d.per_chunk_bytes(),
        3 * 288 + 2 * 32 + 10 * 8 + 24 + 4 * 8 + 3 * 4
    );
    assert_eq!(h2d.total_with_program_bytes(), h2d.per_chunk_bytes() + 160);
}
