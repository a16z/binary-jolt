use std::ptr;

use binary_jolt_arith::bytecode::{MemoryCall, Mode};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Bytecode, BytecodeRow, Configuration, CycleFacts, Layout, Variant};
use binary_jolt_isa::{BigintFlavour, KeccakCall};

use super::{
    build_exec_args, finalize_selector_counts, pack_expected_records,
    pack_expected_records_from_offsets, ExecBoundary, ExecCheckpoint, ExecChunkInput,
    ExecChunkSpec, ExecError, ExecFault, ExecInst, ExecLaunchPointers, ExecOp, ExecPortRecord,
    ExecProgram, ExecRecordDomains, ExecRecordExpect, ExecRecordSpan, ExecSegment, ExecSegmentSpec,
    ExecStats, EXEC_WORDS, NO_RECORD_DOMAIN, SELECTOR_ROWS,
};

fn full_config() -> Configuration {
    Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Zbc)
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint)
}

fn row_at(
    base: u64,
    idx: u64,
    variant: Variant,
    rs1: u8,
    rs2: u8,
    rd: u8,
    imm: u64,
) -> BytecodeRow {
    BytecodeRow {
        variant: Some(variant),
        pc: base + idx * 4,
        fall_through_pc: base + idx * 4 + 4,
        pc_plus_imm: base + idx * 4 + imm,
        imm,
        rs1,
        rs2,
        rd,
        ..BytecodeRow::default()
    }
}

fn sample_domains(base: u64) -> ExecRecordDomains {
    ExecRecordDomains {
        starts: vec![(base + 20, Some(3)), (base + 32, Some(7))],
        straddles: [1; RecordType::STRADDLE_CLASSES],
        count: 8,
    }
}

// keep: (a) ExecProgram lowers RV64I, Zicclsm, RV64M, Zbc, Xgf128, port calls, and faulting halts
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "unit test fixture builds valid bytecode rows and checks exact lowered opcodes"
)]
fn program_builder_lowers_all_supported_instruction_classes() {
    let config = full_config();
    let layout = Layout::new_with_configuration(5, 16, 0x8000_0000, config).unwrap();
    let base = 0x1000_u64;
    let rows = vec![
        row_at(base, 0, Variant::ADD, 1, 2, 3, 0),
        row_at(base, 1, Variant::BEQ, 1, 2, 0, 8),
        row_at(base, 2, Variant::JALR, 0, 5, 5, 0),
        row_at(base, 3, Variant::LD, 0, 2, 3, 0),
        row_at(base, 4, Variant::SD, 0, 2, 3, 0),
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
        row_at(base, 10, Variant::SUCCESS, 0, 0, 0, 0),
        row_at(base, 11, Variant::EBREAK, 0, 0, 0, 0),
        row_at(base, 12, Variant::ECALL, 0, 0, 0, 0),
    ];
    let bytecode = Bytecode::with_rows_for_test(rows, &layout);
    let domains = sample_domains(base);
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
    assert_eq!(prog.instructions[10].op, ExecOp::Halt as u8);
    assert_eq!(prog.instructions[11].op, ExecOp::Halt as u8);
    assert_eq!(prog.instructions[12].op, ExecOp::Unsupported as u8);
    assert_eq!(prog.instructions[0].record_domain, NO_RECORD_DOMAIN);
}

// keep: (e) reject out-of-range register index 32, mismatched layout, and missing record domains
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "unit test verifies soundness rejections on crafted invalid programs"
)]
fn program_builder_rejects_register_index_32_and_bad_layout() {
    let config = full_config();
    let layout = Layout::new_with_configuration(5, 16, 0x8000_0000, config).unwrap();
    let base = 0x1000_u64;
    let domains = sample_domains(base);

    for (rs1, rs2, rd) in [(32, 1, 2), (1, 32, 2), (1, 2, 32)] {
        let bytecode = Bytecode::with_rows_for_test(
            vec![row_at(base, 0, Variant::ADD, rs1, rs2, rd, 0)],
            &layout,
        );
        let err = ExecProgram::build(&bytecode, &layout, &domains).unwrap_err();
        assert!(matches!(
            err,
            ExecError::Geometry("register index exceeds x31")
        ));
    }

    let valid_bytecode =
        Bytecode::with_rows_for_test(vec![row_at(base, 0, Variant::ADD, 1, 2, 3, 0)], &layout);
    let short_bc_layout = Layout::new_with_configuration(4, 16, 0x8000_0000, config).unwrap();
    assert!(matches!(
        ExecProgram::build(&valid_bytecode, &short_bc_layout, &domains),
        Err(ExecError::Geometry("BitsBuilder rejected layout"))
    ));
    let wrong_base_layout = Layout::new_with_configuration(5, 16, 0x8000_1000, config).unwrap();
    assert!(matches!(
        ExecProgram::build(&valid_bytecode, &wrong_base_layout, &domains),
        Err(ExecError::Geometry("BitsBuilder rejected layout"))
    ));
    let empty_domains = ExecRecordDomains {
        starts: Vec::new(),
        straddles: [0; RecordType::STRADDLE_CLASSES],
        count: 0,
    };
    assert!(matches!(
        ExecProgram::build(&valid_bytecode, &layout, &empty_domains),
        Err(ExecError::Geometry("record domains are required"))
    ));
    assert!(matches!(
        pack_expected_records(&[], &[0], 0),
        Err(ExecError::Geometry("record domains are required"))
    ));
}

// keep: (e) checked chunk constructor rejects truncated tape on a one-row final segment and invalid partitions
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "unit test verifies checked chunk partition and padding invariants"
)]
fn chunk_constructor_rejects_truncated_tape_and_invalid_partitions() {
    let config = full_config();
    let layout = Layout::new_with_configuration(5, 16, 0x8000_0000, config).unwrap();
    let base = 0x1000_u64;
    let rows = vec![
        row_at(base, 0, Variant::ADD, 1, 2, 3, 0),
        row_at(base, 1, Variant::LD, 0, 2, 3, 0),
        row_at(base, 2, Variant::SUCCESS, 0, 0, 0, 0),
    ];
    let bytecode = Bytecode::with_rows_for_test(rows, &layout);
    let domains = sample_domains(base);
    let prog = ExecProgram::build(&bytecode, &layout, &domains).unwrap();

    let ck0 = ExecCheckpoint {
        pc: base,
        row: 0,
        tape_cursor: 10,
        ..ExecCheckpoint::default()
    };
    let ck1 = ExecCheckpoint {
        pc: base + 4,
        row: 3,
        tape_cursor: 12,
        ..ExecCheckpoint::default()
    };
    let ck2 = ExecCheckpoint {
        pc: base + 8,
        row: 4,
        tape_cursor: 13,
        ..ExecCheckpoint::default()
    };
    let base_spec = || ExecChunkSpec {
        checkpoints: vec![ck0, ck1, ck2],
        segments: vec![
            ExecSegmentSpec {
                entry_ckpt: 0,
                exit_ckpt: 1,
                port_start: 0,
                port_end: 0,
                rec_span: ExecRecordSpan::default(),
            },
            ExecSegmentSpec {
                entry_ckpt: 1,
                exit_ckpt: 2,
                port_start: 0,
                port_end: 0,
                rec_span: ExecRecordSpan::default(),
            },
        ],
        tape: vec![0; 3],
        tape_origin: 10,
        ports: Vec::new(),
        post_words: Vec::new(),
        expected_records: Vec::new(),
        planned_rows: 4,
        cycles: 4,
        max_segment_rows: 1024,
        padding: None,
    };

    let valid = ExecChunkInput::new(&prog, base_spec()).unwrap();
    assert_eq!(valid.segment_output_offset(0), Some(0));
    assert_eq!(valid.segment_output_offset(1), Some(3));
    assert_eq!(valid.admitted_rows(), 4);

    // Blocker 1 host negative case: truncated tape on a one-row final segment at cycles - 1.
    let mut trunc = base_spec();
    trunc.tape.truncate(2);
    assert!(matches!(
        ExecChunkInput::new(&prog, trunc),
        Err(ExecError::Geometry("tape slice out of bounds"))
    ));

    // Adjacent checkpoint mismatch (state discontinuity between segment 0 exit and segment 1 entry).
    let mut bad_adj = base_spec();
    let mut ck1_alt = ck1;
    ck1_alt.registers[0] = 99;
    bad_adj.checkpoints.push(ck1_alt);
    bad_adj.segments[1].entry_ckpt = 3;
    assert!(matches!(
        ExecChunkInput::new(&prog, bad_adj),
        Err(ExecError::Geometry("adjacent checkpoint state mismatch"))
    ));

    // Shortened final checkpoint disagrees with planned_rows.
    let mut short_last = base_spec();
    short_last.checkpoints[2].row = 3;
    assert!(matches!(
        ExecChunkInput::new(&prog, short_last),
        Err(ExecError::Geometry(
            "segment partition does not match planned_rows"
        ))
    ));

    // Short chunk requires validated padding from the same layout.
    let mut short_no_pad = base_spec();
    short_no_pad.cycles = 8;
    assert!(matches!(
        ExecChunkInput::new(&prog, short_no_pad),
        Err(ExecError::Geometry("short chunk requires padding"))
    ));

    let stall = CycleFacts::stall(&bytecode, base + 8).unwrap();
    let good_pad = prog.build_padding(&bytecode, &stall, 0).unwrap();
    let mut short_good_pad = base_spec();
    short_good_pad.cycles = 8;
    short_good_pad.padding = Some(good_pad);
    assert!(ExecChunkInput::new(&prog, short_good_pad).is_ok());

    let other_layout = Layout::new_with_configuration(5, 17, 0x8000_0000, config).unwrap();
    let other_prog = ExecProgram::build(&bytecode, &other_layout, &domains).unwrap();
    let wrong_pad = other_prog.build_padding(&bytecode, &stall, 0).unwrap();
    let mut short_wrong_pad = base_spec();
    short_wrong_pad.cycles = 8;
    short_wrong_pad.padding = Some(wrong_pad);
    assert!(matches!(
        ExecChunkInput::new(&prog, short_wrong_pad),
        Err(ExecError::Geometry("padding does not match program layout"))
    ));

    // Unassigned or out-of-range port fails validation.
    let mut bad_port = base_spec();
    bad_port.ports.push(ExecPortRecord {
        cycle: 3,
        post_start: 0,
        post_count: 0,
    });
    assert!(matches!(
        ExecChunkInput::new(&prog, bad_port),
        Err(ExecError::Geometry("trailing unassigned ports"))
    ));

    // Checked arg builder rejects cross-program launch mismatch.
    let dummy_inst = ExecInst::default();
    let dummy_ckpt = ExecCheckpoint::default();
    let dummy_seg = ExecSegment::default();
    let mut dummy_u16 = 0_u16;
    let mut dummy_u32 = 0_u32;
    let mut dummy_u64 = 0_u64;
    let mut dummy_bound = ExecBoundary::default();
    let mut dummy_fault = ExecFault::default();
    let mut dummy_stats = ExecStats::default();
    let mut dummy_sel = [0_u64; SELECTOR_ROWS];
    let ptrs = ExecLaunchPointers {
        program: &raw const dummy_inst,
        checkpoints: &raw const dummy_ckpt,
        segments: &raw const dummy_seg,
        tape: &raw const dummy_u64,
        ports: ptr::null(),
        post_words: ptr::null(),
        expected_records: ptr::null(),
        record_scratch: &raw mut dummy_u16,
        boundaries: &raw mut dummy_bound,
        fault: &raw mut dummy_fault,
        stats: &raw mut dummy_stats,
        words: [&raw mut dummy_u64; EXEC_WORDS],
        digits_lo: &raw mut dummy_u64,
        digits_hi: &raw mut dummy_u64,
        index: &raw mut dummy_u32,
        ram_trace: &raw mut dummy_u64,
        bits0: &raw mut dummy_u64,
        bits1: &raw mut dummy_u64,
        sidecar_m: ptr::null_mut(),
        sidecar_port: ptr::null_mut(),
        sidecar_straddle: ptr::null_mut(),
        sidecar_binary: ptr::null_mut(),
        selector_counts: dummy_sel.as_mut_ptr(),
    };
    assert_eq!(
        valid.segment_sidecar_spans(0),
        Some([0..0, 0..0, 0..0, 0..0])
    );
    assert!(build_exec_args(&prog, &valid, &ptrs).is_ok());
    let ptrs_null_digits = ExecLaunchPointers {
        digits_lo: ptr::null_mut(),
        digits_hi: ptr::null_mut(),
        ..ptrs
    };
    assert!(build_exec_args(&prog, &valid, &ptrs_null_digits).is_ok());
    assert!(matches!(
        build_exec_args(&other_prog, &valid, &ptrs),
        Err(ExecError::Geometry("chunk does not match program"))
    ));
}

// keep: (c) CSR record-count compression preserves every nonzero domain count and segment sum
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "unit test verifies deterministic CSR packing"
)]
fn csr_record_packing_preserves_nonzero_domains() {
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
    let from_off =
        pack_expected_records_from_offsets(&[0, 0, 0, 0, 0, 3, 0, 5], &[0, 3, 0, 7]).unwrap();
    assert_eq!(from_off, packed);
    let mut raw_sel = [0_u64; SELECTOR_ROWS];
    raw_sel[1] = 10;
    let fin = finalize_selector_counts(raw_sel, 10, 16, 2).unwrap();
    assert_eq!(fin.counts[1], 10);
    assert_eq!(fin.counts[2], 6);
}
