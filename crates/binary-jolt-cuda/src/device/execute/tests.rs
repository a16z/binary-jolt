#[cfg(feature = "test-utils")]
mod timing;

use super::tape::LENGTH_SHIFT;
use std::ptr;

use binary_jolt_arith::bytecode::{MemoryCall, Mode};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Bytecode, BytecodeRow, Configuration, CycleFacts, Layout, Variant};
use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};

use super::{
    build_exec_args, finalize_selector_counts, pack_expected_records,
    pack_expected_records_from_offsets, port_call_to_port_cycle, unpack_port_sidecars,
    ExecCheckpoint, ExecChunkInput, ExecChunkSpec, ExecError, ExecFault, ExecInst,
    ExecLaunchPointers, ExecOp, ExecPortRecord, ExecPreparedChunk, ExecProgram, ExecRecordDomains,
    ExecRecordExpect, ExecRecordSpan, ExecSegment, ExecSegmentSpec, ExecSidecarCounts,
    ExecSidecarPortRaw, ExecStats, PackedRecords, EXEC_WORDS, NO_RECORD_DOMAIN, SELECTOR_ROWS,
};

#[cfg(feature = "test-utils")]
use super::{read_exec_raw_sidecars, ExecArena, ExecFaultCode, ExecUploadedChunk};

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

    // Aligned, nonwrapping RAM makes the relative and absolute word indices agree.
    for lowest in [0x8000_0001, u64::MAX - 7] {
        assert!(Layout::new_with_configuration(5, 16, lowest, config).is_err());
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

    let mut overlap = base_spec();
    overlap.segments[1].entry_ckpt = 0;
    assert!(matches!(
        ExecChunkInput::new(&prog, overlap),
        Err(ExecError::Geometry("adjacent checkpoint state mismatch"))
    ));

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
    let mut dummy_fault = ExecFault::default();
    let mut dummy_stats = ExecStats::default();
    let ptrs = ExecLaunchPointers {
        program: &raw const dummy_inst,
        checkpoints: &raw const dummy_ckpt,
        segments: &raw const dummy_seg,
        tape: &raw const dummy_u64,
        ports: ptr::null(),
        post_words: ptr::null(),
        expected_records: ptr::null(),
        record_scratch: &raw mut dummy_u16,
        decoded_tape: &raw mut dummy_u64,
        fault: &raw mut dummy_fault,
        stats: &raw mut dummy_stats,
        words: [&raw mut dummy_u64; EXEC_WORDS],
        index: &raw mut dummy_u32,
        ram_trace: &raw mut dummy_u64,
        bits0: &raw mut dummy_u64,
        bits1: &raw mut dummy_u64,
        sidecar_m: ptr::null_mut(),
        sidecar_port: ptr::null_mut(),
        sidecar_straddle: ptr::null_mut(),
        sidecar_binary: ptr::null_mut(),
        selector_counts: &raw mut dummy_u64,
    };
    assert!(build_exec_args(&prog, &valid, &ptrs).is_ok());
    assert!(matches!(
        build_exec_args(&other_prog, &valid, &ptrs),
        Err(ExecError::Geometry("chunk does not match program"))
    ));
    assert_eq!(
        build_exec_args(&prog, &valid, &ptrs)
            .unwrap()
            .reserved_words,
        [0; 2]
    );

    let prepared = ExecPreparedChunk::pack(&prog, base_spec()).unwrap();
    assert_eq!(prepared.admitted_rows(), 4);
    assert_eq!(prepared.cycles(), 4);
    assert_eq!(prepared.segment_count(), 2);
    assert_eq!(prepared.scratch_bytes() % 256, 0);
    assert!(prepared.scratch_bytes() >= prepared.upload_bytes());
    assert_eq!(
        prepared.upload_bytes(),
        prepared
            .h2d_breakdown(prog.resident_bytes())
            .per_chunk_bytes()
    );
}

// keep: (c) CSR record-count compression preserves every nonzero domain count and segment sum
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "unit test verifies deterministic CSR packing"
)]
fn csr_record_packing_preserves_nonzero_domains() {
    assert!(pack_expected_records(&[65_536], &[0], 1).is_err());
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
}

// keep: (c) cumulative fragment_record_offsets and cut.record_counts derive disjoint per-segment sidecar spans
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "unit test verifies deterministic prefix-offset sidecar spans and rejections"
)]
fn sidecar_offset_computation_from_fragment_record_offsets() {
    let layout = Layout::new_with_configuration(5, 16, 0x8000_0000, full_config()).unwrap();
    let (base, inv) = (0x1000_u64, BigintFlavour::from_slot(0, true).unwrap());
    let rows: Vec<_> = [
        (Some(Mode::Mul(MOpcode::MUL)), None),
        (Some(Mode::Cl(0)), None),
        (Some(Mode::Gf(1)), None),
        (None, Some(MemoryCall::Keccak(KeccakCall::KeccakFXor))),
        (None, Some(MemoryCall::Bigint(inv))),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (mode, call))| BytecodeRow {
        mode,
        call,
        pair: matches!(mode, Some(Mode::Gf(_))),
        ..row_at(base, i as u64, Variant::ADVICE, 2, 4, 6, 0)
    })
    .collect();
    // Domains: 1=Straddle, 2=M, 3/4=Binary, 5/6=Port, 7=Unassigned.
    let domains = ExecRecordDomains {
        starts: (0..5).map(|i| (base + i * 4, Some(i as u8 + 2))).collect(),
        straddles: [1; RecordType::STRADDLE_CLASSES],
        count: 8,
    };
    let prog = ExecProgram::build(
        &Bytecode::with_rows_for_test(rows, &layout),
        &layout,
        &domains,
    )
    .unwrap();
    let (d0, d2) = ([0, 2, 3, 1, 0, 1, 0, 0], [0, 1, 3, 2, 1, 0, 1, 0]);
    let dense: Vec<u64> = [d0, [0; 8], d2].into_iter().flatten().collect();
    let offsets: Vec<u64> = [[0; 8], d0, d0].into_iter().flatten().collect();
    let totals: Vec<u64> = (0..8).map(|i| d0[i] + d2[i]).collect();
    let packed = pack_expected_records_from_offsets(&offsets, &totals).unwrap();
    assert_eq!(
        packed,
        pack_expected_records(&dense, &[0, 8, 16], 8).unwrap()
    );

    let mk = |p: &PackedRecords, ports: Vec<ExecPortRecord>| {
        let pe = ports.len() as u32;
        ExecChunkSpec {
            checkpoints: [0, 10, 12, 24]
                .map(|row| ExecCheckpoint {
                    pc: base,
                    row,
                    ..Default::default()
                })
                .into(),
            segments: [
                (0, 0, pe.min(1)),
                (1, pe.min(1), pe.min(1)),
                (2, pe.min(1), pe),
            ]
            .map(|(i, port_start, port_end)| ExecSegmentSpec {
                entry_ckpt: i,
                exit_ckpt: i + 1,
                port_start,
                port_end,
                rec_span: p.spans[i as usize],
            })
            .into(),
            tape: Vec::new(),
            tape_origin: 0,
            ports,
            post_words: vec![0; 29],
            expected_records: p.entries.clone(),
            planned_rows: 24,
            cycles: 24,
            max_segment_rows: 1024,
            padding: None,
        }
    };
    let ports = vec![
        ExecPortRecord {
            cycle: 3,
            post_start: 0,
            post_count: 25,
        },
        ExecPortRecord {
            cycle: 15,
            post_start: 25,
            post_count: 4,
        },
    ];
    let mut overlap = mk(&packed, ports.clone());
    overlap.segments[2].port_start = 0;
    assert!(matches!(
        ExecChunkInput::new(&prog, overlap),
        Err(ExecError::Geometry("non-contiguous port range"))
    ));
    let chunk = ExecChunkInput::new(&prog, mk(&packed, ports.clone())).unwrap();
    let exp = ExecSidecarCounts {
        m: 6,
        port: 2,
        straddle: 3,
        binary: 4,
    };
    assert_eq!(chunk.sidecar_counts(), exp);
    let mut expected_m = [0_u64; MOpcode::ALL.len()];
    expected_m[MOpcode::MUL as usize] = 6;
    assert_eq!(chunk.m_counts, expected_m);
    assert_eq!(
        chunk.segment_sidecar_spans(0),
        Some([0..3, 0..1, 0..2, 0..1])
    );
    assert_eq!(
        chunk.segment_sidecar_spans(2),
        Some([3..6, 1..2, 2..3, 1..4])
    );

    let (mut bad0, mut non_mono, mut unassigned) = (offsets.clone(), totals.clone(), totals);
    (bad0[0], non_mono[1], unassigned[7]) = (1, 1, 1);
    assert!(pack_expected_records_from_offsets(&bad0, &unassigned).is_err());
    assert!(pack_expected_records_from_offsets(&offsets, &non_mono).is_err());
    let un = pack_expected_records_from_offsets(&offsets, &unassigned).unwrap();
    assert!(ExecChunkInput::new(&prog, mk(&un, ports)).is_err());
    assert!(ExecChunkInput::new(&prog, mk(&packed, Vec::new())).is_err());
}

// keep: (a) port sidecar unpacking computes exact writer xor_deltas and rejects malformed headers or selector sums
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "unit test checks port unpacking, xor deltas, and selector finalization"
)]
fn port_unpacking_and_selector_finalization() {
    let (tape, post): (Vec<u64>, Vec<u64>) = ((100..220).collect(), (500..560).collect());
    let mk = |call: PortCall, tape_off, cycle, post_start| {
        let (mut first_addr, mut pre_len, mut post_len, mut port_count) = ([0; 3], 0, 0, 0);
        for (i, p) in call.ports().enumerate() {
            first_addr[i] = 0x1000 * (i as u64 + 1);
            pre_len += p.words as u16;
            port_count += 1;
            if p.access.writes() {
                post_len = p.words as u16;
            }
        }
        ExecSidecarPortRaw {
            first_addr,
            tape_off,
            cycle,
            post_start,
            advice_code: call.advice_code() as u16,
            pre_len,
            post_len,
            port_count,
            _pad: 0,
        }
    };
    let inv = BigintFlavour::from_slot(0, true).unwrap();
    let raw = [
        mk(PortCall::Keccak(KeccakCall::KeccakFXor), 5, 11, 0),
        mk(PortCall::Keccak(KeccakCall::Sha3_256_64), 60, 22, 25),
        mk(PortCall::Bigint(inv), 80, 33, 29),
    ];
    let (calls, pre) = unpack_port_sidecars(&raw, &tape, &post).unwrap();
    let offs: Vec<_> = calls.iter().map(|c| c.pre_off).collect();
    assert_eq!((pre.len(), offs.as_slice()), (62, &[0, 42, 54][..]));

    let xor = |a: &[u64], b: &[u64]| a.iter().zip(b).map(|(x, y)| x ^ y).collect::<Vec<_>>();
    let cyc: Vec<_> = calls
        .iter()
        .map(|c| port_call_to_port_cycle(c, &pre, &post).unwrap())
        .collect();
    assert_eq!(
        (cyc[0].cycle, cyc[0].ports[0].pre_words.as_slice()),
        (11, &tape[5..30])
    );
    assert!(cyc[0].ports[1].xor_deltas.is_none());
    for (got, t, p) in [
        (&cyc[0].ports[0].xor_deltas, 5..30, 0..25),
        (&cyc[1].ports[2].xor_deltas, 68..72, 25..29),
        (&cyc[2].ports[1].xor_deltas, 84..88, 29..33),
    ] {
        assert_eq!(*got, Some(xor(&tape[t], &post[p])));
    }

    let tweaks: [fn(&mut ExecSidecarPortRaw); 5] = [
        |e| e.first_addr[2] = 1,
        |e| e._pad = 1,
        |e| e.pre_len = 41,
        |e| e.tape_off = 100,
        |e| e.advice_code = 0xffff,
    ];
    for tweak in tweaks {
        let mut bad = raw[0];
        tweak(&mut bad);
        assert!(unpack_port_sidecars(&[bad], &tape, &post).is_err());
    }

    let mut counts = [0_u64; SELECTOR_ROWS];
    (counts[0], counts[3]) = (7, 5);
    let fin = finalize_selector_counts(counts, 12, 32, 2).unwrap();
    assert_eq!((fin.counts[0], fin.counts[2], fin.counts[3]), (7, 20, 5));
    assert!(finalize_selector_counts(counts, 13, 32, 2).is_err());
}

// keep: (c) mixed-family device fixture matches CPU trace.expand across Zbc, Xgf128 (aliased pairs), all 13 RV64M edge paths, Zicclsm straddles, Keccak/Bigint ports, partial tail, and sidecar overflow
#[cfg(feature = "test-utils")]
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "device parity fixture builds a valid mixed-family ELF and compares every sidecar against CPU trace.expand"
)]
fn device_sidecars_match_cpu_expand_mixed_family_with_partial_tail() {
    use std::collections::HashMap;

    use binary_jolt_arith::{straddle::kind_code, BitsBuilder, TraceExponent};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_prover::{
        continuation::{scout_elf_chunks, RecordBudget},
        family::{DeviceCrossings, DeviceMRecords},
        plane::{CycleReader, DigitWord, WitnessReader},
        prover::ProverPreprocessing,
        test_programs::asm,
    };
    use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
    use binary_jolt_verifier::{
        admission::{
            descriptor::{rows, ContinuationScope},
            Admission, DescriptorPolicy,
        },
        program::{MachineConfig, ProgramMode},
        statement::Statement,
        whir::WhirBits,
    };
    use common::{
        constants::RAM_START_ADDRESS,
        jolt_device::{JoltDevice, MemoryConfig},
    };
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    use super::{
        read_committed_sheet, DeviceBinaryOp, DeviceMOp, DeviceStraddle, BINARY_KIND_CARRYLESS,
        BINARY_KIND_GF,
    };

    fn check_rows<D: DigitWord>(reader: CycleReader<'_, D>, arena: &ExecArena, cycles: usize) {
        use binary_jolt_kernels::source::layout::TraceLayout;

        let common = reader.common();
        let bits = common.bits().unwrap();
        let mut nonzero_delay = false;
        let words: [Vec<u64>; EXEC_WORDS] =
            std::array::from_fn(|col| arena.word_table(col).unwrap().to_host().unwrap());
        let index = arena.index_table().to_host().unwrap();
        let ram_trace = arena.ram_trace_table().to_host().unwrap();
        let mut expected = vec![[0; EXEC_WORDS]; cycles];
        reader.trace_words_into(0, &mut expected).unwrap();
        for (cycle, row) in expected.iter().enumerate() {
            let actual = words.each_ref().map(|column| column[cycle]);
            assert_eq!(actual, *row, "trace words at cycle {cycle}");
            assert_eq!(Some(u64::from(index[cycle])), reader.bytecode_index(cycle));
            let fetch = reader.port_fetch(cycle).unwrap();
            let ram = fetch.ram_index | (u64::from(fetch.variant.is_store()) << 63);
            assert_eq!(ram_trace[cycle], ram, "RAM trace at cycle {cycle}");
            if fetch.variant.access().is_none() && cycle + 1 < cycles {
                let low = u64::from(common.layout().pos(&bits[cycle]) & 7);
                assert_eq!(words[TraceLayout::prev_address()][cycle + 1], low);
                nonzero_delay |= low != 0;
            }
        }
        assert!(
            nonzero_delay,
            "exercise non-memory position in router input"
        );
    }

    // Covers classes absent from real blocks 26437503/25694235: Zbc, Xgf128 (with aliased
    // pairs), and all 13 RV64M opcodes incl. MIN/-1 overflow and div-by-0, plus straddles & ports.
    let enc = |op: u32, f7: u32, f3: u32, rd: u8, rs1: u8, rs2: u8| {
        (f7 << 25)
            | (u32::from(rs2) << 20)
            | (u32::from(rs1) << 15)
            | (f3 << 12)
            | (u32::from(rd) << 7)
            | op
    };
    let (mut words, scratch) = (Vec::new(), RAM_START_ADDRESS + 0x2000);
    for (rd, v) in [(10, scratch), (11, scratch + 256), (12, scratch + 512)] {
        words.extend([
            asm::addi(rd, 0, ((v >> 21) & 0x7ff) as i32),
            asm::slli(rd, rd, 11),
            asm::ori(rd, rd, ((v >> 10) & 0x7ff) as i32),
            asm::slli(rd, rd, 10),
            asm::ori(rd, rd, (v & 0x3ff) as i32),
        ]);
    }
    words.extend(
        [(15, 1), (16, -1), (17, 1), (19, 17), (20, -5)]
            .into_iter()
            .map(|(r, v)| asm::addi(r, 0, v))
            .chain((2_u8..8).map(|r| asm::addi(r, 0, i32::from(r) * 0x111)))
            .chain([asm::slli(15, 15, 63), asm::slli(17, 17, 31)]),
    );
    words.extend((0..8).map(|f3| enc(0x33, 1, f3, 21, 15, 19)));
    for f3 in [4, 5, 6, 7] {
        words.extend([enc(0x33, 1, f3, 21, 19, 0), enc(0x3b, 1, f3, 21, 19, 0)]);
    }
    words.extend([enc(0x33, 1, 4, 21, 15, 16), enc(0x33, 1, 6, 21, 15, 16)]);
    words.extend([0, 4, 5, 6, 7].map(|f3| enc(0x3b, 1, f3, 21, 17, 16)));
    words.extend([1, 2, 3].map(|f3| enc(0x33, 5, f3, 22, 15, 19)));
    words.extend((0..3).map(|f3| enc(0x0b, 0x60, f3, 6, 2, 4)));
    for (f3, rd, a, b) in [(0, 2, 2, 4), (1, 4, 2, 4), (2, 6, 2, 2), (1, 2, 2, 2)] {
        words.push(enc(0x0b, 0x60, f3, rd, a, b));
    }
    words.extend([
        asm::subw(26, 20, 19),
        asm::sllw(26, 20, 19),
        asm::srlw(26, 20, 19),
        asm::sraw(26, 20, 19),
        // The first JALR jumps to itself and overwrites x26 with its successor.
        asm::auipc(26, 0),
        asm::addi(26, 26, 8),
        asm::jalr(26, 26, 0),
        asm::sb(10, 20, 2),
        asm::lb(25, 10, 2),
        asm::lbu(25, 10, 2),
        asm::lb(0, 10, 2),
        asm::sh(10, 19, 7),
        asm::lh(25, 10, 7),
        asm::lhu(25, 10, 7),
        asm::lh(0, 10, 7),
    ]);
    for offset in 5..=7 {
        words.extend([
            asm::sw(10, 20, 16 + offset),
            asm::lw(25, 10, 16 + offset),
            asm::lwu(25, 10, 16 + offset),
            asm::lw(0, 10, 16 + offset),
        ]);
    }
    for offset in 1..=7 {
        words.extend([
            asm::sd(10, 15, 32 + offset),
            asm::ld(25, 10, 32 + offset),
            asm::ld(0, 10, 32 + offset),
        ]);
    }
    words.extend([
        asm::sd(10, 19, 0),
        asm::sd(11, 22, 0),
        KeccakCall::KeccakF.word(),
        KeccakCall::KeccakFXor.word(),
        KeccakCall::Sha3_256_64.word(),
        KeccakCall::Keccak256_64.word(),
    ]);
    for off in [0, 8, 16, 24] {
        let (r0, r1) = if off == 0 { (19, 25) } else { (0, 0) };
        words.extend([asm::sd(10, r0, off), asm::sd(11, r1, off)]);
    }
    words.extend([
        BigintFlavour::from_slot(1, false).unwrap().word(),
        BigintFlavour::from_slot(0, false).unwrap().word(),
        BigintFlavour::from_slot(0, true).unwrap().word(),
        asm::jolt_success(),
    ]);

    let (cfg, log_t, elf) = (
        full_config(),
        12_u8,
        build_elf64(&words, &[], StrtabOrder::GnuLd),
    );
    let mem = MemoryConfig {
        max_output_size: 16,
        stack_size: 256,
        heap_size: 1 << 16,
        program_size: Some(4096),
        ..MemoryConfig::default()
    };
    let row = rows::fixture_for_scope(cfg, ProgramMode::Committed, ContinuationScope::TestChunks)
        .unwrap();
    let adm = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let pre = preprocess_with_configuration(&elf, mem, DecodeMode::Strict, cfg).unwrap();
    let (mc, bc) = (
        pre.memory_config,
        pre.bytecode.with_continuations().unwrap(),
    );
    let mcfg = MachineConfig {
        program: ProgramMode::Committed,
        ..Default::default()
    };
    let prep = ProverPreprocessing::<WhirBits>::new_descriptor(
        bc.clone(),
        pre.image.clone(),
        mcfg,
        (),
        row.digest(),
        &adm,
        pre.entry_pc,
    )
    .unwrap();
    let stmt = Statement {
        continuation: None,
        device: JoltDevice::new(&mc),
    };
    let te = TraceExponent::try_from(u64::from(log_t)).unwrap();
    let chunks = scout_elf_chunks(&prep, &stmt, elf.clone(), mc, te, None).unwrap();
    let w = chunks[0].witness();
    let exec = trace_adapt(
        &elf,
        &[],
        &mc,
        DecodeMode::Strict,
        &bc,
        &pre.image,
        pre.entry_pc,
    )
    .unwrap()
    .trace;
    let (n, cycles) = (exec.source_rows, w.cycle_count());
    assert!(chunks.len() == 1 && n > 60 && n < cycles);

    let bd = RecordBudget::scout_domains_for(&prep, log_t).unwrap();
    let domains = ExecRecordDomains {
        starts: bd.starts().to_vec(),
        straddles: bd.straddles(),
        count: bd.count(),
    };
    let prog = ExecProgram::build(&bc, w.layout(), &domains).unwrap();
    let pc_dom: HashMap<u64, u8> = bd
        .starts()
        .iter()
        .filter_map(|&(pc, d)| d.map(|d| (pc, d)))
        .collect();
    let (bc_rows, lowest, cuts) = (bc.rows(), bc.lowest_address(), [0, 28, 62, n]);
    let mut regs = [0_u64; 32];
    regs.copy_from_slice(w.initial_registers());
    let wz = w
        .initial_ram()
        .iter()
        .find(|&&(i, _)| i == 0)
        .map_or(0, |&(_, v)| v);
    let (mut tape, mut ports, mut post) = (Vec::new(), Vec::new(), Vec::new());
    let (mut ckpts, mut offsets, mut seg_p) = (Vec::new(), Vec::new(), Vec::new());
    let (mut counts, mut pi, mut si, mut gi, mut cut) = (vec![0_u64; bd.count()], 0, 0, 0, 0);
    let mk_ck = |regs: &[u64; 32], pc, row, tc| {
        let mut r = [0_u64; 32];
        r[..31].copy_from_slice(&regs[1..32]);
        ExecCheckpoint {
            registers: r,
            pc,
            row,
            tape_cursor: tc,
            word_zero: wz,
        }
    };

    for (c, f) in exec.facts[..n].iter().enumerate() {
        let row = &bc_rows[f.bytecode_index as usize];
        if cut < 3 && c == cuts[cut] {
            ckpts.push(mk_ck(&regs, row.pc, c as u64, tape.len() as u64));
            offsets.extend_from_slice(&counts);
            seg_p.push(ports.len() as u32);
            cut += 1;
        }
        let v = row.variant.unwrap();
        let is_str = exec.straddles.get(si).is_some_and(|s| s.cycle == c);
        if is_str {
            let s = &exec.straddles[si];
            si += 1;
            tape.extend_from_slice(&s.words.pre_words);
            counts[usize::from(bd.straddles()[RecordType::straddle_ordinal(s.pair).unwrap()])] += 1;
        } else if v.access().is_some() {
            tape.push(f.ram_pre_value);
        } else if exec.ports.get(pi).is_some_and(|p| p.cycle == c) {
            for p in &exec.ports[pi].ports {
                tape.extend_from_slice(&p.pre_words);
                if let Some(ds) = &p.xor_deltas {
                    assert!(p.first_address > lowest);
                    let post_start = post.len() as u64;
                    post.extend(p.pre_words.iter().zip(ds).map(|(&pw, &d)| pw ^ d));
                    ports.push(ExecPortRecord {
                        cycle: c as u64,
                        post_start,
                        post_count: ds.len() as u64,
                    });
                }
            }
            pi += 1;
        }
        assert!(!v.is_store() || f.ram_word_index != 0);
        if !is_str {
            if let Some(&dom) = pc_dom.get(&row.pc) {
                counts[usize::from(dom)] += 1;
            }
        }
        if matches!(row.mode, Some(Mode::Gf(_))) {
            regs[usize::from(row.rd) + 1] = exec.gf_pairs[gi].rd_hi_post;
            gi += 1;
        }
        if row.rd != 0 && !v.is_store() && row.call.is_none() {
            regs[usize::from(row.rd)] = f.rd_post_value;
        }
    }
    assert_eq!(regs[1..32], w.final_registers()[1..32]);
    let end_pc = exec.facts[n - 1].next_pc;
    ckpts.push(mk_ck(&regs, end_pc, n as u64, tape.len() as u64));
    seg_p.push(ports.len() as u32);

    let packed = pack_expected_records_from_offsets(&offsets, &counts).unwrap();
    let segments = (0..3)
        .map(|i| ExecSegmentSpec {
            entry_ckpt: i as u32,
            exit_ckpt: (i + 1) as u32,
            port_start: seg_p[i],
            port_end: seg_p[i + 1],
            rec_span: packed.spans[i],
        })
        .collect();
    let stall = CycleFacts::stall(&bc, end_pc).unwrap();
    let pad = prog.build_padding(&bc, &stall, wz).unwrap();
    let mut prepared = ExecPreparedChunk::pack(
        &prog,
        ExecChunkSpec {
            checkpoints: ckpts,
            segments,
            tape,
            tape_origin: 0,
            ports,
            post_words: post.clone(),
            expected_records: packed.entries,
            planned_rows: n as u32,
            cycles: cycles as u32,
            max_segment_rows: 1024,
            padding: Some(pad),
        },
    )
    .unwrap();

    // Expected sidecars built directly from CPU `scout_elf_chunks` (`trace.expand`) witness.
    let mut exp_m = Vec::new();
    let ir = w.integer_records().unwrap();
    for op in MOpcode::ALL {
        for (&cycle, &advice) in ir.cycles(op).iter().zip(ir.advice(op)) {
            let bc_idx = exec.facts[cycle as usize].bytecode_index;
            exp_m.push(DeviceMOp {
                advice,
                cycle,
                bc_idx,
                opcode: op as u8,
                _pad: [0; 7],
            });
        }
    }
    exp_m.sort_by_key(|m| m.cycle);
    let view = match w.reader() {
        WitnessReader::Narrow(r) => r.common(),
        WitnessReader::Wide(r) => r.common(),
    };
    let mk_bin = |c: usize, kind, flavour, hi: [u64; 4]| {
        let cw = w.cycle_words(c).unwrap();
        let inc = w.layout().inc(&w.bits()[c]);
        DeviceBinaryOp {
            rs1: cw.rs1_value,
            rs2: cw.rs2_value,
            rd_pre: cw.rd_pre_value,
            inc,
            rs1_hi: hi[0],
            rs2_hi: hi[1],
            rd_hi_pre: hi[2],
            rd_hi_post: hi[3],
            cycle: c as u32,
            kind,
            flavour,
            _pad: [0; 2],
        }
    };
    let mut exp_bin = Vec::new();
    for &(c, fl) in view.carryless_calls().unwrap() {
        exp_bin.push(mk_bin(c, BINARY_KIND_CARRYLESS, fl, [0; 4]));
    }
    for (&(c, fl), gf) in view
        .gf_calls()
        .unwrap()
        .iter()
        .zip(view.gf_pairs().unwrap())
    {
        exp_bin.push(mk_bin(
            c,
            BINARY_KIND_GF,
            fl,
            [gf.rs1_hi, gf.rs2_hi, gf.rd_hi_pre, gf.rd_hi_post],
        ));
    }
    exp_bin.sort_by_key(|b| b.cycle);
    let exp_str: Vec<_> = exec
        .straddles
        .iter()
        .map(|s| {
            let cw = w.cycle_words(s.cycle).unwrap();
            let delta = s
                .words
                .xor_deltas
                .as_deref()
                .map_or([0, 0], |d| [d[0], d[1]]);
            DeviceStraddle {
                ram_index: exec.facts[s.cycle].ram_word_index,
                rd_pre: cw.rd_pre_value,
                inc: w.layout().inc(&w.bits()[s.cycle]),
                pre: [s.words.pre_words[0], s.words.pre_words[1]],
                delta,
                cycle: s.cycle as u32,
                kind_code: kind_code(s.pair.kind).unwrap(),
                offset: s.pair.offset,
                _pad: [0; 2],
            }
        })
        .collect();
    assert_eq!(
        (exp_m.len(), exec.ports.len(), exp_str.len(), exp_bin.len()),
        (23, 7, RecordType::STRADDLE_CLASSES, 10)
    );
    let mut seen = [false; RecordType::STRADDLE_CLASSES];
    for s in &exec.straddles {
        seen[RecordType::straddle_ordinal(s.pair).unwrap()] = true;
    }
    assert!(seen.into_iter().all(|covered| covered));

    // Admission places family records in spare columns after execution.
    // Rebuild every native bit (including zero spare bits) before that step.
    let builder = BitsBuilder::new(w.layout(), &bc).unwrap();
    let mut native = Vec::new();
    for sheet in 0..1 << w.layout().log_sheets() {
        let mut mask = [0_u64; 4];
        for col in (0..66).chain(w.layout().direct_columns().iter()) {
            if col / 256 == sheet {
                mask[col / 64 % 4] |= 1 << (col % 64);
            }
        }
        for cycle in 0..cycles {
            let fact = exec.facts[..n].get(cycle).unwrap_or(&stall);
            let bits = builder.bits_row_with_advice(fact, sheet).unwrap().bits;
            let committed = w.bits()[sheet * cycles + cycle];
            assert_eq!(bits, std::array::from_fn(|i| committed[i] & mask[i]));
            native.push(bits);
        }
    }
    check_word_zero(&exec.ports[0].ports[0].pre_words, &post[..25]);
    check_two_sheets();
    let Some(arena) = fixture_arena(&prog, &prepared) else {
        return;
    };
    let uploaded = run_fixture(&arena, &prog, &prepared, ExecFaultCode::None);
    match w.reader() {
        WitnessReader::Narrow(r) => check_rows(r, &arena, cycles),
        WitnessReader::Wide(r) => check_rows(r, &arena, cycles),
    }
    for (sheet, expected) in native.chunks_exact(cycles).enumerate() {
        let bits =
            read_committed_sheet(arena.ctx(), arena.committed_rows_table(), sheet, cycles).unwrap();
        assert_eq!(bits, expected);
    }
    let raw = read_exec_raw_sidecars(arena.ctx(), &uploaded, arena.scratch_table()).unwrap();
    assert_eq!(raw.m_ops, exp_m);
    assert_eq!(raw.straddles, exp_str);
    assert_eq!(raw.binary_ops, exp_bin);
    let selectors = prepared
        .finalize_selector_counts(raw.raw_selectors)
        .unwrap();
    assert_eq!(selectors.counts, *w.variant_cycles());
    let (calls, pre_words) = prepared.unpack_port_sidecars(&raw.raw_ports).unwrap();
    let got_ports: Vec<_> = calls
        .iter()
        .map(|c| port_call_to_port_cycle(c, &pre_words, &post).unwrap())
        .collect();
    assert_eq!(got_ports, exec.ports);
    let admission = super::context::projected_records(&arena, &prog, &prepared, &uploaded).unwrap();
    let mut expected_m = [0_u64; MOpcode::ALL.len()];
    for op in &exp_m {
        expected_m[usize::from(op.opcode)] += 1;
    }
    assert_eq!(admission.m_ops, DeviceMRecords::Resident(expected_m));
    let resident = read_exec_raw_sidecars(arena.ctx(), &uploaded, arena.scratch_table()).unwrap();
    assert_eq!(resident.m_ops, exp_m);
    assert_eq!(resident.straddles, exp_str);
    let mut expected_crossings = [0_u64; RecordType::STRADDLE_CLASSES];
    for s in &exec.straddles {
        expected_crossings[RecordType::straddle_ordinal(s.pair).unwrap()] += 1;
    }
    assert_eq!(
        admission.straddles,
        DeviceCrossings::Resident(Box::new(expected_crossings))
    );
    assert_eq!(admission.binary_ops, exp_bin);
    assert_eq!(resident.raw_ports, raw.raw_ports);
    let mut bigint_counts = [0_u32; BigintFlavour::COUNT];
    let mut hashes = Vec::new();
    let mut counts = [0_u32; 2];
    for (call, raw) in exec.ports.iter().zip(&raw.raw_ports) {
        match call.call {
            PortCall::Bigint(x) => bigint_counts[usize::from(x.index())] += 1,
            PortCall::Keccak(k) => {
                counts[KeccakPartition::of(k).index()] += 1;
                hashes.push(*raw);
            }
        }
    }
    assert_eq!(admission.resident_bigint_counts, bigint_counts);
    assert_eq!(admission.resident_keccak_counts, Some(counts));
    let (hash_calls, hash_pre) = prepared.unpack_port_sidecars(&hashes).unwrap();
    assert_eq!(admission.port_calls, hash_calls);
    assert_eq!(*admission.port_pre_words, hash_pre);
    assert_eq!(admission.selector_counts, selectors);
    drop(uploaded);

    assert!(prepared
        .chunk_mut_for_test()
        .shrink_segment_m_end_for_test(1));
    drop(run_fixture(
        &arena,
        &prog,
        &prepared,
        ExecFaultCode::SidecarOverflow,
    ));
    drop(arena);
}

#[cfg(feature = "test-utils")]
#[expect(
    clippy::unwrap_used,
    reason = "fail on all errors except a missing optional test device"
)]
fn fixture_arena(program: &ExecProgram, prepared: &ExecPreparedChunk) -> Option<ExecArena> {
    use crate::device::error::GpuError;
    use std::env;

    let arena = match ExecArena::new(
        0,
        prepared.cycles() as usize,
        program.zicclsm(),
        program.two_sheets(),
        program.resident_bytes(),
        prepared.scratch_bytes(),
    ) {
        Err(ExecError::Gpu(GpuError::NoDevice(_)))
            if env::var_os("BINARY_JOLT_REQUIRE_GPU").is_none() =>
        {
            return None
        }
        result => result.unwrap(),
    };
    program
        .upload_resident(arena.ctx(), arena.program_table())
        .unwrap();
    Some(arena)
}

#[cfg(feature = "test-utils")]
#[expect(
    clippy::unwrap_used,
    reason = "test launches one chunk and checks its sticky fault and coverage"
)]
fn run_fixture(
    arena: &ExecArena,
    program: &ExecProgram,
    prepared: &ExecPreparedChunk,
    expected: ExecFaultCode,
) -> ExecUploadedChunk {
    use super::{
        execute_segments_on_context, poison_exec_outputs, read_exec_status, upload_exec_chunk,
    };

    let ctx = arena.ctx();
    let scratch = arena.scratch_table();
    let uploaded = upload_exec_chunk(ctx, prepared, scratch).unwrap();
    assert!(upload_exec_chunk(ctx, prepared, scratch).is_err());
    let outputs = arena.outputs();
    poison_exec_outputs(ctx, program, &uploaded, &outputs, 0xa5).unwrap();
    let launch = |tables| {
        execute_segments_on_context(
            ctx,
            program,
            arena.program_table(),
            prepared,
            &uploaded,
            tables,
        )
    };
    let read_only = arena.index_table().clone().into_read_only();
    let mut bad = outputs;
    bad.index = &read_only;
    assert!(matches!(
        launch(&bad),
        Err(ExecError::Geometry("read-only executor output"))
    ));
    let mut alias = outputs;
    alias.words[1] = alias.words[0];
    assert!(matches!(
        launch(&alias),
        Err(ExecError::Geometry("aliased executor output"))
    ));
    launch(&outputs).unwrap();
    let (fault, stats) = read_exec_status(ctx, &uploaded, scratch).unwrap();
    assert_eq!(
        ExecFaultCode::from_raw(fault.code),
        Some(expected),
        "{fault:?}"
    );
    if expected == ExecFaultCode::None {
        assert_eq!(stats.covered_rows, u64::from(prepared.admitted_rows()));
        assert_eq!(stats.covered_segments, prepared.segment_count() as u64);
    }
    uploaded
}

#[cfg(feature = "test-utils")]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed test program with an aligned store and a high RAM digit on sheet one"
)]
fn check_two_sheets() {
    use binary_jolt_arith::BitsBuilder;

    use super::{
        execute_segments_on_context, read_committed_sheet, tape::corrupt_header_for_test,
        upload_exec_chunk,
    };

    const BASE: u64 = 0x1000;
    const LOWEST: u64 = 0x8000_0000;
    const HIGH: u64 = 0x2_4444;
    let layout = Layout::from_admitted_widths(
        5,
        18,
        LOWEST,
        Configuration::RV64I.with(Addon::Xgf128),
        &[5],
        &[6, 6, 6],
    )
    .unwrap();
    let rows = vec![
        row_at(BASE, 0, Variant::SD, 0, 0, 1, 0),
        row_at(BASE, 1, Variant::NOOP, 0, 0, 0, 0),
        row_at(BASE, 2, Variant::LOAD8_X0, 0, 0, 0, HIGH << 3),
        row_at(BASE, 3, Variant::NOOP, 0, 0, 0, 0),
        row_at(BASE, 4, Variant::SUCCESS, 0, 0, 0, 0),
        row_at(BASE, 5, Variant::LD, 0, 0, 1, 1),
        row_at(BASE, 6, Variant::LH, 0, 0, 1, (1 << 21) - 1),
        row_at(BASE, 7, Variant::ECALL, 0, 0, 0, 0),
        row_at(BASE, 8, Variant::JAL_X0, 0, 0, 0, 0),
        row_at(BASE, 9, Variant::LD, 0, 0, 1, u64::MAX - LOWEST),
        BytecodeRow {
            mode: Some(Mode::Gf(0)),
            pair: true,
            ..row_at(BASE, 10, Variant::ADVICE, 3, 4, 6, 0)
        },
    ];
    let bc = Bytecode::with_rows_for_test(rows, &layout);
    let domains = ExecRecordDomains {
        starts: vec![],
        straddles: [0; RecordType::STRADDLE_CLASSES],
        count: 1,
    };
    let program = ExecProgram::build(&bc, &layout, &domains).unwrap();
    assert!(program.two_sheets() && !program.zicclsm());
    let checkpoint = |index: u64, row, tape_cursor, word_zero| {
        let mut registers = [0; 32];
        registers[0] = 0x55;
        ExecCheckpoint {
            registers,
            pc: BASE + 4 * index,
            row,
            tape_cursor,
            word_zero,
        }
    };
    let segment = |i| ExecSegmentSpec {
        entry_ckpt: i,
        exit_ckpt: i + 1,
        ..Default::default()
    };
    let entry = checkpoint(0, 0, 0, 0x33);
    let mut spec = ExecChunkSpec {
        checkpoints: vec![
            entry,
            entry,
            checkpoint(1, 1, 1, 0x55),
            checkpoint(4, 4, 2, 0x55),
        ],
        segments: vec![segment(0), segment(1), segment(2)],
        tape: vec![0x33, u64::MAX],
        tape_origin: 0,
        ports: vec![],
        post_words: vec![],
        expected_records: vec![],
        planned_rows: 4,
        cycles: 4,
        max_segment_rows: 3,
        padding: None,
    };
    let mut prepared = ExecPreparedChunk::pack(&program, spec.clone()).unwrap();
    let Some(arena) = fixture_arena(&program, &prepared) else {
        return;
    };
    assert!(arena.word_table(6).is_none() && arena.word_table(7).is_none());
    let uploaded = run_fixture(&arena, &program, &prepared, ExecFaultCode::None);
    assert_eq!(
        arena.word_table(3).unwrap().to_host().unwrap(),
        [0x33, 0x55, u64::MAX, 0x55]
    );
    let builder = BitsBuilder::new(&layout, &bc).unwrap();
    let read = |sheet, cycles| {
        read_committed_sheet(arena.ctx(), arena.committed_rows_table(), sheet, cycles).unwrap()
    };
    for sheet in 0..2 {
        for (i, bits) in read(sheet, 4).into_iter().enumerate() {
            let mut fact = CycleFacts {
                bytecode_index: i as u32,
                ..Default::default()
            };
            if i == 0 {
                fact.rd_pre_value = 0x55;
                fact.ram_pre_value = 0x33;
                fact.ram_post_value = 0x55;
            } else if i == 2 {
                fact.ram_word_index = HIGH;
                fact.ram_pre_value = u64::MAX;
                fact.ram_post_value = u64::MAX;
            }
            assert_eq!(
                bits,
                builder.bits_row_with_advice(&fact, sheet).unwrap().bits
            );
        }
    }
    // Identical geometry does not authorize replacing a live upload or replaying
    // its bytes with the next chunk's host metadata.
    let mut other = spec.clone();
    other.tape[1] = u64::MAX - 1;
    let other = ExecPreparedChunk::pack(&program, other).unwrap();
    assert_eq!(other.upload_bytes(), prepared.upload_bytes());
    assert_eq!(other.scratch_bytes(), prepared.scratch_bytes());
    assert!(matches!(
        upload_exec_chunk(arena.ctx(), &other, arena.scratch_table()),
        Err(ExecError::Geometry("scratch already holds a live upload"))
    ));
    assert!(matches!(
        execute_segments_on_context(
            arena.ctx(),
            &program,
            arena.program_table(),
            &other,
            &uploaded,
            &arena.outputs(),
        ),
        Err(ExecError::Geometry(
            "uploaded inputs do not match prepared chunk"
        ))
    ));
    drop(uploaded);
    let next = run_fixture(&arena, &program, &other, ExecFaultCode::None);
    assert_eq!(
        arena.word_table(3).unwrap().to_host().unwrap(),
        [0x33, 0x55, u64::MAX - 1, 0x55]
    );
    drop(next);

    prepared.chunk_mut_for_test().segments[2].output_offset = 0;
    drop(run_fixture(
        &arena,
        &program,
        &prepared,
        ExecFaultCode::Geometry,
    ));
    prepared.chunk_mut_for_test().segments[2].output_offset = 1;

    // The only literal is a discarded load. Exit register equality alone cannot detect corruption.
    // Keep the allocation intact but truncate the wide pair to one u32.
    let base = prepared.chunk_mut_for_test().packed_tape[0] & ((1u64 << LENGTH_SHIFT) - 1);
    for offset in [base | (1u64 << LENGTH_SHIFT), 0, u64::MAX] {
        corrupt_header_for_test(&mut prepared.chunk_mut_for_test().packed_tape, offset);
        drop(run_fixture(
            &arena,
            &program,
            &prepared,
            ExecFaultCode::Geometry,
        ));
    }
    spec.cycles = 1;
    spec.planned_rows = 0;
    spec.segments.truncate(1);
    spec.checkpoints = vec![checkpoint(4, 0, 0, 0x33); 2];
    spec.tape.clear();
    let stall = CycleFacts::stall(&bc, BASE + 16).unwrap();
    spec.padding = Some(program.build_padding(&bc, &stall, 0x33).unwrap());
    let empty = ExecPreparedChunk::pack(&program, spec.clone()).unwrap();
    let uploaded = run_fixture(&arena, &program, &empty, ExecFaultCode::None);
    for sheet in 0..2 {
        assert_eq!(
            read(sheet, 1)[0],
            builder.bits_row_with_advice(&stall, sheet).unwrap().bits
        );
    }
    drop(uploaded);

    spec.planned_rows = 1;
    spec.padding = None;
    for (index, fault) in [
        (2, ExecFaultCode::TapeExhausted),
        (4, ExecFaultCode::ExitMismatch),
        (5, ExecFaultCode::UnalignedAccess),
        (6, ExecFaultCode::AddressOutsideRam),
        (7, ExecFaultCode::InvalidInstruction),
        (8, ExecFaultCode::EndedWithoutHalt),
        (9, ExecFaultCode::OutOfBounds),
        (10, ExecFaultCode::BinaryRegisterPair),
        (32, ExecFaultCode::PcOutsideProgram),
    ] {
        spec.checkpoints = vec![
            checkpoint(index, 0, 0, 0x33),
            checkpoint(index + 1, 1, 0, 0x33),
        ];
        let bad = ExecPreparedChunk::pack(&program, spec.clone()).unwrap();
        drop(run_fixture(&arena, &program, &bad, fault));
    }
}

// Real guest ports start above the I/O aperture. Relocate the traced KeccakF
// input and output to RAM word zero to exercise the replay checkpoint update.
#[cfg(feature = "test-utils")]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "known two-word store and 25-word port in an eight-cycle fixture"
)]
fn check_word_zero(pre: &[u64], post: &[u64]) {
    use super::tape::corrupt_header_for_test;

    const BASE: u64 = 0x1000;
    const LOWEST: u64 = 0x8000_0000;
    const PREFIX: u64 = 8191;
    let layout = Layout::new_with_configuration(5, 16, LOWEST, full_config()).unwrap();
    let mut rows: Vec<_> = (0..8)
        .map(|i| row_at(BASE, i, Variant::NOOP, 0, 0, 0, 0))
        .collect();
    rows[3] = row_at(BASE, 3, Variant::SH, 0, 0, 1, 7);
    rows[5] = BytecodeRow {
        call: Some(MemoryCall::Keccak(KeccakCall::KeccakF)),
        ..row_at(BASE, 5, Variant::ADVICE, 10, 0, 0, 0)
    };
    let bc = Bytecode::with_rows_for_test(rows, &layout)
        .with_continuations()
        .unwrap();
    let domains = ExecRecordDomains {
        starts: vec![(BASE + 20, Some(2))],
        straddles: [1; RecordType::STRADDLE_CLASSES],
        count: 3,
    };
    let program = ExecProgram::build(&bc, &layout, &domains).unwrap();
    let filler = CycleFacts {
        bytecode_index: bc.pad_index().unwrap() as u32,
        next_pc: bc.pad_pc().unwrap(),
        ..CycleFacts::default()
    };
    let pad = program.build_padding(&bc, &filler, post[0]).unwrap();
    let mut slot = None;
    for (start, changed) in [(0_u64, 0xaa_u64), (1, 0x55)] {
        let active = 7 - start;
        let store = 3 - start;
        let port = 5 - start;
        let delta = [changed << 56, changed];
        let before = [pre[0] ^ delta[0], pre[1] ^ delta[1]];
        // The first store operand occupies the last possible wide literal
        // (u32 offset 16,382). Its neighbor starts the partial decode tile.
        let mut tape: Vec<_> = (0..PREFIX).map(|i| u64::MAX - i).collect();
        tape.extend(before);
        tape.extend_from_slice(pre);
        let mut registers = [0; 32];
        registers[0] = (pre[0] >> 56) | ((pre[1] & 0xff) << 8);
        registers[9] = LOWEST;
        let ckpt = |row, tape_cursor, word_zero| ExecCheckpoint {
            registers,
            pc: BASE + 4 * (start + row),
            row,
            tape_cursor,
            word_zero,
        };
        let end = tape.len() as u64;
        let checkpoints = vec![
            ckpt(0, PREFIX, before[0]),
            ckpt(store + 1, PREFIX + 2, pre[0]),
            ckpt(port + 1, end, post[0]),
            ckpt(active, end, post[0]),
        ];
        let segments = (0..3)
            .map(|i| ExecSegmentSpec {
                entry_ckpt: i,
                exit_ckpt: i + 1,
                port_start: u32::from(i == 2),
                port_end: u32::from(i >= 1),
                rec_span: ExecRecordSpan {
                    start: i,
                    end: (i + 1).min(2),
                    total: u32::from(i < 2),
                },
            })
            .collect();
        let mut prepared = ExecPreparedChunk::pack(
            &program,
            ExecChunkSpec {
                checkpoints,
                segments,
                tape,
                tape_origin: 0,
                ports: vec![ExecPortRecord {
                    cycle: port,
                    post_start: 0,
                    post_count: 25,
                }],
                post_words: post.to_vec(),
                expected_records: vec![
                    ExecRecordExpect {
                        domain: 1,
                        count: 1,
                    },
                    ExecRecordExpect {
                        domain: 2,
                        count: 1,
                    },
                ],
                planned_rows: active as u32,
                cycles: 8,
                max_segment_rows: 4,
                padding: Some(pad.clone()),
            },
        )
        .unwrap();
        if slot.is_none() {
            slot = fixture_arena(&program, &prepared);
        }
        let Some(arena) = &slot else {
            continue;
        };
        let uploaded = run_fixture(arena, &program, &prepared, ExecFaultCode::None);
        let raw = read_exec_raw_sidecars(arena.ctx(), &uploaded, arena.scratch_table()).unwrap();
        assert_eq!(raw.straddles.len(), 1);
        let straddle = raw.straddles[0];
        assert_eq!(
            (straddle.ram_index, straddle.offset, straddle.cycle),
            (0, 7, store as u32)
        );
        assert_eq!((straddle.pre, straddle.delta), (before, delta));
        let call = prepared
            .unpack_port_sidecar_entry(&raw.raw_ports[0])
            .unwrap();
        assert_eq!(call.ports[0].first_address, LOWEST);
        assert_eq!(call.ports[0].pre_words, pre);
        let column = |n| arena.word_table(n).unwrap().to_host().unwrap();
        let ram = column(3);
        let addr = column(6);
        let ft = column(7);
        let index = arena.index_table().to_host().unwrap();
        for i in 0..8 {
            let pc_index = start + i as u64;
            assert_eq!(
                ram[i],
                match pc_index {
                    0..=3 => before[0],
                    4..=5 => pre[0],
                    _ => post[0],
                }
            );
            assert_eq!(addr[i], if pc_index == 4 { 7 } else { 0 });
            assert_eq!(ft[i], if i < 2 { 0 } else { BASE + 4 * (pc_index - 1) });
            assert_eq!(
                index[i],
                if pc_index < 7 {
                    pc_index as u32
                } else {
                    filler.bytecode_index
                }
            );
        }
        drop(uploaded);
        prepared.chunk_mut_for_test().ports[0].post_count = 24;
        drop(run_fixture(
            arena,
            &program,
            &prepared,
            ExecFaultCode::PortOutput,
        ));
        prepared.chunk_mut_for_test().ports[0].post_count = 25;
        prepared.chunk_mut_for_test().expected_records[0].count = 2;
        drop(run_fixture(
            arena,
            &program,
            &prepared,
            ExecFaultCode::RecordCountMismatch,
        ));
        prepared.chunk_mut_for_test().expected_records[0].count = 1;
        corrupt_header_for_test(
            &mut prepared.chunk_mut_for_test().packed_tape,
            if start == 0 { 0 } else { u64::MAX },
        );
        drop(run_fixture(
            arena,
            &program,
            &prepared,
            ExecFaultCode::Geometry,
        ));
    }
}

// keep: (d) GPU tape codes must address the last wide pair, reset per group, and cover partial groups.
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "the test decodes every reference from a known valid packed tape"
)]
fn tape_groups_round_trip_full_dictionary_and_partial_tail() {
    const GROUP: usize = 8192;
    use super::tape::TapePool;
    let pool = TapePool::default();
    assert_eq!(&**super::tape::pack(&pool, &[]).unwrap(), &[0_u64; 0]);
    let mut tape: Vec<u64> = (0..GROUP as u64).map(|i| u64::MAX - i).collect();
    let first_wide = u64::from(u32::MAX) + 1;
    tape.extend([0, 32767, 32768, first_wide, 32768, u64::MAX, u64::MAX]);
    let packed = super::tape::pack(&pool, &tape).unwrap();
    let groups = tape.len().div_ceil(GROUP);
    let half = |i: usize| (packed[i / 2] >> (32 * (i % 2))) as u32;
    for (i, &expected) in tape.iter().enumerate() {
        let code = (packed[groups + i / 4] >> (16 * (i % 4))) as u16;
        let header = packed[i / GROUP];
        let base = header & ((1u64 << LENGTH_SHIFT) - 1);
        let literals = header >> LENGTH_SHIFT;
        assert_eq!(literals, if i < GROUP { 16384 } else { 5 });
        let offset = base as usize + usize::from(code & 0x3fff);
        if code >= 0x8000 {
            assert!(offset + usize::from(code >= 0xc000) < (base + literals) as usize);
        }
        let decoded = match code >> 14 {
            2 => u64::from(half(offset)),
            3 => u64::from(half(offset)) | (u64::from(half(offset + 1)) << 32),
            _ => u64::from(code),
        };
        assert_eq!(decoded, expected, "word {i}");
    }
    let ptr = packed.as_ptr();
    let second = super::tape::pack(&pool, &[42]).unwrap();
    assert_ne!(second.as_ptr(), ptr);
    drop(packed);
    let reused = super::tape::pack(&pool, &[42]).unwrap();
    assert_eq!(reused.as_ptr(), ptr);
    assert_eq!(&**reused, &**second);
}

// keep: (c) slab splits and sparse count batches must preserve every absolute offset.
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "known batch boundaries"
)]
fn parallel_fragment_gather_matches_serial_prefixes() {
    let mut dense = Vec::new();
    let mut offsets = Vec::new();
    let mut totals = [0_u64; 3];
    let mut starts = Vec::new();
    for i in 0..515 {
        offsets.extend(totals);
        starts.push(dense.len() as u64);
        for (domain, total) in totals.iter_mut().enumerate() {
            let count = if i % 5 == 0 {
                0
            } else {
                (i + domain) as u64 % 3
            };
            *total += count;
            dense.push(count);
        }
    }
    let slices: Vec<_> = dense
        .as_chunks::<3>()
        .0
        .iter()
        .map(|row| &row[..row[0] as usize])
        .collect();
    let expected = slices.concat();
    assert_eq!(
        super::tape::gather(&slices, expected.len()).unwrap(),
        expected
    );
    assert_eq!(
        pack_expected_records_from_offsets(&offsets, &totals).unwrap(),
        pack_expected_records(&dense, &starts, 3).unwrap()
    );
    assert!(super::tape::gather(&slices, expected.len() - 1).is_err());
    assert!(super::tape::gather(&slices, expected.len() + 1).is_err());
    offsets[256 * 3] = 0;
    assert!(pack_expected_records_from_offsets(&offsets, &totals).is_err());
}

// keep: (e) executor indicators must avoid inc and stay inside the native sheets.
#[test]
#[expect(clippy::unwrap_used, reason = "valid sheet-local indicator chunks")]
fn bit_chunks_exclude_increment_and_unallocated_sheets() {
    use super::pack_bit_chunks;
    use binary_jolt_arith::Chunk;

    let pack = |start, sheets| pack_bit_chunks(&[Chunk::new(start, 6).unwrap()], sheets);
    assert!(pack(63, 1).is_err());
    assert!(pack(64, 1).is_ok());
    assert!(pack(193, 1).is_ok());
    assert!(pack(256, 1).is_err());
    assert!(pack(449, 2).is_ok());
    assert!(pack(512, 2).is_err());
}
