//! Controlled workloads for the arena judge's production entry.
use std::env;
use std::error::Error;
use std::time::Instant;

use binary_jolt_arith::bytecode::Mode;
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Bytecode, BytecodeRow, CycleFacts, Layout, Variant};

use super::{full_config, row_at};
use crate::device::execute::{
    execute_segments_on_context, poison_exec_outputs, read_exec_raw_sidecars, read_exec_status,
    upload_exec_chunk, ExecArena, ExecCheckpoint, ExecChunkSpec, ExecPreparedChunk, ExecProgram,
    ExecRecordDomains, ExecRecordExpect, ExecRecordSpan, ExecSegmentSpec, SELECTOR_ROWS,
};

const CYCLES: u32 = 1 << 26;
const SEGMENT: u32 = 1024;
const BASE: u64 = 0x1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Uniform,
    LongSegment,
    TenPercent,
    MulEven,
    MulOneLane,
    ZeroTape,
    RandomTape,
}

fn ram_word(case: Case, index: u64) -> u64 {
    if case != Case::RandomTape {
        return 0;
    }
    // SplitMix64 gives distinct, reproducible words for consecutive indices.
    let mut x = (index + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn loop_body(case: Case) -> Vec<BytecodeRow> {
    let mut rows = match case {
        Case::Uniform | Case::LongSegment | Case::TenPercent => {
            vec![row_at(BASE, 0, Variant::JAL_X0, 0, 0, 0, 4)]
        }
        // The 32-segment loop performs the same 1,024 multiplications either
        // in the first lane or in the first 32 rows of every lane.
        Case::MulEven | Case::MulOneLane => (0..32 * SEGMENT - 1)
            .map(|i| {
                let mul = if case == Case::MulEven {
                    i % SEGMENT < 32
                } else {
                    i < SEGMENT
                };
                if mul {
                    BytecodeRow {
                        mode: Some(Mode::Mul(MOpcode::MUL)),
                        ..row_at(BASE, u64::from(i), Variant::ADVICE, 0, 0, 2, 0)
                    }
                } else {
                    row_at(BASE, u64::from(i), Variant::NOOP, 0, 0, 0, 0)
                }
            })
            .collect(),
        // Each load reads a new RAM address. Tapes differ only in RAM contents.
        Case::ZeroTape | Case::RandomTape => vec![
            row_at(BASE, 0, Variant::LOAD8_X0, 0, 1, 0, 0),
            row_at(BASE, 1, Variant::LOAD8_X0, 0, 1, 0, 8),
            row_at(BASE, 2, Variant::ADD, 1, 0, 1, 16),
        ],
    };
    let mut back = row_at(BASE, rows.len() as u64, Variant::JAL_X0, 0, 0, 0, 0);
    back.imm = BASE.wrapping_sub(back.pc);
    back.pc_plus_imm = BASE;
    rows.push(back);
    rows
}

#[expect(clippy::print_stdout, reason = "one rental log line per fixture")]
fn measure(case: Case) -> Result<(), Box<dyn Error>> {
    let config = full_config();
    let layout = Layout::new_with_configuration(16, 25, 0x8000_0000, config)?;
    let rows = loop_body(case);
    let period = rows.len() as u32;
    let planned_rows = if case == Case::TenPercent {
        CYCLES / 10
    } else {
        CYCLES
    };
    let mut starts = Vec::new();
    let mut selectors = [0_u64; SELECTOR_ROWS];
    for (i, row) in rows.iter().enumerate() {
        let selector = config
            .selector(row.variant.ok_or("variant")?)
            .ok_or("selector")?;
        *selectors.get_mut(selector).ok_or("selector index")? +=
            u64::from((planned_rows - i as u32).div_ceil(period));
        if row.mode.is_some() {
            starts.push((row.pc, Some(1)));
        }
    }
    let bc = Bytecode::with_rows_for_test(rows, &layout).with_continuations()?;
    let program = ExecProgram::build(
        &bc,
        &layout,
        &ExecRecordDomains {
            starts,
            straddles: [0; RecordType::STRADDLE_CLASSES],
            count: 2,
        },
    )?;
    let padding = if planned_rows < CYCLES {
        Some(program.build_padding(
            &bc,
            &CycleFacts {
                bytecode_index: bc.pad_index().ok_or("pad index")? as u32,
                next_pc: bc.pad_pc().ok_or("pad pc")?,
                ..CycleFacts::default()
            },
            0,
        )?)
    } else {
        None
    };
    let loads = matches!(case, Case::ZeroTape | Case::RandomTape);
    let checkpoint = |row: u32| {
        let mut registers = [0; 32];
        let cursor = if loads { u64::from(row / 2) } else { 0 };
        registers[0] = cursor * 8;
        ExecCheckpoint {
            row: u64::from(row),
            pc: BASE + 4 * u64::from(row % period),
            tape_cursor: cursor,
            word_zero: ram_word(case, 0),
            registers,
        }
    };
    let mut checkpoints = vec![checkpoint(0)];
    let mut segments = Vec::new();
    let mut expected_records = Vec::new();
    let mut row = 0;
    let mut max_segment_rows = 0;
    for i in 0..planned_rows.div_ceil(SEGMENT) {
        // Reassign 252 aligned prefixes of 256 rows to the first lane.
        let len = match (case, i) {
            (Case::LongSegment, 0) => 65536,
            (Case::LongSegment, 1..=252) => 768,
            _ => SEGMENT.min(planned_rows - row),
        };
        max_segment_rows = max_segment_rows.max(len);
        row += len;
        checkpoints.push(checkpoint(row));
        let total = match case {
            Case::MulEven => 32,
            Case::MulOneLane if i % 32 == 0 => SEGMENT,
            _ => 0,
        };
        let start = expected_records.len() as u32;
        if total > 0 {
            expected_records.push(ExecRecordExpect {
                domain: 1,
                count: total as u16,
            });
        }
        segments.push(ExecSegmentSpec {
            entry_ckpt: i,
            exit_ckpt: i + 1,
            rec_span: ExecRecordSpan {
                start,
                end: expected_records.len() as u32,
                total,
            },
            ..ExecSegmentSpec::default()
        });
    }
    assert_eq!(row, planned_rows);
    let tape_len = if loads { u64::from(CYCLES / 2) } else { 0 };
    let spec = ExecChunkSpec {
        checkpoints,
        segments,
        expected_records,
        padding,
        max_segment_rows,
        planned_rows,
        cycles: CYCLES,
        tape_origin: 0,
        tape: (0..tape_len).map(|i| ram_word(case, i)).collect(),
        ports: Vec::new(),
        post_words: Vec::new(),
    };
    let fresh = spec.clone();
    let start = Instant::now();
    let first = ExecPreparedChunk::pack(&program, fresh)?;
    let cold_ms = start.elapsed().as_secs_f64() * 1e3;
    drop(first);
    let start = Instant::now();
    let prepared = ExecPreparedChunk::pack(&program, spec)?;
    let pack_ms = start.elapsed().as_secs_f64() * 1e3;
    let arena = ExecArena::new(
        0,
        CYCLES as usize,
        program.zicclsm(),
        program.two_sheets(),
        program.resident_bytes(),
        prepared.scratch_bytes(),
    )?;
    let ctx = arena.ctx();
    program.upload_resident(ctx, arena.program_table())?;
    ctx.sync()?;
    let start = Instant::now();
    let uploaded = upload_exec_chunk(ctx, &prepared, arena.scratch_table())?;
    ctx.sync()?;
    let upload_ms = start.elapsed().as_secs_f64() * 1e3;
    let outputs = arena.outputs();
    let mut samples = [0.0_f64; 5];
    let mut warmup = 0.0;
    for time in std::iter::once(&mut warmup).chain(&mut samples) {
        poison_exec_outputs(ctx, &program, &uploaded, &outputs, 0xa5)?;
        ctx.sync()?;
        let start = Instant::now();
        execute_segments_on_context(
            ctx,
            &program,
            arena.program_table(),
            &prepared,
            &uploaded,
            &outputs,
        )?;
        ctx.sync()?;
        *time = start.elapsed().as_secs_f64() * 1e3;
        let (fault, stats) = read_exec_status(ctx, &uploaded, arena.scratch_table())?;
        assert_eq!(fault.code, 0, "{case:?} {fault:?}");
        assert_eq!(stats.covered_rows, u64::from(planned_rows));
        assert_eq!(stats.covered_segments, prepared.segment_count() as u64);
    }
    let sidecars = read_exec_raw_sidecars(ctx, &uploaded, arena.scratch_table())?;
    assert_eq!(sidecars.raw_selectors, selectors);
    assert_eq!(sidecars.m_ops.len(), prepared.sidecar_counts().m as usize);
    for (i, op) in sidecars.m_ops.iter().enumerate() {
        let burst = if case == Case::MulEven { 32 } else { SEGMENT };
        let ordinal = i as u32;
        let cycle = ordinal / burst * (32 * burst) + ordinal % burst;
        assert_eq!((op.cycle, op.bc_idx, op.advice), (cycle, cycle % period, 0));
    }
    if loads {
        let ram = arena.word_table(3).ok_or("RAM column")?.to_host()?;
        for (i, group) in ram.as_chunks::<4>().0.iter().enumerate() {
            let j = 2 * i as u64;
            assert_eq!(
                *group,
                [
                    ram_word(case, j),
                    ram_word(case, j + 1),
                    ram_word(case, 0),
                    ram_word(case, 0)
                ]
            );
        }
    }
    if period == 2 {
        let indices = arena.index_table().to_host()?;
        let (active, tail) = indices.split_at(planned_rows as usize);
        assert!(active
            .iter()
            .enumerate()
            .all(|(i, &index)| index == (i % 2) as u32));
        assert!(tail.iter().all(|&index| index == period));
    }
    let mut sorted = samples;
    sorted.sort_by(f64::total_cmp);
    println!(
        "arena_timing case={case:?} rows={planned_rows} segments={} max_rows={max_segment_rows} \
         raw_tape_bytes={} packed_tape_bytes={} upload_bytes={} cold_pack_ms={cold_ms:.3} \
         warm_pack_ms={pack_ms:.3} upload_ms={upload_ms:.3} pack_upload_ms={:.3} \
         kernel_ms={:.3} samples_ms={samples:.3?} fault=0 coverage=ok selectors=ok",
        prepared.segment_count(),
        tape_len * 8,
        prepared.h2d_breakdown(0).tape_bytes,
        prepared.upload_bytes(),
        pack_ms + upload_ms,
        sorted[2]
    );
    Ok(())
}

// keep: (c) production arena coverage and selectors hold across workload skew and tape entropy.
#[test]
fn arena_segment_skew_and_tape_entropy() -> Result<(), Box<dyn Error>> {
    if env::var_os("BINARY_JOLT_REQUIRE_GPU").is_some() {
        for case in [
            Case::Uniform,
            Case::LongSegment,
            Case::TenPercent,
            Case::MulEven,
            Case::MulOneLane,
            Case::ZeroTape,
            Case::RandomTape,
        ] {
            measure(case)?;
        }
    }
    Ok(())
}
