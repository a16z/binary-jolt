//! Temporary rental parity and timing runner for single-pass device segment
//! execution (`binary_jolt_cuda::device::execute`). Deleted by the wiring lane.

#![cfg(feature = "cuda")]

use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    runner::run()
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "temporary rental parity runner prints per-chunk parity, H2D bytes, and CUDA event timing"
)]
mod runner {
    use std::error::Error;
    use std::fmt::{Debug, Write as _};
    use std::fs;
    use std::hint::black_box;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    use binary_jolt_arith::bytecode::Mode;
    use binary_jolt_arith::straddle::kind_code;
    use binary_jolt_arith::{
        BitsBuilder, BitsRow, Bytecode, CycleFacts, Layout, LOG_T_MAX, WORD_BYTES,
    };
    use binary_jolt_cuda::device::execute::{
        pack_expected_records, port_call_to_port_cycle, CheckedPadding, DeviceBinaryOp,
        DeviceExecutor, DeviceMOp, DeviceStraddle, ExecCheckpoint, ExecChunkInput, ExecChunkSpec,
        ExecPortRecord, ExecProbe, ExecProgram, ExecRecordDomains, ExecRunOutput, ExecSegmentSpec,
        BINARY_KIND_CARRYLESS, BINARY_KIND_GF, SELECTOR_ROWS,
    };
    use binary_jolt_isa::{DecodeMode, PortCycle};
    use binary_jolt_kernels::source::layout::{DigitPacker, TraceLayout};
    use binary_jolt_prover::continuation::ChunkBuilder;
    use binary_jolt_prover::prover::ProverPreprocessing;
    use binary_jolt_recursion::ethblock_memory::{expected_output_bytes, RESULT_BYTES};
    use binary_jolt_recursion::ETHEREUM_BLOCK_MEMORY;
    use binary_jolt_tracer::segment::{
        Census, ExpandEvent, ExpandStep, Fragment, FragmentExpander, PortRecord, RecordDomains,
        ReplayState, Scout, Segment, SegmentData, SegmentError, SEGMENT_ROWS,
    };
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    use binary_jolt_tracer::transpile::{NativeSegmentOptions, NativeSegmentProgram};
    use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
    use binary_jolt_verifier::admission::descriptor::rows::{self, RV64IM_ALL_XBIGINT};
    use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
    use binary_jolt_verifier::statement::{Statement, TraceExponent};
    use binary_jolt_verifier::whir::WhirBits;
    use clap::Parser;
    use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
    use common::protected_words::ProtectedWords;
    use jolt_program::execution::TraceInputs;
    use rayon::prelude::*;

    const SKIPPED_BY_CLASS_ZERO: &str =
        "alu=0 branch=0 load=0 store=0 straddle=0 rv64m=0 binary_mul=0 port_call=0 unsupported=0";

    #[derive(Parser)]
    #[command(
        about = "Run single-pass device segment execution on a real block and check byte-for-byte parity with host expansion"
    )]
    struct Cli {
        /// Guest ELF path (for example `jeth-xbigint-563b40d.elf`).
        elf: PathBuf,
        /// Raw block input bytes (`input.bin`), encoded as postcard advice.
        input: PathBuf,
        /// Expected block output bytes (`expected.bin`).
        expected: PathBuf,
        /// Optional prebuilt native scout directory (`scout.so` + `manifest`).
        #[arg(long, value_name = "DIR")]
        native_scout: Option<PathBuf>,
        /// Trace exponent per chunk (`2^log_t` cycles, default 26).
        #[arg(long, default_value_t = 26, value_parser = clap::value_parser!(u8).range(1..=i64::from(LOG_T_MAX)))]
        log_t: u8,
        /// Timed CUDA-event iterations per chunk after one warmup (median of N).
        #[arg(long, default_value_t = 5)]
        iters: usize,
        /// CUDA device ordinal.
        #[arg(long, default_value_t = 0)]
        device: usize,
        /// Run the diagnostic sweep after the full-output run on complete chunks.
        #[arg(long)]
        probes: bool,
        /// Stop after this many chunks.
        #[arg(long)]
        max_chunks: Option<usize>,
    }

    #[derive(Clone, Copy)]
    struct RefInstEntry {
        bc_index: u32,
        rs1_src: u8,
        rs2_src: u8,
        rd_src: u8,
    }

    fn resolve_reg(
        reg: u8,
        op_rs1: Option<u8>,
        op_rs2: Option<u8>,
        op_rd: Option<u8>,
    ) -> Result<u8, Box<dyn Error>> {
        if reg == 0 {
            Ok(0)
        } else if op_rs1 == Some(reg) {
            Ok(1)
        } else if op_rs2 == Some(reg) {
            Ok(2)
        } else if op_rd == Some(reg) {
            Ok(3)
        } else {
            Err(
                format!("unmapped register {reg} against ({op_rs1:?}, {op_rs2:?}, {op_rd:?})")
                    .into(),
            )
        }
    }

    fn read_reg(code: u8, step: &ExpandStep) -> u64 {
        match code {
            0 => 0,
            1 => step.rs1_value,
            2 => step.rs2_value,
            _ => step.rd_pre_value,
        }
    }

    fn build_ref_table(
        expander: &FragmentExpander,
        bytecode: &Bytecode,
    ) -> Result<Vec<RefInstEntry>, Box<dyn Error>> {
        let rows = bytecode.rows();
        let mut out = Vec::with_capacity(expander.instruction_operands().len());
        for (pc, op_rs1, op_rs2, op_rd) in expander.instruction_operands() {
            if let Some(bc_index) = bytecode.index_of_pc(pc) {
                let row = &rows[bc_index];
                if row.variant.is_some() {
                    out.push(RefInstEntry {
                        bc_index: u32::try_from(bc_index)?,
                        rs1_src: resolve_reg(row.rs1, op_rs1, op_rs2, op_rd)?,
                        rs2_src: resolve_reg(row.rs2, op_rs1, op_rs2, op_rd)?,
                        rd_src: resolve_reg(row.rd, op_rs1, op_rs2, op_rd)?,
                    });
                    continue;
                }
            }
            out.push(RefInstEntry {
                bc_index: u32::MAX,
                rs1_src: 0,
                rs2_src: 0,
                rd_src: 0,
            });
        }
        Ok(out)
    }

    fn start_scout(
        native_dir: Option<&PathBuf>,
        source: &BinaryJoltProgram,
        bytecode: &Bytecode,
        memory: MemoryConfig,
        protected: &ProtectedWords,
        domains: &RecordDomains,
        advice: &[u8],
    ) -> Result<(Scout, &'static str), Box<dyn Error>> {
        let inputs = TraceInputs::new(Vec::new(), advice.to_vec(), Vec::new(), memory);
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        if let Some(dir) = native_dir {
            let native = NativeSegmentProgram::load_prebuilt_dir(
                dir,
                source,
                DecodeMode::DataHoles,
                bytecode,
                Some(protected.clone()),
                domains,
                NativeSegmentOptions::default(),
            )?;
            let scout = native.start_with_ram(inputs, None)?;
            return Ok((scout, "native"));
        }
        #[cfg(not(all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))))]
        if native_dir.is_some() {
            return Err("prebuilt native scout is only supported on unix x86_64/aarch64".into());
        }
        let backend = SourceTracerBackend::for_bytecode(bytecode, DecodeMode::DataHoles)
            .with_protected_words(protected.clone());
        let scout = backend.start_interpreter_scout(source, inputs, domains.clone(), None)?;
        Ok((scout, "interpreter"))
    }

    fn split_trailing_segment(
        data: SegmentData,
        chunk_segs: &[Segment],
        pending: &Segment,
        domain_count: usize,
    ) -> Result<(SegmentData, Segment, SegmentData), Box<dyn Error>> {
        let last_exit_idx =
            usize::try_from(chunk_segs.last().ok_or("empty chunk before split")?.exit)?;
        let split_ckpt = data.checkpoints[last_exit_idx];
        let tape_split = usize::try_from(
            split_ckpt
                .tape_cursor
                .checked_sub(data.tape_origin)
                .ok_or("tape_origin underflow during split")?,
        )?;
        let port_split = usize::try_from(pending.port_start)?;
        let post_split = if let Some(first_port) = data.ports.get(port_split) {
            usize::try_from(first_port.post_start)?
        } else {
            data.post_words.len()
        };
        let rec_split = usize::try_from(pending.census.record_start)?;
        let rec_end = rec_split
            .checked_add(domain_count)
            .ok_or("record count split overflow")?;

        let chunk_data = SegmentData {
            checkpoints: data.checkpoints[..=last_exit_idx].to_vec(),
            tape: data.tape[..tape_split].to_vec(),
            tape_origin: data.tape_origin,
            ports: data.ports[..port_split].to_vec(),
            post_words: data.post_words[..post_split].to_vec(),
            record_counts: data.record_counts[..rec_split].to_vec(),
        };

        let next_ports: Vec<_> = data.ports[port_split..]
            .iter()
            .map(|p| PortRecord {
                cycle: p.cycle,
                post_start: p.post_start - post_split as u64,
                post_count: p.post_count,
            })
            .collect();
        let next_seg = Segment {
            entry: 0,
            exit: 1,
            port_start: 0,
            port_end: next_ports.len() as u64,
            census: Census {
                record_start: 0,
                ..pending.census
            },
        };
        let next_data = SegmentData {
            checkpoints: vec![
                data.checkpoints[usize::try_from(pending.entry)?],
                data.checkpoints[usize::try_from(pending.exit)?],
            ],
            tape: data.tape[tape_split..].to_vec(),
            tape_origin: split_ckpt.tape_cursor,
            ports: next_ports,
            post_words: data.post_words[post_split..].to_vec(),
            record_counts: data.record_counts[rec_split..rec_end].to_vec(),
        };
        Ok((chunk_data, next_seg, next_data))
    }

    struct ChunkBuildArgs<'a> {
        program: &'a ExecProgram,
        segments: &'a [Segment],
        data: &'a SegmentData,
        domain_count: usize,
        planned_rows: u32,
        cycles: u32,
        max_segment_rows: u32,
        padding: Option<CheckedPadding>,
    }

    fn build_chunk_input(args: ChunkBuildArgs<'_>) -> Result<ExecChunkInput, Box<dyn Error>> {
        let checkpoints: Vec<ExecCheckpoint> = args
            .data
            .checkpoints
            .iter()
            .map(|c| ExecCheckpoint {
                registers: c.registers,
                pc: c.pc,
                row: c.row,
                tape_cursor: c.tape_cursor,
                word_zero: c.word_zero,
            })
            .collect();
        let ports: Vec<ExecPortRecord> = args
            .data
            .ports
            .iter()
            .map(|p| ExecPortRecord {
                cycle: p.cycle,
                post_start: p.post_start,
                post_count: p.post_count,
            })
            .collect();
        let record_starts: Vec<u64> = args
            .segments
            .iter()
            .map(|s| s.census.record_start)
            .collect();
        let packed =
            pack_expected_records(&args.data.record_counts, &record_starts, args.domain_count)?;

        let mut exec_segments = Vec::with_capacity(args.segments.len());
        for (seg, rec_span) in args.segments.iter().zip(packed.spans) {
            exec_segments.push(ExecSegmentSpec {
                entry_ckpt: u32::try_from(seg.entry)?,
                exit_ckpt: u32::try_from(seg.exit)?,
                port_start: u32::try_from(seg.port_start)?,
                port_end: u32::try_from(seg.port_end)?,
                rec_span,
            });
        }

        let spec = ExecChunkSpec {
            checkpoints,
            segments: exec_segments,
            tape: args.data.tape.clone(),
            tape_origin: args.data.tape_origin,
            ports,
            post_words: args.data.post_words.clone(),
            expected_records: packed.entries,
            planned_rows: args.planned_rows,
            cycles: args.cycles,
            max_segment_rows: args.max_segment_rows,
            padding: args.padding,
        };
        Ok(ExecChunkInput::new(args.program, spec)?)
    }

    struct VerifyCtx<'a> {
        program: &'a ExecProgram,
        bytecode: &'a Bytecode,
        layout: &'a Layout,
        expander: &'a FragmentExpander,
        ref_table: &'a [RefInstEntry],
        raw_segments: &'a [Segment],
        data: &'a SegmentData,
        chunk: &'a ExecChunkInput,
        pad_filler: Option<(CycleFacts, u64)>,
    }

    fn slice_mismatches<T: PartialEq + Debug>(got: &[T], exp: &[T], label: &str) -> u64 {
        let mut bad = got.len().abs_diff(exp.len()) as u64;
        if bad != 0 {
            eprintln!(
                "SIDECAR LEN MISMATCH {label}: got={} exp={}",
                got.len(),
                exp.len()
            );
        }
        for (i, (g, e)) in got.iter().zip(exp).enumerate() {
            if g != e {
                if bad < 3 {
                    eprintln!("SIDECAR MISMATCH {label}[{i}]: got={g:?} exp={e:?}");
                }
                bad += 1;
            }
        }
        bad
    }

    type SegTuple = (
        (u64, u64, u64, usize),
        Vec<DeviceMOp>,
        Vec<PortCycle>,
        Vec<DeviceStraddle>,
        Vec<DeviceBinaryOp>,
        [u64; SELECTOR_ROWS],
    );

    fn verify_gpu_output(
        ctx: &VerifyCtx<'_>,
        out: &ExecRunOutput,
    ) -> Result<[u64; 6], Box<dyn Error>> {
        let VerifyCtx {
            program,
            bytecode,
            layout,
            expander,
            ref_table,
            raw_segments,
            data,
            chunk,
            pad_filler,
        } = *ctx;
        let config = layout.configuration();
        let trace_layout = TraceLayout::new(layout);
        let packer_u64: Option<DigitPacker<u64>> = if program.wide_digits() {
            None
        } else {
            Some(trace_layout.fields().packed::<u64>()?.packer())
        };
        let packer_u128: Option<DigitPacker<u128>> = if program.wide_digits() {
            Some(trace_layout.fields().packed::<u128>()?.packer())
        } else {
            None
        };
        let bits_builder = BitsBuilder::new(layout, bytecode)?;
        let bc_rows = bytecode.rows();
        let lowest = bytecode.lowest_address();
        let zicclsm = program.zicclsm();
        let two_sheets = program.two_sheets();
        let wide_digits = program.wide_digits();

        let mismatches = AtomicU64::new(0);
        let n_segs = raw_segments.len();

        // Each segment verifies its own rows and returns its trailing `(last_addr, last_ft1, last_ft2, rows)`
        // so cross-segment Zicclsm delayed words can be verified sequentially right after.
        let seg_outs: Vec<Result<SegTuple, String>> = (0..n_segs)
            .into_par_iter()
            .map_init(ReplayState::new, |replay_state, seg_idx| {
                let base = chunk
                    .segment_output_offset(seg_idx)
                    .ok_or_else(|| format!("missing segment offset {seg_idx}"))?
                    as usize;
                let fragment = Fragment::from_segment(&raw_segments[seg_idx], data)
                    .map_err(|e| format!("segment {seg_idx} fragment error: {e}"))?;
                let mut local_row = 0_usize;
                let mut prev_addr = 0_u64;
                let mut prev_ft1 = 0_u64;
                let mut prev_ft2 = 0_u64;
                let (mut m_ops, mut ports, mut straddles, mut binary_ops) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut selectors = [0_u64; SELECTOR_ROWS];

                expander
                    .visit_expand(
                        replay_state,
                        fragment,
                        None,
                        |step, event| -> Result<(), SegmentError> {
                            let ref_entry = ref_table[step.instruction_index as usize];
                            let bc_idx = ref_entry.bc_index as usize;
                            let row = &bc_rows[bc_idx];
                            let Some(variant) = row.variant else {
                                return Err(SegmentError::Geometry);
                            };
                            let selector = config.selector(variant).ok_or(SegmentError::Geometry)?;
                            selectors[selector] += 1;
                            let has_second = matches!(event, Some(ExpandEvent::Second(_)));
                            let rs1_val = read_reg(ref_entry.rs1_src, &step);
                            let rs2_val = read_reg(ref_entry.rs2_src, &step);
                            let rd_pre = read_reg(ref_entry.rd_src, &step);
                            let is_store = variant.is_store();
                            let has_access = variant.access().is_some();
                            let ram_word_index = if has_access {
                                step.ram_address.saturating_sub(lowest) / WORD_BYTES
                            } else {
                                0
                            };
                            let facts = CycleFacts {
                                bytecode_index: ref_entry.bc_index,
                                rs1_value: rs1_val,
                                rs2_value: rs2_val,
                                rd_pre_value: rd_pre,
                                rd_post_value: step.rd_post_value,
                                ram_word_index,
                                ram_pre_value: step.ram_pre_value,
                                ram_post_value: if is_store && has_second {
                                    step.ram_pre_value
                                } else {
                                    step.ram_post_value
                                },
                                next_pc: step.next_pc,
                                ..CycleFacts::default()
                            };
                            let produced0 = bits_builder
                                .bits_row_with_advice(&facts, 0)
                                .map_err(|_| SegmentError::Geometry)?;
                            let parts = produced0.parts;
                            let ref_bits0 = produced0.bits;
                            let ref_bits1 = if two_sheets {
                                bits_builder
                                    .bits_row_with_advice(&facts, 1)
                                    .map_err(|_| SegmentError::Geometry)?
                                    .bits
                            } else {
                                BitsRow::default()
                            };
                            let (ref_dlo, ref_dhi) = if let Some(packer) = packer_u64 {
                                let d = packer
                                    .pack(u64::from(ref_entry.bc_index), variant, &parts)
                                    .ok_or(SegmentError::Geometry)?;
                                (d, 0)
                            } else if let Some(packer) = packer_u128 {
                                let d = packer
                                    .pack(u64::from(ref_entry.bc_index), variant, &parts)
                                    .ok_or(SegmentError::Geometry)?;
                                (d as u64, (d >> 64) as u64)
                            } else {
                                return Err(SegmentError::Geometry);
                            };
                            let ref_ram_read = if has_access {
                                step.ram_pre_value
                            } else {
                                step.word_zero
                            };
                            let ref_ram_trace = parts.ram_index | (u64::from(is_store) << 63);
                            let own_addr = (parts.ram_index << 3) ^ (u64::from(parts.pos) & 7);

                            let c = base + local_row;
                            let cyc = u32::try_from(c).map_err(|_| SegmentError::Geometry)?;
                            let mk_bin = |kind, flavour, hi: [u64; 4]| DeviceBinaryOp {
                                rs1: rs1_val,
                                rs2: rs2_val,
                                rd_pre,
                                inc: parts.inc,
                                rs1_hi: hi[0],
                                rs2_hi: hi[1],
                                rd_hi_pre: hi[2],
                                rd_hi_post: hi[3],
                                cycle: cyc,
                                kind,
                                flavour,
                                pad: [0; 2],
                            };
                            match row.mode {
                                Some(Mode::Mul(op)) => m_ops.push(DeviceMOp {
                                    advice: op.encode(rs1_val, rs2_val).advice,
                                    cycle: cyc,
                                    bc_idx: ref_entry.bc_index,
                                    opcode: op as u8,
                                    pad: [0; 7],
                                }),
                                Some(Mode::Cl(fl)) => {
                                    binary_ops.push(mk_bin(BINARY_KIND_CARRYLESS, fl, [0; 4]));
                                }
                                _ => {}
                            }
                            match event {
                                Some(ExpandEvent::Second(s)) => {
                                    let kc = variant
                                        .line_for(config)
                                        .access
                                        .and_then(|a| a.kind)
                                        .and_then(kind_code)
                                        .ok_or(SegmentError::Geometry)?;
                                    let delta = if is_store {
                                        [
                                            step.ram_pre_value ^ step.ram_post_value,
                                            s.pre_value ^ s.post_value,
                                        ]
                                    } else {
                                        [0, 0]
                                    };
                                    straddles.push(DeviceStraddle {
                                        ram_index: parts.ram_index,
                                        rd_pre,
                                        inc: parts.inc,
                                        pre: [step.ram_pre_value, s.pre_value],
                                        delta,
                                        cycle: cyc,
                                        kind_code: kc,
                                        offset: parts.pos,
                                        pad: [0; 2],
                                    });
                                }
                                Some(ExpandEvent::Port(mut p)) => {
                                    p.cycle = c;
                                    ports.push(p);
                                }
                                Some(ExpandEvent::GfPair(gf)) => {
                                    let Some(Mode::Gf(fl)) = row.mode else {
                                        return Err(SegmentError::Geometry);
                                    };
                                    let hi = [gf.rs1_hi, gf.rs2_hi, gf.rd_hi_pre, gf.rd_hi_post];
                                    binary_ops.push(mk_bin(BINARY_KIND_GF, fl, hi));
                                }
                                None => {}
                            }

                            let mut bad = out.words[0][c] != rs1_val
                                || out.words[1][c] != rs2_val
                                || out.words[2][c] != rd_pre
                                || out.words[3][c] != ref_ram_read
                                || out.words[4][c] != step.next_pc
                                || out.words[5][c] != parts.inc
                                || out.digits_lo[c] != ref_dlo
                                || (wide_digits && out.digits_hi[c] != ref_dhi)
                                || out.index[c] != ref_entry.bc_index
                                || out.ram_trace[c] != ref_ram_trace
                                || out.bits0[c] != ref_bits0
                                || (two_sheets && out.bits1[c] != ref_bits1);
                            if zicclsm {
                                if local_row >= 1 && out.words[6][c] != prev_addr {
                                    bad = true;
                                }
                                if local_row >= 2 && out.words[7][c] != prev_ft2 {
                                    bad = true;
                                }
                            }
                            if bad {
                                let prev = mismatches.fetch_add(1, Ordering::Relaxed);
                                if prev < 5 {
                                    eprintln!(
                                        "MISMATCH seg={seg_idx} cycle={c} pc={:#x} variant={variant:?}",
                                        row.pc
                                    );
                                }
                            }

                            prev_addr = own_addr;
                            prev_ft2 = prev_ft1;
                            prev_ft1 = row.fall_through_pc;
                            local_row += 1;
                            Ok(())
                        },
                    )
                    .map_err(|e| format!("segment {seg_idx} replay error: {e}"))?;
                Ok((
                    (prev_addr, prev_ft1, prev_ft2, local_row),
                    m_ops,
                    ports,
                    straddles,
                    binary_ops,
                    selectors,
                ))
            })
            .collect();

        let (mut exp_m, mut exp_ports, mut exp_straddles, mut exp_binary) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut exp_selectors = [0_u64; SELECTOR_ROWS];

        // Verify cross-segment Zicclsm delayed boundary words and gather sidecars in segment order.
        let mut prev_a = 0_u64;
        let mut prev_f1 = 0_u64;
        let mut prev_f2 = 0_u64;
        for (seg_idx, item) in seg_outs.into_iter().enumerate() {
            let ((last_a, last_f1, last_f2, rows), sm, sp, ss, sb, ssel) = item?;
            exp_m.extend(sm);
            exp_ports.extend(sp);
            exp_straddles.extend(ss);
            exp_binary.extend(sb);
            for (dst, src) in exp_selectors.iter_mut().zip(ssel) {
                *dst += src;
            }
            if rows == 0 {
                continue;
            }
            if zicclsm {
                let base = chunk
                    .segment_output_offset(seg_idx)
                    .ok_or("missing segment offset during boundary check")?
                    as usize;
                let exp_w6 = if base >= 1 { prev_a } else { 0 };
                let exp_w7_0 = if base >= 2 { prev_f2 } else { 0 };
                if out.words[6][base] != exp_w6 || out.words[7][base] != exp_w7_0 {
                    let prev = mismatches.fetch_add(1, Ordering::Relaxed);
                    if prev < 5 {
                        eprintln!("DELAYED BOUNDARY MISMATCH seg={seg_idx} cycle={base}");
                    }
                }
                if rows >= 2 {
                    let exp_w7_1 = if base + 1 >= 2 { prev_f1 } else { 0 };
                    if out.words[7][base + 1] != exp_w7_1 {
                        let prev = mismatches.fetch_add(1, Ordering::Relaxed);
                        if prev < 5 {
                            eprintln!("DELAYED BOUNDARY MISMATCH seg={seg_idx} cycle={}", base + 1);
                        }
                    }
                }
            }
            prev_a = last_a;
            if rows >= 2 {
                prev_f2 = last_f2;
                prev_f1 = last_f1;
            } else {
                prev_f2 = prev_f1;
                prev_f1 = last_f1;
            }
        }

        // Verify padding suffix independently against the CPU's chosen filler.
        let admitted = chunk.admitted_rows() as usize;
        let cycles = chunk.cycles() as usize;
        if admitted < cycles {
            let (pad_fact, pad_word_zero) =
                pad_filler.ok_or("short chunk missing CPU padding filler")?;
            let pad_row = &bc_rows[pad_fact.bytecode_index as usize];
            let pad_variant = pad_row
                .variant
                .ok_or("CPU padding filler row has no variant")?;
            let pad_selector = config
                .selector(pad_variant)
                .ok_or("CPU padding filler variant missing from config")?;
            exp_selectors[pad_selector] += (cycles - admitted) as u64;
            let pad0 = bits_builder.bits_row_with_advice(&pad_fact, 0)?;
            let pad_parts = pad0.parts;
            let pad_bits0 = pad0.bits;
            let pad_bits1 = if two_sheets {
                bits_builder.bits_row_with_advice(&pad_fact, 1)?.bits
            } else {
                BitsRow::default()
            };
            let (pad_dlo, pad_dhi) = if let Some(packer) = packer_u64 {
                let d = packer
                    .pack(u64::from(pad_fact.bytecode_index), pad_variant, &pad_parts)
                    .ok_or("CPU padding digit pack failed")?;
                (d, 0)
            } else if let Some(packer) = packer_u128 {
                let d = packer
                    .pack(u64::from(pad_fact.bytecode_index), pad_variant, &pad_parts)
                    .ok_or("CPU padding digit pack failed")?;
                (d as u64, (d >> 64) as u64)
            } else {
                return Err("missing digit packer for padding".into());
            };
            let pad_ram_read = if pad_variant.access().is_some() {
                pad_fact.ram_pre_value
            } else {
                pad_word_zero
            };
            let pad_ram_trace = pad_parts.ram_index | (u64::from(pad_variant.is_store()) << 63);
            let pad_words = [
                pad_fact.rs1_value,
                pad_fact.rs2_value,
                pad_fact.rd_pre_value,
                pad_ram_read,
                pad_fact.next_pc,
                pad_parts.inc,
                if zicclsm {
                    (pad_parts.ram_index << 3) ^ (u64::from(pad_parts.pos) & 7)
                } else {
                    0
                },
                if zicclsm { pad_row.fall_through_pc } else { 0 },
            ];

            for c in admitted..cycles {
                let mut bad = false;
                for (w, &expected) in pad_words.iter().enumerate().take(6) {
                    if out.words[w][c] != expected {
                        bad = true;
                    }
                }
                if zicclsm {
                    let exp_w6 = if c == admitted {
                        if admitted >= 1 {
                            prev_a
                        } else {
                            0
                        }
                    } else {
                        pad_words[6]
                    };
                    let exp_w7 = if c == admitted {
                        if admitted >= 2 {
                            prev_f2
                        } else {
                            0
                        }
                    } else if c == admitted + 1 {
                        if admitted + 1 >= 2 {
                            prev_f1
                        } else {
                            0
                        }
                    } else {
                        pad_words[7]
                    };
                    if out.words[6][c] != exp_w6 || out.words[7][c] != exp_w7 {
                        bad = true;
                    }
                }
                if out.digits_lo[c] != pad_dlo
                    || (wide_digits && out.digits_hi[c] != pad_dhi)
                    || out.index[c] != pad_fact.bytecode_index
                    || out.ram_trace[c] != pad_ram_trace
                    || out.bits0[c] != pad_bits0
                    || (two_sheets && out.bits1[c] != pad_bits1)
                {
                    bad = true;
                }
                if bad {
                    let prev = mismatches.fetch_add(1, Ordering::Relaxed);
                    if prev < 5 {
                        eprintln!("PADDING MISMATCH cycle={c}");
                    }
                }
            }
        }

        let got_ports: Vec<PortCycle> = out
            .sidecars
            .port_calls
            .iter()
            .map(|c| port_call_to_port_cycle(c, &out.sidecars.port_pre_words, &data.post_words))
            .collect::<Result<_, _>>()?;
        let exp_pre_words: usize = out
            .sidecars
            .port_calls
            .iter()
            .map(|c| usize::from(c.pre_len))
            .sum();
        let port_mm = slice_mismatches(&got_ports, &exp_ports, "PORT")
            + u64::from(out.sidecars.port_pre_words.len() != exp_pre_words);

        Ok([
            mismatches.into_inner(),
            slice_mismatches(&out.sidecars.m_ops, &exp_m, "M"),
            port_mm,
            slice_mismatches(&out.sidecars.straddles, &exp_straddles, "STRADDLE"),
            slice_mismatches(&out.sidecars.binary_ops, &exp_binary, "BINARY"),
            slice_mismatches(&out.sidecars.selectors.counts, &exp_selectors, "SELECTOR"),
        ])
    }

    const PROBES: &[(&str, u32)] = &[
        ("normal1024", 0),
        ("normal512", 1),
        ("normal472", 2),
        ("normal420", 3),
        ("normal384", 4),
        ("normal360", 5),
        ("normal342", 6),
        ("normal320", 7),
        ("normal288", 8),
        ("normal256", 9),
        ("warp2048", 10),
        ("warp1024", 11),
        ("warp944", 12),
        ("warp840", 13),
        ("warp768", 14),
        ("warp720", 15),
        ("warp683", 16),
        ("warp640", 17),
        ("warp576", 18),
        ("warp512", 19),
        ("wide256", 20),
        ("wide171", 21),
        ("wide128", 22),
        ("sheet512", 23),
        ("sheet342", 24),
        ("sheet256", 25),
        ("early512", 26),
        ("early342", 27),
        ("early256", 28),
        ("both512", 29),
        ("both342", 30),
        ("both256", 31),
        ("warpearly1024", 32),
        ("warpearly683", 33),
        ("warpearly512", 34),
        ("warpboth1024", 35),
        ("warpboth683", 36),
        ("warpboth512", 37),
        ("nodigits342", 38),
        ("control_end", 6),
    ];

    fn median(samples: &[f32]) -> f32 {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable_by(f32::total_cmp);
        let n = sorted.len();
        f32::midpoint(sorted[n / 2], sorted[(n - 1) / 2])
    }

    fn tape_slot(x: u64) -> usize {
        (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize
    }

    fn check_packed_tape(packed: &[u64], tape: &[u64], group: usize) -> Result<(), Box<dyn Error>> {
        for (i, input) in tape.chunks(group).enumerate() {
            let start = packed[i] as u32 as usize;
            let len = (packed[i] >> 32) as usize;
            let mut bytes = packed[start..start + len.div_ceil(8)]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .take(len);
            let mut dict = [0u64; 256];
            for &expected in input {
                let tag = bytes.next().ok_or("missing tape tag")?;
                let decoded = match tag {
                    0 => 0,
                    1..=3 => {
                        let mut literal = [0u8; 8];
                        for byte in &mut literal[..1 << tag] {
                            *byte = bytes.next().ok_or("truncated tape literal")?;
                        }
                        u64::from_le_bytes(literal)
                    }
                    slot => dict[usize::from(slot)],
                };
                if decoded != expected {
                    return Err(format!("tape roundtrip failed in group {i}").into());
                }
                dict[tape_slot(decoded)] = decoded;
            }
            if bytes.next().is_some() {
                return Err("trailing tape payload".into());
            }
        }
        Ok(())
    }

    fn tape_probe(
        executor: &DeviceExecutor,
        chunk: usize,
        tape: &[u64],
        overhead: usize,
    ) -> Result<(), Box<dyn Error>> {
        let raw = std::mem::size_of_val(tape);
        let [full, _] = executor.probe_copy_times(tape, raw)?;
        let raw_ms = median(&full);
        for group in [512, 4096] {
            let count = tape.len().div_ceil(group);
            let stride = group * 9;
            let mut scratch = vec![0u8; count * stride];
            let mut sizes = vec![0usize; count];
            let mut packed = vec![0u64; count + count * stride / 8];
            let _ = u32::try_from(packed.len())?;
            let mut encoded = Vec::new();
            let mut total = Vec::new();
            let mut used = count;
            for iteration in 0..6 {
                let start = Instant::now();
                tape.par_chunks(group)
                    .zip(scratch.par_chunks_mut(stride))
                    .zip(sizes.par_iter_mut())
                    .for_each(|((input, buf), size)| {
                        let mut dict = [0u64; 256];
                        let mut pos = 0;
                        for &x in input {
                            let slot = tape_slot(x);
                            let (tag, len) = if x == 0 {
                                (0, 0)
                            } else if slot >= 4 && dict[slot] == x {
                                (slot as u8, 0)
                            } else if x <= 65535 {
                                (1, 2)
                            } else if x <= 0xffff_ffff {
                                (2, 4)
                            } else {
                                (3, 8)
                            };
                            dict[slot] = x;
                            buf[pos] = tag;
                            buf[pos + 1..pos + 9].copy_from_slice(&x.to_le_bytes());
                            pos += 1 + len;
                        }
                        *size = pos;
                    });
                let encode_ms = start.elapsed().as_secs_f32() * 1e3;

                // One header word per group holds its word offset and exact byte count.
                let (headers, mut payload) = packed.split_at_mut(count);
                used = count;
                let mut spans = Vec::with_capacity(count.div_ceil(32));
                for (lens, entries) in sizes.chunks(32).zip(headers.chunks_mut(32)) {
                    let base = used;
                    for (&len, header) in lens.iter().zip(entries) {
                        *header = used as u64 | ((len as u64) << 32);
                        used += len.div_ceil(8);
                    }
                    let (span, rest) = payload.split_at_mut(used - base);
                    spans.push(span);
                    payload = rest;
                }
                spans
                    .into_par_iter()
                    .zip(scratch.par_chunks(32 * stride))
                    .zip(sizes.par_chunks(32))
                    .for_each(|((mut span, buffers), lens)| {
                        for (buf, &len) in buffers.chunks(stride).zip(lens) {
                            let (out, rest) = span.split_at_mut(len.div_ceil(8));
                            for (word, &bytes) in out.iter_mut().zip(buf.as_chunks::<8>().0) {
                                *word = u64::from_le_bytes(bytes);
                            }
                            span = rest;
                        }
                    });
                let _ = black_box(&packed[..used]);
                if iteration > 0 {
                    encoded.push(encode_ms);
                    total.push(start.elapsed().as_secs_f32() * 1e3);
                }
            }
            let packed = &packed[..used];
            check_packed_tape(packed, tape, group)?;
            let compressed = std::mem::size_of_val(packed);
            let [short, _] = executor.probe_copy_times(packed, compressed)?;
            let pack_ms = median(&total);
            let packed_ms = median(&short);
            println!(
                "tape_probe chunk={chunk:02} group={group} raw_total={} dictionary_total={} \
                 encode_ms={:.3} pack_ms={pack_ms:.3} h2d_raw_ms={raw_ms:.3} \
                 h2d_packed_ms={packed_ms:.3} host_gain_ms={:.3} roundtrip=ok threads={}",
                overhead + raw,
                overhead + compressed,
                median(&encoded),
                raw_ms - pack_ms - packed_ms,
                rayon::current_num_threads()
            );
        }
        Ok(())
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let cli = Cli::parse();
        let elf = fs::read(&cli.elf)?;
        let input_raw = fs::read(&cli.input)?;
        let expected_raw = fs::read(&cli.expected)?;
        let advice = postcard::to_stdvec(&input_raw)?;
        let expected_output = expected_output_bytes(
            &expected_raw,
            usize::try_from(ETHEREUM_BLOCK_MEMORY.max_output_size)? - RESULT_BYTES,
        )?;

        let configuration = RV64IM_ALL_XBIGINT;
        let row = rows::scoped_eth_block(configuration)?;
        let admission = Admission::admit(DescriptorPolicy::with_continuations(256), &row.encode())?;
        let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            ETHEREUM_BLOCK_MEMORY,
            DecodeMode::DataHoles,
            (),
            configuration.ap(),
            configuration,
            &admission,
        )?;
        let (decoded, memory, protected) = admitted.into_parts();
        let bytecode = preprocessing.bytecode();
        let source = BinaryJoltProgram::from_rv64_image_with_mode(
            elf,
            Vec::new(),
            decoded,
            bytecode.configuration().source_profile(),
            DecodeMode::DataHoles,
        );

        let genesis = Statement {
            continuation: None,
            device: JoltDevice {
                memory_layout: MemoryLayout::try_new(&memory)?,
                inputs: Vec::new(),
                outputs: expected_output,
                trusted_advice: Vec::new(),
                untrusted_advice: Vec::new(),
                panic: false,
            },
        };
        let parameters = Default::default();
        let builder = ChunkBuilder::<WhirBits>::new(
            &preprocessing,
            &genesis,
            TraceExponent::try_from(u64::from(cli.log_t))?,
            None,
            &parameters,
        )?
        .with_untrusted_advice(&advice, 256)?;
        let cutter = builder.into_scout_cutter()?;
        let domains = cutter.record_domains()?;
        let exec_domains = ExecRecordDomains {
            starts: domains.starts().to_vec(),
            straddles: domains.straddles(),
            count: domains.count(),
        };

        let (mut scout, producer_name) = start_scout(
            cli.native_scout.as_ref(),
            &source,
            bytecode,
            memory,
            &protected,
            &domains,
            &advice,
        )?;
        let expander = scout.expander();
        let ref_table = build_ref_table(&expander, bytecode)?;
        let executor = DeviceExecutor::new(cli.device)?;

        let delayed = configuration.zicclsm();
        println!(
            "exec_device_segments producer={producer_name} log_t={} iters={} device={} delayed={delayed} probes={}",
            cli.log_t, cli.iters, cli.device, cli.probes,
        );

        let max_chunk_rows = 1_usize << cli.log_t;
        // Match `tracer/source_trace/segment/replay.rs:154` exactly.
        let max_segment_rows = u32::try_from(SEGMENT_ROWS + scout.longest_unaligned_run())?;
        let mut cached_program: Option<(usize, Layout, ExecProgram)> = None;
        let mut carried: Option<(Segment, SegmentData)> = None;

        let mut chunk_idx = 0_usize;
        let mut total_rows = 0_u64;
        let mut total_covered = 0_u64;
        let mut total_mm = [0_u64; 6];
        let mut max_h2d_bytes = 0_usize;
        let mut max_sidecar_d2h_bytes = 0_usize;
        let mut full_samples = Vec::new();
        let mut max_kernel_ms = 0.0_f32;
        let mut sum_kernel_ms = 0.0_f64;

        loop {
            if cli.max_chunks.is_some_and(|cap| chunk_idx >= cap) {
                break;
            }
            let mut chunk_segs = Vec::new();
            let mut chunk_rows = 0_usize;
            let mut max_word = 0_u64;
            let mut pending_split: Option<Segment> = None;
            let mut hit_eof = false;

            let carried_prefix = carried.take();
            if let Some((seg, _)) = carried_prefix.as_ref() {
                let rows = usize::try_from(seg.census.rows)?;
                max_word = max_word.max(seg.census.highest_word);
                chunk_rows += rows;
                chunk_segs.push(*seg);
            }

            while chunk_rows < max_chunk_rows {
                if let Some(seg) = scout.next_segment()? {
                    let rows = usize::try_from(seg.census.rows)?;
                    if chunk_rows + rows > max_chunk_rows {
                        pending_split = Some(seg);
                        break;
                    }
                    max_word = max_word.max(seg.census.highest_word);
                    chunk_rows += rows;
                    chunk_segs.push(seg);
                } else {
                    hit_eof = true;
                    break;
                }
            }
            if chunk_segs.is_empty() {
                break;
            }

            let raw_data = scout.take_data();
            let data = if let Some((_, prefix_data)) = carried_prefix {
                // Rebase scout slab behind the carried single-segment prefix.
                let mut merged = prefix_data;
                let ckpt_off = merged.checkpoints.len() as u64;
                let port_off = merged.ports.len() as u64;
                let post_off = merged.post_words.len() as u64;
                let rec_off = merged.record_counts.len() as u64;
                merged.checkpoints.extend_from_slice(&raw_data.checkpoints);
                merged.tape.extend_from_slice(&raw_data.tape);
                for p in &raw_data.ports {
                    merged.ports.push(PortRecord {
                        cycle: p.cycle,
                        post_start: p.post_start + post_off,
                        post_count: p.post_count,
                    });
                }
                merged.post_words.extend_from_slice(&raw_data.post_words);
                merged
                    .record_counts
                    .extend_from_slice(&raw_data.record_counts);
                for seg in chunk_segs.iter_mut().skip(1) {
                    seg.entry += ckpt_off;
                    seg.exit += ckpt_off;
                    seg.port_start += port_off;
                    seg.port_end += port_off;
                    seg.census.record_start += rec_off;
                }
                if let Some(p) = pending_split.as_mut() {
                    p.entry += ckpt_off;
                    p.exit += ckpt_off;
                    p.port_start += port_off;
                    p.port_end += port_off;
                    p.census.record_start += rec_off;
                }
                merged
            } else {
                raw_data
            };

            let data = if let Some(pending) = pending_split {
                let (chunk_data, next_seg, next_data) =
                    split_trailing_segment(data, &chunk_segs, &pending, domains.count())?;
                carried = Some((next_seg, next_data));
                chunk_data
            } else {
                data
            };

            let log_k_ram = ((max_word + 1).next_power_of_two().trailing_zeros() as usize).max(25);
            let rebuild = cached_program
                .as_ref()
                .is_none_or(|(cached_k, _, _)| *cached_k != log_k_ram);
            if rebuild {
                let layout = Layout::new_with_configuration(
                    bytecode.log_K(),
                    log_k_ram,
                    bytecode.lowest_address(),
                    configuration,
                )?;
                let program = ExecProgram::build(bytecode, &layout, &exec_domains)?;
                cached_program = Some((log_k_ram, layout, program));
            }
            let (_, layout, program) = cached_program.as_ref().ok_or("cached program missing")?;

            let (padding, pad_filler) = if chunk_rows < max_chunk_rows {
                let last_exit = data.checkpoints
                    [usize::try_from(chunk_segs.last().ok_or("empty chunk segments")?.exit)?];
                let pad_fact = if hit_eof && carried.is_none() {
                    // Terminal chunks require a valid halt stall, matching `prover/continuation.rs:1004-1010`.
                    CycleFacts::stall(bytecode, last_exit.pc)
                        .ok_or("missing valid terminal stall for final chunk")?
                } else {
                    CycleFacts {
                        bytecode_index: u32::try_from(
                            bytecode.pad_index().ok_or("missing pad_index")?,
                        )?,
                        next_pc: bytecode.pad_pc().ok_or("missing pad_pc")?,
                        ..CycleFacts::default()
                    }
                };
                let checked = program.build_padding(bytecode, &pad_fact, last_exit.word_zero)?;
                (Some(checked), Some((pad_fact, last_exit.word_zero)))
            } else {
                (None, None)
            };

            let chunk_input = build_chunk_input(ChunkBuildArgs {
                program,
                segments: &chunk_segs,
                data: &data,
                domain_count: domains.count(),
                planned_rows: u32::try_from(chunk_rows)?,
                cycles: u32::try_from(max_chunk_rows)?,
                max_segment_rows,
                padding,
            })?;
            let mut probes = Vec::new();
            if cli.probes && chunk_rows == max_chunk_rows {
                probes.extend(PROBES.iter().map(|&(_, id)| ExecProbe {
                    id,
                    info: [0; 5],
                    samples: Vec::new(),
                }));
            }
            let out =
                executor.run_chunk_with_probes(program, &chunk_input, cli.iters, &mut probes)?;
            let kernel_ms = median(&out.sample_ms);
            for ((name, _), probe) in PROBES.iter().zip(probes) {
                let [regs, smem, local, blocks, base_blocks] = probe.info;
                println!(
                    "probe={name} chunk={chunk_idx:02} median_ms={:.3} samples_ms={:.3?} \
                     regs={regs} smem={smem} local={local} blocks_per_sm={blocks} \
                     base_blocks_per_sm={base_blocks} covered_rows={} faults=0",
                    median(&probe.samples),
                    probe.samples,
                    out.stats.covered_rows,
                );
            }

            let verify_ctx = VerifyCtx {
                program,
                bytecode,
                layout,
                expander: &expander,
                ref_table: &ref_table,
                raw_segments: &chunk_segs,
                data: &data,
                chunk: &chunk_input,
                pad_filler,
            };
            let mm = verify_gpu_output(&verify_ctx, &out)?;

            let mut samples_str = String::new();
            for (i, &ms) in out.sample_ms.iter().enumerate() {
                if i != 0 {
                    samples_str.push(',');
                }
                let _ = write!(samples_str, "{ms:.3}");
            }
            let h2d = out.h2d;
            // `run_chunk` uploads the program table per call until wired to resident storage.
            let h2d_total = h2d.total_with_program_bytes();
            if cli.probes && chunk_rows == max_chunk_rows {
                tape_probe(&executor, chunk_idx, &data.tape, h2d_total - h2d.tape_bytes)?;
            }
            let sc = out.sidecar_d2h;
            let sc_total = sc.total_bytes();
            let word_cols = if program.zicclsm() { 8 } else { 6 };
            let digit_bytes = if program.wide_digits() { 16 } else { 8 };
            let bits_sheets = if program.two_sheets() { 2 } else { 1 };
            let device_w_bytes = max_chunk_rows
                * (word_cols * 8 + digit_bytes + 4 + 8 + bits_sheets * 32)
                + sc_total;
            let device_rw_bytes = h2d_total + device_w_bytes;
            let eff_gbps = if kernel_ms > 0.0 {
                device_rw_bytes as f64 / (f64::from(kernel_ms) * 1e6)
            } else {
                0.0
            };
            let mm_total: u64 = mm.iter().sum();
            println!(
                "chunk={chunk_idx:02} rows={chunk_rows}/{max_chunk_rows} segs={} log_k_ram={log_k_ram} \
                 sheets={bits_sheets} covered_rows={} skipped_rows=0 \
                 skipped_by_class=[{SKIPPED_BY_CLASS_ZERO}] \
                 mismatches={mm_total} (rows={} m={} port={} straddle={} binary={} sel={}) \
                 sidecars=[m={} port={} pre_w={} straddle={} binary={}] \
                 sidecar_d2h_bytes={sc_total} ({:.2} MiB: m={} port={} straddle={} binary={} sel={}) \
                 h2d_bytes={h2d_total} ({:.2} MB: tape={} ckpt={} seg={} port={} post={} rec={} prog={}) \
                 device_rw_bytes={device_rw_bytes} ({:.2} GB: r={:.2} GB w={:.2} GB) \
                 eff_gbps={eff_gbps:.1} kernel_ms={:.3} samples_ms=[{samples_str}] faults=0",
                chunk_segs.len(),
                out.stats.covered_rows,
                mm[0], mm[1], mm[2], mm[3], mm[4], mm[5],
                out.sidecars.m_ops.len(),
                out.sidecars.port_calls.len(),
                out.sidecars.port_pre_words.len(),
                out.sidecars.straddles.len(),
                out.sidecars.binary_ops.len(),
                sc_total as f64 / (1024.0 * 1024.0),
                sc.m_bytes, sc.port_bytes, sc.straddle_bytes, sc.binary_bytes, sc.selector_bytes,
                h2d_total as f64 / 1e6,
                h2d.tape_bytes,
                h2d.checkpoints_bytes,
                h2d.segments_bytes,
                h2d.ports_bytes,
                h2d.post_words_bytes,
                h2d.expected_records_bytes,
                h2d.program_bytes,
                device_rw_bytes as f64 / 1e9,
                h2d_total as f64 / 1e9,
                device_w_bytes as f64 / 1e9,
                kernel_ms,
            );

            if chunk_rows == max_chunk_rows {
                full_samples.extend_from_slice(&out.sample_ms);
            }
            total_rows += chunk_rows as u64;
            total_covered += out.stats.covered_rows;
            for (dst, src) in total_mm.iter_mut().zip(mm) {
                *dst += src;
            }
            max_h2d_bytes = max_h2d_bytes.max(h2d_total);
            max_sidecar_d2h_bytes = max_sidecar_d2h_bytes.max(sc_total);
            if kernel_ms > max_kernel_ms {
                max_kernel_ms = kernel_ms;
            }
            sum_kernel_ms += f64::from(kernel_ms);
            chunk_idx += 1;

            if hit_eof && carried.is_none() {
                break;
            }
        }

        let total_mismatches: u64 = total_mm.iter().sum();
        let full_median_ms = if full_samples.is_empty() {
            f32::NAN
        } else {
            median(&full_samples)
        };
        let verdict =
            if total_mismatches == 0 && total_covered == total_rows && full_median_ms <= 20.0 {
                "PASS<=20ms"
            } else if total_mismatches != 0 || total_covered != total_rows {
                "FAIL_MISMATCH"
            } else {
                "MISS>20ms"
            };
        println!(
            "summary chunks={chunk_idx} total_rows={total_rows} covered_rows={total_covered} \
             skipped_rows=0 total_mismatches={total_mismatches} \
             (rows={} m={} port={} straddle={} binary={} sel={}) \
             max_sidecar_d2h_bytes={max_sidecar_d2h_bytes} ({:.2} MiB) \
             max_h2d_bytes={max_h2d_bytes} ({:.2} MB) max_kernel_ms={max_kernel_ms:.3} \
             sum_kernel_ms={sum_kernel_ms:.3} full_median_ms={full_median_ms:.3} verdict={verdict}",
            total_mm[0],
            total_mm[1],
            total_mm[2],
            total_mm[3],
            total_mm[4],
            total_mm[5],
            max_sidecar_d2h_bytes as f64 / (1024.0 * 1024.0),
            max_h2d_bytes as f64 / 1e6,
        );

        if total_mismatches != 0 || total_covered != total_rows {
            return Err(format!(
                "parity failed: mismatches={total_mismatches} covered={total_covered}/{total_rows}"
            )
            .into());
        }
        Ok(())
    }
}
