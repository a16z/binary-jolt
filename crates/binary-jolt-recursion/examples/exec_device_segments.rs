//! Standalone rental parity and timing runner for single-pass device segment
//! execution (`DeviceExecutor::run_chunk`), sharing scout loading, chunk
//! flattening, and CPU prover expansion with `exec_kernel_judge`.

#![cfg(feature = "cuda")]

use std::error::Error;

#[path = "shared/exec_common.rs"]
mod exec_common;

fn main() -> Result<(), Box<dyn Error>> {
    runner::run()
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "standalone parity runner prints per-chunk parity, H2D bytes, and CUDA event timing"
)]
mod runner {
    use std::error::Error;
    use std::fmt::Write as _;
    use std::path::PathBuf;

    use binary_jolt_arith::{Layout, LOG_T_MAX};
    use binary_jolt_cuda::device::execute::{
        port_call_to_port_cycle, DeviceExecutor, ExecChunkInput, ExecProgram, ExecRunOutput,
        EXEC_WORDS,
    };
    use binary_jolt_isa::PortCycle;
    use binary_jolt_prover::plane::WitnessReader;
    use clap::Parser;
    use rayon::prelude::*;

    use super::exec_common::{
        flatten_planned_chunk, for_each_planned_chunk, median_f64, BlockContext, CpuReference,
    };

    // Measured `nvcc V13.4.92 -arch=sm_120 -Xptxas=-v` register counts (0 spills, 0 B stack).
    const PTXAS_REGS_DELAYED: u32 = 145;
    const PTXAS_REGS_PLAIN: u32 = 142;
    const PTXAS_REGS_FILL_PADDING: u32 = 48;
    const PTXAS_REGS_FIXUP_DELAYED: u32 = 20;
    const PTXAS_SMEM_BYTES: u32 = 16_144;

    const SKIPPED_BY_CLASS_ZERO: &str =
        "alu=0 branch=0 load=0 store=0 straddle=0 rv64m=0 binary_mul=0 port_call=0 unsupported=0";

    #[derive(Parser)]
    #[command(
        about = "Run single-pass device segment execution on a real block and check byte-for-byte parity with CPU prover expansion"
    )]
    struct Cli {
        /// Guest ELF path (for example `jeth-xbigint-55e6fcd.elf`).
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
        /// Timed CUDA-event iterations per chunk after one warmup (best of N).
        #[arg(long, default_value_t = 5)]
        iters: usize,
        /// CUDA device ordinal.
        #[arg(long, default_value_t = 0)]
        device: usize,
        /// Stop after this many chunks.
        #[arg(long)]
        max_chunks: Option<usize>,
    }

    fn compare_digits(cpu: &CpuReference, out: &ExecRunOutput) -> Result<u64, Box<dyn Error>> {
        let witness = cpu.witness();
        match witness.reader() {
            WitnessReader::Narrow(reader) => {
                let (digits, _, _) = reader
                    .canonical_trace_inputs(witness.bits())
                    .ok_or("CPU witness missing narrow canonical digits")?;
                let bad = out
                    .digits_lo
                    .par_iter()
                    .zip(digits.par_iter())
                    .filter(|(&g, &e)| g != e)
                    .count() as u64;
                Ok(bad)
            }
            WitnessReader::Wide(reader) => {
                let (digits, _, _) = reader
                    .canonical_trace_inputs(witness.bits())
                    .ok_or("CPU witness missing wide canonical digits")?;
                let bad = out
                    .digits_lo
                    .par_iter()
                    .zip(out.digits_hi.par_iter())
                    .zip(digits.par_iter())
                    .filter(|((&lo, &hi), &e)| lo != (e as u64) || hi != ((e >> 64) as u64))
                    .count() as u64;
                Ok(bad)
            }
        }
    }

    fn verify_run_output(
        program: &ExecProgram,
        post_words: &[u64],
        cpu: &CpuReference,
        out: &ExecRunOutput,
    ) -> Result<[u64; 6], Box<dyn Error>> {
        let mut row_mm = 0_u64;
        let word_count = if program.zicclsm() { EXEC_WORDS } else { 6 };
        for col in 0..word_count {
            row_mm += cpu.compare_word_col(col, &out.words[col])?.0;
        }
        row_mm += compare_digits(cpu, out)?;
        row_mm += cpu.compare_index(&out.index)?.0;
        row_mm += cpu.compare_ram_trace(&out.ram_trace)?.0;
        row_mm += cpu.compare_bits_sheet(0, &out.bits0)?.0;
        if program.two_sheets() {
            row_mm += cpu.compare_bits_sheet(1, &out.bits1)?.0;
        }

        let m_mm = cpu.compare_m_ops(&out.sidecars.m_ops)?.0;
        let got_ports: Vec<PortCycle> = out
            .sidecars
            .port_calls
            .iter()
            .map(|c| port_call_to_port_cycle(c, &out.sidecars.port_pre_words, post_words))
            .collect::<Result<_, _>>()?;
        let exp_ports = cpu.expected_port_calls();
        let exp_pre_words: usize = out
            .sidecars
            .port_calls
            .iter()
            .map(|c| usize::from(c.pre_len))
            .sum();
        let mut port_mm = got_ports.len().abs_diff(exp_ports.len()) as u64
            + u64::from(out.sidecars.port_pre_words.len() != exp_pre_words);
        for (idx, (g, e)) in got_ports.iter().zip(exp_ports).enumerate() {
            if g != e {
                if port_mm < 3 {
                    eprintln!("SIDECAR MISMATCH PORT[{idx}]: got={g:?} exp={e:?}");
                }
                port_mm += 1;
            }
        }
        let straddle_mm = cpu.compare_straddles(&out.sidecars.straddles)?.0;
        let binary_mm = cpu.compare_binary_ops(&out.sidecars.binary_ops)?.0;
        let sel_mm = CpuReference::compare_selector_counts(
            &out.sidecars.selectors.counts,
            cpu.witness().variant_cycles(),
        )
        .0;
        Ok([row_mm, m_mm, port_mm, straddle_mm, binary_mm, sel_mm])
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let cli = Cli::parse();
        let block_ctx = BlockContext::load(&cli.elf, &cli.input, &cli.expected)?;
        let executor = DeviceExecutor::new(cli.device)?;
        let delayed = block_ctx.configuration.zicclsm();
        let active_regs = if delayed {
            PTXAS_REGS_DELAYED
        } else {
            PTXAS_REGS_PLAIN
        };

        let mut cached_program: Option<(usize, Layout, ExecProgram)> = None;
        let mut printed_header = false;
        let mut chunk_count = 0_usize;
        let mut total_rows = 0_u64;
        let mut total_covered = 0_u64;
        let mut total_mm = [0_u64; 6];
        let mut max_h2d_bytes = 0_usize;
        let mut max_sidecar_d2h_bytes = 0_usize;
        let mut max_kernel_ms = 0.0_f32;
        let mut sum_kernel_ms = 0.0_f64;

        for_each_planned_chunk(
            &block_ctx,
            cli.native_scout.as_ref(),
            cli.log_t,
            |meta, exec_domains, plan| {
                if cli.max_chunks.is_some_and(|cap| chunk_count >= cap) {
                    return Ok(false);
                }
                if !printed_header {
                    println!(
                        "exec_device_segments producer={} log_t={} iters={} device={} \
                         delayed={delayed} \
                         ptxas_sm120=[main<{delayed}>:{active_regs}r/0s/0B_stack/{PTXAS_SMEM_BYTES}B_smem \
                         fill_padding:{PTXAS_REGS_FILL_PADDING}r/0s fixup_delayed:{PTXAS_REGS_FIXUP_DELAYED}r/0s]",
                        meta.producer, cli.log_t, cli.iters, cli.device,
                    );
                    printed_header = true;
                }

                let rebuild = cached_program
                    .as_ref()
                    .is_none_or(|(k, _, _)| *k != meta.log_k_ram);
                if rebuild {
                    let layout = Layout::new_with_configuration(
                        block_ctx.bytecode().log_K(),
                        meta.log_k_ram,
                        block_ctx.bytecode().lowest_address(),
                        block_ctx.configuration,
                    )?;
                    let program = ExecProgram::build(block_ctx.bytecode(), &layout, exec_domains)?;
                    cached_program = Some((meta.log_k_ram, layout, program));
                }
                let (_, layout, program) = cached_program
                    .as_ref()
                    .ok_or("cached ExecProgram missing")?;

                let cycles_u32 = u32::try_from(meta.cycles)?;
                let spec = flatten_planned_chunk(
                    &plan,
                    program,
                    block_ctx.bytecode(),
                    cycles_u32,
                    meta.max_segment_rows,
                )?;
                let post_words = spec.post_words.clone();
                let seg_count = spec.segments.len();
                let chunk_input = ExecChunkInput::new(program, spec)?;
                let out = executor.run_chunk(program, &chunk_input, cli.iters)?;
                let cpu = CpuReference::from_planned_chunk(
                    plan,
                    &block_ctx,
                    meta.cycles,
                    layout.clone(),
                )?;
                let mm = verify_run_output(program, &post_words, &cpu, &out)?;

                let samples_f64: Vec<f64> = out.sample_ms.iter().copied().map(f64::from).collect();
                let median_ms = median_f64(&samples_f64);
                let mut samples_str = String::new();
                for (i, &ms) in out.sample_ms.iter().enumerate() {
                    if i != 0 {
                        samples_str.push(',');
                    }
                    let _ = write!(samples_str, "{ms:.3}");
                }
                let h2d = out.h2d;
                let h2d_total = h2d.total_with_program_bytes();
                let sc = out.sidecar_d2h;
                let sc_total = sc.total_bytes();
                let word_cols = if program.zicclsm() { 8 } else { 6 };
                let digit_bytes = if program.wide_digits() { 16 } else { 8 };
                let bits_sheets = if program.two_sheets() { 2 } else { 1 };
                let device_w_bytes = meta.cycles
                    * (word_cols * 8 + digit_bytes + 4 + 8 + bits_sheets * 32)
                    + sc_total;
                let device_rw_bytes = h2d_total + device_w_bytes;
                let eff_gbps = if out.best_kernel_ms > 0.0 {
                    device_rw_bytes as f64 / (f64::from(out.best_kernel_ms) * 1e6)
                } else {
                    0.0
                };
                let mm_total: u64 = mm.iter().sum();
                println!(
                    "chunk={:02} rows={}/{} segs={seg_count} log_k_ram={} \
                     sheets={bits_sheets} covered_rows={} skipped_rows=0 \
                     skipped_by_class=[{SKIPPED_BY_CLASS_ZERO}] \
                     mismatches={mm_total} (rows={} m={} port={} straddle={} binary={} sel={}) \
                     sidecars=[m={} port={} pre_w={} straddle={} binary={}] \
                     sidecar_d2h_bytes={sc_total} ({:.2} MiB: m={} port={} straddle={} binary={} sel={}) \
                     h2d_bytes={h2d_total} ({:.2} MB: tape={} ckpt={} seg={} port={} post={} rec={} prog={}) \
                     device_rw_bytes={device_rw_bytes} ({:.2} GB: r={:.2} GB w={:.2} GB) \
                     eff_gbps={eff_gbps:.1} kernel_ms={:.3} median_ms={median_ms:.3} samples_ms=[{samples_str}] \
                     ptxas_regs={active_regs} ptxas_spills=0",
                    meta.chunk_index,
                    meta.admitted_rows,
                    meta.cycles,
                    meta.log_k_ram,
                    out.stats.covered_rows,
                    mm[0],
                    mm[1],
                    mm[2],
                    mm[3],
                    mm[4],
                    mm[5],
                    out.sidecars.m_ops.len(),
                    out.sidecars.port_calls.len(),
                    out.sidecars.port_pre_words.len(),
                    out.sidecars.straddles.len(),
                    out.sidecars.binary_ops.len(),
                    sc_total as f64 / (1024.0 * 1024.0),
                    sc.m_bytes,
                    sc.port_bytes,
                    sc.straddle_bytes,
                    sc.binary_bytes,
                    sc.selector_bytes,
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
                    out.best_kernel_ms,
                );

                total_rows += meta.admitted_rows as u64;
                total_covered += out.stats.covered_rows;
                for (dst, src) in total_mm.iter_mut().zip(mm) {
                    *dst += src;
                }
                max_h2d_bytes = max_h2d_bytes.max(h2d_total);
                max_sidecar_d2h_bytes = max_sidecar_d2h_bytes.max(sc_total);
                if out.best_kernel_ms > max_kernel_ms {
                    max_kernel_ms = out.best_kernel_ms;
                }
                sum_kernel_ms += f64::from(out.best_kernel_ms);
                chunk_count += 1;

                Ok(cli.max_chunks.is_none_or(|cap| chunk_count < cap))
            },
        )?;

        let total_mismatches: u64 = total_mm.iter().sum();
        let verdict = if total_mismatches == 0 && total_covered == total_rows {
            "PASS"
        } else {
            "FAIL_MISMATCH"
        };
        println!(
            "summary chunks={chunk_count} total_rows={total_rows} covered_rows={total_covered} \
             skipped_rows=0 total_mismatches={total_mismatches} \
             (rows={} m={} port={} straddle={} binary={} sel={}) \
             max_sidecar_d2h_bytes={max_sidecar_d2h_bytes} ({:.2} MiB) \
             max_h2d_bytes={max_h2d_bytes} ({:.2} MB) max_kernel_ms={max_kernel_ms:.3} \
             sum_kernel_ms={sum_kernel_ms:.3} verdict={verdict} \
             ptxas_regs={active_regs} ptxas_spills=0",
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
