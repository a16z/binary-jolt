//! Shared scout loading, chunk flattening, CPU prover expansion, and output
//! comparison helpers used by both `exec_kernel_judge` and `exec_device_segments`.

use std::cell::Cell;
use std::error::Error;
use std::fmt::Debug;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::{BitsRow, Bytecode, Configuration, Layout};
use binary_jolt_cuda::device::execute::{
    pack_expected_records_from_offsets, DeviceBinaryOp, DeviceMOp, DeviceStraddle, ExecCheckpoint,
    ExecChunkSpec, ExecPortRecord, ExecProgram, ExecRecordDomains, ExecSegmentSpec,
    BINARY_KIND_CARRYLESS, BINARY_KIND_GF, SELECTOR_ROWS,
};
use binary_jolt_isa::{DecodeMode, PortCycle};
use binary_jolt_prover::continuation::{ChunkBuilder, PlannedChunk};
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::plane::{BinaryJoltWitness, CycleReader, DigitWord, WitnessReader};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_recursion::ethblock_memory::{expected_output_bytes, RESULT_BYTES};
use binary_jolt_recursion::ETHEREUM_BLOCK_MEMORY;
use binary_jolt_tracer::segment::{RecordDomains, Scout, SEGMENT_ROWS};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use binary_jolt_tracer::transpile::{NativeSegmentOptions, NativeSegmentProgram};
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_verifier::admission::descriptor::rows::{self, RV64IM_ALL_XBIGINT};
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::statement::{Statement, TraceExponent};
use binary_jolt_verifier::whir::WhirBits;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use common::protected_words::ProtectedWords;
use jolt_program::execution::TraceInputs;
use rayon::prelude::*;

/// Byte value written to every device output buffer before each timed launch.
pub const POISON_BYTE: u8 = 0xA5;

const COMPARE_TILE_ROWS: usize = 65_536;
const MAX_MISMATCH_LOGS: u64 = 3;

/// Returns true when any differing byte in `got` still equals `POISON_BYTE`.
#[inline]
pub fn bytes_have_a5_residue(got: &[u8], exp: &[u8]) -> bool {
    got.iter()
        .zip(exp)
        .any(|(&g, &e)| g != e && g == POISON_BYTE)
}

#[inline]
fn u64_has_a5_residue(got: u64, exp: u64) -> bool {
    bytes_have_a5_residue(&got.to_le_bytes(), &exp.to_le_bytes())
}

#[inline]
fn u32_has_a5_residue(got: u32, exp: u32) -> bool {
    bytes_have_a5_residue(&got.to_le_bytes(), &exp.to_le_bytes())
}

#[inline]
fn bits_row_has_a5_residue(got: BitsRow, exp: BitsRow) -> bool {
    got.iter()
        .zip(exp)
        .any(|(&g, e)| g != e && u64_has_a5_residue(g, e))
}

fn m_op_has_a5_residue(got: &DeviceMOp, exp: &DeviceMOp) -> bool {
    u64_has_a5_residue(got.advice, exp.advice)
        || u32_has_a5_residue(got.cycle, exp.cycle)
        || u32_has_a5_residue(got.bc_idx, exp.bc_idx)
        || (got.opcode != exp.opcode && got.opcode == POISON_BYTE)
        || bytes_have_a5_residue(&got._pad, &exp._pad)
}

fn straddle_has_a5_residue(got: &DeviceStraddle, exp: &DeviceStraddle) -> bool {
    u64_has_a5_residue(got.ram_index, exp.ram_index)
        || u64_has_a5_residue(got.rd_pre, exp.rd_pre)
        || u64_has_a5_residue(got.inc, exp.inc)
        || u64_has_a5_residue(got.pre[0], exp.pre[0])
        || u64_has_a5_residue(got.pre[1], exp.pre[1])
        || u64_has_a5_residue(got.delta[0], exp.delta[0])
        || u64_has_a5_residue(got.delta[1], exp.delta[1])
        || u32_has_a5_residue(got.cycle, exp.cycle)
        || (got.kind_code != exp.kind_code && got.kind_code == POISON_BYTE)
        || (got.offset != exp.offset && got.offset == POISON_BYTE)
        || bytes_have_a5_residue(&got._pad, &exp._pad)
}

fn binary_op_has_a5_residue(got: &DeviceBinaryOp, exp: &DeviceBinaryOp) -> bool {
    u64_has_a5_residue(got.rs1, exp.rs1)
        || u64_has_a5_residue(got.rs2, exp.rs2)
        || u64_has_a5_residue(got.rd_pre, exp.rd_pre)
        || u64_has_a5_residue(got.inc, exp.inc)
        || u64_has_a5_residue(got.rs1_hi, exp.rs1_hi)
        || u64_has_a5_residue(got.rs2_hi, exp.rs2_hi)
        || u64_has_a5_residue(got.rd_hi_pre, exp.rd_hi_pre)
        || u64_has_a5_residue(got.rd_hi_post, exp.rd_hi_post)
        || u32_has_a5_residue(got.cycle, exp.cycle)
        || (got.kind != exp.kind && got.kind == POISON_BYTE)
        || (got.flavour != exp.flavour && got.flavour == POISON_BYTE)
        || bytes_have_a5_residue(&got._pad, &exp._pad)
}

/// Computes the standard median of a nonempty slice (upper-middle average for even lengths).
pub fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        f64::midpoint(sorted[mid - 1], sorted[mid])
    }
}

fn exec_domains_from_scout(domains: &RecordDomains) -> ExecRecordDomains {
    ExecRecordDomains {
        starts: domains.starts().to_vec(),
        straddles: domains.straddles(),
        count: domains.count(),
    }
}

/// Loaded guest program, admitted preprocessing, and block I/O state.
pub struct BlockContext {
    pub preprocessing: ProverPreprocessing<WhirBits>,
    pub source: BinaryJoltProgram,
    pub memory: MemoryConfig,
    pub protected: ProtectedWords,
    pub advice: Vec<u8>,
    pub expected_output: Vec<u8>,
    pub configuration: Configuration,
    pub genesis: Statement,
}

impl BlockContext {
    pub fn load(
        elf_path: &Path,
        input_path: &Path,
        expected_path: &Path,
    ) -> Result<Self, Box<dyn Error>> {
        let elf = fs::read(elf_path)?;
        let input_raw = fs::read(input_path)?;
        let expected_raw = fs::read(expected_path)?;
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
                outputs: expected_output.clone(),
                trusted_advice: Vec::new(),
                untrusted_advice: Vec::new(),
                panic: false,
            },
        };
        Ok(Self {
            preprocessing,
            source,
            memory,
            protected,
            advice,
            expected_output,
            configuration,
            genesis,
        })
    }

    pub fn bytecode(&self) -> &Bytecode {
        self.preprocessing.bytecode()
    }

    pub fn shared_bytecode(&self) -> StaticBytecode {
        self.preprocessing.shared_bytecode().clone()
    }
}

/// Per-chunk scout metadata delivered alongside each [`PlannedChunk`].
#[derive(Clone, Copy, Debug)]
pub struct ChunkMeta {
    pub chunk_index: usize,
    pub log_k_ram: usize,
    pub admitted_rows: usize,
    pub cycles: usize,
    pub max_segment_rows: u32,
    pub producer: &'static str,
}

fn start_scout(
    native_dir: Option<&PathBuf>,
    ctx: &BlockContext,
    domains: RecordDomains,
    initial_ram: &[(u64, u64)],
) -> Result<(Scout, &'static str), Box<dyn Error>> {
    let inputs = TraceInputs::new(Vec::new(), ctx.advice.clone(), Vec::new(), ctx.memory);
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    if let Some(dir) = native_dir {
        let native = NativeSegmentProgram::load_prebuilt_dir(
            dir,
            &ctx.source,
            DecodeMode::DataHoles,
            ctx.bytecode(),
            Some(ctx.protected.clone()),
            &domains,
            NativeSegmentOptions::default(),
        )?;
        let scout = native.start_with_ram(inputs, Some(initial_ram))?;
        return Ok((scout, "native"));
    }
    #[cfg(not(all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))))]
    if native_dir.is_some() {
        return Err("prebuilt native scout is only supported on unix x86_64/aarch64".into());
    }
    let backend = SourceTracerBackend::for_bytecode(ctx.bytecode(), DecodeMode::DataHoles)
        .with_protected_words(ctx.protected.clone());
    let scout = backend.start_interpreter_scout(&ctx.source, inputs, domains, Some(initial_ram))?;
    Ok((scout, "interpreter"))
}

/// Runs the production scout cutter over one block and invokes `on_chunk` for
/// every [`PlannedChunk`] in execution order. Returning `Ok(false)` stops early.
pub fn for_each_planned_chunk(
    ctx: &BlockContext,
    native_scout: Option<&PathBuf>,
    log_t: u8,
    mut on_chunk: impl FnMut(
        ChunkMeta,
        &ExecRecordDomains,
        PlannedChunk,
    ) -> Result<bool, Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let parameters = Default::default();
    let trace_exp = TraceExponent::try_from(u64::from(log_t))?;
    let cycles = trace_exp.cycles();
    let builder = ChunkBuilder::<WhirBits>::new(
        &ctx.preprocessing,
        &ctx.genesis,
        trace_exp,
        None,
        &parameters,
    )?
    .with_untrusted_advice(&ctx.advice, 256)?;
    let cutter = builder.into_scout_cutter()?;
    let domains = cutter.record_domains()?;
    let exec_domains = exec_domains_from_scout(&domains);

    let producer_cell = Cell::new("unknown");
    let max_seg_rows_cell = Cell::new(0_u32);
    let _ = cutter.plan_execution(
        |scout_domains, initial_ram| -> Result<Scout, Box<dyn Error>> {
            let (scout, producer) = start_scout(native_scout, ctx, scout_domains, initial_ram)?;
            let max_seg = u32::try_from(SEGMENT_ROWS + scout.longest_unaligned_run())?;
            producer_cell.set(producer);
            max_seg_rows_cell.set(max_seg);
            Ok(scout)
        },
        |scout| -> Result<(), Box<dyn Error>> {
            if scout.device().panic {
                return Err("guest execution panicked".into());
            }
            if scout.device().outputs != ctx.expected_output {
                return Err("guest output did not match expected.bin".into());
            }
            Ok(())
        },
        |plan| -> Result<bool, Box<dyn Error>> {
            let geom = plan.geometry();
            let meta = ChunkMeta {
                chunk_index: plan.index(),
                log_k_ram: usize::from(geom.log_K_ram),
                admitted_rows: plan.admitted_rows(),
                cycles,
                max_segment_rows: max_seg_rows_cell.get(),
                producer: producer_cell.get(),
            };
            on_chunk(meta, &exec_domains, plan)
        },
    )?;
    Ok(())
}

/// Flattens a [`PlannedChunk`]'s fragments into a contiguous [`ExecChunkSpec`],
/// rebasing `tape_cursor` to `tape_origin = 0` and rebasing `post_words` across
/// bulk and boundary-split fragments.
pub fn flatten_planned_chunk(
    plan: &PlannedChunk,
    program: &ExecProgram,
    bytecode: &Bytecode,
    cycles: u32,
    max_segment_rows: u32,
) -> Result<ExecChunkSpec, Box<dyn Error>> {
    let frag_count = plan.fragment_count();
    if frag_count == 0 {
        return Err("planned chunk has no fragments".into());
    }
    let packed =
        pack_expected_records_from_offsets(plan.fragment_record_offsets(), plan.record_counts())?;
    if packed.spans.len() != frag_count {
        return Err(format!(
            "packed record span count {} != fragment count {frag_count}",
            packed.spans.len()
        )
        .into());
    }

    let mut checkpoints = Vec::with_capacity(frag_count + 1);
    let mut segments = Vec::with_capacity(frag_count);
    let mut tape = Vec::new();
    let mut ports = Vec::new();
    let mut post_words = Vec::new();
    let mut observed_max_seg = max_segment_rows;

    for (idx, rec_span) in packed.spans.into_iter().enumerate() {
        let frag = plan.fragment(idx)?;
        let expected_tape = frag
            .exit
            .tape_cursor
            .checked_sub(frag.entry.tape_cursor)
            .ok_or("fragment tape cursor underflow")?;
        if expected_tape != frag.tape.len() as u64 {
            return Err(format!(
                "fragment {idx} tape len {} != cursor span {expected_tape}",
                frag.tape.len()
            )
            .into());
        }
        let seg_rows = frag
            .exit
            .row
            .checked_sub(frag.entry.row)
            .ok_or("fragment row underflow")?;
        observed_max_seg = observed_max_seg.max(u32::try_from(seg_rows)?);

        if idx == 0 {
            checkpoints.push(ExecCheckpoint {
                registers: frag.entry.registers,
                pc: frag.entry.pc,
                row: frag.entry.row,
                tape_cursor: 0,
                word_zero: frag.entry.word_zero,
            });
        } else {
            let prev = checkpoints[idx];
            if frag.entry.registers != prev.registers
                || frag.entry.pc != prev.pc
                || frag.entry.row != prev.row
                || frag.entry.word_zero != prev.word_zero
            {
                return Err(format!("fragment {idx} entry disagrees with previous exit").into());
            }
        }

        tape.extend_from_slice(frag.tape);
        let tape_end = tape.len() as u64;
        checkpoints.push(ExecCheckpoint {
            registers: frag.exit.registers,
            pc: frag.exit.pc,
            row: frag.exit.row,
            tape_cursor: tape_end,
            word_zero: frag.exit.word_zero,
        });

        let port_start = u32::try_from(ports.len())?;
        for port in frag.ports {
            let src_start = usize::try_from(port.post_start)?;
            let src_count = usize::try_from(port.post_count)?;
            let src_end = src_start
                .checked_add(src_count)
                .ok_or("port post_words slice overflow")?;
            let slice = frag
                .post_words
                .get(src_start..src_end)
                .ok_or("port post_words slice out of bounds")?;
            let dst_start = post_words.len() as u64;
            post_words.extend_from_slice(slice);
            ports.push(ExecPortRecord {
                cycle: port.cycle,
                post_start: dst_start,
                post_count: port.post_count,
            });
        }
        let port_end = u32::try_from(ports.len())?;

        segments.push(ExecSegmentSpec {
            entry_ckpt: u32::try_from(idx)?,
            exit_ckpt: u32::try_from(idx + 1)?,
            port_start,
            port_end,
            rec_span,
        });
    }

    let planned_rows = u32::try_from(plan.admitted_rows())?;
    let padding = if planned_rows < cycles {
        let filler = plan.padding_fact(bytecode)?;
        Some(program.build_padding(bytecode, &filler, plan.end_word_zero())?)
    } else {
        None
    };

    Ok(ExecChunkSpec {
        checkpoints,
        segments,
        tape,
        tape_origin: 0,
        ports,
        post_words,
        expected_records: packed.entries,
        planned_rows,
        cycles,
        max_segment_rows: observed_max_seg,
        padding,
    })
}

/// Bitmask of the native columns belonging to `sheet` (`(0..66) U layout.direct_columns()`),
/// matching `binary_jolt_prover::plane::trace_ref::native_sheet_mask`.
/// Every bit outside this mask is a sheet-0 gap or trailing spare column reserved for
/// post-execution family placement and committed verbatim by WHIR, so pre-admission
/// executor output must hold zero in every non-native bit.
pub fn native_sheet_mask(layout: &Layout, sheet: usize) -> BitsRow {
    let mut mask = [0_u64; 4];
    let start = sheet * 256;
    let end = start + 256;
    for col in (0..66).chain(layout.direct_columns().iter()) {
        if (start..end).contains(&col) {
            let local = col - start;
            mask[local / 64] |= 1_u64 << (local % 64);
        }
    }
    mask
}

/// Ground-truth CPU expansion produced by the CPU prover's own witness builder
/// (`PlannedChunk::expand_cpu_witness`).
pub struct CpuReference {
    witness: BinaryJoltWitness,
}

#[expect(
    clippy::print_stderr,
    reason = "parity comparisons log the first few failing entries for diagnosis"
)]
fn compare_typed_slice<T: PartialEq + Debug>(
    got: &[T],
    exp: &[T],
    label: &str,
    has_a5: impl Fn(&T, &T) -> bool,
) -> (u64, u64) {
    let mut mm = got.len().abs_diff(exp.len()) as u64;
    let mut a5 = 0_u64;
    if mm != 0 {
        eprintln!(
            "SIDECAR LEN MISMATCH {label}: got={} exp={}",
            got.len(),
            exp.len()
        );
    }
    for (idx, (g, e)) in got.iter().zip(exp).enumerate() {
        if g != e {
            if mm < MAX_MISMATCH_LOGS {
                eprintln!("SIDECAR MISMATCH {label}[{idx}]: got={g:?} exp={e:?}");
            }
            mm += 1;
            if has_a5(g, e) {
                a5 += 1;
            }
        }
    }
    (mm, a5)
}

#[expect(
    clippy::print_stderr,
    reason = "parity comparisons log the first few failing rows for diagnosis"
)]
fn compare_words_with_reader<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    col: usize,
    got: &[u64],
) -> Result<(u64, u64), Box<dyn Error>> {
    let cycles = reader.common().cycle_count();
    if got.len() != cycles {
        return Err(format!("word col {col} len {} != cycles {cycles}", got.len()).into());
    }
    let logged = AtomicU64::new(0);
    if col < 6 {
        let base = reader
            .trace_base_columns(0, cycles)
            .map_err(|c| format!("CPU trace_base_columns failed at cycle {c}"))?;
        let exp = base[col];
        let (mm, a5) = got
            .par_chunks(COMPARE_TILE_ROWS)
            .zip(exp.par_chunks(COMPARE_TILE_ROWS))
            .enumerate()
            .map(|(tile_idx, (g_tile, e_tile))| {
                let start = tile_idx * COMPARE_TILE_ROWS;
                let mut mm = 0_u64;
                let mut a5 = 0_u64;
                for (off, (&g, &e)) in g_tile.iter().zip(e_tile).enumerate() {
                    if g != e {
                        mm += 1;
                        if u64_has_a5_residue(g, e) {
                            a5 += 1;
                        }
                        if logged.fetch_add(1, Ordering::Relaxed) < MAX_MISMATCH_LOGS {
                            eprintln!(
                                "WORD MISMATCH w{col}[{}]: got={g:#x} exp={e:#x}",
                                start + off
                            );
                        }
                    }
                }
                (mm, a5)
            })
            .reduce(|| (0, 0), |(a0, b0), (a1, b1)| (a0 + a1, b0 + b1));
        return Ok((mm, a5));
    }

    let (mm, a5) = got
        .par_chunks(COMPARE_TILE_ROWS)
        .enumerate()
        .map_init(
            || vec![[0_u64; 8]; COMPARE_TILE_ROWS],
            |tile, (tile_idx, g_tile)| -> Result<(u64, u64), String> {
                let start = tile_idx * COMPARE_TILE_ROWS;
                let buf = &mut tile[..g_tile.len()];
                reader
                    .trace_words_into(start, buf)
                    .map_err(|c| format!("CPU trace_words_into failed at cycle {c}"))?;
                let mut mm = 0_u64;
                let mut a5 = 0_u64;
                for (off, (&g, row)) in g_tile.iter().zip(buf.iter()).enumerate() {
                    let e = row[col];
                    if g != e {
                        mm += 1;
                        if u64_has_a5_residue(g, e) {
                            a5 += 1;
                        }
                        if logged.fetch_add(1, Ordering::Relaxed) < MAX_MISMATCH_LOGS {
                            eprintln!(
                                "WORD MISMATCH w{col}[{}]: got={g:#x} exp={e:#x}",
                                start + off
                            );
                        }
                    }
                }
                Ok((mm, a5))
            },
        )
        .try_reduce(|| (0, 0), |(a0, b0), (a1, b1)| Ok((a0 + a1, b0 + b1)))
        .map_err(|msg| -> Box<dyn Error> { msg.into() })?;
    Ok((mm, a5))
}

#[expect(
    clippy::print_stderr,
    reason = "parity comparisons log the first few failing rows for diagnosis"
)]
fn compare_index_with_reader<D: DigitWord>(
    witness: &BinaryJoltWitness,
    reader: &CycleReader<'_, D>,
    got: &[u32],
) -> Result<(u64, u64), Box<dyn Error>> {
    let cycles = witness.cycle_count();
    if got.len() != cycles {
        return Err(format!("index len {} != cycles {cycles}", got.len()).into());
    }
    let (digits, packed, _) = reader
        .canonical_trace_inputs(witness.bits())
        .ok_or("CPU witness missing canonical trace inputs")?;
    let bc_field = packed.fields().bytecode_index();
    let logged = AtomicU64::new(0);
    let (mm, a5) = got
        .par_chunks(COMPARE_TILE_ROWS)
        .zip(digits.par_chunks(COMPARE_TILE_ROWS))
        .enumerate()
        .map(|(tile_idx, (g_tile, d_tile))| {
            let start = tile_idx * COMPARE_TILE_ROWS;
            let mut mm = 0_u64;
            let mut a5 = 0_u64;
            for (off, (&g, &d)) in g_tile.iter().zip(d_tile).enumerate() {
                let e = packed.read(bc_field, d) as u32;
                if g != e {
                    mm += 1;
                    if u32_has_a5_residue(g, e) {
                        a5 += 1;
                    }
                    if logged.fetch_add(1, Ordering::Relaxed) < MAX_MISMATCH_LOGS {
                        eprintln!(
                            "INDEX MISMATCH index[{}]: got={g:#x} exp={e:#x}",
                            start + off
                        );
                    }
                }
            }
            (mm, a5)
        })
        .reduce(|| (0, 0), |(a0, b0), (a1, b1)| (a0 + a1, b0 + b1));
    Ok((mm, a5))
}

#[expect(
    clippy::print_stderr,
    reason = "parity comparisons log the first few failing rows for diagnosis"
)]
fn compare_ram_trace_with_reader<D: DigitWord>(
    witness: &BinaryJoltWitness,
    reader: &CycleReader<'_, D>,
    got: &[u64],
) -> Result<(u64, u64), Box<dyn Error>> {
    let cycles = witness.cycle_count();
    if got.len() != cycles {
        return Err(format!("ram_trace len {} != cycles {cycles}", got.len()).into());
    }
    let (digits, packed, _) = reader
        .canonical_trace_inputs(witness.bits())
        .ok_or("CPU witness missing canonical trace inputs")?;
    let fields = packed.fields();
    let bc_field = fields.bytecode_index();
    let ram_field = fields.ram_index();
    let bc_rows = witness.bytecode().rows();
    let logged = AtomicU64::new(0);
    let (mm, a5) = got
        .par_chunks(COMPARE_TILE_ROWS)
        .zip(digits.par_chunks(COMPARE_TILE_ROWS))
        .enumerate()
        .map(
            |(tile_idx, (g_tile, d_tile))| -> Result<(u64, u64), String> {
                let start = tile_idx * COMPARE_TILE_ROWS;
                let mut mm = 0_u64;
                let mut a5 = 0_u64;
                for (off, (&g, &d)) in g_tile.iter().zip(d_tile).enumerate() {
                    let bc_idx = packed.read(bc_field, d) as usize;
                    let variant =
                        bc_rows
                            .get(bc_idx)
                            .and_then(|row| row.variant)
                            .ok_or_else(|| {
                                format!("invalid bytecode index {bc_idx} at cycle {}", start + off)
                            })?;
                    let ram_idx = packed.read(ram_field, d);
                    let e = ram_idx | (u64::from(variant.is_store()) << 63);
                    if g != e {
                        mm += 1;
                        if u64_has_a5_residue(g, e) {
                            a5 += 1;
                        }
                        if logged.fetch_add(1, Ordering::Relaxed) < MAX_MISMATCH_LOGS {
                            eprintln!(
                                "RAM_TRACE MISMATCH ram_trace[{}]: got={g:#x} exp={e:#x}",
                                start + off
                            );
                        }
                    }
                }
                Ok((mm, a5))
            },
        )
        .try_reduce(|| (0, 0), |(a0, b0), (a1, b1)| Ok((a0 + a1, b0 + b1)))
        .map_err(|msg| -> Box<dyn Error> { msg.into() })?;
    Ok((mm, a5))
}

fn build_m_ops_with_reader<D: DigitWord>(
    witness: &BinaryJoltWitness,
    reader: &CycleReader<'_, D>,
) -> Result<Vec<DeviceMOp>, Box<dyn Error>> {
    let Some(ir) = witness.integer_records() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(ir.len());
    for op in MOpcode::ALL {
        for (&cycle, &advice) in ir.cycles(op).iter().zip(ir.advice(op)) {
            let bc_idx = reader
                .bytecode_index(cycle as usize)
                .ok_or_else(|| format!("missing bytecode_index for M cycle {cycle}"))?;
            out.push(DeviceMOp {
                advice,
                cycle,
                bc_idx: u32::try_from(bc_idx)?,
                opcode: op as u8,
                _pad: [0; 7],
            });
        }
    }
    out.sort_by_key(|m| m.cycle);
    Ok(out)
}

fn build_straddles_with_reader<D: DigitWord>(
    witness: &BinaryJoltWitness,
    reader: &CycleReader<'_, D>,
) -> Result<Vec<DeviceStraddle>, Box<dyn Error>> {
    let (_, _, incs) = reader
        .canonical_trace_inputs(witness.bits())
        .ok_or("CPU witness missing canonical trace inputs")?;
    let load_fam = Family::StraddleLoad.ram_port_id();
    let store_fam = Family::StraddleStore.ram_port_id();
    let mut out = Vec::new();
    for (cycle, words) in reader.common().ram_port_events().records() {
        if words.len() != 2 {
            continue;
        }
        let fam = words[0].id.family;
        if fam != load_fam && fam != store_fam {
            continue;
        }
        let fetch = reader.port_fetch(cycle)?;
        let cw = witness.cycle_words(cycle)?;
        let pre0 = words[0]
            .access
            .old()
            .ok_or_else(|| format!("straddle at cycle {cycle} missing pre[0]"))?;
        let pre1 = words[1]
            .access
            .old()
            .ok_or_else(|| format!("straddle at cycle {cycle} missing pre[1]"))?;
        let delta0 = words[0].access.delta().unwrap_or(0);
        let delta1 = words[1].access.delta().unwrap_or(0);
        let kc = fetch
            .variant
            .line_for(witness.layout().configuration())
            .access
            .and_then(|access| access.kind)
            .and_then(kind_code)
            .ok_or_else(|| format!("missing straddle kind_code at cycle {cycle}"))?;
        out.push(DeviceStraddle {
            ram_index: fetch.ram_index,
            rd_pre: cw.rd_pre_value,
            inc: incs[cycle],
            pre: [pre0, pre1],
            delta: [delta0, delta1],
            cycle: u32::try_from(cycle)?,
            kind_code: kc,
            offset: fetch.pos,
            _pad: [0; 2],
        });
    }
    Ok(out)
}

fn build_binary_ops_with_reader<D: DigitWord>(
    witness: &BinaryJoltWitness,
    reader: &CycleReader<'_, D>,
) -> Result<Vec<DeviceBinaryOp>, Box<dyn Error>> {
    let (_, _, incs) = reader
        .canonical_trace_inputs(witness.bits())
        .ok_or("CPU witness missing canonical trace inputs")?;
    let view = reader.common();
    let mut out = Vec::new();
    if let Some(cl_calls) = view.carryless_calls() {
        for &(cycle, flavour) in cl_calls {
            let cw = witness.cycle_words(cycle)?;
            out.push(DeviceBinaryOp {
                rs1: cw.rs1_value,
                rs2: cw.rs2_value,
                rd_pre: cw.rd_pre_value,
                inc: incs[cycle],
                rs1_hi: 0,
                rs2_hi: 0,
                rd_hi_pre: 0,
                rd_hi_post: 0,
                cycle: u32::try_from(cycle)?,
                kind: BINARY_KIND_CARRYLESS,
                flavour,
                _pad: [0; 2],
            });
        }
    }
    if let (Some(gf_calls), Some(gf_pairs)) = (view.gf_calls(), view.gf_pairs()) {
        if gf_calls.len() != gf_pairs.len() {
            return Err(format!(
                "gf_calls len {} != gf_pairs len {}",
                gf_calls.len(),
                gf_pairs.len()
            )
            .into());
        }
        for (&(cycle, flavour), gf) in gf_calls.iter().zip(gf_pairs) {
            if gf.cycle as usize != cycle {
                return Err(format!("gf pair cycle {} != gf call cycle {cycle}", gf.cycle).into());
            }
            let cw = witness.cycle_words(cycle)?;
            out.push(DeviceBinaryOp {
                rs1: cw.rs1_value,
                rs2: cw.rs2_value,
                rd_pre: cw.rd_pre_value,
                inc: incs[cycle],
                rs1_hi: gf.rs1_hi,
                rs2_hi: gf.rs2_hi,
                rd_hi_pre: gf.rd_hi_pre,
                rd_hi_post: gf.rd_hi_post,
                cycle: u32::try_from(cycle)?,
                kind: BINARY_KIND_GF,
                flavour,
                _pad: [0; 2],
            });
        }
    }
    out.sort_by_key(|b| b.cycle);
    Ok(out)
}

impl CpuReference {
    pub fn from_planned_chunk(
        plan: PlannedChunk,
        ctx: &BlockContext,
        cycles: usize,
        layout: Layout,
    ) -> Result<Self, Box<dyn Error>> {
        let witness = plan.expand_cpu_witness(
            ctx.shared_bytecode(),
            &ctx.genesis.device.memory_layout,
            cycles,
            layout,
        )?;
        let sheets = 1_usize << witness.layout().log_sheets();
        let expected_rows = cycles
            .checked_mul(sheets)
            .ok_or("CPU witness native sheet row count overflow")?;
        if witness.bits().len() != expected_rows {
            return Err(format!(
                "CPU pre-admission witness bits len {} != expected native rows {expected_rows}",
                witness.bits().len()
            )
            .into());
        }
        // Assert by construction that the CPU reference is strictly pre-admission:
        // every gap and spare column outside `(0..66) U direct_columns()` is zero.
        for sheet in 0..sheets {
            let mask = native_sheet_mask(witness.layout(), sheet);
            let inv_mask = mask.map(|w| !w);
            if inv_mask == [0; 4] {
                continue;
            }
            let slice = &witness.bits()[sheet * cycles..(sheet + 1) * cycles];
            let bad_row = slice.par_iter().enumerate().find_map_first(|(row, &bits)| {
                let leak = [
                    bits[0] & inv_mask[0],
                    bits[1] & inv_mask[1],
                    bits[2] & inv_mask[2],
                    bits[3] & inv_mask[3],
                ];
                (leak != [0; 4]).then_some((row, leak))
            });
            if let Some((row, leak)) = bad_row {
                return Err(format!(
                    "CPU pre-admission witness has nonzero spare/gap bits in bits{sheet}[{row}]: {leak:#x?}"
                )
                .into());
            }
        }
        Ok(Self { witness })
    }

    pub fn witness(&self) -> &BinaryJoltWitness {
        &self.witness
    }

    pub fn compare_word_col(&self, col: usize, got: &[u64]) -> Result<(u64, u64), Box<dyn Error>> {
        match self.witness.reader() {
            WitnessReader::Narrow(reader) => compare_words_with_reader(&reader, col, got),
            WitnessReader::Wide(reader) => compare_words_with_reader(&reader, col, got),
        }
    }

    pub fn compare_index(&self, got: &[u32]) -> Result<(u64, u64), Box<dyn Error>> {
        match self.witness.reader() {
            WitnessReader::Narrow(reader) => compare_index_with_reader(&self.witness, &reader, got),
            WitnessReader::Wide(reader) => compare_index_with_reader(&self.witness, &reader, got),
        }
    }

    pub fn compare_ram_trace(&self, got: &[u64]) -> Result<(u64, u64), Box<dyn Error>> {
        match self.witness.reader() {
            WitnessReader::Narrow(reader) => {
                compare_ram_trace_with_reader(&self.witness, &reader, got)
            }
            WitnessReader::Wide(reader) => {
                compare_ram_trace_with_reader(&self.witness, &reader, got)
            }
        }
    }

    #[expect(
        clippy::print_stderr,
        reason = "parity comparisons log the first few failing rows for diagnosis"
    )]
    pub fn compare_bits_sheet(
        &self,
        sheet: usize,
        got: &[BitsRow],
    ) -> Result<(u64, u64), Box<dyn Error>> {
        let cycles = self.witness.cycle_count();
        if got.len() != cycles {
            return Err(format!("bits{sheet} len {} != cycles {cycles}", got.len()).into());
        }
        let start_row = sheet * cycles;
        let exp = self
            .witness
            .bits()
            .get(start_row..start_row + cycles)
            .ok_or_else(|| format!("CPU witness missing bits sheet {sheet}"))?;
        let native_mask = native_sheet_mask(self.witness.layout(), sheet);
        let logged = AtomicU64::new(0);
        let (mm, a5) = got
            .par_chunks(COMPARE_TILE_ROWS)
            .zip(exp.par_chunks(COMPARE_TILE_ROWS))
            .enumerate()
            .map(|(tile_idx, (g_tile, e_tile))| {
                let base = tile_idx * COMPARE_TILE_ROWS;
                let mut mm = 0_u64;
                let mut a5 = 0_u64;
                for (off, (&g, &e)) in g_tile.iter().zip(e_tile).enumerate() {
                    if g != e {
                        mm += 1;
                        if bits_row_has_a5_residue(g, e) {
                            a5 += 1;
                        }
                        if logged.fetch_add(1, Ordering::Relaxed) < MAX_MISMATCH_LOGS {
                            let diff = [g[0] ^ e[0], g[1] ^ e[1], g[2] ^ e[2], g[3] ^ e[3]];
                            let native_diff = [
                                diff[0] & native_mask[0],
                                diff[1] & native_mask[1],
                                diff[2] & native_mask[2],
                                diff[3] & native_mask[3],
                            ];
                            let spare_diff = [
                                diff[0] & !native_mask[0],
                                diff[1] & !native_mask[1],
                                diff[2] & !native_mask[2],
                                diff[3] & !native_mask[3],
                            ];
                            eprintln!(
                                "BITS MISMATCH bits{sheet}[{}]: got={g:#x?} exp={e:#x?} \
                                 native_diff={native_diff:#x?} spare_diff={spare_diff:#x?}",
                                base + off
                            );
                        }
                    }
                }
                (mm, a5)
            })
            .reduce(|| (0, 0), |(a0, b0), (a1, b1)| (a0 + a1, b0 + b1));
        Ok((mm, a5))
    }

    pub fn compare_m_ops(&self, got: &[DeviceMOp]) -> Result<(u64, u64), Box<dyn Error>> {
        let exp = match self.witness.reader() {
            WitnessReader::Narrow(reader) => build_m_ops_with_reader(&self.witness, &reader)?,
            WitnessReader::Wide(reader) => build_m_ops_with_reader(&self.witness, &reader)?,
        };
        Ok(compare_typed_slice(got, &exp, "M", m_op_has_a5_residue))
    }

    pub fn compare_straddles(&self, got: &[DeviceStraddle]) -> Result<(u64, u64), Box<dyn Error>> {
        let exp = match self.witness.reader() {
            WitnessReader::Narrow(reader) => build_straddles_with_reader(&self.witness, &reader)?,
            WitnessReader::Wide(reader) => build_straddles_with_reader(&self.witness, &reader)?,
        };
        Ok(compare_typed_slice(
            got,
            &exp,
            "STRADDLE",
            straddle_has_a5_residue,
        ))
    }

    pub fn compare_binary_ops(&self, got: &[DeviceBinaryOp]) -> Result<(u64, u64), Box<dyn Error>> {
        let exp = match self.witness.reader() {
            WitnessReader::Narrow(reader) => build_binary_ops_with_reader(&self.witness, &reader)?,
            WitnessReader::Wide(reader) => build_binary_ops_with_reader(&self.witness, &reader)?,
        };
        Ok(compare_typed_slice(
            got,
            &exp,
            "BINARY",
            binary_op_has_a5_residue,
        ))
    }

    pub fn expected_port_calls(&self) -> &[PortCycle] {
        self.witness.port_calls()
    }

    pub fn compare_selector_counts(
        got: &[u64; SELECTOR_ROWS],
        expected: &[u64; SELECTOR_ROWS],
    ) -> (u64, u64) {
        compare_typed_slice(got, expected, "SELECTOR", |&g, &e| u64_has_a5_residue(g, e))
    }
}
