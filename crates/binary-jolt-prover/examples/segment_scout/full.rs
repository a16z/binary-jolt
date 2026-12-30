use std::{
    cell::Cell,
    error::Error,
    fs,
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

use binary_jolt_arith::{Configuration, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    continuation::{ChunkBuilder, PlannedChunk, RecordBudget, ScoutTimings},
    prover::ProverPreprocessing,
};
use binary_jolt_recursion::ethblock_memory::ETHEREUM_BLOCK_MEMORY;
use binary_jolt_tracer::{
    segment::{RecordDomains, Scout},
    transpile::{NativeSegmentOptions, NativeSegmentProgram},
    BinaryJoltProgram, SourceTracerBackend,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self},
        Admission, DescriptorPolicy,
    },
    statement::Statement,
    whir::WhirBits,
    HashSuite,
};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_program::execution::TraceInputs;
#[cfg(unix)]
use libc::CLOCK_THREAD_CPUTIME_ID;
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{Input, LockHandle, Options, Producer, RowKind};

const CHUNK_CAP: u32 = 256;

#[cfg(unix)]
fn thread_cpu_ns() -> u64 {
    let mut stamp = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `stamp` is a writable, properly aligned `timespec` on the stack.
    if unsafe { libc::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &raw mut stamp) } != 0 {
        return 0;
    }
    let secs = u64::try_from(stamp.tv_sec).unwrap_or(0);
    let nanos = u64::try_from(stamp.tv_nsec).unwrap_or(0);
    secs.saturating_mul(1_000_000_000).saturating_add(nanos)
}

#[cfg(not(unix))]
fn thread_cpu_ns() -> u64 {
    0
}

pub(super) fn admit(
    row: RowKind,
    suite: HashSuite,
    configuration: Configuration,
) -> Result<Admission, Box<dyn Error>> {
    match row {
        RowKind::Production => {
            let descriptor = rows::scoped_eth_block_for(configuration, suite)?;
            Ok(Admission::admit(
                DescriptorPolicy::release(),
                &descriptor.encode(),
            )?)
        }
        RowKind::Benchmark => {
            if suite != HashSuite::Sha3_256 {
                return Err("benchmark continuation rows require --suite sha3_256".into());
            }
            let descriptor = rows::continuation_advice_benchmark(configuration)?;
            Ok(Admission::admit(
                DescriptorPolicy::with_continuations(CHUNK_CAP),
                &descriptor.encode(),
            )?)
        }
    }
}

#[derive(Serialize)]
struct ChunkReport {
    chunk: usize,
    rows: u64,
    end_row: u64,
    log_k_ram: u8,
    wall_ms: f64,
    cpu_ms: f64,
    wall_mips: f64,
    cpu_mips: f64,
    next_seg_ms: f64,
    try_seg_ms: f64,
    boundary_ms: f64,
    publish_ms: f64,
    cut_state_ms: f64,
    segments: usize,
    boundary_replays: usize,
}

#[derive(Serialize)]
struct RunReport {
    builder_ms: f64,
    load_ms: f64,
    exec_ms: f64,
    cpu_ms: f64,
    rows: u64,
    wall_mips: f64,
    cpu_mips: f64,
    keccak_calls: [u64; 4],
    bigint_calls: u64,
    plan_sha256: String,
    chunks: Vec<ChunkReport>,
}

fn hash_chunk(hasher: &mut Sha256, chunk: &PlannedChunk) -> Result<(), Box<dyn Error>> {
    let geo = chunk.geometry();
    hasher.update((chunk.index() as u64).to_le_bytes());
    hasher.update((chunk.admitted_rows() as u64).to_le_bytes());
    hasher.update(geo.end.to_le_bytes());
    hasher.update([geo.role as u8, geo.log_K_ram]);
    let snap = chunk.snapshot_out_log_words()?;
    hasher.update([u8::from(snap.is_some()), snap.unwrap_or(0)]);
    for count in chunk.m_record_counts()? {
        hasher.update((count as u64).to_le_bytes());
    }
    if let Some(profile) = chunk.declared_profile() {
        let entries: Vec<_> = profile.iter().collect();
        hasher.update((entries.len() as u64).to_le_bytes());
        for (ty, cap) in entries {
            hasher.update(u32::from(ty.id()).to_le_bytes());
            hasher.update(cap.to_le_bytes());
        }
    } else {
        hasher.update(0_u64.to_le_bytes());
    }
    Ok(())
}

pub(super) fn run_full(options: &Options) -> Result<(), Box<dyn Error>> {
    let (input, advice, memory, decode) = match &options.input {
        Some(Input::Jeth(path)) => (
            Vec::new(),
            postcard::to_stdvec(&fs::read(path)?)?,
            ETHEREUM_BLOCK_MEMORY,
            DecodeMode::DataHoles,
        ),
        Some(Input::Public(path)) => (
            fs::read(path)?,
            Vec::new(),
            options.public_memory.unwrap_or_default(),
            DecodeMode::Strict,
        ),
        None => (
            Vec::new(),
            Vec::new(),
            options.public_memory.unwrap_or_default(),
            DecodeMode::Strict,
        ),
    };
    let elf = fs::read(&options.elf)?;
    let admission = admit(options.row, options.suite, options.configuration)?;
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        decode,
        (),
        options.configuration.ap(),
        options.configuration,
        &admission,
    )?;
    let (mut decoded, memory, protected) = admitted.into_parts();
    decoded.memory_init = Vec::new();
    let source = BinaryJoltProgram::from_rv64_image_with_mode(
        elf,
        Vec::new(),
        decoded,
        preprocessing.bytecode().configuration().source_profile(),
        decode,
    );
    let genesis = Statement {
        continuation: None,
        device: JoltDevice {
            memory_layout: MemoryLayout::try_new(&memory)?,
            inputs: input.clone(),
            outputs: Vec::new(),
            trusted_advice: Vec::new(),
            untrusted_advice: Vec::new(),
            panic: false,
        },
    };
    let log_t = TraceExponent::try_from(u64::from(options.log_t))?;
    let parameters = preprocessing.registered_parameters()?;

    let prebuilt_program = if let Some(dir) = options.native_scout.as_deref() {
        let domains = RecordBudget::scout_domains_for(&preprocessing, options.log_t as u8)?;
        let load_started = Instant::now();
        let program = NativeSegmentProgram::load_prebuilt_dir(
            dir,
            &source,
            decode,
            preprocessing.bytecode(),
            Some(protected.clone()),
            &domains,
            NativeSegmentOptions::default(),
        )?;
        Some((program, load_started.elapsed().as_secs_f64() * 1e3))
    } else if matches!(options.producer, Producer::Native) {
        let domains = RecordBudget::scout_domains_for(&preprocessing, options.log_t as u8)?;
        let hot_pcs = options
            .hot_pcs
            .as_ref()
            .map(fs::read_to_string)
            .transpose()?
            .as_deref()
            .unwrap_or_default()
            .split_whitespace()
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()?;
        let load_started = Instant::now();
        let program = NativeSegmentProgram::compile(
            &source,
            decode,
            preprocessing.bytecode(),
            Some(protected.clone()),
            &domains,
            NativeSegmentOptions {
                hot_pcs: &hot_pcs,
                ..options.native
            },
        )?;
        Some((program, load_started.elapsed().as_secs_f64() * 1e3))
    } else {
        None
    };

    let _lock = LockHandle::acquire(options.lock_command.as_deref())?;
    let mut runs = Vec::with_capacity(options.repeats);
    for run_idx in 0..options.repeats {
        let builder_started = Instant::now();
        let mut builder = ChunkBuilder::new(&preprocessing, &genesis, log_t, None, &parameters)?;
        if !advice.is_empty() {
            builder = builder.with_scout_advice(&advice, CHUNK_CAP)?;
        }
        let cutter = builder.into_scout_cutter()?;
        let builder_ms = builder_started.elapsed().as_secs_f64() * 1e3;

        let load_ms = Cell::new(if run_idx == 0 {
            prebuilt_program.as_ref().map_or(0.0, |(_, ms)| *ms)
        } else {
            0.0
        });
        let chunk_start = Cell::new(Instant::now());
        let chunk_cpu_start = Cell::new(0_u64);
        let keccak_calls = Cell::new([0_u64; 4]);
        let bigint_calls = Cell::new(0_u64);
        let mut exec_elapsed = Duration::ZERO;
        let mut total_cpu_ns = 0_u64;
        let mut total_rows = 0_u64;
        let mut plan_hasher = Sha256::new();
        let mut chunks = Vec::new();
        let mut total_timings = ScoutTimings::default();

        let _ = cutter.plan_execution(
            |domains: RecordDomains, image: &[(u64, u64)]| -> Result<Scout, Box<dyn Error>> {
                let inputs = TraceInputs::new(input.clone(), advice.clone(), Vec::new(), memory);
                let start_t = Instant::now();
                let scout = if let Some((program, _)) = &prebuilt_program {
                    program.start_with_ram(inputs, Some(image))?
                } else {
                    SourceTracerBackend::for_bytecode(preprocessing.bytecode(), decode)
                        .with_protected_words(protected.clone())
                        .start_interpreter_scout(&source, inputs, domains, Some(image))?
                };
                load_ms.set(load_ms.get() + start_t.elapsed().as_secs_f64() * 1e3);
                chunk_start.set(Instant::now());
                chunk_cpu_start.set(thread_cpu_ns());
                Ok(scout)
            },
            |scout| {
                keccak_calls.set(scout.keccak_counts());
                bigint_calls.set(scout.bigint_calls());
                if scout.panicked() {
                    return Err("guest halted with ebreak".into());
                }
                Ok(())
            },
            |cut| {
                let elapsed = chunk_start.get().elapsed();
                let cpu_ns = thread_cpu_ns().saturating_sub(chunk_cpu_start.get());
                exec_elapsed += elapsed;
                total_cpu_ns = total_cpu_ns.saturating_add(cpu_ns);
                let rows = cut.admitted_rows() as u64;
                total_rows += rows;
                let timings = cut.scout_timings();
                total_timings.cut_state_ms += timings.cut_state_ms;
                total_timings.next_seg_ms += timings.next_seg_ms;
                total_timings.try_seg_ms += timings.try_seg_ms;
                total_timings.boundary_ms += timings.boundary_ms;
                total_timings.publish_ms += timings.publish_ms;
                total_timings.segments += timings.segments;
                total_timings.boundary_replays += timings.boundary_replays;
                hash_chunk(&mut plan_hasher, &cut)?;
                let wall_ms = elapsed.as_secs_f64() * 1e3;
                let cpu_ms = cpu_ns as f64 / 1e6;
                chunks.push(ChunkReport {
                    chunk: cut.index(),
                    rows,
                    end_row: cut.geometry().end,
                    log_k_ram: cut.geometry().log_K_ram,
                    wall_ms,
                    cpu_ms,
                    wall_mips: if wall_ms > 0.0 {
                        rows as f64 / (wall_ms * 1e3)
                    } else {
                        0.0
                    },
                    cpu_mips: if cpu_ms > 0.0 {
                        rows as f64 / (cpu_ms * 1e3)
                    } else {
                        0.0
                    },
                    next_seg_ms: timings.next_seg_ms,
                    try_seg_ms: timings.try_seg_ms,
                    boundary_ms: timings.boundary_ms,
                    publish_ms: timings.publish_ms,
                    cut_state_ms: timings.cut_state_ms,
                    segments: timings.segments,
                    boundary_replays: timings.boundary_replays,
                });
                chunk_start.set(Instant::now());
                chunk_cpu_start.set(thread_cpu_ns());
                Ok(true)
            },
        )?;

        let exec_ms = exec_elapsed.as_secs_f64() * 1e3;
        let cpu_ms = total_cpu_ns as f64 / 1e6;
        runs.push(RunReport {
            builder_ms,
            load_ms: load_ms.get(),
            exec_ms,
            cpu_ms,
            rows: total_rows,
            wall_mips: if exec_ms > 0.0 {
                total_rows as f64 / (exec_ms * 1e3)
            } else {
                0.0
            },
            cpu_mips: if cpu_ms > 0.0 {
                total_rows as f64 / (cpu_ms * 1e3)
            } else {
                0.0
            },
            keccak_calls: keccak_calls.get(),
            bigint_calls: bigint_calls.get(),
            plan_sha256: hex::encode(plan_hasher.finalize()),
            chunks,
        });
    }

    let best = runs
        .iter()
        .max_by(|a, b| a.wall_mips.total_cmp(&b.wall_mips))
        .ok_or("no runs executed")?;
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer_pretty(
        &mut stdout,
        &serde_json::json!({
            "mode": "full",
            "producer": if options.native_scout.is_some() { "prebuilt" } else if matches!(options.producer, Producer::Native) { "native" } else { "interpreter" },
            "native_scout": options.native_scout.as_deref().map(Path::display).map(|d| d.to_string()),
            "log_t": options.log_t,
            "profile_mask": options.configuration.mask(),
            "repeats": options.repeats,
            "rows": best.rows,
            "best_exec_ms": best.exec_ms,
            "best_cpu_ms": best.cpu_ms,
            "best_wall_mips": best.wall_mips,
            "best_cpu_mips": best.cpu_mips,
            "plan_sha256": best.plan_sha256,
            "keccak_calls": best.keccak_calls,
            "bigint_calls": best.bigint_calls,
            "best_chunks": best.chunks,
            "runs": runs,
        }),
    )?;
    writeln!(stdout)?;
    Ok(())
}

pub(super) fn load_prebuilt_bare(
    dir: &Path,
    elf: Vec<u8>,
    memory: MemoryConfig,
    decode: DecodeMode,
    options: &Options,
) -> Result<(NativeSegmentProgram, MemoryConfig, f64), Box<dyn Error>> {
    let admission = admit(options.row, options.suite, options.configuration)?;
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        decode,
        (),
        options.configuration.ap(),
        options.configuration,
        &admission,
    )?;
    let (mut decoded, memory, protected) = admitted.into_parts();
    decoded.memory_init = Vec::new();
    let source = BinaryJoltProgram::from_rv64_image_with_mode(
        elf,
        Vec::new(),
        decoded,
        preprocessing.bytecode().configuration().source_profile(),
        decode,
    );
    let domains = RecordBudget::scout_domains_for(&preprocessing, options.log_t as u8)?;
    let started = Instant::now();
    let program = NativeSegmentProgram::load_prebuilt_dir(
        dir,
        &source,
        decode,
        preprocessing.bytecode(),
        Some(protected),
        &domains,
        NativeSegmentOptions::default(),
    )?;
    Ok((program, memory, started.elapsed().as_secs_f64()))
}
