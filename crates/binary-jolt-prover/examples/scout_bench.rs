//! Production scout benchmark & parity harness (temporary measurement tool).

use std::{
    cell::Cell,
    error::Error,
    ffi::OsString,
    fs,
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};

use binary_jolt_arith::{Configuration, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    continuation::{ChunkBuilder, RecordBudget, ScoutTimings},
    prover::ProverPreprocessing,
};
use binary_jolt_recursion::ETHEREUM_BLOCK_MEMORY;
use binary_jolt_tracer::{
    segment::Segment,
    transpile::{NativeSegmentOptions, NativeSegmentProgram},
    BinaryJoltProgram, SourceTracerBackend,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self, RV64IM_ALL_XBIGINT},
        Admission, DescriptorPolicy,
    },
    statement::Statement,
    whir::WhirBits,
    HashSuite,
};
use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_program::execution::TraceInputs;
use serde::Serialize;
use sha3::{Digest, Sha3_256};

const CHUNK_CAP: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Full,
    NoStream,
    Bare,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::NoStream => "nostream",
            Self::Bare => "bare",
        }
    }
}

struct Args {
    elf: PathBuf,
    jeth: PathBuf,
    native_scout: Option<PathBuf>,
    mode: Mode,
    log_t: u8,
    digest: bool,
    repeat: usize,
}

impl Args {
    fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, Box<dyn Error>> {
        let mut elf = None;
        let mut jeth = None;
        let mut native_scout = None;
        let mut mode = Mode::NoStream;
        let mut log_t = 26u8;
        let mut digest = false;
        let mut repeat = 1usize;
        while let Some(flag) = args.next() {
            if flag == "--digest" {
                digest = true;
                continue;
            }
            let val = args.next().ok_or("missing flag value")?;
            match flag.to_str() {
                Some("--elf") => elf = Some(PathBuf::from(val)),
                Some("--jeth") => jeth = Some(PathBuf::from(val)),
                Some("--native-scout") => native_scout = Some(PathBuf::from(val)),
                Some("--log-t") => {
                    log_t = val.to_str().ok_or("bad log-t")?.parse()?;
                }
                Some("--repeat") => {
                    repeat = val.to_str().ok_or("bad repeat")?.parse()?;
                }
                Some("--mode") => {
                    mode = match val.to_str() {
                        Some("full") => Mode::Full,
                        Some("nostream") => Mode::NoStream,
                        Some("bare") => Mode::Bare,
                        _ => return Err("mode must be full|nostream|bare".into()),
                    };
                }
                _ => return Err(format!("unknown flag {}", flag.display()).into()),
            }
        }
        Ok(Self {
            elf: elf.ok_or("missing --elf")?,
            jeth: jeth.ok_or("missing --jeth")?,
            native_scout,
            mode,
            log_t,
            digest,
            repeat,
        })
    }
}

fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid writable `timespec`.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut ts) } != 0 {
        return 0;
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

#[derive(Serialize)]
struct ChunkReport {
    index: usize,
    rows: u64,
    total_rows: u64,
    is_terminal: bool,
    log_k_ram: u8,
    wall_ms: f64,
    cpu_ms: f64,
    wall_mips: f64,
    cpu_mips: f64,
    cut_state_ms: f64,
    next_seg_ms: f64,
    try_seg_ms: f64,
    boundary_ms: f64,
    publish_ms: f64,
    stream_ms: f64,
    segments: usize,
    boundary_replays: usize,
    plan_sha256: Option<String>,
    segment_data_sha256: Option<String>,
    ram_sha256: Option<String>,
    tape_words: Option<usize>,
    ports: Option<usize>,
    post_words: Option<usize>,
    checkpoints: Option<usize>,
    fragments: Option<usize>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse(std::env::args_os().skip(1))?;
    let configuration: Configuration = RV64IM_ALL_XBIGINT;
    let setup_start = Instant::now();
    let elf = fs::read(&args.elf)?;
    let raw_input = fs::read(&args.jeth)?;
    let advice = postcard::to_stdvec(&raw_input)?;
    let row = rows::scoped_eth_block_for(configuration, HashSuite::Sha3_256)?;
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
    let (preprocessing, pending, admitted) = ProverPreprocessing::<WhirBits>::prepare_advice_scout(
        &elf,
        ETHEREUM_BLOCK_MEMORY,
        DecodeMode::DataHoles,
        configuration.ap(),
        configuration,
        &admission,
    )?;
    let _ = pending;
    let (mut decoded, memory, protected) = admitted.into_parts();
    decoded.memory_init = Vec::new();
    let source = BinaryJoltProgram::from_predecoded_with_mode(
        elf,
        decoded,
        preprocessing.bytecode().configuration().source_profile(),
        DecodeMode::DataHoles,
    );
    let setup_ms = setup_start.elapsed().as_secs_f64() * 1e3;

    if args.mode == Mode::Bare {
        let domains = RecordBudget::scout_domains_for(&preprocessing, args.log_t)?;
        let load_start = Instant::now();
        let native_prog = args
            .native_scout
            .as_deref()
            .map(|dir| {
                NativeSegmentProgram::load_prebuilt_dir(
                    dir,
                    &source,
                    DecodeMode::DataHoles,
                    preprocessing.bytecode(),
                    Some(protected.clone()),
                    &domains,
                    NativeSegmentOptions::default(),
                )
            })
            .transpose()?;
        let load_ms = load_start.elapsed().as_secs_f64() * 1e3;
        let inputs = TraceInputs::new(Vec::new(), advice, Vec::new(), memory);
        let mut scout = if let Some(native) = native_prog.as_ref() {
            native.start(inputs)?
        } else {
            let layout = MemoryLayout::try_new(&memory)?;
            let backend = SourceTracerBackend::for_bytecode(
                preprocessing.bytecode(),
                DecodeMode::DataHoles,
            )
            .with_program_end_limit(layout.stack_end)
            .with_protected_words(protected);
            backend.start_scout(&source, inputs, domains)?
        };
        let target_rows = 1_u64 << args.log_t;
        let exec_start = Instant::now();
        let cpu_start = thread_cpu_ns();
        let mut total_rows = 0_u64;
        let mut chunk_rows = 0_u64;
        let mut segments = 0_usize;
        let mut seg = Segment::default();
        while scout.next_segment_into(&mut seg)? {
            segments += 1;
            total_rows += seg.census.rows;
            chunk_rows += seg.census.rows;
            if chunk_rows >= target_rows {
                let _ = scout.take_dirty_pages();
                scout.clear_data();
                chunk_rows = 0;
            }
        }
        let wall = exec_start.elapsed();
        let cpu_ns = thread_cpu_ns().saturating_sub(cpu_start);
        let wall_ms = wall.as_secs_f64() * 1e3;
        let cpu_ms = cpu_ns as f64 / 1e6;
        let mut out = std::io::stdout().lock();
        serde_json::to_writer_pretty(
            &mut out,
            &serde_json::json!({
                "mode": "bare",
                "native": native_prog.is_some(),
                "setup_ms": setup_ms,
                "load_ms": load_ms,
                "rows": total_rows,
                "segments": segments,
                "wall_ms": wall_ms,
                "cpu_ms": cpu_ms,
                "wall_mips": total_rows as f64 / wall.as_secs_f64() / 1e6,
                "cpu_mips": total_rows as f64 / (cpu_ns as f64 / 1e9) / 1e6,
                "panicked": scout.panicked(),
            }),
        )?;
        writeln!(out)?;
        return Ok(());
    }

    let layout = MemoryLayout::try_new(&memory)?;
    let genesis = Statement {
        continuation: None,
        device: JoltDevice {
            memory_layout: layout.clone(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            trusted_advice: Vec::new(),
            untrusted_advice: Vec::new(),
            panic: false,
        },
    };
    let params = preprocessing.registered_parameters()?;
    let log_t_exp = TraceExponent::try_from(u64::from(args.log_t))?;

    let load_ms = Cell::new(0.0_f64);
    let used_native = Cell::new(false);
    let chunk_start = Cell::new(Instant::now());
    let chunk_cpu_start = Cell::new(0_u64);
    let mut total_exec = Duration::ZERO;
    let mut total_cpu_ns = 0_u64;
    let mut total_timings = ScoutTimings::default();
    let mut chunks = Vec::new();
    let mut overall_plan_h = Sha3_256::new();
    let mut overall_seg_h = Sha3_256::new();
    let mut overall_ram_h = Sha3_256::new();

    let native_dir = args.native_scout.as_deref();
    let mut native_holder: Option<NativeSegmentProgram> = None;
    let mut execution = None;
    for iter in 0..args.repeat {
        let builder = ChunkBuilder::new(&preprocessing, &genesis, log_t_exp, None, &params)?
            .admitting()
            .with_scout_advice(&advice, CHUNK_CAP)?;
        let cutter = builder.into_scout_cutter()?;
        total_exec = Duration::ZERO;
        total_cpu_ns = 0;
        total_timings = ScoutTimings::default();
        chunks.clear();
        overall_plan_h = Sha3_256::new();
        overall_seg_h = Sha3_256::new();
        overall_ram_h = Sha3_256::new();

        execution = cutter.plan_execution(
            |domains, image| -> Result<_, Box<dyn Error>> {
                let load_start = Instant::now();
                let inputs = TraceInputs::new(Vec::new(), advice.clone(), Vec::new(), memory);
                let scout = if let Some(dir) = native_dir {
                    if native_holder.is_none() {
                        native_holder = Some(NativeSegmentProgram::load_prebuilt_dir(
                            dir,
                            &source,
                            DecodeMode::DataHoles,
                            preprocessing.bytecode(),
                            Some(protected.clone()),
                            &domains,
                            NativeSegmentOptions::default(),
                        )?);
                    }
                    let scout = native_holder
                        .as_ref()
                        .unwrap()
                        .start_with_ram(inputs, Some(image))?;
                    used_native.set(true);
                    scout
                } else {
                    let backend = SourceTracerBackend::for_bytecode(
                        preprocessing.bytecode(),
                        DecodeMode::DataHoles,
                    )
                    .with_program_end_limit(layout.stack_end)
                    .with_protected_words(protected.clone());
                    backend.start_scout_with_ram(&source, inputs, domains, Some(image))?
                };
                if iter == 0 {
                    load_ms.set(load_start.elapsed().as_secs_f64() * 1e3);
                }
                chunk_start.set(Instant::now());
                chunk_cpu_start.set(thread_cpu_ns());
                Ok(scout)
            },
            |scout| {
                if scout.panicked() {
                    return Err("guest panicked".into());
                }
                Ok(())
            },
            |cut| {
                let wall = chunk_start.get().elapsed();
                let cpu_ns = thread_cpu_ns().saturating_sub(chunk_cpu_start.get());
                total_exec += wall;
                total_cpu_ns = total_cpu_ns.saturating_add(cpu_ns);
                let t = cut.scout_timings();
                total_timings.cut_state_ms += t.cut_state_ms;
                total_timings.next_seg_ms += t.next_seg_ms;
                total_timings.try_seg_ms += t.try_seg_ms;
                total_timings.boundary_ms += t.boundary_ms;
                total_timings.publish_ms += t.publish_ms;
                total_timings.stream_ms += t.stream_ms;
                total_timings.segments += t.segments;
                total_timings.boundary_replays += t.boundary_replays;
                let rows = cut.admitted_rows() as u64;
                let geom = cut.geometry();
                let wall_ms = wall.as_secs_f64() * 1e3;
                let cpu_ms = cpu_ns as f64 / 1e6;
                let wall_mips = if wall.is_zero() {
                    0.0
                } else {
                    rows as f64 / wall.as_secs_f64() / 1e6
                };
                let cpu_mips = if cpu_ns == 0 {
                    0.0
                } else {
                    rows as f64 / (cpu_ns as f64 / 1e9) / 1e6
                };
                let parity = args.digest.then(|| cut.parity_digest());
                if let Some(p) = &parity {
                    overall_plan_h.update(p.plan_sha256.as_bytes());
                    overall_seg_h.update(p.segment_data_sha256.as_bytes());
                    overall_ram_h.update(p.ram_sha256.as_bytes());
                }
                chunks.push(ChunkReport {
                    index: cut.index(),
                    rows,
                    total_rows: geom.end,
                    is_terminal: cut.is_terminal(),
                    log_k_ram: geom.log_K_ram,
                    wall_ms,
                    cpu_ms,
                    wall_mips,
                    cpu_mips,
                    cut_state_ms: t.cut_state_ms,
                    next_seg_ms: t.next_seg_ms,
                    try_seg_ms: t.try_seg_ms,
                    boundary_ms: t.boundary_ms,
                    publish_ms: t.publish_ms,
                    stream_ms: t.stream_ms,
                    segments: t.segments,
                    boundary_replays: t.boundary_replays,
                    plan_sha256: parity.as_ref().map(|p| p.plan_sha256.clone()),
                    segment_data_sha256: parity.as_ref().map(|p| p.segment_data_sha256.clone()),
                    ram_sha256: parity.as_ref().map(|p| p.ram_sha256.clone()),
                    tape_words: parity.as_ref().map(|p| p.tape_words),
                    ports: parity.as_ref().map(|p| p.ports),
                    post_words: parity.as_ref().map(|p| p.post_words),
                    checkpoints: parity.as_ref().map(|p| p.checkpoints),
                    fragments: parity.as_ref().map(|p| p.fragments),
                });
                drop(cut);
                chunk_start.set(Instant::now());
                chunk_cpu_start.set(thread_cpu_ns());
                Ok(true)
            },
        )?;
    }

    let exec = execution.ok_or("scout stopped early")?;
    let total_rows = exec.dimensions.trace_length;
    let wall_ms = total_exec.as_secs_f64() * 1e3;
    let cpu_ms = total_cpu_ns as f64 / 1e6;
    let mut out = std::io::stdout().lock();
    serde_json::to_writer_pretty(
        &mut out,
        &serde_json::json!({
            "mode": args.mode.as_str(),
            "native": used_native.get(),
            "setup_ms": setup_ms,
            "load_ms": load_ms.get(),
            "rows": total_rows,
            "chunks_count": chunks.len(),
            "wall_ms": wall_ms,
            "cpu_ms": cpu_ms,
            "wall_mips": total_rows as f64 / total_exec.as_secs_f64() / 1e6,
            "cpu_mips": total_rows as f64 / (total_cpu_ns as f64 / 1e9) / 1e6,
            "cut_state_ms": total_timings.cut_state_ms,
            "next_seg_ms": total_timings.next_seg_ms,
            "try_seg_ms": total_timings.try_seg_ms,
            "boundary_ms": total_timings.boundary_ms,
            "publish_ms": total_timings.publish_ms,
            "stream_ms": total_timings.stream_ms,
            "segments": total_timings.segments,
            "boundary_replays": total_timings.boundary_replays,
            "plan_sha256": args.digest.then(|| hex::encode(overall_plan_h.finalize())),
            "segment_data_sha256": args.digest.then(|| hex::encode(overall_seg_h.finalize())),
            "ram_sha256": args.digest.then(|| hex::encode(overall_ram_h.finalize())),
            "chunks": chunks,
        }),
    )?;
    writeln!(out)?;
    Ok(())
}
