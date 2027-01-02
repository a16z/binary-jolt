use std::{
    env,
    error::Error,
    fs,
    io::{stdout, Write},
    path::PathBuf,
    process::{self, Command},
    sync::{
        mpsc::{channel, Receiver},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use binary_jolt_arith::Configuration;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    continuation::{
        reserve_scout_chunk, ChunkBuilder, CutChunk, PlannedChunk, PlannedCut, RecordBudget,
        ScoutCutter, SCOUT_BATCH_SIZE,
    },
    prover::ProverPreprocessing,
};
use binary_jolt_recursion::{ethblock_memory::expected_output_bytes, ETHEREUM_BLOCK_MEMORY};
use binary_jolt_tracer::{
    segment::{NativeSnapshot, RamVersion, Scout, Segment, SegmentData, SEGMENT_ROWS},
    transpile::{NativeSegmentOptions, NativeSegmentProgram},
    BinaryJoltProgram,
};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    statement::{Statement, TraceExponent},
    whir::{params::ParameterSet, WhirBits},
    HashSuite,
};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_program::execution::TraceInputs;
use rayon::ThreadPoolBuilder;
use serde_json::json;

#[path = "../segment_scout/digest.rs"]
mod digest;
use digest::ScoutDigest;

const ROWS: usize = 1 << 26;
const PIECES: usize = 8;
type Checked<T> = Result<T, Box<dyn Error>>;
type Worker<T> = Result<T, String>;

struct Program {
    parameters: ParameterSet,
    prep: ProverPreprocessing<WhirBits>,
    recorder: Arc<NativeSegmentProgram>,
    counter: NativeSegmentProgram,
    memory: MemoryConfig,
    domains: usize,
}

struct Block<'a> {
    program: &'a Program,
    advice: Arc<Vec<u8>>,
    statement: Statement,
}

struct Piece {
    data: SegmentData,
    segments: Vec<Segment>,
    dirty: Vec<u64>,
    output: Option<Vec<u8>>,
}

impl Piece {
    fn record(mut scout: Scout, limit: usize, domains: usize) -> Checked<Self> {
        reserve_scout_chunk(&mut scout, limit, domains);
        let max = limit / SEGMENT_ROWS;
        let mut segments = Vec::with_capacity(max);
        let mut batch = vec![Segment::default(); SCOUT_BATCH_SIZE];
        while segments.len() < max {
            let n = (max - segments.len()).min(batch.len());
            let (produced, _) = scout.next_segments_into(&mut batch[..n])?;
            if produced == 0 {
                break;
            }
            segments.extend_from_slice(&batch[..produced]);
        }
        if scout.panicked() || scout.pending_refusal().is_some() || segments.is_empty() {
            return Err("invalid recording".into());
        }
        Ok(Self {
            data: scout.take_data(),
            segments,
            dirty: scout.take_dirty_pages(),
            output: scout
                .dimensions()
                .ends_in_halt
                .then(|| scout.device().outputs.clone()),
        })
    }

    fn empty(origin: u64) -> Self {
        Self {
            data: SegmentData {
                tape_origin: origin,
                tape: Vec::with_capacity(36_000_000),
                checkpoints: Vec::with_capacity(ROWS / SEGMENT_ROWS + 1),
                ports: Vec::with_capacity(524_288),
                post_words: Vec::with_capacity(4_194_304),
                record_counts: Vec::with_capacity(5_000_000),
            },
            segments: Vec::with_capacity(ROWS / SEGMENT_ROWS),
            dirty: Vec::new(),
            output: None,
        }
    }

    fn append(&mut self, mut part: Self) -> Worker<()> {
        let dst = &mut self.data;
        let src = &mut part.data;
        let tape = dst.tape_origin + dst.tape.len() as u64;
        let post = dst.post_words.len() as u64;
        let ports = dst.ports.len() as u64;
        let counts = dst.record_counts.len() as u64;
        let index = self.segments.len() as u64;
        for cp in &mut src.checkpoints {
            cp.tape_cursor += tape;
        }
        if let Some(exit) = dst.checkpoints.last() {
            if Some(exit) != src.checkpoints.first() || self.output.is_some() {
                return Err("recording checkpoint mismatch".into());
            }
            let _ = dst.checkpoints.pop();
        }
        for port in &mut src.ports {
            port.post_start += post;
        }
        for seg in &mut part.segments {
            seg.entry += index;
            seg.exit += index;
            seg.port_start += ports;
            seg.port_end += ports;
            seg.census.record_start += counts;
        }
        dst.checkpoints.append(&mut src.checkpoints);
        dst.tape.append(&mut src.tape);
        dst.ports.append(&mut src.ports);
        dst.post_words.append(&mut src.post_words);
        dst.record_counts.append(&mut src.record_counts);
        self.segments.append(&mut part.segments);
        self.dirty.append(&mut part.dirty);
        self.output = part.output;
        Ok(())
    }

    fn compare(&self, plan: PlannedChunk) -> Checked<()> {
        let plan = plan.into_device_segments();
        let data = &self.data;
        if plan.fragment_count() != self.segments.len()
            || data.checkpoints.len() != self.segments.len() + 1
            || data
                .checkpoints
                .first()
                .is_none_or(|cp| cp.tape_cursor != data.tape_origin)
        {
            return Err("serial segment count or origin differs".into());
        }
        let (mut words, mut ports, mut post, mut counts) = (0, 0, 0, 0);
        for i in 0..plan.fragment_count() {
            let part = plan.fragment(i)?;
            let f = part.fragment;
            let next_words = words + f.tape.len();
            let next_counts = counts + part.record_counts.len();
            if data.checkpoints[i] != f.entry
                || data.checkpoints[i + 1] != f.exit
                || data.tape.get(words..next_words) != Some(f.tape)
                || data.record_counts.get(counts..next_counts) != Some(part.record_counts)
            {
                return Err(format!("serial segment differs at {} / {i}", plan.index()).into());
            }
            for p in f.ports {
                let start = p.post_start as usize;
                let len = p.post_count as usize;
                let mut local = *p;
                local.post_start = post as u64;
                if data.ports.get(ports) != Some(&local)
                    || data.post_words.get(post..post + len)
                        != Some(&f.post_words[start..start + len])
                {
                    return Err(format!("serial port differs at {} / {i}", plan.index()).into());
                }
                post += len;
                ports += 1;
            }
            words = next_words;
            counts = next_counts;
        }
        if (words, ports, post, counts)
            != (
                data.tape.len(),
                data.ports.len(),
                data.post_words.len(),
                data.record_counts.len(),
            )
        {
            return Err("trailing recording bytes".into());
        }
        Ok(())
    }
}

struct Output {
    chunks: Vec<Piece>,
    first: Duration,
    wall: Duration,
    join: Duration,
}

fn assemble(start: Instant, jobs: Receiver<Receiver<Worker<Piece>>>) -> Worker<Output> {
    let mut chunks = Vec::new();
    let mut chunk = Piece::empty(0);
    let mut first = None;
    let mut join = Duration::ZERO;
    for (i, job) in jobs.into_iter().enumerate() {
        let part = job.recv().map_err(|e| e.to_string())??;
        let before = Instant::now();
        chunk.append(part)?;
        if (i + 1).is_multiple_of(PIECES) || chunk.output.is_some() {
            chunk.dirty.sort_unstable();
            chunk.dirty.dedup();
            let origin = chunk.data.tape_origin + chunk.data.tape.len() as u64;
            let terminal = chunk.output.is_some();
            chunks.push(chunk);
            let _ = first.get_or_insert_with(|| start.elapsed());
            if terminal {
                join += before.elapsed();
                return Ok(Output {
                    chunks,
                    first: first.ok_or("missing first cut")?,
                    wall: start.elapsed(),
                    join,
                });
            }
            chunk = Piece::empty(origin);
        }
        join += before.elapsed();
    }
    Err("no terminal recording".into())
}

fn inputs(advice: &[u8], memory: MemoryConfig) -> TraceInputs {
    TraceInputs::new(Vec::new(), advice.to_vec(), Vec::new(), memory)
}

fn record(
    program: &NativeSegmentProgram,
    advice: &[u8],
    memory: MemoryConfig,
    domains: usize,
    snapshot: NativeSnapshot,
) -> Checked<Piece> {
    let mut scout = program.start_with_ram(inputs(advice, memory), Some(&[]))?;
    scout.restore_native(&snapshot)?;
    Piece::record(scout, ROWS / PIECES, domains)
}

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1e3
}

fn rss() -> Checked<u64> {
    let status = fs::read_to_string("/proc/self/status")?;
    Ok(status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .ok_or("missing VmHWM")?
        .parse()?)
}

struct Schedule {
    cpu: u64,
    wait: u64,
}

impl Schedule {
    fn read() -> Checked<Self> {
        let data = fs::read_to_string("/proc/thread-self/schedstat")?;
        let mut fields = data.split_whitespace();
        Ok(Self {
            cpu: fields.next().ok_or("missing CPU time")?.parse()?,
            wait: fields.next().ok_or("missing run queue time")?.parse()?,
        })
    }
}

struct Pin {
    core: usize,
    original: String,
}

impl Pin {
    fn new(core: usize) -> Checked<Self> {
        let original = fs::read_to_string("/proc/thread-self/status")?
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
            .ok_or("missing affinity")?
            .trim()
            .to_owned();
        Ok(Self { core, original })
    }

    fn apply(cpus: &str) -> Checked<()> {
        let output = Command::new("taskset")
            .args(["-pc", cpus, &process::id().to_string()])
            .output()?;
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
        }
        Ok(())
    }
}

impl Block<'_> {
    fn cutter(&self) -> Checked<ScoutCutter<'_, WhirBits>> {
        let prep = &self.program.prep;
        Ok(ChunkBuilder::new(
            prep,
            &self.statement,
            TraceExponent::try_from(26_u64)?,
            None,
            &self.program.parameters,
        )?
        .with_untrusted_advice(&self.advice, 256)?
        .into_scout_cutter()?)
    }

    fn serial(&self) -> Checked<(Vec<PlannedChunk>, Duration, Duration)> {
        let mut cuts = Vec::new();
        let mut first = None;
        let p = self.program;
        let cutter = self.cutter()?;
        let start = Instant::now();
        let _ = cutter
            .plan_execution(
                |_, image| -> Checked<Scout> {
                    Ok(p.recorder
                        .start_with_ram(inputs(&self.advice, p.memory), Some(image))?)
                },
                |scout| {
                    if scout.panicked() || scout.device().outputs != self.statement.device.outputs {
                        return Err("serial guest output mismatch".into());
                    }
                    Ok(())
                },
                |plan| {
                    let _ = first.get_or_insert_with(|| start.elapsed());
                    cuts.push(plan);
                    Ok(true)
                },
            )?
            .ok_or("serial scout stopped")?;
        Ok((cuts, first.ok_or("missing cut")?, start.elapsed()))
    }

    fn trial(
        &self,
        block: &str,
        round: usize,
        threads: usize,
        overlap: bool,
        pin: Option<&Pin>,
    ) -> Checked<()> {
        let p = self.program;
        let cutter = self.cutter()?;
        let mut previous = RamVersion::default();
        let mut snapshots = Vec::new();
        let mut cuts: Vec<(PlannedCut, CutChunk, Duration)> = Vec::new();
        let (mut copy, mut pages) = (Duration::ZERO, 0);
        let (send, receive) = channel();
        fs::write("/proc/self/clear_refs", "5")?;
        let mode = if overlap { "o" } else { "i" };
        let label = format!("p1-{block}-{mode}{threads}");
        let original = fs::read_to_string("/proc/thread-self/comm")?;
        let sched = Schedule::read()?;
        fs::write("/proc/thread-self/comm", label)?;
        let start = Instant::now();
        let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
        let mut scout = p
            .counter
            .start_with_ram(inputs(&self.advice, p.memory), Some(cutter.initial_image()))?;
        let dispatch = |snapshot| {
            let (tx, rx) = channel();
            let _ = send.send(rx);
            let recorder = Arc::clone(&p.recorder);
            let advice = Arc::clone(&self.advice);
            let (memory, domains) = (p.memory, p.domains);
            pool.spawn_fifo(move || {
                let result = record(&recorder, &advice, memory, domains, snapshot);
                let _ = tx.send(result.map_err(|e| e.to_string()));
            });
        };
        let (begin, ready) = channel();
        let assembly =
            thread::spawn(move || assemble(ready.recv().map_err(|e| e.to_string())?, receive));
        if overlap {
            begin.send(start)?;
        }
        let mut pin_time = Duration::ZERO;
        let mut affinity = Ok(());
        let native = cutter.count_aligned(
            &mut scout,
            PIECES,
            |live, chunk, piece| {
                // Let every helper inherit the launch mask before moving the producer.
                if let Some(p) = pin.filter(|_| chunk == 0 && piece == 0) {
                    let before = Instant::now();
                    affinity = Pin::apply(&p.core.to_string());
                    pin_time = before.elapsed();
                }
                let before = Instant::now();
                let (snapshot, changed) = live.snapshot_native(&mut previous);
                copy += before.elapsed();
                pages += changed;
                if overlap {
                    dispatch(snapshot);
                } else {
                    snapshots.push(snapshot);
                }
            },
            |plan, cut| cuts.push((plan, cut, start.elapsed())),
        )?;
        if scout.panicked() || scout.device().outputs != self.statement.device.outputs {
            return Err("counting guest output mismatch".into());
        }
        let pass1 = start.elapsed();
        let end = Schedule::read()?;
        fs::write("/proc/thread-self/comm", original.trim_end())?;
        affinity?;
        if let Some(p) = pin {
            Pin::apply(&p.original)?;
        }
        let recording_start = Instant::now();
        if !overlap {
            begin.send(recording_start)?;
        }
        for snapshot in snapshots {
            dispatch(snapshot);
        }
        drop(send);
        let output = assembly.join().map_err(|_| "assembly panic")??;
        let wall = start.elapsed();
        let high = rss()?;
        let (serial, _, _) = self.serial()?;
        if serial.len() != cuts.len()
            || serial.len() != output.chunks.len()
            || output.chunks.last().and_then(|c| c.output.as_ref())
                != Some(&self.statement.device.outputs)
        {
            return Err("chunk count or terminal output differs".into());
        }
        let mut hash = ScoutDigest::default();
        for ((reference, (plan, cut, _)), chunk) in
            serial.into_iter().zip(&cuts).zip(&output.chunks)
        {
            if reference.geometry() != *plan || !cut.matches_recording(&reference) {
                return Err(
                    format!("cut mismatch {:?} vs {:?}", plan, reference.geometry()).into(),
                );
            }
            chunk.compare(reference)?;
            hash.chunk(&chunk.data, &chunk.segments, &chunk.dirty);
        }
        let rows = scout.dimensions().trace_length;
        let first = if overlap {
            output.first.max(cuts[0].2)
        } else {
            pass1 + output.first
        };
        writeln!(
            stdout().lock(),
            "{}",
            json!({
                "block":block, "round":round,"threads":threads, "overlap":overlap,
                "rows":rows,"cuts":cuts.iter().map(|c| (c.0.end,c.0.log_K_ram)).collect::<Vec<_>>(),
                "cpu_ms":ms(Duration::from_nanos(end.cpu - sched.cpu)),
                "wait_ms":ms(Duration::from_nanos(end.wait - sched.wait)),
                "pinned":pin.map(|p| p.core), "pin_ms":ms(pin_time),
                "p1_ms":ms(pass1), "mips":rows as f64/ms(pass1)/1000., "snapshot_ms":ms(copy),
                "native_ms":ms(native), "pages":pages, "cut0_ms":ms(cuts[0].2), "record_ms":ms(output.wall),
                "join_ms":ms(output.join), "record0_ms":ms(output.first), "ready0_ms":ms(first),
                "wall_ms":ms(wall), "rss_kib":high, "sha256":hash.finish(),
            })
        )?;
        Ok(())
    }
}

pub fn measure() -> Checked<()> {
    let mut args = env::args_os().skip(1);
    let elf = fs::read(args.next().ok_or("missing ELF")?)?;
    let kit = PathBuf::from(args.next().ok_or("missing prebuilt directory")?);
    let action = args.next().ok_or("missing --build or block directory")?;
    let config = Configuration::from_mask(63).ok_or("mask")?;
    let row = rows::scoped_eth_block_for(config, HashSuite::Sha3_256)?;
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
    let (prep, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        ETHEREUM_BLOCK_MEMORY,
        DecodeMode::DataHoles,
        (),
        config.ap(),
        config,
        &admission,
    )?;
    let (mut decoded, memory, protected) = admitted.into_parts();
    decoded.memory_init = Vec::new();
    let source = BinaryJoltProgram::from_rv64_image_with_mode(
        elf,
        Vec::new(),
        decoded,
        config.source_profile(),
        DecodeMode::DataHoles,
    );
    let domains = RecordBudget::scout_domains_for(&prep, 26)?;
    let record_dir = kit.join("record");
    let count_dir = kit.join("count");
    if action == "--build" {
        let _ = NativeSegmentProgram::build_prebuilt_dir(
            &record_dir,
            &source,
            DecodeMode::DataHoles,
            prep.bytecode(),
            Some(protected.clone()),
            &domains,
            NativeSegmentOptions::default(),
        )?;
        let _ = NativeSegmentProgram::build_counter(
            &count_dir,
            &source,
            prep.bytecode(),
            protected,
            &domains,
        )?;
        return Ok(());
    }
    let blocks = PathBuf::from(action);
    let repeats: usize = args
        .next()
        .ok_or("missing repetition count")?
        .to_string_lossy()
        .parse()?;
    let mut counts = vec![1, 2, 4, 8, 16];
    let mut pin = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("missing option value")?;
        let value = value.to_str().ok_or("non-UTF8 option")?;
        if flag == "--pin" {
            pin = Some(Pin::new(value.parse()?)?);
        } else if flag == "--workers" {
            counts = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
        } else {
            return Err("expected --pin CPU or --workers LIST".into());
        }
    }
    if repeats == 0 || counts.is_empty() || counts.contains(&0) {
        return Err("expected positive trials and worker counts".into());
    }
    let recorder = Arc::new(NativeSegmentProgram::load_prebuilt_dir(
        &record_dir,
        &source,
        DecodeMode::DataHoles,
        prep.bytecode(),
        Some(protected.clone()),
        &domains,
        NativeSegmentOptions::default(),
    )?);
    let counter = NativeSegmentProgram::load_counter(
        &count_dir,
        &source,
        prep.bytecode(),
        protected,
        &domains,
    )?;
    let program = Program {
        parameters: prep.registered_parameters()?,
        prep,
        recorder,
        counter,
        memory,
        domains: domains.count(),
    };
    for block in ["26437503", "25694235"] {
        let dir = blocks.join(block);
        let expected = expected_output_bytes(&fs::read(dir.join("expected.bin"))?, 8)?;
        let run = Block {
            program: &program,
            advice: Arc::new(postcard::to_stdvec(&fs::read(dir.join("input.bin"))?)?),
            statement: Statement {
                continuation: None,
                device: JoltDevice {
                    memory_layout: MemoryLayout::try_new(&memory)?,
                    inputs: Vec::new(),
                    outputs: expected,
                    trusted_advice: Vec::new(),
                    untrusted_advice: Vec::new(),
                    panic: false,
                },
            },
        };
        for round in 0..repeats {
            fs::write("/proc/self/clear_refs", "5")?;
            let (serial, first, wall) = run.serial()?;
            let high = rss()?;
            let rows = serial.last().ok_or("missing cut")?.geometry().end;
            writeln!(
                stdout().lock(),
                "{}",
                json!({
                    "block":block, "round":round, "threads":0, "rows":rows,
                    "mips":rows as f64/ms(wall)/1000., "wall_ms":ms(wall), "ready0_ms":ms(first), "rss_kib":high,
                    "native_ms":serial.iter().map(|c| c.scout_timings().next_seg_ms).sum::<f64>(),
                })
            )?;
            drop(serial);
            let mut counts = counts.clone();
            if round % 2 == 1 {
                counts.reverse();
            }
            for n in counts {
                for overlap in [false, true] {
                    run.trial(block, round, n, overlap, pin.as_ref())?;
                }
            }
        }
    }
    Ok(())
}
