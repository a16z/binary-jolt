//! Trace and prove the post-quantum signature guests in `benches/guests/pq-sig`.
//!
//! `cargo run --release -p binary-jolt-prover --features test-utils --example pq_sig_measure -- trace ELF DIR`
//! `... -- prove ELF DIR` proves and verifies one advised Single run and prints one JSON record.
//! `... -- profile ELF DIR` prints `pc count call_rows` for every executed instruction, for joining with a
//! disassembly.
//! `DIR` holds `input.bin` (public claims), `advice.bin` (untrusted signatures), and `expected.bin` (digest),
//! as `pq-sig-inputs` writes them. The run uses the smaller I/O region that holds them: 8 MiB for `lean-agg.elf` and
//! the SLH-DSA guests, 64 MiB for `lean-agg-large.elf`. `--large-io` uses the 64 MiB region, the layout that only
//! `lean-agg-large.elf` is built for, so that it runs on inputs that also fit the smaller one.
//! With `--stream`, trace and profile count source rows without allocating a padded execution.
//!
//! A trace record also projects the rows with the proposed epoch 2 calls as instructions. In a guest built with the
//! `projected-calls` feature, each call `name` is a trampoline symbol beside its body `__call_name`, and the trampoline
//! writes `name` to the section `.pq_sig.calls`. The tool takes the calls from that section and fails if the ELF has
//! no symbol table, if a call lacks its trampoline or body symbol, or if a body names no call. A call's rows run
//! from the entry of its trampoline through the trampoline's return, the body and the helpers it calls included:
//! `call_rows` sums them, `by_call` maps each call to its count and rows, and `projected_rows` is `cycles` minus
//! `call_rows`, so the caller's `jal` stays as the instruction's one row. The projection assumes that calls do not
//! nest, which the tool checks, and that the code around a call is the code the instruction would leave. That holds
//! except for the link register: `jal` writes `ra` before the trampoline saves it, so a call site declares `ra`
//! clobbered, and a caller may spill registers around a call where the instruction would not. `projected_rows` can
//! therefore exceed the rows with the instructions. A build without the feature has no calls section and no bodies,
//! and `projected_rows` equals `cycles`.
//! This checks the output but makes no claim that a single proof admits the trace length.
//! `PQ_SIG_SPANS=1` prints each prover span's time on stderr.
//! Programs run with untrusted advice under RV64IM+Zicclsm+Xkeccak (configuration mask 19), or under the configuration
//! that `--configuration-mask MASK` names. The registration row is admitted under the release policy, or under the
//! test policy with `--experimental`; `admission`, `configuration_mask` and `descriptor_row` in the record name them.
#![expect(non_snake_case, reason = "uses the protocol's dimension names")]

#[path = "../benches/support/peak_rss.rs"]
mod process;

use binary_jolt_arith::Configuration;
use binary_jolt_isa::{DecodeMode, PortFixture};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    optimized::source::SourcePreparation,
    plane::BinaryJoltWitness,
    prover::{self, CpuBackend, ProverPreprocessing},
};
use binary_jolt_trace::Execution;
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::{
    admission::{
        descriptor::{
            rows::{self, RV64IM_ZICCLSM_XKECCAK},
            DomainError, RegistrationDescriptor,
        },
        Admission, AdmissionError, DescriptorPolicy,
    },
    advice::AdviceRegion,
    statement::{CheckedInputs, Statement, TraceExponent},
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
    protected_words::ProtectedWords,
};
use jolt_program::execution::{JoltProgram, TraceInputs, TraceOutput};
use object::{File, Object, ObjectSection, ObjectSymbol};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::{error::Error, path::Path, result::Result as StdResult, time::Instant};
use tracing_subscriber::fmt::format::FmtSpan;

type Result<T> = StdResult<T, Box<dyn Error + Send + Sync>>;

/// The guests' I/O contract (`guest/src/runtime.rs`): an `io`-byte padded I/O region that ends at
/// `RAM_START_ADDRESS`, holding `io / 2` untrusted-advice bytes, `io / 16` public-input bytes, and a 32-byte digest.
const IO_REGIONS: [u64; 2] = [8 << 20, LARGE_IO];
const LARGE_IO: u64 = 64 << 20;

#[derive(Clone, Copy)]
struct Io(u64);

impl Io {
    /// The smallest of `regions` whose capacities hold the input and advice with the guest's 16 bytes of slack.
    fn fitting(regions: &[u64], input: &[u8], advice: &[u8]) -> Result<Self> {
        regions
            .iter()
            .map(|&io| Self(io))
            .find(|io| {
                input.len() as u64 + 16 <= io.input_capacity()
                    && advice.len() as u64 + 16 <= io.advice_capacity()
            })
            .ok_or_else(|| "input or advice exceeds the guest I/O region".into())
    }

    fn advice_capacity(self) -> u64 {
        self.0 / 2
    }

    fn input_capacity(self) -> u64 {
        self.0 / 16
    }

    fn advice_start(self) -> u64 {
        RAM_START_ADDRESS - self.0
    }

    fn input_start(self) -> u64 {
        self.advice_start() + self.advice_capacity()
    }

    fn output_start(self) -> u64 {
        self.input_start() + self.input_capacity()
    }

    fn memory_config(self) -> MemoryConfig {
        MemoryConfig {
            max_input_size: self.input_capacity(),
            max_output_size: 32,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: self.advice_capacity(),
            stack_size: 65_536,
            heap_size: 0,
            program_size: None,
        }
    }
}

fn main() -> Result<()> {
    if std::env::var_os("PQ_SIG_SPANS").is_some() {
        tracing_subscriber::fmt()
            .with_span_events(FmtSpan::CLOSE)
            .with_writer(std::io::stderr)
            .init();
    }
    let mut args = std::env::args().skip(1);
    let mut stream = false;
    let mut experimental = false;
    let mut large_io = false;
    let mut configuration = RV64IM_ZICCLSM_XKECCAK;
    let mut positional = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--stream" => stream = true,
            "--experimental" => experimental = true,
            "--large-io" => large_io = true,
            "--configuration-mask" => {
                let mask = args
                    .next()
                    .ok_or("--configuration-mask needs a value")?
                    .parse()?;
                configuration = Configuration::from_mask(mask)
                    .ok_or_else(|| format!("configuration mask {mask} is out of range"))?;
            }
            _ => positional.push(arg),
        }
    }
    let [command, elf, dir] = positional.as_slice() else {
        return Err(
            "usage: pq_sig_measure <trace|prove|profile> ELF DIR [--experimental] \
                    [--configuration-mask MASK] [--stream] [--large-io]"
                .into(),
        );
    };
    let elf = std::fs::read(elf)?;
    let dir = Path::new(dir);
    let input = std::fs::read(dir.join("input.bin"))?;
    let advice = std::fs::read(dir.join("advice.bin"))?;
    let expected = std::fs::read(dir.join("expected.bin"))?;
    let regions: &[u64] = if large_io { &[LARGE_IO] } else { &IO_REGIONS };
    let io = Io::fitting(regions, &input, &advice)?;
    let prepared = prepare(&elf, io, configuration, experimental)?;
    match command.as_str() {
        "trace" | "profile" if stream => {
            prepared.stream(&elf, &input, &advice, &expected, command == "profile")
        }
        "prove" if stream => Err("--stream supports only trace and profile".into()),
        "trace" => trace(&prepared, &elf, &input, &advice, &expected),
        "prove" => prove(&prepared, &elf, &input, &advice, &expected),
        "profile" => profile(&prepared, &elf, &input, &advice, &expected),
        _ => Err(format!("unknown command {command}").into()),
    }
}

struct Prepared {
    configuration: Configuration,
    admission: &'static str,
    row: &'static str,
    trace_bits: u64,
    preprocessing: ProverPreprocessing<WhirBits>,
    memory_config: MemoryConfig,
    protected: ProtectedWords,
    entry_pc: u64,
    image_end: u64,
}

type RowConstructor = fn(Configuration) -> StdResult<RegistrationDescriptor, DomainError>;

/// Advice rows in the order the driver tries them, each with whether an uncertified continuation profile passes to the
/// next row. For mask 19 the continuation-advice benchmark row admits traces through log T 28, but release admission
/// refuses it because no continuation profile is certified for that mask, and the advice fixture row is certified
/// through log T 24. Mask 63 has only the production block row.
const ADVICE_ROWS: [(&str, RowConstructor, bool); 3] = [
    (
        "continuation_advice_benchmark",
        rows::continuation_advice_benchmark,
        true,
    ),
    ("advice_fixture", rows::advice_fixture, false),
    ("scoped_eth_block", rows::scoped_eth_block, false),
];

/// The errors with which the row constructors reject a configuration outside their domain.
fn rejects_configuration(error: &DomainError) -> bool {
    matches!(
        error,
        DomainError::NotAdmitted
            | DomainError::Context("named registration configuration or program mode")
    )
}

/// Registers the first row that applies to `configuration`. Any error other than an unsupported configuration, or an
/// uncertified continuation profile where the row allows it, stops the run.
fn admit(
    policy: DescriptorPolicy,
    configuration: Configuration,
) -> Result<(Admission, &'static str)> {
    let mut passed = Vec::new();
    for (name, row, uncertified_passes) in ADVICE_ROWS {
        let row = match row(configuration) {
            Ok(row) => row,
            Err(error) if rejects_configuration(&error) => {
                passed.push(format!("{name}: {error:?}"));
                continue;
            }
            Err(error) => return Err(format!("{name}: {error}").into()),
        };
        match Admission::admit(policy, &row.encode()) {
            Ok(admission) => return Ok((admission, name)),
            Err(AdmissionError::ContinuationNotCertified) if uncertified_passes => {
                passed.push(format!("{name}: ContinuationNotCertified"));
            }
            Err(error) => return Err(format!("{name}: {error}").into()),
        }
    }
    Err(format!(
        "no advice row is admitted for configuration mask {}: {}",
        configuration.mask(),
        passed.join("; ")
    )
    .into())
}

fn prepare(
    elf: &[u8],
    io: Io,
    configuration: Configuration,
    experimental: bool,
) -> Result<Prepared> {
    let (policy, admission_name) = if experimental {
        (DescriptorPolicy::experimental(), "experimental")
    } else {
        (DescriptorPolicy::release(), "release")
    };
    let (admission, row) = admit(policy, configuration)?;
    let trace_bits = admission.selected_row().fields().sizes.trace_bits;
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        elf,
        io.memory_config(),
        DecodeMode::Strict,
        (),
        false,
        configuration,
        &admission,
    )?;
    let (image, mut memory_config, protected) = admitted.into_parts();
    let entry_pc = image.entry_address;
    let metadata = preprocessing.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
    memory_config.program_size = Some(
        memory_config
            .program_size
            .unwrap_or(0)
            .max(8 * (image_end - ram_start)),
    );
    let layout = MemoryLayout::try_new(&memory_config)?;
    if (
        layout.untrusted_advice_start,
        layout.input_start,
        layout.output_start,
    ) != (io.advice_start(), io.input_start(), io.output_start())
    {
        return Err(format!(
            "guest I/O layout mismatch: advice={:#x} input={:#x} output={:#x}",
            layout.untrusted_advice_start, layout.input_start, layout.output_start
        )
        .into());
    }
    Ok(Prepared {
        configuration,
        admission: admission_name,
        row,
        trace_bits,
        preprocessing,
        memory_config,
        protected,
        entry_pc,
        image_end,
    })
}

impl Prepared {
    fn check_admitted(&self, log_T: u8) -> Result<()> {
        if (self.trace_bits >> log_T) & 1 == 0 {
            return Err(format!(
                "log T {log_T} is outside the trace domain of the {} row under {} admission",
                self.row, self.admission
            )
            .into());
        }
        Ok(())
    }

    fn source(
        &self,
        elf: &[u8],
        input: &[u8],
        advice: &[u8],
    ) -> Result<(SourceTracerBackend, JoltProgram, TraceInputs)> {
        let bytecode = self.preprocessing.bytecode();
        let memory = MemoryLayout::try_new(&self.memory_config)?;
        let backend = SourceTracerBackend::for_bytecode(bytecode, DecodeMode::Strict)
            .with_protected_words(self.protected.clone())
            .with_program_end_limit(memory.stack_end);
        let fixture = PortFixture::new(bytecode.configuration().source_profile())
            .ok_or("missing Keccak port fixture")?;
        let program =
            JoltProgram::from_elf_bytes_with_profile(elf.to_vec(), fixture.profile().base_isa());
        let inputs = TraceInputs::new(
            input.to_vec(),
            advice.to_vec(),
            Vec::new(),
            self.memory_config,
        );
        Ok((backend, program, inputs))
    }

    #[expect(
        clippy::print_stdout,
        reason = "one JSON record or one line per executed PC"
    )]
    fn stream(
        &self,
        elf: &[u8],
        input: &[u8],
        advice: &[u8],
        expected: &[u8],
        histogram: bool,
    ) -> Result<()> {
        let start = Instant::now();
        let (backend, program, inputs) = self.source(elf, input, advice)?;
        let mut calls = Calls::new(elf)?;
        let mut counts = BTreeMap::<u64, [u64; 2]>::new();
        let mut ports = 0u64;
        let mut straddles = 0u64;
        let mut failure = None;
        let output = backend.try_execute_keccak_observed_with_ports(
            &program,
            inputs,
            |_, row, second| {
                let ra = row
                    .registers()
                    .rd
                    .filter(|write| write.register == 1)
                    .map(|write| write.post_value);
                match calls.row(row.pc(), row.next_pc(), ra) {
                    Ok(inside) if histogram => {
                        let count = counts.entry(row.pc()).or_default();
                        count[0] += 1;
                        count[1] += u64::from(inside);
                    }
                    Ok(_) => {}
                    Err(error) => failure = failure.take().or(Some(error)),
                }
                straddles += u64::from(second.is_some());
                Ok(())
            },
            |_| ports += 1,
        )?;
        if let Some(error) = failure {
            return Err(error);
        }
        check_output(&output.device.outputs, output.device.panic, expected)?;
        let cycles = output.dimensions.trace_length;
        let projection = calls.finish(cycles)?;
        if histogram {
            print_profile(counts, cycles)
        } else {
            println!(
                "{}",
                json!({
                    "stream": true, "configuration_mask": self.configuration.mask(),
                    "cycles": cycles, "log_T": cycles.max(2).ilog2() + u32::from(!cycles.max(2).is_power_of_two()),
                    "call_rows": projection.call_rows, "projected_rows": projection.projected_rows,
                    "calls": projection.calls, "by_call": projection.by_call,
                    "keccak_calls": ports, "straddle_calls": straddles,
                    "public_input_bytes": input.len(), "advice_bytes": advice.len(),
                    "trace_s": start.elapsed().as_secs_f64(), "peak_rss_bytes": process::peak_rss()?,
                })
            );
            Ok(())
        }
    }

    fn timed_trace(
        &self,
        elf: &[u8],
        input: &[u8],
        advice: &[u8],
    ) -> Result<(TraceOutput<Execution>, f64)> {
        let start = Instant::now();
        let bytecode = self.preprocessing.bytecode();
        let image = self.preprocessing.image();
        let (backend, program, inputs) = self.source(elf, input, advice)?;
        let fixture = PortFixture::new(bytecode.configuration().source_profile())
            .ok_or("missing Keccak port fixture")?;
        let output = Execution::trace_ports_with_straddles(
            &backend,
            &program,
            inputs,
            fixture,
            bytecode,
            &image,
            self.entry_pc,
        )?;
        let (mut execution, ports, straddles) = output.trace;
        execution.ports = ports;
        execution.straddles = straddles;
        let traced = TraceOutput::with_dimensions(
            output.dimensions,
            execution,
            output.device,
            output.final_memory,
            output.advice_tape,
        );
        Ok((traced, start.elapsed().as_secs_f64()))
    }
}

fn advice_ram_words(advice: &[u8], start_word: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
    advice
        .chunks(8)
        .zip(start_word..)
        .filter_map(|(bytes, index)| {
            let mut lane = [0u8; 8];
            lane[..bytes.len()].copy_from_slice(bytes);
            let word = u64::from_le_bytes(lane);
            (word != 0).then_some((index, word))
        })
}

#[expect(clippy::print_stdout, reason = "one JSON record per run")]
fn trace(
    prepared: &Prepared,
    elf: &[u8],
    input: &[u8],
    advice: &[u8],
    expected: &[u8],
) -> Result<()> {
    let (output, trace_s) = prepared.timed_trace(elf, input, advice)?;
    check_output(&output.device.outputs, output.device.panic, expected)?;
    prepared.check_admitted(output.trace.log_T())?;
    let mut calls = Calls::new(elf)?;
    let rows = prepared.preprocessing.bytecode().rows();
    for fact in &output.trace.facts[..output.trace.source_rows] {
        let row = rows
            .get(fact.bytecode_index as usize)
            .ok_or("bytecode index out of range")?;
        let ra = (row.rd == 1).then_some(fact.rd_post_value);
        let _ = calls.row(row.pc, fact.next_pc, ra)?;
    }
    let projection = calls.finish(output.dimensions.trace_length)?;
    println!(
        "{}",
        json!({
            "admission": prepared.admission,
            "configuration_mask": prepared.configuration.mask(),
            "descriptor_row": prepared.row,
            "cycles": output.dimensions.trace_length,
            "call_rows": projection.call_rows,
            "projected_rows": projection.projected_rows,
            "calls": projection.calls,
            "by_call": projection.by_call,
            "log_T": output.trace.log_T(),
            "log_K_ram": output.trace.log_K_ram,
            "keccak_calls": output.trace.ports.len(),
            "straddle_calls": output.trace.straddles.len(),
            "public_input_bytes": input.len(),
            "advice_bytes": advice.len(),
            "trace_s": trace_s,
            "peak_rss_bytes": process::peak_rss()?,
        })
    );
    Ok(())
}

fn profile(
    prepared: &Prepared,
    elf: &[u8],
    input: &[u8],
    advice: &[u8],
    expected: &[u8],
) -> Result<()> {
    let (output, _) = prepared.timed_trace(elf, input, advice)?;
    check_output(&output.device.outputs, output.device.panic, expected)?;
    let rows = prepared.preprocessing.bytecode().rows();
    let mut calls = Calls::new(elf)?;
    let mut counts = BTreeMap::<u64, [u64; 2]>::new();
    for fact in &output.trace.facts[..output.trace.source_rows] {
        let row = rows
            .get(fact.bytecode_index as usize)
            .ok_or("bytecode index out of range")?;
        let ra = (row.rd == 1).then_some(fact.rd_post_value);
        let inside = calls.row(row.pc, fact.next_pc, ra)?;
        let count = counts.entry(row.pc).or_default();
        count[0] += 1;
        count[1] += u64::from(inside);
    }
    let _ = calls.finish(output.dimensions.trace_length)?;
    print_profile(counts, output.dimensions.trace_length)
}

#[expect(clippy::print_stdout, reason = "one line per executed PC")]
fn print_profile(counts: BTreeMap<u64, [u64; 2]>, cycles: usize) -> Result<()> {
    if counts.values().map(|count| count[0]).sum::<u64>() != cycles as u64 {
        return Err("profile length mismatch".into());
    }
    for (pc, [count, inside]) in counts {
        println!("{pc:x} {count} {inside}");
    }
    Ok(())
}

/// The section in which each call's trampoline writes its name (`guest/src/calls.rs`).
const CALL_NAMES: &str = ".pq_sig.calls";

/// The rows of a run inside the proposed epoch 2 calls (see the module documentation).
struct Calls {
    /// Each trampoline's address range and name, by address.
    trampolines: Vec<(u64, u64, String)>,
    /// Per trampoline, the calls and their rows.
    counts: Vec<[u64; 2]>,
    /// The open call's trampoline and return address.
    open: Option<(usize, u64)>,
    ra: u64,
    rows: u64,
}

struct Projection {
    call_rows: u64,
    projected_rows: u64,
    calls: u64,
    by_call: BTreeMap<String, [u64; 2]>,
}

impl Calls {
    fn new(elf: &[u8]) -> Result<Self> {
        let file = File::parse(elf)?;
        if file.symbol_table().is_none() {
            return Err("the ELF has no symbol table".into());
        }
        let names = match file.section_by_name(CALL_NAMES) {
            Some(section) => section
                .data()?
                .split(|&byte| byte == 0)
                .filter(|name| !name.is_empty())
                .map(std::str::from_utf8)
                .collect::<StdResult<_, _>>()?,
            None => BTreeSet::new(),
        };
        let symbols: Vec<_> = file
            .symbols()
            .filter_map(|symbol| Some((symbol.name().ok()?, symbol.address(), symbol.size())))
            .collect();
        Self::of(&names, &symbols)
    }

    /// The counter for the calls `names`, given the symbols `(name, address, size)`: each call needs its trampoline
    /// and body, and each body a call.
    fn of(names: &BTreeSet<&str>, symbols: &[(&str, u64, u64)]) -> Result<Self> {
        let by_name: BTreeMap<_, _> = symbols
            .iter()
            .map(|&(name, start, size)| (name, (start, size)))
            .collect();
        let mut trampolines = Vec::new();
        for &name in names {
            let (start, size) = by_name
                .get(name)
                .filter(|(_, size)| *size > 0)
                .ok_or_else(|| format!("call {name} has no trampoline symbol"))?;
            if !by_name.contains_key(format!("__call_{name}").as_str()) {
                return Err(format!("call {name} has no body symbol").into());
            }
            trampolines.push((*start, start + size, name.to_owned()));
        }
        if let Some(body) = by_name.keys().find(|symbol| {
            symbol
                .strip_prefix("__call_")
                .is_some_and(|name| !names.contains(name))
        }) {
            return Err(format!("{body} is not a call in {CALL_NAMES}").into());
        }
        trampolines.sort_unstable();
        Ok(Self {
            counts: vec![[0; 2]; trampolines.len()],
            trampolines,
            open: None,
            ra: 0,
            rows: 0,
        })
    }

    /// Counts the row at `pc` with successor `next_pc` that writes `ra` to the link register, if any, and returns
    /// whether it belongs to a call.
    fn row(&mut self, pc: u64, next_pc: u64, ra: Option<u64>) -> Result<bool> {
        self.rows += 1;
        let entry = self
            .trampolines
            .binary_search_by_key(&pc, |&(start, _, _)| start);
        match (self.open, entry) {
            (Some(_), Ok(_)) => return Err(format!("a call enters another call at {pc:#x}").into()),
            (None, Ok(index)) => {
                self.open = Some((index, self.ra));
                self.counts[index][0] += 1;
            }
            _ => {}
        }
        let inside = if let Some((index, target)) = self.open {
            self.counts[index][1] += 1;
            let (start, end, _) = &self.trampolines[index];
            if (*start..*end).contains(&pc) && next_pc == target {
                self.open = None;
            }
            true
        } else {
            false
        };
        if let Some(value) = ra {
            self.ra = value;
        }
        Ok(inside)
    }

    /// The projection, after checking that every call returned and that the counted rows reconcile with `cycles`.
    fn finish(&self, cycles: usize) -> Result<Projection> {
        let calls = self.counts.iter().map(|count| count[0]).sum();
        let call_rows = self.counts.iter().map(|count| count[1]).sum::<u64>();
        if self.open.is_some() || self.rows != cycles as u64 {
            return Err(format!(
                "call rows do not reconcile: {} of {cycles} rows counted, a call open: {}",
                self.rows,
                self.open.is_some()
            )
            .into());
        }
        let by_call = self
            .trampolines
            .iter()
            .zip(&self.counts)
            .filter(|(_, count)| count[0] > 0)
            .map(|((_, _, name), &count)| (name.clone(), count))
            .collect();
        Ok(Projection {
            call_rows,
            projected_rows: self.rows - call_rows,
            calls,
            by_call,
        })
    }
}

#[expect(clippy::print_stdout, reason = "one JSON record per proof sample")]
fn prove(
    prepared: &Prepared,
    elf: &[u8],
    input: &[u8],
    advice: &[u8],
    expected: &[u8],
) -> Result<()> {
    let (mut output, trace_s) = prepared.timed_trace(elf, input, advice)?;
    check_output(&output.device.outputs, output.device.panic, expected)?;
    prepared.check_admitted(output.trace.log_T())?;
    // Untrusted advice is committed via WHIR rather than carried in the public statement.
    output.device.untrusted_advice.clear();
    let cycles = output.dimensions.trace_length;
    let mut trace = output.trace;
    let keccak_calls = trace.ports.len();
    let straddle_calls = trace.straddles.len();
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let start = Instant::now();
    let log_K_ram = trace
        .log_K_ram
        .max((prepared.image_end - 1).bit_width() as u8)
        .max(prepared.configuration.min_log_ram() as u8);
    let checked = CheckedInputs::of_statement(
        prepared.preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(trace.log_T()))?,
        log_K_ram,
        trace.final_pc(),
    )?;
    let region = AdviceRegion::new(&statement.device.memory_layout, advice.len() as u64)?;
    let mut initial_ram = prepared.preprocessing.initial_ram(&checked);
    initial_ram.extend(advice_ram_words(advice, region.start_word()));
    initial_ram.sort_unstable_by_key(|&(index, _)| index);
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        checked.layout().clone(),
        prepared.preprocessing.shared_bytecode().clone(),
        &trace.facts,
        initial_ram,
        &statement.device.memory_layout,
        &trace.ports,
        &trace.straddles,
        trace.precompile_records.take(),
    )?;
    drop(trace);
    let witness_s = start.elapsed().as_secs_f64();
    let verifier = prepared.preprocessing.verifier();
    let start = Instant::now();
    let bytes = prover::prove_with_untrusted_advice_in(
        &prepared.preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        advice,
        SourcePreparation::Cpu,
    )?;
    let prove_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let verified_advice_bytes =
        verify(VerifyRequest::required_bytes(verifier, &statement, &bytes))?;
    if verified_advice_bytes != advice.len() as u64 {
        return Err(format!(
            "verified advice length {verified_advice_bytes} differs from {}",
            advice.len()
        )
        .into());
    }
    let verify_s = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({
            "admission": prepared.admission,
            "configuration_mask": prepared.configuration.mask(),
            "descriptor_row": prepared.row,
            "cycles": cycles,
            "log_T": checked.log_T(),
            "log_K_ram": log_K_ram,
            "keccak_calls": keccak_calls,
            "straddle_calls": straddle_calls,
            "public_input_bytes": input.len(),
            "advice_bytes": advice.len(),
            "advice_log_words": region.log_words(),
            "threads": rayon::current_num_threads(),
            "trace_s": trace_s,
            "witness_s": witness_s,
            "prove_s": prove_s,
            "verify_s": verify_s,
            "proof_bytes": bytes.len(),
            "peak_rss_bytes": process::peak_rss()?,
        })
    );
    Ok(())
}

fn check_output(outputs: &[u8], panic: bool, expected: &[u8]) -> Result<()> {
    if panic || outputs != expected {
        return Err(
            format!("guest output {outputs:02x?} (panic {panic}) is not {expected:02x?}").into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Calls, Result};
    use std::collections::BTreeSet;

    /// Trampolines `a` and `b` of 16 bytes each, and their bodies.
    const SYMBOLS: [(&str, u64, u64); 4] = [
        ("a", 0x100, 0x10),
        ("__call_a", 0x200, 0x20),
        ("b", 0x110, 0x10),
        ("__call_b", 0x220, 0x20),
    ];

    fn calls() -> Result<Calls> {
        Calls::of(&BTreeSet::from(["a", "b"]), &SYMBOLS)
    }

    /// The caller's `jal ra, a` at 0x1000, then the trampoline's entry, and its call of the body at 0x104.
    const ENTER: [(u64, u64, Option<u64>); 3] = [
        (0x1000, 0x100, Some(0x1004)),
        (0x100, 0x104, None),
        (0x104, 0x200, Some(0x108)),
    ];

    fn count(calls: &mut Calls, rows: &[(u64, u64, Option<u64>)]) -> Result<Vec<bool>> {
        rows.iter()
            .map(|&(pc, next_pc, ra)| calls.row(pc, next_pc, ra))
            .collect()
    }

    // keep: (b) a projected guest's ELF without its symbol table, or without a named call's trampoline or body, or
    // with a body that names no call, fails instead of reporting no calls
    #[test]
    fn calls_need_every_symbol() {
        let mut stripped = vec![0u8; 64];
        stripped[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
        stripped[16..21].copy_from_slice(&[2, 0, 243, 0, 1]);
        (stripped[52], stripped[54], stripped[58]) = (64, 56, 64);
        assert!(
            matches!(Calls::new(&stripped), Err(error) if error.to_string().contains("symbol table"))
        );
        let names = BTreeSet::from(["a", "b"]);
        for missing in 0..SYMBOLS.len() {
            let mut symbols = SYMBOLS.to_vec();
            let _ = symbols.remove(missing);
            assert!(Calls::of(&names, &symbols).is_err(), "{missing}");
        }
        assert!(Calls::of(&BTreeSet::from(["a"]), &SYMBOLS).is_err());
    }

    // keep: (c) rows of a helper that the body reaches by a tail jump belong to the call, which ends at the
    // trampoline's return to the caller's link: 7 of 9 rows, counted by hand
    #[test]
    fn helper_rows_belong_to_the_call() -> Result<()> {
        let mut calls = calls()?;
        let rest = [
            (0x200, 0x204, None),
            (0x204, 0x300, None),
            (0x300, 0x108, None),
            (0x108, 0x10c, Some(0x1004)),
            (0x10c, 0x1004, None),
            (0x1004, 0x1008, None),
        ];
        let inside = count(&mut calls, &[&ENTER[..], &rest].concat())?;
        assert_eq!(
            inside,
            [false, true, true, true, true, true, true, true, false]
        );
        let projection = calls.finish(9)?;
        assert_eq!(
            (
                projection.calls,
                projection.call_rows,
                projection.projected_rows
            ),
            (1, 7, 2)
        );
        assert_eq!(
            projection.by_call.into_iter().collect::<Vec<_>>(),
            [("a".to_owned(), [1, 7])]
        );
        Ok(())
    }

    // keep: (a) the counter rejects a call that enters another call, a call whose helper returns past the trampoline,
    // and a row total other than the trace's
    #[test]
    fn calls_reject_nesting_lost_returns_and_other_totals() -> Result<()> {
        let mut nested = calls()?;
        assert!(count(
            &mut nested,
            &[&ENTER[..], &[(0x200, 0x110, None), (0x110, 0x114, None)]].concat()
        )
        .is_err());
        let mut lost = calls()?;
        let _ = count(
            &mut lost,
            &[&ENTER[..], &[(0x200, 0x1004, None), (0x1004, 0x1008, None)]].concat(),
        )?;
        assert!(lost.finish(5).is_err());
        let mut short = calls()?;
        let _ = count(
            &mut short,
            &[(0x1004, 0x1008, None), (0x1008, 0x100c, None)],
        )?;
        assert!(short.finish(2).is_ok());
        assert!(short.finish(3).is_err());
        Ok(())
    }
}
