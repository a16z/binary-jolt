//! Standalone timed BitZ arithmetic baseline for RV64M multiplication records.
//!
//! Measures BitZ-specific witness construction, proving (from packed logical bits through
//! auxiliary commitment, reduction and opening), verification, proof size and peak RSS
//! for N = 2^12, 2^14, ..., 2^24 records across the `mulhu`, `mul` and `half` mixes.
//! Verification runs outside the timed region. `--cold` times the first proof of a
//! fresh process.
//!
//! ```sh
//! cargo bench --locked -p binary-jolt-prover --features test-utils \
//!   --bench bitz_mul_standalone -- --mix mulhu --log-n 20 --threads 1 --warmup 1 --reps 5 --json
//! ```
#![expect(
    clippy::print_stdout,
    reason = "standalone benchmark prints human-readable summaries and JSON lines"
)]

use binary_jolt_arith::integer::{MOpcode, RecordLayout, M_RECORD_BITS};
use binary_jolt_arith::LOG_SHEET_COLUMNS;
use binary_jolt_prover::bitz::auxiliary::{commit as commit_aux, open as open_aux};
use binary_jolt_prover::bitz::exponent::{prove as prove_exponent, BitzWitness};
use binary_jolt_prover::bitz::piop::Witness;
use binary_jolt_prover::bitz::sparse::prologue as sparse_prologue;
use binary_jolt_prover::bitz::witness::PackedWitness;
use binary_jolt_prover::stages::hosted::prove_standalone;
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::bitz::auxiliary::{
    self,
    reduce::{AuxDraw, AuxHost},
    AuxSource,
};
use binary_jolt_verifier::bitz::exponent::batch::Batch;
use binary_jolt_verifier::bitz::exponent::{self, PublicInput};
use binary_jolt_verifier::bitz::leaves::{combine, query_tensor, NormalizedLeaves};
use binary_jolt_verifier::bitz::piop::{self, IntegerLayout, RecordCounts};
use binary_jolt_verifier::bitz::plan::{
    plan, BitzPlan, BitzVersion, IntegerClass, IntegerShape, PrimeSource,
};
use binary_jolt_verifier::bitz::prime;
use binary_jolt_verifier::bitz::proof::{ArithmeticProof, AuxiliaryProof};
use binary_jolt_verifier::bitz::sparse::{SparseGeometry, SparsePrologue};
use binary_jolt_verifier::stages::engine::{HostedOnly, Member};
use binary_jolt_verifier::stages::hosted::HostSchedule;
use binary_jolt_verifier::stages::reduce::cycles::columns::{ColumnsClaim, PARTIALS};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, Integers128};
use jolt_field::F128;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{protocol_tag, prover_transcript, verifier_transcript, ClearDomain};
use libc::RUSAGE_SELF;
use rayon::ThreadPoolBuilder;
use serde::Serialize;
use sha3::{Digest, Sha3_256};
use std::env::{self, consts::ARCH};
use std::error::Error;
use std::fs;
use std::process::Command;
use std::thread;
use std::time::Instant;

const SESSION: &[u8] = b"bitz-mul-standalone-v1";
const SEED: u64 = 0x6a09_e667_f3bc_c908;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mix {
    Mulhu,
    Mul,
    Half,
}

impl Mix {
    const ALL: [Self; 3] = [Self::Mulhu, Self::Mul, Self::Half];

    fn name(self) -> &'static str {
        match self {
            Self::Mulhu => "mulhu",
            Self::Mul => "mul",
            Self::Half => "half",
        }
    }

    fn parse_one(raw: &str) -> Result<Self, String> {
        match raw {
            "mulhu" => Ok(Self::Mulhu),
            "mul" => Ok(Self::Mul),
            "half" => Ok(Self::Half),
            other => Err(format!(
                "unknown --mix {other:?}; expected mulhu, mul, half, or all"
            )),
        }
    }

    fn parse(raw: &str) -> Result<Vec<Self>, String> {
        if raw == "all" {
            return Ok(Self::ALL.to_vec());
        }
        raw.split(',').map(Self::parse_one).collect()
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

struct Options {
    mixes: Vec<Mix>,
    log_ns: Vec<u8>,
    threads: Option<usize>,
    warmup: usize,
    reps: usize,
    cold: bool,
    json: bool,
    host: Option<String>,
    commit: Option<String>,
    pin: Option<String>,
}

impl Options {
    fn parse() -> Result<Self, String> {
        let mut mixes = Mix::ALL.to_vec();
        let mut log_ns = vec![12, 14, 16, 18, 20, 22, 24];
        let mut threads = None;
        let mut warmup_override: Option<usize> = None;
        let mut reps_override: Option<usize> = None;
        let mut cold = false;
        let mut json = false;
        let mut host = None;
        let mut commit = None;
        let mut pin = None;

        let mut args = env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--bench" => {}
                "--cold" => cold = true,
                "--json" => json = true,
                "--mix" => {
                    let val = args.next().ok_or("missing value for --mix")?;
                    mixes = Mix::parse(&val)?;
                }
                "--log-n" => {
                    let val = args.next().ok_or("missing value for --log-n")?;
                    log_ns = if val == "all" {
                        vec![12, 14, 16, 18, 20, 22, 24]
                    } else {
                        val.split(',')
                            .map(|s| {
                                s.parse::<u8>()
                                    .map_err(|e| format!("invalid --log-n {s:?}: {e}"))
                            })
                            .collect::<Result<Vec<_>, _>>()?
                    };
                }
                "--threads" => {
                    let val = args.next().ok_or("missing value for --threads")?;
                    let parsed = val
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --threads {val:?}: {e}"))?;
                    if parsed == 0 {
                        return Err("--threads must be positive".to_owned());
                    }
                    threads = Some(parsed);
                }
                "--warmup" => {
                    let val = args.next().ok_or("missing value for --warmup")?;
                    let parsed = val
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --warmup {val:?}: {e}"))?;
                    warmup_override = Some(parsed);
                }
                "--reps" => {
                    let val = args.next().ok_or("missing value for --reps")?;
                    let parsed = val
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --reps {val:?}: {e}"))?;
                    if parsed == 0 {
                        return Err("--reps must be positive".to_owned());
                    }
                    reps_override = Some(parsed);
                }
                "--host" => {
                    host = Some(args.next().ok_or("missing value for --host")?);
                }
                "--commit" => {
                    commit = Some(args.next().ok_or("missing value for --commit")?);
                }
                "--pin" => {
                    pin = Some(args.next().ok_or("missing value for --pin")?);
                }
                other => return Err(format!("unknown argument {other:?}")),
            }
        }

        let warmup = if cold {
            if warmup_override.unwrap_or(0) != 0 {
                return Err("--cold does not allow non-zero --warmup".to_owned());
            }
            0
        } else {
            warmup_override.unwrap_or(1)
        };
        let reps = if cold {
            if reps_override.unwrap_or(1) != 1 {
                return Err("--cold requires --reps 1".to_owned());
            }
            1
        } else {
            reps_override.unwrap_or(5)
        };
        if cold && (mixes.len() != 1 || log_ns.len() != 1) {
            return Err("--cold requires exactly one --mix and one --log-n".to_owned());
        }

        Ok(Self {
            mixes,
            log_ns,
            threads,
            warmup,
            reps,
            cold,
            json,
            host,
            commit,
            pin,
        })
    }
}

#[derive(Clone, Debug, Serialize)]
struct CompileFeatures {
    avx2: bool,
    pclmulqdq: bool,
    avx512f: bool,
    avx512bw: bool,
    avx512vl: bool,
    vpclmulqdq: bool,
    gfni: bool,
    bmi2: bool,
    adx: bool,
    vaes: bool,
    neon: bool,
    aes: bool,
    sha2: bool,
    sha3: bool,
}

fn compile_features() -> CompileFeatures {
    CompileFeatures {
        avx2: cfg!(target_feature = "avx2"),
        pclmulqdq: cfg!(target_feature = "pclmulqdq"),
        avx512f: cfg!(target_feature = "avx512f"),
        avx512bw: cfg!(target_feature = "avx512bw"),
        avx512vl: cfg!(target_feature = "avx512vl"),
        vpclmulqdq: cfg!(target_feature = "vpclmulqdq"),
        gfni: cfg!(target_feature = "gfni"),
        bmi2: cfg!(target_feature = "bmi2"),
        adx: cfg!(target_feature = "adx"),
        vaes: cfg!(target_feature = "vaes"),
        neon: cfg!(target_feature = "neon"),
        aes: cfg!(target_feature = "aes"),
        sha2: cfg!(target_feature = "sha2"),
        sha3: cfg!(target_feature = "sha3"),
    }
}

fn selected_kernel_path() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("vpclmulqdq")
            && std::arch::is_x86_feature_detected!("gfni")
        {
            "x86_64-avx512-vpclmulqdq-gfni"
        } else if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("vpclmulqdq")
        {
            "x86_64-avx512-vpclmulqdq"
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
        {
            "x86_64-avx2-pclmulqdq"
        } else {
            "x86_64-portable"
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cfg!(all(target_feature = "aes", target_feature = "sha3")) {
            "aarch64-neon-pmull-sha3"
        } else if cfg!(target_feature = "aes") {
            "aarch64-neon-pmull"
        } else {
            "aarch64-portable"
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "portable"
    }
}

fn detect_host(override_host: Option<&str>) -> String {
    if let Some(host) = override_host {
        return host.to_owned();
    }
    if let Ok(output) = Command::new("hostname").arg("-s").output() {
        let name = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if !name.is_empty() {
            return name;
        }
    }
    env::var("HOSTNAME").unwrap_or_else(|_| "unknown".to_owned())
}

fn detect_commit(override_commit: Option<&str>) -> String {
    if let Some(commit) = override_commit {
        return commit.to_owned();
    }
    if let Ok(output) = Command::new("git")
        .args(["rev-parse", "--short=10", "HEAD"])
        .output()
    {
        if output.status.success() {
            let rev = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            if !rev.is_empty() {
                return rev;
            }
        }
    }
    "unknown".to_owned()
}

#[expect(unsafe_code, reason = "POSIX getloadavg FFI for 1-minute system load")]
fn read_load1() -> Option<f64> {
    let mut avg = [0.0f64; 1];
    // SAFETY: `avg` is a valid 1-element f64 buffer for `getloadavg(buf, 1)`.
    let count = unsafe { libc::getloadavg(avg.as_mut_ptr(), 1) };
    (count >= 1).then_some(avg[0])
}

#[derive(Clone, Debug, Serialize)]
struct PlanInfo {
    log_t: u8,
    log_records: u8,
    log_bits: usize,
    shared_width: Option<u8>,
    defect_bits: u32,
    prime_kind: String,
    projection_grind_bits: u8,
    level_rows: Vec<u8>,
    terminal_columns: usize,
    aux_present: bool,
    aux_live_bits: u64,
    aux_log_capacity: Option<u8>,
    aux_rate_log: Option<u8>,
    aux_symbol_bytes: u64,
    aux_parameter_set: Option<u8>,
    advice_bits_per_record: u32,
    pointer_bits_per_record: usize,
    pointer_chunks: Option<u8>,
    committed_bits_per_record: usize,
    committed_bits_total: u128,
}

#[derive(Clone, Debug, Serialize)]
struct ProofBytes {
    prime_nonce_bytes: usize,
    prologue_nonce_bytes: usize,
    piop_field_bytes: usize,
    piop_nonce_bytes: usize,
    piop_total_bytes: usize,
    terminal_partials_bytes: usize,
    exponent_field_bytes: usize,
    exponent_nonce_bytes: usize,
    exponent_total_bytes: usize,
    splits_bytes: usize,
    split_count: usize,
    aux_partials_bytes: usize,
    aux_commitment_bytes: usize,
    aux_opening_bytes: usize,
    aux_reduce_rounds_field_bytes: usize,
    aux_reduce_rounds_nonce_bytes: usize,
    aux_reduce_rounds_total_bytes: usize,
    field_elements_bytes: usize,
    nonces_bytes: usize,
    total_bytes_production: usize,
    total_bytes_standalone: usize,
}

#[derive(Clone, Debug, Serialize)]
struct RepTiming {
    rep: usize,
    prime_q: String,
    pack_bits_ns: u64,
    prime_ns: u64,
    fq_piop_ns: u64,
    exponent_tables_ns: u64,
    aux_commit_ns: u64,
    exponent_gkr_ns: u64,
    splits_ns: u64,
    aux_reduce_ns: u64,
    aux_open_ns: u64,
    witness_total_ns: u64,
    prove_from_packed_ns: u64,
    prove_with_pack_ns: u64,
    verify_prime_ns: u64,
    verify_fq_piop_ns: u64,
    verify_aux_commit_ns: u64,
    verify_exponent_splits_ns: u64,
    verify_aux_reduce_ns: u64,
    verify_aux_open_ns: u64,
    verify_total_ns: u64,
}

#[derive(Clone, Copy, Debug, Serialize)]
struct StatSummary {
    min_ns: u64,
    median_ns: u64,
    min_ns_per_record: f64,
    median_ns_per_record: f64,
}

#[derive(Clone, Debug, Serialize)]
struct SummaryStats {
    pack_bits: StatSummary,
    prime: StatSummary,
    fq_piop: StatSummary,
    exponent_tables: StatSummary,
    aux_commit: StatSummary,
    exponent_gkr: StatSummary,
    splits: StatSummary,
    aux_reduce: StatSummary,
    aux_open: StatSummary,
    witness_total: StatSummary,
    prove_from_packed: StatSummary,
    prove_with_pack: StatSummary,
    verify_prime: StatSummary,
    verify_fq_piop: StatSummary,
    verify_aux_commit: StatSummary,
    verify_exponent_splits: StatSummary,
    verify_aux_reduce: StatSummary,
    verify_aux_open: StatSummary,
    verify_total: StatSummary,
}

#[derive(Clone, Debug, Serialize)]
struct BenchRecord {
    status: &'static str,
    mode: &'static str,
    clock: &'static str,
    includes_serialization: bool,
    host: String,
    arch: &'static str,
    commit: String,
    pin: Option<String>,
    load1: Option<f64>,
    kernel_path: &'static str,
    mix: String,
    log_n: u8,
    records: usize,
    threads: usize,
    available_parallelism: usize,
    warmup: usize,
    reps: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    cold_prove_total_ns: Option<u64>,
    compile_features: CompileFeatures,
    plan: PlanInfo,
    proof_bytes: ProofBytes,
    proof_digest: String,
    vm_rss_after_witness_bytes: Option<u64>,
    vm_rss_after_prove_bytes: Option<u64>,
    vm_hwm_bytes: Option<u64>,
    summary: SummaryStats,
    samples: Vec<RepTiming>,
}

#[derive(Clone, Debug, Serialize)]
struct UnsupportedRecord {
    status: &'static str,
    mode: &'static str,
    clock: &'static str,
    includes_serialization: bool,
    host: String,
    arch: &'static str,
    commit: String,
    pin: Option<String>,
    load1: Option<f64>,
    kernel_path: &'static str,
    mix: String,
    log_n: u8,
    records: usize,
    threads: usize,
    available_parallelism: usize,
    warmup: usize,
    reps: usize,
    compile_features: CompileFeatures,
    reason: String,
}

fn read_proc_kb(key: &str) -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let number = rest.split_whitespace().next()?;
            return number.parse::<u64>().ok().map(|kb| kb * 1024);
        }
    }
    None
}

#[expect(unsafe_code, reason = "POSIX getrusage FFI for peak resident memory")]
fn read_peak_rss_bytes() -> Option<u64> {
    if let Some(hwm) = read_proc_kb("VmHWM:") {
        return Some(hwm);
    }
    // SAFETY: zero-initialized `libc::rusage` is a valid out-parameter for `getrusage`.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `RUSAGE_SELF` queries the calling process and writes into `usage`.
    if unsafe { libc::getrusage(RUSAGE_SELF, &raw mut usage) } != 0 {
        return None;
    }
    let raw = u64::try_from(usage.ru_maxrss).ok()?;
    // On macOS `ru_maxrss` is bytes; on Linux it is KiB.
    #[cfg(target_os = "macos")]
    {
        Some(raw)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Some(raw * 1024)
    }
}

fn build_witness(mix: Mix, n: usize) -> Witness {
    let mut rng = SplitMix64(SEED);
    let mut witness = Witness::default();
    match mix {
        Mix::Mulhu => {
            let mut records = Vec::with_capacity(n);
            for _ in 0..n {
                let rs1 = rng.next();
                let rs2 = rng.next();
                records.push(MOpcode::MULHU.encode(rs1, rs2));
            }
            witness.records[MOpcode::MULHU as usize] = records;
        }
        Mix::Mul => {
            let mut records = Vec::with_capacity(n);
            for _ in 0..n {
                let rs1 = rng.next();
                let rs2 = rng.next();
                records.push(MOpcode::MUL.encode(rs1, rs2));
            }
            witness.records[MOpcode::MUL as usize] = records;
        }
        Mix::Half => {
            let half = n / 2;
            let mut mul = Vec::with_capacity(half);
            let mut mulhu = Vec::with_capacity(n - half);
            for i in 0..n {
                let rs1 = rng.next();
                let rs2 = rng.next();
                if i < half {
                    mul.push(MOpcode::MUL.encode(rs1, rs2));
                } else {
                    mulhu.push(MOpcode::MULHU.encode(rs1, rs2));
                }
            }
            witness.records[MOpcode::MUL as usize] = mul;
            witness.records[MOpcode::MULHU as usize] = mulhu;
        }
    }
    witness
}

fn selected_layout(
    counts: &RecordCounts,
    bitz_plan: &BitzPlan,
) -> Result<IntegerLayout, Box<dyn Error>> {
    let layout = match bitz_plan.shared_width {
        Some(width) => IntegerLayout::from_shared(counts, bitz_plan.log_records, width)?,
        None => IntegerLayout::from_plan(counts, &bitz_plan.layout)?,
    };
    Ok(layout)
}

fn catalog_counts(counts: &RecordCounts) -> [u64; IntegerClass::COUNT] {
    let mut out = [0u64; IntegerClass::COUNT];
    for (dst, &src) in out.iter_mut().zip(counts.iter()) {
        *dst = src;
    }
    out
}

fn plan_for_records(counts: &RecordCounts, log_n: u8) -> Result<(u8, BitzPlan), Box<dyn Error>> {
    // Production admission requires sum(counts) <= 2^log_T; for N = 2^log_n records,
    // log_T = log_n is the smallest trace exponent that fits N records.
    let catalog = catalog_counts(counts);
    let mut last_err = None;
    for log_t in log_n..=28 {
        let shape = IntegerShape {
            counts: catalog,
            log_T: log_t,
        };
        match plan(&shape, &BitzVersion::DEFAULT) {
            Ok(Some(planned)) => return Ok((log_t, planned)),
            Ok(None) => last_err = Some(format!("log_T={log_t}: planner returned None")),
            Err(err) => last_err = Some(format!("log_T={log_t}: {err}")),
        }
    }
    let detail = last_err.unwrap_or_else(|| "no log_T in range".to_owned());
    Err(format!("planner admitted no schedule for log_n={log_n} ({detail})").into())
}

fn summarize(values: &[u64], records: usize) -> StatSummary {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let min_ns = sorted.first().copied().unwrap_or(0);
    let median_ns = sorted.get(sorted.len() / 2).copied().unwrap_or(0);
    let denom = records as f64;
    StatSummary {
        min_ns,
        median_ns,
        min_ns_per_record: min_ns as f64 / denom,
        median_ns_per_record: median_ns as f64 / denom,
    }
}

struct ProvedOnce {
    proof: ArithmeticProof,
    aux_rounds: Option<CompressedSumcheckProof<F128>>,
    narg: Vec<u8>,
    normalized: NormalizedLeaves,
    prime_q: u128,
    pack_bits_ns: u64,
    prime_ns: u64,
    fq_piop_ns: u64,
    exponent_tables_ns: u64,
    aux_commit_ns: u64,
    exponent_gkr_ns: u64,
    splits_ns: u64,
    aux_reduce_ns: u64,
    aux_open_ns: u64,
}

fn run_prove(
    witness: &Witness,
    layout: &IntegerLayout,
    bitz_plan: &BitzPlan,
    source: Option<&AuxSource>,
    geometry: &SparseGeometry,
    threads: usize,
    preamble_id: u128,
) -> Result<ProvedOnce, Box<dyn Error>> {
    let tag = protocol_tag(SESSION);
    let preamble_words = [preamble_id];
    let preamble = Integers128::new(&preamble_words, 1)?;

    let t0 = Instant::now();
    let packed = PackedWitness::pack(layout, witness)?;
    let pack_bits_ns = t0.elapsed().as_nanos() as u64;

    let mut transcript: BinaryJoltTranscript = prover_transcript::<LaneKeccak>(&tag, &preamble);

    let t0 = Instant::now();
    let selected =
        prime::prove_planned(&mut transcript, &bitz_plan.schedule, &BitzVersion::DEFAULT)?;
    let prime_ns = t0.elapsed().as_nanos() as u64;
    let prime_q = selected.modulus.value();

    let inner = selected
        .modulus
        .with_lease(|fq| -> Result<_, Box<dyn Error>> {
            let t0 = Instant::now();
            let pool = fq.lease_pool(threads)?;
            let piop = packed.prove_piop(&fq, &pool, &mut transcript)?;
            let tensor = query_tensor(&fq, layout, &piop.query)?;
            drop(pool);
            let fq_piop_ns = t0.elapsed().as_nanos() as u64;

            let t0 = Instant::now();
            let input = PublicInput {
                prime: fq,
                tensor: &tensor.tensor,
                target: tensor.target,
                levels: &bitz_plan.schedule.levels,
            };
            let tables = BitzWitness::new_with_source(&input, packed.words(), source)?;
            let exponent_tables_ns = t0.elapsed().as_nanos() as u64;

            let t0 = Instant::now();
            let committed = source
                .cloned()
                .map(|src| -> Result<_, Box<dyn Error>> {
                    let rows = tables.rows().ok_or("missing auxiliary rows")?;
                    Ok(commit_aux(src, rows, &mut transcript)?)
                })
                .transpose()?;
            let aux_commit_ns = t0.elapsed().as_nanos() as u64;

            let t0 = Instant::now();
            let exponent = prove_exponent(&input, &tables, &mut transcript)?;
            let exponent_gkr_ns = t0.elapsed().as_nanos() as u64;

            let t0 = Instant::now();
            let compiled = combine(
                layout,
                &bitz_plan.schedule.levels,
                &exponent.claims,
                &mut transcript,
            )?;
            let splits = packed.evaluate_splits(&compiled, witness, &tables)?;
            let bound = compiled.bind(&splits, &mut transcript)?;
            let (leaves, decoder) = bound.split_decoder();
            let normalized = leaves.normalize_endpoints(Default::default())?;
            let splits_ns = t0.elapsed().as_nanos() as u64;

            let t0 = Instant::now();
            let (prologue_nonce, prologue) =
                sparse_prologue(layout, geometry, &decoder, &mut transcript)?;
            if !prologue.members().is_empty() {
                return Err("unexpected sparse members for MUL/MULHU mix".into());
            }
            let (aux_rounds, aux_state) = if let Some((commitment, committed)) = committed {
                let member = committed.member(&normalized.auxiliary, &mut transcript)?;
                let schedule = HostSchedule::standalone(&geometry.degrees().collect::<Vec<_>>())?;
                let (rounds, outcomes) =
                    prove_standalone(vec![member], schedule.into_schedule(), &mut transcript)?;
                let outcome = outcomes
                    .last()
                    .ok_or("missing auxiliary reduction outcome")?;
                let partials: [F128; PARTIALS] = outcome
                    .output_claims
                    .as_slice()
                    .try_into()
                    .map_err(|_| "auxiliary partials length mismatch")?;
                let (column, row) = outcome
                    .point
                    .split_at_checked(LOG_SHEET_COLUMNS)
                    .ok_or("auxiliary reduction point shorter than column log")?;
                let claim = ColumnsClaim::new(column.to_vec(), row.to_vec(), partials);
                (
                    Some(rounds.proof),
                    Some((commitment, partials, committed.into_pending(claim))),
                )
            } else {
                (None, None)
            };
            let aux_reduce_ns = t0.elapsed().as_nanos() as u64;

            let t0 = Instant::now();
            let auxiliary = aux_state
                .map(
                    |(commitment, partials, pending)| -> Result<_, Box<dyn Error>> {
                        let opening = open_aux(pending, &mut transcript)?;
                        Ok(AuxiliaryProof {
                            commitment,
                            partials,
                            opening,
                        })
                    },
                )
                .transpose()?;
            let aux_open_ns = t0.elapsed().as_nanos() as u64;

            let proof = ArithmeticProof {
                prime_nonce: selected.nonce,
                piop: piop.proof,
                auxiliary,
                partials: tables.terminal_partials().to_vec(),
                exponent: exponent.bytes,
                splits,
                prologue_nonce,
                sparse_endpoints: Vec::new(),
            };
            Ok((
                proof,
                aux_rounds,
                normalized,
                fq_piop_ns,
                exponent_tables_ns,
                aux_commit_ns,
                exponent_gkr_ns,
                splits_ns,
                aux_reduce_ns,
                aux_open_ns,
            ))
        })??;

    Ok(ProvedOnce {
        proof: inner.0,
        aux_rounds: inner.1,
        narg: transcript.narg_string().to_vec(),
        normalized: inner.2,
        prime_q,
        pack_bits_ns,
        prime_ns,
        fq_piop_ns: inner.3,
        exponent_tables_ns: inner.4,
        aux_commit_ns: inner.5,
        exponent_gkr_ns: inner.6,
        splits_ns: inner.7,
        aux_reduce_ns: inner.8,
        aux_open_ns: inner.9,
    })
}

struct VerifiedOnce {
    prime: u64,
    fq_piop: u64,
    aux_commit: u64,
    exponent_splits: u64,
    aux_reduce: u64,
    aux_open: u64,
}

fn run_verify(
    proved: &ProvedOnce,
    layout: &IntegerLayout,
    bitz_plan: &BitzPlan,
    source: Option<&AuxSource>,
    geometry: &SparseGeometry,
    preamble_id: u128,
) -> Result<VerifiedOnce, Box<dyn Error>> {
    let tag = protocol_tag(SESSION);
    let preamble_words = [preamble_id];
    let preamble = Integers128::new(&preamble_words, 1)?;
    let mut verifier = verifier_transcript::<LaneKeccak>(&tag, &preamble, &proved.narg);

    let t0 = Instant::now();
    let selected = prime::verify_planned(
        &mut verifier,
        &bitz_plan.schedule,
        &BitzVersion::DEFAULT,
        proved.proof.prime_nonce,
    )?;
    let verify_prime_ns = t0.elapsed().as_nanos() as u64;

    if selected.value() != proved.prime_q {
        return Err("verifier prime disagreed with prover prime".into());
    }

    let times = selected.with_lease(|fq| -> Result<_, Box<dyn Error>> {
        let t0 = Instant::now();
        let query = piop::verify(&fq, layout, &proved.proof.piop, &mut verifier)?;
        let tensor = query_tensor(&fq, layout, &query)?;
        let verify_fq_piop_ns = t0.elapsed().as_nanos() as u64;

        let t0 = Instant::now();
        let committed = auxiliary::commit_session(
            source.cloned(),
            proved
                .proof
                .auxiliary
                .as_ref()
                .map(|p| p.commitment.as_slice()),
            &mut verifier,
        )?;
        let verify_aux_commit_ns = t0.elapsed().as_nanos() as u64;

        let t0 = Instant::now();
        let input = PublicInput {
            prime: fq,
            tensor: &tensor.tensor,
            target: tensor.target,
            levels: &bitz_plan.schedule.levels,
        };
        let claims = exponent::verify(
            &input,
            &proved.proof.partials,
            &proved.proof.exponent,
            &mut verifier,
        )?;
        let compiled = combine(layout, &bitz_plan.schedule.levels, &claims, &mut verifier)?;
        if proved.proof.splits.len() != compiled.split_count() {
            return Err("split count mismatch".into());
        }
        let bound = compiled.bind(&proved.proof.splits, &mut verifier)?;
        let (leaves, decoder) = bound.split_decoder();
        let normalized = leaves.normalize_endpoints(Default::default())?;
        let verify_exponent_splits_ns = t0.elapsed().as_nanos() as u64;

        let t0 = Instant::now();
        let prologue = SparsePrologue::verify(
            layout,
            geometry,
            decoder.iter(),
            proved.proof.prologue_nonce,
            &mut verifier,
        )?;
        if !prologue.members().is_empty() {
            return Err("unexpected verifier sparse members".into());
        }
        let aux_endpoint = if let (Some(root), Some(aux), Some(rounds)) =
            (&committed, &proved.proof.auxiliary, &proved.aux_rounds)
        {
            let draw = AuxDraw::new(root.source(), &normalized.auxiliary, &mut verifier)?;
            let host = AuxHost {
                draw: &draw,
                index: 0,
            };
            let schedule =
                HostSchedule::standalone(&geometry.degrees().collect::<Vec<_>>())?.into_schedule();
            let members = vec![(
                &host as Member<'_, ClearDomain>,
                draw.input_in(&ClearDomain),
                PARTIALS,
            )];
            let endpoints = HostedOnly::new("bitz-aux-standalone", &schedule, members).verify(
                &mut verifier,
                rounds,
                aux.partials.to_vec(),
            )?;
            Some(
                endpoints
                    .into_iter()
                    .next()
                    .ok_or("missing verifier auxiliary endpoint")?,
            )
        } else {
            None
        };
        let verify_aux_reduce_ns = t0.elapsed().as_nanos() as u64;

        let t0 = Instant::now();
        if let (Some(committed), Some(aux), Some(endpoint)) =
            (committed, &proved.proof.auxiliary, aux_endpoint)
        {
            let pending = committed.into_pending(&endpoint.point, aux.partials)?;
            auxiliary::open(pending, &aux.opening, &mut verifier)?;
        }
        let verify_aux_open_ns = t0.elapsed().as_nanos() as u64;

        if normalized != proved.normalized {
            return Err("verifier normalized leaves disagreed with prover".into());
        }

        Ok((
            verify_fq_piop_ns,
            verify_aux_commit_ns,
            verify_exponent_splits_ns,
            verify_aux_reduce_ns,
            verify_aux_open_ns,
        ))
    })??;

    verifier.check_eof()?;

    Ok(VerifiedOnce {
        prime: verify_prime_ns,
        fq_piop: times.0,
        aux_commit: times.1,
        exponent_splits: times.2,
        aux_reduce: times.3,
        aux_open: times.4,
    })
}

fn hash_proof(
    proof: &ArithmeticProof,
    aux_rounds: Option<&CompressedSumcheckProof<F128>>,
    narg: &[u8],
) -> Result<String, Box<dyn Error>> {
    let mut hasher = Sha3_256::new();
    if let Some(nonce) = proof.prime_nonce {
        hasher.update(nonce.to_le_bytes());
    }
    hasher.update(proof.piop.to_bytes()?);
    for &p in &proof.partials {
        hasher.update(p.to_le_bytes());
    }
    hasher.update(&proof.exponent);
    for s in &proof.splits {
        hasher.update(s.to_raw().to_le_bytes());
    }
    if let Some(nonce) = proof.prologue_nonce {
        hasher.update(nonce.to_le_bytes());
    }
    if let Some(aux) = &proof.auxiliary {
        hasher.update(&aux.commitment);
        for p in &aux.partials {
            hasher.update(p.to_raw().to_le_bytes());
        }
        hasher.update(&aux.opening);
    }
    if let Some(rounds) = aux_rounds {
        for poly in &rounds.round_polynomials {
            for c in poly.coeffs_except_linear_term() {
                hasher.update(c.to_raw().to_le_bytes());
            }
        }
        for &nonce in &rounds.pow_nonces {
            hasher.update(nonce.to_le_bytes());
        }
    }
    hasher.update(narg);
    Ok(hex::encode(hasher.finalize()))
}

fn measure_proof_bytes(
    proof: &ArithmeticProof,
    aux_rounds: Option<&CompressedSumcheckProof<F128>>,
    layout: &IntegerLayout,
    bitz_plan: &BitzPlan,
) -> Result<ProofBytes, Box<dyn Error>> {
    let prime_nonce_bytes = usize::from(proof.prime_nonce.is_some()) * 8;
    let prologue_nonce_bytes = usize::from(proof.prologue_nonce.is_some()) * 8;
    let piop_total_bytes = proof.piop.to_bytes()?.len();
    let piop_field_elements =
        2 * layout.log_slots() + 3 * layout.equation_slots() + 2 * layout.log_bits() + 1;
    let piop_field_bytes = piop_field_elements * 16;
    let piop_nonce_bytes = piop_total_bytes
        .checked_sub(piop_field_bytes)
        .ok_or("piop wire shorter than field elements")?;

    let terminal_partials_bytes = proof.partials.len() * 16;

    let batch = Batch::new(&bitz_plan.schedule.levels);
    let exponent_total_bytes = proof.exponent.len();
    let exponent_field_bytes = usize::try_from(batch.sent_values())? * 16;
    let exponent_nonce_bytes = exponent_total_bytes
        .checked_sub(exponent_field_bytes)
        .ok_or("exponent wire shorter than field elements")?;

    let split_count = proof.splits.len();
    let splits_bytes = split_count * 16;

    let (aux_commitment_bytes, aux_partials_bytes, aux_opening_bytes) = match &proof.auxiliary {
        Some(aux) => (
            aux.commitment.len(),
            aux.partials.len() * 16,
            aux.opening.len(),
        ),
        None => (0, 0, 0),
    };

    let (aux_reduce_rounds_field_bytes, aux_reduce_rounds_nonce_bytes) = match aux_rounds {
        Some(rounds) => {
            let fields: usize = rounds
                .round_polynomials
                .iter()
                .map(|poly| poly.coeffs_except_linear_term().len())
                .sum();
            (fields * 16, rounds.pow_nonces.len() * 8)
        }
        None => (0, 0),
    };
    let aux_reduce_rounds_total_bytes =
        aux_reduce_rounds_field_bytes + aux_reduce_rounds_nonce_bytes;

    let field_elements_bytes = piop_field_bytes
        + terminal_partials_bytes
        + exponent_field_bytes
        + splits_bytes
        + aux_partials_bytes;
    let nonces_bytes =
        prime_nonce_bytes + prologue_nonce_bytes + piop_nonce_bytes + exponent_nonce_bytes;
    let total_bytes_production =
        field_elements_bytes + nonces_bytes + aux_commitment_bytes + aux_opening_bytes;
    let total_bytes_standalone = total_bytes_production + aux_reduce_rounds_total_bytes;

    Ok(ProofBytes {
        prime_nonce_bytes,
        prologue_nonce_bytes,
        piop_field_bytes,
        piop_nonce_bytes,
        piop_total_bytes,
        terminal_partials_bytes,
        exponent_field_bytes,
        exponent_nonce_bytes,
        exponent_total_bytes,
        splits_bytes,
        split_count,
        aux_partials_bytes,
        aux_commitment_bytes,
        aux_opening_bytes,
        aux_reduce_rounds_field_bytes,
        aux_reduce_rounds_nonce_bytes,
        aux_reduce_rounds_total_bytes,
        field_elements_bytes,
        nonces_bytes,
        total_bytes_production,
        total_bytes_standalone,
    })
}

fn plan_info(
    log_t: u8,
    bitz_plan: &BitzPlan,
    layout: &IntegerLayout,
    source: Option<&AuxSource>,
) -> Result<PlanInfo, Box<dyn Error>> {
    let (prime_kind, projection_grind_bits) = match bitz_plan.schedule.prime {
        PrimeSource::Fixed { q0, .. } => (format!("fixed({q0})"), 0),
        PrimeSource::Sampled {
            low,
            high,
            projection_grind,
            ..
        } => (
            format!("sampled([0x{low:x}, 0x{high:x}))"),
            projection_grind,
        ),
    };
    let level_rows = bitz_plan
        .schedule
        .levels
        .as_slice()
        .iter()
        .map(|level| level.r())
        .collect();
    let terminal_columns = bitz_plan
        .schedule
        .levels
        .terminal()
        .ok_or("missing terminal level")?
        .columns();
    let (aux_live_bits, aux_log_capacity, aux_rate_log, aux_symbol_bytes) =
        match bitz_plan.schedule.aux {
            Some(aux) => (
                aux.live_bits,
                Some(aux.log_capacity),
                Some(aux.rate_log),
                aux.symbol_bytes,
            ),
            None => (0, None, None, 0),
        };
    let record_layout = RecordLayout::new(64, u32::from(log_t), M_RECORD_BITS)?;
    Ok(PlanInfo {
        log_t,
        log_records: bitz_plan.log_records,
        log_bits: layout.log_bits(),
        shared_width: bitz_plan.shared_width,
        defect_bits: bitz_plan.defect_bits,
        prime_kind,
        projection_grind_bits,
        level_rows,
        terminal_columns,
        aux_present: source.is_some(),
        aux_live_bits,
        aux_log_capacity,
        aux_rate_log,
        aux_symbol_bytes,
        aux_parameter_set: source.map(|s| s.parameters().id()),
        advice_bits_per_record: record_layout.advice_bits(),
        pointer_bits_per_record: record_layout.pointer().committed_bits(),
        pointer_chunks: bitz_plan.pointer_chunks,
        committed_bits_per_record: record_layout.committed_bits(),
        committed_bits_total: bitz_plan.committed_bits,
    })
}

struct RunMeta {
    host: String,
    commit: String,
    pin: Option<String>,
}

fn build_rep_timing(rep: usize, proved: &ProvedOnce, verified: &VerifiedOnce) -> RepTiming {
    let witness_total_ns = proved.pack_bits_ns + proved.exponent_tables_ns + proved.splits_ns;
    let prove_from_packed_ns = proved.prime_ns
        + proved.fq_piop_ns
        + proved.exponent_tables_ns
        + proved.aux_commit_ns
        + proved.exponent_gkr_ns
        + proved.splits_ns
        + proved.aux_reduce_ns
        + proved.aux_open_ns;
    let prove_with_pack_ns = proved.pack_bits_ns + prove_from_packed_ns;
    let verify_total_ns = verified.prime
        + verified.fq_piop
        + verified.aux_commit
        + verified.exponent_splits
        + verified.aux_reduce
        + verified.aux_open;
    RepTiming {
        rep,
        prime_q: format!("0x{:x}", proved.prime_q),
        pack_bits_ns: proved.pack_bits_ns,
        prime_ns: proved.prime_ns,
        fq_piop_ns: proved.fq_piop_ns,
        exponent_tables_ns: proved.exponent_tables_ns,
        aux_commit_ns: proved.aux_commit_ns,
        exponent_gkr_ns: proved.exponent_gkr_ns,
        splits_ns: proved.splits_ns,
        aux_reduce_ns: proved.aux_reduce_ns,
        aux_open_ns: proved.aux_open_ns,
        witness_total_ns,
        prove_from_packed_ns,
        prove_with_pack_ns,
        verify_prime_ns: verified.prime,
        verify_fq_piop_ns: verified.fq_piop,
        verify_aux_commit_ns: verified.aux_commit,
        verify_exponent_splits_ns: verified.exponent_splits,
        verify_aux_reduce_ns: verified.aux_reduce,
        verify_aux_open_ns: verified.aux_open,
        verify_total_ns,
    }
}

fn build_summary(samples: &[RepTiming], n: usize) -> SummaryStats {
    let collect = |f: fn(&RepTiming) -> u64| -> StatSummary {
        let vals: Vec<u64> = samples.iter().map(f).collect();
        summarize(&vals, n)
    };
    SummaryStats {
        pack_bits: collect(|s| s.pack_bits_ns),
        prime: collect(|s| s.prime_ns),
        fq_piop: collect(|s| s.fq_piop_ns),
        exponent_tables: collect(|s| s.exponent_tables_ns),
        aux_commit: collect(|s| s.aux_commit_ns),
        exponent_gkr: collect(|s| s.exponent_gkr_ns),
        splits: collect(|s| s.splits_ns),
        aux_reduce: collect(|s| s.aux_reduce_ns),
        aux_open: collect(|s| s.aux_open_ns),
        witness_total: collect(|s| s.witness_total_ns),
        prove_from_packed: collect(|s| s.prove_from_packed_ns),
        prove_with_pack: collect(|s| s.prove_with_pack_ns),
        verify_prime: collect(|s| s.verify_prime_ns),
        verify_fq_piop: collect(|s| s.verify_fq_piop_ns),
        verify_aux_commit: collect(|s| s.verify_aux_commit_ns),
        verify_exponent_splits: collect(|s| s.verify_exponent_splits_ns),
        verify_aux_reduce: collect(|s| s.verify_aux_reduce_ns),
        verify_aux_open: collect(|s| s.verify_aux_open_ns),
        verify_total: collect(|s| s.verify_total_ns),
    }
}

fn run_cold_case(
    mix: Mix,
    log_n: u8,
    requested_threads: Option<usize>,
    meta: &RunMeta,
) -> Result<BenchRecord, Box<dyn Error>> {
    let n = 1usize
        .checked_shl(u32::from(log_n))
        .ok_or("log_n overflow")?;
    let witness = build_witness(mix, n);
    let counts = witness.counts();
    let vm_rss_after_witness_bytes = read_proc_kb("VmRSS:");
    let load1 = read_load1();

    // Start the outer cold clock at the supplied records before any Rayon pool start,
    // planner/catalog OnceLock initialization, or transcript setup, and stop after
    // prover-local buffers drop while the returned proof stays alive.
    let preamble_id = 1000u128;
    let t_cold = Instant::now();
    let (log_t, bitz_plan, layout, source, geometry, proved) = {
        if let Some(threads) = requested_threads {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()?;
        }
        let (log_t, bitz_plan) = plan_for_records(&counts, log_n)?;
        let layout = selected_layout(&counts, &bitz_plan)?;
        let source = AuxSource::new(&bitz_plan.schedule.levels, bitz_plan.schedule.aux.as_ref())?;
        let geometry = SparseGeometry::new(&layout, 0, source.as_ref().map(AuxSource::variables))?;
        if !geometry.members().is_empty() || bitz_plan.late.is_some() {
            return Err("unexpected late sparse checks for MUL/MULHU".into());
        }
        let threads = rayon::current_num_threads();
        let proved = run_prove(
            &witness,
            &layout,
            &bitz_plan,
            source.as_ref(),
            &geometry,
            threads,
            preamble_id,
        )?;
        (log_t, bitz_plan, layout, source, geometry, proved)
    };
    let cold_prove_total_ns = t_cold.elapsed().as_nanos() as u64;

    let threads = rayon::current_num_threads();
    let info = plan_info(log_t, &bitz_plan, &layout, source.as_ref())?;
    let verified = run_verify(
        &proved,
        &layout,
        &bitz_plan,
        source.as_ref(),
        &geometry,
        preamble_id,
    )?;
    let proof_bytes = measure_proof_bytes(
        &proved.proof,
        proved.aux_rounds.as_ref(),
        &layout,
        &bitz_plan,
    )?;
    let proof_digest = hash_proof(&proved.proof, proved.aux_rounds.as_ref(), &proved.narg)?;
    let samples = vec![build_rep_timing(0, &proved, &verified)];
    let summary = build_summary(&samples, n);
    let vm_rss_after_prove_bytes = read_proc_kb("VmRSS:");
    let vm_hwm_bytes = read_peak_rss_bytes();

    Ok(BenchRecord {
        status: "ok",
        mode: "cold",
        clock: "outer",
        includes_serialization: false,
        host: meta.host.clone(),
        arch: ARCH,
        commit: meta.commit.clone(),
        pin: meta.pin.clone(),
        load1,
        kernel_path: selected_kernel_path(),
        mix: mix.name().to_owned(),
        log_n,
        records: n,
        threads,
        available_parallelism: thread::available_parallelism().map_or(1, usize::from),
        warmup: 0,
        reps: 1,
        cold_prove_total_ns: Some(cold_prove_total_ns),
        compile_features: compile_features(),
        plan: info,
        proof_bytes,
        proof_digest,
        vm_rss_after_witness_bytes,
        vm_rss_after_prove_bytes,
        vm_hwm_bytes,
        summary,
        samples,
    })
}

fn run_case(
    mix: Mix,
    log_n: u8,
    threads: usize,
    warmup: usize,
    reps: usize,
    meta: &RunMeta,
) -> Result<BenchRecord, Box<dyn Error>> {
    let n = 1usize
        .checked_shl(u32::from(log_n))
        .ok_or("log_n overflow")?;
    let witness = build_witness(mix, n);
    let counts = witness.counts();
    let (log_t, bitz_plan) = plan_for_records(&counts, log_n)?;
    let layout = selected_layout(&counts, &bitz_plan)?;
    let source = AuxSource::new(&bitz_plan.schedule.levels, bitz_plan.schedule.aux.as_ref())?;
    let geometry = SparseGeometry::new(&layout, 0, source.as_ref().map(AuxSource::variables))?;
    if !geometry.members().is_empty() || bitz_plan.late.is_some() {
        return Err("unexpected late sparse checks for MUL/MULHU".into());
    }
    let vm_rss_after_witness_bytes = read_proc_kb("VmRSS:");
    let info = plan_info(log_t, &bitz_plan, &layout, source.as_ref())?;

    for w in 0..warmup {
        let preamble_id = u128::from(w as u64);
        let proved = run_prove(
            &witness,
            &layout,
            &bitz_plan,
            source.as_ref(),
            &geometry,
            threads,
            preamble_id,
        )?;
        let _ = run_verify(
            &proved,
            &layout,
            &bitz_plan,
            source.as_ref(),
            &geometry,
            preamble_id,
        )?;
    }

    let load1 = read_load1();
    let mut samples = Vec::with_capacity(reps);
    let mut proof_bytes_out: Option<ProofBytes> = None;
    let mut proof_digest_out: Option<String> = None;

    for rep in 0..reps {
        let preamble_id = 1000 + u128::from(rep as u64);
        let proved = run_prove(
            &witness,
            &layout,
            &bitz_plan,
            source.as_ref(),
            &geometry,
            threads,
            preamble_id,
        )?;
        let verified = run_verify(
            &proved,
            &layout,
            &bitz_plan,
            source.as_ref(),
            &geometry,
            preamble_id,
        )?;
        if proof_bytes_out.is_none() {
            proof_bytes_out = Some(measure_proof_bytes(
                &proved.proof,
                proved.aux_rounds.as_ref(),
                &layout,
                &bitz_plan,
            )?);
            proof_digest_out = Some(hash_proof(
                &proved.proof,
                proved.aux_rounds.as_ref(),
                &proved.narg,
            )?);
        }
        samples.push(build_rep_timing(rep, &proved, &verified));
    }

    let summary = build_summary(&samples, n);
    let proof_bytes = proof_bytes_out.ok_or("no measured reps ran")?;
    let proof_digest = proof_digest_out.ok_or("no measured reps ran")?;
    let vm_rss_after_prove_bytes = read_proc_kb("VmRSS:");
    let vm_hwm_bytes = read_peak_rss_bytes();

    Ok(BenchRecord {
        status: "ok",
        mode: "warm",
        clock: "inner",
        includes_serialization: false,
        host: meta.host.clone(),
        arch: ARCH,
        commit: meta.commit.clone(),
        pin: meta.pin.clone(),
        load1,
        kernel_path: selected_kernel_path(),
        mix: mix.name().to_owned(),
        log_n,
        records: n,
        threads,
        available_parallelism: thread::available_parallelism().map_or(1, usize::from),
        warmup,
        reps,
        cold_prove_total_ns: None,
        compile_features: compile_features(),
        plan: info,
        proof_bytes,
        proof_digest,
        vm_rss_after_witness_bytes,
        vm_rss_after_prove_bytes,
        vm_hwm_bytes,
        summary,
        samples,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse()?;
    let warm_threads = if options.cold {
        None
    } else {
        if let Some(threads) = options.threads {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()?;
        }
        Some(rayon::current_num_threads())
    };
    let host = detect_host(options.host.as_deref());
    let commit = detect_commit(options.commit.as_deref());
    let mode = if options.cold { "cold" } else { "warm" };
    let clock = if options.cold { "outer" } else { "inner" };
    let mut failed = false;

    for &mix in &options.mixes {
        for &log_n in &options.log_ns {
            let meta = RunMeta {
                host: host.clone(),
                commit: commit.clone(),
                pin: options.pin.clone(),
            };
            let result = if options.cold {
                run_cold_case(mix, log_n, options.threads, &meta)
            } else {
                let threads = warm_threads.unwrap_or_else(rayon::current_num_threads);
                run_case(mix, log_n, threads, options.warmup, options.reps, &meta)
            };
            match result {
                Ok(record) => {
                    if options.json {
                        println!("{}", serde_json::to_string(&record)?);
                    } else {
                        let s = &record.summary;
                        let cold_field = match record.cold_prove_total_ns {
                            Some(ns) => format!(
                                " cold_prove_total_ns={ns} ({:.2}ms, {:.1}ns/rec)",
                                ns as f64 / 1e6,
                                ns as f64 / record.records as f64,
                            ),
                            None => String::new(),
                        };
                        println!(
                            "mode={} warmup={} mix={} log_n={} threads={} log_T={} levels={:?} aux_cap={:?} rate={:?}{cold_field} \
                             prove_med={:.2}ms ({:.1}ns/rec) with_pack_med={:.2}ms ({:.1}ns/rec) \
                             verify_med={:.3}ms ({:.2}ns/rec) proof_prod={}B proof_standalone={}B \
                             hwm_mib={:.1} digest={}",
                            record.mode,
                            record.warmup,
                            record.mix,
                            record.log_n,
                            record.threads,
                            record.plan.log_t,
                            record.plan.level_rows,
                            record.plan.aux_log_capacity,
                            record.plan.aux_rate_log,
                            s.prove_from_packed.median_ns as f64 / 1e6,
                            s.prove_from_packed.median_ns_per_record,
                            s.prove_with_pack.median_ns as f64 / 1e6,
                            s.prove_with_pack.median_ns_per_record,
                            s.verify_total.median_ns as f64 / 1e6,
                            s.verify_total.median_ns_per_record,
                            record.proof_bytes.total_bytes_production,
                            record.proof_bytes.total_bytes_standalone,
                            record.vm_hwm_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0),
                            &record.proof_digest[..16],
                        );
                    }
                }
                Err(err) => {
                    failed = true;
                    let threads = warm_threads.unwrap_or_else(rayon::current_num_threads);
                    let unsupported = UnsupportedRecord {
                        status: "unsupported",
                        mode,
                        clock,
                        includes_serialization: false,
                        host: meta.host,
                        arch: ARCH,
                        commit: meta.commit,
                        pin: meta.pin,
                        load1: read_load1(),
                        kernel_path: selected_kernel_path(),
                        mix: mix.name().to_owned(),
                        log_n,
                        records: 1usize.checked_shl(u32::from(log_n)).unwrap_or(0),
                        threads,
                        available_parallelism: thread::available_parallelism()
                            .map_or(1, usize::from),
                        warmup: options.warmup,
                        reps: options.reps,
                        compile_features: compile_features(),
                        reason: err.to_string(),
                    };
                    if options.json {
                        println!("{}", serde_json::to_string(&unsupported)?);
                    } else {
                        println!(
                            "mode={} warmup={} mix={} log_n={} threads={} status=unsupported reason={}",
                            unsupported.mode,
                            unsupported.warmup,
                            unsupported.mix,
                            unsupported.log_n,
                            unsupported.threads,
                            unsupported.reason,
                        );
                    }
                }
            }
        }
    }
    if failed {
        return Err("one or more benchmark cases failed".into());
    }
    Ok(())
}
