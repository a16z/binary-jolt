//! Counts the carry of every private trace row with the ZK verifier's counting pass
//! (`specs/zk-whir.md`, "Carry") and writes or checks the planner's
//! `data/zk-carries.json`, which the zero-knowledge schedule search reads. A row's carry
//! is the most level-0 fields that a front of its carry mode needs at `log T`, over the
//! record capacities of [`largest`] at the largest bytecode, image and RAM that the row admits. The
//! ZK prover pads every table to its capacity, so the count reads only these public
//! capacities.
//!
//! `cargo run --release --locked -p binary-jolt-zk-tests --example count_carries -- --write`

#![expect(
    non_snake_case,
    reason = "protocol dimensions retain their mathematical names"
)]
#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "the generator prints the counted carries"
)]

use std::fmt::Write;
use std::fs;
use std::sync::Arc;
use std::thread;

use binary_jolt_arith::family::capacity::{RecordType, Reservation, Reservations};
use binary_jolt_arith::layout::MAX_LOG_K_BYTECODE;
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout, TraceExponent, LOG_T_MAX};
use binary_jolt_isa::decode_instruction;
use binary_jolt_verifier::admission::descriptor::{ContinuationScope, RegistrationDescriptor};
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::commitment::StaticGeometry;
use binary_jolt_verifier::continuation::CHUNK_LOG_RAM_MAX;
use binary_jolt_verifier::key::ProgramKey;
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::program::{ProgramMode, PublicProgram};
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::whir::lanes::{CarryMode, PRICED_ADVICE_BYTES};
use binary_jolt_zk_verifier::{Front, StaticSlot, ZkBits};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};

const CARRIES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../binary-jolt-planner/data/zk-carries.json"
);

/// The halt instruction of the one-instruction program of every counted front.
const HALT: u32 = 0x0000_305b;

/// The configuration whose fronts a row of `mode` counts: every add-on that the mode
/// admits, with M and Xbigint on the BitZ rows. An advised ZK row is not BitZ.
fn configuration(mode: CarryMode) -> Configuration {
    let clear = Configuration::RV64I
        .with(Addon::Zicclsm)
        .with(Addon::Zbc)
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak);
    match mode {
        CarryMode::Public | CarryMode::Committed | CarryMode::Advised => clear,
        CarryMode::BitzPublic | CarryMode::BitzCommitted => {
            clear.with(Addon::M).with(Addon::Xbigint)
        }
    }
}

/// A verifier of a row of `mode` under `configuration` at bytecode exponent `n_bc`, the
/// largest admitted image and RAM, with its statement: a one-instruction public program
/// of `2^n_bc` rows or a committed key, with advice up to [`PRICED_ADVICE_BYTES`] on an
/// advised row. A public row admits every trace exponent of the catalogue; a committed
/// row joins the static table only up to the size law's largest trace.
struct Verifier {
    preprocessing: VerifierPreprocessing<ZkBits>,
    statement: Statement,
}

impl Verifier {
    fn new(mode: CarryMode, configuration: Configuration, n_bc: usize) -> Result<Self, String> {
        let advised = mode == CarryMode::Advised;
        let program_mode = match mode {
            CarryMode::Public | CarryMode::BitzPublic => ProgramMode::Public,
            CarryMode::Committed | CarryMode::Advised | CarryMode::BitzCommitted => {
                ProgramMode::Committed
            }
        };
        let memory_layout = MemoryLayout::try_new(&MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: if advised { PRICED_ADVICE_BYTES } else { 0 },
            stack_size: 0,
            heap_size: 8 << CHUNK_LOG_RAM_MAX,
            program_size: Some(8),
        })
        .map_err(|e| format!("memory layout: {e:?}"))?;
        let lowest = memory_layout.get_lowest_address();
        let statement = Statement {
            continuation: None,
            device: JoltDevice {
                memory_layout,
                ..JoltDevice::default()
            },
        };
        let public = program_mode == ProgramMode::Public;
        let fixture = Admission::fixture::<ZkBits>(configuration, program_mode);
        let mut fields = fixture.selected_row().fields().clone();
        if advised {
            fields.continuation_scope = ContinuationScope::SingleAdvised;
            fields.statement_caps.advice_bytes_max = PRICED_ADVICE_BYTES;
        }
        if public {
            fields.sizes.trace_bits = (1 << (LOG_T_MAX + 1)) - 2;
        }
        let row = RegistrationDescriptor::from_fields_unchecked(fields).encode();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row)
            .map_err(|e| format!("admission: {e:?}"))?;
        let digest = admission.selected_row().digest();
        let profile = configuration.source_profile();
        let halt = decode_instruction(HALT, RAM_START_ADDRESS, false, &profile)
            .map_err(|e| format!("halt: {e:?}"))?;
        let ram = usize::from(CHUNK_LOG_RAM_MAX);
        let layout = Layout::new_with_configuration(
            if public { n_bc } else { 1 },
            ram,
            lowest,
            configuration,
        )
        .map_err(|e| format!("layout: {e:?}"))?;
        let program = Bytecode::preprocess(&[halt], &layout)
            .map_err(|e| format!("bytecode: {e:?}"))
            .and_then(|bytecode| {
                PublicProgram::new(&bytecode, vec![], RAM_START_ADDRESS)
                    .map_err(|e| format!("program: {e:?}"))
            })?;
        let preprocessing = if public {
            VerifierPreprocessing::public(program, (), &admission)
        } else {
            let mut metadata = program.metadata().clone();
            let mut images = (1..=usize::BITS as usize).rev();
            let geometry =
                images.find_map(|m| StaticGeometry::configured(configuration, n_bc, m).ok());
            metadata.geometry = geometry.ok_or("no static geometry")?;
            let slot = StaticSlot {
                convention: None,
                root: [1; 32],
            };
            let key = ProgramKey::new_descriptor(&(), digest, [0; 32], metadata, slot, &admission)
                .map_err(|e| format!("key: {e:?}"))?;
            VerifierPreprocessing::committed(Arc::new(key), (), &admission)
        };
        let preprocessing = preprocessing
            .with_descriptor(digest)
            .map_err(|e| format!("descriptor: {e:?}"))?;
        Ok(Self {
            preprocessing,
            statement,
        })
    }

    /// The fields that the front of `reservations` at `log_T` needs, or `None` when the
    /// row does not admit it.
    fn cells(&self, log_T: u32, reservations: Reservations) -> Option<u64> {
        let t = TraceExponent::try_from(u64::from(log_T)).ok()?;
        let shape = (t, CHUNK_LOG_RAM_MAX);
        let front = Front::new(&self.preprocessing, &self.statement, shape, reservations).ok()?;
        front
            .cells()
            .ok()
            .and_then(|cells| u64::try_from(cells).ok())
    }
}

fn reservations(classes: &[RecordType], capacities: &[u32]) -> Option<Reservations> {
    let entries = classes.iter().zip(capacities).filter(|(_, &c)| c > 0);
    let entries = entries.map(|(&ty, &c)| Reservation::new(ty, c));
    Reservations::new(entries.collect::<Result<Vec<_>, _>>().ok()?).ok()
}

/// The next capacity of a climb from `c`: the least capacity above `c` of the form `2^k`
/// or `2^k + 1`, which is where a capacity's bit length or rounded logarithm grows.
fn next(c: u32) -> Option<u32> {
    match c {
        0..=2 => Some(c + 1),
        _ if c.is_power_of_two() => c.checked_add(1),
        _ => c.checked_next_power_of_two(),
    }
}

/// The fronts that a climb has counted, largest count first, up to [`KEPT`].
type Counted = Vec<(u64, Vec<u32>)>;

/// How many of the largest fronts at each trace exponent the climbs keep for the corner.
const KEPT: usize = 8;

fn keep(counted: &mut Counted, count: u64, capacities: &[u32]) {
    if counted.iter().any(|(_, c)| c == capacities) {
        return;
    }
    let at = counted.partition_point(|(c, _)| *c >= count);
    if at < KEPT {
        counted.insert(at, (count, capacities.to_vec()));
        counted.truncate(KEPT);
    }
}

/// The classes of a climb, those it raises, and whether it keeps only raises that do
/// not lower the count.
type Moves<'a> = (&'a [RecordType], &'a dyn Fn(RecordType) -> bool, bool);

/// Raises the capacities of the classes that `movable` selects from `capacities`: each
/// pass raises each of them in turn to its [`next`] capacity and keeps the change when
/// the row admits the front at `log_T` and, if `monotone`, it needs no fewer fields. The
/// classes grow in step until the row refuses every raise. Every admitted front goes to
/// `counted`. Returns `None` when the row refuses the starting front.
fn climb(
    verifier: &Verifier,
    (classes, movable, monotone): Moves<'_>,
    log_T: u32,
    capacities: &mut [u32],
    counted: &mut Counted,
) -> Option<()> {
    let mut best = verifier.cells(log_T, reservations(classes, capacities)?)?;
    keep(counted, best, capacities);
    let mut changed = true;
    while changed {
        changed = false;
        for (i, _) in classes.iter().enumerate().filter(|(_, &ty)| movable(ty)) {
            let mut raised = capacities.to_vec();
            raised[i] = next(raised[i])?;
            let count = reservations(classes, &raised).and_then(|r| verifier.cells(log_T, r));
            if let Some(count) = count {
                keep(counted, count, &raised);
                if !monotone || count >= best {
                    (best, changed) = (count, true);
                    capacities.copy_from_slice(&raised);
                }
            }
        }
    }
    Some(())
}

/// The largest fronts at `log_T` that the climbs count. The climbs start from no records,
/// from one record in every class, and from each family (the classes of one
/// [`RecordType`] variant) raised alone; since all records share the trace, a front
/// whose records sit in one family can need more fields than one that spreads them.
/// From each start one climb raises every class while the count does not fall and
/// another raises every class while the row admits the front, since the count can fall
/// before it rises again.
fn climbs(verifier: &Verifier, classes: &[RecordType], log_T: u32) -> Counted {
    let family = |ty: &RecordType| std::mem::discriminant(ty);
    let mut families = Vec::new();
    for f in classes.iter().map(family) {
        if !families.contains(&f) {
            families.push(f);
        }
    }
    let mut counted = Counted::new();
    let mut starts = vec![vec![0; classes.len()], vec![1; classes.len()]];
    for f in families {
        let mut capacities = vec![0; classes.len()];
        let alone: Moves<'_> = (classes, &|ty| family(&ty) == f, true);
        if climb(verifier, alone, log_T, &mut capacities, &mut counted).is_some() {
            starts.push(capacities);
        }
    }
    for start in starts {
        for monotone in [true, false] {
            let mut capacities = start.clone();
            let every: Moves<'_> = (classes, &|_| true, monotone);
            let _ = climb(verifier, every, log_T, &mut capacities, &mut counted);
        }
    }
    counted
}

/// The bytecode exponents at which the climbs run: the least, whose bytecode rounds
/// leave the most straddle table rounds beyond them, and two at which a public
/// program's bytecode table stays small. The climbs count thousands of fronts, and each
/// costs time linear in the bytecode, so only the largest fronts they find are counted
/// again at the corner.
const CLIMB_BYTECODE: [usize; 3] = [1, 16, 20];

/// The stack of each worker: the verifier's stages recurse deeper than a spawned
/// thread's default stack allows.
const STACK_BYTES: usize = 256 << 20;

/// Runs `f` on each of `items` over `workers` threads and returns its results in order.
fn each<I: Sync, T: Send>(items: &[I], workers: usize, f: impl Fn(&I) -> T + Sync) -> Vec<T> {
    let f = &f;
    let mut results: Vec<(usize, T)> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .filter_map(|w| {
                let builder = thread::Builder::new().stack_size(STACK_BYTES);
                let spawned = builder.spawn_scoped(scope, move || {
                    let mine = items.iter().enumerate().rev().skip(w).step_by(workers);
                    mine.map(|(i, item)| (i, f(item))).collect::<Vec<_>>()
                });
                spawned.ok()
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });
    results.sort_unstable_by_key(|(i, _)| *i);
    results.into_iter().map(|(_, result)| result).collect()
}

/// The carry of each row of `mode` at `log_Ts`, or `None` at an exponent that the row
/// does not admit: the largest count of the fronts that the [`climbs`] count at each
/// bytecode exponent of [`CLIMB_BYTECODE`], and of the largest of them at the corner `n_bc`.
fn carries(
    mode: CarryMode,
    (log_Ts, n_bc, workers): (&[u32], usize, usize),
) -> Result<Vec<Option<u64>>, String> {
    let configuration = configuration(mode);
    let all = (0..RecordType::COUNT).filter_map(|id| RecordType::from_id(id as u8));
    let classes: Vec<_> = all.filter(|ty| ty.enabled_in(configuration)).collect();
    let classes = &classes[..];
    let mut ends: Vec<Counted> = vec![Counted::new(); log_Ts.len()];
    for n in CLIMB_BYTECODE {
        let verifier = Verifier::new(mode, configuration, n)?;
        let found = each(log_Ts, workers, |&t| climbs(&verifier, classes, t));
        for (ends, found) in ends.iter_mut().zip(found) {
            for (count, capacities) in found {
                keep(ends, count, &capacities);
            }
        }
    }
    let corner = Verifier::new(mode, configuration, n_bc)?;
    let jobs: Vec<_> = log_Ts.iter().copied().zip(&ends).collect();
    let at_corner = each(&jobs, workers, |&(t, ends)| {
        let shapes = ends.iter().filter_map(|(_, c)| reservations(classes, c));
        shapes.filter_map(|r| corner.cells(t, r)).max()
    });
    let counts = ends
        .iter()
        .zip(at_corner)
        .map(|(ends, corner)| ends.iter().map(|(count, _)| *count).chain(corner).max());
    let counts: Vec<_> = counts.collect();
    for (t, count) in log_Ts.iter().zip(&counts) {
        eprintln!("{} t={t}: {count:?}", mode.name());
    }
    Ok(counts)
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut write, mut check, mut n_bc, mut log_Ts) = (false, false, MAX_LOG_K_BYTECODE, None);
    let (mut workers, mut modes) = (4, CarryMode::ALL.to_vec());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--probe" => {
                for n in [1, 12, 16, 20] {
                    for mode in [CarryMode::Public, CarryMode::Committed, CarryMode::BitzPublic] {
                        let v = Verifier::new(mode, configuration(mode), n)?;
                        for t in [6, 16, 22, 28] {
                            let start = std::time::Instant::now();
                            let c = reservations(&[], &[]).and_then(|r| v.cells(t, r));
                            eprintln!("PROBE n={n} {} t={t} {c:?} {:?}", mode.name(), start.elapsed());
                        }
                    }
                }
                return Ok(());
            }
            "--write" => write = true,
            "--check" => check = true,
            "--bytecode" => {
                n_bc = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or("--bytecode N")?
            }
            "--workers" => {
                workers = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or("--workers N")?
            }
            "--mode" => {
                let name = args.next().ok_or("--mode NAME")?;
                modes.retain(|mode| mode.name() == name);
            }
            "--log-t" => {
                let list = args.next().ok_or("--log-t a,b,...")?;
                let parsed: Result<Vec<u32>, _> = list.split(',').map(str::parse).collect();
                log_Ts = Some(parsed.map_err(|e| e.to_string())?);
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let log_Ts = log_Ts.unwrap_or_else(|| (1..=u32::from(LOG_T_MAX)).collect());
    let mut text = String::from("{\n");
    for (index, &mode) in modes.iter().enumerate() {
        let counts = carries(mode, (&log_Ts, n_bc, workers))?;
        let row: Vec<String> = log_Ts
            .iter()
            .zip(counts)
            .filter_map(|(t, c)| Some(format!("[{t}, {}]", c?)))
            .collect();
        eprintln!("{}: {}", mode.name(), row.join(" "));
        let comma = if index + 1 < modes.len() { "," } else { "" };
        let line = writeln!(text, "  \"{}\": [{}]{comma}", mode.name(), row.join(", "));
        line.map_err(|e| e.to_string())?;
    }
    text += "}\n";
    if write {
        fs::write(CARRIES, &text).map_err(|e| e.to_string())?;
    } else if check {
        let current = fs::read_to_string(CARRIES).map_err(|e| e.to_string())?;
        if current != text {
            return Err(format!(
                "{CARRIES} differs from the count; rerun with --write"
            ));
        }
    } else {
        print!("{text}");
    }
    Ok(())
}
