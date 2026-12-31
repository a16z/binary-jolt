use std::error::Error;

use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_transcript::schedule::{Op, Schedule, ValueRange};

use super::*;
use crate::device::schedule::ram::{point_fields, point_lo_bits, suffix_fields, suffix_windows};
use crate::device::schedule::SchedulePlan;
use crate::device::Device;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);
const FAULT_CODE: u128 = (4 << 64) | 8;

struct Leases<'a>(Vec<&'a DeviceTable<F128>>);

impl Slots<&DeviceTable<F128>> for Leases<'_> {
    fn index(&self) -> usize {
        7
    }

    fn op(&self) -> Op {
        Op::Squeeze {
            into: ValueRange { start: 0, len: 1 },
        }
    }

    fn draw(&self, _: usize) -> Result<*const c_void, Failure> {
        Err(Failure::UnsetValue)
    }

    fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        self.0
            .iter()
            .any(|input| ptr::eq(*input, table))
            .then(|| table.device())
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (Handle, Handle) {
        (ptr::null_mut(), ptr::null_mut())
    }
}

fn prepare<'a>(
    layout: &AddressLayout,
    ctx: &ProofContext,
    [cycle, suffix, registers, reg_eq]: [TableId<F128>; 4],
    point: &[F128],
    tables: AddressTables<'a>,
) -> Result<FoldedAddress<'a>, Box<dyn Error>> {
    let bits = point.len();
    let constants: Vec<_> = (0..=bits)
        .map(|i| F128::from_raw((i + 3) as u128))
        .collect();
    let fields = suffix_fields(bits)?;
    let cycle_eq = ctx.reserve(suffix, fields)?;
    let register_eq = ctx.reserve(reg_eq, point_fields(bits) + fields)?;
    let points = ReadPoints {
        cycle: &DeviceTable::from_host(ctx, cycle, point)?,
        cycle_eq: &cycle_eq,
        registers: &DeviceTable::from_host(ctx, registers, &constants)?,
        register_eq: &register_eq,
        output: None,
    };
    let read = layout.prepare(ctx, points, tables)?;
    let check = |actual: &[F128], point: &[F128], low| {
        let (lo, hi) = point.split_at(low);
        assert_eq!(actual, [eq_table(lo, None), eq_table(hi, None)].concat());
    };
    check(
        &read.work[Work::CycleEq as usize].to_host()?,
        point,
        bits / 2,
    );
    let cycle = cycle_eq.to_host()?;
    let registers = register_eq.to_host()?;
    let (full, suffix) = registers.split_at(point_fields(bits));
    assert_eq!(cycle.len(), fields);
    assert_eq!(suffix.len(), fields);
    check(full, &constants[1..], point_lo_bits(bits));
    for (round, [lo, low, hi, high]) in suffix_windows(bits).into_iter().enumerate() {
        let end = hi + (1 << high);
        check(&cycle[lo..end], &point[round + 1..], low);
        check(&suffix[lo..end], &constants[round + 2..], low);
    }
    Ok(read)
}

struct ScanOptions {
    native: bool,
    cache: [usize; 3],
    cycle: F128,
}

impl ScanOptions {
    fn raw(t: usize) -> Self {
        Self {
            native: true,
            cache: [t / 4; 3],
            cycle: ZERO,
        }
    }
}

fn with_scan_case<const LOG_T: usize, const BITS: usize>(
    seeds: &[(u64, u64)],
    indices: &[u64],
    stores: &[bool],
    old: &[u64],
    delta: &[u64],
    options: ScanOptions,
    check: impl FnOnce(
        &ProofContext,
        &FoldedAddress<'_>,
        &DeviceTable<u64>,
        &DeviceTable<F128>,
        &dyn Fn(usize) -> Result<usize, ScheduleError>,
    ) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let t = 1usize << LOG_T;
    let mut shape = Shape::new(LOG_T as u32, 1, Vec::new());
    let layout = AddressLayout::declare(&mut shape, LOG_T, BITS, 0..=0)?;
    let [trace_id, initial_id, ranges_id, gamma_id, lift_id, inc_id, fault_id, point_id] =
        [t / 2, seeds.len(), 1, 1, 64, t, 1, BITS].map(|len| shape.table(len, 0..=0));
    let [old_id, raw_id] = [t; 2].map(|len| shape.table(len, 0..=0));
    let compact_id = shape.table(t / 2, 0..=0)?;
    let [w0_id, w1_id, binc_id] = options.cache.map(|len| shape.table(len, 0..=0));
    let suffix = suffix_fields(LOG_T)?;
    let [a, b, c, d] =
        [LOG_T, suffix, LOG_T + 1, point_fields(LOG_T) + suffix].map(|len| shape.table(len, 0..=0));
    let points = [a?, b?, c?, d?];
    let ctx = Device::new(0, &shape)?.begin()?;
    let old_table = DeviceTable::from_host(&ctx, old_id?, old)?;
    let delta_table = DeviceTable::from_host(&ctx, raw_id?, delta)?;
    let fault = DeviceTable::from_host(&ctx, fault_id?, &[ZERO])?;
    let [first, second, changes] = options.cache;
    let w0 = ctx.reserve(w0_id?, first)?;
    let w1 = ctx.reserve(w1_id?, second)?;
    let binc = ctx.reserve(binc_id?, changes)?;
    let mut weights = [ZERO; 64];
    weights[0] = ONE;
    let trace = RamTrace::upload(&ctx, trace_id?, indices, stores, BITS, LOG_T)?;
    let initial = RamInitial::upload(&ctx, initial_id?, seeds, BITS)?;
    let ranges = RamRanges::upload(&ctx, ranges_id?, &[], BITS)?;
    let gamma = DeviceTable::from_host(&ctx, gamma_id?, &[ZERO])?;
    let lifted: Vec<_> = delta
        .iter()
        .map(|&d| F128::from_raw(u128::from(d & 1)))
        .collect();
    let inc = DeviceTable::from_host(&ctx, inc_id?, &lifted)?;
    let lift = DeviceTable::from_host(&ctx, lift_id?, &weights)?;
    let tables = AddressTables {
        expanded: None,
        trace: &trace,
        initial: &initial,
        ranges: &ranges,
        gamma: &gamma,
        inc: &inc,
        lift: &lift,
        ports: None,
        compact_weights: &ctx.reserve(compact_id, t / 2)?,
        phase_scratch: [&w0, &w1, &binc],
    };
    let mut read = prepare(&layout, &ctx, points, &[options.cycle; LOG_T], tables)?;
    if options.native {
        read.native = Some([old_table.ordered_fields(), delta_table.ordered_fields()]);
    }
    let cells = &read.work[Work::Checkpoints as usize];
    ctx.write_host(cells, &vec![ZERO; cells.len()])?;
    let point: [F128; BITS] = std::array::from_fn(|i| F128::from_raw((i + 3) as u128));
    let draws = DeviceTable::from_host(&ctx, point_id?, &point)?;
    let launch = |round: usize| -> Result<usize, ScheduleError> {
        let mut prior = [ptr::null(); MAX_POINT_BITS];
        for (k, slot) in prior.iter_mut().take(round).enumerate() {
            *slot = draws.device().wrapping_byte_add(16 * k);
        }
        let leases = Leases(read.inputs().collect());
        let DeviceRound::Scan {
            phase_start,
            phase_width,
            bit,
            pack_bits,
            recent,
            ..
        } = device_round(round, BITS, LOG_T, false, read.plan.blocks() >= 3)
            .ok_or_else(table_shape)?
        else {
            return Err(table_shape());
        };
        let scan = read
            .address_scan(
                &leases,
                prior,
                phase_start,
                phase_width,
                bit,
                (pack_bits - 1) as u32,
                recent,
                fault.device_mut(),
            )
            .map_err(|e| ScheduleError::at(7, e))?;
        let shards = scan.scan.controls.shards;
        let inputs: Vec<_> = read.inputs().chain([&fault, &draws]).collect();
        ctx.launch("RAM history", inputs.iter().copied(), |stream| {
            // SAFETY: the scan includes its bound draws, counters and all input leases.
            unsafe { scan.enqueue(stream) }
        })?;
        Ok(shards as usize)
    };
    check(&ctx, &read, &old_table, &fault, &launch)
}

fn packed_history_at_cache_boundaries() -> Result<(), Box<dyn Error>> {
    // 64 stores, two single reads and one compact idle read per 4096-cycle chunk.
    for cache in [[32, 35, 64], [32, 35, 63], [32, 34, 64]] {
        packed_history::<9, 18>(10, 32, true, cache, false)?;
    }
    packed_history::<9, 18>(10, 32, true, [32, 35, 64], true)?;
    packed_history::<8, 2>(0, 32, false, [32, 35, 64], false)?;
    packed_history::<8, 3>(0, 32, false, [32, 35, 64], false)?;
    packed_history::<13, 4>(0, 32, true, [32, 36, 64], false)?;
    packed_history::<13, 4>(0, 32, false, [32, 36, 64], false)?;
    // The first and last changes to A cancel across a 4096-row checkpoint.
    packed_history::<13, 18>(10, 4128, true, [4128, 35, 4160], false)?;
    packed_history::<13, 23>(20, 4128, true, [4128, 35, 4160], true)
}

fn packed_history<const LOG_T: usize, const BITS: usize>(
    phase: usize,
    run: usize,
    native: bool,
    cache: [usize; 3],
    cancel: bool,
) -> Result<(), Box<dyn Error>> {
    let t = 1usize << LOG_T;
    let (a, b) = (1u64 << phase, 2u64 << phase);
    let mut indices = vec![0; t];
    let end = run + 32;
    indices[..run].fill(a);
    indices[run..end].fill(b);
    indices[end..end + 2].copy_from_slice(&[a, b]);
    let mut stores = vec![false; t];
    stores[..end].fill(true);
    let mut delta = vec![0; t];
    for j in [0, run - 1, run] {
        delta[j] = 1;
    }
    delta[end - 1] = u64::from(cancel);
    let mut old = vec![0; t];
    old[0] = 2;
    old[1..run].fill(3);
    old[run + 1..end].fill(1);
    old[end] = 2;
    old[end + 1] = u64::from(!cancel);

    // Only bit zero is lifted. Both factors have the same bound low address.
    // Larger packs use ternary digits 0/1 for a diagonal and 2 for a cross term.
    let cycle = F128::from_raw(2);
    let draws: Vec<_> = (0..BITS).map(|i| F128::from_raw((i + 3) as u128)).collect();
    let weights_at = |bound: usize| {
        let prefix = draws[..bound].iter().fold(ONE, |z, &x| z * (ONE + x));
        eq_table(&[cycle; LOG_T], Some(prefix * prefix))
    };
    let weights = weights_at(phase);
    let (slots, bb, ab, idle_b) = match BITS {
        2 => (9usize, 2, 7, 5),
        4 => (81, 3, 8, 6),
        _ => (27, 3, 8, 6),
    };
    let mut expected = vec![ZERO; slots];
    expected[1] = weights[1..run].iter().copied().sum();
    expected[bb] = weights[run + 1..end].iter().copied().sum();
    if !cancel {
        expected[ab] = weights[end];
        expected[bb] += weights[end + 1];
        expected[idle_b] = weights[end + 2..].iter().copied().sum();
    }
    assert_ne!(expected[1], ZERO);
    with_scan_case::<LOG_T, BITS>(
        &[(a, 2)],
        &indices,
        &stores,
        &old,
        &delta,
        ScanOptions {
            native,
            cache,
            cycle,
        },
        |_, read, _, fault, launch| {
            let moments = |round| -> Result<Vec<F128>, Box<dyn Error>> {
                let shards = launch(round)?;
                let stride = slots.next_multiple_of(PARTIAL_STRIDE);
                let partials = &read.work[Work::Partials as usize];
                let rows = partials.to_host_prefix(shards * stride)?;
                Ok((0..slots)
                    .map(|i| rows.chunks_exact(stride).map(|row| row[i]).sum())
                    .collect())
            };
            if phase != 0 {
                let _ = launch(0)?;
            }
            if phase == 20 {
                // A and B have different high groups but both project to corner zero.
                let mut grouped = [ZERO; 27];
                grouped[0] = weights_at(10)
                    .into_iter()
                    .zip(&old)
                    .filter_map(|(w, word)| (word & 1 != 0).then_some(w))
                    .sum();
                assert_eq!(moments(10)?, grouped);
            }
            assert_eq!(moments(phase)?, expected);
            assert_eq!(fault.to_host()?, [ZERO]);
            if phase != 0 && phase + 3 < BITS {
                let e = eq_table(&draws[phase..phase + 3], None);
                let mut folded = [ZERO; 27];
                folded[0] = expected[1] * e[1] * e[1]
                    + expected[bb] * e[2] * e[2]
                    + expected[ab] * e[1] * e[2]
                    + expected[idle_b] * e[0] * e[2];
                assert_eq!(moments(phase + 3)?, folded);
            }
            Ok(())
        },
    )
}

// keep: (e) a flipped high bit or nonzero-lane cross-warp old word must fault before any address bind
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
fn native_chronological_old_words_precede_any_address_bind() -> Result<(), Box<dyn Error>> {
    native_history::<18, 12>(&[(0, 1), (1, 2), (1024, 5), (1025, 9)])?;
    native_history::<13, 11>(&[(0, 1), (1, 2), (1024, 5), (1025, 9)])?;
    warp_conflict_nonzero_lane()?;
    packed_history_at_cache_boundaries()
}

fn native_history<const LOG_T: usize, const BITS: usize>(
    seeds: &[(u64, u64)],
) -> Result<(), Box<dyn Error>> {
    let t = 1 << LOG_T;
    let mut state: Vec<_> = seeds.iter().map(|&(_, word)| word).collect();
    let (mut old, mut delta, mut indices, mut stores) =
        (vec![0u64; t], vec![0u64; t], vec![0; t], vec![false; t]);
    for j in 0..t {
        let lane = if j >= t - 1025 { 2 + j % 2 } else { j % 2 };
        indices[j] = seeds[lane].0;
        old[j] = state[lane];
        stores[j] = j.is_multiple_of(3) && j + 96 < t;
        if stores[j] && !j.is_multiple_of(11) {
            delta[j] = (j as u64).rotate_left(39);
        }
        state[lane] ^= delta[j];
    }
    with_scan_case::<LOG_T, BITS>(
        seeds,
        &indices,
        &stores,
        &old,
        &delta,
        ScanOptions::raw(t),
        |ctx, read, old_table, fault, launch| {
            let _ = launch(0)?;
            assert_eq!(fault.to_host()?, [ZERO]);
            let cells = &read.work[Work::Checkpoints as usize];
            for j in [31, 32, 511, 512, 4095, 4096, t - 1] {
                ctx.write_host(fault, &[ZERO])?;
                ctx.write_host_at(old_table, j, &[old[j] ^ (1 << 63)])?;
                let _ = launch(0)?;
                let _ = launch(3)?;
                assert_eq!(cells.to_host()?[0], ONE);
                assert_eq!(fault.to_host()?[0].to_raw(), FAULT_CODE, "cycle {j}");
                ctx.write_host_at(old_table, j, &[old[j]])?;
            }
            ctx.write_host(fault, &[ZERO])?;
            let _ = launch(0)?;
            assert_eq!(fault.to_host()?, [ZERO]);
            Ok(())
        },
    )
}

/// Warp 0 lane 0 writes word 2; warp 1 lane 0 touches word 3 (no conflict) while warp 1 lane 1
/// reads word 2 (conflict in a nonzero lane only). All lanes must vote in `__any_sync`.
fn warp_conflict_nonzero_lane() -> Result<(), Box<dyn Error>> {
    const LOG_T: usize = 8;
    const BITS: usize = 12;
    let t = 1usize << LOG_T;
    let seeds = [(2u64, 0x11u64), (3u64, 0x22u64)];
    let (mut indices, mut stores, mut delta, mut old) = (
        vec![3u64; t],
        vec![true; t],
        vec![0u64; t],
        vec![0x22u64; t],
    );
    indices[0] = 2;
    old[0] = 0x11;
    delta[0] = 0x100;
    indices[33] = 2;
    stores[33] = false;
    old[33] = 0x11 ^ 0x100;
    with_scan_case::<LOG_T, BITS>(
        &seeds,
        &indices,
        &stores,
        &old,
        &delta,
        ScanOptions::raw(t),
        |ctx, _, old_table, fault, launch| {
            let _ = launch(0)?;
            assert_eq!(fault.to_host()?, [ZERO]);
            let schedule = Schedule::builder(0, 0, 0)
                .build(None)
                .map_err(|e| ScheduleError::at(e.op_index, e.kind))?;
            let plan = SchedulePlan::new(&mut Shape::new(LOG_T as u32, 1, Vec::new()), schedule)?;
            for bad in [old[33] ^ (1 << 63), old[33] ^ 1, 0x11] {
                ctx.write_host(fault, &[ZERO])?;
                ctx.write_host_at(old_table, 33, &[bad])?;
                let _ = launch(0)?;
                let status = fault.to_host()?;
                assert_eq!(status[0].to_raw(), FAULT_CODE);
                assert!(matches!(
                    plan.receipt(&status),
                    Err(ScheduleError::Op {
                        op_index: 7,
                        kind: Failure::Sink
                    })
                ));
            }
            ctx.write_host(fault, &[ZERO])?;
            ctx.write_host_at(old_table, 33, &[old[33]])?;
            let _ = launch(0)?;
            assert_eq!(fault.to_host()?, [ZERO]);
            Ok(())
        },
    )
}
