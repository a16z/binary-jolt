//! Single-kernel bisecting probes for the Phase P2 batch engine (`eq`, `fold`,
//! `bind+round`) used by `tests/engine_spike.rs` to localize GPU mismatches per
//! kernel family against pure-Rust references.

use std::ops::Range;
use std::ptr;

use jolt_field::{One, Zero, F128};

use super::decl::SummandKind;
use super::error::EngineError;
use super::ffi::{
    ops, BatchState, EqJob, FusedRoundArgs, MemberState, RamAddrFoldArgs, RawF128, RoundSink,
    ABSENT, FUSED_WRITE_OUT, MAX_POINT_BITS, SINK_AT_ONE, SINK_CLAIM_KNOWN, SINK_GRUEN_CUBIC,
    SINK_GRUEN_FIRST, SINK_RESET_WIRE,
};
use super::plan::{from_limbs, grid_blocks, suffix_fields, to_limbs};
use super::runner::ENGINE_PARTIALS_FIELDS;
use crate::device::{Device, DeviceTable, Shape};

fn raw_f128(v: F128) -> RawF128 {
    let (lo, hi) = to_limbs(v);
    RawF128 { lo, hi }
}

fn from_raw_f128(v: RawF128) -> F128 {
    from_limbs(v.lo, v.hi)
}

/// Runs `bje_eq_build` mode 0 (split point table + optional protected weight `pw_out`)
/// and reads back both outputs.
pub fn bisect_eq_split(
    point: &[F128],
    lo_bits: u32,
    ranges: &[Range<u64>],
    gamma: F128,
) -> Result<(Vec<F128>, F128), EngineError> {
    let bits = point.len();
    if bits == 0 || bits > MAX_POINT_BITS || (lo_bits as usize) > bits {
        return Err(EngineError::Shape("bisect_eq_split invalid dimensions"));
    }
    let out_len = (1usize << lo_bits) + (1usize << (bits - lo_bits as usize));
    let mut shape = Shape::new(1, 1, Vec::new());
    let coords_id = shape.table::<F128>(bits, 0..=0)?;
    let out_id = shape.table::<F128>(out_len, 0..=0)?;
    let ranges_id = shape.table::<F128>(ranges.len().max(1), 0..=0)?;
    let gamma_id = shape.table::<F128>(1, 0..=0)?;
    let pw_id = shape.table::<F128>(1, 0..=0)?;

    let dev = Device::new(0, &shape)?;
    let ctx = dev.begin()?;
    let coords_dev = DeviceTable::from_host(&ctx, coords_id, point)?;
    let out_dev = ctx.reserve(out_id, out_len)?;
    let host_ranges: Vec<F128> = if ranges.is_empty() {
        vec![F128::zero()]
    } else {
        ranges.iter().map(|r| from_limbs(r.start, r.end)).collect()
    };
    let ranges_dev = DeviceTable::from_host(&ctx, ranges_id, &host_ranges)?;
    let gamma_dev = DeviceTable::from_host(&ctx, gamma_id, &[gamma])?;
    let pw_dev = ctx.reserve(pw_id, 1)?;

    let job = EqJob {
        coords: coords_dev.device(),
        out: out_dev.device_mut(),
        ranges: ranges_dev.device(),
        gamma: gamma_dev.device(),
        pw_out: pw_dev.device_mut(),
        bits: bits as u32,
        lo_bits,
        mode: 0,
        indirect: 0,
        range_count: ranges.len() as u32,
        reserved: 0,
        draw_slots: [0; MAX_POINT_BITS],
    };
    let leases = [
        &coords_dev.lease,
        &out_dev.lease,
        &ranges_dev.lease,
        &gamma_dev.lease,
        &pw_dev.lease,
    ];
    ctx.launch_leases("bje_eq_build(split)", leases.iter().copied(), |stream| {
        // SAFETY: leases cover coords, out, ranges, gamma, and pw_out.
        unsafe { ops::bje_eq_build(&raw const job, stream) }
    })?;
    let out_host = out_dev.to_host_prefix(out_len)?;
    let pw_host = pw_dev.to_host_prefix(1)?;
    Ok((out_host, pw_host[0]))
}

/// Runs `bje_eq_build` mode 1 (concatenated suffix equality windows) and reads back the table.
pub fn bisect_eq_suffix(point: &[F128]) -> Result<Vec<F128>, EngineError> {
    let bits = point.len();
    if bits == 0 || bits > MAX_POINT_BITS {
        return Err(EngineError::Shape("bisect_eq_suffix invalid bits"));
    }
    let out_len = suffix_fields(bits).max(2);
    let mut shape = Shape::new(1, 1, Vec::new());
    let coords_id = shape.table::<F128>(bits, 0..=0)?;
    let out_id = shape.table::<F128>(out_len, 0..=0)?;

    let dev = Device::new(0, &shape)?;
    let ctx = dev.begin()?;
    let coords_dev = DeviceTable::from_host(&ctx, coords_id, point)?;
    let out_dev = ctx.reserve(out_id, out_len)?;

    let job = EqJob {
        coords: coords_dev.device(),
        out: out_dev.device_mut(),
        ranges: ptr::null(),
        gamma: ptr::null(),
        pw_out: ptr::null_mut(),
        bits: bits as u32,
        lo_bits: 0,
        mode: 1,
        indirect: 0,
        range_count: 0,
        reserved: 0,
        draw_slots: [0; MAX_POINT_BITS],
    };
    let leases = [&coords_dev.lease, &out_dev.lease];
    ctx.launch_leases("bje_eq_build(suffix)", leases.iter().copied(), |stream| {
        // SAFETY: leases cover coords and out.
        unsafe { ops::bje_eq_build(&raw const job, stream) }
    })?;
    Ok(out_dev.to_host_prefix(out_len)?)
}

/// Runs `bje_ram_addr_fold` (1-step or 2-step checkpoint fold) and reads back the folded table.
pub fn bisect_ram_addr_fold(
    checkpoints: &[F128],
    slices: usize,
    cur_width: u32,
    phase_stride: u32,
    r0: F128,
    r1: F128,
    steps: u32,
) -> Result<Vec<F128>, EngineError> {
    let total = slices * (phase_stride as usize);
    if checkpoints.len() != total || (steps != 1 && steps != 2) {
        return Err(EngineError::Shape("bisect_ram_addr_fold invalid shape"));
    }
    let mut shape = Shape::new(1, 1, Vec::new());
    let cp_id = shape.table::<F128>(total, 0..=0)?;
    let data_id = shape.table::<F128>(4, 0..=0)?;

    let dev = Device::new(0, &shape)?;
    let ctx = dev.begin()?;
    let cp_dev = DeviceTable::from_host(&ctx, cp_id, checkpoints)?;
    let data_dev = DeviceTable::from_host(&ctx, data_id, &[F128::zero(), r0, r1, F128::zero()])?;

    let args = RamAddrFoldArgs {
        checkpoints: cp_dev.device_mut(),
        data: data_dev.device(),
        slices: slices as u64,
        cur_width,
        phase_stride,
        r0_slot: 1,
        r1_slot: 2,
        steps,
    };
    let leases = [&cp_dev.lease, &data_dev.lease];
    ctx.launch_leases("bje_ram_addr_fold", leases.iter().copied(), |stream| {
        // SAFETY: leases cover checkpoints and data.
        unsafe { ops::bje_ram_addr_fold(&raw const args, stream) }
    })?;
    Ok(cp_dev.to_host_prefix(total)?)
}

/// Runs one `bje_round_fused` launch (optional bind + summand evaluation + `grid_xor_cta`
/// + `RoundSink` Gruen cubic reconstruction) and returns `(bound_banks, [c0, c1, c2, c3])`.
#[expect(
    clippy::too_many_arguments,
    reason = "isolated single-round kernel probe"
)]
pub fn bisect_fused_round(
    summand: SummandKind,
    from: &[Vec<F128>],
    eq_lo: &[F128],
    eq_hi: &[F128],
    lo_bits: u32,
    tau: F128,
    initial_claim: F128,
    challenge: Option<F128>,
    at_one: bool,
) -> Result<(Vec<Vec<F128>>, [F128; 4]), EngineError> {
    let cols = match summand {
        SummandKind::SpartanOuter => 3,
        SummandKind::PairQuad => 2,
        SummandKind::PairedReg => {
            return Err(EngineError::Shape(
                "bisect_fused_round supports cubic summands only",
            ));
        }
    };
    if from.len() != cols || from[0].is_empty() {
        return Err(EngineError::Shape("bisect_fused_round column mismatch"));
    }
    let in_len = from[0].len();
    let pairs = if challenge.is_some() {
        in_len / 4
    } else {
        in_len / 2
    };
    let out_len = 2 * pairs;
    if pairs == 0 || from.iter().any(|c| c.len() != in_len) {
        return Err(EngineError::Shape("bisect_fused_round invalid pair length"));
    }

    let mut eq_host = Vec::with_capacity(eq_lo.len() + eq_hi.len());
    eq_host.extend_from_slice(eq_lo);
    eq_host.extend_from_slice(eq_hi);

    let mut shape = Shape::new(1, 1, Vec::new());
    let mut from_ids = Vec::with_capacity(cols);
    let mut to_ids = Vec::with_capacity(cols);
    for _ in 0..cols {
        from_ids.push(shape.table::<F128>(in_len, 0..=0)?);
        to_ids.push(shape.table::<F128>(out_len, 0..=0)?);
    }
    let eq_id = shape.table::<F128>(eq_host.len(), 0..=0)?;
    let tau_id = shape.table::<F128>(1, 0..=0)?;
    let data_id = shape.table::<F128>(4, 0..=0)?;
    let state_id = shape.table::<BatchState>(1, 0..=0)?;
    let partials_id = shape.table::<F128>(ENGINE_PARTIALS_FIELDS, 0..=0)?;

    let dev = Device::new(0, &shape)?;
    let ctx = dev.begin()?;
    let mut from_devs = Vec::with_capacity(cols);
    let mut to_devs = Vec::with_capacity(cols);
    for k in 0..cols {
        from_devs.push(DeviceTable::from_host(&ctx, from_ids[k], &from[k])?);
        to_devs.push(ctx.reserve(to_ids[k], out_len)?);
    }
    let eq_dev = DeviceTable::from_host(&ctx, eq_id, &eq_host)?;
    let tau_dev = DeviceTable::from_host(&ctx, tau_id, &[tau])?;
    let host_data = [
        F128::zero(),
        F128::one(),
        challenge.unwrap_or(F128::zero()),
        F128::zero(),
    ];
    let data_dev = DeviceTable::from_host(&ctx, data_id, &host_data)?;
    let init_state = BatchState {
        members: [
            MemberState {
                scalar: raw_f128(F128::one()),
                claim: raw_f128(initial_claim),
                initial_claim: raw_f128(initial_claim),
                weight: raw_f128(F128::one()),
                coeff_slot: 1,
                offset: 0,
                end: 1,
                gruen_start: 0,
                flags: 2,
                ..MemberState::default()
            },
            MemberState::default(),
            MemberState::default(),
        ],
        member_count: 1,
        ..BatchState::default()
    };
    let state_dev = DeviceTable::from_host(&ctx, state_id, &[init_state])?;
    let partials_dev = ctx.reserve(partials_id, ENGINE_PARTIALS_FIELDS)?;

    let mut from_ptrs = [ptr::null(); 4];
    let mut to_ptrs = [ptr::null_mut(); 4];
    for k in 0..cols {
        from_ptrs[k] = from_devs[k].device();
        to_ptrs[k] = to_devs[k].device_mut();
    }
    let blocks = grid_blocks(pairs as u64);
    let mut sink_flags = SINK_RESET_WIRE | SINK_GRUEN_FIRST | SINK_CLAIM_KNOWN;
    if at_one || tau == F128::zero() {
        sink_flags |= SINK_AT_ONE;
    }
    let sink = RoundSink {
        ops: ptr::null(),
        data: data_dev.device_mut(),
        state: state_dev.device_mut(),
        partials: partials_dev.device_mut(),
        tau: tau_dev.device(),
        member_idx: 0,
        local_round: 0,
        batch_round: 0,
        joint_degree: 3,
        member_degree: 3,
        prev_challenge_slot: ABSENT,
        op_begin: 0,
        op_end: 0,
        mode: SINK_GRUEN_CUBIC,
        flags: sink_flags,
        blocks,
        reserved: 0,
    };
    let args = FusedRoundArgs {
        from: from_ptrs,
        to: to_ptrs,
        eq: eq_dev.device(),
        lo_offset: 0,
        hi_offset: eq_lo.len() as u64,
        pairs: pairs as u64,
        lo_bits,
        summand: summand as u32,
        challenge_slot: if challenge.is_some() { 2 } else { ABSENT },
        flags: FUSED_WRITE_OUT,
        sink,
    };

    let mut leases = vec![
        &eq_dev.lease,
        &tau_dev.lease,
        &data_dev.lease,
        &state_dev.lease,
        &partials_dev.lease,
    ];
    for k in 0..cols {
        leases.push(&from_devs[k].lease);
        leases.push(&to_devs[k].lease);
    }
    ctx.launch_leases("bje_round_fused", leases.iter().copied(), |stream| {
        // SAFETY: leases cover every device table referenced in args and sink.
        unsafe { ops::bje_round_fused(&raw const args, stream) }
    })?;
    let mut out_banks = Vec::with_capacity(cols);
    for dev_t in &to_devs {
        out_banks.push(dev_t.to_host_prefix(out_len)?);
    }
    let end_state = state_dev.to_host_prefix(1)?;
    let poly = [
        from_raw_f128(end_state[0].members[0].prev_poly[0]),
        from_raw_f128(end_state[0].members[0].prev_poly[1]),
        from_raw_f128(end_state[0].members[0].prev_poly[2]),
        from_raw_f128(end_state[0].members[0].prev_poly[3]),
    ];
    Ok((out_banks, poly))
}
