//! `spartan.outer` declaration, arena layout, and device execution on the batch engine.
//!
//! Supports both `BindOrder::RowsFirst` (packed 64-row lookup rounds 0..6, decoded
//! cycle rounds 0..2, fused ping-pong banks, single-CTA tail) and `BindOrder::BitsLate`
//! (streaming cycle-first rounds followed by `[3][64]` row rounds in the tail kernel).

use std::ops::RangeInclusive;
use std::ptr;

use binary_jolt_transcript::schedule::{EndState, Run, Schedule, Values};
use jolt_field::{Zero, F128};

use super::decl::{
    BatchDecl, BindOrder, EvalDecl, Expr, MemberDecl, PhaseDecl, PhaseKind, Strategy, SummandKind,
};
use super::error::EngineError;
use super::ffi::{
    ops, FusedRoundArgs, OuterBitsLateArgs, OuterDecodeArgs, OuterRowArgs, TailArgs, TailMember,
    ABSENT, FUSED_WRITE_OUT, FUSED_ZERO_HIGH, MAX_ENGINE_MEMBERS, MAX_TAIL_ROUNDS, ROW_VARS,
    SINK_AT_ONE, SINK_CLAIM_KNOWN, SINK_FINISH_ROUND, SINK_GRUEN_CUBIC, SINK_GRUEN_FIRST,
    SINK_GRUEN_RESIDENT_ZERO, SINK_RESET_WIRE, TAIL_PRESENT,
};
use super::plan::{
    compute_tail_start, grid_blocks, split_point_layout, suffix_fields, suffix_windows,
    LoweredSchedule,
};
use super::runner::{BatchSession, CoreStorage, EngineMetrics};
use crate::device::{DeviceTable, ProofContext, RegionLease, Shape, TableId};

const LANE_ROWS: usize = 1 << ROW_VARS;
const OUTER_OUTPUTS: usize = 3;

/// Builds the [`BatchDecl`] for `spartan.outer` at `log_t` cycles under `bind_order`.
pub fn spartan_outer_decl(log_t: usize, bind_order: BindOrder) -> BatchDecl {
    let expr = Expr::mul(
        Expr::eq_point(0, "tau"),
        Expr::add(
            Expr::mul(Expr::table(0, "az"), Expr::table(1, "bz")),
            Expr::table(2, "cz"),
        ),
    );
    let phases = match bind_order {
        BindOrder::RowsFirst => vec![
            PhaseDecl {
                name: "rows",
                rounds: ROW_VARS,
                degree: 3,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::SpartanOuter,
                    decoded_rounds: 0,
                },
                strategy: Strategy::OuterPackedRows,
                expr: expr.clone(),
            },
            PhaseDecl {
                name: "cycles",
                rounds: log_t,
                degree: 3,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::SpartanOuter,
                    decoded_rounds: log_t.min(2),
                },
                strategy: Strategy::FusedBank,
                expr,
            },
        ],
        BindOrder::BitsLate => vec![
            PhaseDecl {
                name: "cycles",
                rounds: log_t,
                degree: 3,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::SpartanOuter,
                    decoded_rounds: 0,
                },
                strategy: Strategy::OuterBitsLate,
                expr: expr.clone(),
            },
            PhaseDecl {
                name: "rows",
                rounds: ROW_VARS,
                degree: 3,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::SpartanOuter,
                    decoded_rounds: 0,
                },
                strategy: Strategy::FusedBank,
                expr,
            },
        ],
    };
    BatchDecl {
        name: "spartan.outer",
        members: vec![MemberDecl {
            name: "spartan.outer",
            offset: 0,
            bind_order,
            phases,
            eval: EvalDecl {
                name: "outer_lanes",
                count: OUTER_OUTPUTS,
                requires_operand_claims: false,
                adds_io_extra: false,
            },
            initial_claim_known: true,
        }],
    }
}

/// Arena regions reserved for one `spartan.outer` batch execution on the engine.
#[derive(Clone, Copy, Debug)]
pub struct OuterShape {
    pub core: CoreStorage,
    pub tau: TableId<F128>,
    pub cycle_point_eq: TableId<F128>,
    pub cycle_suffix_eq: TableId<F128>,
    pub row_suffix_eq: Option<TableId<F128>>,
    pub bank_a: [TableId<F128>; 3],
    pub bank_b: [TableId<F128>; 3],
    pub log_t: usize,
    pub bind_order: BindOrder,
}

impl OuterShape {
    /// Declares all engine working regions for `spartan.outer` inside `shape`.
    pub fn declare(
        shape: &mut Shape,
        lowered: &LoweredSchedule,
        log_t: usize,
        bind_order: BindOrder,
        live: RangeInclusive<u32>,
    ) -> Result<Self, EngineError> {
        if log_t == 0 || log_t > 28 {
            return Err(EngineError::Shape("spartan.outer log_t out of range"));
        }
        let cycles = 1usize << log_t;
        let core = CoreStorage::declare(shape, lowered, live.clone())?;
        let tau = shape.table(ROW_VARS + log_t, live.clone())?;
        let (_, _, point_eq_len) = split_point_layout(log_t, false);
        let cycle_point_eq = shape.table(point_eq_len, live.clone())?;
        let cycle_suffix_eq = shape.table(suffix_fields(log_t).max(2), live.clone())?;
        let row_suffix_eq = match bind_order {
            BindOrder::RowsFirst => None,
            BindOrder::BitsLate => Some(shape.table(suffix_fields(ROW_VARS), live.clone())?),
        };
        let (a_len, b_len) = match bind_order {
            BindOrder::RowsFirst => ((cycles / 2).max(2), (cycles / 4).max(2)),
            BindOrder::BitsLate => {
                let a = cycles
                    .checked_mul(LANE_ROWS)
                    .ok_or(EngineError::Shape("BitsLate bank_a size overflow"))?;
                let b = (cycles / 2)
                    .checked_mul(LANE_ROWS)
                    .ok_or(EngineError::Shape("BitsLate bank_b size overflow"))?
                    .max(LANE_ROWS);
                (a, b)
            }
        };
        let bank_a = [
            shape.table(a_len, live.clone())?,
            shape.table(a_len, live.clone())?,
            shape.table(a_len, live.clone())?,
        ];
        let bank_b = [
            shape.table(b_len, live.clone())?,
            shape.table(b_len, live.clone())?,
            shape.table(b_len, live)?,
        ];
        Ok(Self {
            core,
            tau,
            cycle_point_eq,
            cycle_suffix_eq,
            row_suffix_eq,
            bank_a,
            bank_b,
            log_t,
            bind_order,
        })
    }
}

/// Device-resident witness inputs for `spartan.outer`.
pub struct OuterInputs<'a> {
    /// Packed lane words (`2 * active_cycles` u64s for resident mode, `3 * active_cycles` u64s otherwise).
    pub words: &'a DeviceTable<F128>,
    /// Per-cycle flag bytes (`active_cycles` bytes packed in `DeviceTable<F128>`).
    pub flags: &'a DeviceTable<F128>,
    /// Optional sorted irregular row patches (`193 * patch_count` `F128`s).
    pub patches: Option<&'a DeviceTable<F128>>,
    /// Number of irregular row patches in `patches`.
    pub patch_count: usize,
    /// True when `words` uses the 2-word resident layout (`A`, `B`, with `C = A & B`).
    pub resident_words: bool,
    /// Power-of-two active cycle prefix (`logical.min(4)..=logical`).
    pub active_cycles: usize,
    /// Equality point `tau` of length `6 + log_t` (`[rows, cycles]` for `RowsFirst`,
    /// `[cycles, rows]` for `BitsLate`).
    pub tau: &'a [F128],
    /// Enables the 1-accumulator checked round-0 fast path when `resident_words && patch_count == 0`.
    pub resident_zero_round0: bool,
}

/// Runs `spartan.outer` on the declaration-driven batch engine and returns the transcript
/// [`Run`] receipt plus execution telemetry.
pub fn run_spartan_outer(
    ctx: &ProofContext,
    shape: &OuterShape,
    schedule: &Schedule,
    start: &EndState,
    values: &Values,
    inputs: &OuterInputs<'_>,
) -> Result<(Run, EngineMetrics), EngineError> {
    let log_t = shape.log_t;
    let logical_cycles = 1usize << log_t;
    if inputs.tau.len() != ROW_VARS + log_t {
        return Err(EngineError::Shape("spartan.outer tau length mismatch"));
    }
    if !inputs.active_cycles.is_power_of_two()
        || inputs.active_cycles < logical_cycles.min(4)
        || inputs.active_cycles > logical_cycles
    {
        return Err(EngineError::Shape("invalid spartan.outer active_cycles"));
    }
    if inputs.patch_count > 0 && inputs.patches.is_none() {
        return Err(EngineError::Shape("missing patches buffer for patch_count"));
    }

    let decl = spartan_outer_decl(log_t, shape.bind_order);
    let lowered = LoweredSchedule::lower(schedule, &decl)?;
    let mut session = BatchSession::start(ctx, shape.core, &decl, &lowered, start, values)?;

    let tau_dev = DeviceTable::from_host(ctx, shape.tau, inputs.tau)?;
    let (_, _, point_eq_len) = split_point_layout(log_t, false);
    let cycle_point_eq = ctx.reserve(shape.cycle_point_eq, point_eq_len)?;
    let cycle_suffix_eq = ctx.reserve(shape.cycle_suffix_eq, suffix_fields(log_t).max(2))?;

    let (a_len, b_len) = match shape.bind_order {
        BindOrder::RowsFirst => ((logical_cycles / 2).max(2), (logical_cycles / 4).max(2)),
        BindOrder::BitsLate => (
            logical_cycles * LANE_ROWS,
            ((logical_cycles / 2) * LANE_ROWS).max(LANE_ROWS),
        ),
    };
    let bank_a = [
        ctx.reserve(shape.bank_a[0], a_len)?,
        ctx.reserve(shape.bank_a[1], a_len)?,
        ctx.reserve(shape.bank_a[2], a_len)?,
    ];
    let bank_b = [
        ctx.reserve(shape.bank_b[0], b_len)?,
        ctx.reserve(shape.bank_b[1], b_len)?,
        ctx.reserve(shape.bank_b[2], b_len)?,
    ];

    session.run_prefix()?;

    match shape.bind_order {
        BindOrder::RowsFirst => run_rows_first(
            session,
            &decl,
            inputs,
            &tau_dev,
            &cycle_point_eq,
            &cycle_suffix_eq,
            &bank_a,
            &bank_b,
            log_t,
        ),
        BindOrder::BitsLate => {
            let row_eq_id = shape
                .row_suffix_eq
                .ok_or(EngineError::Shape("missing BitsLate row suffix eq table"))?;
            let row_suffix_eq = ctx.reserve(row_eq_id, suffix_fields(ROW_VARS))?;
            run_bits_late(
                session,
                &decl,
                inputs,
                &tau_dev,
                &cycle_suffix_eq,
                &row_suffix_eq,
                &bank_a,
                &bank_b,
                log_t,
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit RowsFirst device buffers"
)]
fn run_rows_first(
    mut session: BatchSession<'_>,
    decl: &BatchDecl,
    inputs: &OuterInputs<'_>,
    tau_dev: &DeviceTable<F128>,
    cycle_point_eq: &DeviceTable<F128>,
    cycle_suffix_eq: &DeviceTable<F128>,
    bank_a: &[DeviceTable<F128>; 3],
    bank_b: &[DeviceTable<F128>; 3],
    log_t: usize,
) -> Result<(Run, EngineMetrics), EngineError> {
    let total = ROW_VARS + log_t;
    let active_log_t = inputs.active_cycles.ilog2() as usize;
    let decoded = log_t.min(2);
    let tail_start = compute_tail_start(
        decl,
        session.lowered(),
        &[ROW_VARS + decoded],
        &[ROW_VARS + log_t],
    );
    let tail_rounds = total.saturating_sub(tail_start);

    // Build cycle point eq for row rounds (tau[6..6+log_t]) and suffix eq for cycle rounds.
    let (pt_lo_bits, _, _) = split_point_layout(log_t, false);
    session.build_eq(
        Some((tau_dev, ROW_VARS)),
        None,
        cycle_point_eq,
        log_t as u32,
        pt_lo_bits,
        0,
        None,
    )?;
    session.build_eq(
        Some((tau_dev, ROW_VARS)),
        None,
        cycle_suffix_eq,
        log_t as u32,
        0,
        1,
        None,
    )?;

    let mut bound_row_slots = [ABSENT; ROW_VARS];
    let patches_ptr = inputs.patches.map_or(ptr::null(), DeviceTable::device);
    let mut row_leases: Vec<&RegionLease> = vec![
        &inputs.words.lease,
        &inputs.flags.lease,
        &tau_dev.lease,
        &cycle_point_eq.lease,
    ];
    if let Some(p) = inputs.patches {
        row_leases.push(&p.lease);
    }

    // 1. Packed row rounds 0..6.
    let regular_blocks = tiled_blocks(inputs.active_cycles as u64, pt_lo_bits);
    let patch_blocks = if inputs.patch_count == 0 {
        0
    } else {
        grid_blocks(inputs.patch_count as u64).min(256)
    };
    let row_total_blocks = regular_blocks + patch_blocks;
    for r in 0..ROW_VARS {
        let mut bound5 = [ABSENT; ROW_VARS - 1];
        bound5[..r].copy_from_slice(&bound_row_slots[..r]);
        let resident_zero = r == 0
            && inputs.resident_zero_round0
            && inputs.resident_words
            && inputs.patch_count == 0;
        let need_at_one = !resident_zero && inputs.tau[r] == F128::zero();
        let mode = if resident_zero {
            SINK_GRUEN_RESIDENT_ZERO
        } else {
            SINK_GRUEN_CUBIC
        };
        let mut flags = SINK_RESET_WIRE | SINK_FINISH_ROUND;
        if r == 0 {
            flags |= SINK_GRUEN_FIRST | SINK_CLAIM_KNOWN;
        }
        if need_at_one {
            flags |= SINK_AT_ONE;
        }
        let sink = session.make_sink(tau_dev.device(), 0, r, r, 3, mode, flags, row_total_blocks);
        let args = OuterRowArgs {
            words: inputs.words.device(),
            flags: inputs.flags.device(),
            patches: patches_ptr,
            cycle_eq: cycle_point_eq.device(),
            eq_lo_offset: 0,
            eq_hi_offset: 1u64 << pt_lo_bits,
            cycles: inputs.active_cycles as u64,
            patch_count: inputs.patch_count as u64,
            eq_lo_bits: pt_lo_bits,
            round: r as u32,
            regular_blocks,
            patch_blocks,
            resident_words: u32::from(inputs.resident_words),
            bound_slots: bound5,
            sink,
        };
        session.submit("bje_outer_rows", &row_leases, |stream| {
            // SAFETY: row_leases + core leases cover all device buffers in args.
            unsafe { ops::bje_outer_rows(&raw const args, stream) }
        })?;
        let plan = session.lowered().rounds[r].clone();
        session.run_round_grinds(&plan)?;
        bound_row_slots[r] = plan
            .challenge_slot
            .ok_or(EngineError::Shape("missing row challenge slot"))?;
    }

    // 2. Decoded cycle rounds 0..decoded.
    let cycle_windows = suffix_windows(log_t);
    let bank_a_mut = [
        bank_a[0].device_mut(),
        bank_a[1].device_mut(),
        bank_a[2].device_mut(),
    ];
    let mut decode_leases: Vec<&RegionLease> = vec![
        &inputs.words.lease,
        &inputs.flags.lease,
        &tau_dev.lease,
        &cycle_suffix_eq.lease,
        &bank_a[0].lease,
        &bank_a[1].lease,
        &bank_a[2].lease,
    ];
    if let Some(p) = inputs.patches {
        decode_leases.push(&p.lease);
    }
    for (c, &win) in cycle_windows.iter().enumerate().take(decoded) {
        let batch_round = ROW_VARS + c;
        let pairs = (inputs.active_cycles as u64) >> (c + 1);
        let write_bank = c + 1 == decoded;
        let out_ptrs = if write_bank {
            bank_a_mut
        } else {
            [ptr::null_mut(); 3]
        };
        let blocks = tiled_blocks(pairs, win.lo_bits);
        let mut flags = SINK_RESET_WIRE | SINK_FINISH_ROUND;
        if inputs.tau[batch_round] == F128::zero() {
            flags |= SINK_AT_ONE;
        }
        let sink = session.make_sink(
            tau_dev.device(),
            0,
            batch_round,
            batch_round,
            3,
            SINK_GRUEN_CUBIC,
            flags,
            blocks,
        );
        let challenge_slot = if c == 0 {
            ABSENT
        } else {
            session.lowered().rounds[ROW_VARS]
                .challenge_slot
                .ok_or(EngineError::Shape("missing cycle 0 challenge slot"))?
        };
        let args = OuterDecodeArgs {
            words: inputs.words.device(),
            flags: inputs.flags.device(),
            patches: patches_ptr,
            eq: cycle_suffix_eq.device(),
            out: out_ptrs,
            eq_lo_offset: win.lo_offset,
            eq_hi_offset: win.hi_offset,
            cycles: inputs.active_cycles as u64,
            patch_count: inputs.patch_count as u64,
            pairs,
            eq_lo_bits: win.lo_bits,
            cycle_round: c as u32,
            challenge_slot,
            resident_words: u32::from(inputs.resident_words),
            bound_slots: bound_row_slots,
            sink,
        };
        session.submit("bje_outer_decode", &decode_leases, |stream| {
            // SAFETY: decode_leases + core leases cover all device buffers in args.
            unsafe { ops::bje_outer_decode(&raw const args, stream) }
        })?;
        let plan = session.lowered().rounds[batch_round].clone();
        session.run_round_grinds(&plan)?;
    }

    // 3. Fused ping-pong bank rounds from `ROW_VARS + decoded` up to `tail_start`.
    let mut active_in_a = true;
    let fused_leases: [&RegionLease; 8] = [
        &tau_dev.lease,
        &cycle_suffix_eq.lease,
        &bank_a[0].lease,
        &bank_a[1].lease,
        &bank_a[2].lease,
        &bank_b[0].lease,
        &bank_b[1].lease,
        &bank_b[2].lease,
    ];
    for batch_round in (ROW_VARS + decoded)..tail_start {
        let c = batch_round - ROW_VARS;
        let zero_high = c >= active_log_t;
        let pairs = if zero_high {
            1
        } else {
            1u64 << (active_log_t - 1 - c)
        };
        let win = cycle_windows[c];
        let blocks = if zero_high { 1 } else { grid_blocks(pairs) };
        let mut sink_flags = SINK_RESET_WIRE | SINK_FINISH_ROUND;
        if inputs.tau[batch_round] == F128::zero() {
            sink_flags |= SINK_AT_ONE;
        }
        let sink = session.make_sink(
            tau_dev.device(),
            0,
            batch_round,
            batch_round,
            3,
            SINK_GRUEN_CUBIC,
            sink_flags,
            blocks,
        );
        let (from_bank, to_bank) = if active_in_a {
            (bank_a, bank_b)
        } else {
            (bank_b, bank_a)
        };
        let challenge_slot = session.lowered().rounds[batch_round - 1]
            .challenge_slot
            .ok_or(EngineError::Shape("missing previous cycle challenge slot"))?;
        let args = FusedRoundArgs {
            from: [
                from_bank[0].device(),
                from_bank[1].device(),
                from_bank[2].device(),
                ptr::null(),
            ],
            to: [
                to_bank[0].device_mut(),
                to_bank[1].device_mut(),
                to_bank[2].device_mut(),
                ptr::null_mut(),
            ],
            eq: cycle_suffix_eq.device(),
            lo_offset: win.lo_offset,
            hi_offset: win.hi_offset,
            pairs,
            lo_bits: win.lo_bits,
            summand: SummandKind::SpartanOuter as u32,
            challenge_slot,
            flags: FUSED_WRITE_OUT | if zero_high { FUSED_ZERO_HIGH } else { 0 },
            sink,
        };
        session.run_fused_round(&args, &fused_leases)?;
        let plan = session.lowered().rounds[batch_round].clone();
        session.run_round_grinds(&plan)?;
        active_in_a = !active_in_a;
    }

    // 4. Universal single-CTA tail + terminal bind + post ops.
    let mut tm = empty_tail_member();
    tm.bank_a = [
        bank_a[0].device_mut(),
        bank_a[1].device_mut(),
        bank_a[2].device_mut(),
        ptr::null_mut(),
    ];
    tm.bank_b = [
        bank_b[0].device_mut(),
        bank_b[1].device_mut(),
        bank_b[2].device_mut(),
        ptr::null_mut(),
    ];
    tm.tau = tau_dev.device();
    tm.eq = cycle_suffix_eq.device();
    for step in 0..tail_rounds {
        let c = (tail_start + step) - ROW_VARS;
        let win = cycle_windows[c];
        tm.lo_offsets[step] = win.lo_offset;
        tm.hi_offsets[step] = win.hi_offset;
        tm.lo_bits[step] = win.lo_bits;
    }
    tm.pairs = if tail_rounds == 0 {
        1
    } else {
        let c0 = tail_start - ROW_VARS;
        if c0 >= active_log_t {
            1
        } else {
            1u32 << (active_log_t - 1 - c0)
        }
    };
    tm.cols = 3;
    tm.summand = SummandKind::SpartanOuter as u32;
    tm.active_in_a = u32::from(active_in_a);
    tm.first_local_round = tail_start as u32;
    tm.active_log_t = (ROW_VARS + active_log_t) as u32;
    tm.terminal_out_slot = session.lowered().contiguous_output_slot(0, OUTER_OUTPUTS)?;
    tm.terminal_lanes = OUTER_OUTPUTS as u32;
    tm.terminal_first_col = 0;
    tm.needs_entry_bind = u32::from(tail_rounds > 0);
    tm.flags = TAIL_PRESENT;

    launch_outer_tail(&mut session, &tm, tail_start, tail_rounds, &fused_leases)?;
    session.finish(tail_rounds)
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit BitsLate device buffers"
)]
fn run_bits_late(
    mut session: BatchSession<'_>,
    decl: &BatchDecl,
    inputs: &OuterInputs<'_>,
    tau_dev: &DeviceTable<F128>,
    cycle_suffix_eq: &DeviceTable<F128>,
    row_suffix_eq: &DeviceTable<F128>,
    bank_a: &[DeviceTable<F128>; 3],
    bank_b: &[DeviceTable<F128>; 3],
    log_t: usize,
) -> Result<(Run, EngineMetrics), EngineError> {
    let total = log_t + ROW_VARS;
    let tail_start = compute_tail_start(decl, session.lowered(), &[log_t], &[total]);
    let tail_rounds = total.saturating_sub(tail_start);

    // Under BitsLate, tau = [cycles (log_t), rows (6)].
    session.build_eq(
        Some((tau_dev, 0)),
        None,
        cycle_suffix_eq,
        log_t as u32,
        0,
        1,
        None,
    )?;
    session.build_eq(
        Some((tau_dev, log_t)),
        None,
        row_suffix_eq,
        ROW_VARS as u32,
        0,
        1,
        None,
    )?;

    let cycle_windows = suffix_windows(log_t);
    let row_windows = suffix_windows(ROW_VARS);
    let patches_ptr = inputs.patches.map_or(ptr::null(), DeviceTable::device);
    let tau_rows_ptr = tau_dev
        .device()
        .wrapping_byte_add(log_t * std::mem::size_of::<F128>());

    let mut bl_leases: Vec<&RegionLease> = vec![
        &inputs.words.lease,
        &inputs.flags.lease,
        &tau_dev.lease,
        &cycle_suffix_eq.lease,
        &bank_a[0].lease,
        &bank_a[1].lease,
        &bank_a[2].lease,
        &bank_b[0].lease,
        &bank_b[1].lease,
        &bank_b[2].lease,
    ];
    if let Some(p) = inputs.patches {
        bl_leases.push(&p.lease);
    }

    // 1. Cycle rounds 0..log_t over `[3][64 * cur_cycles]` banks.
    let mut active_in_a = true;
    for (c, &win) in cycle_windows.iter().enumerate().take(log_t) {
        let pairs = 1u64 << (log_t - 1 - c);
        let blocks = grid_blocks(pairs * LANE_ROWS as u64);
        let mut flags = SINK_RESET_WIRE | SINK_FINISH_ROUND;
        if c == 0 {
            flags |= SINK_GRUEN_FIRST | SINK_CLAIM_KNOWN;
        }
        if inputs.tau[c] == F128::zero() {
            flags |= SINK_AT_ONE;
        }
        let sink = session.make_sink(
            tau_dev.device(),
            0,
            c,
            c,
            3,
            SINK_GRUEN_CUBIC,
            flags,
            blocks,
        );
        let (mode, from_ptrs, to_ptrs, challenge_slot) = if c == 0 {
            (
                0u32,
                [ptr::null(); 3],
                [
                    bank_a[0].device_mut(),
                    bank_a[1].device_mut(),
                    bank_a[2].device_mut(),
                ],
                ABSENT,
            )
        } else {
            let (src, dst) = if active_in_a {
                (bank_a, bank_b)
            } else {
                (bank_b, bank_a)
            };
            let prev_slot =
                session.lowered().rounds[c - 1]
                    .challenge_slot
                    .ok_or(EngineError::Shape(
                        "missing previous BitsLate challenge slot",
                    ))?;
            (
                1u32,
                [src[0].device(), src[1].device(), src[2].device()],
                [
                    dst[0].device_mut(),
                    dst[1].device_mut(),
                    dst[2].device_mut(),
                ],
                prev_slot,
            )
        };
        let args = OuterBitsLateArgs {
            words: inputs.words.device(),
            flags: inputs.flags.device(),
            patches: patches_ptr,
            from: from_ptrs,
            to: to_ptrs,
            eq: cycle_suffix_eq.device(),
            tau_rows: tau_rows_ptr,
            eq_lo_offset: win.lo_offset,
            eq_hi_offset: win.hi_offset,
            cycles: inputs.active_cycles as u64,
            patch_count: inputs.patch_count as u64,
            pairs,
            eq_lo_bits: win.lo_bits,
            mode,
            challenge_slot,
            resident_words: u32::from(inputs.resident_words),
            sink,
        };
        session.submit("bje_outer_bits_late", &bl_leases, |stream| {
            // SAFETY: bl_leases + core leases cover all device buffers in args.
            unsafe { ops::bje_outer_bits_late(&raw const args, stream) }
        })?;
        let plan = session.lowered().rounds[c].clone();
        session.run_round_grinds(&plan)?;
        if c > 0 {
            active_in_a = !active_in_a;
        }
    }

    // 2. Final cycle bind (mode 2) reduces `[3][2 * 64]` to `[3][64]` in the opposite bank.
    let (src_last, dst_last) = if active_in_a {
        (bank_a, bank_b)
    } else {
        (bank_b, bank_a)
    };
    let last_cycle_slot = session.lowered().rounds[log_t - 1]
        .challenge_slot
        .ok_or(EngineError::Shape("missing final cycle challenge slot"))?;
    let bind_sink = session.make_sink(tau_dev.device(), 0, log_t - 1, log_t - 1, 3, 0, 0, 1);
    let bind_args = OuterBitsLateArgs {
        words: ptr::null(),
        flags: ptr::null(),
        patches: ptr::null(),
        from: [
            src_last[0].device(),
            src_last[1].device(),
            src_last[2].device(),
        ],
        to: [
            dst_last[0].device_mut(),
            dst_last[1].device_mut(),
            dst_last[2].device_mut(),
        ],
        eq: ptr::null(),
        tau_rows: ptr::null(),
        eq_lo_offset: 0,
        eq_hi_offset: 0,
        cycles: 0,
        patch_count: 0,
        pairs: 1,
        eq_lo_bits: 0,
        mode: 2,
        challenge_slot: last_cycle_slot,
        resident_words: 0,
        sink: bind_sink,
    };
    session.submit("bje_outer_bits_late_bind", &bl_leases, |stream| {
        // SAFETY: bl_leases + core leases cover src_last, dst_last, and core buffers.
        unsafe { ops::bje_outer_bits_late(&raw const bind_args, stream) }
    })?;
    active_in_a = !active_in_a;

    // 3. Any row rounds prior to `tail_start` (only if a positive grind sits inside rows).
    let row_leases: [&RegionLease; 8] = [
        &tau_dev.lease,
        &row_suffix_eq.lease,
        &bank_a[0].lease,
        &bank_a[1].lease,
        &bank_a[2].lease,
        &bank_b[0].lease,
        &bank_b[1].lease,
        &bank_b[2].lease,
    ];
    let mut needs_entry_bind = false;
    for batch_round in log_t..tail_start {
        let r = batch_round - log_t;
        let pairs = 1u64 << (ROW_VARS - 1 - r);
        let win = row_windows[r];
        let mut sink_flags = SINK_RESET_WIRE | SINK_FINISH_ROUND;
        if inputs.tau[batch_round] == F128::zero() {
            sink_flags |= SINK_AT_ONE;
        }
        let sink = session.make_sink(
            tau_dev.device(),
            0,
            batch_round,
            batch_round,
            3,
            SINK_GRUEN_CUBIC,
            sink_flags,
            1,
        );
        let (from_bank, to_bank) = if active_in_a {
            (bank_a, bank_b)
        } else {
            (bank_b, bank_a)
        };
        let (challenge_slot, fused_flags) = if needs_entry_bind {
            let slot = session.lowered().rounds[batch_round - 1]
                .challenge_slot
                .ok_or(EngineError::Shape("missing row challenge slot"))?;
            (slot, FUSED_WRITE_OUT)
        } else {
            (ABSENT, 0)
        };
        let args = FusedRoundArgs {
            from: [
                from_bank[0].device(),
                from_bank[1].device(),
                from_bank[2].device(),
                ptr::null(),
            ],
            to: [
                to_bank[0].device_mut(),
                to_bank[1].device_mut(),
                to_bank[2].device_mut(),
                ptr::null_mut(),
            ],
            eq: row_suffix_eq.device(),
            lo_offset: win.lo_offset,
            hi_offset: win.hi_offset,
            pairs,
            lo_bits: win.lo_bits,
            summand: SummandKind::SpartanOuter as u32,
            challenge_slot,
            flags: fused_flags,
            sink,
        };
        session.run_fused_round(&args, &row_leases)?;
        let plan = session.lowered().rounds[batch_round].clone();
        session.run_round_grinds(&plan)?;
        if needs_entry_bind {
            active_in_a = !active_in_a;
        }
        needs_entry_bind = true;
    }

    // 4. Remaining row rounds + terminal bind + post ops in `bje_tail_run`.
    let mut tm = empty_tail_member();
    tm.bank_a = [
        bank_a[0].device_mut(),
        bank_a[1].device_mut(),
        bank_a[2].device_mut(),
        ptr::null_mut(),
    ];
    tm.bank_b = [
        bank_b[0].device_mut(),
        bank_b[1].device_mut(),
        bank_b[2].device_mut(),
        ptr::null_mut(),
    ];
    tm.tau = tau_dev.device();
    tm.eq = row_suffix_eq.device();
    for step in 0..tail_rounds {
        let r = (tail_start + step) - log_t;
        let win = row_windows[r];
        tm.lo_offsets[step] = win.lo_offset;
        tm.hi_offsets[step] = win.hi_offset;
        tm.lo_bits[step] = win.lo_bits;
    }
    tm.pairs = if tail_rounds == 0 {
        1
    } else {
        1u32 << (ROW_VARS - 1 - (tail_start - log_t))
    };
    tm.cols = 3;
    tm.summand = SummandKind::SpartanOuter as u32;
    tm.active_in_a = u32::from(active_in_a);
    tm.first_local_round = tail_start as u32;
    tm.active_log_t = total as u32;
    tm.terminal_out_slot = session.lowered().contiguous_output_slot(0, OUTER_OUTPUTS)?;
    tm.terminal_lanes = OUTER_OUTPUTS as u32;
    tm.terminal_first_col = 0;
    tm.needs_entry_bind = u32::from(needs_entry_bind && tail_rounds > 0);
    tm.flags = TAIL_PRESENT;

    launch_outer_tail(&mut session, &tm, tail_start, tail_rounds, &row_leases)?;
    session.finish(tail_rounds)
}

fn launch_outer_tail(
    session: &mut BatchSession<'_>,
    member0: &TailMember,
    tail_start: usize,
    tail_rounds: usize,
    extra_leases: &[&RegionLease],
) -> Result<(), EngineError> {
    let total = session.lowered().rounds.len();
    let final_challenge_slot = session.lowered().rounds[total - 1]
        .challenge_slot
        .unwrap_or(ABSENT);
    let mut round_op_begin = [0u32; MAX_TAIL_ROUNDS];
    let mut round_op_end = [0u32; MAX_TAIL_ROUNDS];
    let mut round_joint_degree = [0u32; MAX_TAIL_ROUNDS];
    let mut round_prev_challenge = [ABSENT; MAX_TAIL_ROUNDS];
    for step in 0..tail_rounds {
        let br = tail_start + step;
        let plan = &session.lowered().rounds[br];
        round_op_begin[step] = plan.op_begin;
        round_op_end[step] = plan.op_end;
        round_joint_degree[step] = u32::from(plan.joint_degree);
        round_prev_challenge[step] = br
            .checked_sub(1)
            .and_then(|p| session.lowered().rounds[p].challenge_slot)
            .unwrap_or(ABSENT);
    }
    let post_begin = session.lowered().post_begin;
    let inline_post = session.lowered().post_grinds.is_empty();
    let post_end = if inline_post {
        session.lowered().commands.len() as u32
    } else {
        post_begin
    };
    let tail_args = TailArgs {
        ops: session.ops_ptr(),
        data: session.data_ptr(),
        state: session.state_ptr(),
        members: [*member0, empty_tail_member(), empty_tail_member()],
        round_op_begin,
        round_op_end,
        round_joint_degree,
        round_prev_challenge,
        start_batch_round: tail_start as u32,
        num_tail_rounds: tail_rounds as u32,
        final_challenge_slot,
        post_op_begin: post_begin,
        post_op_end: post_end,
        reserved: 0,
    };
    let _ = MAX_ENGINE_MEMBERS;
    session.run_tail(&tail_args, extra_leases)?;
    if !inline_post {
        session.run_post()?;
    }
    Ok(())
}

pub(crate) fn empty_tail_member() -> TailMember {
    TailMember {
        bank_a: [ptr::null_mut(); 4],
        bank_b: [ptr::null_mut(); 4],
        tau: ptr::null(),
        eq: ptr::null(),
        terminal_extra: ptr::null(),
        lo_offsets: [0; MAX_TAIL_ROUNDS],
        hi_offsets: [0; MAX_TAIL_ROUNDS],
        lo_bits: [0; MAX_TAIL_ROUNDS],
        pairs: 0,
        cols: 0,
        summand: 0,
        active_in_a: 0,
        first_local_round: 0,
        active_log_t: 0,
        terminal_out_slot: ABSENT,
        terminal_lanes: 0,
        terminal_first_col: 0,
        needs_entry_bind: 0,
        flags: 0,
        terminal_challenge_slot: ABSENT,
    }
}

fn tiled_blocks(work: u64, lo_bits: u32) -> u32 {
    let base = grid_blocks(work);
    let lo_size = 1u64 << lo_bits;
    if lo_bits >= 8 && (work & (lo_size - 1)) == 0 {
        let tiles = (work >> lo_bits).max(1) as u32;
        base.min(tiles).max(1)
    } else {
        base
    }
}
