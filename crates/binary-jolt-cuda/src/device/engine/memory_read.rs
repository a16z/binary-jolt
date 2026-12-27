//! `memory.read` (`registers_read_checking` + `ram_read_checking` + optional `ram_output_check`)
//! declaration, arena layout, and device execution on the batch engine.

use std::ops::{Range, RangeInclusive};
use std::ptr;

use binary_jolt_transcript::schedule::{EndState, Run, Schedule, Values};
use jolt_field::{Zero, F128};

use super::decl::{
    BatchDecl, BindOrder, EvalDecl, Expr, MemberDecl, PhaseDecl, PhaseKind, PointRef, Strategy,
    SummandKind, TableRef,
};
use super::error::EngineError;
use super::ffi::{
    ops, FusedRoundArgs, RamAddrCheckpointsArgs, RamAddrFoldArgs, RamAddrInitArgs,
    RamAddrRadixArgs, RamAddrScanArgs, RamCycleDecodeArgs, RamCyclePrepareArgs,
    RamOutputDecodeArgs, RamOutputIoArgs, RegCheckpointsArgs, RegClaimsArgs, RegDecodeArgs,
    RegScanArgs, TailArgs, ABSENT, FUSED_WRITE_OUT, MAX_ENGINE_MEMBERS, MAX_POINT_BITS,
    MAX_REG_BITS, MAX_TAIL_ROUNDS, SINK_AT_ONE, SINK_CLAIM_KNOWN, SINK_DEG2_CACHED,
    SINK_DEG2_DIRECT, SINK_DEG2_PACKED, SINK_FINISH_ROUND, SINK_GRUEN_CUBIC, SINK_GRUEN_FIRST,
    SINK_RESET_WIRE, TAIL_PRESENT,
};
use super::outer::empty_tail_member;
use super::plan::{
    compute_tail_start, from_limbs, grid_blocks, split_point_layout, suffix_fields, suffix_windows,
    LoweredSchedule,
};
use super::runner::{BatchSession, CoreStorage, EngineMetrics};
use crate::device::{DeviceTable, ProofContext, RegionLease, Shape, TableId};

const MAX_PROT_RANGES: usize = 8;
const MAX_RAM_PHASE_BITS: usize = 6;
const MAX_RAM_PHASE_WIDTH: usize = 1 << MAX_RAM_PHASE_BITS;
const MAX_RAM_SLICES: usize = 4096;
const MAX_RADIX_BLOCKS: usize = 256;
const RAM_CYCLE_CHUNK: usize = 4096;

/// Builds the [`BatchDecl`] for `memory.read` (`registers_read_checking`, `ram_read_checking`,
/// and optional `ram_output_check`).
pub fn memory_read_decl(
    log_t: usize,
    reg_bits: usize,
    ram_bits: usize,
    has_output: bool,
    has_protection: bool,
) -> BatchDecl {
    let reg_offset = ram_bits.saturating_sub(reg_bits);
    let reg_cycle_expr = Expr::mul(
        Expr::eq_point(0, "r_cycle"),
        Expr::mul(Expr::table(0, "reg_ra"), Expr::table(1, "reg_val")),
    );
    let ram_cycle_expr = Expr::mul(
        Expr::eq_point(0, "r_cycle"),
        Expr::mul(Expr::table(2, "ram_ra"), Expr::table(3, "ram_val")),
    );
    let mut members = vec![
        MemberDecl {
            name: "registers_read_checking",
            offset: reg_offset,
            bind_order: BindOrder::RowsFirst,
            phases: vec![
                PhaseDecl {
                    name: "reg_address",
                    rounds: reg_bits,
                    degree: 2,
                    kind: PhaseKind::AddressScan,
                    strategy: Strategy::RegistersAddressScan,
                    expr: Expr::ReadChecking {
                        selector: TableRef {
                            id: 0,
                            name: "reg_ra",
                        },
                        value: TableRef {
                            id: 1,
                            name: "reg_val",
                        },
                        cycle_point: PointRef {
                            id: 0,
                            name: "r_cycle",
                        },
                        has_protection: false,
                    },
                },
                PhaseDecl {
                    name: "reg_cycle",
                    rounds: log_t,
                    degree: 3,
                    kind: PhaseKind::Gruen {
                        summand: SummandKind::PairQuad,
                        decoded_rounds: log_t.min(2),
                    },
                    strategy: Strategy::RegistersCycleDecode,
                    expr: reg_cycle_expr,
                },
            ],
            eval: EvalDecl {
                name: "registers_read",
                count: 4,
                requires_operand_claims: true,
                adds_io_extra: false,
            },
            initial_claim_known: false,
        },
        MemberDecl {
            name: "ram_read_checking",
            offset: 0,
            bind_order: BindOrder::RowsFirst,
            phases: vec![
                PhaseDecl {
                    name: "ram_address",
                    rounds: ram_bits,
                    degree: 2,
                    kind: PhaseKind::AddressScan,
                    strategy: Strategy::RamAddressScan,
                    expr: Expr::ReadChecking {
                        selector: TableRef {
                            id: 2,
                            name: "ram_ra",
                        },
                        value: TableRef {
                            id: 3,
                            name: "ram_val",
                        },
                        cycle_point: PointRef {
                            id: 0,
                            name: "r_cycle",
                        },
                        has_protection,
                    },
                },
                PhaseDecl {
                    name: "ram_cycle",
                    rounds: log_t,
                    degree: 3,
                    kind: PhaseKind::Gruen {
                        summand: SummandKind::PairQuad,
                        decoded_rounds: log_t.min(2),
                    },
                    strategy: Strategy::RamCycleDecode,
                    expr: ram_cycle_expr,
                },
            ],
            eval: EvalDecl {
                name: "ram_read",
                count: 2,
                requires_operand_claims: false,
                adds_io_extra: false,
            },
            initial_claim_known: false,
        },
    ];
    if has_output {
        let out_expr = Expr::mul(
            Expr::eq_point(1, "tau_output"),
            Expr::mul(Expr::table(4, "io_mask"), Expr::table(5, "ram_diff")),
        );
        members.push(MemberDecl {
            name: "ram_output_check",
            offset: 0,
            bind_order: BindOrder::RowsFirst,
            phases: vec![PhaseDecl {
                name: "ram_output",
                rounds: ram_bits,
                degree: 3,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::PairQuad,
                    decoded_rounds: ram_bits.min(2),
                },
                strategy: Strategy::RamOutputDecode,
                expr: out_expr,
            }],
            eval: EvalDecl {
                name: "ram_output",
                count: 1,
                requires_operand_claims: false,
                adds_io_extra: true,
            },
            initial_claim_known: true,
        });
    }
    BatchDecl {
        name: "memory.read",
        members,
    }
}

/// Optional `ram_output_check` inputs for [`run_memory_read`].
pub struct RamOutputInputs<'a> {
    /// Final RAM words (`2^ram_bits` u64s packed 2 per `F128`).
    pub final_words: &'a DeviceTable<F128>,
    /// Public I/O words for `window` (`window.len()` u64s packed 2 per `F128`).
    pub io: &'a DeviceTable<F128>,
    /// Word address range `[start, end)` of the public I/O window.
    pub window: Range<u64>,
    /// Equality point `tau` of length `ram_bits`.
    pub tau: &'a [F128],
}

/// Device-resident inputs for one `memory.read` batch execution.
pub struct MemoryReadInputs<'a> {
    /// Packed register operands (`cycles` u32s packed 4 per `F128`).
    pub reg_operands: &'a DeviceTable<F128>,
    /// Register write increments (`cycles` `F128`s).
    pub reg_inc: &'a DeviceTable<F128>,
    /// Three register operand linear combination coefficients `[rs1, rs2, rd]`.
    pub reg_coeffs: [F128; 3],
    /// Initial register file values (`1 << reg_bits` `F128`s).
    pub reg_initial: &'a [F128],
    /// Packed RAM trace words (`cycles` u64s packed 2 per `F128`, bit 63 = store).
    pub ram_trace: &'a DeviceTable<F128>,
    /// RAM store increments (`cycles` `F128`s).
    pub ram_inc: &'a DeviceTable<F128>,
    /// Initial RAM `(addr, word)` pairs (`initial_count` `F128`s).
    pub ram_initial: &'a DeviceTable<F128>,
    /// Number of active `(addr, word)` entries in `ram_initial`.
    pub ram_initial_count: usize,
    /// 64 bit-lift weights `eq(r_bit, 0..64)`.
    pub ram_lift: &'a DeviceTable<F128>,
    /// Disjoint protected RAM word intervals (at most 8).
    pub ram_ranges: &'a [Range<u64>],
    /// Protected-change scalar `gamma`.
    pub ram_gamma: F128,
    /// Shared cycle equality point `r_cycle` of length `log_t`.
    pub r_cycle: &'a [F128],
    /// Optional `ram_output_check` member inputs.
    pub output: Option<RamOutputInputs<'a>>,
}

/// Arena regions reserved for one `memory.read` batch execution on the engine.
#[derive(Clone, Copy, Debug)]
pub struct MemoryReadShape {
    pub core: CoreStorage,
    pub r_cycle: TableId<F128>,
    pub cycle_split_eq: TableId<F128>,
    pub cycle_suffix_eq: TableId<F128>,
    pub reg_coeffs: TableId<F128>,
    pub reg_initial: TableId<F128>,
    pub reg_checkpoints: TableId<F128>,
    pub reg_bound_cycle_eq: TableId<F128>,
    pub reg_bank_a: [TableId<F128>; 2],
    pub reg_bank_b: [TableId<F128>; 2],
    pub ram_records_a: TableId<F128>,
    pub ram_records_b: TableId<F128>,
    pub ram_radix_counts: TableId<F128>,
    pub ram_slice_meta: TableId<F128>,
    pub ram_checkpoints: TableId<F128>,
    pub ram_addr_eq: TableId<F128>,
    pub ram_chunks: TableId<F128>,
    pub ram_ranges: TableId<F128>,
    pub ram_gamma: TableId<F128>,
    pub ram_bank_a: [TableId<F128>; 2],
    pub ram_bank_b: [TableId<F128>; 2],
    pub out_tau: Option<TableId<F128>>,
    pub out_suffix_eq: Option<TableId<F128>>,
    pub out_point_eq: Option<TableId<F128>>,
    pub out_bank_a: Option<[TableId<F128>; 2]>,
    pub out_bank_b: Option<[TableId<F128>; 2]>,
    pub log_t: usize,
    pub reg_bits: usize,
    pub ram_bits: usize,
    pub max_initial: usize,
    pub has_output: bool,
}

impl MemoryReadShape {
    /// Declares all engine working regions for `memory.read` inside `shape`.
    #[expect(clippy::too_many_arguments, reason = "explicit shape dimensions")]
    pub fn declare(
        shape: &mut Shape,
        lowered: &LoweredSchedule,
        log_t: usize,
        reg_bits: usize,
        ram_bits: usize,
        max_initial: usize,
        has_output: bool,
        live: RangeInclusive<u32>,
    ) -> Result<Self, EngineError> {
        if log_t == 0 || log_t > 28 {
            return Err(EngineError::Shape("memory.read log_t out of range"));
        }
        if reg_bits != 5 && reg_bits != 6 {
            return Err(EngineError::Shape("reg_bits must be 5 or 6"));
        }
        if ram_bits < reg_bits || ram_bits > MAX_POINT_BITS {
            return Err(EngineError::Shape("ram_bits out of range"));
        }
        let cycles = 1usize << log_t;
        let core = CoreStorage::declare(shape, lowered, live.clone())?;
        let r_cycle = shape.table(log_t, live.clone())?;
        let (_, _, cyc_split_len) = split_point_layout(log_t, true);
        let cycle_split_eq = shape.table(cyc_split_len, live.clone())?;
        let cycle_suffix_eq = shape.table(suffix_fields(log_t).max(2), live.clone())?;

        let (reg_chunks, _) = reg_chunk_layout(log_t);
        let reg_count = 1usize << reg_bits;
        let reg_coeffs = shape.table(3, live.clone())?;
        let reg_initial = shape.table(reg_count, live.clone())?;
        let reg_checkpoints = shape.table((reg_chunks + 1) * reg_count, live.clone())?;
        let reg_bound_cycle_eq = shape.table(cyc_split_len, live.clone())?;
        let cyc_a_len = (cycles / 2).max(2);
        let cyc_b_len = (cycles / 4).max(2);
        let reg_bank_a = [
            shape.table(cyc_a_len, live.clone())?,
            shape.table(cyc_a_len, live.clone())?,
        ];
        let reg_bank_b = [
            shape.table(cyc_b_len, live.clone())?,
            shape.table(cyc_b_len, live.clone())?,
        ];

        let max_records = max_initial
            .checked_add(cycles)
            .ok_or(EngineError::Shape("ram record count overflow"))?;
        let rec_fields = max_records.div_ceil(2).max(1);
        let ram_records_a = shape.table(rec_fields, live.clone())?;
        let ram_records_b = shape.table(rec_fields, live.clone())?;
        // 256 buckets * MAX_RADIX_BLOCKS u64 counters packed 2 per F128.
        let ram_radix_counts = shape.table(128 * MAX_RADIX_BLOCKS, live.clone())?;
        let ram_slice_meta = shape.table(MAX_RAM_SLICES, live.clone())?;
        let ram_checkpoints = shape.table(MAX_RAM_SLICES * MAX_RAM_PHASE_WIDTH, live.clone())?;
        let (_, _, ram_addr_eq_len) = split_point_layout(ram_bits, false);
        let ram_addr_eq = shape.table(ram_addr_eq_len.max(2), live.clone())?;
        let ram_chunks = shape.table(cycles.div_ceil(RAM_CYCLE_CHUNK).max(1), live.clone())?;
        let ram_ranges = shape.table(MAX_PROT_RANGES, live.clone())?;
        let ram_gamma = shape.table(1, live.clone())?;
        let ram_bank_a = [
            shape.table(cyc_a_len, live.clone())?,
            shape.table(cyc_a_len, live.clone())?,
        ];
        let ram_bank_b = [
            shape.table(cyc_b_len, live.clone())?,
            shape.table(cyc_b_len, live.clone())?,
        ];

        let (out_tau, out_suffix_eq, out_point_eq, out_bank_a, out_bank_b) = if has_output {
            let out_entries = 1usize << ram_bits;
            let oa = (out_entries / 2).max(2);
            let ob = (out_entries / 4).max(2);
            (
                Some(shape.table(ram_bits, live.clone())?),
                Some(shape.table(suffix_fields(ram_bits).max(2), live.clone())?),
                Some(shape.table(ram_addr_eq_len.max(2), live.clone())?),
                Some([
                    shape.table(oa, live.clone())?,
                    shape.table(oa, live.clone())?,
                ]),
                Some([shape.table(ob, live.clone())?, shape.table(ob, live)?]),
            )
        } else {
            (None, None, None, None, None)
        };

        Ok(Self {
            core,
            r_cycle,
            cycle_split_eq,
            cycle_suffix_eq,
            reg_coeffs,
            reg_initial,
            reg_checkpoints,
            reg_bound_cycle_eq,
            reg_bank_a,
            reg_bank_b,
            ram_records_a,
            ram_records_b,
            ram_radix_counts,
            ram_slice_meta,
            ram_checkpoints,
            ram_addr_eq,
            ram_chunks,
            ram_ranges,
            ram_gamma,
            ram_bank_a,
            ram_bank_b,
            out_tau,
            out_suffix_eq,
            out_point_eq,
            out_bank_a,
            out_bank_b,
            log_t,
            reg_bits,
            ram_bits,
            max_initial,
            has_output,
        })
    }
}

/// Runs the `memory.read` batch on the declaration-driven engine and returns the transcript
/// [`Run`] receipt plus execution telemetry.
pub fn run_memory_read(
    ctx: &ProofContext,
    shape: &MemoryReadShape,
    schedule: &Schedule,
    start: &EndState,
    values: &Values,
    inputs: &MemoryReadInputs<'_>,
) -> Result<(Run, EngineMetrics), EngineError> {
    let log_t = shape.log_t;
    let reg_bits = shape.reg_bits;
    let ram_bits = shape.ram_bits;
    let cycles = 1usize << log_t;
    let reg_count = 1usize << reg_bits;

    if inputs.r_cycle.len() != log_t {
        return Err(EngineError::Shape("memory.read r_cycle length mismatch"));
    }
    if inputs.reg_initial.len() != reg_count {
        return Err(EngineError::Shape(
            "memory.read reg_initial length mismatch",
        ));
    }
    if inputs.ram_initial_count > shape.max_initial {
        return Err(EngineError::Shape(
            "ram_initial_count exceeds declared max_initial",
        ));
    }
    if inputs.ram_ranges.len() > MAX_PROT_RANGES {
        return Err(EngineError::Shape("too many protected RAM ranges"));
    }
    if inputs.output.is_some() != shape.has_output {
        return Err(EngineError::Shape("ram_output_check presence mismatch"));
    }
    if let Some(ref out) = inputs.output {
        if out.tau.len() != ram_bits {
            return Err(EngineError::Shape("ram_output_check tau length mismatch"));
        }
    }

    let has_protection = !inputs.ram_ranges.is_empty();
    let decl = memory_read_decl(log_t, reg_bits, ram_bits, shape.has_output, has_protection);
    let lowered = LoweredSchedule::lower(schedule, &decl)?;
    let mut session = BatchSession::start(ctx, shape.core, &decl, &lowered, start, values)?;

    // Upload small scalar/point/initial tables.
    let r_cycle_dev = DeviceTable::from_host(ctx, shape.r_cycle, inputs.r_cycle)?;
    let (cyc_lo_bits, _, cyc_split_len) = split_point_layout(log_t, true);
    let cycle_split_eq = ctx.reserve(shape.cycle_split_eq, cyc_split_len)?;
    let cycle_suffix_eq = ctx.reserve(shape.cycle_suffix_eq, suffix_fields(log_t).max(2))?;

    let reg_coeffs_dev = DeviceTable::from_host(ctx, shape.reg_coeffs, &inputs.reg_coeffs)?;
    let reg_initial_dev = DeviceTable::from_host(ctx, shape.reg_initial, inputs.reg_initial)?;
    let (reg_chunks, reg_chunk_len) = reg_chunk_layout(log_t);
    let reg_checkpoints = ctx.reserve(shape.reg_checkpoints, (reg_chunks + 1) * reg_count)?;
    let reg_bound_cycle_eq = ctx.reserve(shape.reg_bound_cycle_eq, cyc_split_len)?;

    let cyc_a_len = (cycles / 2).max(2);
    let cyc_b_len = (cycles / 4).max(2);
    let reg_bank_a = [
        ctx.reserve(shape.reg_bank_a[0], cyc_a_len)?,
        ctx.reserve(shape.reg_bank_a[1], cyc_a_len)?,
    ];
    let reg_bank_b = [
        ctx.reserve(shape.reg_bank_b[0], cyc_b_len)?,
        ctx.reserve(shape.reg_bank_b[1], cyc_b_len)?,
    ];

    let total_records = inputs.ram_initial_count + cycles;
    let rec_fields = total_records.div_ceil(2).max(1);
    let ram_records_a = ctx.reserve(shape.ram_records_a, rec_fields)?;
    let ram_records_b = ctx.reserve(shape.ram_records_b, rec_fields)?;
    let ram_radix_counts = ctx.reserve(shape.ram_radix_counts, 128 * MAX_RADIX_BLOCKS)?;
    let ram_slice_meta = ctx.reserve(shape.ram_slice_meta, MAX_RAM_SLICES)?;
    let ram_checkpoints =
        ctx.reserve(shape.ram_checkpoints, MAX_RAM_SLICES * MAX_RAM_PHASE_WIDTH)?;
    let (_, _, ram_addr_eq_len) = split_point_layout(ram_bits, false);
    let ram_addr_eq = ctx.reserve(shape.ram_addr_eq, ram_addr_eq_len.max(2))?;
    let ram_num_chunks = cycles.div_ceil(RAM_CYCLE_CHUNK).max(1);
    let ram_chunks = ctx.reserve(shape.ram_chunks, ram_num_chunks)?;

    let mut host_ranges = [F128::zero(); MAX_PROT_RANGES];
    for (dst, r) in host_ranges.iter_mut().zip(inputs.ram_ranges) {
        *dst = from_limbs(r.start, r.end);
    }
    let ram_ranges_dev = DeviceTable::from_host(ctx, shape.ram_ranges, &host_ranges)?;
    let ram_gamma_dev = DeviceTable::from_host(ctx, shape.ram_gamma, &[inputs.ram_gamma])?;
    let ram_bank_a = [
        ctx.reserve(shape.ram_bank_a[0], cyc_a_len)?,
        ctx.reserve(shape.ram_bank_a[1], cyc_a_len)?,
    ];
    let ram_bank_b = [
        ctx.reserve(shape.ram_bank_b[0], cyc_b_len)?,
        ctx.reserve(shape.ram_bank_b[1], cyc_b_len)?,
    ];

    let out_state = if let Some(ref out_in) = inputs.output {
        let out_entries = 1usize << ram_bits;
        let oa = (out_entries / 2).max(2);
        let ob = (out_entries / 4).max(2);
        let out_tau = DeviceTable::from_host(
            ctx,
            shape
                .out_tau
                .ok_or(EngineError::Shape("missing out_tau table"))?,
            out_in.tau,
        )?;
        let out_suffix_eq = ctx.reserve(
            shape
                .out_suffix_eq
                .ok_or(EngineError::Shape("missing out_suffix_eq table"))?,
            suffix_fields(ram_bits).max(2),
        )?;
        let out_point_eq = ctx.reserve(
            shape
                .out_point_eq
                .ok_or(EngineError::Shape("missing out_point_eq table"))?,
            ram_addr_eq_len.max(2),
        )?;
        let oa_ids = shape
            .out_bank_a
            .ok_or(EngineError::Shape("missing out_bank_a"))?;
        let ob_ids = shape
            .out_bank_b
            .ok_or(EngineError::Shape("missing out_bank_b"))?;
        let out_bank_a = [ctx.reserve(oa_ids[0], oa)?, ctx.reserve(oa_ids[1], oa)?];
        let out_bank_b = [ctx.reserve(ob_ids[0], ob)?, ctx.reserve(ob_ids[1], ob)?];
        Some((out_tau, out_suffix_eq, out_point_eq, out_bank_a, out_bank_b))
    } else {
        None
    };

    // Prefix schedule ops (labels, input absorbs, coefficient squeezes).
    session.run_prefix()?;

    // Pre-round preparations: cycle eq tables, output suffix eq, register checkpoints.
    session.build_eq(
        Some((&r_cycle_dev, 0)),
        None,
        &cycle_split_eq,
        log_t as u32,
        cyc_lo_bits,
        0,
        None,
    )?;
    session.build_eq(
        Some((&r_cycle_dev, 0)),
        None,
        &cycle_suffix_eq,
        log_t as u32,
        0,
        1,
        None,
    )?;
    if let Some((ref out_tau, ref out_suffix_eq, _, _, _)) = out_state {
        session.build_eq(
            Some((out_tau, 0)),
            None,
            out_suffix_eq,
            ram_bits as u32,
            0,
            1,
            None,
        )?;
    }

    let reg_cp_args = RegCheckpointsArgs {
        operands: inputs.reg_operands.device(),
        inc: inputs.reg_inc.device(),
        initial: reg_initial_dev.device(),
        checkpoints: reg_checkpoints.device_mut(),
        chunks: reg_chunks as u64,
        chunk_len: reg_chunk_len as u64,
        bits: reg_bits as u32,
        reserved: 0,
    };
    session.submit(
        "bje_reg_checkpoints",
        &[
            &inputs.reg_operands.lease,
            &inputs.reg_inc.lease,
            &reg_initial_dev.lease,
            &reg_checkpoints.lease,
        ],
        |stream| {
            // SAFETY: leases cover operands, inc, initial, and checkpoints.
            unsafe { ops::bje_reg_checkpoints(&raw const reg_cp_args, stream) }
        },
    )?;

    // Plan tail start across active members.
    let total = ram_bits + log_t;
    let reg_offset = ram_bits - reg_bits;
    let cyc_decoded = log_t.min(2);
    let out_decoded = ram_bits.min(2);
    let mut ready = vec![ram_bits + cyc_decoded, ram_bits + cyc_decoded];
    let mut gruen_rounds = vec![log_t, log_t];
    if shape.has_output {
        ready.push(out_decoded);
        gruen_rounds.push(ram_bits);
    }
    let tail_start = compute_tail_start(&decl, session.lowered(), &ready, &gruen_rounds);
    let tail_rounds = total.saturating_sub(tail_start);

    let cycle_windows = suffix_windows(log_t);
    let out_windows = suffix_windows(ram_bits);

    // Slice geometry for RAM address phases.
    let mut ram_slices = (total_records.div_ceil(512)).clamp(1, MAX_RAM_SLICES);
    let ram_slice_len = total_records.div_ceil(ram_slices);
    ram_slices = total_records.div_ceil(ram_slice_len);

    let mut reg_in_a = true;
    let mut ram_in_a = true;
    let mut out_in_a = true;

    // Track current RAM address phase state.
    let mut ram_phase_end = 0usize;
    let mut ram_phase_stride = 0u32;
    let mut ram_phase_cur_width = 0u32;
    let mut ram_records_in_a = true;
    let mut ram_addr_eq_built_bits = 0usize;
    let mut ram_addr_eq_lo = 0u32;

    let mut addr_slots = [ABSENT; MAX_POINT_BITS];
    let mut reg_addr_slots = [ABSENT; MAX_REG_BITS];

    // Main round loop `0..tail_start`.
    for batch_round in 0..tail_start {
        let reg_active = batch_round >= reg_offset && batch_round < total;
        let out_active = shape.has_output && batch_round < ram_bits;

        // Order within each round: RAM (member 1), Registers (member 0), Output (member 2).
        let mut active_order = [1usize; MAX_ENGINE_MEMBERS];
        let mut active_len = 1usize;
        if reg_active {
            active_order[active_len] = 0;
            active_len += 1;
        }
        if out_active {
            active_order[active_len] = 2;
            active_len += 1;
        }
        let sink_order_flags = |member_idx: usize| -> u32 {
            let mut f = 0u32;
            if active_order[0] == member_idx {
                f |= SINK_RESET_WIRE;
            }
            if active_order[active_len - 1] == member_idx {
                f |= SINK_FINISH_ROUND;
            }
            f
        };

        // --- Member 1: `ram_read_checking` ---
        let ram_order_flags = sink_order_flags(1);
        if batch_round < ram_bits {
            let b = batch_round;
            // Start a new 6-bit phase whenever `b >= ram_phase_end`.
            let starts_phase = b >= ram_phase_end;
            if starts_phase {
                let p_start = b;
                let p_end = (b + MAX_RAM_PHASE_BITS).min(ram_bits);
                let p_width = 1u32 << (p_end - p_start);
                ram_phase_end = p_end;
                ram_phase_stride = p_width;
                ram_phase_cur_width = p_width;
                ram_records_in_a = true;

                // Rebuild chronological records in `ram_records_a`.
                let init_blocks = grid_blocks(total_records as u64);
                let init_args = RamAddrInitArgs {
                    initial: inputs.ram_initial.device(),
                    trace_words: inputs.ram_trace.device(),
                    records: ram_records_a.device_mut(),
                    initial_count: inputs.ram_initial_count as u64,
                    cycles: cycles as u64,
                    address_bits: ram_bits as u32,
                    blocks: init_blocks,
                };
                session.submit(
                    "bje_ram_addr_init",
                    &[
                        &inputs.ram_initial.lease,
                        &inputs.ram_trace.lease,
                        &ram_records_a.lease,
                    ],
                    |stream| {
                        // SAFETY: leases cover initial, trace_words, and ram_records_a.
                        unsafe { ops::bje_ram_addr_init(&raw const init_args, stream) }
                    },
                )?;

                // Stable radix passes over bits `p_end..ram_bits`.
                let mut shift = p_end;
                let mut r_blocks = grid_blocks(total_records as u64).min(MAX_RADIX_BLOCKS as u32);
                let block_chunk = (total_records as u64).div_ceil(u64::from(r_blocks));
                r_blocks = (total_records as u64).div_ceil(block_chunk) as u32;
                while shift < ram_bits {
                    let (src_rec, dst_rec) = if ram_records_in_a {
                        (&ram_records_a, &ram_records_b)
                    } else {
                        (&ram_records_b, &ram_records_a)
                    };
                    let radix_args = RamAddrRadixArgs {
                        src: src_rec.device(),
                        dst: dst_rec.device_mut(),
                        counts: ram_radix_counts.device_mut(),
                        count: total_records as u64,
                        block_chunk,
                        shift: shift as u32,
                        blocks: r_blocks,
                    };
                    session.submit(
                        "bje_ram_addr_radix",
                        &[&src_rec.lease, &dst_rec.lease, &ram_radix_counts.lease],
                        |stream| {
                            // SAFETY: leases cover src, dst, and counts scratch.
                            unsafe { ops::bje_ram_addr_radix(&raw const radix_args, stream) }
                        },
                    )?;
                    ram_records_in_a = !ram_records_in_a;
                    shift += 8;
                }

                // Build `ram_addr_eq` for `0..p_start` if needed.
                if p_start > 0 && ram_addr_eq_built_bits != p_start {
                    let (lo_b, _, _) = split_point_layout(p_start, false);
                    session.build_eq(
                        None,
                        Some(&addr_slots[..p_start]),
                        &ram_addr_eq,
                        p_start as u32,
                        lo_b,
                        0,
                        None,
                    )?;
                    ram_addr_eq_built_bits = p_start;
                    ram_addr_eq_lo = lo_b;
                }

                let cur_rec = if ram_records_in_a {
                    &ram_records_a
                } else {
                    &ram_records_b
                };
                let cp_args = RamAddrCheckpointsArgs {
                    records: cur_rec.device(),
                    initial: inputs.ram_initial.device(),
                    lift: inputs.ram_lift.device(),
                    inc: inputs.ram_inc.device(),
                    addr_eq: ram_addr_eq.device(),
                    checkpoints: ram_checkpoints.device_mut(),
                    slice_meta: ram_slice_meta.device_mut(),
                    count: total_records as u64,
                    slice_len: ram_slice_len as u64,
                    slices: ram_slices as u64,
                    phase_start: p_start as u32,
                    phase_end: p_end as u32,
                    addr_eq_lo: ram_addr_eq_lo,
                    phase_stride: ram_phase_stride,
                };
                session.submit(
                    "bje_ram_addr_checkpoints",
                    &[
                        &cur_rec.lease,
                        &inputs.ram_initial.lease,
                        &inputs.ram_lift.lease,
                        &inputs.ram_inc.lease,
                        &ram_addr_eq.lease,
                        &ram_checkpoints.lease,
                        &ram_slice_meta.lease,
                    ],
                    |stream| {
                        // SAFETY: leases cover all buffers in cp_args.
                        unsafe { ops::bje_ram_addr_checkpoints(&raw const cp_args, stream) }
                    },
                )?;
            }

            let rem_in_phase = ram_phase_end - b;
            let phase_offset = (ram_phase_stride.trailing_zeros() as usize) - rem_in_phase;
            let is_cached_odd = (phase_offset % 2) == 1;
            if is_cached_odd {
                let sink = session.make_sink(
                    ptr::null(),
                    1,
                    b,
                    batch_round,
                    2,
                    SINK_DEG2_CACHED,
                    ram_order_flags,
                    1,
                );
                session.run_cached_deg2_round(sink)?;
            } else {
                // Fold phase checkpoints by 2 when advancing within the current phase.
                if !starts_phase {
                    let fold_args = RamAddrFoldArgs {
                        checkpoints: ram_checkpoints.device_mut(),
                        data: session.data_ptr(),
                        slices: ram_slices as u64,
                        cur_width: ram_phase_cur_width,
                        phase_stride: ram_phase_stride,
                        r0_slot: addr_slots[b - 2],
                        r1_slot: addr_slots[b - 1],
                        steps: 2,
                    };
                    session.submit("bje_ram_addr_fold", &[&ram_checkpoints.lease], |stream| {
                        // SAFETY: leases cover checkpoints and core data buffer.
                        unsafe { ops::bje_ram_addr_fold(&raw const fold_args, stream) }
                    })?;
                    ram_phase_cur_width >>= 2;
                }
                if b > 0 && ram_addr_eq_built_bits != b {
                    let (lo_b, _, _) = split_point_layout(b, false);
                    session.build_eq(
                        None,
                        Some(&addr_slots[..b]),
                        &ram_addr_eq,
                        b as u32,
                        lo_b,
                        0,
                        None,
                    )?;
                    ram_addr_eq_built_bits = b;
                    ram_addr_eq_lo = lo_b;
                }

                let packed = rem_in_phase >= 2;
                let scan_blocks = (ram_slices.div_ceil(8) as u32).clamp(1, 4096);
                let mode = if packed {
                    SINK_DEG2_PACKED
                } else {
                    SINK_DEG2_DIRECT
                };
                let sink = session.make_sink(
                    ptr::null(),
                    1,
                    b,
                    batch_round,
                    2,
                    mode,
                    ram_order_flags,
                    scan_blocks,
                );
                let cur_rec = if ram_records_in_a {
                    &ram_records_a
                } else {
                    &ram_records_b
                };
                let scan_args = RamAddrScanArgs {
                    records: cur_rec.device(),
                    initial: inputs.ram_initial.device(),
                    lift: inputs.ram_lift.device(),
                    inc: inputs.ram_inc.device(),
                    cycle_eq: cycle_split_eq.device(),
                    addr_eq: ram_addr_eq.device(),
                    checkpoints: ram_checkpoints.device(),
                    ranges: ram_ranges_dev.device(),
                    gamma: ram_gamma_dev.device(),
                    count: total_records as u64,
                    slice_len: ram_slice_len as u64,
                    slices: ram_slices as u64,
                    cycle_eq_hi: 1u64 << cyc_lo_bits,
                    cycle_eq_lo: cyc_lo_bits,
                    addr_eq_lo: ram_addr_eq_lo,
                    bit: b as u32,
                    phase_end: ram_phase_end as u32,
                    phase_stride: ram_phase_stride,
                    packed_mode: u32::from(packed),
                    range_count: inputs.ram_ranges.len() as u32,
                    reserved: 0,
                    bound_slots: addr_slots,
                    sink,
                };
                session.submit(
                    "bje_ram_addr_scan",
                    &[
                        &cur_rec.lease,
                        &inputs.ram_initial.lease,
                        &inputs.ram_lift.lease,
                        &inputs.ram_inc.lease,
                        &cycle_split_eq.lease,
                        &ram_addr_eq.lease,
                        &ram_checkpoints.lease,
                        &ram_ranges_dev.lease,
                        &ram_gamma_dev.lease,
                    ],
                    |stream| {
                        // SAFETY: all referenced device pointers are covered by submitted leases.
                        unsafe { ops::bje_ram_addr_scan(&raw const scan_args, stream) }
                    },
                )?;
            }
        } else {
            let c = batch_round - ram_bits;
            if c == 0 {
                // Address -> cycle handoff: build full `ram_addr_eq` + protected weight `pw`,
                // then prepare initial evaluation and chunk prefix sums.
                let (full_lo, _, _) = split_point_layout(ram_bits, false);
                let pw_ptr = session.member_pw_ptr(1);
                let prot = Some((
                    &ram_ranges_dev,
                    &ram_gamma_dev,
                    inputs.ram_ranges.len() as u32,
                    pw_ptr,
                ));
                session.build_eq(
                    None,
                    Some(&addr_slots[..ram_bits]),
                    &ram_addr_eq,
                    ram_bits as u32,
                    full_lo,
                    0,
                    prot,
                )?;
                ram_addr_eq_built_bits = ram_bits;
                ram_addr_eq_lo = full_lo;

                let init_blocks = grid_blocks((inputs.ram_initial_count as u64).max(1));
                let chunk_blocks = (ram_num_chunks as u32).clamp(1, 4096);
                let prep_args = RamCyclePrepareArgs {
                    initial: inputs.ram_initial.device(),
                    lift: inputs.ram_lift.device(),
                    trace_words: inputs.ram_trace.device(),
                    inc: inputs.ram_inc.device(),
                    addr_eq: ram_addr_eq.device(),
                    chunks: ram_chunks.device_mut(),
                    partials: session.partials_ptr(),
                    state: session.state_ptr(),
                    initial_count: inputs.ram_initial_count as u64,
                    cycles: cycles as u64,
                    num_chunks: ram_num_chunks as u64,
                    addr_eq_lo: ram_addr_eq_lo,
                    address_bits: ram_bits as u32,
                    member_idx: 1,
                    init_blocks,
                    chunk_blocks,
                    reserved: 0,
                };
                session.submit(
                    "bje_ram_cycle_prepare",
                    &[
                        &inputs.ram_initial.lease,
                        &inputs.ram_lift.lease,
                        &inputs.ram_trace.lease,
                        &inputs.ram_inc.lease,
                        &ram_addr_eq.lease,
                        &ram_chunks.lease,
                    ],
                    |stream| {
                        // SAFETY: leases cover initial, lift, trace, inc, addr_eq, chunks, and core.
                        unsafe { ops::bje_ram_cycle_prepare(&raw const prep_args, stream) }
                    },
                )?;
            }

            let win = cycle_windows[c];
            let mut flags = ram_order_flags;
            if c == 0 {
                flags |= SINK_GRUEN_FIRST;
            }
            if inputs.r_cycle[c] == F128::zero() {
                flags |= SINK_AT_ONE;
            }
            if c < cyc_decoded {
                let write_out = c + 1 == cyc_decoded;
                let out_ptrs = if write_out {
                    [ram_bank_a[0].device_mut(), ram_bank_a[1].device_mut()]
                } else {
                    [ptr::null_mut(); 2]
                };
                let blocks = (ram_num_chunks as u32).clamp(1, 4096);
                let sink = session.make_sink(
                    r_cycle_dev.device(),
                    1,
                    ram_bits + c,
                    batch_round,
                    3,
                    SINK_GRUEN_CUBIC,
                    flags,
                    blocks,
                );
                let c_slot = if c == 0 {
                    ABSENT
                } else {
                    session.lowered().rounds[ram_bits]
                        .challenge_slot
                        .ok_or(EngineError::Shape("missing ram cycle 0 challenge"))?
                };
                let dec_args = RamCycleDecodeArgs {
                    trace_words: inputs.ram_trace.device(),
                    inc: inputs.ram_inc.device(),
                    addr_eq: ram_addr_eq.device(),
                    chunks: ram_chunks.device(),
                    eq: cycle_suffix_eq.device(),
                    out: out_ptrs,
                    cycles: cycles as u64,
                    lo_offset: win.lo_offset,
                    hi_offset: win.hi_offset,
                    lo_bits: win.lo_bits,
                    addr_eq_lo: ram_addr_eq_lo,
                    address_bits: ram_bits as u32,
                    bind_round: c as u32,
                    challenge_slot: c_slot,
                    write_out: u32::from(write_out),
                    sink,
                };
                session.submit(
                    "bje_ram_cycle_decode",
                    &[
                        &inputs.ram_trace.lease,
                        &inputs.ram_inc.lease,
                        &ram_addr_eq.lease,
                        &ram_chunks.lease,
                        &cycle_suffix_eq.lease,
                        &r_cycle_dev.lease,
                        &ram_bank_a[0].lease,
                        &ram_bank_a[1].lease,
                    ],
                    |stream| {
                        // SAFETY: leases cover all device pointers in dec_args.
                        unsafe { ops::bje_ram_cycle_decode(&raw const dec_args, stream) }
                    },
                )?;
            } else {
                let pairs = 1u64 << (log_t - 1 - c);
                let blocks = grid_blocks(pairs);
                let sink = session.make_sink(
                    r_cycle_dev.device(),
                    1,
                    ram_bits + c,
                    batch_round,
                    3,
                    SINK_GRUEN_CUBIC,
                    flags,
                    blocks,
                );
                let (from_b, to_b) = if ram_in_a {
                    (&ram_bank_a, &ram_bank_b)
                } else {
                    (&ram_bank_b, &ram_bank_a)
                };
                let c_slot = session.lowered().rounds[batch_round - 1]
                    .challenge_slot
                    .ok_or(EngineError::Shape("missing previous ram cycle challenge"))?;
                let args = FusedRoundArgs {
                    from: [
                        from_b[0].device(),
                        from_b[1].device(),
                        ptr::null(),
                        ptr::null(),
                    ],
                    to: [
                        to_b[0].device_mut(),
                        to_b[1].device_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    ],
                    eq: cycle_suffix_eq.device(),
                    lo_offset: win.lo_offset,
                    hi_offset: win.hi_offset,
                    pairs,
                    lo_bits: win.lo_bits,
                    summand: SummandKind::PairQuad as u32,
                    challenge_slot: c_slot,
                    flags: FUSED_WRITE_OUT,
                    sink,
                };
                session.run_fused_round(
                    &args,
                    &[
                        &r_cycle_dev.lease,
                        &cycle_suffix_eq.lease,
                        &ram_bank_a[0].lease,
                        &ram_bank_a[1].lease,
                        &ram_bank_b[0].lease,
                        &ram_bank_b[1].lease,
                    ],
                )?;
                ram_in_a = !ram_in_a;
            }
        }

        // --- Member 0: `registers_read_checking` ---
        if reg_active {
            let local = batch_round - reg_offset;
            let reg_order_flags = sink_order_flags(0);
            if local < reg_bits {
                let rem = reg_bits - local;
                if (local % 2) == 1 {
                    let sink = session.make_sink(
                        ptr::null(),
                        0,
                        local,
                        batch_round,
                        2,
                        SINK_DEG2_CACHED,
                        reg_order_flags,
                        1,
                    );
                    session.run_cached_deg2_round(sink)?;
                } else {
                    let packed = rem >= 2;
                    let blocks = (reg_chunks.div_ceil(8) as u32).clamp(1, 4096);
                    let mode = if packed {
                        SINK_DEG2_PACKED
                    } else {
                        SINK_DEG2_DIRECT
                    };
                    let sink = session.make_sink(
                        ptr::null(),
                        0,
                        local,
                        batch_round,
                        2,
                        mode,
                        reg_order_flags,
                        blocks,
                    );
                    let scan_args = RegScanArgs {
                        operands: inputs.reg_operands.device(),
                        inc: inputs.reg_inc.device(),
                        checkpoints: reg_checkpoints.device(),
                        eq: cycle_split_eq.device(),
                        coeffs: reg_coeffs_dev.device(),
                        chunks: reg_chunks as u64,
                        chunk_len: reg_chunk_len as u64,
                        hi_offset: 1u64 << cyc_lo_bits,
                        lo_bits: cyc_lo_bits,
                        bit: local as u32,
                        bits: reg_bits as u32,
                        packed_mode: u32::from(packed),
                        bound_slots: reg_addr_slots,
                        sink,
                    };
                    session.submit(
                        "bje_reg_scan",
                        &[
                            &inputs.reg_operands.lease,
                            &inputs.reg_inc.lease,
                            &reg_checkpoints.lease,
                            &cycle_split_eq.lease,
                            &reg_coeffs_dev.lease,
                        ],
                        |stream| {
                            // SAFETY: leases cover operands, inc, checkpoints, eq, coeffs, and core.
                            unsafe { ops::bje_reg_scan(&raw const scan_args, stream) }
                        },
                    )?;
                }
            } else {
                let c = local - reg_bits;
                let win = cycle_windows[c];
                let mut flags = reg_order_flags;
                if c == 0 {
                    flags |= SINK_GRUEN_FIRST;
                }
                if inputs.r_cycle[c] == F128::zero() {
                    flags |= SINK_AT_ONE;
                }
                if c < cyc_decoded {
                    let write_out = c + 1 == cyc_decoded;
                    let out_ptrs = if write_out {
                        [reg_bank_a[0].device_mut(), reg_bank_a[1].device_mut()]
                    } else {
                        [ptr::null_mut(); 2]
                    };
                    let blocks = (reg_chunks.div_ceil(8) as u32).clamp(1, 4096);
                    let sink = session.make_sink(
                        r_cycle_dev.device(),
                        0,
                        local,
                        batch_round,
                        3,
                        SINK_GRUEN_CUBIC,
                        flags,
                        blocks,
                    );
                    let c_slot = if c == 0 {
                        ABSENT
                    } else {
                        session.lowered().rounds[ram_bits]
                            .challenge_slot
                            .ok_or(EngineError::Shape("missing reg cycle 0 challenge"))?
                    };
                    let dec_args = RegDecodeArgs {
                        operands: inputs.reg_operands.device(),
                        inc: inputs.reg_inc.device(),
                        checkpoints: reg_checkpoints.device(),
                        coeffs: reg_coeffs_dev.device(),
                        eq: cycle_suffix_eq.device(),
                        out: out_ptrs,
                        chunks: reg_chunks as u64,
                        chunk_len: reg_chunk_len as u64,
                        lo_offset: win.lo_offset,
                        hi_offset: win.hi_offset,
                        lo_bits: win.lo_bits,
                        cycle_round: c as u32,
                        bits: reg_bits as u32,
                        challenge_slot: c_slot,
                        address_slots: reg_addr_slots,
                        sink,
                    };
                    session.submit(
                        "bje_reg_decode",
                        &[
                            &inputs.reg_operands.lease,
                            &inputs.reg_inc.lease,
                            &reg_checkpoints.lease,
                            &reg_coeffs_dev.lease,
                            &cycle_suffix_eq.lease,
                            &r_cycle_dev.lease,
                            &reg_bank_a[0].lease,
                            &reg_bank_a[1].lease,
                        ],
                        |stream| {
                            // SAFETY: leases cover all device buffers in dec_args.
                            unsafe { ops::bje_reg_decode(&raw const dec_args, stream) }
                        },
                    )?;
                } else {
                    let pairs = 1u64 << (log_t - 1 - c);
                    let blocks = grid_blocks(pairs);
                    let sink = session.make_sink(
                        r_cycle_dev.device(),
                        0,
                        local,
                        batch_round,
                        3,
                        SINK_GRUEN_CUBIC,
                        flags,
                        blocks,
                    );
                    let (from_b, to_b) = if reg_in_a {
                        (&reg_bank_a, &reg_bank_b)
                    } else {
                        (&reg_bank_b, &reg_bank_a)
                    };
                    let c_slot = session.lowered().rounds[batch_round - 1]
                        .challenge_slot
                        .ok_or(EngineError::Shape("missing previous reg cycle challenge"))?;
                    let args = FusedRoundArgs {
                        from: [
                            from_b[0].device(),
                            from_b[1].device(),
                            ptr::null(),
                            ptr::null(),
                        ],
                        to: [
                            to_b[0].device_mut(),
                            to_b[1].device_mut(),
                            ptr::null_mut(),
                            ptr::null_mut(),
                        ],
                        eq: cycle_suffix_eq.device(),
                        lo_offset: win.lo_offset,
                        hi_offset: win.hi_offset,
                        pairs,
                        lo_bits: win.lo_bits,
                        summand: SummandKind::PairQuad as u32,
                        challenge_slot: c_slot,
                        flags: FUSED_WRITE_OUT,
                        sink,
                    };
                    session.run_fused_round(
                        &args,
                        &[
                            &r_cycle_dev.lease,
                            &cycle_suffix_eq.lease,
                            &reg_bank_a[0].lease,
                            &reg_bank_a[1].lease,
                            &reg_bank_b[0].lease,
                            &reg_bank_b[1].lease,
                        ],
                    )?;
                    reg_in_a = !reg_in_a;
                }
            }
        }

        // --- Member 2: `ram_output_check` (optional) ---
        if out_active {
            let out_in = inputs
                .output
                .as_ref()
                .ok_or(EngineError::Shape("missing output inputs"))?;
            let (out_tau, out_suffix_eq, _, out_bank_a, out_bank_b) = out_state
                .as_ref()
                .ok_or(EngineError::Shape("missing output tables"))?;
            let r = batch_round;
            let win = out_windows[r];
            let mut flags = sink_order_flags(2);
            if r == 0 {
                flags |= SINK_GRUEN_FIRST | SINK_CLAIM_KNOWN;
            }
            if out_in.tau[r] == F128::zero() {
                flags |= SINK_AT_ONE;
            }
            let pairs = 1u64 << (ram_bits - 1 - r);
            let blocks = grid_blocks(pairs);
            let sink = session.make_sink(
                out_tau.device(),
                2,
                r,
                batch_round,
                3,
                SINK_GRUEN_CUBIC,
                flags,
                blocks,
            );
            if r < out_decoded {
                let write_out = r + 1 == out_decoded;
                let out_ptrs = if write_out {
                    [out_bank_a[0].device_mut(), out_bank_a[1].device_mut()]
                } else {
                    [ptr::null_mut(); 2]
                };
                let c_slot = if r == 0 {
                    ABSENT
                } else {
                    session.lowered().rounds[0]
                        .challenge_slot
                        .ok_or(EngineError::Shape("missing output round 0 challenge"))?
                };
                let dec_args = RamOutputDecodeArgs {
                    words: out_in.final_words.device(),
                    io: out_in.io.device(),
                    lift: inputs.ram_lift.device(),
                    eq: out_suffix_eq.device(),
                    out: out_ptrs,
                    start: out_in.window.start,
                    end: out_in.window.end,
                    lo_offset: win.lo_offset,
                    hi_offset: win.hi_offset,
                    pairs,
                    lo_bits: win.lo_bits,
                    bind_round: r as u32,
                    challenge_slot: c_slot,
                    write_out: u32::from(write_out),
                    sink,
                };
                session.submit(
                    "bje_ram_output_decode",
                    &[
                        &out_in.final_words.lease,
                        &out_in.io.lease,
                        &inputs.ram_lift.lease,
                        &out_suffix_eq.lease,
                        &out_tau.lease,
                        &out_bank_a[0].lease,
                        &out_bank_a[1].lease,
                    ],
                    |stream| {
                        // SAFETY: leases cover all device buffers in dec_args.
                        unsafe { ops::bje_ram_output_decode(&raw const dec_args, stream) }
                    },
                )?;
            } else {
                let (from_b, to_b) = if out_in_a {
                    (out_bank_a, out_bank_b)
                } else {
                    (out_bank_b, out_bank_a)
                };
                let c_slot = session.lowered().rounds[batch_round - 1]
                    .challenge_slot
                    .ok_or(EngineError::Shape("missing previous output challenge"))?;
                let args = FusedRoundArgs {
                    from: [
                        from_b[0].device(),
                        from_b[1].device(),
                        ptr::null(),
                        ptr::null(),
                    ],
                    to: [
                        to_b[0].device_mut(),
                        to_b[1].device_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    ],
                    eq: out_suffix_eq.device(),
                    lo_offset: win.lo_offset,
                    hi_offset: win.hi_offset,
                    pairs,
                    lo_bits: win.lo_bits,
                    summand: SummandKind::PairQuad as u32,
                    challenge_slot: c_slot,
                    flags: FUSED_WRITE_OUT,
                    sink,
                };
                session.run_fused_round(
                    &args,
                    &[
                        &out_tau.lease,
                        &out_suffix_eq.lease,
                        &out_bank_a[0].lease,
                        &out_bank_a[1].lease,
                        &out_bank_b[0].lease,
                        &out_bank_b[1].lease,
                    ],
                )?;
                out_in_a = !out_in_a;
            }
        }

        // Complete any positive grinds at the end of `batch_round` and record drawn challenge.
        let plan = session.lowered().rounds[batch_round].clone();
        session.run_round_grinds(&plan)?;
        let c_slot = plan
            .challenge_slot
            .ok_or(EngineError::Shape("missing round challenge slot"))?;
        if batch_round < ram_bits {
            addr_slots[batch_round] = c_slot;
        }
        if batch_round >= reg_offset && batch_round < reg_offset + reg_bits {
            reg_addr_slots[batch_round - reg_offset] = c_slot;
        }

        // Right after `ram_output_check`'s final round (`ram_bits - 1`), evaluate `io(r_addr)`
        // into `state.members[2].base_val` for the terminal sum `D(r_addr) ^ io(r_addr)`.
        if out_active && batch_round + 1 == ram_bits {
            let out_in = inputs
                .output
                .as_ref()
                .ok_or(EngineError::Shape("missing output inputs"))?;
            let (_, _, out_point_eq, _, _) = out_state
                .as_ref()
                .ok_or(EngineError::Shape("missing output tables"))?;
            let io_count = out_in.window.end.saturating_sub(out_in.window.start);
            if io_count > 0 {
                let (pt_lo, _, _) = split_point_layout(ram_bits, false);
                session.build_eq(
                    None,
                    Some(&addr_slots[..ram_bits]),
                    out_point_eq,
                    ram_bits as u32,
                    pt_lo,
                    0,
                    None,
                )?;
                let io_blocks = grid_blocks(io_count);
                let io_args = RamOutputIoArgs {
                    io: out_in.io.device(),
                    lift: inputs.ram_lift.device(),
                    eq: out_point_eq.device(),
                    partials: session.partials_ptr(),
                    state: session.state_ptr(),
                    count: io_count,
                    start: out_in.window.start,
                    lo_bits: pt_lo,
                    point_bits: ram_bits as u32,
                    member_idx: 2,
                    blocks: io_blocks,
                };
                session.submit(
                    "bje_ram_output_io",
                    &[
                        &out_in.io.lease,
                        &inputs.ram_lift.lease,
                        &out_point_eq.lease,
                    ],
                    |stream| {
                        // SAFETY: leases cover io, lift, out_point_eq, partials, and state.
                        unsafe { ops::bje_ram_output_io(&raw const io_args, stream) }
                    },
                )?;
            }
        }
    }

    // --- Universal single-CTA tail kernel (`bje_tail_run`) ---
    // Defer post ops so `bje_reg_claims` writes `[rs1_ra, rs2_ra, rd_wa, registers_val]`
    // before `Op::Absorb` absorbs the computed outputs.
    let mut tm_reg = empty_tail_member();
    tm_reg.bank_a = [
        reg_bank_a[0].device_mut(),
        reg_bank_a[1].device_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
    ];
    tm_reg.bank_b = [
        reg_bank_b[0].device_mut(),
        reg_bank_b[1].device_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
    ];
    tm_reg.tau = r_cycle_dev.device();
    tm_reg.eq = cycle_suffix_eq.device();
    for step in 0..tail_rounds {
        let c = (tail_start + step) - ram_bits;
        let win = cycle_windows[c];
        tm_reg.lo_offsets[step] = win.lo_offset;
        tm_reg.hi_offsets[step] = win.hi_offset;
        tm_reg.lo_bits[step] = win.lo_bits;
    }
    tm_reg.pairs = if tail_rounds == 0 {
        1
    } else {
        1u32 << (log_t - 1 - (tail_start - ram_bits))
    };
    tm_reg.cols = 2;
    tm_reg.summand = SummandKind::PairQuad as u32;
    tm_reg.active_in_a = u32::from(reg_in_a);
    tm_reg.first_local_round = (tail_start - reg_offset) as u32;
    tm_reg.active_log_t = log_t as u32;
    tm_reg.terminal_lanes = 0; // emitted by `bje_reg_claims`
    tm_reg.needs_entry_bind = u32::from(tail_rounds > 0);
    tm_reg.flags = TAIL_PRESENT;

    let mut tm_ram = empty_tail_member();
    tm_ram.bank_a = [
        ram_bank_a[0].device_mut(),
        ram_bank_a[1].device_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
    ];
    tm_ram.bank_b = [
        ram_bank_b[0].device_mut(),
        ram_bank_b[1].device_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
    ];
    tm_ram.tau = r_cycle_dev.device();
    tm_ram.eq = cycle_suffix_eq.device();
    tm_ram.lo_offsets = tm_reg.lo_offsets;
    tm_ram.hi_offsets = tm_reg.hi_offsets;
    tm_ram.lo_bits = tm_reg.lo_bits;
    tm_ram.pairs = tm_reg.pairs;
    tm_ram.cols = 2;
    tm_ram.summand = SummandKind::PairQuad as u32;
    tm_ram.active_in_a = u32::from(ram_in_a);
    tm_ram.first_local_round = tail_start as u32;
    tm_ram.active_log_t = log_t as u32;
    tm_ram.terminal_out_slot = session.lowered().contiguous_output_slot(4, 2)?;
    tm_ram.terminal_lanes = 2;
    tm_ram.terminal_first_col = 0;
    tm_ram.needs_entry_bind = u32::from(tail_rounds > 0);
    tm_ram.flags = TAIL_PRESENT;

    let mut tm_out = empty_tail_member();
    if let Some((_, _, _, ref out_bank_a, ref out_bank_b)) = out_state {
        tm_out.bank_a = [
            out_bank_a[0].device_mut(),
            out_bank_a[1].device_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        ];
        tm_out.bank_b = [
            out_bank_b[0].device_mut(),
            out_bank_b[1].device_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        ];
        tm_out.active_in_a = u32::from(out_in_a);
        tm_out.cols = 2;
        tm_out.terminal_out_slot = session.lowered().contiguous_output_slot(6, 1)?;
        tm_out.terminal_lanes = 1;
        tm_out.terminal_first_col = 1;
        tm_out.terminal_challenge_slot = addr_slots[ram_bits - 1];
        tm_out.terminal_extra = session.member_base_val_ptr(2);
        tm_out.flags = TAIL_PRESENT;
    }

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
    let final_challenge_slot = session.lowered().rounds[total - 1]
        .challenge_slot
        .unwrap_or(ABSENT);
    let post_begin = session.lowered().post_begin;
    let tail_args = TailArgs {
        ops: session.ops_ptr(),
        data: session.data_ptr(),
        state: session.state_ptr(),
        members: [tm_reg, tm_ram, tm_out],
        round_op_begin,
        round_op_end,
        round_joint_degree,
        round_prev_challenge,
        start_batch_round: tail_start as u32,
        num_tail_rounds: tail_rounds as u32,
        final_challenge_slot,
        post_op_begin: post_begin,
        post_op_end: post_begin,
        reserved: 0,
    };
    let mut tail_leases: Vec<&RegionLease> = vec![
        &r_cycle_dev.lease,
        &cycle_suffix_eq.lease,
        &reg_bank_a[0].lease,
        &reg_bank_a[1].lease,
        &reg_bank_b[0].lease,
        &reg_bank_b[1].lease,
        &ram_bank_a[0].lease,
        &ram_bank_a[1].lease,
        &ram_bank_b[0].lease,
        &ram_bank_b[1].lease,
    ];
    if let Some((_, _, _, ref out_bank_a, ref out_bank_b)) = out_state {
        tail_leases.push(&out_bank_a[0].lease);
        tail_leases.push(&out_bank_a[1].lease);
        tail_leases.push(&out_bank_b[0].lease);
        tail_leases.push(&out_bank_b[1].lease);
    }
    session.run_tail(&tail_args, &tail_leases)?;

    // --- Terminal register operand claims + schedule postfix (`bje_reg_claims`) ---
    let mut cycle_slots = Vec::with_capacity(log_t);
    for br in ram_bits..total {
        cycle_slots.push(
            session.lowered().rounds[br]
                .challenge_slot
                .ok_or(EngineError::Shape("missing cycle challenge slot"))?,
        );
    }
    session.build_eq(
        None,
        Some(&cycle_slots),
        &reg_bound_cycle_eq,
        log_t as u32,
        cyc_lo_bits,
        0,
        None,
    )?;
    let reg_final_in_a = reg_in_a ^ (tail_rounds % 2 == 1);
    let reg_val_pair = if reg_final_in_a {
        &reg_bank_a[1]
    } else {
        &reg_bank_b[1]
    };
    let claims_blocks = if cyc_lo_bits >= 5 && (cycles & ((1usize << cyc_lo_bits) - 1)) == 0 {
        ((cycles >> cyc_lo_bits) as u32).clamp(1, 4096)
    } else {
        grid_blocks(cycles as u64)
    };
    let inline_post = session.lowered().post_grinds.is_empty();
    let claims_op_end = if inline_post {
        session.lowered().commands.len() as u32
    } else {
        post_begin
    };
    let claims_args = RegClaimsArgs {
        operands: inputs.reg_operands.device(),
        eq: reg_bound_cycle_eq.device(),
        val_pair: reg_val_pair.device(),
        ops: session.ops_ptr(),
        data: session.data_ptr(),
        state: session.state_ptr(),
        partials: session.partials_ptr(),
        cycles: cycles as u64,
        hi_offset: 1u64 << cyc_lo_bits,
        lo_bits: cyc_lo_bits,
        bits: reg_bits as u32,
        out_slot: session.lowered().contiguous_output_slot(0, 4)?,
        out_len: 4,
        final_challenge_slot,
        op_begin: post_begin,
        op_end: claims_op_end,
        blocks: claims_blocks,
        address_slots: reg_addr_slots,
    };
    session.submit(
        "bje_reg_claims",
        &[
            &inputs.reg_operands.lease,
            &reg_bound_cycle_eq.lease,
            &reg_val_pair.lease,
        ],
        |stream| {
            // SAFETY: leases cover operands, reg_bound_cycle_eq, reg_val_pair, and core buffers.
            unsafe { ops::bje_reg_claims(&raw const claims_args, stream) }
        },
    )?;
    if !inline_post {
        session.run_post()?;
    }

    session.finish(tail_rounds)
}

/// Chooses `(chunks, chunk_len)` for register checkpoints/scan/decode so `chunk_len`
/// divides `cycles`, aligns with `cycle_split_eq`'s `lo_size` for `log_t >= 3`, and
/// stays a multiple of 4 for `log_t >= 2`.
fn reg_chunk_layout(log_t: usize) -> (usize, usize) {
    let cycles = 1usize << log_t;
    if log_t <= 2 {
        return (1, cycles);
    }
    let (lo_bits, _, _) = split_point_layout(log_t, true);
    let chunk_len = 1usize << lo_bits;
    let chunks = cycles / chunk_len;
    (chunks, chunk_len)
}
