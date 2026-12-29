//! Device batch lifecycle runner: single command/data/state upload, checked safe
//! launch builders with unified lease and aliasing validation, and one batch-boundary
//! receipt readback.

use std::ffi::c_void;
use std::mem::size_of;
use std::ops::Range;
use std::ptr;

use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_transcript::schedule::{EndState, Run, Values};
use jolt_field::{Zero, F128};
use jolt_poly::UnivariatePoly;

use super::decl::{shape_error, MemberSpec, SummandKind};
pub use super::ffi::RoundSink;
use super::ffi::{
    ops, BatchState, EngineCommand, EqJob, FusedRoundArgs, MemberState, MultiPlainQuadArgs,
    MultiPlainQuadShape, MultiPlainQuadTerminalArgs, RawF128, ScheduleOpsArgs, TailArgs,
    TailMember, ABSENT, ACTION_COPY_OUTPUT, ACTION_DIRECT_SINK, ACTION_OPS, ACTION_WRITE_CLAIM,
    FUSED_WRITE_OUT, FUSED_ZERO_HIGH, MAX_DEGREE, MAX_MULTI_SHAPES, MAX_POINT_BITS,
    MAX_TAIL_ROUNDS, MEMBER_CLAIM_KNOWN, MULTI_SHAPE_ACTIVE, MULTI_SHAPE_BIND, MULTI_SHAPE_TOTAL,
    SINK_AT_ONE, SINK_CLAIM_KNOWN, SINK_DEG2_DIRECT, SINK_DIRECT_POLY, SINK_FINISH_ROUND,
    SINK_GRUEN_CUBIC, SINK_GRUEN_FIRST, SINK_OMITTED_LINEAR, SINK_PREWEIGHTED, SINK_RESET_WIRE,
    SINK_SAMPLE_EVAL, TAIL_PRESENT, TAIL_STARTS_GRUEN,
};
use super::plan::{
    grid_blocks, suffix_fields, to_limbs, CoreStorage, EqWindow, ExitOpPlan, LoweredSchedule,
    PositiveGrind, ENGINE_PARTIALS_FIELDS, MAX_BLOCKS, TAIL_PAIRS,
};
use crate::device::schedule::{cuda_memcpy_async, ScheduleError, MEMCPY_DEVICE_TO_DEVICE};
use crate::device::telemetry;
use crate::device::{DeviceTable, ProofContext, RegionLease, SUCCESS};

fn ensure(cond: bool, msg: &'static str) -> Result<(), ScheduleError> {
    if cond {
        Ok(())
    } else {
        Err(shape_error(msg))
    }
}

fn byte_range<T>(
    addr: usize,
    offset: usize,
    count: usize,
) -> Result<(usize, usize), ScheduleError> {
    let off = offset
        .checked_mul(size_of::<T>())
        .ok_or_else(|| shape_error("table byte offset overflow"))?;
    let bytes = count
        .checked_mul(size_of::<T>())
        .ok_or_else(|| shape_error("table byte length overflow"))?;
    let start = addr
        .checked_add(off)
        .ok_or_else(|| shape_error("table address range overflow"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| shape_error("table address range overflow"))?;
    Ok((start, end))
}

fn check_blocks(blocks: u32, stride: usize, cap: usize) -> Result<(), ScheduleError> {
    ensure(
        blocks > 0
            && blocks <= MAX_BLOCKS
            && (blocks as usize)
                .checked_mul(stride)
                .is_some_and(|n| n <= cap),
        "block count exceeds partials scratch capacity",
    )
}

fn ensure_slice(
    offset: usize,
    len: usize,
    cap: usize,
    msg: &'static str,
) -> Result<(), ScheduleError> {
    ensure(offset.checked_add(len).is_some_and(|e| e <= cap), msg)
}

fn ensure_pending_outputs(
    pending: &Range<usize>,
    tail_written: &[(usize, usize)],
    first_output: usize,
    len: usize,
) -> Result<(), ScheduleError> {
    let end = first_output
        .checked_add(len)
        .ok_or_else(|| shape_error("output range overflow"))?;
    ensure(
        len > 0 && first_output >= pending.start && end <= pending.end,
        "output write outside pending absorption span",
    )?;
    ensure(
        !tail_written
            .iter()
            .any(|&(s, e)| first_output < e && s < end),
        "output write overlaps tail terminal outputs",
    )
}

fn check_member_summand(
    member: &MemberSpec,
    local_round: usize,
    summand: SummandKind,
) -> Result<(), ScheduleError> {
    let ok = if summand.is_gruen() {
        member.is_gruen_at(local_round) && member.summand == Some(summand)
    } else {
        !member.is_gruen_at(local_round)
            && (member.summand.is_none() || member.summand == Some(summand))
    };
    ensure(ok, "summand does not match member specification")
}

fn initial_state(
    lowered: &LoweredSchedule,
    initial_claims: &[F128],
    members_addr: u64,
) -> Result<(Vec<MemberState>, BatchState), ScheduleError> {
    let specs = lowered.members();
    ensure(
        initial_claims.len() == specs.len(),
        "initial claim count mismatch",
    )?;
    let coeffs = lowered.coeff_slots();
    let mut members = Vec::with_capacity(specs.len());
    for (idx, (member, &claim)) in specs.iter().zip(initial_claims).enumerate() {
        let (lo, hi) = to_limbs(claim);
        members.push(MemberState {
            scalar: RawF128 { lo: 1, hi: 0 },
            initial_claim: RawF128 { lo, hi },
            coeff_slot: coeffs[idx],
            offset: member.offset as u32,
            end: member.end() as u32,
            gruen_start: member.gruen_start as u32,
            flags: if member.initial_claim_known {
                MEMBER_CLAIM_KNOWN
            } else {
                0
            },
            ..MemberState::default()
        });
    }
    let state = BatchState {
        members: members_addr,
        member_count: specs.len() as u32,
        ..BatchState::default()
    };
    Ok((members, state))
}

fn sink_flags(reset_wire: bool, finish_round: bool, preweighted: bool) -> u32 {
    (if reset_wire { SINK_RESET_WIRE } else { 0 })
        | (if finish_round { SINK_FINISH_ROUND } else { 0 })
        | (if preweighted { SINK_PREWEIGHTED } else { 0 })
}

/// Active member dispatch context passed to [`MemberHooks::run_round`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundStep {
    pub member_idx: usize,
    pub batch_round: usize,
    pub local_round: usize,
    pub reset_wire: bool,
    pub finish_round: bool,
}

/// Stage-specific callbacks driven by [`BatchSession::execute`].
pub trait MemberHooks {
    type Error: From<ScheduleError>;

    fn prepare(&mut self, _session: &mut BatchSession<'_>) -> Result<(), Self::Error> {
        Ok(())
    }
    fn tail_start(&self, session: &BatchSession<'_>) -> usize {
        session.lowered().total_rounds()
    }
    fn run_round(
        &mut self,
        session: &mut BatchSession<'_>,
        step: RoundStep,
    ) -> Result<(), Self::Error>;
    /// Consumer lane: `p2-migrate-router-slots-v2`.
    fn on_exit(
        &mut self,
        _session: &mut BatchSession<'_>,
        _exit_idx: usize,
        _exit: &ExitOpPlan,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Consumer lane: `p2-migrate-outer-v2`.
    fn has_external_terminals(&self) -> bool {
        false
    }
    fn run_tail(
        &mut self,
        _session: &mut BatchSession<'_>,
        _tail_start: usize,
        _inline_post: bool,
    ) -> Result<(), Self::Error> {
        Err(shape_error("tail_start < total_rounds requires run_tail").into())
    }
    /// Consumer lanes: `p2-migrate-outer-v2`, `p2-migrate-router-slots-v2`.
    fn on_terminal(&mut self, _session: &mut BatchSession<'_>) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Consumer lane: `p2-migrate-router-slots-v2`.
    fn before_finish(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Bridges a CPU [`HostedProver`] member into a [`BatchSession`] round-by-round.
/// Consumer lane: `p2-migrate-outer-v2`.
pub struct HostStep<'a> {
    member: &'a mut dyn HostedProver,
    member_idx: usize,
    offset: usize,
    rounds: usize,
    first_output: usize,
    output_len: usize,
    prev_poly: Option<UnivariatePoly<F128>>,
}

impl<'a> HostStep<'a> {
    pub fn new(
        member: &'a mut dyn HostedProver,
        member_idx: usize,
        offset: usize,
        rounds: usize,
        first_output: usize,
        output_len: usize,
    ) -> Self {
        Self {
            member,
            member_idx,
            offset,
            rounds,
            first_output,
            output_len,
            prev_poly: None,
        }
    }

    pub fn run_round(
        &mut self,
        session: &mut BatchSession<'_>,
        step: RoundStep,
    ) -> Result<(), ScheduleError> {
        ensure(
            step.member_idx == self.member_idx,
            "host step member mismatch",
        )?;
        let local = step
            .batch_round
            .checked_sub(self.offset)
            .ok_or_else(|| shape_error("host step batch round precedes offset"))?;
        let (bind, claim) = if local == 0 {
            (None, self.member.input_claim())
        } else {
            let r = session.read_challenge(step.batch_round - 1)?;
            let prev = self
                .prev_poly
                .as_ref()
                .ok_or_else(|| shape_error("missing prev poly"))?;
            (Some(r), prev.evaluate(r))
        };
        let poly = self
            .member
            .prove_round(bind, local, claim)
            .map_err(|_| shape_error("hosted prover round failed"))?;
        let deg = *self
            .member
            .degrees()
            .get(local)
            .ok_or_else(|| shape_error("hosted degree index out of bounds"))?;
        let src = poly.coefficients();
        ensure(
            deg > 0 && deg <= MAX_DEGREE && src.len() <= deg + 1,
            "hosted degree out of bounds",
        )?;
        let mut coeffs = vec![F128::zero(); deg + 1];
        coeffs[..src.len()].copy_from_slice(src);
        session.run_host_round(step, &coeffs, false)?;
        self.prev_poly = Some(poly);
        Ok(())
    }

    pub fn finish_terminal(self, session: &mut BatchSession<'_>) -> Result<F128, ScheduleError> {
        let final_claim = if self.rounds == 0 {
            self.member.input_claim()
        } else {
            let r = session.read_challenge(self.offset + self.rounds - 1)?;
            self.member
                .finish_rounds(r)
                .map_err(|_| shape_error("hosted prover finish failed"))?;
            self.prev_poly
                .as_ref()
                .ok_or_else(|| shape_error("missing final poly"))?
                .evaluate(r)
        };
        let outputs = self
            .member
            .output_claims()
            .map_err(|_| shape_error("hosted output claims failed"))?;
        ensure(
            outputs.len() == self.output_len,
            "hosted output count mismatch",
        )?;
        if !outputs.is_empty() {
            session.write_host_outputs(self.first_output, &outputs)?;
        }
        Ok(final_claim)
    }
}

/// Checked read or write table binding for [`BatchSession::launch_external`].
#[derive(Clone, Copy)]
pub struct TableAccess<'a> {
    lease: &'a RegionLease,
    addr: usize,
    bytes: Option<usize>,
    writable: bool,
    read_only_table: bool,
}

impl<'a> TableAccess<'a> {
    /// Registers `table` for read-only access under verified leases and aliasing checks.
    pub fn read<T>(table: &'a DeviceTable<T>) -> Self {
        Self {
            lease: &table.lease,
            addr: table.device().addr(),
            bytes: table.len().checked_mul(size_of::<T>()),
            writable: false,
            read_only_table: table.is_read_only(),
        }
    }

    /// Registers `table` for writable access (rejects read-only tables and any overlap).
    pub fn write<T>(table: &'a DeviceTable<T>) -> Self {
        Self {
            lease: &table.lease,
            addr: table.device().addr(),
            bytes: table.len().checked_mul(size_of::<T>()),
            writable: true,
            read_only_table: table.is_read_only(),
        }
    }
}

/// Sink mode requested by an external producer kernel in [`ExternalSinkSpec`].
#[derive(Clone, Copy)]
pub enum ExternalSinkMode<'a> {
    /// Gruen cubic sink (`SINK_GRUEN_CUBIC`); leases `tau` as read-only and checks `g_idx < tau.len()`.
    GruenCubic {
        tau: &'a DeviceTable<F128>,
        at_one: bool,
    },
    /// Degree-2 bilinear triple sink (`SINK_DEG2_DIRECT`).
    Deg2Direct,
    /// Direct monomial polynomial sink (`SINK_DIRECT_POLY`, degree `1..=MAX_DEGREE`).
    DirectPoly,
    /// `member_degree + 1` evaluations `[p(0), ..., p(d)]` interpolated on device (`SINK_SAMPLE_EVAL`).
    /// Consumer lane: `p2-migrate-outer-v2`.
    SampleEval,
    /// Compressed wire layout `[c_0, c_2, ..., c_d, c_1]` (`SINK_OMITTED_LINEAR`).
    /// Consumer lane: `p2-migrate-outer-v2`.
    OmittedLinear,
}

/// Checked specification for building a [`RoundSink`] for [`BatchSession::launch_external`].
#[derive(Clone, Copy)]
pub struct ExternalSinkSpec<'a> {
    pub member_idx: usize,
    pub batch_round: usize,
    pub member_degree: u8,
    pub mode: ExternalSinkMode<'a>,
    /// True when the producer already multiplied by the member's batching coefficient (`SINK_PREWEIGHTED`).
    /// Consumer lane: `p2-migrate-outer-v2`.
    pub preweighted: bool,
    pub reset_wire: bool,
    pub finish_round: bool,
    pub blocks: u32,
}

#[derive(Clone, Copy)]
struct VerifiedTable {
    addr: usize,
    end: usize,
    writable: bool,
}

/// Checked view of the CUDA stream, optional [`RoundSink`], schedule slot pointers,
/// and verified caller tables handed to an external producer inside [`BatchSession::launch_external`].
pub struct ExternalLaunch<'a> {
    ctx: &'a ProofContext,
    stream: *mut c_void,
    lowered: &'a LoweredSchedule,
    data_base: *mut c_void,
    tables: &'a [VerifiedTable],
    pending_outputs: Range<usize>,
    tail_written: &'a [(usize, usize)],
    sink: Option<RoundSink>,
}

impl ExternalLaunch<'_> {
    /// CUDA stream handle leased for this launch.
    pub fn stream(&self) -> *mut c_void {
        self.stream
    }

    /// Lowered schedule active for this batch session.
    pub fn lowered(&self) -> &LoweredSchedule {
        self.lowered
    }

    /// Checked [`RoundSink`] built from [`ExternalSinkSpec`], if requested.
    pub fn sink(&self) -> Option<RoundSink> {
        self.sink
    }

    /// Device address of `data[0]` (the schedule fault/status word).
    pub fn fault_ptr(&self) -> *mut c_void {
        self.data_base
    }

    /// Device pointer to the squeezed challenge after `batch_round`.
    pub fn challenge_ptr(&self, batch_round: usize) -> Result<*const c_void, ScheduleError> {
        let slot = self
            .lowered
            .round_challenge_slot(batch_round)
            .ok_or_else(|| shape_error("missing challenge slot for batch round"))?;
        Ok(self
            .data_base
            .wrapping_byte_add(slot as usize * size_of::<F128>())
            .cast_const())
    }

    /// Device pointer to a validated squeezed draw receipt `slot`.
    pub fn draw_ptr(&self, slot: u32) -> Result<*const c_void, ScheduleError> {
        ensure(
            self.lowered.is_draw_slot(slot),
            "invalid squeezed draw slot",
        )?;
        Ok(self
            .data_base
            .wrapping_byte_add(slot as usize * size_of::<F128>())
            .cast_const())
    }

    /// Device pointer to `member_idx`'s frozen round-0 batching coefficient slot.
    pub fn coeff_ptr(&self, member_idx: usize) -> Result<*const c_void, ScheduleError> {
        let slot = *self
            .lowered
            .coeff_slots()
            .get(member_idx)
            .ok_or_else(|| shape_error("member index out of bounds"))?;
        Ok(self
            .data_base
            .wrapping_byte_add(slot as usize * size_of::<F128>())
            .cast_const())
    }

    /// Writable device pointer to `len` contiguous computed output slots starting at `first_output`
    /// within the currently pending output absorption span.
    pub fn output_slot_ptr(
        &self,
        first_output: usize,
        len: usize,
    ) -> Result<*mut c_void, ScheduleError> {
        ensure_pending_outputs(&self.pending_outputs, self.tail_written, first_output, len)?;
        let slot = self.lowered.contiguous_output_slot(first_output, len)?;
        Ok(self
            .data_base
            .wrapping_byte_add(slot as usize * size_of::<F128>()))
    }

    fn check_table<T>(&self, table: &DeviceTable<T>, write: bool) -> Result<(), ScheduleError> {
        ensure(
            self.ctx.same_context(&table.ctx),
            "foreign device table in external launch",
        )?;
        ensure(
            !write || !table.is_read_only(),
            "cannot write to read-only device table",
        )?;
        let (addr, end) = byte_range::<T>(table.device().addr(), 0, table.len())?;
        ensure(
            self.tables
                .iter()
                .any(|t| (!write || t.writable) && addr >= t.addr && end <= t.end),
            "table not registered in external launch",
        )
    }

    /// Returns the device pointer for a table registered in `tables` (or `ExternalSinkMode::GruenCubic::tau`).
    pub fn input<T>(&self, table: &DeviceTable<T>) -> Result<*const c_void, ScheduleError> {
        self.check_table(table, false)?;
        Ok(table.device())
    }

    /// Returns the writable device pointer for a table registered via [`TableAccess::write`].
    pub fn output<T>(&self, table: &DeviceTable<T>) -> Result<*mut c_void, ScheduleError> {
        self.check_table(table, true)?;
        Ok(table.device_mut())
    }
}

/// Source coordinates for [`BatchSession::build_eq`].
#[derive(Clone, Copy)]
pub enum EqSource<'a> {
    Table {
        table: &'a DeviceTable<F128>,
        offset: usize,
    },
    Draws(&'a [u32]),
}

/// Output layout produced by [`BatchSession::build_eq`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqMode {
    SplitPoint { lo_bits: u32 },
    SuffixWindows,
}

/// Optional protected-range weight computation paired with [`EqMode::SplitPoint`].
#[derive(Clone, Copy)]
pub struct EqProtection<'a> {
    pub ranges: &'a DeviceTable<F128>,
    pub gamma: &'a DeviceTable<F128>,
    pub range_count: u32,
    pub pw_out: &'a DeviceTable<F128>,
    pub pw_offset: usize,
}

/// Gruen equality-factoring inputs for [`FusedRoundSpec`].
#[derive(Clone, Copy)]
pub struct FusedGruenSpec<'a> {
    pub tau: &'a DeviceTable<F128>,
    pub eq: &'a DeviceTable<F128>,
    pub window: EqWindow,
    pub at_one: bool,
    pub zero_high: bool,
}

/// Checked specification for one fused bind-and-evaluate round (`bje_round_fused`).
#[derive(Clone, Copy)]
pub struct FusedRoundSpec<'a> {
    pub member_idx: usize,
    pub batch_round: usize,
    pub summand: SummandKind,
    pub from: &'a [&'a DeviceTable<F128>],
    pub to: Option<&'a [&'a DeviceTable<F128>]>,
    pub pairs: u64,
    pub bind_prev: bool,
    pub gruen: Option<FusedGruenSpec<'a>>,
    pub reset_wire: bool,
    pub finish_round: bool,
    pub blocks: Option<u32>,
}

/// Device-resident polynomial payload fed directly into the round sink.
#[derive(Clone, Copy)]
pub enum PolyInput<'a> {
    Monomials {
        coeffs: &'a DeviceTable<F128>,
        offset: usize,
        degree: u8,
    },
    Deg2Direct {
        sums: &'a DeviceTable<F128>,
        offset: usize,
    },
    /// `degree + 1` evaluations `[p(0), ..., p(degree)]` interpolated on device (`SINK_SAMPLE_EVAL`).
    /// Consumer lane: `p2-migrate-outer-v2`.
    SampleEval {
        samples: &'a DeviceTable<F128>,
        offset: usize,
        degree: u8,
    },
    /// Compressed wire layout `[c_0, c_2, ..., c_degree, c_1]` (`SINK_OMITTED_LINEAR`).
    /// Consumer lane: `p2-migrate-outer-v2`.
    OmittedLinear {
        coeffs: &'a DeviceTable<F128>,
        offset: usize,
        degree: u8,
    },
}

/// Checked specification for feeding a producer's device polynomial into the round sink.
#[derive(Clone, Copy)]
pub struct DirectRoundSpec<'a> {
    pub member_idx: usize,
    pub batch_round: usize,
    pub poly: PolyInput<'a>,
    /// True when the payload already carries the member's batching coefficient (`SINK_PREWEIGHTED`).
    /// Consumer lane: `p2-migrate-outer-v2`.
    pub preweighted: bool,
    pub reset_wire: bool,
    pub finish_round: bool,
}

/// One shape's masked `PlainQuad` banks for [`BatchSession::run_multi_plain_quad_round`].
/// Consumer lane: `p2-migrate-router-slots-v2`.
#[derive(Clone, Copy)]
pub struct MultiPlainQuadShapeSpec<'a> {
    pub fold_in: &'a DeviceTable<F128>,
    pub fold_in_offset: usize,
    pub weight_in: &'a DeviceTable<F128>,
    pub weight_in_offset: usize,
    pub fold_out: Option<(&'a DeviceTable<F128>, usize)>,
    pub weight_out: Option<(&'a DeviceTable<F128>, usize)>,
    pub items: u64,
    pub bind: bool,
    pub active: bool,
    pub blocks: Option<u32>,
}

/// Checked specification for one batched multi-shape masked `PlainQuad` round.
/// Consumer lane: `p2-migrate-router-slots-v2`.
#[derive(Clone, Copy)]
pub struct MultiPlainQuadRoundSpec<'a> {
    pub member_idx: usize,
    pub batch_round: usize,
    pub shapes: &'a [MultiPlainQuadShapeSpec<'a>],
    pub shape_state: &'a DeviceTable<F128>,
    pub reset_wire: bool,
    pub finish_round: bool,
}

/// One shape's final fold slice for [`BatchSession::run_multi_plain_quad_terminal`].
/// Consumer lane: `p2-migrate-router-slots-v2`.
#[derive(Clone, Copy)]
pub struct MultiPlainQuadTerminalShape<'a> {
    pub fold: &'a DeviceTable<F128>,
    pub offset: usize,
    pub bind: bool,
}

/// Gruen equality inputs for one member entering [`BatchSession::run_tail`].
#[derive(Clone, Copy)]
pub struct TailGruenSpec<'a> {
    pub tau: &'a DeviceTable<F128>,
    pub eq: &'a DeviceTable<F128>,
    pub windows: &'a [EqWindow],
    pub active_log_t: u32,
}

/// Terminal binding emitted by a tail member into the schedule's computed outputs.
#[derive(Clone, Copy)]
pub struct TailTerminalSpec<'a> {
    pub first_output: usize,
    pub first_col: u32,
    pub lanes: u32,
    pub extra: Option<(&'a DeviceTable<F128>, usize)>,
}

/// Checked specification for one banked member participating in [`BatchSession::run_tail`].
#[derive(Clone, Copy)]
pub struct TailMemberSpec<'a> {
    pub member_idx: usize,
    pub summand: SummandKind,
    pub bank_a: &'a [&'a DeviceTable<F128>],
    pub bank_b: &'a [&'a DeviceTable<F128>],
    pub active_in_a: bool,
    pub pairs: u32,
    pub needs_entry_bind: bool,
    pub gruen: Option<TailGruenSpec<'a>>,
    pub terminal: Option<TailTerminalSpec<'a>>,
}

struct LaunchGuard<'a> {
    ranges: Vec<(usize, usize, bool)>,
    leases: Vec<&'a RegionLease>,
}

impl<'a> LaunchGuard<'a> {
    fn new(session: &BatchSession<'_>) -> Result<Self, ScheduleError> {
        let mut g = Self {
            ranges: Vec::with_capacity(16),
            leases: Vec::with_capacity(10),
        };
        g.push_core(&session.commands, false)?;
        g.push_core(&session.data, true)?;
        g.push_core(&session.state, true)?;
        g.push_core(&session.members, true)?;
        g.push_core(&session.tail_members, true)?;
        g.push_core(&session.partials, true)?;
        Ok(g)
    }

    fn push_core<T>(&mut self, tbl: &DeviceTable<T>, write: bool) -> Result<(), ScheduleError> {
        self.push_slice(tbl, 0, tbl.len(), write)
    }

    fn push_slice<T>(
        &mut self,
        tbl: &DeviceTable<T>,
        offset: usize,
        count: usize,
        write: bool,
    ) -> Result<(), ScheduleError> {
        ensure(
            !write || !tbl.is_read_only(),
            "cannot write to read-only device table",
        )?;
        ensure_slice(offset, count, tbl.len(), "device table slice out of bounds")?;
        let (start, end) = byte_range::<T>(tbl.device().addr(), offset, count)?;
        if start < end {
            self.ranges.push((start, end, !write));
        }
        Ok(())
    }

    fn read<T>(&mut self, tbl: &'a DeviceTable<T>) -> Result<(), ScheduleError> {
        self.read_slice(tbl, 0, tbl.len())
    }

    fn write<T>(&mut self, tbl: &'a DeviceTable<T>) -> Result<(), ScheduleError> {
        self.write_slice(tbl, 0, tbl.len())
    }

    fn read_slice<T>(
        &mut self,
        tbl: &'a DeviceTable<T>,
        offset: usize,
        count: usize,
    ) -> Result<(), ScheduleError> {
        self.push_slice(tbl, offset, count, false)?;
        self.leases.push(&tbl.lease);
        Ok(())
    }

    fn write_slice<T>(
        &mut self,
        tbl: &'a DeviceTable<T>,
        offset: usize,
        count: usize,
    ) -> Result<(), ScheduleError> {
        self.push_slice(tbl, offset, count, true)?;
        self.leases.push(&tbl.lease);
        Ok(())
    }

    fn access(&mut self, access: TableAccess<'a>) -> Result<VerifiedTable, ScheduleError> {
        ensure(
            !access.writable || !access.read_only_table,
            "cannot write to read-only device table",
        )?;
        let bytes = access
            .bytes
            .ok_or_else(|| shape_error("table byte length overflow"))?;
        let end = access
            .addr
            .checked_add(bytes)
            .ok_or_else(|| shape_error("table address range overflow"))?;
        if access.addr < end {
            self.ranges.push((access.addr, end, !access.writable));
        }
        self.leases.push(access.lease);
        Ok(VerifiedTable {
            addr: access.addr,
            end,
            writable: access.writable,
        })
    }

    fn finish(mut self) -> Result<Vec<&'a RegionLease>, ScheduleError> {
        self.ranges.sort_unstable();
        let (mut max_all, mut max_writable) = (0usize, 0usize);
        for (start, end, read_only) in self.ranges {
            ensure(
                start >= if read_only { max_writable } else { max_all },
                "overlapping input/output or aliased output device tables",
            )?;
            max_all = max_all.max(end);
            if !read_only {
                max_writable = max_writable.max(end);
            }
        }
        Ok(self.leases)
    }
}

fn validate_window(
    eq: &DeviceTable<F128>,
    win: EqWindow,
    pairs: u64,
    zero_high: bool,
) -> Result<(), ScheduleError> {
    let total_bits = win
        .lo_bits
        .checked_add(win.hi_bits)
        .ok_or_else(|| shape_error("eq window bit count overflow"))?;
    ensure(
        total_bits as usize <= MAX_POINT_BITS,
        "eq window exceeds MAX_POINT_BITS",
    )?;
    let lo_len = 1u64
        .checked_shl(win.lo_bits)
        .ok_or_else(|| shape_error("eq window lo_bits overflow"))?;
    let hi_len = 1u64
        .checked_shl(win.hi_bits)
        .ok_or_else(|| shape_error("eq window hi_bits overflow"))?;
    let eq_len = eq.len() as u64;
    ensure(
        win.lo_offset
            .checked_add(lo_len)
            .is_some_and(|e| e <= eq_len)
            && win
                .hi_offset
                .checked_add(hi_len)
                .is_some_and(|e| e <= eq_len),
        "eq table shorter than window",
    )?;
    if !zero_high {
        let cap = 1u64
            .checked_shl(total_bits)
            .ok_or_else(|| shape_error("eq window capacity overflow"))?;
        ensure(pairs <= cap, "pairs exceed eq window capacity")?;
    }
    Ok(())
}

/// Active device session for one batch invocation.
pub struct BatchSession<'a> {
    ctx: &'a ProofContext,
    lowered: &'a LoweredSchedule,
    commands: DeviceTable<EngineCommand>,
    data: DeviceTable<F128>,
    state: DeviceTable<BatchState>,
    members: DeviceTable<MemberState>,
    tail_members: DeviceTable<TailMember>,
    partials: DeviceTable<F128>,
    next_exit: usize,
    post_absorbed: bool,
    tail_ran: bool,
    tail_terminals: Vec<(usize, usize)>,
}

impl<'a> BatchSession<'a> {
    /// Uploads commands, encoded input `data`, per-member state, and [`BatchState`] once.
    pub fn start(
        ctx: &'a ProofContext,
        storage: CoreStorage,
        lowered: &'a LoweredSchedule,
        start: &EndState,
        values: &Values,
    ) -> Result<Self, ScheduleError> {
        let (host_data, initial_claims) = lowered.encode_input(start, values)?;
        let member_count = lowered.member_count();
        let members = ctx.reserve(storage.members, member_count)?;
        let (host_members, initial_state) =
            initial_state(lowered, &initial_claims, members.device().addr() as u64)?;
        ctx.write_host(&members, &host_members)?;
        let commands = DeviceTable::from_host(ctx, storage.commands, &lowered.commands)?;
        let data = DeviceTable::from_host(ctx, storage.data, &host_data)?;
        let state = DeviceTable::from_host(ctx, storage.state, &[initial_state])?;
        let tail_members = ctx.reserve(storage.tail_members, member_count)?;
        let partials = ctx.reserve(storage.partials, ENGINE_PARTIALS_FIELDS)?;
        Ok(Self {
            ctx,
            lowered,
            commands,
            data,
            state,
            members,
            tail_members,
            partials,
            next_exit: 0,
            post_absorbed: false,
            tail_ran: false,
            tail_terminals: Vec::new(),
        })
    }

    fn pending_output_range(&self) -> Range<usize> {
        if let Some(exit) = self.lowered.exits.get(self.next_exit) {
            exit.first_output..exit.first_output + exit.output_count
        } else if !self.post_absorbed {
            self.lowered.post_first_output()..self.lowered.output_count()
        } else {
            let end = self.lowered.output_count();
            end..end
        }
    }

    pub fn lowered(&self) -> &'a LoweredSchedule {
        self.lowered
    }

    /// Whether [`Self::run_tail`] has executed in this session.
    pub fn tail_ran(&self) -> bool {
        self.tail_ran
    }

    /// Runs the full batch lifecycle (prefix, prepare, rounds, grinds, exits, tail or terminal,
    /// postfix, overlap hook, and receipt readback) over `hooks`, draining the stream on error.
    pub fn execute<H: MemberHooks>(mut self, hooks: &mut H) -> Result<Run, H::Error> {
        if let Err(err) = self.execute_body(hooks) {
            let _ = self.ctx.sync();
            return Err(err);
        }
        Ok(self.finish()?)
    }

    fn execute_body<H: MemberHooks>(&mut self, hooks: &mut H) -> Result<(), H::Error> {
        self.run_prefix()?;
        hooks.prepare(self)?;
        let total = self.lowered.total_rounds();
        let tail_start = hooks.tail_start(self);
        ensure(tail_start <= total, "tail_start exceeds batch total rounds")?;
        let mut active = Vec::with_capacity(self.lowered.member_count());
        let mut next_exit = 0usize;
        for batch_round in 0..tail_start {
            active.clear();
            for (mi, member) in self.lowered.members().iter().enumerate() {
                if member.is_active(batch_round) {
                    active.push(mi);
                }
            }
            for (pos, &member_idx) in active.iter().enumerate() {
                let local_round = batch_round - self.lowered.members()[member_idx].offset;
                hooks.run_round(
                    self,
                    RoundStep {
                        member_idx,
                        batch_round,
                        local_round,
                        reset_wire: pos == 0,
                        finish_round: pos + 1 == active.len(),
                    },
                )?;
            }
            self.run_round_grinds(batch_round)?;
            while let Some(exit) = self.lowered.exits().get(next_exit).cloned() {
                if exit.after_round != batch_round {
                    break;
                }
                hooks.on_exit(self, next_exit, &exit)?;
                self.run_exit(next_exit)?;
                next_exit += 1;
            }
        }
        let inline_post =
            tail_start < total && self.lowered.can_inline_post() && !hooks.has_external_terminals();
        if tail_start < total {
            hooks.run_tail(self, tail_start, inline_post)?;
        }
        if inline_post {
            ensure(
                self.post_absorbed,
                "inline_post tail did not absorb postfix",
            )?;
        } else {
            hooks.on_terminal(self)?;
            self.run_post()?;
        }
        hooks.before_finish()?;
        Ok(())
    }

    pub(crate) fn ops_ptr(&self) -> *const c_void {
        self.commands.device()
    }

    pub(crate) fn data_ptr(&self) -> *mut c_void {
        self.data.device_mut()
    }

    pub(crate) fn state_ptr(&self) -> *mut BatchState {
        self.state.device_mut().cast::<BatchState>()
    }

    pub(crate) fn partials_ptr(&self) -> *mut c_void {
        self.partials.device_mut()
    }

    fn core_leases(&self) -> [&RegionLease; 6] {
        [
            &self.commands.lease,
            &self.data.lease,
            &self.state.lease,
            &self.members.lease,
            &self.tail_members.lease,
            &self.partials.lease,
        ]
    }

    /// Submits one raw kernel launch with core + caller leases.
    ///
    /// # Safety
    /// Every device pointer dereferenced by `kernel` must be valid, properly aligned,
    /// in bounds, covered by `extra_leases` or core tables, and free of read/write aliasing.
    pub(crate) unsafe fn submit_raw(
        &mut self,
        call: &'static str,
        extra_leases: &[&RegionLease],
        kernel: impl FnOnce(*mut c_void) -> i32,
    ) -> Result<(), ScheduleError> {
        let core = self.core_leases();
        let all = core.into_iter().chain(extra_leases.iter().copied());
        self.ctx.launch_leases(call, all, kernel)?;
        telemetry::called(call);
        Ok(())
    }

    /// Runs the schedule prefix ops (and any prefix cooperative grinds) before round 0.
    pub fn run_prefix(&mut self) -> Result<(), ScheduleError> {
        if self.lowered.prefix_end > 0 {
            self.run_ops_internal(0..self.lowered.prefix_end, 0)?;
        }
        let grinds = self.lowered.prefix_grinds.clone();
        self.run_grinds(&grinds)
    }

    /// Runs any cooperative grinds that follow a completed round's `RoundSink` span.
    pub fn run_round_grinds(&mut self, batch_round: usize) -> Result<(), ScheduleError> {
        let plan = self
            .lowered
            .rounds
            .get(batch_round)
            .ok_or_else(|| shape_error("batch round out of bounds"))?;
        if plan.grinds.is_empty() {
            return Ok(());
        }
        let grinds = plan.grinds.clone();
        self.run_grinds(&grinds)
    }

    /// Runs a mid-batch exit span (computed absorbs, optional `RestartClaim`, and any grinds)
    /// and closes that exit's pending output span.
    pub fn run_exit(&mut self, exit_idx: usize) -> Result<(), ScheduleError> {
        let exit = self
            .lowered
            .exits
            .get(exit_idx)
            .ok_or_else(|| shape_error("exit index out of bounds"))?
            .clone();
        ensure(
            exit_idx == self.next_exit,
            "exit index out of order or already absorbed",
        )?;
        if exit.op_begin < exit.op_end {
            self.run_ops_internal(exit.op_begin..exit.op_end, 0)?;
        }
        self.run_grinds(&exit.grinds)?;
        self.next_exit += 1;
        Ok(())
    }

    /// Runs the schedule postfix ops (`Op::Absorb` of computed outputs through `Finish`)
    /// and closes the postfix output span.
    pub fn run_post(&mut self) -> Result<(), ScheduleError> {
        ensure(
            self.next_exit == self.lowered.exits.len(),
            "cannot absorb postfix before pending mid-batch exits",
        )?;
        ensure(!self.post_absorbed, "postfix outputs already absorbed")?;
        let total = self.lowered.commands.len() as u32;
        let stop = self
            .lowered
            .post_grinds
            .first()
            .map_or(total, |(g, _)| g.op_index);
        if self.lowered.post_begin < stop {
            self.run_ops_internal(self.lowered.post_begin..stop, 0)?;
        }
        let grinds = self.lowered.post_grinds.clone();
        self.run_grinds(&grinds)?;
        self.post_absorbed = true;
        Ok(())
    }

    fn validate_plain_round(
        &self,
        member_idx: usize,
        batch_round: usize,
    ) -> Result<(usize, u8), ScheduleError> {
        let member = self
            .lowered
            .members
            .get(member_idx)
            .ok_or_else(|| shape_error("member index out of bounds"))?;
        ensure(
            member.is_active(batch_round),
            "member is not active on this round",
        )?;
        let local_round = batch_round - member.offset;
        ensure(!member.is_gruen_at(local_round), "plain round expected")?;
        let plan = self
            .lowered
            .rounds
            .get(batch_round)
            .ok_or_else(|| shape_error("batch round out of bounds"))?;
        Ok((
            local_round,
            member.degree_at(local_round).unwrap_or(plan.native_degree),
        ))
    }

    /// Reads the squeezed challenge after `batch_round` back to host via internal scratch.
    /// Consumer lane: `p2-migrate-outer-v2`.
    pub fn read_challenge(&mut self, batch_round: usize) -> Result<F128, ScheduleError> {
        let slot = self
            .lowered
            .round_challenge_slot(batch_round)
            .ok_or_else(|| shape_error("missing challenge slot for batch round"))?;
        let src = self
            .data
            .device()
            .wrapping_byte_add(slot as usize * size_of::<F128>());
        let dst = self.partials.device_mut();
        // SAFETY: `slot` lies in `self.data`, `self.partials` holds >= 1 `F128`, both leased by `submit_raw`.
        unsafe {
            self.submit_raw("bje_read_challenge", &[], |stream| {
                cuda_memcpy_async(dst, src, size_of::<F128>(), MEMCPY_DEVICE_TO_DEVICE, stream)
            })?;
        }
        self.partials
            .to_host_prefix(1)?
            .first()
            .copied()
            .ok_or_else(|| shape_error("empty challenge readback"))
    }

    fn ops_args(&self, action: u32) -> ScheduleOpsArgs {
        ScheduleOpsArgs {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            src: ptr::null(),
            direct_sink: self.empty_sink(),
            op_begin: 0,
            op_end: 0,
            native_width: 0,
            action,
            aux: 0,
            reserved: 0,
        }
    }

    /// # Safety
    /// `src` must point to `len` valid `F128` elements covered by `leases` or core tables,
    /// disjoint from `self.data`.
    unsafe fn submit_copy_output(
        &mut self,
        call: &'static str,
        src: *const c_void,
        out_slot: u32,
        len: u32,
        leases: &[&RegionLease],
    ) -> Result<(), ScheduleError> {
        let args = ScheduleOpsArgs {
            src,
            op_begin: out_slot,
            op_end: len,
            ..self.ops_args(ACTION_COPY_OUTPUT)
        };
        // SAFETY: caller guarantees `src`, `out_slot`, `len`, and `leases`.
        unsafe { self.submit_raw(call, leases, |s| ops::bje_schedule_ops(&raw const args, s)) }
    }

    /// # Safety
    /// `src` must point to `count` valid `F128` elements covered by `leases` or core tables.
    unsafe fn submit_direct_sink(
        &mut self,
        call: &'static str,
        src: *const c_void,
        direct_sink: RoundSink,
        count: u32,
        leases: &[&RegionLease],
    ) -> Result<(), ScheduleError> {
        let args = ScheduleOpsArgs {
            src,
            direct_sink,
            native_width: count,
            ..self.ops_args(ACTION_DIRECT_SINK)
        };
        // SAFETY: caller guarantees `src`, `direct_sink`, `count`, and `leases`.
        unsafe { self.submit_raw(call, leases, |s| ops::bje_schedule_ops(&raw const args, s)) }
    }

    /// Uploads a host-computed monomial polynomial into scratch and feeds it into the round sink.
    /// Consumer lane: `p2-migrate-outer-v2`.
    pub fn run_host_round(
        &mut self,
        step: RoundStep,
        coeffs: &[F128],
        preweighted: bool,
    ) -> Result<(), ScheduleError> {
        let (local_round, max_deg) =
            self.validate_plain_round(step.member_idx, step.batch_round)?;
        ensure(
            coeffs.len() >= 2 && coeffs.len() <= MAX_DEGREE + 1,
            "host coeff count out of bounds",
        )?;
        let degree = (coeffs.len() - 1) as u8;
        ensure(degree <= max_deg, "host round degree exceeds member bound")?;
        self.ctx.write_host(&self.partials, coeffs)?;
        let flags = sink_flags(step.reset_wire, step.finish_round, preweighted);
        let sink = self.make_sink(
            ptr::null(),
            step.member_idx,
            local_round,
            step.batch_round,
            degree,
            SINK_DIRECT_POLY,
            flags,
            1,
        )?;
        // SAFETY: `coeffs` live in `self.partials`; `kActionDirectSink` never writes `sink.partials`.
        unsafe {
            self.submit_direct_sink(
                "bje_schedule_host_round",
                self.partials.device(),
                sink,
                coeffs.len() as u32,
                &[],
            )
        }
    }

    /// Uploads host-computed terminal outputs into contiguous computed slots starting at `first_output`.
    /// Consumer lane: `p2-migrate-outer-v2`.
    pub fn write_host_outputs(
        &mut self,
        first_output: usize,
        values: &[F128],
    ) -> Result<(), ScheduleError> {
        ensure(
            !values.is_empty() && values.len() <= self.partials.len(),
            "invalid host output len",
        )?;
        ensure_pending_outputs(
            &self.pending_output_range(),
            &self.tail_terminals,
            first_output,
            values.len(),
        )?;
        let out_slot = self
            .lowered
            .contiguous_output_slot(first_output, values.len())?;
        self.ctx.write_host(&self.partials, values)?;
        // SAFETY: `values` live in `self.partials` and `out_slot..out_slot + len` lies in `self.data`.
        unsafe {
            self.submit_copy_output(
                "bje_schedule_copy_host_output",
                self.partials.device(),
                out_slot,
                values.len() as u32,
                &[],
            )
        }
    }

    /// Writes `member_idx`'s scaled running claim after `challenge_round` into computed
    /// output `output_index` on device (used for router prefix-exit native claims).
    pub fn write_member_claim(
        &mut self,
        member_idx: usize,
        challenge_round: usize,
        output_index: usize,
    ) -> Result<(), ScheduleError> {
        ensure(
            member_idx < self.lowered.member_count(),
            "member index out of bounds",
        )?;
        ensure_pending_outputs(
            &self.pending_output_range(),
            &self.tail_terminals,
            output_index,
            1,
        )?;
        let challenge_slot = self
            .lowered
            .round_challenge_slot(challenge_round)
            .ok_or_else(|| shape_error("missing challenge slot for member claim"))?;
        let out_slot = self.lowered.output_slot(output_index)?;
        let args = ScheduleOpsArgs {
            op_begin: member_idx as u32,
            op_end: challenge_slot,
            native_width: out_slot,
            aux: challenge_round as u32,
            ..self.ops_args(ACTION_WRITE_CLAIM)
        };
        // SAFETY: member index, challenge slot, and output slot are validated above.
        unsafe {
            self.submit_raw("bje_schedule_write_claim", &[], |s| {
                ops::bje_schedule_ops(&raw const args, s)
            })
        }
    }

    /// Copies `len` device fields from `source[offset..offset + len]` into contiguous computed
    /// output slots starting at `first_output` within the pending output absorption span.
    pub fn write_output_from_table(
        &mut self,
        first_output: usize,
        source: &DeviceTable<F128>,
        offset: usize,
        len: usize,
    ) -> Result<(), ScheduleError> {
        ensure(
            len > 0 && u32::try_from(len).is_ok(),
            "invalid output copy length",
        )?;
        ensure_pending_outputs(
            &self.pending_output_range(),
            &self.tail_terminals,
            first_output,
            len,
        )?;
        ensure_slice(
            offset,
            len,
            source.len(),
            "output copy source out of bounds",
        )?;
        let out_slot = self.lowered.contiguous_output_slot(first_output, len)?;
        let mut guard = LaunchGuard::new(self)?;
        guard.read(source)?;
        let leases = guard.finish()?;
        let src = source
            .device()
            .wrapping_byte_add(offset * size_of::<F128>());
        // SAFETY: source slice and contiguous output slots are validated and non-aliasing.
        unsafe {
            self.submit_copy_output(
                "bje_schedule_copy_output",
                src,
                out_slot,
                len as u32,
                &leases,
            )
        }
    }

    /// Builds either a split point table or concatenated suffix windows via `bje_eq_build`.
    pub fn build_eq(
        &mut self,
        source: EqSource<'_>,
        out: &DeviceTable<F128>,
        bits: u32,
        mode: EqMode,
        protection: Option<EqProtection<'_>>,
    ) -> Result<(), ScheduleError> {
        ensure(
            bits as usize <= MAX_POINT_BITS,
            "eq bit count exceeds MAX_POINT_BITS",
        )?;
        ensure(
            protection.is_none() || bits > 0,
            "eq protection requires positive bit count",
        )?;
        let (mode_code, lo_bits) = match mode {
            EqMode::SplitPoint { lo_bits } => {
                ensure(lo_bits <= bits, "eq lo_bits exceeds bits")?;
                let needed = (1usize << lo_bits) + (1usize << (bits - lo_bits));
                ensure(
                    out.len() >= needed,
                    "eq output table shorter than split layout",
                )?;
                (0u32, lo_bits)
            }
            EqMode::SuffixWindows => {
                ensure(bits > 0, "eq suffix windows require positive bit count")?;
                ensure(
                    protection.is_none(),
                    "eq protection is only supported for SplitPoint mode",
                )?;
                ensure(
                    out.len() >= suffix_fields(bits as usize),
                    "eq output table shorter than suffix windows",
                )?;
                (1u32, 0u32)
            }
        };

        let mut guard = LaunchGuard::new(self)?;
        guard.write(out)?;
        let mut slots = [0u32; MAX_POINT_BITS];
        let (coords_ptr, indirect) = match source {
            EqSource::Draws(ds) => {
                ensure(
                    ds.len() == bits as usize,
                    "draw slot count must equal eq bits",
                )?;
                for (dst, &src) in slots.iter_mut().zip(ds) {
                    ensure(
                        self.lowered.is_draw_slot(src),
                        "invalid squeezed draw slot for eq build",
                    )?;
                    *dst = src;
                }
                (self.data.device(), 1u32)
            }
            EqSource::Table { table, offset } => {
                ensure_slice(
                    offset,
                    bits as usize,
                    table.len(),
                    "eq coordinate slice out of bounds",
                )?;
                guard.read(table)?;
                (
                    table.device().wrapping_byte_add(offset * size_of::<F128>()),
                    0u32,
                )
            }
        };
        let (ranges_ptr, gamma_ptr, range_count, pw_out) = match protection {
            Some(p) => {
                ensure(
                    p.ranges.len() >= p.range_count as usize,
                    "eq ranges shorter than range_count",
                )?;
                ensure(!p.gamma.is_empty(), "eq gamma table is empty")?;
                ensure(
                    p.pw_offset < p.pw_out.len(),
                    "eq pw_out offset out of bounds",
                )?;
                guard.read(p.ranges)?;
                guard.read(p.gamma)?;
                guard.write(p.pw_out)?;
                (
                    p.ranges.device(),
                    p.gamma.device(),
                    p.range_count,
                    p.pw_out
                        .device_mut()
                        .wrapping_byte_add(p.pw_offset * size_of::<F128>()),
                )
            }
            None => (ptr::null(), ptr::null(), 0u32, ptr::null_mut()),
        };
        let leases = guard.finish()?;
        let job = EqJob {
            coords: coords_ptr,
            out: out.device_mut(),
            ranges: ranges_ptr,
            gamma: gamma_ptr,
            pw_out,
            bits,
            lo_bits,
            mode: mode_code,
            indirect,
            range_count,
            reserved: 0,
            draw_slots: slots,
        };
        // SAFETY: all input/output tables are bounds-checked, non-aliasing, and leased.
        unsafe {
            self.submit_raw("bje_eq_build", &leases, |s| {
                ops::bje_eq_build(&raw const job, s)
            })
        }
    }

    /// Launches one checked fused bind-and-evaluate round (`bje_round_fused`).
    pub fn run_fused_round(&mut self, spec: &FusedRoundSpec<'_>) -> Result<(), ScheduleError> {
        let member = self
            .lowered
            .members
            .get(spec.member_idx)
            .ok_or_else(|| shape_error("member index out of bounds"))?;
        ensure(
            member.is_active(spec.batch_round),
            "member is not active on this round",
        )?;
        let local_round = spec.batch_round - member.offset;
        check_member_summand(member, local_round, spec.summand)?;

        let cols = spec.summand.cols();
        ensure(spec.from.len() == cols, "fused from column count mismatch")?;
        ensure(spec.pairs > 0, "fused round requires at least one pair")?;
        let challenge_slot = if spec.bind_prev {
            spec.batch_round
                .checked_sub(1)
                .and_then(|prev| self.lowered.round_challenge_slot(prev))
                .ok_or_else(|| {
                    shape_error("bind_prev requested without preceding round challenge")
                })?
        } else {
            ABSENT
        };

        let mut guard = LaunchGuard::new(self)?;
        let mut sink_flags = if spec.reset_wire { SINK_RESET_WIRE } else { 0 }
            | if spec.finish_round {
                SINK_FINISH_ROUND
            } else {
                0
            };
        let (tau_ptr, eq_ptr, lo_offset, hi_offset, lo_bits, zero_high, mode) =
            if spec.summand.is_gruen() {
                let g = spec
                    .gruen
                    .ok_or_else(|| shape_error("Gruen summand requires gruen spec"))?;
                let g_idx = local_round
                    .checked_sub(member.gruen_start)
                    .ok_or_else(|| shape_error("local round precedes gruen_start"))?;
                ensure(g_idx < g.tau.len(), "tau table shorter than Gruen index")?;
                ensure(
                    !g.zero_high || spec.pairs == 1,
                    "zero_high fused round requires pairs == 1",
                )?;
                validate_window(g.eq, g.window, spec.pairs, g.zero_high)?;
                guard.read(g.tau)?;
                guard.read(g.eq)?;
                if g.at_one {
                    sink_flags |= SINK_AT_ONE;
                }
                if g_idx == 0 {
                    sink_flags |= SINK_GRUEN_FIRST;
                }
                if member.initial_claim_known {
                    sink_flags |= SINK_CLAIM_KNOWN;
                }
                (
                    g.tau.device(),
                    g.eq.device(),
                    g.window.lo_offset,
                    g.window.hi_offset,
                    g.window.lo_bits,
                    g.zero_high,
                    SINK_GRUEN_CUBIC,
                )
            } else {
                ensure(spec.gruen.is_none(), "PlainQuad cannot take a gruen spec")?;
                (ptr::null(), ptr::null(), 0, 0, 0, false, SINK_DEG2_DIRECT)
            };

        let min_from = if zero_high {
            2u64
        } else {
            spec.pairs
                .checked_mul(if spec.bind_prev { 4 } else { 2 })
                .ok_or_else(|| shape_error("fused from length overflow"))?
        };
        let mut from_ptrs = [ptr::null(); 3];
        for (dst, &tbl) in from_ptrs.iter_mut().zip(spec.from) {
            ensure(
                (tbl.len() as u64) >= min_from,
                "fused input bank shorter than pairs",
            )?;
            guard.read(tbl)?;
            *dst = tbl.device();
        }
        let mut to_ptrs = [ptr::null_mut(); 3];
        let mut fused_flags = if zero_high { FUSED_ZERO_HIGH } else { 0 };
        if let Some(to) = spec.to {
            ensure(to.len() == cols, "fused to column count mismatch")?;
            let min_to = if zero_high {
                2u64
            } else {
                spec.pairs
                    .checked_mul(2)
                    .ok_or_else(|| shape_error("fused to length overflow"))?
            };
            for (dst, &tbl) in to_ptrs.iter_mut().zip(to) {
                ensure(
                    (tbl.len() as u64) >= min_to,
                    "fused output bank shorter than pairs",
                )?;
                guard.write(tbl)?;
                *dst = tbl.device_mut();
            }
            fused_flags |= FUSED_WRITE_OUT;
        }
        if let Some(b) = spec.blocks {
            check_blocks(b, 3, self.partials.len())?;
        }
        let blocks = if zero_high {
            1
        } else {
            spec.blocks.unwrap_or_else(|| grid_blocks(spec.pairs))
        };
        check_blocks(blocks, 3, self.partials.len())?;
        let leases = guard.finish()?;

        let sink = self.make_sink(
            tau_ptr,
            spec.member_idx,
            local_round,
            spec.batch_round,
            spec.summand.degree(),
            mode,
            sink_flags,
            blocks,
        )?;
        let args = FusedRoundArgs {
            from: from_ptrs,
            to: to_ptrs,
            eq: eq_ptr,
            lo_offset,
            hi_offset,
            pairs: spec.pairs,
            lo_bits,
            summand: spec.summand as u32,
            challenge_slot,
            flags: fused_flags,
            sink,
        };
        // SAFETY: banks, eq/tau tables, block counts, and leases are validated above.
        unsafe {
            self.submit_raw("bje_round_fused", &leases, |s| {
                ops::bje_round_fused(&raw const args, s)
            })
        }
    }

    /// Batched multi-shape masked `PlainQuad` round (`bje_round_multi_plain_quad`).
    /// Consumer lane: `p2-migrate-router-slots-v2`.
    pub fn run_multi_plain_quad_round(
        &mut self,
        spec: &MultiPlainQuadRoundSpec<'_>,
    ) -> Result<(), ScheduleError> {
        let (local_round, max_deg) =
            self.validate_plain_round(spec.member_idx, spec.batch_round)?;
        ensure(max_deg >= 2, "multi plain quad requires round degree >= 2")?;
        let shape_count = spec.shapes.len();
        ensure(
            shape_count > 0 && shape_count <= MAX_MULTI_SHAPES,
            "invalid multi shape count",
        )?;
        ensure(
            spec.shape_state.len() >= shape_count * 5,
            "shape_state too short",
        )?;
        let first = local_round == 0;
        if !first {
            let _ = spec
                .batch_round
                .checked_sub(1)
                .and_then(|prev| self.lowered.round_challenge_slot(prev))
                .ok_or_else(|| shape_error("missing preceding challenge slot"))?;
        }
        let mut guard = LaunchGuard::new(self)?;
        guard.write(spec.shape_state)?;
        let mut raw_shapes = [MultiPlainQuadShape::zeroed(); MAX_MULTI_SHAPES];
        let mut total_blocks = 0u32;
        for (dst, sh) in raw_shapes.iter_mut().zip(spec.shapes) {
            ensure(
                sh.fold_out.is_some() == sh.bind && sh.weight_out.is_some() == sh.bind,
                "multi plain quad output banks must match bind flag",
            )?;
            let items = usize::try_from(sh.items).map_err(|_| shape_error("items overflow"))?;
            let in_len = items
                .checked_mul(if sh.bind && sh.active { 4 } else { 2 })
                .ok_or_else(|| shape_error("input len overflow"))?;
            let out_len = if !sh.bind {
                0
            } else {
                items
                    .checked_mul(if sh.active { 2 } else { 1 })
                    .ok_or_else(|| shape_error("output len overflow"))?
            };
            guard.read_slice(sh.fold_in, sh.fold_in_offset, in_len)?;
            guard.read_slice(sh.weight_in, sh.weight_in_offset, in_len)?;
            let (fold_out, weight_out) = match (sh.fold_out, sh.weight_out) {
                (Some((f_out, f_off)), Some((w_out, w_off))) => {
                    guard.write_slice(f_out, f_off, out_len)?;
                    guard.write_slice(w_out, w_off, out_len)?;
                    (
                        f_out
                            .device_mut()
                            .wrapping_byte_add(f_off * size_of::<F128>()),
                        w_out
                            .device_mut()
                            .wrapping_byte_add(w_off * size_of::<F128>()),
                    )
                }
                _ => (ptr::null_mut(), ptr::null_mut()),
            };
            let blocks = if items == 0 {
                0
            } else {
                let b = sh.blocks.unwrap_or_else(|| grid_blocks(sh.items));
                ensure(b > 0, "non-empty shape requires blocks > 0")?;
                b
            };
            let first_block = total_blocks;
            total_blocks = total_blocks
                .checked_add(blocks)
                .ok_or_else(|| shape_error("multi block count overflow"))?;
            let mode = (if sh.bind { MULTI_SHAPE_BIND } else { 0 })
                | (if sh.active { MULTI_SHAPE_ACTIVE } else { 0 })
                | (if first { MULTI_SHAPE_TOTAL } else { 0 });
            *dst = MultiPlainQuadShape {
                fold_in: sh
                    .fold_in
                    .device()
                    .wrapping_byte_add(sh.fold_in_offset * size_of::<F128>()),
                weight_in: sh
                    .weight_in
                    .device()
                    .wrapping_byte_add(sh.weight_in_offset * size_of::<F128>()),
                fold_out,
                weight_out,
                items: sh.items,
                first_block,
                blocks,
                mode,
                pad: 0,
            };
        }
        let launch_blocks = total_blocks.max(1);
        check_blocks(launch_blocks, 3, self.partials.len())?;
        let leases = guard.finish()?;
        let flags = sink_flags(spec.reset_wire, spec.finish_round, false);
        // `bje_round_multi_plain_quad_kernel` emits monomials `[c_0, c_1, c_2]` directly.
        let sink = self.make_sink(
            ptr::null(),
            spec.member_idx,
            local_round,
            spec.batch_round,
            2,
            SINK_DIRECT_POLY,
            flags,
            launch_blocks,
        )?;
        let args = MultiPlainQuadArgs {
            shapes: raw_shapes,
            shape_state: spec.shape_state.device_mut(),
            sink,
            shape_count: shape_count as u32,
            blocks: launch_blocks,
            first: u32::from(first),
            pad: 0,
        };
        // SAFETY: per-shape slices, `shape_state`, blocks, and leases are validated above.
        unsafe {
            self.submit_raw("bje_round_multi_plain_quad", &leases, |s| {
                ops::bje_round_multi_plain_quad(&raw const args, s)
            })
        }
    }

    /// Binds final per-shape fold pairs and writes computed outputs starting at `first_output`.
    /// Consumer lane: `p2-migrate-router-slots-v2`.
    pub fn run_multi_plain_quad_terminal(
        &mut self,
        first_output: usize,
        challenge_round: usize,
        shapes: &[MultiPlainQuadTerminalShape<'_>],
    ) -> Result<(), ScheduleError> {
        let shape_count = shapes.len();
        ensure(
            shape_count > 0 && shape_count <= MAX_MULTI_SHAPES,
            "invalid terminal shape count",
        )?;
        ensure_pending_outputs(
            &self.pending_output_range(),
            &self.tail_terminals,
            first_output,
            shape_count,
        )?;
        let challenge_slot = self
            .lowered
            .round_challenge_slot(challenge_round)
            .ok_or_else(|| shape_error("missing challenge slot for multi terminal"))?;
        let out_slot = self
            .lowered
            .contiguous_output_slot(first_output, shape_count)?;
        let mut guard = LaunchGuard::new(self)?;
        let mut folds = [ptr::null(); MAX_MULTI_SHAPES];
        let mut bind_mask = 0u32;
        for (s, sh) in shapes.iter().enumerate() {
            guard.read_slice(sh.fold, sh.offset, if sh.bind { 2 } else { 1 })?;
            folds[s] = sh
                .fold
                .device()
                .wrapping_byte_add(sh.offset * size_of::<F128>());
            if sh.bind {
                bind_mask |= 1u32 << s;
            }
        }
        let leases = guard.finish()?;
        let args = MultiPlainQuadTerminalArgs {
            folds,
            data: self.data_ptr(),
            challenge_slot,
            out_slot,
            shape_count: shape_count as u32,
            bind_mask,
        };
        // SAFETY: per-shape fold slices, challenge slot, output slots, and leases are validated.
        unsafe {
            self.submit_raw("bje_multi_plain_quad_terminal", &leases, |s| {
                ops::bje_multi_plain_quad_terminal(&raw const args, s)
            })
        }
    }

    /// Feeds one checked device polynomial (`Monomials`, `Deg2Direct`, `SampleEval`, or `OmittedLinear`) into the sink.
    pub fn run_direct_round(&mut self, spec: &DirectRoundSpec<'_>) -> Result<(), ScheduleError> {
        let (local_round, max_deg) =
            self.validate_plain_round(spec.member_idx, spec.batch_round)?;
        let (src_table, offset, count, degree, mode) = match spec.poly {
            PolyInput::Deg2Direct { sums, offset } => {
                ensure(max_deg >= 2, "Deg2Direct requires member degree >= 2")?;
                ensure_slice(offset, 3, sums.len(), "Deg2Direct sums buffer too short")?;
                (sums, offset, 3u32, 2u8, SINK_DEG2_DIRECT)
            }
            PolyInput::Monomials {
                coeffs,
                offset,
                degree,
            }
            | PolyInput::SampleEval {
                samples: coeffs,
                offset,
                degree,
            }
            | PolyInput::OmittedLinear {
                coeffs,
                offset,
                degree,
            } => {
                ensure(
                    degree > 0 && usize::from(degree) <= MAX_DEGREE && degree <= max_deg,
                    "direct sink degree outside declared member bound",
                )?;
                let count = usize::from(degree) + 1;
                ensure_slice(offset, count, coeffs.len(), "direct sink buffer too short")?;
                let mode = match spec.poly {
                    PolyInput::Monomials { .. } => SINK_DIRECT_POLY,
                    PolyInput::SampleEval { .. } => SINK_SAMPLE_EVAL,
                    PolyInput::OmittedLinear { .. } => SINK_OMITTED_LINEAR,
                    PolyInput::Deg2Direct { .. } => SINK_DEG2_DIRECT,
                };
                (coeffs, offset, count as u32, degree, mode)
            }
        };
        let mut guard = LaunchGuard::new(self)?;
        guard.read(src_table)?;
        let leases = guard.finish()?;
        let flags = sink_flags(spec.reset_wire, spec.finish_round, spec.preweighted);
        let sink = self.make_sink(
            ptr::null(),
            spec.member_idx,
            local_round,
            spec.batch_round,
            degree,
            mode,
            flags,
            1,
        )?;
        let src = src_table
            .device()
            .wrapping_byte_add(offset * size_of::<F128>());
        // SAFETY: source slice, degree, and leases are validated above.
        unsafe { self.submit_direct_sink("bje_schedule_direct_round", src, sink, count, &leases) }
    }

    /// Runs an external producer kernel (such as stage-specific outer/router kernels or
    /// joint-outer BitZ sparse, `FoldedReduction`, and `RecordCore` producers) under verified
    /// table leases, aliasing checks, optional checked [`RoundSink`], and checked slot pointers.
    ///
    /// # Safety
    /// Kernels launched inside `launch` must only dereference pointers returned by
    /// [`ExternalLaunch`] within each table's declared length and access mode on `stream`.
    pub unsafe fn launch_external(
        &mut self,
        call: &'static str,
        sink: Option<ExternalSinkSpec<'_>>,
        tables: &[TableAccess<'_>],
        launch: impl FnOnce(&ExternalLaunch<'_>) -> Result<i32, ScheduleError>,
    ) -> Result<(), ScheduleError> {
        let mut guard = LaunchGuard::new(self)?;
        let mut verified = Vec::with_capacity(tables.len() + usize::from(sink.is_some()));
        let checked_sink = match sink {
            Some(s) => {
                let member = self
                    .lowered
                    .members
                    .get(s.member_idx)
                    .ok_or_else(|| shape_error("member index out of bounds"))?;
                ensure(
                    member.is_active(s.batch_round),
                    "member is not active on this round",
                )?;
                let local_round = s.batch_round - member.offset;
                let plan = self
                    .lowered
                    .rounds
                    .get(s.batch_round)
                    .ok_or_else(|| shape_error("batch round out of bounds"))?;
                let max_deg = member.degree_at(local_round).unwrap_or(plan.native_degree);
                let mut flags = sink_flags(s.reset_wire, s.finish_round, s.preweighted);
                let (tau_ptr, mode, fields_per_block) = match s.mode {
                    ExternalSinkMode::GruenCubic { tau, at_one } => {
                        ensure(!s.preweighted, "GruenCubic sink cannot be preweighted")?;
                        ensure(
                            member.is_gruen_at(local_round) && s.member_degree == 3,
                            "GruenCubic sink requires a Gruen round with degree 3",
                        )?;
                        let g_idx = local_round
                            .checked_sub(member.gruen_start)
                            .ok_or_else(|| shape_error("local round precedes gruen_start"))?;
                        ensure(g_idx < tau.len(), "tau table shorter than Gruen index")?;
                        verified.push(guard.access(TableAccess::read(tau))?);
                        if at_one {
                            flags |= SINK_AT_ONE;
                        }
                        if g_idx == 0 {
                            flags |= SINK_GRUEN_FIRST;
                        }
                        if member.initial_claim_known {
                            flags |= SINK_CLAIM_KNOWN;
                        }
                        (tau.device(), SINK_GRUEN_CUBIC, 3usize)
                    }
                    ExternalSinkMode::Deg2Direct => {
                        ensure(
                            !member.is_gruen_at(local_round)
                                && max_deg >= 2
                                && s.member_degree == 2,
                            "Deg2Direct sink requires a plain round with degree >= 2",
                        )?;
                        (ptr::null(), SINK_DEG2_DIRECT, 3usize)
                    }
                    ExternalSinkMode::DirectPoly
                    | ExternalSinkMode::SampleEval
                    | ExternalSinkMode::OmittedLinear => {
                        ensure(
                            !member.is_gruen_at(local_round)
                                && s.member_degree > 0
                                && usize::from(s.member_degree) <= MAX_DEGREE
                                && s.member_degree <= max_deg,
                            "external plain sink degree outside member bound",
                        )?;
                        let mode = match s.mode {
                            ExternalSinkMode::DirectPoly => SINK_DIRECT_POLY,
                            ExternalSinkMode::SampleEval => SINK_SAMPLE_EVAL,
                            ExternalSinkMode::OmittedLinear => SINK_OMITTED_LINEAR,
                            ExternalSinkMode::GruenCubic { .. } | ExternalSinkMode::Deg2Direct => {
                                SINK_DIRECT_POLY
                            }
                        };
                        (ptr::null(), mode, usize::from(s.member_degree) + 1)
                    }
                };
                check_blocks(s.blocks, fields_per_block, self.partials.len())?;
                Some(self.make_sink(
                    tau_ptr,
                    s.member_idx,
                    local_round,
                    s.batch_round,
                    s.member_degree,
                    mode,
                    flags,
                    s.blocks,
                )?)
            }
            None => None,
        };
        for &access in tables {
            verified.push(guard.access(access)?);
        }
        let leases = guard.finish()?;

        let core = self.core_leases();
        let all = core.into_iter().chain(leases.iter().copied());
        let ctx = self.ctx;
        let lowered = self.lowered;
        let data_base = self.data.device_mut();
        let pending_outputs = self.pending_output_range();
        let tail_written = &self.tail_terminals;
        let mut callback_err = None;
        let submit = self.ctx.launch_leases(call, all, |stream| {
            let view = ExternalLaunch {
                ctx,
                stream,
                lowered,
                data_base,
                tables: &verified,
                pending_outputs: pending_outputs.clone(),
                tail_written,
                sink: checked_sink,
            };
            match launch(&view) {
                Ok(status) => status,
                Err(err) => {
                    callback_err = Some(err);
                    SUCCESS
                }
            }
        });
        if let Some(err) = callback_err {
            return Err(err);
        }
        submit?;
        telemetry::called(call);
        Ok(())
    }

    /// Launches the universal single-CTA tail kernel (`bje_tail_run`) across `start_batch_round..total_rounds`.
    pub fn run_tail(
        &mut self,
        start_batch_round: usize,
        specs: &[TailMemberSpec<'_>],
        inline_post: bool,
    ) -> Result<(), ScheduleError> {
        ensure(!self.post_absorbed, "postfix outputs already absorbed")?;
        ensure(!self.tail_ran, "tail already executed for this session")?;
        ensure(
            self.next_exit == self.lowered.exits.len(),
            "cannot run tail before absorbing pending mid-batch exits",
        )?;
        let total_rounds = self.lowered.rounds.len();
        ensure(
            start_batch_round < total_rounds,
            "tail start must precede total rounds",
        )?;
        let num_tail_rounds = total_rounds - start_batch_round;
        ensure(
            num_tail_rounds <= MAX_TAIL_ROUNDS,
            "tail round count exceeds MAX_TAIL_ROUNDS",
        )?;
        ensure(
            !inline_post || self.lowered.can_inline_post(),
            "cannot inline post-round ops that include cooperative grinds",
        )?;
        ensure(
            !self
                .lowered
                .exits
                .iter()
                .any(|e| e.after_round >= start_batch_round),
            "tail rounds cannot span a mid-batch exit",
        )?;

        let mut round_op_begin = [0u32; MAX_TAIL_ROUNDS];
        let mut round_op_end = [0u32; MAX_TAIL_ROUNDS];
        let mut round_joint_degree = [0u32; MAX_TAIL_ROUNDS];
        let mut round_prev_challenge = [ABSENT; MAX_TAIL_ROUNDS];
        for step in 0..num_tail_rounds {
            let br = start_batch_round + step;
            let plan = &self.lowered.rounds[br];
            ensure(
                plan.grinds.is_empty(),
                "tail rounds cannot include cooperative grinds",
            )?;
            round_op_begin[step] = plan.op_begin;
            round_op_end[step] = plan.op_end;
            round_joint_degree[step] = u32::from(plan.native_degree);
            round_prev_challenge[step] = br
                .checked_sub(1)
                .and_then(|prev| self.lowered.rounds[prev].challenge_slot)
                .unwrap_or(ABSENT);
        }

        let mut guard = LaunchGuard::new(self)?;
        let member_count = self.lowered.member_count();
        let mut host_members = vec![TailMember::empty(); member_count];
        let mut seen = vec![false; member_count];
        let mut terminal_ranges = Vec::with_capacity(specs.len());
        for spec in specs {
            let (tm, term_range) = self.encode_tail_member(
                start_batch_round,
                total_rounds,
                spec,
                &mut seen,
                &mut guard,
            )?;
            host_members[spec.member_idx] = tm;
            if let Some(range) = term_range {
                terminal_ranges.push(range);
            }
        }
        for (mi, member) in self.lowered.members.iter().enumerate() {
            ensure(
                member.is_scalar() || member.end() <= start_batch_round || seen[mi],
                "missing tail specification for active member",
            )?;
        }
        terminal_ranges.sort_unstable();
        for pair in terminal_ranges.windows(2) {
            ensure(
                pair[0].1 <= pair[1].0,
                "overlapping tail terminal output intervals",
            )?;
        }
        let leases = guard.finish()?;
        self.ctx.write_host(&self.tail_members, &host_members)?;

        let (post_op_begin, post_op_end) = if inline_post {
            (self.lowered.post_begin(), self.lowered.command_count())
        } else {
            (0, 0)
        };
        let args = TailArgs {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            members: self.tail_members.device_mut().cast::<TailMember>(),
            round_op_begin,
            round_op_end,
            round_joint_degree,
            round_prev_challenge,
            start_batch_round: start_batch_round as u32,
            num_tail_rounds: num_tail_rounds as u32,
            post_op_begin,
            post_op_end,
        };
        // SAFETY: member banks, eq/tau tables, outputs, and dynamic TailMember table are validated.
        unsafe {
            self.submit_raw("bje_tail_run", &leases, |s| {
                ops::bje_tail_run(&raw const args, s)
            })?;
        }
        self.tail_ran = true;
        self.tail_terminals = terminal_ranges;
        if inline_post {
            self.post_absorbed = true;
        }
        Ok(())
    }

    /// Performs the single batch-boundary receipt readback and decodes the [`Run`].
    pub fn finish(self) -> Result<Run, ScheduleError> {
        let receipt = self.data.to_host_prefix(self.data.len())?;
        self.lowered.decode_receipt(&receipt)
    }

    /// Builds a checked [`RoundSink`] populated with core pointers and native wire degree.
    #[expect(clippy::too_many_arguments, reason = "explicit RoundSink fields")]
    pub(crate) fn make_sink(
        &self,
        tau: *const c_void,
        member_idx: usize,
        local_round: usize,
        batch_round: usize,
        member_degree: u8,
        mode: u32,
        flags: u32,
        blocks: u32,
    ) -> Result<RoundSink, ScheduleError> {
        ensure(
            member_idx < self.lowered.member_count(),
            "member index out of bounds",
        )?;
        let plan = self
            .lowered
            .rounds
            .get(batch_round)
            .ok_or_else(|| shape_error("batch round out of bounds"))?;
        ensure(
            member_degree > 0 && member_degree <= plan.native_degree,
            "member degree exceeds round native degree",
        )?;
        ensure(
            blocks > 0 && blocks <= MAX_BLOCKS,
            "sink block count out of bounds",
        )?;
        let prev_challenge_slot = batch_round
            .checked_sub(1)
            .and_then(|prev| self.lowered.rounds[prev].challenge_slot)
            .unwrap_or(ABSENT);
        Ok(RoundSink {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            partials: self.partials_ptr(),
            tau,
            member_idx: member_idx as u32,
            local_round: local_round as u32,
            batch_round: batch_round as u32,
            joint_degree: u32::from(plan.native_degree),
            member_degree: u32::from(member_degree),
            prev_challenge_slot,
            op_begin: plan.op_begin,
            op_end: plan.op_end,
            mode,
            flags,
            blocks,
            reserved: 0,
        })
    }

    fn encode_tail_member<'b>(
        &self,
        start_batch_round: usize,
        total_rounds: usize,
        spec: &TailMemberSpec<'b>,
        seen: &mut [bool],
        guard: &mut LaunchGuard<'b>,
    ) -> Result<(TailMember, Option<(usize, usize)>), ScheduleError> {
        let member = self
            .lowered
            .members
            .get(spec.member_idx)
            .ok_or_else(|| shape_error("tail member index out of bounds"))?;
        ensure(
            !seen[spec.member_idx],
            "duplicate tail member specification",
        )?;
        seen[spec.member_idx] = true;
        ensure(
            !member.is_scalar(),
            "scalar member cannot be passed as a banked tail member",
        )?;
        let first_br = start_batch_round.max(member.offset);
        let last_br = total_rounds.min(member.end());
        ensure(
            first_br < last_br,
            "tail member has no active rounds in tail range",
        )?;
        let active_rounds = last_br - first_br;
        for br in first_br..last_br {
            check_member_summand(member, br - member.offset, spec.summand)?;
            ensure(
                spec.summand.degree() <= self.lowered.rounds[br].native_degree,
                "tail summand degree exceeds round native degree",
            )?;
        }

        let cols = spec.summand.cols();
        ensure(
            spec.bank_a.len() == cols && spec.bank_b.len() == cols,
            "tail bank column count mismatch",
        )?;
        ensure(
            spec.pairs > 0 && u64::from(spec.pairs) <= TAIL_PAIRS,
            "tail pairs outside 1..=TAIL_PAIRS",
        )?;
        ensure(
            !spec.needs_entry_bind
                || first_br
                    .checked_sub(1)
                    .and_then(|p| self.lowered.round_challenge_slot(p))
                    .is_some(),
            "tail needs_entry_bind requested without preceding challenge",
        )?;

        let mut lo_offsets = [0u64; MAX_TAIL_ROUNDS];
        let mut hi_offsets = [0u64; MAX_TAIL_ROUNDS];
        let mut lo_bits = [0u32; MAX_TAIL_ROUNDS];
        let (tau_addr, eq_addr, active_log_t, g_start_opt, flags) = if spec.summand.is_gruen() {
            let g = spec
                .gruen
                .ok_or_else(|| shape_error("Gruen tail member requires gruen spec"))?;
            let first_local = first_br - member.offset;
            let g_start = first_local
                .checked_sub(member.gruen_start)
                .ok_or_else(|| shape_error("tail starts before gruen_start"))?;
            ensure(
                g_start + active_rounds - 1 < g.tau.len(),
                "tail tau table too short",
            )?;
            ensure(
                g.windows.len() >= active_rounds,
                "tail eq windows shorter than active rounds",
            )?;
            let mut step_pairs = u64::from(spec.pairs);
            for s in 0..active_rounds {
                let zh = g_start + s >= g.active_log_t as usize;
                let w = g.windows[s];
                validate_window(g.eq, w, if zh { 1 } else { step_pairs }, zh)?;
                lo_offsets[s] = w.lo_offset;
                hi_offsets[s] = w.hi_offset;
                lo_bits[s] = w.lo_bits;
                step_pairs = if step_pairs > 1 { step_pairs >> 1 } else { 1 };
            }
            guard.read(g.tau)?;
            guard.read(g.eq)?;
            let f = TAIL_PRESENT
                | if first_local == member.gruen_start {
                    TAIL_STARTS_GRUEN
                } else {
                    0
                };
            (
                g.tau.device().addr() as u64,
                g.eq.device().addr() as u64,
                g.active_log_t,
                Some((g_start, g.active_log_t as usize)),
                f,
            )
        } else {
            ensure(
                spec.gruen.is_none(),
                "PlainQuad tail cannot take gruen spec",
            )?;
            (0u64, 0u64, 0u32, None, TAIL_PRESENT)
        };

        let (mut min_a, mut min_b) = (0usize, 0usize);
        let mut sim_pairs = spec.pairs as usize;
        let mut sim_in_a = spec.active_in_a;
        let mut sim_bind = spec.needs_entry_bind;
        for s in 0..active_rounds {
            let zh = g_start_opt.is_some_and(|(gs, alt)| gs + s >= alt);
            let p = if zh { 1 } else { sim_pairs };
            let read_len = if zh {
                2
            } else if sim_bind {
                p.checked_mul(4)
                    .ok_or_else(|| shape_error("tail bank length overflow"))?
            } else {
                p.checked_mul(2)
                    .ok_or_else(|| shape_error("tail bank length overflow"))?
            };
            let write_len = if zh {
                2
            } else if sim_bind {
                p.checked_mul(2)
                    .ok_or_else(|| shape_error("tail bank length overflow"))?
            } else {
                0
            };
            if sim_in_a {
                min_a = min_a.max(read_len);
                min_b = min_b.max(write_len);
            } else {
                min_b = min_b.max(read_len);
                min_a = min_a.max(write_len);
            }
            if sim_bind || zh {
                sim_in_a = !sim_in_a;
            }
            sim_bind = true;
            sim_pairs = if p > 1 { p >> 1 } else { 1 };
        }
        if spec.terminal.is_some() {
            if sim_in_a {
                min_a = min_a.max(2);
            } else {
                min_b = min_b.max(2);
            }
        }
        let (mut bank_a, mut bank_b) = ([0u64; 3], [0u64; 3]);
        for k in 0..cols {
            ensure(
                spec.bank_a[k].len() >= min_a && spec.bank_b[k].len() >= min_b,
                "tail bank table shorter than required",
            )?;
            guard.write(spec.bank_a[k])?;
            guard.write(spec.bank_b[k])?;
            bank_a[k] = spec.bank_a[k].device_mut().addr() as u64;
            bank_b[k] = spec.bank_b[k].device_mut().addr() as u64;
        }

        let (out_slot, lanes, first_col, extra_addr, chal, term_range) = match spec.terminal {
            Some(t) => {
                ensure(
                    t.lanes > 0
                        && (t.first_col as usize)
                            .checked_add(t.lanes as usize)
                            .is_some_and(|e| e <= cols),
                    "tail terminal column slice out of bounds",
                )?;
                let post_range = self.lowered.post_first_output()..self.lowered.output_count();
                ensure_pending_outputs(&post_range, &[], t.first_output, t.lanes as usize)?;
                let out_slot = self
                    .lowered
                    .contiguous_output_slot(t.first_output, t.lanes as usize)?;
                let chal = self
                    .lowered
                    .round_challenge_slot(member.end() - 1)
                    .ok_or_else(|| shape_error("missing terminal challenge slot"))?;
                let extra_addr = match t.extra {
                    Some((tbl, off)) => {
                        ensure(off < tbl.len(), "tail terminal extra offset out of bounds")?;
                        guard.read(tbl)?;
                        tbl.device()
                            .wrapping_byte_add(off * size_of::<F128>())
                            .addr() as u64
                    }
                    None => 0u64,
                };
                (
                    out_slot,
                    t.lanes,
                    t.first_col,
                    extra_addr,
                    chal,
                    Some((t.first_output, t.first_output + t.lanes as usize)),
                )
            }
            None => (ABSENT, 0, 0, 0, ABSENT, None),
        };

        Ok((
            TailMember {
                bank_a,
                bank_b,
                tau: tau_addr,
                eq: eq_addr,
                terminal_extra: extra_addr,
                lo_offsets,
                hi_offsets,
                lo_bits,
                pairs: spec.pairs,
                cols: cols as u32,
                summand: spec.summand as u32,
                active_in_a: u32::from(spec.active_in_a),
                local_step: 0,
                active_log_t,
                terminal_out_slot: out_slot,
                terminal_lanes: lanes,
                terminal_first_col: first_col,
                needs_entry_bind: u32::from(spec.needs_entry_bind),
                flags,
                terminal_challenge_slot: chal,
            },
            term_range,
        ))
    }

    fn run_ops_internal(
        &mut self,
        ops_range: Range<u32>,
        native_width: u32,
    ) -> Result<(), ScheduleError> {
        if ops_range.is_empty() {
            return Ok(());
        }
        let args = ScheduleOpsArgs {
            op_begin: ops_range.start,
            op_end: ops_range.end,
            native_width,
            ..self.ops_args(ACTION_OPS)
        };
        // SAFETY: ops_range is derived from LoweredSchedule and core leases cover all pointers.
        unsafe {
            self.submit_raw("bje_schedule_ops", &[], |s| {
                ops::bje_schedule_ops(&raw const args, s)
            })
        }
    }

    fn run_grinds(&mut self, grinds: &[(PositiveGrind, Range<u32>)]) -> Result<(), ScheduleError> {
        for &(grind, ref after) in grinds {
            let ops_ptr = self.commands.device().cast::<EngineCommand>();
            let data_ptr = self.data_ptr();
            let state_ptr = self.state_ptr();
            let scratch_ptr = self.partials_ptr();
            let sms = self.ctx.device().multiprocessors;
            // SAFETY: core leases cover ops/data/state and partials holds the grind scratch.
            unsafe {
                self.submit_raw("bje_schedule_grind", &[], |stream| {
                    ops::bje_schedule_grind(
                        ops_ptr,
                        grind.op_index,
                        data_ptr,
                        state_ptr,
                        scratch_ptr,
                        sms,
                        grind.bits,
                        stream,
                    )
                })?;
            }
            if !after.is_empty() {
                self.run_ops_internal(after.clone(), 0)?;
            }
        }
        Ok(())
    }

    fn empty_sink(&self) -> RoundSink {
        RoundSink {
            ops: self.ops_ptr(),
            data: self.data_ptr(),
            state: self.state_ptr(),
            partials: self.partials_ptr(),
            tau: ptr::null(),
            member_idx: 0,
            local_round: 0,
            batch_round: 0,
            joint_degree: 0,
            member_degree: 0,
            prev_challenge_slot: ABSENT,
            op_begin: 0,
            op_end: 0,
            mode: 0,
            flags: 0,
            blocks: 1,
            reserved: 0,
        }
    }
}
