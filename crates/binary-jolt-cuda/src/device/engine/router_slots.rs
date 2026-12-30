//! Engine-driven `router.slots` batch over `cuda/engine/router_slots.cu` and
//! `cuda/engine/round.cu` (`bje_round_multi_plain_quad` / `bje_multi_plain_quad_terminal`).

#[cfg(feature = "cuda")]
use std::mem::size_of;
#[cfg(feature = "cuda")]
use std::ptr;

use binary_jolt_kernels::router::shape::RouterShape;
use binary_jolt_prover::stages::hosted::device::BridgeGatherSpec;
use binary_jolt_transcript::schedule::{EndState, Failure, Run, Schedule, Values};
use binary_jolt_verifier::bitz::bridge::slots::GATHER_DEGREES;
use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
use jolt_field::F128;

use super::{define_tables, ChunkStorage, LoweredSchedule};
use crate::device::budget::ROUTER_SLOTS;
use crate::device::plan::StaticInput;
use crate::device::schedule::router_slots::{
    validate_gather, CrossingMaps, FoldProgram, PrefixPlan, ResidentGatherPlan,
    ResidentPrefixTables, SHAPES,
};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ExpandedTrace, PlanError, ProofContext, Shape};

#[cfg(feature = "cuda")]
use super::ffi::{ops, RouterSlotsGatherExitArgs, RouterSlotsGatherRoundArgs};
#[cfg(feature = "cuda")]
use super::{
    BatchSession, ChunkTranscript, ExitOpPlan, ExternalSinkMode, ExternalSinkSpec, MemberHooks,
    MultiPlainQuadRoundSpec, MultiPlainQuadShapeSpec, MultiPlainQuadTerminalShape, RoundStep,
    TableAccess,
};
#[cfg(feature = "cuda")]
use crate::device::context::lock;
#[cfg(feature = "cuda")]
use crate::device::schedule::router_slots::{Addresses, Resident};

#[cfg(feature = "cuda")]
const ROUND_THREADS: usize = 256;
#[cfg(feature = "cuda")]
const SHAPE_BLOCKS: usize = 256;
const SHAPE_STATE_FIELDS: usize = SHAPES * 5;
#[cfg(feature = "cuda")]
const MISSING_EXPANSION: ScheduleError = ScheduleError::Unsupported {
    op_index: 0,
    op: "a proof session without an expanded trace",
};

define_tables! {
    struct SlotsTables / LiveSlotsTables / SlotsLens {
        core: CoreStorage,
        id_only fold: F128,
        fold_half: F128,
        weight: F128,
        weight_half: F128,
        shape_state: F128,
        id_only eq: F128,
        id_only static(StaticInput::Router) program: F128,
        output_weights: F128,
        id_only fold_partials: F128,
    }
}

define_tables! {
    struct PrefixTables / LivePrefixTables / PrefixLens {
        id_only fields: F128,
        receipt: F128,
    }
}

/// One `router.slots` batch invocation's point, output weights, and transcript inputs.
#[derive(Clone, Copy)]
pub struct RouterSlotsRunInputs<'a> {
    pub r_1: &'a [F128],
    pub output_weights: &'a [F128],
    pub start: &'a EndState,
    pub values: &'a Values,
}

/// Hosted prefix source for a `router.slots` batch invocation.
pub enum RouterSlotsPrefix<'a> {
    None,
    Gathers(&'a [BridgeGatherSpec<'a>]),
    Resident(&'a ResidentPrefixTables),
    Bound(DeviceTable<F128>, &'a ResidentGatherPlan),
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
struct ShapeAt {
    len: usize,
    bound: usize,
    bind: bool,
    active: bool,
}

#[cfg(feature = "cuda")]
fn shape_at_occupied(occupied: &[usize], round: usize) -> ShapeAt {
    let bind = round > 0 && occupied.binary_search(&(round - 1)).is_ok();
    let bound = occupied.partition_point(|&slot| slot < round) - usize::from(bind);
    ShapeAt {
        len: 1 << (occupied.len() - bound),
        bound,
        bind,
        active: occupied.binary_search(&round).is_ok(),
    }
}

#[cfg(feature = "cuda")]
fn round_items(at: ShapeAt, round: usize) -> usize {
    let pairs = at.len / 2;
    match (at.bind, at.active) {
        (true, true) => pairs / 2,
        (true, false) => pairs,
        (false, active) if active || round == 0 => pairs,
        (false, _) => 0,
    }
}

#[derive(Clone, Debug)]
struct PrefixLayout {
    plan: PrefixPlan,
    tables: PrefixTables,
    pairs: u32,
}

#[cfg(feature = "cuda")]
struct PreparedPrefix {
    fields: DeviceTable<F128>,
    receipt: DeviceTable<F128>,
    pairs: u32,
    plan: PrefixPlan,
}

#[cfg(feature = "cuda")]
#[derive(Debug)]
pub(crate) struct PendingFold {
    fields: DeviceTable<F128>,
    program: DeviceTable<F128>,
    digest: [u8; 32],
    r_1: Vec<F128>,
    maps: Option<CrossingMaps>,
}

/// Planned arena tables, lowered schedule, and shape geometry for `router.slots`.
#[derive(Debug)]
pub struct RouterSlotsBatch {
    schedule: Schedule,
    #[cfg(feature = "cuda")]
    lowered: LoweredSchedule,
    tables: SlotsTables,
    prefix: Option<PrefixLayout>,
    shapes: Vec<RouterShape>,
    #[cfg(feature = "cuda")]
    occupied: [Vec<usize>; SHAPES],
    offsets: [usize; SHAPES + 1],
    program_fields: usize,
    #[cfg(feature = "cuda")]
    output_weights_len: usize,
    #[cfg(feature = "cuda")]
    log_t: usize,
}

impl RouterSlotsBatch {
    /// Declares a native-only `router.slots` batch in `shape`.
    pub fn declare(
        shape: &mut Shape,
        schedule: Schedule,
        shapes: &[RouterShape],
        program_fields: usize,
    ) -> Result<Self, ScheduleError> {
        Self::declare_with_prefix(shape, schedule, shapes, program_fields, None)
    }

    /// Declares a `router.slots` batch with room for `prefix_members` hosted prefix
    /// gathers and `prefix_pairs` total gather factor pairs.
    pub fn declare_prefix(
        shape: &mut Shape,
        schedule: Schedule,
        shapes: &[RouterShape],
        program_fields: usize,
        prefix_members: usize,
        prefix_pairs: usize,
    ) -> Result<Self, ScheduleError> {
        Self::declare_with_prefix(
            shape,
            schedule,
            shapes,
            program_fields,
            Some((prefix_members, prefix_pairs)),
        )
    }

    fn declare_with_prefix(
        shape: &mut Shape,
        schedule: Schedule,
        shapes: &[RouterShape],
        program_fields: usize,
        gather_prefix: Option<(usize, usize)>,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if shapes.len() != SHAPES {
            return Err(refuse());
        }
        let log_outputs = shapes[0].log_outputs();
        if !shapes
            .iter()
            .all(|s| s.log_outputs() == log_outputs && s.slots() == SHORT_VARIABLES)
        {
            return Err(refuse());
        }
        let output_weights_len = u32::try_from(log_outputs)
            .ok()
            .and_then(|bits| 1_usize.checked_shl(bits))
            .ok_or_else(refuse)?;
        let occupied: [Vec<usize>; SHAPES] = shapes
            .iter()
            .map(|s| s.slot_map().iter().map(|&(slot, _)| slot).collect())
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| refuse())?;
        if occupied.iter().any(Vec::is_empty) {
            return Err(refuse());
        }
        let mut offsets = [0usize; SHAPES + 1];
        for (s, slots) in occupied.iter().enumerate() {
            offsets[s + 1] = offsets[s]
                .checked_add(1usize.checked_shl(slots.len() as u32).ok_or_else(refuse)?)
                .ok_or_else(refuse)?;
        }
        let fold_fields = offsets[SHAPES];
        let half_fields = (fold_fields / 2).max(1);

        let lowered = LoweredSchedule::from_schedule(&schedule)?;
        if lowered.rounds().len() != SHORT_VARIABLES
            || lowered.rounds().iter().any(|r| r.native_degree != 2)
        {
            return Err(refuse());
        }
        let prefix_spec = match gather_prefix {
            Some((members, pairs)) if members > 0 && u32::try_from(members).is_ok() => {
                let [exit] = lowered.exits() else {
                    return Err(refuse());
                };
                if lowered.member_count() != 2
                    || exit.after_round + 1 != GATHER_DEGREES.len()
                    || exit.first_output != 0
                    || exit.output_count == 0
                    || exit.restart_from.is_none()
                {
                    return Err(refuse());
                }
                let _ = lowered.contiguous_output_slot(0, exit.output_count)?;
                Some((
                    PrefixPlan {
                        members,
                        rounds: GATHER_DEGREES.len(),
                        shares: exit.output_count - 1,
                    },
                    pairs,
                ))
            }
            None if lowered.member_count() == 1 && lowered.exits().is_empty() => None,
            _ => return Err(refuse()),
        };
        let _ = lowered.contiguous_output_slot(lowered.post_first_output(), SHAPES)?;

        let log_t = shape.log_t() as usize;
        let cycles = u32::try_from(log_t)
            .ok()
            .and_then(|bits| 1_u32.checked_shl(bits))
            .ok_or(PlanError::Overflow)? as usize;
        let eq_len = FoldProgram::equality_len(cycles);
        let partial_fields =
            FoldProgram::partial_fields(cycles, fold_fields, FoldProgram::max_rows(program_fields))
                .ok_or(PlanError::Overflow)?;

        let (tables, prefix) = shape.declaring(|shape| {
            let live = ROUTER_SLOTS..=ROUTER_SLOTS;
            let tables = SlotsTables::declare(
                shape,
                &lowered,
                live.clone(),
                SlotsLens {
                    fold: fold_fields,
                    fold_half: half_fields,
                    weight: fold_fields,
                    weight_half: half_fields,
                    shape_state: SHAPE_STATE_FIELDS,
                    eq: eq_len,
                    program: program_fields,
                    output_weights: output_weights_len,
                    fold_partials: partial_fields,
                },
            )?;
            let prefix = match prefix_spec {
                Some((plan, pairs)) => {
                    let gather_len = plan.fields(pairs)?;
                    let pairs_u32 = u32::try_from(pairs).map_err(|_| refuse())?;
                    let prefix_tables = PrefixTables::declare(
                        shape,
                        live,
                        PrefixLens {
                            fields: gather_len,
                            receipt: plan.members,
                        },
                    )?;
                    let _ = tables
                        .bytes()
                        .checked_add(prefix_tables.bytes())
                        .ok_or(PlanError::Overflow)?;
                    Some(PrefixLayout {
                        plan,
                        tables: prefix_tables,
                        pairs: pairs_u32,
                    })
                }
                None => None,
            };
            let receipt_fields = lowered
                .data_len()
                .checked_add(prefix.as_ref().map_or(0, |p| p.plan.members))
                .and_then(|n| n.checked_add(1))
                .ok_or(PlanError::Overflow)?;
            let _ = ChunkStorage::declare(shape, receipt_fields)?;
            Ok::<_, ScheduleError>((tables, prefix))
        })?;

        let _ = (&lowered, &occupied, output_weights_len, log_t);
        Ok(Self {
            schedule,
            #[cfg(feature = "cuda")]
            lowered,
            tables,
            prefix,
            shapes: shapes.to_vec(),
            #[cfg(feature = "cuda")]
            occupied,
            offsets,
            program_fields,
            #[cfg(feature = "cuda")]
            output_weights_len,
            #[cfg(feature = "cuda")]
            log_t,
        })
    }

    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    pub fn fold_fields(&self) -> usize {
        self.offsets[SHAPES]
    }

    #[cfg(feature = "cuda")]
    pub fn half_fields(&self) -> usize {
        (self.fold_fields() / 2).max(1)
    }

    pub fn prefix_members(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.plan.members)
    }

    pub fn prefix_shares(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.plan.shares)
    }

    pub fn bytes(&self) -> u64 {
        self.tables.bytes() + self.prefix.as_ref().map_or(0, |p| p.tables.bytes())
    }

    /// Whether `program` uses the same ordered shapes and fits the declared capacity.
    pub fn accepts(&self, program: &FoldProgram) -> bool {
        program.shapes() == self.shapes.as_slice()
            && program.fold_fields() == self.fold_fields()
            && program.fields_len() <= self.program_fields
    }

    /// Whether host gather specs fit the declared prefix capacity.
    pub fn accepts_prefix(&self, gathers: &[BridgeGatherSpec<'_>]) -> Result<bool, ScheduleError> {
        match &self.prefix {
            None => Ok(gathers.is_empty()),
            Some(layout) => Ok(layout.accepts(gathers)?.is_some()),
        }
    }

    /// Whether the declared prefix schedule matches `members` gathers and `shares` exit fields.
    pub fn accepts_resident_prefix(&self, members: usize, shares: usize) -> bool {
        self.prefix
            .as_ref()
            .is_some_and(|p| p.plan.members == members && p.plan.shares == shares)
    }

    /// Only the cycle point is needed for F. The column weights and prefix claims arrive later.
    #[cfg(feature = "cuda")]
    pub(crate) fn enqueue_fold(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        fold_program: &FoldProgram,
        r_1: &[F128],
        crossings: Option<(&CrossingMaps, u64)>,
    ) -> Result<(), ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let mut pending = lock(&trace.slot_fold);
        if pending.is_some() || !self.accepts(fold_program) || r_1.len() != self.log_t {
            return Err(refuse());
        }
        let maps = match crossings {
            Some((maps, inv)) if maps.matches_trace(ctx, trace, self.log_t, inv) => Some(maps),
            Some(_) => return Err(refuse()),
            None => None,
        };
        let resident = Resident::of(trace).ok_or(MISSING_EXPANSION)?;
        let cycles = 1_usize << self.log_t;
        let trace_addrs = resident.addresses(ctx, fold_program, cycles)?;
        let partial_fields =
            FoldProgram::partial_fields(cycles, self.fold_fields(), fold_program.bytecode_rows())
                .ok_or_else(refuse)?;
        let program = match &resident.rows().stream {
            Some(cache) => cache.fields_with_digest(
                ctx,
                self.tables.program,
                fold_program.fields_len(),
                fold_program.packed_fields(),
                fold_program.digest(),
            )?,
            None => DeviceTable::from_host(ctx, self.tables.program, fold_program.packed_fields())?
                .into_read_only(),
        };
        let fields = ctx.reserve(self.tables.fold, self.fold_fields())?;
        let eq = ctx.reserve(self.tables.eq, self.tables.lens.eq)?;
        let partials = ctx.reserve(self.tables.fold_partials, partial_fields)?;
        let args = fold_program
            .args(Addresses {
                words: trace_addrs.words,
                index: trace_addrs.index,
                rows: trace_addrs.rows,
                program: program.device(),
                eq: eq.device(),
                fold: fields.device(),
                partials: partials.device(),
                r_1,
                cycles,
                multiprocessors: ctx.device().multiprocessors,
                crossings_bound: maps.is_some(),
                crossings: maps.map_or([ptr::null(); 2], |c| c.addresses),
                history_fault: maps.map_or(ptr::null(), |c| c.fault_address),
            })
            .ok_or_else(refuse)?;
        let leases = resident
            .words()
            .iter()
            .map(|table| &table.lease)
            .chain([
                &resident.index().lease,
                &program.lease,
                &fields.lease,
                &eq.lease,
                &partials.lease,
            ])
            .chain(
                maps.into_iter()
                    .flat_map(|c| c.maps.iter().flatten().map(|m| &m.lease)),
            )
            .chain(maps.map(|c| &c.fault.lease));
        ctx.launch_leases("bje_router_slots_fold", leases, |stream| {
            // SAFETY: addresses() checks all source extents and the trace's WHIR row claim.
            // Fresh output leases exclude aliases and record compute uses before scratch drops.
            unsafe { ops::bje_router_slots_fold(ptr::from_ref(&args).cast(), stream) }
        })?;
        crate::device::telemetry::called("bje_router_slots_fold");
        *pending = Some(PendingFold {
            fields,
            program,
            digest: fold_program.digest(),
            r_1: r_1.to_vec(),
            maps: maps.cloned(),
        });
        Ok(())
    }

    /// Consumes the trace's pending fold and runs the short rounds and any gather prefix.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit resident inputs and overlap hook"
    )]
    pub(crate) fn run_resident(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        fold_program: &FoldProgram,
        call: RouterSlotsRunInputs<'_>,
        prefix: RouterSlotsPrefix<'_>,
        crossings: Option<(&CrossingMaps, u64)>,
        prepare: impl FnOnce(),
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        let _ = (
            self,
            &ctx,
            &trace,
            &fold_program,
            &call,
            &prefix,
            &crossings,
            &prepare,
        );
        #[cfg(feature = "cuda")]
        if cfg!(feature = "cuda") {
            return self.run_resident_cuda(
                ctx,
                trace,
                fold_program,
                call,
                prefix,
                crossings,
                prepare,
            );
        }
        Err(ScheduleError::Unsupported {
            op_index: 0,
            op: "router.slots engine requires the cuda feature",
        })
    }

    #[cfg(feature = "cuda")]
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit resident inputs and overlap hook"
    )]
    fn run_resident_cuda(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        fold_program: &FoldProgram,
        call: RouterSlotsRunInputs<'_>,
        prefix: RouterSlotsPrefix<'_>,
        crossings: Option<(&CrossingMaps, u64)>,
        prepare: impl FnOnce(),
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        let _span = tracing::info_span!("cuda.router.slots").entered();
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let fold = lock(&trace.slot_fold).take().ok_or_else(refuse)?;
        if !self.accepts(fold_program)
            || fold.digest != fold_program.digest()
            || !ctx.same_context(&fold.fields.ctx)
            || fold.fields.len() != self.fold_fields()
            || fold.r_1 != call.r_1
            || call.output_weights.len() != self.output_weights_len
        {
            return Err(refuse());
        }
        match (&fold.maps, crossings) {
            (None, None) => {}
            (Some(bound), Some((maps, inv)))
                if bound.matches_trace(ctx, trace, self.log_t, inv)
                    && maps.matches_trace(ctx, trace, self.log_t, inv)
                    && bound.fault.lease.same_claim(&maps.fault.lease)
                    && bound
                        .maps
                        .iter()
                        .zip(&maps.maps)
                        .all(|(a, b)| match (a, b) {
                            (Some(a), Some(b)) => a.lease.same_claim(&b.lease),
                            (None, None) => true,
                            _ => false,
                        }) => {}
            _ => return Err(refuse()),
        }
        let chunk_storage = ctx.device().plan.chunk_storage().ok_or_else(refuse)?;
        let (live, live_prefix, chunk, session) = {
            let _upload = tracing::info_span!("cuda.router.slots.upload").entered();
            let live_prefix = match (&self.prefix, prefix) {
                (Some(layout), RouterSlotsPrefix::Gathers(gathers)) => {
                    Some(layout.stage_gathers(ctx, gathers)?)
                }
                (Some(layout), RouterSlotsPrefix::Resident(tables)) => {
                    Some(layout.prepare_resident(ctx, tables)?)
                }
                (Some(layout), RouterSlotsPrefix::Bound(fields, plan)) => {
                    Some(layout.prepare_bound(ctx, fields, plan)?)
                }
                (None, RouterSlotsPrefix::None) => None,
                _ => return Err(refuse()),
            };
            let live = self.tables.reserve(ctx, |_| {})?;
            ctx.write_host(&live.output_weights, call.output_weights)?;
            let chunk = ChunkTranscript::begin(ctx, chunk_storage)?;
            let session = BatchSession::start(
                ctx,
                self.tables.core,
                &self.lowered,
                call.start,
                call.values,
            )?;
            (live, live_prefix, chunk, session)
        };

        tracing::info_span!("cuda.router.slots.schedule").in_scope(|| {
            let mut hooks = SlotsHooks {
                batch: self,
                live: &live,
                fold: &fold,
                routes: fold_program.route_runs(),
                prefix: live_prefix.as_ref(),
                prepare: Some(prepare),
            };
            let mut chunk = chunk;
            let extra = live_prefix
                .as_ref()
                .map(|gather| (&gather.receipt, gather.plan.members));
            chunk.execute_batch(session, &mut hooks, extra, true)?;
            let mut receipt = chunk.flush()?;
            let run = receipt.runs.pop().ok_or_else(refuse)?;
            let finals = receipt.extras.pop().unwrap_or_default();
            Ok((run, finals))
        })
    }
}

#[cfg(feature = "cuda")]
struct SlotsHooks<'a, F: FnOnce()> {
    batch: &'a RouterSlotsBatch,
    live: &'a LiveSlotsTables,
    fold: &'a PendingFold,
    routes: (u64, u32),
    prefix: Option<&'a PreparedPrefix>,
    prepare: Option<F>,
}

#[cfg(feature = "cuda")]
impl<'a, F: FnOnce()> SlotsHooks<'a, F> {
    fn bank(
        &self,
        bound: usize,
        shape: usize,
    ) -> (&'a DeviceTable<F128>, &'a DeviceTable<F128>, usize) {
        let offset = self.batch.offsets[shape];
        if bound.is_multiple_of(2) {
            (&self.fold.fields, &self.live.weight, offset)
        } else {
            (&self.live.fold_half, &self.live.weight_half, offset / 2)
        }
    }
}

#[cfg(feature = "cuda")]
impl<F: FnOnce()> MemberHooks for SlotsHooks<'_, F> {
    type Error = ScheduleError;

    fn prepare(&mut self, session: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
        let tables = [
            TableAccess::read(&self.fold.program),
            TableAccess::read(&self.live.output_weights),
            TableAccess::write(&self.live.weight),
        ];
        // SAFETY: the checked fold program bounds each run in the declared weight tables.
        unsafe {
            session.launch_external("bje_router_slots_weights", None, &tables, |view| {
                Ok(ops::bje_router_slots_weights(
                    view.input(&self.fold.program)?,
                    view.output(&self.live.weight)?,
                    view.input(&self.live.output_weights)?,
                    self.routes.0,
                    self.routes.1,
                    self.live.weight.len() as u64,
                    view.stream(),
                ))
            })
        }
    }

    fn run_round(
        &mut self,
        session: &mut BatchSession<'_>,
        step: RoundStep,
    ) -> Result<(), ScheduleError> {
        match step.member_idx {
            0 => {
                let shapes: [MultiPlainQuadShapeSpec<'_>; SHAPES] = std::array::from_fn(|s| {
                    let at = shape_at_occupied(&self.batch.occupied[s], step.batch_round);
                    let (fold_in, weight_in, in_off) = self.bank(at.bound, s);
                    let (fold_out, weight_out) = if at.bind {
                        let (fold_dst, weight_dst, out_off) = self.bank(at.bound + 1, s);
                        (Some((fold_dst, out_off)), Some((weight_dst, out_off)))
                    } else {
                        (None, None)
                    };
                    let items = round_items(at, step.batch_round);
                    let blocks =
                        (items > 0).then(|| items.div_ceil(ROUND_THREADS).min(SHAPE_BLOCKS) as u32);
                    MultiPlainQuadShapeSpec {
                        fold_in,
                        fold_in_offset: in_off,
                        weight_in,
                        weight_in_offset: in_off,
                        fold_out,
                        weight_out,
                        items: items as u64,
                        bind: at.bind,
                        active: at.active,
                        blocks,
                    }
                });
                session.run_multi_plain_quad_round(&MultiPlainQuadRoundSpec {
                    member_idx: 0,
                    batch_round: step.batch_round,
                    shapes: &shapes,
                    shape_state: &self.live.shape_state,
                    reset_wire: step.reset_wire,
                    finish_round: step.finish_round,
                })
            }
            1 => {
                let gather = self
                    .prefix
                    .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
                let tables = [TableAccess::write(&gather.fields)];
                let ranges_bytes = gather.plan.ranges() * size_of::<F128>();
                let blocks = (gather.pairs as usize).div_ceil(ROUND_THREADS).clamp(1, 64) as u32;
                let sink_spec = ExternalSinkSpec {
                    member_idx: 1,
                    batch_round: step.batch_round,
                    member_degree: 2,
                    mode: ExternalSinkMode::DirectPoly,
                    preweighted: false,
                    reset_wire: step.reset_wire,
                    finish_round: step.finish_round,
                    blocks,
                };
                // SAFETY: `gather.fields` and `sink` are leased, bounds-checked, and non-aliasing.
                unsafe {
                    session.launch_external(
                        "bje_router_slots_gather_round",
                        Some(sink_spec),
                        &tables,
                        |view| {
                            let sink = view
                                .sink()
                                .ok_or_else(|| ScheduleError::at(0, Failure::Sink))?;
                            let args = RouterSlotsGatherRoundArgs {
                                pairs: view.output(&gather.fields)?.wrapping_byte_add(ranges_bytes),
                                sink,
                                count: gather.pairs,
                                width: gather.plan.width() as u32,
                                round: step.local_round as u32,
                                members: gather.plan.members as u32,
                                shares: gather.plan.shares as u32,
                                pad: 0,
                            };
                            Ok(ops::bje_router_slots_gather_round(
                                &raw const args,
                                view.stream(),
                            ))
                        },
                    )
                }
            }
            _ => Err(ScheduleError::at(0, Failure::TableShape)),
        }
    }

    fn on_exit(
        &mut self,
        session: &mut BatchSession<'_>,
        _exit_idx: usize,
        exit: &ExitOpPlan,
    ) -> Result<(), ScheduleError> {
        let gather = self
            .prefix
            .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
        session.write_member_claim(0, exit.after_round, 0)?;
        let tables = [
            TableAccess::read(&gather.fields),
            TableAccess::write(&gather.receipt),
        ];
        let ranges_bytes = gather.plan.ranges() * size_of::<F128>();
        // SAFETY: `gather.fields`, `gather.receipt`, output slots, challenge, and alpha are checked.
        unsafe {
            session.launch_external("bje_router_slots_gather_exit", None, &tables, |view| {
                let ranges = view.input(&gather.fields)?;
                let out_shares = if gather.plan.shares > 0 {
                    view.output_slot_ptr(1, gather.plan.shares)?
                } else {
                    ptr::null_mut()
                };
                let args = RouterSlotsGatherExitArgs {
                    pairs: ranges.wrapping_byte_add(ranges_bytes),
                    ranges,
                    receipt: view.output(&gather.receipt)?,
                    out_shares,
                    challenge: view.challenge_ptr(exit.after_round)?,
                    alpha: view.coeff_ptr(1)?,
                    members: gather.plan.members as u32,
                    width: gather.plan.width() as u32,
                    shares: gather.plan.shares as u32,
                    pairs_count: gather.pairs,
                };
                Ok(ops::bje_router_slots_gather_exit(
                    &raw const args,
                    view.stream(),
                ))
            })
        }
    }

    fn on_terminal(&mut self, session: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
        let shapes: [MultiPlainQuadTerminalShape<'_>; SHAPES] = std::array::from_fn(|s| {
            let at = shape_at_occupied(&self.batch.occupied[s], SHORT_VARIABLES);
            let (fold, _, offset) = self.bank(at.bound, s);
            MultiPlainQuadTerminalShape {
                fold,
                offset,
                bind: at.bind,
            }
        });
        session.run_multi_plain_quad_terminal(
            session.lowered().post_first_output(),
            SHORT_VARIABLES - 1,
            &shapes,
        )
    }

    fn before_finish(&mut self) -> Result<(), ScheduleError> {
        if let Some(prepare) = self.prepare.take() {
            prepare();
        }
        Ok(())
    }
}

impl PrefixLayout {
    fn accepts(&self, gathers: &[BridgeGatherSpec<'_>]) -> Result<Option<usize>, ScheduleError> {
        for gather in gathers {
            validate_gather(gather, self.plan.rounds)?;
        }
        if gathers.len() != self.plan.members {
            return Ok(None);
        }
        let max_shares = gathers
            .iter()
            .map(|gather| gather.exit_shares.len())
            .max()
            .unwrap_or(0);
        if max_shares != self.plan.shares {
            return Ok(None);
        }
        Ok(gathers.iter().try_fold(0usize, |count, gather| {
            if !gather.outputs.is_empty() || gather.exit_shares.len() > self.plan.shares {
                return None;
            }
            count
                .checked_add(gather.pairs.len())
                .filter(|&count| count <= self.pairs as usize)
        }))
    }

    #[cfg(feature = "cuda")]
    fn stage_gathers(
        &self,
        ctx: &ProofContext,
        gathers: &[BridgeGatherSpec<'_>],
    ) -> Result<PreparedPrefix, ScheduleError> {
        let pairs = self.accepts(gathers)?.ok_or(ScheduleError::Unsupported {
            op_index: 0,
            op: "hosted gathers outside the declared prefix capacity",
        })?;
        let resident = ResidentGatherPlan::new(
            gathers.iter().map(|g| g.pairs.len()).collect(),
            gathers.iter().map(|g| g.exit_shares.to_vec()).collect(),
        )?;
        let header = resident.encoded_ranges(self.plan)?;
        let ranges = self.plan.ranges();
        let stride = self.plan.pair_stride();
        let width = self.plan.width();
        let total = self.plan.fields(pairs)?;
        let mut pair_owner = Vec::with_capacity(pairs);
        for (member, gather) in gathers.iter().enumerate() {
            for local in 0..gather.pairs.len() {
                pair_owner.push((member, local));
            }
        }
        let fields = ctx.reserve(self.tables.fields, total)?;
        ctx.stage_with(&fields, total, |first, dst: &mut [F128]| {
            for (offset, slot) in dst.iter_mut().enumerate() {
                let idx = first + offset;
                *slot = if idx < ranges {
                    header[idx]
                } else {
                    let rel = idx - ranges;
                    let pair_idx = rel / stride;
                    let lane = rel % stride;
                    let (member, local) = pair_owner[pair_idx];
                    let gather = &gathers[member];
                    if lane == 0 {
                        gather.coefficients[local]
                    } else if lane == 1 {
                        F128::from_raw(member as u128)
                    } else if lane < 2 + width {
                        gather.pairs[local][0][lane - 2]
                    } else {
                        gather.pairs[local][1][lane - 2 - width]
                    }
                };
            }
            Ok::<_, ScheduleError>(())
        })?;
        let live = self.tables.reserve(ctx, |_| {})?;
        Ok(PreparedPrefix {
            fields,
            receipt: live.receipt,
            pairs: pairs as u32,
            plan: self.plan,
        })
    }

    #[cfg(feature = "cuda")]
    fn prepare_resident(
        &self,
        ctx: &ProofContext,
        resident: &ResidentPrefixTables,
    ) -> Result<PreparedPrefix, ScheduleError> {
        let expected = self.plan.fields(resident.pairs() as usize)?;
        let fields = resident.fields_table();
        if !fields.ctx.same_context(ctx)
            || resident.members() != self.plan.members
            || resident.shares() != self.plan.shares
            || resident.pairs() > self.pairs
            || fields.len() != expected
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let live = self.tables.reserve(ctx, |_| {})?;
        Ok(PreparedPrefix {
            fields: fields.clone(),
            receipt: live.receipt,
            pairs: resident.pairs(),
            plan: self.plan,
        })
    }

    #[cfg(feature = "cuda")]
    fn prepare_bound(
        &self,
        ctx: &ProofContext,
        fields: DeviceTable<F128>,
        resident: &ResidentGatherPlan,
    ) -> Result<PreparedPrefix, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let pairs = resident.total_pairs();
        let expected = self.plan.fields(pairs)?;
        if pairs > self.pairs as usize
            || fields.len() < expected
            || fields.is_read_only()
            || !ctx.same_context(&fields.ctx)
        {
            return Err(refuse());
        }
        let header = resident.encoded_ranges(self.plan)?;
        let header_view = DeviceTable::<F128>::new(ctx.clone(), fields.lease.clone(), header.len());
        ctx.write_host(&header_view, &header)?;
        let mut pair_index = 0_usize;
        for (member, &count) in resident.member_pairs().iter().enumerate() {
            let member_field = [F128::from_raw(member as u128)];
            for _ in 0..count {
                let offset = self.plan.ranges() + pair_index * self.plan.pair_stride() + 1;
                ctx.write_host_at(&fields, offset, &member_field)?;
                pair_index += 1;
            }
        }
        let live = self.tables.reserve(ctx, |_| {})?;
        Ok(PreparedPrefix {
            fields,
            receipt: live.receipt,
            pairs: u32::try_from(pairs).map_err(|_| refuse())?,
            plan: self.plan,
        })
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "fixture failures fail the test")]
mod tests {
    use std::sync::Arc;

    #[cfg(feature = "cuda")]
    use binary_jolt_arith::bytecode::BytecodeRow;
    use binary_jolt_arith::{Configuration, CycleFacts, Layout};
    use binary_jolt_kernels::source::layout::TraceLayout;
    use binary_jolt_pcs::backend::CheckedCommitShape;
    use binary_jolt_prover::key::StaticBytecode;
    use binary_jolt_prover::plane::{BinaryJoltWitness, WitnessTraceRef};
    use binary_jolt_prover::state::BinaryProofState;
    use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
    use binary_jolt_transcript::schedule::{extract, Channel, ClaimChannels};
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::commitment::BitsGeometry;
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::public::routes::RouteTensors;
    use binary_jolt_verifier::stages::router::slots::{
        RouterShortLaneInputClaims, RouterSlotsBatchInputClaims, RouterSlotsBatchSumchecks,
    };
    use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
    use binary_jolt_verifier::whir::WhirBits;
    use jolt_sumcheck::ClearSumcheckRecorder;
    use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

    use super::*;
    use crate::device::{fits, DEVICE_BYTES};

    const TAG: [u8; TAG_BYTES] = protocol_tag(b"router slots engine");
    const LOG_T: u8 = 10;

    fn tape() -> ProverState<LaneKeccak> {
        ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
    }

    fn field(seed: u64) -> F128 {
        let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
        F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
    }

    struct Case {
        shapes: Arc<[RouterShape]>,
        schedule: Schedule,
        program: FoldProgram,
        #[cfg(feature = "cuda")]
        device: DeviceCase,
    }

    #[cfg(feature = "cuda")]
    struct DeviceCase {
        folds: Vec<Vec<F128>>,
        weights: Vec<F128>,
        r_1: Vec<F128>,
        layout: Layout,
        bytecode: Vec<BytecodeRow>,
        words: Vec<Vec<u64>>,
        index: Vec<u32>,
        rows: Vec<u64>,
    }

    fn case(configuration: Configuration) -> Case {
        let (_, _, mut witness, mut facts) = program_words_fixture_with_facts::<WhirBits>(
            Program::ByteCopy,
            LOG_T,
            Program::ByteCopy.words(),
            3,
            ProgramMode::Committed,
            configuration,
        );
        if configuration.ap() {
            let bytecode = (**witness.bytecode()).clone().with_continuations().unwrap();
            let pad_pc = bytecode.pad_pc().unwrap();
            let [.., penultimate, last] = facts.as_mut_slice() else {
                unreachable!("the fixture has at least two cycles");
            };
            penultimate.next_pc = pad_pc;
            *last = CycleFacts {
                bytecode_index: bytecode.pad_index().unwrap() as u32,
                next_pc: pad_pc,
                ..CycleFacts::default()
            };
            let layout = Layout::new_with_configuration(
                bytecode.log_K(),
                witness.layout().log_K_ram(),
                witness.layout().lowest_address(),
                configuration,
            )
            .unwrap();
            witness = BinaryJoltWitness::from_facts(
                layout,
                StaticBytecode::new(Arc::new(bytecode)).unwrap(),
                &facts,
                witness.initial_ram().to_vec(),
            )
            .unwrap();
        }
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            unreachable!("every fixture layout fits 64-bit digits")
        };
        let state = BinaryProofState::for_witness(trace).unwrap();
        let shapes = state.router_shapes();
        let layout = witness.layout();
        let bytecode = witness.bytecode().rows();
        let r_1: Vec<F128> = (0..u64::from(LOG_T)).map(|k| field(k + 10)).collect();
        let routes = Arc::new(RouteTensors::lane(layout, false).unwrap());
        let batch = RouterSlotsBatchSumchecks::new(
            (0..6).map(field).collect(),
            r_1.clone(),
            routes,
            layout,
        )
        .unwrap();
        #[cfg(feature = "cuda")]
        let device = {
            use crate::device::schedule::router_slots::MAX_TRACE_WORDS;

            let mut state = state;
            let cycles = witness.cycle_count();
            let mut words: Vec<_> = (0..MAX_TRACE_WORDS)
                .map(|_| Vec::with_capacity(cycles))
                .collect();
            let mut index = Vec::with_capacity(cycles);
            {
                let reader = state.cycle_reader(trace.plane_view()).unwrap();
                for cycle in 0..cycles {
                    let parts = reader.parts(cycle).unwrap();
                    let base = parts.base;
                    let row = [
                        base.rs1_value,
                        base.rs2_value,
                        base.rd_pre_value,
                        base.ram_read_value,
                        base.next_pc,
                        parts.sources.inc,
                        base.prev_address,
                        base.prev_ft2,
                    ];
                    for (column, word) in words.iter_mut().zip(row) {
                        column.push(word);
                    }
                    let fetched = bytecode
                        .iter()
                        .position(|row| std::ptr::eq(row, parts.fetched));
                    index.push(fetched.unwrap() as u32);
                }
            }
            let weights = batch
                .router_short
                .weights(field(20), field(21))
                .unwrap()
                .columns()
                .unwrap();
            state.share_fold(trace.plane_view(), &r_1).unwrap();
            let folds = state.take_fold(&r_1).unwrap().folds;
            DeviceCase {
                folds,
                weights,
                r_1,
                layout: layout.clone(),
                bytecode: bytecode.to_vec(),
                words,
                index,
                rows: witness.bits().as_flattened().to_vec(),
            }
        };
        let columns = TraceLayout::new(layout);
        let program = FoldProgram::new(&shapes, &columns, &**trace.view(), bytecode).unwrap();
        let challenges = batch.draw_challenges(&mut tape()).unwrap();
        let inputs = RouterSlotsBatchInputClaims {
            router_short: RouterShortLaneInputClaims {
                az: F128::default(),
                bz: F128::default(),
                cz: F128::default(),
            },
        };
        let channels = ClaimChannels {
            inputs: Channel::Private,
            outputs: Channel::Public,
        };
        let degrees = batch.degree_schedule().unwrap();
        let recorder = ClearSumcheckRecorder::<F128>::new();
        let outputs = [F128::default(); SHAPES];
        let schedule = extract(recorder, channels, &degrees, &outputs, |rec, tape| {
            batch
                .begin_batch(&inputs, &challenges, rec, tape)
                .map(|(head, _)| head)
        })
        .unwrap();
        Case {
            shapes,
            schedule,
            program,
            #[cfg(feature = "cuda")]
            device,
        }
    }

    // keep: (a) at log T 26 the engine's declared tables fit the device beside the committed plan
    #[test]
    fn declared_tables_fit_at_log_t_26() {
        let case = case(Configuration::RV64I);
        let log_t = 26;
        let commit = CheckedCommitShape::trace(
            BitsGeometry { log_rows: log_t },
            ParameterSet::trace(1).unwrap(),
            TraceOpening::Public,
        )
        .unwrap();
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        shape.commit(&commit).unwrap();
        shape.outer(1 << (log_t - 12)).unwrap();
        let program = case.program.fields_len() + (3 << 20);
        let batch =
            RouterSlotsBatch::declare(&mut shape, case.schedule, &case.shapes, program).unwrap();
        assert!(fits(&shape).unwrap().bytes() <= DEVICE_BYTES);
        assert!(batch.bytes() < 21 << log_t, "{}", batch.bytes());
    }

    // keep: (c) GPU router.slots engine batch matches the CPU prover across RV64I and AP with PAD rows
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn router_slots_engine_matches_cpu_prover() {
        use binary_jolt_kernels::router::short::RouterShortCore;
        use binary_jolt_transcript::schedule::{
            run_host, OpSink, ProducerInputs, RoundMessage, Values,
        };
        use jolt_poly::UnivariatePoly;
        use jolt_sumcheck::ProveRounds;

        use crate::device::expand::{ExpandCapacity, ExpandSource};
        use crate::device::schedule::router_slots::MAX_TRACE_WORDS;
        use crate::device::whir;
        use crate::CudaBackend;

        struct Host {
            core: RouterShortCore,
            coefficient_slot: u32,
            claim: F128,
            last: Option<UnivariatePoly<F128>>,
            outputs: Vec<F128>,
        }

        impl OpSink for Host {
            fn round_message(
                &mut self,
                round: u32,
                inputs: ProducerInputs<'_>,
            ) -> Result<RoundMessage, Failure> {
                let squeezed = inputs.recorded.squeezed;
                let bind = (round > 0).then(|| *squeezed.last().unwrap());
                if let (Some(r), Some(poly)) = (bind, &self.last) {
                    self.claim = poly.evaluate(r);
                }
                let poly = (self.core)
                    .prove_round(bind, round as usize, self.claim)
                    .map_err(|_| Failure::Sink)?;
                let coefficient = inputs.values.read_field(self.coefficient_slot)?;
                let [c0, c1, c2] = [0, 1, 2].map(|k| coefficient * poly.coefficients()[k]);
                self.last = Some(poly);
                Ok(RoundMessage {
                    compressed: vec![c0, c2],
                    omitted: c1,
                })
            }

            fn computed_field(
                &mut self,
                _: u32,
                inputs: ProducerInputs<'_>,
            ) -> Result<F128, Failure> {
                if inputs.recorded.computed.is_empty() {
                    let r = *inputs.recorded.squeezed.last().unwrap();
                    self.core.finish_rounds(r).map_err(|_| Failure::Sink)?;
                    let values = self.core.final_values().map_err(|_| Failure::Sink)?;
                    self.outputs = values.iter().rev().map(|&(fold, _)| fold).collect();
                }
                self.outputs.pop().ok_or(Failure::Sink)
            }
        }

        for configuration in [Configuration::RV64I, Configuration::from_mask(63).unwrap()] {
            let case = case(configuration);
            let core = RouterShortCore::with_output_weights(
                &case.shapes,
                &case.device.weights,
                case.device.folds.clone(),
            )
            .unwrap();
            let claim = core.input_claim();
            let mut fields = vec![None; case.schedule.slot_counts().0 as usize];
            fields[case.schedule.batch_claim().unwrap().inputs.start as usize] = Some(claim);
            let values = Values::new(fields, Vec::new());
            let mut host = Host {
                core,
                coefficient_slot: case.schedule.batch_claim().unwrap().coefficients.start,
                claim,
                last: None,
                outputs: Vec::new(),
            };
            let expected =
                run_host(&case.schedule, &mut tape(), &mut values.clone(), &mut host).unwrap();

            let cycles = case.device.index.len();
            let sheets = case.device.rows.len() / 4 / cycles;
            let mut shape = Shape::new(u32::from(LOG_T), sheets as u32, Vec::new());
            let batch = RouterSlotsBatch::declare(
                &mut shape,
                case.schedule.clone(),
                &case.shapes,
                case.program.fields_len(),
            )
            .unwrap();
            shape
                .expand(ExpandCapacity {
                    zicclsm: configuration.zicclsm(),
                    bytecode_rows: case.device.bytecode.len(),
                    tape: cycles,
                    patches: cycles * MAX_TRACE_WORDS,
                })
                .unwrap();

            let backend = CudaBackend::new(0, &shape).unwrap();
            let session = backend.session(&shape).unwrap();
            let ctx = session.context();
            let (rows, remainder) = case.device.rows.as_chunks::<4>();
            assert_eq!(remainder, [0u64; 0]);
            let offset = whir::rows_offset(&ctx.device().plan, rows.len()).unwrap();
            let claimed = whir::stage_rows(ctx, offset, rows.len(), &case.device.rows).unwrap();
            let claim = claimed.share();
            drop(claimed);
            let words = &case.device.words;
            let source = ExpandSource {
                layout: &case.device.layout,
                bytecode: &case.device.bytecode,
                rows,
                claim,
                cycles,
                ram_trace: None,
                truth: &|cycle: usize| Some(std::array::from_fn(|word| words[word][cycle])),
                suffix: None,
            };
            session.publish_expansion(source).unwrap();
            let start = EndState::capture(&tape()).unwrap();
            let (run, _) = session
                .with_expanded_trace(|trace| {
                    batch.enqueue_fold(ctx, trace, &case.program, &case.device.r_1, None)?;
                    batch.run_resident(
                        ctx,
                        trace,
                        &case.program,
                        RouterSlotsRunInputs {
                            start: &start,
                            values: &values,
                            output_weights: &case.device.weights,
                            r_1: &case.device.r_1,
                        },
                        RouterSlotsPrefix::None,
                        None,
                        || {},
                    )
                })
                .unwrap()
                .unwrap();
            assert_eq!(run.records, expected.records);
            assert_eq!(run.end_state, expected.end_state);
        }
    }
}
