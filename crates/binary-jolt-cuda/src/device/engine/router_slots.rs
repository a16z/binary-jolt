//! Engine declaration, table planning, and launch orchestration for `router.slots`.
//!
//! Routes all five router shapes (`ROUTERS`) under one native batching coefficient
//! and optional hosted prefix gathers under one shared prefix coefficient through
//! `crate::device::engine` (`SINK_DEG2_DIRECT`).

use std::mem::size_of;

use binary_jolt_kernels::router::shape::RouterShape;
use binary_jolt_prover::stages::hosted::device::BridgeGatherSpec;
use binary_jolt_transcript::schedule::{EndState, Failure, FieldSource, Op, Run, Schedule, Values};
use binary_jolt_verifier::bitz::bridge::slots::GATHER_DEGREES;
use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
use jolt_field::F128;

use super::decl::{BatchDecl, EvalDecl, Expr, MemberDecl, PhaseDecl, PhaseKind, SummandKind};
use super::error::EngineError;
use super::plan::{CoreStorage, LoweredSchedule};
use crate::device::budget::ROUTER_SLOTS;
use crate::device::plan::StaticInput;
use crate::device::schedule::router_slots::{
    validate_gather, CrossingMaps, FoldProgram, PrefixPlan, ResidentPrefixTables, SHAPES,
};
use crate::device::schedule::ScheduleError;
use crate::device::{ExpandedTrace, PlanError, ProofContext, Shape};

#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
use std::ptr;

#[cfg(feature = "cuda")]
use super::ffi::{
    ops, RouterSlotsGatherExitArgs, RouterSlotsGatherRoundArgs, RouterSlotsRoundArgs,
    RouterSlotsShapeRound, RouterSlotsTerminalArgs,
};
#[cfg(feature = "cuda")]
use super::runner::{BatchSession, DirectRoundSpec, PolyInput, TableAccess};
#[cfg(feature = "cuda")]
use crate::device::plan::TableId;
#[cfg(feature = "cuda")]
use crate::device::schedule::router_slots::{Addresses, FoldArgs, Resident, ResidentGatherPlan};
#[cfg(feature = "cuda")]
use crate::device::DeviceTable;

const ROUND_THREADS: usize = 256;
const SHAPE_BLOCKS: usize = 256;
const SHAPE_STATE_FIELDS: usize = SHAPES * 5;
const ROUND_POLY_FIELDS: usize = 3;
#[cfg(feature = "cuda")]
const BIND: u32 = 1;
#[cfg(feature = "cuda")]
const ACTIVE: u32 = 2;
#[cfg(feature = "cuda")]
const TOTAL: u32 = 4;
#[cfg(feature = "cuda")]
const MISSING_EXPANSION: ScheduleError = ScheduleError::Unsupported {
    op_index: 0,
    op: "a proof session without an expanded trace",
};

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
    Host(&'a [BridgeGatherSpec<'a>]),
    Resident(&'a ResidentPrefixTables),
}

/// Builds the engine [`BatchDecl`] for `router.slots`: one native plain degree-2
/// member across the five router shapes (`SHORT_VARIABLES` = 17 rounds), plus an
/// optional 6-round prefix gather member that exits at round 6 and retires at
/// `RestartClaim`.
pub fn router_slots_decl(prefix_shares: Option<usize>) -> BatchDecl {
    let mut members = Vec::with_capacity(1 + usize::from(prefix_shares.is_some()));
    members.push(MemberDecl {
        name: "router.slots.native",
        offset: 0,
        phases: vec![PhaseDecl {
            name: "slots",
            rounds: SHORT_VARIABLES,
            degree: 2,
            kind: PhaseKind::Plain {
                summand: Some(SummandKind::PlainQuad),
            },
            expr: Some(Expr::mul(Expr::table(0, "fold"), Expr::table(1, "weight"))),
        }],
        eval: EvalDecl {
            name: "router_fold_values",
            count: SHAPES,
        },
        initial_claim_known: false,
    });
    if let Some(shares) = prefix_shares {
        members.push(MemberDecl {
            name: "router.slots.prefix",
            offset: 0,
            phases: vec![PhaseDecl {
                name: "prefix_gathers",
                rounds: GATHER_DEGREES.len(),
                degree: 2,
                kind: PhaseKind::Plain {
                    summand: Some(SummandKind::PlainQuad),
                },
                expr: Some(Expr::mul(Expr::table(0, "left"), Expr::table(1, "right"))),
            }],
            eval: EvalDecl {
                name: "prefix_exit",
                count: 1 + shares,
            },
            initial_claim_known: false,
        });
    }
    BatchDecl {
        name: "router.slots",
        members,
    }
}

#[derive(Clone, Copy, Debug)]
struct ShapeAt {
    len: usize,
    #[cfg(feature = "cuda")]
    bound: usize,
    bind: bool,
    active: bool,
}

fn shape_at_occupied(occupied: &[usize], round: usize) -> ShapeAt {
    let bind = round > 0 && occupied.binary_search(&(round - 1)).is_ok();
    let bound = occupied.partition_point(|&slot| slot < round) - usize::from(bind);
    ShapeAt {
        len: 1 << (occupied.len() - bound),
        #[cfg(feature = "cuda")]
        bound,
        bind,
        active: occupied.binary_search(&round).is_ok(),
    }
}

fn round_items(at: ShapeAt, round: usize) -> usize {
    let pairs = at.len / 2;
    match (at.bind, at.active) {
        (true, true) => pairs / 2,
        (true, false) => pairs,
        (false, active) if active || round == 0 => pairs,
        (false, _) => 0,
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
struct PrefixHandles {
    fields: TableId<F128>,
    receipt: TableId<F128>,
}

#[derive(Clone, Debug)]
struct PrefixLayout {
    plan: PrefixPlan,
    #[cfg(feature = "cuda")]
    handles: PrefixHandles,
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
#[derive(Clone, Debug)]
struct CudaTables {
    core: CoreStorage,
    fold: TableId<F128>,
    fold_half: TableId<F128>,
    weight: TableId<F128>,
    weight_half: TableId<F128>,
    shape_state: TableId<F128>,
    round_partials: TableId<F128>,
    round_poly: TableId<F128>,
    round_counter: TableId<u32>,
    eq: TableId<F128>,
    program: TableId<F128>,
    fold_partials: TableId<F128>,
    output_weights: TableId<F128>,
    max_round_blocks: usize,
}

#[derive(Clone, Debug)]
struct BatchTables {
    #[cfg(feature = "cuda")]
    cuda: CudaTables,
    prefix: Option<PrefixLayout>,
    bytes: u64,
}

#[cfg(feature = "cuda")]
#[derive(Debug)]
struct CudaState {
    lowered: LoweredSchedule,
    occupied: [Vec<usize>; SHAPES],
    output_weights_len: usize,
    log_t: usize,
}

/// Planned arena tables, lowered schedule, and shape geometry for `router.slots`.
#[derive(Debug)]
pub struct RouterSlotsBatch {
    decl: BatchDecl,
    schedule: Schedule,
    #[cfg(feature = "cuda")]
    cuda: CudaState,
    tables: BatchTables,
    shapes: Vec<RouterShape>,
    offsets: [usize; SHAPES + 1],
    program_fields: usize,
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
        if !shapes.iter().all(|s| s.log_outputs() == log_outputs) {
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
        let mut offsets = [0usize; SHAPES + 1];
        for (s, slots) in occupied.iter().enumerate() {
            offsets[s + 1] = offsets[s]
                .checked_add(1usize.checked_shl(slots.len() as u32).ok_or_else(refuse)?)
                .ok_or_else(refuse)?;
        }
        let fold_fields = offsets[SHAPES];
        let half_fields = (fold_fields / 2).max(1);
        let max_round_blocks = (0..SHORT_VARIABLES)
            .map(|round| {
                occupied
                    .iter()
                    .map(|occ| {
                        let at = shape_at_occupied(occ, round);
                        round_items(at, round)
                            .div_ceil(ROUND_THREADS)
                            .min(SHAPE_BLOCKS)
                    })
                    .sum::<usize>()
                    .max(1)
            })
            .max()
            .unwrap_or(1);
        let round_partials_len = max_round_blocks
            .checked_mul(ROUND_POLY_FIELDS)
            .ok_or(PlanError::Overflow)?;
        let prefix_spec = match gather_prefix {
            Some((members, pairs)) if members > 0 => Some((
                PrefixPlan {
                    members,
                    rounds: GATHER_DEGREES.len(),
                    shares: parse_prefix_shares(&schedule)?,
                },
                pairs,
            )),
            None if !schedule
                .ops()
                .iter()
                .any(|op| matches!(op, Op::RestartClaim { .. })) =>
            {
                None
            }
            _ => return Err(refuse()),
        };

        let decl = router_slots_decl(prefix_spec.map(|(plan, _)| plan.shares));
        let lowered = LoweredSchedule::lower(&schedule, &decl).map_err(to_schedule_error)?;
        if lowered.rounds().len() != SHORT_VARIABLES
            || lowered.rounds().iter().any(|r| r.native_degree != 2)
        {
            return Err(refuse());
        }
        if let Some((plan, _)) = prefix_spec {
            let [exit] = lowered.exits() else {
                return Err(refuse());
            };
            if exit.after_round + 1 != plan.rounds
                || exit.first_output != 0
                || exit.output_count != 1 + plan.shares
                || exit.restart_from.is_none()
            {
                return Err(refuse());
            }
            let _ = lowered
                .contiguous_output_slot(0, 1 + plan.shares)
                .map_err(to_schedule_error)?;
        } else if !lowered.exits().is_empty() {
            return Err(refuse());
        }
        let _ = lowered
            .contiguous_output_slot(lowered.post_first_output(), SHAPES)
            .map_err(to_schedule_error)?;

        let log_t = shape.log_t() as usize;
        let cycles = u32::try_from(log_t)
            .ok()
            .and_then(|bits| 1_u32.checked_shl(bits))
            .ok_or(PlanError::Overflow)? as usize;
        let eq_len = FoldProgram::equality_len(cycles);
        let partial_fields =
            FoldProgram::partial_fields(cycles, fold_fields, FoldProgram::max_rows(program_fields))
                .ok_or(PlanError::Overflow)?;

        let tables = shape.declaring(|shape| {
            let live = ROUTER_SLOTS..=ROUTER_SLOTS;
            let core =
                CoreStorage::declare(shape, &lowered, live.clone()).map_err(to_schedule_error)?;
            let mut total_fields = [
                fold_fields,
                half_fields,
                fold_fields,
                half_fields,
                SHAPE_STATE_FIELDS,
                round_partials_len,
                ROUND_POLY_FIELDS,
                eq_len,
                program_fields,
                partial_fields,
                output_weights_len,
            ]
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .ok_or(PlanError::Overflow)?;
            let prefix = match prefix_spec {
                Some((plan, pairs)) => {
                    let gather_len = plan.fields(pairs)?;
                    let pairs_u32 = u32::try_from(pairs).map_err(|_| refuse())?;
                    total_fields = total_fields
                        .checked_add(gather_len)
                        .and_then(|n| n.checked_add(plan.members))
                        .ok_or(PlanError::Overflow)?;
                    let fields = shape.table::<F128>(gather_len, live.clone())?;
                    let receipt = shape.table::<F128>(plan.members, live.clone())?;
                    let _ = (fields, receipt);
                    Some(PrefixLayout {
                        plan,
                        #[cfg(feature = "cuda")]
                        handles: PrefixHandles { fields, receipt },
                        pairs: pairs_u32,
                    })
                }
                None => None,
            };
            let bytes = total_fields
                .checked_mul(size_of::<F128>())
                .and_then(|n| n.checked_add(size_of::<u32>()))
                .and_then(|n| u64::try_from(n).ok())
                .ok_or(PlanError::Overflow)?;
            let fold = shape.table::<F128>(fold_fields, live.clone())?;
            let fold_half = shape.table::<F128>(half_fields, live.clone())?;
            let weight = shape.table::<F128>(fold_fields, live.clone())?;
            let weight_half = shape.table::<F128>(half_fields, live.clone())?;
            let shape_state = shape.table::<F128>(SHAPE_STATE_FIELDS, live.clone())?;
            let round_partials = shape.table::<F128>(round_partials_len, live.clone())?;
            let round_poly = shape.table::<F128>(ROUND_POLY_FIELDS, live.clone())?;
            let round_counter = shape.table::<u32>(1, live.clone())?;
            let eq = shape.table::<F128>(eq_len, live.clone())?;
            let program = shape.static_input(StaticInput::Router, program_fields, live.clone())?;
            let fold_partials = shape.table::<F128>(partial_fields, live.clone())?;
            let output_weights = shape.table::<F128>(output_weights_len, live)?;
            let _ = (
                &core,
                fold,
                fold_half,
                weight,
                weight_half,
                shape_state,
                round_partials,
                round_poly,
                round_counter,
                eq,
                program,
                fold_partials,
                output_weights,
                max_round_blocks,
            );
            Ok::<_, ScheduleError>(BatchTables {
                #[cfg(feature = "cuda")]
                cuda: CudaTables {
                    core,
                    fold,
                    fold_half,
                    weight,
                    weight_half,
                    shape_state,
                    round_partials,
                    round_poly,
                    round_counter,
                    eq,
                    program,
                    fold_partials,
                    output_weights,
                    max_round_blocks,
                },
                prefix,
                bytes,
            })
        })?;

        let _ = (&lowered, &occupied, output_weights_len, log_t);
        Ok(Self {
            decl,
            schedule,
            #[cfg(feature = "cuda")]
            cuda: CudaState {
                lowered,
                occupied,
                output_weights_len,
                log_t,
            },
            tables,
            shapes: shapes.to_vec(),
            offsets,
            program_fields,
        })
    }

    pub fn decl(&self) -> &BatchDecl {
        &self.decl
    }

    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    pub fn fold_fields(&self) -> usize {
        self.offsets[SHAPES]
    }

    pub fn half_fields(&self) -> usize {
        (self.fold_fields() / 2).max(1)
    }

    pub fn prefix_members(&self) -> usize {
        self.tables.prefix.as_ref().map_or(0, |p| p.plan.members)
    }

    pub fn prefix_shares(&self) -> usize {
        self.tables.prefix.as_ref().map_or(0, |p| p.plan.shares)
    }

    pub fn bytes(&self) -> u64 {
        self.tables.bytes
    }

    /// Whether `program` uses the same ordered shapes and fits the declared capacity.
    pub fn accepts(&self, program: &FoldProgram) -> bool {
        program.shapes() == self.shapes.as_slice()
            && program.fold_fields() == self.fold_fields()
            && program.fields_len() <= self.program_fields
    }

    /// Whether host gather specs fit the declared prefix capacity.
    pub fn accepts_prefix(&self, gathers: &[BridgeGatherSpec<'_>]) -> Result<bool, ScheduleError> {
        match &self.tables.prefix {
            None => Ok(gathers.is_empty()),
            Some(layout) => Ok(layout.accepts(gathers)?.is_some()),
        }
    }

    /// Whether the declared prefix schedule matches `members` gathers and `shares` exit fields.
    pub fn accepts_resident_prefix(&self, members: usize, shares: usize) -> bool {
        self.tables
            .prefix
            .as_ref()
            .is_some_and(|p| p.plan.members == members && p.plan.shares == shares)
    }

    #[cfg(not(feature = "cuda"))]
    #[expect(
        clippy::too_many_arguments,
        clippy::unused_self,
        reason = "matches the CUDA engine entry signature"
    )]
    pub(crate) fn run_resident(
        &self,
        _ctx: &ProofContext,
        _trace: &ExpandedTrace,
        _fold_program: &FoldProgram,
        _call: RouterSlotsRunInputs<'_>,
        _prefix: RouterSlotsPrefix<'_>,
        _crossings: Option<(&CrossingMaps, u64)>,
        _prepare: impl FnOnce(),
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        Err(ScheduleError::Unsupported {
            op_index: 0,
            op: "router.slots engine requires the cuda feature",
        })
    }

    /// Folds the resident expanded trace and runs `router.slots` through `BatchSession`.
    /// Calls `prepare` after all device work is enqueued and before the single receipt readback.
    #[cfg(feature = "cuda")]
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
        let _span = tracing::info_span!("cuda.router.slots").entered();
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if !self.accepts(fold_program) {
            return Err(refuse());
        }
        let maps = match crossings {
            Some((maps, inv)) if maps.matches_trace(ctx, trace, self.cuda.log_t, inv) => Some(maps),
            Some(_) => return Err(refuse()),
            None => None,
        };
        let resident = Resident::of(trace).ok_or(MISSING_EXPANSION)?;
        let handles = &self.tables.cuda;
        if handles.fold.plan != ctx.device().plan.id {
            return Err(ScheduleError::Unsupported {
                op_index: 0,
                op: "a proof context of another plan",
            });
        }
        if call.r_1.len() != self.cuda.log_t
            || call.output_weights.len() != self.cuda.output_weights_len
        {
            return Err(refuse());
        }
        let cycles = 1_usize << self.cuda.log_t;
        let trace_addrs = resident.addresses(ctx, fold_program, cycles)?;
        let partial_fields =
            FoldProgram::partial_fields(cycles, self.fold_fields(), fold_program.bytecode_rows())
                .ok_or_else(refuse)?;

        let (live, mut session) = {
            let _upload = tracing::info_span!("cuda.router.slots.upload").entered();
            let prefix = match (&self.tables.prefix, prefix) {
                (Some(layout), RouterSlotsPrefix::Host(gathers)) => {
                    Some(layout.prepare_host(ctx, gathers)?)
                }
                (Some(layout), RouterSlotsPrefix::Resident(tables)) => {
                    Some(layout.prepare_resident(ctx, tables)?)
                }
                (None, RouterSlotsPrefix::Host([])) => None,
                _ => return Err(refuse()),
            };
            let program = if let Some(cache) = &resident.rows().stream {
                cache.fields(
                    ctx,
                    handles.program,
                    fold_program.fields_len(),
                    fold_program.packed_fields(),
                )?
            } else {
                let table = ctx.reserve(handles.program, fold_program.fields_len())?;
                ctx.stage_table(&table, fold_program.packed_fields())?;
                table.into_read_only()
            };
            let output_weights = ctx.reserve(handles.output_weights, call.output_weights.len())?;
            ctx.stage_table(&output_weights, call.output_weights)?;
            let live = LiveTables {
                fold: ctx.reserve(handles.fold, self.fold_fields())?,
                fold_half: ctx.reserve(handles.fold_half, self.half_fields())?,
                weight: ctx.reserve(handles.weight, self.fold_fields())?,
                weight_half: ctx.reserve(handles.weight_half, self.half_fields())?,
                shape_state: ctx.reserve(handles.shape_state, SHAPE_STATE_FIELDS)?,
                round_partials: ctx.reserve(
                    handles.round_partials,
                    handles.max_round_blocks * ROUND_POLY_FIELDS,
                )?,
                round_poly: ctx.reserve(handles.round_poly, ROUND_POLY_FIELDS)?,
                round_counter: ctx.reserve(handles.round_counter, 1)?,
                eq: ctx.reserve(handles.eq, FoldProgram::equality_len(cycles))?,
                program,
                output_weights,
                fold_partials: ctx.reserve(handles.fold_partials, partial_fields)?,
                prefix,
            };
            let session = BatchSession::start(
                ctx,
                handles.core,
                &self.decl,
                &self.cuda.lowered,
                call.start,
                call.values,
            )
            .map_err(to_schedule_error)?;
            (live, session)
        };

        let fold_args = fold_program
            .args(Addresses {
                words: trace_addrs.words,
                index: trace_addrs.index,
                rows: trace_addrs.rows,
                program: live.program.device(),
                eq: live.eq.device(),
                fold: live.fold.device(),
                weight: live.weight.device(),
                output_weights: live.output_weights.device(),
                partials: live.fold_partials.device(),
                counter: live.round_counter.device(),
                r_1: call.r_1,
                cycles,
                constant_suffix: resident.constant_suffix(),
                crossings_bound: maps.is_some(),
                crossings: maps.map_or([ptr::null(); 2], |c| c.addresses),
                history_fault: maps.map_or(ptr::null(), |c| c.fault_address),
            })
            .ok_or_else(refuse)?;

        tracing::info_span!("cuda.router.slots.schedule").in_scope(|| {
            if let Err(err) = self.submit_batch(&mut session, &resident, &live, &fold_args, maps) {
                let _ = ctx.sync();
                return Err(err);
            }
            prepare();
            let run = session.finish().map_err(to_schedule_error)?;
            let finals = match &live.prefix {
                Some(gather) => gather.receipt.to_host_prefix(gather.plan.members)?,
                None => Vec::new(),
            };
            Ok((run, finals))
        })
    }

    #[cfg(feature = "cuda")]
    fn submit_batch(
        &self,
        session: &mut BatchSession<'_>,
        resident: &Resident<'_>,
        live: &LiveTables,
        fold_args: &FoldArgs,
        maps: Option<&CrossingMaps>,
    ) -> Result<(), ScheduleError> {
        session.run_prefix().map_err(to_schedule_error)?;

        let mut fold_tables: Vec<TableAccess<'_>> = Vec::with_capacity(19);
        fold_tables.extend(resident.words().iter().map(TableAccess::read));
        fold_tables.extend([
            TableAccess::read(resident.index()),
            TableAccess::read(&live.program),
            TableAccess::read(&live.output_weights),
            TableAccess::write(&live.fold),
            TableAccess::write(&live.weight),
            TableAccess::write(&live.eq),
            TableAccess::write(&live.fold_partials),
            TableAccess::write(&live.round_counter),
        ]);
        if let Some(c) = maps {
            fold_tables.extend(c.maps.iter().flatten().map(TableAccess::read));
            fold_tables.push(TableAccess::read(&c.fault));
        }
        // SAFETY: `fold_tables` leases and aliasing-checks every arena table; the expanded trace
        // lock keeps `fold_args.rows` live through `session.finish`.
        unsafe {
            session.launch_external("bje_router_slots_fold", None, &fold_tables, |view| {
                let _ = view.input(&live.program)?;
                let _ = view.input(&live.output_weights)?;
                let _ = view.output(&live.fold)?;
                let _ = view.output(&live.weight)?;
                let _ = view.output(&live.eq)?;
                let _ = view.output(&live.fold_partials)?;
                let _ = view.output(&live.round_counter)?;
                Ok(ops::bje_router_slots_fold(
                    ptr::from_ref(fold_args),
                    view.stream(),
                ))
            })
        }
        .map_err(to_schedule_error)?;

        let round_tables = [
            TableAccess::write(&live.fold),
            TableAccess::write(&live.fold_half),
            TableAccess::write(&live.weight),
            TableAccess::write(&live.weight_half),
            TableAccess::write(&live.shape_state),
            TableAccess::write(&live.round_partials),
            TableAccess::write(&live.round_poly),
            TableAccess::write(&live.round_counter),
        ];
        for round in 0..SHORT_VARIABLES {
            let has_prefix = live.prefix.as_ref().is_some_and(|p| round < p.plan.rounds);
            // SAFETY: all shape banks, scratch, counter, and challenge pointers are checked above.
            unsafe {
                session.launch_external("bje_router_slots_round", None, &round_tables, |view| {
                    let banks = [
                        view.output(&live.fold)?,
                        view.output(&live.fold_half)?,
                        view.output(&live.weight)?,
                        view.output(&live.weight_half)?,
                    ];
                    let (shapes, blocks) = self.build_round_shapes(banks, round);
                    let args = RouterSlotsRoundArgs {
                        shapes,
                        shape_state: view.output(&live.shape_state)?,
                        partials: view.output(&live.round_partials)?,
                        out_sums: view.output(&live.round_poly)?,
                        counter: view.output(&live.round_counter)?,
                        prev_challenge: if round == 0 {
                            ptr::null()
                        } else {
                            view.challenge_ptr(round - 1)?
                        },
                        blocks,
                        first: u32::from(round == 0),
                    };
                    Ok(ops::bje_router_slots_round(&raw const args, view.stream()))
                })
            }
            .map_err(to_schedule_error)?;
            session
                .run_direct_round(&DirectRoundSpec {
                    member_idx: 0,
                    batch_round: round,
                    poly: PolyInput::Deg2Direct {
                        sums: &live.round_poly,
                        offset: 0,
                    },
                    reset_wire: true,
                    finish_round: !has_prefix,
                })
                .map_err(to_schedule_error)?;

            if let Some(gather) = live.prefix.as_ref().filter(|_| has_prefix) {
                let gather_tables = [
                    TableAccess::write(&gather.fields),
                    TableAccess::write(&live.round_poly),
                ];
                let ranges_bytes = gather.plan.ranges() * size_of::<F128>();
                // SAFETY: gather.fields, round_poly, and prev_challenge are checked and leased.
                unsafe {
                    session.launch_external(
                        "bje_router_slots_gather_round",
                        None,
                        &gather_tables,
                        |view| {
                            let args = RouterSlotsGatherRoundArgs {
                                pairs: view.output(&gather.fields)?.wrapping_byte_add(ranges_bytes),
                                out_sums: view.output(&live.round_poly)?,
                                prev_challenge: if round == 0 {
                                    ptr::null()
                                } else {
                                    view.challenge_ptr(round - 1)?
                                },
                                count: gather.pairs,
                                width: gather.plan.width() as u32,
                                round: round as u32,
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
                .map_err(to_schedule_error)?;
                session
                    .run_direct_round(&DirectRoundSpec {
                        member_idx: 1,
                        batch_round: round,
                        poly: PolyInput::Deg2Direct {
                            sums: &live.round_poly,
                            offset: 0,
                        },
                        reset_wire: false,
                        finish_round: true,
                    })
                    .map_err(to_schedule_error)?;
            }

            session.run_round_grinds(round).map_err(to_schedule_error)?;

            if let Some(gather) = live.prefix.as_ref().filter(|p| round + 1 == p.plan.rounds) {
                session
                    .write_member_claim(0, round, 0)
                    .map_err(to_schedule_error)?;
                let exit_tables = [
                    TableAccess::read(&gather.fields),
                    TableAccess::write(&gather.receipt),
                ];
                let ranges_bytes = gather.plan.ranges() * size_of::<F128>();
                // SAFETY: gather.fields, receipt, challenge, alpha, and output slots are checked.
                unsafe {
                    session.launch_external(
                        "bje_router_slots_gather_exit",
                        None,
                        &exit_tables,
                        |view| {
                            let base = view.input(&gather.fields)?;
                            let out_shares = if gather.plan.shares > 0 {
                                view.output_slot_ptr(1, gather.plan.shares)?
                            } else {
                                ptr::null_mut()
                            };
                            let args = RouterSlotsGatherExitArgs {
                                pairs: base.wrapping_byte_add(ranges_bytes),
                                ranges: base,
                                receipt: view.output(&gather.receipt)?,
                                out_shares,
                                challenge: view.challenge_ptr(round)?,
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
                        },
                    )
                }
                .map_err(to_schedule_error)?;
                session.run_exit(0).map_err(to_schedule_error)?;
            }
        }

        let post_first_output = session.lowered().post_first_output();
        let term_tables = [
            TableAccess::read(&live.fold),
            TableAccess::read(&live.fold_half),
        ];
        // SAFETY: fold banks, challenge slot, and terminal output slots are checked and leased.
        unsafe {
            session.launch_external("bje_router_slots_terminal", None, &term_tables, |view| {
                let fold_base = view.input(&live.fold)?;
                let fold_half_base = view.input(&live.fold_half)?;
                let mut folds = [ptr::null(); SHAPES];
                let mut bind = 0u32;
                for (s, dst) in folds.iter_mut().enumerate() {
                    let at = shape_at_occupied(&self.cuda.occupied[s], SHORT_VARIABLES);
                    let (base, off) = if at.bound.is_multiple_of(2) {
                        (fold_base, self.offsets[s])
                    } else {
                        (fold_half_base, self.offsets[s] / 2)
                    };
                    *dst = base.wrapping_byte_add(off * size_of::<F128>());
                    bind |= u32::from(at.bind) << s;
                }
                let args = RouterSlotsTerminalArgs {
                    folds,
                    challenge: view.challenge_ptr(SHORT_VARIABLES - 1)?,
                    out: view.output_slot_ptr(post_first_output, SHAPES)?,
                    len: SHAPES as u32,
                    bind,
                };
                Ok(ops::bje_router_slots_terminal(
                    &raw const args,
                    view.stream(),
                ))
            })
        }
        .map_err(to_schedule_error)?;
        session.run_post().map_err(to_schedule_error)
    }

    #[cfg(feature = "cuda")]
    fn bank_ptrs(&self, banks: [*mut c_void; 4], bound: usize, shape: usize) -> [*mut c_void; 2] {
        let offset = self.offsets[shape];
        let (fold, weight, off) = if bound.is_multiple_of(2) {
            (banks[0], banks[2], offset)
        } else {
            (banks[1], banks[3], offset / 2)
        };
        let byte = off * size_of::<F128>();
        [fold.wrapping_byte_add(byte), weight.wrapping_byte_add(byte)]
    }

    #[cfg(feature = "cuda")]
    fn build_round_shapes(
        &self,
        banks: [*mut c_void; 4],
        round: usize,
    ) -> ([RouterSlotsShapeRound; SHAPES], u32) {
        let mut shapes = [RouterSlotsShapeRound::default(); SHAPES];
        let mut first_block = 0u32;
        for (s, dst) in shapes.iter_mut().enumerate() {
            let at = shape_at_occupied(&self.cuda.occupied[s], round);
            let [fold_in, weight_in] = self.bank_ptrs(banks, at.bound, s);
            let [fold_out, weight_out] = if at.bind {
                self.bank_ptrs(banks, at.bound + 1, s)
            } else {
                [ptr::null_mut(); 2]
            };
            let items = round_items(at, round);
            let blocks = items.div_ceil(ROUND_THREADS).min(SHAPE_BLOCKS) as u32;
            let flag = |set: bool, bit: u32| if set { bit } else { 0 };
            let mode = flag(at.bind, BIND) | flag(at.active, ACTIVE) | flag(round == 0, TOTAL);
            *dst = RouterSlotsShapeRound {
                fold_in: fold_in.cast_const(),
                weight_in: weight_in.cast_const(),
                fold_out,
                weight_out,
                items: items as u64,
                first_block,
                blocks,
                mode,
                pad: 0,
            };
            first_block += blocks;
        }
        (shapes, first_block.max(1))
    }
}

#[cfg(feature = "cuda")]
struct LiveTables {
    fold: DeviceTable<F128>,
    fold_half: DeviceTable<F128>,
    weight: DeviceTable<F128>,
    weight_half: DeviceTable<F128>,
    shape_state: DeviceTable<F128>,
    round_partials: DeviceTable<F128>,
    round_poly: DeviceTable<F128>,
    round_counter: DeviceTable<u32>,
    eq: DeviceTable<F128>,
    program: DeviceTable<F128>,
    output_weights: DeviceTable<F128>,
    fold_partials: DeviceTable<F128>,
    prefix: Option<PreparedPrefix>,
}

impl PrefixLayout {
    fn accepts(&self, gathers: &[BridgeGatherSpec<'_>]) -> Result<Option<usize>, ScheduleError> {
        for gather in gathers {
            validate_gather(gather, self.plan.rounds)?;
        }
        let max_shares = gathers
            .iter()
            .map(|g| g.exit_shares.len())
            .max()
            .unwrap_or(0);
        if gathers.len() != self.plan.members || max_shares != self.plan.shares {
            return Ok(None);
        }
        Ok(gathers.iter().try_fold(0usize, |count, gather| {
            if !gather.outputs.is_empty() || gather.exit_shares.len() > self.plan.shares {
                return None;
            }
            count
                .checked_add(gather.pairs.len())
                .filter(|&n| n <= self.pairs as usize)
        }))
    }

    #[cfg(feature = "cuda")]
    fn prepare_host(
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
        let (ranges, stride, width, total) = (
            self.plan.ranges(),
            self.plan.pair_stride(),
            self.plan.width(),
            self.plan.fields(pairs)?,
        );
        let pair_owner: Vec<_> = gathers
            .iter()
            .enumerate()
            .flat_map(|(m, g)| (0..g.pairs.len()).map(move |l| (m, l)))
            .collect();
        let fields = ctx.reserve(self.handles.fields, total)?;
        ctx.stage_with(&fields, total, |first, dst: &mut [F128]| {
            for (offset, slot) in dst.iter_mut().enumerate() {
                let idx = first + offset;
                *slot = if idx < ranges {
                    header[idx]
                } else {
                    let (pair_idx, lane) = ((idx - ranges) / stride, (idx - ranges) % stride);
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
        Ok(PreparedPrefix {
            fields,
            receipt: ctx.reserve(self.handles.receipt, self.plan.members)?,
            pairs: resident.total_pairs() as u32,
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
        let table = resident.fields_table();
        if !table.ctx.same_context(ctx)
            || resident.members() != self.plan.members
            || resident.shares() != self.plan.shares
            || resident.pairs() > self.pairs
            || table.len() != expected
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(PreparedPrefix {
            fields: table.clone(),
            receipt: ctx.reserve(self.handles.receipt, self.plan.members)?,
            pairs: resident.pairs(),
            plan: self.plan,
        })
    }
}

fn parse_prefix_shares(schedule: &Schedule) -> Result<usize, ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    let (mut rounds, mut exit_fields, mut exit_start, mut restarted) = (0, 0usize, None, false);
    for &op in schedule.ops() {
        match op {
            Op::AbsorbRound { .. } => rounds += 1,
            Op::Absorb {
                values,
                source: FieldSource::Computed,
                ..
            } if values.len != 0 && rounds == GATHER_DEGREES.len() && !restarted => {
                exit_start = exit_start.or(Some(values.start));
                exit_fields = exit_fields
                    .checked_add(values.len as usize)
                    .ok_or_else(refuse)?;
            }
            Op::RestartClaim { from } => {
                if restarted
                    || rounds != GATHER_DEGREES.len()
                    || exit_start != Some(from)
                    || exit_fields == 0
                {
                    return Err(refuse());
                }
                restarted = true;
            }
            _ => {}
        }
    }
    restarted.then_some(exit_fields - 1).ok_or_else(refuse)
}

fn to_schedule_error(err: EngineError) -> ScheduleError {
    match err {
        EngineError::InvalidDecl(_) | EngineError::Shape(_) => {
            ScheduleError::at(0, Failure::TableShape)
        }
        EngineError::ScheduleOp { op_index, kind } => ScheduleError::Op { op_index, kind },
        EngineError::UnsupportedOp { op_index, op } => ScheduleError::Unsupported { op_index, op },
        EngineError::Plan(err) => ScheduleError::Plan(err),
        EngineError::Gpu(err) => ScheduleError::Gpu(err),
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

    #[cfg(feature = "cuda")]
    use std::ptr;
    use std::sync::Arc;

    #[cfg(feature = "cuda")]
    use binary_jolt_arith::bytecode::BytecodeRow;
    use binary_jolt_arith::{Bytecode, Configuration, CycleFacts, Layout};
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
    use jolt_field::Zero;
    use jolt_sumcheck::ClearSumcheckRecorder;
    use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

    use super::*;
    #[cfg(feature = "cuda")]
    use crate::device::schedule::router_slots::MAX_TRACE_WORDS;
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

    #[cfg(feature = "cuda")]
    struct CudaCase {
        folds: Vec<Vec<F128>>,
        weights: Vec<F128>,
        r_1: Vec<F128>,
        bytecode: Vec<BytecodeRow>,
        words: Vec<Vec<u64>>,
        index: Vec<u32>,
        rows: Vec<u64>,
    }

    struct Case {
        shapes: Arc<[RouterShape]>,
        schedule: Schedule,
        program: FoldProgram,
        layout: Layout,
        bytecode_table: Arc<Bytecode>,
        #[cfg(feature = "cuda")]
        cuda: CudaCase,
    }

    fn case_for(configuration: Configuration, program_kind: Program) -> Case {
        let (_, _, mut witness, mut facts) = program_words_fixture_with_facts::<WhirBits>(
            program_kind,
            LOG_T,
            program_kind.words(),
            3,
            ProgramMode::Committed,
            configuration,
        );
        if configuration.ap() {
            let bytecode = (**witness.bytecode()).clone().with_continuations().unwrap();
            let pad_pc = bytecode.pad_pc().unwrap();
            let [.., penultimate, last] = facts.as_mut_slice() else {
                unreachable!("fixture has at least two cycles");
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
            unreachable!("fixture fits 64-bit digits");
        };
        let state = BinaryProofState::for_witness(trace).unwrap();
        let shapes = state.router_shapes();
        let layout = witness.layout();
        let bytecode = witness.bytecode().rows();
        let r_0 = (0..6).map(field).collect();
        let r_1: Vec<F128> = (0..u64::from(LOG_T)).map(|k| field(k + 10)).collect();
        #[cfg(feature = "cuda")]
        let cuda_r_1 = r_1.clone();
        let routes = Arc::new(RouteTensors::lane(layout, false).unwrap());
        let batch = RouterSlotsBatchSumchecks::new(r_0, r_1, routes, layout).unwrap();
        #[cfg(feature = "cuda")]
        let (words, index, weights, folds) = {
            let mut state = state;
            let cycles = witness.cycle_count();
            let mut words: Vec<_> = (0..MAX_TRACE_WORDS)
                .map(|_| Vec::with_capacity(cycles))
                .collect();
            let mut index = Vec::with_capacity(cycles);
            let reader = state.cycle_reader(trace.plane_view()).unwrap();
            for cycle in 0..cycles {
                let parts = reader.parts(cycle).unwrap();
                let b = parts.base;
                let row = [
                    b.rs1_value,
                    b.rs2_value,
                    b.rd_pre_value,
                    b.ram_read_value,
                    b.next_pc,
                    parts.sources.inc,
                    b.prev_address,
                    b.prev_ft2,
                ];
                for (col, word) in words.iter_mut().zip(row) {
                    col.push(word);
                }
                index.push(
                    bytecode
                        .iter()
                        .position(|r| ptr::eq(r, parts.fetched))
                        .unwrap() as u32,
                );
            }
            let weights = batch
                .router_short
                .weights(field(20), field(21))
                .unwrap()
                .columns()
                .unwrap();
            state.share_fold(trace.plane_view(), &cuda_r_1).unwrap();
            let folds = state.take_fold(&cuda_r_1).unwrap().folds;
            (words, index, weights, folds)
        };
        let trace_layout = TraceLayout::new(layout);
        let program = FoldProgram::new(&shapes, &trace_layout, &**trace.view(), bytecode).unwrap();
        let challenges = batch.draw_challenges(&mut tape()).unwrap();
        let inputs = RouterSlotsBatchInputClaims {
            router_short: RouterShortLaneInputClaims::default(),
        };
        let degrees = batch.degree_schedule().unwrap();
        let schedule = extract(
            ClearSumcheckRecorder::<F128>::new(),
            ClaimChannels {
                inputs: Channel::Private,
                outputs: Channel::Public,
            },
            &degrees,
            &[F128::zero(); SHAPES],
            |rec, tape| {
                batch
                    .begin_batch(&inputs, &challenges, rec, tape)
                    .map(|(h, _)| h)
            },
        )
        .unwrap();
        Case {
            shapes,
            schedule,
            program,
            layout: layout.clone(),
            bytecode_table: witness.bytecode().clone(),
            #[cfg(feature = "cuda")]
            cuda: CudaCase {
                folds,
                weights,
                r_1: cuda_r_1,
                bytecode: bytecode.to_vec(),
                words,
                index,
                rows: witness.bits().as_flattened().to_vec(),
            },
        }
    }

    // keep: (a) at log T 26 declared engine tables fit the device beside the committed plan and stay below 21 B/cycle
    #[test]
    fn declared_tables_fit_at_log_t_26() {
        let case = case_for(Configuration::RV64I, Program::ByteCopy);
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
        shape
            .router_slots(&case.layout, &case.bytecode_table, 0, 0)
            .unwrap();
        assert!(fits(&shape).unwrap().bytes() <= DEVICE_BYTES);

        let mut big = Shape::new(log_t as u32, 1, Vec::new());
        big.commit(&commit).unwrap();
        big.outer(1 << (log_t - 12)).unwrap();
        let batch = RouterSlotsBatch::declare(
            &mut big,
            case.schedule.clone(),
            &case.shapes,
            case.program.fields_len() + (3 << 20),
        )
        .unwrap();
        assert!(fits(&big).unwrap().bytes() <= DEVICE_BYTES);
        assert!(batch.bytes() < 21 << log_t, "{}", batch.bytes());
    }

    #[cfg(feature = "cuda")]
    mod device {
        use std::array::from_fn;
        use std::mem::take;
        use std::ops::Range;

        use binary_jolt_kernels::round::eq::eq_table;
        use binary_jolt_kernels::router::short::RouterShortCore;
        use binary_jolt_transcript::schedule::{
            replay, run_host, BatchClaim, OpSink, ProducerInputs, RoundMessage, ValueRange,
        };
        use binary_jolt_verifier::ids::Router;
        use binary_jolt_verifier::public::routes::VARIANT_COUNT_SOURCES;
        use jolt_field::One;
        use jolt_poly::UnivariatePoly;
        use jolt_sumcheck::ProveRounds;

        use super::*;
        use crate::device::expand::{ExpandCapacity, ExpandSource};
        use crate::device::schedule::router_slots::{MAX_COLUMNS, ROW_DIGITS};
        use crate::device::{whir, Device};
        use crate::CudaBackend;

        const FOLD_THREADS: usize = 256;

        fn expected_route_weights(shapes: &[RouterShape], output_weights: &[F128]) -> Vec<F128> {
            let mut out = Vec::new();
            for shape in shapes {
                let mut table = vec![F128::zero(); shape.fold_len()];
                for entry in shape.route() {
                    table[shape.fold_index(entry.source, entry.selector)] +=
                        output_weights[entry.column];
                }
                out.extend(table);
            }
            out
        }

        struct FoldFixture {
            _device: Device,
            ctx: ProofContext,
            words: Vec<DeviceTable<u64>>,
            index: DeviceTable<u32>,
            rows: DeviceTable<u64>,
            eq: DeviceTable<F128>,
            program: DeviceTable<F128>,
            fold: DeviceTable<F128>,
            weight: DeviceTable<F128>,
            output_weights: DeviceTable<F128>,
            partials: DeviceTable<F128>,
        }

        impl FoldFixture {
            fn new(case: &Case, extra: impl FnOnce(&mut Shape)) -> (Self, Shape) {
                let cycles = case.cuda.index.len();
                let mut shape = Shape::new(u32::from(LOG_T), 1, Vec::new());
                let batch = RouterSlotsBatch::declare(
                    &mut shape,
                    case.schedule.clone(),
                    &case.shapes,
                    case.program.fields_len(),
                )
                .unwrap();
                let live = ROUTER_SLOTS..=ROUTER_SLOTS;
                let word_ids: [TableId<u64>; MAX_TRACE_WORDS] =
                    from_fn(|_| shape.table::<u64>(cycles, live.clone()).unwrap());
                let index_id = shape.table::<u32>(cycles, live.clone()).unwrap();
                let rows_id = shape.table::<u64>(case.cuda.rows.len(), live).unwrap();
                extra(&mut shape);
                let device = Device::new(0, &shape).unwrap();
                let ctx = device.begin().unwrap();
                let words = word_ids
                    .into_iter()
                    .zip(&case.cuda.words)
                    .map(|(id, v)| DeviceTable::from_host(&ctx, id, v).unwrap())
                    .collect();
                let partials_len = FoldProgram::partial_fields(
                    cycles,
                    batch.fold_fields(),
                    case.program.bytecode_rows(),
                )
                .unwrap();
                let h = &batch.tables.cuda;
                let fixture = Self {
                    _device: device,
                    index: DeviceTable::from_host(&ctx, index_id, &case.cuda.index).unwrap(),
                    rows: DeviceTable::from_host(&ctx, rows_id, &case.cuda.rows).unwrap(),
                    eq: ctx
                        .reserve(h.eq, FoldProgram::equality_len(cycles))
                        .unwrap(),
                    program: DeviceTable::from_host(&ctx, h.program, case.program.packed_fields())
                        .unwrap(),
                    fold: ctx.reserve(h.fold, batch.fold_fields()).unwrap(),
                    weight: ctx.reserve(h.weight, batch.fold_fields()).unwrap(),
                    output_weights: DeviceTable::from_host(
                        &ctx,
                        h.output_weights,
                        &case.cuda.weights,
                    )
                    .unwrap(),
                    partials: ctx.reserve(h.fold_partials, partials_len).unwrap(),
                    ctx,
                    words,
                };
                (fixture, shape)
            }

            fn fold_args(
                &self,
                case: &Case,
                constant_suffix: Option<usize>,
                crossings_bound: bool,
                crossings: [*const c_void; 2],
                history_fault: *const c_void,
            ) -> FoldArgs {
                case.program
                    .args(Addresses {
                        words: from_fn(|i| self.words[i].device()),
                        index: self.index.device(),
                        rows: self.rows.device(),
                        program: self.program.device(),
                        eq: self.eq.device(),
                        fold: self.fold.device(),
                        weight: self.weight.device(),
                        output_weights: self.output_weights.device(),
                        partials: self.partials.device(),
                        counter: ptr::null(),
                        r_1: &case.cuda.r_1,
                        cycles: case.cuda.index.len(),
                        constant_suffix,
                        crossings_bound,
                        crossings,
                        history_fault,
                    })
                    .unwrap()
            }

            fn launch(&self, args: &FoldArgs, extra: &[DeviceTable<F128>]) {
                let mut inputs: Vec<_> =
                    self.words.iter().map(DeviceTable::ordered_fields).collect();
                inputs.extend([self.index.ordered_fields(), self.rows.ordered_fields()]);
                inputs.extend(extra.iter().cloned());
                let tables = inputs.iter().chain([
                    &self.fold,
                    &self.weight,
                    &self.output_weights,
                    &self.eq,
                    &self.program,
                    &self.partials,
                ]);
                self.ctx
                    .launch("bje_router_slots_fold", tables, |stream| {
                        // SAFETY: every buffer comes from the shaped arena and stays leased.
                        unsafe { ops::bje_router_slots_fold(ptr::from_ref(args), stream) }
                    })
                    .unwrap();
            }
        }

        #[derive(Clone)]
        struct OwnedGather {
            pairs: Vec<[Vec<F128>; 2]>,
            coefficients: Vec<F128>,
            exit_shares: Vec<Range<usize>>,
        }

        impl OwnedGather {
            fn spec(&self) -> BridgeGatherSpec<'_> {
                BridgeGatherSpec {
                    pairs: &self.pairs,
                    coefficients: &self.coefficients,
                    outputs: &[],
                    exit_shares: &self.exit_shares,
                }
            }

            fn claim(&self) -> F128 {
                self.pairs
                    .iter()
                    .zip(&self.coefficients)
                    .map(|([l, r], &c)| c * l.iter().zip(r).map(|(&a, &b)| a * b).sum::<F128>())
                    .sum()
            }
        }

        struct CpuOracle {
            core: RouterShortCore,
            gathers: Vec<OwnedGather>,
            prefix_rounds: usize,
            shares: usize,
            native_coeff: u32,
            prefix_coeff: Option<u32>,
            native_claim: F128,
            native_last: Option<UnivariatePoly<F128>>,
            exit_values: Vec<F128>,
            outputs: Vec<F128>,
            finals: Vec<F128>,
        }

        impl OpSink for CpuOracle {
            fn round_message(
                &mut self,
                round: u32,
                inputs: ProducerInputs<'_>,
            ) -> Result<RoundMessage, Failure> {
                let bind = (round > 0).then(|| *inputs.recorded.squeezed.last().unwrap());
                if let (Some(r), Some(poly)) = (bind, &self.native_last) {
                    self.native_claim = poly.evaluate(r);
                }
                let poly = self
                    .core
                    .prove_round(bind, round as usize, self.native_claim)
                    .map_err(|_| Failure::Sink)?;
                let c_native = inputs.values.read_field(self.native_coeff)?;
                let mut coeffs = [0, 1, 2].map(|k| c_native * poly.coefficients()[k]);
                self.native_last = Some(poly);
                if (round as usize) < self.prefix_rounds {
                    let alpha = inputs.values.read_field(self.prefix_coeff.unwrap())?;
                    let mut sum = [F128::zero(); 3];
                    for gather in &mut self.gathers {
                        for ([left, right], &coeff) in
                            gather.pairs.iter_mut().zip(&gather.coefficients)
                        {
                            if let Some(r) = bind {
                                *left = left
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .map(|p| p[0] + r * (p[1] + p[0]))
                                    .collect();
                                *right = right
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .map(|p| p[0] + r * (p[1] + p[0]))
                                    .collect();
                            }
                            let mut msg = [F128::zero(); 3];
                            let (l_pairs, _) = left.as_chunks::<2>();
                            let (r_pairs, _) = right.as_chunks::<2>();
                            for (l, r) in l_pairs.iter().zip(r_pairs) {
                                let p0 = l[0] * r[0];
                                let p2 = (l[0] + l[1]) * (r[0] + r[1]);
                                msg[0] += p0;
                                msg[1] += p0 + p2 + l[1] * r[1];
                                msg[2] += p2;
                            }
                            for k in 0..3 {
                                sum[k] += coeff * msg[k];
                            }
                        }
                    }
                    for k in 0..3 {
                        coeffs[k] += alpha * sum[k];
                    }
                }
                Ok(RoundMessage {
                    compressed: vec![coeffs[0], coeffs[2]],
                    omitted: coeffs[1],
                })
            }

            fn computed_field(
                &mut self,
                _: u32,
                inputs: ProducerInputs<'_>,
            ) -> Result<F128, Failure> {
                let r = *inputs.recorded.squeezed.last().unwrap();
                if self.prefix_rounds > 0 && inputs.recorded.computed.len() < 1 + self.shares {
                    if self.exit_values.is_empty() {
                        let c_native = inputs.values.read_field(self.native_coeff)?;
                        let alpha = inputs.values.read_field(self.prefix_coeff.unwrap())?;
                        let mut fields = vec![F128::zero(); 1 + self.shares];
                        fields[0] = c_native * self.native_last.as_ref().unwrap().evaluate(r);
                        self.finals.clear();
                        for gather in &self.gathers {
                            let vals: Vec<F128> = gather
                                .pairs
                                .iter()
                                .zip(&gather.coefficients)
                                .map(|([l, rw], &c)| {
                                    c * (l[0] + r * (l[1] + l[0])) * (rw[0] + r * (rw[1] + rw[0]))
                                })
                                .collect();
                            self.finals.push(vals.iter().copied().sum());
                            for (share, range) in gather.exit_shares.iter().enumerate() {
                                fields[1 + share] +=
                                    alpha * vals[range.clone()].iter().copied().sum::<F128>();
                            }
                        }
                        fields.reverse();
                        self.exit_values = fields;
                    }
                    return self.exit_values.pop().ok_or(Failure::Sink);
                }
                if self.outputs.is_empty() {
                    self.core.finish_rounds(r).map_err(|_| Failure::Sink)?;
                    let vals = self.core.final_values().map_err(|_| Failure::Sink)?;
                    self.outputs = vals.iter().rev().map(|&(fold, _)| fold).collect();
                }
                self.outputs.pop().ok_or(Failure::Sink)
            }
        }

        fn host_run(
            case: &Case,
            schedule: &Schedule,
            gathers: Vec<OwnedGather>,
            shares: usize,
        ) -> (Run, Values, Vec<F128>) {
            let core = RouterShortCore::with_output_weights(
                &case.shapes,
                &case.cuda.weights,
                case.cuda.folds.clone(),
            )
            .unwrap();
            let native_claim = core.input_claim();
            let claim = schedule.batch_claim().unwrap();
            let mut fields = vec![None; schedule.slot_counts().0 as usize];
            fields[claim.inputs.start as usize] = Some(native_claim);
            let prefix_rounds = if gathers.is_empty() {
                0
            } else {
                fields[claim.inputs.start as usize + 1] =
                    Some(gathers.iter().map(OwnedGather::claim).sum());
                GATHER_DEGREES.len()
            };
            let values = Values::new(fields, Vec::new());
            let mut oracle = CpuOracle {
                core,
                gathers,
                prefix_rounds,
                shares,
                native_coeff: claim.coefficients.start,
                prefix_coeff: (prefix_rounds > 0).then_some(claim.coefficients.start + 1),
                native_claim,
                native_last: None,
                exit_values: Vec::new(),
                outputs: Vec::new(),
                finals: Vec::new(),
            };
            let run = run_host(schedule, &mut tape(), &mut values.clone(), &mut oracle).unwrap();
            (run, values, oracle.finals)
        }

        fn build_prefix_schedule(native: &Schedule, shares: usize) -> Schedule {
            let (slots, digests, nonces) = native.slot_counts();
            let BatchClaim {
                inputs,
                coefficients,
            } = native.batch_claim().unwrap();
            let (count, fields) = (inputs.len + 1, 1 + shares as u32);
            let (in0, c0, f0) = (slots, slots + count, slots + 2 * count);
            let end = f0 + fields;
            let mut b = Schedule::builder(end, digests, nonces);
            let (mut bound, mut pending) = (0usize, false);
            for &op in native.ops() {
                match op {
                    Op::Absorb {
                        values,
                        channel: Channel::Private,
                        source: FieldSource::Slots,
                    } if (inputs.start..inputs.start + inputs.len).contains(&values.start) => {
                        b.push(Op::Absorb {
                            values: ValueRange {
                                start: in0 + values.start - inputs.start,
                                len: 1,
                            },
                            channel: Channel::Private,
                            source: FieldSource::Slots,
                        })
                        .unwrap();
                    }
                    Op::Squeeze { into }
                        if (coefficients.start..coefficients.start + coefficients.len)
                            .contains(&into.start) =>
                    {
                        b.push(Op::Squeeze {
                            into: ValueRange {
                                start: c0 + into.start - coefficients.start,
                                len: into.len,
                            },
                        })
                        .unwrap();
                        if into.start + into.len == coefficients.start + coefficients.len {
                            b.push(Op::Squeeze {
                                into: ValueRange {
                                    start: c0 + coefficients.len,
                                    len: 1,
                                },
                            })
                            .unwrap();
                        }
                    }
                    Op::AbsorbRound { .. } => {
                        pending = true;
                        b.push(op).unwrap();
                    }
                    Op::Squeeze { into } if into.len != 0 && take(&mut pending) => {
                        b.push(op).unwrap();
                        bound += 1;
                        if bound == GATHER_DEGREES.len() {
                            for slot in f0..end {
                                b.push(Op::Absorb {
                                    values: ValueRange {
                                        start: slot,
                                        len: 1,
                                    },
                                    channel: Channel::Public,
                                    source: FieldSource::Computed,
                                })
                                .unwrap();
                            }
                            b.push(Op::RestartClaim { from: f0 }).unwrap();
                        }
                    }
                    _ => b.push(op).unwrap(),
                }
            }
            b.build(Some(BatchClaim {
                inputs: ValueRange {
                    start: in0,
                    len: count,
                },
                coefficients: ValueRange {
                    start: c0,
                    len: count,
                },
            }))
            .unwrap()
        }

        fn read_fields(table: &DeviceTable<F128>) -> Vec<F128> {
            DeviceTable::to_host(table).unwrap()
        }

        // keep: (c) warp and block device folds plus GPU-expanded eq/weight match CPU across both packed widths and the suffix cutoff
        #[test]
        #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
        fn device_fold_matches_cpu() {
            let case = case_for(Configuration::RV64I, Program::Separating);
            let cycles = case.cuda.index.len();
            let (r_lo, r_hi) = case.cuda.r_1.split_at(case.cuda.r_1.len() / 2);
            let mut expected_eq = eq_table(r_lo, None);
            expected_eq.extend(eq_table(r_hi, None));
            let expected_w = expected_route_weights(&case.shapes, &case.cuda.weights);
            let expected_f = case.cuda.folds.concat();
            for (start, groups, warp) in [
                (FOLD_THREADS / 2, 1, true),
                (FOLD_THREADS / 2, 4, true),
                (FOLD_THREADS, 1, true),
                (FOLD_THREADS + 1, 1, false),
                (FOLD_THREADS + 1, 4, false),
            ] {
                assert!(case.cuda.index[start..]
                    .iter()
                    .all(|&i| i == case.cuda.index[start]));
                for word in &case.cuda.words {
                    assert!(word[start..].iter().all(|&w| w == word[start]));
                }
                let (fix, _) = FoldFixture::new(&case, |_| {});
                let mut args =
                    fix.fold_args(&case, Some(start), false, [ptr::null(); 2], ptr::null());
                assert_eq!(args.blocks as usize, cycles.div_ceil(FOLD_THREADS));
                assert_eq!(args.warp_only, u32::from(warp));
                let count = args.column_count as usize;
                assert!((1..=ROW_DIGITS).contains(&count));
                if groups == 4 {
                    let shift = MAX_COLUMNS - count;
                    let filler = args.columns[0];
                    args.columns[count..shift].fill(filler);
                    args.columns.copy_within(..count, shift);
                    args.column_count = MAX_COLUMNS as u32;
                    let mut moved = false;
                    for pass in &mut args.passes[..args.pass_count as usize] {
                        for factor in &mut pass.factors[..pass.factor_count as usize] {
                            if (*factor & 0xff) as usize >= ROW_DIGITS {
                                *factor += shift as u32;
                                moved = true;
                            }
                        }
                    }
                    assert!(moved);
                }
                assert_eq!((args.column_count as usize).div_ceil(ROW_DIGITS), groups);
                fix.launch(&args, &[]);
                assert_eq!(read_fields(&fix.eq), expected_eq);
                assert_eq!(read_fields(&fix.weight), expected_w);
                assert_eq!(
                    read_fields(&fix.fold),
                    expected_f,
                    "suffix={start} groups={groups} warp={warp}"
                );
            }
        }

        // keep: (c) placed straddle counts in the engine fold add into VARIANT_COUNT_SOURCES and gate on history_fault
        #[test]
        #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
        fn placed_straddle_counts_fold_and_gate_on_fault() {
            let case = case_for(Configuration::RV64I, Program::Separating);
            let cycles = case.cuda.index.len();
            let eq = eq_table(&case.cuda.r_1, None);
            let v_idx = Router::Variant.index();
            let variant = &case.shapes[v_idx];
            let v_base: usize = case.shapes[..v_idx].iter().map(RouterShape::fold_len).sum();
            let bitmap_words = cycles.div_ceil(64);
            let (mut load_bits, mut store_bits) =
                (vec![0_u64; bitmap_words], vec![0_u64; bitmap_words]);
            for c in (1..cycles).step_by(5) {
                load_bits[c / 64] |= 1_u64 << (c % 64);
            }
            for c in (2..cycles).step_by(7) {
                store_bits[c / 64] |= 1_u64 << (c % 64);
            }
            let (mut load_id, mut store_id, mut fault_id) = (None, None, None);
            let (fix, _) = FoldFixture::new(&case, |shape| {
                let live = ROUTER_SLOTS..=ROUTER_SLOTS;
                load_id = Some(shape.table::<u64>(bitmap_words, live.clone()).unwrap());
                store_id = Some(shape.table::<u64>(bitmap_words, live.clone()).unwrap());
                fault_id = Some(shape.table::<u32>(1, live).unwrap());
            });
            let load_t = DeviceTable::from_host(&fix.ctx, load_id.unwrap(), &load_bits).unwrap();
            let store_t = DeviceTable::from_host(&fix.ctx, store_id.unwrap(), &store_bits).unwrap();
            let fault_t = fix.ctx.reserve(fault_id.unwrap(), 1).unwrap();
            let base_fold = case.cuda.folds.concat();

            for (has_load, has_store, fault_val) in [
                (true, false, 0u32),
                (false, true, 0),
                (true, true, 0),
                (true, true, 1),
            ] {
                fix.ctx.write_host(&fault_t, &[fault_val]).unwrap();
                let mut extra = vec![fault_t.ordered_fields()];
                if has_load {
                    extra.push(load_t.ordered_fields());
                }
                if has_store {
                    extra.push(store_t.ordered_fields());
                }
                let args = fix.fold_args(
                    &case,
                    None,
                    true,
                    [
                        if has_load {
                            load_t.device()
                        } else {
                            ptr::null()
                        },
                        if has_store {
                            store_t.device()
                        } else {
                            ptr::null()
                        },
                    ],
                    fault_t.device(),
                );
                fix.launch(&args, &extra);
                let mut expected = base_fold.clone();
                if fault_val == 0 {
                    for (c, (&row, &w)) in case.cuda.index.iter().zip(&eq).enumerate() {
                        let Some(sel) = case.cuda.bytecode[row as usize]
                            .variant
                            .and_then(|v| case.layout.configuration().selector(v))
                        else {
                            continue;
                        };
                        if has_load && (load_bits[c / 64] >> (c % 64)) & 1 != 0 {
                            expected[v_base + variant.fold_index(VARIANT_COUNT_SOURCES[0], sel)] +=
                                w;
                        }
                        if has_store && (store_bits[c / 64] >> (c % 64)) & 1 != 0 {
                            expected[v_base + variant.fold_index(VARIANT_COUNT_SOURCES[1], sel)] +=
                                w;
                        }
                    }
                    assert_ne!(expected, base_fold, "load={has_load} store={has_store}");
                }
                assert_eq!(
                    read_fields(&fix.fold),
                    expected,
                    "load={has_load} store={has_store} fault={fault_val}"
                );
            }
        }

        fn run_engine_case(
            case: &Case,
            configuration: Configuration,
            schedule: &Schedule,
            values: &Values,
            gathers: &[BridgeGatherSpec<'_>],
        ) -> (Run, Vec<F128>) {
            let mut shape = Shape::new(u32::from(LOG_T), 1, Vec::new());
            let commit = CheckedCommitShape::trace(
                BitsGeometry {
                    log_rows: usize::from(LOG_T),
                },
                ParameterSet::trace(1).unwrap(),
                TraceOpening::Public,
            )
            .unwrap();
            shape.commit(&commit).unwrap();
            let batch = if gathers.is_empty() {
                RouterSlotsBatch::declare(
                    &mut shape,
                    schedule.clone(),
                    &case.shapes,
                    case.program.fields_len(),
                )
                .unwrap()
            } else {
                let pairs: usize = gathers.iter().map(|g| g.pairs.len()).sum();
                RouterSlotsBatch::declare_prefix(
                    &mut shape,
                    schedule.clone(),
                    &case.shapes,
                    case.program.fields_len(),
                    gathers.len(),
                    pairs,
                )
                .unwrap()
            };
            let cycles = case.cuda.index.len();
            shape
                .expand(ExpandCapacity {
                    zicclsm: configuration.zicclsm(),
                    bytecode_rows: case.cuda.bytecode.len(),
                    tape: cycles,
                    patches: cycles * MAX_TRACE_WORDS,
                })
                .unwrap();
            let backend = CudaBackend::new(0, &shape).unwrap();
            let session = backend.session(&shape).unwrap();
            let ctx = session.context();
            let (rows, rem) = case.cuda.rows.as_chunks::<4>();
            assert_eq!(rem, [] as [u64; 0]);
            let offset = whir::rows_offset(&ctx.device().plan, rows.len()).unwrap();
            let claimed = whir::stage_rows(ctx, offset, rows.len(), &case.cuda.rows).unwrap();
            let claim = claimed.share();
            drop(claimed);
            let words = &case.cuda.words;
            session
                .publish_expansion(ExpandSource {
                    layout: &case.layout,
                    bytecode: &case.cuda.bytecode,
                    rows,
                    claim,
                    cycles,
                    ram_trace: None,
                    truth: &|c| Some(from_fn(|w| words[w][c])),
                    suffix: None,
                })
                .unwrap();
            let start = EndState::capture(&tape()).unwrap();
            let call = RouterSlotsRunInputs {
                r_1: &case.cuda.r_1,
                output_weights: &case.cuda.weights,
                start: &start,
                values,
            };
            session
                .with_expanded_trace(|trace| {
                    batch.run_resident(
                        ctx,
                        trace,
                        &case.program,
                        call,
                        RouterSlotsPrefix::Host(gathers),
                        None,
                        || {},
                    )
                })
                .unwrap()
                .unwrap()
        }

        // keep: (c) engine router.slots matches CPU prover on RV64I, mask-63 (with nonzero Exit), shifted leading draws, and hosted prefix with round-6 exit + RestartClaim
        #[test]
        #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
        fn device_engine_matches_cpu_router_slots() {
            for configuration in [Configuration::RV64I, Configuration::from_mask(63).unwrap()] {
                let case = case_for(configuration, Program::ByteCopy);
                let (host, values, _) = host_run(&case, &case.schedule, Vec::new(), 0);
                if configuration.ap() {
                    assert_ne!(host.records.computed[Router::Branch.index()], F128::zero());
                }
                let (run, finals) =
                    run_engine_case(&case, configuration, &case.schedule, &values, &[]);
                assert_eq!(finals, [] as [F128; 0]);
                assert_eq!(run, host, "{configuration:?}");
                let wire: Vec<_> = run
                    .records
                    .rounds
                    .iter()
                    .flat_map(|r| r.compressed.iter().copied())
                    .collect();
                let replay_one = |r: &Run| {
                    let mut computed = r.records.computed.iter().copied();
                    replay(
                        &case.schedule,
                        &mut tape(),
                        &mut values.clone(),
                        r,
                        &wire,
                        |_, _| computed.next().ok_or(Failure::UnsetValue),
                    )
                    .unwrap()
                    .unwrap()
                };
                assert_eq!(replay_one(&run), replay_one(&host), "{configuration:?}");
            }

            let rv64i = case_for(Configuration::RV64I, Program::ByteCopy);
            let (fields, digests, nonces) = rv64i.schedule.slot_counts();
            let mut sb = Schedule::builder(fields + 1, digests, nonces);
            sb.push(Op::Squeeze {
                into: ValueRange {
                    start: fields,
                    len: 1,
                },
            })
            .unwrap();
            for &op in rv64i.schedule.ops() {
                sb.push(op).unwrap();
            }
            let shifted = sb.build(rv64i.schedule.batch_claim()).unwrap();
            let (host_s, values_s, _) = host_run(&rv64i, &shifted, Vec::new(), 0);
            let (dev_s, _) =
                run_engine_case(&rv64i, Configuration::RV64I, &shifted, &values_s, &[]);
            assert_eq!(dev_s, host_s);

            let width = 1usize << GATHER_DEGREES.len();
            let mk_pair = |s: u64| {
                [
                    (0..width as u64).map(|i| field(s + i)).collect(),
                    (0..width as u64).map(|i| field(s + 1000 + i)).collect(),
                ]
            };
            let gathers = vec![
                OwnedGather {
                    pairs: vec![mk_pair(100), mk_pair(200)],
                    coefficients: vec![F128::one(), field(300)],
                    exit_shares: vec![0..1, 1..2],
                },
                OwnedGather {
                    pairs: vec![mk_pair(400)],
                    coefficients: vec![field(500)],
                    exit_shares: vec![0..1, 0..0],
                },
            ];
            let specs: Vec<_> = gathers.iter().map(OwnedGather::spec).collect();
            let prefix_sched = build_prefix_schedule(&rv64i.schedule, 2);
            let (host_p, values_p, host_finals) =
                host_run(&rv64i, &prefix_sched, gathers.clone(), 2);
            let (dev_p, dev_finals) = run_engine_case(
                &rv64i,
                Configuration::RV64I,
                &prefix_sched,
                &values_p,
                &specs,
            );
            assert_eq!(dev_p, host_p);
            assert_eq!(dev_finals, host_finals);
        }
    }
}
