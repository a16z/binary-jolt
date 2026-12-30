use crate::device::telemetry::{self, Phase, Producer, Stage};
use binary_jolt_transcript::schedule::Output as WireOutput;
use std::sync::Arc;

use binary_jolt_arith::{Bytecode, Layout};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::routers::router_shapes;
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::{ClearSends, CpuKernels};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::device::{
    BridgeGatherSpec, DeviceCompletion, DeviceMemberTerminal, DevicePrefixExit, HostedDeviceSpec,
};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::router::slots::check_queued;
use binary_jolt_prover::state::{Host, ProofScope, PublishHosted, RestoreHosted, TakeHosted};
use binary_jolt_transcript::event::{Action, Message};
use binary_jolt_transcript::schedule::{
    extract, Channel, ClaimChannels, EndState, FieldSource, Op, Schedule, Values,
};
use binary_jolt_verifier::bitz::bridge::slots::{self, SlotsShape, GATHER_DEGREES};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::proof::RouterFoldValues;
use binary_jolt_verifier::public::routes::{lane::ROW_VARIABLES, RouteTensors, ROUTERS};
use binary_jolt_verifier::stages::router::slots::{
    verify::{self, Inputs},
    Output, RouterShortLaneInputClaims, RouterSlotsBatchInputClaims, RouterSlotsBatchSumchecks,
};
use binary_jolt_verifier::stages::spartan::lane::Output as Outer;
use binary_jolt_verifier::stages::wire::Plan;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::{One, Zero, F128};

use super::schedule::{error, hosted_schedule, HostedWindow};
use super::{
    device, finish_and_replay, mark_skipped, prover, seed, shape_error,
    straddle_dimensions_from_ports, values, SLOTS,
};
use crate::device::engine::{RouterSlotsBatch, RouterSlotsPrefix, RouterSlotsRunInputs};
use crate::device::schedule::{
    bigint::MixedSlotMember,
    preparation_pool,
    router_slots::{
        validate_gather, FoldProgram, ResidentGatherPlan, ResidentPrefixTables, TraceOrigin,
    },
    ScheduleError,
};
use crate::device::ExpandedTrace;
use crate::device::{DeviceTable, StreamArtifacts};
use crate::{CudaSession, Shape};

const BATCH: &str = "router.slots";

fn admit_gather<'a>(
    gather: BridgeGatherSpec<'a>,
    degrees: &[usize],
    exits: bool,
) -> Result<Option<BridgeGatherSpec<'a>>, ScheduleError> {
    validate_gather(&gather, degrees.len())?;
    Ok((exits && degrees == GATHER_DEGREES && gather.outputs.is_empty()).then_some(gather))
}

/// The plan's native input cells and each value slot's action on `job`,
/// once `job` gives the native cells their slots, the `gathers` one α and one
/// aggregate slot, and the plan's exit and outputs its computed fields at the
/// same rounds.
fn translate(
    plan: &Plan,
    job: &RouterSlotsBatch,
    gathers: usize,
) -> Result<(usize, Vec<Action>), ScheduleError> {
    if job.prefix_members() != gathers {
        return Err(shape_error());
    }
    slot_actions(plan, job.schedule(), gathers)
}

fn slot_actions(
    plan: &Plan,
    schedule: &Schedule,
    gathers: usize,
) -> Result<(usize, Vec<Action>), ScheduleError> {
    let (cells, inputs) = match plan.inputs().events[..] {
        [(action, cells)] if gathers == 0 => (cells, vec![action; cells]),
        [(action, cells), (gather, count)] if count == gathers => {
            (cells, [vec![action; cells], vec![gather]].concat())
        }
        _ => return Err(shape_error()),
    };
    let range = schedule.batch_claim().ok_or_else(shape_error)?.inputs;
    let mut slots = vec![Action::Absorb; schedule.slot_counts().0 as usize];
    let start = range.start as usize;
    (slots.get_mut(start..start + inputs.len()))
        .filter(|_| range.len as usize == inputs.len())
        .ok_or_else(shape_error)?
        .copy_from_slice(&inputs);
    let mut planned =
        (plan.events().filter(|(_, id)| id.message != Message::Input)).flat_map(|(action, id)| {
            let fields = if id.message == Message::Round {
                1
            } else {
                id.width
            };
            std::iter::repeat_n((action, id.message), fields)
        });
    let mut next = |message| match planned.next() {
        Some((action, planned)) if planned == message => Ok(action),
        _ => Err(shape_error()),
    };
    let total_rounds = schedule
        .ops()
        .iter()
        .filter(|op| matches!(op, Op::AbsorbRound { .. }))
        .count();
    let mut rounds_seen = 0usize;
    for &op in schedule.ops() {
        let (message, values) = match op {
            Op::AbsorbRound { .. } => {
                if next(Message::Round)? != Action::Send {
                    return Err(shape_error());
                }
                rounds_seen += 1;
                continue;
            }
            Op::Absorb {
                values,
                source: FieldSource::Computed,
                ..
            } if values.len != 0 => {
                let message = if rounds_seen < total_rounds {
                    Message::Exit
                } else {
                    Message::Output
                };
                (message, values)
            }
            _ => continue,
        };
        for slot in values.start..values.start + values.len {
            *slots.get_mut(slot as usize).ok_or_else(shape_error)? = next(message)?;
        }
    }
    planned
        .next()
        .is_none()
        .then_some((cells, slots))
        .ok_or_else(shape_error)
}

/// The values a slot job starts from, with each skipped run derived, and
/// whether its replay sends a slot.
fn planned_values<'a>(
    schedule: &Schedule,
    claims: &[F128],
    actions: &'a [Action],
) -> Result<(Values, impl Fn(FieldSource, u32) -> bool + 'a), ScheduleError> {
    let mut values = values(schedule, claims)?;
    mark_skipped(actions, &mut values)?;
    Ok((values, |_, slot| {
        actions.get(slot as usize) == Some(&Action::Send)
    }))
}

fn has_resident_prefix(members: &[Box<dyn HostedProver>]) -> bool {
    members.iter().any(|member| {
        matches!(
            member.device_spec(),
            Some(HostedDeviceSpec::ResidentBigintPrefix(_))
        )
    })
}

enum SlotsAdmission<'a> {
    Native,
    Gathers(Vec<BridgeGatherSpec<'a>>),
    ResidentBigintPrefix {
        members: Vec<MixedSlotMember<'a>>,
        exit_shares: usize,
    },
    Unsupported,
}

fn admit_slots_members<'a>(
    members: &'a [Box<dyn HostedProver>],
    families: &FamilyDescriptor,
) -> Result<SlotsAdmission<'a>, ScheduleError> {
    if members.is_empty() {
        return Ok(SlotsAdmission::Native);
    }
    if has_resident_prefix(members) {
        let placement = families.bigint_placement().ok_or_else(shape_error)?;
        let ported = placement.ported().count();
        let max_allowed = if ported == 0 { 0 } else { 1 + ported };
        let mut exit_shares = 0usize;
        let mut admitted = Vec::with_capacity(members.len());
        for member in members {
            match member.device_spec() {
                Some(HostedDeviceSpec::ResidentBigintPrefix(spec)) => {
                    if !member.exits()
                        || member.degrees() != GATHER_DEGREES
                        || spec.exit_fields > max_allowed
                    {
                        return Err(shape_error());
                    }
                    exit_shares = exit_shares.max(spec.exit_fields);
                    admitted.push(MixedSlotMember::ResidentBigint {
                        gather_index: spec.gather_index,
                    });
                }
                Some(HostedDeviceSpec::BridgeGather(gather)) => {
                    validate_gather(&gather, GATHER_DEGREES.len())?;
                    if !member.exits()
                        || member.degrees() != GATHER_DEGREES
                        || !gather.outputs.is_empty()
                    {
                        return Err(shape_error());
                    }
                    exit_shares = exit_shares.max(gather.exit_shares.len());
                    admitted.push(MixedSlotMember::HostGather(gather));
                }
                _ => {
                    return Err(ScheduleError::Unsupported {
                        op_index: 0,
                        op: "mixed resident bigint prefix and non-gather slot members",
                    });
                }
            }
        }
        let _ = MixedSlotMember::validate_batch(&admitted)?;
        return Ok(SlotsAdmission::ResidentBigintPrefix {
            members: admitted,
            exit_shares,
        });
    }
    let mut gathers = Vec::with_capacity(members.len());
    for member in members {
        if let Some(HostedDeviceSpec::BridgeGather(gather)) = member.device_spec() {
            gathers.extend(admit_gather(gather, member.degrees(), member.exits())?);
        }
    }
    if gathers.len() == members.len() {
        Ok(SlotsAdmission::Gathers(gathers))
    } else {
        Ok(SlotsAdmission::Unsupported)
    }
}

enum SelectedSlots<'a> {
    Native(&'a RouterSlotsBatch),
    Gathers(&'a RouterSlotsBatch, Vec<BridgeGatherSpec<'a>>),
    Bound(&'a RouterSlotsBatch, DeviceTable<F128>, ResidentGatherPlan),
    ResidentPending(&'a RouterSlotsBatch, Vec<MixedSlotMember<'a>>, usize),
}

enum PreparedSlots<'a> {
    Native(&'a RouterSlotsBatch),
    Gathers(&'a RouterSlotsBatch, Vec<BridgeGatherSpec<'a>>),
    Bound(&'a RouterSlotsBatch, DeviceTable<F128>, ResidentGatherPlan),
    Resident(&'a RouterSlotsBatch, ResidentPrefixTables),
}

#[derive(Debug)]
pub(crate) struct SlotsLayout {
    pub(super) origin: TraceOrigin,
    straddle_load: bool,
    fold: Arc<FoldProgram>,
    pub(in crate::backend) native: RouterSlotsBatch,
    prefix: Option<RouterSlotsBatch>,
}

impl SlotsLayout {
    #[expect(clippy::too_many_arguments, reason = "explicit slot layout capacities")]
    pub(crate) fn declare_with_shares(
        shape: &mut Shape,
        layout: &Layout,
        bytecode: &Bytecode,
        prefix_members: usize,
        prefix_pairs: usize,
        prefix_shares: usize,
        straddle_load: bool,
        artifacts: Option<&mut StreamArtifacts>,
    ) -> Result<Self, ScheduleError> {
        let routes =
            Arc::new(RouteTensors::lane(layout, straddle_load).map_err(|_| shape_error())?);
        let columns = TraceLayout::new(layout);
        let shapes = router_shapes(&columns, layout, &routes).map_err(|_| shape_error())?;
        let fold = match artifacts {
            Some(cache) => cache
                .router_fold(layout, straddle_load, &shapes, &columns, bytecode.rows())
                .map_err(|_| shape_error())?,
            None => Arc::new(
                FoldProgram::from_bytecode(&shapes, &columns, bytecode.rows())
                    .map_err(|_| shape_error())?,
            ),
        };
        let relation = RouterSlotsBatchSumchecks::new(
            vec![F128::zero(); ROW_VARIABLES],
            vec![F128::zero(); shape.log_t() as usize],
            routes,
            layout,
        )
        .map_err(|_| shape_error())?;
        let native_schedule = schedule(&relation)?;
        let native =
            RouterSlotsBatch::declare(shape, native_schedule.clone(), &shapes, fold.fields_len())?;
        let prefix = if prefix_members == 0 {
            if prefix_shares != 0 {
                return Err(shape_error());
            }
            None
        } else {
            let fields = u32::try_from(1usize.checked_add(prefix_shares).ok_or_else(shape_error)?)
                .map_err(|_| shape_error())?;
            let window = HostedWindow::Prefix {
                rounds: GATHER_DEGREES.len(),
                fields,
            };
            let schedule = hosted_schedule(&native_schedule, window)?;
            let job = RouterSlotsBatch::declare_prefix(
                shape,
                schedule,
                &shapes,
                fold.fields_len(),
                prefix_members,
                prefix_pairs,
            )?;
            Some(job)
        };
        Ok(Self {
            origin: fold.origin().clone(),
            straddle_load,
            fold,
            native,
            prefix,
        })
    }

    fn select(
        &self,
        gathers: &[BridgeGatherSpec<'_>],
    ) -> Result<Option<&RouterSlotsBatch>, ScheduleError> {
        if gathers.is_empty() {
            return Ok(Some(&self.native));
        }
        match &self.prefix {
            Some(job) if job.accepts_prefix(gathers)? => Ok(Some(job)),
            _ => Ok(None),
        }
    }

    pub(in crate::backend) fn select_resident(
        &self,
        members: usize,
        exit_shares: usize,
    ) -> Result<&RouterSlotsBatch, ScheduleError> {
        match &self.prefix {
            Some(job) if job.accepts_resident_prefix(members, exit_shares) => Ok(job),
            _ => Err(ScheduleError::Unsupported {
                op_index: 0,
                op: "resident bigint prefix layout not declared for router.slots",
            }),
        }
    }
}

fn schedule(batch: &RouterSlotsBatchSumchecks<F128>) -> Result<Schedule, ScheduleError> {
    let claims = RouterSlotsBatchInputClaims {
        router_short: RouterShortLaneInputClaims::default(),
    };
    let challenges = batch
        .draw_challenges(&mut seed())
        .map_err(|_| shape_error())?;
    let degrees = batch.degree_schedule().map_err(|_| shape_error())?;
    extract(
        ClaimRecorder::default(),
        ClaimChannels {
            inputs: Channel::Private,
            outputs: Channel::Public,
        },
        &degrees,
        &[F128::one(); ROUTERS.len()],
        |recorder, tape| {
            batch
                .begin_batch(&claims, &challenges, recorder, tape)
                .map(|(prelude, _)| prelude)
        },
    )
    .map_err(error)
}

impl CudaSession<'_> {
    pub(crate) fn resident_slot_tables(
        &self,
        proof: ProofScope,
        families: &FamilyDescriptor,
        members: &[MixedSlotMember<'_>],
        exit_shares: usize,
    ) -> Result<ResidentPrefixTables, BinaryJoltProverError> {
        if let Some(tables) = self.take_resident_slots_prefix(proof) {
            return Ok(tables);
        }
        if let (Some(bigint), Some(layout)) = (
            self.resident_bigint_session(proof),
            self.shape.bigint_ports_for(families),
        ) {
            bigint
                .stage_slots_mixed(self, layout, members, exit_shares)
                .map_err(crate::backend::device)?;
        }
        self.take_resident_slots_prefix(proof).ok_or_else(|| {
            device(ScheduleError::Unsupported {
                op_index: 0,
                op: "resident bigint prefix tables not staged for router.slots",
            })
        })
    }

    pub(in crate::backend) fn start_router_slots<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        witness: BinaryWitnessView<'_>,
        outer: &Outer,
        trace: &ExpandedTrace,
    ) -> Result<(), BinaryJoltProverError> {
        let Some(layout) = &self.shape.router_layouts_for(checked.families()).slots else {
            return Err(self.fail_device_stage(BATCH));
        };
        if !trace.belongs_to_proof(proof)
            || layout.straddle_load != checked.families().has_straddle_load()
        {
            return Err(device(shape_error()));
        }
        let r_1 = outer.r_1()?;
        self.measure(SLOTS, || {
            let _span = tracing::info_span!("cuda.router.slots.fold").entered();
            let declared = checked.families().straddle_records();
            let crossings = if declared.iter().any(Option::is_some) {
                let ports = witness.ram_port_events();
                let maps = self
                    .ensure_crossing_maps(proof, checked, trace, ports)
                    .map_err(device)?
                    .ok_or_else(|| device(shape_error()))?;
                Some(maps)
            } else {
                None
            };
            layout
                .native
                .enqueue_fold(
                    self.context(),
                    trace,
                    &layout.fold,
                    r_1,
                    crossings.as_ref().map(|(maps, inv)| (maps, *inv)),
                )
                .map_err(device)
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the CPU fallback takes the session's sink"
    )]
    pub(crate) fn prove_router_slots<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &Outer,
        out: &mut WireOutput,
        _sends: &mut ClearSends,
    ) -> Result<Output, BinaryJoltProverError> {
        let _span = tracing::info_span!("rv64i.router.slots").entered();
        let routers = self.shape.router_layouts_for(checked.families());
        let duplex = transcript
            .device_duplex()
            .map_err(|error| BinaryJoltProverError::Device(Box::new(error)))?;
        let proof = kernels.session().proof_scope();
        let refuse_if_resident =
            |kernels: &mut CpuKernels<'_, D>,
             members: Option<Vec<Box<dyn HostedProver>>>|
             -> Result<Option<BinaryJoltProverError>, BinaryJoltProverError> {
                let members = match members {
                    Some(members) => members,
                    None => kernels
                        .apply_state(TakeHosted(Host::Slots))
                        .map_err(prover)?,
                };
                let resident = has_resident_prefix(&members);
                kernels
                    .apply_state(&mut RestoreHosted {
                        batch: Host::Slots,
                        members,
                    })
                    .map_err(prover)?;
                if resident {
                    return Ok(Some(device(ScheduleError::Unsupported {
                        op_index: 0,
                        op: "resident bigint prefix requires device router.slots",
                    })));
                }
                Ok(None)
            };
        let (Some(layout), Some(_)) = (routers.slots.as_ref(), duplex) else {
            if let Some(error) = refuse_if_resident(kernels, None)? {
                return Err(error);
            }
            return Err(self.fail_device_stage(BATCH));
        };
        if layout.straddle_load != checked.families().has_straddle_load()
            || !self.admits_router_trace(proof, &layout.origin)?
        {
            if let Some(error) = refuse_if_resident(kernels, None)? {
                return Err(error);
            }
            return Err(self.fail_device_stage(BATCH));
        }
        if self.shape.slots_fold_stage(checked.families()) == Stage::Slots {
            self.with_proof_expansion(proof, |trace| {
                let trace = trace.ok_or_else(|| device(shape_error()))?;
                telemetry::child(Stage::Slots, Producer::SlotsFold, || {
                    self.start_router_slots(checked, proof, witness, outer, trace)
                })
            })?;
        }
        check_queued(kernels, &SlotsShape::new(checked)?)?;
        let members = kernels
            .apply_state(TakeHosted(Host::Slots))
            .map_err(prover)?;
        let bound_prefix = if members.is_empty() {
            None
        } else {
            self.take_resident_prefix(proof)
        };
        let selected = if let Some((fields, plan)) = bound_prefix {
            let all_exits = members
                .iter()
                .all(|member| member.exits() && member.degrees() == GATHER_DEGREES);
            match &layout.prefix {
                Some(job)
                    if all_exits
                        && plan.member_count() == members.len()
                        && plan.shares() == job.prefix_shares() =>
                {
                    Ok(Some(SelectedSlots::Bound(job, fields, plan)))
                }
                _ => Ok(None),
            }
        } else {
            admit_slots_members(&members, checked.families())
                .map_err(device)
                .and_then(|admission| match admission {
                    SlotsAdmission::Native => Ok(Some(SelectedSlots::Native(&layout.native))),
                    SlotsAdmission::Gathers(gathers) => layout
                        .select(&gathers)
                        .map_err(device)
                        .map(|job| job.map(|job| SelectedSlots::Gathers(job, gathers))),
                    SlotsAdmission::ResidentBigintPrefix {
                        members: mixed_members,
                        exit_shares,
                    } => {
                        let job = layout
                            .select_resident(mixed_members.len(), exit_shares)
                            .map_err(device)?;
                        Ok(Some(SelectedSlots::ResidentPending(
                            job,
                            mixed_members,
                            exit_shares,
                        )))
                    }
                    SlotsAdmission::Unsupported => Ok(None),
                })
        };
        let selected = match selected {
            Ok(Some(selected)) => selected,
            fallback => {
                let err = fallback.err();
                let resident = has_resident_prefix(&members);
                kernels
                    .apply_state(&mut RestoreHosted {
                        batch: Host::Slots,
                        members,
                    })
                    .map_err(prover)?;
                if let Some(error) = err {
                    return Err(error);
                }
                if resident {
                    return Err(device(ScheduleError::Unsupported {
                        op_index: 0,
                        op: "resident bigint prefix requires device router.slots",
                    }));
                }
                return Err(self.fail_device_stage(BATCH));
            }
        };
        let straddle_records = checked.families().straddle_records();
        let has_crossings = straddle_records.iter().any(Option::is_some);
        let crossings = if has_crossings {
            let ports = witness.ram_port_events();
            let ensured = self.crossing_maps_for(proof);
            if let Some((maps, invocation)) = ensured.filter(|(maps, _)| {
                if maps.counted_from(ports) {
                    maps.records().map(|entry| entry.map(|(log, _)| log)) == straddle_records
                } else {
                    maps.matches_records(straddle_dimensions_from_ports(straddle_records, ports))
                }
            }) {
                Some((maps, invocation))
            } else {
                drop(selected);
                if let Some(error) = refuse_if_resident(kernels, Some(members))? {
                    return Err(error);
                }
                return Err(self.fail_device_stage(BATCH));
            }
        } else {
            None
        };
        let selected = match selected {
            SelectedSlots::Native(job) => PreparedSlots::Native(job),
            SelectedSlots::Gathers(job, gathers) => PreparedSlots::Gathers(job, gathers),
            SelectedSlots::Bound(job, fields, plan) => PreparedSlots::Bound(job, fields, plan),
            SelectedSlots::ResidentPending(job, mixed_members, exit_shares) => {
                match self.resident_slot_tables(
                    proof,
                    checked.families(),
                    &mixed_members,
                    exit_shares,
                ) {
                    Ok(tables) => PreparedSlots::Resident(job, tables),
                    Err(error) => {
                        drop(mixed_members);
                        kernels
                            .apply_state(&mut RestoreHosted {
                                batch: Host::Slots,
                                members,
                            })
                            .map_err(prover)?;
                        return Err(error);
                    }
                }
            }
        };
        let job = match &selected {
            PreparedSlots::Native(job)
            | PreparedSlots::Gathers(job, _)
            | PreparedSlots::Bound(job, _, _)
            | PreparedSlots::Resident(job, _) => *job,
        };
        let (result, hosted) = self.measure(SLOTS, || {
            let Inputs {
                batch,
                claims,
                points,
            } = verify::from_upstream(checked, outer)?;
            let (plan, _) = slots::plan(&batch, &SlotsShape::new(checked)?)?;
            let (cells, actions) = translate(&plan, job, members.len()).map_err(device)?;
            let challenges = batch
                .draw_challenges(transcript)
                .map_err(BinaryJoltVerifierError::from)?;
            crate::device::telemetry::phase(Phase::Drawn);
            let challenge = &challenges.router_short;
            let weights = batch
                .router_short
                .weights(challenge.lane_a, challenge.lane_b)?;
            let (head, _) = batch
                .begin_batch(
                    &claims,
                    &challenges,
                    &mut ClaimRecorder::default(),
                    &mut seed(),
                )
                .map_err(BinaryJoltVerifierError::from)?;
            if head.members.len() != cells {
                return Err(device(shape_error()));
            }
            let gathers = members.iter().map(|member| member.input_claim());
            let claims = (head.members.iter().map(|member| member.input_claim))
                .chain((!members.is_empty()).then(|| gathers.sum()))
                .collect::<Vec<_>>();
            let columns = weights.columns()?;
            let transcript = transcript.integer_prover_transcript();
            let start = EndState::capture(transcript)
                .map_err(|kind| device(ScheduleError::Op { op_index: 0, kind }))?;
            let (mut values, send) =
                planned_values(job.schedule(), &claims, &actions).map_err(device)?;
            let call = RouterSlotsRunInputs {
                r_1: batch.router_short.r_1(),
                output_weights: &columns,
                start: &start,
                values: &values,
            };
            let crossings_ref = crossings.as_ref().map(|(maps, inv)| (maps, *inv));
            let pool = preparation_pool().map_err(device)?;
            let (run, terminals) = self.with_router_trace(proof, |trace| {
                let submit = |prefix: RouterSlotsPrefix<'_>| {
                    job.run_resident(
                        self.context(),
                        trace,
                        &layout.fold,
                        call,
                        prefix,
                        crossings_ref,
                        || {
                            if let Some(cycles) = routers.cycles.as_ref() {
                                pool.install(|| cycles.prepare_codes());
                            }
                        },
                    )
                };
                match selected {
                    PreparedSlots::Native(_) => submit(RouterSlotsPrefix::None),
                    PreparedSlots::Gathers(_, gathers) => {
                        submit(RouterSlotsPrefix::Gathers(&gathers))
                    }
                    PreparedSlots::Bound(_, fields, plan) => {
                        submit(RouterSlotsPrefix::Bound(fields, &plan))
                    }
                    PreparedSlots::Resident(_, prefix) => {
                        submit(RouterSlotsPrefix::Resident(&prefix))
                    }
                }
            })?;
            let reduced =
                finish_and_replay(job.schedule(), transcript, &mut values, &run, out, send)
                    .map_err(device)?;
            let terminal = run
                .records
                .computed
                .get(run.records.computed.len().saturating_sub(ROUTERS.len())..)
                .ok_or_else(|| device(shape_error()))?;
            let &[variant, shift, memory, compare, branch] = terminal else {
                return Err(device(shape_error()));
            };
            let wire = RouterFoldValues {
                variant,
                shift,
                memory,
                compare,
                branch,
            };
            let claims = verify::expand(&wire);
            let points = batch
                .derive_opening_points(&reduced.point, &points)
                .map_err(BinaryJoltVerifierError::from)?;
            let output = Output::new(claims, points)?;
            let native =
                ROUTERS
                    .iter()
                    .zip(terminal)
                    .try_fold(F128::zero(), |sum, (&router, &value)| {
                        batch
                            .router_short
                            .route_weight(challenge.lane_a, challenge.lane_b, router, &output.x)
                            .map(|weight| sum + weight * value)
                    })?;
            let coeff_range = job
                .schedule()
                .batch_claim()
                .ok_or_else(|| device(shape_error()))?
                .coefficients;
            let native_count = layout
                .native
                .schedule()
                .batch_claim()
                .ok_or_else(|| device(shape_error()))?
                .coefficients
                .len;
            let coeffs = values
                .read(coeff_range)
                .map_err(|kind| device(ScheduleError::Op { op_index: 0, kind }))?;
            let ([coeff], coeffs) = coeffs
                .split_at_checked(native_count as usize)
                .ok_or_else(|| device(shape_error()))?
            else {
                return Err(device(shape_error()));
            };
            if reduced.value != *coeff * native {
                return Err(device(shape_error()));
            }
            let hosted = if members.is_empty() {
                if !coeffs.is_empty() {
                    return Err(device(shape_error()));
                }
                None
            } else {
                let &[alpha] = coeffs else {
                    return Err(device(shape_error()));
                };
                let [exit] = reduced.exits.as_slice() else {
                    return Err(device(shape_error()));
                };
                let shares = job.prefix_shares();
                let prefix_computed = run
                    .records
                    .computed
                    .get(..1 + shares)
                    .ok_or_else(|| device(shape_error()))?;
                let prefix_sum: F128 = terminals.iter().copied().sum();
                if prefix_computed[0] != exit.native_claim
                    || run.records.computed.len() != 1 + shares + ROUTERS.len()
                    || terminals.len() != members.len()
                    || exit.prefix_claim != exit.native_claim + alpha * prefix_sum
                {
                    return Err(device(shape_error()));
                }
                let terminals = terminals
                    .into_iter()
                    .map(|final_claim| DeviceMemberTerminal {
                        coefficient: alpha,
                        final_claim,
                        output_claims: Vec::new(),
                        completion: DeviceCompletion::Wire,
                    })
                    .collect();
                Some((
                    reduced.point,
                    terminals,
                    exit.native_claim,
                    prefix_computed[1..].to_vec(),
                ))
            };
            Ok((output, hosted))
        })?;
        crate::device::telemetry::phase(Phase::Publication);
        if let Some((point, terminals, native_claim, exit_fields)) = hosted {
            let exit = DevicePrefixExit {
                native_claim,
                fields: &exit_fields,
            };
            let published =
                PublishHosted::from_device(Host::Slots, members, &point, terminals, Some(&exit))
                    .map_err(prover)?;
            kernels.apply_state(published).map_err(prover)?;
        }
        self.record(SLOTS);
        Ok(result)
    }
}
