use crate::device::telemetry::Phase;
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
    DeviceCompletion, DeviceMemberTerminal, DevicePrefixExit, HostedDeviceSpec,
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
use crate::device::schedule::{
    bigint::MixedSlotMember,
    preparation_pool,
    router_slots::{
        device_gather::gather_scratch_words, DeviceGatherContext, FoldProgram, PrefixInput,
        ResidentGatherPlan, ResidentPrefixTables, RouterSlotsInputs, RouterSlotsProgram, SlotsStep,
        StagedFold, TraceOrigin,
    },
    ScheduleError, TailMode,
};
use crate::device::{DeviceTable, StreamArtifacts, TableId, ROUTER_SLOTS};
use crate::{CudaSession, Shape};

const BATCH: &str = "router.slots";

/// The plan's native input cells and each value slot's action on `job`,
/// once `job` gives the native cells their slots, the `gathers` one α and one
/// aggregate slot, and the plan's exit and outputs its computed fields at the
/// same rounds.
fn translate(
    plan: &Plan,
    job: &RouterSlotsProgram,
    gathers: usize,
) -> Result<(usize, Vec<Action>), ScheduleError> {
    if job.plan().prefix_members() != gathers {
        return Err(shape_error());
    }
    slot_actions(plan, job.schedule(), job.plan().steps(), gathers)
}

fn slot_actions(
    plan: &Plan,
    schedule: &Schedule,
    steps: &[(usize, SlotsStep)],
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
    for &(index, step) in steps {
        let (message, values) = match (step, schedule.ops().get(index)) {
            (SlotsStep::Round { .. }, _) if next(Message::Round)? == Action::Send => continue,
            (SlotsStep::Exit { .. }, Some(&Op::Absorb { values, .. })) => (Message::Exit, values),
            (SlotsStep::Terminal { .. }, Some(&Op::Absorb { values, .. })) => {
                (Message::Output, values)
            }
            _ => return Err(shape_error()),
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

fn admit_slots_members<'a>(
    members: &'a [Box<dyn HostedProver>],
    families: &FamilyDescriptor,
) -> Result<(Vec<MixedSlotMember<'a>>, usize), ScheduleError> {
    let mut exit_shares = 0;
    let mut admitted = Vec::with_capacity(members.len());
    for member in members {
        if !member.exits() || member.degrees() != GATHER_DEGREES {
            return Err(shape_error());
        }
        admitted.push(match member.device_spec() {
            Some(HostedDeviceSpec::ResidentBigintPrefix(spec)) => {
                let ported = families
                    .bigint_placement()
                    .ok_or_else(shape_error)?
                    .ported()
                    .count();
                if spec.exit_fields > if ported == 0 { 0 } else { 1 + ported } {
                    return Err(shape_error());
                }
                exit_shares = exit_shares.max(spec.exit_fields);
                MixedSlotMember::ResidentBigint {
                    gather_index: spec.gather_index,
                }
            }
            Some(HostedDeviceSpec::BridgeGather(gather)) => {
                exit_shares = exit_shares.max(gather.exit_shares.len());
                MixedSlotMember::HostGather(gather)
            }
            Some(HostedDeviceSpec::DevicePrefixGather(spec)) => MixedSlotMember::DeviceGather(spec),
            _ => return Err(shape_error()),
        });
    }
    let _ = MixedSlotMember::validate_batch(&admitted)?;
    Ok((admitted, exit_shares))
}

enum PreparedSlots {
    Native,
    Bound(DeviceTable<F128>, ResidentGatherPlan),
    Resident(ResidentPrefixTables),
}

#[derive(Debug)]
pub(crate) struct SlotsLayout {
    pub(super) origin: TraceOrigin,
    straddle_load: bool,
    fold: Arc<FoldProgram>,
    native: RouterSlotsProgram,
    prefix: Option<RouterSlotsProgram>,
    gather_scratch: Option<TableId<u64>>,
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
        let native = RouterSlotsProgram::declare(
            shape,
            native_schedule.clone(),
            &shapes,
            fold.fields_len(),
        )?;
        let (prefix, gather_scratch) = if prefix_members == 0 {
            if prefix_shares != 0 {
                return Err(shape_error());
            }
            (None, None)
        } else {
            let fields = u32::try_from(1usize.checked_add(prefix_shares).ok_or_else(shape_error)?)
                .map_err(|_| shape_error())?;
            let window = HostedWindow::Prefix {
                rounds: GATHER_DEGREES.len(),
                fields,
            };
            let schedule = hosted_schedule(&native_schedule, window)?;
            let job = RouterSlotsProgram::declare_prefix(
                shape,
                schedule,
                &shapes,
                fold.fields_len(),
                prefix_members,
                prefix_pairs,
            )?;
            let gather_scratch =
                shape.table::<u64>(gather_scratch_words(), ROUTER_SLOTS..=ROUTER_SLOTS)?;
            (Some(job), Some(gather_scratch))
        };
        Ok(Self {
            origin: fold.origin().clone(),
            straddle_load,
            fold,
            native,
            prefix,
            gather_scratch,
        })
    }

    pub(in crate::backend) fn select_resident(
        &self,
        members: usize,
        exit_shares: usize,
    ) -> Result<&RouterSlotsProgram, ScheduleError> {
        match &self.prefix {
            Some(job) if job.accepts_resident_prefix(members, exit_shares) => Ok(job),
            _ => Err(ScheduleError::Unsupported {
                op_index: 0,
                op: "resident prefix layout not declared for router.slots",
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
    fn resident_slot_tables(
        &self,
        proof: ProofScope,
        layout: &SlotsLayout,
        job: &RouterSlotsProgram,
        families: &FamilyDescriptor,
        fold: &StagedFold<'_>,
        members: &[MixedSlotMember<'_>],
    ) -> Result<ResidentPrefixTables, BinaryJoltProverError> {
        let needs_bigint = members
            .iter()
            .any(|m| matches!(m, MixedSlotMember::ResidentBigint { .. }));
        if needs_bigint {
            if let Some(tables) = self.take_resident_slots_prefix(proof) {
                return Ok(tables);
            }
        }
        let ctx = self.context();
        let stage = |gather_ctx: Option<&DeviceGatherContext<'_>>| {
            if !needs_bigint {
                return job
                    .stage_device_prefix_tables(ctx, members, gather_ctx)
                    .map_err(device);
            }
            let bigint = self
                .resident_bigint_session(proof)
                .ok_or_else(|| device(shape_error()))?;
            let ports = self
                .shape
                .bigint_ports_for(families)
                .ok_or_else(|| device(shape_error()))?;
            bigint
                .stage_slots_mixed_with_device_gather(
                    self,
                    ports,
                    members,
                    job.plan().prefix_shares(),
                    gather_ctx,
                )
                .map_err(crate::backend::device)?;
            self.take_resident_slots_prefix(proof)
                .ok_or_else(|| device(shape_error()))
        };
        if !members
            .iter()
            .any(|m| matches!(m, MixedSlotMember::DeviceGather(_)))
        {
            return stage(None);
        }
        let scratch_id = layout.gather_scratch.ok_or_else(|| device(shape_error()))?;
        let scratch_words = gather_scratch_words();
        self.with_proof_expansion(proof, |trace| {
            let trace = trace.ok_or_else(|| device(shape_error()))?;
            let scratch = ctx
                .reserve(scratch_id, scratch_words)
                .map_err(|err| device(err.into()))?;
            let gather_ctx =
                DeviceGatherContext::new(ctx, &scratch, trace, families.layout(), fold)
                    .map_err(device)?;
            stage(Some(&gather_ctx))
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the slots stage takes the session's sink"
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
        let (Some(layout), Some(_)) = (routers.slots.as_ref(), duplex) else {
            return Err(self.fail_device_stage(BATCH));
        };
        if layout.straddle_load != checked.families().has_straddle_load()
            || !self.admits_router_trace(proof, &layout.origin)?
        {
            return Err(self.fail_device_stage(BATCH));
        }
        check_queued(kernels, &SlotsShape::new(checked)?)?;
        let members = kernels
            .apply_state(TakeHosted(Host::Slots))
            .map_err(prover)?;
        let prepared = (|| -> Result<_, BinaryJoltProverError> {
            let straddle_records = checked.families().straddle_records();
            let has_crossings = straddle_records.iter().any(Option::is_some);
            let crossings = if has_crossings {
                let ports = witness.ram_port_events();
                let ensured = self.with_router_trace(proof, |trace| {
                    self.ensure_crossing_maps(proof, checked, trace, ports)
                })?;
                if let Some((maps, invocation)) = ensured.filter(|(maps, _)| {
                    if maps.counted_from(ports) {
                        maps.records().map(|entry| entry.map(|(log, _)| log)) == straddle_records
                    } else {
                        maps.matches_records(straddle_dimensions_from_ports(
                            straddle_records,
                            ports,
                        ))
                    }
                }) {
                    Some((maps, invocation))
                } else {
                    return Err(self.fail_device_stage(BATCH));
                }
            } else {
                None
            };
            let stage = |job: &RouterSlotsProgram| {
                self.with_router_trace(proof, |trace| {
                    job.stage_fold(self.context(), trace, &layout.fold)
                })
            };
            let (job, selected, fold) = if members.is_empty() {
                (
                    &layout.native,
                    PreparedSlots::Native,
                    stage(&layout.native)?,
                )
            } else if let Some((fields, plan)) = self.take_resident_prefix(proof) {
                if plan.member_count() != members.len()
                    || members
                        .iter()
                        .any(|member| !member.exits() || member.degrees() != GATHER_DEGREES)
                {
                    return Err(device(shape_error()));
                }
                let job = layout
                    .select_resident(members.len(), plan.shares())
                    .map_err(device)?;
                (job, PreparedSlots::Bound(fields, plan), stage(job)?)
            } else {
                let (mixed, shares) =
                    admit_slots_members(&members, checked.families()).map_err(device)?;
                let job = layout
                    .select_resident(mixed.len(), shares)
                    .map_err(device)?;
                let fold = stage(job)?;
                let tables = self.resident_slot_tables(
                    proof,
                    layout,
                    job,
                    checked.families(),
                    &fold,
                    &mixed,
                )?;
                (job, PreparedSlots::Resident(tables), fold)
            };
            Ok((job, selected, crossings, fold))
        })();
        let (job, selected, crossings, fold) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                kernels
                    .apply_state(&mut RestoreHosted {
                        batch: Host::Slots,
                        members,
                    })
                    .map_err(prover)?;
                return Err(error);
            }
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
            let call = RouterSlotsInputs {
                r_1: batch.router_short.r_1(),
                output_weights: &columns,
                start: &start,
                values: &values,
                mode: TailMode::Graph,
            };
            let crossings_ref = crossings.as_ref().map(|(maps, inv)| (maps, *inv));
            let pool = preparation_pool().map_err(device)?;
            let (run, terminals) = self.with_router_trace(proof, |trace| {
                let submit = |prefix: PrefixInput<'_>| {
                    job.run_resident_input(
                        self.context(),
                        trace,
                        fold,
                        call,
                        (prefix, crossings_ref),
                        || {
                            if let Some(cycles) = routers.cycles.as_ref() {
                                pool.install(|| cycles.prepare_codes());
                            }
                        },
                    )
                };
                match selected {
                    PreparedSlots::Native => submit(PrefixInput::Host(&[])),
                    PreparedSlots::Bound(fields, plan) => submit(PrefixInput::Bound(fields, &plan)),
                    PreparedSlots::Resident(prefix) => submit(PrefixInput::Resident(&prefix)),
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
                let shares = job.plan().prefix_shares();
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
