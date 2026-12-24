//! Prover driver for the five router cycle reductions and their attached links.
pub(crate) mod links;
pub(crate) mod ports;
#[cfg(not(target_os = "zkvm"))]
pub mod straddle;
use crate::recorder::{claims, push_run, ClaimRecorder, Step, Steps, StreamRecorder};
use crate::state::Host;
pub use links::PortLinkRecord;
use links::{LinkCells, LinkOutput, LinkSource};

use crate::backend::{delegate_kernels, BinaryJoltBackend};
use crate::error::BinaryJoltProverError;
use crate::optimized::routers::links::{LinkCycleTerms, RegisterCycleLinks};
use crate::optimized::routers::{
    RouterCycleBranchPrepare, RouterCycleComparePrepare, RouterCycleMemoryPrepare,
    RouterCycleShiftPrepare, RouterCycleVariantPrepare,
};
use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::prover::backend::CpuKernels;
use crate::prover::bigint::ResidentBigintBridge;
use crate::stages::link::ports::PortRecord;
use crate::stages::hosted::HostedRecorder;
use crate::stages::StageProver;
use crate::state::{BinaryProofState, HostMembers, MemberGroup, TakeHostedOutcomes};
use binary_jolt_transcript::event::{Action, ClearSends, Message, Sends};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::grinding::{VectorChallenges, VectorProver};
use binary_jolt_verifier::proof::{BatchProof, LinkPresence, RouterCycleValues};
use binary_jolt_verifier::stages::router::cycles as router_cycles;
use binary_jolt_verifier::stages::router::cycles::ports::{PortLinkDraws, PortLinks};
use binary_jolt_verifier::stages::router::cycles::straddle::{StraddleDraws, StraddleFamilyValues};
use binary_jolt_verifier::stages::router::cycles::{verify::Inputs, Output};
use binary_jolt_verifier::stages::router::cycles::{
    RouterCycleBranch, RouterCycleCompare, RouterCycleMemory, RouterCycleShift, RouterCycleVariant,
    RouterCyclesBatchChallenges, RouterCyclesBatchInputClaims, RouterCyclesBatchInputPoints,
    RouterCyclesBatchOutputClaims, RouterCyclesBatchOutputPoints,
};
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::stages::spartan::lane::Output as SpartanOuterBatchOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::{JoltField, Zero, F128};
use jolt_protocol_traits::claims::OutputClaims;
use jolt_kernels::KernelContext;
use jolt_kernels::{KernelSlots, PrepareKernelWithPlane};
use jolt_sumcheck::{CompressedSumcheckProof, SequentialRounds};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::stages::relations::{ConcreteSumcheck, OpeningIdOf, SumcheckOutputClaims};
use std::sync::Arc;

pub use binary_jolt_verifier::stages::router::cycles::RouterCyclesBatchSumchecks;

#[derive(KernelSlots)]
pub struct RouterCyclesBatchKernels<F: JoltField, D: DigitWord = u64> {
    pub variant: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleVariant<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub shift: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleShift<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub memory: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleMemory<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub compare: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleCompare<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub branch: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleBranch<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
}
impl<D: DigitWord> Default for RouterCyclesBatchKernels<F128, D> {
    fn default() -> Self {
        Self {
            variant: Box::<RouterCycleVariantPrepare>::default(),
            shift: Box::<RouterCycleShiftPrepare>::default(),
            memory: Box::<RouterCycleMemoryPrepare>::default(),
            compare: Box::<RouterCycleComparePrepare>::default(),
            branch: Box::<RouterCycleBranchPrepare>::default(),
        }
    }
}

binary_jolt_verifier::router_cycles_batch_sumchecks_members!(impl_binary_stage_prover label="router.cycles", hosting=Some(Host::Cycles), driver={plane=BinaryJoltPlane, curate=|_batch, claims, _points| { Ok(native_cells(claims)) },},);

/// Every native cell in canonical member order, aliased cells included.
fn native_cells<F: JoltField>(claims: &RouterCyclesBatchOutputClaims<F>) -> Vec<F> {
    [
        claims.variant.opening_values(),
        claims.shift.opening_values(),
        claims.memory.opening_values(),
        claims.compare.opening_values(),
        claims.branch.opening_values(),
    ]
    .concat()
}

/// The action at each of [`native_cells`]: a cell that reuses another
/// member's opening is skipped, and the rest are sent.
pub fn native_actions(
    batch: &RouterCyclesBatchSumchecks<F128>,
) -> Result<Vec<Action>, BinaryJoltProverError> {
    let mut actions = Vec::new();
    member_actions(&batch.variant, &mut actions)?;
    member_actions(&batch.shift, &mut actions)?;
    member_actions(&batch.memory, &mut actions)?;
    member_actions(&batch.compare, &mut actions)?;
    member_actions(&batch.branch, &mut actions)?;
    Ok(actions)
}

fn member_actions<S>(member: &S, actions: &mut Vec<Action>) -> Result<(), BinaryJoltProverError>
where
    S: ConcreteSumcheck<F128>,
    SumcheckOutputClaims<F128, S>: OutputClaims<F128, OpeningIdOf<F128, S>>,
{
    let aliased = S::aliased_output_openings();
    let is_aliased = |id: &OpeningIdOf<F128, S>| aliased.iter().any(|(alias, _)| alias == id);
    let wire = member.wire_output_openings();
    let cells = SumcheckOutputClaims::<F128, S>::from_opening_values(|id| {
        (wire.contains(id) || is_aliased(id)).then(F128::zero)
    })
    .map_err(|_| straddle::shape())?;
    let action = |id| if is_aliased(id) { Action::Skip } else { Action::Send };
    actions.extend(cells.canonical_order().iter().map(action));
    Ok(())
}

/// Proves this batch from checked dimensions and verified upstream cells in low-variable-first order.
/// Concrete input conversion is shared with verification; invalid points or equations return a typed error.
pub fn prove<D: DigitWord, S: BitsCommitmentScheme, T: FieldTranscript<F128> + ProverTranscript>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    transcript: (&mut T, &mut impl VectorChallenges<T>),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
) -> Result<(BatchProof<RouterCycleValues>, Output), BinaryJoltProverError> {
    prove_with_ports(
        checked,
        kernels,
        transcript,
        spartan_outer,
        router_slots,
        None,
    )
}

/// Host or resident device record source for one port link in `router.cycles`.
pub enum PortLinkRecords {
    Host(Vec<PortLinkRecord>),
    Resident {
        family_id: usize,
        bridge: Arc<dyn ResidentBigintBridge>,
    },
}

/// The trace inputs of the port and straddle members of `router.cycles`.
pub struct LinkWitness<'a> {
    pub witness: BinaryWitnessView<'a>,
    /// Each port link's records, flag families then classes in key order;
    /// empty for a key without port links.
    pub records: Vec<PortLinkRecords>,
    /// The cycles that fetched an `ADVICE` row; read only by flag links.
    pub advice: &'a [usize],
    /// Each straddle family's records, loads then stores.
    pub straddles: &'a [Arc<Vec<PortRecord>>; 2],
    /// Public ranks in replay order, for linear-time sparse cycle support.
    pub straddle_order: [Vec<usize>; 2],
}

/// [`prove`] with the trace inputs for the port and straddle members.
pub fn prove_with_ports<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    transcript: (&mut T, &mut impl VectorChallenges<T>),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
    witness: Option<LinkWitness<'_>>,
) -> Result<(BatchProof<RouterCycleValues>, Output), BinaryJoltProverError> {
    let (transcript, vectors) = transcript;
    let prepared = prepare_router_cycles(
        checked,
        kernels,
        (transcript, vectors),
        spartan_outer,
        router_slots,
        witness,
    )?;
    prepared.prove_host(checked, kernels, transcript)
}

/// Draw all links before sending their inputs. The optional joined gather
/// has one derived input between the port and straddle links.
pub fn prove_with_ports_stream<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut Wire),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
    witness: LinkWitness<'_>,
) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
    prove_with_ports_stream_with(
        checked,
        kernels,
        (transcript, vectors, wire),
        spartan_outer,
        router_slots,
        witness,
        ClearSends,
    )
}

/// [`prove_with_ports_stream`] with every sent element passed through `sends`.
pub fn prove_with_ports_stream_with<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
    E: Sends<F128>,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut Wire),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
    witness: LinkWitness<'_>,
    sends: E,
) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
    let prepared = prepare_router_cycles(
        checked,
        kernels,
        (
            transcript,
            &mut vectors.writing(|word| {
                wire.append("router.links", "nonce", &word.to_le_bytes());
            }),
        ),
        spartan_outer,
        router_slots,
        Some(witness),
    )?;
    prepared.prove_host_stream_with(checked, kernels, transcript, wire, sends)
}

impl PreparedRouterCycles {
    /// The batch's steps for host recording and device replay.
    pub fn steps<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<Vec<Step>, BinaryJoltProverError> {
        cycle_layout(&self.batch, checked.port_links(), Self::gathers(checked), self.straddles())
    }

    /// Whether the statement's families declare the joined gather.
    fn gathers<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> bool {
        let families = checked.families();
        families.has_integer_records()
            || families.has_bigint_records()
            || LinkPresence::of_families(families).binary
            || straddle::admitted(checked)
    }

    fn straddles(&self) -> usize {
        (self.straddle.as_ref()).map_or(0, |(_, families)| families.iter().flatten().count())
    }

    pub fn prove_host_stream<
        D: DigitWord,
        S: BitsCommitmentScheme,
        T: FieldTranscript<F128> + ProverTranscript,
    >(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: &mut T,
        wire: &mut Wire,
    ) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
        self.prove_host_stream_with(checked, kernels, transcript, wire, ClearSends)
    }

    /// [`Self::prove_host_stream`] with every sent element passed through `sends`.
    pub fn prove_host_stream_with<
        D: DigitWord,
        S: BitsCommitmentScheme,
        T: FieldTranscript<F128> + ProverTranscript,
        E: Sends<F128>,
    >(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: &mut T,
        wire: &mut Wire,
        sends: E,
    ) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
        let mut steps = Steps::new(STAGE, self.steps(checked)?);
        let recorder = StreamRecorder::new(wire, &mut steps, sends);
        let self_checks = kernels.session().prover_self_checks();
        let (claims, points) = self.batch.prove_stream_with(
            kernels,
            &mut SequentialRounds,
            &self.inputs,
            &self.points,
            &self.challenges,
            recorder,
            transcript,
            self_checks,
        )?;
        self.finish_stream(checked, kernels, claims, points)
    }
}

/// Native inputs and the registration state used to assemble the router output.
/// After preparation, take `router.cycles` hosted members from the kernel context.
pub struct PreparedRouterCycles {
    pub batch: RouterCyclesBatchSumchecks<F128>,
    pub inputs: RouterCyclesBatchInputClaims<F128>,
    pub points: RouterCyclesBatchInputPoints<F128>,
    pub challenges: RouterCyclesBatchChallenges<F128>,
    port_draws: PortLinkDraws,
    straddle: Option<(StraddleDraws, [Option<StraddleFamilyValues>; 2])>,
}

impl PreparedRouterCycles {
    /// Port link challenges drawn ahead of the hosted `router.cycles` batch.
    pub fn port_draws(&self) -> &PortLinkDraws {
        &self.port_draws
    }
}

/// Draws the native and attachment challenges and queues all hosted members
/// in wire order, before any native or hosted sumcheck rounds.
pub fn prepare_router_cycles<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    transcript: (&mut T, &mut impl VectorChallenges<T>),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
    witness: Option<LinkWitness<'_>>,
) -> Result<PreparedRouterCycles, BinaryJoltProverError> {
    let (transcript, vectors) = transcript;
    let Inputs {
        batch,
        claims: inputs,
        points,
    } = router_cycles::verify::from_upstream(checked, spartan_outer, router_slots)?;
    let (challenges, port_draws, straddle_draws) =
        router_cycles::verify::draw_links(checked, &batch, transcript, vectors)?;
    let links = checked.port_links();
    let has_straddles = straddle::admitted(checked);
    let mut straddles = None;
    // Port links and admitted straddle links read the same cycle cells.
    // On a device-resident witness without host `bits`/`host_replay_trace`,
    // `LinkCells::new_or_device` still registers all port/straddle `LinkGroup`s
    // and `RegisterCycleLinks` for GPU compilation without touching host rows.
    let mut attached = None;
    let mut records = Vec::new();
    if let Some(link) = witness.filter(|_| !links.is_empty() || has_straddles) {
        if has_straddles {
            straddles = Some((link.straddles, link.straddle_order));
        }
        let r_bit = router_slots.x.get(..6).ok_or_else(straddle::shape)?;
        let cells = LinkCells::new_or_device(checked, (kernels.session(), link.witness), r_bit)?;
        let advice = if links.is_empty() {
            &[][..]
        } else {
            records = link.records;
            link.advice
        };
        attached = Some(
            LinkCycleTerms::new(cells, advice)
                .map_err(|error| BinaryJoltProverError::Prover(error.into()))?,
        );
    }
    if !links.is_empty() {
        let attached = attached.as_mut().ok_or_else(straddle::shape)?;
        ports::host((links, &port_draws), &records, attached, kernels)?;
    }
    let straddles = straddles
        .zip(straddle_draws)
        .map(|((records, order), draws)| {
            straddle::prepare((records, attached.as_mut()), &order, draws)
        })
        .transpose()?;
    if let Some(attached) = attached.filter(|attached| !attached.is_empty()) {
        kernels
            .apply_state(RegisterCycleLinks(attached))
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    }
    let straddle = straddles.map(|(prepared, members)| {
        kernels.apply_state(HostMembers {
            group: MemberGroup::Straddles,
            members,
        });
        prepared
    });
    Ok(PreparedRouterCycles {
        batch,
        inputs,
        points,
        challenges,
        port_draws,
        straddle,
    })
}

const STAGE: &str = "router.cycles";

/// Skips the five native inputs, the folds sent by `router.slots`, and
/// sends the link and straddle inputs around a joined gather's derived
/// input. Port registers, Advice and Imm reuse the native cells; flag counts
/// are weights in the port relation and are sent at their slots.
pub fn cycle_layout(
    batch: &RouterCyclesBatchSumchecks<F128>,
    links: &PortLinks,
    gather: bool,
    straddles: usize,
) -> Result<Vec<Step>, BinaryJoltProverError> {
    let mut steps = vec![(Action::Skip, claims(STAGE, Message::Input, 0, 5))];
    let (mut hosted, mut at) = (Vec::new(), 5);
    let ports = links.flags.len() + links.classes.len();
    for (action, width) in [
        (Action::Send, ports),
        (Action::Skip, usize::from(gather)),
        (Action::Send, straddles),
    ] {
        push_run(&mut hosted, STAGE, Message::Input, at, action, width);
        at += width;
    }
    steps.append(&mut hosted);
    let mut owns_inc = batch.memory.sends_inc();
    let slots = (links.flags.iter().flat_map(|link| link.output_slots()))
        .chain(links.classes.iter().flat_map(|link| link.output_slots()))
        .map(|slot| match slot {
            LinkOutput::Weight(_) => Action::Send,
            LinkOutput::Source(LinkSource::Inc) if !owns_inc => {
                owns_inc = true;
                Action::Send
            }
            LinkOutput::Source(_) => Action::Skip,
        });
    for (at, action) in native_actions(batch)?.into_iter().chain(slots).enumerate() {
        push_run(&mut steps, STAGE, Message::Output, at, action, 1);
    }
    Ok(steps)
}

impl PreparedRouterCycles {
    /// Runs the CPU rounds after preparation has drawn the prelude and queued the hosted members.
    pub fn prove_host<
        D: DigitWord,
        S: BitsCommitmentScheme,
        T: FieldTranscript<F128> + ProverTranscript,
    >(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut KernelContext<
            '_,
            F128,
            BinaryJoltBackend<F128, D>,
            BinaryJoltPlane,
            BinaryProofState<D>,
        >,
        transcript: &mut T,
    ) -> Result<(BatchProof<RouterCycleValues>, Output), BinaryJoltProverError> {
        let links = checked.port_links();
        let linked = links.flags.len() + links.classes.len() + self.straddles();
        let [direct, gathered] =
            [false, true].map(|gather| cycle_layout(&self.batch, links, gather, self.straddles()));
        let (direct, gathered) = (direct?, gathered?);
        let self_checks = kernels.session().prover_self_checks();
        // A structured caller queues the gather only when it proves one, and members
        // beyond the links are the gather only when the families declare it.
        let declared = Self::gathers(checked);
        let proved = self.batch.prove_with_recorder(
            kernels,
            &mut SequentialRounds,
            &self.inputs,
            &self.points,
            &self.challenges,
            |members| {
                let steps = if declared && members.len() > linked { gathered } else { direct };
                HostedRecorder::new(ClaimRecorder::new(Steps::new(STAGE, steps)), members)
            },
            transcript,
            self_checks,
        )?;
        self.finish(
            checked,
            kernels,
            proved.recorded.proof,
            proved.output_claims,
            proved.output_points,
        )
    }

    /// Assembles the wire and downstream outputs after the backend publishes
    /// the hosted outcomes in their original queue order.
    pub fn finish<D: DigitWord, S: BitsCommitmentScheme>(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        rounds: CompressedSumcheckProof<F128>,
        claims: RouterCyclesBatchOutputClaims<F128>,
        points: RouterCyclesBatchOutputPoints<F128>,
    ) -> Result<(BatchProof<RouterCycleValues>, Output), BinaryJoltProverError> {
        let (values, output) = self.finish_stream(checked, kernels, claims, points)?;
        Ok((BatchProof { rounds, values }, output))
    }

    /// Retain link cells for the later coverage and bytecode equations.
    pub fn finish_stream<D: DigitWord, S: BitsCommitmentScheme>(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        claims: RouterCyclesBatchOutputClaims<F128>,
        points: RouterCyclesBatchOutputPoints<F128>,
    ) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
        let links = checked.port_links();
        let Self {
            inputs,
            port_draws,
            straddle,
            ..
        } = self;
        let mut values = router_cycles::verify::values(&claims, &inputs);
        values.ports = ports::finish(links, &values, kernels)?;
        let straddle = straddle
            .map(|(draws, families)| {
                let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Straddles));
                if outcomes.len() != families.iter().flatten().count() {
                    return Err(straddle::shape());
                }
                let counts = [claims.variant.straddle_load, claims.variant.straddle_store];
                straddle::output(families, &outcomes, counts).map(|values| (draws, values))
            })
            .transpose()?;
        values.straddle = straddle.as_ref().map(|(_, values)| values.clone());
        let output = Output {
            claims,
            points,
            straddle,
            ports: port_draws,
            reflected: None,
            port_inc_link: values.ports.inc_link,
        };
        Ok((values, output))
    }
}

pub use prepare_router_cycles as prepare_router_cycles_device;

binary_jolt_verifier::router_cycles_batch_sumchecks_members!(delegate_kernels stage=router_cycles,);

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::Layout;
    use binary_jolt_verifier::{
        stages::router::cycles::ports::{ClassLink, PortRegister},
        transcript::recorded_fixture,
    };
    use jolt_sumcheck::SumcheckRecorder;
    use std::error::Error;

    // keep: (d) The first port transmits Inc, a joined gather skips one input,
    // and the native cells skip the ten RV64I aliases.
    #[test]
    fn cycle_stream_sends_link_cells_once() -> Result<(), Box<dyn Error>> {
        let links = PortLinks {
            flags: vec![],
            classes: vec![ClassLink {
                family: 1,
                registers: vec![PortRegister::Rs1],
                record_bits: 1,
            }],
        };
        let layout = Layout::new(8, 10, 0)?;
        let batch = RouterCyclesBatchSumchecks::for_geometry(3, &layout)?;
        let actions = native_actions(&batch)?;
        let native = actions.len();
        let skips = (0..native).filter(|&cell| actions[cell] == Action::Skip);
        assert_eq!(skips.collect::<Vec<_>>(), [10, 15, 17, 18, 19, 20, 22, 23, 24, 25]);
        for joined in [false, true] {
            let gather = 6;
            let inputs: Vec<_> = (0..gather + usize::from(joined) + 2)
                .map(|i| F128::from_raw(i as u128))
                .collect();
            let outputs: Vec<_> = (0..native + 6)
                .map(|i| F128::from_raw(i as u128 + 100))
                .collect();
            let mut transcript = recorded_fixture(b"cycle-cell-order");
            let mut wire = Wire::default();
            let mut steps = Steps::new(STAGE, cycle_layout(&batch, &links, joined, 2)?);
            let mut recorder = StreamRecorder::new(&mut wire, &mut steps, ClearSends);
            recorder.absorb_input_claims(&inputs, &mut transcript);
            let _ = recorder.finish(&outputs, &mut transcript)?;
            let sent: Vec<_> = (outputs.iter().zip(&actions))
                .filter_map(|(cell, action)| (*action == Action::Send).then_some(*cell))
                .collect();
            let mut expected = Wire::default();
            expected.fields("links", &inputs[5..gather]);
            expected.fields("straddles", &inputs[gather + usize::from(joined)..]);
            expected.fields("native", &sent);
            expected.fields("class weight and Inc", &outputs[native..native + 2]);
            expected.fields("gather and straddles", &outputs[native + 3..]);
            assert_eq!(wire.into_bytes(), expected.into_bytes());
        }
        Ok(())
    }
}
