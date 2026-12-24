use super::fixture::Prepared;
use super::{admit, prove_typed, zbc_singleton, CpuBackend, SourcePreparation};
use crate::backend::BinaryJoltBackend;
use crate::commitment::transparent::TransparentBits;
use crate::commitment::BitsCommitmentProver;
use crate::error::BinaryJoltProverError;
use crate::plane::{BinaryWitnessView, DigitWord};
use crate::prover::backend::{
    CpuKernels, LinkWitness, ProvingBackend, RouterCycleValues, RouterCyclesBatchOutput,
    RouterSlotsBatchOutput, SpartanOuterBatchOutput,
};
use crate::recorder::{claims, Step, Steps, StreamRecorder};
use crate::stages::hosted::{HostedProver, HostedRecorder};
use crate::stages::router::cycles::{cycle_layout, native_actions, RouterCyclesBatchSumchecks};
use crate::stages::router::{cycles as router_cycles, slots as router_slots};
use crate::stages::spartan::lane;
use binary_jolt_arith::Layout;
use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};
use binary_jolt_transcript::event::{
    Action, Checked, ClearSends, Encoding, EventId, Message, Sends,
};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_transcript::sumcheck::{append_scheduled_round, BinaryDegreeSchedule};
use binary_jolt_verifier::claims::router_cycle::ports::{LinkOutput, LinkSource};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::domain::StageDomain;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::stages::router::cycles::ports::{ClassLink, FlagLink, PortLinks};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{recorded_fixture, PreparedTranscript, RecordedTranscript};
use binary_jolt_verifier::verifier::{
    replay_bytes_in, verify, ByteAdmission, Bytes, Single, VerifyRequest,
};
use jolt_field::{One, Zero, F128};
use jolt_kernels::KernelContext;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    grind_round, BatchMember, BatchPrelude, DegreeSchedule, ProveRounds, SumcheckError,
    SumcheckRecorder,
};
use jolt_transcript::{ClaimDomain, ClaimMismatch, ClearDomain, FieldTranscript, Transcript};
use std::borrow::Cow;
use std::cell::RefCell;
use std::ops::Range;

const SLOTS: &str = "router.slots";
const CYCLES: &str = "router.cycles";

/// Distinct and nonzero, since the multiplier is odd.
fn offset(lane: usize) -> F128 {
    F128::from_raw((lane as u128 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
}

/// Consecutive events of one action, message and width.
fn events(
    action: Action,
    stage: &'static str,
    message: Message,
    members: Range<usize>,
    occurrences: Range<usize>,
    width: usize,
) -> impl Iterator<Item = (Action, EventId<'static>)> {
    let encoding = match message {
        Message::Round => Encoding::ScheduledRound,
        Message::Input | Message::Exit | Message::Output => Encoding::Claims,
    };
    members.flat_map(move |member| {
        occurrences.clone().map(move |occurrence| {
            let event = EventId {
                stage,
                message,
                member,
                occurrence,
                encoding,
                width,
            };
            (action, event)
        })
    })
}

/// Each event with the pad cursor before it.
type Logged = (Action, String, usize);

/// Offsets every send of `stage` with the next lanes and logs every event
/// and every returned vector.
#[derive(Debug, Default)]
struct Offsets {
    stage: &'static str,
    lanes: usize,
    log: Vec<Logged>,
    sent: Vec<Vec<F128>>,
}

impl Sends<F128> for Offsets {
    fn send<'f>(&mut self, event: &EventId<'_>, fields: &'f [F128]) -> Cow<'f, [F128]> {
        self.log
            .push((Action::Send, format!("{event:?}"), self.lanes));
        if event.stage != self.stage {
            return Cow::Borrowed(fields);
        }
        let start = self.lanes;
        self.lanes += fields.len();
        let pads = (start..self.lanes).map(offset);
        let sent: Vec<_> = fields.iter().zip(pads).map(|(&f, pad)| f + pad).collect();
        self.sent.push(sent.clone());
        Cow::Owned(sent)
    }

    fn absorb(&mut self, event: &EventId<'_>) {
        self.log
            .push((Action::Absorb, format!("{event:?}"), self.lanes));
    }

    fn skip(&mut self, event: &EventId<'_>) {
        self.log
            .push((Action::Skip, format!("{event:?}"), self.lanes));
    }
}

/// One checked tape across both router stages.
struct Shared<'a, 't>(&'a RefCell<Checked<'t, Offsets>>);

impl Sends<F128> for Shared<'_, '_> {
    fn send<'f>(&mut self, event: &EventId<'_>, fields: &'f [F128]) -> Cow<'f, [F128]> {
        self.0.borrow_mut().send(event, fields)
    }

    fn absorb(&mut self, event: &EventId<'_>) {
        self.0.borrow_mut().absorb(event);
    }

    fn skip(&mut self, event: &EventId<'_>) {
        self.0.borrow_mut().skip(event);
    }
}

struct TapeBackend<'t>(RefCell<Checked<'t, Offsets>>);

impl ProvingBackend for TapeBackend<'_> {
    type Oracle<S: BitsCommitmentProver> = <CpuBackend as ProvingBackend>::Oracle<S>;
    type Resident = ();
    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> Self::Oracle<S> {
        CpuBackend::from_host_state::<S>(state)
    }
    fn host_state<S: BitsCommitmentProver>(
        oracle: Self::Oracle<S>,
    ) -> Result<S::DispatchState, Self::Oracle<S>> {
        CpuBackend::host_state::<S>(oracle)
    }
    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &SpartanOuterBatchOutput,
        wire: &mut Output,
    ) -> Result<RouterSlotsBatchOutput, BinaryJoltProverError> {
        let sends = Shared(&self.0);
        router_slots::prove_stream_with(checked, kernels, transcript, outer, wire, sends)
    }
    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        channels: (&mut T, &mut VectorProver, &mut Output),
        outer: &SpartanOuterBatchOutput,
        slots: &RouterSlotsBatchOutput,
    ) -> Result<(RouterCycleValues, RouterCyclesBatchOutput), BinaryJoltProverError> {
        let sends = Shared(&self.0);
        router_cycles::prove_with_ports_stream_with(
            checked, kernels, channels, outer, slots, witness, sends,
        )
    }
}

/// Removes the offsets of [`Offsets`] after each draw, as a padded verifier
/// removes its pads. Logs each event with its cursor and the reads under it.
#[derive(Default)]
struct Unpad {
    lanes: usize,
    log: Vec<(String, usize, usize, usize)>,
}

impl ClaimDomain<F128> for Unpad {
    type Value = F128;
    type Error = ClaimMismatch;
    fn constant(&self, value: F128) -> F128 {
        value
    }
    fn add(&self, lhs: &F128, rhs: &F128) -> F128 {
        *lhs + *rhs
    }
    fn scale(&self, value: &F128, scale: F128) -> F128 {
        *value * scale
    }
    fn define_auxiliary(&mut self, value: F128) -> Result<F128, ClaimMismatch> {
        Ok(value)
    }
    fn product(&mut self, x: F128, y: F128) -> Result<F128, ClaimMismatch> {
        Ok(x * y)
    }
    fn products_into(
        &mut self,
        first: (F128, F128),
        rest: Vec<(F128, F128)>,
        target: F128,
    ) -> Result<(), ClaimMismatch> {
        ClearDomain.products_into(first, rest, target)
    }
    fn check_zero(&mut self, value: F128) -> Result<(), ClaimMismatch> {
        ClaimDomain::<F128>::check_zero(&mut ClearDomain, value)
    }
}

impl StageDomain for Unpad {
    #[expect(clippy::unwrap_used, reason = "every read follows its event")]
    fn private(&mut self, wire: F128) -> Result<F128, BinaryJoltVerifierError> {
        self.log.last_mut().unwrap().3 += 1;
        self.lanes += 1;
        Ok(wire + offset(self.lanes - 1))
    }
    fn error(
        _: ClaimMismatch,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError {
        mismatch()
    }
    fn receive(&mut self, event: &EventId<'_>) {
        (self.log).push((format!("{event:?}"), self.lanes, event.width, 0));
    }
}

fn prove(prepared: &Prepared, backend: &impl ProvingBackend) -> (Vec<u8>, RecordedTranscript) {
    let (checked, log_K_ram, trace, family) = admit(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    )
    .unwrap();
    prove_typed::<TransparentBits, RecordedTranscript, u64>(
        &prepared.preprocessing,
        checked,
        log_K_ram,
        trace,
        family,
        &BinaryJoltBackend::optimized(),
        backend,
        &(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap()
}

fn request<'a>(
    prepared: &'a Prepared,
    proof: &'a [u8],
) -> VerifyRequest<TransparentBits, Bytes<'a, TransparentBits>, Single> {
    VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    )
}

/// The router events of the Zbc fixture, written from its public shape:
/// the slot router skips its native input and its gathered prefix targets,
/// sends six prefix rounds, the native exit (no memory share), eleven tail
/// rounds and the five folds. The cycle router skips the five folds and the
/// gather, sends its rounds, and skips each aliased native opening in place.
fn zbc_tape() -> Vec<(Action, EventId<'static>)> {
    // Canonical native order per member: Variant's ten cells and its Zbc
    // Advice; Shift reuses Rs2; Memory reuses RdPre and PosRa0; Compare
    // keeps only its key kind; Branch reuses both PCs. The gather follows.
    let cycle_outputs = [
        (Action::Send, 0..11),
        (Action::Skip, 11..12),
        (Action::Send, 12..16),
        (Action::Skip, 16..17),
        (Action::Send, 17..18),
        (Action::Skip, 18..22),
        (Action::Send, 22..23),
        (Action::Skip, 23..27),
        (Action::Send, 27..35),
    ];
    let slots = [
        events(Action::Skip, SLOTS, Message::Input, 0..1, 0..1, 1),
        events(Action::Skip, SLOTS, Message::Input, 1..2, 0..1, 5),
        events(Action::Send, SLOTS, Message::Round, 0..1, 0..6, 2),
        events(Action::Send, SLOTS, Message::Exit, 0..1, 0..1, 1),
        events(Action::Send, SLOTS, Message::Round, 0..1, 6..17, 2),
        events(Action::Send, SLOTS, Message::Output, 0..1, 0..1, 5),
        events(Action::Skip, CYCLES, Message::Input, 0..1, 0..1, 5),
        events(Action::Skip, CYCLES, Message::Input, 5..6, 0..1, 1),
        events(Action::Send, CYCLES, Message::Round, 0..1, 0..3, 5),
    ];
    let outputs = cycle_outputs.into_iter().flat_map(|(action, members)| {
        let width = members.len();
        events(
            action,
            CYCLES,
            Message::Output,
            members.start..members.start + 1,
            0..1,
            width,
        )
    });
    slots.into_iter().flatten().chain(outputs).collect()
}

// keep: (c) every router event matches a tape written from the public shape,
// and the verifier reads each sent slot element once under its own pad
#[test]
fn offset_sends_verify_only_with_the_offsets_removed() {
    let prepared = zbc_singleton(2);
    let tape = zbc_tape();
    let backend = |stage| {
        TapeBackend(RefCell::new(Checked::new(
            Offsets {
                stage,
                ..Offsets::default()
            },
            &tape,
        )))
    };
    let finish = |backend: TapeBackend<'_>| {
        let checked = backend.0.into_inner();
        let log = format!("{checked:#?}");
        checked
            .finish()
            .map_err(|error| format!("{error:?} in {log}"))
            .unwrap()
    };
    let (reference, _) = prove(&prepared, &CpuBackend);
    let clear = backend("");
    assert_eq!(prove(&prepared, &clear).0, reference);
    let clear = finish(clear);
    assert_eq!(clear.lanes, 0);

    let padded = backend(SLOTS);
    let (proof, prover) = prove(&prepared, &padded);
    let padded = finish(padded);
    let mut unpad = Unpad::default();
    let verifier =
        replay_bytes_in::<RecordedTranscript, _, _>(request(&prepared, &proof), &mut unpad)
            .unwrap();
    assert_eq!(verifier.events(), prover.events());
    assert!(verify(request(&prepared, &proof)).is_err());

    let sent: Vec<_> = (padded.log.iter())
        .filter(|(action, id, _)| *action == Action::Send && id.contains(SLOTS))
        .map(|(_, id, cursor)| (id.clone(), *cursor))
        .collect();
    let read: Vec<_> = (unpad.log.iter())
        .map(|(id, cursor, width, reads)| {
            assert_eq!(width, reads, "{id}");
            (id.clone(), *cursor)
        })
        .collect();
    assert_eq!(read, sent);
    assert_eq!((unpad.lanes, padded.lanes), (40, 40));
    let cursors = |log: &[Logged]| log.iter().map(|entry| entry.2).collect::<Vec<_>>();
    assert_eq!(cursors(&clear.log), vec![0; clear.log.len()]);
    assert!(cursors(&padded.log).is_sorted());
}

/// One event per run of equal actions over consecutive members.
fn grouped(
    stage: &'static str,
    message: Message,
    actions: &[Action],
) -> Vec<(Action, EventId<'static>)> {
    let mut tape: Vec<(Action, EventId<'static>)> = Vec::new();
    for (member, &action) in actions.iter().enumerate() {
        match tape.last_mut() {
            Some((last, event)) if *last == action => event.width += 1,
            _ => tape.extend(events(action, stage, message, member..member + 1, 0..1, 1)),
        }
    }
    tape
}

/// A hosted member with one constant round and fixed outputs. It absorbs an
/// input if it has one and exits if it has shares or fails to form them.
struct Member {
    input: Option<F128>,
    share: Result<Vec<F128>, ()>,
    outputs: Vec<F128>,
}

impl ProveRounds<F128> for Member {
    fn num_rounds(&self) -> usize {
        1
    }
    fn prove_round(
        &mut self,
        _: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Ok(UnivariatePoly::new(vec![F128::one()]))
    }
    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}

impl HostedProver for Member {
    fn degrees(&self) -> &[usize] {
        &[2]
    }
    fn input_claim(&self) -> F128 {
        self.input.unwrap_or_default()
    }
    fn absorbs_input(&self) -> bool {
        self.input.is_some()
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self.outputs.clone())
    }
    fn exits(&self) -> bool {
        !matches!(&self.share, Ok(share) if share.is_empty())
    }
    fn exit_share(&self, _: &[F128]) -> Result<Vec<F128>, SumcheckError<F128>> {
        (self.share.clone()).map_err(|()| SumcheckError::ZeroDegreeBound)
    }
}

fn f(values: &[u128]) -> Vec<F128> {
    values.iter().map(|&value| F128::from_raw(value)).collect()
}

fn prefix_members(second: Result<Vec<F128>, ()>) -> Vec<Box<dyn HostedProver>> {
    let member = |share| -> Box<dyn HostedProver> {
        Box::new(Member {
            input: None,
            share,
            outputs: f(&[1]),
        })
    };
    vec![member(Ok(f(&[7, 8]))), member(second)]
}

/// Two native rounds of degree one; the prefix members take the first.
fn prefix_batch() -> BatchPrelude<F128> {
    let member = BatchMember {
        input_claim: F128::zero(),
        coefficient: F128::one(),
        windows: vec![(0, 2)],
    };
    BatchPrelude::try_new_scheduled(vec![member], DegreeSchedule::binary_uniform(2, 1)).unwrap()
}

fn unpad(sent: &[Vec<F128>]) -> Vec<F128> {
    let lanes = sent.iter().flatten().enumerate();
    lanes.map(|(lane, &field)| field + offset(lane)).collect()
}

// keep: (c) an offset prefix exit with weighted shares is one vector that the
// wire and the transcript hold, between offset rounds and claims
#[test]
fn offset_prefix_exit_is_written_and_bound_once() {
    let tape: Vec<_> = [
        events(Action::Absorb, SLOTS, Message::Input, 0..1, 0..1, 1),
        events(Action::Send, SLOTS, Message::Input, 1..2, 0..1, 1),
        events(Action::Skip, SLOTS, Message::Input, 2..3, 0..1, 2),
        events(Action::Send, SLOTS, Message::Round, 0..1, 0..1, 2),
        events(Action::Send, SLOTS, Message::Exit, 0..1, 0..1, 3),
        events(Action::Send, SLOTS, Message::Round, 0..1, 1..2, 1),
        events(Action::Absorb, SLOTS, Message::Output, 0..1, 0..1, 1),
        events(Action::Send, SLOTS, Message::Output, 1..2, 0..1, 3),
    ]
    .into_iter()
    .flatten()
    .collect();
    let offsets = Offsets {
        stage: SLOTS,
        ..Offsets::default()
    };
    let checked = RefCell::new(Checked::new(offsets, &tape));
    let mut wire = Output::default();
    let mut steps = Steps::new(
        SLOTS,
        [
            (Action::Absorb, claims(SLOTS, Message::Input, 0, 1)),
            (Action::Send, claims(SLOTS, Message::Input, 1, 1)),
            (Action::Absorb, claims(SLOTS, Message::Output, 0, 1)),
        ],
    )
    .with_native(2);
    let recorder = StreamRecorder::new(&mut wire, &mut steps, Shared(&checked));
    let mut recorder = HostedRecorder::new(recorder, prefix_members(Ok(f(&[9]))));
    let mut transcript = recorded_fixture(b"offset-prefix");
    let (inputs, outputs) = (f(&[4, 5]), f(&[17, 23]));
    recorder.absorb_input_claims(&inputs, &mut transcript);
    recorder.schedule(&prefix_batch(), &mut transcript).unwrap();
    for term in [13, 29] {
        let polynomial = UnivariatePoly::new(f(&[term, 1]));
        let _: F128 = (recorder.absorb_round(&polynomial, 1, &mut transcript)).unwrap();
    }
    let (_, outcomes) = (recorder.finish_hosted(&outputs, &mut transcript)).unwrap();
    let offsets = checked.into_inner().finish().unwrap();

    let [input, head, exit, tail, sent] = offsets.sent.as_slice() else {
        panic!("{:?}", offsets.sent)
    };
    let mut expected = recorded_fixture(b"offset-prefix");
    let mut bytes = Output::default();
    let send = |fields: &[F128], expected: &mut RecordedTranscript, bytes: &mut Output| {
        bytes.fields(SLOTS, fields);
        for field in fields {
            expected.append(field);
        }
    };
    expected.append(&inputs[0]);
    send(input, &mut expected, &mut bytes);
    let _: F128 = expected.challenge().unwrap();
    for (round, fields) in [head, tail].into_iter().enumerate() {
        bytes.fields(SLOTS, fields);
        append_scheduled_round(&mut expected, fields);
        let mut nonces = Vec::new();
        grind_round::<F128, _>(fields.len(), round, &mut nonces, &mut expected).unwrap();
        if let Some(nonce) = nonces.first() {
            bytes.append(SLOTS, "nonce", &nonce.to_le_bytes());
        }
        let _: F128 = expected.challenge().unwrap();
        if round == 0 {
            send(exit, &mut expected, &mut bytes);
        }
    }
    expected.append(&outputs[0]);
    send(sent, &mut expected, &mut bytes);
    assert_eq!(transcript.events(), expected.events());
    assert_eq!(wire.into_bytes(), bytes.into_bytes());

    let outcome = &outcomes[0];
    let clear = [
        &inputs[1..],
        &[outcome.exit_claim.unwrap()],
        &outcome.exit_fields,
    ];
    let lanes: Vec<_> = (offsets.log.iter()).map(|entry| entry.2).collect();
    assert_eq!(lanes, [0, 0, 1, 1, 3, 6, 7, 7]);
    let unpadded = unpad(&offsets.sent);
    assert_eq!(unpadded[..1], *clear[0]);
    assert_eq!(unpadded[3..6], *[clear[1], clear[2]].concat());
    assert_eq!(unpadded[7..], *[&outputs[1..], &f(&[1, 1])].concat());
    assert_ne!(outcome.exit_fields, f(&[7 ^ 9, 8]));
}

// keep: (b) a failed exit share fails the batch before the exit is written or
// bound, so the wire and transcript the caller discards end at the head round
#[test]
fn failed_exit_share_leaves_no_exit() {
    let mut wire = Output::default();
    let mut steps = Steps::new(SLOTS, []);
    let recorder = StreamRecorder::new(&mut wire, &mut steps, ClearSends);
    let mut recorder = HostedRecorder::new(recorder, prefix_members(Err(())));
    let mut transcript = recorded_fixture(b"failed-exit");
    recorder.absorb_input_claims(&[], &mut transcript);
    recorder.schedule(&prefix_batch(), &mut transcript).unwrap();
    let polynomial = UnivariatePoly::new(f(&[13, 1]));
    let failed = recorder.absorb_round(&polynomial, 1, &mut transcript);
    assert!(matches!(failed, Err(SumcheckError::ZeroDegreeBound)));
    drop(recorder);
    let bytes = wire.into_bytes();
    let (fields, nonce) = bytes.split_at(2 * 16);
    let head: Vec<_> = (fields.as_chunks::<16>().0.iter())
        .map(|&field| F128::from_raw(u128::from_le_bytes(field)))
        .collect();
    let mut expected = recorded_fixture(b"failed-exit");
    let _: F128 = expected.challenge().unwrap();
    append_scheduled_round(&mut expected, &head);
    let mut nonces = Vec::new();
    grind_round::<F128, _>(head.len(), 0, &mut nonces, &mut expected).unwrap();
    let _: F128 = expected.challenge().unwrap();
    assert_eq!(transcript.events(), expected.events());
    assert_eq!(nonces, [u64::from_le_bytes(nonce.try_into().unwrap())]);
}

/// Runs `run` on a stream recorder over `steps` and returns its error, after
/// checking that no event, wire field or transcript entry preceded it.
fn fails_first(
    steps: &[Step],
    run: impl FnOnce(
        StreamRecorder<'_, Shared<'_, '_>>,
        &mut RecordedTranscript,
    ) -> Result<(), SumcheckError<F128>>,
) -> SumcheckError<F128> {
    let sink = RefCell::new(Checked::new(Offsets::default(), &[]));
    let mut wire = Output::default();
    let mut steps = Steps::new(SLOTS, steps.iter().copied());
    let mut transcript = recorded_fixture(b"fails-first");
    let recorder = StreamRecorder::new(&mut wire, &mut steps, Shared(&sink));
    let error = run(recorder, &mut transcript).unwrap_err();
    assert!(sink.into_inner().finish().is_ok());
    assert_eq!(wire.into_bytes(), b"");
    assert_eq!(
        transcript.events(),
        recorded_fixture(b"fails-first").events()
    );
    error
}

fn mismatch(error: &SumcheckError<F128>) -> bool {
    format!("{error:?}").contains("do not match the batch steps")
}

// keep: (a) a stored input mismatch is the next fallible call's error, and
// later binds have no effect: a round with a competing degree error, outputs
// with no round, and hosted inputs after native ones
#[test]
fn stored_input_mismatch_is_the_next_error() {
    let short = [(Action::Send, claims(SLOTS, Message::Input, 0, 2))];
    let round = fails_first(&short, |mut recorder, transcript| {
        recorder.absorb_input_claims(&f(&[4]), transcript);
        let polynomial = UnivariatePoly::new(f(&[13, 1, 1]));
        recorder.absorb_round(&polynomial, 1, transcript).map(drop)
    });
    let outputs = fails_first(&short, |mut recorder, transcript| {
        recorder.absorb_input_claims(&f(&[4]), transcript);
        recorder.finish(&f(&[9]), transcript).map(drop)
    });
    let hosted = fails_first(&short, |recorder, transcript| {
        hosted_inputs(recorder, &f(&[4]), transcript)
    });
    assert!([round, outputs, hosted].iter().all(mismatch));
}

/// Binds `native` and the inputs of two prefix members, then finishes.
fn hosted_inputs(
    recorder: StreamRecorder<'_, Shared<'_, '_>>,
    native: &[F128],
    transcript: &mut RecordedTranscript,
) -> Result<(), SumcheckError<F128>> {
    let mut recorder = HostedRecorder::new(recorder, prefix_members(Ok(Vec::new())));
    recorder.absorb_input_claims(native, transcript);
    recorder.finish_hosted(&[], transcript).map(drop)
}

// keep: (b) a final segment cut at a step boundary, an extra input cell, a
// native input that overruns into a hosted send and a round before a pending
// input fail before any effect
#[test]
fn segment_mismatches_leave_no_effect() {
    let outputs = [
        (Action::Send, claims(SLOTS, Message::Output, 0, 1)),
        (Action::Skip, claims(SLOTS, Message::Output, 1, 1)),
    ];
    let cut = fails_first(&outputs, |recorder, transcript| {
        recorder.finish(&f(&[9]), transcript).map(drop)
    });
    let input = [(Action::Skip, claims(SLOTS, Message::Input, 0, 1))];
    let extra = fails_first(&input, |mut recorder, transcript| {
        recorder.absorb_input_claims(&f(&[4, 5]), transcript);
        recorder.finish(&[], transcript).map(drop)
    });
    let link = [
        (Action::Skip, claims(SLOTS, Message::Input, 0, 5)),
        (Action::Send, claims(SLOTS, Message::Input, 5, 1)),
    ];
    let overrun = fails_first(&link, |recorder, transcript| {
        hosted_inputs(recorder, &f(&[1, 2, 3, 4, 5, 66]), transcript)
    });
    let early = fails_first(&input, |mut recorder, transcript| {
        let polynomial = UnivariatePoly::new(f(&[13, 1]));
        recorder.absorb_round(&polynomial, 1, transcript).map(drop)
    });
    assert!([cut, extra, overrun, early].iter().all(mismatch));
}

// keep: (b) a structured Zbc proof whose caller queues no gather proves its
// cycle router with the members it hosts
#[test]
fn structured_zbc_cycles_prove_without_a_gather() {
    let prepared = zbc_singleton(2);
    let (preprocessing, witness) = (&prepared.preprocessing, &prepared.witness);
    let (checked, _, trace, _) = admit(preprocessing, &prepared.statement, witness).unwrap();
    let verifier = preprocessing.verifier();
    let routes = verifier.route_tensors(witness.layout(), false).unwrap();
    let state = preprocessing.statics().proof_state(trace, &routes).unwrap();
    let backend = BinaryJoltBackend::optimized();
    let mut kernels = KernelContext::with_plane(&backend, Box::new(trace.plane_view()), state);
    let mut transcript = recorded_fixture(b"structured-zbc");
    let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    let (_, outer) = lane::prove(&checked, &mut kernels, &mut transcript, &mut vectors).unwrap();
    let (_, slots) = router_slots::prove(&checked, &mut kernels, &mut transcript, &outer).unwrap();
    let channels = (&mut transcript, &mut vectors);
    let _ = router_cycles::prove(&checked, &mut kernels, channels, &outer, &slots).unwrap();
}

// keep: (c) offset cycle sends on both sides of a gather, with link and
// native alias skips in their places, are written and bound once
#[test]
fn offset_cycle_links_straddle_a_gather() {
    let calls = KeccakCall::ALL.map(PortCall::Keccak);
    let class = BigintFlavour::from_index(0).and_then(|flavour| ClassLink::new(flavour, 1));
    let links = PortLinks {
        flags: vec![FlagLink::new(512, &calls, 1).unwrap()],
        classes: vec![class.unwrap()],
    };
    let batch =
        RouterCyclesBatchSumchecks::for_geometry(3, &Layout::new(8, 10, 0).unwrap()).unwrap();
    let mut steps = Steps::new(CYCLES, cycle_layout(&batch, &links, true, 2).unwrap());
    let slots = (links.flags.iter().flat_map(FlagLink::output_slots))
        .chain(links.classes.iter().flat_map(ClassLink::output_slots));
    let mut owns_inc = batch.memory.sends_inc();
    let link_actions: Vec<_> = slots
        .map(|slot| match slot {
            LinkOutput::Weight(_) => Action::Send,
            LinkOutput::Source(LinkSource::Inc) if !owns_inc => {
                owns_inc = true;
                Action::Send
            }
            LinkOutput::Source(_) => Action::Skip,
        })
        .collect();
    let mut outputs = native_actions(&batch).unwrap();
    let sends = outputs.iter().filter(|&&action| action == Action::Send);
    assert_eq!(sends.count(), batch.output_claim_count());
    let native = outputs.len();
    outputs.extend(link_actions.iter().chain(&[Action::Send; 3]));
    let inputs = [
        [Action::Skip; 5].as_slice(),
        &[Action::Send; 2],
        &[Action::Skip],
        &[Action::Send; 2],
    ]
    .concat();
    let mut tape = grouped(CYCLES, Message::Input, &inputs);
    tape.extend(grouped(CYCLES, Message::Output, &outputs));

    let offsets = Offsets {
        stage: CYCLES,
        ..Offsets::default()
    };
    let checked = RefCell::new(Checked::new(offsets, &tape));
    let mut wire = Output::default();
    let recorder = StreamRecorder::new(&mut wire, &mut steps, Shared(&checked));
    let counts = [
        links.flags[0].output_slots().len(),
        links.classes[0].output_slots().len(),
    ];
    let member = |input, outputs: usize| -> Box<dyn HostedProver> {
        let base = 100 * outputs as u128;
        Box::new(Member {
            input: Some(input).filter(|&input| input != F128::zero()),
            share: Ok(Vec::new()),
            outputs: (0..outputs as u128)
                .map(|i| F128::from_raw(base + i))
                .collect(),
        })
    };
    let values = f(&[0, 1, 2, 3, 4, 50, 60, 0, 80, 90]);
    let members = vec![
        member(values[5], counts[0]),
        member(values[6], counts[1]),
        member(values[7], 1),
        member(values[8], 1),
        member(values[9], 1),
    ];
    let mut recorder = HostedRecorder::new(recorder, members);
    let mut transcript = recorded_fixture(b"offset-cycles");
    recorder.absorb_input_claims(&values[..5], &mut transcript);
    let native_outputs = f(&(0..native as u128).map(|i| i + 1000).collect::<Vec<_>>());
    let (_, outcomes) = (recorder.finish_hosted(&native_outputs, &mut transcript)).unwrap();
    let offsets = checked.into_inner().finish().unwrap();

    let mut expected = recorded_fixture(b"offset-cycles");
    let mut bytes = Output::default();
    for field in offsets.sent.iter().flatten() {
        bytes.fields(CYCLES, &[*field]);
        expected.append(field);
    }
    assert_eq!(transcript.events(), expected.events());
    assert_eq!(wire.into_bytes(), bytes.into_bytes());

    let hosted = outcomes
        .iter()
        .flat_map(|outcome| outcome.output_claims.iter());
    let output_values: Vec<_> = native_outputs.iter().chain(hosted).copied().collect();
    let sent = |values: &[F128], actions: &[Action]| {
        let sent = values.iter().zip(actions);
        let sent = sent.filter(|(_, &action)| action == Action::Send);
        sent.map(|(&value, _)| value).collect::<Vec<_>>()
    };
    let clear = [sent(&values, &inputs), sent(&output_values, &outputs)].concat();
    assert_eq!(unpad(&offsets.sent), clear);
}
