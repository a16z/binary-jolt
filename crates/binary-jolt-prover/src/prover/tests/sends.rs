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
use crate::stages::router::{cycles as router_cycles, slots as router_slots};
use binary_jolt_transcript::event::{Encoding, EventId, Message, Sends};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::domain::StageDomain;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{PreparedTranscript, RecordedTranscript};
use binary_jolt_verifier::verifier::{
    replay_bytes_in, verify, ByteAdmission, Bytes, Single, VerifyRequest,
};
use jolt_field::F128;
use jolt_transcript::{ClaimDomain, ClaimMismatch, ClearDomain};
use std::cell::RefCell;
use std::collections::HashSet;

const SLOTS: &str = "router.slots";

/// An event with its action, and the number of fields sent or read.
type Logged = (&'static str, String, Message, usize, usize, Encoding, usize);

fn logged(action: &'static str, event: &EventId<'_>, fields: usize) -> Logged {
    let EventId {
        stage,
        message,
        member,
        occurrence,
        encoding,
        width,
    } = *event;
    assert_eq!(width, fields, "{action} {event:?}");
    (
        action,
        stage.to_owned(),
        message,
        member,
        occurrence,
        encoding,
        width,
    )
}

/// Distinct and nonzero, since the multiplier is odd.
fn offset(lane: usize) -> F128 {
    F128::from_raw((lane as u128 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
}

#[derive(Default)]
struct Tape {
    offsets: bool,
    lanes: usize,
    log: Vec<Logged>,
}

impl Tape {
    fn note(&mut self, action: &'static str, event: &EventId<'_>, fields: usize) {
        self.log.push(logged(action, event, fields));
    }
}

/// Offsets every `router.slots` element; logs the events of both router stages.
struct TapeSends<'a>(&'a RefCell<Tape>);

impl Sends<F128> for TapeSends<'_> {
    fn send(&mut self, event: &EventId<'_>, fields: &mut [F128]) {
        let mut tape = self.0.borrow_mut();
        tape.note("send", event, fields.len());
        if tape.offsets && event.stage == SLOTS {
            for field in fields {
                *field += offset(tape.lanes);
                tape.lanes += 1;
            }
        }
    }

    fn absorb(&mut self, event: &EventId<'_>) {
        self.0.borrow_mut().note("absorb", event, event.width);
    }

    fn skip(&mut self, event: &EventId<'_>) {
        self.0.borrow_mut().note("skip", event, event.width);
    }
}

struct TapeBackend(RefCell<Tape>);

impl ProvingBackend for TapeBackend {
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
        let sends = TapeSends(&self.0);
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
        let sends = TapeSends(&self.0);
        router_cycles::prove_with_ports_stream_with(
            checked, kernels, channels, outer, slots, witness, sends,
        )
    }
}

/// Removes the offsets of [`TapeSends`] after each draw, as a padded
/// verifier removes its pads, and counts the reads under each event.
#[derive(Default)]
struct Unpad {
    lanes: usize,
    log: Vec<Logged>,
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
    fn private(&mut self, wire: F128) -> Result<F128, BinaryJoltVerifierError> {
        let last = self.log.last_mut().unwrap();
        last.6 += 1;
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
        let (action, stage, message, member, occurrence, encoding, _) =
            logged("send", event, event.width);
        self.log
            .push((action, stage, message, member, occurrence, encoding, 0));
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

// keep: (c) every sent router element passes the sink once, in the order the verifier reads it
#[test]
fn offset_sends_verify_only_with_the_offsets_removed() {
    let prepared = zbc_singleton(2);
    let clear = TapeBackend(RefCell::default());
    let (reference, _) = prove(&prepared, &CpuBackend);
    assert_eq!(prove(&prepared, &clear).0, reference);

    let tape = TapeBackend(RefCell::new(Tape {
        offsets: true,
        ..Tape::default()
    }));
    let (padded, prover) = prove(&prepared, &tape);
    let tape = tape.0.into_inner();
    assert_eq!(tape.log, clear.0.into_inner().log);
    let mut unpad = Unpad::default();
    let verifier =
        replay_bytes_in::<RecordedTranscript, _, _>(request(&prepared, &padded), &mut unpad)
            .unwrap();
    assert_eq!(verifier.events(), prover.events());
    assert!(verify(request(&prepared, &padded)).is_err());

    let sent: Vec<_> = (tape.log.iter())
        .filter(|event| event.0 == "send" && event.1 == SLOTS)
        .cloned()
        .collect();
    assert_eq!(unpad.log, sent);
    assert_eq!(unpad.lanes, tape.lanes);
    let ids: HashSet<_> = (tape.log.iter()).map(|e| (&e.1, e.2, e.3, e.4)).collect();
    assert_eq!(ids.len(), tape.log.len());
    for message in [Message::Round, Message::Exit, Message::Output] {
        assert!(sent.iter().any(|event| event.2 == message), "{message:?}");
    }
    let folds = (tape.log.iter())
        .find(|event| event.1 == "router.cycles" && event.2 == Message::Input && event.3 == 0)
        .unwrap();
    assert!(folds.0 == "skip" && folds.6 >= 5, "{folds:?}");
}
