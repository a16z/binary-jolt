//! Native output claims absorb separately in the symbolic relation's output order.
use binary_jolt_transcript::{
    event::{Action, ClearSends, Encoding, EventId, Message, Sends},
    schedule::Output,
    sumcheck::{append_scheduled_round, BINARY_ROUND_ENCODING},
};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    grind_round, ClearSumcheckRecorder, CompressedSumcheckProof, RecordedSumcheck, RoundEncoding,
    SumcheckError, SumcheckRecorder,
};
use jolt_transcript::{FieldTranscript, ProverTranscript, Transcript};
use jolt_verifier::VerifierError;
use std::collections::VecDeque;

/// One event of a batch and what the prover does with its fields.
pub type Step = (Action, EventId<'static>);

/// The identity of a batch claims event at cell `member` of `message`.
pub fn claims(
    stage: &'static str,
    message: Message,
    member: usize,
    width: usize,
) -> EventId<'static> {
    EventId {
        stage,
        message,
        member,
        occurrence: 0,
        encoding: Encoding::Claims,
        width,
    }
}

/// Appends `width` cells of `message` under `action` from cell `at`,
/// extending the last step when it has the same message and action.
pub fn push_run(
    steps: &mut Vec<Step>,
    stage: &'static str,
    message: Message,
    at: usize,
    action: Action,
    width: usize,
) {
    match steps.last_mut() {
        _ if width == 0 => {}
        Some((last, id)) if *last == action && id.message == message => id.width += width,
        _ => steps.push((action, claims(stage, message, at, width))),
    }
}

/// The cursor through a batch's steps, owned by the stage and lent to the
/// recorder. A supplier passes one value per cell of its segment: the cursor
/// writes and binds `Send` cells, binds `Absorb` cells and drops `Skip` cells.
/// Cells past the declared steps of their message take the supplier's open
/// action. A segment is checked against the steps before its first effect.
#[derive(Default)]
pub struct Steps {
    stage: &'static str,
    pending: VecDeque<Step>,
    /// The message last bound and the number of its cells bound so far.
    at: Option<(Message, usize)>,
    round: usize,
    /// A mismatch found where it could not be returned.
    error: Option<SumcheckError<F128>>,
}

impl Steps {
    pub fn new(stage: &'static str, steps: impl IntoIterator<Item = Step>) -> Self {
        Self {
            stage,
            pending: steps.into_iter().collect(),
            ..Self::default()
        }
    }

    /// A batch whose `width` native inputs the verifier derives.
    pub fn skip_inputs(stage: &'static str, width: usize) -> Self {
        Self::new(
            stage,
            [(Action::Skip, claims(stage, Message::Input, 0, width))],
        )
    }

    fn mismatch(&self, message: Message, at: usize) -> SumcheckError<F128> {
        SumcheckError::backend(VerifierError::StageClaimSumcheckFailed {
            stage: self.stage.to_owned(),
            reason: format!("the {message:?} cells at {at} do not match the batch steps"),
        })
    }

    /// Keeps the first failure for [`Self::take`].
    fn keep(&mut self, result: Result<(), SumcheckError<F128>>) {
        if let Err(error) = result {
            self.error = self.error.take().or(Some(error));
        }
    }

    fn take(&mut self) -> Result<(), SumcheckError<F128>> {
        self.error.take().map_or(Ok(()), Err)
    }

    /// The next round's event, checked against a declared round step.
    fn round(&mut self, width: usize) -> Result<EventId<'static>, SumcheckError<F128>> {
        self.take()?;
        let id = EventId {
            stage: self.stage,
            message: Message::Round,
            member: 0,
            occurrence: self.round,
            encoding: Encoding::ScheduledRound,
            width,
        };
        if let Some(&(action, step)) = self.pending.front() {
            if step.message == Message::Round {
                if (action, step) != (Action::Send, id) {
                    return Err(self.mismatch(Message::Round, self.round));
                }
                let _ = self.pending.pop_front();
            }
        }
        self.round += 1;
        Ok(id)
    }

    /// Binds `values` as the next cells of `message`, where `open(i)` is the
    /// action of value `i` when no declared step covers it.
    fn bind<E: Sends<F128>, T: Transcript>(
        &mut self,
        sends: &mut E,
        message: Message,
        values: &[F128],
        open: impl Fn(usize) -> Action,
        transcript: &mut T,
        mut write: impl FnMut(&F128),
    ) -> Result<(), SumcheckError<F128>> {
        let first = self
            .at
            .filter(|(last, _)| *last == message)
            .map_or(0, |(_, at)| at);
        let end = first + values.len();
        let (mut at, mut taken) = (first, 0);
        let declared = self.pending.iter();
        for (_, id) in declared.take_while(|(_, id)| id.message == message) {
            if at == end {
                break;
            }
            if id.member != at || at + id.width > end {
                return Err(self.mismatch(message, at));
            }
            (at, taken) = (at + id.width, taken + 1);
        }
        let mut steps: Vec<Step> = self.pending.drain(..taken).collect();
        for cell in at..end {
            push_run(&mut steps, self.stage, message, cell, open(cell - first), 1);
        }
        self.at = Some((message, end));
        for (action, id) in &steps {
            let start = id.member - first;
            let cells = values.get(start..start + id.width).unwrap_or_default();
            match action {
                Action::Send => {
                    for field in sends.send(id, cells).iter() {
                        write(field);
                        transcript.append(field);
                    }
                }
                Action::Absorb => {
                    sends.absorb(id);
                    for cell in cells {
                        transcript.append(cell);
                    }
                }
                Action::Skip => sends.skip(id),
            }
        }
        Ok(())
    }

    /// Fails if a declared step was not reached.
    fn end(&mut self) -> Result<(), SumcheckError<F128>> {
        self.take()?;
        match self.pending.front() {
            Some((_, id)) => Err(self.mismatch(id.message, id.member)),
            None => Ok(()),
        }
    }
}

/// A recorder that binds claims through a step cursor.
pub trait StepRecorder {
    /// Binds `values` through [`Steps`]; `open(i)` is the action of value `i`
    /// when no declared step covers it.
    fn bind<T: Transcript>(
        &mut self,
        message: Message,
        values: &[F128],
        open: impl Fn(usize) -> Action,
        transcript: &mut T,
    ) -> Result<(), SumcheckError<F128>>;

    /// Keeps a failure from a call that cannot return it for the recorder's
    /// next fallible call.
    fn keep(&mut self, result: Result<(), SumcheckError<F128>>);
}

/// Records a batch for a structured proof. It is clear by type: the stage
/// driver assembles the proof's claim values from the clear claims. The
/// default declares no step and binds every claim.
#[derive(Default)]
pub struct ClaimRecorder {
    inner: ClearSumcheckRecorder<F128>,
    steps: Steps,
}

impl ClaimRecorder {
    pub fn new(steps: Steps) -> Self {
        Self {
            steps,
            ..Self::default()
        }
    }
}

impl StepRecorder for ClaimRecorder {
    fn bind<T: Transcript>(
        &mut self,
        message: Message,
        values: &[F128],
        open: impl Fn(usize) -> Action,
        transcript: &mut T,
    ) -> Result<(), SumcheckError<F128>> {
        (self.steps).bind(&mut ClearSends, message, values, open, transcript, |_| {})
    }

    fn keep(&mut self, result: Result<(), SumcheckError<F128>>) {
        self.steps.keep(result);
    }
}

impl SumcheckRecorder<F128> for ClaimRecorder {
    type Proof = CompressedSumcheckProof<F128>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
        let result = self.bind(Message::Input, claims, |_| Action::Absorb, transcript);
        self.keep(result);
    }

    fn absorb_round<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.absorb_round_with_encoding(polynomial, degree, BINARY_ROUND_ENCODING, transcript)
    }

    fn absorb_round_with_encoding<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        let _ = self.steps.round(degree)?;
        self.inner
            .absorb_round_with_encoding(polynomial, degree, encoding, transcript)
    }

    fn finish<T>(
        mut self,
        outputs: &[F128],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.bind(Message::Output, outputs, |_| Action::Send, transcript)?;
        self.steps.end()?;
        self.inner.finish(&[], transcript)
    }
}

/// Sends one batch at its transcript calls, walking the stage's [`Steps`].
/// Every sent element passes through `E` before it is written and bound.
pub struct StreamRecorder<'a, E = ClearSends> {
    output: &'a mut Output,
    steps: &'a mut Steps,
    sends: E,
    coefficients: Vec<F128>,
    nonce: Vec<u64>,
}

impl<'a, E: Sends<F128>> StreamRecorder<'a, E> {
    pub fn new(output: &'a mut Output, steps: &'a mut Steps, sends: E) -> Self {
        Self {
            output,
            steps,
            sends,
            coefficients: Vec::new(),
            nonce: Vec::new(),
        }
    }
}

impl<E: Sends<F128>> StepRecorder for StreamRecorder<'_, E> {
    fn bind<T: Transcript>(
        &mut self,
        message: Message,
        values: &[F128],
        open: impl Fn(usize) -> Action,
        transcript: &mut T,
    ) -> Result<(), SumcheckError<F128>> {
        let Self {
            output,
            steps,
            sends,
            ..
        } = self;
        let (label, kind) = (
            steps.stage,
            match message {
                Message::Input => "input",
                Message::Exit => "exit",
                Message::Round | Message::Output => "output",
            },
        );
        let write = |field: &F128| output.append(label, kind, &field.to_raw().to_le_bytes());
        steps.bind(sends, message, values, open, transcript, write)
    }

    fn keep(&mut self, result: Result<(), SumcheckError<F128>>) {
        self.steps.keep(result);
    }
}

impl<E: Sends<F128>> SumcheckRecorder<F128> for StreamRecorder<'_, E> {
    type Proof = CompressedSumcheckProof<F128>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
        let result = self.bind(Message::Input, claims, |_| Action::Absorb, transcript);
        self.keep(result);
    }

    fn absorb_round<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.absorb_round_with_encoding(polynomial, degree, BINARY_ROUND_ENCODING, transcript)
    }

    fn absorb_round_with_encoding<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        let label = self.steps.stage;
        if degree == 0 || !matches!(encoding, RoundEncoding::ScheduledWidth) {
            return Err(SumcheckError::backend(
                VerifierError::StageClaimSumcheckFailed {
                    stage: label.to_owned(),
                    reason: "expected a nonempty scheduled round".to_owned(),
                },
            ));
        }
        let terms = polynomial.coefficients();
        if let Some(got) = terms
            .iter()
            .rposition(|c| *c != F128::default())
            .filter(|&i| i > degree)
        {
            return Err(SumcheckError::DegreeBoundExceeded { got, max: degree });
        }
        let event = self.steps.round(degree)?;
        // The preceding claim determines the linear term, even for degree one.
        self.coefficients.clear();
        self.coefficients
            .try_reserve_exact(degree)
            .map_err(|_| SumcheckError::DegreeOverflow { degree })?;
        self.coefficients
            .push(terms.first().copied().unwrap_or_default());
        self.coefficients
            .extend(terms.iter().skip(2).take(degree - 1).copied());
        self.coefficients.resize(degree, F128::default());
        let sent = self.sends.send(&event, &self.coefficients);
        self.output.fields(label, &sent);
        append_scheduled_round(transcript, &sent);

        self.nonce.clear();
        grind_round::<F128, _>(degree, event.occurrence, &mut self.nonce, transcript)?;
        if let Some(word) = self.nonce.first() {
            self.output.append(label, "nonce", &word.to_le_bytes());
        }
        Ok(transcript.challenge()?)
    }

    fn finish<T>(
        mut self,
        outputs: &[F128],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.bind(Message::Output, outputs, |_| Action::Send, transcript)?;
        self.steps.end()?;
        // The upstream driver requires a recording even when every round has been sent.
        ClearSumcheckRecorder::new().finish(&[], transcript)
    }
}
