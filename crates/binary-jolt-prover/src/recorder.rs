//! Native output claims absorb separately in the symbolic relation's output order.
use binary_jolt_transcript::{
    event::{ClearSends, Encoding, EventId, Message, Sends},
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
use std::ops::Range;

/// The default binds every claim. An audited stage can restrict input
/// absorbs to the wire ranges and exclude already bound output cells.
#[derive(Default)]
pub struct ClaimLayout {
    inputs: Vec<Range<usize>>,
    wire_only: bool,
    derived: Vec<Range<usize>>,
    skip: Vec<Range<usize>>,
}

/// How the prover binds a claim at its position in the batch.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ClaimBinding {
    Skip,
    Absorb,
    Send,
}

impl ClaimLayout {
    pub(crate) fn derived_inputs() -> Self {
        Self {
            wire_only: true,
            ..Self::default()
        }
    }

    pub(crate) fn send_inputs(mut self, range: Range<usize>) -> Self {
        self.inputs.push(range);
        self
    }

    pub(crate) fn derived_outputs(mut self, range: Range<usize>) -> Self {
        self.derived.push(range);
        self
    }

    pub fn skip_outputs(mut self, range: Range<usize>) -> Self {
        self.skip.push(range);
        self
    }

    pub fn input(&self, index: usize) -> ClaimBinding {
        if self.inputs.iter().any(|range| range.contains(&index)) {
            ClaimBinding::Send
        } else if self.wire_only {
            ClaimBinding::Skip
        } else {
            ClaimBinding::Absorb
        }
    }

    pub fn output(&self, index: usize) -> ClaimBinding {
        if self.skip.iter().any(|range| range.contains(&index)) {
            ClaimBinding::Skip
        } else if self.derived.iter().any(|range| range.contains(&index)) {
            ClaimBinding::Absorb
        } else {
            ClaimBinding::Send
        }
    }
}

/// Maximal runs of consecutive claims with one binding, in claim order.
fn runs(
    len: usize,
    binding: impl Fn(usize) -> ClaimBinding,
) -> impl Iterator<Item = (ClaimBinding, Range<usize>)> {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start == len {
            return None;
        }
        let first = binding(start);
        let end = (start + 1..len)
            .find(|&index| binding(index) != first)
            .unwrap_or(len);
        let run = (first, start..end);
        start = end;
        Some(run)
    })
}

/// A batch's sends through `E`. `fields` holds each transformed vector until
/// it is written and bound; the caller keeps the clear values.
#[derive(Default)]
struct Sender<E> {
    sends: E,
    stage: &'static str,
    round: usize,
    fields: Vec<F128>,
}

impl<E: Sends<F128>> Sender<E> {
    fn new(sends: E, stage: &'static str) -> Self {
        Self {
            sends,
            stage,
            round: 0,
            fields: Vec::new(),
        }
    }

    fn claim_id(&self, message: Message, member: usize, width: usize) -> EventId<'static> {
        EventId {
            stage: self.stage,
            message,
            member,
            occurrence: 0,
            encoding: Encoding::Claims,
            width,
        }
    }

    /// Notes an absorb or skip, or transforms `fields` for a send.
    fn apply(&mut self, binding: ClaimBinding, event: &EventId<'_>, fields: &mut [F128]) {
        match binding {
            ClaimBinding::Send => self.sends.send(event, fields),
            ClaimBinding::Absorb => self.sends.absorb(event),
            ClaimBinding::Skip => self.sends.skip(event),
        }
    }

    /// Binds `claims` in order, one event per run of equal bindings. `write`
    /// receives each transformed field of a send.
    fn claims<T: Transcript>(
        &mut self,
        message: Message,
        claims: &[F128],
        binding: impl Fn(usize) -> ClaimBinding,
        transcript: &mut T,
        mut write: impl FnMut(&F128),
    ) {
        for (binding, range) in runs(claims.len(), binding) {
            let event = self.claim_id(message, range.start, range.len());
            let clear = claims.get(range).unwrap_or_default();
            match binding {
                ClaimBinding::Send => {
                    let mut fields = std::mem::take(&mut self.fields);
                    fields.clear();
                    fields.extend_from_slice(clear);
                    self.apply(binding, &event, &mut fields);
                    for field in &fields {
                        write(field);
                        transcript.append(field);
                    }
                    self.fields = fields;
                }
                ClaimBinding::Absorb => {
                    self.apply(binding, &event, &mut []);
                    for claim in clear {
                        transcript.append(claim);
                    }
                }
                ClaimBinding::Skip => self.apply(binding, &event, &mut []),
            }
        }
    }

    /// Forms the scheduled vector of the next round in `fields`, transforms it
    /// once, binds it, grinds where the degree requires and draws.
    fn round<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        encoding: RoundEncoding,
        nonces: &mut Vec<u64>,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        if degree == 0 {
            return Err(SumcheckError::ZeroDegreeBound);
        }
        if !matches!(encoding, RoundEncoding::ScheduledWidth) {
            return Err(SumcheckError::UnsupportedRoundEncoding);
        }
        let terms = polynomial.coefficients();
        if let Some(got) = terms
            .iter()
            .rposition(|c| *c != F128::default())
            .filter(|&i| i > degree)
        {
            return Err(SumcheckError::DegreeBoundExceeded { got, max: degree });
        }
        // The preceding claim determines the linear term, even for degree one.
        self.fields.clear();
        self.fields
            .try_reserve_exact(degree)
            .map_err(|_| SumcheckError::DegreeOverflow { degree })?;
        self.fields.push(terms.first().copied().unwrap_or_default());
        self.fields
            .extend(terms.iter().skip(2).take(degree - 1).copied());
        self.fields.resize(degree, F128::default());
        let event = EventId {
            stage: self.stage,
            message: Message::Round,
            member: 0,
            occurrence: self.round,
            encoding: Encoding::ScheduledRound,
            width: degree,
        };
        self.sends.send(&event, &mut self.fields);
        append_scheduled_round(transcript, &self.fields);
        grind_round::<F128, _>(degree, self.round, nonces, transcript)?;
        self.round += 1;
        Ok(transcript.challenge()?)
    }
}

/// Records a batch for a structured proof. It is clear by type: the stage
/// driver assembles the proof's claim values from the clear claims.
#[derive(Default)]
pub struct ClaimRecorder {
    inner: ClearSumcheckRecorder<F128>,
    layout: ClaimLayout,
    sender: Sender<ClearSends>,
}

impl ClaimRecorder {
    pub fn derived_inputs() -> Self {
        Self::with_layout(ClaimLayout::derived_inputs())
    }

    pub(crate) fn with_layout(layout: ClaimLayout) -> Self {
        Self {
            layout,
            ..Self::default()
        }
    }

    pub fn skip_outputs(mut self, range: Range<usize>) -> Self {
        self.layout = self.layout.skip_outputs(range);
        self
    }
}

impl SumcheckRecorder<F128> for ClaimRecorder {
    type Proof = CompressedSumcheckProof<F128>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
        let layout = &self.layout;
        self.sender.claims(
            Message::Input,
            claims,
            |index| layout.input(index),
            transcript,
            |_| {},
        );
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
        let layout = &self.layout;
        self.sender.claims(
            Message::Output,
            outputs,
            |index| layout.output(index),
            transcript,
            |_| {},
        );
        self.inner.finish(&[], transcript)
    }
}

/// Sends one batch at its transcript calls. Input claims are derived unless
/// selected, and output claims are sent unless the verifier recomputes them.
/// Every sent element passes through `E` before it is written and bound.
pub struct StreamRecorder<'a, E = ClearSends> {
    output: &'a mut Output,
    layout: ClaimLayout,
    sender: Sender<E>,
    nonce: Vec<u64>,
}

impl<'a> StreamRecorder<'a> {
    pub fn new(output: &'a mut Output, label: &'static str) -> Self {
        Self::with_sends(output, label, ClearSends)
    }
}

impl<'a, E: Sends<F128>> StreamRecorder<'a, E> {
    pub fn with_sends(output: &'a mut Output, label: &'static str, sends: E) -> Self {
        Self {
            output,
            layout: ClaimLayout::default(),
            sender: Sender::new(sends, label),
            nonce: Vec::new(),
        }
    }

    pub(crate) fn with_layout(mut self, layout: ClaimLayout) -> Self {
        self.layout = layout;
        self
    }

    pub fn derived_inputs(mut self) -> Self {
        self.layout.wire_only = true;
        self
    }

    pub fn send_inputs(mut self, range: Range<usize>) -> Self {
        self.layout.inputs.push(range);
        self
    }

    pub fn derived_outputs(mut self, range: Range<usize>) -> Self {
        self.layout = self.layout.derived_outputs(range);
        self
    }

    pub fn skip_outputs(mut self, range: Range<usize>) -> Self {
        self.layout.skip.push(range);
        self
    }

    fn write(&mut self, kind: &'static str, field: &F128) {
        let label = self.sender.stage;
        self.output
            .append(label, kind, &field.to_raw().to_le_bytes());
    }

    /// A hosted input the host binds: sent if the layout selects it, else absorbed.
    pub(crate) fn hosted_input(&mut self, index: usize, claim: &mut F128) {
        let binding = match self.layout.input(index) {
            ClaimBinding::Send => ClaimBinding::Send,
            ClaimBinding::Absorb | ClaimBinding::Skip => ClaimBinding::Absorb,
        };
        let event = self.sender.claim_id(Message::Input, index, 1);
        self.sender
            .apply(binding, &event, std::slice::from_mut(claim));
        if binding == ClaimBinding::Send {
            self.write("input", claim);
        }
    }

    /// A hosted input that reuses an earlier claim.
    pub(crate) fn alias_input(&mut self, index: usize) {
        let event = self.sender.claim_id(Message::Input, index, 1);
        self.sender.apply(ClaimBinding::Skip, &event, &mut []);
    }

    /// The prefix exit: the native running claim, then the weighted shares.
    pub(crate) fn send_exit(&mut self, fields: &mut [F128]) {
        let event = self.sender.claim_id(Message::Exit, 0, fields.len());
        self.sender.apply(ClaimBinding::Send, &event, fields);
        for field in fields.iter() {
            self.write("exit", field);
        }
    }
}

impl<E: Sends<F128>> SumcheckRecorder<F128> for StreamRecorder<'_, E> {
    type Proof = CompressedSumcheckProof<F128>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
        let Self {
            output,
            layout,
            sender,
            ..
        } = self;
        let label = sender.stage;
        sender.claims(
            Message::Input,
            claims,
            |index| layout.input(index),
            transcript,
            |field| output.append(label, "input", &field.to_raw().to_le_bytes()),
        );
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
        self.nonce.clear();
        let challenge =
            (self.sender).round(polynomial, degree, encoding, &mut self.nonce, transcript)?;
        let label = self.sender.stage;
        self.output.fields(label, &self.sender.fields);
        if let Some(word) = self.nonce.first() {
            self.output.append(label, "nonce", &word.to_le_bytes());
        }
        Ok(challenge)
    }

    fn finish<T>(
        mut self,
        outputs: &[F128],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        let Self {
            output,
            layout,
            sender,
            ..
        } = &mut self;
        let label = sender.stage;
        sender.claims(
            Message::Output,
            outputs,
            |index| layout.output(index),
            transcript,
            |field| output.append(label, "output", &field.to_raw().to_le_bytes()),
        );
        // The upstream driver requires a recording even when every round has been sent.
        ClearSumcheckRecorder::new().finish(&[], transcript)
    }
}
