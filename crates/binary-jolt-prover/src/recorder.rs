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
use jolt_verifier::VerifierError;
use std::borrow::Cow;
use std::ops::Range;

/// The default binds every claim. An audited stage can restrict input
/// absorbs to the wire ranges and exclude already bound output cells.
#[derive(Default)]
pub struct ClaimLayout {
    inputs: Vec<Range<usize>>,
    wire_only: bool,
    derived: Vec<Range<usize>>,
    skip: Vec<Range<usize>>,
    /// Increasing positions, in canonical output order, of the native
    /// openings bound through another member; the output claims omit them.
    aliases: Vec<usize>,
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

    /// A hosted input the host binds is sent if selected and absorbed otherwise.
    fn hosted_input(&self, index: usize) -> ClaimBinding {
        match self.input(index) {
            ClaimBinding::Send => ClaimBinding::Send,
            ClaimBinding::Absorb | ClaimBinding::Skip => ClaimBinding::Absorb,
        }
    }
}

/// Maximal runs of consecutive claims with one binding, in claim order.
pub(crate) fn runs(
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

/// A batch's claim events through `E`.
#[derive(Default)]
struct Sender<E> {
    sends: E,
    stage: &'static str,
}

impl<E: Sends<F128>> Sender<E> {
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

    /// Binds `claims` in order, one event per run of equal bindings. The
    /// `aliases` of a [`ClaimLayout`] take their canonical places as skips,
    /// and `binding` indexes `claims`. `write` receives each sent field.
    fn claims<T: Transcript>(
        &mut self,
        message: Message,
        claims: &[F128],
        aliases: &[usize],
        binding: impl Fn(usize) -> ClaimBinding,
        transcript: &mut T,
        mut write: impl FnMut(&F128),
    ) {
        let index = |position: usize| position - aliases.partition_point(|&at| at < position);
        let binding = |position: usize| {
            if aliases.binary_search(&position).is_ok() {
                ClaimBinding::Skip
            } else {
                binding(index(position))
            }
        };
        for (binding, range) in runs(claims.len() + aliases.len(), binding) {
            let event = self.claim_id(message, range.start, range.len());
            let start = index(range.start);
            let clear = claims.get(start..start + range.len()).unwrap_or_default();
            match binding {
                ClaimBinding::Send => {
                    for field in self.sends.send(&event, clear).iter() {
                        write(field);
                        transcript.append(field);
                    }
                }
                ClaimBinding::Absorb => {
                    self.sends.absorb(&event);
                    for claim in clear {
                        transcript.append(claim);
                    }
                }
                ClaimBinding::Skip => self.sends.skip(&event),
            }
        }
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
        let binding = |index| layout.input(index);
        (self.sender).claims(Message::Input, claims, &[], binding, transcript, |_| {});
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
        let binding = |index| layout.output(index);
        let aliases = &layout.aliases;
        (self.sender).claims(
            Message::Output,
            outputs,
            aliases,
            binding,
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
    coefficients: Vec<F128>,
    nonce: Vec<u64>,
    round: usize,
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
            sender: Sender {
                sends,
                stage: label,
            },
            coefficients: Vec::new(),
            nonce: Vec::new(),
            round: 0,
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

    pub(crate) fn hosted_binding(&self, index: usize) -> ClaimBinding {
        self.layout.hosted_input(index)
    }

    /// The hosted inputs from batch index `index` that one step sends.
    pub(crate) fn send_inputs_at<'f>(
        &mut self,
        index: usize,
        fields: &'f [F128],
    ) -> Cow<'f, [F128]> {
        self.send_at(Message::Input, index, "input", fields)
    }

    /// Hosted inputs the host binds without sending.
    pub(crate) fn absorb_inputs_at(&mut self, index: usize, width: usize) {
        let event = self.sender.claim_id(Message::Input, index, width);
        self.sender.sends.absorb(&event);
    }

    /// Hosted inputs that reuse earlier claims.
    pub(crate) fn alias_inputs_at(&mut self, index: usize, width: usize) {
        let event = self.sender.claim_id(Message::Input, index, width);
        self.sender.sends.skip(&event);
    }

    /// The prefix exit: the native running claim, then the weighted shares.
    pub(crate) fn send_exit<'f>(&mut self, fields: &'f [F128]) -> Cow<'f, [F128]> {
        self.send_at(Message::Exit, 0, "exit", fields)
    }

    pub(crate) fn alias_outputs(&mut self, positions: Vec<usize>) {
        self.layout.aliases = positions;
    }

    fn send_at<'f>(
        &mut self,
        message: Message,
        member: usize,
        kind: &'static str,
        fields: &'f [F128],
    ) -> Cow<'f, [F128]> {
        let event = self.sender.claim_id(message, member, fields.len());
        let sent = self.sender.sends.send(&event, fields);
        for field in sent.iter() {
            (self.output).append(self.sender.stage, kind, &field.to_raw().to_le_bytes());
        }
        sent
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
            &[],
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
        let label = self.sender.stage;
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
        let event = EventId {
            stage: label,
            message: Message::Round,
            member: 0,
            occurrence: self.round,
            encoding: Encoding::ScheduledRound,
            width: degree,
        };
        let sent = self.sender.sends.send(&event, &self.coefficients);
        self.output.fields(label, &sent);
        append_scheduled_round(transcript, &sent);

        self.nonce.clear();
        grind_round::<F128, _>(degree, self.round, &mut self.nonce, transcript)?;
        if let Some(word) = self.nonce.first() {
            self.output.append(label, "nonce", &word.to_le_bytes());
        }
        self.round += 1;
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
            &layout.aliases,
            |index| layout.output(index),
            transcript,
            |field| output.append(label, "output", &field.to_raw().to_le_bytes()),
        );
        // The upstream driver requires a recording even when every round has been sent.
        ClearSumcheckRecorder::new().finish(&[], transcript)
    }
}
