//! The CPU can run any driver. An explicitly supplied backend keeps its
//! existing oracle type and its overrides for schemes that implement the prover.
use super::*;
use crate::commitment::driver::Commitment;
use crate::plane::TraceRef;

pub(crate) struct TraceSource<'a, D: DigitWord> {
    pub trace: TraceRef<'a, D>,
    pub proof: ProofScope,
    pub family: Option<&'a FamilyWitness>,
    pub defer: bool,
}

/// `E` is the sink of every sent element.
pub(crate) trait DriverBackend<S: BitsCommitmentDriver, E: StageSink = ClearSends>:
    Copy
{
    type Backend: ProvingBackend<Sink = E>;
    type Oracle;

    fn backend(&self) -> &Self::Backend;
    fn defer(&self, oracle: Self::Oracle) -> Self::Oracle;

    fn commit<D: DigitWord, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S::Scheme>,
        commit: TraceCommit<'_, S>,
        source: TraceSource<'_, D>,
        transcript: &mut T,
    ) -> Result<(Commitment<S>, Self::Oracle), PcsDispatchError>;

    fn open<T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: Self::Oracle,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Output,
        sends: &mut E,
    ) -> Result<(), PcsDispatchError>;
}

/// Any driver on the CPU with every sent element passed through `E`. The
/// driver writes the trace opening.
impl<S: BitsCommitmentDriver, E: StageSink> DriverBackend<S, E> for SinkBackend<'_, E> {
    type Backend = Self;
    type Oracle = S::TraceState;

    fn backend(&self) -> &Self {
        self
    }

    fn commit<D: DigitWord, T: PreparedTranscript>(
        &self,
        _checked: &CheckedInputs<'_, S::Scheme>,
        commit: TraceCommit<'_, S>,
        source: TraceSource<'_, D>,
        transcript: &mut T,
    ) -> Result<(Commitment<S>, Self::Oracle), PcsDispatchError> {
        let rows = source.trace.plane_view().bits.host().map_err(|error| {
            PcsDispatchError::Scheme(Box::new(BinaryJoltProverError::Prover(error.into())))
        })?;
        let (commitment, state) = S::commit_trace(commit, rows, transcript)?;
        let state = if source.defer {
            S::defer_trace(state)
        } else {
            state
        };
        Ok((commitment, state))
    }

    fn defer(&self, oracle: Self::Oracle) -> Self::Oracle {
        S::defer_trace(oracle)
    }

    fn open<T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: Self::Oracle,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Output,
        _sends: &mut E,
    ) -> Result<(), PcsDispatchError> {
        S::open_linear_trace(setup, oracle, request, transcript, wire)
    }
}

impl<S: BitsCommitmentProver, B: ProvingBackend> DriverBackend<S, B::Sink> for &B {
    type Backend = B;
    type Oracle = B::Oracle<S>;

    fn backend(&self) -> &B {
        self
    }

    fn commit<D: DigitWord, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        commit: TraceCommit<'_, S>,
        source: TraceSource<'_, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, Self::Oracle), PcsDispatchError> {
        self.commit_trace(
            TraceCommitInput {
                checked,
                commit,
                trace: source.trace,
                proof: source.proof,
                family: source.family,
                defer: source.defer,
            },
            transcript,
        )
    }

    fn defer(&self, oracle: Self::Oracle) -> Self::Oracle {
        oracle
    }

    fn open<T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: Self::Oracle,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Output,
        sends: &mut B::Sink,
    ) -> Result<(), PcsDispatchError> {
        self.open_trace(setup, oracle, request, transcript, wire, sends)
    }
}
