pub(super) mod stream;
use crate::advice::{AdviceError, AdviceRegion, AdvisedExecutionBinding, CheckedAdvisedExecution};
use crate::commitment::{BitsCommitmentScheme, BitsGeometry};
use crate::error::BinaryJoltVerifierError;
use crate::proof::{stream::Stream, ExecutionStream};
use crate::stages::link::keccak_port::link::LinkGeometry;
use crate::statement::{check_row_exponent, CheckedInputs};
use crate::transcript::{
    BinaryJoltVerifierTranscript, Object, SessionRole, SessionTranscript, ShapeReplayTranscript,
};
use crate::verifier::zk::{self, ZkSession, NONCE_BYTES};
use crate::whir::WhirVerifierState;
use crate::whir::{params::Schedule, verify::PrivateTrace};
#[cfg(not(target_os = "zkvm"))]
use crate::{
    bitz::{
        plan::{BitzVersion, PrimeSource},
        prime,
    },
    preprocessing::VerifierPreprocessing,
    proof::Header,
    statement::Statement,
};
#[cfg(all(test, feature = "test-utils"))]
use crate::{commitment::BitsWire, whir::WhirBits};
use jolt_field::F128;

fn commitment_geometry<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
) -> Result<usize, BinaryJoltVerifierError> {
    let family = checked.families().has_bigint_classes()
        || checked.families().first_present().is_some()
        || checked.families().integer_placement().is_some();
    let log_rows = if family {
        checked.log_T() + checked.families().placement().log_committed_sheets()
    } else {
        check_row_exponent(checked.log_T(), checked.layout())?
    };
    Ok(log_rows)
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "checked catalogue commitment fixtures")]
pub(crate) fn fixture_trace_commitment<T: SessionTranscript>(
    checked: &CheckedInputs<'_, WhirBits>,
    common: Option<&CheckedAdvisedExecution>,
) -> (T, WhirVerifierState) {
    use crate::whir::{
        params::{ParameterSet, TraceContext},
        wire::WhirCommitment,
    };
    use jolt_field::Zero;

    let log_rows = commitment_geometry(checked).unwrap();
    let parameters = ParameterSet::default();
    let context = TraceContext::for_opening(
        BitsGeometry { log_rows },
        parameters,
        checked.trace_opening(),
    )
    .unwrap();
    let commitment = WhirCommitment {
        parameters,
        root: [0x41; 32],
        samples: vec![F128::zero(); context.into_schedule().commit_samples()],
    };
    let trace = bind_trace(
        checked,
        commitment.transcript_parameter_set(),
        common.map(CheckedAdvisedExecution::binding),
        common,
        Geometry {
            log_rows,
            links: Vec::new(),
        },
        || Ok(commitment),
    )
    .unwrap();
    (trace.transcript, trace.state)
}

/// A bound trace commitment: the transcript after it, the scheme's state and the
/// commitment and Keccak link geometry that the stages read it under.
pub struct TraceCommitment<T, V> {
    transcript: T,
    state: V,
    advice_state: Option<WhirVerifierState>,
    geometry: Geometry,
}

/// The committed trace rows `2^log_rows` and the Keccak port link geometry of a checked input.
struct Geometry {
    log_rows: usize,
    links: Vec<LinkGeometry>,
}

impl Geometry {
    /// Both geometries of `checked`, the link geometry first, as the stages check them.
    fn of<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let links = checked.keccak_link_geometry()?;
        let log_rows = commitment_geometry(checked)?;
        Ok(Self { log_rows, links })
    }
}

impl<T: SessionTranscript, V> TraceCommitment<T, V> {
    /// The trace commitment that a clear execution `body` opens with, bound in its session,
    /// the stream after it and the region of an advised genesis whose advice commitment it binds.
    pub fn read<'w, S: BitsCommitmentScheme<VerifierState = V>>(
        checked: &CheckedInputs<'_, S>,
        body: ExecutionStream<'_, 'w>,
        common: Option<&CheckedAdvisedExecution>,
    ) -> Result<(Self, Stream<'w>, Option<AdviceRegion>), BinaryJoltVerifierError> {
        Self::read_with_links(checked, body, common, checked.keccak_link_geometry()?)
    }

    /// As [`Self::read`], under the Keccak link geometry `links` that the caller holds,
    /// so only the commitment geometry precedes the root.
    pub(super) fn read_with_links<'w, S: BitsCommitmentScheme<VerifierState = V>>(
        checked: &CheckedInputs<'_, S>,
        body: ExecutionStream<'_, 'w>,
        common: Option<&CheckedAdvisedExecution>,
        links: Vec<LinkGeometry>,
    ) -> Result<(Self, Stream<'w>, Option<AdviceRegion>), BinaryJoltVerifierError> {
        let log_rows = commitment_geometry(checked)?;
        let geometry = Geometry { log_rows, links };
        let (set, advice, mut stream) = (body.parameter_set, body.advice, body.stream);
        let trace = bind_trace(checked, set, advice, common, geometry, || {
            #[cfg(any(test, feature = "test-utils"))]
            crate::proof::header_probe::record_scheme_read();
            S::read_stream_commitment(
                &mut stream,
                BitsGeometry { log_rows },
                checked.trace_opening(),
                set,
            )
        })?;
        let genesis = advice.filter(|_| trace.advice_state.is_some());
        let genesis = genesis.map(|advice| advice.identity.region());
        Ok((trace, stream, genesis))
    }

    /// The Keccak link geometry, which the stages borrow while they consume the commitment.
    pub(super) fn take_links(&mut self) -> Vec<LinkGeometry> {
        core::mem::take(&mut self.geometry.links)
    }
}

impl TraceCommitment<BinaryJoltVerifierTranscript<'static>, PrivateTrace> {
    /// The private trace commitment `root || answers` of the Single that the execution
    /// `session` was opened on, bound in that session on the row's private trace schedule.
    pub fn bind<S: BitsCommitmentScheme>(
        session: &ZkSession<'_, '_, S>,
        frame: ([u8; 32], Vec<F128>),
    ) -> Result<Self, BinaryJoltVerifierError> {
        let geometry = Geometry::of(session.checked)?;
        let source = (SessionRole::Single, Object::Trace);
        let (transcript, state) = session.bind(source, frame)?;
        Ok(Self {
            transcript,
            state,
            advice_state: None,
            geometry,
        })
    }
}

impl TraceCommitment<ShapeReplayTranscript, PrivateTrace> {
    /// The commitment that counting binds on `checked`'s private `schedule`: zero root,
    /// answers and nonce in no session, so only its lengths and schedule are checked.
    pub(crate) fn counting<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        schedule: Schedule,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let geometry = Geometry::of(checked)?;
        let answers = vec![F128::default(); schedule.commit_samples()];
        let source = (&[0; NONCE_BYTES], SessionRole::Single, Object::Trace);
        let mut transcript = ShapeReplayTranscript::new();
        let row = zk::row(checked)?;
        let frame = ([0; 32], answers);
        let state = zk::bind_frame(row, schedule, source, frame, &mut transcript)?;
        Ok(Self {
            transcript,
            state,
            advice_state: None,
            geometry,
        })
    }
}

fn bind_trace<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    set: u8,
    advice: Option<AdvisedExecutionBinding<'_>>,
    common: Option<&CheckedAdvisedExecution>,
    geometry: Geometry,
    read: impl FnOnce() -> Result<S::Commitment, BinaryJoltVerifierError>,
) -> Result<TraceCommitment<T, S::VerifierState>, BinaryJoltVerifierError> {
    let preprocessing = checked.preprocessing();
    let mut transcript = crate::bitz::placement::commit_preamble::<S, T>(checked, set)?;
    let advice_state = if let Some(binding) = advice {
        let row = checked
            .admitted_registration()
            .ok_or(AdviceError::Admission)?;
        let single;
        let common = if let Some(common) = common {
            common
        } else {
            single = CheckedAdvisedExecution::new(
                checked,
                row,
                binding.n_max,
                set,
                binding.identity.clone(),
                false,
            )?;
            &single
        };
        common.bind_chunk_with_registration(checked, set, binding, &mut transcript, row)?;
        if checked.role().has_input() {
            None
        } else {
            Some(binding.identity.verifier_state::<T>()?)
        }
    } else {
        None
    };
    let commitment = read()?;
    let state = S::verify_commit(
        preprocessing.scheme(),
        preprocessing.hash_suite(),
        BitsGeometry {
            log_rows: geometry.log_rows,
        },
        checked.trace_opening(),
        &commitment,
        &mut transcript,
    )
    .map_err(|error| BinaryJoltVerifierError::CommitPhase(Box::new(error)))?;
    Ok(TraceCommitment {
        transcript,
        state,
        advice_state,
        geometry,
    })
}

/// Collect the host prime certificate directly from the admitted prefix.
/// The receiving verifier independently checks the entire proof.
#[cfg(not(target_os = "zkvm"))]
pub fn record_stream_prime<S: BitsCommitmentScheme>(
    bytes: &[u8],
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    common: Option<&CheckedAdvisedExecution>,
) -> Result<(), BinaryJoltVerifierError> {
    use crate::advice::AdvicePolicy;
    let (header, checked) = crate::proof::admit(
        bytes,
        preprocessing,
        statement,
        AdvicePolicy::Require,
        common,
    )?;
    record_admitted_prime(&header, &checked, common)
}

#[cfg(not(target_os = "zkvm"))]
pub(super) fn record_admitted_prime<S: BitsCommitmentScheme>(
    header: &Header<'_>,
    checked: &CheckedInputs<'_, S>,
    common: Option<&CheckedAdvisedExecution>,
) -> Result<(), BinaryJoltVerifierError> {
    let (plan, version) = if checked.layout().configuration().xbigint() {
        (checked.bigint_plan(), &BitzVersion::XBIGINT)
    } else if checked.layout().configuration().m() {
        let prepared = checked.prepared_integer()?;
        (prepared.plan(), prepared.version())
    } else {
        return Ok(());
    };
    let Some(plan) = plan else { return Ok(()) };
    if matches!(plan.schedule.prime, PrimeSource::Fixed { .. }) {
        return Ok(());
    }
    let body = header.execution_stream();
    let read =
        TraceCommitment::<BinaryJoltVerifierTranscript<'static>, S::VerifierState>::read_with_links;
    let (mut trace, mut stream, _) = read(checked, body, common, Vec::new())?;
    let _prime = prime::verify_stream(&mut trace.transcript, &plan.schedule, version, &mut stream)?;
    Ok(())
}
