//! Full-proof adapters for explicitly selected WHIR test schedules.

pub use super::body::close::{MaskedTail, Transition};
use super::body::{Entry, MaskSite, Walk};
use super::{join::CommittedEvidence, WhirBits, WhirStaticState, WhirVerifierState};
use crate::admission::{wire_bound::BackendWireBound, AdmissionError};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::GrindBits;
use crate::hash_suite::HashSuite;
use crate::proof::stream::Stream;
use crate::{
    commitment::{
        BitsCommitmentScheme, BitsGeometry, BitsOpening, CommittedInput, OpeningRequest,
        StaticGeometry, StaticOpening,
    },
    whir::{
        claim_batch::ClaimBatch,
        error::{WhirError, WhirPart},
        fold::RoundRecord,
        join::{CommittedOpeningProof, JoinContext},
        join_schedule::Selection,
        mask::level_claim,
        merkle::MerkleScratch,
        params::{Level, ParameterSet, Schedule, TraceContext, TraceOpening},
        wire::{validate_rounds, StaticOpeningProof, WhirCommitment, WhirOpeningProof},
    },
};
use binary_jolt_arith::Configuration;
use jolt_field::{Zero, F128};
use jolt_transcript::FieldTranscript;

/// Selects the best admitted join (`JOIN = true`) or two-recursion fallback
/// (`JOIN = false`) through the ordinary proof entry points and envelope.
/// This adapter has no production soundness claim; [`WhirBits`] retains the
/// public geometry selector.
pub struct SelectedWhirBits<const JOIN: bool, const LOW_GRIND: bool = false>;

fn grinding_cap() -> Result<GrindBits, WhirError> {
    GrindBits::new(4).ok_or(WhirError::InvalidSchedule { level: 0 })
}

impl<const JOIN: bool, const LOW_GRIND: bool> SelectedWhirBits<JOIN, LOW_GRIND> {
    /// Selects the proof format and schedules for this fixture.
    pub fn selection(
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        parameters: ParameterSet,
    ) -> Result<Selection, WhirError> {
        if LOW_GRIND {
            return match Selection::new(geometry, static_geometry, parameters)? {
                Selection::Join(schedule) => {
                    Ok(Selection::Join(schedule.with_grinding_cap(grinding_cap()?)))
                }
                Selection::TwoRecursions => Ok(Selection::TwoRecursions),
            };
        }
        if JOIN {
            Selection::force_join(geometry, static_geometry, parameters)?
                .map(Selection::Join)
                .ok_or(WhirError::JoinFormatMismatch)
        } else {
            Ok(Selection::TwoRecursions)
        }
    }

    /// Caps the trace schedule without changing the encoding or commit samples.
    pub fn trace_schedule(
        geometry: BitsGeometry,
        parameters: ParameterSet,
        opening: TraceOpening,
    ) -> Result<Schedule, WhirError> {
        // Explicit schedules use the unprefixed commitment encoding.
        if parameters != ParameterSet::UNPREFIXED {
            return Err(WhirError::UnsupportedParameterSet {
                id: parameters.id(),
            });
        }
        Ok(TraceContext::for_opening(geometry, parameters, opening)?
            .into_schedule()
            .with_grinding_cap(grinding_cap()?))
    }

    pub fn static_schedule(geometry: StaticGeometry) -> Result<Schedule, WhirError> {
        Ok(Schedule::static_opening(geometry)?.with_grinding_cap(grinding_cap()?))
    }

    fn verify_selected<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        static_state: &WhirStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        evidence: CommittedEvidence<'_, '_>,
        session: (&mut T, &mut MerkleScratch),
    ) -> Result<(), WhirError> {
        let selection = Self::selection(
            state.geometry,
            static_state.geometry,
            state.context.parameters(),
        )?;
        let schedule = if LOW_GRIND {
            Self::static_schedule(static_state.geometry)?
        } else {
            Schedule::static_opening(static_state.geometry)?
        };
        WhirBits::committed_with_selection(
            state,
            static_state,
            opening,
            statics,
            evidence,
            (schedule, selection, None),
            session,
        )
    }
}

impl<const JOIN: bool, const LOW_GRIND: bool> BitsCommitmentScheme
    for SelectedWhirBits<JOIN, LOW_GRIND>
{
    type VerifierSetup = ();
    type Commitment = WhirCommitment;
    type VerifierState = WhirVerifierState;
    type OpeningProof = WhirOpeningProof;
    type Error = WhirError;
    type StaticKey = WhirCommitment;
    type StaticState = WhirStaticState;
    type StaticOpeningProof = StaticOpeningProof;
    type CommittedOpeningProof = CommittedOpeningProof;

    const BACKEND_ID: Option<u16> = WhirBits::BACKEND_ID;

    fn read_stream_commitment(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
        opening: TraceOpening,
        parameter_set: u8,
    ) -> Result<Self::Commitment, BinaryJoltVerifierError> {
        WhirBits::read_stream_commitment(stream, geometry, opening, parameter_set)
    }

    fn verify_trace_stream<T: FieldTranscript<F128>>(
        (): &(),
        state: WhirVerifierState,
        static_state: Option<&WhirStaticState>,
        request: &OpeningRequest<'_>,
        stream: &mut Stream<'_>,
        (transcript, scratch): (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        match (static_state, &request.statics) {
            (None, None) => {
                WhirBits::verify_opening_stream(state, &request.trace, stream, transcript, scratch)
            }
            (Some(key), Some(statics)) => Self::verify_selected(
                state,
                key,
                &request.trace,
                statics,
                CommittedEvidence::Stream(stream),
                (transcript, scratch),
            )
            .map_err(WhirError::into_verifier),
            _ => Err(BinaryJoltVerifierError::ProofShape(
                ProofDecodeError::ProofShape,
            )),
        }
    }

    fn planned_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        commitment: &WhirCommitment,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        if LOW_GRIND {
            WhirBits::planned_backend_bound(geometry, statics, configuration, commitment)
        } else {
            Ok(None)
        }
    }

    fn trace_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        parameter_set: u8,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        let Some(static_geometry) = statics.filter(|_| !LOW_GRIND) else {
            return WhirBits::trace_backend_bound(geometry, statics, configuration, parameter_set);
        };
        // The forced format changes the opening, but the trace commitment
        // still uses the source schedule selected by the ordinary backend.
        let parameters =
            ParameterSet::trace(parameter_set).map_err(|_| ProofDecodeError::Scheme)?;
        let context = JoinContext {
            geometry,
            static_geometry,
            parameters,
        };
        let (_, trace) = Selection::committed(context).map_err(|_| ProofDecodeError::Scheme)?;
        let selection = Self::selection(geometry, static_geometry, parameters)
            .map_err(|_| ProofDecodeError::Scheme)?;
        let bound = BackendWireBound::committed_selected(context, selection, trace)
            .map_err(AdmissionError::from)?;
        Ok(Some(bound))
    }

    fn preparse_planned_backend(
        commitment: &[u8],
        opening: &[u8],
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        configuration: Configuration,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        if LOW_GRIND {
            WhirBits::preparse_planned_backend(
                commitment,
                opening,
                geometry,
                trace_opening,
                configuration,
            )
        } else {
            Ok(None)
        }
    }

    fn write_committed_opening(
        proof: &CommittedOpeningProof,
        out: &mut Vec<u8>,
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &WhirCommitment,
    ) -> Result<(), WhirError> {
        // Capped nonces fit the canonical bounds and have the same LEB128 encoding.
        if LOW_GRIND {
            return WhirBits::write_committed_opening(
                proof,
                out,
                geometry,
                static_geometry,
                configuration,
                commitment,
            );
        }
        let context = JoinContext {
            geometry,
            static_geometry,
            parameters: commitment.parameters,
        };
        proof.write_with_selection(
            out,
            context,
            configuration,
            &Self::selection(geometry, static_geometry, commitment.parameters)?,
        )
    }

    fn read_committed_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &WhirCommitment,
    ) -> Option<CommittedOpeningProof> {
        if LOW_GRIND {
            return WhirBits::read_committed_opening(
                bytes,
                geometry,
                static_geometry,
                configuration,
                commitment,
            );
        }
        let context = JoinContext {
            geometry,
            static_geometry,
            parameters: commitment.parameters,
        };
        CommittedOpeningProof::read_with_selection(
            bytes,
            context,
            configuration,
            &Self::selection(geometry, static_geometry, commitment.parameters).ok()?,
        )
    }

    fn verify_committed_opening<T: FieldTranscript<F128>>(
        (): &(),
        state: WhirVerifierState,
        static_state: &WhirStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
    ) -> Option<Result<(), WhirError>> {
        let CommittedInput::Owned(proof) = proof else {
            return None;
        };
        Some(Self::verify_selected(
            state,
            static_state,
            opening,
            statics,
            CommittedEvidence::Owned(proof),
            (transcript, &mut MerkleScratch::default()),
        ))
    }

    fn read_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &WhirCommitment,
    ) -> Option<WhirOpeningProof> {
        WhirBits::read_opening(bytes, geometry, opening, commitment)
    }

    fn read_commitment(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
    ) -> Option<WhirCommitment> {
        WhirBits::read_commitment(bytes, geometry, opening)
    }

    fn verify_commit<T: FieldTranscript<F128>>(
        setup: &(),
        suite: HashSuite,
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirVerifierState, WhirError> {
        if LOW_GRIND {
            let schedule = Self::trace_schedule(geometry, commitment.parameters, opening)?;
            WhirBits::verify_commit_with_schedule_in(
                suite, geometry, schedule, commitment, transcript,
            )
        } else {
            WhirBits::verify_commit(setup, suite, geometry, opening, commitment, transcript)
        }
    }

    fn verify_static_commit<T: FieldTranscript<F128>>(
        setup: &(),
        suite: HashSuite,
        geometry: StaticGeometry,
        key: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirStaticState, WhirError> {
        WhirBits::verify_static_commit(setup, suite, geometry, key, transcript)
    }

    fn verify_opening<T: FieldTranscript<F128>>(
        setup: &(),
        state: WhirVerifierState,
        opening: &BitsOpening<'_>,
        proof: &WhirOpeningProof,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        WhirBits::verify_opening(setup, state, opening, proof, transcript)
    }
}

/// The claim after level 0's private entry from `sigma` with mask claim
/// `mask` and entry nonce `nonce`, then its fold rounds over `records`, which
/// have no grind. Every opening entrance refuses private lanes, so prover
/// conformance tests reach the entry here.
pub fn private_entry_claim<T: FieldTranscript<F128>>(
    state: &WhirVerifierState,
    transcript: &mut T,
    sigma: F128,
    entry: (F128, Option<u32>),
    records: &[RoundRecord],
) -> Result<F128, WhirError> {
    Ok(private_walk(state, transcript, sigma, entry, records)?.sigma)
}

/// A later private level's evidence: its predecessor's transition, then its
/// mask claim, batch nonce and fold records, which have no grind.
pub struct LaterLevel<'a> {
    pub transition: Transition<'a>,
    pub mask: F128,
    pub nonce: Option<u32>,
    pub records: &'a [RoundRecord],
}

/// [`private_entry_claim`]'s walk of a private schedule over level 0's exact
/// fold `records` and each `later` level, then its masked close over `tail`
/// with `bridge` as the main weight.
pub fn private_close<T: FieldTranscript<F128>>(
    state: &WhirVerifierState,
    transcript: &mut T,
    (sigma, entry): (F128, (F128, Option<u32>)),
    records: &[RoundRecord],
    later: Vec<LaterLevel<'_>>,
    tail: MaskedTail<'_>,
    bridge: impl FnOnce(&[F128]) -> Result<F128, WhirError>,
) -> Result<(), WhirError> {
    let schedule = state.context.schedule();
    let levels = schedule.levels().len();
    WhirCommitment::check_length(WhirPart::Levels, levels, later.len() + 1)?;
    validate_rounds(level(schedule, 0)?, records)?;
    let mut walk = private_walk(state, transcript, sigma, entry, records)?;
    for (i, later) in (1..).zip(later) {
        let level = level(schedule, i)?;
        validate_rounds(level, later.records)?;
        walk.transition(transcript, schedule, i - 1, later.transition)?;
        walk.enter(transcript, schedule, i, Some(later.mask), later.nonce)?;
        let nonces = vec![None; later.records.len()];
        walk.fold(transcript, level, i, later.records, &nonces)?;
    }
    walk.close_masked(transcript, schedule, tail, bridge)
}

fn private_walk<T: FieldTranscript<F128>>(
    state: &WhirVerifierState,
    transcript: &mut T,
    sigma: F128,
    (mask, nonce): (F128, Option<u32>),
    records: &[RoundRecord],
) -> Result<Walk, WhirError> {
    let schedule = state.context.schedule();
    let mask = level_claim(schedule.masked(), 0, Some(mask))?.map(|claim| MaskSite {
        claim,
        bits: schedule.entry_grind_bits(),
        nonce,
    });
    let entry = Entry::draw(state, transcript, mask)?;
    let mut walk = Walk::new(state, schedule, entry, sigma)?;
    let nonces = vec![None; records.len()];
    walk.fold(transcript, level(schedule, 0)?, 0, records, &nonces)?;
    Ok(walk)
}

fn level(schedule: &Schedule, i: usize) -> Result<&Level, WhirError> {
    let level = schedule.levels().get(i);
    level.ok_or(WhirError::InvalidSchedule { level: i })
}

/// The claim after level `i` of a private schedule enters from `sigma` with
/// mask claim `mask` and batch nonce `nonce`, over a deferred batch of one
/// query claim and one sample answer, so that it moves by
/// `λ·query + γ·sample + ε·μ`.
pub fn private_level_claim<T: FieldTranscript<F128>>(
    state: &WhirVerifierState,
    transcript: &mut T,
    i: usize,
    sigma: F128,
    (mask, nonce): (F128, Option<u32>),
    (query, sample): (F128, F128),
) -> Result<F128, WhirError> {
    let schedule = state.context.schedule();
    let mut walk = Walk::new(state, schedule, Entry::default(), sigma)?;
    walk.pending = Some(ClaimBatch {
        offset: 0,
        c: 0,
        domain: schedule.domain(),
        positions: vec![0],
        values: vec![query],
        samples: vec![(F128::zero(), sample)],
        pads: None,
    });
    walk.enter(transcript, schedule, i, Some(mask), nonce)?;
    Ok(walk.sigma)
}
