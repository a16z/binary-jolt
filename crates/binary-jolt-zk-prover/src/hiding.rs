//! The sink of a zero-knowledge stage proof. It pads each stage send, and
//! after the last one it records the stage rows from the proof's own bytes
//! and proves the residual on the proof's own transcript.

use crate::pads::Padding;
use crate::residual::prove;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::backend::Output;
use binary_jolt_prover::prover::StageSink;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::{BinaryJoltVerifierTranscript, PreparedTranscript};
use binary_jolt_verifier::verifier::{ByteAdmission, Single, VerifyRequest};
use binary_jolt_zk_common::rows::RowError;
use binary_jolt_zk_common::{ClearSends, EventId, Sends, F128};
use binary_jolt_zk_verifier::residual::{record_stages, Grinds};
use binary_jolt_zk_verifier::rows::Plan;
use binary_jolt_zk_verifier::{Opening, ResidualError};
use std::borrow::Cow;

/// Why a hiding proof has no claims for the opening.
#[derive(Debug, thiserror::Error)]
pub enum HidingError {
    #[error(transparent)]
    Row(#[from] RowError),
    #[error("the proof reached no residual")]
    Unconcluded,
}

/// The pads of one proof and what its residual needs.
pub struct Hiding<'p, S: BitsCommitmentScheme> {
    padding: Padding<'p>,
    plan: &'p Plan,
    private: (&'p [F128], &'p [F128]),
    grinds: Grinds,
    statement: (&'p VerifierPreprocessing<S>, &'p Statement),
    opening: Option<Opening>,
}

impl<'p, S: BitsCommitmentScheme> Hiding<'p, S> {
    /// `pads` comes from [`crate::pads`] on `plan`, and `cells` from
    /// [`crate::residual::cells`].
    pub fn new(
        statement: (&'p VerifierPreprocessing<S>, &'p Statement),
        plan: &'p Plan,
        (pads, cells): (&'p [F128], &'p [F128]),
        grinds: Grinds,
    ) -> Self {
        Self {
            padding: Padding::new(plan, pads),
            plan,
            private: (pads, cells),
            grinds,
            statement,
            opening: None,
        }
    }

    /// The claims on the pads and residual cells that the opening must prove,
    /// once every stage send followed the plan and the residual ran.
    pub fn finish(self) -> Result<Opening, HidingError> {
        self.padding.finish()?;
        self.opening.ok_or(HidingError::Unconcluded)
    }

    fn residual<T: PreparedTranscript>(
        &mut self,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), ResidualError> {
        let (preprocessing, statement) = self.statement;
        let stages = VerifyRequest::bytes(
            preprocessing,
            statement,
            wire.bytes(),
            ByteAdmission::Execution,
            Single::default(),
        );
        let record = record_stages::<BinaryJoltVerifierTranscript<'_>, _>;
        let (recorded, ..) = record(stages, self.plan)?;
        let (pads, cells) = self.private;
        // The residual's fields are hidden already, so they go out unchanged.
        let sends = &mut ClearSends;
        let (proof, opening) = prove(&recorded, pads, cells, &self.grinds, transcript, sends)?;
        wire.send("binary-residual", &proof.to_bytes(&recorded, &self.grinds)?);
        self.opening = Some(opening);
        Ok(())
    }
}

impl<S: BitsCommitmentScheme> Sends<F128> for Hiding<'_, S> {
    fn send<'f>(&mut self, event: &EventId<'_>, fields: &'f [F128]) -> Cow<'f, [F128]> {
        self.padding.send(event, fields)
    }
    fn absorb(&mut self, event: &EventId<'_>) {
        self.padding.absorb(event);
    }
    fn skip(&mut self, event: &EventId<'_>) {
        self.padding.skip(event);
    }
}

impl<S: BitsCommitmentScheme> StageSink for Hiding<'_, S> {
    fn conclude<T: PreparedTranscript>(
        &mut self,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), BinaryJoltProverError> {
        let failed = |error| BinaryJoltProverError::Sink(Box::new(error));
        self.residual(transcript, wire).map_err(failed)
    }
}
