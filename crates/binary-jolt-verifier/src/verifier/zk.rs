//! The sessions and commitment frames of a kind-8 Single. Only checked inputs
//! open a session ([`ZkSession::open`]), and a frame binds only in the session
//! of its own role, so no other crate builds a session or a bound commitment
//! from raw parts.

mod identity;
mod instance;

pub use identity::{Identity, Roots};
pub use instance::{push_raw, push_words, Inputs, RunChunk};

use crate::admission::descriptor::{ContinuationScope, DomainError, RegistrationDescriptor};
use crate::advice::AdviceRegion;
use crate::commitment::BitsCommitmentScheme;
use crate::error::BinaryJoltVerifierError;
use crate::statement::CheckedInputs;
use crate::transcript::{
    tag, BinaryJoltVerifierTranscript, Object, Session, SessionRole, SessionTranscript,
};
use crate::whir::error::WhirError;
use crate::whir::merkle::TreeTag;
use crate::whir::params::{ParameterSet, Schedule};
use crate::whir::verify::PrivateTrace;
use crate::whir::wire::WhirCommitment;
use jolt_field::F128;

/// The bytes of a session nonce.
pub const NONCE_BYTES: usize = 16;

/// The advised fields: the horizon, the carried execution digest, the advice
/// region of the layout's capacity, and the advice identity `I(advice)`.
pub struct AdvisedHeader<'a> {
    pub horizon: u32,
    pub execution_digest: &'a [u8; 32],
    pub region: AdviceRegion,
    pub nonce: &'a [u8; NONCE_BYTES],
    pub root: &'a [u8; 32],
    pub answers: &'a [u8],
}

/// The role of a kind-8 session, with what its instance takes beyond the checked inputs.
#[derive(Clone, Copy)]
pub enum ZkRole<'a> {
    /// The execution session: the proof nonce and, exactly on an advised row, the
    /// advised fields, whose execution digest must be the recomputed `E`.
    Single(&'a [u8; NONCE_BYTES], Option<&'a AdvisedHeader<'a>>),
    /// The session of an advised row's advice commitment, with the advice nonce.
    AdviceCommit(&'a [u8; NONCE_BYTES]),
}

/// A kind-8 session that [`ZkSession::open`] derives from checked inputs, with those
/// inputs, its role and nonce.
pub struct ZkSession<'c, 'p, S: BitsCommitmentScheme> {
    pub(super) checked: &'c CheckedInputs<'p, S>,
    session: Session,
    role: SessionRole,
    nonce: [u8; NONCE_BYTES],
}

impl<'c, 'p, S: BitsCommitmentScheme> ZkSession<'c, 'p, S> {
    /// The session of `role` in the Single that `checked` admits: the row fixes its ID,
    /// and `checked` with the nonce and any advised fields fixes its instance.
    pub fn open(
        checked: &'c CheckedInputs<'p, S>,
        role: ZkRole<'_>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let row = row(checked)?;
        let (role, nonce, instance) = match role {
            ZkRole::Single(nonce, advised) => {
                let inputs = Inputs::checked(checked, nonce, advised)?;
                (SessionRole::Single, nonce, inputs.instance()?)
            }
            ZkRole::AdviceCommit(nonce) => {
                let instance = instance::advice(checked, row, nonce)?;
                (SessionRole::AdviceCommit, nonce, instance)
            }
        };
        let session = Session::zk(row, role, instance)?;
        Ok(Self {
            checked,
            session,
            role,
            nonce: *nonce,
        })
    }

    /// The session, which a prover's transcript starts from.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// The source state of the advice commitment `root || answers`, bound in this
    /// advice session on the advice source schedule.
    pub fn bind_advice(
        &self,
        frame: ([u8; 32], Vec<F128>),
    ) -> Result<PrivateTrace, BinaryJoltVerifierError> {
        let source = (SessionRole::AdviceCommit, Object::Advice);
        Ok(self.bind(source, frame)?.1)
    }

    /// Binds `frame` as the first tree of `object` that this session creates, once it
    /// is the session of `role`, in the verifier transcript that absorbs the session.
    /// The checked shape fixes the schedule: the private trace schedule of the row at
    /// `log_T` and the committed sheets, or its advice source.
    pub(super) fn bind(
        &self,
        (role, object): (SessionRole, Object),
        frame: ([u8; 32], Vec<F128>),
    ) -> Result<(BinaryJoltVerifierTranscript<'static>, PrivateTrace), BinaryJoltVerifierError>
    {
        let row = row(self.checked)?;
        if self.role != role {
            return Err(DomainError::Context("session").into());
        }
        let sheets = self.checked.families().placement().log_committed_sheets();
        let sheets = u32::try_from(sheets).map_err(|_| DomainError::Context("sheets"))?;
        let t = self.checked.trace_exponent().get().into();
        let opening = |error: WhirError| BinaryJoltVerifierError::Opening(Box::new(error));
        let mut schedule = row.private_trace_schedule(t, sheets).map_err(opening)?;
        if role == SessionRole::AdviceCommit {
            schedule = schedule
                .private_source(Schedule::ADVICE_MU)
                .map_err(opening)?;
        }
        let mut transcript = BinaryJoltVerifierTranscript::from_session(&self.session);
        let source = (&self.nonce, role, object);
        let state = bind_frame(row, schedule, source, frame, &mut transcript)?;
        Ok((transcript, state))
    }
}

/// The execution digest `E` that the `advised` fields of the Single that `checked`
/// admits must carry, whatever digest they carry.
pub fn execution_digest<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    nonce: &[u8; NONCE_BYTES],
    advised: &AdvisedHeader<'_>,
) -> Result<[u8; 32], BinaryJoltVerifierError> {
    let inputs = Inputs::checked(checked, nonce, Some(advised))?;
    let (advised, set) = inputs.advice.ok_or(DomainError::Context("advice frame"))?;
    Ok(inputs.common_digest(advised, set)?)
}

/// Whether a kind-8 Single of `row` carries advice.
pub fn advised(row: &RegistrationDescriptor) -> bool {
    row.fields().continuation_scope == ContinuationScope::SingleAdvised
}

/// The row that admitted `checked`.
pub(super) fn row<'c, S: BitsCommitmentScheme>(
    checked: &'c CheckedInputs<'_, S>,
) -> Result<&'c RegistrationDescriptor, DomainError> {
    checked
        .admitted_registration()
        .ok_or(DomainError::NotAdmitted)
}

/// The leaf tag `Tag(leaf) || nonce || W(role, side, object, c, level)` of a
/// tree that the session with `nonce` creates as its commitment `c`.
pub fn tree_tag(nonce: &[u8; NONCE_BYTES], [role, side, object, c, level]: [u64; 5]) -> TreeTag {
    let bytes = [&tag("leaf")[..], nonce].concat();
    let (lanes, _) = bytes.as_chunks::<8>();
    let lanes = lanes.iter().map(|lane| u64::from_le_bytes(*lane));
    let mut out = [0; 11];
    let words = lanes.chain([role, side, object, c, level]);
    out.iter_mut()
        .zip(words)
        .for_each(|(out, word)| *out = word);
    TreeTag(out)
}

/// The tags of the `levels` trees of a source of `object` whose root is the commitment
/// `root` of the session of `role` with `nonce`: level `ℓ` is its commitment `root + ℓ`.
pub fn source_tags(
    (nonce, role, object): (&[u8; NONCE_BYTES], SessionRole, Object),
    root: u64,
    levels: usize,
) -> Vec<TreeTag> {
    let (role, object) = (role.code(), object.code());
    let levels = 0..levels as u64;
    levels
        .map(|l| tree_tag(nonce, [role, 0, object, root + l, l]))
        .collect()
}

/// Binds the private commitment `root || answers` of `row` on its private
/// `schedule`: `W(set)` in place of the wire prefix, then the root, the sample
/// draws and the answers (`specs/zk-formats.md`, "Standalone commitment C").
/// The tree of `object` is the first that the session of `role` with `nonce`
/// creates, and its level `ℓ` is the session's commitment `ℓ`.
pub(super) fn bind_frame<T: SessionTranscript>(
    row: &RegistrationDescriptor,
    schedule: Schedule,
    source: (&[u8; NONCE_BYTES], SessionRole, Object),
    (root, samples): ([u8; 32], Vec<F128>),
    transcript: &mut T,
) -> Result<PrivateTrace, BinaryJoltVerifierError> {
    let tags = source_tags(source, 0, schedule.levels().len());
    transcript.append(&u64::from(row.fields().parameter_set));
    let commitment = WhirCommitment {
        parameters: ParameterSet::UNPREFIXED,
        root,
        samples,
    };
    PrivateTrace::commit(row.hash_suite(), schedule, tags, &commitment, transcript)
        .map_err(|error| BinaryJoltVerifierError::CommitPhase(Box::new(error)))
}
