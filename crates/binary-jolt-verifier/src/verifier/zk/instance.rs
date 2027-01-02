//! The execution instance `proof_nonce || W(8,role) || S || W(c) || Q || cuts || native_R || V
//! || integer_R || B || Ablock`. `Q` and `cuts` are empty on a Single, and `Ablock` is present
//! only when advised, as on every chunk.

use super::identity::{Identity, Roots};
use super::{AdvisedHeader, NONCE_BYTES};
use crate::admission::descriptor::{DomainError, RegistrationDescriptor};
use crate::advice::{AdviceError, AdviceRegion, AdvisedExecutionError};
use crate::bitz::plan::BitzVersion;
use crate::commitment::BitsCommitmentScheme;
use crate::error::BinaryJoltVerifierError;
use crate::format::ProofKind;
use crate::hash_suite::HashSuite;
use crate::key::zk_key_convention;
use crate::statement::{CheckedInputs, Statement};
use crate::transcript::{Digest256, Integers128, PayloadBuffer, PayloadError, SessionRole, Word};
use crate::whir::params::OOD_SAMPLES;
use binary_jolt_arith::family::capacity::{RecordType, Reservation, Reservations};
use binary_jolt_arith::family::planner::PLACEMENT_RULE_VERSION;
use binary_jolt_arith::Configuration;
use std::borrow::Cow;

/// The bytes of the [`OOD_SAMPLES`] answers of an advice commitment frame.
const ADVICE_ANSWERS: usize = OOD_SAMPLES * 16;

/// The public inputs of one execution instance.
pub struct Inputs<'a> {
    pub nonce: &'a [u8; NONCE_BYTES],
    /// `log_T, log_K_bytecode, log_K_ram, lowest_address, entry_pc`.
    pub dimensions: [u64; 5],
    pub statement: &'a Statement,
    pub program: &'a [u8; 32],
    pub registration: [u8; 32],
    pub configuration: Configuration,
    pub suite: HashSuite,
    pub reservations: Cow<'a, Reservations>,
    /// The guest advice convention `c` of the row ([`zk_key_convention`]).
    pub convention: u64,
    /// The advised header and the component set of its commitment.
    pub advice: Option<(&'a AdvisedHeader<'a>, u8)>,
    /// The chunk of a flat run, or `None` on a Single.
    pub chunk: Option<&'a dyn RunChunk>,
}

/// The chunk of a flat run, whose instance carries the run fields after `W(c)`.
pub trait RunChunk {
    /// The chunk's role, or `None` unless the run and its cuts fit the advised `horizon`.
    fn role(&self, horizon: u32) -> Option<SessionRole>;
    /// `Q` and the chunk count `N`.
    fn run(&self) -> (Vec<u64>, u32);
    /// `Q || W(j, N) || E || cuts` at the RAM exponent `log_ram`, with cut roots spaced by `roots`.
    fn push(
        &self,
        out: &mut PayloadBuffer,
        e: &[u8; 32],
        log_ram: u64,
        roots: &mut Roots,
    ) -> Result<(), PayloadError>;
}

impl<'a> Inputs<'a> {
    /// The inputs of the Single that `checked` admits with proof `nonce` and, exactly when
    /// its row is advised, the `advised` fields: a horizon that the row admits, the region of
    /// the layout's advice capacity, and a frame that commits at the row's set with
    /// [`OOD_SAMPLES`] answers.
    pub fn checked<S: BitsCommitmentScheme>(
        checked: &'a CheckedInputs<'_, S>,
        nonce: &'a [u8; NONCE_BYTES],
        advised: Option<&'a AdvisedHeader<'a>>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let row = super::row(checked)?;
        let answers = advised.map(|advised| advised.answers.len());
        if answers != super::advised(row).then_some(ADVICE_ANSWERS) {
            return Err(DomainError::Context("advice frame").into());
        }
        if let Some(advised) = advised {
            row.validate_horizon(advised.horizon)?;
            let layout = &checked.statement().device.memory_layout;
            if advised.region != AdviceRegion::new(layout, layout.max_untrusted_advice_size)? {
                return Err(AdviceError::Region.into());
            }
        }
        let advice = advised.map(|advised| Ok::<_, DomainError>((advised, set(row)?)));
        let program = checked.preprocessing().program();
        let metadata = program.metadata();
        Ok(Self {
            nonce,
            dimensions: [
                u64::from(checked.trace_exponent().get()),
                metadata.geometry.log_K_bytecode() as u64,
                checked.log_K_ram() as u64,
                metadata.lowest_address,
                metadata.entry_pc,
            ],
            statement: checked.statement(),
            program: program.binding_digest(),
            registration: row.digest().0,
            configuration: row.fields().configuration,
            suite: row.hash_suite(),
            reservations: Cow::Owned(checked.declared_capacities()?),
            convention: zk_key_convention(row).into(),
            advice: advice.transpose()?,
            chunk: None,
        })
    }

    /// The instance, after checking that an advised header carries the recomputed `E` and
    /// that a chunk is advised, within the horizon and between its own cuts.
    pub fn instance(&self) -> Result<PayloadBuffer, BinaryJoltVerifierError> {
        let mut out = PayloadBuffer::new();
        let mut roots = Roots::default();
        let role = match (self.chunk, self.advice) {
            (None, _) => Some(SessionRole::Single),
            (Some(chunk), Some((advised, _))) => chunk.role(advised.horizon),
            (Some(_), None) => None,
        };
        let role = role.ok_or(AdvisedExecutionError::Cap)?;
        push_raw(&mut out, self.nonce)?;
        push_words(&mut out, &[ProofKind::ZkExecution as u64, role.code()])?;
        out.push_statement(self.dimensions, &self.statement.device, self.program)?;
        push_words(&mut out, &[self.convention])?;
        let mut digest = None;
        if let (Some(chunk), Some((advised, set))) = (self.chunk, self.advice) {
            let e = digest.insert(self.checked_digest(advised, set)?);
            let [_, _, log_ram, ..] = self.dimensions;
            chunk.push(&mut out, e, log_ram, &mut roots)?;
        }
        let integer = self.configuration.m() || self.configuration.xbigint();
        let r = Digest256(self.registration);
        if !integer {
            out.push(&r);
        }
        out.push_records(&self.reservations)?;
        if integer {
            out.push(&r);
        }
        self.push_model(&mut out)?;
        if let Some((advised, set)) = self.advice {
            let digest = digest.map_or_else(|| self.checked_digest(advised, set), Ok)?;
            out.push(&Digest256(digest));
            push_advice(&mut out, advised, (set, self.convention), Some(&mut roots))?;
        }
        Ok(out)
    }

    /// `E`, which must equal the digest that `advised` carries.
    fn checked_digest(
        &self,
        advised: &AdvisedHeader<'_>,
        set: u8,
    ) -> Result<[u8; 32], BinaryJoltVerifierError> {
        let digest = self.common_digest(advised, set)?;
        if digest != *advised.execution_digest {
            return Err(AdvisedExecutionError::Binding.into());
        }
        Ok(digest)
    }

    /// `E = H(Tag(common) || R || S || V || Q || W(N,n_max) || M || J(advice))`, with empty `Q`
    /// and `N = 1` on a Single.
    pub fn common_digest(
        &self,
        advised: &AdvisedHeader<'_>,
        set: u8,
    ) -> Result<[u8; 32], PayloadError> {
        let mut common = PayloadBuffer::new();
        common.push_tag("common");
        common.push(&Digest256(self.registration));
        common.push_statement(self.dimensions, &self.statement.device, self.program)?;
        common.push_records(&self.reservations)?;
        let run = self.chunk.map(|chunk| chunk.run());
        let (q, chunks) = run.unwrap_or((Vec::new(), 1));
        push_words(&mut common, &q)?;
        push_words(&mut common, &[chunks.into(), advised.horizon.into()])?;
        push_advice(&mut common, advised, (set, self.convention), None)?;
        Ok(self.suite.digest(&common.into_bytes()))
    }

    /// `B`: nothing without a BitZ model, else `Tag(p7) || placement || Tag(bitz/model) ||
    /// W(1, cap, t)`, where the tag code `t` adds 1 for reserved M classes
    /// and 2 for reserved Xbigint classes, and `U` lists those classes.
    #[expect(
        clippy::expect_used,
        reason = "a subsequence of ordered reservations is ordered"
    )]
    fn push_model(&self, out: &mut PayloadBuffer) -> Result<(), PayloadError> {
        let (model, version) = if self.configuration.xbigint() {
            ("bitz/xbigint", BitzVersion::XBIGINT)
        } else if self.configuration.m() {
            ("bitz/m", BitzVersion::DEFAULT)
        } else {
            return Ok(());
        };
        let cap = version.zk_work_cap();
        let integer = self.reservations.iter().filter(|e| e.ty().is_integer());
        let u = Reservations::new(integer.copied()).expect("a subsequence keeps the order");
        let bigint = |e: &Reservation| matches!(e.ty(), RecordType::Bigint(_));
        let t = u
            .iter()
            .fold(0u64, |t, e| t | if bigint(e) { 2 } else { 1 });
        let [log_T, _, log_ram, ..] = self.dimensions;
        let mut placement = PayloadBuffer::new();
        placement.push_tag("placement");
        placement.push(&Digest256(self.registration));
        push_words(
            &mut placement,
            &[PLACEMENT_RULE_VERSION.into(), log_T, log_ram, t],
        )?;
        placement.push_records(&self.reservations)?;
        placement.push_records(&u)?;
        out.push_tag("p7");
        out.push(&Digest256(self.suite.digest(&placement.into_bytes())));
        out.push_tag(model);
        push_words(out, &[1, cap, t])
    }
}

/// Pushes each of `values` as a word.
pub fn push_words(out: &mut PayloadBuffer, values: &[u64]) -> Result<(), PayloadError> {
    for &value in values {
        out.push(&Word::new(value, u64::MAX)?);
    }
    Ok(())
}

/// `M || J(advice)`, with the root of `J` spaced by `roots` in an instance.
fn push_advice(
    out: &mut PayloadBuffer,
    advised: &AdvisedHeader<'_>,
    (set, convention): (u8, u64),
    roots: Option<&mut Roots>,
) -> Result<(), PayloadError> {
    push_words(out, &advised.region.metadata_words(set, convention))?;
    let (nonce, root, answers) = (advised.nonce, advised.root, advised.answers);
    Identity {
        nonce,
        set,
        root,
        answers,
    }
    .push(out, roots)
}

/// The advice instance `advice_nonce || R || K || M` of the advice that `checked` admits
/// under `row`, committed in the layout's advice capacity at the row's set under its
/// convention.
pub(super) fn advice<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    row: &RegistrationDescriptor,
    nonce: &[u8; NONCE_BYTES],
) -> Result<PayloadBuffer, BinaryJoltVerifierError> {
    if !super::advised(row) {
        return Err(DomainError::Context("advice frame").into());
    }
    let layout = &checked.statement().device.memory_layout;
    let region = AdviceRegion::new(layout, layout.max_untrusted_advice_size)?;
    let ids = (set(row)?, zk_key_convention(row).into());
    let mut out = PayloadBuffer::new();
    push_raw(&mut out, nonce)?;
    out.push(&Digest256(row.digest().0));
    out.push(&Digest256(
        *checked.preprocessing().program().binding_digest(),
    ));
    push_words(&mut out, &region.metadata_words(ids.0, ids.1))?;
    Ok(out)
}

/// The component set of `row`'s commitments.
fn set(row: &RegistrationDescriptor) -> Result<u8, DomainError> {
    u8::try_from(row.fields().parameter_set).map_err(|_| DomainError::Unknown("parameter set"))
}

/// Raw bytes in 16-byte pieces, as the header carries the nonces and answers.
pub fn push_raw(out: &mut PayloadBuffer, bytes: &[u8]) -> Result<(), PayloadError> {
    let (pieces, []) = bytes.as_chunks::<16>() else {
        return Err(PayloadError::Length);
    };
    for piece in pieces {
        out.push(&Integers128::new(&[u128::from_le_bytes(*piece)], 1)?);
    }
    Ok(())
}
