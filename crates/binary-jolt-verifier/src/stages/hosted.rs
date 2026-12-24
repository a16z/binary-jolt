//! Family members hosted by a native batch, as specified in
//! `docs/book/src/05-layout.md`.
//!
//! The native window stays intact at the tail of the enlarged host window and
//! every hosted member takes a tail window of its own. Each round's degree is
//! the largest active degree, with degree one for an idle coordinate's
//! zero-extension factor. Input claims, batching coefficients and output claims
//! follow the native ones in member order.
//!
//! A member may defer its final claim to a continuation after the batch, as the
//! family member of `reduce.cycles` does under growth (`docs/book/src/05-layout.md`). The batch
//! equation then fixes the member's weighted share of the reduced value, the
//! residual, which the caller must discharge.

use crate::domain::{StageDomain, Sum};
use crate::error::{batch_label, BinaryJoltVerifierError};
#[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
use crate::node_row_profile::{RowPhase, Span};
use crate::proof::stream::{Channel, Source};
use crate::stages::append_output_values;
use crate::sumcheck::{degree_schedule, RoundEvidence};
use jolt_field::{One, F128};
use jolt_sumcheck::{BatchMember, BatchPrelude, DegreeSchedule, EvaluationClaim, SumcheckError};
use jolt_transcript::{ClearDomain, FieldTranscript};
use jolt_verifier::VerifierError;

pub mod gf;

#[cfg(any(test, feature = "test-utils"))]
#[path = "../../tests/support/hosted.rs"]
mod standalone;
#[cfg(any(test, feature = "test-utils"))]
use jolt_sumcheck::CompressedSumcheckProof;
#[cfg(any(test, feature = "test-utils"))]
pub use standalone::{standalone_prelude, verify_standalone};

mod prefix;
pub use prefix::PrefixExit;

/// Where a hosted member finds its own output fields: at its index in a host
/// batch's member-ordered fields, or, in a standalone check, all of them.
pub trait Fields<V> {
    fn fields(&self, member: usize) -> Option<&[V]>;
}

impl<V> Fields<V> for Vec<V> {
    fn fields(&self, _: usize) -> Option<&[V]> {
        Some(self)
    }
}

/// The verifier's view of one hosted member. Its window is the last
/// `degrees().len()` rounds of the host batch.
pub trait HostedMember {
    /// The member's degree in each round of its own window, first round first.
    fn degrees(&self) -> &[usize];
    /// Only a claim fixed by earlier messages may opt out.
    fn absorbs_input(&self) -> bool {
        true
    }
    /// The claimed sum before batching.
    fn input_claim(&self) -> F128;
    /// The complete terminal claims, including any shared cells.
    fn output_claims(&self) -> &[F128];
    fn absorbs_outputs(&self) -> bool {
        true
    }
    /// Members that reuse native cells still bind their fresh wire fields.
    fn wire_outputs(&self) -> &[F128] {
        &[]
    }
    /// The unweighted final claim the output claims imply at the member's own endpoint.
    /// Not called for a member that [defers](Self::defers).
    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError>;
    /// Whether a continuation after the batch discharges the final claim. The
    /// terminal check then derives the member's residual instead of checking it.
    fn defers(&self) -> bool {
        false
    }
}

pub(crate) fn member_refs<M: HostedMember>(
    members: &[M],
) -> impl Iterator<Item = &dyn HostedMember> {
    members.iter().map(|member| member as &dyn HostedMember)
}

/// Native degrees paired with the size of the Boolean round domain.
pub fn boolean_rounds(schedule: &DegreeSchedule) -> Vec<(usize, usize)> {
    schedule.degrees().map(|degree| (degree, 2)).collect()
}

/// Lists the native and tail-hosted members in transcript order.
pub fn in_member_order<T>(
    native: impl IntoIterator<Item = T>,
    hosted: impl IntoIterator<Item = T>,
) -> impl Iterator<Item = T> {
    native.into_iter().chain(hosted)
}

/// The enlarged round schedule of a native batch and its hosted members.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostSchedule {
    native_rounds: usize,
    member_rounds: Vec<usize>,
    widths: Vec<usize>,
    domains: Vec<usize>,
    degrees: DegreeSchedule,
}

impl HostSchedule {
    /// Merges the native batch's per-round degrees and domain sizes with the members.
    /// A member needs a positive degree in each of its rounds. A member over zero
    /// variables has no rounds: it is a scalar identity checked at the batch's
    /// endpoint with the zero-extension scale of every round (a family core of
    /// exponent zero).
    pub fn new(native: &[(usize, usize)], members: &[&[usize]]) -> Result<Self, VerifierError> {
        if !members.is_empty() && native.iter().any(|&(_, domain)| domain != 2) {
            return Err(Self::error(
                "hosted members require Boolean native rounds".to_owned(),
            ));
        }
        let widths = Self::native_widths(
            native.iter().map(|&(degree, _)| degree),
            members.iter().copied(),
        )?;
        Self::from_widths(native, members, widths)
    }

    /// The schedule of a standalone batch of family members with no native
    /// member. Each round's degree is
    /// the largest active member degree, one where every member is idle. It has
    /// no rounds when every member is over zero variables.
    pub fn standalone(members: &[&[usize]]) -> Result<Self, VerifierError> {
        let mut widths = Vec::new();
        Self::merge_widths(&mut widths, members.iter().copied())?;
        Self::from_widths(&[], members, widths)
    }

    /// The round widths of a native batch with per-round degrees `native` and
    /// the hosted `members`.
    pub(crate) fn native_widths<'a>(
        native: impl IntoIterator<Item = usize>,
        members: impl IntoIterator<Item = &'a [usize]>,
    ) -> Result<Vec<usize>, VerifierError> {
        let mut widths = native.into_iter().collect::<Vec<_>>();
        if widths.is_empty() || widths.contains(&0) {
            return Err(Self::error("the native batch has no rounds".to_owned()));
        }
        Self::merge_widths(&mut widths, members)?;
        Ok(widths)
    }

    pub(crate) fn merge_widths<'a>(
        widths: &mut Vec<usize>,
        members: impl IntoIterator<Item = &'a [usize]>,
    ) -> Result<(), VerifierError> {
        // Merge from the High end, where every member's window ends.
        widths.reverse();
        for (member, degrees) in members.into_iter().enumerate() {
            if degrees.contains(&0) {
                return Err(Self::error(format!(
                    "member {member} has a round of degree 0"
                )));
            }
            widths.resize(widths.len().max(degrees.len()), 1);
            for (width, &degree) in widths.iter_mut().zip(degrees.iter().rev()) {
                *width = (*width).max(degree);
            }
        }
        if widths.contains(&usize::MAX) {
            return Err(Self::error(
                SumcheckError::<F128>::DegreeOverflow { degree: usize::MAX }.to_string(),
            ));
        }
        widths.reverse();
        Ok(())
    }

    fn error(reason: String) -> VerifierError {
        VerifierError::StageClaimSumcheckFailed {
            stage: "hosted-schedule".to_owned(),
            reason,
        }
    }

    fn from_widths(
        native: &[(usize, usize)],
        members: &[&[usize]],
        widths: Vec<usize>,
    ) -> Result<Self, VerifierError> {
        let degrees = degree_schedule(&widths).map_err(|source| Self::error(source.to_string()))?;
        let domains = std::iter::repeat_n(2, widths.len() - native.len())
            .chain(native.iter().map(|&(_, domain)| domain))
            .collect();
        Ok(Self {
            native_rounds: native.len(),
            member_rounds: members.iter().map(|degrees| degrees.len()).collect(),
            widths,
            domains,
            degrees,
        })
    }

    /// The degree bound of every round of the enlarged window.
    pub fn degrees(&self) -> &[usize] {
        &self.widths
    }

    /// The size of each round domain, including the Boolean head rounds.
    pub fn domains(&self) -> &[usize] {
        &self.domains
    }

    pub fn rounds(&self) -> usize {
        self.degrees.num_rounds()
    }

    /// Where the native window starts; the earlier rounds are native idle rounds.
    pub fn native_offset(&self) -> usize {
        self.rounds() - self.native_rounds
    }

    pub fn member_offsets(&self) -> impl Iterator<Item = usize> + '_ {
        self.member_rounds
            .iter()
            .map(|&rounds| self.rounds() - rounds)
    }

    /// The merged schedule of ordinary rounds: a hosted batch never claims
    /// common-eq compression.
    pub fn into_schedule(self) -> DegreeSchedule {
        self.degrees
    }
}

/// A hosted member's endpoint in the reduced host point, with the weight its
/// final claim carries in the batch equation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostedEndpoint {
    pub point: Vec<F128>,
    pub coefficient: F128,
    /// The product of the zero-extension factors of the member's idle rounds.
    pub scale: F128,
    /// For a deferring member, the reduced value less every other weighted term:
    /// `u = c_end + F_known`, claimed to be `coefficient·scale·F(point)`. Neither sent
    /// nor checked here; the caller must discharge it without dividing by the weight.
    pub residual: Option<F128>,
}

/// The reduced enlarged batch, before its terminal check and output absorbs.
pub struct HostedRounds<V = F128> {
    batch: BatchPrelude<F128>,
    native_members: usize,
    native_offset: usize,
    domains: Vec<usize>,
    point: Vec<F128>,
    value: V,
}

/// Admits the proof against the enlarged schedule, absorbs the input claims,
/// draws the batching coefficients and reduces the rounds. `native` holds the
/// native member windows; `native_claims` are its input claims in member order.
pub(crate) fn reduce<T: FieldTranscript<F128>>(
    stage: &str,
    native: &BatchPrelude<F128>,
    native_claims: &[F128],
    members: &[&dyn HostedMember],
    evidence: RoundEvidence<'_>,
    transcript: &mut T,
) -> Result<HostedRounds, VerifierError> {
    let members = members
        .iter()
        .map(|member| HostInput::of(*member))
        .collect::<Vec<_>>();
    let start = begin(
        stage,
        native,
        native_claims,
        &members,
        Some(evidence),
        transcript,
    )?;
    let reduction = evidence
        .reduce(start.batch.degree_schedule(), start.claim, transcript)
        .map_err(|source| VerifierError::StageClaimSumcheckFailed {
            stage: stage.to_owned(),
            reason: source.to_string(),
        })?;
    Ok(start.finish(reduction))
}

/// The member information available before any output has arrived.
#[derive(Clone, Copy)]
pub struct HostInput<'a, V = F128> {
    pub degrees: &'a [usize],
    pub claim: V,
    wire: Option<F128>,
}

impl<'a, V> HostInput<'a, V> {
    pub fn derived(degrees: &'a [usize], claim: V) -> Self {
        Self {
            degrees,
            claim,
            wire: None,
        }
    }

    pub fn sent(degrees: &'a [usize], claim: V, wire: F128) -> Self {
        Self {
            degrees,
            claim,
            wire: Some(wire),
        }
    }
}

impl<'a> HostInput<'a> {
    pub(crate) fn new(degrees: &'a [usize], claim: F128) -> Self {
        Self::sent(degrees, claim, claim)
    }

    pub(crate) fn of(member: &'a dyn HostedMember) -> Self {
        let claim = member.input_claim();
        Self {
            degrees: member.degrees(),
            claim,
            wire: member.absorbs_input().then_some(claim),
        }
    }
}

fn derived_native_inputs(stage: &str) -> bool {
    matches!(
        batch_label(stage).unwrap_or(stage),
        "spartan.outer"
            | "router.slots"
            | "router.cycles"
            | "memory.read"
            | "memory.value"
            | "memory.bytecode"
            | "reduce.cycles"
    )
}

pub(crate) fn reduce_derived<'a, S: Source<'a>, T: FieldTranscript<F128>, D: StageDomain>(
    stage: &str,
    native: &BatchPrelude<F128>,
    native_claims: &[D::Value],
    members: &[HostInput<'_, D::Value>],
    channel: &mut Channel<'a, S, T>,
    domain: &mut D,
) -> Result<HostedRounds<D::Value>, BinaryJoltVerifierError> {
    if !derived_native_inputs(stage) {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: stage.to_owned(),
            reason: "this batch requires explicit native input messages".to_owned(),
        }
        .into());
    }
    let start = begin_in(
        stage,
        native,
        native_claims,
        members,
        (None, &[]),
        &mut channel.transcript,
        domain,
    )?;
    let (point, value) =
        channel.reduce_rounds_in(stage, start.batch.degree_schedule(), start.claim, domain)?;
    domain.record_reduction(&value, &point);
    Ok(HostedRounds {
        batch: start.batch,
        native_members: start.native_members,
        native_offset: start.native_offset,
        domains: start.domains,
        point,
        value,
    })
}

pub(crate) fn reduce_stream<'a, S: Source<'a>, T: FieldTranscript<F128>>(
    stage: &str,
    native: &BatchPrelude<F128>,
    native_claims: &[F128],
    members: &[HostInput<'_>],
    channel: &mut Channel<'a, S, T>,
) -> Result<HostedRounds, BinaryJoltVerifierError> {
    let start = begin(
        stage,
        native,
        native_claims,
        members,
        None,
        &mut channel.transcript,
    )?;
    let reduction = channel.reduce_rounds(stage, start.batch.degree_schedule(), start.claim)?;
    Ok(start.finish(reduction))
}

struct Start<V = F128> {
    claim: V,
    batch: BatchPrelude<F128>,
    native_members: usize,
    native_offset: usize,
    domains: Vec<usize>,
}

impl Start {
    fn finish(self, reduction: EvaluationClaim<F128>) -> HostedRounds {
        record!(reduction(reduction.value, reduction.point.as_slice()));
        HostedRounds {
            batch: self.batch,
            native_members: self.native_members,
            native_offset: self.native_offset,
            domains: self.domains,
            point: reduction.point.as_slice().to_vec(),
            value: reduction.value,
        }
    }
}

fn begin<T: FieldTranscript<F128>>(
    stage: &str,
    native: &BatchPrelude<F128>,
    native_claims: &[F128],
    members: &[HostInput<'_>],
    evidence: Option<RoundEvidence<'_>>,
    transcript: &mut T,
) -> Result<Start, VerifierError> {
    let native_wire = if derived_native_inputs(stage) {
        &[][..]
    } else {
        native_claims
    };
    begin_in(
        stage,
        native,
        native_claims,
        members,
        (evidence, native_wire),
        transcript,
        &ClearDomain,
    )
}

fn begin_in<T: FieldTranscript<F128>, D: StageDomain>(
    stage: &str,
    native: &BatchPrelude<F128>,
    native_claims: &[D::Value],
    members: &[HostInput<'_, D::Value>],
    (evidence, native_wire): (Option<RoundEvidence<'_>>, &[F128]),
    transcript: &mut T,
    domain: &D,
) -> Result<Start<D::Value>, VerifierError> {
    let error = |reason: String| VerifierError::StageClaimSumcheckFailed {
        stage: stage.to_owned(),
        reason,
    };
    if native_claims.len() != native.members.len() {
        return Err(error(
            "native input claims do not match the members".to_owned(),
        ));
    }
    let degrees = members
        .iter()
        .map(|member| member.degrees)
        .collect::<Vec<_>>();
    let schedule = HostSchedule::new(&boolean_rounds(native.degree_schedule()), &degrees)?;
    if let Some(evidence) = evidence {
        evidence
            .validate::<T>(&schedule.degrees)
            .map_err(|source| error(source.to_string()))?;
    }
    let native_offset = schedule.native_offset();
    // Validate geometry before binding any inputs. The prelude's field claims
    // stay zero because the actual weighted claim lives in the domain.
    let geometry = |windows| BatchMember {
        input_claim: F128::default(),
        coefficient: F128::default(),
        windows,
    };
    let native_members = native.members.iter().map(|member| {
        let windows = member
            .windows
            .iter()
            .map(|&(offset, rounds)| {
                let invalid = || error("native window outside its schedule".to_owned());
                if offset
                    .checked_add(rounds)
                    .is_none_or(|end| end > schedule.native_rounds)
                {
                    return Err(invalid());
                }
                Ok((
                    offset.checked_add(native_offset).ok_or_else(invalid)?,
                    rounds,
                ))
            })
            .collect::<Result<Vec<_>, VerifierError>>()?;
        Ok(geometry(windows))
    });
    let hosted = members
        .iter()
        .zip(schedule.member_offsets())
        .map(|(member, offset)| Ok(geometry(vec![(offset, member.degrees.len())])));
    let batch_members =
        in_member_order(native_members, hosted).collect::<Result<Vec<_>, VerifierError>>()?;
    let mut batch = BatchPrelude::try_new_scheduled(batch_members, schedule.degrees)
        .map_err(|source| error(source.to_string()))?;
    for claim in native_wire {
        transcript.append(claim);
    }
    for input in members.iter().filter_map(|m| m.wire.as_ref()) {
        transcript.append(input);
    }
    let mut claim = domain.constant(F128::default());
    let inputs = in_member_order(native_claims, members.iter().map(|member| &member.claim));
    for (member, input) in batch.members.iter_mut().zip(inputs) {
        domain.record_scalar("claim.input", input);
        member.coefficient = transcript
            .challenge()
            .map_err(|source| error(source.to_string()))?;
        claim = domain.add(&claim, &domain.scale(input, member.coefficient));
    }
    record!(message("round"));
    Ok(Start {
        claim,
        batch,
        native_members: native_claims.len(),
        native_offset,
        domains: schedule.domains,
    })
}

#[cfg(any(test, feature = "test-utils"))]
/// Verifies a standalone batch using the members' merged degree schedule.
pub(crate) fn verify_merged<T: FieldTranscript<F128>>(
    stage: &str,
    members: &[&dyn HostedMember],
    proof: &CompressedSumcheckProof<F128>,
    transcript: &mut T,
) -> Result<Vec<HostedEndpoint>, VerifierError> {
    standalone::verify_standalone_batch(stage, members, None, proof, transcript)
}

/// Why [`HostedRounds::check_terminal`] rejects a batch.
#[derive(Debug)]
pub(crate) enum TerminalError {
    /// The terminal equation fails: the reduced claim disagrees with the
    /// native and hosted outputs.
    Mismatch,
    /// The terms or member list do not fit the batch, or a hosted
    /// member's final claim fails.
    Invalid(VerifierError),
}

impl From<VerifierError> for TerminalError {
    fn from(error: VerifierError) -> Self {
        Self::Invalid(error)
    }
}

impl TerminalError {
    /// The error of the generated batch named `label`: a mismatch becomes
    /// [`BinaryJoltVerifierError::TerminalMismatch`] under the batch's protocol label.
    pub(crate) fn into_batch_error(self, label: &'static str) -> BinaryJoltVerifierError {
        match self {
            Self::Mismatch => BinaryJoltVerifierError::TerminalMismatch {
                batch: batch_label(label).unwrap_or(label),
            },
            Self::Invalid(error) => error.into(),
        }
    }
}

fn idle_selector(domain: usize, challenge: F128) -> F128 {
    debug_assert_eq!(domain, 2);
    F128::one() - challenge
}

impl<V: Clone> HostedRounds<V> {
    /// The native batch point: the tail of the host point.
    pub fn native_point(&self) -> &[F128] {
        self.point.get(self.native_offset..).unwrap_or_default()
    }

    /// Checks one joint equality in native then hosted order. Every hosted
    /// member here finishes at the batch endpoint.
    pub fn check_in<D: StageDomain<Value = V>>(
        &self,
        stage: &'static str,
        native: &[Sum<V>],
        members: usize,
        domain: &mut D,
        mut terminal: impl FnMut(usize, &[F128], &mut D) -> Result<Sum<V>, BinaryJoltVerifierError>,
    ) -> Result<Vec<HostedEndpoint>, BinaryJoltVerifierError> {
        #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
        let _phase = Span::enter(RowPhase::Terminal);
        let invalid = |reason| VerifierError::StageClaimSumcheckFailed {
            stage: stage.to_owned(),
            reason,
        };
        if native.len() != self.native_members
            || self.batch.members.len().checked_sub(native.len()) != Some(members)
        {
            return Err(
                invalid("final-claim terms do not match the batch members".to_owned()).into(),
            );
        }
        let mut scales = self
            .batch
            .member_output_scales(&self.point)
            .map_err(|e| invalid(e.to_string()))?;
        let (head, tail) = self.batch.members.split_at(self.native_members);
        let mut expected = Sum::new(domain.constant(F128::default()));
        for ((member, term), scale) in head.iter().zip(native).zip(&mut scales) {
            expected.include(domain, term, member.coefficient * scale);
        }
        let mut endpoints = Vec::with_capacity(members);
        for (index, (member, scale)) in tail.iter().zip(scales).enumerate() {
            let offset = member
                .windows
                .first()
                .map_or(self.point.len(), |&(offset, _)| offset);
            let point = self.point.get(offset..).unwrap_or_default();
            let term = terminal(index, point, domain)?;
            expected.include(domain, &term, member.coefficient * scale);
            endpoints.push(HostedEndpoint {
                point: point.to_vec(),
                coefficient: member.coefficient,
                scale,
                residual: None,
            });
        }
        domain.record_scalar("claim.expected", &expected.affine);
        expected
            .check(domain, &self.value)
            .map_err(|e| D::error(e, || TerminalError::Mismatch.into_batch_error(stage)))?;
        Ok(endpoints)
    }
}

impl HostedRounds {
    /// Checks the reduced value against the native member outputs, given in
    /// member order without coefficients or idle factors, and the hosted members' outputs.
    /// At most one member may defer its final claim and receive the residual.
    pub(crate) fn check_terminal(
        &self,
        stage: &str,
        native_terms: &[F128],
        members: &[&dyn HostedMember],
    ) -> Result<Vec<HostedEndpoint>, TerminalError> {
        #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
        let _phase = Span::enter(RowPhase::Terminal);
        let error = |reason: String| {
            TerminalError::Invalid(VerifierError::StageClaimSumcheckFailed {
                stage: stage.to_owned(),
                reason,
            })
        };
        if native_terms.len() != self.native_members
            || self.batch.members.len() != self.native_members + members.len()
        {
            return Err(error(
                "final-claim terms do not match the batch members".to_owned(),
            ));
        }
        let deferred = members.iter().position(|member| member.defers());
        if members.iter().filter(|member| member.defers()).count() > 1 {
            return Err(error(
                "more than one hosted member defers its final claim".to_owned(),
            ));
        }
        let mut window_scales = Vec::new();
        let scales = self
            .batch
            .members
            .iter()
            .map(|member| {
                let windows = member.windows.as_slice();
                if let Some((_, scale)) = window_scales.iter().find(|(key, _)| *key == windows) {
                    return *scale;
                }
                let scale = self
                    .point
                    .iter()
                    .zip(&self.domains)
                    .enumerate()
                    .filter(|(round, _)| {
                        !windows
                            .iter()
                            .any(|&(offset, rounds)| *round >= offset && *round < offset + rounds)
                    })
                    .map(|(_, (&challenge, &domain))| idle_selector(domain, challenge))
                    .product::<F128>();
                window_scales.push((windows, scale));
                scale
            })
            .collect::<Vec<_>>();
        let (native_scales, hosted_scales) = scales.split_at(self.native_members);
        let (native_members, hosted_members) = self.batch.members.split_at(self.native_members);
        let mut expected = native_terms
            .iter()
            .zip(native_scales.iter().zip(native_members))
            .map(|(&term, (&scale, member))| member.coefficient * scale * term)
            .sum::<F128>();
        let mut endpoints = Vec::with_capacity(members.len());
        for (index, (member, (&scale, described))) in members
            .iter()
            .zip(hosted_scales.iter().zip(hosted_members))
            .enumerate()
        {
            let offset = described
                .windows
                .first()
                .map_or(self.point.len(), |&(offset, _)| offset);
            let point = self.point.get(offset..).unwrap_or_default();
            if deferred != Some(index) {
                expected += described.coefficient * scale * member.expected_final_claim(point)?;
            }
            endpoints.push(HostedEndpoint {
                point: point.to_vec(),
                coefficient: described.coefficient,
                scale,
                residual: None,
            });
        }
        record!(scalar("claim.expected", expected));
        match deferred.and_then(|index| endpoints.get_mut(index)) {
            Some(endpoint) => endpoint.residual = Some(self.value - expected),
            None if expected != self.value => return Err(TerminalError::Mismatch),
            None => {}
        }
        Ok(endpoints)
    }
}

/// Absorbs native outputs first, then hosted outputs in member order.
/// Each field element is a separate transcript message.
pub(crate) fn append_outputs<T: FieldTranscript<F128>>(
    transcript: &mut T,
    native: &[F128],
    members: &[&dyn HostedMember],
) {
    let claims = in_member_order(
        std::iter::once(native),
        members.iter().map(|member| {
            if member.absorbs_outputs() {
                member.output_claims()
            } else {
                member.wire_outputs()
            }
        }),
    );
    for group in claims {
        append_output_values(transcript, group);
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "tests assert successful setup"
    )]

    use super::*;
    use crate::proof::stream::Stream;
    use crate::transcript::recorded_fixture;
    use binary_jolt_transcript::{sumcheck::BinaryDegreeSchedule, LaneKeccak};
    use jolt_field::{One, Zero};

    // keep: (b) a native offset must not wrap into a hosted slot or bind any messages
    #[test]
    fn invalid_native_window_leaves_channel_unchanged() {
        let mut native = BatchPrelude::try_new_scheduled(
            vec![BatchMember {
                input_claim: F128::zero(),
                coefficient: F128::one(),
                windows: vec![(0, 1)],
            }],
            DegreeSchedule::binary_uniform(1, 1),
        )
        .unwrap();
        native.members[0].windows[0].0 = usize::MAX;
        let mut channel = Channel {
            stream: Stream::new(&[0; 32], 48),
            transcript: recorded_fixture(b"native-window"),
        };
        let before = channel.transcript.events().to_vec();
        let result = reduce_derived(
            "spartan.outer",
            &native,
            &[F128::zero()],
            &[HostInput::new(&[1, 1], F128::one())],
            &mut channel,
            &mut ClearDomain,
        );
        assert!(matches!(
            result,
            Err(BinaryJoltVerifierError::Verifier(
                VerifierError::StageClaimSumcheckFailed { .. }
            ))
        ));
        assert_eq!(channel.stream.position(), 48);
        assert_eq!(channel.transcript.events(), before);
    }

    // keep: (a) standalone geometry yields a tail window or a typed range error
    #[test]
    fn standalone_prelude_checks_member_rounds() {
        for batch_rounds in (0..=8).chain([255, 256]) {
            let schedule = DegreeSchedule::binary_uniform(batch_rounds, 1);
            for rounds in (0..=9).chain([batch_rounds, usize::MAX]) {
                let mut transcript =
                    jolt_transcript::verifier_transcript::<LaneKeccak>(&[7; 32], &0u64, &[]);
                let member = std::iter::once((rounds, F128::one()));
                match standalone_prelude(member, &schedule, &mut transcript) {
                    Ok(batch) => assert_eq!(batch.members[0].windows[0].0 + rounds, batch_rounds),
                    Err(SumcheckError::BatchMemberRoundsOutOfRange { rounds, .. }) => {
                        assert!(rounds > batch_rounds);
                    }
                    Err(SumcheckError::BatchPaddingExponentOutOfRange { exponent, .. }) => {
                        assert!(exponent > 255);
                    }
                    result => assert!(result.is_ok(), "unexpected prelude result: {result:?}"),
                }
            }
        }
    }

    // keep: (d) round widths match the reference schedule for two staggered members
    #[test]
    fn merged_degrees_match_the_reference_model() {
        let schedule = HostSchedule::new(&[(3, 2); 6], &[&[5; 2], &[2; 8]]).unwrap();
        // From `merged_degrees` in scripts/binary_jolt_one_claim.py.
        assert_eq!(schedule.degrees(), [2, 2, 3, 3, 3, 3, 5, 5]);
    }

    // keep: (d) native and hosted round degrees align at the tail
    #[test]
    fn per_round_member_degrees_keep_tail_windows() {
        // The member covers rounds 0..5 and the native batch rounds 2..5.
        let schedule = HostSchedule::new(&[(3, 2); 3], &[&[2, 5, 1, 1, 4]]).unwrap();
        assert_eq!(schedule.degrees(), [2, 5, 3, 3, 4]);
        assert_eq!(schedule.native_offset(), 2);
        assert_eq!(schedule.member_offsets().collect::<Vec<_>>(), [0]);
    }

    /// A hosted member whose final claim is a fixed value.
    struct Fixed {
        degrees: Vec<usize>,
        value: F128,
        defers: bool,
    }

    impl HostedMember for Fixed {
        fn degrees(&self) -> &[usize] {
            &self.degrees
        }
        fn input_claim(&self) -> F128 {
            F128::zero()
        }
        fn output_claims(&self) -> &[F128] {
            &[]
        }
        fn expected_final_claim(&self, _point: &[F128]) -> Result<F128, VerifierError> {
            if self.defers {
                // A deferring member's final claim is never read.
                return Err(VerifierError::StageClaimSumcheckFailed {
                    stage: "test".to_owned(),
                    reason: "read a deferred final claim".to_owned(),
                });
            }
            Ok(self.value)
        }
        fn defers(&self) -> bool {
            self.defers
        }
    }

    // keep: (e) standalone verification rejects invalid round schedules before transcript absorption
    #[test]
    fn standalone_rejects_bad_schedules_before_absorbing_claims() {
        let member = Fixed {
            degrees: vec![2],
            value: F128::zero(),
            defers: false,
        };
        let mut transcript = recorded_fixture(b"standalone");
        let proof = CompressedSumcheckProof::default();
        let mismatched = DegreeSchedule::binary_uniform(1, 1);
        let result = verify_standalone("test", &[&member], &mismatched, &proof, &mut transcript);
        assert!(
            matches!(result, Err(VerifierError::StageClaimSumcheckFailed { reason, .. })
            if reason == "the round schedule does not match the members")
        );
        let stated = DegreeSchedule::binary_uniform(1, 2);
        assert!(verify_standalone("test", &[&member], &stated, &proof, &mut transcript).is_err());
        assert!(verify_merged("test", &[&member], &proof, &mut transcript).is_err());
        assert_eq!(transcript.events(), []);
    }

    /// A reduced host batch of one native member on the last two of four rounds and
    /// hosted members on the last three, with the honest reduced value of `finals`.
    fn reduced(finals: &[F128]) -> (HostedRounds, F128) {
        let f = |raw: u128| F128::from_raw(raw);
        let point = vec![f(3), f(5), f(7), f(11)];
        let native_term = f(0x1234);
        let mut members = vec![BatchMember {
            input_claim: F128::zero(),
            coefficient: f(13),
            windows: vec![(2, 2)],
        }];
        members.extend(finals.iter().enumerate().map(|(i, _)| BatchMember {
            input_claim: F128::zero(),
            coefficient: f(17 + i as u128),
            windows: vec![(1, 3)],
        }));
        let batch =
            BatchPrelude::try_new_scheduled(members, DegreeSchedule::binary_uniform(4, 3)).unwrap();
        let scales: Vec<_> = (0..batch.members.len())
            .map(|index| batch.member_output_scale(index, &point).unwrap())
            .collect();
        let value = batch
            .members
            .iter()
            .zip(&scales)
            .zip(std::iter::once(&native_term).chain(finals))
            .map(|((member, &scale), &term)| member.coefficient * scale * term)
            .sum();
        let rounds = HostedRounds {
            batch,
            native_members: 1,
            native_offset: 2,
            domains: vec![2; point.len()],
            point,
            value,
        };
        (rounds, native_term)
    }

    // keep: (e) terminal checking rejects false claims and multiple deferrals
    #[test]
    fn a_deferring_member_receives_its_weighted_share_as_residual() {
        let finals = [F128::from_raw(0xabc), F128::from_raw(0xdef)];
        let (rounds, native) = reduced(&finals);
        let member = |value, defers| Fixed {
            degrees: vec![2; 3],
            value,
            defers,
        };
        // Without deferral the check is the old equality, true and false.
        let checked = [member(finals[0], false), member(finals[1], false)];
        let endpoints = rounds
            .check_terminal("test", &[native], &[&checked[0], &checked[1]])
            .unwrap();
        assert!(endpoints.iter().all(|endpoint| endpoint.residual.is_none()));
        let wrong = member(finals[1] + F128::one(), false);
        assert!(matches!(
            rounds.check_terminal("test", &[native], &[&checked[0], &wrong]),
            Err(TerminalError::Mismatch)
        ));

        // The deferring member's residual is its own weighted final claim; the
        // other members' terms are still read, and a false one moves the residual.
        let deferring = member(F128::zero(), true);
        let endpoints = rounds
            .check_terminal("test", &[native], &[&checked[0], &deferring])
            .unwrap();
        let share = endpoints[1].coefficient * endpoints[1].scale * finals[1];
        assert_eq!(endpoints[1].residual, Some(share));
        assert_eq!(endpoints[0].residual, None);
        assert_eq!(endpoints[1].point, rounds.point[1..]);
        let moved = rounds
            .check_terminal("test", &[native + F128::one()], &[&checked[0], &deferring])
            .unwrap();
        assert_ne!(moved[1].residual, Some(share));

        // At most one member defers; the extra deferral is a malformed member list.
        assert!(matches!(
            rounds.check_terminal(
                "test",
                &[native],
                &[&deferring, &member(F128::zero(), true)],
            ),
            Err(TerminalError::Invalid(_))
        ));
    }

    /// A member over zero variables, such as a single-record family's, takes no round:
    /// the schedule is the other members' and its window starts after the last round.
    // keep: (d) scalar members add no encoded rounds
    #[test]
    fn a_member_over_zero_variables_has_no_rounds() {
        let schedule = HostSchedule::new(&[(3, 2); 3], &[&[], &[2, 5, 1, 1, 4]]).unwrap();
        let alone = HostSchedule::new(&[(3, 2); 3], &[&[2, 5, 1, 1, 4]]).unwrap();
        assert_eq!(schedule.degrees(), alone.degrees());
        assert_eq!(schedule.member_offsets().collect::<Vec<_>>(), [5, 0]);
        let scalar = HostSchedule::new(&[(3, 2); 3], &[&[]]).unwrap();
        assert_eq!(scalar.degrees(), [3, 3, 3]);
        assert_eq!(scalar.member_offsets().collect::<Vec<_>>(), [3]);
    }

    // keep: (e) rejects zero degrees and empty native batches
    #[test]
    fn zero_degrees_and_empty_native_batches_are_refused() {
        assert!(HostSchedule::new(&[(3, 2); 3], &[&[2, 0]]).is_err());
        assert!(HostSchedule::new(&[], &[&[2]]).is_err());
    }
}
