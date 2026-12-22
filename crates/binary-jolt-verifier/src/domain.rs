//! Private stage values and their original transcript messages.

use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::field::add_product;
use crate::ids::{ChallengeId, DerivedId, FamilyExpr, OpeningId};
use crate::stages::append_output_values;
use binary_jolt_transcript::event::EventId;
use jolt_field::F128;
use jolt_protocol_traits::{claims::SumcheckChallenges, expr::Source};
use jolt_transcript::{ClaimDomain, ClearDomain, Transcript};
use jolt_verifier::VerifierError;
use std::borrow::Cow;

type Read<T> = Result<T, BinaryJoltVerifierError>;

/// A vector whose original wire message is absorbed after the terminal check.
pub struct Bound<V> {
    pub values: Vec<V>,
    wire: Vec<F128>,
}

/// A private read consumes one sent field, including scheduled zeros. Aliases
/// clone a value instead. Only the original message may enter the transcript.
pub trait StageDomain: ClaimDomain<F128> {
    fn private(&mut self, wire: F128) -> Read<Self::Value>;

    /// Preserve the stage's mismatch error for clear comparisons.
    fn error(
        error: Self::Error,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError;

    fn private_array<const N: usize>(&mut self, wire: [F128; N]) -> Read<[Self::Value; N]> {
        let mut values = std::array::from_fn(|_| self.constant(F128::default()));
        for (slot, lane) in values.iter_mut().zip(wire) {
            *slot = self.private(lane)?;
        }
        Ok(values)
    }

    fn coefficients<'a>(&mut self, wire: &'a [F128]) -> Read<Cow<'a, [Self::Value]>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(wire.len())
            .map_err(|_| ProofDecodeError::Length)?;
        for &lane in wire {
            values.push(self.private(lane)?);
        }
        Ok(Cow::Owned(values))
    }

    fn private_vector(&mut self, wire: Vec<F128>) -> Read<Bound<Self::Value>> {
        let values = self.coefficients(&wire)?.into_owned();
        Ok(Bound { values, wire })
    }

    fn public_vector(&self, wire: Vec<F128>) -> Bound<Self::Value> {
        Bound {
            values: wire.iter().map(|&v| self.constant(v)).collect(),
            wire,
        }
    }

    fn wire<'a>(&self, bound: &'a Bound<Self::Value>) -> &'a [F128] {
        &bound.wire
    }

    /// Retain messages for absorption after a terminal check. Clear endpoints
    /// already contain the wire fields in order.
    fn defer_wire(&self, saved: &mut Vec<F128>, fields: &[F128]) {
        saved.extend_from_slice(fields);
    }

    fn append_deferred<'a>(
        &self,
        transcript: &mut impl Transcript,
        saved: &[F128],
        _endpoints: impl Iterator<Item = &'a [Self::Value]>,
    ) where
        Self::Value: 'a,
    {
        append_output_values(transcript, saved);
    }

    fn add_scaled(&self, base: &Self::Value, value: &Self::Value, weight: F128) -> Self::Value {
        self.add(base, &self.scale(value, weight))
    }

    /// Leave final products pending until the weighted batch equality.
    fn accumulate(
        &mut self,
        sum: &mut Sum<Self::Value>,
        x: Self::Value,
        y: Self::Value,
    ) -> Read<()> {
        sum.pairs.push((x, y));
        Ok(())
    }

    /// Names the sent vector that the next private reads decode. A domain
    /// that undoes per-element transformations keys them by this identity.
    fn receive(&mut self, _event: &EventId<'_>) {}

    fn record_scalar(&self, _label: &'static str, _value: &Self::Value) {}
    fn record_reduction(&self, _value: &Self::Value, _point: &[F128]) {}
}

impl StageDomain for ClearDomain {
    fn private(&mut self, wire: F128) -> Read<F128> {
        Ok(wire)
    }

    fn error(
        _: Self::Error,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError {
        mismatch()
    }

    fn private_array<const N: usize>(&mut self, wire: [F128; N]) -> Read<[F128; N]> {
        Ok(wire)
    }

    fn coefficients<'a>(&mut self, wire: &'a [F128]) -> Read<Cow<'a, [F128]>> {
        Ok(Cow::Borrowed(wire))
    }

    fn private_vector(&mut self, wire: Vec<F128>) -> Read<Bound<F128>> {
        Ok(self.public_vector(wire))
    }

    fn public_vector(&self, values: Vec<F128>) -> Bound<F128> {
        Bound {
            values,
            wire: Vec::new(),
        }
    }

    fn wire<'a>(&self, bound: &'a Bound<F128>) -> &'a [F128] {
        &bound.values
    }

    fn defer_wire(&self, _: &mut Vec<F128>, _: &[F128]) {}

    fn append_deferred<'a>(
        &self,
        transcript: &mut impl Transcript,
        _: &[F128],
        endpoints: impl Iterator<Item = &'a [F128]>,
    ) where
        Self::Value: 'a,
    {
        for fields in endpoints {
            append_output_values(transcript, fields);
        }
    }

    fn add_scaled(&self, base: &F128, value: &F128, weight: F128) -> F128 {
        add_product(*base, weight, *value)
    }

    fn accumulate(&mut self, sum: &mut Sum<F128>, x: F128, y: F128) -> Read<()> {
        sum.affine += x * y;
        Ok(())
    }

    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    fn record_scalar(&self, label: &'static str, value: &F128) {
        record!(scalar(label, *value));
    }
    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    fn record_reduction(&self, value: &F128, point: &[F128]) {
        record!(reduction(*value, point));
    }
}

/// The affine remainder and the ordered final pairs of one terminal equation.
pub struct Sum<V> {
    pub affine: V,
    pairs: Vec<(V, V)>,
}

impl<V: Clone> Sum<V> {
    pub fn new(affine: V) -> Self {
        Self {
            affine,
            pairs: Vec::new(),
        }
    }

    pub fn add_scaled(&mut self, domain: &impl StageDomain<Value = V>, value: &V, weight: F128) {
        self.affine = domain.add_scaled(&self.affine, value, weight);
    }

    pub fn add_product(
        &mut self,
        domain: &mut impl StageDomain<Value = V>,
        x: V,
        y: V,
    ) -> Read<()> {
        domain.accumulate(self, x, y)
    }

    pub fn scale(mut self, domain: &impl StageDomain<Value = V>, weight: F128) -> Self {
        self.affine = domain.scale(&self.affine, weight);
        for (_, right) in &mut self.pairs {
            *right = domain.scale(right, weight);
        }
        self
    }

    pub(crate) fn include(
        &mut self,
        domain: &impl StageDomain<Value = V>,
        term: &Self,
        weight: F128,
    ) {
        self.add_scaled(domain, &term.affine, weight);
        self.pairs.extend(
            term.pairs
                .iter()
                .map(|(x, y)| (x.clone(), domain.scale(y, weight))),
        );
    }

    pub(crate) fn check<D: StageDomain<Value = V>>(
        self,
        domain: &mut D,
        target: &V,
    ) -> Result<(), D::Error> {
        let target = domain.add(target, &self.affine);
        let mut pairs = self.pairs.into_iter();
        match pairs.next() {
            Some(first) => domain.products_into(first, pairs.collect(), target),
            None => domain.check_zero(target),
        }
    }
}

/// A derived leaf may include a private claim from an earlier stage.
pub(crate) enum Factor<V> {
    Public(F128),
    Private(V),
}

pub(crate) fn affine<D: StageDomain>(
    domain: &D,
    expression: &FamilyExpr<F128>,
    opening: impl FnMut(&OpeningId) -> Option<D::Value>,
    challenges: &impl SumcheckChallenges<F128, ChallengeId>,
    mut derive: impl FnMut(&DerivedId) -> Result<F128, VerifierError>,
) -> Result<D::Value, VerifierError> {
    affine_with(domain, expression, opening, challenges, |id| {
        derive(id).map(Factor::Public)
    })
}

pub(crate) fn affine_with<D: StageDomain>(
    domain: &D,
    expression: &FamilyExpr<F128>,
    mut opening: impl FnMut(&OpeningId) -> Option<D::Value>,
    challenges: &impl SumcheckChallenges<F128, ChallengeId>,
    mut derive: impl FnMut(&DerivedId) -> Result<Factor<D::Value>, VerifierError>,
) -> Result<D::Value, VerifierError> {
    let mut sum = domain.constant(F128::default());
    for term in &expression.terms {
        let mut weight = term.coefficient;
        let mut private = None;
        for source in &term.factors {
            let factor = match source {
                Source::Opening(id) => Factor::Private(
                    opening(id).ok_or(VerifierError::MissingOpeningClaim { id: (*id).into() })?,
                ),
                Source::Challenge(id) => Factor::Public(
                    challenges
                        .resolve_challenge(id)
                        .ok_or(VerifierError::MissingStageClaimChallenge { id: (*id).into() })?,
                ),
                Source::Derived(id) => derive(id)?,
            };
            match factor {
                Factor::Public(value) => weight *= value,
                Factor::Private(value) => {
                    if private.replace(value).is_some() {
                        return Err(VerifierError::StageClaimSumcheckFailed {
                            stage: "affine".to_owned(),
                            reason: "a term contains two private factors".to_owned(),
                        });
                    }
                }
            }
        }
        let value = private.map_or_else(|| domain.constant(weight), |v| domain.scale(&v, weight));
        sum = domain.add(&sum, &value);
    }
    Ok(sum)
}
