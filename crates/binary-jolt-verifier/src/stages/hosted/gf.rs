//! Binary multiplication's product member of the constraint sum-check.

#[cfg(test)]
use super::HostedMember;
use crate::points;
use crate::{
    domain::{StageDomain, Sum},
    error::BinaryJoltVerifierError,
};
use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_arith::FamilyKind;
use jolt_field::F128;
use jolt_verifier::VerifierError;

/// The first three values go to the gather. The last opens the committed product term.
#[derive(Clone, Debug)]
pub struct ProductEndpoint<V = F128> {
    pub family: FamilyKind,
    pub point: Vec<F128>,
    pub values: [V; 4],
}

pub fn rounds(records: &RecordEntries) -> impl Iterator<Item = (FamilyKind, usize)> + '_ {
    [FamilyKind::GfMultiply, FamilyKind::CarrylessMultiply]
        .into_iter()
        .filter_map(|family| {
            let capacity = records.family_capacity(family);
            Some((family, capacity.checked_sub(1)?.bit_width() as usize))
        })
}

pub fn degrees(rounds: usize) -> Vec<usize> {
    vec![3; rounds]
}

pub(crate) fn terminal<D: StageDomain>(
    domain: &mut D,
    tau: &[F128],
    point: &[F128],
    [a, b, virtual_product, high]: &[D::Value; 4],
) -> Result<Sum<D::Value>, BinaryJoltVerifierError> {
    let weight =
        points::eq(tau, point).map_err(|error| VerifierError::StageClaimSumcheckFailed {
            stage: "spartan.outer".to_owned(),
            reason: error.to_string(),
        })?;
    let mut term = Sum::new(domain.add(virtual_product, high));
    term.add_product(domain, a.clone(), b.clone())?;
    Ok(term.scale(domain, weight))
}

#[cfg(test)]
pub(crate) struct ProductCheck {
    pub tau: Vec<F128>,
    pub degrees: Vec<usize>,
    pub values: [F128; 4],
}

#[cfg(test)]
impl HostedMember for ProductCheck {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        F128::default()
    }

    fn absorbs_input(&self) -> bool {
        false
    }

    fn output_claims(&self) -> &[F128] {
        &self.values
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        use jolt_transcript::ClearDomain;
        terminal(&mut ClearDomain, &self.tau, point, &self.values)
            .map(|sum| sum.affine)
            .map_err(|error| VerifierError::StageClaimSumcheckFailed {
                stage: "spartan.outer".to_owned(),
                reason: error.to_string(),
            })
    }
}
