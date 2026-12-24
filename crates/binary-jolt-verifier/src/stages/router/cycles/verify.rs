//! The upstream inputs, the link draws and the advice coverage of the five cycle reductions.

use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

use super::ports::PortLinkDraws;
use super::router_cycle::{
    RouterCycleBranchInputClaims, RouterCycleCompareInputClaims, RouterCycleMemoryInputClaims,
    RouterCycleShiftInputClaims, RouterCycleVariantInputClaims,
};
use super::straddle::{StraddleDraws, StraddleValues};
use super::{
    RouterCyclesBatchChallenges, RouterCyclesBatchInputClaims, RouterCyclesBatchInputPoints,
    RouterCyclesBatchOutputClaims, RouterCyclesBatchOutputPoints, RouterCyclesBatchSumchecks,
};
use crate::commitment::BitsCommitmentScheme;
use crate::error::BinaryJoltVerifierError;
use crate::grinding::{PhaseSite, VectorChallenges};
use crate::points::PointsError;
use crate::proof::{RouterCycleValues, RouterFoldValues};
use crate::stages::router::slots::{self as router_slots, Output as ShortOutput};
use crate::stages::spartan::lane::Output as SpartanOuterBatchOutput;
use crate::statement::CheckedInputs;

/// Verified router-cycle cells consumed by batches `memory.read`, `memory.bytecode` and `reduce.cycles` at low-variable-first points.
pub struct Output {
    /// Word, kind and committed values consumed by batches `memory.read`, `memory.bytecode` and `reduce.cycles`.
    pub claims: RouterCyclesBatchOutputClaims<F128>,
    /// Inner-first, cycle-last cell points consumed by batches `memory.read`, `memory.bytecode` and `reduce.cycles`.
    pub points: RouterCyclesBatchOutputPoints<F128>,
    pub straddle: Option<(StraddleDraws, StraddleValues)>,
    /// The port links' draws, consumed by the Keccak early link and the late
    /// links of `reduce.ports`; empty without port links.
    pub ports: PortLinkDraws,
    /// `inc_link` when a port link owns it, reduced by `BitsReduction.IncLink`.
    pub port_inc_link: Option<F128>,
    /// Reflected source openings from the Xgf128 gather at the shared router point.
    pub reflected: Option<[F128; 3]>,
}

impl Output {
    /// Borrows the common cycle point read by batches `memory.read`, `memory.bytecode` and `reduce.cycles`.
    pub fn r_3(&self) -> &[F128] {
        &self.points.branch.branch
    }
}

/// Concrete cycle batch and its five consumed short folds.
pub struct Inputs {
    pub batch: RouterCyclesBatchSumchecks<F128>,
    pub claims: RouterCyclesBatchInputClaims<F128>,
    pub points: RouterCyclesBatchInputPoints<F128>,
}

/// Converts batch `spartan.outer`'s cycle suffix and batch `router.slots`'s router folds into cycle-batch inputs.
/// Short slots and cycle points are low-variable-first; invalid dimensions return `PointsError`.
pub fn from_upstream<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &ShortOutput,
) -> Result<Inputs, PointsError> {
    let r_1 = spartan_outer.r_1()?;
    if r_1.len() != checked.log_T() {
        return Err(PointsError::Dimension {
            expected: checked.log_T(),
            actual: r_1.len(),
        });
    }
    let batch = RouterCyclesBatchSumchecks::with_port_families(
        checked.layout(),
        r_1.to_vec(),
        router_slots.x.clone(),
        checked.families(),
        checked.port_links(),
    )?;
    let claims = input_values(&router_slots::verify::values(&router_slots.claims));
    let points = batch.input_points()?;
    Ok(Inputs {
        batch,
        claims,
        points,
    })
}

/// Converts the five canonical short wire folds to cycle input cells.
pub fn input_values(values: &RouterFoldValues) -> RouterCyclesBatchInputClaims<F128> {
    RouterCyclesBatchInputClaims {
        variant: RouterCycleVariantInputClaims {
            fold: values.variant,
        },
        shift: RouterCycleShiftInputClaims { fold: values.shift },
        memory: RouterCycleMemoryInputClaims {
            fold: values.memory,
        },
        compare: RouterCycleCompareInputClaims {
            fold: values.compare,
        },
        branch: RouterCycleBranchInputClaims {
            fold: values.branch,
        },
    }
}

/// Check the residual advice value after the binary gathers have removed their counts.
pub fn check_advice_coverage(
    values: &RouterCycleValues,
    count_m: F128,
) -> Result<(), VerifierError> {
    let counts: F128 = values.ports.flags.iter().map(|link| link.count).sum();
    if count_m + counts != values.advice.unwrap_or_default() {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: "router.cycles".to_owned(),
            reason: "advice coverage disagrees with Advice(r_3)".to_owned(),
        });
    }
    Ok(())
}

/// Draws the port and straddle link challenges before the first link input.
pub fn draw_links<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    batch: &RouterCyclesBatchSumchecks<F128>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<
    (
        RouterCyclesBatchChallenges<F128>,
        PortLinkDraws,
        Option<StraddleDraws>,
    ),
    BinaryJoltVerifierError,
> {
    if checked.hosting()?.link_groups().is_empty() {
        return Ok((
            batch.draw_challenges(transcript)?,
            PortLinkDraws::default(),
            None,
        ));
    }
    let (ports, straddle) = vectors.phase(transcript, PhaseSite::Link, |draws| {
        let mut draw = |group| draws.vector(group).map_err(BinaryJoltVerifierError::from);
        let ports = checked.port_links().draw_groups(&mut draw)?;
        let straddle = checked
            .layout()
            .configuration()
            .zicclsm()
            .then(|| StraddleDraws::draw_groups(checked.families().straddle_records(), &mut draw))
            .transpose()?;
        Ok::<_, BinaryJoltVerifierError>((ports, straddle))
    })?;
    Ok((batch.draw_challenges(transcript)?, ports, straddle))
}

// keep: (b) A lone Zbc table needs advice coverage but no reflected register openings.
#[cfg(test)]
#[test]
fn carryless_only_has_no_native_link() {
    use crate::proof::LinkPresence;
    use binary_jolt_arith::{Addon, Configuration};
    let presence = LinkPresence::of_exponents(Configuration::RV64I.with(Addon::Zbc), &[1]);
    assert!(presence.advice());
    assert!(!presence.gf);
    assert!(presence.binary);
}
