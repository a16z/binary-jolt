//! Advice coverage with port flag families and Xbigint classes.

use crate::bitz::bigint::BigintPlacement;
use crate::bitz::bridge::bigint::BigintCycleValues;
use crate::proof::RouterCycleValues;
use crate::domain::{clear, StageDomain};
use crate::error::BinaryJoltVerifierError;
use crate::stages::router::cycles::verify::{advice_mismatch, advice_residual};

/// The bigint placement and the bridge's cycle values whose port-mode classes
/// join the advice coverage equation; `None` without a bigint bridge.
pub type PortClasses<'a> = Option<(&'a BigintPlacement, &'a BigintCycleValues)>;

/// `count_M + Σ_c count_c + count_Cl + count_Gf + Σ_P count_P = Advice(r_3)`
/// over `domain`, failing with the advice mismatch passed through `wrap`, where `advice_residual` adds
/// each `count_P` from `values.ports`. `Σ_c count_c` reads the bridge's
/// coverage tail at its port-mode classes, which cross as `"class counts"`;
/// the bridge's record reductions authenticate each `count_c`.
pub fn check_port_advice_coverage<D: StageDomain>(
    domain: &mut D,
    (values, count_m): (&RouterCycleValues<D::Value>, D::Value),
    bigint: PortClasses<'_>,
    wrap: impl FnOnce(BinaryJoltVerifierError) -> BinaryJoltVerifierError,
) -> Result<(), BinaryJoltVerifierError> {
    let count = match bigint {
        Some((placement, cycle)) => {
            let classes = clear(cycle.class_counts(placement), "class counts")?;
            domain.add(&count_m, &classes)
        }
        None => count_m,
    };
    let residual = advice_residual(domain, values, count);
    domain
        .check_zero(residual)
        .map_err(|error| D::error(error, || wrap(advice_mismatch().into())))
}
