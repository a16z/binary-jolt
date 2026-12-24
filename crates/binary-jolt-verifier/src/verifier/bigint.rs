//! Combine trace gathers at the shared router cycle point.

use crate::stages::reduce::cycles::bits_reduction::BitsColumnClaim;
use jolt_field::F128;

pub fn merge_columns(
    first: Option<BitsColumnClaim<F128>>,
    second: Option<BitsColumnClaim<F128>>,
) -> Option<BitsColumnClaim<F128>> {
    match (first, second) {
        (Some(mut first), Some(second)) => {
            first.value += second.value;
            first.support.extend(second.support);
            Some(first)
        }
        (first, second) => first.or(second),
    }
}
