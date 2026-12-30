//! Checked stride-32 port specialization for Straddle, Sponge, Short and
//! Xbigint late port families over `cuda/device/hosted_records.cu`.
//!
//! Preserves the 16-wide generic hosted-records engine ([`super::MAX_WIDTH`])
//! untouched while extending port rounds, partials and reply interpolation to
//! stride 32.

pub mod compact;
mod launch;
pub mod lower;
pub mod projection;

#[cfg(test)]
mod tests;

pub use lower::{
    schedule_member_dag, CompactPortFamilyImage, CompactPortMemberImage, CompactRoundMembers,
    ScheduledMemberDag,
};
pub use projection::{
    pushed_view_count, PortProjectionCapacities, PortProjectionPlan, PortSourceBinding,
    ResidentPortProjection,
};

use binary_jolt_verifier::stages::reduce::ports::PortFamily;

use compact::{COMPACT_MAX_BLOCKS, COMPACT_PORT_STRIDE};

use super::HostedRecordError;

/// Sample, partial and reply stride of the port specialization (degrees `0..=31`).
pub const PORT_STRIDE: usize = COMPACT_PORT_STRIDE;
/// Largest round degree supported by the stride-32 port specialization.
pub const PORT_MAX_DEGREE: usize = PORT_STRIDE - 1;
/// Maximum block partials per active member in `port_family_round` (`5,242,880 B` shared at 10 members).
pub const COMPACT_PORT_MAX_BLOCKS: usize = COMPACT_MAX_BLOCKS;

/// Validates that a standalone family's verifier [`PortFamily`] degrees fit stride 32.
pub fn check_family_degrees(
    family: &PortFamily,
    degrees: &[Vec<usize>],
) -> Result<(), HostedRecordError> {
    if degrees.is_empty() {
        return Err(HostedRecordError::Shape("empty port family degrees"));
    }
    let max_rounds = family.lane_bits() + family.records;
    for member in degrees {
        if member.len() > max_rounds {
            return Err(HostedRecordError::Shape(
                "member rounds exceed family rounds",
            ));
        }
        for (round, &degree) in member.iter().enumerate() {
            if degree == 0 || degree > PORT_MAX_DEGREE {
                return Err(HostedRecordError::Degree {
                    round,
                    needed: degree,
                    degree: PORT_MAX_DEGREE,
                });
            }
        }
    }
    Ok(())
}
