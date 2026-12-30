//! Geometry and public inputs of a folded bytecode run.

use binary_jolt_arith::Bytecode;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::stages::memory::bytecode::{
    MemoryBytecodeBatchChallenges, MemoryBytecodeBatchSumchecks,
};
use jolt_field::F128;

use super::host_public::CompactPublic;
#[cfg(test)]
use super::tests::SyntheticTables;
use super::{Geometry, ScheduleError};

/// The host scalars of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Scalars {
    /// Added to `R_pc` at the row of cycle 0.
    pub(super) entry: F128,
    /// Scales `R_pc`, which the scatter leaves unscaled.
    pub(super) next: F128,
    /// The membership selector's factor before any bind.
    pub(super) kappa: F128,
    /// The final PC's bytecode row.
    pub(super) final_index: usize,
}

#[derive(Debug)]
pub(super) enum PublicTables {
    Device(CompactPublic),
    #[cfg(test)]
    Synthetic(SyntheticTables),
}

#[derive(Debug)]
pub(super) struct BytecodeInputs {
    pub(super) geometry: Geometry,
    pub(super) scalars: Scalars,
    pub(super) tables: PublicTables,
}

impl BytecodeInputs {
    pub(super) fn new(
        batch: &MemoryBytecodeBatchSumchecks<F128>,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
        bytecode: &Bytecode,
    ) -> Result<Self, ScheduleError> {
        let shape = || ScheduleError::at(0, Failure::TableShape);
        let relation = &batch.bytecode_read_address;
        let challenges = &challenges.bytecode_read_address;
        let points = relation.public_points();
        let count = bytecode.rows().len();
        let log_t = points.r_3.len();
        let log_k = count.checked_ilog2().ok_or_else(shape)? as usize;
        let geometry = Geometry::new(log_t, log_k).ok_or_else(shape)?;
        let final_index = relation.final_index().map_err(|_| shape())?;
        let valid = count == geometry.rows()
            && [&points.r_3, &points.r_4, &points.r_5]
                .iter()
                .all(|point| point.len() == log_t)
            && final_index < count;
        valid.then_some(()).ok_or_else(shape)?;

        Ok(Self {
            geometry,
            tables: PublicTables::Device(CompactPublic::build(bytecode, relation, challenges)?),
            scalars: Scalars {
                entry: challenges.entry,
                next: challenges.next,
                kappa: challenges.kappa,
                final_index,
            },
        })
    }
}
