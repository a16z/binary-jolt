//! Shared helpers for BitZ bridge verification.

use super::bigint::neutral::{fold_runs, NeutralGather};
use super::claims::{SourceGather, SourceId, VirtualBitClaim};
use super::gather::SourceIndex;
pub use super::weights::MAX_TERMS;
use super::weights::{Omega, TableBits, TermBudget, COMPACT_TENSOR_LOG_LIMIT};
use super::{draw, failure};
use crate::domain::StageDomain;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// The compact tensor codec's field count and encoded length, before the
/// verifier allocates its point and table.
pub(crate) struct CompactTensorSize {
    pub entries: usize,
    pub bytes: usize,
}

impl CompactTensorSize {
    pub(crate) fn new(bits: TableBits, low_log: usize, point_len: usize) -> Option<Self> {
        let low_log = u32::try_from(low_log).ok()?;
        let entries = bits.width().checked_mul(1usize.checked_shl(low_log)?)?;
        if entries > 1 << COMPACT_TENSOR_LOG_LIMIT
            || point_len.checked_add(low_log as usize)? >= usize::BITS as usize
        {
            return None;
        }
        // Coefficient, start, point length, bit kind and table length.
        let header = size_of::<u128>() + 4 * size_of::<u64>();
        let bytes = point_len
            .checked_add(entries)?
            .checked_mul(size_of::<u128>())?
            .checked_add(header)?;
        Some(Self { entries, bytes })
    }
}

/// Each claim contributes its target once and its coefficient to every
/// source it reads. Only the sum of the hosted members is asserted.
#[track_caller]
pub(super) fn register_claim<'a, D: StageDomain>(
    domain: &D,
    gathers: &mut [SourceGather<D::Value>],
    slots: &SourceIndex,
    terms: impl Iterator<Item = (SourceId, &'a Omega)>,
    value: &D::Value,
    tiles: Option<(MOpcode, &RecordPlacement)>,
    lambda: F128,
) -> Result<(), VerifierError> {
    for (index, (source, omega)) in terms.enumerate() {
        let gather = gathers
            .get_mut(slots.slot(source)?)
            .ok_or_else(|| failure("missing source gather"))?;
        if let Some((opcode, placement)) = tiles {
            omega.add_on_tiles(opcode, placement, lambda, &mut gather.omega)?;
        } else {
            gather.omega.add_scaled(lambda, omega);
        }
        if index == 0 {
            gather.value = domain.add_scaled(&gather.value, value, lambda);
        }
    }
    Ok(())
}

/// Combines the M endpoints into one gather per source. With `neutral`, a zero-knowledge row
/// also folds each endpoint's tiled tensors at its opcode's neutral word into the runs of its
/// gather's `ν`, one correction per source with a nonzero neutral word, in gather order.
pub(super) fn combine_gathers<'a, D: StageDomain, T: FieldTranscript<F128>>(
    domain: &D,
    endpoints: impl Iterator<Item = (Option<MOpcode>, &'a VirtualBitClaim<D::Value>)>,
    placement: &RecordPlacement,
    budgets: &[(SourceId, TermBudget)],
    (transcript, mut neutral): (&mut T, Option<&mut Vec<NeutralGather>>),
) -> Result<Vec<SourceGather<D::Value>>, VerifierError> {
    let mut gathers = SourceGather::allocate(domain, budgets)?;
    let index = SourceIndex::new(gathers.iter().map(|g| g.source))?;
    for (opcode, endpoint) in endpoints {
        let slot = index.slot(endpoint.source)?;
        let before = gathers
            .get(slot)
            .map_or(0, |g| g.omega.table_tensors().len());
        register_claim(
            domain,
            &mut gathers,
            &index,
            std::iter::once((endpoint.source, &endpoint.omega)),
            &endpoint.value,
            opcode.map(|opcode| (opcode, placement)),
            draw(transcript)?,
        )?;
        let word = opcode.map_or(0, |opcode| m_neutral_word(opcode, endpoint.source));
        if let Some(corrections) = neutral.as_mut().filter(|_| word != 0) {
            let tensors = (gathers.get(slot))
                .and_then(|g| g.omega.table_tensors().get(before..))
                .ok_or_else(|| failure("missing source gather"))?;
            let position = match corrections.iter().position(|c| c.gather == slot) {
                Some(position) => position,
                None => {
                    corrections.push(NeutralGather {
                        gather: slot,
                        classes: vec![(0, Vec::new())],
                    });
                    corrections.len() - 1
                }
            };
            let runs = (corrections.get_mut(position))
                .and_then(|c| c.classes.first_mut())
                .map(|(_, runs)| runs)
                .ok_or_else(|| failure("missing neutral gather"))?;
            fold_runs(tensors, word, u64::MAX, runs)?;
        }
    }
    if let Some(corrections) = neutral {
        corrections.sort_by_key(|c| c.gather);
    }
    Ok(gathers)
}

/// The routed word of `opcode`'s neutral record ([`MOpcode::dummy`]) at `source`
/// (`specs/zk-hidden-shape.md`, "Neutral words at the endpoints").
pub(super) fn m_neutral_word(opcode: MOpcode, source: SourceId) -> u64 {
    let dummy = opcode.dummy();
    match source {
        SourceId::RdOut => dummy.rd,
        SourceId::ShouldBranch => u64::from(dummy.zero_divisor),
        // Only the division and remainder shapes, whose neutral record divides by zero, route
        // the position digits.
        SourceId::PositionOneHot(digit) if dummy.zero_divisor => {
            1 << ((u32::from(dummy.position) >> (3 * digit.get() as u32)) & 7)
        }
        SourceId::Rs1Value
        | SourceId::Rs2Value
        | SourceId::RdPreValue
        | SourceId::Rs1Hi
        | SourceId::Rs2Hi
        | SourceId::RdPreHi
        | SourceId::Branch
        | SourceId::JalrLowBit
        | SourceId::KeysDiffer
        | SourceId::Position(_)
        | SourceId::PositionOneHot(_)
        | SourceId::Advice
        | SourceId::Imm
        | SourceId::RamPre
        | SourceId::RamPost
        | SourceId::GlobalTag
        | SourceId::BigintLane => 0,
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the test builds valid digits")]
mod tests {
    use super::super::claims::Below;
    use super::*;

    // keep: (c) the neutral routed words match the table of `specs/zk-hidden-shape.md`: all ones
    // at `RdOut` for the four divisions, one at `ShouldBranch` and at both position digits for
    // the eight division and remainder opcodes, and zero for the multiplications.
    #[test]
    fn m_neutral_words_match_the_table() {
        for opcode in MOpcode::ALL {
            let divides = matches!(
                opcode,
                MOpcode::DIV | MOpcode::DIVU | MOpcode::DIVW | MOpcode::DIVUW
            );
            let remainder = matches!(
                opcode,
                MOpcode::REM | MOpcode::REMU | MOpcode::REMW | MOpcode::REMUW
            );
            let flag = u64::from(divides || remainder);
            let digits = (0..2).map(|d| (SourceId::PositionOneHot(Below::new(d).unwrap()), flag));
            let rd = (SourceId::RdOut, if divides { u64::MAX } else { 0 });
            let words = [rd, (SourceId::ShouldBranch, flag), (SourceId::Rs2Value, 0)];
            for (source, word) in words.into_iter().chain(digits) {
                assert_eq!(
                    m_neutral_word(opcode, source),
                    word,
                    "{opcode:?} {source:?}"
                );
            }
        }
    }
}
