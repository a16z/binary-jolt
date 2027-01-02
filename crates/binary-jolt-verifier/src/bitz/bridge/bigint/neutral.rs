//! The neutral-word correction of a zero-knowledge row's gathers (`specs/zk-hidden-shape.md`,
//! "Neutral words at the endpoints").

use super::super::weights::OmegaTensor;
use super::super::{failure, ports::OffsetGather};
use super::RegisteredBigint;
use crate::bitz::bigint::BigintPlacement;
use crate::bitz::plan::IntegerClass;
use crate::domain::{ActivityRuns, StageDomain};
use crate::points::eq_index;
use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use jolt_field::{Zero, F128};
use jolt_verifier::VerifierError;

/// One gather's correction: its index and, per class ordinal, the local activity runs
/// `(first, point, scale)` whose weighted activity is `ν = Σ_i Ω(i) a_i`.
pub struct NeutralGather {
    pub gather: usize,
    pub classes: Vec<(usize, ActivityRuns)>,
}

impl NeutralGather {
    /// `Σ_(i < B) Ω(i)`, the sum of the run scales, since `Σ_x eq(point, x) = 1`.
    pub fn public_sum(&self) -> F128 {
        let runs = self.classes.iter().flat_map(|(_, runs)| runs);
        runs.map(|(_, _, scale)| *scale).sum()
    }

    /// The gather's target `V − (Σ_i Ω(i) − ν)` for its sent `nu`.
    pub fn corrected<D: StageDomain>(
        &self,
        domain: &D,
        value: &D::Value,
        nu: &D::Value,
    ) -> D::Value {
        let value = domain.add(value, nu);
        domain.add(&value, &domain.constant(self.public_sum()))
    }

    /// The runs of every class, for an M gather whose one class holds the global M ranks.
    pub fn runs(&self) -> ActivityRuns {
        self.classes
            .iter()
            .flat_map(|(_, runs)| runs.iter().cloned())
            .collect()
    }

    /// `ν` of an M gather when each opcode's activity is its prefix of `live(opcode)` ranks,
    /// each run lying inside one capacity tile of `placement`.
    pub fn m_prefix_value(
        &self,
        placement: &RecordPlacement,
        live: impl Fn(MOpcode) -> u64,
    ) -> Result<F128, VerifierError> {
        let mut value = F128::zero();
        for (first, point, scale) in self.classes.iter().flat_map(|(_, runs)| runs) {
            let tile = (placement.tiles().iter())
                .find(|t| t.global_start <= *first && *first - t.global_start < 1 << t.log_size)
                .ok_or_else(|| failure("an M neutral run leaves the capacity tiles"))?;
            let rank = tile.local_start + (*first - tile.global_start);
            let active = live(tile.class_id)
                .saturating_sub(rank)
                .min(1 << point.len());
            value += *scale * super::prefix_mass(point, active as usize)?;
        }
        Ok(value)
    }

    /// `ν` when each class's activity is its prefix of `live(ordinal)` ranks.
    pub fn prefix_value(&self, live: impl Fn(usize) -> u64) -> Result<F128, VerifierError> {
        let mut value = F128::zero();
        for (ordinal, runs) in &self.classes {
            for (first, point, scale) in runs {
                let span = 1u64 << point.len();
                let active = live(*ordinal).saturating_sub(*first).min(span);
                value += *scale * super::prefix_mass(point, active as usize)?;
            }
        }
        Ok(value)
    }
}

/// Appends to `runs` the local activity runs whose weighted activity over the ranks below
/// `capacity` is `Σ_i Ω(i) a_i`, for `tensors` folded at the neutral `word`:
/// `Ω(i) = Σ_t c_t F_t(low(i)) eq(v_t, high(i))` with `F_t(l) = Σ_b T_t(l, b) word_b`.
pub(in crate::bitz::bridge) fn fold_runs<'t>(
    tensors: impl IntoIterator<Item = &'t OmegaTensor>,
    word: u64,
    capacity: u64,
    runs: &mut ActivityRuns,
) -> Result<(), VerifierError> {
    let bit = |value: usize, b: usize| F128::from_raw(u128::from((value >> b) & 1 == 1));
    for tensor in tensors {
        let folded: Vec<F128> = (tensor.bit_tables())
            .map(|row| {
                let set = row.iter().enumerate().filter(|(b, _)| (word >> b) & 1 == 1);
                tensor.coefficient * set.map(|(_, &t)| t).sum::<F128>()
            })
            .collect();
        let low = tensor.low_log();
        let start = tensor.start() as u64;
        let point = tensor.point();
        let window = u32::try_from(tensor.local_log())
            .ok()
            .and_then(|n| 1u64.checked_shl(n));
        let window = window.ok_or_else(|| failure("weight window too wide"))?;
        let end = start.saturating_add(window).min(capacity);
        let eq = |point: &[F128], index: u64| {
            eq_index(point, index as usize).map_err(|e| failure(e.to_string()))
        };
        for (offset, log) in ranges(end.saturating_sub(start)) {
            let log = log as usize;
            if log >= low {
                let (inner, outer) = (point.split_at_checked(log - low))
                    .ok_or_else(|| failure("a span leaves its weight window"))?;
                let scale = eq(outer, offset >> log)?;
                for (l, &f) in folded.iter().enumerate().filter(|(_, f)| !f.is_zero()) {
                    let mut at: Vec<F128> = (0..low).map(|b| bit(l, b)).collect();
                    at.extend_from_slice(inner);
                    runs.push((start + offset, at, f * scale));
                }
            } else {
                for x in offset..offset + (1 << log) {
                    let f = folded.get((x as usize) & ((1 << low) - 1)).copied();
                    let f = f.ok_or_else(|| failure("a tile leaves its low weight table"))?;
                    if !f.is_zero() {
                        runs.push((start + x, Vec::new(), f * eq(point, x >> low)?));
                    }
                }
            }
        }
    }
    Ok(())
}

impl<V> RegisteredBigint<V> {
    /// The RAM gathers whose weights meet a class with a nonzero neutral word, in gather
    /// order, each with its activity runs by class. Which gathers are listed depends on the
    /// reserved classes only, never on the draws: a gather whose folded weights vanish keeps
    /// its empty runs.
    pub fn neutral_gathers(
        &self,
        placement: &BigintPlacement,
    ) -> Result<Vec<NeutralGather>, VerifierError> {
        let mut corrections = Vec::new();
        for (index, gather) in self.gathers.iter().enumerate() {
            let classes = neutral_classes(gather, placement)?;
            if !classes.is_empty() {
                corrections.push(NeutralGather {
                    gather: index,
                    classes,
                });
            }
        }
        Ok(corrections)
    }

    /// Replaces gather `correction.gather`'s target `V` by `V − (Σ_i Ω(i) − ν)` for its
    /// sent `nu`.
    pub fn correct_neutral<D: StageDomain<Value = V>>(
        &mut self,
        domain: &D,
        correction: &NeutralGather,
        nu: &V,
    ) -> Result<(), VerifierError> {
        let gather = (self.gathers.get_mut(correction.gather))
            .ok_or_else(|| failure("missing neutral gather"))?;
        gather.value = correction.corrected(domain, &gather.value, nu);
        Ok(())
    }
}

/// The neutral record's routed words of class `ordinal`, its operands then its result, which
/// the RAM gathers index by word offset.
pub fn routed_neutral(ordinal: usize) -> Option<Vec<u64>> {
    let class = IntegerClass::bigint_arithmetic(ordinal)?;
    let neutral = BigintClass::new(class.flavour()).dummy();
    let (words, advice) = (neutral.logical_words(), neutral.advice_words().len());
    words
        .get(..words.len().checked_sub(advice)?)
        .map(<[u64]>::to_vec)
}

fn neutral_classes<V>(
    gather: &OffsetGather<V>,
    placement: &BigintPlacement,
) -> Result<Vec<(usize, ActivityRuns)>, VerifierError> {
    let mut classes: Vec<(usize, ActivityRuns)> = Vec::new();
    for (provider, offset, omega) in gather.port_weights() {
        let ordinal = provider
            .bigint_ordinal()
            .ok_or_else(|| failure("unexpected neutral provider"))?;
        let placed = (placement.classes().iter())
            .find(|class| class.ordinal() == ordinal)
            .ok_or_else(|| failure("unregistered bigint class"))?;
        let routed = routed_neutral(ordinal).ok_or_else(|| failure("unregistered bigint class"))?;
        let word = *routed
            .get(offset)
            .ok_or_else(|| failure("unexpected bigint word offset"))?;
        if word == 0 {
            continue;
        }
        if !classes.iter().any(|(o, _)| *o == ordinal) {
            classes.push((ordinal, Vec::new()));
        }
        let runs = (classes.iter_mut().find(|(o, _)| *o == ordinal))
            .map(|(_, runs)| runs)
            .ok_or_else(|| failure("neutral class"))?;
        fold_runs(omega.table_tensors(), word, placed.capacity(), runs)?;
    }
    Ok(classes)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "the test builds valid tensors"
)]
mod tests {
    use super::*;
    use crate::bitz::bigint::BigintClassPlacement;
    use crate::bitz::bridge::claims::SourceId;
    use crate::bitz::bridge::ports::PortProvider;
    use crate::bitz::bridge::weights::{Omega, TableBits};
    use crate::bitz::plan::BIGINT_CLASSES;

    // keep: (b) A gather whose folded weights vanish at the draws still corrects its class, with
    // no run, so the width of `bigint.neutral` does not depend on the challenges.
    #[test]
    fn vanishing_weights_keep_the_gather() {
        let ordinal = (0..BIGINT_CLASSES)
            .find(|&o| routed_neutral(o).is_some_and(|w| w[0] != 0))
            .unwrap();
        let class = BigintClassPlacement {
            ordinal,
            live: 0,
            rects: Vec::new(),
            pointer: None,
            ports: None,
        };
        let placement = BigintPlacement {
            counts: [0; BIGINT_CLASSES],
            classes: vec![class],
        };
        let tensor = OmegaTensor::new(0, Vec::new(), TableBits::Word, vec![F128::from_raw(1); 64]);
        let omega = Omega::tensors(vec![tensor.unwrap()]).unwrap();
        let mut gather = OffsetGather::<F128>::new(SourceId::RamPre);
        let provider = PortProvider::Bigint(ordinal);
        gather
            .add_port_weight(provider, 0, F128::zero(), &omega)
            .unwrap();
        let classes = neutral_classes(&gather, &placement).unwrap();
        assert!(matches!(&classes[..], [(o, runs)] if *o == ordinal && runs.is_empty()));
    }

    // keep: (c) The activity runs weigh each rank by the folded tensor, inside the tensor's
    // window and below the capacity only, for word and scalar tables at any aligned start, and
    // a zero coefficient folds to no run.
    #[test]
    fn folded_runs_match_the_dense_weight() {
        let point = vec![F128::from_raw(7), F128::from_raw(11)];
        let word = 0b1011_0001u64;
        for (start, bits, width, coefficient) in [
            (0, TableBits::Word, 64, 3),
            (16, TableBits::Word, 64, 3),
            (16, TableBits::Scalar, 1, 5),
            (0, TableBits::Word, 64, 0),
        ] {
            let table: Vec<F128> = (1..=4 * width as u128).map(F128::from_raw).collect();
            let tensor = OmegaTensor::new(start, point.clone(), bits, table.clone()).unwrap();
            let c = F128::from_raw(coefficient);
            let omega = Omega::tensors(vec![tensor.scaled(c)]).unwrap();
            for capacity in [32, 29, 19, 13, 3, 0] {
                let mut runs = Vec::new();
                fold_runs(omega.table_tensors(), word, capacity, &mut runs).unwrap();
                assert!(coefficient != 0 || runs.is_empty());
                for rank in 0..32u64 {
                    let local = rank.wrapping_sub(start as u64);
                    let expected = if rank < capacity && local < 16 {
                        let (l, h) = ((local % 4) as usize, local / 4);
                        let set = (0..width).filter(|b| (word >> b) & 1 == 1);
                        let f: F128 = set.map(|b| table[width * l + b]).sum();
                        c * f * eq_index(&point, h as usize).unwrap()
                    } else {
                        F128::zero()
                    };
                    let actual: F128 = (runs.iter())
                        .filter(|(first, at, _)| (*first..*first + (1 << at.len())).contains(&rank))
                        .map(|(first, at, scale)| {
                            *scale * eq_index(at, (rank - first) as usize).unwrap()
                        })
                        .sum();
                    assert_eq!(
                        actual, expected,
                        "start {start} capacity {capacity} rank {rank}"
                    );
                }
            }
        }
    }
}
