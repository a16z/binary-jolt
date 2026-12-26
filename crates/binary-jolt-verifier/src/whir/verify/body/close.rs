//! The masked close of a private walk (`specs/zk-whir.md`, "Affine base case
//! and closing"): the base case at the last level, its tagged positions and
//! the scalar close over the main rows of `m*`.

use super::*;
use crate::whir::base::{bind_scalars, bind_vector, draw_pair, BaseClose};
use crate::whir::code::coordinates;
use crate::whir::merkle::{Leaves, TreeTag};
use crate::whir::private_leaves::{private_leaf_values, BaseCase, LevelFold, TaggedRoot};
use crate::whir::sample::PaddedSamples;

/// The last private level's evidence after its folds: every private root's
/// sample pads in level order, the base case and its site's difficulty, the
/// tree's tag, the final positions' nonce and tuples, and the closing records
/// with their nonces.
pub struct MaskedTail<'a> {
    pub pads: &'a [PaddedSamples],
    pub base: &'a BaseClose,
    pub base_bits: Option<GrindBits>,
    pub tag: &'a TreeTag,
    pub nonce: Option<u32>,
    pub leaves: (&'a Leaves, &'a [DigestLanes]),
    pub rounds: &'a [[OpeningElement; 2]],
    pub nonces: &'a [Option<u32>],
}

impl Walk {
    /// `w_f` on the last level's rows `rows..rows + len`: the weight of every
    /// batch and mask past its `2^c` main coordinates, through the folds from
    /// its level. Batch `j` holds root `j`'s samples, weighing its carry and
    /// pads, and from `j = 1` level `j − 1`'s queries, weighing `λ^h·X_t(x_h')`
    /// for `2^c ≤ t < D`.
    fn suffix(
        &self,
        pads: &[PaddedSamples],
        rows: usize,
        len: usize,
    ) -> Result<Vec<OpeningElement>, WhirError> {
        let mut suffix = try_vec(WhirPart::FinalValues, len)?;
        suffix.resize(len, OpeningElement::zero());
        let fold = |offset: usize| {
            self.q
                .get(offset..)
                .ok_or(WhirError::ClosingIdentityMismatch)
        };
        for (j, (lambda, gamma, claims)) in self.batches.iter().enumerate() {
            let (fold, main) = (fold(claims.offset)?, 1usize << claims.c);
            let queried = j.checked_sub(1).map(|i| self.lanes(i)).transpose()?;
            let coefficients = queried.map_or(main, LaneDimensions::coefficients);
            let mut scale = *lambda;
            for &x in &claims.positions {
                let mut w = [OpeningElement::zero(); 32];
                let bits = coefficients.next_power_of_two().trailing_zeros() as usize;
                let w = w
                    .get_mut(..bits)
                    .ok_or(WhirError::ClosingIdentityMismatch)?;
                coordinates(self.domain, x, w)?;
                for t in main..coefficients {
                    let set = w.iter().enumerate().filter(|&(l, _)| t >> l & 1 == 1);
                    let value = set.fold(scale, |product, (_, &w)| product * w);
                    add_tail(&mut suffix, fold, rows, t, value)?;
                }
                scale *= *lambda;
            }
            let pads = pads.get(j).ok_or(WhirError::Shape {
                part: WhirPart::CommitSamples,
                expected: self.batches.len(),
                actual: pads.len(),
            })?;
            let mut scale = *gamma;
            for sample in 0..2 {
                for t in main as u64..pads.prefix() + 2 {
                    let value = scale * pads.weight(sample, t);
                    add_tail(&mut suffix, fold, rows, t as usize, value)?;
                }
                scale *= *gamma;
            }
        }
        for &(offset, epsilon, mask) in &self.masks {
            for (t, omega) in mask.entries() {
                add_tail(&mut suffix, fold(offset)?, rows, t, epsilon * omega)?;
            }
        }
        Ok(suffix)
    }

    /// Closes a private walk after its last level's folds. It binds the
    /// overflow and `μ_star, e_star`, checks the base site, draws the
    /// restricted pair and binds `m*, h_star`. It authenticates the final
    /// positions' tuples with their reconstructed masks, then runs the closing
    /// rounds from `σ* − ⟨m*[K:D], w_f[K:D]⟩` and checks the target against
    /// `m*[0:K]` and `w_f[0:K]` at the closing point.
    pub(in crate::whir::verify) fn close_masked<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        schedule: &Schedule,
        tail: MaskedTail<'_>,
        bridge: impl FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>,
    ) -> Result<(), WhirError> {
        let i = schedule.levels().len().saturating_sub(1);
        let level = schedule
            .levels()
            .get(i)
            .ok_or(WhirError::InvalidSchedule { level: i })?;
        let coefficients = self.lanes(i)?.coefficients();
        let closing = &schedule.parameters().closing_grind_bits;
        for actual in [tail.rounds.len(), tail.nonces.len(), closing.len()] {
            if actual != level.c {
                return Err(WhirError::Shape {
                    part: WhirPart::Rounds,
                    expected: level.c,
                    actual,
                });
            }
        }
        let BaseClose {
            overflow,
            scalars: [mu, e],
            nonce,
            masked,
            h,
        } = tail.base;
        bind_scalars(transcript, overflow, [*mu, *e])?;
        check_site(
            transcript,
            tail.base_bits,
            *nonce,
            WhirPhase::Batch,
            i + 1,
            0,
        )?;
        let domain = (self.domain, level.d);
        let [a, b] = draw_pair(transcript, coefficients, domain, &self.lane_rounds)?;
        bind_vector(transcript, masked, *h)?;
        let positions = Self::positions(transcript, level, i, tail.nonce)?;
        let root = TaggedRoot {
            suite: self.suite,
            root: &self.root,
            depth: level.d,
            tag: tail.tag,
            level: i,
        };
        let fold = LevelFold {
            rounds: &self.lane_rounds,
            coefficients,
            domain: self.domain,
            overflow,
        };
        let case = BaseCase {
            a,
            b,
            masked,
            h: *h,
        };
        let _values = private_leaf_values(&root, &positions, tail.leaves, &fold, Some(&case))?;
        let rows = 1usize << level.c;
        let (main, extra) = masked
            .split_at_checked(rows)
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        let suffix = self.suffix(tail.pads, rows, extra.len())?;
        let extra: OpeningElement = extra.iter().zip(&suffix).map(|(&m, &w)| m * w).sum();
        self.sigma = (OpeningElement::one() + a) * self.sigma + a * *mu + b * *e - extra;
        let records = tail.rounds.iter().copied().map(RoundRecord::Scalar);
        let site = RoundSite {
            phase: WhirPhase::Closing,
            level: schedule.levels().len(),
        };
        let _closing = self.rounds(records, tail.nonces, closing, transcript, site)?;
        let point = self
            .q
            .get(self.q.len().saturating_sub(level.c)..)
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        let expected = evaluate(main, point)? * (bridge(&self.q)? + self.weight(&self.q)?);
        record!(fields("whir.closing", &[self.sigma, expected]));
        if self.sigma != expected {
            return Err(WhirError::ClosingIdentityMismatch);
        }
        Ok(())
    }
}

/// Adds `value·eq(fold, t mod 2^|fold|)` to row `t >> |fold|`, counted from
/// `rows`, of `suffix`: flat coordinate `t` of a level after the folds of it
/// and every later level.
fn add_tail(
    suffix: &mut [OpeningElement],
    fold: &[OpeningElement],
    rows: usize,
    t: usize,
    value: OpeningElement,
) -> Result<(), WhirError> {
    let row = u32::try_from(fold.len())
        .ok()
        .and_then(|bits| t.checked_shr(bits))
        .unwrap_or(0);
    let slot = row.checked_sub(rows).and_then(|row| suffix.get_mut(row));
    let slot = slot.ok_or(WhirError::ClosingIdentityMismatch)?;
    let eq = fold.iter().enumerate().map(|(b, &q)| {
        if t >> b & 1 == 1 {
            q
        } else {
            OpeningElement::one() + q
        }
    });
    *slot += eq.fold(value, |product, factor| product * factor);
    Ok(())
}
