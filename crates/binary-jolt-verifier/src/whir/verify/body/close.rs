//! The transitions and masked close of a private walk (`specs/zk-whir.md`,
//! "Opening event order" and "Affine base case and closing"): each nonfinal
//! level's next root and padded samples, the base case at the last level,
//! the tagged positions and the scalar close over the main rows of `m*`.

use super::*;
use crate::points::eq_index;
use crate::whir::base::{bind_scalars, bind_vector, draw_pair, BaseClose};
use crate::whir::code::coordinates;
use crate::whir::merkle::{Leaves, TreeTag};
use crate::whir::private_leaves::{private_leaf_values, BaseCase, LevelFold, TaggedRoot};
use crate::whir::wire::WhirLevelMessage;

/// A nonfinal private level's evidence after its folds: the next root, the
/// level's overflow, the next root's sample answers, this level's tag, the
/// positions' nonce and the opened tuples.
pub struct Transition<'a> {
    pub root: Digest,
    pub overflow: &'a [OpeningElement],
    pub answers: [OpeningElement; 2],
    pub tag: &'a TreeTag,
    pub nonce: Option<u32>,
    pub leaves: (&'a Leaves, &'a [DigestLanes]),
}

/// The last private level's evidence after its folds: level 0's initial
/// weights on its carried fields, the base case, the tree's tag, the final
/// positions' nonce and tuples, and the closing records with their nonces.
pub struct MaskedTail<'a> {
    pub carried: &'a [OpeningElement],
    pub base: &'a BaseClose,
    pub tag: &'a TreeTag,
    pub nonce: Option<u32>,
    pub leaves: (&'a Leaves, &'a [DigestLanes]),
    pub rounds: &'a [[OpeningElement; 2]],
    pub nonces: &'a [Option<u32>],
}

/// The packing claim a private opening starts from (`specs/zk-whir.md`,
/// "Affine opening at a private level"): its target `σ`, level 0's weights on
/// its carried fields and `main`, the multilinear evaluation of its weight on
/// level 0's main coordinates.
pub struct PrivateClaim<'a, M> {
    pub sigma: OpeningElement,
    pub carried: &'a [OpeningElement],
    pub main: M,
}

impl OpeningBody<'_, '_> {
    /// Walks an owned private opening from level 0's folds under one tag per
    /// tree: each nonfinal level's transition, then the masked close.
    pub(in crate::whir::verify) fn run_private<T, M>(
        self,
        transcript: &mut T,
        entry: Entry,
        claim: PrivateClaim<'_, M>,
        tags: &[TreeTag],
    ) -> Result<(), WhirError>
    where
        T: FieldTranscript<F128>,
        M: FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>,
    {
        let (schedule, invalid) = (self.schedule, WhirError::InvalidSchedule { level: 0 });
        let Evidence::Owned(proof) = self.proof else {
            return Err(invalid);
        };
        let mut walk = Walk::new(self.state, schedule, entry, claim.sigma)?;
        let levels = schedule.levels().iter().zip(&proof.levels).zip(tags);
        for (i, ((level, evidence), tag)) in levels.enumerate() {
            walk.enter(transcript, schedule, i, evidence.mask, evidence.batch_nonce)?;
            let (rounds, nonces) = (&evidence.rounds, &evidence.round_nonces);
            walk.fold(transcript, level, i, rounds, nonces)?;
            let (leaves, nonce) = (
                (&evidence.leaves, evidence.digests.as_slice()),
                evidence.nonce,
            );
            match &evidence.message {
                WhirLevelMessage::Intermediate {
                    root,
                    overflow,
                    values,
                } => {
                    let answers =
                        <[OpeningElement; 2]>::try_from(values.as_slice()).map_err(|_| {
                            WhirError::Shape {
                                part: WhirPart::LaneValues,
                                expected: 2,
                                actual: values.len(),
                            }
                        })?;
                    let evidence = Transition {
                        root: *root,
                        overflow,
                        answers,
                        tag,
                        nonce,
                        leaves,
                    };
                    walk.transition(transcript, schedule, i, evidence)?;
                }
                WhirLevelMessage::Base(base) => {
                    let tail = MaskedTail {
                        carried: claim.carried,
                        base,
                        tag,
                        nonce,
                        leaves,
                        rounds: &proof.closing_rounds,
                        nonces: &proof.closing_nonces,
                    };
                    return walk.close_masked(transcript, schedule, tail, claim.main);
                }
                WhirLevelMessage::Final { .. } => break,
            }
        }
        Err(invalid)
    }
}

impl Walk {
    /// Leaves private level `i` after its folds: binds the next root and the
    /// overflow, draws the next root's points and pad matrix, binds its
    /// answers, then opens level `i`'s tree and defers the query claims with
    /// the padded samples to the next level's entry.
    pub(in crate::whir::verify) fn transition<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        schedule: &Schedule,
        i: usize,
        evidence: Transition<'_>,
    ) -> Result<(), WhirError> {
        let level = schedule
            .levels()
            .get(i)
            .ok_or(WhirError::InvalidSchedule { level: i })?;
        let (lanes, next) = (*self.lanes(i)?, *self.lanes(i + 1)?);
        absorb(transcript, &Digest256(evidence.root));
        absorbed_root!(&evidence.root);
        append_elements(transcript, evidence.overflow)?;
        let pads = PaddedSamples::draw(transcript, next.prefix())?;
        append_elements(transcript, &evidence.answers)?;
        let samples = pads.points().into_iter().zip(evidence.answers).collect();
        let positions = Self::positions(transcript, level, i, evidence.nonce)?;
        let root = TaggedRoot {
            suite: self.suite,
            root: &self.root,
            depth: level.d,
            tag: evidence.tag,
            level: i,
        };
        let fold = LevelFold {
            rounds: &self.lane_rounds,
            coefficients: lanes.coefficients(),
            domain: self.domain,
            overflow: evidence.overflow,
        };
        let values = private_leaf_values(&root, &positions, evidence.leaves, &fold, None)?;
        self.defer(
            level,
            evidence.root,
            samples,
            (positions, values),
            Some(Box::new(pads)),
        );
        Ok(())
    }

    /// `w_f` on the last level's rows `rows..rows + len`: every weight past its
    /// level's `2^c` main coordinates, through the folds from that level. These
    /// are level 0's initial weights on its carried fields, root `j`'s samples
    /// over its carry and pads, from `j = 1` level `j − 1`'s queries, and every
    /// mask.
    fn suffix(
        &self,
        carried: &[OpeningElement],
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
        let carry = self.lanes(0)?.carry();
        if carried.len() != carry {
            return Err(WhirError::Shape {
                part: WhirPart::LaneValues,
                expected: carry,
                actual: carried.len(),
            });
        }
        for (j, (lambda, gamma, claims)) in self.batches.iter().enumerate() {
            let (fold, main) = (fold(claims.offset)?, 1usize << claims.c);
            if let Some(i) = j.checked_sub(1) {
                let queries = (*lambda, claims.positions.as_slice());
                add_queries(
                    &mut suffix,
                    (fold, rows),
                    self.domain,
                    queries,
                    (main, self.lanes(i)?),
                )?;
            } else {
                for (t, &w) in (main..).zip(carried) {
                    add_tail(&mut suffix, fold, rows, t, w)?;
                }
            }
            let Some(pads) = &claims.pads else {
                continue;
            };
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

    /// Closes a private walk after its last level's folds, with `bridge` as
    /// the main weight of the initial claim.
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
        let lanes = *self.lanes(i)?;
        let coefficients = lanes.coefficients();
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
            schedule.base_grind_bits(),
            *nonce,
            WhirPhase::Batch,
            i + 1,
            0,
        )?;
        let [a, b] = draw_pair(transcript, &lanes, level.d, &self.lane_rounds)?;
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
        let suffix = self.suffix(tail.carried, rows, extra.len())?;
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

/// Adds `λ^h·X_t(x_h)` for the positions `x_h` of a level with `queried`'s
/// lanes on its next level's coordinates `main ≤ t < D`.
fn add_queries(
    suffix: &mut [OpeningElement],
    (fold, rows): (&[OpeningElement], usize),
    domain: Domain,
    (lambda, positions): (OpeningElement, &[usize]),
    (main, queried): (usize, &LaneDimensions),
) -> Result<(), WhirError> {
    let mut scale = lambda;
    for &x in positions {
        let mut w = [OpeningElement::zero(); 32];
        let w = w
            .get_mut(..queried.transform_log())
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        coordinates(domain, x, w)?;
        for t in main..queried.coefficients() {
            let set = w.iter().enumerate().filter(|&(l, _)| t >> l & 1 == 1);
            add_tail(
                suffix,
                fold,
                rows,
                t,
                set.fold(scale, |product, (_, &w)| product * w),
            )?;
        }
        scale *= lambda;
    }
    Ok(())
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
    let bits = u32::try_from(fold.len()).unwrap_or(u32::MAX);
    let row = t.checked_shr(bits).unwrap_or(0);
    let low = t ^ row.checked_shl(bits).unwrap_or(0);
    let slot = row.checked_sub(rows).and_then(|row| suffix.get_mut(row));
    let slot = slot.ok_or(WhirError::ClosingIdentityMismatch)?;
    *slot += value * eq_index(fold, low).map_err(WhirError::PointEvaluation)?;
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a panic is how a test fails"
)]
mod tests {
    use super::*;
    use crate::commitment::BitsGeometry;
    use crate::whir::params::Queries;

    // keep: (c) level 0's query weights land on level 1's suffix as the dense
    // weight vector folded by level 1's challenges
    #[test]
    fn query_weights_fold_into_the_suffix() {
        let levels = [(5, 7, 8), (3, 4, 7)].map(|(k, c, d)| (k, c, d, Queries::Count(4), None));
        let schedule = Schedule::from_levels(BitsGeometry { log_rows: 11 }, &levels).unwrap();
        let schedule = (0..2).fold(schedule, |s, i| s.with_johnson_level(i).unwrap());
        let lanes = schedule
            .with_private_lanes(5)
            .unwrap()
            .private_lanes()
            .unwrap()
            .unwrap();
        let e = OpeningElement::from_raw;
        let (zero, lambda, fold) = (OpeningElement::zero(), e(3), [e(7), e(8), e(9)]);
        let (main, rows, positions) = (1 << 7, 1 << 4, [1, 6]);
        let mut suffix = vec![zero; lanes[1].coefficients() - rows];
        let queries = (lambda, &positions[..]);
        let span = (main, &lanes[0]);
        add_queries(&mut suffix, (&fold, rows), Domain::Shifted, queries, span).unwrap();
        let mut dense = vec![zero; lanes[1].values()];
        for (h, &x) in positions.iter().enumerate() {
            let mut w = [zero; 8];
            coordinates(Domain::Shifted, x, &mut w).unwrap();
            for (t, value) in dense
                .iter_mut()
                .enumerate()
                .take(lanes[0].coefficients())
                .skip(main)
            {
                let set = (0..8).filter(|&l| t >> l & 1 == 1).map(|l| w[l]);
                *value += (0..=h).fold(set.product(), |product, _| product * lambda);
            }
        }
        for a in fold {
            dense = dense
                .chunks(2)
                .map(|p| (OpeningElement::one() + a) * p[0] + a * p[1])
                .collect();
        }
        assert_eq!(suffix, dense[rows..]);
        assert_eq!(suffix.iter().filter(|&&w| w != zero).count(), 10);
        assert_eq!(suffix[0], e(0x1375_4617_f666_ec95_e3df_702f_b101_41e2));
    }
}
