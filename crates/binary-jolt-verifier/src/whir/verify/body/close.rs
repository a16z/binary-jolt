//! The transitions and masked close of a private walk (`specs/zk-whir.md`,
//! "Opening event order" and "Affine base case and closing"): each nonfinal
//! level's next root and padded samples, the base case at the last level,
//! the tagged positions and the scalar close over the main rows of `m*`.

use super::*;
use crate::points::eq_index;
use crate::whir::base::{bind_scalars, bind_vector, draw_pair, BaseClose};
use crate::whir::code::coordinates;
use crate::whir::merkle::TreeTag;
use crate::whir::private_leaves::{private_leaf_values, BaseCase, LevelFold, TaggedRoot};
use crate::whir::wire::WhirLevelMessage;

/// A nonfinal private level's message after its folds: the next root, the
/// level's overflow, the next root's sample answers and this level's tag.
struct Transition<'a> {
    root: Digest,
    overflow: &'a [OpeningElement],
    answers: [OpeningElement; 2],
    tag: &'a TreeTag,
}

/// The last private level's message after its folds: level 0's initial
/// weights on its carried fields, the base case and the tree's tag.
struct MaskedTail<'a> {
    carried: &'a [OpeningElement],
    base: &'a BaseClose,
    tag: &'a TreeTag,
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

/// A private opening's evidence in transcript order, as each reader holds it.
pub(super) trait Private {
    /// Enters level `i` and reads its folds, then its message.
    fn level<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        schedule: &Schedule,
        level: &Level,
        i: usize,
        transcript: &mut T,
    ) -> Result<WhirLevelMessage, WhirError>;

    /// Checks level `i`'s positions site, draws its positions and reads
    /// their opened tuples.
    fn queries<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        level: &Level,
        i: usize,
    ) -> Result<LevelQueries<'_>, WhirError>;

    /// Closing round `j`'s record and nonce.
    fn closing(
        &mut self,
        j: usize,
        bits: Option<GrindBits>,
    ) -> Result<(RoundRecord, Option<u32>), WhirError>;
}

impl Private for &WhirOpeningProof {
    fn level<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        schedule: &Schedule,
        level: &Level,
        i: usize,
        transcript: &mut T,
    ) -> Result<WhirLevelMessage, WhirError> {
        let evidence = self
            .levels
            .get(i)
            .ok_or(WhirError::InvalidSchedule { level: i })?;
        walk.enter(transcript, schedule, i, evidence.mask, evidence.batch_nonce)?;
        walk.fold(
            transcript,
            level,
            i,
            &evidence.rounds,
            &evidence.round_nonces,
        )?;
        Ok(evidence.message.clone())
    }

    fn queries<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        level: &Level,
        i: usize,
    ) -> Result<LevelQueries<'_>, WhirError> {
        let evidence = self
            .levels
            .get(i)
            .ok_or(WhirError::InvalidSchedule { level: i })?;
        let positions = Walk::positions(transcript, level, i, evidence.nonce)?;
        Ok((positions, (evidence.leaves.view(), &evidence.digests)))
    }

    fn closing(
        &mut self,
        j: usize,
        _bits: Option<GrindBits>,
    ) -> Result<(RoundRecord, Option<u32>), WhirError> {
        let round = self.closing_rounds.get(j).zip(self.closing_nonces.get(j));
        let (&record, &nonce) = round.ok_or(WhirError::JoinFormatMismatch)?;
        Ok((RoundRecord::Scalar(record), nonce))
    }
}

impl OpeningBody<'_, '_> {
    /// Walks a private opening from level 0's folds under one tag per tree.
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
        let Self {
            schedule,
            state,
            proof,
        } = self;
        let mut walk = Walk::new(state, schedule, entry, claim.sigma)?;
        let hints = HintScratch::default();
        match proof {
            Evidence::Owned(mut proof) => {
                walk.private(transcript, schedule, &mut proof, claim, tags)
            }
            Evidence::Stream(input) => {
                let mut messages = Messages { input, hints };
                walk.private(transcript, schedule, &mut messages, claim, tags)
            }
            Evidence::Borrowed(bytes) => {
                let mut reader = OpeningReader::network(bytes, schedule, hints)?;
                walk.private(transcript, schedule, &mut reader, claim, tags)
            }
        }
    }
}

impl Walk {
    /// Each nonfinal level's transition, then the masked close.
    fn private<T, M, P>(
        &mut self,
        transcript: &mut T,
        schedule: &Schedule,
        proof: &mut P,
        claim: PrivateClaim<'_, M>,
        tags: &[TreeTag],
    ) -> Result<(), WhirError>
    where
        T: FieldTranscript<F128>,
        M: FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>,
        P: Private,
    {
        let invalid = WhirError::InvalidSchedule { level: 0 };
        for (i, (level, tag)) in schedule.levels().iter().zip(tags).enumerate() {
            match proof.level(self, schedule, level, i, transcript)? {
                WhirLevelMessage::Intermediate {
                    root,
                    overflow,
                    values,
                } => {
                    let &[y1, y2] = values.as_slice() else {
                        return Err(invalid);
                    };
                    let answers = [y1, y2];
                    let message = Transition {
                        root,
                        overflow: &overflow,
                        answers,
                        tag,
                    };
                    self.transition(transcript, schedule, i, message, proof)?;
                }
                WhirLevelMessage::Base(base) => {
                    let carried = claim.carried;
                    let tail = MaskedTail {
                        carried,
                        base: &base,
                        tag,
                    };
                    return self.close_masked(transcript, schedule, tail, proof, claim.main);
                }
                WhirLevelMessage::Final { .. } => break,
            }
        }
        Err(invalid)
    }

    /// Leaves private level `i` after its folds: binds the next root and the
    /// overflow, draws the next root's points and pad matrix, binds its
    /// answers, then opens level `i`'s tree and defers the query claims with
    /// the padded samples to the next level's entry.
    fn transition<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        schedule: &Schedule,
        i: usize,
        message: Transition<'_>,
        proof: &mut impl Private,
    ) -> Result<(), WhirError> {
        let level = schedule
            .levels()
            .get(i)
            .ok_or(WhirError::InvalidSchedule { level: i })?;
        let (lanes, next) = (*self.lanes(i)?, *self.lanes(i + 1)?);
        absorb(transcript, &Digest256(message.root));
        absorbed_root!(&message.root);
        append_elements(transcript, message.overflow)?;
        let pads = PaddedSamples::draw(transcript, next.prefix())?;
        append_elements(transcript, &message.answers)?;
        let samples = pads.points().into_iter().zip(message.answers).collect();
        let (positions, hints) = proof.queries(transcript, level, i)?;
        let root = TaggedRoot {
            suite: self.suite,
            root: &self.root,
            depth: level.d,
            tag: message.tag,
            level: i,
        };
        let fold = LevelFold {
            rounds: &self.lane_rounds,
            coefficients: lanes.coefficients(),
            domain: self.domain,
            overflow: message.overflow,
        };
        let values = private_leaf_values(&root, &positions, hints, &fold, None)?;
        self.defer(
            level,
            message.root,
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
    fn close_masked<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        schedule: &Schedule,
        tail: MaskedTail<'_>,
        proof: &mut impl Private,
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
        if closing.len() != level.c {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: level.c,
                actual: closing.len(),
            });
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
        bind_vector(transcript, masked, *h);
        let (positions, hints) = proof.queries(transcript, level, i)?;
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
        let _values = private_leaf_values(&root, &positions, hints, &fold, Some(&case))?;
        let rows = 1usize << level.c;
        let (main, extra) = masked
            .split_at_checked(rows)
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        let suffix = self.suffix(tail.carried, rows, extra.len())?;
        let extra: OpeningElement = extra.iter().zip(&suffix).map(|(&m, &w)| m * w).sum();
        self.sigma = (OpeningElement::one() + a) * self.sigma + a * *mu + b * *e - extra;
        let site = RoundSite {
            phase: WhirPhase::Closing,
            level: schedule.levels().len(),
        };
        for (j, &bits) in closing.iter().enumerate() {
            let (record, nonce) = proof.closing(j, bits)?;
            let _challenge = self.round(record, nonce, bits, transcript, &site, j)?;
        }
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
