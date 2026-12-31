//! The transitions and masked close of a private walk (`specs/zk-whir.md`,
//! "Opening event order" and "Affine base case and closing"): each nonfinal
//! level's next root and padded samples, the base case at the last level,
//! the tagged positions and the scalar close over the main rows of `m*`.

use super::*;
use crate::points::{eq_index, shifted_rows};
use crate::whir::base::{bind_scalars, bind_vector, draw_pair, BaseClose};
use crate::whir::code::coordinates;
use crate::whir::merkle::TreeTag;
use crate::whir::private_leaves::{private_leaf_values, BaseCase, LevelFold, TaggedRoot};
use crate::whir::sample::Run;
use crate::whir::wire::WhirLevelMessage;
use std::borrow::Borrow;
use std::ops::{Range, RangeInclusive};

/// Level `i` of `schedule`.
#[derive(Clone, Copy)]
pub(in crate::whir::verify) struct At<'a> {
    pub(super) schedule: &'a Schedule,
    pub(super) level: &'a Level,
    pub(super) i: usize,
}

/// A round's record and its nonce.
pub(super) type Round = (RoundRecord, Option<u32>);

/// The packing claim a private opening starts from (`specs/zk-whir.md`,
/// "Affine opening at a private level"): its target `σ`, the count of level 0's
/// carried fields that it weighs and its weights `w` on them, as `Σ_t w[t]·eq(fold, t mod
/// 2^|fold|)` on each last-level row `t >> |fold|` of a range, further weights past its
/// main coordinates as `runs`, and `main`, the multilinear evaluation of its weight on
/// level 0's main coordinates.
pub struct PrivateClaim<M, R> {
    pub sigma: OpeningElement,
    pub carried: (usize, R),
    pub runs: Vec<Run>,
    pub main: M,
}

/// A private opening's evidence in transcript order, as each reader holds it.
pub(in crate::whir::verify) trait Private {
    type Message: Borrow<WhirLevelMessage>;

    /// Enters the level and reads its folds, then its message.
    fn level<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        at: At<'_>,
        transcript: &mut T,
    ) -> Result<Self::Message, WhirError>;

    /// Checks the level's positions site, draws its positions and reads
    /// their opened tuples.
    fn queries<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        at: At<'_>,
    ) -> Result<LevelQueries<'_>, WhirError>;

    /// Closing round `j`'s record and nonce.
    fn closing(&mut self, j: usize, bits: Option<GrindBits>) -> Result<Round, WhirError>;

    /// Reads clear level `i` and its queries, and returns the final values at
    /// the last level.
    fn complete<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        schedule: &Schedule,
        level: &Level,
        i: usize,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<Option<Vec<OpeningElement>>, WhirError>
    where
        Self: Private<Message = WhirLevelMessage>,
    {
        let at = At { schedule, level, i };
        let message = self.level(walk, at, transcript)?;
        walk.complete(transcript, level, i, &message, scratch, move |transcript| {
            self.queries(transcript, at)
        })?;
        Ok(match message {
            WhirLevelMessage::Final { values, .. } => Some(values),
            WhirLevelMessage::Intermediate { .. } | WhirLevelMessage::Base(_) => None,
        })
    }
}

fn owned(proof: &WhirOpeningProof, i: usize) -> Result<&WhirLevelProof, WhirError> {
    proof
        .levels
        .get(i)
        .ok_or(WhirError::InvalidSchedule { level: i })
}

impl<'p> Private for &'p WhirOpeningProof {
    type Message = &'p WhirLevelMessage;

    fn level<T: FieldTranscript<F128>>(
        &mut self,
        walk: &mut Walk,
        at: At<'_>,
        transcript: &mut T,
    ) -> Result<&'p WhirLevelMessage, WhirError> {
        let evidence = owned(self, at.i)?;
        let (mask, nonce) = (evidence.mask, evidence.batch_nonce);
        walk.enter(transcript, at.schedule, at.i, mask, nonce)?;
        let (rounds, nonces) = (&evidence.rounds, &evidence.round_nonces);
        walk.fold(transcript, at.level, at.i, rounds, nonces)?;
        Ok(&evidence.message)
    }

    fn queries<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        at: At<'_>,
    ) -> Result<LevelQueries<'_>, WhirError> {
        let evidence = owned(self, at.i)?;
        let positions = Walk::positions(transcript, at.level, at.i, evidence.nonce)?;
        Ok((positions, (evidence.leaves.view(), &evidence.digests)))
    }

    fn closing(&mut self, j: usize, _bits: Option<GrindBits>) -> Result<Round, WhirError> {
        let round = self.closing_rounds.get(j).zip(self.closing_nonces.get(j));
        let (&record, &nonce) = round.ok_or(WhirError::JoinFormatMismatch)?;
        Ok((RoundRecord::Scalar(record), nonce))
    }
}

impl OpeningBody<'_, '_> {
    /// Walks a private opening from level 0's folds under one tag per tree.
    pub(in crate::whir::verify) fn run_private<T, M, R>(
        self,
        transcript: &mut T,
        entry: Entry,
        claim: PrivateClaim<M, R>,
        tags: &[TreeTag],
    ) -> Result<(), WhirError>
    where
        T: FieldTranscript<F128>,
        M: FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>,
        R: Fn(&[OpeningElement], Range<u64>) -> Result<Vec<OpeningElement>, WhirError>,
    {
        let schedule = self.schedule;
        let mut walk = Walk::new(self.state, schedule, entry, claim.sigma)?;
        let hints = HintScratch::default();
        match self.proof {
            Evidence::Owned(mut proof) => {
                walk.private(transcript, schedule, &mut proof, claim, tags)
            }
            Evidence::Stream(input) => {
                let mut messages = Messages { input, hints };
                walk.private(transcript, schedule, &mut messages, claim, tags)
            }
            Evidence::Borrowed(bytes) => {
                let mut reader = OpeningReader::network(bytes, schedule, hints)?;
                walk.private(transcript, schedule, &mut reader, claim, tags)?;
                let finished = reader.messages.finished();
                finished.then_some(()).ok_or(WhirError::JoinFormatMismatch)
            }
        }
    }
}

impl Walk {
    fn private<T, M, R, P>(
        &mut self,
        transcript: &mut T,
        schedule: &Schedule,
        proof: &mut P,
        claim: PrivateClaim<M, R>,
        tags: &[TreeTag],
    ) -> Result<(), WhirError>
    where
        T: FieldTranscript<F128>,
        M: FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>,
        R: Fn(&[OpeningElement], Range<u64>) -> Result<Vec<OpeningElement>, WhirError>,
        P: Private,
    {
        let invalid = WhirError::InvalidSchedule { level: 0 };
        for (i, (level, tag)) in schedule.levels().iter().zip(tags).enumerate() {
            let at = At { schedule, level, i };
            let message = proof.level(self, at, transcript)?;
            match Borrow::<WhirLevelMessage>::borrow(&message) {
                WhirLevelMessage::Intermediate {
                    root,
                    overflow,
                    values,
                } => {
                    let &[y1, y2] = values.as_slice() else {
                        return Err(invalid);
                    };
                    self.transition(transcript, at, tag, (*root, overflow, [y1, y2]), proof)?;
                }
                WhirLevelMessage::Base(base) => {
                    return self.close_masked(transcript, at, tag, base, claim, proof);
                }
                WhirLevelMessage::Final { .. } => break,
            }
        }
        Err(invalid)
    }

    /// Opens the level's tree under `tag` at its drawn positions and folds
    /// each opened leaf, with the masks of `base` at the last level.
    fn open<T: FieldTranscript<F128>>(
        &self,
        transcript: &mut T,
        (at, tag): (At<'_>, &TreeTag),
        overflow: &[OpeningElement],
        proof: &mut impl Private,
        base: Option<&BaseCase<'_>>,
    ) -> Result<(Vec<usize>, Vec<OpeningElement>), WhirError> {
        let (positions, (leaves, digests)) = proof.queries(transcript, at)?;
        let root = TaggedRoot {
            suite: self.suite,
            root: &self.root,
            depth: at.level.d,
            tag,
            level: at.i,
        };
        let fold = LevelFold {
            rounds: &self.lane_rounds,
            coefficients: self.lanes(at.i)?.coefficients(),
            domain: self.domain,
            overflow,
        };
        let values = private_leaf_values(&root, &positions, (leaves.lanes, digests), &fold, base)?;
        Ok((positions, values))
    }

    /// Leaves private level `i` after its folds: binds the next root and the
    /// overflow, draws the next root's points and pad matrix, binds its
    /// answers, then opens level `i`'s tree and defers the query claims with
    /// the padded samples to the next level's entry.
    fn transition<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        at: At<'_>,
        tag: &TreeTag,
        (root, overflow, answers): (Digest, &[OpeningElement], [OpeningElement; 2]),
        proof: &mut impl Private,
    ) -> Result<(), WhirError> {
        let next = *self.lanes(at.i + 1)?;
        absorb(transcript, &Digest256(root));
        absorbed_root!(&root);
        append_elements(transcript, overflow)?;
        let pads = PaddedSamples::draw(transcript, next.prefix())?;
        append_elements(transcript, &answers)?;
        let samples = pads.points().into_iter().zip(answers).collect();
        let queries = self.open(transcript, (at, tag), overflow, proof, None)?;
        self.defer(at.level, root, samples, queries, Some(Box::new(pads)));
        Ok(())
    }

    /// `w_f` on the last level's rows `rows..rows + len`: every weight past its
    /// level's `2^c` main coordinates, through the folds from that level. These
    /// are level 0's initial weights on its carried fields, at the point of each row
    /// they touch, and `runs`, root `j`'s samples over its carry and pads, from `j = 1`
    /// level `j − 1`'s queries, and every mask.
    fn suffix<R>(
        &self,
        (count, carried): &(usize, R),
        runs: &[Run],
        (rows, len): (usize, usize),
    ) -> Result<Vec<OpeningElement>, WhirError>
    where
        R: Fn(&[OpeningElement], Range<u64>) -> Result<Vec<OpeningElement>, WhirError>,
    {
        let mut suffix = try_vec(WhirPart::FinalValues, len)?;
        suffix.resize(len, OpeningElement::zero());
        let fold = |offset: usize| {
            self.q
                .get(offset..)
                .ok_or(WhirError::ClosingIdentityMismatch)
        };
        let carry = self.lanes(0)?.carry();
        if *count != carry {
            return Err(WhirError::Shape {
                part: WhirPart::LaneValues,
                expected: carry,
                actual: *count,
            });
        }
        let zero = OpeningElement::zero();
        for (j, (lambda, gamma, claims)) in self.batches.iter().enumerate() {
            let (fold, main) = (fold(claims.offset)?, 1usize << claims.c);
            // The weights on the batch level's flat coordinates from `main` on.
            let (mut batch, mut dense) = (Vec::new(), Vec::new());
            if let Some(i) = j.checked_sub(1) {
                let queried = self.lanes(i)?;
                let extra = main as u64..queried.coefficients().max(main) as u64;
                let mut scale = *lambda;
                for &x in &claims.positions {
                    let mut w = [zero; 32];
                    let w = w
                        .get_mut(..queried.transform_log())
                        .ok_or(WhirError::ClosingIdentityMismatch)?;
                    coordinates(self.domain, x, w)?;
                    batch.extend(Run::basis(w, scale, extra.clone()));
                    scale *= *lambda;
                }
            } else {
                if carry > 0 {
                    let row = |t: usize| (t as u64).checked_shr(fold.len() as u32).unwrap_or(0);
                    let touched = row(main)..row(main + carry - 1) + 1;
                    let sums = carried(fold, touched.clone())?;
                    add_rows(&mut suffix, rows, touched, sums.into_iter())?;
                }
                batch.extend_from_slice(runs);
            }
            if let Some(pads) = &claims.pads {
                let mut scale = *gamma;
                for sample in 0..2 {
                    let (runs, cells) = pads.tail(sample, scale, main as u64);
                    batch.extend(runs);
                    for (t, value) in cells {
                        let t =
                            usize::try_from(t).map_err(|_| WhirError::ClosingIdentityMismatch)?;
                        add_tail(&mut suffix, fold, rows, t, value)?;
                    }
                    scale *= *gamma;
                }
            }
            for run in &batch {
                add_tail_sum(&mut suffix, (fold, rows), (main, &mut dense), run)?;
            }
            add_tail_run(&mut suffix, fold, rows, main, &dense)?;
        }
        for &(offset, epsilon, mask) in &self.masks {
            for (t, omega) in mask.entries() {
                add_tail(&mut suffix, fold(offset)?, rows, t, epsilon * omega)?;
            }
        }
        Ok(suffix)
    }

    /// Closes a private walk after its last level's folds, with the claim's
    /// `main` as the main weight of the initial claim.
    fn close_masked<T, M, R>(
        &mut self,
        transcript: &mut T,
        at: At<'_>,
        tag: &TreeTag,
        base: &BaseClose,
        claim: PrivateClaim<M, R>,
        proof: &mut impl Private,
    ) -> Result<(), WhirError>
    where
        T: FieldTranscript<F128>,
        M: FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>,
        R: Fn(&[OpeningElement], Range<u64>) -> Result<Vec<OpeningElement>, WhirError>,
    {
        let (level, i) = (at.level, at.i);
        let lanes = *self.lanes(i)?;
        let closing = &at.schedule.parameters().closing_grind_bits;
        WhirCommitment::check_length(WhirPart::Rounds, level.c, closing.len())?;
        let BaseClose {
            overflow,
            scalars: [mu, e],
            nonce,
            masked,
            h,
        } = base;
        bind_scalars(transcript, overflow, [*mu, *e])?;
        let bits = at.schedule.base_grind_bits();
        check_site(transcript, bits, *nonce, WhirPhase::Batch, i + 1, 0)?;
        let [a, b] = draw_pair(transcript, &lanes, level.d, &self.lane_rounds)?;
        bind_vector(transcript, masked, *h);
        let case = BaseCase {
            a,
            b,
            masked,
            h: *h,
        };
        let _opened = self.open(transcript, (at, tag), overflow, proof, Some(&case))?;
        let rows = 1usize << level.c;
        let (main, extra) = masked
            .split_at_checked(rows)
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        let suffix = self.suffix(&claim.carried, &claim.runs, (rows, extra.len()))?;
        let extra: OpeningElement = extra.iter().zip(&suffix).map(|(&m, &w)| m * w).sum();
        self.sigma = (OpeningElement::one() + a) * self.sigma + a * *mu + b * *e - extra;
        let site = RoundSite {
            phase: WhirPhase::Closing,
            level: at.schedule.levels().len(),
        };
        for (j, &bits) in closing.iter().enumerate() {
            let (record, nonce) = proof.closing(j, bits)?;
            let _challenge = self.round(record, nonce, bits, transcript, &site, j)?;
        }
        let point = self
            .q
            .get(self.q.len().saturating_sub(level.c)..)
            .ok_or(WhirError::ClosingIdentityMismatch)?;
        let expected = evaluate(main, point)? * ((claim.main)(&self.q)? + self.weight(&self.q)?);
        record!(fields("whir.closing", &[self.sigma, expected]));
        if self.sigma != expected {
            return Err(WhirError::ClosingIdentityMismatch);
        }
        Ok(())
    }
}

/// [`add_tail`] for `values[i]` at `t = from + i`, with one product per value after a
/// table of `fold`'s low ten coordinates.
fn add_tail_run(
    suffix: &mut [OpeningElement],
    fold: &[OpeningElement],
    rows: usize,
    from: usize,
    values: &[OpeningElement],
) -> Result<(), WhirError> {
    let (low, high) = fold.split_at(fold.len().min(10));
    let table = crate::points::equality_table(low).map_err(WhirError::PointEvaluation)?;
    let (bits, mask) = (low.len() as u32, table.len() - 1);
    let mut at = None;
    for (t, &value) in (from..).zip(values) {
        let hi = t >> bits;
        let (factor, slot) = match at {
            Some((h, factor, slot)) if h == hi => (factor, slot),
            _ => {
                let row = u32::try_from(fold.len())
                    .ok()
                    .and_then(|f| t.checked_shr(f))
                    .unwrap_or(0);
                let slot = row.checked_sub(rows).filter(|&row| row < suffix.len());
                let slot = slot.ok_or(WhirError::ClosingIdentityMismatch)?;
                let within = hi
                    & (1usize
                        .checked_shl(high.len() as u32)
                        .unwrap_or(0)
                        .wrapping_sub(1));
                let factor = eq_index(high, within).map_err(WhirError::PointEvaluation)?;
                at = Some((hi, factor, slot));
                (factor, slot)
            }
        };
        let eq = table.get(t & mask).copied().unwrap_or_default();
        if let Some(slot) = suffix.get_mut(slot) {
            *slot += value * factor * eq;
        }
    }
    Ok(())
}

/// Adds `run` from flat coordinate `main` on: by [`shifted_rows`] over the suffix rows it
/// touches when it spans at least 512 coordinates per row, else into `dense`, the
/// batch's weights from `main` on that the caller folds once with [`add_tail_run`].
/// A run with a row outside the suffix, past `u64::MAX` or with fewer factors than its
/// length needs is a mismatch, before either path evaluates it.
fn add_tail_sum(
    suffix: &mut [OpeningElement],
    (fold, rows): (&[OpeningElement], usize),
    (main, dense): (usize, &mut Vec<OpeningElement>),
    run: &Run,
) -> Result<(), WhirError> {
    let shift = |t: u64| t.checked_shr(fold.len() as u32).unwrap_or(0);
    let Some(len) = run.len.checked_sub(1) else {
        return Ok(());
    };
    run.check()?;
    let last = run
        .at
        .checked_add(len)
        .ok_or(WhirError::ClosingIdentityMismatch)?;
    let (first, last) = (shift(run.at), shift(last));
    let inside = rows as u64..rows.saturating_add(suffix.len()) as u64;
    if !inside.contains(&first) || !inside.contains(&last) {
        return Err(WhirError::ClosingIdentityMismatch);
    }
    if run.len >= (last - first + 1).saturating_mul(512) {
        return row_sums(suffix, (fold, first..=last), rows, run);
    }
    let start = usize::try_from(run.at)
        .ok()
        .and_then(|at| at.checked_sub(main));
    let end = start.zip(usize::try_from(run.len).ok());
    let end = end.and_then(|(start, len)| start.checked_add(len));
    let (Some(start), Some(end)) = (start, end) else {
        return Err(WhirError::ClosingIdentityMismatch);
    };
    if dense.len() < end {
        dense.resize(end, OpeningElement::zero());
    }
    // The run lies inside `dense`, so its expansion is no larger than `dense`.
    for (weight, value) in dense.iter_mut().skip(start).zip(run.values()?) {
        *weight += value;
    }
    Ok(())
}

/// The succinct path of [`add_tail_sum`] over the rows `touched`.
fn row_sums(
    suffix: &mut [OpeningElement],
    (fold, touched): (&[OpeningElement], RangeInclusive<u64>),
    rows: usize,
    run: &Run,
) -> Result<(), WhirError> {
    let touched = *touched.start()..touched.end().saturating_add(1);
    let sums = shifted_rows(fold, touched.clone(), run.at, &run.factors, run.len);
    let sums = sums.map_err(WhirError::PointEvaluation)?;
    add_rows(
        suffix,
        rows,
        touched,
        sums.into_iter().map(|sum| run.scale * sum),
    )
}

/// Adds `values`, one per row of `touched`, to those rows of `suffix`, counted from `rows`.
fn add_rows(
    suffix: &mut [OpeningElement],
    rows: usize,
    touched: Range<u64>,
    values: impl ExactSizeIterator<Item = OpeningElement>,
) -> Result<(), WhirError> {
    let range = |at: u64| usize::try_from(at).ok()?.checked_sub(rows);
    let slots = range(touched.start).zip(range(touched.end));
    let slots = slots.filter(|&(start, end)| end.checked_sub(start) == Some(values.len()));
    let slots = slots.and_then(|(start, end)| suffix.get_mut(start..end));
    for (slot, value) in slots
        .ok_or(WhirError::ClosingIdentityMismatch)?
        .iter_mut()
        .zip(values)
    {
        *slot += value;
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

#[cfg(all(test, feature = "test-utils"))]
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
        let suffix = |succinct: bool| {
            let (mut suffix, mut dense) = (vec![zero; lanes[1].coefficients() - rows], Vec::new());
            for (h, &x) in positions.iter().enumerate() {
                let mut w = [zero; 8];
                coordinates(Domain::Shifted, x, &mut w).unwrap();
                let scale = (0..=h).fold(OpeningElement::one(), |product, _| product * lambda);
                for run in Run::basis(&w, scale, main as u64..lanes[0].coefficients() as u64) {
                    let touched = (run.at >> 3)..=((run.at + run.len - 1) >> 3);
                    if succinct {
                        row_sums(&mut suffix, (&fold, touched), rows, &run).unwrap();
                    } else {
                        add_tail_sum(&mut suffix, (&fold, rows), (main, &mut dense), &run).unwrap();
                    }
                }
            }
            add_tail_run(&mut suffix, &fold, rows, main, &dense).unwrap();
            suffix
        };
        let succinct = suffix(true);
        assert_eq!(succinct, suffix(false));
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
        assert_eq!(succinct, dense[rows..]);
        assert_eq!(succinct.iter().filter(|&&w| w != zero).count(), 10);
        assert_eq!(succinct[0], e(0x1375_4617_f666_ec95_e3df_702f_b101_41e2));
    }

    // keep: (e) a run outside the suffix's coordinates [32, 40) is rejected, also
    // when its end overflows or its rows are too many to sum, and a run too long to
    // expand is a typed error
    #[test]
    fn runs_past_the_suffix_are_rejected() {
        let (one, fold) = (OpeningElement::one(), [OpeningElement::from_raw(7); 3]);
        let run = |at, len| Run {
            at,
            len,
            scale: one,
            factors: vec![[one, one]; 1],
        };
        let add = |run: Run| {
            let mut suffix = [OpeningElement::zero()];
            add_tail_sum(&mut suffix, (&fold, 4), (32, &mut Vec::new()), &run)
        };
        assert!(add(run(38, 2)).is_ok());
        for (at, len) in [(39, 2), (u64::MAX, 1), (u64::MAX, 2), (32, 3)] {
            assert!(matches!(
                add(run(at, len)),
                Err(WhirError::ClosingIdentityMismatch)
            ));
        }
        let huge = Run {
            factors: vec![[one, one]; 63],
            ..run(2048, 1 << 63)
        };
        let mut suffix = [OpeningElement::zero()];
        let huge = add_tail_sum(&mut suffix, (&[one; 9], 4), (2048, &mut Vec::new()), &huge);
        assert!(matches!(huge, Err(WhirError::ClosingIdentityMismatch)));
        assert!(matches!(
            Run::basis(&[one; 65], one, 0..1 << 59)[0].values(),
            Err(WhirError::Allocation { .. })
        ));
    }
}
