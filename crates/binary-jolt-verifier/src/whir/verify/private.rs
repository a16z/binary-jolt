//! A private commitment from its binding to its opening, alone or with other
//! private sources and the static table through a join (`specs/zk-whir.md`,
//! "Leaves, commitments and sessions" and "Joint entrance for several sources").

use super::body::ordered::Messages;
use super::*;
use crate::points::{add_row_entry, row_zeros, shifted_rows, shifted_sum, PointsError};
use crate::whir::code::coordinates;
use crate::whir::fold::LeafFold;
use crate::whir::lanes::{PrivateJoin, SourceLanes};
use crate::whir::mask::{absorb_claim, draw_nonzero};
use crate::whir::merkle::{HintScratch, MerkleScratch};
use crate::whir::private_leaves::{private_leaf_values, LevelFold, TaggedRoot};
use crate::whir::sample::Run;
use std::cell::OnceCell;

/// A private trace commitment bound on the masked schedule of its admitted row
/// ([`private_trace_schedule`](crate::admission::descriptor::RegistrationDescriptor::private_trace_schedule)),
/// with one tree tag per level. The zero-knowledge layer builds each tag from
/// the session nonce.
#[derive(Debug)]
pub struct PrivateTrace {
    state: WhirVerifierState,
    tags: Vec<TreeTag>,
}

/// A source's packing weight `w` on its level 0's flat coefficients, by its value at a
/// point over the first `main` and over the rest.
pub trait SourceWeight {
    /// The coefficients `t < weighed()` that `w` may weigh.
    fn weighed(&self) -> usize;
    /// `Σ_(t < main) w[t]·eq(point, offset + t)`. A coordinate past `u64::MAX` is a
    /// typed error.
    fn main(
        &self,
        main: usize,
        point: &[OpeningElement],
        offset: u64,
    ) -> Result<OpeningElement, PointsError>;
    /// `Σ_(t ≥ main) w[t]·eq(fold, (offset + t) mod 2^|fold|)` on each row
    /// `(offset + t) >> |fold|` in `rows`, from `rows.start`. Rows past memory and a
    /// coordinate past `u64::MAX` are typed errors.
    fn rest(
        &self,
        main: usize,
        fold: &[OpeningElement],
        rows: Range<u64>,
        offset: u64,
    ) -> Result<Vec<OpeningElement>, PointsError>;
}

/// A dense weight, for tests.
#[cfg(any(test, feature = "test-utils"))]
impl SourceWeight for Vec<OpeningElement> {
    fn weighed(&self) -> usize {
        self.len()
    }

    fn main(
        &self,
        main: usize,
        point: &[OpeningElement],
        offset: u64,
    ) -> Result<OpeningElement, PointsError> {
        let mut sum = OpeningElement::zero();
        for (t, &w) in self.iter().enumerate().take(main) {
            let t = offset.checked_add(t as u64).ok_or(PointsError::Offset {
                offset,
                cells: self.len() as u64,
            })?;
            sum += w * crate::points::eq_index(point, t as usize).unwrap_or_default();
        }
        Ok(sum)
    }

    fn rest(
        &self,
        main: usize,
        fold: &[OpeningElement],
        rows: Range<u64>,
        offset: u64,
    ) -> Result<Vec<OpeningElement>, PointsError> {
        let mut sums = row_zeros(&rows, offset)?;
        for (t, &w) in self.iter().enumerate().skip(main) {
            let t = offset.checked_add(t as u64).ok_or(PointsError::Offset {
                offset,
                cells: self.len() as u64,
            })?;
            add_row_entry(&mut sums, rows.start, fold, t, w);
        }
        Ok(sums)
    }
}

/// The packing claim of a private opening: its target `σ` and each source's
/// weight on its level 0's first `N` flat coefficients, in source order.
pub struct JointClaim<'a> {
    pub sigma: OpeningElement,
    pub weights: Vec<Box<dyn SourceWeight + 'a>>,
}

impl PrivateTrace {
    /// The rows of two cells that a private trace `schedule` commits: the
    /// clear rows, then zeros up to the version 1 cutoff.
    pub fn geometry(schedule: &Schedule) -> BitsGeometry {
        BitsGeometry {
            log_rows: schedule.mu().saturating_sub(1),
        }
    }

    /// Binds `commitment` on `schedule` under `suite`: the root, the padded
    /// sample points, then their answers. Refuses a clear schedule, and a tag
    /// count other than one per level, before any transcript effect.
    pub fn commit<T: FieldTranscript<F128>>(
        suite: HashSuite,
        schedule: Schedule,
        tags: Vec<TreeTag>,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<Self, WhirError> {
        WhirCommitment::check_length(WhirPart::Levels, schedule.levels().len(), tags.len())?;
        let state = Self::bind(suite, schedule, commitment, transcript)?;
        Ok(Self { state, tags })
    }

    /// [`Self::commit`] before the caller knows the tags, which [`Self::tagged`] adds.
    pub fn bind<T: FieldTranscript<F128>>(
        suite: HashSuite,
        schedule: Schedule,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirVerifierState, WhirError> {
        if !schedule.masked() {
            return Err(WhirError::InvalidSchedule { level: 0 });
        }
        let geometry = Self::geometry(&schedule);
        let context = OracleContext::Geometry(schedule);
        WhirBits::commit_with_context(suite, geometry, context, commitment, transcript)
    }

    /// The bound `state` with one tag per level.
    pub fn tagged(state: WhirVerifierState, tags: Vec<TreeTag>) -> Result<Self, WhirError> {
        let levels = state.context.schedule().levels().len();
        WhirCommitment::check_length(WhirPart::Levels, levels, tags.len())?;
        Ok(Self { state, tags })
    }

    /// Opens `sources` from their section of the proof stream, starting from
    /// the claim that `packing` forms from `η`: a lone source on its own
    /// schedule ([`WhirBits::verify_private_opening`]), several through the
    /// entrance of `join` and then its tail, whose trees carry the tags. The
    /// join's static source, if any, is the key's static table. The caller
    /// checks that the section ends after the opening.
    pub fn open<'a, T: FieldTranscript<F128>>(
        mut sources: Vec<Self>,
        join: Option<(&PrivateJoin, &[TreeTag], Option<&WhirStaticState>)>,
        stream: &mut Stream<'_>,
        packing: impl FnOnce(OpeningElement) -> JointClaim<'a>,
        transcript: &mut T,
    ) -> Result<(), WhirError> {
        let invalid = WhirError::InvalidSchedule { level: 0 };
        if let Some(join) = join {
            return joined(sources, join, stream, packing, transcript);
        }
        let (Some(trace), true) = (sources.pop(), sources.is_empty()) else {
            return Err(invalid);
        };
        let lanes = trace.state.context.schedule().private_level(0)?;
        let main = lanes.ok_or(invalid)?.main();
        let held = OnceCell::new();
        let claim = |eta| {
            let JointClaim { sigma, mut weights } = packing(eta);
            let weight = held.get_or_init(|| weights.pop().filter(|_| weights.is_empty()));
            let carried = weight
                .as_ref()
                .map_or(0, |w| w.weighed().saturating_sub(main));
            PrivateClaim {
                sigma,
                carried: (carried, move |fold: &[OpeningElement], rows| {
                    let rest = weight.as_ref().map(|w| w.rest(main, fold, rows, 0));
                    rest.unwrap_or(Ok(Vec::new()))
                        .map_err(WhirError::PointEvaluation)
                }),
                runs: Vec::new(),
                main: move |q: &[OpeningElement]| {
                    let weight = weight.as_ref().ok_or(WhirError::ClosingIdentityMismatch)?;
                    weight.main(main, q, 0).map_err(WhirError::PointEvaluation)
                },
            }
        };
        let evidence = Evidence::Stream(stream);
        WhirBits::verify_private_opening(trace.state, evidence, &trace.tags, claim, transcript)
    }
}

/// The synchronized entrance of `sources` and `statics` into the tail of
/// `join`, then the tail's private walk under `tags` (`specs/zk-whir.md`,
/// "Opening event order"). The tail's level-0 claim weighs every source's
/// folded weight and query at its [`Slots`](crate::whir::lanes::Slots), with
/// zero on the padding. The static table enters without samples, mask or
/// overflow, and folds by the rounds' `a` on the clear domain.
fn joined<'a, T: FieldTranscript<F128>>(
    sources: Vec<PrivateTrace>,
    (join, tags, statics): (&PrivateJoin, &[TreeTag], Option<&WhirStaticState>),
    stream: &mut Stream<'_>,
    packing: impl FnOnce(OpeningElement) -> JointClaim<'a>,
    transcript: &mut T,
) -> Result<(), WhirError> {
    let (invalid, tail, sites) = (
        WhirError::InvalidSchedule { level: 0 },
        join.tail(),
        join.sites(),
    );
    let (mut traces, mut statics) = (sources.iter(), statics);
    let mut entering = Vec::with_capacity(join.lanes().len());
    for (schedule, lanes) in join.sources().iter().zip(join.lanes()) {
        let source = match lanes {
            SourceLanes::Private(_) => traces
                .next()
                .filter(|trace| trace.state.context.schedule() == schedule)
                .and_then(|trace| Some((&trace.state, Some(trace.tags.first()?)))),
            SourceLanes::Static { .. } => statics
                .take()
                .filter(|key| key.geometry.packed_variables() == schedule.mu())
                .map(|key| (&key.state, None)),
        };
        entering.push(source.ok_or(invalid.clone())?);
    }
    let suite = entering.first().map(|(state, _)| state.suite);
    let suite = suite.ok_or(invalid.clone())?;
    if traces.next().is_some()
        || statics.is_some()
        || entering.iter().any(|(state, _)| state.suite != suite)
    {
        return Err(invalid);
    }
    WhirCommitment::check_length(WhirPart::Levels, tail.levels().len(), tags.len())?;
    let mut messages = Messages {
        input: stream,
        hints: HintScratch::default(),
    };
    let nonce = messages.nonce(sites.bridge)?;
    check_site(transcript, sites.bridge, nonce, WhirPhase::Bridge, 0, 0)?;
    let JointClaim { mut sigma, weights } = packing(draw_element(transcript)?);
    WhirCommitment::check_length(WhirPart::LaneValues, entering.len(), weights.len())?;
    let mut masks = Vec::with_capacity(join.masks());
    for _ in 0..join.masks() {
        let [mask] = messages.input.values::<1>().map_err(WhirError::wire)?;
        absorb_claim(transcript, mask);
        masks.push(mask);
    }
    let nonce = messages.nonce(sites.entry)?;
    check_site(transcript, sites.entry, nonce, WhirPhase::Batch, 0, 0)?;
    let mut masks = masks.into_iter();
    // Each source's flat main `l·K`, its samples' scales, and its weights past `main` other
    // than its packing weight: the samples' runs and the pad and mask cells.
    let mut entered = Vec::with_capacity(entering.len());
    for (((state, _), weight), (lanes, slots)) in entering
        .iter()
        .zip(&weights)
        .zip(join.lanes().iter().zip(join.slots()))
    {
        let (prefix, main) = (
            lanes.weighed(),
            slots.message * (lanes.values() / lanes.coefficients()),
        );
        if weight.weighed().max(main) > prefix {
            return Err(WhirError::Shape {
                part: WhirPart::LaneValues,
                expected: prefix,
                actual: weight.weighed().max(main),
            });
        }
        let (mut scales, mut runs, mut cells) = (Vec::new(), Vec::new(), Vec::new());
        if let Some(source) = lanes.private() {
            let (pads, mask) = state.pads().zip(masks.next()).ok_or(invalid.clone())?;
            let (gamma, epsilon) = (draw_element(transcript)?, draw_nonzero(transcript)?);
            let mut scale = gamma;
            for (j, &(_, y)) in state.samples.iter().enumerate() {
                sigma += scale * y;
                if prefix + 2 > lanes.values() {
                    return Err(invalid);
                }
                let (sample, pad) = pads.tail(j, scale, main as u64);
                runs.extend(sample);
                cells.extend(pad);
                scales.push((scale, pads.factors(j, main.trailing_zeros() as usize)));
                scale *= gamma;
            }
            sigma += epsilon * mask;
            for (t, omega) in source.mask().entries() {
                if !(main..lanes.values()).contains(&t) {
                    return Err(invalid);
                }
                cells.push((t as u64, epsilon * omega));
            }
        }
        entered.push((main, scales, runs, cells));
    }
    let mut rounds = Vec::with_capacity(sites.rounds.len());
    for (j, &bits) in sites.rounds.iter().enumerate() {
        let (record, nonce) = messages.record(FoldForm::Affine, bits)?;
        record.append(transcript);
        check_site(transcript, bits, nonce, WhirPhase::Fold, 0, j)?;
        let (a, b) = (draw_element(transcript)?, draw_element(transcript)?);
        let round = FoldChallenges::Affine { a, b };
        sigma = round.next_claim(sigma, &record)?;
        rounds.push(round);
    }
    let root = messages.input.digest().map_err(WhirError::wire)?;
    let overflows = join
        .entrances()
        .map(|level| messages.input.vector(level.overflow_len()));
    let overflows: Vec<_> = overflows
        .collect::<Result<_, _>>()
        .map_err(WhirError::wire)?;
    absorb(transcript, &Digest256(root));
    overflows
        .iter()
        .try_for_each(|h| append_elements(transcript, h))?;
    let first = tail.private_level(0)?.ok_or(invalid.clone())?;
    let pads = PaddedSamples::draw(transcript, first.prefix())?;
    let answers = messages.input.values::<2>().map_err(WhirError::wire)?;
    append_elements(transcript, &answers)?;
    let scalar: Vec<_> = rounds
        .iter()
        .map(|round| FoldChallenges::Scalar { a: round.a() })
        .collect();
    let mut queries = Vec::with_capacity(entering.len());
    let sourced = entering
        .iter()
        .zip(join.entrances())
        .zip(join.lanes())
        .zip(&overflows);
    for ((((state, tag), level), lanes), overflow) in sourced {
        let nonce = messages.nonce(level.grind_bits)?;
        let positions = Walk::positions(transcript, level, 0, nonce)?;
        let (leaves, digests) = messages.hints(level, &positions, None)?;
        let (coefficients, domain) = (lanes.coefficients(), lanes.domain());
        let values = if let Some(tag) = tag {
            let root = TaggedRoot {
                suite,
                root: &state.root,
                depth: level.d,
                tag,
                level: 0,
            };
            let fold = LevelFold {
                rounds: &rounds,
                coefficients,
                domain,
                overflow,
            };
            private_leaf_values(&root, &positions, (leaves.lanes, digests), &fold, None)?
        } else {
            let (d, bytes) = (level.d, level.leaf_bytes);
            let hints = (leaves, digests);
            MerkleScratch::default().verify_multiproof_view(
                suite,
                &state.root,
                d,
                bytes,
                &positions,
                hints,
                0,
                None,
            )?;
            LeafFold::default().folded_leaf_view(
                &scalar,
                &positions,
                leaves,
                coefficients,
                domain,
                &[],
            )?
        };
        queries.push((positions, values));
    }
    let q: Vec<_> = rounds.iter().map(FoldChallenges::a).collect();
    let k = q.len();
    let size = usize::try_from(first.prefix().get()).map_err(|_| invalid.clone())?;
    let tail_main = first.main();
    // A source's extra row `r` folds to tail row `r + extra − message`, so its flat
    // coordinate `t` lies at `t + (extra − message)·2^k` on the point `q ‖ p`.
    let mut shifts = Vec::with_capacity(entered.len());
    for (slots, source) in join.slots().iter().zip(join.lanes()) {
        let rows = source.coefficients().saturating_sub(slots.message);
        let fits = slots.extra >= tail_main && slots.extra + rows <= size;
        let shift = slots.extra.checked_sub(slots.message).filter(|_| fits);
        let shift = if rows == 0 { Some(0) } else { shift };
        shifts.push((shift.ok_or(invalid.clone())? as u64) << k);
    }
    let carried = |fold: &[OpeningElement], rows: Range<u64>| {
        let point: Vec<_> = q.iter().chain(fold).copied().collect();
        let mut sums = row_zeros(&rows, 0).map_err(WhirError::PointEvaluation)?;
        let add = |sums: &mut [OpeningElement], values: Result<Vec<_>, _>, scale| {
            let values = values.map_err(WhirError::PointEvaluation)?;
            if values.len() != sums.len() {
                return Err(invalid.clone());
            }
            for (sum, value) in sums.iter_mut().zip(values) {
                *sum += scale * value;
            }
            Ok(())
        };
        let shifted = |t: u64, shift| t.checked_add(shift).ok_or(invalid.clone());
        for ((weight, (main, _, runs, cells)), &shift) in weights.iter().zip(&entered).zip(&shifts)
        {
            let rest = weight.rest(*main, &point, rows.clone(), shift);
            add(&mut sums, rest, OpeningElement::one())?;
            for run in runs {
                run.check()?;
                let at = shifted(run.at, shift)?;
                let run_sums = shifted_rows(&point, rows.clone(), at, &run.factors, run.len);
                add(&mut sums, run_sums, run.scale)?;
            }
            for &(t, w) in cells {
                add_row_entry(&mut sums, rows.start, &point, shifted(t, shift)?, w);
            }
        }
        Ok(sums)
    };
    let state = WhirVerifierState {
        geometry: PrivateTrace::geometry(tail),
        suite,
        root,
        samples: pads.points().into_iter().zip(answers).collect(),
        pads: Some(Box::new(pads)),
        context: OracleContext::Geometry(tail.clone()),
    };
    let mut body = OpeningBody::streamed(tail, &state, messages.input)?;
    let mask = body.mask_site()?;
    let (entry, lambda) = Entry::draw_after(&state, transcript, mask, true)?;
    let lambda = lambda.ok_or(invalid.clone())?;
    let mut scale = lambda;
    let (mut scaled, mut runs) = (Vec::with_capacity(queries.len()), Vec::new());
    for (((positions, values), slots), source) in queries.iter().zip(join.slots()).zip(join.lanes())
    {
        for (&x, &value) in positions.iter().zip(values) {
            sigma += scale * value;
            let mut w = [OpeningElement::zero(); 32];
            let w = w
                .get_mut(..source.transform_log())
                .ok_or(WhirError::ClosingIdentityMismatch)?;
            coordinates(source.domain(), x, w)?;
            let extra = slots.message as u64..source.coefficients().max(slots.message) as u64;
            for mut run in Run::basis(w, scale, extra) {
                let at = usize::try_from(run.at).map(|t| slots.row(t) as u64);
                run.at = at.map_err(|_| invalid.clone())?;
                if run.at.saturating_add(run.len) > size as u64 {
                    return Err(invalid);
                }
                runs.push(run);
            }
            let c = slots.message.trailing_zeros() as usize;
            let one = OpeningElement::one();
            scaled.push((
                scale,
                *slots,
                w.iter().take(c).map(|&w| [one, w]).collect::<Vec<_>>(),
            ));
            scale *= lambda;
        }
    }
    let claim = PrivateClaim {
        sigma,
        carried: (size.saturating_sub(tail_main), carried),
        runs,
        main: |p: &[OpeningElement]| {
            let point: Vec<_> = q.iter().chain(p).copied().collect();
            let mut main = OpeningElement::zero();
            for ((weight, (flat, samples, ..)), slots) in
                weights.iter().zip(&entered).zip(join.slots())
            {
                let offset = (slots.main as u64) << k;
                main += weight
                    .main(*flat, &point, offset)
                    .map_err(WhirError::PointEvaluation)?;
                for (scale, factors) in samples {
                    main += *scale * shifted_sum(&point, offset, factors, *flat as u64);
                }
            }
            for (scale, slots, factors) in &scaled {
                main += *scale * shifted_sum(p, slots.main as u64, factors, slots.message as u64);
            }
            Ok(main)
        },
    };
    body.run_private(transcript, entry, claim, tags)
}
