//! A private commitment from its binding to its opening, alone or with other
//! private sources and the static table through a join (`specs/zk-whir.md`,
//! "Leaves, commitments and sessions" and "Joint entrance for several sources").

use super::body::ordered::Messages;
use super::*;
use crate::points::{equality_table, shifted_sum};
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

/// A source's packing weight `w` on its level 0's flat coefficients: its value at a
/// point over the first `main`, and the rest densely.
pub trait SourceWeight {
    /// `Σ_(t < main) w[t]·eq(point, offset + t)`.
    fn main(&self, main: usize, point: &[OpeningElement], offset: u64) -> OpeningElement;
    /// `w[t]` from `t = main` to the source's last weighed coefficient.
    fn rest(&self, main: usize) -> Vec<OpeningElement>;
}

/// A dense weight, for tests.
#[cfg(any(test, feature = "test-utils"))]
impl SourceWeight for Vec<OpeningElement> {
    fn main(&self, main: usize, point: &[OpeningElement], offset: u64) -> OpeningElement {
        let eq = |t: u64| crate::points::eq_index(point, t as usize).unwrap_or_default();
        self.iter()
            .take(main)
            .zip(offset..)
            .map(|(&w, t)| w * eq(t))
            .sum()
    }

    fn rest(&self, main: usize) -> Vec<OpeningElement> {
        self.get(main..).unwrap_or_default().to_vec()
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
            let one = weights.pop().filter(|_| weights.is_empty());
            let (weight, rest) = held.get_or_init(|| {
                let rest = one.as_ref().map_or_else(Vec::new, |w| w.rest(main));
                (one, rest)
            });
            PrivateClaim {
                sigma,
                carried: rest.as_slice(),
                runs: Vec::new(),
                main: move |q: &[OpeningElement]| {
                    let weight = weight.as_ref().ok_or(WhirError::ClosingIdentityMismatch)?;
                    Ok(weight.main(main, q, 0))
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
    // Each source's flat main `l·K`, its weight past it and its samples' scales.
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
        let mut rest = weight.rest(main);
        if main + rest.len() > prefix {
            return Err(WhirError::Shape {
                part: WhirPart::LaneValues,
                expected: prefix,
                actual: main + rest.len(),
            });
        }
        rest.resize(lanes.values() - main, OpeningElement::zero());
        let mut scales = Vec::new();
        if let Some(source) = lanes.private() {
            let (pads, mask) = state.pads().zip(masks.next()).ok_or(invalid.clone())?;
            let (gamma, epsilon) = (draw_element(transcript)?, draw_nonzero(transcript)?);
            let mut scale = gamma;
            for (j, &(_, y)) in state.samples.iter().enumerate() {
                sigma += scale * y;
                let samples = rest
                    .get_mut(..(prefix + 2).saturating_sub(main))
                    .ok_or(invalid.clone())?;
                pads.add_run(j, scale, main as u64, samples);
                scales.push((scale, pads.factors(j, main.trailing_zeros() as usize)));
                scale *= gamma;
            }
            sigma += epsilon * mask;
            for (t, omega) in source.mask().entries() {
                let slot = t.checked_sub(main).and_then(|t| rest.get_mut(t));
                *slot.ok_or(invalid.clone())? += epsilon * omega;
            }
        }
        entered.push((main, rest, scales));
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
    let eq = equality_table(&q).map_err(WhirError::PointEvaluation)?;
    let size = usize::try_from(first.prefix().get()).map_err(|_| invalid.clone())?;
    let tail_main = first.main();
    let mut carried = vec![OpeningElement::zero(); size.saturating_sub(tail_main)];
    let mut add = |row: usize, value| {
        let slot = row
            .checked_sub(tail_main)
            .and_then(|row| carried.get_mut(row));
        slot.map(|slot| *slot += value)
            .ok_or_else(|| invalid.clone())
    };
    for ((_, rest, _), (slots, source)) in entered.iter().zip(join.slots().iter().zip(join.lanes()))
    {
        let rows = source.coefficients().saturating_sub(slots.message);
        for (r, row) in (slots.message..).zip(rest.chunks(eq.len()).take(rows)) {
            add(
                slots.row(r),
                row.iter().zip(&eq).map(|(&w, &e)| w * e).sum::<F128>(),
            )?;
        }
    }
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
    let k = q.len();
    let claim = PrivateClaim {
        sigma,
        carried: &carried,
        runs,
        main: |p: &[OpeningElement]| {
            let point: Vec<_> = q.iter().chain(p).copied().collect();
            let mut main = OpeningElement::zero();
            for ((weight, (flat, _, samples)), slots) in
                weights.iter().zip(&entered).zip(join.slots())
            {
                let offset = (slots.main as u64) << k;
                main += weight.main(*flat, &point, offset);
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
