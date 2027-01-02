//! The records host of a zero-knowledge row (`specs/zk-hidden-shape.md`,
//! "Activity and coverage" and "Shape columns and check order", Records),
//! after the stall host: over the global rank `u` of every reserved Keccak,
//! crossing and Xbigint class in increasing ID order, `log₂ A_t` rounds of `Σ_u eq(τ,u) Σ_k c_k E_k = 0`
//! over the activity `a`, the Keccak flags `s_0, s_1`, the pointer bits `x_h`, the next pointer bits
//! `y_h = x_h⁺` and the borrows `b_1, …, b_t`, with `b_0 = 0`, `a⁺` zero at the
//! last rank of each class and every lane zero from rank `Σ_c B_c` on. The
//! equations are the bit `a`, `a⁺(1 + a)`, then with a Keccak class the bits `s_0`, `s_1`,
//! `s_0 s_1` and `K (s_0 + s_1 + a)` for the indicator `K` of the Keccak ranks, which come
//! first, then for each `h` `(1 + a) x_h`, the
//! bit `b_(h+1)` and `b_(h+1) + (1 + x_h) y_h + (1 + x_h + y_h) b_h`, then
//! `a⁺(1 + b_t)`.

use crate::bitz::bridge::bigint::neutral::routed_neutral;
use crate::bitz::bridge::bigint::RegisteredBigint;
use crate::bitz::bridge::bigint_record::BigintRecordReduction;
use crate::bitz::bridge::classes::MembershipPoint;
use crate::bitz::bridge::coverage::RegisteredCoverage;
use crate::commitment::BitsCommitmentScheme;
use crate::bitz::bigint::BigintPlacement;
use crate::domain::{ActivityRange, ActivityRuns, StageDomain, Sum, TraceRead};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::points;
use crate::proof::stream::{Channel, Source};
use crate::stages::memory::bytecode::stall::{exit, failure};
use crate::stages::memory::prefix::grind_group;
use crate::statement::{CheckedInputs, PointerCells};
use crate::transcript::absorb_send;
use crate::whir::lanes::classes_allowance;
use binary_jolt_arith::family::capacity::{ranges, RecordType, Reservation};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_transcript::event::{Encoding, EventId, Message};
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::keccak::KeccakPartition;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::DegreeSchedule;
use jolt_transcript::FieldTranscript;
use std::sync::Arc;

type Read<T> = Result<T, BinaryJoltVerifierError>;

pub const STAGE: &str = "memory.records";
pub const DEGREE: usize = 3;

/// The exit lanes `a, a⁺, s_0..s_(F−1), x_0..x_(t−1), y_0..y_(t−1), b_1..b_t` at pointer
/// width `t` with `F` Keccak flag lanes.
pub const fn lanes(t: usize, flags: usize) -> usize {
    2 + flags + 3 * t
}

/// The Keccak flag lanes `F`: one per flavour of a partition (`KeccakPartition::flavours`)
/// when the row reserves a Keccak class, else none.
pub const fn flag_width(keccak: bool) -> usize {
    if keccak { KeccakPartition::Short.flavours().len() } else { 0 }
}

/// The Keccak flag lanes `F` of `classes`.
pub fn flags(classes: &[Reservation]) -> usize {
    flag_width(classes.iter().any(|class| matches!(class.ty(), RecordType::Keccak(_))))
}

/// The coefficients `c_0, …` in equation order: the bit `a`, the prefix, the `F` flag bits
/// with their pair and sum, three per pointer bit and the final gate.
pub const fn equations(t: usize, flags: usize) -> usize {
    3 + 3 * t + if flags > 0 { flags + 2 } else { 0 }
}

/// The rounds of the host at `log_T`, `log₂ A_t` for the Classes allowance `A_t`.
pub fn rounds(log_T: usize) -> Option<usize> {
    let allowance = classes_allowance(u32::try_from(log_T).ok()?)?;
    usize::try_from(allowance.ilog2()).ok()
}

/// The private fields that the host adds at `log_T` with `flags` flag lanes: its exit
/// lanes and the `DEGREE` fields of each round.
pub fn pads(log_T: usize, flags: usize) -> Option<usize> {
    rounds(log_T)?.checked_mul(DEGREE)?.checked_add(lanes(log_T, flags))
}

/// The loss of the initial group: `τ` of `variables` coordinates and the
/// linear coefficients.
pub const fn loss(variables: usize) -> usize {
    variables + 1
}

/// The reserved Keccak, crossing and Xbigint classes of `checked`'s zero-knowledge row
/// in increasing ID order; a clear row has none.
pub fn classes<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Read<Vec<Reservation>> {
    if !checked.is_zero_knowledge() {
        return Ok(Vec::new());
    }
    let capacities = checked.declared_capacities()?;
    Ok(capacities.iter().copied().filter(|class| hosted(class.ty()) && class.capacity() > 0).collect())
}

/// Whether the records host checks the activity and order of class `ty`.
pub fn hosted(ty: RecordType) -> bool {
    ty.straddle_index().is_some() || matches!(ty, RecordType::Bigint(_) | RecordType::Keccak(_))
}

/// Each hosted class of `classes` with the host rank of its first record: the
/// capacities of the hosted classes before it, in increasing ID order.
pub(crate) fn first_ranks<'c>(
    classes: impl IntoIterator<Item = &'c Reservation>,
) -> impl Iterator<Item = (&'c Reservation, u64)> {
    let hosted = classes.into_iter().filter(|class| hosted(class.ty()));
    hosted.scan(0, |first, class| {
        let start = *first;
        *first += u64::from(class.capacity());
        Some((class, start))
    })
}

/// The records-host rank of each Bigint class's first record among the hosted `classes`, by
/// flavour ordinal.
pub(crate) fn bigint_hosts<'c>(
    classes: impl IntoIterator<Item = &'c Reservation>,
) -> [Option<u64>; BigintFlavour::COUNT] {
    let mut hosts = [None; BigintFlavour::COUNT];
    for (class, host) in first_ranks(classes) {
        let RecordType::Bigint(flavour) = class.ty() else {
            continue;
        };
        if let Some(slot) = hosts.get_mut(usize::from(flavour.index())) {
            *slot = Some(host);
        }
    }
    hosts
}

/// Activates each Xbigint record reduction of `records` at the host rank of its class's first
/// record among the hosted `classes`, so that it reads the host's activity at `r_3`.
pub fn activate_bigint<V: Clone>(
    classes: &[Reservation],
    records: &mut [BigintRecordReduction<V>],
    r_3: &[F128],
) -> Read<()> {
    for (ordinal, host) in bigint_hosts(classes).into_iter().enumerate() {
        let Some(host) = host else {
            continue;
        };
        let record = records.iter_mut().find(|record| record.class() == ordinal);
        record.ok_or(ProofDecodeError::ProofShape)?.activate(host, r_3)?;
    }
    Ok(())
}

/// The event of a zero-knowledge row's Bigint membership masses, one per each of its `classes`.
pub fn membership_event(classes: usize) -> EventId<'static> {
    EventId {
        stage: "bigint.membership",
        message: Message::Output,
        member: 0,
        occurrence: 0,
        encoding: Encoding::Vector,
        width: classes,
    }
}

/// The event of a zero-knowledge row's neutral-word corrections, one per corrected Bigint gather.
pub fn neutral_event(gathers: usize) -> EventId<'static> {
    EventId {
        stage: "bigint.neutral",
        ..membership_event(gathers)
    }
}

/// Each corrected gather's `ν = Σ_i Ω(i) a_i` that a zero-knowledge row sends after the
/// gathers' last draw, obliged to its activity runs on the records host, and the correction of
/// its target; a clear row sends none.
pub(crate) fn receive_neutral<'a, T: FieldTranscript<F128>, D: StageDomain>(
    classes: &[Reservation],
    (placement, registered): (&BigintPlacement, &mut RegisteredBigint<D::Value>),
    channel: &mut Channel<'a, impl Source<'a>, T>,
    domain: &mut D,
) -> Read<()> {
    if classes.is_empty() {
        return Ok(());
    }
    let corrections = (registered.neutral_gathers(placement)).map_err(|e| failure(STAGE, e))?;
    if corrections.is_empty() {
        return Ok(());
    }
    let hosts = bigint_hosts(classes);
    let sent = channel.stream.vector(corrections.len())?;
    absorb_send(&mut channel.transcript, &sent);
    domain.receive(&neutral_event(corrections.len()));
    let values = domain.private_vector(sent)?.values;
    for (nu, correction) in values.iter().zip(&corrections) {
        let mut runs = Vec::new();
        for (ordinal, local) in &correction.classes {
            let host = hosts.get(*ordinal).copied().flatten();
            let host = host.ok_or(ProofDecodeError::ProofShape)?;
            let hosted = local.iter().map(|(first, point, scale)| (host + first, point.clone(), *scale));
            runs.extend(hosted);
        }
        domain.oblige_trace(|_| (nu.clone(), TraceRead::Activity { range: ActivityRange::Classes, runs }));
        (registered.correct_neutral(domain, correction, nu)).map_err(|e| failure(STAGE, e))?;
    }
    Ok(())
}

/// For each class of `placement` at its membership point `τ`, the runs of the records host's
/// activity that give its mass `Σ_i eq(τ, i) a_i`: one per rank span, from the class's first
/// rank among the hosted `classes`. A clear row hosts no class and has none.
pub fn membership_runs(
    classes: &[Reservation],
    placement: &BigintPlacement,
    taus: &[Vec<F128>],
) -> Read<Option<Vec<ActivityRuns>>> {
    if classes.is_empty() {
        return Ok(None);
    }
    let hosts = bigint_hosts(classes);
    let runs = placement.classes().iter().zip(taus).map(|(placed, tau)| {
        let host = hosts.get(placed.ordinal()).copied().flatten();
        let host = host.ok_or(ProofDecodeError::ProofShape)?;
        points::activity_runs(tau, ranges(placed.capacity()).map(|(first, log)| (host + first, first, log))).map_err(|e| failure(STAGE, e))
    });
    runs.collect::<Read<_>>().map(Some)
}

/// Each Bigint class's membership mass that a zero-knowledge row sends after the points
/// `taus`, obliged to its [`membership_runs`]; a clear row sends none.
pub(crate) fn receive_masses<'a, T: FieldTranscript<F128>, D: StageDomain>(
    classes: &[Reservation],
    (placement, taus): (&BigintPlacement, &[Vec<F128>]),
    channel: &mut Channel<'a, impl Source<'a>, T>,
    domain: &mut D,
) -> Read<Option<Vec<D::Value>>> {
    let Some(runs) = membership_runs(classes, placement, taus)? else {
        return Ok(None);
    };
    let sent = channel.stream.vector(runs.len())?;
    absorb_send(&mut channel.transcript, &sent);
    domain.receive(&membership_event(runs.len()));
    let masses = domain.private_vector(sent)?.values;
    for (mass, runs) in masses.iter().zip(runs) {
        domain.oblige_trace(|_| (mass.clone(), TraceRead::Activity { range: ActivityRange::Classes, runs }));
    }
    Ok(Some(masses))
}

/// The event of a zero-knowledge row's M membership masses `[μ_A, μ_I]`.
pub fn m_membership_event() -> EventId<'static> {
    EventId {
        stage: "integer.membership",
        ..membership_event(2)
    }
}

/// The M membership masses `[μ_A, μ_I]` that a `hidden` row sends after the membership point
/// of `membership`, obliged to their runs of the M activity range; a clear row sends none.
pub(crate) fn receive_m_masses<'a, T: FieldTranscript<F128>, D: StageDomain>(
    hidden: bool,
    placement: &RecordPlacement,
    membership: Option<&MembershipPoint>,
    channel: &mut Channel<'a, impl Source<'a>, T>,
    domain: &mut D,
) -> Read<Option<[D::Value; 2]>> {
    let Some(membership) = membership.filter(|_| hidden) else {
        return Ok(None);
    };
    let runs = membership.runs(placement).map_err(|e| failure(STAGE, e))?;
    let sent = channel.stream.vector(runs.len())?;
    absorb_send(&mut channel.transcript, &sent);
    domain.receive(&m_membership_event());
    let masses = domain.private_vector(sent)?.values;
    for (mass, runs) in masses.iter().zip(runs) {
        let range = ActivityRange::IntegerM;
        domain.oblige_trace(|_| (mass.clone(), TraceRead::Activity { range, runs }));
    }
    let [advice, imm] = <[_; 2]>::try_from(masses).map_err(|_| ProofDecodeError::ProofShape)?;
    Ok(Some([advice, imm]))
}

/// The event of a zero-knowledge row's M neutral-word corrections, one per corrected gather.
pub fn m_neutral_event(gathers: usize) -> EventId<'static> {
    EventId {
        stage: "integer.neutral",
        ..membership_event(gathers)
    }
}

/// Each M gather's `ν = Σ_i Ω(i) a_i` that a zero-knowledge row sends after the gather
/// combination, obliged to its runs of the M activity range, and the correction of its target;
/// a clear row has no correction and sends none.
pub(crate) fn receive_m_neutral<'a, T: FieldTranscript<F128>, D: StageDomain>(
    registered: &mut RegisteredCoverage<D::Value>,
    channel: &mut Channel<'a, impl Source<'a>, T>,
    domain: &mut D,
) -> Read<()> {
    let corrections = registered.take_neutral();
    if corrections.is_empty() {
        return Ok(());
    }
    let sent = channel.stream.vector(corrections.len())?;
    absorb_send(&mut channel.transcript, &sent);
    domain.receive(&m_neutral_event(corrections.len()));
    let values = domain.private_vector(sent)?.values;
    for (nu, correction) in values.iter().zip(&corrections) {
        let (range, runs) = (ActivityRange::IntegerM, correction.runs());
        domain.oblige_trace(|_| (nu.clone(), TraceRead::Activity { range, runs }));
        (registered.correct_neutral(domain, correction, nu)).map_err(|e| failure(STAGE, e))?;
    }
    Ok(())
}

/// The bytes that a zero-knowledge row's Bigint classes send above their clear outputs: each
/// sends its membership mass, and its split reads and `a(u)` in place of the digits and the
/// combined read, and with a nonzero neutral word the two RAM gathers send their `ν`.
pub fn bigint_allowance<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Option<usize> {
    if !checked.is_zero_knowledge() {
        return Some(0);
    }
    let classes = checked.families().bigint_placement().map_or(&[][..], |p| p.classes());
    let neutral = (classes.iter())
        .any(|class| routed_neutral(class.ordinal()).is_some_and(|w| w.iter().any(|&w| w != 0)));
    classes.iter().try_fold(if neutral { 32usize } else { 0 }, |bytes, class| {
        let hidden = BigintRecordReduction::hidden_claim_count(class);
        let extra = hidden.checked_sub(BigintRecordReduction::planned_claim_count(class))?;
        bytes.checked_add(extra.checked_add(1)?.checked_mul(16)?)
    })
}

/// The bytes that a zero-knowledge row with a reserved M class sends above its clear outputs:
/// the M membership masses `μ_A` and `μ_I` and the `ν` of at most four neutral gathers.
pub fn m_allowance<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> usize {
    if checked.m_activity_bits() > 0 {
        // `integer.membership` and at most four `integer.neutral` fields.
        16 * (2 + 4)
    } else {
        0
    }
}

/// The most bytes that the host sends at `log_T` when `classes` is not empty:
/// its initial nonce, its rounds with their nonces, then its exit.
pub fn wire_allowance(log_T: usize, classes: &[Reservation]) -> Option<usize> {
    if classes.is_empty() {
        return Some(0);
    }
    let rounds = rounds(log_T)?.checked_mul(16 * DEGREE + 8)?;
    rounds.checked_add(8)?.checked_add(16 * lanes(log_T, flags(classes)))
}

/// Draws `τ` of `variables` coordinates, low first, then the [`equations`]
/// coefficients in equation order.
pub fn draw(
    transcript: &mut impl FieldTranscript<F128>,
    variables: usize,
    (t, flags): (usize, usize),
) -> Read<(Vec<F128>, Vec<F128>)> {
    let tau = transcript.challenge_vector(variables)?;
    Ok((tau, transcript.challenge_vector(equations(t, flags))?))
}

/// The exit event of the host at pointer width `t` with `flags` flag lanes, which
/// follows its rounds.
pub fn exit_event(t: usize, flags: usize) -> EventId<'static> {
    exit(STAGE, lanes(t, flags))
}

/// The ranks of the Keccak classes in `classes`, which precede every other hosted class.
pub fn keccak_ranks(classes: &[Reservation]) -> u64 {
    let keccak = classes.iter().filter(|class| matches!(class.ty(), RecordType::Keccak(_)));
    keccak.map(|class| u64::from(class.capacity())).sum()
}

/// Runs the host when the row reserves a hosted class and obliges its exit
/// lanes to the Classes range and the records' pointer indicators at the final
/// point.
pub(crate) fn verify_stream<'a, S: BitsCommitmentScheme, T: FieldTranscript<F128>, D: StageDomain>(
    checked: &CheckedInputs<'_, S>,
    channel: &mut Channel<'a, impl Source<'a>, T>,
    domain: &mut D,
) -> Read<()> {
    let classes = classes(checked)?;
    if classes.is_empty() {
        return Ok(());
    }
    let (t, flags) = (checked.log_T(), flags(&classes));
    let variables = rounds(t).ok_or(ProofDecodeError::ProofShape)?;
    grind_group(channel, (STAGE, loss(variables)))?;
    let (tau, coefficients) = draw(&mut channel.transcript, variables, (t, flags))?;
    let schedule = DegreeSchedule::binary_uniform(variables, DEGREE);
    let zero = domain.constant(F128::zero());
    let (rho, claim) = channel.reduce_framed_in(STAGE, Some(0), &schedule, zero, domain)?;
    let sent = channel.stream.vector(lanes(t, flags))?;
    absorb_send(&mut channel.transcript, &sent);
    domain.receive(&exit_event(t, flags));
    let lanes = domain.private_vector(sent)?.values;
    let cells = Arc::new(checked.families().pointer_cells(&classes)?);
    for (lane, read) in lanes.iter().zip(reads(&classes, (t, flags), &cells, &rho)) {
        domain.oblige_trace(|_| (lane.clone(), read));
    }
    let point = |error| failure(STAGE, error);
    let weight = points::eq(&tau, &rho).map_err(point)?;
    let keccak = keccak_ranks(&classes);
    let below = (0..rho.len()).map(|i| if keccak >> i & 1 == 1 { F128::one() } else { F128::zero() });
    let below = if keccak >> rho.len() == 0 { points::lt(&rho, &below.collect::<Vec<_>>()).map_err(point)? } else { F128::one() };
    check(domain, (weight, t, (flags > 0).then_some(below)), &coefficients, &lanes, &claim)
}

/// The reads of `classes` at pointer width `t` with `flags` flag lanes and the final
/// point `rho`, in lane order: column `h` of the Classes range starts at bit `h·2^|rho|`,
/// the shifted activity breaks at each class start after the first, and flag `f` is
/// pointer bit `t + f` of the cells.
fn reads<'r>(
    classes: &[Reservation],
    (t, flags): (usize, usize),
    cells: &'r Arc<PointerCells>,
    rho: &'r [F128],
) -> impl Iterator<Item = TraceRead> + 'r {
    let starts: Vec<u64> = first_ranks(classes).map(|(_, first)| first).skip(1).collect();
    let len = classes.iter().map(|class| u64::from(class.capacity())).sum();
    let run = move |column: u64, shift, breaks| TraceRead::Classes {
        start: column << rho.len(),
        len,
        point: rho.to_vec(),
        shift,
        breaks,
    };
    let pointer = move |bit, shift| TraceRead::Pointer {
        cells: Arc::clone(cells),
        len,
        point: rho.to_vec(),
        bit,
        shift,
    };
    let (current, next) = ((0..t).map(move |h| pointer(h, false)), (0..t).map(move |h| pointer(h, true)));
    let flags = (t..t + flags).map(move |bit| pointer(bit, false));
    let borrows = (1..=t as u64).map(move |c| run(c, false, Vec::new()));
    let activity = [run(0, false, Vec::new()), run(0, true, starts)].into_iter();
    activity.chain(flags).chain(current).chain(next).chain(borrows)
}

/// Checks `claim = eq(τ,ρ) Σ_k c_k E_k` as the linear part and `1 + 2t`
/// pairs: `a` against `c₀a + c₁a⁺ + Σ c_x,h x_h`, each `x_h` against
/// `c_r,h (y_h + b_h)`, and each `b_j` against
/// `c_b,j b_j + c_r,j y_j + [j = t] c_g a⁺`. With `keccak`, the value `K(ρ)` of the
/// Keccak-rank indicator, it also checks the flags as `s_0` against `c_2 s_0 + c_4 s_1`
/// and `s_1` against `c_3 s_1`.
pub fn check<D: StageDomain>(
    domain: &mut D,
    (weight, t, keccak): (F128, usize, Option<F128>),
    coefficients: &[F128],
    lanes: &[D::Value],
    claim: &D::Value,
) -> Read<()> {
    let shape = || BinaryJoltVerifierError::from(ProofDecodeError::ProofShape);
    let flags = flag_width(keccak.is_some());
    if lanes.len() != self::lanes(t, flags) || coefficients.len() != equations(t, flags) {
        return Err(shape());
    }
    let lane = |i: usize| lanes.get(i).ok_or_else(shape);
    let c = |k: usize| coefficients.get(k).copied().ok_or_else(shape);
    let (p, o) = (2 + flags, equations(t, flags) - 1 - 3 * t);
    let (a, next, c0, c1, gate) = (lane(0)?, lane(1)?, c(0)?, c(1)?, c(o + 3 * t)?);
    let (x, y, b) = (|h| lane(p + h), |h| lane(p + t + h), |j: usize| lane(p - 1 + 2 * t + j));
    let (cx, cb, cr) = (|h| c(o + 3 * h), |h| c(o + 1 + 3 * h), |h| c(o + 2 + 3 * h));
    let zero = domain.constant(F128::zero());
    let mut sum = Sum::new(zero.clone());
    sum.add_scaled(domain, a, weight * c0);
    sum.add_scaled(domain, next, weight * (c1 + gate));
    if let Some(keccak) = keccak {
        let (s0, s1, total) = (lane(2)?, lane(3)?, weight * keccak * c(5)?);
        sum.add_scaled(domain, a, total);
        sum.add_scaled(domain, s0, weight * c(2)? + total);
        sum.add_scaled(domain, s1, weight * c(3)? + total);
        let pair = domain.add_scaled(&domain.scale(s0, c(2)?), s1, c(4)?);
        sum.add_chain(domain, [s0.clone(), pair].into_iter(), weight)?;
        sum.add_chain(domain, [s1.clone(), s1.clone()].into_iter(), weight * c(3)?)?;
    }
    let mut left = domain.add_scaled(&domain.scale(a, c0), next, c1);
    for h in 0..t {
        sum.add_scaled(domain, x(h)?, weight * cx(h)?);
        sum.add_scaled(domain, b(h + 1)?, weight * (cb(h)? + cr(h)?));
        sum.add_scaled(domain, y(h)?, weight * cr(h)?);
        if h > 0 {
            sum.add_scaled(domain, b(h)?, weight * cr(h)?);
        }
        left = domain.add_scaled(&left, x(h)?, cx(h)?);
    }
    sum.add_chain(domain, [a.clone(), left].into_iter(), weight)?;
    for h in 0..t {
        let borrow = if h > 0 { domain.add(y(h)?, b(h)?) } else { y(h)?.clone() };
        sum.add_chain(domain, [x(h)?.clone(), borrow].into_iter(), weight * cr(h)?)?;
    }
    for j in 1..=t {
        let mut right = domain.scale(b(j)?, cb(j - 1)?);
        if j < t {
            right = domain.add_scaled(&right, y(j)?, cr(j)?);
        } else {
            right = domain.add_scaled(&right, next, gate);
        }
        sum.add_chain(domain, [b(j)?.clone(), right].into_iter(), weight)?;
    }
    (sum.check(domain, claim))
        .map_err(|error| D::error(error, || failure(STAGE, "the records host's final claim disagrees")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::counted::Counted;

    // keep: (e) the final check holds exactly on an active prefix of bits whose
    // pointers increase through their borrows
    #[test]
    fn the_final_check_rejects_each_broken_record() {
        let t = 2;
        let coefficients: Vec<_> = (0..equations(t, 0) as u128).map(|k| F128::from_raw(3 + 2 * k)).collect();
        let run = |lanes: [u128; 8]| {
            let lanes = lanes.map(F128::from_raw);
            let mut domain = Counted::default();
            let zero = F128::zero();
            let weight = (F128::from_raw(11), t);
            let ok = check(&mut domain, (weight.0, weight.1, None), &coefficients, &lanes, &zero).is_ok();
            (ok, (domain.0, domain.1))
        };
        // a, a⁺, x_0, x_1, y_0, y_1, b_1, b_2: cycle 1 then cycle 2.
        assert_eq!(run([1, 1, 1, 0, 0, 1, 0, 1]), (true, (0, 5)));
        assert!(run([1, 0, 0, 0, 0, 0, 0, 0]).0);
        assert!(run([0, 0, 0, 0, 0, 0, 0, 0]).0);
        for broken in [
            [2, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 1, 1, 1],
            [1, 1, 1, 0, 0, 1, 0, 0],
            [1, 1, 0, 1, 1, 0, 1, 0],
        ] {
            assert!(!run(broken).0, "{broken:?}");
        }
    }
}
