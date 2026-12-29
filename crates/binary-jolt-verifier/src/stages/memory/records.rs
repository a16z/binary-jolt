//! The records host of a zero-knowledge row (`specs/zk-hidden-shape.md`,
//! "Activity and coverage" and "Shape columns and check order", Records),
//! after the stall host: over the global rank `u` of every reserved crossing
//! and Xbigint class in increasing ID order, `log₂ A_t` rounds of `Σ_u eq(τ,u) Σ_k c_k E_k = 0`
//! over the activity `a`, the pointer bits `x_h`, the next pointer bits
//! `y_h = x_h⁺` and the borrows `b_1, …, b_t`, with `b_0 = 0`, `a⁺` zero at the
//! last rank of each class and every lane zero from rank `Σ_c B_c` on. The
//! equations are the bit `a`, `a⁺(1 + a)`, then for each `h` `(1 + a) x_h`, the
//! bit `b_(h+1)` and `b_(h+1) + (1 + x_h) y_h + (1 + x_h + y_h) b_h`, then
//! `a⁺(1 + b_t)`.

use crate::commitment::BitsCommitmentScheme;
use crate::domain::{StageDomain, Sum, TraceRead};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::points;
use crate::proof::stream::{Channel, Source};
use crate::stages::memory::bytecode::stall::{exit, failure};
use crate::stages::memory::prefix::grind_group;
use crate::statement::{CheckedInputs, PointerCells};
use crate::transcript::absorb_send;
use crate::whir::lanes::classes_allowance;
use binary_jolt_arith::family::capacity::{RecordType, Reservation};
use binary_jolt_transcript::event::EventId;
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_field::{Zero, F128};
use jolt_sumcheck::DegreeSchedule;
use jolt_transcript::FieldTranscript;
use std::sync::Arc;

type Read<T> = Result<T, BinaryJoltVerifierError>;

pub const STAGE: &str = "memory.records";
pub const DEGREE: usize = 3;

/// The exit lanes `a, a⁺, x_0..x_(t−1), y_0..y_(t−1), b_1..b_t` at pointer
/// width `t`.
pub const fn lanes(t: usize) -> usize {
    2 + 3 * t
}

/// The rounds of the host at `log_T`, `log₂ A_t` for the Classes allowance `A_t`.
pub fn rounds(log_T: usize) -> Option<usize> {
    let allowance = classes_allowance(u32::try_from(log_T).ok()?)?;
    usize::try_from(allowance.ilog2()).ok()
}

/// The private fields that the host adds at `log_T`: its exit lanes and the
/// `DEGREE` fields of each round.
pub fn pads(log_T: usize) -> Option<usize> {
    rounds(log_T)?.checked_mul(DEGREE)?.checked_add(lanes(log_T))
}

/// The loss of the initial group: `τ` of `variables` coordinates and the
/// linear coefficients.
pub const fn loss(variables: usize) -> usize {
    variables + 1
}

/// The reserved crossing and Xbigint classes of `checked`'s zero-knowledge row
/// in increasing ID order; a clear row has none.
pub fn classes<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Read<Vec<Reservation>> {
    if !checked.is_zero_knowledge() {
        return Ok(Vec::new());
    }
    let capacities = checked.declared_capacities()?;
    Ok(capacities.iter().copied().filter(|class| hosted(class.ty()) && class.capacity() > 0).collect())
}

/// Whether the records host checks the activity and order of class `ty`.
pub(crate) fn hosted(ty: RecordType) -> bool {
    ty.straddle_index().is_some() || matches!(ty, RecordType::Bigint(_))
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

/// The most bytes that the host sends at `log_T` when `classes` is not empty:
/// its initial nonce, its rounds with their nonces, then its exit.
pub fn wire_allowance(log_T: usize, classes: &[Reservation]) -> Option<usize> {
    if classes.is_empty() {
        return Some(0);
    }
    let rounds = rounds(log_T)?.checked_mul(16 * DEGREE + 8)?;
    rounds.checked_add(8)?.checked_add(16 * lanes(log_T))
}

/// Draws `τ` of `variables` coordinates, low first, then the `3 + 3t`
/// coefficients in equation order.
pub fn draw(
    transcript: &mut impl FieldTranscript<F128>,
    variables: usize,
    t: usize,
) -> Read<(Vec<F128>, Vec<F128>)> {
    let tau = transcript.challenge_vector(variables)?;
    Ok((tau, transcript.challenge_vector(3 + 3 * t)?))
}

/// The exit event of the host at pointer width `t`, which follows its rounds.
pub fn exit_event(t: usize) -> EventId<'static> {
    exit(STAGE, lanes(t))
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
    let t = checked.log_T();
    let variables = rounds(t).ok_or(ProofDecodeError::ProofShape)?;
    grind_group(channel, (STAGE, loss(variables)))?;
    let (tau, coefficients) = draw(&mut channel.transcript, variables, t)?;
    let schedule = DegreeSchedule::binary_uniform(variables, DEGREE);
    let zero = domain.constant(F128::zero());
    let (rho, claim) = channel.reduce_framed_in(STAGE, Some(0), &schedule, zero, domain)?;
    let sent = channel.stream.vector(lanes(t))?;
    absorb_send(&mut channel.transcript, &sent);
    domain.receive(&exit_event(t));
    let lanes = domain.private_vector(sent)?.values;
    let cells = Arc::new(checked.families().pointer_cells(&classes)?);
    for (lane, read) in lanes.iter().zip(reads(&classes, t, &cells, &rho)) {
        domain.oblige_trace(|_| (lane.clone(), read));
    }
    let weight = points::eq(&tau, &rho).map_err(|error| failure(STAGE, error))?;
    check(domain, (weight, t), &coefficients, &lanes, &claim)
}

/// The reads of `classes` at pointer width `t` and the final point `rho`, in
/// lane order: column `h` of the Classes range starts at bit `h·2^|rho|`, and
/// the shifted activity breaks at each class start after the first.
fn reads<'r>(
    classes: &[Reservation],
    t: usize,
    cells: &'r Arc<PointerCells>,
    rho: &'r [F128],
) -> impl Iterator<Item = TraceRead> + 'r {
    let mut starts: Vec<u64> = (classes.iter())
        .scan(0, |end, class| {
            *end += u64::from(class.capacity());
            Some(*end)
        })
        .collect();
    let len = starts.pop().unwrap_or(0);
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
    let borrows = (1..=t as u64).map(move |c| run(c, false, Vec::new()));
    [run(0, false, Vec::new()), run(0, true, starts)].into_iter().chain(current).chain(next).chain(borrows)
}

/// Checks `claim = eq(τ,ρ) Σ_k c_k E_k` as the linear part and `1 + 2t`
/// pairs: `a` against `c₀a + c₁a⁺ + Σ c_x,h x_h`, each `x_h` against
/// `c_r,h (y_h + b_h)`, and each `b_j` against
/// `c_b,j b_j + c_r,j y_j + [j = t] c_g a⁺`.
pub fn check<D: StageDomain>(
    domain: &mut D,
    (weight, t): (F128, usize),
    coefficients: &[F128],
    lanes: &[D::Value],
    claim: &D::Value,
) -> Read<()> {
    let shape = || BinaryJoltVerifierError::from(ProofDecodeError::ProofShape);
    if lanes.len() != self::lanes(t) || coefficients.len() != 3 + 3 * t {
        return Err(shape());
    }
    let lane = |i: usize| lanes.get(i).ok_or_else(shape);
    let c = |k: usize| coefficients.get(k).copied().ok_or_else(shape);
    let (a, next, c0, c1, gate) = (lane(0)?, lane(1)?, c(0)?, c(1)?, c(2 + 3 * t)?);
    let (x, y, b) = (|h| lane(2 + h), |h| lane(2 + t + h), |j: usize| lane(1 + 2 * t + j));
    let (cx, cb, cr) = (|h| c(2 + 3 * h), |h| c(3 + 3 * h), |h| c(4 + 3 * h));
    let zero = domain.constant(F128::zero());
    let mut sum = Sum::new(zero.clone());
    sum.add_scaled(domain, a, weight * c0);
    sum.add_scaled(domain, next, weight * (c1 + gate));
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
        let coefficients: Vec<_> = (0..3 + 3 * t as u128).map(|k| F128::from_raw(3 + 2 * k)).collect();
        let run = |lanes: [u128; 8]| {
            let lanes = lanes.map(F128::from_raw);
            let mut domain = Counted::default();
            let zero = F128::zero();
            let weight = (F128::from_raw(11), t);
            let ok = check(&mut domain, weight, &coefficients, &lanes, &zero).is_ok();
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
