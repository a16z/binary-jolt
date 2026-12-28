//! The records host of a zero-knowledge row (`specs/zk-hidden-shape.md`,
//! "Activity and coverage" and "Shape columns and check order", Records),
//! after the stall host: for each reserved crossing class of capacity `B`, in
//! increasing ID order, `ceil(log₂ B)` rounds of `Σ_u eq(τ,u) Σ_k c_k E_k = 0`
//! over the activity `a`, the pointer bits `x_h`, the next pointer bits
//! `y_h = x_h⁺` and the borrows `b_1, …, b_t`, with `b_0 = 0` and every lane
//! zero from rank `B` on. The equations are the bit `a`, `a⁺(1 + a)`, then for
//! each `h` `(1 + a) x_h`, the bit `b_(h+1)` and
//! `b_(h+1) + (1 + x_h) y_h + (1 + x_h + y_h) b_h`, then `a⁺(1 + b_t)`.

use crate::commitment::BitsCommitmentScheme;
use crate::domain::{StageDomain, Sum, TraceRead};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::GrindBits;
use crate::points::{self, equality_table};
use crate::proof::stream::{Channel, Source};
use crate::statement::{CheckedInputs, PointerCells};
use crate::transcript::absorb_send;
use binary_jolt_arith::family::capacity::Reservation;
use binary_jolt_transcript::event::{Encoding, EventId, Message, Numbered};
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_field::{Zero, F128};
use jolt_sumcheck::{round_pow_bits, DegreeSchedule};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

type Read<T> = Result<T, BinaryJoltVerifierError>;

pub const STAGE: &str = "memory.records";
pub const DEGREE: usize = 3;

/// The exit lanes `a, a⁺, x_0..x_(t−1), y_0..y_(t−1), b_1..b_t` at pointer
/// width `t`.
pub const fn lanes(t: usize) -> usize {
    2 + 3 * t
}

/// The rounds of a class of `capacity` records, `ceil(log₂ capacity)`.
pub const fn rounds(capacity: u32) -> usize {
    capacity.saturating_sub(1).bit_width() as usize
}

/// The loss of the initial group: `τ` of `variables` coordinates and the
/// linear coefficients.
pub const fn loss(variables: usize) -> usize {
    variables + 1
}

/// The reserved crossing classes of `checked`'s zero-knowledge row; a clear
/// row has none.
pub fn classes<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Read<Vec<Reservation>> {
    if !checked.is_zero_knowledge() {
        return Ok(Vec::new());
    }
    let capacities = checked.declared_capacities()?;
    let classes = capacities.iter().copied();
    let crossing = |class: &Reservation| class.ty().straddle_index().is_some() && class.capacity() > 0;
    Ok(classes.filter(crossing).collect())
}

/// The most bytes that the hosts of `classes` send at `log_T`: each class's
/// initial nonce, its rounds with their nonces, then its exit.
pub fn wire_allowance(log_T: usize, classes: &[Reservation]) -> Option<usize> {
    classes.iter().try_fold(0_usize, |sum, class| {
        let rounds = rounds(class.capacity()).checked_mul(16 * DEGREE + 8)?;
        sum.checked_add(8)?.checked_add(rounds)?.checked_add(16 * lanes(log_T))
    })
}

/// The initial difficulty of a host of `variables` rounds.
pub fn initial_bits<T: FieldTranscript<F128>>(variables: usize) -> Read<u32> {
    round_pow_bits::<F128, T>(loss(variables)).map_err(failure)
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

/// The exit event of host `member` at pointer width `t`, which follows its
/// rounds.
pub fn exit_event(t: usize, member: usize) -> EventId<'static> {
    let event = Numbered::new(STAGE).next(Message::Output, Encoding::Vector, lanes(t));
    EventId { member, ..event }
}

/// Runs the host of each reserved crossing class and obliges its exit lanes
/// to the Classes range and the records' pointer indicators at the final
/// point.
pub(crate) fn verify_stream<'a, S: BitsCommitmentScheme, T: FieldTranscript<F128>, D: StageDomain>(
    checked: &CheckedInputs<'_, S>,
    channel: &mut Channel<'a, impl Source<'a>, T>,
    domain: &mut D,
) -> Read<()> {
    let t = checked.log_T();
    let mut start = 0_u64;
    for (member, class) in classes(checked)?.into_iter().enumerate() {
        let capacity = class.capacity();
        let variables = rounds(capacity);
        let bits = initial_bits::<T>(variables)?;
        let grind = GrindBits::new(bits).ok_or(ProofDecodeError::GrindingDifficulty { bits });
        channel.grind((bits > 0).then_some(grind).transpose()?)?;
        let (tau, coefficients) = draw(&mut channel.transcript, variables, t)?;
        let schedule = DegreeSchedule::binary_uniform(variables, DEGREE);
        let zero = domain.constant(F128::zero());
        let (rho, claim) = channel.reduce_framed_in(STAGE, Some(member), &schedule, zero, domain)?;
        let sent = channel.stream.vector(lanes(t))?;
        absorb_send(&mut channel.transcript, &sent);
        domain.receive(&exit_event(t, member));
        let lanes = domain.private_vector(sent)?.values;
        let cells = checked.families().pointer_cells(class.ty())?;
        let reads = reads((start, u64::from(capacity), t), &cells, &rho)?;
        for (lane, read) in lanes.iter().zip(reads) {
            domain.oblige_trace(|_| (lane.clone(), read));
        }
        let weight = points::eq(&tau, &rho).map_err(failure)?;
        check(domain, (weight, t), &coefficients, &lanes, &claim)?;
        start += (1 + t as u64) * u64::from(capacity);
    }
    Ok(())
}

/// The reads of a class whose Classes block starts at bit `start`, with
/// `capacity` ranks and pointer width `t`, at `rho`, in lane order.
fn reads(
    (start, capacity, t): (u64, u64, usize),
    cells: &PointerCells,
    rho: &[F128],
) -> Read<Vec<TraceRead>> {
    let run = |column: u64, shift| TraceRead::Classes {
        start: start + column * capacity,
        len: capacity,
        point: rho.to_vec(),
        shift,
    };
    let weights = equality_table(rho).map_err(|_| ProofDecodeError::ProofShape)?;
    let mut current = vec![Vec::new(); t];
    let mut next = vec![Vec::new(); t];
    for rank in 0..capacity {
        let cells = cells.cells(rank).ok_or(ProofDecodeError::ProofShape)?;
        let at = |i: u64| weights.get(usize::try_from(i).ok()?).copied();
        for (h, cell) in cells {
            let shape = || ProofDecodeError::ProofShape;
            let weight = at(rank).ok_or_else(shape)?;
            current.get_mut(h).ok_or_else(shape)?.push((cell, weight));
            if let Some(previous) = rank.checked_sub(1) {
                let weight = at(previous).ok_or_else(shape)?;
                next.get_mut(h).ok_or_else(shape)?.push((cell, weight));
            }
        }
    }
    let mut reads = vec![run(0, false), run(0, true)];
    reads.extend(current.into_iter().map(TraceRead::Cells));
    reads.extend(next.into_iter().map(TraceRead::Cells));
    reads.extend((1..=t as u64).map(|column| run(column, false)));
    Ok(reads)
}

fn failure(reason: impl ToString) -> BinaryJoltVerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_string(),
    }
    .into()
}

/// Checks `claim = eq(τ,ρ) Σ_k c_k E_k` as the linear part and `1 + 2t`
/// pairs: `a` against `c₀a + c₁a⁺ + Σ c_x,h x_h`, each `x_h` against
/// `c_r,h (y_h + b_h)`, and each `b_j` against
/// `c_b,j b_j + c_r,j y_j + [j = t] c_g a⁺`.
fn check<D: StageDomain>(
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
        .map_err(|error| D::error(error, || failure("the records host's final claim disagrees")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::counted::Counted;

    // keep: (e) the final check takes 1 + 2t pairs and no slot, accepts honest
    // records with an active prefix and increasing pointers, and rejects a
    // non-bit activity, an active rank after an inactive one, a pointer bit on
    // an inactive rank, a wrong borrow and a decreasing pointer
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
            [1, 1, 1, 0, 0, 1, 0, 0],
            [1, 1, 0, 1, 1, 0, 1, 0],
        ] {
            assert!(!run(broken).0, "{broken:?}");
        }
    }
}
