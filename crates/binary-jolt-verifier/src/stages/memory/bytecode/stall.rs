//! The stall host of a zero-knowledge row (`specs/zk-hidden-shape.md`, "Shape
//! columns and check order", Cycles), after the endpoint lookup: `log_T`
//! rounds of `Σ_u eq(τ,u) [a p(1 + p) + b p(1 + p⁺) + c p Inc] = 0`, with
//! `p_T = 1` in `p⁺`. The address batch checks `p = E(h, x)`.

use crate::commitment::BitsCommitmentScheme;
use crate::domain::{StageDomain, Sum, TraceRead};
use crate::error::BinaryJoltVerifierError;
use crate::points;
use crate::proof::stream::{Channel, Source};
use crate::stages::memory::prefix::grind_group;
use crate::statement::CheckedInputs;
use crate::transcript::absorb_send;
use binary_jolt_transcript::event::{Encoding, EventId, Message, Numbered};
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_field::{Zero, F128};
use jolt_sumcheck::DegreeSchedule;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

type Read<T> = Result<T, BinaryJoltVerifierError>;

pub const STAGE: &str = "memory.stall";
pub const DEGREE: usize = 3;
/// The exit lanes `p(ρ), p⁺(ρ), Inc(ρ)`.
const EXIT: usize = 3;

/// The loss of the initial group: `τ` of `log_T` coordinates and the linear `a, b, c`.
pub const fn loss(log_T: usize) -> usize {
    log_T + 1
}

/// The most bytes that the host sends at `log_T`: the initial nonce, every
/// round with its nonce, then the exit.
pub(super) fn wire_allowance(log_T: usize) -> Option<usize> {
    log_T.checked_mul(16 * DEGREE + 8)?.checked_add(8 + 16 * EXIT)
}

/// Draws `τ` of `log_T` variables, low first, then the coefficients of the
/// bit, suffix and increment checks in that order.
pub fn draw(transcript: &mut impl FieldTranscript<F128>, log_T: usize) -> Read<(Vec<F128>, [F128; 3])> {
    let tau = (0..log_T).map(|_| transcript.challenge()).collect::<Result<_, _>>()?;
    let mut draw = || transcript.challenge();
    Ok((tau, [draw()?, draw()?, draw()?]))
}

/// The exit event, which follows the rounds.
pub fn exit_event() -> EventId<'static> {
    Numbered::new(STAGE).next(Message::Output, Encoding::Vector, EXIT)
}

/// Runs the host on a zero-knowledge row and obliges its exit lanes to the
/// stall column, its shift and the increment word at the final point.
pub(crate) fn verify_stream<'a, S: BitsCommitmentScheme, D: StageDomain>(
    checked: &CheckedInputs<'_, S>,
    channel: &mut Channel<'a, impl Source<'a>, impl FieldTranscript<F128>>,
    domain: &mut D,
) -> Read<()> {
    if !checked.is_zero_knowledge() {
        return Ok(());
    }
    grind_group(channel, (STAGE, loss(checked.log_T())))?;
    let (tau, coefficients) = draw(&mut channel.transcript, checked.log_T())?;
    let schedule = DegreeSchedule::binary_uniform(tau.len(), DEGREE);
    let zero = domain.constant(F128::zero());
    let (rho, claim) = channel.reduce_framed_in(STAGE, true, &schedule, zero, domain)?;
    let sent = channel.stream.values::<EXIT>()?;
    absorb_send(&mut channel.transcript, &sent);
    domain.receive(&exit_event());
    let lanes = domain.private_array(sent)?;
    let stall = |shift| TraceRead::Cycle {
        column: 0,
        point: rho.clone(),
        shift,
    };
    let reads = [stall(false), stall(true), TraceRead::Increment { point: rho.clone() }];
    for (lane, read) in lanes.iter().zip(reads) {
        domain.oblige_trace(|_| (lane.clone(), read));
    }
    let weight = points::eq(&tau, &rho).map_err(failure)?;
    check(domain, weight, coefficients, &lanes, &claim)
}

fn failure(reason: impl ToString) -> BinaryJoltVerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_string(),
    }
    .into()
}

/// Checks `claim = eq(τ,ρ) p [(a + b) + a p + b p⁺ + c Inc]` as one product.
fn check<D: StageDomain>(
    domain: &mut D,
    weight: F128,
    [a, b, c]: [F128; 3],
    [p, next, inc]: &[D::Value; EXIT],
    claim: &D::Value,
) -> Read<()> {
    let bracket = domain.add_scaled(&domain.constant(a + b), p, a);
    let bracket = domain.add_scaled(&bracket, next, b);
    let bracket = domain.add_scaled(&bracket, inc, c);
    let mut sum = Sum::new(domain.constant(F128::zero()));
    sum.add_chain(domain, [p.clone(), bracket].into_iter(), weight)?;
    (sum.check(domain, claim))
        .map_err(|error| D::error(error, || failure("the stall host's final claim disagrees")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::counted::Counted;

    // keep: (e) the final check takes one pair and no slot, accepts the
    // reduced claim of a stalling suffix and rejects a stall that breaks the
    // suffix, a nonzero increment on a stall and a non-bit stall
    #[test]
    fn the_final_check_rejects_each_broken_stall() {
        let [a, b, c, weight] = [3, 5, 7, 11].map(F128::from_raw);
        let run = |lanes: [u128; 3]| {
            let [p, next, inc] = lanes.map(F128::from_raw);
            let claim = weight * p * ((a + b) + a * p + b * next + c * inc);
            let mut domain = Counted::default();
            let lanes = [p, next, inc];
            let accepted = check(&mut domain, weight, [a, b, c], &lanes, &F128::zero()).is_ok();
            let reduced = check(&mut Counted::default(), weight, [a, b, c], &lanes, &claim);
            (accepted, reduced.is_ok(), (domain.0, domain.1))
        };
        assert_eq!(run([1, 1, 0]), (true, true, (0, 1)));
        assert_eq!(run([0, 0, 9]), (true, true, (0, 1)));
        for broken in [[1, 0, 0], [1, 1, 9], [2, 1, 0]] {
            assert_eq!(run(broken), (false, true, (0, 1)), "{broken:?}");
        }
    }
}
