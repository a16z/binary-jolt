//! The cut host of a zero-knowledge First or Middle chunk
//! (`specs/zk-hidden-shape.md`, "Shape columns and check order", Cycles), after
//! the stall host: `log_T` rounds of `Σ_u eq(τ,u) Σ_i c_i C_i(u) = 0` over the
//! checks `d(1 + d)`, `eq(u,0) d`, `d(1 + d⁺)`, `e(1 + e)`, `e + (1 + d) d⁺`
//! and `d Inc`, with `d_T = 1` in `d⁺`.

use crate::commitment::BitsCommitmentScheme;
use crate::domain::{StageDomain, Sum, TraceRead};
use crate::error::BinaryJoltVerifierError;
use crate::points::{eq, eq_index};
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

pub const STAGE: &str = "memory.cut";
pub const DEGREE: usize = 3;
/// The exit lanes `d(ρ), d⁺(ρ), e(ρ), Inc(ρ)`.
pub const LANES: usize = 4;

/// `log_T` if `checked`'s row runs the host.
pub fn host<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Option<usize> {
    (checked.is_zero_knowledge() && checked.role().has_output()).then(|| checked.log_T())
}

/// The loss of the initial group: `τ` of `log_T` coordinates and the linear `c₀..c₅`.
pub const fn loss(log_T: usize) -> usize {
    log_T + 1
}

/// The most bytes that the host sends at `log_T`: the initial nonce, every
/// round with its nonce, then the exit.
pub(crate) fn wire_allowance(log_T: usize) -> Option<usize> {
    log_T.checked_mul(16 * DEGREE + 8)?.checked_add(8 + 16 * LANES)
}

/// Draws `τ` of `log_T` variables, low first, then `c₀` through `c₅` in the
/// order of the checks.
pub fn draw(transcript: &mut impl FieldTranscript<F128>, log_T: usize) -> Read<(Vec<F128>, [F128; 6])> {
    let tau = transcript.challenge_vector(log_T)?;
    let mut draw = || transcript.challenge();
    Ok((tau, [draw()?, draw()?, draw()?, draw()?, draw()?, draw()?]))
}

/// The exit event, which follows the rounds.
pub fn exit_event() -> EventId<'static> {
    Numbered::new(STAGE).next(Message::Output, Encoding::Vector, LANES)
}

/// Runs the host at `log_T` and obliges its exit lanes to the cycle columns
/// `d` and `e`, the shift of `d` and the increment word at the final point.
pub fn verify_stream<'a, D: StageDomain>(
    log_T: Option<usize>,
    channel: &mut Channel<'a, impl Source<'a>, impl FieldTranscript<F128>>,
    domain: &mut D,
) -> Read<()> {
    let Some(log_T) = log_T else {
        return Ok(());
    };
    grind_group(channel, (STAGE, loss(log_T)))?;
    let (tau, coefficients) = draw(&mut channel.transcript, log_T)?;
    let schedule = DegreeSchedule::binary_uniform(log_T, DEGREE);
    let zero = domain.constant(F128::zero());
    let (rho, claim) = channel.reduce_framed_in(STAGE, true, &schedule, zero, domain)?;
    let sent = channel.stream.values::<LANES>()?;
    absorb_send(&mut channel.transcript, &sent);
    domain.receive(&exit_event());
    let lanes = domain.private_array(sent)?;
    let cycle = |column, shift| TraceRead::Cycle { column, point: rho.clone(), shift };
    let reads = [cycle(0, false), cycle(0, true), cycle(1, false), TraceRead::Increment { point: rho.clone() }];
    for (lane, read) in lanes.iter().zip(reads) {
        domain.oblige_trace(|_| (lane.clone(), read));
    }
    let weights = (eq(&tau, &rho).map_err(failure)?, eq_index(&rho, 0).map_err(failure)?);
    check(domain, weights, coefficients, &lanes, &claim)
}

fn failure(reason: impl ToString) -> BinaryJoltVerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_string(),
    }
    .into()
}

/// Checks `claim = eq(τ,ρ) {d [c₀ + c₂ + c₁eq(ρ,0) + c₀d + (c₂ + c₄)d⁺ + c₅Inc]
/// + e [c₃ + c₄ + c₃e] + c₄d⁺}` as two final pairs.
fn check<D: StageDomain>(
    domain: &mut D,
    (weight, first): (F128, F128),
    [c0, c1, c2, c3, c4, c5]: [F128; 6],
    [d, next, e, inc]: &[D::Value; LANES],
    claim: &D::Value,
) -> Read<()> {
    let cut = domain.add_scaled(&domain.constant(c0 + c2 + c1 * first), d, c0);
    let cut = domain.add_scaled(&domain.add_scaled(&cut, next, c2 + c4), inc, c5);
    let edge = domain.add_scaled(&domain.constant(c3 + c4), e, c3);
    let mut sum = Sum::new(domain.scale(next, c4 * weight));
    sum.add_chain(domain, [d.clone(), cut].into_iter(), weight)?;
    sum.add_chain(domain, [e.clone(), edge].into_iter(), weight)?;
    (sum.check(domain, claim))
        .map_err(|error| D::error(error, || failure("the cut host's final claim disagrees")))
}
