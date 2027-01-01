//! The prover of a zero-knowledge row's stall host, after the endpoint lookup.

use super::lookup::{grind, send_round};
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::{BitsRow, Layout, TraceExponent};
use binary_jolt_kernels::round::{DenseProducts, ProductTerm};
use binary_jolt_transcript::event::{Encoding, EventId, Message, Numbered, Sends};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::points;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::memory::bytecode::stall::{draw, exit_event, loss, DEGREE};
use binary_jolt_verifier::stages::memory::bytecode::verify::final_index;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{absorb_send, PreparedTranscript};
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_prover::ProverError;
use jolt_sumcheck::{compressed_wire, SumcheckError};
use rayon::prelude::*;

/// The stall column `p_j = [x(j) = h]` of the one-sheet trace `rows`, where `h`
/// is the bytecode index of the final PC.
pub fn column<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    layout: &Layout,
    rows: &[BitsRow],
) -> Result<Vec<bool>, BinaryJoltProverError> {
    let h = final_index(checked)?;
    if rows.len() != 1 << checked.log_T() {
        return Err(shape());
    }
    Ok(rows
        .par_iter()
        .map(|row| layout.bytecode_index(row) == h)
        .collect())
}

/// The `k` for which the last `2^k` rows of `p` hold every row where `p` or
/// `p⁺` is set.
fn block_log(p: &[bool]) -> usize {
    let last = p.len().saturating_sub(1);
    let first = p.par_iter().position_first(|&on| on);
    let first = first.map_or(last, |j| j.saturating_sub(1));
    (first ^ last).bit_width() as usize
}

/// `p(point) = Σ_j eq(point, j) p_j`, over the last `2^k` rows of
/// [`block_log`], where every high coordinate of `j` is one.
pub(crate) fn read(column: &[bool], point: &[F128]) -> Result<F128, BinaryJoltProverError> {
    let k = block_log(column);
    let (low, high) = point.split_at_checked(k).ok_or_else(shape)?;
    if column.len() != 1 << point.len() {
        return Err(shape());
    }
    let eq = equality_table(low)?;
    let block = column.get(column.len() - eq.len()..).ok_or_else(shape)?;
    let sum: F128 = (eq.iter().zip(block))
        .filter(|(_, &p)| p)
        .map(|(w, _)| *w)
        .sum();
    Ok(high.iter().fold(sum, |sum, &t| sum * t))
}

/// Grinds the initial group, then sends `log_T` rounds of `eq(τ,·) [a p(1 + p) + b p(1 + p⁺) + c p Inc]`,
/// low variable first, then the exit `p(ρ), p⁺(ρ), Inc(ρ)`. `p` is [`column`]. The rounds run on
/// the same polynomial `eq(τ,·) p q` with the multilinear `q = a + b + a p + b p⁺ + c Inc`. As `p`
/// and `p⁺` vanish outside the last `2^k` rows of [`block_log`], the low `k` rounds run on those
/// rows, scaled by `eq` of the high coordinates at one, and the high rounds on one entry per block
/// of `2^k` rows, holding each block's `Inc` at the low challenges.
pub(super) fn prove<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    p: &[bool],
    (layout, rows): (&Layout, &[BitsRow]),
    (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
    sends: &mut impl Sends<F128>,
) -> Result<(), BinaryJoltProverError> {
    let (event, log_T) = (exit_event(), checked.trace_exponent());
    grind(
        event.stage,
        (loss(log_T), 0),
        (&mut *transcript, &mut *wire),
    )?;
    let (tau, [a, b, c]) = draw(transcript, log_T)?;
    let k = block_log(p);
    let (low, high) = tau.split_at_checked(k).ok_or_else(shape)?;
    if (p.len(), rows.len()) != (1 << tau.len(), p.len()) {
        return Err(shape());
    }
    let (one, zero) = (F128::one(), F128::zero());
    let bit = |on: bool| if on { one } else { zero };
    let inc = |row: &BitsRow| F128::from_raw(u128::from(layout.inc(row)));
    let q = |((&p, &next), &inc): ((&F128, &F128), &F128)| a + b + a * p + b * next + c * inc;
    let start = p.len() - (1 << k);
    let scale = high.iter().fold(one, |scale, &t| scale * t);
    let eq = equality_table(low)?
        .into_iter()
        .map(|w| w * scale)
        .collect();
    let current: Vec<_> = p.iter().skip(start).map(|&on| bit(on)).collect();
    let next = (start + 1..=p.len()).map(|j| bit(p.get(j).copied().unwrap_or(true)));
    let next: Vec<_> = next.collect();
    let incs: Vec<_> = rows.iter().skip(start).map(inc).collect();
    let qs = current.iter().zip(&next).zip(&incs).map(q).collect();
    let mut rounds = Rounds::new(event);
    let tables = vec![eq, current, next, incs, qs];
    let terms = || vec![term(one, &[0, 1, 4])];
    let block = rounds.run(tables, terms(), k, (&mut *transcript, &mut *wire), sends)?;
    if high.is_empty() {
        return rounds.exit(&block, (transcript, wire), sends);
    }
    let [_, p_block, next_block, ..] = block[..] else {
        return Err(shape());
    };
    let rho = equality_table(&rounds.challenges)?;
    let incs: Vec<_> = (rows.par_chunks(1 << k))
        .map(|rows| rows.iter().zip(&rho).map(|(row, &w)| w * inc(row)).sum())
        .collect();
    let eq_low = points::eq(low, &rounds.challenges)?;
    let eq = equality_table(high)?
        .into_iter()
        .map(|w| w * eq_low)
        .collect();
    let last = |value| {
        let mut table = vec![zero; incs.len()];
        if let Some(slot) = table.last_mut() {
            *slot = value;
        }
        table
    };
    let (current, next) = (last(p_block), last(next_block));
    let qs = current.iter().zip(&next).zip(&incs).map(q).collect();
    let tables = vec![eq, current, next, incs, qs];
    let values = rounds.run(
        tables,
        terms(),
        high.len(),
        (&mut *transcript, &mut *wire),
        sends,
    )?;
    rounds.exit(&values, (transcript, wire), sends)
}

pub(super) fn term(coefficient: F128, factors: &[usize]) -> ProductTerm {
    ProductTerm {
        coefficient,
        factors: factors.to_vec(),
    }
}

/// Grinds a cycles host's initial group at `log_T` and draws `τ` and its coefficients, then runs
/// [`prove_rounds`] over `log_T` variables.
pub(super) fn prove_host<const K: usize>(
    (event, log_T): (EventId<'static>, TraceExponent),
    tables: Vec<Vec<F128>>,
    terms: impl FnOnce([F128; K]) -> Vec<ProductTerm>,
    (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
    sends: &mut impl Sends<F128>,
) -> Result<(), BinaryJoltProverError> {
    grind(event.stage, (loss(log_T), 0), (transcript, wire))?;
    let (tau, coefficients) = draw(transcript, log_T)?;
    let host = (event, tau.as_slice());
    prove_rounds(host, tables, terms(coefficients), (transcript, wire), sends)
}

/// Sends `|τ|` rounds of `terms` over `eq(τ,·)` and `tables` as host `event.member`, low variable
/// first, then the exit `event` of the first `event.width` tables at the final point. Factor 0 of a
/// term is `eq(τ,·)`.
pub(super) fn prove_rounds(
    (event, tau): (EventId<'static>, &[F128]),
    mut tables: Vec<Vec<F128>>,
    terms: Vec<ProductTerm>,
    (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
    sends: &mut impl Sends<F128>,
) -> Result<(), BinaryJoltProverError> {
    tables.insert(0, equality_table(tau)?);
    let mut rounds = Rounds::new(event);
    let values = rounds.run(
        tables,
        terms,
        tau.len(),
        (&mut *transcript, &mut *wire),
        sends,
    )?;
    rounds.exit(&values, (transcript, wire), sends)
}

/// A host's rounds, numbered across the products that send them, and their challenges.
struct Rounds {
    event: EventId<'static>,
    events: Numbered<'static>,
    challenges: Vec<F128>,
}

impl Rounds {
    fn new(event: EventId<'static>) -> Self {
        let events = Numbered::new(event.stage);
        let challenges = Vec::new();
        Self {
            event,
            events,
            challenges,
        }
    }

    /// Sends `rounds` rounds of `terms` over `tables`, then returns every table's value at the
    /// challenges.
    fn run(
        &mut self,
        tables: Vec<Vec<F128>>,
        terms: Vec<ProductTerm>,
        rounds: usize,
        (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
        sends: &mut impl Sends<F128>,
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        let products = DenseProducts::<{ DEGREE + 1 }>::new(tables, terms, rounds);
        let mut products = products
            .map_err(SumcheckError::backend)
            .map_err(ProverError::from)?;
        for _ in 0..rounds {
            let message = UnivariatePoly::new(products.message());
            let coefficients = compressed_wire(&message, DEGREE).map_err(ProverError::from)?;
            let next = self.events.next(Message::Round, Encoding::Vector, DEGREE);
            let next = EventId {
                member: self.event.member,
                ..next
            };
            let at = (next, self.challenges.len());
            let challenge = send_round(at, &coefficients, (transcript, wire), sends)?;
            let bound = products.bind(challenge).map_err(SumcheckError::backend);
            bound.map_err(ProverError::from)?;
            self.challenges.push(challenge);
        }
        Ok(products.values())
    }

    /// Sends the exit of the first `event.width` tables after factor 0.
    fn exit(
        self,
        values: &[F128],
        (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
        sends: &mut impl Sends<F128>,
    ) -> Result<(), BinaryJoltProverError> {
        let exit = values.get(1..=self.event.width).ok_or_else(shape)?;
        let sent = sends.send(&self.event, exit);
        wire.fields(self.event.stage, &sent);
        absorb_send(transcript, &sent);
        Ok(())
    }
}
