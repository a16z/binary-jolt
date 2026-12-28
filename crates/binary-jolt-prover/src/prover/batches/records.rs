//! The prover of a zero-knowledge row's records hosts, after the stall host.

use super::prefix::grind;
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::family::capacity::{RecordType, Reservation};
use binary_jolt_arith::straddle::{straddles, Pair};
use binary_jolt_arith::{BitsRow, Bytecode, Layout};
use binary_jolt_kernels::round::{DenseProducts, ProductTerm};
use binary_jolt_transcript::event::{Encoding, EventId, Message, Numbered, Sends};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::memory::records::{
    classes as reserved, draw, exit_event, loss, rounds, DEGREE, STAGE,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{absorb_send, PreparedTranscript};
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_prover::ProverError;
use jolt_sumcheck::{compressed_wire, grind_round, SumcheckError};

/// A reserved crossing class and the cycles of its live records in local
/// rank order.
pub struct ClassRecords {
    pub class: Reservation,
    pub cycles: Vec<u64>,
}

impl ClassRecords {
    /// The class's Classes block: the activity `a` (the live prefix) and the
    /// borrows `b_1, …, b_t` of comparing each pointer with the next, each of
    /// `B` bits.
    pub fn block(&self, t: usize) -> Vec<bool> {
        let capacity = self.class.capacity() as usize;
        let cycle = |i: usize| self.cycles.get(i).copied().unwrap_or(0);
        let mut block = vec![false; (1 + t) * capacity];
        let live = block.iter_mut().take(self.cycles.len().min(capacity));
        live.for_each(|active| *active = true);
        for i in 0..capacity {
            let (x, y) = (cycle(i), cycle(i + 1));
            let mut borrow = false;
            for h in 0..t {
                let (x, y) = (x >> h & 1 == 1, y >> h & 1 == 1);
                borrow = (!x && y) || (x == y && borrow);
                if let Some(bit) = block.get_mut((1 + h) * capacity + i) {
                    *bit = borrow;
                }
            }
        }
        block
    }
}

/// The reserved crossing classes of `checked`'s zero-knowledge row, with the
/// cycles of the trace `rows` whose access crosses a word in each class.
pub fn classes<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    (layout, bytecode): (&Layout, &Bytecode),
    rows: &[BitsRow],
) -> Result<Vec<ClassRecords>, BinaryJoltProverError> {
    let mut classes: Vec<_> = (reserved(checked)?.into_iter())
        .map(|class| ClassRecords {
            class,
            cycles: Vec::new(),
        })
        .collect();
    if classes.is_empty() {
        return Ok(classes);
    }
    for (cycle, row) in (0_u64..).zip(rows) {
        let variant = usize::try_from(layout.bytecode_index(row)).ok();
        let variant = variant.and_then(|index| bytecode.rows().get(index)?.variant);
        let access = variant.and_then(|v| v.line_for(layout.configuration()).access);
        let Some(kind) = access.and_then(|access| access.kind) else {
            continue;
        };
        let offset = layout.pos(row) & 7;
        if !straddles(kind, offset) {
            continue;
        }
        let ty = RecordType::straddle(Pair { kind, offset }).ok_or_else(shape)?;
        let class = classes.iter_mut().find(|class| class.class.ty() == ty);
        class.ok_or_else(shape)?.cycles.push(cycle);
    }
    let dead = classes
        .iter()
        .find(|c| c.cycles.len() != c.class.capacity() as usize);
    if let Some(dead) = dead {
        return Err(BinaryJoltProverError::DeadCrossings {
            class: dead.class.ty().id(),
            live: dead.cycles.len(),
            capacity: dead.class.capacity(),
        });
    }
    Ok(classes)
}

/// Sends each class's host: the initial grind, `ceil(log₂ B)` rounds of
/// `eq(τ,·) Σ_k c_k E_k`, low variable first, then the exit.
pub(super) fn prove(
    classes: &[ClassRecords],
    t: usize,
    (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
    sends: &mut impl Sends<F128>,
) -> Result<(), BinaryJoltProverError> {
    for (member, records) in classes.iter().enumerate() {
        let capacity = records.class.capacity() as usize;
        let variables = rounds(records.class.capacity());
        grind(loss(variables), 0, STAGE, (transcript, wire))?;
        let (tau, c) = draw(transcript, variables, t)?;
        let size = 1 << variables;
        let bit = |on: bool| if on { F128::one() } else { F128::zero() };
        let block = records.block(t);
        let column = |at: usize| {
            let on = |i: usize| i < capacity && block.get(at + i) == Some(&true);
            (0..size).map(|i| bit(on(i))).collect::<Vec<_>>()
        };
        let pointer = |h: usize, shift: usize| {
            let cycle = |i: usize| records.cycles.get(i + shift).copied().unwrap_or(0);
            (0..size)
                .map(|i| bit(cycle(i) >> h & 1 == 1))
                .collect::<Vec<_>>()
        };
        let next = |lane: Vec<F128>| lane.into_iter().skip(1).chain([F128::zero()]).collect();
        let mut tables = vec![equality_table(&tau)?, column(0), next(column(0))];
        tables.extend((0..t).map(|h| pointer(h, 0)));
        tables.extend((0..t).map(|h| pointer(h, 1)));
        tables.extend((1..=t).map(|j| column(j * capacity)));
        let (a, next, x, y, b) = (1, 2, |h| 3 + h, |h| 3 + t + h, |j| 2 + 2 * t + j);
        let term = |coefficient, factors: &[usize]| ProductTerm {
            coefficient,
            factors: [&[0], factors].concat(),
        };
        let mut terms = vec![term(c[0], &[a]), term(c[0], &[a, a])];
        terms.extend([term(c[1], &[next]), term(c[1], &[next, a])]);
        for h in 0..t {
            let (cx, cb, cr) = (c[2 + 3 * h], c[3 + 3 * h], c[4 + 3 * h]);
            terms.extend([term(cx, &[x(h)]), term(cx, &[a, x(h)])]);
            terms.extend([term(cb, &[b(h + 1)]), term(cb, &[b(h + 1), b(h + 1)])]);
            terms.extend([
                term(cr, &[b(h + 1)]),
                term(cr, &[y(h)]),
                term(cr, &[x(h), y(h)]),
            ]);
            if h > 0 {
                terms.extend([term(cr, &[b(h)]), term(cr, &[x(h), b(h)])]);
                terms.push(term(cr, &[y(h), b(h)]));
            }
        }
        let gate = c[2 + 3 * t];
        terms.extend([term(gate, &[next]), term(gate, &[next, b(t)])]);
        let products = DenseProducts::<{ DEGREE + 1 }>::new(tables, terms, variables);
        let mut products = products
            .map_err(SumcheckError::backend)
            .map_err(ProverError::from)?;
        let (mut events, mut nonce) = (Numbered::new(STAGE), Vec::new());
        for round in 0..variables {
            let message = UnivariatePoly::new(products.message());
            let coefficients = compressed_wire(&message, DEGREE).map_err(ProverError::from)?;
            let event = events.next(Message::Round, Encoding::Vector, DEGREE);
            let event = EventId { member, ..event };
            let sent = sends.send(&event, &coefficients);
            wire.fields(STAGE, &sent);
            absorb_send(transcript, &sent);
            nonce.clear();
            grind_round::<F128, _>(DEGREE, round, &mut nonce, transcript)
                .map_err(ProverError::from)?;
            if let Some(word) = nonce.first() {
                wire.append(STAGE, "nonce", &word.to_le_bytes());
            }
            let challenge = (transcript.challenge()).map_err(BinaryJoltVerifierError::from)?;
            let bound = products.bind(challenge).map_err(SumcheckError::backend);
            bound.map_err(ProverError::from)?;
        }
        let exit = products.values().get(1..).ok_or_else(shape)?.to_vec();
        let sent = sends.send(&exit_event(t, member), &exit);
        wire.fields(STAGE, &sent);
        absorb_send(transcript, &sent);
    }
    Ok(())
}
