//! The prover of a zero-knowledge row's records hosts, after the stall host.

use super::lookup::grind;
use super::stall::{prove_rounds, term};
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::family::capacity::{RecordType, Reservation};
use binary_jolt_arith::straddle::{straddles, Pair};
use binary_jolt_arith::{BitsRow, Bytecode, Layout};
use binary_jolt_transcript::event::Sends;
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::stages::memory::records::{
    classes as reserved, draw, exit_event, loss, rounds, STAGE,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::{One, Zero, F128};

/// A reserved crossing class, the cycles of its live records in local rank
/// order, and its Classes block: the activity `a` (the live prefix) and the
/// borrows `b_1, …, b_t` of comparing each pointer with the next, each of `B`
/// bits.
pub struct ClassRecords {
    pub class: Reservation,
    pub cycles: Vec<u64>,
    pub block: Vec<bool>,
}

fn block(class: &Reservation, cycles: &[u64], t: usize) -> Vec<bool> {
    let capacity = class.capacity() as usize;
    let cycle = |i: usize| cycles.get(i).copied().unwrap_or(0);
    let mut block = vec![false; (1 + t) * capacity];
    let live = block.iter_mut().take(cycles.len().min(capacity));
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

/// The reserved crossing classes of `checked`'s zero-knowledge row, with the
/// cycles of the trace `rows` whose access crosses a word in each class.
pub fn classes<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    (layout, bytecode): (&Layout, &Bytecode),
    rows: &[BitsRow],
) -> Result<Vec<ClassRecords>, BinaryJoltProverError> {
    let mut classes: Vec<_> = (reserved(checked)?.into_iter())
        .map(|class| (class, Vec::new()))
        .collect();
    if classes.is_empty() {
        return Ok(Vec::new());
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
        let class = classes.iter_mut().find(|(class, _)| class.ty() == ty);
        class.ok_or_else(shape)?.1.push(cycle);
    }
    let t = checked.log_T();
    let records = |(class, cycles): (Reservation, Vec<u64>)| {
        if cycles.len() != class.capacity() as usize {
            return Err(BinaryJoltProverError::DeadCrossings {
                class: class.ty().id(),
                live: cycles.len(),
                capacity: class.capacity(),
            });
        }
        let block = block(&class, &cycles, t);
        Ok(ClassRecords {
            class,
            cycles,
            block,
        })
    };
    classes.into_iter().map(records).collect()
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
        grind(STAGE, (loss(variables), 0), (transcript, wire))?;
        let (tau, c) = draw(transcript, variables, t)?;
        let bit = |on: bool| if on { F128::one() } else { F128::zero() };
        let column = |at: usize| {
            let on = |i: usize| i < capacity && records.block.get(at + i) == Some(&true);
            (0..1 << variables).map(|i| bit(on(i))).collect::<Vec<_>>()
        };
        let pointer = |h: usize, shift: usize| {
            let cycle = |i: usize| records.cycles.get(i + shift).copied().unwrap_or(0);
            (0..1 << variables)
                .map(|i| bit(cycle(i) >> h & 1 == 1))
                .collect::<Vec<_>>()
        };
        let next = |lane: Vec<F128>| lane.into_iter().skip(1).chain([F128::zero()]).collect();
        let mut tables = vec![column(0), next(column(0))];
        tables.extend((0..t).map(|h| pointer(h, 0)));
        tables.extend((0..t).map(|h| pointer(h, 1)));
        tables.extend((1..=t).map(|j| column(j * capacity)));
        let (a, next, x, y, b) = (1, 2, |h| 3 + h, |h| 3 + t + h, |j| 2 + 2 * t + j);
        let term = |coefficient, factors: &[usize]| term(coefficient, &[&[0], factors].concat());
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
        let host = (exit_event(t, member), tau.as_slice());
        prove_rounds(host, tables, terms, (transcript, wire), sends)?;
    }
    Ok(())
}
