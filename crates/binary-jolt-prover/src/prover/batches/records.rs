//! The prover of a zero-knowledge row's records host, after the stall host.

use super::lookup::grind;
use super::stall::{prove_rounds, term};
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::family::capacity::{RecordType, Reservation};
use binary_jolt_arith::straddle::{straddles, Pair};
use binary_jolt_arith::{BitsRow, Bytecode, Layout, MemoryCall};
use binary_jolt_transcript::event::Sends;
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::stages::memory::records::{
    classes as reserved, draw, exit_event, loss, rounds, STAGE,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::{One, Zero, F128};

/// The reserved crossing and Xbigint classes in increasing ID order, the cycles of their
/// records class by class over each capacity (0 past the live prefix), and the
/// Classes range: the columns `a` (each class's live prefix) and `b_1, …, b_t` (the borrows of comparing each
/// pointer with the next), each of `A_t` bits.
#[derive(Default)]
pub struct CrossingRecords {
    pub classes: Vec<Reservation>,
    pub cycles: Vec<u64>,
    pub block: Vec<bool>,
}

fn block(cycles: &[u64], live: &[(usize, usize)], allowance: usize, t: usize) -> Vec<bool> {
    let mut block = vec![false; (1 + t) * allowance];
    for &(start, count) in live {
        let active = block.iter_mut().skip(start).take(count);
        active.for_each(|active| *active = true);
    }
    for (i, &x) in cycles.iter().enumerate() {
        let y = cycles.get(i + 1).copied().unwrap_or(0);
        let mut borrow = false;
        for h in 0..t {
            let (x, y) = (x >> h & 1 == 1, y >> h & 1 == 1);
            borrow = (!x && y) || (x == y && borrow);
            if let Some(bit) = block.get_mut((1 + h) * allowance + i) {
                *bit = borrow;
            }
        }
    }
    block
}

/// The reserved crossing and Xbigint classes of `checked`'s zero-knowledge row, with
/// the cycles of the trace `rows` whose access crosses a word or that call the flavour.
pub fn classes<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    (layout, bytecode): (&Layout, &Bytecode),
    rows: &[BitsRow],
) -> Result<CrossingRecords, BinaryJoltProverError> {
    let classes = reserved(checked)?;
    if classes.is_empty() {
        return Ok(CrossingRecords::default());
    }
    let mut cycles = vec![Vec::new(); classes.len()];
    for (cycle, row) in (0_u64..).zip(rows) {
        let code = usize::try_from(layout.bytecode_index(row)).ok();
        let code = code.and_then(|index| bytecode.rows().get(index));
        let ty = if let Some(MemoryCall::Bigint(flavour)) = code.and_then(|code| code.call) {
            RecordType::Bigint(flavour)
        } else {
            let access =
                code.and_then(|code| code.variant?.line_for(layout.configuration()).access);
            let Some(kind) = access.and_then(|access| access.kind) else {
                continue;
            };
            let offset = layout.pos(row) & 7;
            if !straddles(kind, offset) {
                continue;
            }
            RecordType::straddle(Pair { kind, offset }).ok_or_else(shape)?
        };
        let class = classes.iter().position(|class| class.ty() == ty);
        let class = class.and_then(|class| cycles.get_mut(class));
        class.ok_or_else(shape)?.push(cycle);
    }
    // Each class fills its capacity past the live prefix with neutral records
    // at cycle 0.
    let (mut live, mut start) = (Vec::with_capacity(classes.len()), 0);
    for (class, cycles) in classes.iter().zip(&mut cycles) {
        let capacity = class.capacity() as usize;
        if cycles.len() > capacity {
            return Err(shape());
        }
        live.push((start, cycles.len()));
        cycles.resize(capacity, 0);
        start += capacity;
    }
    let cycles = cycles.concat();
    let t = checked.log_T();
    let allowance = 1 << rounds(t).ok_or_else(shape)?;
    if cycles.len() > allowance {
        let records = cycles.len();
        return Err(BinaryJoltProverError::CrossingAllowance { records, allowance });
    }
    let block = block(&cycles, &live, allowance, t);
    Ok(CrossingRecords {
        classes,
        cycles,
        block,
    })
}

/// Sends the host when the row reserves a crossing or Xbigint class: the initial grind,
/// `log₂ A_t` rounds of `eq(τ,·) Σ_k c_k E_k`, low variable first, then the
/// exit.
pub(super) fn prove(
    records: &CrossingRecords,
    t: usize,
    (transcript, wire): (&mut impl PreparedTranscript, &mut Wire),
    sends: &mut impl Sends<F128>,
) -> Result<(), BinaryJoltProverError> {
    if records.classes.is_empty() {
        return Ok(());
    }
    let variables = rounds(t).ok_or_else(shape)?;
    grind(STAGE, (loss(variables), 0), (transcript, wire))?;
    let (tau, c) = draw(transcript, variables, t)?;
    let bit = |on: bool| if on { F128::one() } else { F128::zero() };
    let column = |at: usize| {
        let on = |i: usize| records.block.get(at + i) == Some(&true);
        (0..1 << variables).map(|i| bit(on(i))).collect::<Vec<_>>()
    };
    let pointer = |h: usize, shift: usize| {
        let on = |i: usize| {
            records
                .cycles
                .get(i + shift)
                .is_some_and(|cycle| cycle >> h & 1 == 1)
        };
        (0..1 << variables).map(|i| bit(on(i))).collect::<Vec<_>>()
    };
    let mut next: Vec<F128> = column(0)
        .into_iter()
        .skip(1)
        .chain([F128::zero()])
        .collect();
    let mut end = 0;
    for class in &records.classes {
        end += class.capacity() as usize;
        next.get_mut(end - 1)
            .into_iter()
            .for_each(|last| *last = F128::zero());
    }
    let mut tables = vec![column(0), next];
    tables.extend((0..t).map(|h| pointer(h, 0)));
    tables.extend((0..t).map(|h| pointer(h, 1)));
    tables.extend((1..=t).map(|j| column(j << variables)));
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
    let host = (exit_event(t), tau.as_slice());
    prove_rounds(host, tables, terms, (transcript, wire), sends)?;
    Ok(())
}
