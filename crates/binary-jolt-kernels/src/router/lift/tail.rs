use binary_jolt_arith::BitLinearMap;
use jolt_field::F128;

use super::cycles::CycleArithmetic;
use super::{Plan, TILE, ZERO};
use crate::source::{CycleSource, ValidatedTrace};

pub(super) struct DeferredTail {
    pub(super) start: usize,
    pub(super) words: Vec<F128>,
    pub(super) shapes: Vec<F128>,
}

pub(super) fn detect_deferred_tail<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    words: &[usize],
    plan: &Plan,
    arithmetic: &CycleArithmetic,
    lift: &BitLinearMap<F128>,
    rows: &[Vec<F128>],
) -> Option<DeferredTail> {
    let source = trace.source().as_ref();
    let cols = arithmetic.columns;
    let start = trace.router_suffix(words, cols, true);
    if start == source.cycles() {
        return None;
    }
    let last = source.cycles() - 1;
    let mut digits = vec![0_u16; cols];
    let mut words = vec![[ZERO; TILE]; plan.trace.len()];
    let mut values = vec![[ZERO; TILE]; plan.shapes.len()];
    arithmetic.trace(plan, source, lift, last, 1, &mut digits, &mut words);
    arithmetic.shapes(plan, source, rows, last, 1, &digits, &words, &mut values);
    Some(DeferredTail {
        start,
        words: words.iter().map(|slot| slot[0]).collect(),
        shapes: values.iter().map(|slot| slot[0]).collect(),
    })
}
