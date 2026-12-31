//! The counting and recording domains of the generic stage verifier
//! (S2, One verifier and three domains, and Intermediate products).
//!
//! The counting pass walks the checks of a public shape and fixes a [`Plan`].
//! The recording pass walks them again on padded sends, checks every index
//! against the plan and writes each comparison as a row. A private read is
//! the affine form `s_i + p_i`, and both operands of a product may be affine.
//! A product that a later operation needs as a value takes the next slot `j`,
//! with pad `G + j`, and the next product row `L_j·R_j = u_j + p_{G+j}`. An
//! equality of products takes one product row for all its pairs; an equality
//! without products takes an affine row. Neither domain reveals a value.
//! A failed read still returns a value, so both domains keep their first
//! error, and `finish` reports it. A recording value is an entry of an
//! operation tape that keeps each sum and scale unexpanded; a row expands it
//! once, when it stores it.

use crate::residual::Shape;
use binary_jolt_verifier::domain::{PrimeWork, StageDomain, TraceRead};
use binary_jolt_verifier::{error::BinaryJoltVerifierError, ClaimDomain};
use binary_jolt_zk_common::residual::{variables, Cells};
use binary_jolt_zk_common::rows::{operand, Counter, Event, ObligationId, RowError};
use binary_jolt_zk_common::{
    Action, AffineRow, EventId, PadIndex, PadLayout, ProductPair, ProductRow, ResidualRelation,
    ResidualVar, F128,
};
use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::iter::Enumerate;
use std::ops::Range;
use std::slice::Iter;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a panic is how a test fails"
)]
mod tests;

type Read<T> = Result<T, BinaryJoltVerifierError>;
type Pair = (Node, Node);
type Rows = (AffineRow<F128>, AffineRow<F128>);

/// A deferred opening claim: its identity, its value and the trace read it names.
pub type Obligation = (ObligationId, AffineRow<F128>, TraceRead);

/// What the counting pass fixes before the first challenge: the tape of
/// events with their actions, the product row that defines each slot, the
/// affine row count, the pair count of each product row and the obligations
/// in registration order. Only [`Counting::finish`] builds a nonempty plan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    tape: Vec<(Event, Action)>,
    definitions: Vec<usize>,
    affine: usize,
    products: Vec<usize>,
    pairs: usize,
    obligations: Vec<ObligationId>,
}

impl Plan {
    /// The rounds `k` of the residual sum-check, which fix the residual cells
    /// before the first challenge.
    pub fn rounds(&self) -> usize {
        variables(self.pairs)
    }

    /// The tape's steps, which alone number the send pads `[0, G)`.
    pub fn steps(&self) -> Steps<'_> {
        Steps {
            tape: self.tape.iter().enumerate(),
            next: 0,
        }
    }

    /// `G` sends followed by `I` intermediate slots.
    pub fn layout(&self) -> Result<PadLayout, RowError> {
        let sends = (self.steps()).try_fold(0, |_, step| step.map(|step| step.pads.end))?;
        PadLayout::new(sends, self.definitions.len()).map_err(|_| RowError::Overflow)
    }

    /// The `G + I` pads and the residual cells, which level 0 carries after
    /// the shape cells.
    pub fn private(&self) -> Result<usize, RowError> {
        let cells = Cells {
            base: 0,
            k: self.rounds(),
        };
        Ok(self.layout()?.num_pads + cells.count())
    }

    /// The stage obligations, in list order.
    pub fn obligations(&self) -> &[ObligationId] {
        &self.obligations
    }

    /// The counts that size the residual segment before any proof value is
    /// decoded.
    pub fn shape(&self) -> Shape {
        Shape {
            slots: self.definitions.len(),
            affine: self.affine,
            products: self.products.len(),
            k: self.rounds(),
        }
    }
}

/// One tape event with its ordinal and its pads: a send takes one per lane
/// after the previous send's, and an absorb or a skip takes none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step<'p> {
    pub ordinal: usize,
    pub event: &'p Event,
    pub action: Action,
    pub pads: Range<usize>,
}

/// The steps of a [`Plan`] in tape order.
#[derive(Clone, Debug)]
pub struct Steps<'p> {
    tape: Enumerate<Iter<'p, (Event, Action)>>,
    next: usize,
}

impl<'p> Iterator for Steps<'p> {
    type Item = Result<Step<'p>, RowError>;

    fn next(&mut self) -> Option<Self::Item> {
        let (ordinal, (event, action)) = self.tape.next()?;
        let width = if *action == Action::Send {
            event.width
        } else {
            0
        };
        let Some(end) = self.next.checked_add(width) else {
            return Some(Err(RowError::Overflow));
        };
        let pads = std::mem::replace(&mut self.next, end)..end;
        Some(Ok(Step {
            ordinal,
            event,
            action: *action,
            pads,
        }))
    }
}

/// The next obligation of `producer`, which must be on `tape`.
fn obligation(
    tape: &[(Event, Action)],
    earlier: &[ObligationId],
    producer: &EventId<'_>,
) -> Result<ObligationId, RowError> {
    let producer = Event::from(producer);
    if tape.iter().any(|(event, _)| *event == producer) {
        Ok(ObligationId::next(producer, earlier))
    } else {
        Err(RowError::Unproduced(producer))
    }
}

/// The counting domain: values carry no data, and every allocation follows
/// the shape alone.
#[derive(Debug, Default)]
pub struct Counting {
    plan: Plan,
    next: usize,
    reads: usize,
    error: Option<RowError>,
}

impl Counting {
    /// Appends `event` to the tape. A sent event takes the next pads.
    pub fn event(&mut self, event: &EventId<'_>, action: Action) {
        self.close();
        let event = Event::from(event);
        if self.plan.tape.iter().any(|(seen, _)| *seen == event) {
            let ordinal = self.plan.tape.len();
            self.keep(RowError::Duplicate { ordinal });
        }
        self.plan.tape.push((event, action));
        self.reads = 0;
    }

    /// Registers the next deferred opening claim of `producer`.
    pub fn oblige(&mut self, producer: &EventId<'_>) {
        match obligation(&self.plan.tape, &self.plan.obligations, producer) {
            Ok(id) => self.plan.obligations.push(id),
            Err(error) => self.keep(error),
        }
    }

    pub fn finish(mut self) -> Result<Plan, RowError> {
        self.close();
        self.error.map_or(Ok(self.plan), Err)
    }

    fn keep(&mut self, error: RowError) {
        self.error = self.error.take().or(Some(error));
    }

    /// Counts the next product row with `pairs` pairs.
    fn pairs(&mut self, pairs: Option<usize>) {
        let total = pairs.and_then(|pairs| self.plan.pairs.checked_add(pairs));
        match (pairs, total) {
            (Some(pairs), Some(total)) => {
                self.plan.products.push(pairs);
                self.plan.pairs = total;
            }
            _ => self.keep(RowError::Overflow),
        }
    }

    fn sending(&self) -> Option<&Event> {
        let last = self.plan.tape.last();
        last.and_then(|(event, action)| (*action == Action::Send).then_some(event))
    }

    fn close(&mut self) {
        if let Some(event) = self.sending().filter(|e| e.width != self.reads) {
            let error = count(Counter::Reads, event.width, self.reads);
            self.keep(error);
        }
    }
}

impl ClaimDomain<F128> for Counting {
    type Value = ();
    type Error = RowError;

    fn constant(&self, _: F128) {}

    fn add(&self, (): &(), (): &()) {}

    fn scale(&self, (): &(), _: F128) {}

    fn define_auxiliary(&mut self, (): ()) -> Result<(), RowError> {
        self.keep(RowError::Auxiliary);
        Err(RowError::Auxiliary)
    }

    fn product(&mut self, (): (), (): ()) -> Result<(), RowError> {
        self.plan.definitions.push(self.plan.products.len());
        self.pairs(Some(1));
        Ok(())
    }

    fn products_into(&mut self, _: ((), ()), rest: Vec<((), ())>, (): ()) -> Result<(), RowError> {
        self.pairs(rest.len().checked_add(1));
        Ok(())
    }

    fn check_zero(&mut self, (): ()) -> Result<(), RowError> {
        self.plan.affine += 1;
        Ok(())
    }
}

impl StageDomain for Counting {
    fn private(&mut self, _: F128) -> Read<()> {
        match self.sending().map(|event| event.width) {
            Some(width) if self.reads < width => self.reads += 1,
            _ => self.keep(RowError::Range {
                pad: self.next,
                expected: None,
            }),
        }
        self.next += 1;
        Ok(())
    }

    fn error(
        _: RowError,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError {
        mismatch()
    }

    fn receive(&mut self, event: &EventId<'_>) {
        self.event(event, Action::Send);
    }

    fn oblige_trace(&mut self, _: impl FnOnce(&Self) -> ((), TraceRead)) {
        let last = self.plan.tape.last().map(|(event, _)| event.clone());
        if let Some(event) = last {
            self.oblige(&event.id());
        }
    }

    fn step(&mut self, event: &EventId<'_>, action: Action) {
        self.event(event, action);
    }

    fn prime<'q, W: PrimeWork<'q>>(&mut self, work: W) -> Read<W::Output> {
        crate::prime::record(work)
    }
}

/// A value of the recording domain: entry `at` of the operation tape of
/// recording `recording`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    recording: usize,
    at: usize,
}

static RECORDINGS: AtomicUsize = AtomicUsize::new(0);

/// The next ID of `counter`, which never wraps, so no two recordings share one.
fn next_id(counter: &AtomicUsize) -> Result<usize, RowError> {
    let next = counter.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1));
    next.map_err(|_| RowError::Exhausted)
}

/// A tape entry: an affine form, or `a + s·b` over earlier entries `a` and
/// `b`, with `b` absent for `s·a`. Every operand precedes its entry, so the
/// tape is acyclic.
#[derive(Debug)]
enum Op {
    Leaf(AffineRow<F128>),
    Sum(usize, Option<usize>, F128),
}

/// Adds `weight` to entry `at`, opening it on its first weight. Entries open in tape order
/// and close from the last, so each closes after every entry that reaches it.
fn reach(weights: &mut [Option<F128>], open: &mut BinaryHeap<usize>, at: usize, weight: F128) {
    match weights.get_mut(at) {
        Some(Some(sum)) => *sum += weight,
        Some(slot) => {
            *slot = Some(weight);
            open.push(at);
        }
        None => {}
    }
}

/// The recording domain over a counted [`Plan`].
#[derive(Debug)]
pub struct Recording<'p> {
    plan: &'p Plan,
    id: usize,
    ops: RefCell<Vec<Op>>,
    /// The weights of [`Self::form`]'s open entries, all `None` between calls.
    weights: RefCell<Vec<Option<F128>>>,
    sends: usize,
    steps: Steps<'p>,
    tape: usize,
    open: Option<Range<usize>>,
    next: usize,
    affine: Vec<AffineRow<F128>>,
    products: Vec<ProductRow<F128>>,
    definitions: Vec<usize>,
    obligations: Vec<Obligation>,
    /// The first error, which `finish` reports.
    error: RefCell<Option<RowError>>,
}

impl<'p> Recording<'p> {
    pub fn new(plan: &'p Plan) -> Result<Self, RowError> {
        Ok(Self {
            plan,
            id: next_id(&RECORDINGS)?,
            ops: RefCell::default(),
            weights: RefCell::default(),
            sends: plan.layout()?.auxiliary.start,
            steps: plan.steps(),
            tape: 0,
            open: None,
            next: 0,
            affine: Vec::new(),
            products: Vec::new(),
            definitions: Vec::new(),
            obligations: Vec::new(),
            error: RefCell::default(),
        })
    }

    /// Takes the next event of the tape, after the open send is fully read.
    pub fn open(&mut self, event: &EventId<'_>, action: Action) -> Result<(), RowError> {
        self.close()?;
        let event = Event::from(event);
        let mut steps = self.steps.clone();
        if let Some(step) = steps.next().transpose()? {
            if *step.event == event && step.action == action {
                self.open = Some(step.pads);
                self.steps = steps;
                self.tape += 1;
                return Ok(());
            }
        }
        let ordinal = self.tape;
        let earlier = self.plan.tape.get(..ordinal).unwrap_or_default();
        if earlier.iter().any(|(seen, _)| *seen == event) {
            return Err(RowError::Duplicate { ordinal });
        }
        Err(RowError::Order { ordinal })
    }

    /// The value `row`.
    pub fn value(&self, row: AffineRow<F128>) -> Node {
        self.push(Op::Leaf(row))
    }

    /// The affine form of `node`, like terms merged in variable order. As in
    /// [`AffineRow::add_scaled`], a term keeps a coefficient that cancels.
    pub fn form(&self, node: Node) -> Result<AffineRow<F128>, RowError> {
        let at = self.entry(node)?;
        let ops = self.ops.borrow();
        let mut weights = self.weights.borrow_mut();
        weights.resize(ops.len(), None);
        let mut form = AffineRow::constant(F128::default());
        let mut open = BinaryHeap::new();
        reach(&mut weights, &mut open, at, F128::from_raw(1));
        while let Some(at) = open.pop() {
            let weight = weights
                .get_mut(at)
                .and_then(Option::take)
                .unwrap_or_default();
            match ops.get(at) {
                Some(Op::Leaf(row)) => {
                    form.constant += weight * row.constant;
                    let terms = row.terms.iter().map(|&(x, c)| (x, weight * c));
                    form.terms.extend(terms);
                }
                Some(&Op::Sum(a, Some(b), scale)) => {
                    reach(&mut weights, &mut open, a, weight);
                    reach(&mut weights, &mut open, b, weight * scale);
                }
                Some(&Op::Sum(a, None, scale)) => reach(&mut weights, &mut open, a, weight * scale),
                None => {}
            }
        }
        form.terms.sort_by_key(|&(x, _)| x);
        form.terms.dedup_by(|(x, c), (y, d)| {
            let same = x == y;
            if same {
                *d += *c;
            }
            same
        });
        Ok(form)
    }

    /// The tape entry of `node`, which must be an entry of this recording.
    fn entry(&self, node: Node) -> Result<usize, RowError> {
        let own = node.recording == self.id && node.at < self.ops.borrow().len();
        own.then_some(node.at).ok_or(RowError::Foreign)
    }

    fn push(&self, op: Op) -> Node {
        let mut ops = self.ops.borrow_mut();
        ops.push(op);
        Node {
            recording: self.id,
            at: ops.len() - 1,
        }
    }

    /// Pushes `a + s·b`, or a zero leaf after keeping the error when an operand
    /// is not an entry of this tape.
    fn sum(&self, a: Node, b: Option<Node>, scale: F128) -> Node {
        let b = b.map(|b| self.entry(b)).transpose();
        if let (Ok(a), Ok(b)) = (self.entry(a), b) {
            return self.push(Op::Sum(a, b, scale));
        }
        self.fail(RowError::Foreign);
        self.constant(F128::default())
    }

    /// The send `sent` of pad `pad`, which must be the open event's next pad.
    pub fn read(&mut self, pad: PadIndex, sent: F128) -> Result<Node, RowError> {
        let next = self.next;
        let expected = self.open.as_ref().filter(|open| open.contains(&next));
        if expected.is_none() || pad.0 != next {
            return Err(RowError::Range {
                pad: pad.0,
                expected: expected.map(|_| next),
            });
        }
        self.next += 1;
        Ok(self.value(AffineRow::masked(sent, pad)))
    }

    /// Registers `value`, which `read` names, as the next deferred opening
    /// claim of `producer`.
    pub fn oblige(
        &mut self,
        producer: &EventId<'_>,
        value: AffineRow<F128>,
        read: TraceRead,
    ) -> Result<ObligationId, RowError> {
        self.defined(&value)?;
        let tape = self.plan.tape.get(..self.tape).unwrap_or_default();
        let matched = self.obligations.len();
        let earlier = self.plan.obligations.get(..matched).unwrap_or_default();
        let id = obligation(tape, earlier, producer)?;
        match self.plan.obligations.get(matched) {
            Some(planned) if *planned == id => {}
            Some(planned) => return Err(RowError::Missing(planned.clone())),
            None => {
                let planned = self.plan.obligations.len();
                return Err(count(Counter::Obligations, planned, planned + 1));
            }
        }
        self.obligations.push((id.clone(), value, read));
        Ok(id)
    }

    /// The rows, once every counter reaches its plan.
    pub fn finish(self) -> Result<Recorded, RowError> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        self.close()?;
        let plan = self.plan;
        if let Some(missing) = plan.obligations.get(self.obligations.len()) {
            return Err(RowError::Missing(missing.clone()));
        }
        for (counter, planned, recorded) in [
            (Counter::Events, plan.tape.len(), self.tape),
            (
                Counter::Slots,
                plan.definitions.len(),
                self.definitions.len(),
            ),
            (Counter::Affine, plan.affine, self.affine.len()),
            (Counter::Products, plan.products.len(), self.products.len()),
        ] {
            if planned != recorded {
                return Err(count(counter, planned, recorded));
            }
        }
        let layout = plan.layout()?;
        let cells = Cells {
            base: layout.num_pads,
            k: plan.rounds(),
        };
        Ok(Recorded {
            relation: ResidualRelation {
                affine: self.affine,
                products: self.products,
                layout,
                num_witness: plan.definitions.len(),
            },
            definitions: self.definitions,
            obligations: self.obligations,
            cells,
            shape: plan.shape(),
        })
    }

    fn close(&self) -> Result<(), RowError> {
        match &self.open {
            Some(open) if self.next != open.end => {
                Err(count(Counter::Reads, open.len(), self.next - open.start))
            }
            _ => Ok(()),
        }
    }

    /// Every variable of `value` is a read pad or a defined slot.
    fn defined(&self, value: &AffineRow<F128>) -> Result<(), RowError> {
        let slots = self.definitions.len();
        let undefined = value.terms.iter().find(|(variable, _)| match *variable {
            ResidualVar::Pad(PadIndex(pad)) => {
                pad >= self.next && !(self.sends..self.sends + slots).contains(&pad)
            }
            ResidualVar::Witness(slot) => slot >= slots,
        });
        undefined.map_or(Ok(()), |&(variable, _)| Err(RowError::Dependency(variable)))
    }

    /// Checks the next product row against the plan: its operands, its pair
    /// count and whether it defines the next slot.
    fn row(&self, first: &Rows, rest: &[Rows], defines: bool) -> Result<(), RowError> {
        for (x, y) in std::iter::once(first).chain(rest) {
            self.defined(x)?;
            self.defined(y)?;
        }
        let row = self.products.len();
        let defining = self.plan.definitions.get(self.definitions.len()) == Some(&row);
        match self.plan.products.get(row) {
            None => Err(count(Counter::Products, row, row + 1)),
            Some(_) if defining != defines => Err(RowError::Definition { row }),
            Some(&planned) if planned.checked_sub(1) != Some(rest.len()) => {
                Err(count(Counter::Pairs, planned, rest.len() + 1))
            }
            Some(_) => Ok(()),
        }
    }

    fn keep<T>(&self, result: Result<T, RowError>) -> Result<T, RowError> {
        if let Err(error) = &result {
            self.fail(error.clone());
        }
        result
    }

    fn fail(&self, error: RowError) {
        let mut first = self.error.borrow_mut();
        if first.is_none() {
            *first = Some(error);
        }
    }
}

impl ClaimDomain<F128> for Recording<'_> {
    type Value = Node;
    type Error = RowError;

    fn constant(&self, value: F128) -> Node {
        self.value(AffineRow::constant(value))
    }

    fn add(&self, lhs: &Node, rhs: &Node) -> Node {
        self.sum(*lhs, Some(*rhs), F128::from_raw(1))
    }

    fn scale(&self, value: &Node, scale: F128) -> Node {
        self.sum(*value, None, scale)
    }

    fn define_auxiliary(&mut self, _: Node) -> Result<Node, RowError> {
        self.keep(Err(RowError::Auxiliary))
    }

    fn product(&mut self, x: Node, y: Node) -> Result<Node, RowError> {
        let pair = self.form(x).and_then(|x| Ok((x, self.form(y)?)));
        let pair = self.keep(pair)?;
        let checked = self.row(&pair, &[], true);
        self.keep(checked)?;
        let slot = self.definitions.len();
        let pad = AffineRow::masked(F128::default(), PadIndex(self.sends + slot));
        let z = pad.add_scaled(
            &AffineRow::variable(ResidualVar::Witness(slot)),
            F128::from_raw(1),
        );
        self.definitions.push(self.products.len());
        let (x, y) = pair;
        self.products.push(ProductRow {
            first: ProductPair { x: operand(x), y },
            rest: Vec::new(),
            z: z.clone(),
        });
        Ok(self.value(z))
    }

    fn products_into(
        &mut self,
        first: Pair,
        rest: Vec<Pair>,
        target: Node,
    ) -> Result<(), RowError> {
        let forms = |(x, y): Pair| Ok((self.form(x)?, self.form(y)?));
        let formed = forms(first).and_then(|first| {
            let rest = rest.into_iter().map(forms).collect::<Result<Vec<_>, _>>()?;
            Ok((first, rest, self.form(target)?))
        });
        let (first, rest, target) = self.keep(formed)?;
        let checked = self
            .row(&first, &rest, false)
            .and_then(|()| self.defined(&target));
        self.keep(checked)?;
        let pair = |(x, y)| ProductPair { x: operand(x), y };
        self.products.push(ProductRow {
            first: pair(first),
            rest: rest.into_iter().map(pair).collect(),
            z: target,
        });
        Ok(())
    }

    fn check_zero(&mut self, value: Node) -> Result<(), RowError> {
        let value = self.form(value);
        let value = self.keep(value)?;
        let row = self.affine.len();
        let checked = self.defined(&value).and_then(|()| {
            (row < self.plan.affine).then_some(()).ok_or(count(
                Counter::Affine,
                self.plan.affine,
                row + 1,
            ))
        });
        self.keep(checked)?;
        self.affine.push(value);
        Ok(())
    }
}

impl StageDomain for Recording<'_> {
    fn private(&mut self, wire: F128) -> Read<Node> {
        let read = self.read(PadIndex(self.next), wire);
        Ok(self.keep(read).unwrap_or_else(|_| self.constant(wire)))
    }

    fn oblige_trace(&mut self, obligation: impl FnOnce(&Self) -> (Node, TraceRead)) {
        let (claim, read) = obligation(self);
        let plan = self.plan;
        let last = self.tape.checked_sub(1).and_then(|i| plan.tape.get(i));
        let obliged = self.form(claim).and_then(|claim| match last {
            Some((event, _)) => self.oblige(&event.id(), claim, read).map(drop),
            None => Ok(()),
        });
        if let Err(error) = obliged {
            self.fail(error);
        }
    }

    fn error(
        _: RowError,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError {
        mismatch()
    }

    fn receive(&mut self, event: &EventId<'_>) {
        self.step(event, Action::Send);
    }

    fn step(&mut self, event: &EventId<'_>, action: Action) {
        if let Err(error) = self.open(event, action) {
            self.fail(error);
        }
    }

    fn prime<'q, W: PrimeWork<'q>>(&mut self, work: W) -> Read<W::Output> {
        crate::prime::record(work)
    }
}

/// The rows of one recording pass, built only by [`Recording::finish`]. Its
/// rows read pads below `G + I` alone, `relation.num_witness` is the slot
/// count, and `definitions[j]` is the product row that defines slot `j`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded {
    relation: ResidualRelation<F128>,
    definitions: Vec<usize>,
    obligations: Vec<Obligation>,
    cells: Cells,
    shape: Shape,
}

impl Recorded {
    /// The plan's [`Plan::shape`], whose counts [`Recording::finish`] checks
    /// exactly.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    pub fn relation(&self) -> &ResidualRelation<F128> {
        &self.relation
    }

    pub fn definitions(&self) -> &[usize] {
        &self.definitions
    }

    /// The residual cells after the `G + I` stage pads and slots.
    pub fn cells(&self) -> Cells {
        self.cells
    }

    /// Rejects a block that does not hold one field per slot.
    pub fn check_slots(&self, block: &[F128]) -> Result<(), RowError> {
        let slots = self.relation.num_witness;
        if block.len() != slots {
            return Err(count(Counter::Slots, slots, block.len()));
        }
        Ok(())
    }

    /// The relation over pads alone, with the received block in place of
    /// each slot's value.
    pub fn resolve(&self, block: &[F128]) -> Result<Resolved, RowError> {
        self.check_slots(block)?;
        let relation = &self.relation;
        let form = |row: &AffineRow<F128>| substitute(row, block);
        let pair = |pair: &ProductPair<F128>| {
            Ok(ProductPair {
                x: operand(form(&pair.x.form())?),
                y: form(&pair.y)?,
            })
        };
        let products = relation
            .products
            .iter()
            .map(|row| {
                Ok(ProductRow {
                    first: pair(&row.first)?,
                    rest: row.rest.iter().map(pair).collect::<Result<_, RowError>>()?,
                    z: form(&row.z)?,
                })
            })
            .collect::<Result<_, RowError>>()?;
        Ok(Resolved {
            relation: ResidualRelation {
                affine: relation.affine.iter().map(form).collect::<Result<_, _>>()?,
                products,
                layout: relation.layout.clone(),
                num_witness: 0,
            },
            obligations: self
                .obligations
                .iter()
                .map(|(id, value, read)| Ok((id.clone(), form(value)?, read.clone())))
                .collect::<Result<_, RowError>>()?,
        })
    }
}

/// A [`Recorded`] after the intermediate block: every row reads pads only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub relation: ResidualRelation<F128>,
    pub obligations: Vec<Obligation>,
}

fn count(counter: Counter, planned: usize, recorded: usize) -> RowError {
    RowError::Count {
        counter,
        planned,
        recorded,
    }
}

fn substitute(row: &AffineRow<F128>, block: &[F128]) -> Result<AffineRow<F128>, RowError> {
    let mut resolved = AffineRow::constant(row.constant);
    for &(variable, coefficient) in &row.terms {
        match variable {
            ResidualVar::Pad(_) => resolved.terms.push((variable, coefficient)),
            ResidualVar::Witness(slot) => {
                let value = block.get(slot).ok_or(RowError::Dependency(variable))?;
                resolved.constant += coefficient * *value;
            }
        }
    }
    Ok(resolved)
}
