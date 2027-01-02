use super::{next_id, Counting, Node, Recorded, Recording};
use crate::domain::rows::{Counter, Event, RowError};
use crate::domain::{StageDomain, TraceRead};
use crate::transcript::recorded_fixture;
use binary_jolt_transcript::event::{Action, Encoding, EventId, Message};
use jolt_field::F128;
use jolt_transcript::ClaimDomain;
use jolt_zk::masking::{AffineRow, PadIndex, ResidualVar};
use std::sync::atomic::AtomicUsize;

const fn event(occurrence: usize) -> EventId<'static> {
    EventId {
        stage: "synthetic",
        message: Message::Round,
        member: 0,
        occurrence,
        encoding: Encoding::Vector,
        width: 3,
    }
}

fn f(value: u128) -> F128 {
    F128::from_raw(value)
}

fn read<D: StageDomain>(domain: &mut D, sent: [F128; 3]) -> [D::Value; 3] {
    sent.map(|lane| domain.private(lane).unwrap())
}

/// `x + y = c`, `z + a = d` and `x·y·z + a·b = t` over two events of width
/// three.
fn check<D: StageDomain>(
    domain: &mut D,
    sends: [F128; 6],
    [c, d]: [F128; 2],
) -> Result<(), D::Error> {
    let [s0, s1, s2, s3, s4, s5] = sends;
    domain.receive(&event(0));
    let [x, y, z] = read(domain, [s0, s1, s2]);
    domain.receive(&event(1));
    let [a, b, t] = read(domain, [s3, s4, s5]);
    domain.check_zero(domain.add(&domain.add(&x, &y), &domain.constant(c)))?;
    domain.check_zero(domain.add(&domain.add(&z, &a), &domain.constant(d)))?;
    let h = domain.product(x, y)?;
    domain.products_into((h, z), vec![(a, b)], t)
}

fn variables(row: &AffineRow<F128>) -> Vec<ResidualVar> {
    row.terms.iter().map(|&(variable, _)| variable).collect()
}

// keep: (c) the counting pass fixes the indices that the recording pass
// fills for any values, and the resolved rows hold exactly when the clear
// checks do.
#[test]
fn counting_fixes_the_recorded_structure() {
    let mut counting = Counting::default();
    check(&mut counting, [f(0); 6], [f(0); 2]).unwrap();
    let plan = counting.finish().unwrap();
    assert_eq!(
        (&plan.definitions[..], plan.affine, &plan.products[..]),
        (&[0][..], 2, &[1, 2][..])
    );
    let record = |clear: [u128; 5], pads: [u128; 7], offsets: [u128; 2]| {
        let [x, y, z, a, b] = clear.map(f);
        let clear = [x, y, z, a, b, x * y * z + a * b];
        let pads = pads.map(f);
        let sends = std::array::from_fn(|lane| clear[lane] + pads[lane]);
        let mut recording = Recording::new(&plan).unwrap();
        let [c, d] = offsets.map(f);
        check(&mut recording, sends, [x + y + c, z + a + d]).unwrap();
        let recorded = recording.finish().unwrap();
        let wrong = Err(RowError::Count {
            counter: Counter::Slots,
            planned: 1,
            recorded: 0,
        });
        assert_eq!(recorded.resolve(&[]).map(|_| ()), wrong);
        let resolved = recorded.resolve(&[x * y + pads[6]]).unwrap();
        let violation = resolved.relation.first_violation(&pads, &[]).unwrap();
        let affine = resolved.relation.affine.iter();
        let values: Vec<_> = affine
            .map(|row| row.evaluate(&pads, &[]).unwrap())
            .collect();
        (recorded, violation, values)
    };
    let honest = record([3, 5, 7, 11, 13], [17, 19, 23, 29, 31, 37, 41], [0, 0]);
    let (second, ..) = record([0, 2, 0, 4, 6], [8, 10, 12, 14, 16, 18, 20], [0, 0]);
    assert_eq!((honest.1, honest.2), (None, vec![f(0); 2]));
    let shape = |recorded: &Recorded| {
        let relation = &recorded.relation;
        let affine: Vec<_> = relation.affine.iter().map(variables).collect();
        let products: Vec<_> = (relation.products.iter())
            .map(|row| {
                let pairs: Vec<_> = row
                    .pairs()
                    .map(|p| (variables(&p.x.form()), variables(&p.y)))
                    .collect();
                (pairs, variables(&row.z))
            })
            .collect();
        (affine, products, recorded.definitions.clone())
    };
    assert_eq!(shape(&honest.0), shape(&second));
    let (_, violation, values) = record([3, 5, 7, 11, 13], [17, 19, 23, 29, 31, 37, 41], [0, 1]);
    assert_eq!((violation, values), (Some(1), vec![f(0), f(1)]));
}

// keep: (e) stale pads, repeated or reordered events, forward and cyclic
// operands, slot requests and values of another tape have no wire field of
// their own, so the builder must reject each with its typed error.
#[test]
fn builder_rejects_injected_indices() {
    let mut counting = Counting::default();
    check(&mut counting, [f(0); 6], [f(0); 2]).unwrap();
    let plan = counting.finish().unwrap();
    let send = Action::Send;
    let opened = || {
        let mut recording = Recording::new(&plan).unwrap();
        recording.open(&event(0), send).unwrap();
        recording
    };
    let mut recording = Recording::new(&plan).unwrap();
    let range = |pad, expected| Err(RowError::Range { pad, expected });
    assert_eq!(recording.read(PadIndex(0), f(1)), range(0, None));
    let order = Err(RowError::Order { ordinal: 0 });
    assert_eq!(recording.open(&event(1), send), order);
    let mut recording = opened();
    assert!(recording.read(PadIndex(0), f(1)).is_ok());
    assert_eq!(recording.read(PadIndex(0), f(1)), range(0, Some(1)));
    let reads = Err(RowError::Count {
        counter: Counter::Reads,
        planned: 3,
        recorded: 1,
    });
    assert_eq!(recording.open(&event(1), send), reads);
    let mut recording = opened();
    let x = recording.read(PadIndex(0), f(1)).unwrap();
    for pad in 1..3 {
        assert!(recording.read(PadIndex(pad), f(1)).is_ok());
    }
    let duplicate = Err(RowError::Duplicate { ordinal: 1 });
    assert_eq!(recording.open(&event(0), send), duplicate);
    let ahead = recording.value(AffineRow::masked(f(1), PadIndex(4)));
    assert_eq!(
        recording.product(ahead, x),
        Err(RowError::Dependency(ResidualVar::Pad(PadIndex(4))))
    );
    assert_eq!(recording.define_auxiliary(x), Err(RowError::Auxiliary));
    let mut recording = opened();
    let own_slot = recording.value(AffineRow::variable(ResidualVar::Witness(0)));
    let x = recording.read(PadIndex(0), f(1)).unwrap();
    assert_eq!(
        recording.product(x, own_slot),
        Err(RowError::Dependency(ResidualVar::Witness(0)))
    );
    let foreign = Recording::new(&plan).unwrap().constant(f(1));
    assert_eq!(recording.check_zero(foreign), Err(RowError::Foreign));
    let ahead = Node {
        recording: recording.id,
        at: recording.ops.borrow().len(),
    };
    assert_eq!(recording.form(ahead), Err(RowError::Foreign));
    let mut fresh = Recording::new(&plan).unwrap();
    let looped = fresh.scale(&foreign, f(1));
    assert_eq!(fresh.form(looped), Ok(AffineRow::constant(f(0))));
    assert_eq!(fresh.define_auxiliary(looped), Err(RowError::Auxiliary));
    assert_eq!(fresh.finish(), Err(RowError::Foreign));
}

// keep: (e) a wrapped counter would give a later recording an earlier one's
// ID, so the earlier recording's nodes would pass as its own.
#[test]
fn recording_ids_never_wrap() {
    let counter = AtomicUsize::new(usize::MAX - 1);
    assert_eq!(next_id(&counter), Ok(usize::MAX - 1));
    assert_eq!(next_id(&counter), Err(RowError::Exhausted));
    assert_eq!(counter.into_inner(), usize::MAX);
}

// keep: (c) a tape form must equal the row that eager `add_scaled` builds,
// with duplicates merged in variable order and cancelled terms kept.
#[test]
fn tape_forms_match_eager_rows() {
    let mut counting = Counting::default();
    check(&mut counting, [f(0); 6], [f(0); 2]).unwrap();
    let plan = counting.finish().unwrap();
    let recording = Recording::new(&plan).unwrap();
    let (p, q) = (
        AffineRow::masked(f(3), PadIndex(1)),
        AffineRow::masked(f(5), PadIndex(0)),
    );
    let s = p.add_scaled(&q, f(7));
    let t = s.add_scaled(&s, f(2));
    let u = t.add_scaled(&s, f(1));
    let v = s.add_scaled(&s, f(1));
    let w = u.add_scaled(&v, f(9));
    let r = AffineRow::masked(f(11), PadIndex(1));
    let x = w.add_scaled(&r, f(13));
    let (tp, tq) = (recording.value(p), recording.value(q));
    let ts = recording.add(&tp, &recording.scale(&tq, f(7)));
    let tt = recording.add(&ts, &recording.scale(&ts, f(2)));
    let tu = recording.add(&tt, &ts);
    let tv = recording.add(&ts, &ts);
    let tw = recording.add(&tu, &recording.scale(&tv, f(9)));
    let tx = recording.add(&tw, &recording.scale(&recording.value(r), f(13)));
    assert_eq!(recording.form(tv), Ok(v));
    assert_eq!(recording.form(tx), Ok(x));
}

// keep: (e) a product row that defines a slot in counting must define it in
// recording, even when every pair count agrees.
#[test]
fn swapped_definition_is_rejected() {
    let mut counting = Counting::default();
    counting.receive(&event(0));
    let [x, y, t] = read(&mut counting, [f(0); 3]);
    counting.product(x, y).unwrap();
    counting.products_into((x, y), Vec::new(), t).unwrap();
    let plan = counting.finish().unwrap();
    assert_eq!(
        (&plan.definitions[..], &plan.products[..]),
        (&[0][..], &[1, 1][..])
    );
    let mut recording = Recording::new(&plan).unwrap();
    recording.receive(&event(0));
    let [x, y, t] = read(&mut recording, [f(1); 3]);
    let swapped = recording.products_into((x, y), Vec::new(), t);
    assert_eq!(swapped, Err(RowError::Definition { row: 0 }));
}

// keep: (e) an obligation takes its identity from a producer on the tape,
// with ordinals per producer, recording must register exactly the planned
// obligations, and a skipped event takes a tape ordinal but no pads.
#[test]
fn obligations_come_from_producers() {
    let mut counting = Counting::default();
    counting.oblige(&event(0));
    let unproduced = Err(RowError::Unproduced(Event::from(&event(0))));
    assert_eq!(counting.finish(), unproduced);

    let mut counting = Counting::default();
    counting.event(&event(0), Action::Skip);
    counting.receive(&event(1));
    let _ = read(&mut counting, [f(0); 3]);
    for producer in [1, 1, 0] {
        counting.oblige(&event(producer));
    }
    let plan = counting.finish().unwrap();
    let mut recording = Recording::new(&plan).unwrap();
    let order = Err(RowError::Order { ordinal: 0 });
    assert_eq!(recording.open(&event(0), Action::Send), order);
    let ready = || {
        let mut recording = Recording::new(&plan).unwrap();
        recording.open(&event(0), Action::Skip).unwrap();
        recording.open(&event(1), Action::Send).unwrap();
        let first = recording
            .read(PadIndex(0), f(1))
            .and_then(|x| recording.form(x));
        assert_eq!(first, Ok(AffineRow::masked(f(1), PadIndex(0))));
        for pad in 1..3 {
            assert!(recording.read(PadIndex(pad), f(1)).is_ok());
        }
        recording
    };
    let claim = || AffineRow::constant(f(1));
    let trace = || TraceRead::Increment { point: Vec::new() };
    let mut omitted = ready();
    for producer in [1, 1] {
        assert!(omitted.oblige(&event(producer), claim(), trace()).is_ok());
    }
    let last = Err(RowError::Missing(plan.obligations[2].clone()));
    assert_eq!(omitted.finish(), last);
    let mut recording = ready();
    let missing = Err(RowError::Missing(plan.obligations[0].clone()));
    assert_eq!(
        recording.oblige(&event(0), claim(), trace()).map(|_| ()),
        missing
    );
    let unproduced = Err(RowError::Unproduced(Event::from(&event(2))));
    assert_eq!(
        recording.oblige(&event(2), claim(), trace()).map(|_| ()),
        unproduced
    );
    let ids: Vec<_> = [1, 1, 0]
        .map(|producer| {
            recording
                .oblige(&event(producer), claim(), trace())
                .unwrap()
        })
        .into_iter()
        .map(|id| (id.producer().occurrence, id.ordinal()))
        .collect();
    assert_eq!(ids, [(1, 0), (1, 1), (0, 0)]);
    let extra = Err(RowError::Count {
        counter: Counter::Obligations,
        planned: 3,
        recorded: 4,
    });
    assert_eq!(
        recording.oblige(&event(1), claim(), trace()).map(|_| ()),
        extra
    );
    assert!(recording.finish().is_ok());
}

// keep: (c) on a known tape the steps give each send the pads after the
// previous send's, an absorb none, and the recording pass reads those pads,
// so reversed or reordered numbering fails.
#[test]
fn steps_number_the_sends_in_tape_order() {
    let tape = [
        (Action::Send, 2, 0..2),
        (Action::Absorb, 1, 2..2),
        (Action::Send, 3, 2..5),
    ];
    let id = |i, width| EventId { width, ..event(i) };
    let mut counting = Counting::default();
    for (occurrence, (action, width, _)) in tape.iter().enumerate() {
        counting.event(&id(occurrence, *width), *action);
        for _ in 0..width * usize::from(*action == Action::Send) {
            counting.private(f(0)).unwrap();
        }
    }
    let plan = counting.finish().unwrap();
    let mut steps = plan.steps();
    let mut recording = Recording::new(&plan).unwrap();
    for (ordinal, (action, width, pads)) in tape.into_iter().enumerate() {
        let event_id = id(ordinal, width);
        let step = steps.next().unwrap().unwrap();
        let expected = (ordinal, &Event::from(&event_id), action, pads.clone());
        assert_eq!((step.ordinal, step.event, step.action, step.pads), expected);
        recording.open(&event_id, action).unwrap();
        for pad in pads {
            let row = recording.private(f(1)).unwrap();
            assert_eq!(
                variables(&recording.form(row).unwrap()),
                [ResidualVar::Pad(PadIndex(pad))]
            );
        }
    }
    assert!(steps.next().is_none());
}

/// The advice reduction's terminal check over `domain` with zero columns, whose
/// honest terminal is zero.
fn finish_advice<D: StageDomain>(domain: &mut D, terminal: F128) {
    use crate::advice::{reduction::finish, AdviceRegion};
    let region = AdviceRegion::opening_domain().next().unwrap();
    let n = usize::from(region.log_words());
    let columns = std::array::from_fn(|_| domain.constant(f(0)));
    let (terminal, mut transcript) = (domain.constant(terminal), recorded_fixture(b"finish"));
    let (address, point) = (vec![f(3); n], vec![f(5); n]);
    let _ = finish(
        &region,
        &address,
        &[f(7); 6],
        &point,
        terminal,
        &columns,
        &[],
        &mut transcript,
        domain,
    )
    .unwrap();
}

// keep: (e) over the recording domain a wrong advice terminal passes the reduction
// and records its nonzero residual for the residual proof
#[test]
fn a_wrong_advice_terminal_records_a_nonzero_residual() {
    let mut counting = Counting::default();
    finish_advice(&mut counting, f(0));
    let plan = counting.finish().unwrap();
    let affine = |terminal| {
        let mut recording = Recording::new(&plan).unwrap();
        finish_advice(&mut recording, terminal);
        recording.finish().unwrap().relation.affine
    };
    assert_eq!(affine(f(0)), [AffineRow::constant(f(0))]);
    assert_eq!(affine(f(1)), [AffineRow::constant(f(1))]);
}
