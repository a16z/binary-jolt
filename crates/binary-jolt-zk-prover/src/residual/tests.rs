use super::{cells, prove};
use crate::seed::{Seed, Streams};
use binary_jolt_verifier::admission::descriptor::DescriptorDigest;
use binary_jolt_verifier::domain::StageDomain;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::transcript::{
    absorb, recorded_fixture, PaddedBytes, RecordedTranscript, SessionTranscript,
};
use binary_jolt_zk_common::rows::{Counter, Event, RowError};
use binary_jolt_zk_common::{domain, Encoding, EventId, Message, Role, Sends, F128};
use binary_jolt_zk_verifier::residual::{
    draw, outside_boolean, round_challenge, verify, Grinds, Site,
};
use binary_jolt_zk_verifier::rows::Recorded;
use binary_jolt_zk_verifier::{
    Counting, Equation, Opening, Recording, ResidualError, ResidualProof,
};
use std::borrow::Cow;

fn f(value: u128) -> F128 {
    F128::from_raw(value)
}

fn transcript() -> RecordedTranscript {
    recorded_fixture(b"residual")
}

/// Six lanes: `x + y = c`, the chain `x·y·z` and the row `x·y·z + a·b = t`.
/// Three lanes: the one row `x·y = t`, with no slot and no affine row.
fn system<D: StageDomain>(domain: &mut D, sends: &[F128], c: F128) -> Result<(), D::Error> {
    let mut values = Vec::new();
    for (occurrence, lanes) in sends.chunks(3).enumerate() {
        domain.receive(&EventId {
            stage: "synthetic",
            message: Message::Round,
            member: 0,
            occurrence,
            encoding: Encoding::Vector,
            width: 3,
        });
        for &lane in lanes {
            values.push(domain.private(lane).unwrap());
        }
    }
    if let Ok([x, y, t]) = <[_; 3]>::try_from(values.clone()) {
        return domain.products_into((x, y), vec![], t);
    }
    let [x, y, z, a, b, t] = <[_; 6]>::try_from(values).ok().unwrap();
    domain.check_zero(domain.add(&domain.add(&x, &y), &domain.constant(c)))?;
    let h = domain.product(x, y)?;
    domain.products_into((h, z), vec![(a, b)], t)
}

/// The recorded system of `lanes` lanes, its send and slot pads, and its
/// residual cells.
fn setup(lanes: usize) -> (Recorded, Vec<F128>, Vec<F128>) {
    let mut counting = Counting::default();
    system(&mut counting, &vec![f(0); lanes], f(0)).unwrap();
    let plan = counting.finish().unwrap();
    let [x, y, z, a, b] = [3, 5, 7, 11, 13].map(f);
    let clear = match lanes {
        3 => vec![x, y, x * y],
        _ => vec![x, y, z, a, b, x * y * z + a * b],
    };
    let pads: Vec<F128> = (17..)
        .take(plan.layout().unwrap().num_pads)
        .map(f)
        .collect();
    let sends: Vec<F128> = clear.iter().zip(&pads).map(|(c, p)| *c + *p).collect();
    let mut recording = Recording::new(&plan).unwrap();
    system(&mut recording, &sends, x + y).unwrap();
    let recorded = recording.finish().unwrap();
    let streams = Streams::new(Seed::new([7; 32]), DescriptorDigest([0; 32]));
    let cells = cells(&plan, &streams.session(Role::Single, 0).unwrap()).unwrap();
    (recorded, pads, cells)
}

/// A send sink that records each event and adds `shift` to its fields.
#[derive(Default)]
struct Tape {
    events: Vec<Event>,
    shift: F128,
}

impl Sends<F128> for Tape {
    fn send<'f>(&mut self, event: &EventId<'_>, fields: &'f [F128]) -> Cow<'f, [F128]> {
        self.events.push(event.into());
        Cow::Owned(fields.iter().map(|&x| x + self.shift).collect())
    }
}

/// The residual equations that fail at the private coordinates.
fn false_at(opening: &Opening, private: &[F128]) -> Vec<Equation> {
    let equations = opening.equations.iter();
    let false_rows = equations.filter(|(_, row)| row.evaluate(private, &[]).unwrap() != f(0));
    false_rows.map(|(equation, _)| *equation).collect()
}

// keep: (c) an honest residual proof sends five events with their widths,
// yields opening equations that hold at the private coordinates, and leaves
// both transcripts in one state, also when the sink changes what it sends.
#[test]
fn honest_residual_opens() {
    let (recorded, pads, cells) = setup(6);
    let event = |stage: &str, message, occurrence, width| Event {
        stage: stage.into(),
        message,
        member: 0,
        occurrence,
        encoding: Encoding::Vector,
        width,
    };
    let residual =
        |message, occurrence, width| event("binary-residual", message, occurrence, width);
    let bits = GrindBits::new(8);
    let grinds = Grinds {
        rho: bits,
        tau: bits,
        epsilon: bits,
        round: bits,
    };
    for shift in [0, 1] {
        let mut prover = transcript();
        let mut tape = Tape {
            shift: f(shift),
            ..Tape::default()
        };
        let proof = prove(&recorded, &pads, &cells, &grinds, &mut prover, &mut tape).unwrap();
        let mut verifier = transcript();
        let opening = verify(&recorded, &proof, &grinds, &mut verifier).unwrap();
        assert_eq!(draw(&mut prover).unwrap(), draw(&mut verifier).unwrap());
        if shift == 0 {
            assert_eq!(
                false_at(&opening, &[pads.clone(), cells.clone()].concat()),
                []
            );
        }
        let rounds = [0, 1].map(|r| residual(Message::Round, r, 4));
        let expected = [
            vec![event("intermediates", Message::Input, 0, 1)],
            vec![residual(Message::Input, 0, 1)],
            rounds.to_vec(),
            vec![residual(Message::Output, 0, 3)],
        ];
        assert_eq!(tape.events, expected.concat());
        let mut wrong = proof.clone();
        wrong.nonces[0] += 1;
        let rejected = verify(&recorded, &wrong, &grinds, &mut transcript());
        assert!(matches!(rejected, Err(ResidualError::Grind(Site::Rho))));
    }
}

// keep: (e) each way of changing the sent residual falsifies its own set of
// opening equations, and a wrong count fails the verifier with its error
// before it binds anything.
#[test]
fn tampered_residual_fails() {
    let (recorded, pads, cells) = setup(6);
    let proof = prove(
        &recorded,
        &pads,
        &cells,
        &Grinds::default(),
        &mut transcript(),
        &mut Tape::default(),
    )
    .unwrap();
    let private = [pads, cells].concat();
    let tampered = |change: &dyn Fn(&mut ResidualProof)| {
        let mut copy = proof.clone();
        change(&mut copy);
        let opening = verify(&recorded, &copy, &Grinds::default(), &mut transcript()).unwrap();
        false_at(&opening, &private)
    };
    let rerandomized = [
        Equation::CoverA,
        Equation::CoverB,
        Equation::Target,
        Equation::Combined,
    ];
    assert_eq!(tampered(&|p| p.intermediates[0] += f(1)), rerandomized);
    assert_eq!(
        tampered(&|p| p.mask_sum += f(1)),
        [
            Equation::MaskSum,
            Equation::CoverA,
            Equation::CoverB,
            Equation::Target,
            Equation::Combined
        ]
    );
    for (round, field) in (0..2).flat_map(|r| (0..4).map(move |t| (r, t))) {
        assert_eq!(tampered(&|p| p.rounds[round][field] += f(1)), rerandomized);
    }
    for (field, equation) in [Equation::CoverA, Equation::CoverB, Equation::Target]
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            tampered(&|p| p.endpoint[field] += f(1)),
            [equation, Equation::Combined]
        );
    }
    let mut short = proof.clone();
    let _ = short.rounds.pop();
    let mut untouched = transcript();
    let rounds = verify(&recorded, &short, &Grinds::default(), &mut untouched);
    assert!(matches!(
        rounds,
        Err(ResidualError::Rounds {
            expected: 2,
            got: 1
        })
    ));
    assert_eq!(
        draw(&mut untouched).unwrap(),
        draw(&mut transcript()).unwrap()
    );
    short.intermediates.push(f(0));
    let slots = verify(&recorded, &short, &Grinds::default(), &mut transcript());
    let count = RowError::Count {
        counter: Counter::Slots,
        planned: 1,
        recorded: 2,
    };
    assert!(matches!(slots, Err(ResidualError::Rows(error)) if error == count));
}

/// Absorbs `P(D(x))` from the primitives.
fn label<T: SessionTranscript>(transcript: &mut T, suffix: &str) {
    absorb(transcript, &PaddedBytes::new(&domain(suffix), 64).unwrap());
}

/// Absorbs `New(stage-send, V)` from the primitives.
fn send<T: SessionTranscript>(transcript: &mut T, values: &[F128]) {
    if !values.is_empty() {
        transcript.append(&1u64);
        label(transcript, "stage-send");
    }
    for value in values {
        transcript.append(&2u64);
        transcript.append(value);
    }
}

/// Checks a public grind at `bits` with `nonce`.
fn grind<T: SessionTranscript>(transcript: &mut T, bits: u32, nonce: Option<u64>) {
    transcript.check_public_grind(bits, nonce).unwrap();
}

// keep: (d) the residual transcript follows the event list of the spec,
// written out here, at mixed difficulties, also with no slot and one row,
// where `τ` is priced but absent; wrong nonce and pad counts fail before any
// transcript effect.
#[test]
fn transcript_follows_the_event_list() {
    let grinds = Grinds {
        rho: GrindBits::new(3),
        tau: GrindBits::new(2),
        epsilon: None,
        round: GrindBits::new(1),
    };
    for (lanes, tau) in [(6, 1), (3, 0)] {
        let (recorded, pads, cells) = setup(lanes);
        let mut prover = transcript();
        let mut tape = Tape::default();
        let proof = prove(&recorded, &pads, &cells, &grinds, &mut prover, &mut tape).unwrap();
        let mut replay = transcript();
        let mut nonces = proof.nonces.iter().copied();
        label(&mut replay, "intermediates");
        send(&mut replay, &proof.intermediates);
        grind(&mut replay, 3, nonces.next());
        let _ = draw(&mut replay).unwrap();
        if tau > 0 {
            grind(&mut replay, 2, nonces.next());
        }
        for _ in 0..tau {
            let _ = draw(&mut replay).unwrap();
        }
        label(&mut replay, "binary-residual");
        send(&mut replay, &[proof.mask_sum]);
        let _ = draw(&mut replay).unwrap();
        for (round, message) in proof.rounds.iter().enumerate() {
            send(&mut replay, message);
            grind(&mut replay, 1, nonces.next());
            let _ = round_challenge(&mut replay, round).unwrap();
        }
        send(&mut replay, &proof.endpoint);
        assert_eq!(nonces.next(), None);
        let mut verifier = transcript();
        let opening = verify(&recorded, &proof, &grinds, &mut verifier).unwrap();
        assert_eq!(
            false_at(&opening, &[pads.clone(), cells.clone()].concat()),
            []
        );
        assert_eq!([prover.events(), verifier.events()], [replay.events(); 2]);

        let fresh = draw(&mut transcript()).unwrap();
        let expected = proof.nonces.len();
        for got in [expected - 1, expected + 1] {
            let mut wrong = proof.clone();
            wrong.nonces.resize(got, 0);
            let mut untouched = transcript();
            let result = verify(&recorded, &wrong, &grinds, &mut untouched);
            assert!(
                matches!(result, Err(ResidualError::Nonces { expected: e, got: g }) if (e, g) == (expected, got))
            );
            assert_eq!(draw(&mut untouched).unwrap(), fresh);
        }
        let mut untouched = transcript();
        let short = &pads[1..];
        assert!(prove(&recorded, short, &cells, &grinds, &mut untouched, &mut tape).is_err());
        assert_eq!(draw(&mut untouched).unwrap(), fresh);
    }
}

// keep: (c) a covered coordinate skips both zero and one, and the sampler
// gives up after four excluded draws.
#[test]
fn covered_coordinates_avoid_zero_and_one() {
    let sample = |draws: &[u128]| {
        let mut draws = draws.iter().map(|&d| Ok(f(d)));
        outside_boolean(1, || draws.next().unwrap())
    };
    assert_eq!(sample(&[0, 1, 1, 7]).unwrap(), f(7));
    assert!(matches!(
        sample(&[1, 0, 0, 1, 7]),
        Err(ResidualError::Exhausted(1))
    ));
}
