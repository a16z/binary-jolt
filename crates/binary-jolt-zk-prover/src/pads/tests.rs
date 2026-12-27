use super::{integer_pads, pads, Padding};
use crate::seed::{EventOrdinal, Seed, Streams};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{Modulus, Residue};
use binary_jolt_prover::bitz::exponent::{self, BitzWitness};
use binary_jolt_prover::bitz::piop::{prove_masked, Witness};
use binary_jolt_prover::prover::backend::Output;
use binary_jolt_verifier::admission::descriptor::DescriptorDigest;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::exponent::{
    claims::{BitClaim, TensorTerm},
    PublicInput,
};
use binary_jolt_verifier::bitz::piop::{
    IntegerLayout, IntegerPads, PiopError, PiopSend, MAX_LOG_BITS, RESIDUAL_ROUNDS, RESIDUAL_SLOTS,
};
use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion, Levels};
use binary_jolt_verifier::bitz::tensor::CoefficientTensor;
use binary_jolt_verifier::domain::{BatchedTarget, PrimeDomain, StageDomain};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::proof::stream::Stream;
use binary_jolt_verifier::transcript::{recorded_fixture, PreparedTranscript, SessionTranscript};
use binary_jolt_verifier::{ClaimDomain, FieldTranscript};
use binary_jolt_zk_common::rows::RowError;
use binary_jolt_zk_common::{Action, AffineRow, Encoding, EventId, Message, Role, Sends, F128};
use binary_jolt_zk_verifier::rows::Plan;
use binary_jolt_zk_verifier::{Counting, PrimeError, PrimeRecording};
use std::cell::RefCell;

fn event(occurrence: usize, width: usize) -> EventId<'static> {
    EventId {
        stage: "synthetic",
        message: Message::Input,
        member: 0,
        occurrence,
        encoding: Encoding::Claims,
        width,
    }
}

/// The plan of `tape`, as the stage replay reports it.
fn plan(tape: &[(Action, usize)]) -> Plan {
    let mut counting = Counting::default();
    for (occurrence, &(action, width)) in tape.iter().enumerate() {
        let event = event(occurrence, width);
        if action == Action::Send {
            counting.receive(&event);
            for _ in 0..width {
                counting.private(F128::default()).unwrap();
            }
        } else {
            counting.step(&event, action);
        }
    }
    counting.finish().unwrap()
}

fn field(hex: &str) -> F128 {
    F128::from_raw(u128::from_le_bytes(
        hex::decode(hex).unwrap().try_into().unwrap(),
    ))
}

// keep: (d) the formats spec's tape Skip, Send, Skip, Skip, Send draws its two
// sends at expanded ordinals 1 and 4 through the plan's steps.
#[test]
fn sends_take_their_expanded_ordinals() {
    let [skip, send] = [(Action::Skip, 1), (Action::Send, 1)];
    let plan = plan(&[skip, send, skip, skip, send]);
    let seed = Seed::new(std::array::from_fn(|i| i as u8));
    let streams = Streams::new(seed, DescriptorDigest([0x11; 32]));
    let pads = pads(&plan, &mut streams.session(Role::Single, 0).unwrap()).unwrap();
    let expected = [
        "deb709a9f8ee4a5beef88187d28b1f33",
        "f317b67e0b4594fb04a8de6c217fa3a0",
    ];
    assert_eq!(pads, expected.map(field));
}

// keep: (e) the sink walks skips and absorbs as planned steps: on a mixed tape
// it pads exactly the planned lanes and finishes, and a call that passes over
// a planned skip sends zeros and fails `finish`.
#[test]
fn padding_walks_every_planned_step() {
    let tape = [
        (Action::Skip, 2),
        (Action::Send, 1),
        (Action::Absorb, 1),
        (Action::Send, 2),
    ];
    let plan = plan(&tape);
    let id = |occurrence: usize| event(occurrence, tape[occurrence].1);
    let pads = [3, 5, 7].map(F128::from_raw);
    let x = [11, 13, 17].map(F128::from_raw);
    let mut padding = Padding::new(&plan, &pads);
    padding.skip(&id(0));
    let first = padding.send(&id(1), &x[..1]).into_owned();
    padding.absorb(&id(2));
    let second = padding.send(&id(3), &x[1..]).into_owned();
    let padded: Vec<_> = x.iter().zip(&pads).map(|(x, p)| *x + *p).collect();
    assert_eq!([first, second].concat(), padded);
    padding.finish().unwrap();

    let mut passed = Padding::new(&plan, &pads);
    assert_eq!(passed.send(&id(1), &x[..1]).into_owned(), [F128::default()]);
    assert_eq!(passed.finish(), Err(RowError::Order { ordinal: 0 }));
}

/// A [`PrimeRecording`] that logs the factors it scales by after the endpoints:
/// the free cells' weights `eq(rho, 14)` and `eq(rho, 15)` first, and `theta`.
struct Logged<'q> {
    inner: PrimeRecording<'q>,
    factors: RefCell<Vec<Residue<'q>>>,
}

impl<'q> ClaimDomain<Residue<'q>> for Logged<'q> {
    type Value = AffineRow<Residue<'q>>;
    type Error = PrimeError;
    fn constant(&self, value: Residue<'q>) -> Self::Value {
        self.inner.constant(value)
    }
    fn add(&self, x: &Self::Value, y: &Self::Value) -> Self::Value {
        self.inner.add(x, y)
    }
    fn scale(&self, x: &Self::Value, factor: Residue<'q>) -> Self::Value {
        self.factors.borrow_mut().push(factor);
        self.inner.scale(x, factor)
    }
    fn define_auxiliary(&mut self, x: Self::Value) -> Result<Self::Value, PrimeError> {
        self.inner.define_auxiliary(x)
    }
    fn product(&mut self, x: Self::Value, y: Self::Value) -> Result<Self::Value, PrimeError> {
        self.inner.product(x, y)
    }
    fn products_into(
        &mut self,
        first: (Self::Value, Self::Value),
        rest: Vec<(Self::Value, Self::Value)>,
        output: Self::Value,
    ) -> Result<(), PrimeError> {
        self.inner.products_into(first, rest, output)
    }
    fn check_zero(&mut self, x: Self::Value) -> Result<(), PrimeError> {
        self.inner.check_zero(x)
    }
}

impl<'q> PrimeDomain<'q> for Logged<'q> {
    fn private(&mut self, wire: Residue<'q>) -> Self::Value {
        self.inner.private(wire)
    }
    fn error(
        error: PrimeError,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError {
        PrimeRecording::error(error, mismatch)
    }
    fn receive(&mut self, send: PiopSend) {
        if send == PiopSend::Endpoint {
            self.factors.borrow_mut().clear();
        }
        self.inner.receive(send);
    }
    fn free_cells(&self) -> Option<[Self::Value; 2]> {
        self.inner.free_cells()
    }
    fn batched_target(&self, value: &Self::Value) -> Option<BatchedTarget<'q>> {
        self.inner.batched_target(value)
    }
}

/// The value of `claim`'s linear form on the bit tables of `tables`.
fn claimed(claim: &BitClaim, tables: &BitzWitness<'_>) -> F128 {
    let one = F128::from_raw(1);
    let term = |term: &TensorTerm| {
        let words = tables.table(term.table).unwrap();
        let rows = term.rows.len();
        let eq = |j: usize| {
            (term.columns.iter().enumerate())
                .map(|(k, &c)| if j >> k & 1 == 1 { c } else { c + one })
                .product::<F128>()
        };
        (0..rows << term.columns.len())
            .filter(|&s| words.get(s / 64).is_some_and(|w| w >> (s % 64) & 1 == 1))
            .map(|s| term.rows[s % rows] * eq(s / rows))
            .sum::<F128>()
    };
    claim.terms.iter().map(term).sum()
}

// keep: (c) an M proof records one batched equation, zero at its sampled pads
// and broken by each of the last inner pad, P_u, the first residual pad, P_a
// and P_b, whose weights are theta^3 eq(rho, 14) and theta^4 eq(rho, 15); a
// send off by one breaks it; both transcripts agree after the batch, and the
// exponent circuit proves the batched target from the witness and pad blocks
// with claims that hold on the pad bits; (e) the recording refuses an omitted endpoint, two
// exchanged sends of equal width and a modulus not below 2^b, and the shape
// refuses each log past MAX_LOG_BITS, E outside 1..=12 and r_max of 128.
#[test]
fn prime_rows_hold_at_the_pads() {
    let mut witness = Witness::default();
    witness.records[MOpcode::MUL as usize] =
        vec![MOpcode::MUL.encode(17, 23), MOpcode::MUL.encode(29, 31)];
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let shape = |r_max| {
        let (m, e, n) = (
            layout.log_slots(),
            layout.equation_slots(),
            layout.log_bits(),
        );
        IntegerPads::new(m, e, n, r_max).unwrap()
    };
    let shape10 = shape(10);
    let bound = |(m, e, n, r): (usize, usize, usize, u8)| IntegerPads::new(m, e, n, r).map(drop);
    let (top, slots) = (MAX_LOG_BITS, RESIDUAL_SLOTS);
    for dims in [(top, 1, top, 10), (0, slots, 0, 10), (0, 1, 0, 127)] {
        assert_eq!(bound(dims), Ok(()));
    }
    for dims in [
        (top + 1, 1, 0, 10),
        (0, 1, top + 1, 10),
        (0, 0, 0, 10),
        (0, slots + 1, 0, 10),
        (0, 1, 0, 128),
    ] {
        assert_eq!(bound(dims), Err(PiopError::PadShape));
    }
    let streams = Streams::new(Seed::new([7; 32]), DescriptorDigest([0x11; 32]));
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_lease(|fq| {
            let mut session = streams.session(Role::Single, 0).unwrap();
            let events: Vec<_> = shape10.events().collect();
            let ordinals: Vec<_> = (0..events.len() as u64).map(EventOrdinal::new).collect();
            assert!(integer_pads(&fq, &shape(11), &mut session, &ordinals).is_err());
            let pads = integer_pads(&fq, &shape10, &mut session, &ordinals).unwrap();
            let pool = fq.lease_pool(1).unwrap();
            let run = |sent: &[_]| {
                let (mut prover, mut output) = (recorded_fixture(b"zk-prime"), Output::default());
                let proved = prove_masked(
                    &fq,
                    &pool,
                    (&layout, &witness),
                    prover.integer_prover_transcript(),
                    sent,
                    &mut output,
                )
                .unwrap();
                let mut logged = Logged {
                    inner: PrimeRecording::new(fq, &shape10).unwrap(),
                    factors: RefCell::default(),
                };
                let body = output.into_bytes();
                let mut stream = Stream::new(&body, 0);
                let mut verifier = recorded_fixture(b"zk-prime");
                let query = verifier
                    .integer_query_stream(&fq, &layout, &mut stream, &mut logged)
                    .unwrap();
                stream.finish().unwrap();
                assert_eq!(query.point, proved.point);
                let batched = logged.batched_target(&query.value).unwrap();
                let factors = logged.factors.take();
                logged.check_constant(&query.value, proved.value).unwrap();
                let rows = logged.inner.finish().unwrap();
                (rows, (batched, factors, proved.value), [prover, verifier])
            };
            let at = |rows: &[AffineRow<_>], pads: &[_]| {
                rows.iter()
                    .map(|row| row.evaluate(pads, &[]).unwrap() != fq.zero())
                    .collect::<Vec<_>>()
            };
            let (honest, (batched, factors, u_value), [mut prover, mut verifier]) =
                run(pads.as_slice());
            let [prover, verifier] =
                [&mut prover, &mut verifier].map(|t| t.integer_prover_transcript());
            let draw = |t: &mut _| FieldTranscript::<F128>::challenge(t).unwrap();
            assert_eq!(draw(&mut *prover), draw(&mut *verifier));
            assert_eq!(at(&honest, &pads), [false]);
            let [pa, pb] = shape10.free_cells();
            let u = pa - 2 * RESIDUAL_ROUNDS - 1;
            for pad in [u - 1, u, u + 1, pa, pb] {
                let mut moved = pads.clone();
                moved[pad] = fq.add(moved[pad], fq.one());
                assert_eq!(at(&honest, &moved), [true]);
            }
            let minus_one = fq.sub(fq.zero(), fq.one());
            let theta = (factors.windows(4).rev())
                .find(|w| w[0] != minus_one && w.iter().all(|&f| f == w[0]))
                .unwrap()[0];
            let power = |k| (0..k).fold(fq.one(), |x, _| fq.mul(x, theta));
            assert_eq!(
                [batched.weights[pa], batched.weights[pb]],
                [fq.mul(power(3), factors[0]), fq.mul(power(4), factors[1])]
            );
            let mut shifted = pads.clone();
            shifted[0] = fq.add(shifted[0], fq.one());
            assert_eq!(at(&run(shifted.as_slice()).0, &pads), [true]);

            let [pad_log, bit_log] = shape10.block_logs();
            let m = pad_log + bit_log;
            let version = BitzVersion::DEFAULT;
            let pad_rows = [10, 10];
            let levels = Levels::blocks((1, &[]), (m, &pad_rows), pad_log, &version).unwrap();
            let tensor = CoefficientTensor::with_head(vec![u_value, fq.zero()], Vec::new());
            let weights = CoefficientTensor::pads(&fq, &batched.weights, &shape10).unwrap();
            let input = PublicInput {
                prime: fq,
                tensor: &tensor.unwrap(),
                target: batched.target,
                levels: &levels,
                pads: Some(&weights),
            };
            let mut bits = vec![0u64; 1 << (m - 6)];
            let mut again = streams.session(Role::Single, 0).unwrap();
            let lanes =
                (ordinals.iter().zip(shape10.events())).flat_map(|(&ordinal, (_, lanes))| {
                    let event = again.event(ordinal).unwrap();
                    event.integer_pads(shape10.width(), lanes as u64).unwrap()
                });
            for (i, lane) in lanes.enumerate() {
                for j in (0..8 * lane.len()).filter(|j| lane[j / 8] >> (j % 8) & 1 == 1) {
                    let s = i + (j << pad_log);
                    bits[s / 64] |= 1 << (s % 64);
                }
            }
            let root = AuxRoot::planned(&levels, &version).unwrap();
            let source = AuxSource::new(&levels, root.as_ref()).unwrap();
            let tables = BitzWitness::with_pads(&input, (&[1], &bits), source.as_ref()).unwrap();
            let proof = exponent::prove(&input, &tables, prover).unwrap();
            let partials = tables.terminal_partials();
            let claims = binary_jolt_verifier::bitz::exponent::verify(
                &input,
                partials,
                &proof.bytes,
                verifier,
            )
            .unwrap();
            assert_eq!(claims, proof.claims);
            assert!(claims
                .iter()
                .all(|claim| claimed(claim, &tables) == claim.value));

            let replay = |events: &[(PiopSend, usize)]| {
                let mut recording = PrimeRecording::new(fq, &shape10).unwrap();
                for &(send, lanes) in events {
                    recording.receive(send);
                    for _ in 0..lanes * usize::from(send != PiopSend::Endpoint) {
                        let _ = recording.private(fq.zero());
                    }
                }
                recording.finish().is_ok()
            };
            assert!(replay(&events));
            assert!(!replay(&events[..events.len() - 1]));
            let mut exchanged = events.clone();
            exchanged.swap(events.len() - 5, events.len() - 4);
            assert!(!replay(&exchanged));
        })
        .unwrap();
}
