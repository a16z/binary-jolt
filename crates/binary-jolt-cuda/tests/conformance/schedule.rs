use binary_jolt_cuda::schedule::{SchedulePlan, TailMode};
use binary_jolt_cuda::Shape;
use binary_jolt_transcript::schedule::{
    replay, run_host, Channel, Failure, FieldSource, Op, ValueRange, Values,
};
use binary_jolt_transcript::{prepare_public_grind, LaneKeccak, LANE_RATE_BYTES};
use jolt_field::F128;
use jolt_transcript::{protocol_tag, FieldTranscript, ProverState, Transcript, TAG_BYTES};
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;

use super::support::{draw, schedule as build, snapshot, Messages};
use super::{proof, random_values};

type Tape = ProverState<LaneKeccak>;
const TAG: [u8; TAG_BYTES] = protocol_tag(b"gpu schedule conformance");
const fn range(start: u32, len: u32) -> ValueRange {
    ValueRange { start, len }
}

fn tape() -> Tape {
    Tape::new_with_seed(&TAG.into(), &71u64, [0; 32])
}

fn slots(channel: Channel, values: ValueRange) -> Op {
    Op::Absorb {
        channel,
        values,
        source: FieldSource::Slots,
    }
}

// keep: (d) schedules preserve native transcript bytes and both cursors across receipts
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn sponge_random_schedules_match_host() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x99_62);
    for seed in 0..12 {
        let prefix = random_values(&mut rng, seed);
        let start_tape = || {
            let mut initial = tape();
            initial.append_values(&prefix);
            if seed % 2 == 1 {
                let _: F128 = initial.challenge().unwrap();
            }
            initial
        };
        let random_ops = (0..64).map(|_| {
            let count = rng.next_u32() % 17;
            let kind = rng.next_u32() % 7;
            match kind {
                0 => Op::Label(&TAG),
                1 | 2 => slots(
                    [Channel::Private, Channel::Public][(kind - 1) as usize],
                    range(0, count.min(8)),
                ),
                3 => Op::AbsorbDigest { digest: 0 },
                4 => draw(8, count),
                5 => Op::SqueezeIndices {
                    count,
                    bits: rng.next_u32() % 33,
                    into: 8,
                },
                _ => Op::Grind {
                    bits: rng.next_u32() % 6,
                    nonce: 0,
                },
            }
        });
        let suffix = [draw(8, 1), slots(Channel::Public, range(0, 8))];
        let schedule = build((32, 1, 1), None, random_ops.chain(suffix)).unwrap();
        let successor = build((1, 0, 0), None, [draw(0, 1)]).unwrap();
        let mut digest = [0; 32];
        rng.fill_bytes(&mut digest);
        let fields = random_values(&mut rng, 8)
            .into_iter()
            .map(Some)
            .chain([None; 24]);
        let values = Values::new(fields, vec![digest]);
        let mut shape = Shape::new(0, 1, Vec::new());
        let plans = [schedule, successor].map(|schedule| {
            let plan = SchedulePlan::new(&mut shape, schedule.clone()).unwrap();
            (plan, schedule)
        });
        let ctx = proof(&shape);
        let mut host = start_tape();
        let mut initial = start_tape();
        let mut start = snapshot(&mut initial);
        for ((plan, schedule), values) in
            plans.into_iter().zip([values, Values::new([None], vec![])])
        {
            let expected =
                run_host(&schedule, &mut host, &mut values.clone(), &mut Messages).unwrap();
            let actual = plan
                .prepare(&ctx)
                .unwrap()
                .run(&start, &values, &(), TailMode::Persistent)
                .unwrap();
            assert_eq!(actual, expected);
            if values.digest_count() != 0 {
                assert_eq!(actual.end_state.absorb_pos, LANE_RATE_BYTES);
            }
            let _ = replay(
                &schedule,
                &mut initial,
                &mut values.clone(),
                &actual,
                &[],
                |_, _| Err(Failure::UnsetValue),
            )
            .unwrap();
            start = actual.end_state;
        }
    }
}

// keep: (d) schedule grinding returns the earliest passing chunk's least nonce across 12-bit and 24-bit difficulties
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn grind_matches_host() {
    const BITS: u32 = 12;
    const CHUNK: u64 = 1 << BITS;
    let initial = Tape::new_with_seed(&TAG.into(), &6u64, [0; 32]);
    let oracle = prepare_public_grind(&initial).unwrap();
    let first = oracle.search(BITS).unwrap().unwrap();
    assert!((CHUNK..2 * CHUNK).contains(&first));
    assert!(oracle.search_from(BITS, first + 1).unwrap().0.unwrap() < 2 * CHUNK);
    assert!(oracle.search_from(BITS, 2 * CHUNK).unwrap().0.is_some());
    assert_device_grind(initial, BITS, first, TailMode::PerRound, 2);

    let initial = tape();
    let oracle = prepare_public_grind(&initial).unwrap();
    let first = oracle.search(24).unwrap().unwrap();
    assert_ne!(oracle.search(20).unwrap(), Some(first));
    assert_device_grind(initial, 24, first, TailMode::Auto, 1);
}

fn assert_device_grind(mut initial: Tape, bits: u32, first: u64, mode: TailMode, launches: usize) {
    let schedule = build((1, 0, 1), None, [Op::Grind { bits, nonce: 0 }, draw(0, 1)]).unwrap();
    let mut shape = Shape::new(0, 1, Vec::new());
    let plan = SchedulePlan::new(&mut shape, schedule.clone()).unwrap();
    let ctx = proof(&shape);
    let mut values = Values::new([None], vec![]);
    let prepared = plan.prepare(&ctx).unwrap();
    assert_eq!(prepared.launches(&(), mode).unwrap(), launches);
    let actual = prepared
        .run(&snapshot(&mut initial), &values, &(), mode)
        .unwrap();
    assert_eq!(actual.records.nonces, [Some(first)]);
    let _ = replay(
        &schedule,
        &mut initial,
        &mut values,
        &actual,
        &[],
        |_, _| Err(Failure::UnsetValue),
    )
    .unwrap();
}
