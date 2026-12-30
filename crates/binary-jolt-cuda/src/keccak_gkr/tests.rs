#![expect(clippy::unwrap_used, reason = "tests")]

use binary_jolt_keccak::{
    prove, prove_with_backend, OutputClaim, PermutationStatement, Shape, Witness,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::F128;
use jolt_transcript::{prover_transcript, FieldTranscript, ProverState};

use super::KeccakGkrBackend;
use crate::device::{Device, DeviceTable, Shape as ArenaShape};

type Native = ProverState<LaneKeccak>;

fn native() -> Native {
    prover_transcript::<LaneKeccak>(&[0x36; 32], &[0x42u64; 4])
}

fn test_arena(bytes: usize) -> DeviceTable<u8> {
    let mut shape = ArenaShape::new(9, 1, vec![]);
    let id = shape.table::<u8>(bytes, 0..=0).unwrap();
    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    ctx.reserve(id, bytes).unwrap()
}

/// `count` deterministic nonzero input states.
fn inputs(count: u64) -> Vec<[u64; 25]> {
    (0..count)
        .map(|g| {
            std::array::from_fn(|lane| {
                (g.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (lane as u64 + 1)).rotate_left(lane as u32)
            })
        })
        .collect()
}

fn compare_wrapper(
    shape: Shape,
    inputs: &[[u64; 25]],
    point: Vec<F128>,
    mut backend: KeccakGkrBackend,
) {
    let witness = Witness::generate(shape, inputs).unwrap();
    let output = OutputClaim::of_inputs(shape, inputs, point).unwrap();
    let statement = PermutationStatement::new(shape, output).unwrap();
    let (mut cpu, mut gpu) = (native(), native());
    let (expected, expected_claims) = prove(&mut cpu, &statement, &witness).unwrap();
    let (proof, claims) = prove_with_backend(&mut gpu, &statement, &mut backend).unwrap();
    assert_eq!(proof.messages, expected.messages);
    assert_eq!(proof.nonces, expected.nonces);
    assert_eq!(claims, expected_claims);
    let next: [F128; 2] = [gpu.challenge().unwrap(), cpu.challenge().unwrap()];
    assert_eq!(next[0], next[1]);
}

// keep: (c) the two routing corners stay distinct across shared-block and sparse log-19 partitions.
#[test]
#[ignore = "requires CUDA"]
fn shared_output_lanes_match_padded_corners() {
    for (log, count) in [(9, 4_u64), (11, 4), (19, 258)] {
        let shape = Shape::new(log, 12).unwrap();
        let low: Vec<_> = (0..log - 1)
            .map(|i| F128::from_raw(7 + i as u128))
            .collect();
        let mut dense = inputs(count);
        let second = dense.pop().unwrap();
        let bytes = if shape.n() == 512 {
            KeccakGkrBackend::arena_bytes(shape, Some(256 + 1), None).unwrap()
        } else {
            KeccakGkrBackend::arena_bytes(shape, Some(dense.len()), Some(1)).unwrap()
        };
        let (backend, lanes) =
            KeccakGkrBackend::shared(shape, &[&dense, &[second]], &low, test_arena(bytes)).unwrap();
        if log == 19 {
            assert_eq!(backend.geometry.extent.groups.stored, 3);
        }
        dense.resize(shape.n() / 2, [0; 25]);
        dense.push(second);
        for (corner, value) in lanes.into_iter().enumerate() {
            let mut point = low.clone();
            point.push(F128::from_raw(corner as u128));
            assert_eq!(
                value,
                OutputClaim::of_inputs(shape, &dense, point).unwrap().lanes
            );
        }
        if log == 19 {
            let mut point = low;
            // A binary coordinate could give the lone Sponge input zero weight.
            point.push(F128::from_raw((0x9876 << 64) | 0x1234));
            compare_wrapper(shape, &dense, point, backend);
        }
    }
}
