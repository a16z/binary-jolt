#![expect(clippy::unwrap_used, reason = "tests")]

use binary_jolt_keccak::{OutputClaim, Shape};
use jolt_field::F128;

use super::{KeccakGkrBackend, BLOCK};
use crate::device::{Device, Shape as ArenaShape, BITZ_FRONT};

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

// keep: (c) the two routing corners stay distinct even when they share a transpose block.
#[test]
#[ignore = "requires CUDA"]
fn shared_output_lanes_match_padded_corners() {
    for log in [9, 11] {
        let shape = Shape::new(log, 12).unwrap();
        let low: Vec<_> = (0..log - 1)
            .map(|i| F128::from_raw(7 + i as u128))
            .collect();
        let mut dense = inputs(4);
        let second = dense.pop().unwrap();
        let bytes = if shape.n() == BLOCK {
            KeccakGkrBackend::arena_bytes(shape, Some(BLOCK), None).unwrap()
        } else {
            KeccakGkrBackend::arena_bytes(shape, Some(dense.len()), Some(1)).unwrap()
        };
        let mut plan = ArenaShape::new(log as u32, 1, vec![]);
        let slot = plan.table::<u8>(bytes, BITZ_FRONT..=BITZ_FRONT).unwrap();
        let device = Device::new(0, &plan).unwrap();
        let ctx = device.begin().unwrap();
        let arena = ctx.reserve(slot, bytes).unwrap();
        let (_, lanes) =
            KeccakGkrBackend::shared(shape, &[&dense, &[second]], &low, arena).unwrap();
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
    }
}
