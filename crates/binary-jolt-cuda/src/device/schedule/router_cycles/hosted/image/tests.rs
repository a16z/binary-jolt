#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use super::*;

const CYCLES: usize = 1 << 14;

fn value(i: usize) -> F128 {
    packed(i as u64 + 1, 7 * i as u64)
}

fn lanes(cycles: &[usize]) -> impl Iterator<Item = F128> + '_ {
    cycles.chunks(LANES).map(|lanes| {
        let lanes = lanes.iter().enumerate();
        F128::from_raw(lanes.map(|(i, &cycle)| (cycle as u128) << (32 * i)).sum())
    })
}

// keep: (c) neutral tails cut each tile independently without renumbering later ranks.
#[test]
fn projected_straddle_preserves_tile_offsets_and_equality() {
    use binary_jolt_verifier::bitz::bridge::claims::SourceId;
    use binary_jolt_verifier::bitz::bridge::weights::Omega;

    let cycles = [5, 5, 0, 0, 0, 0, 7, 0];
    let records = cycles.map(|cycle| PortRecord {
        flavour: (cycle != 0).then_some(0),
        cycle,
        bases: Vec::new(),
        words: Vec::new(),
    });
    let map = CycleMap::Straddle(&records);
    let r = [value(3), value(7)];
    let word = [F128::zero(); 6];
    let tensors = [(0, 2), (4, 1), (6, 1)]
        .map(|(start, width)| OmegaTensor::word_window(start, r[..width].to_vec(), &word).unwrap());
    let gather = SourceGather {
        source: SourceId::RdOut,
        value: F128::zero(),
        omega: Omega::tensors(tensors.into()).unwrap(),
    };
    let mut builder = Builder::new(CYCLES, Vec::new(), 0);
    let compiled = builder
        .compile_projected_gather(&gather, value(11), &word, map, Some(0))
        .unwrap();
    let windows = compiled
        .drafts
        .iter()
        .map(|t| (t.start, t.len, t.coeff))
        .collect::<Vec<_>>();
    assert_eq!(
        windows,
        [(0, 2, F128::one() + r[1]), (6, 1, F128::one() + r[0])]
    );
    let at = builder.cycle_map(map).unwrap();
    let image = builder.finish(Vec::new(), Vec::new(), 0);
    let mut packed = [F128::zero(); 2];
    image.fill(at as usize, &mut packed).unwrap();
    assert!(packed.into_iter().eq(lanes(&cycles)));
}
