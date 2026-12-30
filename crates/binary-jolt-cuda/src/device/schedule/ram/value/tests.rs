#![expect(
    clippy::unwrap_used,
    reason = "the oracle uses valid fixed-size field points"
)]

use binary_jolt_verifier::points::{eq, eq_index, lt};

use super::*;

fn lookup(table: &[F128], [a, l, b, h]: [usize; 4], key: usize) -> (F128, F128) {
    let lo = a + (key & ((1 << l) - 1));
    let hi = b + (key >> l);
    (
        table[lo] * table[hi],
        table[hi + (1 << h)] + table[hi] * table[lo + (1 << l)],
    )
}

// keep: (c) Check every T26 suffix split against verifier equality and ordering.
#[test]
fn value_suffix_matches_verifier_at_all_rounds() {
    let r: Vec<_> = (0..26).map(|i| F128::from_raw(13 + 71 * i)).collect();
    let (table, windows) = value_suffix(&r);
    assert_eq!(suffix_fields(r.len()).unwrap(), table.len());
    assert_eq!(windows.len(), r.len());
    for (m, window) in windows.into_iter().enumerate() {
        let suffix = &r[m + 1..];
        for cycle in [0_usize, 1, 7, 8, 8191, 8192, 8193, (1 << 26) - 1] {
            let key = cycle >> (m + 1);
            let point: Vec<_> = (0..suffix.len())
                .map(|i| F128::from_raw(((key >> i) & 1) as u128))
                .collect();
            let expected = eq_index(suffix, key).unwrap();
            assert_eq!(eq(&point, suffix).unwrap(), expected);
            assert_eq!(
                lookup(&table, window, key),
                (expected, lt(&point, suffix).unwrap())
            );
        }
    }
}

// keep: (c) the same device grid builds all RAM and register suffix windows on successive points
#[test]
#[ignore = "requires a CUDA device"]
fn device_value_setup_matches_both_split_layouts() {
    use binary_jolt_kernels::round::eq::eq_table;

    use crate::device::schedule::ram::point_table;
    use crate::device::{Device, Shape};
    let mut shape = Shape::new(0, 1, Vec::new());
    let fields = suffix_fields(26).unwrap();
    let [cycle_id, address_id, suffix_id, lt_id, weights_id] =
        [26, 25, fields, fields, point_fields(25)].map(|n| shape.table::<F128>(n, 0..=0).unwrap());
    let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
    let suffix = ctx.reserve(suffix_id, fields).unwrap();
    let register_lt = ctx.reserve(lt_id, fields).unwrap();
    let weights = ctx.reserve(weights_id, point_fields(25)).unwrap();
    for seed in [5, 11] {
        let point: Vec<_> = (0..26).map(|i| F128::from_raw(i * 17 + seed)).collect();
        let cycle = DeviceTable::from_host(&ctx, cycle_id, &point).unwrap();
        let address = DeviceTable::from_host(&ctx, address_id, &point[1..]).unwrap();
        let setup = ValueSetup {
            cycle: &cycle,
            address: &address,
            suffix: &suffix,
            register_lt: &register_lt,
            weights: &weights,
        };
        assert!(setup.launch(&ctx, 26).is_err());
        let windows = setup.launch(&ctx, 25).unwrap();
        assert_eq!((suffix.to_host().unwrap(), windows), value_suffix(&point));
        let actual_lt = register_lt.to_host().unwrap();
        let mut rest = actual_lt.as_slice();
        for round in 0..point.len() {
            let suffix = &point[round + 1..];
            let (low, high) = suffix.split_at(suffix.len() / 2);
            for half in [low, high] {
                let eq = eq_table(half, None);
                let (half_lt, tail) = rest.split_at(2 * eq.len());
                rest = tail;
                let mut above = F128::default();
                for (&pair, &weight) in half_lt.as_chunks::<2>().0.iter().zip(&eq).rev() {
                    assert_eq!(pair, [above, weight]);
                    above += weight;
                }
            }
        }
        assert_eq!(rest, []);
        assert_eq!(weights.to_host().unwrap(), point_table(&point[1..]));
    }
}
