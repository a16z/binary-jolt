#![expect(
    clippy::unwrap_used,
    reason = "the oracle uses valid fixed-size field points"
)]

use super::*;
use binary_jolt_verifier::points::{eq, eq_index, lt};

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
