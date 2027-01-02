use super::*;
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::admission::descriptor::{rows, RegistrationDescriptor};
use binary_jolt_verifier::admission::DescriptorPolicy;

// keep: (c) the integer pad bits follow the shape stream: at
// (t, n_bc, A, J) = (5, 3, 8, 22) on one sheet, bits 20 and 21 land at (main + 3, 127) and
// (main + 4, 0), and a read of 21 weights is refused.
#[test]
fn integer_pad_bits_follow_the_shape_stream() {
    let mut fields = rows::fixture(Configuration::RV64I, 1)
        .unwrap()
        .fields()
        .clone();
    fields.commitment_backend = 3;
    fields.parameter_set = 128;
    fields.sizes.trace_bits = 0xffff_fffe;
    let bytes = RegistrationDescriptor::from_fields_unchecked(fields).encode();
    let row = DescriptorPolicy::experimental().admit(&bytes).unwrap();
    let schedule = row.descriptor().private_trace_schedule(5, 0).unwrap();
    let at = Coordinates::new(&schedule, (5, 0, 3, 8, 22, 0), 0).unwrap();
    let weights: Vec<_> = (1..=22).map(F128::from_raw).collect();
    let read = |weights: &[F128]| {
        let weights = weights.to_vec();
        at.read(&TraceRead::Integer { weights })
    };
    let placed = read(&weights).unwrap().entries;
    let main = at.main;
    let last = [(main + 3, 127, weights[20]), (main + 4, 0, weights[21])];
    assert_eq!(placed[20..], last);
    assert!(matches!(read(&weights[..21]), Err(OpeningError::Layout)));
}

// keep: (c) a source weight's value at a point, from its pieces' Frobenius coefficients and
// shifted sums, equals the dot of its dense weights with `eq(point, offset + t)` over
// `t < main`, for an unaligned piece, a truncated piece, native pieces, one ending at a
// `main`, and single cells, one at that `main`, and so do its sums from `main` on over
// the rows of a fold point
#[test]
fn succinct_weight_matches_dense() {
    let f = |x: u128| F128::from_raw(x.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) ^ x);
    let piece = |start: usize, n: u128, len, weight| {
        let point = (0..n).map(|l| f(start as u128 * 64 + l)).collect();
        let term = Term {
            start,
            point,
            len,
            weight,
        };
        Piece {
            term,
            table: OnceLock::new(),
        }
    };
    let bits = |seed| (0..BITS as u128).map(|i| f(seed + i)).collect();
    let pieces = vec![
        piece(0, 8, 256, bits(1)),
        piece(37, 6, 50, bits(500)),
        piece(200, 5, 32, vec![f(9)]),
        piece(68, 5, 32, vec![f(7)]),
    ];
    let cells = vec![(3, f(1)), (100, f(3)), (290, f(2))];
    let weight = Weight {
        start: 0,
        len: 300,
        pieces,
        cells,
        pointers: None,
    };
    let dense = weight.dense();
    let point: Vec<F128> = (0..10).map(|l| f(l + 1000)).collect();
    for (main, offset) in [(300, 0), (100, 0), (64, 3), (300, 700)] {
        let eq = |t: u64| eq_index(&point, t as usize).unwrap_or(ZERO);
        let expected: F128 = (dense.iter().take(main).zip(offset..))
            .map(|(&w, t)| w * eq(t))
            .sum();
        assert_eq!(weight.main(main, &point, offset).unwrap(), expected);
        let fold = &point[..6];
        let row = |r: u64| -> F128 {
            let rest = (dense.iter().zip(offset..)).skip(main);
            let on = rest.filter(|&(_, t)| t >> 6 == r);
            on.map(|(&w, t)| w * eq_index(fold, (t & 63) as usize).unwrap_or(ZERO))
                .sum()
        };
        let rows: Vec<_> = (1..17).map(row).collect();
        assert_eq!(weight.rest(main, fold, 1..17, offset).unwrap(), rows);
    }
}
