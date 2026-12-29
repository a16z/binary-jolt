use super::*;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::admission::descriptor::{rows, RegistrationDescriptor};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::whir::lanes::PRICED_ADVICE_BYTES;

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
    let schedule = row
        .descriptor()
        .private_trace_schedule(Role::Single, 5, 0)
        .unwrap();
    let at = Coordinates::new(&schedule, ((Role::Single, 5, 3, 8, 22), 0), 0).unwrap();
    let weights: Vec<_> = (1..=22).map(F128::from_raw).collect();
    let read = |weights: &[F128]| {
        let weights = weights.to_vec();
        at.read(&TraceRead::Integer { weights })
    };
    let mut placed = Vec::new();
    for stream in read(&weights).unwrap().streams {
        stream.visit(|cell, bit, weight| placed.push((cell, bit, weight)));
    }
    let main = at.main;
    let last = [(main + 3, 127, weights[20]), (main + 4, 0, weights[21])];
    assert_eq!(placed[20..], last);
    assert!(matches!(read(&weights[..21]), Err(OpeningError::Layout)));
}

// keep: (c) a First chunk's cycle column j starts at bit 64 + n_bc + j·2^t: at (t, n_bc) =
// (16, 3), d at (main, 67), shifted d at (main, 68) with its last row at (main + 512, 67),
// e at (main + 512, 67), and column 2 is refused.
#[test]
fn first_chunk_reads_its_d_and_e_columns() {
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let advised = rows::continuation_advice_benchmark(configuration).unwrap();
    let mut fields = advised.fields().clone();
    (fields.commitment_backend, fields.parameter_set) = (3, 130);
    fields.statement_caps.advice_bytes_max = PRICED_ADVICE_BYTES;
    let bytes = RegistrationDescriptor::from_fields_unchecked(fields).encode();
    let row = DescriptorPolicy::experimental().admit(&bytes).unwrap();
    let schedule = row
        .descriptor()
        .private_trace_schedule(Role::First, 16, 0)
        .unwrap();
    let at = Coordinates::new(&schedule, ((Role::First, 16, 3, 0, 0), 0), 0).unwrap();
    let point = vec![F128::from_raw(3); 16];
    let read = |column, shift| {
        at.read(&TraceRead::Cycle {
            column,
            point: point.clone(),
            shift,
        })
    };
    let place = |(cell, _, bits): &Bits| (cell - at.main, bits.iter().position(|&b| b != ZERO));
    let first = |column, shift| place(&read(column, shift).unwrap().bits[0]);
    assert_eq!(first(0, false), (0, Some(67)));
    assert_eq!(first(0, true), (0, Some(68)));
    assert_eq!(first(1, false), (512, Some(67)));
    let shifted = read(0, true).unwrap().bits;
    assert_eq!(place(shifted.last().unwrap()), (512, Some(67)));
    assert!(matches!(read(2, false), Err(OpeningError::Layout)));
}
