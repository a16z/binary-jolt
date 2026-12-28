use binary_jolt_verifier::stages::link::keccak_port::KeccakPortRecord;

// keep: (b) Verifier header_cycle_flags encodes valid flag/cycle pairs and rejects invalid ones.
#[test]
fn k2_header_cycle_flags() {
    let mut rec0 = KeccakPortRecord {
        s12: [0; 32],
        flags: [true, false],
        cycle: 7,
        bases: [1, 2, 3],
        increment: [0; 25],
    };
    assert_eq!(rec0.header_cycle_flags(), Some((1u32 << 30) | 7));
    rec0.flags = [false, true];
    assert_eq!(rec0.header_cycle_flags(), Some((1u32 << 31) | 7));
    rec0.flags = [false, false];
    assert_eq!(rec0.header_cycle_flags(), None);
    rec0.flags = [true, true];
    assert_eq!(rec0.header_cycle_flags(), None);
    rec0.flags = [true, false];
    rec0.cycle = 1 << 30;
    assert_eq!(rec0.header_cycle_flags(), None);
}
