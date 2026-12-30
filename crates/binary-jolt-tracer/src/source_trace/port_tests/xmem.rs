use super::*;

// rs1 = x7, rs2 = x29. Neither is a fixed argument register.
const COPY: u32 = 0xf3d3_b02b;
const SWAP: u32 = 0xf1d3_b02b;

fn at_call(word: u32) -> SourceExecution {
    let backend = SourceTracerBackend::default().with_decode_mode(DecodeMode::DataHoles);
    let mut execution = setup(&backend, &[0x13, word, word, JOLT_SUCCESS_WORD]);
    execution.cpu.update_pc(ENTRY + 4);
    execution
}

// keep: (c) compare both instruction positions, both directions and overlapping copies with slices.
#[test]
fn snapshot_and_exchange() {
    for (word, a, d) in [
        (COPY, 0, 1),
        (COPY, 2, 0),
        (COPY, 3, 3),
        (SWAP, 0, 4),
        (SWAP, 5, 1),
        (SWAP, 2, 6),
        (SWAP, 7, 3),
    ] {
        let mut e = at_call(word);
        let base = e.cpu.ram.jolt_device.memory_layout.heap_end - 11 * 8;
        let address = |i: usize| base + 8 * i as u64;
        let mut expected: [u64; 11] =
            std::array::from_fn(|i| (0x1234_5678_9abc_def0_u64).rotate_left(i as u32));
        for (i, value) in expected.iter().enumerate() {
            e.cpu.ram.store_doubleword_raw(address(i), *value);
        }
        e.cpu.x[7] = address(a) as i64;
        e.cpu.x[29] = address(d) as i64;
        let registers = e.cpu.x;
        let mut counts = XmemCounts::default();
        for n in 1..=2 {
            if word == COPY {
                expected.copy_within(a..a + 4, d);
            } else {
                let (left, right) = expected.split_at_mut(a.max(d));
                left[a.min(d)..].swap_with_slice(&mut right[..4]);
            }
            e.xmem_step(&mut counts).unwrap();
            let got = std::array::from_fn(|i| e.cpu.ram.peek_doubleword_raw(address(i)));
            assert_eq!(expected, got);
            assert_eq!(e.cpu.x, registers);
            assert_eq!(e.cpu.read_pc(), ENTRY + 4 + 4 * n);
        }
    }
}

// keep: (e) no partial swap on a bad base or a fault in the last lane of either writer.
#[test]
fn exchange_rejects_bad_addresses_atomically() {
    let mut e = at_call(SWAP);
    let layout = &e.cpu.ram.jolt_device.memory_layout;
    let last = layout.stack_end - 24;
    let other = last - 64;
    let domain = layout.max_ram_k().unwrap() as u64;
    e.cpu.ram.source_protected_words = Some(ProtectedWords::new(layout, ENTRY, 2, domain).unwrap());
    e.cpu.ram.store_doubleword_raw(last, 7);
    e.cpu.ram.store_doubleword_raw(last + 24, 1);
    e.cpu.ram.store_doubleword_raw(other, 3);
    let mut counts = XmemCounts::default();
    for (a, d) in [
        (other, other),
        (other, other + 8),
        (other, other + 40),
        (other + 1, other + 33),
        (other, u64::MAX - 7),
        (other, last),
        (last, other),
    ] {
        e.cpu.x[7] = a as i64;
        e.cpu.x[29] = d as i64;
        assert!(e.xmem_step(&mut counts).is_err());
        assert_eq!(e.cpu.ram.peek_doubleword_raw(last), 7);
        assert_eq!(e.cpu.ram.peek_doubleword_raw(other), 3);
        assert_eq!(e.cpu.read_pc(), ENTRY + 4);
        assert_eq!(
            (e.dimensions.trace_length, e.cpu.trace_len, counts.swaps),
            (0, 0, 0)
        );
    }
}

// keep: (a) only the explicit census may execute Xmem, and rd must be zero.
#[test]
fn only_census_recognizes_xmem() {
    let backend = SourceTracerBackend::default().with_decode_mode(DecodeMode::DataHoles);
    // Point x7 into the heap and x29 one 256-bit word higher.
    for word in [SWAP, COPY, SWAP | 0x80] {
        let (program, inputs) =
            setup_program(&[0x2397, 0x1003_8393, 0x0203_8e93, word, JOLT_SUCCESS_WORD]);
        let missing = |err| {
            matches!(err, SourceExecutionError::Source(
            SourceTraceError::PcOutsideProgram { pc }) if pc == ENTRY + 12)
        };
        assert!(backend.trace(&program, inputs.clone()).is_err_and(missing));
        let result = backend.xmem_census(&program, inputs);
        if word & 0x80 == 0 {
            let output = result.unwrap();
            assert_eq!(output.dimensions.trace_length, 4);
            assert_eq!(output.trace.swaps, usize::from(word == SWAP));
            assert_eq!(output.trace.copies, usize::from(word == COPY));
        } else {
            assert!(result.is_err_and(missing));
        }
    }
}
