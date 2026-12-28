#![expect(clippy::unwrap_used, reason = "fixed valid port capacities")]
use super::*;

// keep: (a) invalid inputs fail before allocation and writers need more storage than readers.
#[test]
fn port_capacity_and_overflow() {
    let basic = |cycles, bits, initial| {
        RamAllocationPlan::with_ports(cycles, bits, initial, RamPortCounts::default())
    };
    for cycles in [0, 1, 3, usize::MAX] {
        assert!(basic(cycles, 20, 0).is_err());
    }
    assert!(matches!(
        basic(2, 32, 0),
        Err(CudaError::Ram(RamRequestError::AddressBits {
            bits: 32,
            supported: 31
        }))
    ));
    assert!(basic(2, 20, usize::MAX).is_err());
    assert!(matches!(
        basic(2, 1, 3),
        Err(CudaError::Ram(RamRequestError::InitialCount {
            count: 3,
            words: 2
        }))
    ));
    let read_only = RamPortCounts {
        occurrences: 1,
        cycles: 1,
        groups: 1,
        families: 1,
        ..RamPortCounts::default()
    };
    let writer = RamPortCounts {
        writers: 1,
        writer_groups: 1,
        writer_families: 1,
        protected: true,
        ..read_only
    };
    let read_only_bytes = RamAllocationPlan::with_ports(2, 1, 0, read_only)
        .and_then(|plan| plan.bytes())
        .unwrap();
    let writer_bytes = RamAllocationPlan::with_ports(2, 1, 0, writer)
        .and_then(|plan| plan.bytes())
        .unwrap();
    assert!(writer_bytes > read_only_bytes);
    assert!(matches!(
        RamAllocationPlan::with_ports(
            2,
            1,
            0,
            RamPortCounts {
                protected: true,
                ..read_only
            }
        ),
        Err(CudaError::Ram(RamRequestError::PortShape))
    ));
    for (cycles, occurrences) in [(2, (1 << 31) + 1), (1 << 31, 1 << 31)] {
        let counts = RamPortCounts {
            occurrences,
            ..read_only
        };
        assert!(matches!(
            RamAllocationPlan::with_ports(cycles, 1, 0, counts),
            Err(CudaError::Ram(RamRequestError::PortEncoding))
        ));
    }
}
