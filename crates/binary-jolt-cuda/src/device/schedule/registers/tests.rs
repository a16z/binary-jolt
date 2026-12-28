use jolt_field::F128;

use super::{ReadSizes, ValueSizes, MAX_CYCLE_BITS};

// keep: (c) the banks take at most 12 bytes a cycle for the read check and 18 for the value
// evaluation at every admitted `log T`, and exactly that once a fused round needs them
#[test]
fn banks_fit_the_budget() {
    for log_t in 1..=MAX_CYCLE_BITS {
        let (read, value) = (ReadSizes::new(log_t, 6), ValueSizes::new(log_t, 6));
        let cycles = 1usize << log_t;
        let bytes = |fields: usize| fields * size_of::<F128>();
        let (read_bytes, value_bytes) =
            (bytes(2 * (read.a + read.b)), bytes(3 * (value.a + value.b)));
        assert!(
            read_bytes <= 12 * cycles,
            "log_t {log_t}: read {read_bytes}"
        );
        assert!(
            value_bytes <= 18 * cycles,
            "log_t {log_t}: value {value_bytes}"
        );
        assert_eq!(read_bytes == 12 * cycles, log_t > 3, "log_t {log_t}");
        assert_eq!(value_bytes == 18 * cycles, log_t > 3, "log_t {log_t}");
    }
}
