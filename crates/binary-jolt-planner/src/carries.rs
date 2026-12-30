//! The carry of each private trace row: the ZK verifier's counting pass at the row's
//! largest admitted shape (`specs/zk-whir.md`, "Carry"), which the `count_carries`
//! example of `binary-jolt-zk-tests` writes to `data/zk-carries.json`.

use std::sync::LazyLock;

use binary_jolt_verifier::whir::lanes::CarryMode;
use serde_json::Value;

static CARRIES: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/zk-carries.json")).unwrap_or(Value::Null)
});

/// The carry of the private trace rows of `mode` and Xkeccak flag `keccak` at
/// `log T = t`, or `None` when the count admits no front at `t`.
pub fn private_trace_carry(t: u32, mode: CarryMode, keccak: bool) -> Option<u64> {
    let rows = CARRIES.get(key(mode, keccak))?.as_array()?;
    rows.iter()
        .find_map(|row| match row.as_array()?.as_slice() {
            [exponent, carry] if exponent.as_u64() == Some(u64::from(t)) => carry.as_u64(),
            _ => None,
        })
}

/// The key of the rows of `mode` and Xkeccak flag `keccak` in `data/zk-carries.json`.
pub fn key(mode: CarryMode, keccak: bool) -> String {
    let suffix = if keccak { " keccak" } else { "" };
    format!("{}{suffix}", mode.name())
}
