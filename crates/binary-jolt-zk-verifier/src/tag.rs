use binary_jolt_verifier::transcript::{PaddedBytes, Payload};
use binary_jolt_zk_common::domain;

/// `Tag(x) = P(D(x))`: the label `D(x)` framed by the transcript's
/// padded-bytes encoding, which keeps the one padding rule.
#[expect(
    clippy::expect_used,
    reason = "a label's own length is its maximum, and a label of a few bytes cannot overflow the padded length"
)]
pub fn tag(suffix: &str) -> Vec<u8> {
    let label = domain(suffix);
    let framed = PaddedBytes::new(&label, label.len() as u64).expect("a label fits its own length");
    encoded(&framed)
}

fn encoded(payload: &impl Payload) -> Vec<u8> {
    payload.encode().as_ref().to_vec()
}

#[cfg(test)]
mod tests {
    use super::tag;

    // keep: (d) every ZK label and stream preimage starts from this framing.
    #[test]
    fn tag_frames_the_label_with_its_length_and_fill() {
        let mut expected = 22u64.to_le_bytes().to_vec();
        expected.extend_from_slice(b"binary-jolt/zk/seed/v1\0\0");
        assert_eq!(tag("seed"), expected);
    }
}
