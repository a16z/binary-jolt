use binary_jolt_verifier::transcript::{absorb, PaddedBytes, Payload, SessionTranscript};
use binary_jolt_zk_common::{domain, F128};

/// `Tag(x) = P(D(x))`: the label `D(x)` framed by the transcript's
/// padded-bytes encoding, which keeps the one padding rule.
pub fn tag(suffix: &str) -> Vec<u8> {
    framed(suffix, |label| encoded(label))
}

/// Absorbs `Tag(x)`.
pub(crate) fn absorb_tag<T: SessionTranscript>(transcript: &mut T, suffix: &str) {
    framed(suffix, |label| absorb(transcript, label));
}

/// Absorbs `New(stage-send, V)`: the label `L(D(stage-send))`, then `F2(v)`
/// for each element. An empty vector absorbs nothing.
pub(crate) fn absorb_send<T: SessionTranscript>(transcript: &mut T, values: &[F128]) {
    if values.is_empty() {
        return;
    }
    transcript.append(&1u64);
    absorb_tag(transcript, "stage-send");
    for value in values {
        transcript.append(&2u64);
        transcript.append(value);
    }
}

#[expect(
    clippy::expect_used,
    reason = "a label's own length is its maximum, and a label of a few bytes cannot overflow the padded length"
)]
fn framed<R>(suffix: &str, apply: impl FnOnce(&PaddedBytes<'_>) -> R) -> R {
    let label = domain(suffix);
    apply(&PaddedBytes::new(&label, label.len() as u64).expect("a label fits its own length"))
}

fn encoded(payload: &impl Payload) -> Vec<u8> {
    payload.encode().as_ref().to_vec()
}

#[cfg(test)]
mod tests {
    use binary_jolt_verifier::transcript::{recorded_fixture, BinaryJoltTranscript};
    use binary_jolt_zk_common::F128;

    use super::{absorb_send, tag};
    use crate::residual::draw;

    // keep: (d) every ZK label and stream preimage starts from this framing.
    #[test]
    fn tag_frames_the_label_with_its_length_and_fill() {
        let mut expected = 22u64.to_le_bytes().to_vec();
        expected.extend_from_slice(b"binary-jolt/zk/seed/v1\0\0");
        assert_eq!(tag("seed"), expected);
    }

    // keep: (d) the formats spec's probe of the S2 binary residual endpoint,
    // with an empty send before it that absorbs nothing.
    #[test]
    #[expect(clippy::unwrap_used, reason = "a panic is how a test fails")]
    fn endpoint_send_matches_the_fixture() {
        let mut tape = recorded_fixture(b"residual");
        absorb_send(&mut tape, &[]);
        absorb_send(&mut tape, &[1, 2, 3].map(F128::from_raw));
        let frame: [u8; 120] = tape.absorbed().concat().try_into().unwrap();
        let id: [u8; 32] = std::array::from_fn(|i| i as u8);
        let next = draw(&mut BinaryJoltTranscript::new(&id.into(), &frame)).unwrap();
        let want = hex::decode("41828d350d56f2f782d2d5ce34bc042e").unwrap();
        assert_eq!(
            next,
            F128::from_raw(u128::from_le_bytes(want.try_into().unwrap()))
        );
    }
}
