#![expect(clippy::unwrap_used, reason = "a panic is how a test fails")]

use super::{EventOrdinal, Seed, StreamError, Streams, Words};
use binary_jolt_verifier::admission::descriptor::DescriptorDigest;
use binary_jolt_zk_common::{Object, Role, Side, Stream};
use jolt_field::F128;
use sha2::{Digest, Sha256};
use std::num::NonZeroU64;

const CUT: NonZeroU64 = NonZeroU64::MIN;

fn streams() -> Streams {
    let seed: [u8; 32] = std::array::from_fn(|i| i as u8);
    Streams::new(Seed::new(seed), DescriptorDigest([0x11; 32]))
}

fn field(hex: &str) -> F128 {
    F128::from_raw(u128::from_le_bytes(
        hex::decode(hex).unwrap().try_into().unwrap(),
    ))
}

/// The sends of a stage tape between the two roots of a lone trace, and the
/// first base mask field of each root.
fn replay(tape: &[bool]) -> (Vec<F128>, [F128; 2]) {
    let streams = streams();
    let mut session = streams.session(Role::Single, 0).unwrap();
    let first = session.standalone(Object::Trace);
    let sends = (0..)
        .zip(tape)
        .filter(|(_, &send)| send)
        .flat_map(|(e, _)| session.event(EventOrdinal::new(e)).unwrap().binary_send(1))
        .collect();
    let second = session.transition(&first);
    (sends, [first.base_mask(0..1)[0], second.base_mask(0..1)[0]])
}

// keep: (d) the formats spec's seed vectors pin the preimage layout, the stream suffixes and the ordinal spaces.
#[test]
fn spec_vectors_reproduce() {
    let streams = streams();
    let nonce = streams.session(Role::Single, 0).unwrap().proof_nonce();
    assert_eq!(hex::encode(nonce), "a2ecd0a0c91e5d21657d76dd61830cef");

    let mut session = streams.session(Role::Single, 0).unwrap();
    let image: Vec<u8> = session
        .standalone(Object::Trace)
        .bridge()
        .iter()
        .flat_map(|cell| cell.to_raw().to_le_bytes())
        .collect();
    assert_eq!(
        hex::encode(Sha256::digest(&image)),
        "3843adb680a66dcc01a858438ef1a5b82ce8cc02eafe07de0821a6a539410ab6"
    );

    let bases = [
        field("32aaa67960e10410ca1d86589bf52e40"),
        field("1567664203c8e73d4752b696ab0931cc"),
    ];
    let skipped = replay(&[false, true, false, false, true]);
    let sends = [
        field("deb709a9f8ee4a5beef88187d28b1f33"),
        field("f317b67e0b4594fb04a8de6c217fa3a0"),
    ];
    assert_eq!(skipped, (sends.to_vec(), bases));
    let (packed, packed_bases) = replay(&[true, true]);
    assert_eq!(packed_bases, bases);
    assert_eq!(packed[1], skipped.0[0]);

    let ram = streams
        .boundary(CUT, Side::Outgoing, Object::Ram)
        .standalone(Object::Ram);
    assert_eq!(
        ram.opening_mask(0, 0..1),
        [field("c977b3747b85b7ce0c4b147430e2a0d2")]
    );
    assert_eq!(
        ram.boundary_mask_cut(0, 0..1).unwrap(),
        [field("d821085f4746b0b5051e1354f0097153")]
    );
}

// keep: (c) a stream element is a function of the seed, R, every selector word and the suffix, and of nothing else.
#[test]
fn every_input_separates_streams() {
    let streams = streams();
    let base = Words::default();
    let draw = |stream, words| streams.field(stream, words);
    assert_eq!(
        draw(Stream::BinarySend, base),
        draw(Stream::BinarySend, base)
    );
    let mut seen = vec![draw(Stream::BinarySend, base)];
    for word in 0..8 {
        let mut encoded = [0u64; 8];
        encoded[word] = 1;
        let [role, index, side, object, lane, level, event, slot] = encoded;
        let words = Words {
            role,
            index,
            side,
            object,
            lane,
            level,
            event,
            slot,
        };
        seen.push(draw(Stream::BinarySend, words));
    }
    let suffixes = [
        Stream::ProofNonce,
        Stream::Intermediate,
        Stream::BinaryMask,
        Stream::CoverA,
        Stream::CoverB,
        Stream::TargetPad,
        Stream::IntegerPad,
        Stream::StateSalt,
        Stream::Bridge,
        Stream::OpeningMask,
        Stream::BoundaryMaskCut,
        Stream::SampleMask,
        Stream::LaneSeed,
        Stream::BaseMask,
    ];
    seen.extend(suffixes.map(|stream| draw(stream, base)));
    let other = Streams::new(Seed::new([1; 32]), DescriptorDigest([0x11; 32]));
    seen.push(other.field(Stream::BinarySend, base));
    let other = Streams::new(Seed::new([0; 32]), DescriptorDigest([0x12; 32]));
    seen.push(other.field(Stream::BinarySend, base));
    for (i, a) in seen.iter().enumerate() {
        assert!(seen[i + 1..].iter().all(|b| a != b), "input {i} collides");
    }
}

// keep: (c) an integer pad keeps its low bits and clears only the unused high bits of its last byte.
#[test]
fn integer_pads_discard_unused_high_bits() {
    let streams = streams();
    let mut raw = [0; 2];
    streams.fill(Stream::IntegerPad, &Words::default(), &mut raw);
    assert_eq!(
        streams.bits(Stream::IntegerPad, Words::default(), 13),
        [raw[0], raw[1] & 0x1f]
    );
    assert_eq!(streams.bits(Stream::IntegerPad, Words::default(), 16), raw);
}

// keep: (e) a tuple the spec does not define, or one allocated twice, is refused.
#[test]
fn misuse_is_refused() {
    let streams = streams();
    assert_eq!(
        streams.session(Role::Boundary, 1).err(),
        Some(StreamError::BoundaryRole)
    );
    let zero = streams.session(Role::CutEquality, 0).err();
    assert_eq!(zero, Some(StreamError::ZeroCut(Role::CutEquality)));
    let mut single = streams.session(Role::Single, 0).unwrap();
    assert!(single.event(EventOrdinal::new(2)).is_ok());
    let repeat = single.event(EventOrdinal::new(2)).err();
    assert_eq!(
        repeat,
        Some(StreamError::EventOrder {
            event: 2,
            previous: 2
        })
    );
    let sided = single
        .equality_event(EventOrdinal::new(3), Side::Incoming, Object::Ram)
        .err();
    assert_eq!(sided, Some(StreamError::EqualityOnly));
    let trace = single.standalone(Object::Trace);
    assert_eq!(
        trace.boundary_mask_cut(0, 0..1).err(),
        Some(StreamError::NotBoundary)
    );
    let mut equality = streams.session(Role::CutEquality, 1).unwrap();
    let bare = equality.event(EventOrdinal::new(0)).err();
    assert_eq!(bare, Some(StreamError::EqualityNeedsObject));
}
