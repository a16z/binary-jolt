//! The labels of the prover's seed streams. The session roles and the side and
//! object codes of private trees are the verifier's ([`Role`](crate::Role)).

/// The suffix of the seed's own label `Tag(seed)`.
pub const SEED_LABEL: &str = "seed";

/// A labelled stream of the prover's seed. Its suffix ends the stream
/// preimage, so two streams never share a preimage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    ProofNonce,
    BinarySend,
    Intermediate,
    BinaryMask,
    CoverA,
    CoverB,
    TargetPad,
    IntegerPad,
    StateSalt,
    Bridge,
    OpeningMask,
    BoundaryMaskCut,
    SampleMask,
    LaneSeed,
    BaseMask,
}

impl Stream {
    /// Every stream, in declaration order.
    pub const ALL: [Self; 15] = [
        Self::ProofNonce,
        Self::BinarySend,
        Self::Intermediate,
        Self::BinaryMask,
        Self::CoverA,
        Self::CoverB,
        Self::TargetPad,
        Self::IntegerPad,
        Self::StateSalt,
        Self::Bridge,
        Self::OpeningMask,
        Self::BoundaryMaskCut,
        Self::SampleMask,
        Self::LaneSeed,
        Self::BaseMask,
    ];

    pub const fn suffix(self) -> &'static str {
        match self {
            Self::ProofNonce => "proof-nonce",
            Self::BinarySend => "binary-send",
            Self::Intermediate => "intermediate",
            Self::BinaryMask => "binary-mask",
            Self::CoverA => "cover-a",
            Self::CoverB => "cover-b",
            Self::TargetPad => "target-pad",
            Self::IntegerPad => "integer-pad",
            Self::StateSalt => "state-salt",
            Self::Bridge => "bridge",
            Self::OpeningMask => "opening-mask",
            Self::BoundaryMaskCut => "boundary-mask-cut",
            Self::SampleMask => "sample-mask",
            Self::LaneSeed => "lane-seed",
            Self::BaseMask => "base-mask",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Stream;
    use crate::{domain, Object, Role, Side};

    // keep: (d) the role, side and object words are pinned by the formats spec and enter every stream and leaf preimage.
    #[test]
    fn codes_match_the_registry() {
        let roles = [
            (Role::Single, 0, "transcript"),
            (Role::First, 1, "first"),
            (Role::Middle, 2, "middle"),
            (Role::Last, 3, "last"),
            (Role::LastNode, 4, "last-node"),
            (Role::StaticKey, 5, "static-key"),
            (Role::AdviceCommit, 6, "advice-commit"),
            (Role::Boundary, 7, "boundary"),
            (Role::CutCommit, 8, "cut-commit"),
            (Role::CutEquality, 9, "cut-equality"),
        ];
        for (role, code, suffix) in roles {
            assert_eq!((role.code(), role.suffix()), (code, suffix));
        }
        assert_eq!([Side::Outgoing.code(), Side::Incoming.code()], [1, 2]);
        let objects = [
            Object::Ram,
            Object::State,
            Object::Trace,
            Object::Advice,
            Object::Auxiliary,
            Object::Certificate,
            Object::Join,
            Object::OpeningMask,
        ];
        assert_eq!(objects.map(Object::code), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(domain("seed"), b"binary-jolt/zk/seed/v1");
        let streams = [
            "proof-nonce",
            "binary-send",
            "intermediate",
            "binary-mask",
            "cover-a",
            "cover-b",
            "target-pad",
            "integer-pad",
            "state-salt",
            "bridge",
            "opening-mask",
            "boundary-mask-cut",
            "sample-mask",
            "lane-seed",
            "base-mask",
        ];
        for (position, (stream, suffix)) in Stream::ALL.into_iter().zip(streams).enumerate() {
            assert_eq!((stream as usize, stream.suffix()), (position, suffix));
        }
    }
}
