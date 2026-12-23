//! The prover's secret seed and its labelled SHAKE256 streams. Every random
//! value of a ZK proof is the first bytes of SHAKE256 on
//! `Tag(seed) || seed || R || W(role,index,side,object,lane,level,event,slot) || Tag(stream)`,
//! so a proof is a function of its inputs and its seed.

mod session;
#[cfg(test)]
mod tests;

use binary_jolt_verifier::admission::descriptor::DescriptorDigest;
use binary_jolt_verifier::transcript::PaddedBytes;
use binary_jolt_zk_common::{domain, Object, Role, Side, Stream, SEED_LABEL};
use jolt_field::F128;
use jolt_transcript::Encoding;
use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::Shake256;
use std::num::NonZeroU64;
use std::ops::Range;
use thiserror::Error;
use zeroize::Zeroize;

pub use session::{CommitmentOrdinal, Event, EventOrdinal, Session, TreeLevel, BRIDGE_CELLS};

/// The 32 secret bytes behind every random value of one proving invocation.
///
/// The caller supplies the bytes, and they must be fresh and uniform for
/// every proving invocation; a flat invocation covers its whole package.
/// Reusing a seed across invocations reuses every pad and mask. The bytes
/// never go on the wire. The type is not printable, comparable, copyable,
/// cloneable or serializable, and it clears its bytes when dropped.
///
/// ```compile_fail,E0599
/// let seed = binary_jolt_zk_prover::Seed::new([0; 32]);
/// let _copy = seed.clone();
/// ```
///
/// ```compile_fail,E0277
/// let seed = binary_jolt_zk_prover::Seed::new([0; 32]);
/// let _text = format!("{:?}", seed);
/// ```
///
/// ```compile_fail,E0369
/// let seed = binary_jolt_zk_prover::Seed::new([0; 32]);
/// let _same = seed == seed;
/// ```
pub struct Seed([u8; 32]);

impl Seed {
    pub fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl Drop for Seed {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

/// A secret 32-byte salt of one cut's state hash, shared by its two sides.
/// Like [`Seed`], it is not printable or cloneable and clears itself on drop.
pub struct StateSalt([u8; 32]);

impl StateSalt {
    pub fn bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl Drop for StateSalt {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

/// A request that would allocate a stream tuple the formats spec does not
/// define, or allocate one twice.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum StreamError {
    #[error("a boundary session takes its side and object from `Streams::boundary`")]
    BoundaryRole,
    #[error("{0:?} sessions are numbered by a positive cut index")]
    ZeroCut(Role),
    #[error("event {event} does not follow event {previous} of this session")]
    EventOrder { event: u64, previous: u64 },
    #[error("only a cut equality session draws sends for a side and object")]
    EqualityOnly,
    #[error("a cut equality session draws each send for a side and object")]
    EqualityNeedsObject,
    #[error("only a tree created in a boundary session has a second boundary mask")]
    NotBoundary,
}

/// The selector words `W(role,index,side,object,lane,level,event,slot)` of one
/// stream element.
#[derive(Clone, Copy, Default)]
struct Words {
    role: u64,
    index: u64,
    side: u64,
    object: u64,
    lane: u64,
    level: u64,
    event: u64,
    slot: u64,
}

impl Words {
    fn session(role: Role, index: u64) -> Self {
        Self {
            role: role.code(),
            index,
            ..Self::default()
        }
    }

    fn encode(&self) -> [u8; 64] {
        let words = [
            self.role,
            self.index,
            self.side,
            self.object,
            self.lane,
            self.level,
            self.event,
            self.slot,
        ];
        let mut bytes = [0; 64];
        for (chunk, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            *chunk = word.to_le_bytes();
        }
        bytes
    }
}

/// The seed and registration digest of one proving invocation, which every
/// stream binds. It takes the seed by value, so one invocation owns it.
pub struct Streams {
    seed: Seed,
    registration: DescriptorDigest,
}

impl Streams {
    pub fn new(seed: Seed, registration: DescriptorDigest) -> Self {
        Self { seed, registration }
    }

    /// A session other than a boundary session. A cut commitment or cut
    /// equality session takes its positive cut index; any other session its
    /// zero-based chunk index, or zero.
    pub fn session(&self, role: Role, index: u64) -> Result<Session<'_>, StreamError> {
        if role == Role::Boundary {
            return Err(StreamError::BoundaryRole);
        }
        if role.indexes_cuts() && index == 0 {
            return Err(StreamError::ZeroCut(role));
        }
        Ok(Session::new(self, Words::session(role, index), role))
    }

    /// The commitment session of one boundary object of cut `cut`.
    pub fn boundary(&self, cut: NonZeroU64, side: Side, object: Object) -> Session<'_> {
        let words = Words {
            side: side.code(),
            object: object.code(),
            ..Words::session(Role::Boundary, cut.get())
        };
        Session::new(self, words, Role::Boundary)
    }

    /// The salt of the state hash of cut `cut`.
    pub fn state_salt(&self, cut: NonZeroU64) -> StateSalt {
        let words = Words {
            object: Object::State.code(),
            ..Words::session(Role::Boundary, cut.get())
        };
        let mut salt = StateSalt([0; 32]);
        self.fill(Stream::StateSalt, &words, &mut salt.0);
        salt
    }

    /// Writes the first `out.len()` bytes of the stream element `words`.
    fn fill(&self, stream: Stream, words: &Words, out: &mut [u8]) {
        let mut shake = Shake256::default();
        shake.update(&tag(SEED_LABEL));
        shake.update(&self.seed.0);
        shake.update(&self.registration.0);
        shake.update(&words.encode());
        shake.update(&tag(stream.suffix()));
        shake.finalize_xof().read(out);
    }

    fn field(&self, stream: Stream, words: Words) -> F128 {
        let mut bytes = [0; 16];
        self.fill(stream, &words, &mut bytes);
        F128::from_raw(u128::from_le_bytes(bytes))
    }

    fn fields(&self, stream: Stream, words: Words, slots: Range<u64>) -> Vec<F128> {
        slots
            .map(|slot| self.field(stream, Words { slot, ..words }))
            .collect()
    }

    /// A pad of `width` bits, low bits first, with the unused high bits of
    /// the last byte cleared.
    fn bits(&self, stream: Stream, words: Words, width: u32) -> Vec<u8> {
        let mut bytes = vec![0; width.div_ceil(8) as usize];
        self.fill(stream, &words, &mut bytes);
        if let (Some(last), partial @ 1..) = (bytes.last_mut(), width % 8) {
            *last &= (1 << partial) - 1;
        }
        bytes
    }
}

/// `Tag(x) = P(D(x))`, with the transcript's padded-bytes encoding.
#[expect(
    clippy::expect_used,
    reason = "a label's own length is its maximum, and a label of a few bytes cannot overflow the padded length"
)]
fn tag(suffix: &str) -> Vec<u8> {
    let label = domain(suffix);
    let framed = PaddedBytes::new(&label, label.len() as u64)
        .expect("a label fits its own length")
        .encode()
        .as_ref()
        .to_vec();
    framed
}
