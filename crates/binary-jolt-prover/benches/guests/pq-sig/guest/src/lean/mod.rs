//! The tweakable hash of leanXMSS and leanSPHINCS, `Th(P, A, x) = Trunc_20(Keccak-256(P | A | x))`.
//!
//! The verifiers in [`xmss`] and [`sphincs`] call one hashing layer through [`layer::Th`]: with `projected-calls`
//! the proposed epoch 2 calls (`calls.rs`), otherwise `KeccakF` and `KeccakFXor` alone (`native.rs`).
//!
//! The guest reads signatures in lane form ([`lane_form`] on the host): a chain value or secret in three words, bytes
//! 0 to 20 and zero; a 4-byte field in one word; an authentication path node with `projected-calls` in node form,
//! bytes 0 to 4 in the low half of a word and bytes 4 to 20 in two words, where the calls copy it whole, and otherwise
//! as a value. A [`Value`]'s third word holds only its last four bytes: [`value`]
//! and [`read`] clear the bytes above them, and every hash output is cut the same way.

pub mod sphincs;
pub mod xmss;

#[cfg(feature = "projected-calls")]
mod calls;
#[cfg(feature = "projected-calls")]
use calls as layer;
#[cfg(not(feature = "projected-calls"))]
mod native;
#[cfg(not(feature = "projected-calls"))]
use native as layer;

use crate::keccak::Input;
#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;

/// A 20-byte value as lanes, little endian: lane 2 holds bytes 16 to 19 in its low 32 bits, and zero above.
pub type Value = [u64; 3];

const TAIL: u64 = 0xFFFF_FFFF;

/// The value whose bytes are the first 20 of `lanes`.
#[inline(always)]
pub fn cut(lanes: [u64; 3]) -> Value {
    [lanes[0], lanes[1], lanes[2] & TAIL]
}

/// The 20 bytes at byte `at` of the claims.
#[inline(always)]
pub fn read(input: &Input<'_>, at: usize) -> Value {
    cut(input.lanes::<3>(at))
}

/// The value at word `at` of a signature in lane form.
#[inline(always)]
pub fn value<const S: usize>(sig: &[u64; S], at: usize) -> Value {
    cut([sig[at], sig[at + 1], sig[at + 2]])
}

/// Whether two values are equal. Comparing the arrays with `==` calls a byte-wise `memcmp`.
#[inline(always)]
pub fn same(a: &Value, b: &Value) -> bool {
    (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) == 0
}

/// Packs three values (`a | b | c`, 60 bytes) into lanes `0..7` and the low 32 bits of lane 7.
#[inline(always)]
pub fn pack_three(a: &Value, b: &Value, c: &Value) -> [u64; 8] {
    [
        a[0],
        a[1],
        a[2] | b[0] << 32,
        b[0] >> 32 | b[1] << 32,
        b[1] >> 32 | b[2] << 32,
        c[0],
        c[1],
        c[2],
    ]
}

/// Reads an 8-byte little-endian lane from a constant byte slice at `at`.
pub const fn const_lane(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ])
}

/// Reads a 4-byte little-endian integer from a constant byte slice at `at`.
pub const fn const_u32(bytes: &[u8], at: usize) -> u64 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as u64
}

/// The sum of a word's 16 nibbles.
#[inline(always)]
pub fn nibble_sum(word: u64) -> u32 {
    const LOW: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const BYTES: u64 = 0x0101_0101_0101_0101;
    (((word & LOW) + ((word >> 4) & LOW)).wrapping_mul(BYTES) >> 56) as u32
}

/// The fields of an address that a verifier sets: the layer, the tree and the keypair.
#[derive(Clone, Copy)]
pub struct Adrs {
    pub layer: u8,
    pub tree: u64,
    pub keypair: u32,
}

/// A scheme's address types for one-time signatures: chain steps, the chain ends' hash and tree nodes.
#[derive(Clone, Copy)]
pub struct Types {
    pub chain: u8,
    pub pk: u8,
    pub tree: u8,
}

/// Blocks and words of a `T` buffer of `count` values.
const fn t_blocks(count: usize) -> usize {
    (42 + 20 * count + 1).div_ceil(136)
}
const fn t_words(count: usize) -> usize {
    1 + 17 * t_blocks(count)
}

/// One signature field in lane form: `Lanes(width)` in `width.div_ceil(8)` words, or a 20-byte path node in node
/// form.
#[cfg(not(target_os = "none"))]
#[derive(Clone, Copy)]
pub enum Field {
    Lanes(usize),
    Node,
}

/// A signature's lane form: each field in turn, little endian.
#[cfg(not(target_os = "none"))]
pub fn lane_form(bytes: &[u8], fields: impl IntoIterator<Item = Field>) -> Vec<u64> {
    let word = |chunk: &[u8]| {
        let mut lane = [0; 8];
        lane[..chunk.len()].copy_from_slice(chunk);
        u64::from_le_bytes(lane)
    };
    let mut words = Vec::new();
    let mut at = 0;
    for field in fields {
        match field {
            Field::Lanes(width) => {
                words.extend(bytes[at..at + width].chunks(8).map(word));
                at += width;
            }
            #[cfg(not(feature = "projected-calls"))]
            Field::Node => {
                words.extend(bytes[at..at + 20].chunks(8).map(word));
                at += 20;
            }
            #[cfg(feature = "projected-calls")]
            Field::Node => {
                words.extend(
                    [
                        &bytes[at..at + 4],
                        &bytes[at + 4..at + 12],
                        &bytes[at + 12..at + 20],
                    ]
                    .map(word),
                );
                at += 20;
            }
        }
    }
    assert_eq!(at, bytes.len());
    words
}
