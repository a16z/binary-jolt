//! SHRINCS verification (BIP-363 version 0.2.0) with an empty context and 32-byte messages, on the SLH-DSA-SHA2
//! category 1 hashes. A stateless signature is SLH-DSA with `h = 45`, `d = 5`, `a = 13` and `k = 10` over
//! `sf_root ‖ message` ([`ShrincsSl`]). A stateful signature is a WOTS+C leaf of the FXMSS tree: `H_msg_sf`, the
//! grinding hash `H_grind`, 32 chains to 15, `T_sf`, and the path to `sf_root`.
//!
//! Public input holds a little-endian `u64` count `c`, `c` claims `PK ‖ message` of 80 bytes, and [`crate::END`].
//! Advice holds the signatures in word form ([`word_form`]) in claim order, and [`crate::END`]. [`verify_batch`]
//! returns Keccak-256 of the count and claims if every signature verifies.

#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::mem::MaybeUninit;

use super::{N16, SHA256_IV, adrs, pad};
use crate::buf::Buf;
use crate::calls::{call_a_b_d, call_a_d};
use crate::keccak::{Input, keccak256_prefix};
use crate::lean::nibble_sum;
use crate::slh::verify::{Buffers, Hashes, Params, T_K_WORDS, T_LEN_WORDS, Work, verify};

/// SHRINCS's stateless component.
pub struct ShrincsSl;

impl Params for ShrincsSl {
    type Hashes = N16;
    const H: usize = 45;
    const D: usize = 5;
    const A: usize = 13;
    const K: usize = 10;
    const MSG: usize = 48;
}

const CLAIM_WORDS: usize = 10;
const SL_WORDS: usize = ShrincsSl::SIGNATURE / 8;
const STATELESS: u64 = 255;
const CHAINS: usize = 32;
const SUM: u32 = 240;
const WOTS_C_HASH: u64 = 16;
const WOTS_C_PK: u64 = 17;
const FXMSS_TREE: u64 = 18;
const WOTS_C_GRIND: u64 = 22;
/// Blocks of `T_sf` after the seed block, and the words of its buffer.
const T_BLOCKS: usize = (22 + 16 * CHAINS + 9).div_ceil(64);
const T_WORDS: usize = (2 + 64 * T_BLOCKS).div_ceil(8);

/// Words of a stateful signature's word form after word 0, for `depth` path nodes.
const fn stateful_words(depth: usize) -> usize {
    2 + 2 * CHAINS + 2 * depth
}

/// The signature `sig` in the word form of the advice, or `None` if its length does not match its indicator byte,
/// which the specification rejects. Word 0 holds the indicator byte, and for a stateful signature the two counter
/// bytes, a zero byte and the leaf index as four big-endian bytes. The words after it hold the rest of the
/// signature, for a stateful one without the index and counter: `R`, the chain values and the path.
#[cfg(not(target_os = "none"))]
pub fn word_form(sig: &[u8]) -> Option<Vec<u64>> {
    let words = |bytes: &[u8]| {
        bytes
            .chunks(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default()))
            .collect::<Vec<_>>()
    };
    let (&indicator, rest) = sig.split_first()?;
    if u64::from(indicator) == STATELESS {
        return (rest.len() == ShrincsSl::SIGNATURE)
            .then(|| [&[STATELESS][..], &words(rest)].concat());
    }
    let depth = 255 - usize::from(indicator);
    let index_len = depth.min(32).div_ceil(8);
    if rest.len() != index_len + 2 + 8 * stateful_words(depth) {
        return None;
    }
    let (r, rest) = rest.split_at(16);
    let (index, rest) = rest.split_at(index_len);
    let (counter, rest) = rest.split_at(2);
    let mut head = [indicator, counter[0], counter[1], 0, 0, 0, 0, 0];
    head[8 - index_len..].copy_from_slice(index);
    Some([&[u64::from_le_bytes(head)][..], &words(r), &words(rest)].concat())
}

/// The stateful path's buffers beside those of [`Work`]. `tail` holds the second block of `H_msg_sf`'s inner hash
/// from byte 5, and `grind` the second block of `H_grind` from byte 6, so the message and the digest are word aligned
/// and the eight zero bytes after the digest are word 6.
struct Extra {
    inner: [u64; 8],
    tail: [u64; 9],
    outer: [u64; 8],
    outer_tail: [u64; 8],
    state: [u64; 4],
    grind: [u64; 9],
    digits: [u64; 2],
    t_sf: [u64; T_WORDS],
}

struct Stateful<'a> {
    inner: Buf,
    tail: Buf,
    outer: Buf,
    outer_tail: Buf,
    state: Buf,
    grind: Buf,
    digits: Buf,
    t_sf: Buf,
    storage: PhantomData<&'a mut Extra>,
}

/// Writes SHA-256 padding into the block that starts at byte `at` of `buf`: `0x80` after `used` bytes, zeros, and
/// the message length of `bits` bits.
fn pad_block(buf: Buf, at: usize, used: usize, bits: u64) {
    buf.put_byte(at + used, 0x80);
    for b in at + used + 1..at + 56 {
        buf.put_byte(b, 0);
    }
    for k in 0..8 {
        buf.put_byte(at + 63 - k, (bits >> (8 * k)) as u8);
    }
}

impl<'a> Stateful<'a> {
    /// Places the buffers in `extra` and writes their padding.
    fn new(extra: &'a mut MaybeUninit<Extra>) -> Self {
        let base = extra.as_mut_ptr();
        macro_rules! buf {
            ($($field:ident),*) => {
                Self {
                    // SAFETY: fields of `extra`, which the buffers borrow for their lifetime.
                    $($field: Buf::of(unsafe { &raw mut (*base).$field }),)*
                    storage: PhantomData,
                }
            };
        }
        let s = buf!(inner, tail, outer, outer_tail, state, grind, digits, t_sf);
        s.tail.put(8, 0);
        s.grind.put(8, 0);
        pad_block(s.tail, 5, 43, 8 * 107);
        pad_block(s.outer_tail, 0, 9, 8 * 73);
        pad_block(s.grind, 6, 52, 8 * 116);
        s.grind.put(6, 0);
        pad(s.t_sf, 24 + 16 * CHAINS, T_BLOCKS, 64);
        s
    }

    /// Whether the stateful signature with word 0 `head` and the words `sig` after it signs the claim.
    fn verify(&self, w: &Work, claim: &[u64], head: u64, sig: *const u64) -> bool {
        let height = head & 0xFF;
        let depth = 255 - height;
        let index = u64::from(((head >> 32) as u32).swap_bytes());
        if depth < 32 && index >> depth != 0 {
            return false;
        }
        let pk = claim.as_ptr();
        N16::seed(w, pk);
        self.digest(claim, head, sig);
        // The software `F` keeps the seed midstate in native word order, and the derive call wants it big endian.
        #[cfg(feature = "projected-calls")]
        let mid = w.mid256.at(0);
        #[cfg(not(feature = "projected-calls"))]
        let mid = {
            // SAFETY: the seed buffer holds its padded block, and the state buffer four words.
            unsafe {
                call_a_b_d!(
                    sha256_derive_0_4,
                    SHA256_IV.as_ptr(),
                    w.seed.at(0),
                    self.state.at(0)
                )
            };
            self.state.at(0)
        };
        self.grind.put(0, height << 48);
        self.grind.put(1, (head >> 32) << 24 | WOTS_C_GRIND << 56);
        self.grind.put_byte(56, (head >> 8) as u8);
        self.grind.put_byte(57, (head >> 16) as u8);
        // SAFETY: the midstate has four words, the grinding buffer's nine words are written, and the digits take two.
        unsafe { call_a_b_d!(sha256_derive_6_2, mid, self.grind.at(0), self.digits.at(0)) };
        if nibble_sum(self.digits.word(0)) + nibble_sum(self.digits.word(1)) != SUM {
            return false;
        }
        self.chains(w, height as u32, index, sig.wrapping_add(2));
        let left = w.h.at(N16::VALUES);
        N16::t_hash(
            w,
            self.t_sf,
            T_BLOCKS,
            left.wrapping_add(2 * (index & 1) as usize),
        );
        fold(w, height, depth, index, sig.wrapping_add(stateful_words(0)));
        w.node.word(0) == claim[4] && w.node.word(1) == claim[5]
    }

    /// `H_msg_sf(R, PK.seed, sf_root, leaf_height, leaf_index, 0x00 ‖ 0x00 ‖ sl_root ‖ message)` into words 2 to 5 of
    /// the `H_grind` buffer.
    #[inline(never)]
    fn digest(&self, claim: &[u64], head: u64, r: *const u64) {
        let pk = claim.as_ptr();
        let leaf = head & 0xFF | (head >> 32 & 0xFF_FFFF) << 40;
        N16::copy(r, self.inner.at(0));
        N16::copy(pk, self.inner.at(2));
        N16::copy(pk.wrapping_add(4), self.inner.at(4));
        self.inner.put(6, leaf);
        self.inner.put(7, head >> 56 | claim[2] << 24);
        N16::copy(pk.wrapping_add(2), self.tail.at(0));
        // SAFETY: the claim has ten words, and each block that a derive reads is written in full before it, in
        // buffers of the calls' widths.
        unsafe {
            call_a_d!(copy_4, pk.wrapping_add(6), self.tail.at(2));
            call_a_b_d!(
                sha256_derive_0_4,
                SHA256_IV.as_ptr(),
                self.inner.at(0),
                self.state.at(0)
            );
            N16::copy(r, self.outer.at(0));
            N16::copy(pk, self.outer.at(2));
            call_a_b_d!(
                sha256_derive_5_4,
                self.state.at(0),
                self.tail.at(0),
                self.outer.at(4)
            );
            self.outer_tail.put(0, leaf);
            self.outer_tail.put_byte(8, (head >> 56) as u8);
            call_a_b_d!(
                sha256_derive_0_4,
                SHA256_IV.as_ptr(),
                self.outer.at(0),
                self.state.at(0)
            );
            call_a_b_d!(
                sha256_derive_0_4,
                self.state.at(0),
                self.outer_tail.at(0),
                self.grind.at(2)
            );
        }
    }

    /// The chains at `chains` from the digits to 15, their ends into the `T_sf` buffer.
    #[inline(never)]
    fn chains(&self, w: &Work, height: u32, index: u64, chains: *const u64) {
        adrs(w.f, height, index, WOTS_C_HASH, 0);
        adrs(self.t_sf, height, index, WOTS_C_PK, 0);
        let digits = [self.digits.word(0), self.digits.word(1), 0, 0, 0];
        let ends = self.t_sf.at(N16::VALUES);
        N16::chains(N16::mid_f(w), w.f, chains, ends, CHAINS, &digits);
    }
}

/// The FXMSS root over `depth` levels into the node buffer, from the leaf node in the `H` buffer's slot for bit 0
/// of `index`, with the siblings from `path`. The parent at level `l` has height `height + l + 1` and index
/// `index >> (l + 1)`, which fits in the address's last four index bytes.
#[inline(never)]
fn fold(w: &Work, height: u64, depth: u64, index: u64, path: *const u64) {
    let (mid, left) = (N16::mid_f(w), w.h.at(N16::VALUES));
    adrs(w.h, 0, 0, FXMSS_TREE, 0);
    let mut node = index;
    for level in 0..depth {
        N16::copy(
            path.wrapping_add(2 * level as usize),
            left.wrapping_add(2 * (1 - (node & 1)) as usize),
        );
        let parent = node >> 1;
        w.h.put_byte(2, (height + level + 1) as u8);
        for (byte, shift) in [(7, 24), (8, 16), (9, 8), (10, 0)] {
            w.h.put_byte(byte, (parent >> shift) as u8);
        }
        let out = if level + 1 == depth {
            w.node.at(0)
        } else {
            left.wrapping_add(2 * (parent & 1) as usize)
        };
        N16::f(mid, w.h.at(0), out);
        node = parent;
    }
}

/// Batch verification; see [`self`] for the framing.
pub fn verify_batch(claims: &Input<'_>, advice: &Input<'_>) -> Option<[u8; 32]> {
    const {
        assert!(ShrincsSl::LEN_BLOCKS * 8 < T_LEN_WORDS && ShrincsSl::K_BLOCKS * 8 < T_K_WORDS);
        assert!(ShrincsSl::H_PRIME <= 9 && ShrincsSl::FORS_LEAF_BYTES <= 3 && ShrincsSl::M <= 64);
        assert!(ShrincsSl::SIGNATURE.is_multiple_of(8));
    }
    if claims.len() < 8 {
        return None;
    }
    let count = usize::try_from(claims.lane(0)).ok()?;
    let claims_end = count.checked_mul(8 * CLAIM_WORDS)?.checked_add(8)?;
    crate::check_end(claims, claims_end / 8)?;
    let mut buffers = MaybeUninit::<Buffers>::uninit();
    let mut extra = MaybeUninit::uninit();
    let w = Work::new::<ShrincsSl>(&mut buffers);
    let s = Stateful::new(&mut extra);
    let mut at = 0;
    for k in 0..count {
        let claim = claims.words(1 + CLAIM_WORDS * k, CLAIM_WORDS)?;
        let head = advice.words(at, 1)?[0];
        let stateless = head & 0xFF == STATELESS;
        let words = if stateless {
            SL_WORDS
        } else {
            stateful_words(255 - (head & 0xFF) as usize)
        };
        let sig = advice.words(at + 1, words)?.as_ptr();
        let valid = if stateless {
            verify::<ShrincsSl>(&w, &claim[..4], claim[4..].as_ptr(), sig)
        } else {
            s.verify(&w, claim, head, sig)
        };
        if !valid {
            return None;
        }
        at += 1 + words;
    }
    crate::check_end(advice, at)?;
    Some(keccak256_prefix(claims, claims_end))
}
