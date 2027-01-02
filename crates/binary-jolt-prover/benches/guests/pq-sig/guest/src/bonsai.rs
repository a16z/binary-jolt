//! ZPQ-B2SB-160 verification (the Bonsai scheme) on the BLAKE2s and BLAKE2b update calls.
//!
//! The tree hashes are `BLAKE2s(S ‖ 0^44 ‖ ADRS ‖ data)` and `BLAKE2b(S ‖ 0^108 ‖ ADRS ‖ data)` cut to 20 bytes,
//! each from a midstate over its seed block. The address is 22 bytes, so a node starts at byte 22 or 42 of a block
//! and moves by shifts: the update calls leave their output in the state, and no proposed epoch 2 call writes it at
//! another offset. The message hashes `I` and `D` and the digit hash `G` are personalized BLAKE2b and BLAKE2s.
//!
//! The guest verifies 32-byte messages with an empty context. Public input holds a little-endian `u64` count `c`,
//! `c` claims `PK ‖ message` of 72 bytes, and [`crate::END`]. Advice holds the signatures in word form
//! ([`word_form`]) in claim order, and [`crate::END`]. [`verify_batch`] returns Keccak-256 of the count and claims if
//! every signature verifies.

#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::mem::MaybeUninit;

use crate::buf::Buf;
use crate::calls::{BLAKE2B_IV, BLAKE2S_IV, call_a_b, call_a_d};
use crate::keccak::{Input, keccak256_prefix};

pub const PK_BYTES: usize = 40;
pub const SIGNATURE_BYTES: usize = 7812;
const N: usize = 20;
const MESSAGE: usize = 32;
const CLAIM_WORDS: usize = (PK_BYTES + MESSAGE) / 8;
/// Words of a node in the word form: its 20 bytes and 4 that the verifier ignores.
const NODE: usize = 3;
const FORS_HEIGHT: u32 = 10;
const FORS_TREES: usize = 18;
/// Hypertree layer heights, bottom first.
const HEIGHTS: [u32; 3] = [8, 8, 16];
const CHAINS: usize = 53;
const SUM: u32 = 232;
const WOTS: u64 = 0;
const WOTS_PK: u64 = 1;
const TREE: u64 = 2;
const FORS_TREE: u64 = 3;
const FORS_ROOTS: u64 = 4;
const ADRS: u64 = 22;
const SIG_WORDS: usize = NODE
    + FORS_TREES * (1 + FORS_HEIGHT as usize) * NODE
    + HEIGHTS.len() * (1 + CHAINS * NODE)
    + (HEIGHTS[0] + HEIGHTS[1] + HEIGHTS[2]) as usize * NODE;
const ROOT_BLOCKS: usize = (ADRS as usize + N * FORS_TREES).div_ceil(128);
const END_BLOCKS: usize = (ADRS as usize + N * CHAINS).div_ceil(128);

const MESSAGE_PERSON: u64 = u64::from_le_bytes(*b"ZPQMSGv1");
const DIGEST_PERSON: u64 = u64::from_le_bytes(*b"ZPQDGSv1");
const WOTS_PERSON: u64 = u64::from_le_bytes(*b"ZPQWOTv1");

/// The BLAKE2s initial state for an unkeyed 32-byte digest with personalization `person`, as four words.
const fn blake2s_iv(person: u64) -> [u64; 4] {
    let mut h = [0; 4];
    let mut k = 0;
    while k < 4 {
        h[k] = BLAKE2S_IV[2 * k] as u64 | (BLAKE2S_IV[2 * k + 1] as u64) << 32;
        k += 1;
    }
    h[0] ^= 0x0101_0020;
    h[3] ^= person;
    h
}

/// The BLAKE2b initial state for an unkeyed 64-byte digest with personalization `person ‖ 0^8`.
const fn blake2b_iv(person: u64) -> [u64; 8] {
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0040;
    h[6] ^= person;
    h
}

static IV_TREE_S: [u64; 4] = blake2s_iv(0);
static IV_WOTS: [u64; 4] = blake2s_iv(WOTS_PERSON);
static IV_TREE_B: [u64; 8] = blake2b_iv(0);
static IV_MESSAGE: [u64; 8] = blake2b_iv(MESSAGE_PERSON);
static IV_DIGEST: [u64; 8] = blake2b_iv(DIGEST_PERSON);

/// A node: three little-endian words, of which the high half of the third is not part of it.
type Node = [u64; 3];

/// The address `layer (1) ‖ tree (8) ‖ kind (1) ‖ a (4) ‖ b (4) ‖ c (4)`, big endian, as two words and the low six
/// bytes of a third.
#[inline(always)]
fn address(layer: u64, tree: u64, kind: u64, a: u32, b: u32, c: u32) -> Node {
    let tree = tree.swap_bytes();
    let b = u64::from(b.swap_bytes());
    [
        layer | tree << 8,
        tree >> 56 | kind << 8 | u64::from(a.swap_bytes()) << 16 | b << 48,
        b >> 16 | u64::from(c.swap_bytes()) << 16,
    ]
}

/// The `width` bits at bit `at` from the most significant end of the big-endian limbs `limbs`.
#[inline(always)]
fn bits(limbs: &[u64; 4], at: usize, width: u32) -> u32 {
    let (q, s) = (at / 64, (at % 64) as u32);
    let x = limbs[q] << s | (limbs[q + 1] >> 1) >> (63 - s);
    (x >> (64 - width)) as u32
}

/// Words 2 to 5 of a block that holds an address with last word `a2`, then the node `x` from byte 22.
#[inline(always)]
fn put_at_22(buf: Buf, a2: u64, x: Node) {
    buf.put(2, a2 | x[0] << 48);
    buf.put(3, x[0] >> 16 | x[1] << 48);
    buf.put(4, x[1] >> 16 | x[2] << 48);
    buf.put(5, x[2] << 32 >> 48);
}

/// Writes `ADRS ‖ x ‖ y` into the `H` block.
#[inline(always)]
fn h_block(buf: Buf, a: Node, x: Node, y: Node) {
    buf.put(0, a[0]);
    buf.put(1, a[1]);
    buf.put(2, a[2] | x[0] << 48);
    buf.put(3, x[0] >> 16 | x[1] << 48);
    buf.put(4, x[1] >> 16 | x[2] << 48);
    buf.put(5, x[2] << 32 >> 48 | y[0] << 16);
    buf.put(6, y[0] >> 48 | y[1] << 16);
    buf.put(7, y[1] >> 48 | y[2] << 32 >> 16);
}

/// Writes node `k` of a stream at byte `22 + 20 k`, after the address, which is 6 or 2 modulo 8. The address and
/// the nodes go in increasing order: each node fills the high end of its first word, which the address or node
/// `k - 1` began and left zero there, and stores its last word whole.
#[inline(always)]
fn put_node(buf: Buf, k: usize, x: Node) {
    let q = (22 + 20 * k) / 8;
    if k.is_multiple_of(2) {
        buf.put(q, buf.word(q) | x[0] << 48);
        buf.put(q + 1, x[0] >> 16 | x[1] << 48);
        buf.put(q + 2, x[1] >> 16 | x[2] << 48);
        buf.put(q + 3, x[2] << 32 >> 48);
    } else {
        buf.put(q, buf.word(q) | x[0] << 16);
        buf.put(q + 1, x[0] >> 48 | x[1] << 16);
        buf.put(q + 2, x[1] >> 48 | x[2] << 32 >> 16);
    }
}

/// Stores the address `a` at the start of a stream, before its nodes.
#[inline(always)]
fn put_address(buf: Buf, a: Node) {
    for (k, word) in a.into_iter().enumerate() {
        buf.put(k, word);
    }
}

/// The node at word `at` of the signature.
#[inline(always)]
fn node(sig: *const u64, at: usize) -> Node {
    // SAFETY: the caller's signature holds `SIG_WORDS` words, and `at + 3` is at most that.
    unsafe {
        [
            sig.add(at).read(),
            sig.add(at + 1).read(),
            sig.add(at + 2).read(),
        ]
    }
}

struct Buffers {
    mid256: [u64; 4],
    mid512: [u64; 8],
    state: [u64; 4],
    wide: [u64; 8],
    seed256: [u64; 10],
    seed512: [u64; 19],
    f: [u64; 10],
    h: [u64; 10],
    g: [u64; 20],
    big: [u64; 19],
    roots: [u64; 16 * ROOT_BLOCKS],
    ends: [u64; 16 * END_BLOCKS],
}

/// The buffers of one batch. A BLAKE2s buffer holds a block, its byte counter and its flag word, the input of one
/// update call; `big` is that of a BLAKE2b update, into which [`Work::hash512`] copies each block of a stream.
struct Work<'a> {
    mid256: Buf,
    mid512: Buf,
    state: Buf,
    wide: Buf,
    seed256: Buf,
    seed512: Buf,
    f: Buf,
    h: Buf,
    g: Buf,
    big: Buf,
    roots: Buf,
    ends: Buf,
    storage: PhantomData<&'a mut Buffers>,
}

impl<'a> Work<'a> {
    fn new(buffers: &'a mut MaybeUninit<Buffers>) -> Self {
        let base = buffers.write(Buffers {
            mid256: [0; 4],
            mid512: [0; 8],
            state: [0; 4],
            wide: [0; 8],
            seed256: [0; 10],
            seed512: [0; 19],
            f: [0; 10],
            h: [0; 10],
            g: [0; 20],
            big: [0; 19],
            roots: [0; 16 * ROOT_BLOCKS],
            ends: [0; 16 * END_BLOCKS],
        });
        let w = Self {
            mid256: Buf::of(&raw mut base.mid256),
            mid512: Buf::of(&raw mut base.mid512),
            state: Buf::of(&raw mut base.state),
            wide: Buf::of(&raw mut base.wide),
            seed256: Buf::of(&raw mut base.seed256),
            seed512: Buf::of(&raw mut base.seed512),
            f: Buf::of(&raw mut base.f),
            h: Buf::of(&raw mut base.h),
            g: Buf::of(&raw mut base.g),
            big: Buf::of(&raw mut base.big),
            roots: Buf::of(&raw mut base.roots),
            ends: Buf::of(&raw mut base.ends),
            storage: PhantomData,
        };
        w.seed256.put(8, 64);
        w.seed512.put(16, 128);
        w.f.put(8, 64 + ADRS + N as u64);
        w.f.put(9, 1);
        w.h.put(8, 64 + ADRS + 2 * N as u64);
        w.h.put(9, 1);
        w.g.put(8, 64);
        w.g.put(18, 66);
        w.g.put(19, 1);
        w
    }

    /// The seed midstates of both tree hashes.
    #[inline(never)]
    fn seed(&self, seed: Node) {
        for buf in [self.seed256, self.seed512] {
            buf.put(0, seed[0]);
            buf.put(1, seed[1]);
            buf.put(2, seed[2] << 32 >> 32);
        }
        // SAFETY: every port is a constant or a buffer of the batch with the call's words, all initialized.
        unsafe {
            call_a_d!(copy_4, IV_TREE_S.as_ptr(), self.mid256.at(0));
            call_a_b!(blake2s_update, self.mid256.at(0), self.seed256.at(0));
            call_a_d!(copy_8, IV_TREE_B.as_ptr(), self.mid512.at(0));
            call_a_b!(blake2b_update, self.mid512.at(0), self.seed512.at(0));
        }
    }

    /// The tree hash `BLAKE2s` of the block in `buf`, from the seed midstate.
    #[inline(always)]
    fn hash256(&self, buf: Buf) -> Node {
        // SAFETY: `buf` is one of the batch's BLAKE2s buffers, and the other ports are buffers of the batch with the
        // call's words, all initialized.
        unsafe {
            call_a_d!(copy_4, self.mid256.at(0), self.state.at(0));
            call_a_b!(blake2s_update, self.state.at(0), buf.at(0));
        }
        [self.state.word(0), self.state.word(1), self.state.word(2)]
    }

    /// The tree hash `BLAKE2b` of the first `len` bytes of `stream`, from the seed midstate.
    #[inline(never)]
    fn hash512(&self, stream: Buf, blocks: usize, len: u64) -> Node {
        // SAFETY: every port is a constant or a buffer of the batch with the call's words, all initialized.
        unsafe {
            call_a_d!(copy_8, self.mid512.at(0), self.wide.at(0));
        }
        for j in 0..blocks {
            // SAFETY: `stream` holds `blocks` initialized blocks, and `big` is the batch's BLAKE2b buffer.
            unsafe {
                call_a_d!(copy_16, stream.at(16 * j), self.big.at(0));
            }
            let last = j + 1 == blocks;
            self.big.put(
                16,
                if last {
                    128 + len
                } else {
                    128 * (j as u64 + 2)
                },
            );
            self.big.put(18, u64::from(last));
            // SAFETY: every port is a constant or a buffer of the batch with the call's words, all initialized.
            unsafe {
                call_a_b!(blake2b_update, self.wide.at(0), self.big.at(0));
            }
        }
        [self.wide.word(0), self.wide.word(1), self.wide.word(2)]
    }

    /// `D`, the second message hash, from `R`, the public seed and the first message hash `I`, as big-endian
    /// limbs of its first 32 bytes.
    #[inline(never)]
    fn digest(&self, r: Node, seed: Node, i: &[u64; 8]) -> [u64; 4] {
        let m = [
            r[0],
            r[1],
            r[2] << 32 >> 32 | seed[0] << 32,
            seed[0] >> 32 | seed[1] << 32,
            seed[1] >> 32 | seed[2] << 32,
        ];
        for (k, word) in m.into_iter().chain(i.iter().copied()).enumerate() {
            self.big.put(k, word);
        }
        for k in 13..16 {
            self.big.put(k, 0);
        }
        self.big.put(16, 2 * N as u64 + 64);
        self.big.put(18, 1);
        // SAFETY: every port is a constant or a buffer of the batch with the call's words, all initialized.
        unsafe {
            call_a_d!(copy_8, IV_DIGEST.as_ptr(), self.wide.at(0));
            call_a_b!(blake2b_update, self.wide.at(0), self.big.at(0));
        }
        core::array::from_fn(|k| self.wide.word(k).swap_bytes())
    }

    /// The digit hash `G(S, ADRS, V, counter)` as big-endian limbs of its first 20 bytes.
    #[inline(never)]
    fn digits(&self, seed: Node, a: Node, v: Node, counter: u64) -> [u64; 4] {
        let m = [
            seed[0],
            seed[1],
            seed[2] << 32 >> 32 | a[0] << 32,
            a[0] >> 32 | a[1] << 32,
            a[1] >> 32 | a[2] << 32,
            a[2] >> 32 | v[0] << 16,
            v[0] >> 48 | v[1] << 16,
            v[1] >> 48 | v[2] << 32 >> 16 | counter << 48,
        ];
        for (k, word) in m.into_iter().enumerate() {
            self.g.put(k, word);
        }
        self.g.put(10, counter << 32 >> 48);
        // SAFETY: every port is a constant or a buffer of the batch with the call's words, all initialized.
        unsafe {
            call_a_d!(copy_4, IV_WOTS.as_ptr(), self.state.at(0));
            call_a_b!(blake2s_update, self.state.at(0), self.g.at(0));
            call_a_b!(blake2s_update, self.state.at(0), self.g.at(10));
        }
        [
            self.state.word(0).swap_bytes(),
            self.state.word(1).swap_bytes(),
            u64::from((self.state.word(2) as u32).swap_bytes()) << 32,
            0,
        ]
    }

    /// Whether the signature `sig` in word form signs the message with first message hash `i` under `pk`.
    fn verify(&self, pk: &[u64; 5], i: &[u64; 8], sig: *const u64) -> bool {
        let seed = [pk[0], pk[1], pk[2]];
        self.seed(seed);
        let d = self.digest(node(sig, 0), seed, i);
        let index = ((d[2] << 20 | d[3] >> 44) & 0xFFFF_FFFF) as u32;
        let fors = [d[0], d[1], d[2], 0];
        let mut x = self.fors(
            &fors,
            u64::from(index >> 8),
            index & 0xFF,
            sig.wrapping_add(NODE),
        );
        let mut at = NODE + FORS_TREES * (1 + FORS_HEIGHT as usize) * NODE;
        let mut index = index;
        for (layer, height) in (0..).zip(HEIGHTS) {
            let Some(next) = self.layer(seed, layer, height, index, x, sig.wrapping_add(at)) else {
                return false;
            };
            (x, index) = next;
            at += 1 + (CHAINS + height as usize) * NODE;
        }
        let root = [
            pk[2] >> 32 | pk[3] << 32,
            pk[3] >> 32 | pk[4] << 32,
            pk[4] >> 32,
        ];
        x[0] == root[0] && x[1] == root[1] && x[2] << 32 >> 32 == root[2]
    }

    /// The FORS public key from the trees at `sig`, whose leaves are the leading bits of `d`.
    #[inline(never)]
    fn fors(&self, d: &[u64; 4], tree: u64, leaf: u32, sig: *const u64) -> Node {
        put_address(self.roots, address(0, tree, FORS_ROOTS, leaf, 0, 0));
        let mut at = 0;
        for t in 0..FORS_TREES {
            let mut absolute =
                (t as u32) << FORS_HEIGHT | bits(d, FORS_HEIGHT as usize * t, FORS_HEIGHT);
            let a = address(0, tree, FORS_TREE, leaf, 0, absolute);
            self.f.put(0, a[0]);
            self.f.put(1, a[1]);
            put_at_22(self.f, a[2], node(sig, at));
            let mut x = self.hash256(self.f);
            for height in 1..=FORS_HEIGHT {
                at += NODE;
                let sibling = node(sig, at);
                let (l, r) = if absolute & 1 == 1 {
                    (sibling, x)
                } else {
                    (x, sibling)
                };
                absolute >>= 1;
                h_block(
                    self.h,
                    address(0, tree, FORS_TREE, leaf, height, absolute),
                    l,
                    r,
                );
                x = self.hash256(self.h);
            }
            at += NODE;
            put_node(self.roots, t, x);
        }
        self.hash512(self.roots, ROOT_BLOCKS, ADRS + (N * FORS_TREES) as u64)
    }

    /// The root of hypertree layer `layer`, of height `height`, from its signature at `sig` of the node `signed` at
    /// position `index`, and the position of the root, or `None` if the digits of its counter are not admissible.
    #[inline(never)]
    fn layer(
        &self,
        seed: Node,
        layer: u64,
        height: u32,
        index: u32,
        signed: Node,
        sig: *const u64,
    ) -> Option<(Node, u32)> {
        let (tree, leaf) = (u64::from(index >> height), index & ((1 << height) - 1));
        // SAFETY: the layer signature starts with its counter word.
        let counter = unsafe { sig.read() };
        let a = address(layer, tree, WOTS, leaf, 0, 0);
        let g = self.digits(seed, a, signed, counter);
        if g[0] >> 63 != 0 {
            return None;
        }
        self.f.put(0, a[0]);
        self.f.put(1, a[1]);
        put_address(self.ends, address(layer, tree, WOTS_PK, leaf, 0, 0));
        let mut sum = 0;
        for i in 0..CHAINS {
            let digit = bits(&g, 1 + 3 * i, 3);
            sum += digit;
            let mut x = node(sig, 1 + NODE * i);
            for step in digit..7 {
                put_at_22(self.f, a[2] | (i as u64) << 8 | u64::from(step) << 40, x);
                x = self.hash256(self.f);
            }
            put_node(self.ends, i, x);
        }
        if sum != SUM {
            return None;
        }
        let mut x = self.hash512(self.ends, END_BLOCKS, ADRS + (N * CHAINS) as u64);
        let mut leaf = leaf;
        for h in 1..=height {
            let sibling = node(sig, 1 + NODE * (CHAINS + h as usize - 1));
            let (l, r) = if leaf & 1 == 1 {
                (sibling, x)
            } else {
                (x, sibling)
            };
            leaf >>= 1;
            h_block(self.h, address(layer, tree, TREE, 0, h, leaf), l, r);
            x = self.hash256(self.h);
        }
        Some((x, tree as u32))
    }
}

/// `I`, the first message hash of the 32-byte message `m` with an empty context, under `R` and `pk`.
#[inline(never)]
fn message_hash(w: &Work, r: Node, pk: &[u64; 5], m: &[u64]) -> [u64; 8] {
    let words = [
        r[0],
        r[1],
        r[2] << 32 >> 32 | pk[0] << 32,
        pk[0] >> 32 | pk[1] << 32,
        pk[1] >> 32 | pk[2] << 32,
        pk[2] >> 32 | pk[3] << 32,
        pk[3] >> 32 | pk[4] << 32,
        pk[4] >> 32 | m[0] << 48,
        m[0] >> 16 | m[1] << 48,
        m[1] >> 16 | m[2] << 48,
        m[2] >> 16 | m[3] << 48,
        m[3] >> 16,
    ];
    for (k, word) in words.into_iter().enumerate() {
        w.big.put(k, word);
    }
    for k in 12..16 {
        w.big.put(k, 0);
    }
    w.big.put(16, (N + PK_BYTES + 2 + MESSAGE) as u64);
    w.big.put(18, 1);
    // SAFETY: every port is a constant or a buffer of the batch with the call's words, all initialized.
    unsafe {
        call_a_d!(copy_8, IV_MESSAGE.as_ptr(), w.wide.at(0));
        call_a_b!(blake2b_update, w.wide.at(0), w.big.at(0));
    }
    core::array::from_fn(|k| w.wide.word(k))
}

/// The signature `sig` in the word form of the advice, or `None` if it is not 7812 bytes long: each node in three
/// words and each counter in one, the bytes after them zero.
#[cfg(not(target_os = "none"))]
pub fn word_form(sig: &[u8]) -> Option<Vec<u64>> {
    if sig.len() != SIGNATURE_BYTES {
        return None;
    }
    let mut words = Vec::with_capacity(SIG_WORDS);
    let mut push = |bytes: &[u8]| {
        let mut padded = [0; 24];
        padded[..bytes.len()].copy_from_slice(bytes);
        words.extend(
            padded
                .chunks(8)
                .take(bytes.len().div_ceil(8))
                .map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default())),
        );
    };
    let fors = FORS_TREES * (1 + FORS_HEIGHT as usize) * N;
    let (head, mut rest) = sig.split_at(N + fors);
    head.chunks(N).for_each(&mut push);
    for height in HEIGHTS {
        let (layer, tail) = rest.split_at(4 + (CHAINS + height as usize) * N);
        push(&layer[..4]);
        layer[4..].chunks(N).for_each(&mut push);
        rest = tail;
    }
    debug_assert_eq!(words.len(), SIG_WORDS);
    Some(words)
}

/// Verifies a signature of `message` under `context` with the public key `pk`, as the specification does, for any
/// message and context: the host form of the verifier that the guest runs for 32-byte messages.
#[cfg(not(target_os = "none"))]
pub fn verify(pk: &[u8], message: &[u8], context: &[u8], sig: &[u8]) -> bool {
    let (Ok(pk_bytes), Some(words)) = (<[u8; PK_BYTES]>::try_from(pk), word_form(sig)) else {
        return false;
    };
    let Ok(context_len) = u8::try_from(context.len()) else {
        return false;
    };
    let input = [&sig[..N], pk, &[0, context_len], context, message].concat();
    let mut buffers = MaybeUninit::uninit();
    let w = Work::new(&mut buffers);
    // SAFETY: every port is a constant or a buffer of the batch with the call's words, all initialized.
    unsafe {
        call_a_d!(copy_8, IV_MESSAGE.as_ptr(), w.wide.at(0));
    }
    let blocks = input.len().div_ceil(128);
    for (j, block) in input.chunks(128).enumerate() {
        let mut padded = [0; 128];
        padded[..block.len()].copy_from_slice(block);
        for (k, word) in padded.chunks(8).enumerate() {
            w.big
                .put(k, u64::from_le_bytes(word.try_into().unwrap_or_default()));
        }
        let last = j + 1 == blocks;
        w.big
            .put(16, if last { input.len() } else { 128 * (j + 1) } as u64);
        w.big.put(18, u64::from(last));
        // SAFETY: every port is a constant or a buffer of the batch with the call's words, all initialized.
        unsafe {
            call_a_b!(blake2b_update, w.wide.at(0), w.big.at(0));
        }
    }
    let i = core::array::from_fn(|k| w.wide.word(k));
    let pk: [u64; 5] = core::array::from_fn(|k| {
        u64::from_le_bytes(pk_bytes[8 * k..8 * k + 8].try_into().unwrap_or_default())
    });
    w.verify(&pk, &i, words.as_ptr())
}

/// Batch verification; see [`self`] for the framing.
pub fn verify_batch(claims: &Input<'_>, advice: &Input<'_>) -> Option<[u8; 32]> {
    if claims.len() < 8 {
        return None;
    }
    let count = usize::try_from(claims.lane(0)).ok()?;
    let claims_end = count.checked_mul(8 * CLAIM_WORDS)?.checked_add(8)?;
    crate::check_end(claims, claims_end / 8)?;
    let mut buffers = MaybeUninit::uninit();
    let w = Work::new(&mut buffers);
    for k in 0..count {
        let claim = claims.array::<CLAIM_WORDS>(1 + CLAIM_WORDS * k)?;
        let sig = advice.words(SIG_WORDS * k, SIG_WORDS)?.as_ptr();
        let pk = claim.first_chunk::<5>()?;
        let i = message_hash(&w, node(sig, 0), pk, &claim[5..]);
        if !w.verify(pk, &i, sig) {
            return None;
        }
    }
    crate::check_end(advice, SIG_WORDS * count)?;
    Some(keccak256_prefix(claims, claims_end))
}
