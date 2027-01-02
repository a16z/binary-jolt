//! The SHA2 family's SHA-256 hashes in software, for builds without the proposed epoch 2 calls. A chain or a tree
//! path loads its block buffer as big-endian words once and keeps the block in a local array, so each hash rewrites
//! only the words that change. The seed midstate stays in native word order in its buffer.

use crate::buf::Buf;
use crate::calls::{BLAKE2S_IV, compress256};

/// Each 32-bit half of `x` byte-reversed.
#[inline(always)]
fn swap_halves(x: u64) -> u64 {
    const BYTES: u64 = 0x00FF_00FF_00FF_00FF;
    const HALVES: u64 = 0x0000_FFFF_0000_FFFF;
    let x = (x >> 8) & BYTES | (x & BYTES) << 8;
    (x >> 16) & HALVES | (x & HALVES) << 16
}

/// The `K` big-endian words that start `O` bytes after `p`, read from `K / 2` words, or `K / 2 + 1` when `O` is not
/// zero.
#[inline(always)]
fn load_be<const K: usize, const O: u32>(p: *const u64) -> [u32; K] {
    const { assert!(K.is_multiple_of(2) && O < 8) };
    let mut out = [0; K];
    // SAFETY: the callers pass a buffer of the words read.
    let mut low = unsafe { p.read() };
    for k in 0..K / 2 {
        let pair = if O == 0 {
            let pair = low;
            if k + 1 < K / 2 {
                // SAFETY: as above.
                low = unsafe { p.add(k + 1).read() };
            }
            pair
        } else {
            // SAFETY: as above.
            let high = unsafe { p.add(k + 1).read() };
            let pair = low >> (8 * O) | high << (64 - 8 * O);
            low = high;
            pair
        };
        let pair = swap_halves(pair);
        out[2 * k] = pair as u32;
        out[2 * k + 1] = (pair >> 32) as u32;
    }
    out
}

/// Stores the first `K` of `words` big endian at `p`.
#[inline(always)]
fn store_be<const K: usize>(p: *mut u64, words: &[u32; 8]) {
    const { assert!(K.is_multiple_of(2) && K <= 8) };
    for k in 0..K / 2 {
        let pair = u64::from(words[2 * k]) | u64::from(words[2 * k + 1]) << 32;
        // SAFETY: the callers pass a destination of `K / 2` words.
        unsafe { p.add(k).write(swap_halves(pair)) };
    }
}

#[inline(always)]
fn load_mid(mid: *const u64) -> [u32; 8] {
    // SAFETY: the midstate buffer holds four words.
    let words: [u64; 4] = core::array::from_fn(|k| unsafe { mid.add(k).read() });
    core::array::from_fn(|k| (words[k / 2] >> (32 * (k % 2))) as u32)
}

/// The midstate of `PK.seed ‖ 0^(64 − n)`, the 16 words of `seed`, into `mid`.
#[inline(always)]
pub(super) fn seed(seed: Buf, mid: Buf) {
    let mut state = BLAKE2S_IV;
    compress256(&mut state, &load_be::<16, 0>(seed.at(0)));
    for k in 0..4 {
        mid.put(
            k,
            u64::from(state[2 * k]) | u64::from(state[2 * k + 1]) << 32,
        );
    }
}

/// `F` of the block buffer `block` from the midstate `mid`, `NV` words into `d`.
#[inline(always)]
pub(super) fn f<const NV: usize>(mid: *const u64, block: *const u64, d: *mut u64) {
    let mut state = load_mid(mid);
    compress256(&mut state, &load_be::<16, 2>(block));
    store_be::<NV>(d, &state);
}

/// Chain steps `from..15` on the `F` buffer `block` for `NV`-word values; the chain end goes to `end`. The hash
/// address is byte 1 of word 5, and the value starts in word 5's last two bytes.
#[inline(always)]
pub(super) fn steps<const NV: usize>(mid: *const u64, block: *const u64, from: u32, end: *mut u64) {
    let mid = load_mid(mid);
    let mut w = load_be::<16, 2>(block);
    let mut state = mid;
    let high = w[5] & 0xFF00_0000;
    for j in from..15 {
        w[5] = high | j << 16 | w[5] & 0xFFFF;
        state = mid;
        compress256(&mut state, &w);
        w[5] = high | state[0] >> 16;
        for k in 1..NV {
            w[5 + k] = state[k - 1] << 16 | state[k] >> 16;
        }
        w[5 + NV] = state[NV - 1] << 16 | 0x8000;
    }
    store_be::<NV>(end, &state);
}

/// The root over `height` levels of a SHA-256 `H` on 16-byte values, from the node in the `H` buffer `block`'s slot
/// for bit 0 of `x`, with the siblings from `auth`, into `out`. The height is byte 1 of word 4, and the index the
/// rest of word 4 and the top half of word 5. Of `block` the fold reads the address, the padding and the node's slot,
/// so the other slot may be unwritten.
#[inline(always)]
pub(super) fn fold(
    mid: *const u64,
    block: *const u64,
    x: u64,
    height: u64,
    auth: *const u64,
    out: *mut u64,
) {
    let mid = load_mid(mid);
    let mut w = [0; 16];
    w[..4].copy_from_slice(&load_be::<4, 2>(block));
    w[14..].copy_from_slice(&load_be::<2, 2>(block.wrapping_add(7)));
    let mut node = load_be::<4, 0>(block.wrapping_add(3 + 2 * (x & 1) as usize));
    let (mut x, mut auth) = (x as u32, auth);
    for level in 1..=height as u32 {
        let other = load_be::<4, 0>(auth);
        auth = auth.wrapping_add(2);
        let (l, r) = if x & 1 == 0 {
            (node, other)
        } else {
            (other, node)
        };
        x >>= 1;
        w[4] = level << 16 | x >> 16;
        w[5] = x << 16 | l[0] >> 16;
        w[6] = l[0] << 16 | l[1] >> 16;
        w[7] = l[1] << 16 | l[2] >> 16;
        w[8] = l[2] << 16 | l[3] >> 16;
        w[9] = l[3] << 16 | r[0] >> 16;
        w[10] = r[0] << 16 | r[1] >> 16;
        w[11] = r[1] << 16 | r[2] >> 16;
        w[12] = r[2] << 16 | r[3] >> 16;
        w[13] = r[3] << 16 | 0x8000;
        let mut state = mid;
        compress256(&mut state, &w);
        node = [state[0], state[1], state[2], state[3]];
    }
    let mut state = [0; 8];
    state[..4].copy_from_slice(&node);
    store_be::<4>(out, &state);
}

/// SHA-256 `T_l` of the `blocks` blocks of `buf` from the midstate `mid`, two words into `out`.
#[inline(always)]
pub(super) fn t_hash(mid: *const u64, buf: Buf, blocks: usize, out: *mut u64) {
    let mut state = load_mid(mid);
    for b in 0..blocks {
        compress256(&mut state, &load_be::<16, 2>(buf.at(8 * b)));
    }
    store_be::<4>(out, &state);
}
