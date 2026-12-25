//! The SLH-DSA-SHAKE hash family (FIPS 205 section 11.1) and SLH-DSA-SHAKE-128s.
//!
//! `F`, `H` and `T_l` are `SHAKE256(PK.seed ‖ ADRS ‖ values)` cut to `n` bytes. A block buffer holds the seed in
//! words 0 and 1, the 32-byte address in words 2 to 5 and the values from word 6, then the padding. `T_l` absorbs its
//! blocks into a zero state with `KeccakFXor`. With `projected-calls`, `F` and `H` are one Keccak block hash `[0, 2]`,
//! which writes the value where the next hash reads it, and values move with the bulk copy call. Without it they run
//! on `KeccakF` ([`native`]).

#[cfg(not(feature = "projected-calls"))]
mod native;

#[cfg(not(feature = "projected-calls"))]
use core::mem::MaybeUninit;

#[cfg(not(feature = "projected-calls"))]
use super::verify::Digits;
#[cfg(feature = "projected-calls")]
use super::verify::loops;
use super::verify::{Buf, Hashes, Params, Work};
#[cfg(feature = "projected-calls")]
use crate::buf::ZERO;
#[cfg(feature = "projected-calls")]
use crate::calls::{call_a_b_d, call_a_d};
use crate::keccak::{PAD_LAST, RATE_LANES, SHAKE_PAD, State, absorb_block};

/// SHAKE256 for `n = 16`.
pub struct Shake16;

impl Hashes for Shake16 {
    const N: usize = 16;
    const BLOCK: usize = 8 * RATE_LANES;
    const T_FIXED: usize = 48 + 1;
    const VALUES: usize = 6;
    const CHAIN: usize = 43;
    const HASH: usize = 47;

    #[cfg(feature = "projected-calls")]
    #[inline(always)]
    fn f(mid: *const u64, block: *const u64, d: *mut u64) {
        // SAFETY: the callers pass buffers of the batch that hold the call's words.
        unsafe { call_a_b_d!(keccak_block_0_2, mid, block, d) }
    }
    #[cfg(feature = "projected-calls")]
    #[inline(always)]
    fn copy(a: *const u64, d: *mut u64) {
        // SAFETY: the callers pass buffers of the batch that hold the call's words.
        unsafe { call_a_d!(copy_2, a, d) }
    }
    #[cfg(feature = "projected-calls")]
    loops!(16, copy_2, keccak_block_0_2, keccak_block_0_2);

    #[cfg(not(feature = "projected-calls"))]
    #[inline(always)]
    fn f(_mid: *const u64, block: *const u64, d: *mut u64) {
        native::f(block, d)
    }
    #[cfg(not(feature = "projected-calls"))]
    #[inline(always)]
    fn copy(a: *const u64, d: *mut u64) {
        crate::buf::copy::<2>(a, d)
    }
    #[cfg(not(feature = "projected-calls"))]
    #[inline(always)]
    fn chains(
        _mid: *const u64,
        block: Buf,
        sig: *const u64,
        ends: *mut u64,
        len: usize,
        digits: &Digits,
    ) {
        native::chains(block, sig, ends, len, digits)
    }
    #[cfg(not(feature = "projected-calls"))]
    #[inline(always)]
    fn fold<const IB: usize>(
        _mid: *const u64,
        block: *mut u64,
        x: u64,
        height: u64,
        auth: *const u64,
        out: *mut u64,
    ) {
        native::fold(block, x, height, auth, out)
    }

    /// Words 2 to 5: the layer, the tree (whose top four bytes are zero), the type and key pair, and the chain and
    /// hash words, every field big endian.
    #[inline(always)]
    fn adrs(buf: Buf, layer: u32, tree: u64, typ: u64, keypair: u32) {
        buf.put(2, u64::from(layer.swap_bytes()));
        buf.put(3, tree.swap_bytes());
        buf.put(
            4,
            u64::from((typ as u32).swap_bytes()) | u64::from(keypair.swap_bytes()) << 32,
        );
        buf.put(5, 0);
    }
    /// The block hash reads the buffer itself.
    #[inline(always)]
    fn mid_f(w: &Work) -> *const u64 {
        w.f.at(0)
    }
    #[inline(always)]
    fn mid_h(w: &Work) -> *const u64 {
        w.h.at(0)
    }
    fn prepare<P: Params>(w: &Work) {
        const { assert!(3 * P::N + 2 + P::MSG < Self::BLOCK && P::M <= 32) };
        pad(w.f, 48 + P::N, 1);
        pad(w.h, 48 + 2 * P::N, 1);
        pad(w.t_len, 48 + P::LEN * P::N, P::LEN_BLOCKS);
        pad(w.t_k, 48 + P::K * P::N, P::K_BLOCKS);
        for k in 3 * P::NW + P::MSG / 8 + 1..RATE_LANES - 1 {
            w.inner.put(k, 0);
        }
        w.inner.put(RATE_LANES - 1, PAD_LAST);
    }
    #[inline(always)]
    fn seed(w: &Work, seed: *const u64) {
        for buf in [w.f, w.h, w.t_len, w.t_k] {
            Self::copy(seed, buf.at(0));
        }
    }
    /// One block hash `[0, 4]` of `R ‖ PK.seed ‖ PK.root ‖ 0x00 ‖ 0x00 ‖ M` and its padding.
    #[inline(never)]
    fn digest<P: Params>(w: &Work, pk: *const u64, m: *const u64, r: *const u64) {
        let nw = P::NW;
        Self::copy(r, w.inner.at(0));
        Self::copy(pk, w.inner.at(nw));
        Self::copy(pk.wrapping_add(nw), w.inner.at(2 * nw));
        let mut previous = 0;
        for j in 0..P::MSG / 8 {
            // SAFETY: `m` holds the message's `P::MSG / 8` words.
            let word = unsafe { m.add(j).read() };
            w.inner.put(3 * nw + j, previous >> 48 | word << 16);
            previous = word;
        }
        w.inner.put(
            3 * nw + P::MSG / 8,
            previous >> 48 | u64::from(SHAKE_PAD) << 16,
        );
        #[cfg(feature = "projected-calls")]
        // SAFETY: the inner buffer holds a written block, and the digest buffer four words.
        unsafe {
            call_a_d!(keccak_block_0_4, w.inner.at(0), w.digest.at(0))
        };
        #[cfg(not(feature = "projected-calls"))]
        {
            let mut state = MaybeUninit::uninit();
            let rate = core::array::from_fn(|k| w.inner.word(k));
            let state = crate::keccak::permute_block(&mut state, rate);
            for (k, &word) in state.iter().take(4).enumerate() {
                w.digest.put(k, word);
            }
        }
    }
    // A function of its own on the proposed epoch 2 calls, so that measurements attribute its rows.
    #[cfg_attr(feature = "projected-calls", inline(never))]
    #[cfg_attr(not(feature = "projected-calls"), inline(always))]
    fn t_hash(w: &Work, buf: Buf, blocks: usize, out: *mut u64) {
        #[cfg(feature = "projected-calls")]
        // SAFETY: the state buffer holds 25 words.
        unsafe {
            call_a_d!(copy_25, ZERO.as_ptr(), w.state.at(0))
        };
        #[cfg(not(feature = "projected-calls"))]
        for k in 0..25 {
            w.state.put(k, 0);
        }
        for b in 0..blocks {
            // SAFETY: the state buffer holds 25 words and the block 17 words of `buf`.
            unsafe {
                let block = &*buf.at(b * RATE_LANES).cast::<[u64; RATE_LANES]>();
                absorb_block(&mut *w.state.at(0).cast::<State>(), block);
            }
        }
        Self::copy(w.state.at(0), out);
    }
}

/// Writes the padding of a buffer whose message ends at byte `end`, a multiple of 8, in `blocks` blocks.
fn pad(buf: Buf, end: usize, blocks: usize) {
    let last = RATE_LANES * blocks - 1;
    debug_assert!(end.is_multiple_of(8) && end / 8 < last);
    buf.put(end / 8, u64::from(SHAKE_PAD));
    for k in end / 8 + 1..last {
        buf.put(k, 0);
    }
    buf.put(last, PAD_LAST);
}

/// SLH-DSA-SHAKE-128s (FIPS 205, Table 2).
pub struct Shake128s;

impl Params for Shake128s {
    type Hashes = Shake16;
    const H: usize = 63;
    const D: usize = 7;
    const A: usize = 12;
    const K: usize = 14;
}

const _: () = assert!(Shake128s::SIGNATURE == 7856);
