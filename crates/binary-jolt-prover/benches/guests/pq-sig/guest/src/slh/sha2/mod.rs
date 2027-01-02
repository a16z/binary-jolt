//! The SLH-DSA-SHA2 hash family (FIPS 205 section 11.2) and its six parameter sets.
//!
//! `F`, `H` and `T_l` hash `PK.seed ‖ 0^(b − n) ‖ ADRS^c ‖ values` for a block size `b`: `F` on SHA-256, and `H` and
//! `T_l` on SHA-256 for `n = 16` and on SHA-512 otherwise. The seed block is compressed once per signature, and each
//! hash is then one compression per remaining block. A block buffer holds two spare bytes, the 22-byte `ADRS^c` and
//! the values from byte 24, so offset 2 reads the block and every value is word aligned. With `projected-calls` each
//! compression is one derive call `[2, w]`; without it the SHA-256 hashes run in software ([`native`]) and the
//! SHA-512 ones call the derive bodies directly.

#[cfg(not(feature = "projected-calls"))]
mod native;
mod p128f;
mod p128s;
mod p192f;
mod p192s;
mod p256f;
mod p256s;
pub mod shrincs;

pub use p128f::Sha2_128f;
pub use p128s::Sha2_128s;
pub use p192f::Sha2_192f;
pub use p192s::Sha2_192s;
pub use p256f::Sha2_256f;
pub use p256s::Sha2_256s;

#[cfg(feature = "projected-calls")]
use super::verify::loops;
use super::verify::{Buf, Hashes, Params, Work};
use crate::calls::call_a_b_d;
#[cfg(feature = "projected-calls")]
use crate::calls::call_a_d;
use crate::calls::{BLAKE2B_IV, BLAKE2S_IV};

/// SHA-256's and SHA-512's initial hash values (FIPS 180-4, 5.3) as RAM words. BLAKE2's IVs are the same numbers
/// (RFC 7693, 2.6).
static SHA256_IV: [u64; 4] = {
    let mut iv = [0; 4];
    let mut k = 0;
    while k < 4 {
        iv[k] = BLAKE2S_IV[2 * k].swap_bytes() as u64
            | (BLAKE2S_IV[2 * k + 1].swap_bytes() as u64) << 32;
        k += 1;
    }
    iv
};
static SHA512_IV: [u64; 8] = {
    let mut iv = [0; 8];
    let mut k = 0;
    while k < 8 {
        iv[k] = BLAKE2B_IV[k].swap_bytes();
        k += 1;
    }
    iv
};

/// The SHA-2 calls of one security category beside `F` and the copy.
trait Sha2: Hashes {
    /// Whether `H`, `T_l` and `H_msg` use SHA-512.
    const WIDE: bool;
    /// `H` and the last block of `T_l`: derive `[2, n/8]`.
    fn h(state: *const u64, block: *const u64, d: *mut u64);
    /// The blocks of `T_l` before the last: derive `[2, 4]` or `[2, 8]`, the whole state.
    fn t(state: *const u64, block: *const u64, d: *mut u64);
    /// The blocks of `H_msg`: derive `[0, 4]` or `[0, 8]`.
    fn whole(state: *const u64, block: *const u64, d: *mut u64);
}

macro_rules! sha2 {
    ($(#[doc = $doc:literal])* $name:ident, $n:literal, $wide:literal, $f:ident, $h:ident, $t:ident, $whole:ident, $copy:ident) => {
        $(#[doc = $doc])*
        pub struct $name;

        impl Sha2 for $name {
            const WIDE: bool = $wide;
            #[inline(always)]
            fn h(state: *const u64, block: *const u64, d: *mut u64) {
                // SAFETY: the callers pass buffers of the batch that hold the call's words.
                unsafe { call_a_b_d!($h, state, block, d) }
            }
            #[inline(always)]
            fn t(state: *const u64, block: *const u64, d: *mut u64) {
                // SAFETY: the callers pass buffers of the batch that hold the call's words.
                unsafe { call_a_b_d!($t, state, block, d) }
            }
            #[inline(always)]
            fn whole(state: *const u64, block: *const u64, d: *mut u64) {
                // SAFETY: the callers pass buffers of the batch that hold the call's words.
                unsafe { call_a_b_d!($whole, state, block, d) }
            }
        }

        impl Hashes for $name {
            const N: usize = $n;
            const BLOCK: usize = if $wide { 128 } else { 64 };
            const T_FIXED: usize = 22 + 1 + Self::BLOCK / 8;
            const VALUES: usize = 3;
            const CHAIN: usize = 19;
            const HASH: usize = 23;

            #[cfg(feature = "projected-calls")]
            #[inline(always)]
            fn f(mid: *const u64, block: *const u64, d: *mut u64) {
                // SAFETY: the callers pass buffers of the batch that hold the call's words.
                unsafe { call_a_b_d!($f, mid, block, d) }
            }
            #[cfg(feature = "projected-calls")]
            #[inline(always)]
            fn copy(a: *const u64, d: *mut u64) {
                // SAFETY: the callers pass buffers of the batch that hold the call's words.
                unsafe { call_a_d!($copy, a, d) }
            }
            #[cfg(feature = "projected-calls")]
            loops!($n, $copy, $f, $h);

            #[cfg(not(feature = "projected-calls"))]
            #[inline(always)]
            fn f(mid: *const u64, block: *const u64, d: *mut u64) {
                native::f::<{ $n / 4 }>(mid, block, d)
            }
            #[cfg(not(feature = "projected-calls"))]
            #[inline(always)]
            fn copy(a: *const u64, d: *mut u64) {
                crate::buf::copy::<{ $n / 8 }>(a, d)
            }
            #[cfg(not(feature = "projected-calls"))]
            #[inline(always)]
            fn chains(
                mid: *const u64,
                block: Buf,
                sig: *const u64,
                ends: *mut u64,
                len: usize,
                digits: &super::verify::Digits,
            ) {
                super::verify::walk::<Self>(mid, block, sig, ends, len, digits, |mid, block, from, end| {
                    native::steps::<{ $n / 4 }>(mid, block, from, end)
                })
            }
            #[cfg(not(feature = "projected-calls"))]
            #[inline(always)]
            fn fold<const IB: usize>(
                mid: *const u64,
                block: *mut u64,
                x: u64,
                height: u64,
                auth: *const u64,
                out: *mut u64,
            ) {
                if $wide {
                    super::verify::fold_with::<Self, IB>(
                        |a, b, d| <Self as Sha2>::h(a, b, d),
                        mid,
                        block,
                        x,
                        height,
                        auth,
                        out,
                    )
                } else {
                    native::fold(mid, block, x, height, auth, out)
                }
            }

            #[inline(always)]
            fn adrs(buf: Buf, layer: u32, tree: u64, typ: u64, keypair: u32) {
                adrs(buf, layer, tree, typ, keypair)
            }
            #[inline(always)]
            fn mid_f(w: &Work) -> *const u64 {
                w.mid256.at(0)
            }
            #[inline(always)]
            fn mid_h(w: &Work) -> *const u64 {
                if $wide { w.mid512.at(0) } else { w.mid256.at(0) }
            }
            fn prepare<P: Params>(w: &Work) {
                prepare::<Self, P>(w)
            }
            #[inline(always)]
            fn seed(w: &Work, seed: *const u64) {
                Self::copy(seed, w.seed.at(0));
                #[cfg(feature = "projected-calls")]
                // SAFETY: the seed buffer holds its padded block, and the midstate buffer four words.
                unsafe {
                    call_a_b_d!(sha256_derive_0_4, SHA256_IV.as_ptr(), w.seed.at(0), w.mid256.at(0))
                };
                #[cfg(not(feature = "projected-calls"))]
                native::seed(w.seed, w.mid256);
                if $wide {
                    Self::whole(SHA512_IV.as_ptr(), w.seed.at(0), w.mid512.at(0));
                }
            }
            #[inline(never)]
            fn digest<P: Params>(w: &Work, pk: *const u64, m: *const u64, r: *const u64) {
                digest::<Self, P>(w, pk, m, r)
            }
            #[inline(never)]
            fn t_hash(w: &Work, buf: Buf, blocks: usize, out: *mut u64) {
                #[cfg(not(feature = "projected-calls"))]
                if !$wide {
                    return native::t_hash(w.mid256.at(0), buf, blocks, out);
                }
                let words = Self::BLOCK / 8;
                Self::t(Self::mid_h(w), buf.at(0), w.state.at(0));
                for b in 1..blocks - 1 {
                    Self::t(w.state.at(0), buf.at(b * words), w.state.at(0));
                }
                Self::h(w.state.at(0), buf.at((blocks - 1) * words), out);
            }
        }
    };
}

sha2!(
    /// Security category 1: SHA-256 throughout.
    N16, 16, false, sha256_derive_2_2, sha256_derive_2_2, sha256_derive_2_4, sha256_derive_0_4, copy_2
);
sha2!(
    /// Security category 3.
    N24, 24, true, sha256_derive_2_3, sha512_derive_2_3, sha512_derive_2_8, sha512_derive_0_8, copy_3
);
sha2!(
    /// Security category 5.
    N32, 32, true, sha256_derive_2_4, sha512_derive_2_4, sha512_derive_2_8, sha512_derive_0_8, copy_4
);

/// `H_msg`'s sizes: blocks of `R ‖ PK.seed ‖ PK.root ‖ 0x00 ‖ 0x00 ‖ M`, digest bytes of the inner hash, blocks of
/// the MGF1 input `R ‖ PK.seed ‖ inner ‖ counter`, the word of the counter, and the MGF1 counters.
trait Msg: Params {
    const BYTES: usize = <Self::Hashes as Hashes>::BLOCK;
    const INNER_BLOCKS: usize =
        (3 * Self::N + 2 + Self::MSG + 1 + Self::BYTES / 8).div_ceil(Self::BYTES);
    const DIGEST: usize = Self::BYTES / 2;
    const MGF_BLOCKS: usize =
        (2 * Self::N + Self::DIGEST + 4 + 1 + Self::BYTES / 8).div_ceil(Self::BYTES);
    const COUNTER: usize = (2 * Self::N + Self::DIGEST) / 8;
    const COUNTERS: usize = Self::M.div_ceil(Self::DIGEST);
}

impl<P: Params> Msg for P {}

/// Writes the address `ADRS^c`: the spare bytes, layer and first five tree bytes, then the last three tree bytes, the
/// type and the key pair; the chain and hash words are zero.
#[inline(always)]
fn adrs(buf: Buf, layer: u32, tree: u64, typ: u64, keypair: u32) {
    let tree = tree.swap_bytes();
    buf.put(0, u64::from(layer) << 16 | tree << 24);
    buf.put(
        1,
        tree >> 40 | typ << 24 | u64::from(keypair.swap_bytes()) << 32,
    );
    buf.put(2, 0);
}

/// Writes the padding of a buffer whose message runs from byte 2 to byte `end`, a multiple of 8, and fills `blocks`
/// blocks of `block` bytes after a seed block of the same size.
fn pad(buf: Buf, end: usize, blocks: usize, block: usize) {
    let stop = 2 + blocks * block;
    buf.put(end / 8, 0x80);
    for k in end / 8 + 1..=(stop - 1) / 8 {
        buf.put(k, 0);
    }
    let bits = ((block + end - 2) * 8) as u64;
    for k in 0..8 {
        buf.put_byte(stop - 1 - k, (bits >> (8 * k)) as u8);
    }
}

fn prepare<C: Sha2, P: Params>(w: &Work) {
    const {
        assert!(P::COUNTERS * P::DIGEST <= 64);
        assert!(P::INNER_BLOCKS * C::BLOCK <= 256 && P::MGF_BLOCKS * C::BLOCK <= 256);
    }
    for k in P::NW..16 {
        w.seed.put(k, 0);
    }
    pad(w.f, 24 + P::N, 1, 64);
    pad(w.h, 24 + 2 * P::N, 1, C::BLOCK);
    pad(w.t_len, 24 + P::LEN * P::N, P::LEN_BLOCKS, C::BLOCK);
    pad(w.t_k, 24 + P::K * P::N, P::K_BLOCKS, C::BLOCK);
    let last = P::INNER_BLOCKS * C::BLOCK / 8 - 1;
    for k in 3 * P::NW + 5..last {
        w.inner.put(k, 0);
    }
    w.inner
        .put(last, ((3 * P::N + 2 + P::MSG) as u64 * 8).swap_bytes());
    let last = P::MGF_BLOCKS * C::BLOCK / 8 - 1;
    for k in P::COUNTER + 1..last {
        w.mgf.put(k, 0);
    }
    w.mgf
        .put(last, ((2 * P::N + P::DIGEST + 4) as u64 * 8).swap_bytes());
}

/// `H_msg(R, PK.seed, PK.root, 0x00 ‖ 0x00 ‖ M)` into the digest buffer: MGF1 of `R ‖ PK.seed ‖` the inner hash. The
/// MGF1 seed blocks before the counter's are compressed once.
#[inline(always)]
fn digest<C: Sha2, P: Params>(w: &Work, pk: *const u64, m: *const u64, r: *const u64) {
    let nw = P::NW;
    let iv = if C::WIDE {
        SHA512_IV.as_ptr()
    } else {
        SHA256_IV.as_ptr()
    };
    C::copy(r, w.inner.at(0));
    C::copy(pk, w.inner.at(nw));
    C::copy(pk.wrapping_add(nw), w.inner.at(2 * nw));
    let mut previous = 0;
    for j in 0..P::MSG / 8 {
        // SAFETY: `m` holds the message's `P::MSG / 8` words.
        let word = unsafe { m.add(j).read() };
        w.inner.put(3 * nw + j, previous >> 48 | word << 16);
        previous = word;
    }
    w.inner
        .put(3 * nw + P::MSG / 8, previous >> 48 | 0x80 << 16);
    blocks::<C>(w, iv, w.inner, 0, P::INNER_BLOCKS, w.mgf.at(2 * nw));

    C::copy(r, w.mgf.at(0));
    C::copy(pk, w.mgf.at(nw));
    let counter = P::COUNTER;
    let first = 8 * counter / C::BLOCK;
    let mid = if first == 0 {
        iv
    } else {
        blocks::<C>(w, iv, w.mgf, 0, first, w.mgf_mid.at(0));
        w.mgf_mid.at(0)
    };
    for c in 0..P::COUNTERS {
        w.mgf
            .put(counter, u64::from((c as u32).swap_bytes()) | 0x80 << 32);
        let out = w.digest.at(c * P::DIGEST / 8);
        blocks::<C>(w, mid, w.mgf, first, P::MGF_BLOCKS, out);
    }
}

/// Hashes blocks `from..to` of `buf` from `state`, and writes the last block's whole state to `out`.
#[inline(always)]
fn blocks<C: Sha2>(w: &Work, state: *const u64, buf: Buf, from: usize, to: usize, out: *mut u64) {
    let words = C::BLOCK / 8;
    if to - from == 1 {
        C::whole(state, buf.at(from * words), out);
        return;
    }
    C::whole(state, buf.at(from * words), w.state.at(0));
    for b in from + 1..to - 1 {
        C::whole(w.state.at(0), buf.at(b * words), w.state.at(0));
    }
    C::whole(w.state.at(0), buf.at((to - 1) * words), out);
}
