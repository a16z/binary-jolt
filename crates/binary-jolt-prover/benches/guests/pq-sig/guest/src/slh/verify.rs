//! SLH-DSA verification (FIPS 205 Algorithm 20, pure, empty context), one source for every hash family and parameter
//! set. A family ([`Hashes`]) fixes how `F`, `H`, `T_l` and `H_msg` hash and where the address sits in a block
//! buffer; a set ([`Params`]) fixes `n`, `h`, `d`, `a` and `k`. With `projected-calls` the families hash on the
//! proposed epoch 2 calls, otherwise on `KeccakF` and software SHA-2.
//!
//! A block buffer holds one hash input: the address, then the values from a word boundary. A chain step or tree node
//! rewrites only the address bytes that change, and with the proposed epoch 2 calls its call writes the result where
//! the next hash reads it. The padding of every buffer is written once per batch.

use core::marker::PhantomData;
use core::mem::MaybeUninit;

use super::MESSAGE_LEN;
pub use crate::buf::Buf;
use crate::keccak::Input;
use crate::lean::nibble_sum;

/// A hash family of FIPS 205 section 11 for one `n`.
pub trait Hashes {
    /// Bytes of a hash value.
    const N: usize;
    /// Bytes of a block of `T_l`, and the bytes of a `T_l` message besides its values, with the least padding, that
    /// its blocks hold.
    const BLOCK: usize;
    const T_FIXED: usize;
    /// The first value word of a block buffer, and the bytes of the low byte of the chain address or tree height and
    /// of the hash address or tree index.
    const VALUES: usize;
    const CHAIN: usize;
    const HASH: usize;

    /// `F` of the block buffer `block` from the state `mid`, written to `d`.
    fn f(mid: *const u64, block: *const u64, d: *mut u64);
    /// Copies one value.
    fn copy(a: *const u64, d: *mut u64);
    /// The chains `0..len` on the `F` buffer `block` from the state `mid`: chain `i` walks the value at word
    /// `n/8 · i` of `sig` from step `d_i` to 15, each step writing the hash address, and writes its end to word
    /// `n/8 · i` of `ends`, where `d_0, d_1, ...` are the nibbles of `digits` ([`each_digit`]). The chain address
    /// byte of `block` is `i` while chain `i` walks.
    fn chains(
        mid: *const u64,
        block: Buf,
        sig: *const u64,
        ends: *mut u64,
        len: usize,
        digits: &Digits,
    );
    /// The root over `height` levels, at least 2, from the node in the `H` buffer `block`'s slot for bit 0 of `x`,
    /// with the siblings from `auth`, written to `out`. The tree index takes `IB` bytes from level 1 up, and the
    /// height and index word of `block` is zero above them.
    fn fold<const IB: usize>(
        mid: *const u64,
        block: *mut u64,
        x: u64,
        height: u64,
        auth: *const u64,
        out: *mut u64,
    );

    /// Writes a block buffer's address: `layer`, `tree`, `typ` and `keypair`, and zero chain and hash words.
    fn adrs(buf: Buf, layer: u32, tree: u64, typ: u64, keypair: u32);
    /// Port A of `F` and of `H`.
    fn mid_f(w: &Work) -> *const u64;
    fn mid_h(w: &Work) -> *const u64;
    /// Writes every byte that stays fixed for a batch.
    fn prepare<P: Params>(w: &Work);
    /// Takes `PK.seed` for one signature.
    fn seed(w: &Work, seed: *const u64);
    /// `H_msg(R, PK.seed, PK.root, 0x00 ‖ 0x00 ‖ M)` into the digest buffer, for `M` of `P::MSG` bytes.
    fn digest<P: Params>(w: &Work, pk: *const u64, m: *const u64, r: *const u64);
    /// `T_l` of the values in `buf`, `blocks` blocks, into `out`.
    fn t_hash(w: &Work, buf: Buf, blocks: usize, out: *mut u64);
}

/// The chain-step and tree loops of a family whose `F` and `H` calls are `$f` and `$h`, on `$n`-byte values copied
/// by `$copy`. A call keeps every register but `ra`, so the ports stay in `a0` to `a2` across a loop.
#[cfg(feature = "projected-calls")]
macro_rules! loops {
    ($n:literal, $copy:ident, $f:ident, $h:ident) => {
        #[inline(always)]
        fn chains(
            mid: *const u64,
            block: $crate::buf::Buf,
            sig: *const u64,
            ends: *mut u64,
            len: usize,
            digits: &$crate::slh::verify::Digits,
        ) {
            $crate::slh::verify::walk::<Self>(mid, block, sig, ends, len, digits, |mid, block, from, end| {
                debug_assert!(from < 15);
                #[cfg(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none"))]
                // SAFETY: as for one call; each call reads and writes only its ports and changes no register but
                // `ra`, and the loop writes only the hash address byte of `block`.
                unsafe {
                    core::arch::asm!(
                        "beq {j}, {last}, 2f",
                        "1:",
                        "sb {j}, {hash}(a1)",
                        "jal ra, {f}",
                        "addi {j}, {j}, 1",
                        "bne {j}, {last}, 1b",
                        "2:",
                        "sb {last}, {hash}(a1)",
                        "mv a2, {end}",
                        "jal ra, {f}",
                        f = sym $crate::calls::$f,
                        hash = const Self::HASH,
                        j = inout(reg) u64::from(from) => _,
                        last = in(reg) 14u64,
                        end = in(reg) end,
                        in("a0") mid,
                        in("a1") block,
                        inout("a2") block.wrapping_add(Self::VALUES) => _,
                        out("ra") _,
                    );
                }
                #[cfg(not(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none")))]
                for j in from..15 {
                    // SAFETY: the hash address byte is inside the buffer.
                    unsafe { block.cast::<u8>().add(Self::HASH).write_volatile(j as u8) };
                    let d = if j == 14 { end } else { block.wrapping_add(Self::VALUES) };
                    // SAFETY: `walk` passes the state, the `F` buffer and a chain end, of the call's widths.
                    unsafe { $crate::calls::call_a_b_d!($f, mid, block, d) };
                }
            });
        }

        /// A level writes its node where the next level's bit puts it; the sibling then goes to the other slot,
        /// `2 left + n - node`.
        #[inline(always)]
        fn fold<const IB: usize>(
            mid: *const u64,
            block: *mut u64,
            x: u64,
            height: u64,
            auth: *const u64,
            out: *mut u64,
        ) {
            debug_assert!(height >= 2 && (1..=3).contains(&IB));
            #[cfg(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none"))]
            // SAFETY: `block` is an `H` buffer whose two adjacent slots at `left` hold one value each, and
            // `sub a2, k, a2` selects the slot opposite `a2`. Each of the `height` iterations copies one `n`-byte node
            // of `auth` into that slot, writes the height and index bytes of `block`, and hashes into the slot of the
            // next level's bit, except the last, which writes `n / 8` words to `out`. Each call reads and writes only
            // its ports and changes no register but `ra`.
            unsafe {
                let left = block.wrapping_add(Self::VALUES);
                let node = left.wrapping_add($n / 8 * (x & 1) as usize);
                core::arch::asm!(
                    "1:",
                    "sub a2, {k}, a2",
                    "mv a0, {auth}",
                    "jal ra, {copy}",
                    "addi {auth}, {auth}, {nb}",
                    "sb {level}, {chain}(a1)",
                    "srli {x}, {x}, 1",
                    "sb {x}, {hash}(a1)",
                    ".if {ib} > 1",
                    "srli {t}, {x}, 8",
                    "sb {t}, {hash1}(a1)",
                    ".endif",
                    ".if {ib} > 2",
                    "srli {t}, {x}, 16",
                    "sb {t}, {hash2}(a1)",
                    ".endif",
                    ".if {nb} == 24",
                    "andi {t}, {x}, 1",
                    "neg {t}, {t}",
                    "andi {t}, {t}, {nb}",
                    ".else",
                    "slli {t}, {x}, {log}",
                    "andi {t}, {t}, {nb}",
                    ".endif",
                    "add a2, {left}, {t}",
                    "mv a0, {mid}",
                    "jal ra, {h}",
                    "addi {level}, {level}, 1",
                    "bne {level}, {height}, 1b",
                    "sub a2, {k}, a2",
                    "mv a0, {auth}",
                    "jal ra, {copy}",
                    "sb {level}, {chain}(a1)",
                    "srli {x}, {x}, 1",
                    "sb {x}, {hash}(a1)",
                    ".if {ib} > 1",
                    "srli {t}, {x}, 8",
                    "sb {t}, {hash1}(a1)",
                    ".endif",
                    ".if {ib} > 2",
                    "srli {t}, {x}, 16",
                    "sb {t}, {hash2}(a1)",
                    ".endif",
                    "mv a0, {mid}",
                    "mv a2, {out}",
                    "jal ra, {h}",
                    copy = sym $crate::calls::$copy,
                    h = sym $crate::calls::$h,
                    nb = const $n,
                    log = const ($n as u32).trailing_zeros(),
                    ib = const IB,
                    chain = const Self::CHAIN,
                    hash = const Self::HASH,
                    hash1 = const Self::HASH - 1,
                    hash2 = const Self::HASH - 2,
                    k = in(reg) (left as usize) * 2 + $n,
                    left = in(reg) left,
                    mid = in(reg) mid,
                    height = in(reg) height,
                    out = in(reg) out,
                    auth = inout(reg) auth => _,
                    x = inout(reg) x => _,
                    level = inout(reg) 1u64 => _,
                    t = out(reg) _,
                    out("a0") _,
                    in("a1") block,
                    inout("a2") node => _,
                    out("ra") _,
                );
            }
            #[cfg(not(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none")))]
            $crate::slh::verify::fold_with::<Self, IB>(
                // SAFETY: `fold_with` passes the state, the `H` buffer and a slot of it or `out`.
                |a, b, d| unsafe { $crate::calls::call_a_b_d!($h, a, b, d) },
                mid,
                block,
                x,
                height,
                auth,
                out,
            );
        }
    };
}
#[cfg(feature = "projected-calls")]
pub(super) use loops;

/// [`Hashes::chains`] around `steps(mid, block, from, end)`, which walks the value in the `F` buffer `block` from
/// step `from`, below 15, and writes the chain end to `end`.
#[inline(always)]
pub(super) fn walk<C: Hashes>(
    mid: *const u64,
    block: Buf,
    sig: *const u64,
    ends: *mut u64,
    len: usize,
    digits: &Digits,
    steps: impl Fn(*const u64, *mut u64, u32, *mut u64),
) {
    let nw = C::N / 8;
    each_digit(digits, len, |i, from| {
        let (value, end) = (sig.wrapping_add(nw * i), ends.wrapping_add(nw * i));
        if from == 15 {
            C::copy(value, end);
        } else {
            C::copy(value, block.at(C::VALUES));
            block.put_byte(C::CHAIN, i as u8);
            steps(mid, block.at(0), from, end);
        }
    });
}

/// The base-16 digits of a chain set: the message digest's words, then for SLH-DSA the checksum's three digits,
/// in the word after them.
pub type Digits = [u64; 5];

/// Calls `f(i, d_i)` for the first `len` digits of `digits`, read in byte order with each byte's high nibble first.
#[inline(always)]
pub(super) fn each_digit(digits: &Digits, len: usize, mut f: impl FnMut(usize, u32)) {
    const NIBBLES: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    for (lane, &word) in digits.iter().enumerate().take(len.div_ceil(16)) {
        let mut word = (word >> 4) & NIBBLES | (word & NIBBLES) << 4;
        for i in 16 * lane..len.min(16 * (lane + 1)) {
            f(i, (word & 15) as u32);
            word >>= 4;
        }
    }
}

/// The tree fold through the `H` call `h`, as [`Hashes::fold`] specifies: a level writes its node where the next
/// level's bit puts it, and copies the sibling to the other slot.
#[cfg(not(all(
    feature = "projected-calls",
    target_arch = "riscv64",
    target_os = "none"
)))]
#[inline(always)]
pub(super) fn fold_with<C: Hashes, const IB: usize>(
    h: impl Fn(*const u64, *const u64, *mut u64),
    mid: *const u64,
    block: *mut u64,
    x: u64,
    height: u64,
    auth: *const u64,
    out: *mut u64,
) {
    let (nw, left) = (C::N / 8, block.wrapping_add(C::VALUES));
    let (mut x, mut auth) = (x, auth);
    for level in 1..=height {
        C::copy(auth, left.wrapping_add(nw * (1 - (x & 1)) as usize));
        auth = auth.wrapping_add(nw);
        x >>= 1;
        // SAFETY: the height and index bytes are inside the buffer.
        unsafe {
            block.cast::<u8>().add(C::CHAIN).write_volatile(level as u8);
            for k in 0..IB {
                block
                    .cast::<u8>()
                    .add(C::HASH - k)
                    .write_volatile((x >> (8 * k)) as u8);
            }
        }
        let node = if level == height {
            out
        } else {
            left.wrapping_add(nw * (x & 1) as usize)
        };
        h(mid, block, node);
    }
}

/// An SLH-DSA parameter set (FIPS 205, Table 2): the hash family, the hypertree height `h`, its layers `d`, the FORS
/// tree height `a` and the FORS trees `k`. Everything else follows.
pub trait Params {
    type Hashes: Hashes;
    const H: usize;
    const D: usize;
    const A: usize;
    const K: usize;

    const N: usize = <Self::Hashes as Hashes>::N;
    const NW: usize = Self::N / 8;
    /// Bytes of the message `M` that `H_msg` hashes after `0x00 ‖ 0x00`.
    const MSG: usize = MESSAGE_LEN;
    const H_PRIME: usize = Self::H / Self::D;
    const LEN: usize = 2 * Self::N + 3;
    const PK: usize = 2 * Self::N;
    const SIGNATURE: usize =
        Self::N * (1 + Self::K * (Self::A + 1) + Self::D * (Self::LEN + Self::H_PRIME));
    /// Digest bytes: the FORS indices, the tree index, the leaf index (Algorithm 20).
    const MD: usize = (Self::K * Self::A).div_ceil(8);
    const TREE_BITS: usize = Self::H - Self::H_PRIME;
    const TREE_BYTES: usize = Self::TREE_BITS.div_ceil(8);
    const LEAF_BYTES: usize = Self::H_PRIME.div_ceil(8);
    const M: usize = Self::MD + Self::TREE_BYTES + Self::LEAF_BYTES;
    /// Blocks of `T_len` and of `T_k`.
    const LEN_BLOCKS: usize = (<Self::Hashes as Hashes>::T_FIXED + Self::LEN * Self::N)
        .div_ceil(<Self::Hashes as Hashes>::BLOCK);
    const K_BLOCKS: usize = (<Self::Hashes as Hashes>::T_FIXED + Self::K * Self::N)
        .div_ceil(<Self::Hashes as Hashes>::BLOCK);
    /// Bytes of a FORS leaf's tree index, and of a FORS node's from level 1 up.
    const FORS_LEAF_BYTES: usize = bytes_of((Self::K << Self::A) - 1);
    const FORS_INDEX_BYTES: usize = bytes_of(((Self::K << Self::A) - 1) >> 1);
}

const fn bytes_of(value: usize) -> usize {
    (usize::BITS - value.leading_zeros()).div_ceil(8) as usize
}

pub(super) const WOTS_HASH: u64 = 0;
pub(super) const WOTS_PK: u64 = 1;
pub(super) const TREE: u64 = 2;
pub(super) const FORS_TREE: u64 = 3;
pub(super) const FORS_ROOTS: u64 = 4;

pub(super) const T_LEN_WORDS: usize = 296;
pub(super) const T_K_WORDS: usize = 168;

pub(super) struct Buffers {
    seed: [u64; 16],
    mid256: [u64; 4],
    mid512: [u64; 8],
    mgf_mid: [u64; 8],
    state: [u64; 25],
    node: [u64; 4],
    f: [u64; 17],
    h: [u64; 17],
    inner: [u64; 32],
    mgf: [u64; 32],
    digest: [u64; 8],
    t_len: [u64; T_LEN_WORDS],
    t_k: [u64; T_K_WORDS],
}

/// The buffers of one batch. A family uses those it needs.
pub struct Work<'a> {
    pub(super) seed: Buf,
    pub(super) mid256: Buf,
    pub(super) mid512: Buf,
    pub(super) mgf_mid: Buf,
    pub(super) state: Buf,
    pub(super) node: Buf,
    pub(super) f: Buf,
    pub(super) h: Buf,
    pub(super) inner: Buf,
    pub(super) mgf: Buf,
    pub(super) digest: Buf,
    pub(super) t_len: Buf,
    pub(super) t_k: Buf,
    storage: PhantomData<&'a mut Buffers>,
}

impl<'a> Work<'a> {
    /// Places the buffers in `buffers` and writes every byte that stays fixed for the batch.
    pub(super) fn new<P: Params>(buffers: &'a mut MaybeUninit<Buffers>) -> Self {
        let base = buffers.as_mut_ptr();
        macro_rules! buf {
            ($($field:ident),*) => {
                Self {
                    // SAFETY: fields of `buffers`, which the work borrows for its lifetime.
                    $($field: Buf::of(unsafe { &raw mut (*base).$field }),)*
                    storage: PhantomData,
                }
            };
        }
        let w = buf!(
            seed, mid256, mid512, mgf_mid, state, node, f, h, inner, mgf, digest, t_len, t_k
        );
        P::Hashes::prepare::<P>(&w);
        w
    }
}

/// Batch verification for the set `P`; see [`super`] for the framing.
pub fn verify_batch<P: Params>(claims: &Input<'_>, advice: &Input<'_>) -> Option<[u8; 32]> {
    const {
        let block = <P::Hashes as Hashes>::BLOCK;
        assert!(P::LEN_BLOCKS * block / 8 < T_LEN_WORDS && P::K_BLOCKS * block / 8 < T_K_WORDS);
        assert!(P::H_PRIME <= 9 && P::FORS_LEAF_BYTES <= 3 && P::M <= 64);
        assert!(P::PK.is_multiple_of(8) && P::SIGNATURE.is_multiple_of(8) && P::MSG == MESSAGE_LEN);
    }
    let mut buffers = MaybeUninit::uninit();
    let w = Work::new::<P>(&mut buffers);
    super::batch(
        claims,
        advice,
        P::PK,
        P::SIGNATURE,
        |claims, vk, msg, advice, sig| {
            let (Some(pk), Some(m), Some(sig)) = (
                claims.words(vk / 8, 2 * P::NW),
                claims.words(msg / 8, MESSAGE_LEN / 8),
                advice.words(sig / 8, P::SIGNATURE / 8),
            ) else {
                return false;
            };
            verify::<P>(&w, pk, m.as_ptr(), sig.as_ptr())
        },
    )
}

/// Whether `sig` signs the message of `P::MSG` bytes at `m` under `pk = PK.seed ‖ PK.root`.
pub(super) fn verify<P: Params>(w: &Work, pk: &[u64], m: *const u64, sig: *const u64) -> bool {
    let nw = P::NW;
    P::Hashes::seed(w, pk.as_ptr());
    P::Hashes::digest::<P>(w, pk.as_ptr(), m, sig);

    let bytes = |from: usize, len: usize| {
        (from..from + len).fold(0u64, |v, b| v << 8 | u64::from(w.digest.byte(b)))
    };
    let mut tree = bytes(P::MD, P::TREE_BYTES) & u64::MAX >> (64 - P::TREE_BITS);
    let leaf_mask = (1 << P::H_PRIME) - 1;
    let mut leaf = (bytes(P::MD + P::TREE_BYTES, P::LEAF_BYTES) & leaf_mask) as u32;

    fors::<P>(w, sig.wrapping_add(nw), tree, leaf);
    let mut at = sig.wrapping_add(nw * (1 + P::K * (P::A + 1)));
    for layer in 0..P::D as u32 {
        if layer > 0 {
            leaf = (tree & leaf_mask) as u32;
            tree >>= P::H_PRIME;
        }
        xmss::<P>(w, at, layer, tree, leaf);
        at = at.wrapping_add(nw * (P::LEN + P::H_PRIME));
    }
    (0..nw).all(|k| w.node.word(k) == pk[nw + k])
}

/// `fors_pkFromSig` (Algorithm 17) into the node buffer: the FORS signature at `sig`, the address of layer 0.
/// Inlined like [`chains`] without the proposed epoch 2 calls.
#[cfg_attr(feature = "projected-calls", inline(never))]
#[cfg_attr(not(feature = "projected-calls"), inline(always))]
fn fors<P: Params>(w: &Work, sig: *const u64, tree: u64, leaf: u32) {
    let (nw, hash) = (P::NW, <P::Hashes as Hashes>::HASH);
    P::Hashes::adrs(w.f, 0, tree, FORS_TREE, leaf);
    P::Hashes::adrs(w.h, 0, tree, FORS_TREE, leaf);
    P::Hashes::adrs(w.t_k, 0, tree, FORS_ROOTS, leaf);
    let (mid_f, values) = (P::Hashes::mid_f(w), <P::Hashes as Hashes>::VALUES);
    let mut sk = sig;
    let mut root = w.t_k.at(values);
    for i in 0..P::K {
        let bit = i * P::A;
        let at = bit / 8;
        let window = u32::from(w.digest.byte(at)) << 16
            | u32::from(w.digest.byte(at + 1)) << 8
            | u32::from(w.digest.byte(at + 2));
        let index = window >> (24 - P::A - bit % 8) & ((1 << P::A) - 1);
        let x = (i as u32) << P::A | index;
        for k in 0..P::FORS_LEAF_BYTES {
            w.f.put_byte(hash - k, (x >> (8 * k)) as u8);
        }
        P::Hashes::copy(sk, w.f.at(values));
        P::Hashes::f(mid_f, w.f.at(0), w.h.at(values + nw * (x & 1) as usize));
        match P::FORS_INDEX_BYTES {
            1 => fold::<P, 1>(w, x, P::A, sk.wrapping_add(nw), root),
            2 => fold::<P, 2>(w, x, P::A, sk.wrapping_add(nw), root),
            _ => fold::<P, 3>(w, x, P::A, sk.wrapping_add(nw), root),
        }
        sk = sk.wrapping_add(nw * (P::A + 1));
        root = root.wrapping_add(nw);
    }
    P::Hashes::t_hash(w, w.t_k, P::K_BLOCKS, w.node.at(0));
}

/// `xmss_pkFromSig` (Algorithm 11) of the node buffer into the node buffer: the XMSS signature at `sig`.
/// Inlined like [`chains`] without the proposed epoch 2 calls.
#[cfg_attr(feature = "projected-calls", inline(never))]
#[cfg_attr(not(feature = "projected-calls"), inline(always))]
fn xmss<P: Params>(w: &Work, sig: *const u64, layer: u32, tree: u64, leaf: u32) {
    let (nw, values) = (P::NW, <P::Hashes as Hashes>::VALUES);
    P::Hashes::adrs(w.f, layer, tree, WOTS_HASH, leaf);
    P::Hashes::adrs(w.t_len, layer, tree, WOTS_PK, leaf);
    P::Hashes::adrs(w.h, layer, tree, TREE, 0);
    chains::<P>(w, sig);
    P::Hashes::t_hash(
        w,
        w.t_len,
        P::LEN_BLOCKS,
        w.h.at(values + nw * (leaf & 1) as usize),
    );
    fold::<P, 1>(
        w,
        leaf,
        P::H_PRIME,
        sig.wrapping_add(nw * P::LEN),
        w.node.at(0),
    );
}

/// `wots_pkFromSig` (Algorithm 8) up to `T_len`: the chain ends of the node buffer's digits into the `T_len` buffer.
/// The build on the proposed epoch 2 calls keeps it a function of its own, so that measurements attribute its rows.
#[cfg_attr(feature = "projected-calls", inline(never))]
#[cfg_attr(not(feature = "projected-calls"), inline(always))]
fn chains<P: Params>(w: &Work, sig: *const u64) {
    let nw = P::NW;
    let sum: u32 = (0..nw).map(|k| nibble_sum(w.node.word(k))).sum();
    let checksum = u64::from(15 * 2 * P::N as u32 - sum);
    let mut digits = [0; 5];
    for (k, digit) in digits.iter_mut().enumerate().take(nw) {
        *digit = w.node.word(k);
    }
    // The checksum's three digits, most significant first, in the byte and nibble order of `each_digit`.
    digits[nw] = checksum >> 4 | (checksum & 15) << 12;
    let ends = w.t_len.at(<P::Hashes as Hashes>::VALUES);
    P::Hashes::chains(P::Hashes::mid_f(w), w.f, sig, ends, P::LEN, &digits);
}

/// The root over `height` levels from the node in the `H` buffer's slot for bit 0 of `x`, with the siblings from
/// `auth`, written to `out`. The tree index takes `IB` bytes from level 1 up.
#[inline(always)]
fn fold<P: Params, const IB: usize>(
    w: &Work,
    x: u32,
    height: usize,
    auth: *const u64,
    out: *mut u64,
) {
    w.h.put(<P::Hashes as Hashes>::CHAIN / 8, 0);
    P::Hashes::fold::<IB>(
        P::Hashes::mid_h(w),
        w.h.at(0),
        u64::from(x),
        height as u64,
        auth,
        out,
    );
}
