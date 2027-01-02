//! FAEST v3 batch verifier for all twelve parameter sets.
//!
//! Claims are `count` (`u64` LE), then `pk || message` (76 bytes) per claim. Each stream ends in
//! zero padding to an 8-byte word and the `PQSIG` (`END`) marker, which defines its logical end;
//! any trailing I/O-region capacity bytes beyond `END` are ignored.
//!
//! Verifier transcript and VOLE hashing follow `faest-ref`
//! (https://github.com/faest-sign/faest-ref): `faest_impl.c` and `vole_hash.c` at `v3.1.1`
//! (`33f1f7c8c106cddc7a495e7bb49f0ea118b18061`).
//! Copyright (c) 2023-2026 Sebastian Ramacher, AIT Austrian Institute of Technology
//! Changed: rewritten in `no_std` Rust for batch guest verification with static scratch and powers-table hashing.

use super::*;
pub use crate::calls::W_MAX;
use field::{F, PowersTable};
use pq_sig_guest::{
    END,
    keccak::{Input, keccak256_prefix},
};
use shake::hash;

pub static ZERO_WORD: u64 = 0;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
macro_rules! call3 {
    ($f:path, $a0:expr, $a1:expr, $a2:expr) => {{
        let a0: *const u64 = $a0;
        let a1: *const u64 = $a1;
        let a2: *mut u64 = $a2;
        core::arch::asm!(
            "jal ra, {f}",
            f = sym $f,
            in("a0") a0,
            in("a1") a1,
            in("a2") a2,
            out("ra") _,
        );
    }};
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
macro_rules! call3 {
    ($f:path, $a0:expr, $a1:expr, $a2:expr) => {{
        $f($a0, $a1, $a2);
    }};
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
macro_rules! call2 {
    ($f:path, $a0:expr, $a2:expr) => {{
        let a0: *const u64 = $a0;
        let a2: *mut u64 = $a2;
        core::arch::asm!(
            "jal ra, {f}",
            f = sym $f,
            in("a0") a0,
            in("a2") a2,
            out("ra") _,
        );
    }};
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
macro_rules! call2 {
    ($f:path, $a0:expr, $a2:expr) => {{
        $f($a0, core::ptr::null(), $a2);
    }};
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
macro_rules! call_absorb168 {
    ($state:expr, $block:expr) => {{
        let a0: *mut u64 = $state;
        let a1: *const u64 = $block;
        core::arch::asm!(
            "jal ra, {f}",
            f = sym crate::calls::absorb168,
            in("a0") a0,
            in("a1") a1,
            out("ra") _,
        );
    }};
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
macro_rules! call_absorb168 {
    ($state:expr, $block:expr) => {{
        crate::calls::absorb168($state, $block, core::ptr::null_mut());
    }};
}

#[path = "constraints.rs"]
mod constraints;
#[path = "field.rs"]
mod field;
#[path = "shake.rs"]
mod shake;
#[path = "vole.rs"]
mod vole;

const B: usize = N * 8;
const LIVE: usize = B * 8 - GRIND;
const SHORT: usize = LIVE / TAU;
const LONG_TREES: usize = LIVE % TAU;
const L: usize = (TAU + LONG_TREES) << SHORT;
const MAX_DEPTH: usize = SHORT + (LONG_TREES != 0) as usize;
const MSG: usize = 76;
const MASKS: usize = 10;
const COM_WORDS: usize = if IS_EM { 2 * N } else { 3 * N };
const COM_BYTES: usize = COM_WORDS * 8;
const CORRECTIONS: usize = (TAU - 1) * (ELL / 8) + GATES / 8 * MASKS;
const DECOM: usize = (TAU * (if IS_EM { 2 } else { 3 }) + OPEN) * B;
pub const SIGNATURE: usize = CORRECTIONS + 4 * B + ELL / 8 + 6 * B + DECOM + B + 20;

const _: () = assert!(
    W_MAX == 512 || N == 2,
    "FAEST-192 and FAEST-256 parameter sets require FAEST_W_MAX=512"
);
const _: () = assert!(STREAM == 2 * (ELL + MASKS * MAX_DEPTH).div_ceil(128));
const _: () = assert!(DATA.len() == (2 * LIVE + 2 * GATES + 16) * B + TAU * 8);
const fn table<const M: usize>(offset: usize) -> [F; M] {
    let mut out = [F([0; N]); M];
    let mut i = 0;
    while i < M * B {
        out[i / B].0[i % B / 8] |= (DATA[offset + i] as u64) << (8 * (i % 8));
        i += 1;
    }
    out
}

type Seed = [u64; N];
type Column = [u64; STREAM];
const WITNESS_WORDS: usize = ELL.div_ceil(64);
const STATE_BYTES: usize = 4 * NST;
const STATE_BITS: usize = 32 * NST;
const ZK1_LEN: usize = ELL + 1 + 8 * SBOX_WORDS;
const ZK2_LEN: usize = BETA * (ROUNDS / 2) * STATE_BYTES;

#[repr(align(8))]
pub(super) struct Aligned<const M: usize>(pub [u8; M]);

#[repr(C)]
struct Commitments {
    slots: [[u64; COM_WORDS]; 1 << MAX_DEPTH],
    tail_pad: [u64; 21],
}

#[repr(C)]
struct Columns {
    /// Entry 0 is the guard slot for tree 0's `U`; entries `1..=LIVE` are the live columns.
    raw: [Column; LIVE + 1],
}

impl Columns {
    #[inline(always)]
    fn cols(&self) -> &[Column] {
        &self.raw[1..]
    }

    #[inline(always)]
    fn uv_ptr(&mut self, start: usize) -> *mut u64 {
        // SAFETY: `start < LIVE`, and tree `i` writes `depth(i) + 1` columns starting at `raw[start]`.
        unsafe { self.raw.as_mut_ptr().add(start).cast() }
    }
}

struct Scratch {
    nodes: [Seed; 2 * L],
    leaf_keys: [Seed; 1 << MAX_DEPTH],
    leaf_x0: [Seed; 1 << MAX_DEPTH],
    leaf_tmp: [u64; 512],
    tmp_b: [u64; 512],
    opening_seeds: [Seed; OPEN],
    hidden_coms: [[u64; COM_WORDS]; TAU],
    corr_buf: [u64; WITNESS_WORDS],
    columns: Columns,
    commitments: Commitments,
    col_heads: [F; LIVE],
    labels: [F; GATES],
    gate_bits: [u64; GATES],
    rows: [F; ELL + MASKS],
    keys: [F; STATE_BITS * (ROUNDS + 1)],
    powers: PowersTable,
    zk_buf1: [F; ZK1_LEN],
    zk_buf2: [F; ZK2_LEN],
}

/// Extract `n` little-endian 64-bit words starting at `byte_off` inside aligned `words` into `dst`.
///
/// # Safety
/// `dst` must be 8-byte aligned and valid for writing `n` `u64` words. Caller guarantees
/// `byte_off + 8 * n <= 8 * words.len()` (and if `byte_off % 8 != 0`, `words` has at least one
/// trailing word such as the stream `END` marker).
#[inline(always)]
unsafe fn extract_words_ptr(words: &[u64], byte_off: usize, dst: *mut u64, n: usize) {
    let wi = byte_off >> 3;
    let rem = byte_off & 7;
    if rem == 0 {
        assert!(wi + n <= words.len());
        // SAFETY: `wi + n <= words.len()` and caller guarantees `dst` is valid for `n` words.
        unsafe {
            core::ptr::copy_nonoverlapping(words.as_ptr().add(wi), dst, n);
        }
    } else {
        assert!(wi + n < words.len());
        let sh = (rem * 8) as u32;
        let rsh = 64 - sh;
        // SAFETY: `wi + n < words.len()` guarantees `words[wi..=wi + n]` is in bounds.
        unsafe {
            let mut sp = words.as_ptr().add(wi);
            let mut dp = dst;
            let mut cur = sp.read();
            let pairs = n >> 1;
            let end2 = dp.add(pairs << 1);
            while dp != end2 {
                let next0 = sp.add(1).read();
                let next1 = sp.add(2).read();
                dp.write((cur >> sh) | (next0 << rsh));
                dp.add(1).write((next0 >> sh) | (next1 << rsh));
                cur = next1;
                sp = sp.add(2);
                dp = dp.add(2);
            }
            if (n & 1) != 0 {
                let next = sp.add(1).read();
                dp.write((cur >> sh) | (next << rsh));
            }
        }
    }
}

/// Extract `dst.len()` little-endian 64-bit words starting at `byte_off` inside aligned `words`.
/// Caller guarantees `byte_off + 8 * dst.len() <= 8 * words.len()` (and if `byte_off % 8 != 0`,
/// `words` has at least one trailing word such as the stream `END` marker).
#[inline(always)]
fn extract_words(words: &[u64], byte_off: usize, dst: &mut [u64]) {
    // SAFETY: `dst` is 8-byte aligned and valid for writing `dst.len()` words.
    unsafe { extract_words_ptr(words, byte_off, dst.as_mut_ptr(), dst.len()) }
}

/// Verify a batch of FAEST signatures and return the Keccak-256 digest of the claim prefix.
///
/// `END` marks the logical end of both `input` and `advice`; alignment padding before `END` must
/// be zero, while trailing I/O-region capacity bytes after `END` are ignored.
pub fn verify_batch(input: &Input<'_>, advice: &Input<'_>) -> Option<[u8; 32]> {
    let count = usize::try_from(input.array::<1>(0)?[0]).ok()?;
    let end = count.checked_mul(PK + MSG)?.checked_add(8)?;
    let signatures = count.checked_mul(SIGNATURE)?;
    for (stream, len) in [(input, end), (advice, signatures)] {
        if stream.array::<1>(len.div_ceil(8))?[0] != END
            || stream.bytes()[len..len.next_multiple_of(8)]
                .iter()
                .any(|&b| b != 0)
        {
            return None;
        }
    }
    #[cfg(not(target_os = "none"))]
    // SAFETY: Scratch consists only of integers. All-zero is valid.
    let scratch = &mut *unsafe { Box::<Scratch>::new_zeroed().assume_init() };
    #[cfg(target_os = "none")]
    let scratch = {
        static mut WORK: Scratch = Scratch {
            nodes: [[0; N]; 2 * L],
            leaf_keys: [[0; N]; 1 << MAX_DEPTH],
            leaf_x0: [[0; N]; 1 << MAX_DEPTH],
            leaf_tmp: [0; 512],
            tmp_b: [0; 512],
            opening_seeds: [[0; N]; OPEN],
            hidden_coms: [[0; COM_WORDS]; TAU],
            corr_buf: [0; WITNESS_WORDS],
            columns: Columns {
                raw: [[0; STREAM]; LIVE + 1],
            },
            commitments: Commitments {
                slots: [[0; COM_WORDS]; 1 << MAX_DEPTH],
                tail_pad: [0; 21],
            },
            col_heads: [F([0; N]); LIVE],
            labels: [F([0; N]); GATES],
            gate_bits: [0; GATES],
            rows: [F([0; N]); ELL + MASKS],
            keys: [F([0; N]); STATE_BITS * (ROUNDS + 1)],
            powers: PowersTable::zeroed(),
            zk_buf1: [F([0; N]); ZK1_LEN],
            zk_buf2: [F([0; N]); ZK2_LEN],
        };
        let work = &raw mut WORK;
        // SAFETY: the bare-metal entry runs once, single threaded, without interrupts.
        unsafe { &mut *work }
    };
    // SAFETY: `Input::bytes()` is backed by aligned `u64` words of length at least `advice.len() / 8`.
    let advice_words = unsafe {
        core::slice::from_raw_parts(advice.bytes().as_ptr().cast::<u64>(), advice.len() / 8)
    };
    for (sig_idx, (claim, sig)) in input.bytes()[8..end]
        .as_chunks::<{ PK + MSG }>()
        .0
        .iter()
        .zip(advice.bytes()[..signatures].as_chunks::<SIGNATURE>().0)
        .enumerate()
    {
        verify_one(claim, sig, advice_words, sig_idx * SIGNATURE, scratch)?;
    }
    Some(keccak256_prefix(input, end))
}

#[inline(always)]
fn grinding_ok(bits: F) -> bool {
    bits.0[N - 1] >> (64 - GRIND) == 0
}

#[cfg(test)]
pub const CHALLENGE_BYTES: usize = B;
#[cfg(test)]
pub const GRIND_BITS: usize = GRIND;

#[cfg(test)]
pub fn check_grinding(challenge: &[u8]) -> bool {
    grinding_ok(F::read(challenge))
}

#[inline(never)]
fn verify_one(
    claim: &[u8],
    sig: &[u8],
    advice_words: &[u64],
    sig_off: usize,
    s: &mut Scratch,
) -> Option<()> {
    let (corrections, rest) = sig.split_at(CORRECTIONS);
    let (ut, rest) = rest.split_at(4 * B);
    let (d, rest) = rest.split_at(ELL / 8);
    let (proof, rest) = rest.split_at(6 * B);
    let (opening, rest) = rest.split_at(DECOM);
    let (challenge, rest) = rest.split_at(B);
    let (pre, ctr) = rest.split_at(16);
    let bits = F::read(challenge);
    if !grinding_ok(bits) {
        return None;
    }
    let mu = Aligned(hash::<{ 2 * B }>(8, &[claim]));
    let iv = hash::<16>(4, &[pre, &mu.0]);
    let _ = (opening, d);
    let (com_raw, delta) = vole::reconstruct(s, bits, advice_words, sig_off, iv)?;
    let com = Aligned(com_raw);
    let c1 = Aligned(hash::<{ 8 * B + 8 }>(9, &[&mu.0, &com.0, corrections, pre]));
    let v = Aligned(vole_hash(s, &c1.0, ut, delta));
    let c2 = Aligned(hash::<{ 3 * B + 8 }>(10, &[&c1.0, ut, &v.0, d]));
    let d_off = sig_off + CORRECTIONS + 4 * B;
    let a0 = constraints::evaluate(s, &claim[..PK], delta, advice_words, d_off, &c2.0, proof);
    let c3 = hash::<B>(11, &[&c2.0, bytes(&a0.0), proof, ctr]);
    (c3 == challenge).then_some(())
}

fn bytes(words: &[u64]) -> &[u8] {
    // SAFETY: all bytes of a u64 are initialized, and the slice borrows the original words.
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), core::mem::size_of_val(words)) }
}

#[inline(never)]
fn vole_hash(s: &mut Scratch, seed: &[u8], ut: &[u8], delta: F) -> [u8; 4 * B] {
    let factors: [F; 5] = core::array::from_fn(|i| F::read(&seed[(4 + i) * B..]));
    let y = field::horner_5(&mut s.powers, &s.rows[..ELL + 6], &factors);
    let mut out = [0; 4 * B];
    for (i, dst) in out.as_chunks_mut::<B>().0.iter_mut().enumerate() {
        let v = F::read(&seed[i * B..]).mul(y[0])
            ^ y[i + 1]
            ^ s.rows[ELL + 6 + i]
            ^ delta.mul(F::read(&ut[i * B..]));
        dst.copy_from_slice(bytes(&v.0));
    }
    out
}
