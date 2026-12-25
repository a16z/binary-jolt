//! The proposed epoch 2 calls (Keccak block hash and absorb with offset, SHA-256 and SHA-512 update and derive,
//! BLAKE2s and BLAKE2b update, bulk copy and XOR) as software functions, until the instructions exist.
//!
//! With the `projected-calls` feature, on the bare-metal guest each call `name` is a trampoline that saves and
//! restores every register it uses except `ra` around the C-ABI body `__call_name`, so a call site is one
//! `jal ra, name` with the ports' addresses in `x10` (A), `x11` (B) and `x12` (D) (`call_a_b_d!`, `call_a_b!`,
//! `call_a_d!`). A call then costs one row at its site, as the instruction will, and every row of the trampoline and
//! the body belongs to the call. Each trampoline also writes its name to the section `.pq_sig.calls`, which is not
//! loaded and which the linker keeps only with the trampoline's code, so that a measurement knows which calls to
//! expect without the symbol table. Without the feature, and on the host, a call site calls the body directly. Each
//! body reads all of its inputs before it writes, so a destination that overlaps a port still sees RAM from before
//! the call.
//!
//! A call's ports must be aligned and valid for the words that it uses, every word that it reads must be
//! initialized, and the port that it writes (A for an update or an absorb, D otherwise) must be writable. The call
//! macros expand to unsafe code, so each call site sits in an `unsafe` block that states why its ports meet this.
//!
//! Names carry the call's parameters: `sha256_derive_O_W` is SHA-256 derive `[o, w]`, `keccak_block_O_W` the Keccak
//! block hash `[o, w]`, `keccak_absorb_O` the absorb with offset `[o]`, `copy_N` and `xor_N` the bulk calls on `n`
//! words.

use core::mem::MaybeUninit;

use crate::keccak::{State, permute, permute_block};

macro_rules! call {
    ($(#[doc = $doc:literal])* $name:ident, |$a:ident, $b:ident, $d:ident| $body:block) => {
        #[cfg(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none"))]
        const _: () = {
            #[inline(never)]
            #[unsafe(export_name = concat!("__call_", stringify!($name)))]
            unsafe extern "C" fn body($a: *const u64, $b: *const u64, $d: *mut u64) $body
            let _ = body as unsafe extern "C" fn(*const u64, *const u64, *mut u64);
        };
        #[cfg(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none"))]
        core::arch::global_asm!(concat!(
            ".section .text.", stringify!($name), ",\"ax\",@progbits\n",
            ".globl ", stringify!($name), "\n",
            ".type ", stringify!($name), ",@function\n",
            stringify!($name), ":\n",
            "addi sp, sp, -128\n",
            "sd ra, 0(sp)\n",
            "sd t0, 8(sp)\n", "sd t1, 16(sp)\n", "sd t2, 24(sp)\n",
            "sd t3, 32(sp)\n", "sd t4, 40(sp)\n", "sd t5, 48(sp)\n", "sd t6, 56(sp)\n",
            "sd a0, 64(sp)\n", "sd a1, 72(sp)\n", "sd a2, 80(sp)\n", "sd a3, 88(sp)\n",
            "sd a4, 96(sp)\n", "sd a5, 104(sp)\n", "sd a6, 112(sp)\n", "sd a7, 120(sp)\n",
            "call __call_", stringify!($name), "\n",
            "ld ra, 0(sp)\n",
            "ld t0, 8(sp)\n", "ld t1, 16(sp)\n", "ld t2, 24(sp)\n",
            "ld t3, 32(sp)\n", "ld t4, 40(sp)\n", "ld t5, 48(sp)\n", "ld t6, 56(sp)\n",
            "ld a0, 64(sp)\n", "ld a1, 72(sp)\n", "ld a2, 80(sp)\n", "ld a3, 88(sp)\n",
            "ld a4, 96(sp)\n", "ld a5, 104(sp)\n", "ld a6, 112(sp)\n", "ld a7, 120(sp)\n",
            "addi sp, sp, 128\n",
            "ret\n",
            ".size ", stringify!($name), ", .-", stringify!($name), "\n",
            ".pushsection .pq_sig.calls,\"o\",@progbits,", stringify!($name), "\n",
            ".asciz \"", stringify!($name), "\"\n",
            ".popsection\n",
        ));
        #[cfg(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none"))]
        unsafe extern "C" {
            $(#[doc = $doc])*
            pub fn $name(a: *const u64, b: *const u64, d: *mut u64);
        }
        #[cfg(not(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none")))]
        $(#[doc = $doc])*
        ///
        /// # Safety
        /// The ports must meet the contract of the [module](self).
        #[inline(never)]
        pub unsafe extern "C-unwind" fn $name($a: *const u64, $b: *const u64, $d: *mut u64) $body
    };
}

/// One call with ports A, B and D: `call_a_b_d!(name, a, b, d)` with `a`, `b` of type `*const u64` and `d` of type
/// `*mut u64`, in an `unsafe` block.
macro_rules! call_a_b_d {
    ($f:ident, $a:expr, $b:expr, $d:expr) => {{
        let (a, b, d): (*const u64, *const u64, *mut u64) = ($a, $b, $d);
        #[cfg(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none"))]
        core::arch::asm!("jal ra, {f}", f = sym $crate::calls::$f, in("a0") a, in("a1") b, in("a2") d, out("ra") _);
        #[cfg(not(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none")))]
        $crate::calls::$f(a, b, d);
    }};
}

/// One call with ports A and B: `call_a_b!(name, a, b)`, in an `unsafe` block.
macro_rules! call_a_b {
    ($f:ident, $a:expr, $b:expr) => {{
        let (a, b): (*const u64, *const u64) = ($a, $b);
        #[cfg(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none"))]
        core::arch::asm!("jal ra, {f}", f = sym $crate::calls::$f, in("a0") a, in("a1") b, out("ra") _);
        #[cfg(not(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none")))]
        $crate::calls::$f(a, b, core::ptr::null_mut());
    }};
}

/// One call with ports A and D: `call_a_d!(name, a, d)`, in an `unsafe` block.
macro_rules! call_a_d {
    ($f:ident, $a:expr, $d:expr) => {{
        let (a, d): (*const u64, *mut u64) = ($a, $d);
        #[cfg(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none"))]
        core::arch::asm!("jal ra, {f}", f = sym $crate::calls::$f, in("a0") a, in("a2") d, out("ra") _);
        #[cfg(not(all(feature = "projected-calls", target_arch = "riscv64", target_os = "none")))]
        $crate::calls::$f(a, core::ptr::null(), d);
    }};
}

pub(crate) use {call_a_b, call_a_b_d, call_a_d};

/// `N` words from `port`.
#[inline(always)]
unsafe fn read<const N: usize>(port: *const u64) -> [u64; N] {
    let mut words = [0; N];
    for (k, word) in words.iter_mut().enumerate() {
        // SAFETY: the caller passes a port of at least `N` words.
        *word = unsafe { port.add(k).read_volatile() };
    }
    words
}

/// `words` to `port`.
#[inline(always)]
unsafe fn write<const N: usize>(port: *mut u64, words: &[u64; N]) {
    for (k, &word) in words.iter().enumerate() {
        // SAFETY: the caller passes a port of at least `N` words.
        unsafe { port.add(k).write_volatile(word) };
    }
}

/// The `N` words that start `o` bytes after `port`, read from `N + 1` words when `o` is not zero (rule 6).
#[inline(always)]
unsafe fn read_offset<const N: usize, const O: u32>(port: *const u64) -> [u64; N] {
    const { assert!(O < 8) };
    let mut words = [0; N];
    // SAFETY: the caller passes a port of `N` words, or `N + 1` when `O` is not zero.
    let mut low = unsafe { port.read_volatile() };
    for (k, word) in words.iter_mut().enumerate() {
        if O == 0 {
            *word = low;
            if k + 1 < N {
                // SAFETY: as above.
                low = unsafe { port.add(k + 1).read_volatile() };
            }
        } else {
            // SAFETY: as above.
            let high = unsafe { port.add(k + 1).read_volatile() };
            *word = low >> (8 * O) | high << (64 - 8 * O);
            low = high;
        }
    }
    words
}

/// The 64 round constants, one block of 16 rounds per row.
const SHA256_K: [[u32; 16]; 4] = [
    [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
    ],
    [
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
    ],
    [
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
    ],
    [
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ],
];

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// SHA-256 words from RAM words: each word holds two big-endian 32-bit words, the first in its low half.
#[inline(always)]
fn split_be<const N: usize, const M: usize>(words: &[u64; N]) -> [u32; M] {
    const { assert!(M == 2 * N) };
    core::array::from_fn(|k| ((words[k / 2] >> (32 * (k % 2))) as u32).swap_bytes())
}

#[inline(always)]
fn join_be<const N: usize, const M: usize>(words: &[u32; M]) -> [u64; N] {
    const { assert!(M == 2 * N) };
    core::array::from_fn(|k| {
        u64::from(words[2 * k].swap_bytes()) | u64::from(words[2 * k + 1].swap_bytes()) << 32
    })
}

/// The SHA-256 compression function (FIPS 180-4, 6.2.2) on RV64I: a 32-bit word doubled into both halves of a
/// register rotates with one shift, the 16-word schedule is unrolled into locals, and `Maj` reuses the previous
/// round's `a ^ b`.
#[inline(never)]
pub(crate) fn compress256(state: &mut [u32; 8], block: &[u32; 16]) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    let [
        mut w0,
        mut w1,
        mut w2,
        mut w3,
        mut w4,
        mut w5,
        mut w6,
        mut w7,
        mut w8,
        mut w9,
        mut w10,
        mut w11,
        mut w12,
        mut w13,
        mut w14,
        mut w15,
    ] = *block;
    let mut x: u32;
    let mut y = b ^ c;

    macro_rules! round {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:expr, $k:expr,
         $ab:ident, $bc:ident) => {{
            let eu = u64::from($e);
            let ex = eu | (eu << 32);
            let s1 = ((ex >> 6) ^ (ex >> 11) ^ (ex >> 25)) as u32;
            let ch = $g ^ ($e & ($f ^ $g));
            let t1 = $h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add($k)
                .wrapping_add($w);
            let au = u64::from($a);
            let ax = au | (au << 32);
            let s0 = ((ax >> 2) ^ (ax >> 13) ^ (ax >> 22)) as u32;
            $ab = $a ^ $b;
            let maj = $b ^ ($ab & $bc);
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(s0).wrapping_add(maj);
        }};
    }

    macro_rules! step {
        ($w0:ident, $w1:ident, $w9:ident, $w14:ident) => {{
            let u1 = u64::from($w1);
            let x1 = u1 | (u1 << 32);
            let s0 = ((x1 >> 7) ^ (x1 >> 18) ^ (u1 >> 3)) as u32;
            let u14 = u64::from($w14);
            let x14 = u14 | (u14 << 32);
            let s1 = ((x14 >> 17) ^ (x14 >> 19) ^ (u14 >> 10)) as u32;
            $w0 = $w0.wrapping_add(s0).wrapping_add($w9).wrapping_add(s1);
            $w0
        }};
    }

    round!(a, b, c, d, e, f, g, h, w0, SHA256_K[0][0], x, y);
    round!(h, a, b, c, d, e, f, g, w1, SHA256_K[0][1], y, x);
    round!(g, h, a, b, c, d, e, f, w2, SHA256_K[0][2], x, y);
    round!(f, g, h, a, b, c, d, e, w3, SHA256_K[0][3], y, x);
    round!(e, f, g, h, a, b, c, d, w4, SHA256_K[0][4], x, y);
    round!(d, e, f, g, h, a, b, c, w5, SHA256_K[0][5], y, x);
    round!(c, d, e, f, g, h, a, b, w6, SHA256_K[0][6], x, y);
    round!(b, c, d, e, f, g, h, a, w7, SHA256_K[0][7], y, x);
    round!(a, b, c, d, e, f, g, h, w8, SHA256_K[0][8], x, y);
    round!(h, a, b, c, d, e, f, g, w9, SHA256_K[0][9], y, x);
    round!(g, h, a, b, c, d, e, f, w10, SHA256_K[0][10], x, y);
    round!(f, g, h, a, b, c, d, e, w11, SHA256_K[0][11], y, x);
    round!(e, f, g, h, a, b, c, d, w12, SHA256_K[0][12], x, y);
    round!(d, e, f, g, h, a, b, c, w13, SHA256_K[0][13], y, x);
    round!(c, d, e, f, g, h, a, b, w14, SHA256_K[0][14], x, y);
    round!(b, c, d, e, f, g, h, a, w15, SHA256_K[0][15], y, x);

    for k in &SHA256_K[1..] {
        let x0 = step!(w0, w1, w9, w14);
        round!(a, b, c, d, e, f, g, h, x0, k[0], x, y);
        let x1 = step!(w1, w2, w10, w15);
        round!(h, a, b, c, d, e, f, g, x1, k[1], y, x);
        let x2 = step!(w2, w3, w11, w0);
        round!(g, h, a, b, c, d, e, f, x2, k[2], x, y);
        let x3 = step!(w3, w4, w12, w1);
        round!(f, g, h, a, b, c, d, e, x3, k[3], y, x);
        let x4 = step!(w4, w5, w13, w2);
        round!(e, f, g, h, a, b, c, d, x4, k[4], x, y);
        let x5 = step!(w5, w6, w14, w3);
        round!(d, e, f, g, h, a, b, c, x5, k[5], y, x);
        let x6 = step!(w6, w7, w15, w4);
        round!(c, d, e, f, g, h, a, b, x6, k[6], x, y);
        let x7 = step!(w7, w8, w0, w5);
        round!(b, c, d, e, f, g, h, a, x7, k[7], y, x);
        let x8 = step!(w8, w9, w1, w6);
        round!(a, b, c, d, e, f, g, h, x8, k[8], x, y);
        let x9 = step!(w9, w10, w2, w7);
        round!(h, a, b, c, d, e, f, g, x9, k[9], y, x);
        let x10 = step!(w10, w11, w3, w8);
        round!(g, h, a, b, c, d, e, f, x10, k[10], x, y);
        let x11 = step!(w11, w12, w4, w9);
        round!(f, g, h, a, b, c, d, e, x11, k[11], y, x);
        let x12 = step!(w12, w13, w5, w10);
        round!(e, f, g, h, a, b, c, d, x12, k[12], x, y);
        let x13 = step!(w13, w14, w6, w11);
        round!(d, e, f, g, h, a, b, c, x13, k[13], y, x);
        let x14 = step!(w14, w15, w7, w12);
        round!(c, d, e, f, g, h, a, b, x14, k[14], x, y);
        let x15 = step!(w15, w0, w8, w13);
        round!(b, c, d, e, f, g, h, a, x15, k[15], y, x);
    }

    for (word, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *word = word.wrapping_add(value);
    }
}

/// The SHA-512 compression function (FIPS 180-4, 6.4.2), with the message schedule in a ring of 16 words.
fn compress512(state: &mut [u64; 8], mut w: [u64; 16]) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for t in 0..80 {
        if t >= 16 {
            let (w15, w2) = (w[(t + 1) % 16], w[(t + 14) % 16]);
            let s0 = w15.rotate_right(1) ^ w15.rotate_right(8) ^ (w15 >> 7);
            let s1 = w2.rotate_right(19) ^ w2.rotate_right(61) ^ (w2 >> 6);
            w[t % 16] = w[t % 16]
                .wrapping_add(s0)
                .wrapping_add(w[(t + 9) % 16])
                .wrapping_add(s1);
        }
        let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA512_K[t])
            .wrapping_add(w[t % 16]);
        let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
    }
    for (word, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *word = word.wrapping_add(value);
    }
}

/// SHA-256 of the state at `a` and the 64-byte block `o` bytes after `b`: the new state's eight words.
#[inline(always)]
unsafe fn sha256<const O: u32>(a: *const u64, b: *const u64) -> [u64; 4] {
    // SAFETY: the caller passes A[4] and B[8], or B[9] for an offset.
    let (state, block) = unsafe { (read::<4>(a), read_offset::<8, O>(b)) };
    let mut state: [u32; 8] = split_be(&state);
    compress256(&mut state, &split_be(&block));
    join_be(&state)
}

/// SHA-512 of the state at `a` and the 128-byte block `o` bytes after `b`.
#[inline(always)]
unsafe fn sha512<const O: u32>(a: *const u64, b: *const u64) -> [u64; 8] {
    // SAFETY: the caller passes A[8] and B[16], or B[17] for an offset.
    let (state, block) = unsafe { (read::<8>(a), read_offset::<16, O>(b)) };
    let mut state = state.map(u64::swap_bytes);
    compress512(&mut state, block.map(u64::swap_bytes));
    state.map(u64::swap_bytes)
}

call!(
    /// SHA-256 update: A[4] read and overwritten with `compress(A, B)`; B[8] the block.
    sha256_update,
    |a, b, _d| {
        // SAFETY: A[4] and B[8].
        unsafe {
            let state = sha256::<0>(a, b);
            write(a.cast_mut(), &state);
        }
    }
);

call!(
    /// SHA-512 update: A[8] read and overwritten with `compress(A, B)`; B[16] the block.
    sha512_update,
    |a, b, _d| {
        // SAFETY: A[8] and B[16].
        unsafe {
            let state = sha512::<0>(a, b);
            write(a.cast_mut(), &state);
        }
    }
);

macro_rules! sha256_derive {
    ($($name:ident $o:literal $w:literal),* $(,)?) => {$(
        call!(
            /// SHA-256 derive `[o, w]`: D[w] ← the first `w` words of `compress(A[4], block)`, the block the 64
            /// bytes `o` bytes after B.
            $name,
            |a, b, d| {
                // SAFETY: A[4], B[8 or 9] and D[w].
                unsafe {
                    let state = sha256::<$o>(a, b);
                    write::<$w>(d, state.first_chunk().unwrap_unchecked());
                }
            }
        );
    )*};
}

sha256_derive!(
    sha256_derive_0_4 0 4,
    sha256_derive_2_2 2 2,
    sha256_derive_2_3 2 3,
    sha256_derive_2_4 2 4,
    sha256_derive_5_4 5 4,
    sha256_derive_6_2 6 2,
);

macro_rules! sha512_derive {
    ($($name:ident $o:literal $w:literal),* $(,)?) => {$(
        call!(
            /// SHA-512 derive `[o, w]`: D[w] ← the first `w` words of `compress(A[8], block)`, the block the 128
            /// bytes `o` bytes after B.
            $name,
            |a, b, d| {
                // SAFETY: A[8], B[16 or 17] and D[w].
                unsafe {
                    let state = sha512::<$o>(a, b);
                    write::<$w>(d, state.first_chunk().unwrap_unchecked());
                }
            }
        );
    )*};
}

sha512_derive!(
    sha512_derive_0_8 0 8,
    sha512_derive_2_3 2 3,
    sha512_derive_2_4 2 4,
    sha512_derive_2_8 2 8,
);

const BLAKE2_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

/// The BLAKE2s initialization vector (RFC 7693, 2.6).
pub const BLAKE2S_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

/// The BLAKE2b initialization vector (RFC 7693, 2.6).
pub const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// The final-block flag of a BLAKE2 update: bit 0 of the flag word. The instruction's linear check rejects a word
/// with any other bit set, so the software call fails on one.
#[inline(always)]
fn final_flag(word: u64) -> bool {
    if word >> 1 != 0 {
        panic!("BLAKE2 flag word with bits above bit 0");
    }
    word == 1
}

/// BLAKE2s update: A[4] the state `h` (eight little-endian 32-bit words) read and overwritten; B[10] eight block
/// words, the 64-bit byte counter and the flag word (RFC 7693, 3.2).
fn blake2s_compress(h: &mut [u32; 8], m: &[u32; 16], t: u64, last: bool) {
    let mut v: [u32; 16] = core::array::from_fn(|k| if k < 8 { h[k] } else { BLAKE2S_IV[k - 8] });
    v[12] ^= t as u32;
    v[13] ^= (t >> 32) as u32;
    if last {
        v[14] = !v[14];
    }
    let g = |v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32| {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(12);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(8);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(7);
    };
    for s in &BLAKE2_SIGMA {
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for (k, word) in h.iter_mut().enumerate() {
        *word ^= v[k] ^ v[k + 8];
    }
}

fn blake2b_compress(h: &mut [u64; 8], m: &[u64; 16], t: [u64; 2], last: bool) {
    let mut v: [u64; 16] = core::array::from_fn(|k| if k < 8 { h[k] } else { BLAKE2B_IV[k - 8] });
    v[12] ^= t[0];
    v[13] ^= t[1];
    if last {
        v[14] = !v[14];
    }
    let g = |v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64| {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(32);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(24);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(63);
    };
    for r in 0..12 {
        let s = &BLAKE2_SIGMA[r % 10];
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for (k, word) in h.iter_mut().enumerate() {
        *word ^= v[k] ^ v[k + 8];
    }
}

call!(
    /// BLAKE2s update: A[4] the state, read and overwritten; B[10] eight block words, the byte counter and the flag
    /// word, whose bit 0 is the final-block flag and whose other bits must be zero.
    blake2s_update,
    |a, b, _d| {
        // SAFETY: A[4] and B[10].
        unsafe {
            let (state, input) = (read::<4>(a), read::<10>(b));
            let mut h: [u32; 8] = core::array::from_fn(|k| (state[k / 2] >> (32 * (k % 2))) as u32);
            let m: [u32; 16] = core::array::from_fn(|k| (input[k / 2] >> (32 * (k % 2))) as u32);
            blake2s_compress(&mut h, &m, input[8], final_flag(input[9]));
            let out: [u64; 4] = core::array::from_fn(|k| u64::from(h[2 * k]) | u64::from(h[2 * k + 1]) << 32);
            write(a.cast_mut(), &out);
        }
    }
);

call!(
    /// BLAKE2b update: A[8] the state, read and overwritten; B[19] sixteen block words, the two counter words (low
    /// first) and the flag word.
    blake2b_update,
    |a, b, _d| {
        // SAFETY: A[8] and B[19].
        unsafe {
            let (mut h, input) = (read::<8>(a), read::<19>(b));
            let m: &[u64; 16] = input.first_chunk().unwrap_unchecked();
            blake2b_compress(&mut h, m, [input[16], input[17]], final_flag(input[18]));
            write(a.cast_mut(), &h);
        }
    }
);

macro_rules! keccak_block {
    ($($name:ident $o:literal $w:literal),* $(,)?) => {$(
        call!(
            /// Keccak block hash `[o, w]`: the state is the 136 bytes `o` bytes after A, then 64 zero bytes; D[w] ←
            /// the first `w` lanes of Keccak-f of it.
            $name,
            |a, _b, d| {
                // SAFETY: A[17 or 18] and D[w].
                unsafe {
                    let mut state = MaybeUninit::uninit();
                    let state = permute_block(&mut state, read_offset::<17, $o>(a));
                    write::<$w>(d, state.first_chunk().unwrap_unchecked());
                }
            }
        );
    )*};
}

keccak_block!(
    keccak_block_0_2 0 2,
    keccak_block_0_4 0 4,
    keccak_block_2_3 2 3,
    keccak_block_6_3 6 3,
);

macro_rules! keccak_absorb {
    ($($name:ident $o:literal),* $(,)?) => {$(
        call!(
            /// Keccak absorb with offset `[o]`: A[25] ← Keccak-f(A XOR (block ‖ 64 zero bytes)), the block the 136
            /// bytes `o` bytes after B.
            $name,
            |a, b, _d| {
                // SAFETY: A[25] and B[18].
                unsafe {
                    let block = read_offset::<17, $o>(b);
                    let mut state: State = read(a);
                    for (lane, word) in state.iter_mut().zip(block) {
                        *lane ^= word;
                    }
                    permute(&mut state);
                    write(a.cast_mut(), &state);
                }
            }
        );
    )*};
}

keccak_absorb!(keccak_absorb_6 6);

macro_rules! bulk {
    ($($copy:ident $xor:ident $n:literal),* $(,)?) => {$(
        call!(
            /// Bulk copy: D[n] ← A[n], as `memmove`.
            $copy,
            |a, _b, d| {
                // SAFETY: A[n] and D[n].
                unsafe { write::<$n>(d, &read::<$n>(a)) }
            }
        );
        call!(
            /// Bulk XOR: D[n] ^= A[n].
            $xor,
            |a, _b, d| {
                // SAFETY: A[n] and D[n].
                unsafe {
                    let mut words = read::<$n>(a);
                    let old = read::<$n>(d);
                    for (word, old) in words.iter_mut().zip(old) {
                        *word ^= old;
                    }
                    write(d, &words);
                }
            }
        );
    )*};
}

bulk!(
    copy_2 xor_2 2,
    copy_3 xor_3 3,
    copy_4 xor_4 4,
    copy_8 xor_8 8,
    copy_16 xor_16 16,
    copy_25 xor_25 25,
);
