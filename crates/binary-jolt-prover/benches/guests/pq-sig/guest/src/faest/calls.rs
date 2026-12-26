//! Proposed epoch 2 batched calls, run here as software functions.
//!
//! Written from FIPS 197 (AES), NIST SP 800-38A (CTR mode), FIPS 202 (Keccak/SHAKE128), and the
//! proposed epoch 2 call interface alone (not adapted from `faest-ref`).
//!
//! # Calling and memory convention
//!
//! Each call takes up to three 8-byte-aligned memory ports whose base addresses pass in `a0`
//! (Port A), `a1` (Port B), and `a2` (Port D), with no register results. Every active port spans
//! at most [`W_MAX`] 64-bit words (`256` or `512`, chosen at build time by `FAEST_W_MAX`). Each
//! call reads all input words before writing any output word, so ports may overlap arbitrarily.
//! Calls with a write mode either overwrite Port D or XOR into it (`_xor` suffix).
//!
//! On `riscv64` bare-metal, every call is exported through a register-preserving trampoline that
//! saves and restores `ra`, `t0..t6`, and `a0..a7` around the C-ABI body, so a `jal ra, sym` call
//! site modifies no register except `ra`.
//!
//! # Call families
//!
//! - `aes_grid` (`aes{128,192,256}_g{k}_{j}_{delta}`, overwrite): `k` in `{1, 2, 4, 8, 16, 32,
//!   64}`, `j` in `1..=19`, `delta` in `{0, 1}`, key size `nw` in `{2, 3, 4}` words. Port A reads
//!   `k * nw` words (`k` contiguous keys); Port B reads 2 words (base 128-bit counter/tweak as
//!   four little-endian `u32` lanes `[c0, c1, c2, c3]`); Port D writes `2 * k * j` words (`k` rows
//!   of `j` AES blocks). Row `i`, block `t` encrypts `[c0.wrapping_add(t), c1, c2,
//!   c3.wrapping_add(delta * i)]` under key `i`.
//! - `gather` (`gather_{w}_{c}_{s}_{L}[_xor]`, overwrite or XOR-write): `w, c` in `1..=4`, `s` in
//!   `0..=63`, `L >= 1`. Port A spans `((L - 1) * s + c) * w` words; Port B is unused; Port D
//!   spans `L * c * w` words. For each `i` in `0..L`, copies or XORs `c * w` words from
//!   `A[i * s * w .. i * s * w + c * w]` into `D[i * c * w .. (i + 1) * c * w]`. Setting `s = 0`
//!   broadcasts one `c * w`-word item `L` times; `w = c = s = 1` is bulk copy or bulk XOR of `L`
//!   words.
//! - `transpose` (`trans_{m}_{k}[_xor]`, overwrite or XOR-write): `m, k >= 1`, `wa = ceil(k / 64)`,
//!   `wd = ceil(m / 64)`. Port A reads an `m x k` row-major LSB-first bit-matrix (`m * wa` words,
//!   bits `>= k` ignored); Port B is unused; Port D receives the `k x m` transpose (`k * wd`
//!   words, bits `>= m` cleared on overwrite and preserved on XOR-write).
//! - `gf2_matmul` (`matmul_{m}_{k}_{p}[_xor]`, overwrite or XOR-write): `m, k` in `1..=128`, `p`
//!   in `1..=63` or a positive multiple of `64`, `wa = ceil(k / 64)`, `wb = ceil(p / 64)`. Port A
//!   reads an `m x k` bit-matrix (`m * wa` words, bits `>= k` ignored); Port B reads a `k x p`
//!   bit-matrix (`k * wb` words, bits `>= p` ignored); Port D receives `A * B` over `GF(2)`
//!   (`m * wb` words, bits `>= p` cleared on overwrite and preserved on XOR-write).
//! - Binary-field vector calls (`n` in `{2, 3, 4}`, `L` in `1..=128`, overwrite or XOR-write):
//!   each product is carry-less polynomial multiplication over `GF(2)[y]` reduced modulo
//!   `y^{64 * width} + p`, where the 64-bit low polynomial `p` sits in the final word of Port A
//!   (`p = 0` truncates to `width` words):
//!   - `scale` (`scale_{n}_{L}[_xor]`): A has `n + 1` words (`a` then `p`), B has `L * n` words,
//!     D receives `L * n` words (`a * B[i] mod (y^{64n} + p)`).
//!   - `scale_wide` (`scalew_{n}_{L}[_xor]`): A has `3n + 1` words (`a` then `p`), B has `L * n`
//!     words, D receives `L * 3n` words (`a * B[i] mod (y^{192n} + p)`).
//!   - `mul` (`fmul_{n}_{L}[_xor]`): A has `L * n + 1` words (`A[0..L]` then `p`), B has `L * n`
//!     words, D receives `L * n` words (`A[i] * B[i] mod (y^{64n} + p)`).
//!   - `dot` (`fdot_{n}_{L}[_xor]`): A has `L * n + 1` words (`A[0..L]` then `p`), B has `L * n`
//!     words, D receives `n` words (`XOR_{i=0..L} A[i] * B[i] mod (y^{64n} + p)`).
//! - `absorb168`: Port A reads and overwrites a 25-word Keccak-f[1600] state; Port B reads a
//!   21-word SHAKE128 rate block; Port D is unused. Computes `A <- Keccak-f[1600](A ^ (B || 0^4))`.

use core::mem::MaybeUninit;

/// Maximum port span in 64-bit words (`256` or `512`), selected at build time via `FAEST_W_MAX`.
pub const W_MAX: usize = match option_env!("FAEST_W_MAX") {
    Some(s)
        if s.len() == 3
            && s.as_bytes()[0] == b'2'
            && s.as_bytes()[1] == b'5'
            && s.as_bytes()[2] == b'6' =>
    {
        256
    }
    _ => 512,
};

/// Fail compilation when any active port span of a selected call exceeds the active [`W_MAX`].
pub const fn assert_w_max(spans: [usize; 3]) {
    assert!(
        spans[0] <= W_MAX && spans[1] <= W_MAX && spans[2] <= W_MAX,
        "selected call port span exceeds active FAEST_W_MAX"
    );
}

const MAX_PORT_WORDS: usize = 512;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
static mut SNAP: [[u64; MAX_PORT_WORDS]; 3] = [[0; MAX_PORT_WORDS]; 3];

#[inline(always)]
unsafe fn copy_volatile(src: *const u64, dst: *mut u64, len: usize) {
    let mut i = 0;
    while i < len {
        // SAFETY: caller guarantees `src..src+len` and `dst..dst+len` are valid aligned ranges.
        unsafe { dst.add(i).write_volatile(src.add(i).read()) };
        i += 1;
    }
}

#[inline(always)]
unsafe fn zero_volatile(dst: *mut u64, len: usize) {
    let mut i = 0;
    while i < len {
        // SAFETY: caller guarantees `dst..dst+len` is a valid aligned range.
        unsafe { dst.add(i).write_volatile(0) };
        i += 1;
    }
}

const fn double(x: u8) -> u8 {
    (x << 1) ^ (0x1b & (x >> 7).wrapping_neg())
}

const fn sbox() -> [u8; 256] {
    let mut s = [0; 256];
    let mut p = 1u8;
    let mut q = 1u8;
    s[0] = 99;
    loop {
        s[p as usize] =
            q ^ q.rotate_left(1) ^ q.rotate_left(2) ^ q.rotate_left(3) ^ q.rotate_left(4) ^ 99;
        p ^= double(p);
        // Multiply q by the inverse of 3 in the AES byte field.
        q ^= q << 1;
        q ^= q << 2;
        q ^= q << 4;
        q ^= (q >> 7).wrapping_neg() & 9;
        if p == 1 {
            return s;
        }
    }
}
const S: [u8; 256] = sbox();
pub const SBOX: [u8; 256] = S;

const fn rounds() -> [[u32; 256]; 4] {
    let mut t = [[0; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let x = S[i];
        let v = u32::from_le_bytes([double(x), x, x, x ^ double(x)]);
        let mut r = 0;
        while r < 4 {
            t[r][i] = v.rotate_left(8 * r as u32);
            r += 1;
        }
        i += 1;
    }
    t
}
static T: [[u32; 256]; 4] = rounds();

#[inline(always)]
fn substitute(x: u32) -> u32 {
    u32::from_le_bytes(x.to_le_bytes().map(|b| S[b as usize]))
}

#[inline(always)]
fn expand_key<const NK: usize, const RK: usize>(
    key: &[u32; NK],
    keys: &mut [MaybeUninit<u32>; RK],
) {
    for (k, &w) in keys[..NK].iter_mut().zip(key) {
        k.write(w);
    }
    let mut rc = 1u8;
    for i in NK..RK {
        // SAFETY: the schedule has initialized exactly the prefix `0..i`.
        let (mut w, prev) = unsafe { (keys[i - 1].assume_init(), keys[i - NK].assume_init()) };
        if i % NK == 0 {
            w = substitute(w.rotate_right(8)) ^ u32::from(rc);
            rc = double(rc);
        } else if NK > 6 && i % NK == 4 {
            w = substitute(w);
        }
        keys[i].write(prev ^ w);
    }
}

#[inline(always)]
fn encrypt(mut x: [u32; 4], keys: &[u32]) -> [u64; 2] {
    for i in 0..4 {
        x[i] ^= keys[i];
    }
    for k in keys[4..keys.len() - 4].as_chunks::<4>().0 {
        x = core::array::from_fn(|i| {
            k[i] ^ T[0][x[i] as u8 as usize]
                ^ T[1][(x[(i + 1) % 4] >> 8) as u8 as usize]
                ^ T[2][(x[(i + 2) % 4] >> 16) as u8 as usize]
                ^ T[3][(x[(i + 3) % 4] >> 24) as u8 as usize]
        });
    }
    let mut y = [0; 4];
    for i in 0..4 {
        let b = [
            x[i] as u8,
            (x[(i + 1) % 4] >> 8) as u8,
            (x[(i + 2) % 4] >> 16) as u8,
            (x[(i + 3) % 4] >> 24) as u8,
        ];
        y[i] = substitute(u32::from_le_bytes(b)) ^ keys[keys.len() - 4 + i];
    }
    [
        u64::from(y[0]) | (u64::from(y[1]) << 32),
        u64::from(y[2]) | (u64::from(y[3]) << 32),
    ]
}

#[inline(always)]
fn clmul64(a: u64, mut b: u64) -> (u64, u64) {
    let mut lo = a & 0u64.wrapping_sub(b & 1);
    let mut hi = 0u64;
    b >>= 1;
    let mut i = 1u32;
    while b != 0 {
        let m = 0u64.wrapping_sub(b & 1);
        lo ^= (a << i) & m;
        hi ^= (a >> (64 - i)) & m;
        b >>= 1;
        i += 1;
    }
    (lo, hi)
}

#[inline(always)]
unsafe fn poly_mul_reduce<const N: usize, const M: usize>(
    a: &[u64],
    b: &[u64],
    p: u64,
    out: *mut u64,
) {
    let mut prod = MaybeUninit::<[u64; 16]>::uninit();
    let pr = prod.as_mut_ptr().cast::<u64>();
    // SAFETY: `N + M <= 16` for every admitted shape (`N <= 12`, `M <= 4`); `out` holds `N` words.
    unsafe {
        zero_volatile(pr, N + M);
        let mut bi = 0;
        while bi < M {
            let bw = b[bi];
            let mut ai = 0;
            while ai < N {
                let (lo, hi) = clmul64(a[ai], bw);
                let idx = ai + bi;
                pr.add(idx).write(pr.add(idx).read() ^ lo);
                pr.add(idx + 1).write(pr.add(idx + 1).read() ^ hi);
                ai += 1;
            }
            bi += 1;
        }
        let mut hi_idx = N + M;
        while hi_idx > N {
            hi_idx -= 1;
            let w = pr.add(hi_idx).read();
            if w != 0 && p != 0 {
                let (lo, hi) = clmul64(w, p);
                pr.add(hi_idx - N).write(pr.add(hi_idx - N).read() ^ lo);
                pr.add(hi_idx - N + 1)
                    .write(pr.add(hi_idx - N + 1).read() ^ hi);
            }
        }
        let mut k = 0;
        while k < N {
            out.add(k).write(pr.add(k).read());
            k += 1;
        }
    }
}

/// Export a software call whose RISC-V entry preserves every register except `ra`, along with a
/// companion type carrying its `[A, B, D]` port spans in 64-bit words.
macro_rules! call_fn {
    ($name:ident, $spans:expr, |$a:ident, $b:ident, $d:ident| $body:block) => {
        call_fn!($name, $spans, |$a: *const u64, $b, $d| $body);
    };
    ($name:ident, $spans:expr, |$a:ident: $ta:ty, $b:ident, $d:ident| $body:block) => {
        #[expect(
            non_camel_case_types,
            reason = "companion span metadata shares the call symbol name"
        )]
        pub enum $name {}
        impl $name {
            pub const fn spans() -> [usize; 3] {
                $spans
            }
        }
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        const _: () = {
            #[inline(never)]
            #[unsafe(export_name = concat!("__call_impl_", stringify!($name)))]
            unsafe extern "C" fn inner($a: $ta, $b: *const u64, $d: *mut u64) $body
            let _ = inner as unsafe extern "C" fn($ta, *const u64, *mut u64);
        };
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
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
            "call __call_impl_", stringify!($name), "\n",
            "ld ra, 0(sp)\n",
            "ld t0, 8(sp)\n", "ld t1, 16(sp)\n", "ld t2, 24(sp)\n",
            "ld t3, 32(sp)\n", "ld t4, 40(sp)\n", "ld t5, 48(sp)\n", "ld t6, 56(sp)\n",
            "ld a0, 64(sp)\n", "ld a1, 72(sp)\n", "ld a2, 80(sp)\n", "ld a3, 88(sp)\n",
            "ld a4, 96(sp)\n", "ld a5, 104(sp)\n", "ld a6, 112(sp)\n", "ld a7, 120(sp)\n",
            "addi sp, sp, 128\n",
            "ret\n",
            ".size ", stringify!($name), ", .-", stringify!($name), "\n",
        ));
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        unsafe extern "C" {
            pub fn $name(a: $ta, b: *const u64, d: *mut u64);
        }
        #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
        /// # Safety
        /// All ports must be 8-byte aligned and valid for the declared call shape.
        #[inline(never)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($a: $ta, $b: *const u64, $d: *mut u64) $body
    };
}

macro_rules! with_snaps {
    ($n0:expr, $n1:expr, $n2:expr, |$s0:ident, $s1:ident, $s2:ident| $body:block) => {{
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        {
            // SAFETY: bare-metal guest is single-threaded and proposed calls never nest.
            let $s0 = unsafe { (&raw mut SNAP[0]).cast::<u64>() };
            let $s1 = unsafe { (&raw mut SNAP[1]).cast::<u64>() };
            let $s2 = unsafe { (&raw mut SNAP[2]).cast::<u64>() };
            $body
        }
        #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
        {
            let mut b0 = MaybeUninit::<[u64; $n0]>::uninit();
            let mut b1 = MaybeUninit::<[u64; $n1]>::uninit();
            let mut b2 = MaybeUninit::<[u64; $n2]>::uninit();
            let $s0 = b0.as_mut_ptr().cast::<u64>();
            let $s1 = b1.as_mut_ptr().cast::<u64>();
            let $s2 = b2.as_mut_ptr().cast::<u64>();
            $body
        }
    }};
}

macro_rules! aes_grid {
    ($name:ident, $nk:expr, $k:expr, $j:expr, $delta:expr) => {
        call_fn!($name, [$k * ($nk / 2), 2, 2 * $k * $j], |a, b, d| {
            const NK: usize = $nk;
            const NW: usize = NK / 2;
            const K: usize = $k;
            const J: usize = $j;
            const DELTA: u32 = $delta;
            const RK: usize = 4 * (NK + 7);
            const _: () = assert!(
                (K == 1 || K == 2 || K == 4 || K == 8 || K == 16 || K == 32 || K == 64)
                    && J >= 1
                    && J <= 19
                    && (DELTA == 0 || DELTA == 1)
                    && K * NW <= MAX_PORT_WORDS
                    && 2 * K * J <= MAX_PORT_WORDS
            );
            with_snaps!(K * NW, 2, 1, |s_keys, s_ctr, _s2| {
                // SAFETY: caller provides initialized aligned ranges `a[..K * NW]` and `b[..2]`,
                // and writable `d[..2 * K * J]`. The shape assertion bounds `K * NW <= MAX_PORT_WORDS`
                // and `2 * K * J <= MAX_PORT_WORDS`, so every `s_keys`, `s_ctr`, and `d` access is in
                // bounds and `s_keys` is initialized before casting each key to `&[u32; NK]`.
                unsafe {
                    copy_volatile(a, s_keys, K * NW);
                    copy_volatile(b, s_ctr, 2);
                    let base_ctr = s_ctr.cast::<[u32; 4]>().read();
                    let mut keys = [MaybeUninit::<u32>::uninit(); RK];
                    let mut i = 0;
                    while i < K {
                        let key = &*s_keys.add(i * NW).cast::<[u32; NK]>();
                        expand_key::<NK, RK>(key, &mut keys);
                        let rk = keys.as_slice().assume_init_ref();
                        let mut x = base_ctr;
                        x[3] = x[3].wrapping_add(DELTA.wrapping_mul(i as u32));
                        let mut t = 0;
                        while t < J {
                            let blk = encrypt(x, rk);
                            let out = d.add(2 * (i * J + t));
                            out.write_volatile(blk[0]);
                            out.add(1).write_volatile(blk[1]);
                            x[0] = x[0].wrapping_add(1);
                            t += 1;
                        }
                        i += 1;
                    }
                }
            });
        });
    };
}

macro_rules! gather {
    ($name:ident, $w:expr, $c:expr, $s:expr, $l:expr, $xor:expr) => {
        call_fn!(
            $name,
            [(($l - 1) * $s + $c) * $w, 0, $l * $c * $w],
            |a, _b, d| {
                const W: usize = $w;
                const C: usize = $c;
                const STRIDE: usize = $s;
                const L: usize = $l;
                const SLICE_W: usize = C * W;
                const OUT_W: usize = L * SLICE_W;
                const A_SPAN: usize = if L == 0 {
                    0
                } else {
                    ((L - 1) * STRIDE + C) * W
                };
                const _: () = assert!(
                    L >= 1
                        && C >= 1
                        && C <= 4
                        && W >= 1
                        && W <= 4
                        && STRIDE <= 63
                        && A_SPAN <= MAX_PORT_WORDS
                        && OUT_W <= MAX_PORT_WORDS
                );
                with_snaps!(OUT_W, OUT_W, 1, |s_a, s_d, _s2| {
                    // SAFETY: caller provides initialized aligned slices `a[i*STRIDE*W .. +SLICE_W]`
                    // within `A_SPAN <= MAX_PORT_WORDS`, writable `d[..OUT_W]` (also initialized
                    // before read when `$xor` is true), and `OUT_W <= MAX_PORT_WORDS` covers `s_a`
                    // and `s_d`.
                    unsafe {
                        let mut i = 0;
                        while i < L {
                            copy_volatile(a.add(i * STRIDE * W), s_a.add(i * SLICE_W), SLICE_W);
                            i += 1;
                        }
                        if $xor {
                            copy_volatile(d, s_d, OUT_W);
                            let mut k = 0;
                            while k < OUT_W {
                                d.add(k)
                                    .write_volatile(s_d.add(k).read() ^ s_a.add(k).read());
                                k += 1;
                            }
                        } else {
                            copy_volatile(s_a, d, OUT_W);
                        }
                    }
                });
            }
        );
    };
}

macro_rules! transpose {
    ($name:ident, $m:expr, $k:expr, $xor:expr) => {
        call_fn!(
            $name,
            [
                $m * ($k as usize).div_ceil(64),
                0,
                $k * ($m as usize).div_ceil(64)
            ],
            |a, _b, d| {
                const M: usize = $m;
                const K: usize = $k;
                const WA: usize = K.div_ceil(64);
                const WD: usize = M.div_ceil(64);
                const A_W: usize = M * WA;
                const D_W: usize = K * WD;
                const _: () =
                    assert!(M >= 1 && K >= 1 && A_W <= MAX_PORT_WORDS && D_W <= MAX_PORT_WORDS);
                with_snaps!(A_W, D_W, D_W, |s_a, s_d, s_out| {
                    // SAFETY: caller provides initialized aligned `a[..A_W]` and writable `d[..D_W]`
                    // (initialized before read when `$xor` is true). `A_W, D_W <= MAX_PORT_WORDS`
                    // covers `s_a`, `s_d`, and `s_out`; every bit index `j < K` and `i < M` indexes
                    // within `D_W = K * WD`.
                    unsafe {
                        copy_volatile(a, s_a, A_W);
                        if $xor {
                            copy_volatile(d, s_d, D_W);
                        }
                        zero_volatile(s_out, D_W);
                        let mut i = 0;
                        while i < M {
                            let di_w = i / 64;
                            let di_bit = 1u64 << (i % 64);
                            let mut jw = 0;
                            while jw < WA {
                                let mut word = s_a.add(i * WA + jw).read();
                                let base_j = jw * 64;
                                let rem = K - base_j;
                                if rem < 64 {
                                    word &= (1u64 << rem) - 1;
                                }
                                while word != 0 {
                                    let tz = word.trailing_zeros() as usize;
                                    let j = base_j + tz;
                                    let p = s_out.add(j * WD + di_w);
                                    p.write(p.read() | di_bit);
                                    word &= word - 1;
                                }
                                jw += 1;
                            }
                            i += 1;
                        }
                        if $xor {
                            let mut t = 0;
                            while t < D_W {
                                d.add(t)
                                    .write_volatile(s_d.add(t).read() ^ s_out.add(t).read());
                                t += 1;
                            }
                        } else {
                            copy_volatile(s_out, d, D_W);
                        }
                    }
                });
            }
        );
    };
}

macro_rules! gf2_matmul {
    ($name:ident, $m:expr, $k:expr, $p:expr, $xor:expr) => {
        call_fn!(
            $name,
            [
                $m * ($k as usize).div_ceil(64),
                $k * ($p as usize).div_ceil(64),
                $m * ($p as usize).div_ceil(64),
            ],
            |a, b, d| {
                const M: usize = $m;
                const K: usize = $k;
                const P: usize = $p;
                const WA: usize = K.div_ceil(64);
                const WB: usize = P.div_ceil(64);
                const A_W: usize = M * WA;
                const B_W: usize = K * WB;
                const D_W: usize = M * WB;
                const P_MASK: u64 = if P % 64 == 0 {
                    u64::MAX
                } else {
                    (1u64 << (P % 64)) - 1
                };
                const _: () = assert!(
                    M >= 1
                        && M <= 128
                        && K >= 1
                        && K <= 128
                        && ((P >= 1 && P <= 63) || (P > 0 && P % 64 == 0))
                        && A_W <= MAX_PORT_WORDS
                        && B_W <= MAX_PORT_WORDS
                        && D_W <= MAX_PORT_WORDS
                );
                with_snaps!(A_W, B_W, D_W, |s_a, s_b, s_d| {
                    // SAFETY: caller provides initialized aligned `a[..A_W]` and `b[..B_W]`, and
                    // writable `d[..D_W]` (initialized before read when `$xor` is true). The shape
                    // assertions bound `A_W, B_W, D_W <= MAX_PORT_WORDS`, and masking `word` to
                    // `K - base_r` bits ensures `base_r + tz < K` so every `s_b` row index is in
                    // bounds.
                    unsafe {
                        copy_volatile(a, s_a, A_W);
                        copy_volatile(b, s_b, B_W);
                        if P % 64 != 0 {
                            let mut r = 0;
                            while r < K {
                                let p_last = s_b.add(r * WB + WB - 1);
                                p_last.write(p_last.read() & P_MASK);
                                r += 1;
                            }
                        }
                        if $xor {
                            copy_volatile(d, s_d, D_W);
                        } else {
                            zero_volatile(s_d, D_W);
                        }
                        let mut i = 0;
                        while i < M {
                            let dst_row = s_d.add(i * WB);
                            let mut rw = 0;
                            while rw < WA {
                                let mut word = s_a.add(i * WA + rw).read();
                                let base_r = rw * 64;
                                let rem = K - base_r;
                                if rem < 64 {
                                    word &= (1u64 << rem) - 1;
                                }
                                while word != 0 {
                                    let tz = word.trailing_zeros() as usize;
                                    let b_row = s_b.add((base_r + tz) * WB);
                                    let mut c = 0;
                                    while c < WB {
                                        let dp = dst_row.add(c);
                                        dp.write(dp.read() ^ b_row.add(c).read());
                                        c += 1;
                                    }
                                    word &= word - 1;
                                }
                                rw += 1;
                            }
                            i += 1;
                        }
                        copy_volatile(s_d, d, D_W);
                    }
                });
            }
        );
    };
}

macro_rules! field_scale {
    ($name:ident, $n:expr, $l:expr, $xor:expr) => {
        call_fn!($name, [$n + 1, $l * $n, $l * $n], |a, b, d| {
            const N: usize = $n;
            const L: usize = $l;
            const B_W: usize = L * N;
            const _: () = assert!(
                (N == 2 || N == 3 || N == 4)
                    && L >= 1
                    && L <= 128
                    && N < MAX_PORT_WORDS
                    && B_W <= MAX_PORT_WORDS
            );
            with_snaps!(N + 1, B_W, B_W, |s_a, s_b, s_d| {
                // SAFETY: caller provides initialized aligned `a[..N + 1]` (`a` then `p`) and
                // `b[..B_W]`, and writable `d[..B_W]` (initialized before read when `$xor` is
                // true). `N + 1, B_W <= MAX_PORT_WORDS` bounds all snapshot and output accesses,
                // and `poly_mul_reduce` initializes all `N` words of `out`.
                unsafe {
                    copy_volatile(a, s_a, N + 1);
                    copy_volatile(b, s_b, B_W);
                    if $xor {
                        copy_volatile(d, s_d, B_W);
                    }
                    let av = core::slice::from_raw_parts(s_a, N);
                    let p = s_a.add(N).read();
                    let mut i = 0;
                    while i < L {
                        let bv = core::slice::from_raw_parts(s_b.add(i * N), N);
                        let mut out = MaybeUninit::<[u64; N]>::uninit();
                        let out_p = out.as_mut_ptr().cast::<u64>();
                        poly_mul_reduce::<N, N>(av, bv, p, out_p);
                        let mut k = 0;
                        while k < N {
                            let val = if $xor {
                                s_d.add(i * N + k).read() ^ out_p.add(k).read()
                            } else {
                                out_p.add(k).read()
                            };
                            d.add(i * N + k).write_volatile(val);
                            k += 1;
                        }
                        i += 1;
                    }
                }
            });
        });
    };
}

macro_rules! field_scale_wide {
    ($name:ident, $n:expr, $l:expr, $xor:expr) => {
        call_fn!($name, [3 * $n + 1, $l * $n, $l * 3 * $n], |a, b, d| {
            const N: usize = $n;
            const L: usize = $l;
            const A_W: usize = 3 * N + 1;
            const B_W: usize = L * N;
            const D_W: usize = L * 3 * N;
            const _: () = assert!(
                (N == 2 || N == 3 || N == 4)
                    && L >= 1
                    && L <= 128
                    && A_W <= MAX_PORT_WORDS
                    && B_W <= MAX_PORT_WORDS
                    && D_W <= MAX_PORT_WORDS
            );
            with_snaps!(A_W, B_W, D_W, |s_a, s_b, s_d| {
                // SAFETY: caller provides initialized aligned `a[..3 * N + 1]` (`a` then `p`) and
                // `b[..B_W]`, and writable `d[..D_W]` (initialized before read when `$xor` is
                // true). `A_W, B_W, D_W <= MAX_PORT_WORDS` covers all snapshot and output accesses,
                // and `poly_mul_reduce` initializes all `3 * N` words of `out`.
                unsafe {
                    copy_volatile(a, s_a, A_W);
                    copy_volatile(b, s_b, B_W);
                    if $xor {
                        copy_volatile(d, s_d, D_W);
                    }
                    let av = core::slice::from_raw_parts(s_a, 3 * N);
                    let p = s_a.add(3 * N).read();
                    let mut i = 0;
                    while i < L {
                        let bv = core::slice::from_raw_parts(s_b.add(i * N), N);
                        let mut out = MaybeUninit::<[u64; 3 * N]>::uninit();
                        let out_p = out.as_mut_ptr().cast::<u64>();
                        poly_mul_reduce::<{ 3 * N }, N>(av, bv, p, out_p);
                        let mut k = 0;
                        while k < 3 * N {
                            let idx = i * 3 * N + k;
                            let val = if $xor {
                                s_d.add(idx).read() ^ out_p.add(k).read()
                            } else {
                                out_p.add(k).read()
                            };
                            d.add(idx).write_volatile(val);
                            k += 1;
                        }
                        i += 1;
                    }
                }
            });
        });
    };
}

macro_rules! field_mul {
    ($name:ident, $n:expr, $l:expr, $xor:expr) => {
        call_fn!($name, [$l * $n + 1, $l * $n, $l * $n], |a, b, d| {
            const N: usize = $n;
            const L: usize = $l;
            const B_W: usize = L * N;
            const A_W: usize = B_W + 1;
            const _: () = assert!(
                (N == 2 || N == 3 || N == 4)
                    && L >= 1
                    && L <= 128
                    && A_W <= MAX_PORT_WORDS
                    && B_W <= MAX_PORT_WORDS
            );
            with_snaps!(A_W, B_W, B_W, |s_a, s_b, s_d| {
                // SAFETY: caller provides initialized aligned `a[..B_W + 1]` (`A[0..L]` then `p`)
                // and `b[..B_W]`, and writable `d[..B_W]` (initialized before read when `$xor` is
                // true). `A_W, B_W <= MAX_PORT_WORDS` bounds all snapshot and output accesses, and
                // `poly_mul_reduce` initializes all `N` words of `out`.
                unsafe {
                    copy_volatile(a, s_a, A_W);
                    copy_volatile(b, s_b, B_W);
                    if $xor {
                        copy_volatile(d, s_d, B_W);
                    }
                    let p = s_a.add(B_W).read();
                    let mut i = 0;
                    while i < L {
                        let av = core::slice::from_raw_parts(s_a.add(i * N), N);
                        let bv = core::slice::from_raw_parts(s_b.add(i * N), N);
                        let mut out = MaybeUninit::<[u64; N]>::uninit();
                        let out_p = out.as_mut_ptr().cast::<u64>();
                        poly_mul_reduce::<N, N>(av, bv, p, out_p);
                        let mut k = 0;
                        while k < N {
                            let val = if $xor {
                                s_d.add(i * N + k).read() ^ out_p.add(k).read()
                            } else {
                                out_p.add(k).read()
                            };
                            d.add(i * N + k).write_volatile(val);
                            k += 1;
                        }
                        i += 1;
                    }
                }
            });
        });
    };
}

macro_rules! field_dot {
    ($name:ident, $n:expr, $l:expr, $xor:expr) => {
        call_fn!($name, [$l * $n + 1, $l * $n, $n], |a, b, d| {
            const N: usize = $n;
            const L: usize = $l;
            const B_W: usize = L * N;
            const A_W: usize = B_W + 1;
            const _: () = assert!(
                (N == 2 || N == 3 || N == 4)
                    && L >= 1
                    && L <= 128
                    && A_W <= MAX_PORT_WORDS
                    && B_W <= MAX_PORT_WORDS
            );
            with_snaps!(A_W, B_W, N, |s_a, s_b, s_d| {
                // SAFETY: caller provides initialized aligned `a[..B_W + 1]` (`A[0..L]` then `p`)
                // and `b[..B_W]`, and writable `d[..N]` (initialized before read when `$xor` is
                // true). `A_W, B_W <= MAX_PORT_WORDS` and `2 * N <= 8` bound every access into
                // snapshots, `prod`, and `d`.
                unsafe {
                    copy_volatile(a, s_a, A_W);
                    copy_volatile(b, s_b, B_W);
                    if $xor {
                        copy_volatile(d, s_d, N);
                    }
                    let p = s_a.add(B_W).read();
                    let mut prod = MaybeUninit::<[u64; 8]>::uninit();
                    let pr = prod.as_mut_ptr().cast::<u64>();
                    zero_volatile(pr, 2 * N);
                    let mut i = 0;
                    while i < L {
                        let mut bi = 0;
                        while bi < N {
                            let bw = s_b.add(i * N + bi).read();
                            let mut ai = 0;
                            while ai < N {
                                let (lo, hi) = clmul64(s_a.add(i * N + ai).read(), bw);
                                let idx = ai + bi;
                                pr.add(idx).write(pr.add(idx).read() ^ lo);
                                pr.add(idx + 1).write(pr.add(idx + 1).read() ^ hi);
                                ai += 1;
                            }
                            bi += 1;
                        }
                        i += 1;
                    }
                    let mut hi_idx = 2 * N;
                    while hi_idx > N {
                        hi_idx -= 1;
                        let w = pr.add(hi_idx).read();
                        if w != 0 && p != 0 {
                            let (lo, hi) = clmul64(w, p);
                            pr.add(hi_idx - N).write(pr.add(hi_idx - N).read() ^ lo);
                            pr.add(hi_idx - N + 1)
                                .write(pr.add(hi_idx - N + 1).read() ^ hi);
                        }
                    }
                    let mut k = 0;
                    while k < N {
                        let val = if $xor {
                            s_d.add(k).read() ^ pr.add(k).read()
                        } else {
                            pr.add(k).read()
                        };
                        d.add(k).write_volatile(val);
                        k += 1;
                    }
                }
            });
        });
    };
}

#[expect(
    dead_code,
    reason = "software call catalogue and span metadata are shared across parameter sets and W_MAX profiles"
)]
mod decls {
    use super::*;

    call_fn!(absorb168, [25, 21, 0], |a: *mut u64, b, _d| {
        with_snaps!(25, 21, 1, |s_st, s_blk, _s2| {
            // SAFETY: caller provides initialized aligned read-write `a[..25]` and read-only
            // `b[..21]`. Both fit inside `MAX_PORT_WORDS = 512`, and all 25 lanes of `state` are
            // written before `assume_init_mut`.
            unsafe {
                copy_volatile(a.cast_const(), s_st, 25);
                copy_volatile(b, s_blk, 21);
                let mut state = MaybeUninit::<[u64; 25]>::uninit();
                let sp = state.as_mut_ptr().cast::<u64>();
                let mut k = 0;
                while k < 21 {
                    sp.add(k)
                        .write_volatile(s_st.add(k).read() ^ s_blk.add(k).read());
                    k += 1;
                }
                while k < 25 {
                    sp.add(k).write_volatile(s_st.add(k).read());
                    k += 1;
                }
                let state = state.assume_init_mut();
                pq_sig_guest::keccak::permute(state);
                copy_volatile(state.as_ptr(), a, 25);
            }
        });
    });

    aes_grid!(aes128_g1_2_1, 4, 1, 2, 1);
    aes_grid!(aes128_g2_2_1, 4, 2, 2, 1);
    aes_grid!(aes128_g4_2_1, 4, 4, 2, 1);
    aes_grid!(aes128_g8_2_1, 4, 8, 2, 1);
    aes_grid!(aes128_g16_2_1, 4, 16, 2, 1);
    aes_grid!(aes128_g32_2_1, 4, 32, 2, 1);
    aes_grid!(aes128_g64_2_1, 4, 64, 2, 1);
    aes_grid!(aes128_g64_4_0, 4, 64, 4, 0);
    aes_grid!(aes128_g32_4_0, 4, 32, 4, 0);
    aes_grid!(aes128_g64_2_0, 4, 64, 2, 0);
    aes_grid!(aes128_g32_6_0, 4, 32, 6, 0);
    aes_grid!(aes128_g16_6_0, 4, 16, 6, 0);
    aes_grid!(aes128_g16_9_0, 4, 16, 9, 0);
    aes_grid!(aes128_g8_9_0, 4, 8, 9, 0);

    aes_grid!(aes192_g1_3_1, 6, 1, 3, 1);
    aes_grid!(aes192_g2_3_1, 6, 2, 3, 1);
    aes_grid!(aes192_g4_3_1, 6, 4, 3, 1);
    aes_grid!(aes192_g8_3_1, 6, 8, 3, 1);
    aes_grid!(aes192_g16_3_1, 6, 16, 3, 1);
    aes_grid!(aes192_g32_3_1, 6, 32, 3, 1);
    aes_grid!(aes192_g64_3_1, 6, 64, 3, 1);
    aes_grid!(aes192_g64_3_0, 6, 64, 3, 0);
    aes_grid!(aes192_g32_6_0, 6, 32, 6, 0);
    aes_grid!(aes192_g16_6_0, 6, 16, 6, 0);
    aes_grid!(aes192_g16_15_0, 6, 16, 15, 0);
    aes_grid!(aes192_g16_10_0, 6, 16, 10, 0);

    aes_grid!(aes256_g1_4_1, 8, 1, 4, 1);
    aes_grid!(aes256_g2_4_1, 8, 2, 4, 1);
    aes_grid!(aes256_g4_4_1, 8, 4, 4, 1);
    aes_grid!(aes256_g8_4_1, 8, 8, 4, 1);
    aes_grid!(aes256_g16_4_1, 8, 16, 4, 1);
    aes_grid!(aes256_g32_4_1, 8, 32, 4, 1);
    aes_grid!(aes256_g64_4_1, 8, 64, 4, 1);
    aes_grid!(aes256_g64_4_0, 8, 64, 4, 0);
    aes_grid!(aes256_g32_8_0, 8, 32, 8, 0);
    aes_grid!(aes256_g16_8_0, 8, 16, 8, 0);
    aes_grid!(aes256_g16_15_0, 8, 16, 15, 0);
    aes_grid!(aes256_g8_19_0, 8, 8, 19, 0);
    aes_grid!(aes256_g8_18_0, 8, 8, 18, 0);

    gather!(gather_2_1_11_16, 2, 1, 11, 16, false);
    gather!(gather_2_1_11_8, 2, 1, 11, 8, false);
    gather!(gather_2_1_17_16, 2, 1, 17, 16, false);
    gather!(gather_2_1_17_8, 2, 1, 17, 8, false);
    gather!(gather_2_1_1_128, 2, 1, 1, 128, false);
    gather!(gather_3_1_16_8, 3, 1, 16, 8, false);
    gather!(gather_3_1_16_4, 3, 1, 16, 4, false);
    gather!(gather_3_1_24_8, 3, 1, 24, 8, false);
    gather!(gather_3_1_25_4, 3, 1, 25, 4, false);
    gather!(gather_3_1_9_16, 3, 1, 9, 16, false);
    gather!(gather_3_1_4_32, 3, 1, 4, 32, false);
    gather!(gather_3_1_4_16, 3, 1, 4, 16, false);
    gather!(gather_4_1_22_4, 4, 1, 22, 4, false);
    gather!(gather_4_1_22_2, 4, 1, 22, 2, false);
    gather!(gather_4_1_33_4, 4, 1, 33, 4, false);
    gather!(gather_4_1_17_8, 4, 1, 17, 8, false);
    gather!(gather_2_1_8_16, 2, 1, 8, 16, false);
    gather!(gather_3_1_8_16, 3, 1, 8, 16, false);
    gather!(gather_3_1_8_8, 3, 1, 8, 8, false);
    gather!(gather_4_1_8_16, 4, 1, 8, 16, false);
    gather!(gather_4_1_8_8, 4, 1, 8, 8, false);

    gather!(gather_2_1_4_64, 2, 1, 4, 64, false);
    gather!(gather_2_3_4_64, 2, 3, 4, 64, false);
    gather!(gather_2_1_4_32, 2, 1, 4, 32, false);
    gather!(gather_2_3_4_32, 2, 3, 4, 32, false);
    gather!(gather_3_3_4_32, 3, 3, 4, 32, false);
    gather!(gather_3_3_4_16, 3, 3, 4, 16, false);
    gather!(gather_4_1_4_32, 4, 1, 4, 32, false);
    gather!(gather_4_3_4_32, 4, 3, 4, 32, false);
    gather!(gather_4_1_4_16, 4, 1, 4, 16, false);
    gather!(gather_4_3_4_16, 4, 3, 4, 16, false);

    gather!(gather_2_4_9_16, 2, 4, 9, 16, false);
    gather!(gather_2_4_9_9, 2, 4, 9, 9, false);
    gather!(gather_2_4_9_8, 2, 4, 9, 8, false);
    gather!(gather_2_4_6_32, 2, 4, 6, 32, false);
    gather!(gather_2_4_6_25, 2, 4, 6, 25, false);
    gather!(gather_2_4_6_24, 2, 4, 6, 24, false);
    gather!(gather_1_4_18_16, 1, 4, 18, 16, false);
    gather!(gather_1_4_18_9, 1, 4, 18, 9, false);
    gather!(gather_1_4_18_8, 1, 4, 18, 8, false);
    gather!(gather_1_4_12_16, 1, 4, 12, 16, false);
    gather!(gather_1_4_12_9, 1, 4, 12, 9, false);
    gather!(gather_1_4_12_8, 1, 4, 12, 8, false);
    gather!(gather_1_3_18_16, 1, 3, 18, 16, false);
    gather!(gather_1_3_18_9, 1, 3, 18, 9, false);
    gather!(gather_1_3_18_8, 1, 3, 18, 8, false);
    gather!(gather_1_2_18_28, 1, 2, 18, 28, false);
    gather!(gather_1_2_18_9, 1, 2, 18, 9, false);
    gather!(gather_1_2_18_8, 1, 2, 18, 8, false);
    gather!(gather_1_2_18_14, 1, 2, 18, 14, false);
    gather!(gather_1_2_12_40, 1, 2, 12, 40, false);
    gather!(gather_1_2_12_32, 1, 2, 12, 32, false);
    gather!(gather_1_2_12_25, 1, 2, 12, 25, false);
    gather!(gather_1_2_12_24, 1, 2, 12, 24, false);
    gather!(gather_1_2_12_20, 1, 2, 12, 20, false);
    gather!(gather_1_2_12_16, 1, 2, 12, 16, false);
    gather!(gather_1_2_12_9, 1, 2, 12, 9, false);
    gather!(gather_1_2_12_8, 1, 2, 12, 8, false);
    gather!(gather_1_2_12_1, 1, 2, 12, 1, false);

    gather!(gather_2_4_15_16, 2, 4, 15, 16, false);
    gather!(gather_2_4_15_10, 2, 4, 15, 10, false);
    gather!(gather_2_4_15_8, 2, 4, 15, 8, false);
    gather!(gather_2_4_15_4, 2, 4, 15, 4, false);
    gather!(gather_2_4_10_16, 2, 4, 10, 16, false);
    gather!(gather_2_4_10_8, 2, 4, 10, 8, false);
    gather!(gather_1_2_20_16, 1, 2, 20, 16, false);
    gather!(gather_1_2_20_8, 1, 2, 20, 8, false);
    gather!(gather_1_3_20_24, 1, 3, 20, 24, false);
    gather!(gather_1_3_20_16, 1, 3, 20, 16, false);
    gather!(gather_1_3_30_16, 1, 3, 30, 16, false);
    gather!(gather_1_3_30_8, 1, 3, 30, 8, false);
    gather!(gather_1_3_30_4, 1, 3, 30, 4, false);
    gather!(gather_1_4_30_16, 1, 4, 30, 16, false);
    gather!(gather_1_4_30_10, 1, 4, 30, 10, false);
    gather!(gather_1_4_30_8, 1, 4, 30, 8, false);

    gather!(gather_2_4_18_8, 2, 4, 18, 8, false);
    gather!(gather_1_3_36_8, 1, 3, 36, 8, false);
    gather!(gather_1_4_36_14, 1, 4, 36, 14, false);
    gather!(gather_1_4_36_10, 1, 4, 36, 10, false);
    gather!(gather_2_4_19_8, 2, 4, 19, 8, false);
    gather!(gather_2_4_19_2, 2, 4, 19, 2, false);
    gather!(gather_1_3_38_8, 1, 3, 38, 8, false);
    gather!(gather_1_3_38_2, 1, 3, 38, 2, false);
    gather!(gather_1_4_38_8, 1, 4, 38, 8, false);
    gather!(gather_1_4_38_2, 1, 4, 38, 2, false);

    gather!(gather_1_1_0_25, 1, 1, 0, 25, false);
    gather!(gather_1_1_1_25, 1, 1, 1, 25, false);
    gather!(gather_1_1_1_10_xor, 1, 1, 1, 10, true);
    gather!(gather_1_1_1_15_xor, 1, 1, 1, 15, true);
    gather!(gather_1_1_1_18_xor, 1, 1, 1, 18, true);
    gather!(gather_1_1_1_27_xor, 1, 1, 1, 27, true);
    gather!(gather_1_1_1_28_xor, 1, 1, 1, 28, true);
    gather!(gather_1_1_1_35_xor, 1, 1, 1, 35, true);

    gather!(gather_2_1_0_16, 2, 1, 0, 16, false);
    gather!(gather_2_1_0_16_xor, 2, 1, 0, 16, true);
    gather!(gather_2_1_0_64, 2, 1, 0, 64, false);
    gather!(gather_2_1_0_128, 2, 1, 0, 128, false);
    gather!(gather_3_1_0_16, 3, 1, 0, 16, false);
    gather!(gather_3_1_0_16_xor, 3, 1, 0, 16, true);
    gather!(gather_3_1_0_24, 3, 1, 0, 24, false);
    gather!(gather_3_1_0_24_xor, 3, 1, 0, 24, true);
    gather!(gather_3_1_0_64, 3, 1, 0, 64, false);
    gather!(gather_3_1_0_128, 3, 1, 0, 128, false);
    gather!(gather_4_1_0_16, 4, 1, 0, 16, false);
    gather!(gather_4_1_0_16_xor, 4, 1, 0, 16, true);
    gather!(gather_4_1_0_32, 4, 1, 0, 32, false);
    gather!(gather_4_1_0_32_xor, 4, 1, 0, 32, true);
    gather!(gather_4_1_0_64, 4, 1, 0, 64, false);

    gather!(gather_1_1_1_16, 1, 1, 1, 16, false);
    gather!(gather_1_1_1_24, 1, 1, 1, 24, false);
    gather!(gather_1_1_1_32, 1, 1, 1, 32, false);
    gather!(gather_1_1_1_32_xor, 1, 1, 1, 32, true);
    gather!(gather_1_1_1_48, 1, 1, 1, 48, false);
    gather!(gather_1_1_1_48_xor, 1, 1, 1, 48, true);
    gather!(gather_1_1_1_64, 1, 1, 1, 64, false);
    gather!(gather_1_1_1_64_xor, 1, 1, 1, 64, true);
    gather!(gather_1_1_1_72, 1, 1, 1, 72, false);
    gather!(gather_1_1_1_72_xor, 1, 1, 1, 72, true);
    gather!(gather_1_1_1_96, 1, 1, 1, 96, false);
    gather!(gather_1_1_1_96_xor, 1, 1, 1, 96, true);
    gather!(gather_1_1_1_128, 1, 1, 1, 128, false);
    gather!(gather_1_1_1_128_xor, 1, 1, 1, 128, true);
    gather!(gather_1_1_1_192, 1, 1, 1, 192, false);
    gather!(gather_1_1_1_192_xor, 1, 1, 1, 192, true);
    gather!(gather_1_1_1_256, 1, 1, 1, 256, false);
    gather!(gather_1_1_1_256_xor, 1, 1, 1, 256, true);
    gather!(gather_1_1_1_384, 1, 1, 1, 384, false);
    gather!(gather_1_1_1_384_xor, 1, 1, 1, 384, true);
    gather!(gather_1_1_1_512, 1, 1, 1, 512, false);
    gather!(gather_1_1_1_512_xor, 1, 1, 1, 512, true);

    transpose!(trans_64_512, 64, 512, false);
    transpose!(trans_57_512, 57, 512, false);
    transpose!(trans_64_256, 64, 256, false);
    transpose!(trans_64_192, 64, 192, false);
    transpose!(trans_64_128, 64, 128, false);
    transpose!(trans_57_256, 57, 256, false);
    transpose!(trans_57_192, 57, 192, false);
    transpose!(trans_57_128, 57, 128, false);
    transpose!(trans_56_512, 56, 512, false);
    transpose!(trans_56_256, 56, 256, false);
    transpose!(trans_56_192, 56, 192, false);
    transpose!(trans_56_128, 56, 128, false);
    transpose!(trans_52_512, 52, 512, false);
    transpose!(trans_52_192, 52, 192, false);
    transpose!(trans_58_512, 58, 512, false);
    transpose!(trans_58_256, 58, 256, false);
    transpose!(trans_58_192, 58, 192, false);

    transpose!(trans_128_10, 128, 10, false);
    transpose!(trans_120_10, 120, 10, false);
    transpose!(trans_64_10, 64, 10, false);
    transpose!(trans_312_10, 312, 10, false);
    transpose!(trans_56_10, 56, 10, false);

    transpose!(trans_1_8, 1, 8, false);
    transpose!(trans_1_12, 1, 12, false);
    transpose!(trans_1_32, 1, 32, false);
    transpose!(trans_1_64, 1, 64, false);
    transpose!(trans_1_128, 1, 128, false);
    transpose!(trans_1_32_xor, 1, 32, true);
    transpose!(trans_57_192_xor, 57, 192, true);

    gf2_matmul!(matmul_12_16_1152, 12, 16, 1152, false);
    gf2_matmul!(matmul_12_16_1152_xor, 12, 16, 1152, true);
    gf2_matmul!(matmul_12_8_1152, 12, 8, 1152, false);
    gf2_matmul!(matmul_12_8_1152_xor, 12, 8, 1152, true);
    gf2_matmul!(matmul_11_1_1152_xor, 11, 1, 1152, true);
    gf2_matmul!(matmul_8_16_1152, 8, 16, 1152, false);
    gf2_matmul!(matmul_8_16_1152_xor, 8, 16, 1152, true);
    gf2_matmul!(matmul_9_16_1152, 9, 16, 1152, false);
    gf2_matmul!(matmul_9_16_1152_xor, 9, 16, 1152, true);
    gf2_matmul!(matmul_8_8_1152, 8, 8, 1152, false);
    gf2_matmul!(matmul_8_8_1152_xor, 8, 8, 1152, true);
    gf2_matmul!(matmul_9_8_1152, 9, 8, 1152, false);
    gf2_matmul!(matmul_9_8_1152_xor, 9, 8, 1152, true);
    gf2_matmul!(matmul_7_1_1152_xor, 7, 1, 1152, true);
    gf2_matmul!(matmul_8_1_1152_xor, 8, 1, 1152, true);
    gf2_matmul!(matmul_8_32_768, 8, 32, 768, false);
    gf2_matmul!(matmul_8_32_768_xor, 8, 32, 768, true);
    gf2_matmul!(matmul_9_32_768, 9, 32, 768, false);
    gf2_matmul!(matmul_9_32_768_xor, 9, 32, 768, true);
    gf2_matmul!(matmul_8_16_768, 8, 16, 768, false);
    gf2_matmul!(matmul_8_16_768_xor, 8, 16, 768, true);
    gf2_matmul!(matmul_9_16_768, 9, 16, 768, false);
    gf2_matmul!(matmul_9_16_768_xor, 9, 16, 768, true);
    gf2_matmul!(matmul_7_1_768_xor, 7, 1, 768, true);
    gf2_matmul!(matmul_8_1_768_xor, 8, 1, 768, true);
    gf2_matmul!(matmul_12_32_768, 12, 32, 768, false);
    gf2_matmul!(matmul_12_32_768_xor, 12, 32, 768, true);
    gf2_matmul!(matmul_12_16_768, 12, 16, 768, false);
    gf2_matmul!(matmul_12_16_768_xor, 12, 16, 768, true);
    gf2_matmul!(matmul_11_1_768_xor, 11, 1, 768, true);

    gf2_matmul!(matmul_12_16_1920, 12, 16, 1920, false);
    gf2_matmul!(matmul_12_16_1920_xor, 12, 16, 1920, true);
    gf2_matmul!(matmul_13_16_1920, 13, 16, 1920, false);
    gf2_matmul!(matmul_13_16_1920_xor, 13, 16, 1920, true);
    gf2_matmul!(matmul_11_1_1920_xor, 11, 1, 1920, true);
    gf2_matmul!(matmul_12_1_1920_xor, 12, 1, 1920, true);
    gf2_matmul!(matmul_8_16_1920, 8, 16, 1920, false);
    gf2_matmul!(matmul_8_16_1920_xor, 8, 16, 1920, true);
    gf2_matmul!(matmul_9_16_1920, 9, 16, 1920, false);
    gf2_matmul!(matmul_9_16_1920_xor, 9, 16, 1920, true);
    gf2_matmul!(matmul_7_1_1920_xor, 7, 1, 1920, true);
    gf2_matmul!(matmul_8_1_1920_xor, 8, 1, 1920, true);

    gf2_matmul!(matmul_8_16_1280, 8, 16, 1280, false);
    gf2_matmul!(matmul_8_16_1280_xor, 8, 16, 1280, true);
    gf2_matmul!(matmul_9_16_1280, 9, 16, 1280, false);
    gf2_matmul!(matmul_9_16_1280_xor, 9, 16, 1280, true);
    gf2_matmul!(matmul_7_1_1280_xor, 7, 1, 1280, true);
    gf2_matmul!(matmul_8_1_1280_xor, 8, 1, 1280, true);
    gf2_matmul!(matmul_12_16_1280, 12, 16, 1280, false);
    gf2_matmul!(matmul_12_16_1280_xor, 12, 16, 1280, true);
    gf2_matmul!(matmul_13_16_1280, 13, 16, 1280, false);
    gf2_matmul!(matmul_13_16_1280_xor, 13, 16, 1280, true);
    gf2_matmul!(matmul_11_1_1280_xor, 11, 1, 1280, true);
    gf2_matmul!(matmul_12_1_1280_xor, 12, 1, 1280, true);

    gf2_matmul!(matmul_8_8_2304, 8, 8, 2304, false);
    gf2_matmul!(matmul_8_8_2304_xor, 8, 8, 2304, true);
    gf2_matmul!(matmul_9_8_2304, 9, 8, 2304, false);
    gf2_matmul!(matmul_9_8_2304_xor, 9, 8, 2304, true);
    gf2_matmul!(matmul_7_1_2304_xor, 7, 1, 2304, true);
    gf2_matmul!(matmul_8_1_2304_xor, 8, 1, 2304, true);

    gf2_matmul!(matmul_12_8_2432, 12, 8, 2432, false);
    gf2_matmul!(matmul_12_8_2432_xor, 12, 8, 2432, true);
    gf2_matmul!(matmul_13_8_2432, 13, 8, 2432, false);
    gf2_matmul!(matmul_13_8_2432_xor, 13, 8, 2432, true);
    gf2_matmul!(matmul_11_1_2432_xor, 11, 1, 2432, true);
    gf2_matmul!(matmul_12_1_2432_xor, 12, 1, 2432, true);

    gf2_matmul!(matmul_1_121_128, 1, 121, 128, false);
    gf2_matmul!(matmul_1_120_128, 1, 120, 128, false);
    gf2_matmul!(matmul_128_64_128, 128, 64, 128, false);
    gf2_matmul!(matmul_128_57_128_xor, 128, 57, 128, true);
    gf2_matmul!(matmul_128_56_128_xor, 128, 56, 128, true);
    gf2_matmul!(matmul_64_64_128, 64, 64, 128, false);
    gf2_matmul!(matmul_64_57_128_xor, 64, 57, 128, true);
    gf2_matmul!(matmul_64_56_128_xor, 64, 56, 128, true);

    gf2_matmul!(matmul_1_128_192, 1, 128, 192, false);
    gf2_matmul!(matmul_1_52_192_xor, 1, 52, 192, true);
    gf2_matmul!(matmul_1_56_192_xor, 1, 56, 192, true);
    gf2_matmul!(matmul_128_64_192, 128, 64, 192, false);
    gf2_matmul!(matmul_128_64_192_xor, 128, 64, 192, true);
    gf2_matmul!(matmul_128_52_192_xor, 128, 52, 192, true);
    gf2_matmul!(matmul_128_56_192_xor, 128, 56, 192, true);
    gf2_matmul!(matmul_64_64_192, 64, 64, 192, false);
    gf2_matmul!(matmul_64_64_192_xor, 64, 64, 192, true);
    gf2_matmul!(matmul_64_52_192_xor, 64, 52, 192, true);
    gf2_matmul!(matmul_64_56_192_xor, 64, 56, 192, true);

    gf2_matmul!(matmul_1_128_256, 1, 128, 256, false);
    gf2_matmul!(matmul_1_122_256_xor, 1, 122, 256, true);
    gf2_matmul!(matmul_1_120_256_xor, 1, 120, 256, true);
    gf2_matmul!(matmul_128_64_256, 128, 64, 256, false);
    gf2_matmul!(matmul_128_64_256_xor, 128, 64, 256, true);
    gf2_matmul!(matmul_128_58_256_xor, 128, 58, 256, true);
    gf2_matmul!(matmul_128_56_256_xor, 128, 56, 256, true);
    gf2_matmul!(matmul_32_64_256, 32, 64, 256, false);
    gf2_matmul!(matmul_32_64_256_xor, 32, 64, 256, true);
    gf2_matmul!(matmul_32_58_256_xor, 32, 58, 256, true);
    gf2_matmul!(matmul_32_56_256_xor, 32, 56, 256, true);

    gf2_matmul!(matmul_10_21_128, 10, 21, 128, false);
    gf2_matmul!(matmul_10_21_128_xor, 10, 21, 128, true);
    gf2_matmul!(matmul_10_15_128, 10, 15, 128, false);
    gf2_matmul!(matmul_10_15_128_xor, 10, 15, 128, true);
    gf2_matmul!(matmul_10_13_128_xor, 10, 13, 128, true);
    gf2_matmul!(matmul_10_23_192, 10, 23, 192, false);
    gf2_matmul!(matmul_10_23_192_xor, 10, 23, 192, true);
    gf2_matmul!(matmul_10_21_192_xor, 10, 21, 192, true);
    gf2_matmul!(matmul_10_15_192, 10, 15, 192, false);
    gf2_matmul!(matmul_10_15_192_xor, 10, 15, 192, true);
    gf2_matmul!(matmul_10_13_192_xor, 10, 13, 192, true);
    gf2_matmul!(matmul_10_23_256, 10, 23, 256, false);
    gf2_matmul!(matmul_10_23_256_xor, 10, 23, 256, true);
    gf2_matmul!(matmul_10_21_256_xor, 10, 21, 256, true);
    gf2_matmul!(matmul_10_15_256, 10, 15, 256, false);
    gf2_matmul!(matmul_10_15_256_xor, 10, 15, 256, true);
    gf2_matmul!(matmul_10_13_256_xor, 10, 13, 256, true);

    gf2_matmul!(matmul_1_64_320, 1, 64, 320, false);
    gf2_matmul!(matmul_1_57_320_xor, 1, 57, 320, true);
    gf2_matmul!(matmul_1_56_320_xor, 1, 56, 320, true);
    gf2_matmul!(matmul_1_48_320, 1, 48, 320, false);
    gf2_matmul!(matmul_1_48_320_xor, 1, 48, 320, true);
    gf2_matmul!(matmul_1_25_320_xor, 1, 25, 320, true);
    gf2_matmul!(matmul_1_24_320_xor, 1, 24, 320, true);
    gf2_matmul!(matmul_1_64_512, 1, 64, 512, false);
    gf2_matmul!(matmul_1_64_512_xor, 1, 64, 512, true);
    gf2_matmul!(matmul_1_52_512_xor, 1, 52, 512, true);
    gf2_matmul!(matmul_1_56_512_xor, 1, 56, 512, true);
    gf2_matmul!(matmul_1_44_704, 1, 44, 704, false);
    gf2_matmul!(matmul_1_44_704_xor, 1, 44, 704, true);
    gf2_matmul!(matmul_1_30_704_xor, 1, 30, 704, true);
    gf2_matmul!(matmul_1_28_704_xor, 1, 28, 704, true);

    gf2_matmul!(matmul_128_121_128, 128, 121, 128, false);
    gf2_matmul!(matmul_56_121_128, 56, 121, 128, false);
    gf2_matmul!(matmul_128_120_128, 128, 120, 128, false);
    gf2_matmul!(matmul_56_120_128, 56, 120, 128, false);
    gf2_matmul!(matmul_128_128_192, 128, 128, 192, false);
    gf2_matmul!(matmul_120_128_192, 120, 128, 192, false);
    gf2_matmul!(matmul_120_52_192_xor, 120, 52, 192, true);
    gf2_matmul!(matmul_120_56_192_xor, 120, 56, 192, true);
    gf2_matmul!(matmul_128_128_256, 128, 128, 256, false);
    gf2_matmul!(matmul_128_122_256_xor, 128, 122, 256, true);
    gf2_matmul!(matmul_128_120_256_xor, 128, 120, 256, true);
    gf2_matmul!(matmul_56_128_256, 56, 128, 256, false);
    gf2_matmul!(matmul_56_122_256_xor, 56, 122, 256, true);
    gf2_matmul!(matmul_64_128_256, 64, 128, 256, false);
    gf2_matmul!(matmul_64_120_256_xor, 64, 120, 256, true);

    gf2_matmul!(matmul_10_128_128_xor, 10, 128, 128, true);
    gf2_matmul!(matmul_10_56_128_xor, 10, 56, 128, true);
    gf2_matmul!(matmul_10_128_192_xor, 10, 128, 192, true);
    gf2_matmul!(matmul_10_120_192_xor, 10, 120, 192, true);
    gf2_matmul!(matmul_10_128_256_xor, 10, 128, 256, true);
    gf2_matmul!(matmul_10_56_256_xor, 10, 56, 256, true);
    gf2_matmul!(matmul_10_64_256_xor, 10, 64, 256, true);

    // Non-multiple-of-64 `p in 1..=63` test vectors for padding-bit semantics.
    gf2_matmul!(matmul_4_5_13, 4, 5, 13, false);
    gf2_matmul!(matmul_4_5_13_xor, 4, 5, 13, true);

    gf2_matmul!(matmul_128_1_128, 128, 1, 128, false);
    gf2_matmul!(matmul_64_1_128, 64, 1, 128, false);
    gf2_matmul!(matmul_128_1_128_xor, 128, 1, 128, true);
    gf2_matmul!(matmul_64_1_128_xor, 64, 1, 128, true);
    gf2_matmul!(matmul_32_1_128_xor, 32, 1, 128, true);
    gf2_matmul!(matmul_32_32_128, 32, 32, 128, false);
    gf2_matmul!(matmul_128_128_128, 128, 128, 128, false);
    gf2_matmul!(matmul_16_16_128, 16, 16, 128, false);

    gf2_matmul!(matmul_128_1_192, 128, 1, 192, false);
    gf2_matmul!(matmul_64_1_192, 64, 1, 192, false);
    gf2_matmul!(matmul_128_1_192_xor, 128, 1, 192, true);
    gf2_matmul!(matmul_64_1_192_xor, 64, 1, 192, true);
    gf2_matmul!(matmul_32_1_192_xor, 32, 1, 192, true);
    gf2_matmul!(matmul_32_32_192, 32, 32, 192, false);
    gf2_matmul!(matmul_16_16_192, 16, 16, 192, false);
    gf2_matmul!(matmul_24_24_192, 24, 24, 192, false);
    gf2_matmul!(matmul_64_128_192, 64, 128, 192, false);

    gf2_matmul!(matmul_128_1_256, 128, 1, 256, false);
    gf2_matmul!(matmul_64_1_256, 64, 1, 256, false);
    gf2_matmul!(matmul_128_1_256_xor, 128, 1, 256, true);
    gf2_matmul!(matmul_64_1_256_xor, 64, 1, 256, true);
    gf2_matmul!(matmul_32_1_256_xor, 32, 1, 256, true);
    gf2_matmul!(matmul_32_32_256, 32, 32, 256, false);
    gf2_matmul!(matmul_16_16_256, 16, 16, 256, false);
    gf2_matmul!(matmul_128_128_256_xor, 128, 128, 256, true);

    field_scale_wide!(scalew_2_64_xor, 2, 64, true);
    field_scale_wide!(scalew_2_32_xor, 2, 32, true);
    field_scale_wide!(scalew_2_4, 2, 4, false);
    field_scale_wide!(scalew_3_32_xor, 3, 32, true);
    field_scale_wide!(scalew_3_16_xor, 3, 16, true);
    field_scale_wide!(scalew_4_32_xor, 4, 32, true);
    field_scale_wide!(scalew_4_16_xor, 4, 16, true);

    field_scale!(scale_2_2, 2, 2, false);
    field_scale!(scale_2_4, 2, 4, false);
    field_scale!(scale_2_4_xor, 2, 4, true);
    field_scale!(scale_2_8, 2, 8, false);
    field_scale!(scale_2_16, 2, 16, false);
    field_scale!(scale_2_16_xor, 2, 16, true);
    field_scale!(scale_2_32, 2, 32, false);
    field_scale!(scale_2_64, 2, 64, false);

    field_scale!(scale_3_2, 3, 2, false);
    field_scale!(scale_3_4, 3, 4, false);
    field_scale!(scale_3_4_xor, 3, 4, true);
    field_scale!(scale_3_8, 3, 8, false);
    field_scale!(scale_3_16, 3, 16, false);
    field_scale!(scale_3_16_xor, 3, 16, true);
    field_scale!(scale_3_24_xor, 3, 24, true);
    field_scale!(scale_3_32, 3, 32, false);
    field_scale!(scale_3_64, 3, 64, false);

    field_scale!(scale_4_2, 4, 2, false);
    field_scale!(scale_4_4, 4, 4, false);
    field_scale!(scale_4_4_xor, 4, 4, true);
    field_scale!(scale_4_8, 4, 8, false);
    field_scale!(scale_4_16, 4, 16, false);
    field_scale!(scale_4_16_xor, 4, 16, true);
    field_scale!(scale_4_32, 4, 32, false);
    field_scale!(scale_4_32_xor, 4, 32, true);

    field_mul!(fmul_2_1, 2, 1, false);
    field_mul!(fmul_2_1_xor, 2, 1, true);
    field_mul!(fmul_2_4, 2, 4, false);
    field_mul!(fmul_2_16, 2, 16, false);
    field_mul!(fmul_2_64, 2, 64, false);
    field_mul!(fmul_2_128, 2, 128, false);

    field_mul!(fmul_3_1, 3, 1, false);
    field_mul!(fmul_3_1_xor, 3, 1, true);
    field_mul!(fmul_3_4, 3, 4, false);
    field_mul!(fmul_3_16, 3, 16, false);
    field_mul!(fmul_3_24, 3, 24, false);
    field_mul!(fmul_3_64, 3, 64, false);
    field_mul!(fmul_3_128, 3, 128, false);

    field_mul!(fmul_4_1, 4, 1, false);
    field_mul!(fmul_4_1_xor, 4, 1, true);
    field_mul!(fmul_4_4, 4, 4, false);
    field_mul!(fmul_4_16, 4, 16, false);
    field_mul!(fmul_4_32, 4, 32, false);
    field_mul!(fmul_4_64, 4, 64, false);

    field_dot!(fdot_2_6_xor, 2, 6, true);
    field_dot!(fdot_2_8, 2, 8, false);
    field_dot!(fdot_2_16_xor, 2, 16, true);
    field_dot!(fdot_2_17_xor, 2, 17, true);
    field_dot!(fdot_2_64_xor, 2, 64, true);
    field_dot!(fdot_2_70_xor, 2, 70, true);
    field_dot!(fdot_2_80_xor, 2, 80, true);
    field_dot!(fdot_2_128_xor, 2, 128, true);

    field_dot!(fdot_3_6_xor, 3, 6, true);
    field_dot!(fdot_3_8, 3, 8, false);
    field_dot!(fdot_3_16_xor, 3, 16, true);
    field_dot!(fdot_3_64_xor, 3, 64, true);
    field_dot!(fdot_3_70_xor, 3, 70, true);
    field_dot!(fdot_3_128_xor, 3, 128, true);

    field_dot!(fdot_4_6_xor, 4, 6, true);
    field_dot!(fdot_4_8, 4, 8, false);
    field_dot!(fdot_4_9_xor, 4, 9, true);
    field_dot!(fdot_4_32_xor, 4, 32, true);
    field_dot!(fdot_4_38_xor, 4, 38, true);
    field_dot!(fdot_4_64_xor, 4, 64, true);
}

pub use decls::*;
