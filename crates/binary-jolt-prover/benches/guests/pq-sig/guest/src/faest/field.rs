//! Binary extension-field arithmetic and powers-table Horner evaluation.
//!
//! Written from the FAEST v3.0 specification alone (not adapted from `faest-ref`).

use core::ops::BitXor;

use super::*;

#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct F(pub [u64; N]);

/// Field element with the low reduction polynomial `POLY` appended in word `N` for field calls.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub(super) struct Fp(pub [u64; N + 1]);

impl Fp {
    pub const fn from_f(f: F) -> Self {
        let mut out = [0u64; N + 1];
        let mut i = 0;
        while i < N {
            out[i] = f.0[i];
            i += 1;
        }
        out[N] = POLY;
        Self(out)
    }

    #[inline(always)]
    pub fn as_f(&self) -> F {
        F(core::array::from_fn(|i| self.0[i]))
    }
}

impl BitXor for F {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, b: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] ^ b.0[i]))
    }
}

impl F {
    #[inline(always)]
    pub fn read(src: &[u8]) -> Self {
        if src.len() >= B && (src.as_ptr() as usize & 7) == 0 {
            // SAFETY: `src` is 8-byte aligned and holds at least `N` 64-bit words.
            let p = src.as_ptr().cast::<u64>();
            return Self(core::array::from_fn(|i| unsafe { p.add(i).read() }));
        }
        let mut f = Self::default();
        for (w, bytes) in f.0.iter_mut().zip(src.chunks(8)) {
            let mut a = [0; 8];
            a[..bytes.len()].copy_from_slice(bytes);
            *w = u64::from_le_bytes(a);
        }
        f
    }

    #[inline(always)]
    pub fn mul(self, b: Self) -> Self {
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        if N == 2 {
            let mut out = Self::default();
            // SAFETY: FMUL128 reads a0:a1 and a2:a3, writing only a4:a5.
            unsafe {
                core::arch::asm!(
                    ".insn r 0x0b, 0, 0x60, a4, a0, a2",
                    in("a0") self.0[0], in("a1") self.0[1],
                    in("a2") b.0[0], in("a3") b.0[1],
                    out("a4") out.0[0], out("a5") out.0[1],
                    options(pure, nomem, nostack),
                )
            };
            return out;
        }
        let ap = Fp::from_f(self);
        let mut out = Self::default();
        mul_fp_into(&ap, &b, &mut out);
        out
    }

    #[inline(always)]
    pub fn fmacc(self, a: Self, b: Self) -> Self {
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        if N == 2 {
            let mut out0 = self.0[0];
            let mut out1 = self.0[1];
            // SAFETY: FMACC128 computes a4:a5 ^= a0:a1 * a2:a3 mod P_128.
            unsafe {
                core::arch::asm!(
                    ".insn r 0x0b, 1, 0x60, a4, a0, a2",
                    in("a0") a.0[0], in("a1") a.0[1],
                    in("a2") b.0[0], in("a3") b.0[1],
                    inout("a4") out0, inout("a5") out1,
                    options(pure, nomem, nostack),
                )
            };
            let mut out = Self::default();
            out.0[0] = out0;
            out.0[1] = out1;
            return out;
        }
        let ap = Fp::from_f(a);
        let mut out = self;
        fmacc_fp_into(&ap, &b, &mut out);
        out
    }
}

#[inline(always)]
pub(super) fn mul_fp_in_place(a: &Fp, dst: &mut F) {
    // SAFETY: `a` holds N + 1 words (`A` then `POLY`), `dst` holds N words; `B == D` overlap is allowed.
    unsafe {
        if N == 2 {
            *dst = a.as_f().mul(*dst);
        } else if N == 3 {
            call3!(
                crate::calls::fmul_3_1,
                a.0.as_ptr(),
                dst.0.as_ptr(),
                dst.0.as_mut_ptr()
            );
        } else {
            call3!(
                crate::calls::fmul_4_1,
                a.0.as_ptr(),
                dst.0.as_ptr(),
                dst.0.as_mut_ptr()
            );
        }
    }
}

#[inline(always)]
pub(super) fn mul_fp_into(a: &Fp, b: &F, dst: &mut F) {
    // SAFETY: `a` holds N + 1 words (`A` then `POLY`), `b` and `dst` hold N words.
    unsafe {
        if N == 2 {
            call3!(
                crate::calls::fmul_2_1,
                a.0.as_ptr(),
                b.0.as_ptr(),
                dst.0.as_mut_ptr()
            );
        } else if N == 3 {
            call3!(
                crate::calls::fmul_3_1,
                a.0.as_ptr(),
                b.0.as_ptr(),
                dst.0.as_mut_ptr()
            );
        } else {
            call3!(
                crate::calls::fmul_4_1,
                a.0.as_ptr(),
                b.0.as_ptr(),
                dst.0.as_mut_ptr()
            );
        }
    }
}

#[inline(always)]
pub(super) fn fmacc_fp_into(a: &Fp, b: &F, dst: &mut F) {
    // SAFETY: `a` holds N + 1 words (`A` then `POLY`), `b` and `dst` hold N words.
    unsafe {
        if N == 2 {
            call3!(
                crate::calls::fmul_2_1_xor,
                a.0.as_ptr(),
                b.0.as_ptr(),
                dst.0.as_mut_ptr()
            );
        } else if N == 3 {
            call3!(
                crate::calls::fmul_3_1_xor,
                a.0.as_ptr(),
                b.0.as_ptr(),
                dst.0.as_mut_ptr()
            );
        } else {
            call3!(
                crate::calls::fmul_4_1_xor,
                a.0.as_ptr(),
                b.0.as_ptr(),
                dst.0.as_mut_ptr()
            );
        }
    }
}

/// Chunk width for powers-table Horner evaluation: `HORNER_C * N + 1 <= W_MAX` and `<= 128`.
pub(super) const HORNER_C: usize = if N == 4 || (N == 2 && W_MAX == 256) {
    64
} else {
    128
};

const _: () = {
    use crate::calls::assert_w_max;
    if N == 2 {
        assert_w_max(crate::calls::fmul_2_1::spans());
        assert_w_max(crate::calls::fmul_2_1_xor::spans());
        assert_w_max(crate::calls::scale_2_2::spans());
        assert_w_max(crate::calls::scale_2_4::spans());
        assert_w_max(crate::calls::scale_2_8::spans());
        assert_w_max(crate::calls::scale_2_16::spans());
        assert_w_max(crate::calls::scale_2_32::spans());
        if HORNER_C == 128 {
            assert_w_max(crate::calls::scale_2_64::spans());
            assert_w_max(crate::calls::fdot_2_128_xor::spans());
            assert_w_max(crate::calls::fdot_2_70_xor::spans());
            assert_w_max(crate::calls::fdot_2_80_xor::spans());
        } else {
            assert_w_max(crate::calls::fdot_2_64_xor::spans());
        }
        assert_w_max(crate::calls::fdot_2_6_xor::spans());
        assert_w_max(crate::calls::fdot_2_16_xor::spans());
        assert_w_max(crate::calls::fdot_2_17_xor::spans());
    } else if N == 3 {
        assert_w_max(crate::calls::fmul_3_1::spans());
        assert_w_max(crate::calls::fmul_3_1_xor::spans());
        assert_w_max(crate::calls::scale_3_2::spans());
        assert_w_max(crate::calls::scale_3_4::spans());
        assert_w_max(crate::calls::scale_3_8::spans());
        assert_w_max(crate::calls::scale_3_16::spans());
        assert_w_max(crate::calls::scale_3_32::spans());
        assert_w_max(crate::calls::scale_3_64::spans());
        assert_w_max(crate::calls::fdot_3_128_xor::spans());
        assert_w_max(crate::calls::fdot_3_6_xor::spans());
        assert_w_max(crate::calls::fdot_3_16_xor::spans());
        assert_w_max(crate::calls::fdot_3_64_xor::spans());
        assert_w_max(crate::calls::fdot_3_70_xor::spans());
    } else {
        assert_w_max(crate::calls::fmul_4_1::spans());
        assert_w_max(crate::calls::fmul_4_1_xor::spans());
        assert_w_max(crate::calls::scale_4_2::spans());
        assert_w_max(crate::calls::scale_4_4::spans());
        assert_w_max(crate::calls::scale_4_8::spans());
        assert_w_max(crate::calls::scale_4_16::spans());
        assert_w_max(crate::calls::scale_4_32::spans());
        assert_w_max(crate::calls::fdot_4_64_xor::spans());
        assert_w_max(crate::calls::fdot_4_6_xor::spans());
        assert_w_max(crate::calls::fdot_4_9_xor::spans());
        assert_w_max(crate::calls::fdot_4_32_xor::spans());
        assert_w_max(crate::calls::fdot_4_38_xor::spans());
    }
};

/// Descending powers `[z^{C-1}, ..., z, 1]` immediately followed by `POLY` so every suffix
/// `&p[C - rem..]` is directly a valid Port A for `fdot(N, rem)`.
#[repr(C)]
pub(super) struct PowersTable {
    p: [F; HORNER_C],
    poly: u64,
    zc_p: Fp,
}

impl PowersTable {
    #[cfg(target_os = "none")]
    pub(super) const fn zeroed() -> Self {
        Self {
            p: [F([0; N]); HORNER_C],
            poly: POLY,
            zc_p: Fp([0; N + 1]),
        }
    }

    #[inline(never)]
    pub(super) fn build(&mut self, z: F) {
        let mut one = F::default();
        one.0[0] = 1;
        self.p[HORNER_C - 1] = one;
        self.p[HORNER_C - 2] = z;
        self.poly = POLY;
        let mut zp = Fp::from_f(z.mul(z));
        let p = self.p.as_mut_ptr().cast::<u64>();
        // SAFETY: `self.p` has `HORNER_C` elements (`64` or `128`), and each doubling writes a
        // disjoint lower half `[C - 2*k .. C - k]` from `[C - k .. C]`.
        unsafe {
            if N == 2 {
                call3!(
                    crate::calls::scale_2_2,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 2) * N),
                    p.add((HORNER_C - 4) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_2_4,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 4) * N),
                    p.add((HORNER_C - 8) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_2_8,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 8) * N),
                    p.add((HORNER_C - 16) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_2_16,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 16) * N),
                    p.add((HORNER_C - 32) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_2_32,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 32) * N),
                    p.add((HORNER_C - 64) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                if HORNER_C == 128 {
                    call3!(crate::calls::scale_2_64, zp.0.as_ptr(), p.add(64 * N), p);
                    zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                }
            } else if N == 3 {
                call3!(
                    crate::calls::scale_3_2,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 2) * N),
                    p.add((HORNER_C - 4) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_3_4,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 4) * N),
                    p.add((HORNER_C - 8) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_3_8,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 8) * N),
                    p.add((HORNER_C - 16) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_3_16,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 16) * N),
                    p.add((HORNER_C - 32) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_3_32,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 32) * N),
                    p.add((HORNER_C - 64) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(crate::calls::scale_3_64, zp.0.as_ptr(), p.add(64 * N), p);
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
            } else {
                call3!(
                    crate::calls::scale_4_2,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 2) * N),
                    p.add((HORNER_C - 4) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_4_4,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 4) * N),
                    p.add((HORNER_C - 8) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_4_8,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 8) * N),
                    p.add((HORNER_C - 16) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_4_16,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 16) * N),
                    p.add((HORNER_C - 32) * N)
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
                call3!(
                    crate::calls::scale_4_32,
                    zp.0.as_ptr(),
                    p.add((HORNER_C - 32) * N),
                    p
                );
                zp = Fp::from_f(zp.as_f().mul(zp.as_f()));
            }
        }
        self.zc_p = zp;
    }

    #[inline(never)]
    pub(super) fn eval(&self, mut acc: F, has_init: bool, xs: &[F]) -> F {
        let (chunks, rem) = xs.as_chunks::<HORNER_C>();
        let p_base = self.p.as_ptr().cast::<u64>();
        let mut active = has_init;
        for ch in chunks {
            if active {
                mul_fp_in_place(&self.zc_p, &mut acc);
            }
            // SAFETY: `p_base` points to `HORNER_C` elements followed by `POLY`; `ch` has `HORNER_C`.
            unsafe {
                let bp = ch.as_ptr().cast::<u64>();
                let dp = acc.0.as_mut_ptr();
                if N == 2 {
                    if HORNER_C == 128 {
                        call3!(crate::calls::fdot_2_128_xor, p_base, bp, dp);
                    } else {
                        call3!(crate::calls::fdot_2_64_xor, p_base, bp, dp);
                    }
                } else if N == 3 {
                    call3!(crate::calls::fdot_3_128_xor, p_base, bp, dp);
                } else {
                    call3!(crate::calls::fdot_4_64_xor, p_base, bp, dp);
                }
            }
            active = true;
        }
        let r = rem.len();
        if r != 0 {
            if active {
                acc = acc.mul(self.p[HORNER_C - 1 - r]);
            }
            // SAFETY: `p_base.add((HORNER_C - r) * N)` points to `r` powers followed by `POLY`.
            unsafe {
                let ap = p_base.add((HORNER_C - r) * N);
                let bp = rem.as_ptr().cast::<u64>();
                let dp = acc.0.as_mut_ptr();
                if N == 2 {
                    match r {
                        1 => acc = acc ^ rem[0],
                        6 => call3!(crate::calls::fdot_2_6_xor, ap, bp, dp),
                        16 => call3!(crate::calls::fdot_2_16_xor, ap, bp, dp),
                        17 => call3!(crate::calls::fdot_2_17_xor, ap, bp, dp),
                        70 => call3!(crate::calls::fdot_2_70_xor, ap, bp, dp),
                        80 => call3!(crate::calls::fdot_2_80_xor, ap, bp, dp),
                        _ => {
                            for (i, &x) in rem.iter().enumerate() {
                                acc = acc.fmacc(self.p[HORNER_C - r + i], x);
                            }
                        }
                    }
                } else if N == 3 {
                    match r {
                        1 => acc = acc ^ rem[0],
                        6 => call3!(crate::calls::fdot_3_6_xor, ap, bp, dp),
                        16 => call3!(crate::calls::fdot_3_16_xor, ap, bp, dp),
                        64 => call3!(crate::calls::fdot_3_64_xor, ap, bp, dp),
                        70 => call3!(crate::calls::fdot_3_70_xor, ap, bp, dp),
                        _ => {
                            for (i, &x) in rem.iter().enumerate() {
                                acc = acc.fmacc(self.p[HORNER_C - r + i], x);
                            }
                        }
                    }
                } else {
                    match r {
                        1 => acc = acc ^ rem[0],
                        6 => call3!(crate::calls::fdot_4_6_xor, ap, bp, dp),
                        9 => call3!(crate::calls::fdot_4_9_xor, ap, bp, dp),
                        32 => call3!(crate::calls::fdot_4_32_xor, ap, bp, dp),
                        38 => call3!(crate::calls::fdot_4_38_xor, ap, bp, dp),
                        _ => {
                            for (i, &x) in rem.iter().enumerate() {
                                acc = acc.fmacc(self.p[HORNER_C - r + i], x);
                            }
                        }
                    }
                }
            }
        }
        acc
    }
}

#[inline(never)]
pub(super) fn horner_5(tbl: &mut PowersTable, q: &[F], factors: &[F; 5]) -> [F; 5] {
    core::array::from_fn(|j| {
        tbl.build(factors[j]);
        tbl.eval(F::default(), false, q)
    })
}
