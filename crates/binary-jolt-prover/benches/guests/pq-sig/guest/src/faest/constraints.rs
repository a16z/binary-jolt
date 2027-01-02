//! Degree-seven AES and Rijndael-EM constraints on authenticated bits, batched via proposed epoch 2 calls.
//!
//! Follows `faest-ref` (https://github.com/faest-sign/faest-ref): `faest_aes.c.in` and `aes.c` at
//! `v3.1.1` (`33f1f7c8c106cddc7a495e7bb49f0ea118b18061`).
//! Copyright (c) 2023-2026 Sebastian Ramacher, AIT Austrian Institute of Technology
//! Changed: rewritten in `no_std` Rust with bit-plane vectorized S-box checks, static `GF(2)` matrices, and powers-table ZK hashing.

use super::*;
use crate::calls::SBOX;
use core::mem::MaybeUninit;

const _: () = {
    use crate::calls::assert_w_max;
    assert_w_max(crate::calls::trans_1_128::spans());
    assert_w_max(crate::calls::trans_1_64::spans());
    if NST == 4 {
        if N == 2 {
            assert_w_max(crate::calls::gather_2_1_8_16::spans());
            assert_w_max(crate::calls::gather_1_1_1_32::spans());
            assert_w_max(crate::calls::gather_1_1_1_32_xor::spans());
            assert_w_max(crate::calls::scale_2_16_xor::spans());
            assert_w_max(crate::calls::gather_2_1_0_16::spans());
            assert_w_max(crate::calls::gather_2_1_0_16_xor::spans());
            assert_w_max(crate::calls::fmul_2_16::spans());
            assert_w_max(crate::calls::matmul_16_16_128::spans());
        } else if N == 3 {
            assert_w_max(crate::calls::gather_3_1_8_16::spans());
            assert_w_max(crate::calls::gather_1_1_1_48::spans());
            assert_w_max(crate::calls::gather_1_1_1_48_xor::spans());
            assert_w_max(crate::calls::scale_3_16_xor::spans());
            assert_w_max(crate::calls::gather_3_1_0_16::spans());
            assert_w_max(crate::calls::gather_3_1_0_16_xor::spans());
            assert_w_max(crate::calls::fmul_3_16::spans());
            assert_w_max(crate::calls::matmul_16_16_192::spans());
        } else {
            assert_w_max(crate::calls::gather_4_1_8_16::spans());
            assert_w_max(crate::calls::gather_1_1_1_64::spans());
            assert_w_max(crate::calls::gather_1_1_1_64_xor::spans());
            assert_w_max(crate::calls::scale_4_16_xor::spans());
            assert_w_max(crate::calls::gather_4_1_0_16::spans());
            assert_w_max(crate::calls::gather_4_1_0_16_xor::spans());
            assert_w_max(crate::calls::fmul_4_16::spans());
            assert_w_max(crate::calls::matmul_16_16_256::spans());
        }
    } else if NST == 6 {
        assert_w_max(crate::calls::gather_3_1_8_16::spans());
        assert_w_max(crate::calls::gather_3_1_8_8::spans());
        assert_w_max(crate::calls::gather_1_1_1_72::spans());
        assert_w_max(crate::calls::gather_1_1_1_72_xor::spans());
        assert_w_max(crate::calls::scale_3_24_xor::spans());
        assert_w_max(crate::calls::gather_3_1_0_24::spans());
        assert_w_max(crate::calls::gather_3_1_0_24_xor::spans());
        assert_w_max(crate::calls::fmul_3_24::spans());
        assert_w_max(crate::calls::matmul_24_24_192::spans());
        assert_w_max(crate::calls::gather_1_1_1_192::spans());
        assert_w_max(crate::calls::gather_1_1_1_192_xor::spans());
        assert_w_max(crate::calls::matmul_128_64_192_xor::spans());
        assert_w_max(crate::calls::matmul_64_128_192::spans());
        assert_w_max(crate::calls::matmul_64_64_192::spans());
        assert_w_max(crate::calls::matmul_64_64_192_xor::spans());
        assert_w_max(crate::calls::matmul_64_1_192_xor::spans());
    } else {
        assert_w_max(crate::calls::gather_4_1_8_16::spans());
        assert_w_max(crate::calls::gather_1_1_1_128::spans());
        assert_w_max(crate::calls::gather_1_1_1_128_xor::spans());
        assert_w_max(crate::calls::scale_4_32_xor::spans());
        assert_w_max(crate::calls::gather_4_1_0_32::spans());
        assert_w_max(crate::calls::gather_4_1_0_32_xor::spans());
        assert_w_max(crate::calls::fmul_4_32::spans());
        assert_w_max(crate::calls::matmul_32_32_256::spans());
        assert_w_max(crate::calls::matmul_128_128_256_xor::spans());
    }
    if N == 2 {
        assert_w_max(crate::calls::gather_1_1_1_256::spans());
        assert_w_max(crate::calls::gather_1_1_1_256_xor::spans());
        assert_w_max(crate::calls::matmul_128_128_128::spans());
        assert_w_max(crate::calls::matmul_128_1_128::spans());
        assert_w_max(crate::calls::matmul_128_1_128_xor::spans());
        assert_w_max(crate::calls::matmul_64_1_128::spans());
        assert_w_max(crate::calls::matmul_64_1_128_xor::spans());
        assert_w_max(crate::calls::gather_2_1_0_64::spans());
        assert_w_max(crate::calls::gather_1_1_1_128_xor::spans());
        assert_w_max(crate::calls::fmul_2_64::spans());
        if W_MAX != 256 {
            assert_w_max(crate::calls::gather_2_1_0_128::spans());
            assert_w_max(crate::calls::fmul_2_128::spans());
        }
        if !IS_EM {
            assert_w_max(crate::calls::fdot_2_8::spans());
            assert_w_max(crate::calls::gather_1_1_1_64::spans());
            assert_w_max(crate::calls::gather_1_1_1_64_xor::spans());
            assert_w_max(crate::calls::gather_1_1_1_48::spans());
            assert_w_max(crate::calls::gather_1_1_1_16::spans());
            assert_w_max(crate::calls::matmul_32_32_128::spans());
            assert_w_max(crate::calls::matmul_32_1_128_xor::spans());
            assert_w_max(crate::calls::fmul_2_4::spans());
            assert_w_max(crate::calls::scale_2_4_xor::spans());
        }
    } else if N == 3 {
        assert_w_max(crate::calls::gather_1_1_1_384::spans());
        assert_w_max(crate::calls::gather_1_1_1_384_xor::spans());
        assert_w_max(crate::calls::matmul_128_128_192::spans());
        assert_w_max(crate::calls::matmul_128_1_192::spans());
        assert_w_max(crate::calls::matmul_128_1_192_xor::spans());
        assert_w_max(crate::calls::matmul_64_1_192::spans());
        assert_w_max(crate::calls::matmul_64_1_192_xor::spans());
        assert_w_max(crate::calls::gather_3_1_0_128::spans());
        assert_w_max(crate::calls::fmul_3_128::spans());
        assert_w_max(crate::calls::gather_3_1_0_64::spans());
        assert_w_max(crate::calls::gather_1_1_1_192_xor::spans());
        assert_w_max(crate::calls::fmul_3_64::spans());
        if !IS_EM {
            assert_w_max(crate::calls::fdot_3_8::spans());
            assert_w_max(crate::calls::gather_1_1_1_96::spans());
            assert_w_max(crate::calls::gather_1_1_1_96_xor::spans());
            assert_w_max(crate::calls::gather_1_1_1_72::spans());
            assert_w_max(crate::calls::gather_1_1_1_24::spans());
            assert_w_max(crate::calls::matmul_32_32_192::spans());
            assert_w_max(crate::calls::matmul_32_1_192_xor::spans());
            assert_w_max(crate::calls::fmul_3_4::spans());
            assert_w_max(crate::calls::scale_3_4_xor::spans());
        }
    } else {
        assert_w_max(crate::calls::gather_1_1_1_512::spans());
        assert_w_max(crate::calls::gather_1_1_1_512_xor::spans());
        assert_w_max(crate::calls::matmul_128_128_256::spans());
        assert_w_max(crate::calls::matmul_128_1_256::spans());
        assert_w_max(crate::calls::matmul_128_1_256_xor::spans());
        assert_w_max(crate::calls::matmul_64_1_256::spans());
        assert_w_max(crate::calls::matmul_64_1_256_xor::spans());
        assert_w_max(crate::calls::gather_4_1_0_64::spans());
        assert_w_max(crate::calls::gather_1_1_1_256_xor::spans());
        assert_w_max(crate::calls::fmul_4_64::spans());
        assert_w_max(crate::calls::trans_1_32::spans());
        assert_w_max(crate::calls::matmul_32_1_256_xor::spans());
        assert_w_max(crate::calls::gather_4_1_0_32::spans());
        assert_w_max(crate::calls::gather_1_1_1_128_xor::spans());
        assert_w_max(crate::calls::fmul_4_32::spans());
        if !IS_EM {
            assert_w_max(crate::calls::fdot_4_8::spans());
            assert_w_max(crate::calls::gather_1_1_1_128::spans());
            assert_w_max(crate::calls::gather_1_1_1_128_xor::spans());
            assert_w_max(crate::calls::gather_1_1_1_96::spans());
            assert_w_max(crate::calls::gather_1_1_1_32::spans());
            assert_w_max(crate::calls::matmul_32_32_256::spans());
            assert_w_max(crate::calls::matmul_32_1_256_xor::spans());
            assert_w_max(crate::calls::fmul_4_4::spans());
            assert_w_max(crate::calls::scale_4_4_xor::spans());
        }
    }
};
use field::{F, Fp};

const BASE: usize = (2 * LIVE + 2 * GATES) * B + 8 * TAU;
static ZETA: [F; 9] = table(BASE + 7 * B);
static ZETA_P: [Fp; 9] = zeta_p();
static BASIS_P: [BasisP; 8] = basis_p();
static BASIS_FP: [[Fp; 7]; 8] = basis_fp();
static ALPHA0_P: Fp = alpha0_p();

#[repr(C)]
struct BasisP {
    elems: [F; 8],
    poly: u64,
}

const fn square_mask(m: u8) -> u8 {
    let a = m & 1;
    let b = (m >> 1) & 1;
    let c = (m >> 2) & 1;
    let d = (m >> 3) & 1;
    let e = (m >> 4) & 1;
    let f = (m >> 5) & 1;
    let g = (m >> 6) & 1;
    let h = (m >> 7) & 1;
    (a ^ e ^ g)
        | ((e ^ g ^ h) << 1)
        | ((b ^ f) << 2)
        | ((e ^ f ^ g ^ h) << 3)
        | ((e ^ h ^ c) << 4)
        | ((f ^ g) << 5)
        | ((d ^ f) << 6)
        | ((h ^ g) << 7)
}

const fn basis_p() -> [BasisP; 8] {
    let alpha: [F; 7] = table(BASE);
    let mut out = [const {
        BasisP {
            elems: [F([0; N]); 8],
            poly: POLY,
        }
    }; 8];
    let mut k = 0;
    while k < 8 {
        out[k].elems[0].0[0] = 1;
        k += 1;
    }
    let mut i = 0;
    while i < 7 {
        let mut m = 1u8 << (i + 1);
        let mut k = 0;
        while k < 8 {
            let mut acc = [0u64; N];
            if m & 1 != 0 {
                acc[0] ^= 1;
            }
            let mut r = 1;
            while r < 8 {
                if (m >> r) & 1 != 0 {
                    let mut w = 0;
                    while w < N {
                        acc[w] ^= alpha[r - 1].0[w];
                        w += 1;
                    }
                }
                r += 1;
            }
            out[k].elems[i + 1] = F(acc);
            m = square_mask(m);
            k += 1;
        }
        i += 1;
    }
    out
}

const fn alpha0_p() -> Fp {
    let alpha: [F; 7] = table(BASE);
    Fp::from_f(alpha[0])
}

const fn basis_fp() -> [[Fp; 7]; 8] {
    let bp = basis_p();
    let mut out = [[Fp([0; N + 1]); 7]; 8];
    let mut j = 0;
    while j < 8 {
        let mut b = 0;
        while b < 7 {
            out[j][b] = Fp::from_f(bp[j].elems[b + 1]);
            b += 1;
        }
        j += 1;
    }
    out
}

const fn zeta_p() -> [Fp; 9] {
    let z: [F; 9] = table(BASE + 7 * B);
    let mut out = [Fp([0; N + 1]); 9];
    let mut i = 0;
    while i < 9 {
        out[i] = Fp::from_f(z[i]);
        i += 1;
    }
    out
}

/// 32x32 linear part of `inverse_affine` on 4 consecutive bytes.
const fn build_inv_aff_4() -> [u64; 32] {
    let mut out = [0u64; 32];
    let mut r = 0;
    while r < 4 {
        let mut b = 0;
        while b < 8 {
            let mask = (1u64 << ((b + 7) % 8)) | (1u64 << ((b + 5) % 8)) | (1u64 << ((b + 2) % 8));
            out[8 * r + b] = mask << (8 * r);
            b += 1;
        }
        r += 1;
    }
    out
}

const fn build_inv_aff_const<const M: usize>() -> [u64; M] {
    let mut out = [0u64; M];
    let mut i = 0;
    while i < M {
        if i % 8 == 0 || i % 8 == 2 {
            out[i] = 1;
        }
        i += 1;
    }
    out
}

const STATE_HI_W: usize = if STATE_BITS > 128 {
    (STATE_BITS - 128) / 64
} else {
    1
};

const fn sr_shift(row: usize) -> usize {
    if NST == 8 && row > 1 { row + 1 } else { row }
}

/// `STATE_BITS x STATE_BITS` Rijndael `ShiftRows` permutation split into columns `[0..128)` and `[128..STATE_BITS)`.
const fn build_sr_mats() -> ([[u64; 2]; STATE_BITS], [[u64; STATE_HI_W]; STATE_BITS]) {
    let mut lo = [[0u64; 2]; STATE_BITS];
    let mut hi = [[0u64; STATE_HI_W]; STATE_BITS];
    let mut i = 0;
    while i < STATE_BYTES {
        let row = i % 4;
        let col = i / 4;
        let src = 4 * ((col + sr_shift(row)) % NST) + row;
        let mut b = 0;
        while b < 8 {
            let k = 8 * src + b;
            if k < 128 {
                lo[8 * i + b][k / 64] |= 1u64 << (k % 64);
            } else {
                hi[8 * i + b][(k - 128) / 64] |= 1u64 << ((k - 128) % 64);
            }
            b += 1;
        }
        i += 1;
    }
    (lo, hi)
}

/// `STATE_BITS x STATE_BITS` composition of `InvShiftRows` and the linear part of `inverse_affine`.
const fn build_inv_sr_aff_mats() -> ([[u64; 2]; STATE_BITS], [[u64; STATE_HI_W]; STATE_BITS]) {
    let mut lo = [[0u64; 2]; STATE_BITS];
    let mut hi = [[0u64; STATE_HI_W]; STATE_BITS];
    let mut i = 0;
    while i < STATE_BYTES {
        let row = i % 4;
        let col = i / 4;
        let idx = 4 * ((col + NST - sr_shift(row)) % NST) + row;
        let mut b = 0;
        while b < 8 {
            let ks = [
                8 * idx + (b + 7) % 8,
                8 * idx + (b + 5) % 8,
                8 * idx + (b + 2) % 8,
            ];
            let mut t = 0;
            while t < 3 {
                let k = ks[t];
                if k < 128 {
                    lo[8 * i + b][k / 64] |= 1u64 << (k % 64);
                } else {
                    hi[8 * i + b][(k - 128) / 64] |= 1u64 << ((k - 128) % 64);
                }
                t += 1;
            }
            b += 1;
        }
        i += 1;
    }
    (lo, hi)
}

/// `STATE_BYTES x STATE_BYTES` `MixColumns` selector matrices: `n1 ^ n2 ^ n3` and `f[i] ^ n1`.
const fn build_mc_mats() -> ([u64; STATE_BYTES], [u64; STATE_BYTES]) {
    let mut m123 = [0u64; STATE_BYTES];
    let mut m01 = [0u64; STATE_BYTES];
    let mut i = 0;
    while i < STATE_BYTES {
        let col = i & !3;
        let i1 = col + ((i + 1) & 3);
        let i2 = col + ((i + 2) & 3);
        let i3 = col + ((i + 3) & 3);
        m123[i] = (1u64 << i1) | (1u64 << i2) | (1u64 << i3);
        m01[i] = (1u64 << i) | (1u64 << i1);
        i += 1;
    }
    (m123, m01)
}

/// 128x128 bit-level AES `MixColumns` linear map (without round key XOR).
const fn build_mix_bits_mat() -> [[u64; 2]; 128] {
    let mut out = [[0u64; 2]; 128];
    let mut i = 0;
    while i < 16 {
        let col = i & !3;
        let a = 8 * i;
        let b = 8 * (col + ((i + 1) & 3));
        let c = 8 * (col + ((i + 2) & 3));
        let d = 8 * (col + ((i + 3) & 3));
        let mut j = 0;
        while j < 8 {
            let row = &mut out[8 * i + j];
            row[(b + j) / 64] ^= 1u64 << ((b + j) % 64);
            row[(c + j) / 64] ^= 1u64 << ((c + j) % 64);
            row[(d + j) / 64] ^= 1u64 << ((d + j) % 64);
            if j > 0 {
                row[(a + j - 1) / 64] ^= 1u64 << ((a + j - 1) % 64);
                row[(b + j - 1) / 64] ^= 1u64 << ((b + j - 1) % 64);
            }
            if j == 0 || j == 1 || j == 3 || j == 4 {
                row[(a + 7) / 64] ^= 1u64 << ((a + 7) % 64);
                row[(b + 7) / 64] ^= 1u64 << ((b + 7) % 64);
            }
            j += 1;
        }
        i += 1;
    }
    out
}

const fn build_mix_bits_64() -> [u64; 64] {
    let m = build_mix_bits_mat();
    let mut out = [0u64; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = m[i][0];
        i += 1;
    }
    out
}

static INV_AFF_4: [u64; 32] = build_inv_aff_4();
static INV_AFF_CONST_4: [u64; 32] = build_inv_aff_const::<32>();
static INV_AFF_CONST_16: [u64; 128] = build_inv_aff_const::<128>();
static SR_MATS: ([[u64; 2]; STATE_BITS], [[u64; STATE_HI_W]; STATE_BITS]) = build_sr_mats();
static INV_SR_AFF_MATS: ([[u64; 2]; STATE_BITS], [[u64; STATE_HI_W]; STATE_BITS]) =
    build_inv_sr_aff_mats();
static MC_MATS: ([u64; STATE_BYTES], [u64; STATE_BYTES]) = build_mc_mats();
static MIX_BITS_MAT: [[u64; 2]; 128] = build_mix_bits_mat();
static MIX_BITS_MAT_64: [u64; 64] = build_mix_bits_64();

/// Deinterleave `STATE_BYTES` 8-bit bytes (`STATE_BITS` `F` elements) into 8 bit-planes of
/// `STATE_BYTES` elements each: `planes[b * STATE_BYTES + i] = src[8 * i + b]`.
#[inline(always)]
unsafe fn deinterleave_state_bits(src: *const F, planes: *mut F) {
    // SAFETY: caller guarantees `src` and `planes` hold `STATE_BITS = 8 * STATE_BYTES` elements.
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        if NST == 4 {
            const S_STEP: usize = N * 8;
            const D_STEP: usize = 16 * N * 8;
            let sp = src.cast::<u64>();
            let dp = planes.cast::<u64>();
            let end = src.add(8).cast::<u64>();
            if N == 2 {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f}",
                    "addi a0, a0, {ss}",
                    "addi a2, a2, {ds}",
                    "bne a0, t0, 2b",
                    f = sym crate::calls::gather_2_1_8_16,
                    ss = const S_STEP,
                    ds = const D_STEP,
                    inout("a0") sp => _,
                    inout("a2") dp => _,
                    in("t0") end,
                    out("ra") _,
                );
            } else if N == 3 {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f}",
                    "addi a0, a0, {ss}",
                    "addi a2, a2, {ds}",
                    "bne a0, t0, 2b",
                    f = sym crate::calls::gather_3_1_8_16,
                    ss = const S_STEP,
                    ds = const D_STEP,
                    inout("a0") sp => _,
                    inout("a2") dp => _,
                    in("t0") end,
                    out("ra") _,
                );
            } else {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f}",
                    "addi a0, a0, {ss}",
                    "addi a2, a2, {ds}",
                    "bne a0, t0, 2b",
                    f = sym crate::calls::gather_4_1_8_16,
                    ss = const S_STEP,
                    ds = const D_STEP,
                    inout("a0") sp => _,
                    inout("a2") dp => _,
                    in("t0") end,
                    out("ra") _,
                );
            }
        } else if NST == 6 {
            for b in 0..8 {
                let s = src.add(b).cast::<u64>();
                let d = planes.add(b * 24).cast::<u64>();
                call2!(crate::calls::gather_3_1_8_16, s, d);
                call2!(
                    crate::calls::gather_3_1_8_8,
                    src.add(128 + b).cast(),
                    planes.add(b * 24 + 16).cast()
                );
            }
        } else {
            for b in 0..8 {
                let s = src.add(b).cast::<u64>();
                let d = planes.add(b * 32).cast::<u64>();
                call2!(crate::calls::gather_4_1_8_16, s, d);
                call2!(
                    crate::calls::gather_4_1_8_16,
                    src.add(128 + b).cast(),
                    planes.add(b * 32 + 16).cast()
                );
            }
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    unsafe {
        for b in 0..8 {
            if NST == 4 {
                let s = src.add(b).cast::<u64>();
                let d = planes.add(b * 16).cast::<u64>();
                if N == 2 {
                    crate::calls::gather_2_1_8_16(s, core::ptr::null(), d);
                } else if N == 3 {
                    crate::calls::gather_3_1_8_16(s, core::ptr::null(), d);
                } else {
                    crate::calls::gather_4_1_8_16(s, core::ptr::null(), d);
                }
            } else if NST == 6 {
                crate::calls::gather_3_1_8_16(
                    src.add(b).cast(),
                    core::ptr::null(),
                    planes.add(b * 24).cast(),
                );
                crate::calls::gather_3_1_8_8(
                    src.add(128 + b).cast(),
                    core::ptr::null(),
                    planes.add(b * 24 + 16).cast(),
                );
            } else {
                crate::calls::gather_4_1_8_16(
                    src.add(b).cast(),
                    core::ptr::null(),
                    planes.add(b * 32).cast(),
                );
                crate::calls::gather_4_1_8_16(
                    src.add(128 + b).cast(),
                    core::ptr::null(),
                    planes.add(b * 32 + 16).cast(),
                );
            }
        }
    }
}

/// Combine 8 bit-planes `planes[0..8][0..STATE_BYTES]` using `BASIS_FP[j]`:
/// `dst[i] = planes[0][i] ^ XOR_{b=1..8} BASIS_P[j][b] * planes[b][i]`.
#[inline(always)]
unsafe fn combine_bit_planes(j: usize, planes: *const F, dst: *mut F) {
    // SAFETY: `planes` holds `8 * STATE_BYTES` elements, `dst` holds `STATE_BYTES`, `j < 8`.
    unsafe {
        let p0 = planes.cast::<u64>();
        let dp = dst.cast::<u64>();
        if NST == 4 {
            if N == 2 {
                call2!(crate::calls::gather_1_1_1_32, p0, dp);
            } else if N == 3 {
                call2!(crate::calls::gather_1_1_1_48, p0, dp);
            } else {
                call2!(crate::calls::gather_1_1_1_64, p0, dp);
            }
        } else if NST == 6 {
            call2!(crate::calls::gather_1_1_1_72, p0, dp);
        } else {
            call2!(crate::calls::gather_1_1_1_128, p0, dp);
        }
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        {
            const A_STEP: usize = (N + 1) * 8;
            const B_STEP: usize = STATE_BYTES * N * 8;
            let ap = BASIS_FP[j].as_ptr().cast::<u64>();
            let end = BASIS_FP[j].as_ptr().add(7).cast::<u64>();
            let bp = planes.add(STATE_BYTES).cast::<u64>();
            if NST == 4 {
                if N == 2 {
                    core::arch::asm!(
                        "2:",
                        "jal ra, {f}",
                        "addi a0, a0, {as_}",
                        "addi a1, a1, {bs}",
                        "bne a0, t0, 2b",
                        f = sym crate::calls::scale_2_16_xor,
                        as_ = const A_STEP,
                        bs = const B_STEP,
                        inout("a0") ap => _,
                        inout("a1") bp => _,
                        in("a2") dp,
                        in("t0") end,
                        out("ra") _,
                    );
                } else if N == 3 {
                    core::arch::asm!(
                        "2:",
                        "jal ra, {f}",
                        "addi a0, a0, {as_}",
                        "addi a1, a1, {bs}",
                        "bne a0, t0, 2b",
                        f = sym crate::calls::scale_3_16_xor,
                        as_ = const A_STEP,
                        bs = const B_STEP,
                        inout("a0") ap => _,
                        inout("a1") bp => _,
                        in("a2") dp,
                        in("t0") end,
                        out("ra") _,
                    );
                } else {
                    core::arch::asm!(
                        "2:",
                        "jal ra, {f}",
                        "addi a0, a0, {as_}",
                        "addi a1, a1, {bs}",
                        "bne a0, t0, 2b",
                        f = sym crate::calls::scale_4_16_xor,
                        as_ = const A_STEP,
                        bs = const B_STEP,
                        inout("a0") ap => _,
                        inout("a1") bp => _,
                        in("a2") dp,
                        in("t0") end,
                        out("ra") _,
                    );
                }
            } else if NST == 6 {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f}",
                    "addi a0, a0, {as_}",
                    "addi a1, a1, {bs}",
                    "bne a0, t0, 2b",
                    f = sym crate::calls::scale_3_24_xor,
                    as_ = const A_STEP,
                    bs = const B_STEP,
                    inout("a0") ap => _,
                    inout("a1") bp => _,
                    in("a2") dp,
                    in("t0") end,
                    out("ra") _,
                );
            } else {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f}",
                    "addi a0, a0, {as_}",
                    "addi a1, a1, {bs}",
                    "bne a0, t0, 2b",
                    f = sym crate::calls::scale_4_32_xor,
                    as_ = const A_STEP,
                    bs = const B_STEP,
                    inout("a0") ap => _,
                    inout("a1") bp => _,
                    in("a2") dp,
                    in("t0") end,
                    out("ra") _,
                );
            }
        }
        #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
        {
            for (b, fp) in BASIS_FP[j].iter().enumerate() {
                scale_state_bytes_xor(fp, planes.add((b + 1) * STATE_BYTES), dst);
            }
        }
    }
}

/// Apply `fdot(N, 8)` over 4 contiguous 8-element bytes into `dst[0..4]`.
#[inline(always)]
unsafe fn fdot8_batch_4(basis: &BasisP, bytes_p: *const F, dst_p: *mut F) {
    // SAFETY: caller guarantees `bytes_p` has `32` elements and `dst_p` has `4`.
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        const B_STEP: usize = 8 * N * 8;
        const D_STEP: usize = N * 8;
        let ap = (basis as *const BasisP).cast::<u64>();
        let bp = bytes_p.cast::<u64>();
        let dp = dst_p.cast::<u64>();
        if N == 2 {
            core::arch::asm!(
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                f = sym crate::calls::fdot_2_8,
                bs = const B_STEP,
                ds = const D_STEP,
                in("a0") ap,
                inout("a1") bp => _,
                inout("a2") dp => _,
                out("ra") _,
            );
        } else if N == 3 {
            core::arch::asm!(
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                f = sym crate::calls::fdot_3_8,
                bs = const B_STEP,
                ds = const D_STEP,
                in("a0") ap,
                inout("a1") bp => _,
                inout("a2") dp => _,
                out("ra") _,
            );
        } else {
            core::arch::asm!(
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                "addi a1, a1, {bs}",
                "addi a2, a2, {ds}",
                "jal ra, {f}",
                f = sym crate::calls::fdot_4_8,
                bs = const B_STEP,
                ds = const D_STEP,
                in("a0") ap,
                inout("a1") bp => _,
                inout("a2") dp => _,
                out("ra") _,
            );
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    unsafe {
        let ap = (basis as *const BasisP).cast::<u64>();
        for i in 0..4 {
            let bp = bytes_p.add(8 * i).cast::<u64>();
            let dp = dst_p.add(i).cast::<u64>();
            if N == 2 {
                crate::calls::fdot_2_8(ap, bp, dp);
            } else if N == 3 {
                crate::calls::fdot_3_8(ap, bp, dp);
            } else {
                crate::calls::fdot_4_8(ap, bp, dp);
            }
        }
    }
}

#[inline(always)]
unsafe fn copy_elems_32(src: *const F, dst: *mut F) {
    // SAFETY: caller guarantees 32 elements (`32 * N` words) at `src` and `dst`.
    unsafe {
        let s = src.cast::<u64>();
        let d = dst.cast::<u64>();
        if N == 2 {
            call2!(crate::calls::gather_1_1_1_64, s, d);
        } else if N == 3 {
            call2!(crate::calls::gather_1_1_1_96, s, d);
        } else {
            call2!(crate::calls::gather_1_1_1_128, s, d);
        }
    }
}

#[inline(always)]
unsafe fn xor_elems_32(src: *const F, dst: *mut F) {
    // SAFETY: caller guarantees 32 elements (`32 * N` words) at `src` and `dst`.
    unsafe {
        let s = src.cast::<u64>();
        let d = dst.cast::<u64>();
        if N == 2 {
            call2!(crate::calls::gather_1_1_1_64_xor, s, d);
        } else if N == 3 {
            call2!(crate::calls::gather_1_1_1_96_xor, s, d);
        } else {
            call2!(crate::calls::gather_1_1_1_128_xor, s, d);
        }
    }
}

#[inline(always)]
unsafe fn copy_elems_128(src: *const F, dst: *mut F) {
    // SAFETY: caller guarantees 128 elements (`128 * N` words) at `src` and `dst`.
    unsafe {
        let s = src.cast::<u64>();
        let d = dst.cast::<u64>();
        if N == 2 {
            call2!(crate::calls::gather_1_1_1_256, s, d);
        } else if N == 3 {
            call2!(crate::calls::gather_1_1_1_384, s, d);
        } else {
            call2!(crate::calls::gather_1_1_1_512, s, d);
        }
    }
}

#[inline(always)]
unsafe fn xor_elems_128(src: *const F, dst: *mut F) {
    // SAFETY: caller guarantees 128 elements (`128 * N` words) at `src` and `dst`.
    unsafe {
        let s = src.cast::<u64>();
        let d = dst.cast::<u64>();
        if N == 2 {
            call2!(crate::calls::gather_1_1_1_256_xor, s, d);
        } else if N == 3 {
            call2!(crate::calls::gather_1_1_1_384_xor, s, d);
        } else {
            call2!(crate::calls::gather_1_1_1_512_xor, s, d);
        }
    }
}

#[inline(always)]
unsafe fn matmul_128_128(mat: &[[u64; 2]; 128], src: *const F, dst: *mut F) {
    // SAFETY: caller guarantees 128 elements at `src` and `dst`.
    unsafe {
        let m = mat.as_ptr().cast::<u64>();
        let s = src.cast::<u64>();
        let d = dst.cast::<u64>();
        if N == 2 {
            call3!(crate::calls::matmul_128_128_128, m, s, d);
        } else if N == 3 {
            call3!(crate::calls::matmul_128_128_192, m, s, d);
        } else {
            call3!(crate::calls::matmul_128_128_256, m, s, d);
        }
    }
}

#[inline(always)]
unsafe fn matmul_128_1(bits: *const u64, delta: &F, dst: *mut F) {
    // SAFETY: caller guarantees `bits` has 128 words and `dst` has 128 elements.
    unsafe {
        let dv = delta.0.as_ptr();
        let d = dst.cast::<u64>();
        if N == 2 {
            call3!(crate::calls::matmul_128_1_128, bits, dv, d);
        } else if N == 3 {
            call3!(crate::calls::matmul_128_1_192, bits, dv, d);
        } else {
            call3!(crate::calls::matmul_128_1_256, bits, dv, d);
        }
    }
}

#[inline(always)]
unsafe fn matmul_128_1_xor(bits: *const u64, delta: &F, dst: *mut F) {
    // SAFETY: caller guarantees `bits` has 128 words and `dst` has 128 elements.
    unsafe {
        let dv = delta.0.as_ptr();
        let d = dst.cast::<u64>();
        if N == 2 {
            call3!(crate::calls::matmul_128_1_128_xor, bits, dv, d);
        } else if N == 3 {
            call3!(crate::calls::matmul_128_1_192_xor, bits, dv, d);
        } else {
            call3!(crate::calls::matmul_128_1_256_xor, bits, dv, d);
        }
    }
}

#[inline(always)]
unsafe fn copy_state(src: *const F, dst: *mut F) {
    // SAFETY: caller guarantees `STATE_BITS` elements at `src` and `dst`.
    unsafe {
        copy_elems_128(src, dst);
        if NST == 6 {
            call2!(
                crate::calls::gather_1_1_1_192,
                src.add(128).cast(),
                dst.add(128).cast()
            );
        } else if NST == 8 {
            copy_elems_128(src.add(128), dst.add(128));
        }
    }
}

#[inline(always)]
unsafe fn xor_state(src: *const F, dst: *mut F) {
    // SAFETY: caller guarantees `STATE_BITS` elements at `src` and `dst`.
    unsafe {
        xor_elems_128(src, dst);
        if NST == 6 {
            call2!(
                crate::calls::gather_1_1_1_192_xor,
                src.add(128).cast(),
                dst.add(128).cast()
            );
        } else if NST == 8 {
            xor_elems_128(src.add(128), dst.add(128));
        }
    }
}

#[inline(always)]
unsafe fn matmul_state(
    lo: &[[u64; 2]; STATE_BITS],
    hi: &[[u64; STATE_HI_W]; STATE_BITS],
    src: *const F,
    dst: *mut F,
) {
    // SAFETY: caller guarantees `STATE_BITS` elements at `src` and `dst`.
    unsafe {
        let lp = lo.as_ptr().cast::<u64>();
        let hp = hi.as_ptr().cast::<u64>();
        let s = src.cast::<u64>();
        let d = dst.cast::<u64>();
        if NST == 4 {
            if N == 2 {
                call3!(crate::calls::matmul_128_128_128, lp, s, d);
            } else if N == 3 {
                call3!(crate::calls::matmul_128_128_192, lp, s, d);
            } else {
                call3!(crate::calls::matmul_128_128_256, lp, s, d);
            }
        } else if NST == 6 {
            call3!(crate::calls::matmul_128_128_192, lp, s, d);
            call3!(crate::calls::matmul_128_64_192_xor, hp, s.add(128 * 3), d);
            call3!(
                crate::calls::matmul_64_128_192,
                lp.add(128 * 2),
                s,
                d.add(128 * 3)
            );
            call3!(
                crate::calls::matmul_64_64_192_xor,
                hp.add(128),
                s.add(128 * 3),
                d.add(128 * 3)
            );
        } else {
            call3!(crate::calls::matmul_128_128_256, lp, s, d);
            call3!(crate::calls::matmul_128_128_256_xor, hp, s.add(128 * 4), d);
            call3!(
                crate::calls::matmul_128_128_256,
                lp.add(128 * 2),
                s,
                d.add(128 * 4)
            );
            call3!(
                crate::calls::matmul_128_128_256_xor,
                hp.add(128 * 2),
                s.add(128 * 4),
                d.add(128 * 4)
            );
        }
    }
}

#[inline(always)]
unsafe fn xor_inv_aff_const_state(delta: &F, dst: *mut F) {
    // SAFETY: caller guarantees `STATE_BITS` elements at `dst`.
    unsafe {
        matmul_128_1_xor(INV_AFF_CONST_16.as_ptr(), delta, dst);
        if NST == 6 {
            call3!(
                crate::calls::matmul_64_1_192_xor,
                INV_AFF_CONST_16.as_ptr(),
                delta.0.as_ptr(),
                dst.add(128).cast()
            );
        } else if NST == 8 {
            matmul_128_1_xor(INV_AFF_CONST_16.as_ptr(), delta, dst.add(128));
        }
    }
}

#[inline(always)]
unsafe fn xor_const_bytes_state(
    bytes: &[u8],
    flip_bit0: bool,
    delta: &F,
    bits_128: *mut u64,
    dst: *mut F,
) {
    // SAFETY: `bytes.len() == STATE_BYTES`, `bits_128` holds 128 words, and `dst` holds `STATE_BITS` elements.
    unsafe {
        let mut w01 = [
            u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        ];
        if flip_bit0 {
            w01[0] ^= 1;
        }
        call2!(crate::calls::trans_1_128, w01.as_ptr(), bits_128);
        matmul_128_1_xor(bits_128, delta, dst);
        if NST == 6 {
            let w2 = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
            call2!(crate::calls::trans_1_64, &w2, bits_128);
            call3!(
                crate::calls::matmul_64_1_192_xor,
                bits_128,
                delta.0.as_ptr(),
                dst.add(128).cast()
            );
        } else if NST == 8 {
            let w23 = [
                u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
                u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
            ];
            call2!(crate::calls::trans_1_128, w23.as_ptr(), bits_128);
            matmul_128_1_xor(bits_128, delta, dst.add(128));
        }
    }
}

#[inline(always)]
unsafe fn fmul_state_bytes_in_place(a_p: *const u64, dst: *mut F) {
    // SAFETY: `a_p` holds `STATE_BYTES` elements followed by `POLY`; `dst` holds `STATE_BYTES`.
    unsafe {
        let d = dst.cast::<u64>();
        if NST == 4 {
            if N == 2 {
                call3!(crate::calls::fmul_2_16, a_p, d, d);
            } else if N == 3 {
                call3!(crate::calls::fmul_3_16, a_p, d, d);
            } else {
                call3!(crate::calls::fmul_4_16, a_p, d, d);
            }
        } else if NST == 6 {
            call3!(crate::calls::fmul_3_24, a_p, d, d);
        } else {
            call3!(crate::calls::fmul_4_32, a_p, d, d);
        }
    }
}

#[inline(always)]
unsafe fn scale_state_bytes_xor(scalar_p: &Fp, src: *const F, dst: *mut F) {
    // SAFETY: `scalar_p` holds element + `POLY`; `src` and `dst` hold `STATE_BYTES` elements.
    unsafe {
        let a = scalar_p.0.as_ptr();
        let b = src.cast::<u64>();
        let d = dst.cast::<u64>();
        if NST == 4 {
            if N == 2 {
                call3!(crate::calls::scale_2_16_xor, a, b, d);
            } else if N == 3 {
                call3!(crate::calls::scale_3_16_xor, a, b, d);
            } else {
                call3!(crate::calls::scale_4_16_xor, a, b, d);
            }
        } else if NST == 6 {
            call3!(crate::calls::scale_3_24_xor, a, b, d);
        } else {
            call3!(crate::calls::scale_4_32_xor, a, b, d);
        }
    }
}

#[inline(always)]
unsafe fn broadcast_state_bytes(val: &F, dst: *mut F, xor: bool) {
    // SAFETY: `dst` holds `STATE_BYTES` elements.
    unsafe {
        let a = val.0.as_ptr();
        let d = dst.cast::<u64>();
        if NST == 4 {
            match (N, xor) {
                (2, false) => call2!(crate::calls::gather_2_1_0_16, a, d),
                (2, true) => call2!(crate::calls::gather_2_1_0_16_xor, a, d),
                (3, false) => call2!(crate::calls::gather_3_1_0_16, a, d),
                (3, true) => call2!(crate::calls::gather_3_1_0_16_xor, a, d),
                (_, false) => call2!(crate::calls::gather_4_1_0_16, a, d),
                (_, true) => call2!(crate::calls::gather_4_1_0_16_xor, a, d),
            }
        } else if NST == 6 {
            if xor {
                call2!(crate::calls::gather_3_1_0_24_xor, a, d);
            } else {
                call2!(crate::calls::gather_3_1_0_24, a, d);
            }
        } else if xor {
            call2!(crate::calls::gather_4_1_0_32_xor, a, d);
        } else {
            call2!(crate::calls::gather_4_1_0_32, a, d);
        }
    }
}

#[inline(always)]
unsafe fn mix_bits_state(src: *const F, dst: *mut F) {
    // SAFETY: `src` and `dst` hold `STATE_BITS` elements.
    unsafe {
        matmul_128_128(&MIX_BITS_MAT, src, dst);
        if NST == 6 {
            call3!(
                crate::calls::matmul_64_64_192,
                MIX_BITS_MAT_64.as_ptr(),
                src.add(128).cast(),
                dst.add(128).cast()
            );
        } else if NST == 8 {
            matmul_128_128(&MIX_BITS_MAT, src.add(128), dst.add(128));
        }
    }
}

#[repr(C)]
struct Vec4P {
    v: MaybeUninit<[F; 4]>,
    poly: u64,
}

#[repr(C)]
struct VecStateP {
    v: MaybeUninit<[F; STATE_BYTES]>,
    poly: u64,
}

#[repr(align(8))]
struct EmRk {
    _words: [u32; NST * (ROUNDS + 1)],
}

#[inline(never)]
fn em_expand_key(s: &mut Scratch, pk: &[u8], delta: F) {
    const RCON: [u32; 14] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d,
    ];
    const TOTAL: usize = NST * (ROUNDS + 1);
    let mut rk = MaybeUninit::<EmRk>::uninit();
    let rkp = rk.as_mut_ptr().cast::<u32>();
    // SAFETY: `pk` holds `4 * NST` bytes and `rk` holds `TOTAL` u32s written sequentially `0..TOTAL`.
    unsafe {
        for k in 0..NST {
            rkp.add(k)
                .write(u32::from_le_bytes(pk[4 * k..4 * k + 4].try_into().unwrap()));
        }
        let sub_word = |w: u32| -> u32 {
            u32::from(SBOX[(w & 0xff) as usize])
                | (u32::from(SBOX[((w >> 8) & 0xff) as usize]) << 8)
                | (u32::from(SBOX[((w >> 16) & 0xff) as usize]) << 16)
                | (u32::from(SBOX[(w >> 24) as usize]) << 24)
        };
        for k in NST..TOTAL {
            let mut tmp = rkp.add(k - 1).read();
            if k % NST == 0 {
                tmp = sub_word(tmp.rotate_right(8)) ^ RCON[k / NST - 1];
            } else if NST > 6 && k % NST == 4 {
                tmp = sub_word(tmp);
            }
            rkp.add(k).write(rkp.add(k - NST).read() ^ tmp);
        }
    }
    const RK_BITS: usize = TOTAL * 32;
    const FULL_128: usize = RK_BITS / 128;
    const REM_128: usize = RK_BITS % 128;
    let mut bits_buf = MaybeUninit::<[u64; 128]>::uninit();
    let bp = bits_buf.as_mut_ptr().cast::<u64>();
    let rk_p = rkp.cast_const().cast::<u64>();
    let keys_p = s.keys.as_mut_ptr();
    // SAFETY: `rk` is 8-byte aligned and holds `RK_BITS / 64` initialized words; `s.keys` holds `RK_BITS` `F`.
    unsafe {
        for c in 0..FULL_128 {
            let off = c * 128;
            call2!(crate::calls::trans_1_128, rk_p.add(c * 2), bp);
            matmul_128_1(bp, &delta, keys_p.add(off));
        }
        if REM_128 == 64 {
            let off = FULL_128 * 128;
            call2!(crate::calls::trans_1_64, rk_p.add(FULL_128 * 2), bp);
            if N == 2 {
                call3!(
                    crate::calls::matmul_64_1_128,
                    bp,
                    delta.0.as_ptr(),
                    keys_p.add(off).cast()
                );
            } else if N == 3 {
                call3!(
                    crate::calls::matmul_64_1_192,
                    bp,
                    delta.0.as_ptr(),
                    keys_p.add(off).cast()
                );
            } else {
                call3!(
                    crate::calls::matmul_64_1_256,
                    bp,
                    delta.0.as_ptr(),
                    keys_p.add(off).cast()
                );
            }
        }
    }
}

#[inline(never)]
fn schedule(s: &mut Scratch, delta: F, delta_p: &Fp) -> usize {
    const NK: usize = N * 2;
    let mut at = 32 * NK;
    // SAFETY: `at` is `128 / 192 / 256` elements (`256 / 576 / 1024` words).
    unsafe {
        let mut off = 0;
        while off < at {
            copy_elems_32(s.rows.as_ptr().add(off), s.keys.as_mut_ptr().add(off));
            off += 32;
        }
    }
    let mut rc = 1u8;
    let mut zk_pos = ELL + 1;
    let mut x_word = MaybeUninit::<[F; 32]>::uninit();
    let mut raw_y = MaybeUninit::<[F; 32]>::uninit();
    let mut y_word = MaybeUninit::<[F; 32]>::uninit();
    let mut a0 = MaybeUninit::<[F; 4]>::uninit();
    let mut b0 = MaybeUninit::<[F; 4]>::uninit();
    let mut a1 = Vec4P {
        v: MaybeUninit::uninit(),
        poly: POLY,
    };
    let mut b1 = Vec4P {
        v: MaybeUninit::uninit(),
        poly: POLY,
    };
    let mut c_even = MaybeUninit::<[F; 4]>::uninit();
    let mut c_odd = MaybeUninit::<[F; 4]>::uninit();
    let xw_p = x_word.as_mut_ptr().cast::<F>();
    let ry_p = raw_y.as_mut_ptr().cast::<F>();
    let yw_p = y_word.as_mut_ptr().cast::<F>();
    let a0_p = a0.as_mut_ptr().cast::<F>();
    let b0_p = b0.as_mut_ptr().cast::<F>();
    let a1_p = a1.v.as_mut_ptr().cast::<F>();
    let b1_p = b1.v.as_mut_ptr().cast::<F>();
    let ce_p = c_even.as_mut_ptr().cast::<F>();
    let co_p = c_odd.as_mut_ptr().cast::<F>();
    for j in NK..4 * (ROUNDS + 1) {
        let rotate = j % NK == 0;
        let keys_p = s.keys.as_mut_ptr();
        if rotate || (NK > 6 && j % NK == 4) {
            // SAFETY: all key word offsets lie in `0..128*(ROUNDS+1)`, `at + 32 <= ELL`, and every
            // scratch buffer is overwritten by a proposed call before being read.
            unsafe {
                copy_elems_32(s.rows.as_ptr().add(at), keys_p.add(32 * j));
                at += 32;
                let prev = keys_p.add(32 * (j - 1));
                if rotate {
                    if N == 2 {
                        call2!(
                            crate::calls::gather_1_1_1_48,
                            prev.add(8).cast(),
                            xw_p.cast()
                        );
                        call2!(
                            crate::calls::gather_1_1_1_16,
                            prev.cast(),
                            xw_p.add(24).cast()
                        );
                    } else if N == 3 {
                        call2!(
                            crate::calls::gather_1_1_1_72,
                            prev.add(8).cast(),
                            xw_p.cast()
                        );
                        call2!(
                            crate::calls::gather_1_1_1_24,
                            prev.cast(),
                            xw_p.add(24).cast()
                        );
                    } else {
                        call2!(
                            crate::calls::gather_1_1_1_96,
                            prev.add(8).cast(),
                            xw_p.cast()
                        );
                        call2!(
                            crate::calls::gather_1_1_1_32,
                            prev.cast(),
                            xw_p.add(24).cast()
                        );
                    }
                } else {
                    copy_elems_32(prev, xw_p);
                }
                copy_elems_32(keys_p.add(32 * j), ry_p);
                xor_elems_32(keys_p.add(32 * (j - NK)), ry_p);
                if rotate {
                    let mut m = rc;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        let slot = ry_p.add(b);
                        slot.write(slot.read() ^ delta);
                        m &= m - 1;
                    }
                }
                if N == 2 {
                    call3!(
                        crate::calls::matmul_32_32_128,
                        INV_AFF_4.as_ptr(),
                        ry_p.cast(),
                        yw_p.cast()
                    );
                    call3!(
                        crate::calls::matmul_32_1_128_xor,
                        INV_AFF_CONST_4.as_ptr(),
                        delta.0.as_ptr(),
                        yw_p.cast()
                    );
                } else if N == 3 {
                    call3!(
                        crate::calls::matmul_32_32_192,
                        INV_AFF_4.as_ptr(),
                        ry_p.cast(),
                        yw_p.cast()
                    );
                    call3!(
                        crate::calls::matmul_32_1_192_xor,
                        INV_AFF_CONST_4.as_ptr(),
                        delta.0.as_ptr(),
                        yw_p.cast()
                    );
                } else {
                    call3!(
                        crate::calls::matmul_32_32_256,
                        INV_AFF_4.as_ptr(),
                        ry_p.cast(),
                        yw_p.cast()
                    );
                    call3!(
                        crate::calls::matmul_32_1_256_xor,
                        INV_AFF_CONST_4.as_ptr(),
                        delta.0.as_ptr(),
                        yw_p.cast()
                    );
                }
                fdot8_batch_4(&BASIS_P[0], xw_p, a0_p);
                fdot8_batch_4(&BASIS_P[1], xw_p, a1_p);
                fdot8_batch_4(&BASIS_P[0], yw_p, b0_p);
                fdot8_batch_4(&BASIS_P[1], yw_p, b1_p);
                if N == 2 {
                    call3!(
                        crate::calls::fmul_2_4,
                        a1_p.cast(),
                        b0_p.cast(),
                        ce_p.cast()
                    );
                    call3!(
                        crate::calls::scale_2_4_xor,
                        delta_p.0.as_ptr(),
                        a0_p.cast(),
                        ce_p.cast()
                    );
                    call3!(
                        crate::calls::fmul_2_4,
                        b1_p.cast(),
                        a0_p.cast(),
                        co_p.cast()
                    );
                    call3!(
                        crate::calls::scale_2_4_xor,
                        delta_p.0.as_ptr(),
                        b0_p.cast(),
                        co_p.cast()
                    );
                } else if N == 3 {
                    call3!(
                        crate::calls::fmul_3_4,
                        a1_p.cast(),
                        b0_p.cast(),
                        ce_p.cast()
                    );
                    call3!(
                        crate::calls::scale_3_4_xor,
                        delta_p.0.as_ptr(),
                        a0_p.cast(),
                        ce_p.cast()
                    );
                    call3!(
                        crate::calls::fmul_3_4,
                        b1_p.cast(),
                        a0_p.cast(),
                        co_p.cast()
                    );
                    call3!(
                        crate::calls::scale_3_4_xor,
                        delta_p.0.as_ptr(),
                        b0_p.cast(),
                        co_p.cast()
                    );
                } else {
                    call3!(
                        crate::calls::fmul_4_4,
                        a1_p.cast(),
                        b0_p.cast(),
                        ce_p.cast()
                    );
                    call3!(
                        crate::calls::scale_4_4_xor,
                        delta_p.0.as_ptr(),
                        a0_p.cast(),
                        ce_p.cast()
                    );
                    call3!(
                        crate::calls::fmul_4_4,
                        b1_p.cast(),
                        a0_p.cast(),
                        co_p.cast()
                    );
                    call3!(
                        crate::calls::scale_4_4_xor,
                        delta_p.0.as_ptr(),
                        b0_p.cast(),
                        co_p.cast()
                    );
                }
                for r in 0..4 {
                    s.zk_buf1[zk_pos] = ce_p.add(r).read();
                    s.zk_buf1[zk_pos + 1] = co_p.add(r).read();
                    zk_pos += 2;
                }
            }
            if rotate {
                rc = (rc << 1) ^ if rc & 128 != 0 { 0x1b } else { 0 };
            }
        } else {
            // SAFETY: key word offsets `j`, `j - NK`, `j - 1` are disjoint and in bounds.
            unsafe {
                copy_elems_32(keys_p.add(32 * (j - NK)), keys_p.add(32 * j));
                xor_elems_32(keys_p.add(32 * (j - 1)), keys_p.add(32 * j));
            }
        }
    }
    at
}

#[inline(never)]
fn encryption(
    s: &mut Scratch,
    pk: &[u8],
    block: usize,
    mut at: usize,
    zk2_off: usize,
    delta: F,
    d6_p: &Fp,
) {
    let mut state = MaybeUninit::<[F; STATE_BITS]>::uninit();
    let mut work = MaybeUninit::<[F; STATE_BITS]>::uninit();
    let mut planes = MaybeUninit::<[F; STATE_BITS]>::uninit();
    let mut bits_128 = MaybeUninit::<[u64; 128]>::uninit();
    let mut prod = MaybeUninit::<[F; STATE_BYTES]>::uninit();
    let mut sum = MaybeUninit::<[F; STATE_BYTES]>::uninit();
    let mut mix = MaybeUninit::<[F; STATE_BYTES]>::uninit();
    let mut df = MaybeUninit::<[F; STATE_BYTES]>::uninit();
    let mut bprod = MaybeUninit::<[F; STATE_BYTES]>::uninit();
    let mut a_vec = VecStateP {
        v: MaybeUninit::uninit(),
        poly: POLY,
    };

    let state_p = state.as_mut_ptr().cast::<F>();
    let work_p = work.as_mut_ptr().cast::<F>();
    let planes_p = planes.as_mut_ptr().cast::<F>();
    let bits_p = bits_128.as_mut_ptr().cast::<u64>();
    let prod_p = prod.as_mut_ptr().cast::<F>();
    let sum_p = sum.as_mut_ptr().cast::<F>();
    let mix_p = mix.as_mut_ptr().cast::<F>();
    let df_p = df.as_mut_ptr().cast::<F>();
    let bprod_p = bprod.as_mut_ptr().cast::<F>();
    let a_p = a_vec.v.as_mut_ptr().cast::<F>();

    // Initial state: EM uses `keys[0..STATE_BITS] ^ rows[0..STATE_BITS]`;
    // non-EM uses `keys[0..128] ^ (pk[0..16] ^ (block == 1)) * delta`.
    // SAFETY: `s.keys` has `STATE_BITS * (ROUNDS + 1)` elements; `state` has `STATE_BITS`.
    unsafe {
        copy_state(s.keys.as_ptr(), state_p);
        if IS_EM {
            xor_state(s.rows.as_ptr(), state_p);
        } else {
            xor_const_bytes_state(&pk[..STATE_BYTES], block == 1, &delta, bits_p, state_p);
        }
    }

    let constant_term = ZETA[8].mul(d6_p.as_f().mul(delta));
    let mut out_off = zk2_off;
    for r in (1..ROUNDS).step_by(2) {
        let last = r + 1 == ROUNDS;
        // SAFETY: all buffers match their fixed `STATE_BITS` / `STATE_BYTES` shapes and are
        // written by proposed calls before being read.
        unsafe {
            matmul_state(&SR_MATS.0, &SR_MATS.1, state_p, work_p);
            deinterleave_state_bits(work_p, planes_p);
            combine_bit_planes(0, planes_p, prod_p);
            broadcast_state_bytes(&ZETA[0], sum_p, false);
            for (idx, zeta) in ZETA_P[1..8].iter().enumerate() {
                let j = idx + 1;
                combine_bit_planes(j, planes_p, a_p);
                fmul_state_bytes_in_place(a_p.cast(), sum_p);
                scale_state_bytes_xor(zeta, prod_p, sum_p);
                if j < 7 {
                    fmul_state_bytes_in_place(a_p.cast(), prod_p);
                }
            }
            broadcast_state_bytes(&constant_term, sum_p, true);

            if NST == 4 {
                if N == 2 {
                    call3!(
                        crate::calls::matmul_16_16_128,
                        MC_MATS.0.as_ptr(),
                        sum_p.cast(),
                        mix_p.cast()
                    );
                    call3!(
                        crate::calls::matmul_16_16_128,
                        MC_MATS.1.as_ptr(),
                        sum_p.cast(),
                        df_p.cast()
                    );
                } else if N == 3 {
                    call3!(
                        crate::calls::matmul_16_16_192,
                        MC_MATS.0.as_ptr(),
                        sum_p.cast(),
                        mix_p.cast()
                    );
                    call3!(
                        crate::calls::matmul_16_16_192,
                        MC_MATS.1.as_ptr(),
                        sum_p.cast(),
                        df_p.cast()
                    );
                } else {
                    call3!(
                        crate::calls::matmul_16_16_256,
                        MC_MATS.0.as_ptr(),
                        sum_p.cast(),
                        mix_p.cast()
                    );
                    call3!(
                        crate::calls::matmul_16_16_256,
                        MC_MATS.1.as_ptr(),
                        sum_p.cast(),
                        df_p.cast()
                    );
                }
            } else if NST == 6 {
                call3!(
                    crate::calls::matmul_24_24_192,
                    MC_MATS.0.as_ptr(),
                    sum_p.cast(),
                    mix_p.cast()
                );
                call3!(
                    crate::calls::matmul_24_24_192,
                    MC_MATS.1.as_ptr(),
                    sum_p.cast(),
                    df_p.cast()
                );
            } else {
                call3!(
                    crate::calls::matmul_32_32_256,
                    MC_MATS.0.as_ptr(),
                    sum_p.cast(),
                    mix_p.cast()
                );
                call3!(
                    crate::calls::matmul_32_32_256,
                    MC_MATS.1.as_ptr(),
                    sum_p.cast(),
                    df_p.cast()
                );
            }
            scale_state_bytes_xor(&ALPHA0_P, df_p, mix_p);
            deinterleave_state_bits(s.keys.as_ptr().add(STATE_BITS * r), planes_p);
            combine_bit_planes(0, planes_p, df_p);
            scale_state_bytes_xor(d6_p, df_p, mix_p);

            // On the final round `state` is no longer needed, so build `y_last` directly in `state`.
            let y_src = if last {
                copy_state(s.keys.as_ptr().add(STATE_BITS * ROUNDS), state_p);
                if IS_EM {
                    xor_state(s.rows.as_ptr(), state_p);
                    xor_const_bytes_state(&pk[B..2 * B], false, &delta, bits_p, state_p);
                } else {
                    let pko = STATE_BYTES * (block + 1);
                    xor_const_bytes_state(
                        &pk[pko..pko + STATE_BYTES],
                        false,
                        &delta,
                        bits_p,
                        state_p,
                    );
                }
                state_p as *const F
            } else {
                s.rows.as_ptr().add(at)
            };
            matmul_state(&INV_SR_AFF_MATS.0, &INV_SR_AFF_MATS.1, y_src, work_p);
            xor_inv_aff_const_state(&delta, work_p);
            deinterleave_state_bits(work_p, planes_p);
            combine_bit_planes(1, planes_p, bprod_p);
            for j in 2..8 {
                combine_bit_planes(j, planes_p, a_p);
                fmul_state_bytes_in_place(a_p.cast(), bprod_p);
            }

            let dst = s.zk_buf2.as_mut_ptr().add(out_off).cast::<u64>();
            if NST == 4 {
                if N == 2 {
                    call2!(crate::calls::gather_1_1_1_32, mix_p.cast(), dst);
                    call2!(crate::calls::gather_1_1_1_32_xor, bprod_p.cast(), dst);
                } else if N == 3 {
                    call2!(crate::calls::gather_1_1_1_48, mix_p.cast(), dst);
                    call2!(crate::calls::gather_1_1_1_48_xor, bprod_p.cast(), dst);
                } else {
                    call2!(crate::calls::gather_1_1_1_64, mix_p.cast(), dst);
                    call2!(crate::calls::gather_1_1_1_64_xor, bprod_p.cast(), dst);
                }
            } else if NST == 6 {
                call2!(crate::calls::gather_1_1_1_72, mix_p.cast(), dst);
                call2!(crate::calls::gather_1_1_1_72_xor, bprod_p.cast(), dst);
            } else {
                call2!(crate::calls::gather_1_1_1_128, mix_p.cast(), dst);
                call2!(crate::calls::gather_1_1_1_128_xor, bprod_p.cast(), dst);
            }
            out_off += STATE_BYTES;

            if !last {
                mix_bits_state(s.rows.as_ptr().add(at), state_p);
                xor_state(s.keys.as_ptr().add(STATE_BITS * (r + 1)), state_p);
                at += STATE_BITS;
            }
        }
    }
}

#[inline(never)]
pub(super) fn evaluate(
    s: &mut Scratch,
    pk: &[u8],
    delta: F,
    advice_words: &[u64],
    d_off: usize,
    seed: &[u8],
    proof: &[u8],
) -> F {
    let f0 = F::read(&seed[2 * B..]);
    let f1 = F::read(&seed[3 * B..]);
    let delta_p = Fp::from_f(delta);
    let mut powers = [delta; 6];
    for i in 1..6 {
        powers[i] = powers[i - 1].mul(delta);
    }
    let d5 = powers[4];
    let d6_p = Fp::from_f(powers[5]);

    extract_words(advice_words, d_off, &mut s.corr_buf);
    let mut d_bits = MaybeUninit::<[u64; 128]>::uninit();
    let db_p = d_bits.as_mut_ptr().cast::<u64>();
    let rows_p = s.rows.as_mut_ptr();
    let zk1_p = s.zk_buf1.as_mut_ptr();
    let tmp = s.tmp_b.as_mut_ptr();
    // SAFETY: `s.rows[..ELL]`, `s.zk_buf1[..ELL]`, and `s.tmp_b` (512 words) stay within bounds.
    unsafe {
        const FULL_128: usize = ELL / 128;
        const REM_128: usize = ELL % 128;
        const FULL_64: usize = ELL / 64;
        const REM_64: usize = ELL % 64;
        if N == 2 {
            if W_MAX == 256 {
                for c in 0..FULL_64 {
                    let off = c * 64;
                    call2!(crate::calls::trans_1_64, s.corr_buf.as_ptr().add(c), db_p);
                    call3!(
                        crate::calls::matmul_64_1_128_xor,
                        db_p,
                        delta.0.as_ptr(),
                        rows_p.add(off).cast()
                    );
                    call2!(crate::calls::gather_2_1_0_64, delta.0.as_ptr(), tmp);
                    call2!(
                        crate::calls::gather_1_1_1_128_xor,
                        rows_p.add(off).cast(),
                        tmp
                    );
                    tmp.add(128).write(POLY);
                    call3!(
                        crate::calls::fmul_2_64,
                        tmp,
                        rows_p.add(off).cast(),
                        zk1_p.add(off).cast()
                    );
                }
            } else {
                for c in 0..FULL_128 {
                    let off = c * 128;
                    call2!(
                        crate::calls::trans_1_128,
                        s.corr_buf.as_ptr().add(c * 2),
                        db_p
                    );
                    matmul_128_1_xor(db_p, &delta, rows_p.add(off));
                    call2!(crate::calls::gather_2_1_0_128, delta.0.as_ptr(), tmp);
                    call2!(
                        crate::calls::gather_1_1_1_256_xor,
                        rows_p.add(off).cast(),
                        tmp
                    );
                    tmp.add(256).write(POLY);
                    call3!(
                        crate::calls::fmul_2_128,
                        tmp,
                        rows_p.add(off).cast(),
                        zk1_p.add(off).cast()
                    );
                }
                if REM_128 == 64 {
                    let off = FULL_128 * 128;
                    call2!(
                        crate::calls::trans_1_64,
                        s.corr_buf.as_ptr().add(FULL_128 * 2),
                        db_p
                    );
                    call3!(
                        crate::calls::matmul_64_1_128_xor,
                        db_p,
                        delta.0.as_ptr(),
                        rows_p.add(off).cast()
                    );
                    call2!(crate::calls::gather_2_1_0_64, delta.0.as_ptr(), tmp);
                    call2!(
                        crate::calls::gather_1_1_1_128_xor,
                        rows_p.add(off).cast(),
                        tmp
                    );
                    tmp.add(128).write(POLY);
                    call3!(
                        crate::calls::fmul_2_64,
                        tmp,
                        rows_p.add(off).cast(),
                        zk1_p.add(off).cast()
                    );
                }
            }
        } else if N == 3 {
            for c in 0..FULL_128 {
                let off = c * 128;
                call2!(
                    crate::calls::trans_1_128,
                    s.corr_buf.as_ptr().add(c * 2),
                    db_p
                );
                matmul_128_1_xor(db_p, &delta, rows_p.add(off));
                call2!(crate::calls::gather_3_1_0_128, delta.0.as_ptr(), tmp);
                call2!(
                    crate::calls::gather_1_1_1_384_xor,
                    rows_p.add(off).cast(),
                    tmp
                );
                tmp.add(384).write(POLY);
                call3!(
                    crate::calls::fmul_3_128,
                    tmp,
                    rows_p.add(off).cast(),
                    zk1_p.add(off).cast()
                );
            }
            if REM_128 == 64 {
                let off = FULL_128 * 128;
                call2!(
                    crate::calls::trans_1_64,
                    s.corr_buf.as_ptr().add(FULL_128 * 2),
                    db_p
                );
                call3!(
                    crate::calls::matmul_64_1_192_xor,
                    db_p,
                    delta.0.as_ptr(),
                    rows_p.add(off).cast()
                );
                call2!(crate::calls::gather_3_1_0_64, delta.0.as_ptr(), tmp);
                call2!(
                    crate::calls::gather_1_1_1_192_xor,
                    rows_p.add(off).cast(),
                    tmp
                );
                tmp.add(192).write(POLY);
                call3!(
                    crate::calls::fmul_3_64,
                    tmp,
                    rows_p.add(off).cast(),
                    zk1_p.add(off).cast()
                );
            }
        } else {
            for c in 0..FULL_64 {
                let off = c * 64;
                call2!(crate::calls::trans_1_64, s.corr_buf.as_ptr().add(c), db_p);
                call3!(
                    crate::calls::matmul_64_1_256_xor,
                    db_p,
                    delta.0.as_ptr(),
                    rows_p.add(off).cast()
                );
                call2!(crate::calls::gather_4_1_0_64, delta.0.as_ptr(), tmp);
                call2!(
                    crate::calls::gather_1_1_1_256_xor,
                    rows_p.add(off).cast(),
                    tmp
                );
                tmp.add(256).write(POLY);
                call3!(
                    crate::calls::fmul_4_64,
                    tmp,
                    rows_p.add(off).cast(),
                    zk1_p.add(off).cast()
                );
            }
            if REM_64 == 32 {
                let off = FULL_64 * 64;
                call2!(
                    crate::calls::trans_1_32,
                    s.corr_buf.as_ptr().add(FULL_64),
                    db_p
                );
                call3!(
                    crate::calls::matmul_32_1_256_xor,
                    db_p,
                    delta.0.as_ptr(),
                    rows_p.add(off).cast()
                );
                call2!(crate::calls::gather_4_1_0_32, delta.0.as_ptr(), tmp);
                call2!(
                    crate::calls::gather_1_1_1_128_xor,
                    rows_p.add(off).cast(),
                    tmp
                );
                tmp.add(128).write(POLY);
                call3!(
                    crate::calls::fmul_4_32,
                    tmp,
                    rows_p.add(off).cast(),
                    zk1_p.add(off).cast()
                );
            }
        }
    }
    s.zk_buf1[ELL] = s.rows[0].mul(s.rows[1]);
    let at = if IS_EM {
        em_expand_key(s, &pk[..B], delta);
        STATE_BITS
    } else {
        schedule(s, delta, &delta_p)
    };
    let block_zk2 = (ROUNDS / 2) * STATE_BYTES;
    for b in 0..BETA {
        encryption(
            s,
            pk,
            b,
            at + b * STATE_BITS * (ROUNDS / 2 - 1),
            b * block_zk2,
            delta,
            &d6_p,
        );
    }

    s.powers.build(f0);
    let mut acc0 = s.powers.eval(F::default(), false, &s.zk_buf1).mul(d5);
    acc0 = s.powers.eval(acc0, true, &s.zk_buf2);
    s.powers.build(f1);
    let mut acc1 = s.powers.eval(F::default(), false, &s.zk_buf1).mul(d5);
    acc1 = s.powers.eval(acc1, true, &s.zk_buf2);

    let mut a = acc0.mul(F::read(seed)).fmacc(acc1, F::read(&seed[B..])) ^ s.rows[ELL];
    for i in 0..6 {
        let mut v = F::read(&proof[B * i..]);
        if i < 5 {
            v = v ^ s.rows[ELL + i + 1];
        }
        a = a.fmacc(v, powers[i]);
    }
    a
}
