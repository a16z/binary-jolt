//! FAEST-EM-256s parameter set and call-shape bindings.
//!
//! Parameters and embedded table data follow `faest-ref`
//! (https://github.com/faest-sign/faest-ref): `instances.c`, `fields_constants.c`, and
//! `faest_aes.c.in` at `v3.1.1` (`33f1f7c8c106cddc7a495e7bb49f0ea118b18061`), and
//! `tables/pregenerated/tables_256s.h` at `v3.0.0` (`ebefcbd8adda5faf447ef3dba5103794d17b4281`).
//! Copyright (c) 2023-2026 Sebastian Ramacher, AIT Austrian Institute of Technology
//! Changed: encoded as Rust compile-time constants with local batch widths and call bindings.

use crate::calls::{
    aes256_g1_4_1 as tree_g1, aes256_g2_4_1 as tree_g2, aes256_g4_4_1 as tree_g4,
    aes256_g8_4_1 as tree_g8, aes256_g16_4_1 as tree_g16, aes256_g16_15_0 as col_aes_hi,
    aes256_g16_15_0 as col_aes_lo, aes256_g32_4_1 as tree_g32, aes256_g64_4_0 as leaf_g_hi,
    aes256_g64_4_0 as leaf_g_lo, aes256_g64_4_1 as tree_g64, gather_1_1_1_28_xor as col_corr_xor,
    gather_1_4_30_10 as head_g_tail_hi, gather_1_4_30_10 as head_g_tail_lo,
    gather_1_4_30_10 as lift_g4_rem_hi, gather_1_4_30_10 as lift_g4_rem_lo,
    gather_1_4_30_10 as lift_gt_rem_hi, gather_1_4_30_10 as lift_gt_rem_lo,
    gather_1_4_30_16 as head_g_full_hi, gather_1_4_30_16 as head_g_full_lo,
    gather_1_4_30_16 as lift_g4_full_hi, gather_1_4_30_16 as lift_g4_full_lo,
    gather_1_4_30_16 as lift_gt_full_hi, gather_1_4_30_16 as lift_gt_full_lo,
    gather_2_4_15_10 as lift_g8_rem, gather_2_4_15_16 as lift_g8_full, gather_4_1_4_16 as gx0_lo,
    gather_4_1_4_32 as gx0_hi, gather_4_1_8_8 as gkey_hi_lo, gather_4_1_8_16 as gkey_hi_hi,
    gather_4_1_22_2 as gkey_lo_lo, gather_4_1_22_4 as gkey_lo_hi, gather_4_3_4_16 as gx1_lo,
    gather_4_3_4_32 as gx1_hi, matmul_1_30_704_xor as mask_gamma_tail_hi,
    matmul_1_30_704_xor as mask_gamma_tail_lo, matmul_1_44_704 as mask_gamma_ow_hi,
    matmul_1_44_704 as mask_gamma_ow_lo, matmul_1_44_704_xor as mask_gamma_xor_hi,
    matmul_1_44_704_xor as mask_gamma_xor_lo, matmul_1_122_256_xor as lift_delta_hi_xor,
    matmul_1_128_256 as lift_delta_lo, matmul_10_21_256_xor as mask_tree_xor_s,
    matmul_10_23_256 as mask_tree_ow_l, matmul_10_23_256 as mask_tree_ow_s,
    matmul_10_23_256_xor as mask_tree_xor_l, matmul_10_56_256_xor as mask_gate_tail_xor,
    matmul_10_128_256_xor as mask_gate_128_xor, matmul_11_1_1920_xor as col_hfix_s,
    matmul_12_1_1920_xor as col_hfix_l, matmul_12_16_1920 as col_mm_s_ow_hi,
    matmul_12_16_1920 as col_mm_s_ow_lo, matmul_12_16_1920_xor as col_mm_s_xor_hi,
    matmul_12_16_1920_xor as col_mm_s_xor_lo, matmul_13_16_1920 as col_mm_l_ow_hi,
    matmul_13_16_1920 as col_mm_l_ow_lo, matmul_13_16_1920_xor as col_mm_l_xor_hi,
    matmul_13_16_1920_xor as col_mm_l_xor_lo, matmul_32_58_256_xor as lift_mtail_rem_xor,
    matmul_32_64_256 as lift_mtail_64_ow, matmul_32_64_256_xor as lift_mtail_64_xor,
    matmul_56_122_256_xor as lbl_hi_tail_xor, matmul_56_128_256 as lbl_lo_tail,
    matmul_128_58_256_xor as lift_m128_rem_xor, matmul_128_64_256 as lift_m128_64_ow,
    matmul_128_64_256_xor as lift_m128_64_xor, matmul_128_122_256_xor as lbl_hi_full_xor,
    matmul_128_128_256 as lbl_lo_full, scalew_4_16_xor as scalew_lo, scalew_4_32_xor as scalew_hi,
    trans_56_10 as mask_gate_tail_trans, trans_58_256 as lift_t4_rem, trans_58_256 as lift_tt_rem,
    trans_58_512 as lift_t8_rem, trans_64_256 as lift_t4_full, trans_64_256 as lift_tt_full,
    trans_64_512 as lift_t8_full,
};
const IS_EM: bool = true;
const N: usize = 4;
const NST: usize = 8;
const BETA: usize = 1;
pub const PK: usize = 64;
const ROUNDS: usize = 14;
const SBOX_WORDS: usize = 0;
const SHAKE_RATE: usize = 17;
const TAU: usize = 22;
const GRIND: usize = 6;
const OPEN: usize = 218;
const GATES: usize = 696;
const ELL: usize = 1792;
const STREAM: usize = 30;
const WIDE_POLY: u64 = 0xa0011;
const POLY: u64 = 0x425;
const DATA: &[u8] = include_bytes!("256s.bin");

const TREE_K_HI: usize = 64;
const TREE_K_LO: usize = 32;
const GKEY_LO_K_HI: usize = 4;
const GKEY_LO_K_LO: usize = 2;
const GKEY_HI_K_HI: usize = 16;
const GKEY_HI_K_LO: usize = 8;
const LEAF_K_HI: usize = 64;
const LEAF_K_LO: usize = 64;
const COL_K_HI: usize = 16;
const COL_K_LO: usize = 16;
const GAMMA_K_HI: usize = 44;
const GAMMA_K_LO: usize = 44;
const HEAD_G_K_HI: usize = 16;
const HEAD_G_K_LO: usize = 16;
const LIFT_W8_HI: usize = 3;
const LIFT_W8_LO: usize = 3;
const LIFT_G8_K: usize = 16;
const LIFT_G8_REM_FULL: usize = 3;
const LIFT_G4_K_HI: usize = 16;
const LIFT_G4_REM_FULL_HI: usize = 3;
const LIFT_G4_K_LO: usize = 16;
const LIFT_G4_REM_FULL_LO: usize = 3;
const LIFT_GT_K_HI: usize = 16;
const LIFT_GT_REM_FULL_HI: usize = 3;
const LIFT_GT_K_LO: usize = 16;
const LIFT_GT_REM_FULL_LO: usize = 3;

#[path = "verify.rs"]
mod verify;
#[cfg(not(target_os = "none"))]
pub use verify::SIGNATURE;
pub use verify::verify_batch;
#[cfg(test)]
pub use verify::{CHALLENGE_BYTES, GRIND_BITS, check_grinding};
