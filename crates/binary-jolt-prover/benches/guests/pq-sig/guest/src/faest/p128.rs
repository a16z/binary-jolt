//! FAEST-128s parameter set and call-shape bindings.
//!
//! Parameters and embedded table data follow `faest-ref`
//! (https://github.com/faest-sign/faest-ref): `instances.c`, `fields_constants.c`, and
//! `faest_aes.c.in` at `v3.1.1` (`33f1f7c8c106cddc7a495e7bb49f0ea118b18061`), and
//! `tables/pregenerated/tables_128s.h` at `v3.0.0` (`ebefcbd8adda5faf447ef3dba5103794d17b4281`).
//! Copyright (c) 2023-2026 Sebastian Ramacher, AIT Austrian Institute of Technology
//! Changed: encoded as Rust compile-time constants with local batch widths and call bindings.

use crate::calls::{
    aes128_g1_2_1 as tree_g1, aes128_g2_2_1 as tree_g2, aes128_g4_2_1 as tree_g4,
    aes128_g8_2_1 as tree_g8, aes128_g8_9_0 as col_aes_lo, aes128_g16_2_1 as tree_g16,
    aes128_g16_9_0 as col_aes_hi, aes128_g32_2_1 as tree_g32, aes128_g32_4_0 as leaf_g_lo,
    aes128_g64_2_1 as tree_g64, aes128_g64_4_0 as leaf_g_hi, gather_1_1_1_15_xor as col_corr_xor,
    gather_1_2_18_9 as head_g_tail_hi, gather_1_2_18_9 as head_g_tail_lo,
    gather_1_2_18_14 as head_g_full_lo, gather_1_2_18_28 as head_g_full_hi,
    gather_1_3_18_8 as lift_gt_full_lo, gather_1_3_18_9 as lift_gt_rem_hi,
    gather_1_3_18_9 as lift_gt_rem_lo, gather_1_3_18_16 as lift_gt_full_hi,
    gather_1_4_18_8 as lift_g4_full_lo, gather_1_4_18_9 as lift_g4_rem_hi,
    gather_1_4_18_9 as lift_g4_rem_lo, gather_1_4_18_16 as lift_g4_full_hi,
    gather_2_1_4_32 as gx0_lo, gather_2_1_4_64 as gx0_hi, gather_2_1_11_8 as gkey_lo_lo,
    gather_2_1_11_8 as gkey_hi_lo, gather_2_1_11_16 as gkey_lo_hi, gather_2_1_11_16 as gkey_hi_hi,
    gather_2_3_4_32 as gx1_lo, gather_2_3_4_64 as gx1_hi, gather_2_4_9_9 as lift_g8_rem,
    gather_2_4_9_16 as lift_g8_full, matmul_1_25_320_xor as mask_gamma_tail_lo,
    matmul_1_48_320 as mask_gamma_ow_lo, matmul_1_48_320_xor as mask_gamma_xor_lo,
    matmul_1_57_320_xor as mask_gamma_tail_hi, matmul_1_64_320 as mask_gamma_ow_hi,
    matmul_1_64_320 as mask_gamma_xor_hi, matmul_1_121_128 as lift_delta_lo,
    matmul_1_121_128 as lift_delta_hi_xor, matmul_10_21_128 as mask_tree_ow_s,
    matmul_10_21_128 as mask_tree_ow_l, matmul_10_21_128_xor as mask_tree_xor_s,
    matmul_10_21_128_xor as mask_tree_xor_l, matmul_10_56_128_xor as mask_gate_tail_xor,
    matmul_10_128_128_xor as mask_gate_128_xor, matmul_11_1_1152_xor as col_hfix_s,
    matmul_11_1_1152_xor as col_hfix_l, matmul_12_8_1152 as col_mm_s_ow_lo,
    matmul_12_8_1152 as col_mm_l_ow_lo, matmul_12_8_1152_xor as col_mm_s_xor_lo,
    matmul_12_8_1152_xor as col_mm_l_xor_lo, matmul_12_16_1152 as col_mm_s_ow_hi,
    matmul_12_16_1152 as col_mm_l_ow_hi, matmul_12_16_1152_xor as col_mm_s_xor_hi,
    matmul_12_16_1152_xor as col_mm_l_xor_hi, matmul_56_121_128 as lbl_lo_tail,
    matmul_56_121_128 as lbl_hi_tail_xor, matmul_64_57_128_xor as lift_mtail_rem_xor,
    matmul_64_64_128 as lift_mtail_64_ow, matmul_64_64_128 as lift_mtail_64_xor,
    matmul_128_57_128_xor as lift_m128_rem_xor, matmul_128_64_128 as lift_m128_64_ow,
    matmul_128_64_128 as lift_m128_64_xor, matmul_128_121_128 as lbl_lo_full,
    matmul_128_121_128 as lbl_hi_full_xor, scalew_2_32_xor as scalew_lo,
    scalew_2_64_xor as scalew_hi, trans_56_10 as mask_gate_tail_trans, trans_57_192 as lift_tt_rem,
    trans_57_256 as lift_t4_rem, trans_57_512 as lift_t8_rem, trans_64_192 as lift_tt_full,
    trans_64_256 as lift_t4_full, trans_64_512 as lift_t8_full,
};
const IS_EM: bool = false;
const N: usize = 2;
const NST: usize = 4;
const BETA: usize = 1;
pub const PK: usize = 32;
const ROUNDS: usize = 10;
const SBOX_WORDS: usize = 10;
const SHAKE_RATE: usize = 21;
const TAU: usize = 11;
const GRIND: usize = 7;
const OPEN: usize = 102;
const GATES: usize = 312;
const ELL: usize = 960;
const STREAM: usize = 18;
const WIDE_POLY: u64 = 0x100d;
const POLY: u64 = 0x87;
const DATA: &[u8] = include_bytes!("128s.bin");

// Batch widths for W_MAX = 512 (_HI) and W_MAX = 256 (_LO).
const TREE_K_HI: usize = 64;
const TREE_K_LO: usize = 64;
const GKEY_LO_K_HI: usize = 16;
const GKEY_LO_K_LO: usize = 8;
const GKEY_HI_K_HI: usize = 16;
const GKEY_HI_K_LO: usize = 8;
const LEAF_K_HI: usize = 64;
const LEAF_K_LO: usize = 32;
const COL_K_HI: usize = 16;
const COL_K_LO: usize = 8;
const GAMMA_K_HI: usize = 64;
const GAMMA_K_LO: usize = 48;
const HEAD_G_K_HI: usize = 28;
const HEAD_G_K_LO: usize = 14;
const LIFT_W8_HI: usize = 1;
const LIFT_W8_LO: usize = 0;
const LIFT_G8_K: usize = 16;
const LIFT_G8_REM_FULL: usize = 3;
const LIFT_G4_K_HI: usize = 16;
const LIFT_G4_REM_FULL_HI: usize = 3;
const LIFT_G4_K_LO: usize = 8;
const LIFT_G4_REM_FULL_LO: usize = 6;
const LIFT_GT_K_HI: usize = 16;
const LIFT_GT_REM_FULL_HI: usize = 3;
const LIFT_GT_K_LO: usize = 8;
const LIFT_GT_REM_FULL_LO: usize = 6;

#[path = "verify.rs"]
mod verify;
#[cfg(not(target_os = "none"))]
pub use verify::SIGNATURE;
pub use verify::verify_batch;
#[cfg(test)]
pub use verify::{CHALLENGE_BYTES, GRIND_BITS, check_grinding};
