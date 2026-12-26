//! FAEST-EM-192s parameter set and call-shape bindings.
//!
//! Parameters and embedded table data follow `faest-ref`
//! (https://github.com/faest-sign/faest-ref): `instances.c`, `fields_constants.c`, and
//! `faest_aes.c.in` at `v3.1.1` (`33f1f7c8c106cddc7a495e7bb49f0ea118b18061`), and
//! `tables/pregenerated/tables_em_192s.h` at `v3.0.0` (`ebefcbd8adda5faf447ef3dba5103794d17b4281`).
//! Copyright (c) 2023-2026 Sebastian Ramacher, AIT Austrian Institute of Technology
//! Changed: encoded as Rust compile-time constants with local batch widths and call bindings.

use crate::calls::{
    aes192_g1_3_1 as tree_g1, aes192_g2_3_1 as tree_g2, aes192_g4_3_1 as tree_g4,
    aes192_g8_3_1 as tree_g8, aes192_g16_3_1 as tree_g16, aes192_g16_10_0 as col_aes_hi,
    aes192_g16_10_0 as col_aes_lo, aes192_g32_3_1 as tree_g32, aes192_g64_3_0 as leaf_g_hi,
    aes192_g64_3_0 as leaf_g_lo, aes192_g64_3_1 as tree_g64, gather_1_1_1_18_xor as col_corr_xor,
    gather_1_2_20_8 as lift_gt_rem_hi, gather_1_2_20_8 as lift_gt_rem_lo,
    gather_1_2_20_16 as lift_gt_full_hi, gather_1_2_20_16 as lift_gt_full_lo,
    gather_1_3_20_16 as head_g_tail_hi, gather_1_3_20_16 as head_g_tail_lo,
    gather_1_3_20_24 as head_g_full_hi, gather_1_3_20_24 as head_g_full_lo,
    gather_2_4_10_8 as lift_g8_rem, gather_2_4_10_8 as lift_g4_rem_hi,
    gather_2_4_10_8 as lift_g4_rem_lo, gather_2_4_10_16 as lift_g8_full,
    gather_2_4_10_16 as lift_g4_full_hi, gather_2_4_10_16 as lift_g4_full_lo,
    gather_3_1_4_16 as gx0_lo, gather_3_1_4_32 as gx0_hi, gather_3_1_8_8 as gkey_hi_lo,
    gather_3_1_8_16 as gkey_hi_hi, gather_3_1_16_4 as gkey_lo_lo, gather_3_1_16_8 as gkey_lo_hi,
    gather_3_3_4_16 as gx1_lo, gather_3_3_4_32 as gx1_hi, matmul_1_56_192_xor as lift_delta_hi_xor,
    matmul_1_56_512_xor as mask_gamma_tail_hi, matmul_1_56_512_xor as mask_gamma_tail_lo,
    matmul_1_64_512 as mask_gamma_ow_hi, matmul_1_64_512 as mask_gamma_ow_lo,
    matmul_1_64_512_xor as mask_gamma_xor_hi, matmul_1_64_512_xor as mask_gamma_xor_lo,
    matmul_1_128_192 as lift_delta_lo, matmul_10_21_192_xor as mask_tree_xor_s,
    matmul_10_23_192 as mask_tree_ow_l, matmul_10_23_192 as mask_tree_ow_s,
    matmul_10_23_192_xor as mask_tree_xor_l, matmul_10_120_192_xor as mask_gate_tail_xor,
    matmul_10_128_192_xor as mask_gate_128_xor, matmul_11_1_1280_xor as col_hfix_s,
    matmul_12_1_1280_xor as col_hfix_l, matmul_12_16_1280 as col_mm_s_ow_hi,
    matmul_12_16_1280 as col_mm_s_ow_lo, matmul_12_16_1280_xor as col_mm_s_xor_hi,
    matmul_12_16_1280_xor as col_mm_s_xor_lo, matmul_13_16_1280 as col_mm_l_ow_hi,
    matmul_13_16_1280 as col_mm_l_ow_lo, matmul_13_16_1280_xor as col_mm_l_xor_hi,
    matmul_13_16_1280_xor as col_mm_l_xor_lo, matmul_64_56_192_xor as lift_mtail_rem_xor,
    matmul_64_64_192 as lift_mtail_64_ow, matmul_64_64_192_xor as lift_mtail_64_xor,
    matmul_120_56_192_xor as lbl_hi_tail_xor, matmul_120_128_192 as lbl_lo_tail,
    matmul_128_56_192_xor as lbl_hi_full_xor, matmul_128_56_192_xor as lift_m128_rem_xor,
    matmul_128_64_192 as lift_m128_64_ow, matmul_128_64_192_xor as lift_m128_64_xor,
    matmul_128_128_192 as lbl_lo_full, scalew_3_16_xor as scalew_lo, scalew_3_32_xor as scalew_hi,
    trans_56_128 as lift_tt_rem, trans_56_512 as lift_t8_rem, trans_56_512 as lift_t4_rem,
    trans_64_128 as lift_tt_full, trans_64_512 as lift_t8_full, trans_64_512 as lift_t4_full,
    trans_120_10 as mask_gate_tail_trans,
};
const IS_EM: bool = true;
const N: usize = 3;
const NST: usize = 6;
const BETA: usize = 1;
pub const PK: usize = 48;
const ROUNDS: usize = 12;
const SBOX_WORDS: usize = 0;
const SHAKE_RATE: usize = 17;
const TAU: usize = 16;
const GRIND: usize = 8;
const OPEN: usize = 162;
const GATES: usize = 504;
const ELL: usize = 1152;
const STREAM: usize = 20;
const WIDE_POLY: u64 = 0x2019;
const POLY: u64 = 0x87;
const DATA: &[u8] = include_bytes!("em192s.bin");

const TREE_K_HI: usize = 64;
const TREE_K_LO: usize = 32;
const GKEY_LO_K_HI: usize = 8;
const GKEY_LO_K_LO: usize = 4;
const GKEY_HI_K_HI: usize = 16;
const GKEY_HI_K_LO: usize = 8;
const LEAF_K_HI: usize = 64;
const LEAF_K_LO: usize = 64;
const COL_K_HI: usize = 16;
const COL_K_LO: usize = 16;
const GAMMA_K_HI: usize = 64;
const GAMMA_K_LO: usize = 64;
const HEAD_G_K_HI: usize = 24;
const HEAD_G_K_LO: usize = 24;
const LIFT_W8_HI: usize = 2;
const LIFT_W8_LO: usize = 2;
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
