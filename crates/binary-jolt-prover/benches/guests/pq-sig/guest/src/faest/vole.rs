//! Batch all-but-one vector commitment (BAVC) and VOLE reconstruction.
//!
//! Follows `faest-ref` (https://github.com/faest-sign/faest-ref): `bavc.c`, `vole.c`, and
//! `leaf_hash.c` at `v3.1.1` (`33f1f7c8c106cddc7a495e7bb49f0ea118b18061`), and the precomputed
//! CRT/VOLE tables of `tables/pregenerated/tables_*.h` at `v3.0.0`
//! (`ebefcbd8adda5faf447ef3dba5103794d17b4281`).
//! Copyright (c) 2023-2026 Sebastian Ramacher, AIT Austrian Institute of Technology
//! Changed: rewritten in `no_std` Rust using whole-level AES grids, `gf2_matmul` columns, and batched CRT lifting.

use super::*;
use core::mem::MaybeUninit;
#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
use core::ptr::null;

static CRT: [F; LIVE] = table(0);
static TREE: [F; LIVE] = table(LIVE * B);
static GATE: [F; GATES] = table(2 * LIVE * B);
static G: [F; GATES] = table((2 * LIVE + GATES) * B);

const _: () = {
    use crate::calls::assert_w_max;
    assert_w_max(tree_g1::spans());
    assert_w_max(tree_g2::spans());
    assert_w_max(tree_g4::spans());
    assert_w_max(tree_g8::spans());
    assert_w_max(tree_g16::spans());
    assert_w_max(tree_g32::spans());
    if !(W_MAX == 256 && TREE_K_LO == 32) {
        assert_w_max(tree_g64::spans());
    }
    if W_MAX == 256 {
        assert_w_max(gkey_lo_lo::spans());
        if LONG_TREES != 0 {
            assert_w_max(gkey_hi_lo::spans());
        }
        assert_w_max(leaf_g_lo::spans());
        if !IS_EM {
            assert_w_max(gx0_lo::spans());
            assert_w_max(gx1_lo::spans());
            assert_w_max(scalew_lo::spans());
        }
        assert_w_max(col_aes_lo::spans());
        assert_w_max(col_mm_s_ow_lo::spans());
        assert_w_max(col_mm_s_xor_lo::spans());
        if LONG_TREES != 0 {
            assert_w_max(col_mm_l_ow_lo::spans());
            assert_w_max(col_mm_l_xor_lo::spans());
        }
        assert_w_max(mask_gamma_ow_lo::spans());
        assert_w_max(mask_gamma_xor_lo::spans());
        if !LIVE.is_multiple_of(GAMMA_K_LO) {
            assert_w_max(mask_gamma_tail_lo::spans());
        }
        assert_w_max(head_g_full_lo::spans());
        if !LIVE.is_multiple_of(HEAD_G_K_LO) {
            assert_w_max(head_g_tail_lo::spans());
        }
    } else {
        assert_w_max(gkey_lo_hi::spans());
        if LONG_TREES != 0 {
            assert_w_max(gkey_hi_hi::spans());
        }
        assert_w_max(leaf_g_hi::spans());
        if !IS_EM {
            assert_w_max(gx0_hi::spans());
            assert_w_max(gx1_hi::spans());
            assert_w_max(scalew_hi::spans());
        }
        assert_w_max(col_aes_hi::spans());
        assert_w_max(col_mm_s_ow_hi::spans());
        assert_w_max(col_mm_s_xor_hi::spans());
        if LONG_TREES != 0 {
            assert_w_max(col_mm_l_ow_hi::spans());
            assert_w_max(col_mm_l_xor_hi::spans());
        }
        assert_w_max(mask_gamma_ow_hi::spans());
        assert_w_max(mask_gamma_xor_hi::spans());
        if !LIVE.is_multiple_of(GAMMA_K_HI) {
            assert_w_max(mask_gamma_tail_hi::spans());
        }
        assert_w_max(head_g_full_hi::spans());
        if !LIVE.is_multiple_of(HEAD_G_K_HI) {
            assert_w_max(head_g_tail_hi::spans());
        }
    }
    assert_w_max(col_corr_xor::spans());
    if MAX_DEPTH <= 8 {
        assert_w_max(crate::calls::trans_1_8::spans());
    } else {
        assert_w_max(crate::calls::trans_1_12::spans());
    }
    assert_w_max(col_hfix_s::spans());
    assert_w_max(mask_tree_ow_s::spans());
    assert_w_max(mask_tree_xor_s::spans());
    if LONG_TREES != 0 {
        assert_w_max(col_hfix_l::spans());
        assert_w_max(mask_tree_ow_l::spans());
        assert_w_max(mask_tree_xor_l::spans());
    }
    assert_w_max(lbl_lo_full::spans());
    if !GATES.is_multiple_of(128) {
        assert_w_max(lbl_lo_tail::spans());
    }
    if LIVE > 128 {
        assert_w_max(lbl_hi_full_xor::spans());
        if !GATES.is_multiple_of(128) {
            assert_w_max(lbl_hi_tail_xor::spans());
        }
        assert_w_max(lift_delta_hi_xor::spans());
    }
    assert_w_max(crate::calls::trans_128_10::spans());
    assert_w_max(mask_gate_128_xor::spans());
    if !GATES.is_multiple_of(128) {
        assert_w_max(mask_gate_tail_trans::spans());
        assert_w_max(mask_gate_tail_xor::spans());
    }
    assert_w_max(lift_delta_lo::spans());
    const W8: usize = if W_MAX == 256 { LIFT_W8_LO } else { LIFT_W8_HI };
    const W4: usize = (WITNESS_WORDS - 8 * W8) / 4;
    const WT: usize = WITNESS_WORDS - 8 * W8 - 4 * W4;
    const C_FULL: usize = LIVE / 64;
    const C_REM: usize = LIVE % 64;
    if W8 != 0 {
        assert_w_max(lift_g8_full::spans());
        assert_w_max(lift_t8_full::spans());
        if C_REM != 0 {
            assert_w_max(lift_t8_rem::spans());
            if C_REM > LIFT_G8_REM_FULL * LIFT_G8_K {
                assert_w_max(lift_g8_rem::spans());
            }
        }
    }
    if W4 != 0 {
        if W_MAX == 256 {
            assert_w_max(lift_g4_full_lo::spans());
            if C_REM > LIFT_G4_REM_FULL_LO * LIFT_G4_K_LO {
                assert_w_max(lift_g4_rem_lo::spans());
            }
        } else {
            assert_w_max(lift_g4_full_hi::spans());
            if C_REM > LIFT_G4_REM_FULL_HI * LIFT_G4_K_HI {
                assert_w_max(lift_g4_rem_hi::spans());
            }
        }
        assert_w_max(lift_t4_full::spans());
        if C_REM != 0 {
            assert_w_max(lift_t4_rem::spans());
        }
    }
    if WT != 0 {
        if W_MAX == 256 {
            assert_w_max(lift_gt_full_lo::spans());
            if C_REM > LIFT_GT_REM_FULL_LO * LIFT_GT_K_LO {
                assert_w_max(lift_gt_rem_lo::spans());
            }
        } else {
            assert_w_max(lift_gt_full_hi::spans());
            if C_REM > LIFT_GT_REM_FULL_HI * LIFT_GT_K_HI {
                assert_w_max(lift_gt_rem_hi::spans());
            }
        }
        assert_w_max(lift_tt_full::spans());
        if C_REM != 0 {
            assert_w_max(lift_tt_rem::spans());
        }
        if !(ELL - (W8 * 512 + W4 * 256)).is_multiple_of(128) {
            assert_w_max(lift_mtail_64_ow::spans());
            if C_FULL > 1 {
                assert_w_max(lift_mtail_64_xor::spans());
            }
            if C_REM != 0 {
                assert_w_max(lift_mtail_rem_xor::spans());
            }
        }
    }
    assert_w_max(lift_m128_64_ow::spans());
    if C_FULL > 1 {
        assert_w_max(lift_m128_64_xor::spans());
    }
    if C_REM != 0 {
        assert_w_max(lift_m128_rem_xor::spans());
    }
};

#[inline(always)]
const fn lt(a: usize, b: usize) -> bool {
    a < b
}

fn depth(i: usize) -> usize {
    SHORT + usize::from(lt(i, LONG_TREES))
}
fn position(i: usize, j: usize) -> usize {
    let half = 1 << SHORT;
    L - 1
        + i
        + if j < half {
            TAU * j
        } else {
            TAU * half + LONG_TREES * (j - half)
        }
}

fn counter(iv: [u8; 16], tweak: usize) -> [u64; 2] {
    let [a, b] = *iv.as_chunks::<8>().0.first_chunk().unwrap();
    [
        u64::from_le_bytes(a),
        u64::from_le_bytes(b).wrapping_add((tweak as u64) << 32),
    ]
}

#[repr(align(8))]
struct TreeCtr([u32; 4]);

#[inline(always)]
unsafe fn expand_level_chunks(
    base: *mut Seed,
    lo: usize,
    hi: usize,
    ctr: &mut TreeCtr,
    iv_hi: u32,
) {
    const K: usize = if W_MAX == 256 { TREE_K_LO } else { TREE_K_HI };
    // SAFETY: caller guarantees `lo <= hi <= L - 1` and `(hi - lo) % K == 0`.
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        const SRC_STEP: usize = K * N * 8;
        const DST_STEP: usize = 2 * K * N * 8;
        let src = base.add(lo).cast::<u64>();
        let end = base.add(hi).cast::<u64>();
        let dst = base.add(2 * lo + 1).cast::<u64>();
        let tweak = iv_hi.wrapping_add(lo as u32);
        let ctr_ptr = ctr.0.as_mut_ptr().cast::<u64>();
        if W_MAX == 256 && TREE_K_LO == 32 {
            core::arch::asm!(
                "2:",
                "sw t1, 12(a1)",
                "jal ra, {f}",
                "addi t1, t1, {k}",
                "add a0, a0, t2",
                "add a2, a2, t3",
                "bne a0, t0, 2b",
                f = sym tree_g32,
                k = const K,
                inout("a0") src => _,
                in("a1") ctr_ptr,
                inout("a2") dst => _,
                in("t0") end,
                inout("t1") tweak => _,
                in("t2") SRC_STEP,
                in("t3") DST_STEP,
                out("ra") _,
            );
        } else {
            core::arch::asm!(
                "2:",
                "sw t1, 12(a1)",
                "jal ra, {f}",
                "addi t1, t1, {k}",
                "add a0, a0, t2",
                "add a2, a2, t3",
                "bne a0, t0, 2b",
                f = sym tree_g64,
                k = const K,
                inout("a0") src => _,
                in("a1") ctr_ptr,
                inout("a2") dst => _,
                in("t0") end,
                inout("t1") tweak => _,
                in("t2") SRC_STEP,
                in("t3") DST_STEP,
                out("ra") _,
            );
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    unsafe {
        let mut idx = lo;
        while idx < hi {
            ctr.0[3] = iv_hi.wrapping_add(idx as u32);
            let src = base.add(idx).cast::<u64>();
            let dst = base.add(2 * idx + 1).cast::<u64>();
            let ctr_ptr = ctr.0.as_ptr().cast::<u64>();
            if W_MAX == 256 && TREE_K_LO == 32 {
                tree_g32(src, ctr_ptr, dst);
            } else {
                tree_g64(src, ctr_ptr, dst);
            }
            idx += K;
        }
    }
}

#[inline(never)]
fn tree(
    s: &mut Scratch,
    indices: &[usize; TAU],
    advice_words: &[u64],
    opening_off: usize,
    iv: [u8; 16],
) -> Option<()> {
    extract_words(advice_words, opening_off, s.hidden_coms.as_flattened_mut());
    extract_words(
        advice_words,
        opening_off + COM_BYTES * TAU,
        s.opening_seeds.as_flattened_mut(),
    );
    let mut leaves_sorted = MaybeUninit::<[u32; TAU]>::uninit();
    let ls = leaves_sorted.as_mut_ptr().cast::<u32>();
    for (i, &j) in indices.iter().enumerate() {
        let pos = position(i, j) as u32;
        let mut k = i;
        // SAFETY: `0 <= k <= i < TAU`, and elements `[0..i)` are initialized.
        unsafe {
            while k > 0 && ls.add(k - 1).read() > pos {
                ls.add(k).write(ls.add(k - 1).read());
                k -= 1;
            }
            ls.add(k).write(pos);
        }
    }
    // All leaf positions are >= L - 1 and all parent positions are < L - 1, so walking sorted
    // leaves descending then parents FIFO visits every hidden node in strictly decreasing order
    // and emits sibling patch sites `sib` in strictly decreasing order.
    // Each single-child step consumes one of `OPEN` seeds and each sibling merge reduces the active
    // path count by one, so at most `OPEN + TAU - 1` parents are enqueued.
    const _: () = assert!(OPEN + TAU - 1 <= TAU * MAX_DEPTH);
    let mut parents = MaybeUninit::<[u32; TAU * MAX_DEPTH]>::uninit();
    let pp = parents.as_mut_ptr().cast::<u32>();
    let mut p_head = 0usize;
    let mut p_tail = 0usize;
    let mut patches = MaybeUninit::<[(u32, u16); OPEN]>::uninit();
    let pat = patches.as_mut_ptr().cast::<(u32, u16)>();
    let mut n_patches = 0usize;
    let mut seed_idx = 0usize;
    let mut li = TAU;
    // SAFETY: `li < TAU`, `p_tail <= OPEN + TAU - 1 <= TAU * MAX_DEPTH` by the event bound above,
    // and `n_patches == seed_idx < OPEN` is checked before every write to `pat`.
    unsafe {
        while li > 0 {
            li -= 1;
            let x = ls.add(li).read();
            if li > 0 && (x & 1) == 0 && ls.add(li - 1).read() == x - 1 {
                li -= 1;
            } else {
                if seed_idx == OPEN {
                    return None;
                }
                let sib = if (x & 1) == 1 { x + 1 } else { x - 1 };
                pat.add(n_patches).write((sib, seed_idx as u16));
                n_patches += 1;
                seed_idx += 1;
            }
            pp.add(p_tail).write((x - 1) >> 1);
            p_tail += 1;
        }
        while p_head < p_tail {
            let x = pp.add(p_head).read();
            p_head += 1;
            if x == 0 {
                break;
            }
            if p_head < p_tail && (x & 1) == 0 && pp.add(p_head).read() == x - 1 {
                p_head += 1;
            } else {
                if seed_idx == OPEN {
                    return None;
                }
                let sib = if (x & 1) == 1 { x + 1 } else { x - 1 };
                pat.add(n_patches).write((sib, seed_idx as u16));
                n_patches += 1;
                seed_idx += 1;
            }
            pp.add(p_tail).write((x - 1) >> 1);
            p_tail += 1;
        }
    }
    let mut tail_or = 0u64;
    for seed in &s.opening_seeds[seed_idx..OPEN] {
        for &w in seed {
            tail_or |= w;
        }
    }
    if tail_or != 0 {
        return None;
    }

    let mut ctr = TreeCtr([
        u32::from_le_bytes(iv[0..4].try_into().unwrap()),
        u32::from_le_bytes(iv[4..8].try_into().unwrap()),
        u32::from_le_bytes(iv[8..12].try_into().unwrap()),
        0,
    ]);
    let iv_hi = u32::from_le_bytes(iv[12..16].try_into().unwrap());
    let base = s.nodes.as_mut_ptr();
    let seeds_p = s.opening_seeds.as_ptr();
    let mut p_rem = n_patches;
    let mut patch_up_to = |limit: u32| {
        // SAFETY: `p_rem <= n_patches <= OPEN`, `sib < 2 * L`, and `sidx < OPEN`.
        unsafe {
            while p_rem > 0 {
                let (sib, sidx) = pat.add(p_rem - 1).read();
                if sib >= limit {
                    break;
                }
                base.add(sib as usize)
                    .write(seeds_p.add(sidx as usize).read());
                p_rem -= 1;
            }
        }
    };
    // Expand levels 0..=5 directly, patching opening seeds into each newly written level.
    // SAFETY: level `d` reads `[lo..hi)` and writes `[2*lo+1..2*hi+1)` within `2 * L`.
    unsafe {
        ctr.0[3] = iv_hi;
        call3!(
            tree_g1,
            base.cast(),
            ctr.0.as_ptr().cast(),
            base.add(1).cast()
        );
        patch_up_to(3);

        ctr.0[3] = iv_hi.wrapping_add(1);
        call3!(
            tree_g2,
            base.add(1).cast(),
            ctr.0.as_ptr().cast(),
            base.add(3).cast()
        );
        patch_up_to(7);

        ctr.0[3] = iv_hi.wrapping_add(3);
        call3!(
            tree_g4,
            base.add(3).cast(),
            ctr.0.as_ptr().cast(),
            base.add(7).cast()
        );
        patch_up_to(15);

        ctr.0[3] = iv_hi.wrapping_add(7);
        call3!(
            tree_g8,
            base.add(7).cast(),
            ctr.0.as_ptr().cast(),
            base.add(15).cast()
        );
        patch_up_to(31);

        ctr.0[3] = iv_hi.wrapping_add(15);
        call3!(
            tree_g16,
            base.add(15).cast(),
            ctr.0.as_ptr().cast(),
            base.add(31).cast()
        );
        patch_up_to(63);

        ctr.0[3] = iv_hi.wrapping_add(31);
        call3!(
            tree_g32,
            base.add(31).cast(),
            ctr.0.as_ptr().cast(),
            base.add(63).cast()
        );
        patch_up_to(127);

        let mut lo = 63usize;
        let mut level_len = 64usize;
        while lo < L - 1 {
            let hi = (lo + level_len).min(L - 1);
            expand_level_chunks(base, lo, hi, &mut ctr, iv_hi);
            patch_up_to((2 * hi + 1) as u32);
            lo = hi;
            level_len <<= 1;
        }
    }
    Some(())
}

#[inline(never)]
fn gather_keys(s: &mut Scratch, i: usize, size: usize) {
    let half = 1usize << SHORT;
    let nodes = s.nodes.as_ptr();
    let dst = s.leaf_keys.as_mut_ptr();
    // SAFETY: all gathered source positions lie in `s.nodes` (`2 * L`) and write `s.leaf_keys[..size]`.
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        const LO_K: usize = if W_MAX == 256 {
            GKEY_LO_K_LO
        } else {
            GKEY_LO_K_HI
        };
        const LO_SRC_STEP: usize = LO_K * TAU * N * 8;
        const LO_DST_STEP: usize = LO_K * N * 8;
        let src0 = nodes.add(L - 1 + i).cast::<u64>();
        let dst0 = dst.cast::<u64>();
        let end0 = dst.add(half).cast::<u64>();
        if W_MAX == 256 {
            core::arch::asm!(
                "2:",
                "jal ra, {f}",
                "add a0, a0, t1",
                "add a2, a2, t2",
                "bne a2, t0, 2b",
                f = sym gkey_lo_lo,
                inout("a0") src0 => _,
                inout("a2") dst0 => _,
                in("t0") end0,
                in("t1") LO_SRC_STEP,
                in("t2") LO_DST_STEP,
                out("ra") _,
            );
        } else {
            core::arch::asm!(
                "2:",
                "jal ra, {f}",
                "add a0, a0, t1",
                "add a2, a2, t2",
                "bne a2, t0, 2b",
                f = sym gkey_lo_hi,
                inout("a0") src0 => _,
                inout("a2") dst0 => _,
                in("t0") end0,
                in("t1") LO_SRC_STEP,
                in("t2") LO_DST_STEP,
                out("ra") _,
            );
        }
        if size > half {
            const HI_K: usize = if W_MAX == 256 {
                GKEY_HI_K_LO
            } else {
                GKEY_HI_K_HI
            };
            const HI_SRC_STEP: usize = HI_K * LONG_TREES * N * 8;
            const HI_DST_STEP: usize = HI_K * N * 8;
            let src1 = nodes.add(L - 1 + i + TAU * half).cast::<u64>();
            let dst1 = dst.add(half).cast::<u64>();
            let end1 = dst.add(size).cast::<u64>();
            if W_MAX == 256 {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f}",
                    "add a0, a0, t1",
                    "add a2, a2, t2",
                    "bne a2, t0, 2b",
                    f = sym gkey_hi_lo,
                    inout("a0") src1 => _,
                    inout("a2") dst1 => _,
                    in("t0") end1,
                    in("t1") HI_SRC_STEP,
                    in("t2") HI_DST_STEP,
                    out("ra") _,
                );
            } else {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f}",
                    "add a0, a0, t1",
                    "add a2, a2, t2",
                    "bne a2, t0, 2b",
                    f = sym gkey_hi_hi,
                    inout("a0") src1 => _,
                    inout("a2") dst1 => _,
                    in("t0") end1,
                    in("t1") HI_SRC_STEP,
                    in("t2") HI_DST_STEP,
                    out("ra") _,
                );
            }
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    unsafe {
        const LO_K: usize = if W_MAX == 256 {
            GKEY_LO_K_LO
        } else {
            GKEY_LO_K_HI
        };
        let mut j = 0usize;
        while j < half {
            let src = nodes.add(L - 1 + i + TAU * j).cast::<u64>();
            let out = dst.add(j).cast::<u64>();
            if W_MAX == 256 {
                gkey_lo_lo(src, null(), out);
            } else {
                gkey_lo_hi(src, null(), out);
            }
            j += LO_K;
        }
        if size > half {
            const HI_K: usize = if W_MAX == 256 {
                GKEY_HI_K_LO
            } else {
                GKEY_HI_K_HI
            };
            let mut k = 0usize;
            while k < size - half {
                let src = nodes
                    .add(L - 1 + i + TAU * half + LONG_TREES * k)
                    .cast::<u64>();
                let out = dst.add(half + k).cast::<u64>();
                if W_MAX == 256 {
                    gkey_hi_lo(src, null(), out);
                } else {
                    gkey_hi_hi(src, null(), out);
                }
                k += HI_K;
            }
        }
    }
}

#[inline(never)]
fn leaves(
    s: &mut Scratch,
    i: usize,
    hidden: usize,
    u: &[u64; 3 * N],
    iv: [u8; 16],
    out: &mut MaybeUninit<[u64; 2 * N]>,
) {
    let size = 1usize << depth(i);
    gather_keys(s, i, size);
    let ctr = counter(iv, i + L - 1);
    const K: usize = if W_MAX == 256 { LEAF_K_LO } else { LEAF_K_HI };
    if IS_EM {
        // SAFETY: `s.leaf_keys` and `s.commitments.slots` hold `>= size` entries (`size % K == 0`).
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        unsafe {
            const KEY_STEP: usize = K * N * 8;
            const COM_STEP: usize = K * COM_WORDS * 8;
            let keys_p = s.leaf_keys.as_ptr().cast::<u64>();
            let com_p = s.commitments.slots.as_mut_ptr().cast::<u64>();
            let com_end = s.commitments.slots.as_mut_ptr().add(size).cast::<u64>();
            let ctr_p = ctr.as_ptr();
            if W_MAX == 256 && LEAF_K_LO != LEAF_K_HI {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f_aes}",
                    "add a0, a0, t1",
                    "add a2, a2, t2",
                    "bne a2, t0, 2b",
                    f_aes = sym leaf_g_lo,
                    inout("a0") keys_p => _,
                    in("a1") ctr_p,
                    inout("a2") com_p => _,
                    in("t0") com_end,
                    in("t1") KEY_STEP,
                    in("t2") COM_STEP,
                    out("ra") _,
                );
            } else {
                core::arch::asm!(
                    "2:",
                    "jal ra, {f_aes}",
                    "add a0, a0, t1",
                    "add a2, a2, t2",
                    "bne a2, t0, 2b",
                    f_aes = sym leaf_g_hi,
                    inout("a0") keys_p => _,
                    in("a1") ctr_p,
                    inout("a2") com_p => _,
                    in("t0") com_end,
                    in("t1") KEY_STEP,
                    in("t2") COM_STEP,
                    out("ra") _,
                );
            }
        }
        #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
        unsafe {
            let mut j = 0usize;
            while j < size {
                let keys_p = s.leaf_keys.as_ptr().add(j).cast::<u64>();
                let com_p = s.commitments.slots.as_mut_ptr().add(j).cast::<u64>();
                if W_MAX == 256 && LEAF_K_LO != LEAF_K_HI {
                    leaf_g_lo(keys_p, ctr.as_ptr(), com_p);
                } else {
                    leaf_g_hi(keys_p, ctr.as_ptr(), com_p);
                }
                j += K;
            }
        }
    } else {
        let mut u_p = [0u64; 3 * N + 1];
        u_p[..3 * N].copy_from_slice(u);
        u_p[3 * N] = WIDE_POLY;
        // SAFETY: `s.leaf_keys`, `s.leaf_x0`, `s.commitments.slots` hold `>= size` entries;
        // `s.leaf_tmp` holds `512 >= K * 4 * N` words.
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        unsafe {
            const KEY_STEP: usize = K * N * 8;
            const COM_STEP: usize = K * COM_WORDS * 8;
            let keys_p = s.leaf_keys.as_ptr().cast::<u64>();
            let x0_p = s.leaf_x0.as_mut_ptr().cast::<u64>();
            let com_p = s.commitments.slots.as_mut_ptr().cast::<u64>();
            let com_end = s.commitments.slots.as_mut_ptr().add(size).cast::<u64>();
            let tmp_p = s.leaf_tmp.as_mut_ptr();
            let tmp_x1 = tmp_p.add(N);
            let ctr_p = ctr.as_ptr();
            let up_p = u_p.as_ptr();
            if W_MAX == 256 {
                core::arch::asm!(
                    "2:",
                    "mv a0, t0",
                    "mv a1, t6",
                    "mv a2, t4",
                    "jal ra, {f_aes}",
                    "mv a0, t4",
                    "mv a2, t1",
                    "jal ra, {f_gx0}",
                    "mv a0, t5",
                    "mv a2, t2",
                    "jal ra, {f_gx1}",
                    "mv a0, a3",
                    "mv a1, t1",
                    "jal ra, {f_scalew}",
                    "add t0, t0, a4",
                    "add t1, t1, a4",
                    "add t2, t2, a5",
                    "bne t2, t3, 2b",
                    f_aes = sym leaf_g_lo,
                    f_gx0 = sym gx0_lo,
                    f_gx1 = sym gx1_lo,
                    f_scalew = sym scalew_lo,
                    inout("t0") keys_p => _,
                    inout("t1") x0_p => _,
                    inout("t2") com_p => _,
                    in("t3") com_end,
                    in("t4") tmp_p,
                    in("t5") tmp_x1,
                    in("t6") ctr_p,
                    in("a3") up_p,
                    in("a4") KEY_STEP,
                    in("a5") COM_STEP,
                    out("a0") _,
                    out("a1") _,
                    out("a2") _,
                    out("ra") _,
                );
            } else {
                core::arch::asm!(
                    "2:",
                    "mv a0, t0",
                    "mv a1, t6",
                    "mv a2, t4",
                    "jal ra, {f_aes}",
                    "mv a0, t4",
                    "mv a2, t1",
                    "jal ra, {f_gx0}",
                    "mv a0, t5",
                    "mv a2, t2",
                    "jal ra, {f_gx1}",
                    "mv a0, a3",
                    "mv a1, t1",
                    "jal ra, {f_scalew}",
                    "add t0, t0, a4",
                    "add t1, t1, a4",
                    "add t2, t2, a5",
                    "bne t2, t3, 2b",
                    f_aes = sym leaf_g_hi,
                    f_gx0 = sym gx0_hi,
                    f_gx1 = sym gx1_hi,
                    f_scalew = sym scalew_hi,
                    inout("t0") keys_p => _,
                    inout("t1") x0_p => _,
                    inout("t2") com_p => _,
                    in("t3") com_end,
                    in("t4") tmp_p,
                    in("t5") tmp_x1,
                    in("t6") ctr_p,
                    in("a3") up_p,
                    in("a4") KEY_STEP,
                    in("a5") COM_STEP,
                    out("a0") _,
                    out("a1") _,
                    out("a2") _,
                    out("ra") _,
                );
            }
        }
        #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
        unsafe {
            let mut j = 0usize;
            while j < size {
                let keys_p = s.leaf_keys.as_ptr().add(j).cast::<u64>();
                let x0_p = s.leaf_x0.as_mut_ptr().add(j).cast::<u64>();
                let com_p = s.commitments.slots.as_mut_ptr().add(j).cast::<u64>();
                let tmp_p = s.leaf_tmp.as_mut_ptr();
                if W_MAX == 256 {
                    leaf_g_lo(keys_p, ctr.as_ptr(), tmp_p);
                    gx0_lo(tmp_p, null(), x0_p);
                    gx1_lo(tmp_p.add(N), null(), com_p);
                    scalew_lo(u_p.as_ptr(), x0_p, com_p);
                } else {
                    leaf_g_hi(keys_p, ctr.as_ptr(), tmp_p);
                    gx0_hi(tmp_p, null(), x0_p);
                    gx1_hi(tmp_p.add(N), null(), com_p);
                    scalew_hi(u_p.as_ptr(), x0_p, com_p);
                }
                j += K;
            }
        }
    }
    s.commitments.slots[hidden] = s.hidden_coms[i];
    shake::commitments(&mut s.commitments, size, out);
}

const COL_K: usize = if W_MAX == 256 { COL_K_LO } else { COL_K_HI };
const COL_TILES_MAX: usize = (1 << MAX_DEPTH) / COL_K;

const fn build_col_mat() -> [[u64; MAX_DEPTH + 1]; COL_TILES_MAX] {
    let mut out = [[0u64; MAX_DEPTH + 1]; COL_TILES_MAX];
    let mut t = 0;
    while t < COL_TILES_MAX {
        out[t][0] = (1u64 << COL_K) - 1;
        let mut r = 0;
        while r < COL_K {
            let g = t * COL_K + r;
            let mut b = 0;
            while b < MAX_DEPTH {
                if ((g >> b) & 1) != 0 {
                    out[t][1 + b] |= 1u64 << r;
                }
                b += 1;
            }
            r += 1;
        }
        t += 1;
    }
    out
}

static COL_MAT: [[u64; MAX_DEPTH + 1]; COL_TILES_MAX] = build_col_mat();

#[inline(never)]
fn columns(
    s: &mut Scratch,
    start: usize,
    i: usize,
    hidden: usize,
    advice_words: &[u64],
    sig_off: usize,
    iv: [u8; 16],
) {
    let h = depth(i);
    let size = 1usize << h;
    let is_long = h > SHORT;
    let ctr = counter(iv, i + (1 << 31));
    let key_src = if IS_EM { &s.leaf_keys } else { &s.leaf_x0 };
    let keys_base = key_src.as_ptr().cast::<u64>();
    let tile_ptr = s.leaf_tmp.as_mut_ptr();
    let uv_ptr = s.columns.uv_ptr(start);
    let mat_base = COL_MAT.as_ptr().cast::<u64>();
    // SAFETY: `keys_base` holds `size` seeds, `tile_ptr` holds `512 >= COL_K * STREAM` words,
    // `uv_ptr` holds `h + 1` columns (`raw[start..start+h+1]`), and `COL_MAT` holds `size/COL_K` tiles.
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        const KEY_STEP: usize = COL_K * N * 8;
        const MAT_STEP: usize = (MAX_DEPTH + 1) * 8;
        let keys_end = key_src.as_ptr().add(size).cast::<u64>();
        let keys_next = key_src.as_ptr().add(COL_K).cast::<u64>();
        let mat_next = COL_MAT.as_ptr().add(1).cast::<u64>();
        let ctr_ptr = ctr.as_ptr();
        // Peel tile 0 with overwrite `gf2_matmul` so `uv_ptr` needs no zero-fill.
        if W_MAX == 256 && COL_K_LO != COL_K_HI {
            call3!(col_aes_lo, keys_base, ctr_ptr, tile_ptr);
            if is_long {
                call3!(col_mm_l_ow_lo, mat_base, tile_ptr, uv_ptr);
                core::arch::asm!(
                    "2:",
                    "mv a0, t0", "mv a1, t3", "mv a2, t4", "jal ra, {f_aes}",
                    "mv a0, t1", "mv a1, t4", "mv a2, t5", "jal ra, {f_mm}",
                    "add t0, t0, a3",
                    "addi t1, t1, {ms}",
                    "bne t0, t2, 2b",
                    f_aes = sym col_aes_lo,
                    f_mm = sym col_mm_l_xor_lo,
                    ms = const MAT_STEP,
                    inout("t0") keys_next => _,
                    inout("t1") mat_next => _,
                    in("t2") keys_end,
                    in("t3") ctr_ptr,
                    in("t4") tile_ptr,
                    in("t5") uv_ptr,
                    in("a3") KEY_STEP,
                    out("a0") _, out("a1") _, out("a2") _, out("ra") _,
                );
            } else {
                call3!(col_mm_s_ow_lo, mat_base, tile_ptr, uv_ptr);
                core::arch::asm!(
                    "2:",
                    "mv a0, t0", "mv a1, t3", "mv a2, t4", "jal ra, {f_aes}",
                    "mv a0, t1", "mv a1, t4", "mv a2, t5", "jal ra, {f_mm}",
                    "add t0, t0, a3",
                    "addi t1, t1, {ms}",
                    "bne t0, t2, 2b",
                    f_aes = sym col_aes_lo,
                    f_mm = sym col_mm_s_xor_lo,
                    ms = const MAT_STEP,
                    inout("t0") keys_next => _,
                    inout("t1") mat_next => _,
                    in("t2") keys_end,
                    in("t3") ctr_ptr,
                    in("t4") tile_ptr,
                    in("t5") uv_ptr,
                    in("a3") KEY_STEP,
                    out("a0") _, out("a1") _, out("a2") _, out("ra") _,
                );
            }
        } else {
            call3!(col_aes_hi, keys_base, ctr_ptr, tile_ptr);
            if is_long {
                call3!(col_mm_l_ow_hi, mat_base, tile_ptr, uv_ptr);
                core::arch::asm!(
                    "2:",
                    "mv a0, t0", "mv a1, t3", "mv a2, t4", "jal ra, {f_aes}",
                    "mv a0, t1", "mv a1, t4", "mv a2, t5", "jal ra, {f_mm}",
                    "add t0, t0, a3",
                    "addi t1, t1, {ms}",
                    "bne t0, t2, 2b",
                    f_aes = sym col_aes_hi,
                    f_mm = sym col_mm_l_xor_hi,
                    ms = const MAT_STEP,
                    inout("t0") keys_next => _,
                    inout("t1") mat_next => _,
                    in("t2") keys_end,
                    in("t3") ctr_ptr,
                    in("t4") tile_ptr,
                    in("t5") uv_ptr,
                    in("a3") KEY_STEP,
                    out("a0") _, out("a1") _, out("a2") _, out("ra") _,
                );
            } else {
                call3!(col_mm_s_ow_hi, mat_base, tile_ptr, uv_ptr);
                core::arch::asm!(
                    "2:",
                    "mv a0, t0", "mv a1, t3", "mv a2, t4", "jal ra, {f_aes}",
                    "mv a0, t1", "mv a1, t4", "mv a2, t5", "jal ra, {f_mm}",
                    "add t0, t0, a3",
                    "addi t1, t1, {ms}",
                    "bne t0, t2, 2b",
                    f_aes = sym col_aes_hi,
                    f_mm = sym col_mm_s_xor_hi,
                    ms = const MAT_STEP,
                    inout("t0") keys_next => _,
                    inout("t1") mat_next => _,
                    in("t2") keys_end,
                    in("t3") ctr_ptr,
                    in("t4") tile_ptr,
                    in("t5") uv_ptr,
                    in("a3") KEY_STEP,
                    out("a0") _, out("a1") _, out("a2") _, out("ra") _,
                );
            }
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    unsafe {
        let tiles = size / COL_K;
        for t in 0..tiles {
            let kp = keys_base.add(t * COL_K * N);
            let mp = mat_base.add(t * (MAX_DEPTH + 1));
            if W_MAX == 256 && COL_K_LO != COL_K_HI {
                col_aes_lo(kp, ctr.as_ptr(), tile_ptr);
                match (t == 0, is_long) {
                    (true, true) => col_mm_l_ow_lo(mp, tile_ptr, uv_ptr),
                    (false, true) => col_mm_l_xor_lo(mp, tile_ptr, uv_ptr),
                    (true, false) => col_mm_s_ow_lo(mp, tile_ptr, uv_ptr),
                    (false, false) => col_mm_s_xor_lo(mp, tile_ptr, uv_ptr),
                }
            } else {
                col_aes_hi(kp, ctr.as_ptr(), tile_ptr);
                match (t == 0, is_long) {
                    (true, true) => col_mm_l_ow_hi(mp, tile_ptr, uv_ptr),
                    (false, true) => col_mm_l_xor_hi(mp, tile_ptr, uv_ptr),
                    (true, false) => col_mm_s_ow_hi(mp, tile_ptr, uv_ptr),
                    (false, false) => col_mm_s_xor_hi(mp, tile_ptr, uv_ptr),
                }
            }
        }
    }
    // Fold witness correction c[i - 1] into U before the hidden-index rank-1 update so both
    // dummy-leaf cancellation and c[i - 1] land on V[0..h] in one matmul.
    if i > 0 {
        let c_off = sig_off + (i - 1) * (ELL / 8);
        // SAFETY: `c_off` lies within the advice stream and `uv_ptr` has `STREAM >= WITNESS_WORDS` words.
        unsafe {
            if ELL.is_multiple_of(64) && (c_off & 7) == 0 {
                call2!(col_corr_xor, advice_words.as_ptr().add(c_off >> 3), uv_ptr);
            } else {
                extract_words(advice_words, c_off, &mut s.corr_buf);
                if !ELL.is_multiple_of(64) {
                    s.corr_buf[WITNESS_WORDS - 1] &= (1u64 << (ELL % 64)) - 1;
                }
                call2!(col_corr_xor, s.corr_buf.as_ptr(), uv_ptr);
            }
        }
    }
    const H_VEC_W: usize = if MAX_DEPTH <= 8 { 8 } else { 12 };
    let hidden_w = hidden as u64;
    let mut h_vec = MaybeUninit::<[u64; H_VEC_W]>::uninit();
    // SAFETY: `h_vec` receives `H_VEC_W >= h` words from `trans_1_{8,12}`, `uv_ptr` is `U`,
    // and `uv_ptr.add(STREAM)` is `V[0..h]`.
    unsafe {
        let hp = h_vec.as_mut_ptr().cast::<u64>();
        if MAX_DEPTH <= 8 {
            call2!(crate::calls::trans_1_8, &hidden_w, hp);
        } else {
            call2!(crate::calls::trans_1_12, &hidden_w, hp);
        }
        let v_ptr = uv_ptr.add(STREAM);
        if is_long {
            call3!(col_hfix_l, hp, uv_ptr, v_ptr);
        } else {
            call3!(col_hfix_s, hp, uv_ptr, v_ptr);
        }
    }
}

const fn tree_moduli() -> [usize; TAU] {
    let mut out = [0usize; TAU];
    let base = (2 * LIVE + 2 * GATES) * B;
    let mut i = 0;
    while i < TAU {
        let mut v = 0u64;
        let mut k = 0;
        while k < 8 {
            v |= (DATA[base + 8 * i + k] as u64) << (8 * k);
            k += 1;
        }
        out[i] = v as usize;
        i += 1;
    }
    out
}

const MAX_TREE_BITS: usize = 2 * MAX_DEPTH - 1;
const GATES_W: usize = GATES.div_ceil(64);
const G_HI_W: usize = if LIVE > 128 {
    (LIVE - 128).div_ceil(64)
} else {
    1
};

const fn build_tree_red() -> [[F; MAX_TREE_BITS]; TAU] {
    let moduli = tree_moduli();
    let mut out = [[F([0; N]); MAX_TREE_BITS]; TAU];
    let mut start = 0;
    let mut i = 0;
    while i < TAU {
        let width = SHORT + if lt(i, LONG_TREES) { 1 } else { 0 };
        let poly = moduli[i];
        let mut k = 0;
        while k < 2 * width - 1 {
            let mut r = 1usize << k;
            let mut j = 2 * width - 2;
            while j >= width {
                if (r >> j) & 1 != 0 {
                    r ^= poly << (j - width);
                }
                j -= 1;
            }
            let mut v = [0u64; N];
            let mut b = 0;
            while b < width {
                if (r >> b) & 1 != 0 {
                    let mut w = 0;
                    while w < N {
                        v[w] ^= TREE[start + b].0[w];
                        w += 1;
                    }
                }
                b += 1;
            }
            out[i][k] = F(v);
            k += 1;
        }
        start += width;
        i += 1;
    }
    out
}

const fn build_g_t() -> [[u64; GATES_W]; LIVE] {
    let mut out = [[0u64; GATES_W]; LIVE];
    let mut e = 0;
    while e < GATES {
        let mut j = 0;
        while j < LIVE {
            if ((G[e].0[j / 64] >> (j % 64)) & 1) != 0 {
                out[j][e / 64] |= 1u64 << (e % 64);
            }
            j += 1;
        }
        e += 1;
    }
    out
}

const fn build_g_lo() -> [[u64; 2]; GATES] {
    let mut out = [[0u64; 2]; GATES];
    let mut e = 0;
    while e < GATES {
        out[e][0] = G[e].0[0];
        out[e][1] = G[e].0[1];
        e += 1;
    }
    out
}

const fn build_g_hi() -> [[u64; G_HI_W]; GATES] {
    let mut out = [[0u64; G_HI_W]; GATES];
    if LIVE > 128 {
        let mut e = 0;
        while e < GATES {
            let mut w = 0;
            while w < G_HI_W {
                out[e][w] = G[e].0[2 + w];
                w += 1;
            }
            e += 1;
        }
    }
    out
}

static TREE_RED: [[F; MAX_TREE_BITS]; TAU] = build_tree_red();
static G_T: [[u64; GATES_W]; LIVE] = build_g_t();
static G_LO: [[u64; 2]; GATES] = build_g_lo();
static G_HI: [[u64; G_HI_W]; GATES] = build_g_hi();

#[inline(never)]
fn masks(s: &mut Scratch, challenge: F, advice_words: &[u64], sig_off: usize, iv: [u8; 16]) {
    let cols = s.columns.cols();
    let q_ptr = s.rows[ELL..].as_mut_ptr().cast::<u64>();
    let mut col_p = cols.as_ptr();
    for (i, tree_red) in TREE_RED.iter().enumerate() {
        let width = depth(i);
        let w_mask = (1u64 << width) - 1;
        let red_mask = (1u64 << (2 * width - 1)) - 1;
        let accs = if MAX_DEPTH == 8 {
            let m_even = w_mask | (w_mask << 16) | (w_mask << 32) | (w_mask << 48);
            let mut acc_e = 0u64;
            let mut acc_o = 0u64;
            let mut acc8 = 0u64;
            let mut acc9 = 0u64;
            // SAFETY: total columns across `0..TAU` equals `LIVE == cols.len()`.
            unsafe {
                for b in 0..width {
                    let col = &*col_p.add(b);
                    let (w0, w1) = if const { ELL.is_multiple_of(64) } {
                        (col[ELL / 64], col[ELL / 64 + 1])
                    } else {
                        let sh = (ELL % 64) as u32;
                        let rsh = 64 - sh;
                        let base = ELL / 64;
                        (
                            (col[base] >> sh) | col[base + 1].wrapping_shl(rsh),
                            (col[base + 1] >> sh)
                                | if base + 2 < STREAM {
                                    col[base + 2].wrapping_shl(rsh)
                                } else {
                                    0
                                },
                        )
                    };
                    acc_e ^= (w0 & m_even) << b;
                    acc_o ^= ((w0 >> 8) & m_even) << b;
                    acc8 ^= (w1 & w_mask) << b;
                    acc9 ^= ((w1 >> 8) & w_mask) << b;
                }
                col_p = col_p.add(width);
            }
            [
                acc_e & red_mask,
                acc_o & red_mask,
                (acc_e >> 16) & red_mask,
                (acc_o >> 16) & red_mask,
                (acc_e >> 32) & red_mask,
                (acc_o >> 32) & red_mask,
                acc_e >> 48,
                acc_o >> 48,
                acc8,
                acc9,
            ]
        } else {
            let m02 = w_mask | (w_mask << (2 * MAX_DEPTH));
            let mut acc02 = 0u64;
            let mut acc13 = 0u64;
            let mut acc46 = 0u64;
            let mut acc57 = 0u64;
            let mut acc8 = 0u64;
            let mut acc9 = 0u64;
            // SAFETY: total columns across `0..TAU` equals `LIVE == cols.len()`.
            unsafe {
                for b in 0..width {
                    let col = &*col_p.add(b);
                    let (w0, w1) = if const { ELL.is_multiple_of(64) } {
                        (col[ELL / 64], col[ELL / 64 + 1])
                    } else {
                        let sh = (ELL % 64) as u32;
                        let rsh = 64 - sh;
                        let base = ELL / 64;
                        (
                            (col[base] >> sh) | col[base + 1].wrapping_shl(rsh),
                            (col[base + 1] >> sh)
                                | if base + 2 < STREAM {
                                    col[base + 2].wrapping_shl(rsh)
                                } else {
                                    0
                                },
                        )
                    };
                    let w_mid = (w0 >> (4 * MAX_DEPTH)) | (w1 << (64 - 4 * MAX_DEPTH));
                    let w_hi = w1 >> (8 * MAX_DEPTH - 64);
                    acc02 ^= (w0 & m02) << b;
                    acc13 ^= ((w0 >> MAX_DEPTH) & m02) << b;
                    acc46 ^= (w_mid & m02) << b;
                    acc57 ^= ((w_mid >> MAX_DEPTH) & m02) << b;
                    acc8 ^= (w_hi & w_mask) << b;
                    acc9 ^= ((w_hi >> MAX_DEPTH) & w_mask) << b;
                }
                col_p = col_p.add(width);
            }
            [
                acc02 & red_mask,
                acc13 & red_mask,
                acc02 >> (2 * MAX_DEPTH),
                acc13 >> (2 * MAX_DEPTH),
                acc46 & red_mask,
                acc57 & red_mask,
                acc46 >> (2 * MAX_DEPTH),
                acc57 >> (2 * MAX_DEPTH),
                acc8,
                acc9,
            ]
        };
        let tr = tree_red.as_ptr().cast::<u64>();
        // SAFETY: `accs` has 10 words, `TREE_RED[i]` has `>= 2*width-1` elements, `q_ptr` has 10 `F`.
        unsafe {
            if i == 0 {
                if width > SHORT {
                    call3!(mask_tree_ow_l, accs.as_ptr(), tr, q_ptr);
                } else {
                    call3!(mask_tree_ow_s, accs.as_ptr(), tr, q_ptr);
                }
            } else if width > SHORT {
                call3!(mask_tree_xor_l, accs.as_ptr(), tr, q_ptr);
            } else {
                call3!(mask_tree_xor_s, accs.as_ptr(), tr, q_ptr);
            }
        }
    }

    const GAMMA_K: usize = if W_MAX == 256 { GAMMA_K_LO } else { GAMMA_K_HI };
    const GAMMA_FULL: usize = LIVE / GAMMA_K;
    let mut gamma = MaybeUninit::<[u64; GATES_W]>::uninit();
    // SAFETY: `G_T` has `LIVE` rows of `GATES_W` words; `mask_gamma_ow_*` initializes all `GATES_W` words.
    let gamma = unsafe {
        let gt = G_T.as_ptr().cast::<u64>();
        let gp = gamma.as_mut_ptr().cast::<u64>();
        let mut chunks = [0u64; GAMMA_FULL + 1];
        for (k, slot) in chunks.iter_mut().enumerate() {
            let bit = k * GAMMA_K;
            let w = bit / 64;
            let sh = bit % 64;
            let mut val = if w < N { challenge.0[w] >> sh } else { 0 };
            if sh != 0 && w + 1 < N {
                val |= challenge.0[w + 1] << (64 - sh);
            }
            *slot = val;
        }
        if W_MAX == 256 {
            call3!(mask_gamma_ow_lo, &chunks[0], gt, gp);
            let mut k = 1;
            while lt(k, GAMMA_FULL) {
                call3!(
                    mask_gamma_xor_lo,
                    &chunks[k],
                    gt.add(k * GAMMA_K * GATES_W),
                    gp
                );
                k += 1;
            }
            if !LIVE.is_multiple_of(GAMMA_K) {
                call3!(
                    mask_gamma_tail_lo,
                    &chunks[GAMMA_FULL],
                    gt.add(GAMMA_FULL * GAMMA_K * GATES_W),
                    gp
                );
            }
        } else {
            call3!(mask_gamma_ow_hi, &chunks[0], gt, gp);
            let mut k = 1;
            while lt(k, GAMMA_FULL) {
                call3!(
                    mask_gamma_xor_hi,
                    &chunks[k],
                    gt.add(k * GAMMA_K * GATES_W),
                    gp
                );
                k += 1;
            }
            if !LIVE.is_multiple_of(GAMMA_K) {
                call3!(
                    mask_gamma_tail_hi,
                    &chunks[GAMMA_FULL],
                    gt.add(GAMMA_FULL * GAMMA_K * GATES_W),
                    gp
                );
            }
        }
        gamma.assume_init()
    };

    const HEAD_K: usize = if W_MAX == 256 {
        HEAD_G_K_LO
    } else {
        HEAD_G_K_HI
    };
    const HEAD_FULL: usize = LIVE / HEAD_K;
    // SAFETY: `cols` has `LIVE` columns of `STREAM` words, `s.col_heads` has `LIVE` `F`, `s.labels` has `GATES` `F`.
    unsafe {
        let col_p = cols.as_ptr().cast::<u64>();
        let hd_p = s.col_heads.as_mut_ptr().cast::<u64>();
        let lbl_p = s.labels.as_mut_ptr().cast::<u64>();
        if W_MAX == 256 {
            for k in 0..HEAD_FULL {
                call2!(
                    head_g_full_lo,
                    col_p.add(k * HEAD_K * STREAM),
                    hd_p.add(k * HEAD_K * N)
                );
            }
            if !LIVE.is_multiple_of(HEAD_K) {
                call2!(
                    head_g_tail_lo,
                    col_p.add(HEAD_FULL * HEAD_K * STREAM),
                    hd_p.add(HEAD_FULL * HEAD_K * N)
                );
            }
        } else {
            for k in 0..HEAD_FULL {
                call2!(
                    head_g_full_hi,
                    col_p.add(k * HEAD_K * STREAM),
                    hd_p.add(k * HEAD_K * N)
                );
            }
            if !LIVE.is_multiple_of(HEAD_K) {
                call2!(
                    head_g_tail_hi,
                    col_p.add(HEAD_FULL * HEAD_K * STREAM),
                    hd_p.add(HEAD_FULL * HEAD_K * N)
                );
            }
        }
        let glo = G_LO.as_ptr().cast::<u64>();
        let ghi = G_HI.as_ptr().cast::<u64>();
        const LBL_FULL: usize = GATES / 128;
        for c in 0..LBL_FULL {
            let off = c * 128;
            call3!(lbl_lo_full, glo.add(off * 2), hd_p, lbl_p.add(off * N));
            if LIVE > 128 {
                call3!(
                    lbl_hi_full_xor,
                    ghi.add(off * G_HI_W),
                    hd_p.add(128 * N),
                    lbl_p.add(off * N)
                );
            }
        }
        if !GATES.is_multiple_of(128) {
            let off = LBL_FULL * 128;
            call3!(lbl_lo_tail, glo.add(off * 2), hd_p, lbl_p.add(off * N));
            if LIVE > 128 {
                call3!(
                    lbl_hi_tail_xor,
                    ghi.add(off * G_HI_W),
                    hd_p.add(128 * N),
                    lbl_p.add(off * N)
                );
            }
        }
    }

    let iv_words = [
        u64::from_le_bytes(iv[0..8].try_into().unwrap()),
        u64::from_le_bytes(iv[8..16].try_into().unwrap()),
    ];
    shake::hash_gates(iv_words, &s.labels, &mut s.gate_bits);

    let mut c_gates = MaybeUninit::<[[u64; GATES_W]; MASKS]>::uninit();
    let cg_base = sig_off + (TAU - 1) * (ELL / 8);
    let gate_bytes = GATES / 8;
    // SAFETY: `extract_words_ptr` initializes every word of each row in `c_gates` directly via raw
    // pointers without creating references to uninitialized storage.
    let c_gates = unsafe {
        let p = c_gates.as_mut_ptr().cast::<[u64; GATES_W]>();
        for m in 0..MASKS {
            extract_words_ptr(
                advice_words,
                cg_base + m * gate_bytes,
                p.add(m).cast::<u64>(),
                GATES_W,
            );
        }
        c_gates.assume_init()
    };

    let mut chunk = MaybeUninit::<[u64; 20]>::uninit();
    const FULL: usize = GATES / 128;
    const TAIL: usize = GATES % 128;
    // SAFETY: `s.gate_bits` has `GATES` words, `GATE` has `GATES` elements, `q_ptr` has 10 `F`,
    // and each transpose initializes the `chunk` lanes read below before `mask_gate_*_xor`.
    unsafe {
        let gb_p = s.gate_bits.as_ptr();
        let gate_p = GATE.as_ptr().cast::<u64>();
        let cp = chunk.as_mut_ptr().cast::<u64>();
        for c in 0..FULL {
            let off = c * 128;
            let w_off = c * 2;
            call2!(crate::calls::trans_128_10, gb_p.add(off), cp);
            let g0 = gamma[w_off];
            let g1 = gamma[w_off + 1];
            for (m, cg) in c_gates.iter().enumerate() {
                let p0 = cp.add(2 * m);
                let p1 = cp.add(2 * m + 1);
                p0.write(p0.read() ^ (cg[w_off] & g0));
                p1.write(p1.read() ^ (cg[w_off + 1] & g1));
            }
            call3!(mask_gate_128_xor, cp, gate_p.add(off * N), q_ptr);
        }
        if TAIL != 0 {
            let off = FULL * 128;
            let w_off = FULL * 2;
            call2!(mask_gate_tail_trans, gb_p.add(off), cp);
            if TAIL <= 64 {
                let g0 = gamma[w_off];
                for (m, cg) in c_gates.iter().enumerate() {
                    let p0 = cp.add(m);
                    p0.write(p0.read() ^ (cg[w_off] & g0));
                }
            } else {
                let g0 = gamma[w_off];
                let g1 = gamma[w_off + 1];
                for (m, cg) in c_gates.iter().enumerate() {
                    let p0 = cp.add(2 * m);
                    let p1 = cp.add(2 * m + 1);
                    p0.write(p0.read() ^ (cg[w_off] & g0));
                    p1.write(p1.read() ^ (cg[w_off + 1] & g1));
                }
            }
            call3!(mask_gate_tail_xor, cp, gate_p.add(off * N), q_ptr);
        }
    }
}

#[inline(never)]
fn lift(s: &mut Scratch, challenge: F) -> F {
    const W8: usize = if W_MAX == 256 { LIFT_W8_LO } else { LIFT_W8_HI };
    const W4: usize = (WITNESS_WORDS - 8 * W8) / 4;
    const WT: usize = WITNESS_WORDS - 8 * W8 - 4 * W4;
    const C_FULL: usize = LIVE / 64;
    const C_REM: usize = LIVE % 64;
    const G4_K: usize = if W_MAX == 256 {
        LIFT_G4_K_LO
    } else {
        LIFT_G4_K_HI
    };
    const G4_RF: usize = if W_MAX == 256 {
        LIFT_G4_REM_FULL_LO
    } else {
        LIFT_G4_REM_FULL_HI
    };
    const GT_K: usize = if W_MAX == 256 {
        LIFT_GT_K_LO
    } else {
        LIFT_GT_K_HI
    };
    const GT_RF: usize = if W_MAX == 256 {
        LIFT_GT_REM_FULL_LO
    } else {
        LIFT_GT_REM_FULL_HI
    };

    let mut delta = F::default();
    let crt_p = CRT.as_ptr().cast::<u64>();
    let cols_p = s.columns.cols().as_ptr().cast::<u64>();
    let rows_p = s.rows.as_mut_ptr().cast::<u64>();
    let ta = s.leaf_tmp.as_mut_ptr();
    let tb = s.tmp_b.as_mut_ptr();
    // SAFETY: every gather/transpose/matmul stays within `s.columns.cols()` (`LIVE * STREAM`),
    // `s.leaf_tmp`/`s.tmp_b` (512 words), `CRT` (`LIVE * N`), and `s.rows` (`ELL * N`).
    unsafe {
        call3!(
            lift_delta_lo,
            challenge.0.as_ptr(),
            crt_p,
            delta.0.as_mut_ptr()
        );
        if LIVE > 128 {
            call3!(
                lift_delta_hi_xor,
                challenge.0.as_ptr().add(2),
                crt_p.add(128 * N),
                delta.0.as_mut_ptr()
            );
        }

        let mut blk = 0;
        while lt(blk, W8) {
            let w_off = blk * 8;
            let r_off = blk * 512;
            for cc in 0..C_FULL {
                let c_base = cc * 64;
                for g in 0..(64 / LIFT_G8_K) {
                    call2!(
                        lift_g8_full,
                        cols_p.add((c_base + g * LIFT_G8_K) * STREAM + w_off),
                        ta.add(g * LIFT_G8_K * 8)
                    );
                }
                call2!(lift_t8_full, ta, tb);
                for c in 0..4 {
                    if cc == 0 {
                        call3!(
                            lift_m128_64_ow,
                            tb.add(c * 128),
                            crt_p,
                            rows_p.add((r_off + c * 128) * N)
                        );
                    } else {
                        call3!(
                            lift_m128_64_xor,
                            tb.add(c * 128),
                            crt_p.add(c_base * N),
                            rows_p.add((r_off + c * 128) * N)
                        );
                    }
                }
            }
            if C_REM != 0 {
                let c_base = C_FULL * 64;
                let mut g = 0;
                while lt(g, LIFT_G8_REM_FULL) {
                    call2!(
                        lift_g8_full,
                        cols_p.add((c_base + g * LIFT_G8_K) * STREAM + w_off),
                        ta.add(g * LIFT_G8_K * 8)
                    );
                    g += 1;
                }
                if C_REM > LIFT_G8_REM_FULL * LIFT_G8_K {
                    let g_off = LIFT_G8_REM_FULL * LIFT_G8_K;
                    call2!(
                        lift_g8_rem,
                        cols_p.add((c_base + g_off) * STREAM + w_off),
                        ta.add(g_off * 8)
                    );
                }
                call2!(lift_t8_rem, ta, tb);
                for c in 0..4 {
                    call3!(
                        lift_m128_rem_xor,
                        tb.add(c * 128),
                        crt_p.add(c_base * N),
                        rows_p.add((r_off + c * 128) * N)
                    );
                }
            }
            blk += 1;
        }

        let mut blk = 0;
        while lt(blk, W4) {
            let w_off = W8 * 8 + blk * 4;
            let r_off = W8 * 512 + blk * 256;
            for cc in 0..C_FULL {
                let c_base = cc * 64;
                for g in 0..(64 / G4_K) {
                    if W_MAX == 256 {
                        call2!(
                            lift_g4_full_lo,
                            cols_p.add((c_base + g * G4_K) * STREAM + w_off),
                            ta.add(g * G4_K * 4)
                        );
                    } else {
                        call2!(
                            lift_g4_full_hi,
                            cols_p.add((c_base + g * G4_K) * STREAM + w_off),
                            ta.add(g * G4_K * 4)
                        );
                    }
                }
                call2!(lift_t4_full, ta, tb);
                for c in 0..2 {
                    if cc == 0 {
                        call3!(
                            lift_m128_64_ow,
                            tb.add(c * 128),
                            crt_p,
                            rows_p.add((r_off + c * 128) * N)
                        );
                    } else {
                        call3!(
                            lift_m128_64_xor,
                            tb.add(c * 128),
                            crt_p.add(c_base * N),
                            rows_p.add((r_off + c * 128) * N)
                        );
                    }
                }
            }
            if C_REM != 0 {
                let c_base = C_FULL * 64;
                let mut g = 0;
                while lt(g, G4_RF) {
                    if W_MAX == 256 {
                        call2!(
                            lift_g4_full_lo,
                            cols_p.add((c_base + g * G4_K) * STREAM + w_off),
                            ta.add(g * G4_K * 4)
                        );
                    } else {
                        call2!(
                            lift_g4_full_hi,
                            cols_p.add((c_base + g * G4_K) * STREAM + w_off),
                            ta.add(g * G4_K * 4)
                        );
                    }
                    g += 1;
                }
                if C_REM > G4_RF * G4_K {
                    let g_off = G4_RF * G4_K;
                    if W_MAX == 256 {
                        call2!(
                            lift_g4_rem_lo,
                            cols_p.add((c_base + g_off) * STREAM + w_off),
                            ta.add(g_off * 4)
                        );
                    } else {
                        call2!(
                            lift_g4_rem_hi,
                            cols_p.add((c_base + g_off) * STREAM + w_off),
                            ta.add(g_off * 4)
                        );
                    }
                }
                call2!(lift_t4_rem, ta, tb);
                for c in 0..2 {
                    call3!(
                        lift_m128_rem_xor,
                        tb.add(c * 128),
                        crt_p.add(c_base * N),
                        rows_p.add((r_off + c * 128) * N)
                    );
                }
            }
            blk += 1;
        }

        if WT != 0 {
            const W_OFF: usize = W8 * 8 + W4 * 4;
            const R_OFF: usize = W8 * 512 + W4 * 256;
            const REM_ROWS: usize = ELL - R_OFF;
            const TAIL_FULL: usize = REM_ROWS / 128;
            const TAIL_REM: usize = REM_ROWS % 128;
            for cc in 0..C_FULL {
                let c_base = cc * 64;
                for g in 0..(64 / GT_K) {
                    if W_MAX == 256 {
                        call2!(
                            lift_gt_full_lo,
                            cols_p.add((c_base + g * GT_K) * STREAM + W_OFF),
                            ta.add(g * GT_K * WT)
                        );
                    } else {
                        call2!(
                            lift_gt_full_hi,
                            cols_p.add((c_base + g * GT_K) * STREAM + W_OFF),
                            ta.add(g * GT_K * WT)
                        );
                    }
                }
                call2!(lift_tt_full, ta, tb);
                let mut c = 0;
                while lt(c, TAIL_FULL) {
                    if cc == 0 {
                        call3!(
                            lift_m128_64_ow,
                            tb.add(c * 128),
                            crt_p,
                            rows_p.add((R_OFF + c * 128) * N)
                        );
                    } else {
                        call3!(
                            lift_m128_64_xor,
                            tb.add(c * 128),
                            crt_p.add(c_base * N),
                            rows_p.add((R_OFF + c * 128) * N)
                        );
                    }
                    c += 1;
                }
                if TAIL_REM != 0 {
                    if cc == 0 {
                        call3!(
                            lift_mtail_64_ow,
                            tb.add(TAIL_FULL * 128),
                            crt_p,
                            rows_p.add((R_OFF + TAIL_FULL * 128) * N)
                        );
                    } else {
                        call3!(
                            lift_mtail_64_xor,
                            tb.add(TAIL_FULL * 128),
                            crt_p.add(c_base * N),
                            rows_p.add((R_OFF + TAIL_FULL * 128) * N)
                        );
                    }
                }
            }
            if C_REM != 0 {
                let c_base = C_FULL * 64;
                let mut g = 0;
                while lt(g, GT_RF) {
                    if W_MAX == 256 {
                        call2!(
                            lift_gt_full_lo,
                            cols_p.add((c_base + g * GT_K) * STREAM + W_OFF),
                            ta.add(g * GT_K * WT)
                        );
                    } else {
                        call2!(
                            lift_gt_full_hi,
                            cols_p.add((c_base + g * GT_K) * STREAM + W_OFF),
                            ta.add(g * GT_K * WT)
                        );
                    }
                    g += 1;
                }
                if C_REM > GT_RF * GT_K {
                    let g_off = GT_RF * GT_K;
                    if W_MAX == 256 {
                        call2!(
                            lift_gt_rem_lo,
                            cols_p.add((c_base + g_off) * STREAM + W_OFF),
                            ta.add(g_off * WT)
                        );
                    } else {
                        call2!(
                            lift_gt_rem_hi,
                            cols_p.add((c_base + g_off) * STREAM + W_OFF),
                            ta.add(g_off * WT)
                        );
                    }
                }
                call2!(lift_tt_rem, ta, tb);
                let mut c = 0;
                while lt(c, TAIL_FULL) {
                    call3!(
                        lift_m128_rem_xor,
                        tb.add(c * 128),
                        crt_p.add(c_base * N),
                        rows_p.add((R_OFF + c * 128) * N)
                    );
                    c += 1;
                }
                if TAIL_REM != 0 {
                    call3!(
                        lift_mtail_rem_xor,
                        tb.add(TAIL_FULL * 128),
                        crt_p.add(c_base * N),
                        rows_p.add((R_OFF + TAIL_FULL * 128) * N)
                    );
                }
            }
        }
    }
    delta
}

#[inline(never)]
pub(super) fn reconstruct(
    s: &mut Scratch,
    bits: F,
    advice_words: &[u64],
    sig_off: usize,
    iv: [u8; 16],
) -> Option<([u8; 2 * B], F)> {
    let mut offset = 0usize;
    let indices = core::array::from_fn(|i| {
        let d = depth(i);
        let w = offset >> 6;
        let sh = offset & 63;
        let mut v = bits.0[w] >> sh;
        if sh + d > 64 {
            v |= bits.0[w + 1] << (64 - sh);
        }
        offset += d;
        (v & ((1u64 << d) - 1)) as usize
    });
    let opening_off = sig_off + CORRECTIONS + 4 * B + ELL / 8 + 6 * B;
    tree(s, &indices, advice_words, opening_off, iv)?;
    let u = if IS_EM {
        [0u64; 3 * N]
    } else {
        let h = hash::<{ 3 * B }>(0, &[&iv]);
        core::array::from_fn(|i| u64::from_le_bytes(h[8 * i..8 * i + 8].try_into().unwrap()))
    };
    let mut hashes = [const { MaybeUninit::<[u64; 2 * N]>::uninit() }; TAU];
    let mut start = LIVE;
    for i in (0..TAU).rev() {
        let j = indices[i];
        start -= depth(i);
        leaves(s, i, j, &u, iv, &mut hashes[i]);
        columns(s, start, i, j, advice_words, sig_off, iv);
    }
    // SAFETY: `leaves` initialized every entry `hashes[0..TAU]`, and `[MaybeUninit<T>; TAU]` has
    // identical layout to `[T; TAU]`.
    let hashes: &[[u64; 2 * N]; TAU] = unsafe { &*(&raw const hashes).cast() };
    masks(s, bits, advice_words, sig_off, iv);
    Some((hash(1, &[bytes(hashes.as_flattened())]), lift(s, bits)))
}
