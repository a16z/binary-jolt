//! Domain-separated SHAKE128 and SHAKE256 hashing over `KeccakF`, `KeccakFXor`, and `absorb168`.
//!
//! Written from the FAEST v3.0 specification and FIPS 202 alone (not adapted from `faest-ref`).

use super::*;
use core::mem::MaybeUninit;
use pq_sig_guest::keccak::{self, PAD_LAST, SHAKE_PAD, State};

const RATE: usize = SHAKE_RATE;

const _: () = {
    crate::calls::assert_w_max(crate::calls::gather_1_1_0_25::spans());
    crate::calls::assert_w_max(crate::calls::gather_1_1_1_25::spans());
    if RATE == 21 {
        crate::calls::assert_w_max(crate::calls::absorb168::spans());
    }
};

#[inline(always)]
fn zero_state_fast(state: &mut MaybeUninit<State>) -> &mut State {
    // SAFETY: `gather_1_1_0_25` broadcasts `ZERO_WORD` to all 25 lanes of `state`.
    unsafe {
        call2!(
            crate::calls::gather_1_1_0_25,
            &raw const ZERO_WORD,
            state.as_mut_ptr().cast::<u64>()
        );
        state.assume_init_mut()
    }
}

#[inline(never)]
pub(super) fn commitments(c: &mut Commitments, size: usize, out: &mut MaybeUninit<[u64; 2 * N]>) {
    let mut state = MaybeUninit::<State>::uninit();
    let state = zero_state_fast(&mut state);
    let total_w = size * COM_WORDS;
    let whole_blocks = total_w / RATE;
    let rem = total_w % RATE;
    let pad_len = RATE - rem;
    let base = c.slots.as_mut_ptr().cast::<u64>();
    // SAFETY: `Commitments` reserves `21 >= RATE` trailing guard words right after `slots`, so
    // padding the final partial block in place stays within `Commitments`. Volatile writes prevent
    // LLVM from lowering the short word-zero loop to byte-wise `memset`.
    unsafe {
        let tail = base.add(total_w);
        tail.write(1 | (u64::from(SHAKE_PAD) << 8));
        let mut k = 1;
        while k < pad_len {
            tail.add(k).write_volatile(0);
            k += 1;
        }
        let last = tail.add(pad_len - 1);
        last.write(last.read() | PAD_LAST);
    }
    let total_blocks = whole_blocks + 1;
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    // SAFETY: `base` holds `total_blocks * RATE` aligned words; both `absorb168` and `KeccakFXor`
    // preserve `a0` and `a1`.
    unsafe {
        let ptr = base.cast_const();
        let end = ptr.add(total_blocks * RATE);
        let end8 = ptr.add((total_blocks & !7) * RATE);
        let st = state.as_mut_ptr();
        if RATE == 21 {
            core::arch::asm!(
                "beq a1, {end8}, 3f",
                "2:",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "bne a1, {end8}, 2b",
                "3:",
                "beq a1, {end}, 5f",
                "4:",
                "jal ra, {f_abs}",
                "addi a1, a1, 168",
                "bne a1, {end}, 4b",
                "5:",
                f_abs = sym crate::calls::absorb168,
                in("a0") st,
                inout("a1") ptr => _,
                end8 = in(reg) end8,
                end = in(reg) end,
                out("ra") _,
            );
        } else {
            core::arch::asm!(
                "beq a1, {end8}, 3f",
                "2:",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                "bne a1, {end8}, 2b",
                "3:",
                "beq a1, {end}, 5f",
                "4:",
                ".insn r 0x0b, 1, 0x61, x0, x0, x0",
                "addi a1, a1, 136",
                "bne a1, {end}, 4b",
                "5:",
                in("x10") st,
                inout("x11") ptr => _,
                end8 = in(reg) end8,
                end = in(reg) end,
                options(nostack),
            );
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    // SAFETY: `base` holds `total_blocks * RATE` initialized aligned words.
    unsafe {
        let mut ptr = base.cast_const();
        let mut b = 0;
        while b < total_blocks {
            if RATE == 21 {
                call_absorb168!(state.as_mut_ptr(), ptr);
            } else {
                keccak::absorb_block(state, &*ptr.cast::<[u64; 17]>());
            }
            ptr = ptr.add(RATE);
            b += 1;
        }
    }
    let dst = out.as_mut_ptr().cast::<u64>();
    // SAFETY: `out` is aligned and valid for writing `2 * N <= 25` words.
    unsafe {
        for (i, &src) in state[..2 * N].iter().enumerate() {
            dst.add(i).write(src);
        }
    }
}

/// Batch SHAKE(domain = 5) over all `GATES` gate labels using a 25-word template copy
/// (`gather_1_1_1_25`) and bare `KeccakF`. Writes lane 0 of each output into `out[e]`.
#[inline(never)]
pub(super) fn hash_gates(iv: [u64; 2], labels: &[F; GATES], out: &mut [u64; GATES]) {
    const _: () = assert!(GATES.is_multiple_of(4));
    let mut template = MaybeUninit::<State>::uninit();
    let template = zero_state_fast(&mut template);
    const DOM_PAD: u64 = (5u64 << 32) | ((SHAKE_PAD as u64) << 40);
    template[0] = iv[0];
    template[1] = iv[1];
    template[2 + N] = DOM_PAD;
    template[RATE - 1] = PAD_LAST;
    let mut state = MaybeUninit::<State>::uninit();
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    // SAFETY: `template` and `state` are 25-word aligned arrays, `labels` has `GATES` elements
    // (a multiple of 4), `out` has `GATES` words, `20(a2)..` are 4-byte aligned, and both
    // `gather_1_1_1_25` and `KeccakF` preserve all registers except `ra` (for `jal`).
    unsafe {
        let tpl = template.as_ptr();
        let st = state.as_mut_ptr().cast::<u64>();
        let lbl = labels.as_ptr().cast::<u64>();
        let dst = out.as_mut_ptr();
        if N == 2 {
            macro_rules! gate2 {
                ($lo0:literal, $lo1:literal, $oo:literal) => {
                    concat!(
                        "mv a0, t0\n",
                        "jal ra, {f_copy}\n",
                        "sw t3, 16(a2)\n",
                        "ld a3, ",
                        $lo0,
                        "(t1)\n",
                        "sw a3, 20(a2)\n",
                        "srli a3, a3, 32\n",
                        "sw a3, 24(a2)\n",
                        "ld a4, ",
                        $lo1,
                        "(t1)\n",
                        "sw a4, 28(a2)\n",
                        "srli a4, a4, 32\n",
                        "sw a4, 32(a2)\n",
                        "mv a0, a2\n",
                        ".insn r 0x0b, 0, 0x61, x0, x0, x0\n",
                        "ld a3, 0(a2)\n",
                        "sd a3, ",
                        $oo,
                        "(t2)\n",
                        "addi t3, t3, 1\n",
                    )
                };
            }
            core::arch::asm!(
                "li t3, 0",
                "2:",
                gate2!("0", "8", "0"),
                gate2!("16", "24", "8"),
                gate2!("32", "40", "16"),
                gate2!("48", "56", "24"),
                "addi t1, t1, 64",
                "addi t2, t2, 32",
                "bne t3, t4, 2b",
                f_copy = sym crate::calls::gather_1_1_1_25,
                in("t0") tpl,
                in("a2") st,
                inout("t1") lbl => _,
                inout("t2") dst => _,
                in("t4") GATES,
                out("a0") _, out("a3") _, out("a4") _, out("t3") _, out("ra") _,
            );
        } else if N == 3 {
            macro_rules! gate3 {
                ($lo0:literal, $lo1:literal, $lo2:literal, $oo:literal) => {
                    concat!(
                        "mv a0, t0\n",
                        "jal ra, {f_copy}\n",
                        "sw t3, 16(a2)\n",
                        "ld a3, ",
                        $lo0,
                        "(t1)\n",
                        "sw a3, 20(a2)\n",
                        "srli a3, a3, 32\n",
                        "sw a3, 24(a2)\n",
                        "ld a4, ",
                        $lo1,
                        "(t1)\n",
                        "sw a4, 28(a2)\n",
                        "srli a4, a4, 32\n",
                        "sw a4, 32(a2)\n",
                        "ld a3, ",
                        $lo2,
                        "(t1)\n",
                        "sw a3, 36(a2)\n",
                        "srli a3, a3, 32\n",
                        "sw a3, 40(a2)\n",
                        "mv a0, a2\n",
                        ".insn r 0x0b, 0, 0x61, x0, x0, x0\n",
                        "ld a3, 0(a2)\n",
                        "sd a3, ",
                        $oo,
                        "(t2)\n",
                        "addi t3, t3, 1\n",
                    )
                };
            }
            core::arch::asm!(
                "li t3, 0",
                "2:",
                gate3!("0", "8", "16", "0"),
                gate3!("24", "32", "40", "8"),
                gate3!("48", "56", "64", "16"),
                gate3!("72", "80", "88", "24"),
                "addi t1, t1, 96",
                "addi t2, t2, 32",
                "bne t3, t4, 2b",
                f_copy = sym crate::calls::gather_1_1_1_25,
                in("t0") tpl,
                in("a2") st,
                inout("t1") lbl => _,
                inout("t2") dst => _,
                in("t4") GATES,
                out("a0") _, out("a3") _, out("a4") _, out("t3") _, out("ra") _,
            );
        } else {
            macro_rules! gate4 {
                ($lo0:literal, $lo1:literal, $lo2:literal, $lo3:literal, $oo:literal) => {
                    concat!(
                        "mv a0, t0\n",
                        "jal ra, {f_copy}\n",
                        "sw t3, 16(a2)\n",
                        "ld a3, ",
                        $lo0,
                        "(t1)\n",
                        "sw a3, 20(a2)\n",
                        "srli a3, a3, 32\n",
                        "sw a3, 24(a2)\n",
                        "ld a4, ",
                        $lo1,
                        "(t1)\n",
                        "sw a4, 28(a2)\n",
                        "srli a4, a4, 32\n",
                        "sw a4, 32(a2)\n",
                        "ld a3, ",
                        $lo2,
                        "(t1)\n",
                        "sw a3, 36(a2)\n",
                        "srli a3, a3, 32\n",
                        "sw a3, 40(a2)\n",
                        "ld a4, ",
                        $lo3,
                        "(t1)\n",
                        "sw a4, 44(a2)\n",
                        "srli a4, a4, 32\n",
                        "sw a4, 48(a2)\n",
                        "mv a0, a2\n",
                        ".insn r 0x0b, 0, 0x61, x0, x0, x0\n",
                        "ld a3, 0(a2)\n",
                        "sd a3, ",
                        $oo,
                        "(t2)\n",
                        "addi t3, t3, 1\n",
                    )
                };
            }
            core::arch::asm!(
                "li t3, 0",
                "2:",
                gate4!("0", "8", "16", "24", "0"),
                gate4!("32", "40", "48", "56", "8"),
                gate4!("64", "72", "80", "88", "16"),
                gate4!("96", "104", "112", "120", "24"),
                "addi t1, t1, 128",
                "addi t2, t2, 32",
                "bne t3, t4, 2b",
                f_copy = sym crate::calls::gather_1_1_1_25,
                in("t0") tpl,
                in("a2") st,
                inout("t1") lbl => _,
                inout("t2") dst => _,
                in("t4") GATES,
                out("a0") _, out("a3") _, out("a4") _, out("t3") _, out("ra") _,
            );
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    // SAFETY: `template` and `state` are 25-word aligned arrays; `gather_1_1_1_25` initializes all 25 lanes.
    unsafe {
        for e in 0..GATES {
            crate::calls::gather_1_1_1_25(
                template.as_ptr(),
                core::ptr::null(),
                state.as_mut_ptr().cast::<u64>(),
            );
            let st = state.assume_init_mut();
            let label = &labels[e].0;
            st[2] = (e as u64) | (label[0] << 32);
            let mut k = 1;
            while k < N {
                st[2 + k] = (label[k - 1] >> 32) | (label[k] << 32);
                k += 1;
            }
            st[2 + N] = (label[N - 1] >> 32) | DOM_PAD;
            keccak::permute(st);
            out[e] = st[0];
        }
    }
}

#[inline(never)]
pub(super) fn hash<const M: usize>(domain: u8, parts: &[&[u8]]) -> [u8; M] {
    let mut state = MaybeUninit::<State>::uninit();
    let state = zero_state_fast(&mut state);
    let mut pos = 0;
    for &part in parts {
        let mut rest = part;
        while !rest.is_empty() && (pos & 7) != 0 {
            state[pos / 8] ^= u64::from(rest[0]) << (8 * (pos & 7));
            pos += 1;
            rest = &rest[1..];
            if pos == 8 * RATE {
                keccak::permute(state);
                pos = 0;
            }
        }
        if (rest.as_ptr() as usize & 7) == 0 && rest.len() >= 8 {
            let mut w_idx = pos >> 3;
            let n_words = rest.len() >> 3;
            // SAFETY: `rest` is 8-byte aligned and holds at least `n_words` u64 words.
            let words =
                unsafe { core::slice::from_raw_parts(rest.as_ptr().cast::<u64>(), n_words) };
            let mut wi = 0;
            if w_idx != 0 {
                while wi < n_words && w_idx < RATE {
                    state[w_idx] ^= words[wi];
                    wi += 1;
                    w_idx += 1;
                }
                if w_idx == RATE {
                    keccak::permute(state);
                    w_idx = 0;
                }
            }
            while wi + RATE <= n_words {
                // SAFETY: `words.as_ptr().add(wi)` holds `RATE` aligned words.
                unsafe {
                    if RATE == 21 {
                        call_absorb168!(state.as_mut_ptr(), words.as_ptr().add(wi));
                    } else {
                        keccak::absorb_block(state, &*words.as_ptr().add(wi).cast::<[u64; 17]>());
                    }
                }
                wi += RATE;
            }
            while wi < n_words {
                state[w_idx] ^= words[wi];
                wi += 1;
                w_idx += 1;
            }
            pos = w_idx << 3;
            rest = &rest[n_words * 8..];
        } else {
            let (chunks, tail) = rest.as_chunks::<8>();
            for chunk in chunks {
                state[pos / 8] ^= u64::from_le_bytes(*chunk);
                pos += 8;
                if pos == 8 * RATE {
                    keccak::permute(state);
                    pos = 0;
                }
            }
            rest = tail;
        }
        for &b in rest {
            state[pos / 8] ^= u64::from(b) << (8 * (pos & 7));
            pos += 1;
            if pos == 8 * RATE {
                keccak::permute(state);
                pos = 0;
            }
        }
    }
    state[pos / 8] ^= u64::from(domain) << (8 * (pos & 7));
    pos += 1;
    if pos == 8 * RATE {
        keccak::permute(state);
        pos = 0;
    }
    state[pos / 8] ^= u64::from(SHAKE_PAD) << (8 * (pos & 7));
    state[RATE - 1] ^= PAD_LAST;
    let mut out = [0; M];
    for chunk in out.chunks_mut(8 * RATE) {
        keccak::permute(state);
        chunk.copy_from_slice(&bytes(state)[..chunk.len()]);
    }
    out
}
