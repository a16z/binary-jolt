use std::mem::align_of;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use rayon::prelude::*;

use super::ExecError;

const GROUP: usize = 8192;
const SLOTS: usize = 8192;

/// One u64 offset per group, four 16-bit codes per u64, then literals.
/// Offsets and the low 14 bits of a reference count u32s. Even a group of
/// all distinct wide values fits, with the last pair starting at 16,382.
/// Each reference points straight to a literal so GPU lanes decode independently.
pub(super) fn pack(tape: &[u64]) -> Result<Vec<u64>, ExecError> {
    let groups = tape.len().div_ceil(GROUP);
    let base = groups + tape.len().div_ceil(4);
    let capacity = base
        .checked_add(tape.len())
        .ok_or(ExecError::Overflow("packed tape capacity"))?;
    let mut packed = vec![0_u64; capacity];
    let (offsets, data) = packed.split_at_mut(groups);
    let (codes, payload) = data.split_at_mut(base - groups);
    const {
        assert!(align_of::<u64>() == align_of::<AtomicU64>());
    }
    // SAFETY: the payload is an exclusive slice of initialized u64s. Each
    // slot has AtomicU64 layout and only atomic stores access it until
    // the parallel iterator joins. No atomic references escape this call.
    let payload = unsafe {
        std::slice::from_raw_parts(payload.as_mut_ptr().cast::<AtomicU64>(), payload.len())
    };
    let next = AtomicUsize::new(0);
    tape.par_chunks(GROUP)
        .zip(offsets.par_iter_mut())
        .zip(codes.par_chunks_mut(GROUP / 4))
        .for_each_init(
            || {
                (
                    vec![0_u64; SLOTS],
                    vec![0_u16; SLOTS],
                    vec![0_u32; GROUP * 2],
                )
            },
            |(keys, refs, literals), ((input, header), dst)| {
                keys.fill(0);
                let mut n = 0;
                for (block, word) in input.chunks(4).zip(dst) {
                    let mut codes = 0_u64;
                    for (i, &x) in block.iter().enumerate() {
                        let code = if x < 0x8000 {
                            x as u16
                        } else {
                            let slot = (x.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                >> (64 - SLOTS.ilog2()))
                                as usize;
                            let wide = x > u64::from(u32::MAX);
                            let hit = keys[slot] == x;
                            let tag = 0x8000 | (u16::from(wide) << 14) | n as u16;
                            let code = if hit { refs[slot] } else { tag };
                            keys[slot] = x;
                            refs[slot] = code;
                            literals[n] = x as u32;
                            literals[n + 1] = (x >> 32) as u32;
                            n += usize::from(!hit) * (1 + usize::from(wide));
                            code
                        };
                        codes |= u64::from(code) << (16 * i);
                    }
                    *word = codes;
                }
                // Each worker reserves one disjoint, word-aligned span.
                let len = n.div_ceil(2);
                let off = next.fetch_add(len, Ordering::Relaxed);
                *header = ((base + off) * 2) as u64;
                if !n.is_multiple_of(2) {
                    literals[n] = 0;
                }
                for (dst, &[lo, hi]) in payload[off..off + len]
                    .iter()
                    .zip(literals.as_chunks::<2>().0)
                {
                    dst.store(u64::from(lo) | (u64::from(hi) << 32), Ordering::Relaxed);
                }
            },
        );

    packed.truncate(base + next.into_inner());
    Ok(packed)
}
