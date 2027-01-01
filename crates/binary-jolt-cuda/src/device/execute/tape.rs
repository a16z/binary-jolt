use std::cell::RefCell;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::{align_of, take};
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;

use super::ExecError;

const GROUP: usize = 8192;
const SLOTS: usize = 8192;
pub(super) const LENGTH_SHIFT: u32 = 48;

/// A single spare buffer. Concurrent cuts always own disjoint allocations.
#[derive(Clone, Default)]
pub(super) struct TapePool(Arc<Mutex<Vec<u64>>>);

impl TapePool {
    pub(super) fn take(&self) -> Vec<u64> {
        take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(super) fn recycle(&self, mut data: Vec<u64>) {
        let mut spare = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if spare.capacity() < data.capacity() {
            std::mem::swap(&mut *spare, &mut data);
        }
    }

    pub(super) fn gather(&self, slices: &[&[u64]], len: usize) -> Result<Vec<u64>, ExecError> {
        let mut words = self.take();
        if words.capacity() < len {
            words = word_buffer(len);
        } else {
            words.resize(len, 0);
        }
        gather_into(slices, words)
    }
}

impl Debug for TapePool {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str("TapePool")
    }
}

pub(super) struct PackedTape {
    pool: TapePool,
    data: Vec<u64>,
    used: usize,
}

impl Debug for PackedTape {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("PackedTape")
            .field("words", &self.used)
            .finish_non_exhaustive()
    }
}

impl Deref for PackedTape {
    type Target = [u64];

    fn deref(&self) -> &Self::Target {
        &self.data[..self.used]
    }
}

impl Drop for PackedTape {
    fn drop(&mut self) {
        self.pool.recycle(take(&mut self.data));
    }
}

struct Workspace {
    keys: Vec<u64>,
    refs: Vec<u16>,
    literals: Vec<u32>,
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace {
        keys: vec![0; SLOTS],
        refs: vec![0; SLOTS],
        literals: vec![0; GROUP * 2],
    });
}

// The first pack touches the output in parallel. Advise only whole interior
// pages so the allocator's metadata and neighboring allocations stay outside.
fn word_buffer(len: usize) -> Vec<u64> {
    let words = vec![0_u64; len];
    #[cfg(target_os = "linux")]
    {
        use libc::{madvise, MADV_HUGEPAGE};

        const PAGE: usize = 2 << 20;
        let base = words.as_ptr().cast::<u8>();
        let start = base.align_offset(PAGE);
        let bytes = size_of_val(words.as_slice()).saturating_sub(start) & !(PAGE - 1);
        if bytes != 0 {
            // SAFETY: the aligned range lies inside this owned allocation.
            // The optional hint preserves every byte, including on failure.
            let _ = unsafe { madvise(base.add(start).cast_mut().cast(), bytes, MADV_HUGEPAGE) };
        }
    }
    words
}

/// Tape and port slices can come from different scout slabs across a cut.
/// Split the destination before dispatch so workers can copy and first-touch
/// disjoint ranges in parallel without changing the order of the source.
pub(super) fn gather(slices: &[&[u64]], len: usize) -> Result<Vec<u64>, ExecError> {
    gather_into(slices, word_buffer(len))
}

fn gather_into(slices: &[&[u64]], mut words: Vec<u64>) -> Result<Vec<u64>, ExecError> {
    let mut rest = words.as_mut_slice();
    let jobs = slices
        .chunks(128)
        .map(|group| {
            let n = group.iter().map(|s| s.len()).sum();
            let (out, tail) = take(&mut rest)
                .split_at_mut_checked(n)
                .ok_or(ExecError::Geometry("fragment words exceed destination"))?;
            rest = tail;
            Ok::<_, ExecError>((out, group))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !rest.is_empty() {
        return Err(ExecError::Geometry("fragment words leave a gap"));
    }
    jobs.into_par_iter().for_each(|(mut out, group)| {
        for &src in group {
            let (dst, tail) = out.split_at_mut(src.len());
            dst.copy_from_slice(src);
            out = tail;
        }
    });
    Ok(words)
}

fn metadata_words(words: usize) -> usize {
    words.div_ceil(GROUP) + words.div_ceil(4)
}

pub(super) fn max_packed_words(words: usize) -> Option<usize> {
    words.checked_add(metadata_words(words))
}

/// One u64 per group (48-bit base and 16-bit literal count, both in u32s),
/// four 16-bit codes per u64, then literals. The count excludes alignment padding.
/// Offsets and the low 14 bits of a reference count u32s. Even a group of
/// all distinct wide values fits, with the last pair starting at 16,382.
/// Each reference points straight to a literal so GPU lanes decode independently.
pub(super) fn pack(pool: &TapePool, tape: &[u64]) -> Result<Arc<PackedTape>, ExecError> {
    let groups = tape.len().div_ceil(GROUP);
    let base = metadata_words(tape.len());
    let capacity =
        max_packed_words(tape.len()).ok_or(ExecError::Overflow("packed tape capacity"))?;
    if (capacity as u64) >= (1 << (LENGTH_SHIFT - 1)) {
        return Err(ExecError::Overflow("tape literal offset"));
    }
    let mut packed = pool.take();
    if packed.len() < capacity {
        // Leave room for variation between cuts. Only the used prefix is uploaded.
        packed = word_buffer(capacity.saturating_add(capacity / 4));
    }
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
        .for_each(|((input, header), dst)| {
            WORKSPACE.with_borrow_mut(
                |Workspace {
                     keys,
                     refs,
                     literals,
                 }| {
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
                    *header = ((base + off) * 2) as u64 | ((n as u64) << LENGTH_SHIFT);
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
        });

    Ok(Arc::new(PackedTape {
        pool: pool.clone(),
        data: packed,
        used: base + next.into_inner(),
    }))
}

#[cfg(all(test, feature = "test-utils"))]
pub(super) fn corrupt_header_for_test(packed: &mut Arc<PackedTape>, value: u64) {
    if let Some(first) = Arc::get_mut(packed).and_then(|tape| tape.data.first_mut()) {
        *first = value;
    }
}

// keep: (b) full-width literals and decoded words must fit simultaneously at T26.
#[cfg(test)]
#[test]
#[expect(clippy::unwrap_used, reason = "the declared production shape must fit")]
fn planned_scratch_holds_incompressible_tape() {
    use super::ExecSegment;
    use crate::device::expand::ExpandCapacity;
    use crate::device::Shape;

    let mut shape = Shape::new(26, 1, Vec::new());
    shape
        .expand(ExpandCapacity::for_continuation_fixture(26, true, 1024))
        .unwrap();
    let raw = 1_usize << 26;
    let staging = raw + raw / 4 + raw / GROUP;
    let descriptors = raw / 1024 * (288 + size_of::<ExecSegment>()) / 8;
    assert!(shape.expand_layout().unwrap().exec_scratch_words() >= raw + staging + descriptors);
}
