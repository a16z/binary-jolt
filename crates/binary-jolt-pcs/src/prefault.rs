use crate::parallel::ReleaseSlab;
#[cfg(feature = "arch")]
use rayon::prelude::*;
use std::ffi::{c_int, c_void};
#[cfg(feature = "arch")]
use std::mem::size_of;
use std::mem::size_of_val;
use std::thread;

const PAGE_BYTES: usize = 4096;
const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;
const MIN_RELEASE_BYTES: usize = 4 * 1024 * 1024;
const MAX_RELEASE_SLICE_BYTES: usize = 256 * 1024 * 1024;
const MADV_DONTNEED: c_int = 4;
const MADV_HUGEPAGE: c_int = 14;
#[cfg(feature = "arch")]
const MADV_POPULATE_WRITE: c_int = 23;

unsafe extern "C" {
    fn madvise(address: *mut c_void, length: usize, advice: c_int) -> c_int;
}

struct MadviseRange {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: each `MadviseRange` covers a disjoint page-aligned sub-range of an
// exclusively borrowed `ReleaseSlab` for the lifetime of `release_large_byte_slabs`.
unsafe impl Send for MadviseRange {}

impl MadviseRange {
    fn release(&self) {
        // SAFETY: `self.ptr..self.ptr + self.len` consists of complete 4 KiB pages
        // inside an exclusively borrowed zero-valid or cleared-spare allocation.
        let _ = unsafe { madvise(self.ptr.cast(), self.len, MADV_DONTNEED) };
    }
}

pub(crate) fn advise_large_allocation<T>(buffer: &mut [T]) {
    advise(buffer, HUGE_PAGE_BYTES, MADV_HUGEPAGE);
}

fn push_aligned_parts(ptr: *mut u8, bytes: usize, parts: &mut Vec<MadviseRange>) {
    if bytes < MIN_RELEASE_BYTES {
        return;
    }
    let offset = ptr.align_offset(PAGE_BYTES);
    let length = bytes.saturating_sub(offset) / PAGE_BYTES * PAGE_BYTES;
    if length < MIN_RELEASE_BYTES {
        return;
    }
    // SAFETY: `offset + length <= bytes` stays inside the borrowed allocation.
    let mut base = unsafe { ptr.add(offset) };
    let mut remaining = length;
    while remaining != 0 {
        let step = remaining.min(MAX_RELEASE_SLICE_BYTES);
        parts.push(MadviseRange {
            ptr: base,
            len: step,
        });
        // SAFETY: `step <= remaining` advances within the aligned range.
        base = unsafe { base.add(step) };
        remaining -= step;
    }
}

/// Releases physical pages of large exclusively owned slabs off the global
/// Rayon pool using 256 MiB shared-lock `MADV_DONTNEED` slices across available
/// cores so `munmap` does not hold exclusive `mmap_lock` over populated pages.
pub(crate) fn release_large_byte_slabs(slabs: &mut [ReleaseSlab<'_>]) {
    let mut parts: Vec<MadviseRange> = Vec::new();
    for slab in slabs {
        let (ptr, len) = slab.raw();
        push_aligned_parts(ptr, len, &mut parts);
    }
    let available = thread::available_parallelism().map_or(1, usize::from);
    let workers = parts.len().min(available);
    if workers <= 1 {
        for part in &parts {
            part.release();
        }
        return;
    }
    let base = parts.len() / workers;
    let extra = parts.len() % workers;
    thread::scope(|scope| {
        let mut rest = parts.as_mut_slice();
        for worker in 0..(workers - 1) {
            let take = base + usize::from(worker < extra);
            let (chunk, tail) = rest.split_at_mut(take);
            rest = tail;
            let _ = scope.spawn(move || {
                for part in chunk {
                    part.release();
                }
            });
        }
        for part in rest {
            part.release();
        }
    });
}

#[cfg(feature = "arch")]
pub(crate) fn prefault_capacity<T: Send>(buffer: &mut Vec<T>) {
    let size = size_of::<T>();
    if size == 0 {
        return;
    }
    buffer
        .spare_capacity_mut()
        .par_chunks_mut((8 * 1024 * 1024 / size).max(1))
        .for_each(|chunk| advise(chunk, PAGE_BYTES, MADV_POPULATE_WRITE));
}

fn advise<T>(buffer: &mut [T], page_bytes: usize, advice: c_int) {
    let bytes = size_of_val(buffer);
    let address = buffer.as_mut_ptr().cast::<u8>();
    let offset = address.align_offset(page_bytes);
    let length = bytes.saturating_sub(offset) / page_bytes * page_bytes;
    if length != 0 {
        // SAFETY: the inward-rounded range covers only complete pages within
        // the exclusive slice. Both advice modes preserve bytes and length.
        let _ = unsafe { madvise(address.add(offset).cast(), length, advice) };
    }
}

#[cfg(test)]
mod tests {
    use super::{release_large_byte_slabs, ReleaseSlab, MIN_RELEASE_BYTES};
    use std::mem::size_of;

    // keep: (c) release_large_byte_slabs zeroes interior pages of u64 slabs and clears heterogeneous Vec slabs
    #[test]
    fn release_large_byte_slabs_drops_u64_and_cleared_vec_pages() {
        let words = MIN_RELEASE_BYTES / size_of::<u64>() + 1024;
        let mut raw = vec![0xA5A5_A5A5_A5A5_A5A5_u64; words];
        let mut cleared = vec![[1_u32, 2, 3, 4]; MIN_RELEASE_BYTES / 16 + 256];
        release_large_byte_slabs(&mut [
            ReleaseSlab::from_u64(&mut raw),
            ReleaseSlab::from_cleared_vec(&mut cleared),
        ]);
        assert_eq!(cleared.len(), 0);
        assert_eq!(raw[raw.len() / 2], 0);
    }
}
