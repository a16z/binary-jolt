#[cfg(feature = "arch")]
use rayon::prelude::*;
use std::ffi::{c_int, c_void};
#[cfg(feature = "arch")]
use std::mem::size_of;
use std::{mem::size_of_val, slice::from_raw_parts_mut, thread};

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

pub(crate) fn advise_large_allocation<T>(buffer: &mut [T]) {
    advise(buffer, HUGE_PAGE_BYTES, MADV_HUGEPAGE);
}

/// Releases physical pages of large exclusively owned zero-valid integer/row slabs
/// off the global Rayon pool using coarse shared-lock `MADV_DONTNEED` slices.
pub(crate) fn release_large_slabs(u64_slabs: &mut [&mut [u64]], row_slabs: &mut [&mut [[u64; 4]]]) {
    let mut parts = Vec::new();
    for slab in u64_slabs {
        push_zero_valid_parts(&mut parts, slab);
    }
    for slab in row_slabs {
        push_zero_valid_parts(&mut parts, slab);
    }
    if parts.is_empty() {
        return;
    }
    let available = thread::available_parallelism().map_or(1, usize::from);
    let workers = parts.len().min(available);
    let (base, rem) = (parts.len() / workers, parts.len() % workers);
    let mut rest = parts.as_mut_slice();
    thread::scope(|scope| {
        for worker in 0..workers {
            let (chunk, tail) = rest.split_at_mut(base + usize::from(worker < rem));
            rest = tail;
            let run = move || {
                for part in chunk {
                    advise(part, PAGE_BYTES, MADV_DONTNEED);
                }
            };
            if worker + 1 == workers {
                run();
            } else {
                let _ = scope.spawn(run);
            }
        }
    });
}

fn push_zero_valid_parts<'a, T>(parts: &mut Vec<&'a mut [u8]>, slab: &'a mut [T]) {
    if size_of_val(slab) < MIN_RELEASE_BYTES {
        return;
    }
    if let Some((ptr, len)) = aligned_range(slab, PAGE_BYTES) {
        // SAFETY: called only on initialized zero-valid `u64`/`[u64; 4]` slabs;
        // `aligned_range` returns a complete-page subrange within `slab`.
        let aligned = unsafe { from_raw_parts_mut(ptr, len) };
        parts.extend(aligned.chunks_mut(MAX_RELEASE_SLICE_BYTES));
    }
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

fn aligned_range<T>(buffer: &mut [T], page_bytes: usize) -> Option<(*mut u8, usize)> {
    let bytes = size_of_val(buffer);
    let address = buffer.as_mut_ptr().cast::<u8>();
    let offset = address.align_offset(page_bytes);
    let length = bytes.saturating_sub(offset) / page_bytes * page_bytes;
    (length != 0).then(|| {
        // SAFETY: `offset + length <= bytes`, so `address.add(offset)` is inside `buffer`.
        (unsafe { address.add(offset) }, length)
    })
}

fn advise<T>(buffer: &mut [T], page_bytes: usize, advice: c_int) {
    if let Some((ptr, len)) = aligned_range(buffer, page_bytes) {
        // SAFETY: `aligned_range` covers only complete pages within `buffer`;
        // `MADV_DONTNEED` is passed only for zero-valid byte slices.
        let _ = unsafe { madvise(ptr.cast(), len, advice) };
    }
}

#[cfg(test)]
mod tests {
    use super::{release_large_slabs, PAGE_BYTES};
    use std::fs::read_to_string;

    // keep: (c) release_large_slabs drops Linux RSS and preserves unaligned leading pages
    #[test]
    #[expect(clippy::unwrap_used, reason = "Linux /proc/self/statm parsing")]
    fn release_large_slabs_drops_rss_and_preserves_boundary_pages() {
        let rss = || {
            let statm = read_to_string("/proc/self/statm").unwrap();
            let pages = statm.split_whitespace().nth(1).unwrap();
            pages.parse::<usize>().unwrap() * PAGE_BYTES
        };
        let mut words = vec![0xA5A5_u64; 2 * 1024 * 1024];
        let mut rows = vec![[0x5A5A_u64; 4]; 512 * 1024];
        let before = rss();
        release_large_slabs(&mut [&mut words[1..]], &mut [&mut rows[1..]]);
        assert!(before.saturating_sub(rss()) >= 24 * 1024 * 1024);
        assert_eq!((words[0], rows[0]), (0xA5A5, [0x5A5A; 4]));
        assert_eq!((words[words.len() / 2], rows[rows.len() / 2]), (0, [0; 4]));
    }
}
