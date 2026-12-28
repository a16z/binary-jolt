use crate::device::launch::THREADS;
use std::ops::Range;

/// The grid cap of a grinding search: enough 256-thread blocks to fill every SM.
pub(crate) const GRIND_BLOCKS: u32 = 1024;
/// Nonces per lane per claim of a production search.
pub(crate) const GRIND_BATCH: u32 = 8;
/// Lanes sharing a claim in `cuda/whir/grind.cu`.
const GRIND_WARP_THREADS: u64 = 32;

pub(crate) fn grind_cursor_bound(range: Range<u64>, blocks: u32, batch: u32) -> u64 {
    let span = u64::from(batch) * GRIND_WARP_THREADS;
    let warps = u64::from(blocks) * (THREADS / GRIND_WARP_THREADS);
    // The partial final claim advances by a full span. Each warp can make
    // one more claim before observing exhaustion.
    range.start + (range.end - range.start).next_multiple_of(span) + warps * span
}
