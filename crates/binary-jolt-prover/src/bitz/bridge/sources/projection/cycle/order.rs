use super::{failure, CycleSupport, DyadicTile, MOpcode};
use binary_jolt_kernels::router::cycle::Gathered;
use jolt_field::F128;
use jolt_utils::par_collect_windows;
use jolt_verifier::VerifierError;
use rayon::prelude::*;
use std::borrow::Cow;
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

/// Live records sorted by the cycle they point at.
pub(super) struct CycleOrder<'a> {
    cycles: &'a [usize],
    /// `cycle << 32 | record`, ascending within and across parts.
    pub(super) keys: Vec<Vec<u64>>,
    /// Keys and records that restricted views consumed.
    #[cfg(test)]
    pub(super) touched: AtomicUsize,
}

/// The records of one support in cycle order, as consecutive parts.
pub(super) struct CycleView<'a> {
    pub(super) parts: Vec<Cow<'a, [u64]>>,
    /// Cumulative key count at the end of each part.
    ends: Vec<usize>,
    /// Searches of `ends`, one per gather job.
    #[cfg(test)]
    pub(super) searches: AtomicUsize,
}

/// A walk through a view's keys from a candidate index.
struct Cursor {
    part: usize,
    local: usize,
}

impl<'a> CycleOrder<'a> {
    /// Keys per parallel task when filtering the order.
    pub(super) const CHUNK: usize = 1 << 14;

    pub(super) fn new(cycles: &'a [usize]) -> Result<Self, VerifierError> {
        let mut keys = par_collect_windows(cycles.len(), |record| key(cycles, record))?;
        keys.par_sort_unstable();
        Ok(Self {
            cycles,
            keys: vec![keys],
            #[cfg(test)]
            touched: AtomicUsize::new(0),
        })
    }

    pub(super) fn from_tiles(
        cycles: &'a [usize],
        tiles: &[DyadicTile<MOpcode>],
    ) -> Result<Self, VerifierError> {
        if cycles.len() <= Self::CHUNK || tiles.is_empty() {
            return Self::new(cycles);
        }
        let mut runs = Vec::with_capacity(tiles.len());
        let mut next = 0;
        for tile in tiles {
            let start = tile.global_start as usize;
            let Some((end, run)) = 1usize
                .checked_shl(tile.log_size)
                .and_then(|len| start.checked_add(len))
                .and_then(|end| Some((end, cycles.get(start..end)?)))
                .filter(|_| start == next)
            else {
                return Self::new(cycles);
            };
            runs.push((start, run));
            next = end;
        }
        if next != cycles.len()
            || !runs.par_iter().all(|(_, run)| is_sorted_par(run))
            || u32::try_from(cycles.len() - 1).is_err()
        {
            return Self::new(cycles);
        }
        let last = runs.iter().filter_map(|(_, run)| run.last()).copied().max();
        let Some(last) = last.and_then(|cycle| u32::try_from(cycle).ok()) else {
            return Self::new(cycles);
        };
        // Each run is ordered within one producer tile, so each bucket merges
        // its already-sorted cycle slices directly into ascending key order.
        let buckets = cycles
            .len()
            .div_ceil(Self::CHUNK)
            .min(4 * rayon::current_num_threads());
        let width = (u64::from(last) + 1).div_ceil(buckets as u64);
        let keys = (0..buckets)
            .into_par_iter()
            .map(|bucket| {
                let first = (bucket as u64) * width;
                let end = first + width;
                let pieces: Vec<(usize, &[usize])> = runs
                    .iter()
                    .filter_map(|&(base, run)| {
                        let lo = run.partition_point(|&cycle| (cycle as u64) < first);
                        let hi = lo + run[lo..].partition_point(|&cycle| (cycle as u64) < end);
                        (lo != hi).then_some((base + lo, &run[lo..hi]))
                    })
                    .collect();
                merge_bucket_keys(&pieces)
            })
            .collect();
        Ok(Self {
            cycles,
            keys,
            #[cfg(test)]
            touched: AtomicUsize::new(0),
        })
    }

    /// The records in `support`, disjoint ascending ranges within the live
    /// prefix. A support of every record borrows the order. A support whose
    /// own sort costs less than reading the order sorts only its covered
    /// keys, so a singleton never touches the other records; a denser one
    /// filters the order in parallel parts, which needs no sort or copy.
    pub(super) fn view(&self, support: &[Range<usize>]) -> Result<CycleView<'_>, VerifierError> {
        let covered: usize = support.iter().map(Range::len).sum();
        if covered == self.cycles.len() {
            return Ok(CycleView::new(
                self.keys
                    .iter()
                    .map(|keys| Cow::Borrowed(keys.as_slice()))
                    .collect(),
            ));
        }
        if covered * (covered.bit_width() as usize) < self.cycles.len() {
            let ends: Vec<usize> = support
                .iter()
                .scan(0, |end, range| {
                    *end += range.len();
                    Some(*end)
                })
                .collect();
            let mut keys = par_collect_windows(covered, |index| {
                #[cfg(test)]
                let _ = self.touched.fetch_add(1, Ordering::Relaxed);
                let range = ends.partition_point(|&end| end <= index);
                key(self.cycles, support[range].end - (ends[range] - index))
            })?;
            keys.par_sort_unstable();
            return Ok(CycleView::new(vec![Cow::Owned(keys)]));
        }
        Ok(CycleView::new(
            self.keys
                .iter()
                .flat_map(|keys| keys.chunks(Self::CHUNK))
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|keys| {
                    Cow::Owned(
                        keys.iter()
                            .copied()
                            .filter(|&key| {
                                #[cfg(test)]
                                let _ = self.touched.fetch_add(1, Ordering::Relaxed);
                                in_support(support, record(key))
                            })
                            .collect(),
                    )
                })
                .collect(),
        ))
    }
}

impl<'a> CycleView<'a> {
    fn new(parts: Vec<Cow<'a, [u64]>>) -> Self {
        let ends = parts
            .iter()
            .scan(0, |end, part| {
                *end += part.len();
                Some(*end)
            })
            .collect();
        Self {
            parts,
            ends,
            #[cfg(test)]
            searches: AtomicUsize::new(0),
        }
    }

    /// Keys walked after each search of `ends`.
    pub(super) const WINDOW: usize = 1 << 12;

    /// A cursor at `index < len`.
    fn seek(&self, index: usize) -> Cursor {
        #[cfg(test)]
        let _ = self.searches.fetch_add(1, Ordering::Relaxed);
        let part = self.ends.partition_point(|&end| end <= index);
        let local = index
            - part
                .checked_sub(1)
                .map_or(0, |previous| self.ends[previous]);
        Cursor { part, local }
    }

    pub(super) fn gather(
        &self,
        columns: usize,
        accumulate: impl Fn(usize, &mut [F128]) + Sync,
    ) -> Vec<CycleSupport> {
        let len = self.ends.last().map_or(0, |&len| len);
        let mut windows = Vec::with_capacity(len.div_ceil(Self::WINDOW));
        let mut start = 0;
        let mut cursor = Cursor { part: 0, local: 0 };
        while start < len {
            let mut end = (start + Self::WINDOW).min(len);
            let mut next = self.seek(end - 1);
            let last = next.next(&self.parts) >> 32;
            // Extend through a tie, even when it crosses several parts.
            while let Some(part) = self.parts.get(next.part) {
                let tied = part[next.local..].partition_point(|&key| key >> 32 == last);
                next.local += tied;
                end += tied;
                if next.local < part.len() {
                    break;
                }
                next.part += 1;
                next.local = 0;
            }
            windows.push((cursor, end - start));
            start = end;
            cursor = next;
        }
        let jobs = windows.into_par_iter().map(|(mut cursor, count)| {
            (0..count).map(move |_| {
                let key = cursor.next(&self.parts);
                ((key >> 32) as u32, record(key))
            })
        });
        CycleSupport::gather_sorted(jobs, columns, accumulate)
            .into_iter()
            .map(Gathered::into_support)
            .collect()
    }
}

impl Cursor {
    /// Reads the current key and advances. The cursor must be in bounds.
    fn next(&mut self, parts: &[Cow<'_, [u64]>]) -> u64 {
        while self.local == parts[self.part].len() {
            self.part += 1;
            self.local = 0;
        }
        let key = parts[self.part][self.local];
        self.local += 1;
        key
    }
}

fn key(cycles: &[usize], record: usize) -> Result<u64, VerifierError> {
    match (u32::try_from(cycles[record]), u32::try_from(record)) {
        (Ok(cycle), Ok(record)) => Ok(u64::from(cycle) << 32 | u64::from(record)),
        _ => Err(failure("a record cycle pointer exceeds 32 bits")),
    }
}

fn record(key: u64) -> usize {
    (key & u64::from(u32::MAX)) as usize
}

pub(in crate::bitz::bridge) fn is_sorted_par(values: &[usize]) -> bool {
    const CHECK_CHUNK: usize = 1 << 16;
    if values.len() <= CHECK_CHUNK {
        return values.is_sorted();
    }
    values
        .par_chunks(CHECK_CHUNK)
        .enumerate()
        .all(|(i, chunk)| chunk.is_sorted() && (i == 0 || values[i * CHECK_CHUNK - 1] <= chunk[0]))
}

/// Streams already-sorted tile slices directly into one `CycleSupport` via a
/// per-bucket k-way merge. Returns `None` if any tile is unsorted or out of range.
#[cfg(not(target_os = "zkvm"))]
pub(in crate::bitz::bridge) fn gather_sorted_tiles(
    cycles: &[usize],
    tile_ranges: &[Range<usize>],
    accumulate: impl Fn(usize, &mut [F128]) + Sync,
) -> Option<CycleSupport> {
    if cycles.is_empty() {
        return Some(CycleSupport::default());
    }
    if tile_ranges.is_empty() || u32::try_from(cycles.len() - 1).is_err() {
        return None;
    }
    let mut runs = Vec::with_capacity(tile_ranges.len());
    let mut next = 0;
    for range in tile_ranges {
        if range.start != next || range.end > cycles.len() {
            return None;
        }
        if !range.is_empty() {
            runs.push((range.start, &cycles[range.clone()]));
        }
        next = range.end;
    }
    if next != cycles.len() || !runs.par_iter().all(|(_, run)| is_sorted_par(run)) {
        return None;
    }
    let last = runs
        .iter()
        .filter_map(|(_, run)| run.last())
        .copied()
        .max()?;
    let last = u32::try_from(last).ok()?;
    let buckets = cycles
        .len()
        .div_ceil(CycleOrder::CHUNK)
        .min(4 * rayon::current_num_threads())
        .max(1);
    let width = (u64::from(last) + 1).div_ceil(buckets as u64);
    let runs = runs.as_slice();
    let jobs = (0..buckets).into_par_iter().map(move |bucket| {
        let first = (bucket as u64) * width;
        let end = first + width;
        let pieces: Vec<(usize, &[usize])> = runs
            .iter()
            .filter_map(|&(base, run)| {
                let lo = run.partition_point(|&cycle| (cycle as u64) < first);
                let hi = lo + run[lo..].partition_point(|&cycle| (cycle as u64) < end);
                (lo != hi).then_some((base + lo, &run[lo..hi]))
            })
            .collect();
        MergeIter::new(pieces)
    });
    let mut gathered = CycleSupport::gather_sorted(jobs, 1, accumulate);
    Some(gathered.pop()?.into_support())
}

#[inline]
fn in_support(support: &[Range<usize>], record: usize) -> bool {
    match support {
        [range] => range.contains(&record),
        ranges if ranges.len() <= 4 => ranges.iter().any(|range| range.contains(&record)),
        ranges => ranges
            .get(ranges.partition_point(|range| range.end <= record))
            .is_some_and(|range| range.start <= record),
    }
}

struct MergeRun<'a> {
    head: u64,
    base: usize,
    pos: usize,
    part: &'a [usize],
}

impl<'a> MergeRun<'a> {
    #[inline]
    fn new(base: usize, part: &'a [usize]) -> Self {
        Self {
            head: (part[0] as u64) << 32 | base as u64,
            base,
            pos: 0,
            part,
        }
    }

    #[inline]
    fn advance(&mut self) -> bool {
        self.pos += 1;
        if self.pos < self.part.len() {
            self.head = (self.part[self.pos] as u64) << 32 | (self.base + self.pos) as u64;
            true
        } else {
            false
        }
    }
}

fn sift_down(heap: &mut [MergeRun<'_>], mut i: usize) {
    let len = heap.len();
    loop {
        let left = 2 * i + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let smallest = if right < len && heap[right].head < heap[left].head {
            right
        } else {
            left
        };
        if heap[i].head <= heap[smallest].head {
            break;
        }
        heap.swap(i, smallest);
        i = smallest;
    }
}

#[cfg(not(target_os = "zkvm"))]
enum MergeIter<'a> {
    Empty,
    Single {
        base: usize,
        pos: usize,
        part: &'a [usize],
    },
    Heap(Vec<MergeRun<'a>>),
}

#[cfg(not(target_os = "zkvm"))]
impl<'a> MergeIter<'a> {
    fn new(pieces: Vec<(usize, &'a [usize])>) -> Self {
        match pieces.as_slice() {
            [] => Self::Empty,
            &[(base, part)] => Self::Single { base, pos: 0, part },
            _ => {
                let mut heap: Vec<MergeRun<'a>> = pieces
                    .into_iter()
                    .map(|(base, part)| MergeRun::new(base, part))
                    .collect();
                for i in (0..heap.len() / 2).rev() {
                    sift_down(&mut heap, i);
                }
                Self::Heap(heap)
            }
        }
    }
}

#[cfg(not(target_os = "zkvm"))]
impl Iterator for MergeIter<'_> {
    type Item = (u32, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::Single { base, pos, part } => {
                let &cycle = part.get(*pos)?;
                let rank = *base + *pos;
                *pos += 1;
                Some((cycle as u32, rank))
            }
            Self::Heap(heap) => {
                if heap.is_empty() {
                    return None;
                }
                let key = heap[0].head;
                if heap[0].advance() {
                    if heap.len() > 1 {
                        sift_down(heap, 0);
                    }
                } else {
                    let _ = heap.swap_remove(0);
                    if heap.len() > 1 {
                        sift_down(heap, 0);
                    }
                }
                Some(((key >> 32) as u32, record(key)))
            }
        }
    }
}

fn merge_bucket_keys(pieces: &[(usize, &[usize])]) -> Vec<u64> {
    let total: usize = pieces.iter().map(|(_, part)| part.len()).sum();
    let mut keys = Vec::with_capacity(total);
    match pieces {
        [] => {}
        [(base, part)] => {
            keys.extend(
                part.iter()
                    .enumerate()
                    .map(|(offset, &cycle)| (cycle as u64) << 32 | (*base + offset) as u64),
            );
        }
        [(base_a, a), (base_b, b)] => {
            let (mut i, mut j) = (0, 0);
            let mut ka = (a[0] as u64) << 32 | *base_a as u64;
            let mut kb = (b[0] as u64) << 32 | *base_b as u64;
            loop {
                if ka <= kb {
                    keys.push(ka);
                    i += 1;
                    if i == a.len() {
                        keys.push(kb);
                        keys.extend(
                            b[j + 1..]
                                .iter()
                                .enumerate()
                                .map(|(o, &c)| (c as u64) << 32 | (*base_b + j + 1 + o) as u64),
                        );
                        break;
                    }
                    ka = (a[i] as u64) << 32 | (*base_a + i) as u64;
                } else {
                    keys.push(kb);
                    j += 1;
                    if j == b.len() {
                        keys.push(ka);
                        keys.extend(
                            a[i + 1..]
                                .iter()
                                .enumerate()
                                .map(|(o, &c)| (c as u64) << 32 | (*base_a + i + 1 + o) as u64),
                        );
                        break;
                    }
                    kb = (b[j] as u64) << 32 | (*base_b + j) as u64;
                }
            }
        }
        _ => {
            let mut heap: Vec<MergeRun<'_>> = pieces
                .iter()
                .map(|&(base, part)| MergeRun::new(base, part))
                .collect();
            for i in (0..heap.len() / 2).rev() {
                sift_down(&mut heap, i);
            }
            while heap.len() > 1 {
                keys.push(heap[0].head);
                if heap[0].advance() {
                    sift_down(&mut heap, 0);
                } else {
                    let _ = heap.swap_remove(0);
                    sift_down(&mut heap, 0);
                }
            }
            if let Some(last) = heap.pop() {
                keys.push(last.head);
                let next = last.pos + 1;
                keys.extend(
                    last.part[next..]
                        .iter()
                        .enumerate()
                        .map(|(o, &c)| (c as u64) << 32 | (last.base + next + o) as u64),
                );
            }
        }
    }
    keys
}
