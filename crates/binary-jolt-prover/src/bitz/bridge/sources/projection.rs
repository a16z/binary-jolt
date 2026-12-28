//! Boundary-local equality points and weighted projections of compact record tiles.

use super::super::failure;
use super::GatherTables;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::packed::buckets::NibbleBuckets;
use binary_jolt_verifier::bitz::bridge::claims::SourceShape;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};
use binary_jolt_verifier::points::{eq_index, equality_table};
use jolt_field::{Accumulator, F128Accumulator, One, Zero, F128};
use jolt_verifier::VerifierError;
use rayon::prelude::*;
#[cfg(all(test, not(target_os = "zkvm")))]
use cycle::TILE_SCRATCH;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

pub(crate) mod cycle;

const EQ_ENTRIES: usize = (2 << 20) / size_of::<F128>();
const WORK_BYTES: usize = 6 << 20;
const WORK_BYTES_PARALLEL: usize = 64 << 20;
const TILE: usize = 1 << 12;
const WORD_LEN: usize = u64::BITS as usize;
const SHORT_WORD_ROWS: usize = 48;

#[derive(Clone)]
enum Equality {
    Full(Arc<Vec<F128>>),
    Factored {
        low: Arc<Vec<F128>>,
        high: Arc<Vec<F128>>,
        shift: usize,
    },
    Streamed {
        low: Arc<Vec<F128>>,
        high: Vec<F128>,
        shift: usize,
    },
}

impl Equality {
    #[inline]
    fn weight(&self, index: usize) -> F128 {
        match self {
            Self::Full(table) => table[index],
            Self::Factored { low, high, shift } => {
                let mask = (1usize << shift) - 1;
                low[index & mask] * high[index >> shift]
            }
            Self::Streamed { low, high, shift } => {
                // The plan checks the full domain when it interns a point.
                let high = eq_index(high, index >> shift).unwrap_or_else(|_| unreachable!());
                if low.is_empty() {
                    high
                } else {
                    let mask = (1usize << shift) - 1;
                    high * low[index & mask]
                }
            }
        }
    }
}

#[derive(Clone)]
struct EqTables(Vec<Equality>);

impl EqTables {
    #[inline]
    fn weight(&self, point: usize, index: usize) -> F128 {
        self.0[point].weight(index)
    }
}

pub(crate) struct EqPoints<'a> {
    points: Vec<(&'a [F128], Equality)>,
    available: usize,
}

impl<'a> EqPoints<'a> {
    pub(crate) fn new() -> Self {
        Self {
            points: Vec::new(),
            available: EQ_ENTRIES,
        }
    }

    fn tables(&self) -> EqTables {
        EqTables(self.points.iter().map(|(_, eq)| eq.clone()).collect())
    }

    pub(crate) fn intern(&mut self, point: &'a [F128]) -> Result<usize, VerifierError> {
        if let Some(id) = self.points.iter().position(|&(other, _)| other == point) {
            return Ok(id);
        }
        let len = domain(point.len())?;
        let make = |point| equality_table(point).map_err(|error| failure(error.to_string()));
        let available = self.available.min(EQ_ENTRIES);
        let values = if len <= available && (len <= 2 || len <= (available / 2).min(1 << 15)) {
            self.available -= len;
            Equality::Full(Arc::new(make(point)?))
        } else {
            let (low, high) = point.split_at(point.len().div_ceil(2));
            let entries = domain(low.len())? + domain(high.len())?;
            if entries <= available {
                self.available -= entries;
                Equality::Factored {
                    low: Arc::new(make(low)?),
                    high: Arc::new(make(high)?),
                    shift: low.len(),
                }
            } else {
                let bits = low.len().min(available.max(1).ilog2() as usize).min(8);
                let (low, high) = point.split_at(bits);
                let low = if bits == 0 { Vec::new() } else { make(low)? };
                self.available -= low.len();
                Equality::Streamed {
                    low: Arc::new(low),
                    high: high.to_vec(),
                    shift: bits,
                }
            }
        };
        let id = self.points.len();
        self.points.push((point, values));
        Ok(id)
    }

    pub(crate) fn len(&self, point: usize) -> usize {
        1 << self.points[point].0.len()
    }

    #[inline]
    pub(crate) fn weight(&self, point: usize, index: usize) -> F128 {
        self.points[point].1.weight(index)
    }

    fn range<'w>(
        &'w self,
        point: usize,
        range: Range<usize>,
        scratch: &'w mut Vec<F128>,
    ) -> &'w [F128] {
        scratch.clear();
        match &self.points[point].1 {
            Equality::Full(table) => return &table[range],
            Equality::Factored { low, high, shift } => {
                Self::factor_range(low, *shift, range, scratch, |i| high[i]);
            }
            Equality::Streamed { low, high, shift } => {
                Self::factor_range(low, *shift, range, scratch, |i| {
                    eq_index(high, i).unwrap_or_else(|_| unreachable!())
                });
            }
        }
        scratch
    }

    fn accumulate_rank(&self, point: usize, start: usize, coefficient: F128, output: &mut [F128]) {
        match &self.points[point].1 {
            Equality::Full(table) => {
                for (dst, &weight) in output.iter_mut().zip(&table[start..]) {
                    *dst += coefficient * weight;
                }
            }
            Equality::Factored { low, high, shift } => {
                Self::accumulate_factored(low, *shift, start, coefficient, output, |i| high[i]);
            }
            Equality::Streamed { low, high, shift } => {
                Self::accumulate_factored(low, *shift, start, coefficient, output, |i| {
                    eq_index(high, i).unwrap_or_else(|_| unreachable!())
                });
            }
        }
    }

    fn accumulate_factored(
        low: &[F128],
        shift: usize,
        mut position: usize,
        coefficient: F128,
        mut remaining: &mut [F128],
        high: impl Fn(usize) -> F128,
    ) {
        let width = 1usize << shift;
        let mask = width - 1;
        while !remaining.is_empty() {
            let offset = position & mask;
            let count = remaining.len().min(width - offset);
            let scale = coefficient * high(position >> shift);
            let (head, tail) = remaining.split_at_mut(count);
            if low.is_empty() {
                head[0] += scale;
            } else {
                for (dst, &value) in head.iter_mut().zip(&low[offset..offset + count]) {
                    *dst += value * scale;
                }
            }
            position += count;
            remaining = tail;
        }
    }

    fn factor_range(
        low: &[F128],
        shift: usize,
        range: Range<usize>,
        scratch: &mut Vec<F128>,
        high: impl Fn(usize) -> F128,
    ) {
        if low.is_empty() {
            scratch.extend(range.map(high));
            return;
        }
        let width = 1usize << shift;
        let mask = width - 1;
        let mut head = range.start;
        while head < range.end {
            let offset = head & mask;
            let count = (range.end - head).min(width - offset);
            let scale = high(head >> shift);
            scratch.extend(low[offset..offset + count].iter().map(|&x| x * scale));
            head += count;
        }
    }
}

fn domain(bits: usize) -> Result<usize, VerifierError> {
    u32::try_from(bits)
        .ok()
        .and_then(|bits| 1usize.checked_shl(bits))
        .ok_or_else(|| failure("record equality is too wide"))
}

fn prefix_pyramid(point: &[F128]) -> Result<Vec<F128>, VerifierError> {
    let top = domain(point.len())?;
    let total = top
        .checked_mul(2)
        .ok_or_else(|| failure("record equality is too wide"))?
        - 1;
    let mut table = Vec::with_capacity(total);
    table.push(F128::one());
    for (level, &coord) in point.iter().enumerate() {
        let len = 1usize << level;
        let start = len - 1;
        let dst = table.len();
        table.resize(dst + 2 * len, F128::zero());
        for i in 0..len {
            let prev = table[start + i];
            let hi = prev * coord;
            table[dst + i] = prev + hi;
            table[dst + len + i] = hi;
        }
    }
    Ok(table)
}

#[derive(Clone)]
pub(in crate::bitz::bridge) struct PrefixEq {
    low: Arc<Vec<F128>>,
    high: Arc<Vec<F128>>,
    mid: usize,
}

#[derive(Clone, Copy)]
pub(in crate::bitz::bridge) enum PrefixSlice<'a> {
    Full(&'a [F128]),
    Factored {
        low: &'a [F128],
        high: &'a [F128],
        shift: usize,
    },
}

impl PrefixEq {
    pub(in crate::bitz::bridge) fn new(point: &[F128]) -> Result<Self, VerifierError> {
        let _ = domain(point.len())?;
        let mid = point.len().div_ceil(2);
        let (lo, hi) = point.split_at(mid);
        let low = prefix_pyramid(lo)?;
        let high = prefix_pyramid(hi)?;
        #[cfg(all(test, not(target_os = "zkvm")))]
        TILE_SCRATCH.with(|peak| peak.set(peak.get().max(low.capacity() + high.capacity())));
        Ok(Self {
            low: Arc::new(low),
            high: Arc::new(high),
            mid,
        })
    }

    pub(in crate::bitz::bridge) fn prefix(&self, bits: usize) -> PrefixSlice<'_> {
        if bits <= self.mid {
            let start = (1usize << bits) - 1;
            PrefixSlice::Full(&self.low[start..start + (1usize << bits)])
        } else {
            let lo_start = (1usize << self.mid) - 1;
            let hi_bits = bits - self.mid;
            let hi_start = (1usize << hi_bits) - 1;
            PrefixSlice::Factored {
                low: &self.low[lo_start..lo_start + (1usize << self.mid)],
                high: &self.high[hi_start..hi_start + (1usize << hi_bits)],
                shift: self.mid,
            }
        }
    }
}

impl PrefixSlice<'_> {
    #[inline]
    pub(in crate::bitz::bridge) fn try_for_each<E>(
        self,
        range: Range<usize>,
        scale: F128,
        mut f: impl FnMut(usize, F128) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Self::Full(table) if scale == F128::one() => {
                for (offset, &w) in table[range.clone()].iter().enumerate() {
                    f(range.start + offset, w)?;
                }
            }
            Self::Full(table) => {
                for (offset, &w) in table[range.clone()].iter().enumerate() {
                    f(range.start + offset, scale * w)?;
                }
            }
            Self::Factored { low, high, shift } => {
                let width = 1usize << shift;
                let mask = width - 1;
                let mut pos = range.start;
                while pos < range.end {
                    let offset = pos & mask;
                    let count = (range.end - pos).min(width - offset);
                    let hi = if scale == F128::one() {
                        high[pos >> shift]
                    } else {
                        scale * high[pos >> shift]
                    };
                    for (i, &lo) in low[offset..offset + count].iter().enumerate() {
                        f(pos + i, hi * lo)?;
                    }
                    pos += count;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Window {
    point: usize,
    start: usize,
    end: usize,
    low: usize,
    high_shift: usize,
}

impl Window {
    fn high_index(self, record: usize) -> usize {
        (record - self.start) >> self.high_shift
    }
}

struct Job<'a> {
    request: usize,
    source: usize,
    shape: SourceShape,
    tensor: &'a OmegaTensor,
    coefficient: F128,
    low: usize,
    /// The output slot of each low record of a word source, or the one slot of
    /// a scalar source. Word tensors of one request that read the same shared
    /// bit row share its slot, so each slot holds the coefficient-scaled sum.
    slots: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Factors,
    ContractScalars,
    Split,
}

struct ActiveWindow<'a> {
    window: &'a Window,
    jobs: &'a [usize],
    records: Range<usize>,
    indices: Range<usize>,
}

type WindowGroup = (Window, Vec<usize>);

#[derive(Default)]
struct WindowCursor<'a> {
    pending: &'a [WindowGroup],
    open: Vec<&'a WindowGroup>,
    #[cfg(test)]
    visits: usize,
}

impl<'a> WindowCursor<'a> {
    fn stripes(groups: &'a [WindowGroup], live: usize, stripe: usize) -> Vec<Self> {
        let mut cursors: Vec<_> = (0..live.div_ceil(stripe))
            .map(|_| Self::default())
            .collect();
        for (index, group) in groups.iter().enumerate() {
            let window = &group.0;
            if window.start >= live {
                break;
            }
            let first = window.start / stripe;
            if cursors[first].pending.is_empty() {
                cursors[first].pending = &groups[index..];
            }
            // Only windows spanning a stripe boundary need a reference in the next worker.
            let limit = window.end.min(live).div_ceil(stripe);
            for cursor in &mut cursors[first + 1..limit] {
                cursor.open.push(group);
            }
        }
        cursors
    }

    fn tile(&mut self, start: usize, end: usize, active: &mut Vec<ActiveWindow<'a>>) {
        while let Some((group, rest)) = self.pending.split_first() {
            if group.0.start >= end {
                break;
            }
            self.open.push(group);
            self.pending = rest;
            #[cfg(test)]
            {
                self.visits += 1;
            }
        }
        // Keep start order for the source loader. The projection sorts its own copy by point.
        active.clear();
        self.open.retain(|&group| {
            let (window, jobs) = group;
            #[cfg(test)]
            {
                self.visits += 1;
            }
            let first = start.max(window.start);
            let last = end.min(window.end);
            active.push(ActiveWindow {
                window,
                jobs,
                records: first..last,
                indices: window.high_index(first)..window.high_index(last - 1) + 1,
            });
            window.end > end
        });
    }
}

struct ProjectedTile<'a> {
    first: usize,
    columns: &'a [Vec<u64>],
    first_index: usize,
    equality: &'a [F128],
}

struct Output<'a> {
    mode: OutputMode,
    maps: &'a [Vec<BitLinearMap<F128>>],
    values: &'a mut [Vec<F128>],
    buckets: &'a mut [[F128; 16]; 16],
}

pub(crate) struct Request<'a> {
    pub source: usize,
    pub shape: SourceShape,
    pub omega: &'a Omega,
}

/// The columns of one record tile. A loader can fill several columns from one row.
pub(super) struct GatherTile<'a> {
    range: Range<usize>,
    words: &'a mut [Vec<u64>],
    loaded: &'a mut [usize],
}

impl GatherTile<'_> {
    pub(super) fn column(&mut self, source: usize, records: Range<usize>) -> &mut [u64] {
        self.loaded[source] = records.end;
        let column = &mut self.words[source];
        column.resize(self.range.len(), 0);
        &mut column[records.start - self.range.start..records.end - self.range.start]
    }

    pub(super) fn project<const N: usize>(
        &mut self,
        fields: &[(usize, usize)],
        records: Range<usize>,
        rows: impl Iterator<Item = [u64; N]>,
    ) {
        for &(source, _) in fields {
            let _ = self.column(source, records.clone());
        }
        let base = records.start - self.range.start;
        for (i, row) in rows.enumerate() {
            for &(source, field) in fields {
                self.words[source][base + i] = row[field];
            }
        }
    }
}

pub(crate) struct Projection<'a> {
    live: usize,
    sources: usize,
    requests: usize,
    parts: usize,
    word_entries: usize,
    scalar_entries: usize,
    points: EqPoints<'a>,
    groups: Vec<WindowGroup>,
    jobs: Vec<Job<'a>>,
    bit_rows: HashMap<(usize, usize), usize>,
}

impl<'a> Projection<'a> {
    pub(crate) fn new(live: usize, requests: &[Request<'a>]) -> Result<Self, VerifierError> {
        let _span = tracing::info_span!("bitz.bridge.prefix_intern").entered();
        let mut plan = Self::compile(live, requests, EqPoints::new())?;
        plan.groups.sort_unstable_by_key(|(window, _)| window.start);
        for (_, jobs) in &mut plan.groups {
            jobs.sort_unstable_by_key(|&id| {
                (
                    plan.jobs[id].source,
                    usize::from(plan.jobs[id].shape == SourceShape::Scalar),
                )
            });
        }
        Ok(plan)
    }

    fn compile(
        live: usize,
        requests: &[Request<'a>],
        points: EqPoints<'a>,
    ) -> Result<Self, VerifierError> {
        let mut plan = Self {
            live,
            sources: 0,
            requests: requests.len(),
            parts: 0,
            word_entries: 0,
            scalar_entries: 0,
            points,
            groups: Vec::new(),
            jobs: Vec::new(),
            bit_rows: HashMap::new(),
        };
        let mut groups = HashMap::new();
        for (index, request) in requests.iter().enumerate() {
            plan.sources = plan.sources.max(request.source + 1);
            for tensor in request.omega.table_tensors() {
                let word = request.shape == SourceShape::Word;
                if word != (tensor.bits() == TableBits::Word) {
                    return Err(failure("a compact weight does not match its source shape"));
                }
                plan.add(index, request, tensor, &mut groups)?;
            }
        }
        Ok(plan)
    }

    fn add(
        &mut self,
        index: usize,
        request: &Request<'a>,
        tensor: &'a OmegaTensor,
        groups: &mut HashMap<Window, usize>,
    ) -> Result<(), VerifierError> {
        let (start, point, low) = (tensor.start(), tensor.point(), tensor.low_records());
        let end = domain(point.len())?
            .checked_mul(low)
            .and_then(|len| start.checked_add(len))
            .ok_or_else(|| failure("a record projection window overflows"))?;
        let window = Window {
            point: self.points.intern(point)?,
            start,
            end,
            low,
            high_shift: low.ilog2() as usize,
        };
        let mut fresh = |entries: &mut usize, len| {
            *entries += len;
            self.parts += 1;
            self.parts - 1
        };
        let slots = match request.shape {
            SourceShape::Word => tensor
                .bit_tables()
                .map(
                    |row| match self.bit_rows.entry((index, row.as_ptr() as usize)) {
                        Entry::Occupied(slot) => *slot.get(),
                        Entry::Vacant(slot) => {
                            *slot.insert(fresh(&mut self.word_entries, WORD_LEN))
                        }
                    },
                )
                .collect(),
            SourceShape::Scalar => vec![fresh(&mut self.scalar_entries, low)],
        };
        let job = Job {
            request: index,
            source: request.source,
            shape: request.shape,
            tensor,
            coefficient: tensor.coefficient,
            low,
            slots,
        };
        let id = self.jobs.len();
        self.jobs.push(job);
        let group = groups.entry(window).or_insert_with(|| {
            self.groups.push((window, Vec::new()));
            self.groups.len() - 1
        });
        self.groups[*group].1.push(id);
        Ok(())
    }

    pub(crate) fn split<E: Send>(
        &self,
        load: impl Fn(Range<usize>, &mut [Vec<u64>]) -> Result<(), E> + Sync,
    ) -> Result<Vec<F128>, E> {
        // Short inputs can reuse the gather scratch. Longer ones contract
        // each tile directly into one field element per job.
        let contract = self.live >= TILE || self.part_bytes(false) > WORK_BYTES / 2;
        let mode = if contract {
            OutputMode::Split
        } else {
            OutputMode::Factors
        };
        let mut values = self.run(mode, |range, words, _, _| load(range, words))?;
        let mut sums = vec![F128::zero(); self.requests];
        for (id, job) in self.jobs.iter().enumerate() {
            let tensor = job.tensor;
            sums[job.request] += if contract {
                values[id][0] * job.coefficient
            } else if job.shape == SourceShape::Word {
                // A shared slot contributes once, at its first reader.
                tensor
                    .bit_tables()
                    .zip(&job.slots)
                    .map(|(bits, &slot)| dot(bits, &std::mem::take(&mut values[slot])))
                    .sum()
            } else {
                dot(tensor.table(), &values[job.slots[0]]) * job.coefficient
            };
        }
        Ok(sums)
    }

    pub(in crate::bitz::bridge) fn gather(
        &self,
        load: impl Fn(usize, Range<usize>, &mut [u64]) -> Result<(), VerifierError> + Sync,
    ) -> Result<Vec<GatherTables>, VerifierError> {
        self.gather_columns(|source, records, tile| {
            load(source, records.clone(), tile.column(source, records))
        })
    }

    pub(super) fn gather_columns(
        &self,
        load: impl Fn(usize, Range<usize>, &mut GatherTile<'_>) -> Result<(), VerifierError> + Sync,
    ) -> Result<Vec<GatherTables>, VerifierError> {
        let collapse_scalar = self.scalar_entries * size_of::<F128>() > WORK_BYTES / 2;
        let mode = if collapse_scalar {
            OutputMode::ContractScalars
        } else {
            OutputMode::Factors
        };
        let values = self.run(mode, |range, words, active, loaded_through| {
            loaded_through.resize(self.sources, range.start);
            loaded_through.fill(range.start);
            let mut tile = GatherTile {
                range,
                words,
                loaded: loaded_through,
            };
            // Windows are ordered by record start, so an end per source suffices
            // to skip every overlap and leave every gap unread.
            for window in active {
                for &id in window.jobs {
                    let source = self.jobs[id].source;
                    let first = window.records.start.max(tile.loaded[source]);
                    let last = window.records.end;
                    if first < last {
                        load(source, first..last, &mut tile)?;
                    }
                }
            }
            Ok::<(), VerifierError>(())
        })?;
        self.factors(values, collapse_scalar)
    }

    fn factors(
        &self,
        mut values: Vec<Vec<F128>>,
        collapse_scalar: bool,
    ) -> Result<Vec<GatherTables>, VerifierError> {
        let mut outputs = vec![Vec::new(); self.requests];
        for job in &self.jobs {
            let output = &mut outputs[job.request];
            let tensor = job.tensor;
            match job.shape {
                SourceShape::Word => {
                    // A shared slot is emitted once, at its first reader.
                    for (bits, &slot) in tensor.bit_tables().zip(&job.slots) {
                        let sums = std::mem::take(&mut values[slot]);
                        if !sums.is_empty() {
                            output.push([bits.to_vec(), sums]);
                        }
                    }
                }
                SourceShape::Scalar => {
                    let sums = &values[job.slots[0]];
                    let value = if collapse_scalar {
                        sums[0]
                    } else {
                        dot(tensor.table(), sums)
                    };
                    output.push([bit_zero(), vec![value * job.coefficient; WORD_LEN]]);
                }
            }
        }
        Ok(outputs)
    }

    fn part_bytes(&self, collapse_scalar: bool) -> usize {
        let scalar = if collapse_scalar {
            self.jobs.len()
        } else {
            self.scalar_entries
        };
        (self.word_entries + scalar) * size_of::<F128>()
    }

    // A split needs only the contracted value. For long windows, evaluate
    // each word before the dot product instead of rebuilding 64 bit sums per tile.
    fn split_maps(&self) -> Vec<Vec<BitLinearMap<F128>>> {
        let mut remaining = WORK_BYTES / size_of::<BitLinearMap<F128>>();
        self.jobs
            .iter()
            .map(|job| {
                if job.shape != SourceShape::Word
                    || job.low > remaining
                    || job.tensor.point().len() < TILE.ilog2() as usize
                {
                    return Vec::new();
                }
                remaining -= job.low;
                job.tensor
                    .word_rows()
                    .map(|row| BitLinearMap::new(&row))
                    .collect()
            })
            .collect()
    }

    fn run<E: Send>(
        &self,
        mode: OutputMode,
        load: impl Fn(Range<usize>, &mut [Vec<u64>], &[ActiveWindow<'_>], &mut Vec<usize>) -> Result<(), E>
            + Sync,
    ) -> Result<Vec<Vec<F128>>, E> {
        let _span = tracing::info_span!("bitz.bridge.prefix_run").entered();
        let contract = mode == OutputMode::Split;
        if self.live == 0 || self.jobs.is_empty() {
            return Ok(self.scratch(mode));
        }
        let tile_bound = (WORK_BYTES
            / (4 * (self.sources.max(1) * size_of::<u64>() + size_of::<F128>())))
        .max(1);
        let tile = 1 << TILE.min(tile_bound).ilog2();
        let maps = if contract {
            self.split_maps()
        } else {
            Vec::new()
        };
        let scratch_per_worker = tile * (self.sources * size_of::<u64>() + size_of::<F128>())
            + size_of::<[F128; NibbleBuckets::ELEMENTS_PER_WORD]>()
            + self.sources * (size_of::<Vec<u64>>() + size_of::<usize>())
            + self.groups.len() * (size_of::<ActiveWindow<'_>>() + size_of::<&WindowGroup>());
        let output_bytes = if contract {
            self.jobs.len() * (size_of::<Vec<F128>>() + size_of::<F128>())
        } else {
            self.part_bytes(mode == OutputMode::ContractScalars)
                + self.parts * size_of::<Vec<F128>>()
        };
        let workers = rayon::current_num_threads()
            .min(self.live.div_ceil(tile))
            .min((WORK_BYTES_PARALLEL / (output_bytes + scratch_per_worker)).max(1));
        let stripe = self.live.div_ceil(workers * tile) * tile;
        WindowCursor::stripes(&self.groups, self.live, stripe)
            .into_par_iter()
            .enumerate()
            .map(|(worker, mut cursor)| {
                let mut output = self.scratch(mode);
                let mut words = vec![Vec::new(); self.sources];
                let mut loaded_through = Vec::new();
                let mut weights = Vec::new();
                let mut active = Vec::new();
                let mut buckets = [[F128::zero(); 16]; 16];
                let start = worker * stripe;
                let end = (start + stripe).min(self.live);
                for start in (start..end).step_by(tile) {
                    let end = (start + tile).min(end);
                    cursor.tile(start, end, &mut active);
                    load(start..end, &mut words, &active, &mut loaded_through)?;
                    active
                        .sort_unstable_by_key(|active| (active.window.point, active.indices.start));
                    let mut remaining = active.as_slice();
                    let mut output = Output {
                        mode,
                        maps: &maps,
                        values: &mut output,
                        buckets: &mut buckets,
                    };
                    while let Some(first) = remaining.first() {
                        let point = first.window.point;
                        let first_index = first.indices.start;
                        let mut high_end = first.indices.end;
                        let mut count = 1;
                        for active in &remaining[1..] {
                            if active.window.point != point || active.indices.start > high_end {
                                break;
                            }
                            // Aligned windows can meet at the edge of a tile.
                            if active.indices.start / tile != first_index / tile {
                                break;
                            }
                            high_end = high_end.max(active.indices.end);
                            count += 1;
                        }
                        let equality =
                            self.points
                                .range(point, first_index..high_end, &mut weights);
                        let tile = ProjectedTile {
                            first: start,
                            columns: &words,
                            first_index,
                            equality,
                        };
                        let (own, tail) = remaining.split_at(count);
                        remaining = tail;
                        for active in own {
                            self.accumulate_window(active, &tile, &mut output);
                        }
                    }
                }
                Ok(output)
            })
            .try_reduce_with(|mut left, right| {
                for (left, right) in left.iter_mut().zip(&right) {
                    add(left, right);
                }
                Ok(left)
            })
            .unwrap_or_else(|| Ok(self.scratch(mode)))
    }

    /// One worker's output: one value per job when splitting, and otherwise one
    /// entry per slot.
    fn scratch(&self, mode: OutputMode) -> Vec<Vec<F128>> {
        if mode == OutputMode::Split {
            return vec![vec![F128::zero()]; self.jobs.len()];
        }
        let mut parts = Vec::with_capacity(self.parts);
        for job in &self.jobs {
            let len = match job.shape {
                SourceShape::Word => WORD_LEN,
                SourceShape::Scalar if mode == OutputMode::ContractScalars => 1,
                SourceShape::Scalar => job.low,
            };
            for &slot in &job.slots {
                if slot == parts.len() {
                    parts.push(vec![F128::zero(); len]);
                }
            }
        }
        parts
    }

    fn accumulate_window(
        &self,
        active: &ActiveWindow<'_>,
        tile: &ProjectedTile<'_>,
        output: &mut Output<'_>,
    ) {
        let window = active.window;
        let first = active.records.start;
        let last = active.records.end;
        let relative = first - window.start;
        let low_count = window.low.min(last - first);
        let mut at = 0;
        while at < active.jobs.len() {
            let id = active.jobs[at];
            let job = &self.jobs[id];
            if job.shape == SourceShape::Scalar {
                for offset in 0..low_count {
                    let row = first + offset;
                    let low = (relative + offset) % window.low;
                    let high = window.high_index(row) - tile.first_index;
                    let words = &tile.columns[job.source][row - tile.first..last - tile.first];
                    let weights = &tile.equality[high..];
                    let value = words
                        .iter()
                        .step_by(window.low)
                        .zip(weights)
                        .filter(|(word, _)| **word & 1 != 0)
                        .map(|(_, &weight)| weight)
                        .sum::<F128>();
                    if output.mode == OutputMode::Factors {
                        output.values[job.slots[0]][low] += value;
                    } else {
                        let slot = if output.mode == OutputMode::Split {
                            id
                        } else {
                            job.slots[0]
                        };
                        output.values[slot][0] += value * job.tensor.table()[low];
                    }
                }
                at += 1;
                continue;
            }
            if output.maps.get(id).is_some_and(|maps| !maps.is_empty()) {
                let maps = &output.maps[id];
                for offset in 0..low_count {
                    let row = first + offset;
                    let low = (relative + offset) % window.low;
                    let high = window.high_index(row) - tile.first_index;
                    let words = &tile.columns[job.source][row - tile.first..last - tile.first];
                    let weights = &tile.equality[high..];
                    let map = &maps[low];
                    let mut sum = F128Accumulator::default();
                    for (&word, &weight) in words.iter().step_by(window.low).zip(weights) {
                        sum.fmadd(map.evaluate(word), weight);
                    }
                    output.values[id][0] += sum.reduce();
                }
                at += 1;
                continue;
            }
            // Jobs in a window group are sorted by `(source, shape)`. Share one
            // `word_sums` reduction across every word job reading this source.
            let mut end = at + 1;
            while end < active.jobs.len() {
                let next_id = active.jobs[end];
                let next = &self.jobs[next_id];
                if next.source != job.source
                    || next.shape != SourceShape::Word
                    || output
                        .maps
                        .get(next_id)
                        .is_some_and(|maps| !maps.is_empty())
                {
                    break;
                }
                end += 1;
            }
            let shared = &active.jobs[at..end];
            for offset in 0..low_count {
                let row = first + offset;
                let low = (relative + offset) % window.low;
                let high = window.high_index(row) - tile.first_index;
                let words = &tile.columns[job.source][row - tile.first..last - tile.first];
                let weights = &tile.equality[high..];
                let sums = word_sums(words, window.low, weights, output.buckets);
                for &member in shared {
                    let member_job = &self.jobs[member];
                    if output.mode == OutputMode::Split {
                        let table_at = low * WORD_LEN;
                        output.values[member][0] += dot(
                            &member_job.tensor.table()[table_at..table_at + WORD_LEN],
                            &sums,
                        );
                    } else {
                        let dst = &mut output.values[member_job.slots[low]];
                        if member_job.coefficient == F128::one() {
                            add(dst, &sums);
                        } else {
                            for (out, &value) in dst.iter_mut().zip(&sums) {
                                *out += value * member_job.coefficient;
                            }
                        }
                    }
                }
            }
            at = end;
        }
    }
}

#[inline]
pub(in crate::bitz::bridge) fn accumulate_nibble_word(
    positions: &mut [[F128; 16]; 16],
    word: u64,
    weight: F128,
) {
    if word == 0 {
        return;
    }
    for chunk in 0..4 {
        let part = ((word >> (chunk * 16)) & 0xffff) as usize;
        if part != 0 {
            let base = chunk * 4;
            positions[base][part & 15] += weight;
            positions[base + 1][(part >> 4) & 15] += weight;
            positions[base + 2][(part >> 8) & 15] += weight;
            positions[base + 3][part >> 12] += weight;
        }
    }
}

pub(in crate::bitz::bridge) fn collapse_nibble_word(
    positions: &[[F128; 16]; 16],
) -> [F128; WORD_LEN] {
    let mut sums = [F128::zero(); WORD_LEN];
    for (output, position) in sums
        .as_chunks_mut::<{ NibbleBuckets::BITS_PER_POSITION }>()
        .0
        .iter_mut()
        .zip(positions)
    {
        output.copy_from_slice(&NibbleBuckets::position_bits(position));
    }
    sums
}

fn sum_words<'a>(
    pairs: impl Iterator<Item = (&'a u64, &'a F128)>,
    count: usize,
    scratch: &mut [[F128; 16]; 16],
) -> [F128; WORD_LEN] {
    if count < SHORT_WORD_ROWS {
        let mut sums = [F128::zero(); WORD_LEN];
        for (&word, &weight) in pairs {
            let mut word = word;
            while word != 0 {
                sums[word.trailing_zeros() as usize] += weight;
                word &= word - 1;
            }
        }
        return sums;
    }
    scratch.fill([F128::zero(); 16]);
    for (&word, &weight) in pairs {
        accumulate_nibble_word(scratch, word, weight);
    }
    collapse_nibble_word(scratch)
}

fn word_sums(
    words: &[u64],
    stride: usize,
    weights: &[F128],
    scratch: &mut [[F128; 16]; 16],
) -> [F128; WORD_LEN] {
    let count = words.len().div_ceil(stride);
    if stride == 1 {
        sum_words(words.iter().zip(weights), count, scratch)
    } else {
        sum_words(words.iter().step_by(stride).zip(weights), count, scratch)
    }
}

fn add(output: &mut [F128], partial: &[F128]) {
    for (out, &value) in output.iter_mut().zip(partial) {
        *out += value;
    }
}

fn dot(left: &[F128], right: &[F128]) -> F128 {
    left.iter().zip(right).map(|(&a, &b)| a * b).sum()
}

fn bit_zero() -> Vec<F128> {
    let mut table = vec![F128::zero(); WORD_LEN];
    table[0] = F128::one();
    table
}

#[cfg(test)]
mod tests;
