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

enum Equality<'a> {
    Full(Arc<Vec<F128>>),
    Factored {
        low: Arc<Vec<F128>>,
        high: Arc<Vec<F128>>,
        shift: usize,
    },
    Streamed {
        low: Arc<Vec<F128>>,
        high: &'a [F128],
        shift: usize,
    },
}

enum OwnedEquality {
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

struct OwnedEqPoints {
    points: Vec<OwnedEquality>,
}

impl OwnedEqPoints {
    #[inline]
    fn weight(&self, point: usize, index: usize) -> F128 {
        match &self.points[point] {
            OwnedEquality::Full(table) => table[index],
            OwnedEquality::Factored { low, high, shift } => {
                let mask = (1usize << shift) - 1;
                low[index & mask] * high[index >> shift]
            }
            OwnedEquality::Streamed { low, high, shift } => {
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

pub(crate) struct EqPoints<'a> {
    points: Vec<(&'a [F128], Equality<'a>)>,
    available: usize,
}

impl<'a> EqPoints<'a> {
    pub(crate) fn new() -> Self {
        Self {
            points: Vec::new(),
            available: EQ_ENTRIES,
        }
    }

    fn to_owned_points(&self) -> OwnedEqPoints {
        OwnedEqPoints {
            points: self
                .points
                .iter()
                .map(|(_, eq)| match eq {
                    Equality::Full(table) => OwnedEquality::Full(Arc::clone(table)),
                    Equality::Factored { low, high, shift } => OwnedEquality::Factored {
                        low: Arc::clone(low),
                        high: Arc::clone(high),
                        shift: *shift,
                    },
                    Equality::Streamed { low, high, shift } => OwnedEquality::Streamed {
                        low: Arc::clone(low),
                        high: high.to_vec(),
                        shift: *shift,
                    },
                })
                .collect(),
        }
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
                    high,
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
        match &self.points[point].1 {
            Equality::Full(table) => table[index],
            Equality::Factored { low, high, shift } => {
                let mask = (1usize << shift) - 1;
                low[index & mask] * high[index >> shift]
            }
            Equality::Streamed { low, high, shift } => {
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

struct OutputLayout {
    offsets: Vec<usize>,
    lens: Vec<usize>,
    total: usize,
}

impl OutputLayout {
    fn new(plan: &Projection<'_>, mode: OutputMode) -> Self {
        if mode == OutputMode::Split {
            let count = plan.jobs.len();
            return Self {
                offsets: (0..count).collect(),
                lens: vec![1; count],
                total: count,
            };
        }
        let mut offsets = Vec::with_capacity(plan.parts);
        let mut lens = Vec::with_capacity(plan.parts);
        let mut total = 0;
        for job in &plan.jobs {
            let len = match job.shape {
                SourceShape::Word => WORD_LEN,
                SourceShape::Scalar if mode == OutputMode::ContractScalars => 1,
                SourceShape::Scalar => job.low,
            };
            for &slot in &job.slots {
                if slot == offsets.len() {
                    offsets.push(total);
                    lens.push(len);
                    total += len;
                }
            }
        }
        Self {
            offsets,
            lens,
            total,
        }
    }

    #[inline]
    fn range(&self, slot: usize) -> Range<usize> {
        let start = self.offsets[slot];
        start..start + self.lens[slot]
    }
}

struct Output<'a> {
    mode: OutputMode,
    layout: &'a OutputLayout,
    maps: &'a [Vec<BitLinearMap<F128>>],
    values: &'a mut [F128],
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
        self.prepare_fields(fields, records.clone());
        let base = records.start - self.range.start;
        for (i, row) in rows.enumerate() {
            self.write_row(fields, base + i, row);
        }
    }

    pub(super) fn prepare_fields(&mut self, fields: &[(usize, usize)], records: Range<usize>) {
        for &(source, _) in fields {
            let _ = self.column(source, records.clone());
        }
    }

    #[inline]
    pub(super) fn start(&self) -> usize {
        self.range.start
    }

    #[inline]
    pub(super) fn write_row<const N: usize>(
        &mut self,
        fields: &[(usize, usize)],
        index: usize,
        row: [u64; N],
    ) {
        for &(source, field) in fields {
            self.words[source][index] = row[field];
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
        let (layout, values) = self.run(mode, |range, words, _, _| load(range, words))?;
        let mut sums = vec![F128::zero(); self.requests];
        let mut emitted = vec![false; self.parts];
        for (id, job) in self.jobs.iter().enumerate() {
            let tensor = job.tensor;
            sums[job.request] += if contract {
                values[layout.offsets[id]] * job.coefficient
            } else if job.shape == SourceShape::Word {
                // A shared slot contributes once, at its first reader.
                tensor
                    .bit_tables()
                    .zip(&job.slots)
                    .filter(|&(_, &slot)| !std::mem::replace(&mut emitted[slot], true))
                    .map(|(bits, &slot)| dot(bits, &values[layout.range(slot)]))
                    .sum()
            } else {
                dot(tensor.table(), &values[layout.range(job.slots[0])]) * job.coefficient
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
        let (layout, values) = self.run(mode, |range, words, active, loaded_through| {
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
        self.factors(&layout, &values, collapse_scalar)
    }

    fn factors(
        &self,
        layout: &OutputLayout,
        values: &[F128],
        collapse_scalar: bool,
    ) -> Result<Vec<GatherTables>, VerifierError> {
        let mut outputs = vec![Vec::new(); self.requests];
        let mut emitted = vec![false; self.parts];
        for job in &self.jobs {
            let output = &mut outputs[job.request];
            let tensor = job.tensor;
            match job.shape {
                SourceShape::Word => {
                    // A shared slot is emitted once, at its first reader.
                    for (bits, &slot) in tensor.bit_tables().zip(&job.slots) {
                        if !std::mem::replace(&mut emitted[slot], true) {
                            output.push([bits.to_vec(), values[layout.range(slot)].to_vec()]);
                        }
                    }
                }
                SourceShape::Scalar => {
                    let sums = &values[layout.range(job.slots[0])];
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
    ) -> Result<(OutputLayout, Vec<F128>), E> {
        let contract = mode == OutputMode::Split;
        let layout = OutputLayout::new(self, mode);
        if self.live == 0 || self.jobs.is_empty() {
            let values = vec![F128::zero(); layout.total];
            return Ok((layout, values));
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
        let output_bytes = layout.total * size_of::<F128>();
        let workers = rayon::current_num_threads()
            .min(self.live.div_ceil(tile))
            .min((WORK_BYTES_PARALLEL / (output_bytes + scratch_per_worker)).max(1));
        let stripe = self.live.div_ceil(workers * tile) * tile;
        let values = WindowCursor::stripes(&self.groups, self.live, stripe)
            .into_par_iter()
            .enumerate()
            .map(|(worker, mut cursor)| {
                let mut output = vec![F128::zero(); layout.total];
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
                        layout: &layout,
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
                add(&mut left, &right);
                Ok(left)
            })
            .unwrap_or_else(|| Ok(vec![F128::zero(); layout.total]))?;
        Ok((layout, values))
    }

    /// One worker's output: one value per job when splitting, and otherwise one
    /// entry per slot.
    #[cfg(test)]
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
                        output.values[output.layout.offsets[job.slots[0]] + low] += value;
                    } else {
                        let slot = if output.mode == OutputMode::Split {
                            id
                        } else {
                            job.slots[0]
                        };
                        output.values[output.layout.offsets[slot]] +=
                            value * job.tensor.table()[low];
                    }
                }
                at += 1;
                continue;
            }
            if output.maps.get(id).is_some_and(|maps| !maps.is_empty()) {
                let maps = &output.maps[id];
                let slot = output.layout.offsets[id];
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
                    output.values[slot] += sum.reduce();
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
                        output.values[output.layout.offsets[member]] += dot(
                            &member_job.tensor.table()[table_at..table_at + WORD_LEN],
                            &sums,
                        );
                    } else {
                        let dst = &mut output.values[output.layout.range(member_job.slots[low])];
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
    let lo = word as u32;
    if lo != 0 {
        let lo0 = lo & 0xffff;
        if lo0 != 0 {
            positions[0][(lo0 & 15) as usize] += weight;
            positions[1][((lo0 >> 4) & 15) as usize] += weight;
            positions[2][((lo0 >> 8) & 15) as usize] += weight;
            positions[3][((lo0 >> 12) & 15) as usize] += weight;
        }
        let lo1 = lo >> 16;
        if lo1 != 0 {
            positions[4][(lo1 & 15) as usize] += weight;
            positions[5][((lo1 >> 4) & 15) as usize] += weight;
            positions[6][((lo1 >> 8) & 15) as usize] += weight;
            positions[7][((lo1 >> 12) & 15) as usize] += weight;
        }
    }
    let hi = (word >> 32) as u32;
    if hi != 0 {
        let hi0 = hi & 0xffff;
        if hi0 != 0 {
            positions[8][(hi0 & 15) as usize] += weight;
            positions[9][((hi0 >> 4) & 15) as usize] += weight;
            positions[10][((hi0 >> 8) & 15) as usize] += weight;
            positions[11][((hi0 >> 12) & 15) as usize] += weight;
        }
        let hi1 = hi >> 16;
        if hi1 != 0 {
            positions[12][(hi1 & 15) as usize] += weight;
            positions[13][((hi1 >> 4) & 15) as usize] += weight;
            positions[14][((hi1 >> 8) & 15) as usize] += weight;
            positions[15][((hi1 >> 12) & 15) as usize] += weight;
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

fn word_sums(
    words: &[u64],
    stride: usize,
    weights: &[F128],
    scratch: &mut [[F128; 16]; 16],
) -> [F128; WORD_LEN] {
    let count = words.len().div_ceil(stride);
    if count < SHORT_WORD_ROWS {
        let mut sums = [F128::zero(); WORD_LEN];
        if stride == 1 {
            for (&word, &weight) in words.iter().zip(weights) {
                let mut word = word;
                while word != 0 {
                    sums[word.trailing_zeros() as usize] += weight;
                    word &= word - 1;
                }
            }
        } else {
            for (&word, &weight) in words.iter().step_by(stride).zip(weights) {
                let mut word = word;
                while word != 0 {
                    sums[word.trailing_zeros() as usize] += weight;
                    word &= word - 1;
                }
            }
        }
        return sums;
    }
    scratch.fill([F128::zero(); 16]);
    if stride == 1 {
        for (&word, &weight) in words.iter().zip(weights) {
            accumulate_nibble_word(scratch, word, weight);
        }
    } else {
        for (&word, &weight) in words.iter().step_by(stride).zip(weights) {
            accumulate_nibble_word(scratch, word, weight);
        }
    }
    collapse_nibble_word(scratch)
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
