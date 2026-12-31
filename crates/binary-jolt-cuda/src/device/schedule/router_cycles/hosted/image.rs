//! The hosted producer's device image, kept as runs of host data until the
//! pinned upload slots take them. A T26 M batch describes about a gigabyte of
//! record weights, so nothing here copies them.

mod ports;

use std::borrow::Cow;

use binary_jolt_arith::{BytecodeRow, Variant, SHEET_COLUMNS};
use binary_jolt_kernels::router::cycle::{CycleColumnStorage, SparseCycleColumn};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::bitz::bridge::sources::{
    CycleColumnSpec, Fetched, NativeKind, NativeRead, PushedRead,
};
use binary_jolt_prover::stages::hosted::device::{CycleOutputSpec, CycleWeightOpening};
use binary_jolt_prover::stages::link::ports::PortRecord;
use binary_jolt_verifier::bitz::bridge::claims::SourceGather;
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::bitz::bridge::weights::{OmegaTensor, TableBits};
use jolt_field::{One, Zero, F128};
use rayon::prelude::*;

use super::{equality, packed, shape_error, HostedCyclesCapacity, LinkSource, MAX_WORDS};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext, RankMaps};

// Descriptors are consumed by router_cycles/hosted.cuh.
pub(super) const LIFT: u32 = 1 << 8;
pub(super) const EMBED: u32 = 1 << 9;
const BUCKETED: u32 = 1 << 10;
const BUCKET_CYCLES: usize = 1 << 8;
pub(super) const WORD: u32 = 1;
const BIT: u32 = 2;
const AFFINE: u32 = 3;
pub(super) const FETCHED: u32 = 4;
const POSITION: u32 = 5;
const ONE_HOT: u32 = 6;
pub(super) const SPARSE_WORD: u32 = 7;
const WEIGHTED: u32 = 8;
const SOURCE_ENDPOINT: u32 = 9;
const DENSE_WEIGHT: u32 = 10;
const UNIT_WEIGHTS: u32 = 11;
const ZERO: u32 = 14;
const WEIGHT_ENDPOINT: u32 = 15;
const STRADDLE_CODE: u32 = 16;
const STRADDLE_ADDRESS: u32 = 17;
const CONST_ONE: u32 = 18;
const PROJECTED: u32 = 20;
const PROJECTED_GATHER: u32 = 21;
const SOLE_GATHER: u32 = 22;

const OFFSET26_LIMIT: usize = 1 << 26;

/// Fields the image reserves in front for [`Image::finish`].
const META_FIELDS: usize = 3;
/// Cycle indices per field.
const LANES: usize = 4;
/// Fields one host thread writes at a time.
const FILL: usize = 1 << 13;

fn bucket_count(cycles: usize, count: usize) -> usize {
    let buckets = cycles.div_ceil(BUCKET_CYCLES);
    if buckets < 2 || count < LANES * buckets {
        0
    } else {
        buckets
    }
}

pub(super) fn bucket_fields(cycles: usize, count: usize) -> usize {
    let buckets = bucket_count(cycles, count);
    if buckets == 0 {
        0
    } else {
        (buckets + 1).div_ceil(LANES)
    }
}

fn buckets(buckets: usize, lower: impl Fn(usize) -> usize + Sync) -> Vec<F128> {
    if buckets == 0 {
        return Vec::new();
    }
    (0..(buckets + 1).div_ceil(LANES))
        .into_par_iter()
        .map(|field| {
            let mut packed = 0_u128;
            for lane in 0..LANES {
                let bucket = (field * LANES + lane).min(buckets);
                packed |= (lower(bucket * BUCKET_CYCLES) as u128) << (32 * lane);
            }
            F128::from_raw(packed)
        })
        .collect()
}

pub(super) fn zero_descriptor() -> F128 {
    descriptor(ZERO, 0, 0)
}

pub(super) fn source_endpoint(slot: usize, columns: usize) -> Result<F128, ScheduleError> {
    Ok(descriptor(
        SOURCE_ENDPOINT,
        endpoint(slot, columns, false)?,
        0,
    ))
}

fn descriptor(kind: u32, param: u32, data: u64) -> F128 {
    packed(u64::from(kind) | (u64::from(param) << 32), data)
}

fn endpoint(column: usize, columns: usize, weight: bool) -> Result<u32, ScheduleError> {
    if column >= columns {
        return Err(shape_error());
    }
    narrow(column)?
        .checked_mul(2)
        .and_then(|base| base.checked_add(u32::from(weight)))
        .ok_or_else(shape_error)
}

fn narrow(value: usize) -> Result<u32, ScheduleError> {
    u32::try_from(value).map_err(|_| shape_error())
}

/// Host data for consecutive fields.
#[derive(Debug)]
enum Source<'a> {
    Fields(Cow<'a, [F128]>),
    /// One cycle and word to a field.
    Entries(&'a [(usize, u64)]),
    /// [`LANES`] cycles to a field; zeros fill the last one.
    Cycles(CycleList<'a, usize>),
    Straddles(&'a [PortRecord]),
    Indices(CycleList<'a, u32>),
}

impl Source<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Fields(fields) => fields.len(),
            Self::Entries(entries) => entries.len(),
            Self::Straddles(records) => records.len().div_ceil(LANES),
            Self::Cycles(list) => list.len.div_ceil(LANES),
            Self::Indices(list) => list.len.div_ceil(LANES),
        }
    }

    /// Writes fields `at..at + out.len()`, which lie inside the source.
    fn write(&self, at: usize, out: &mut [F128]) {
        let range = at..at + out.len();
        match self {
            Self::Fields(fields) => out.copy_from_slice(&fields[range]),
            Self::Entries(entries) => {
                for (field, &(cycle, word)) in out.iter_mut().zip(&entries[range]) {
                    *field = packed(cycle as u64, word);
                }
            }
            Self::Straddles(records) => {
                for (field, rows) in out.iter_mut().zip(records[at * LANES..].chunks(LANES)) {
                    let mut packed = 0u128;
                    for (lane, row) in rows.iter().enumerate() {
                        packed |= (row.cycle as u128) << (32 * lane);
                    }
                    *field = F128::from_raw(packed);
                }
            }
            Self::Cycles(list) => list.write(at, out, |cycle| cycle as u32),
            Self::Indices(list) => list.write(at, out, |cycle| cycle),
        }
    }
}

pub(super) fn fetched(row: &BytecodeRow) -> F128 {
    let branch = row
        .variant
        .is_some_and(|variant| variant.branch().is_some());
    let advice = row.variant == Some(Variant::ADVICE);
    packed(row.imm, u64::from(branch) | (u64::from(advice) << 1))
}

/// The concatenation of nonempty cycle slices, each with its first position.
#[derive(Debug)]
struct CycleList<'a, T> {
    slices: Vec<(usize, &'a [T])>,
    len: usize,
}

impl<'a, T: Copy> CycleList<'a, T> {
    fn new(slices: impl Iterator<Item = &'a [T]>) -> Self {
        let mut len = 0;
        let slices = slices
            .filter(|slice| !slice.is_empty())
            .map(|slice| {
                let start = len;
                len += slice.len();
                (start, slice)
            })
            .collect();
        Self { slices, len }
    }

    fn write(&self, at: usize, out: &mut [F128], index: impl Fn(T) -> u32) {
        let first = at * LANES;
        let slice = self
            .slices
            .partition_point(|(start, slice)| start + slice.len() <= first);
        let mut slices = self.slices[slice..].iter();
        let mut cycles = slices
            .next()
            .map_or(&[][..], |&(start, xs)| &xs[first - start..]);
        for field in out {
            if let Some((lanes, rest)) = cycles.split_first_chunk::<LANES>() {
                let [a, b, c, d] = lanes.map(&index).map(u128::from);
                *field = F128::from_raw(a | (b << 32) | (c << 64) | (d << 96));
                cycles = rest;
                continue;
            }
            // A field can straddle several short segments. Only the last field pads with zeroes.
            let mut raw = 0;
            for lane in 0..LANES {
                if cycles.is_empty() {
                    let Some(&(_, next)) = slices.next() else {
                        break;
                    };
                    cycles = next;
                }
                raw |= u128::from(index(cycles[0])) << (32 * lane);
                cycles = &cycles[1..];
            }
            *field = F128::from_raw(raw);
        }
    }
}

impl CycleList<'_, u32> {
    fn lower(&self, cycle: usize) -> usize {
        let part = self
            .slices
            .partition_point(|(_, slice)| (slice[slice.len() - 1] as usize) < cycle);
        self.slices.get(part).map_or(self.len, |(start, slice)| {
            start + slice.partition_point(|&index| (index as usize) < cycle)
        })
    }

    fn same(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let mut pairs = self.slices.iter().zip(&other.slices);
        if self.slices.len() == other.slices.len()
            && pairs.clone().all(|((left, _), (right, _))| left == right)
        {
            if pairs
                .clone()
                .all(|((_, left), (_, right))| std::ptr::eq(*left, *right))
            {
                return true;
            }
            if self.len <= LANES * FILL {
                return pairs.all(|((_, left), (_, right))| left == right);
            }
            pairs.clone().all(|((_, left), (_, right))| {
                left.first() == right.first() && left.last() == right.last()
            }) && self
                .slices
                .par_iter()
                .zip(&other.slices)
                .all(|((_, left), (_, right))| std::ptr::eq(*left, *right) || left == right)
        } else {
            self.slices
                .iter()
                .flat_map(|(_, slice)| slice.iter())
                .eq(other.slices.iter().flat_map(|(_, slice)| slice.iter()))
        }
    }
}

#[derive(Debug)]
struct Run<'a> {
    start: usize,
    source: Source<'a>,
}

impl Run<'_> {
    fn end(&self) -> usize {
        self.start + self.source.len()
    }
}

/// Pushed reads over one cycle map whose spans cover the same records.
struct SharedCycles<'a> {
    cycles: &'a [usize],
    spans: Vec<(usize, usize)>,
    /// The packed cycles' first field.
    at: u32,
}

struct BitFoldEntry {
    ptr: usize,
    len: usize,
    bits: TableBits,
    values: Vec<F128>,
}

struct StoredBitFold {
    values: Vec<F128>,
    at: u32,
}

struct StoredSplitEq {
    point: Vec<F128>,
    at: u32,
}

struct TermDraft {
    start: u32,
    len: u32,
    folded_packed: u32,
    eq_packed: u32,
    coeff: F128,
}

pub(super) struct CompiledGather {
    alpha: F128,
    col_idx: Option<usize>,
    drafts: Vec<TermDraft>,
}

impl CompiledGather {
    pub(super) fn column(&self) -> Option<usize> {
        self.col_idx
            .filter(|_| !self.alpha.is_zero() && !self.drafts.is_empty())
    }
}

#[derive(Clone, Copy)]
pub(super) enum CycleMap<'a> {
    Shared(&'a [usize]),
    Integer(usize),
    Crossing(usize, usize),
    Straddle(&'a [PortRecord]),
}

impl CycleMap<'_> {
    fn window(self, tensor: &OmegaTensor) -> Option<(usize, usize)> {
        match self {
            Self::Integer(n) | Self::Crossing(_, n) => active_window(tensor, n),
            Self::Shared(cycles) => active_window(tensor, cycles.len()),
            Self::Straddle(records) => {
                // Each reservation pads its own tile. Keep the original rank for equality.
                let (start, end) = active_window(tensor, records.len())?;
                let live = records[start..end].partition_point(|record| record.flavour.is_some());
                (live != 0).then_some((start, start + live))
            }
        }
    }
}

fn active_window(tensor: &OmegaTensor, live: usize) -> Option<(usize, usize)> {
    if tensor.coefficient.is_zero() {
        return None;
    }
    let start = tensor.start();
    let len = window_len(tensor, live);
    (len > 0).then_some((start, start + len))
}

fn window_len(tensor: &OmegaTensor, live: usize) -> usize {
    let avail = live.saturating_sub(tensor.start());
    u32::try_from(tensor.local_log())
        .ok()
        .and_then(|log| 1usize.checked_shl(log))
        .map_or(avail, |width| width.min(avail))
}

fn effective_high_bits(len: usize, low_log: usize) -> usize {
    ((len - 1) >> low_log).bit_width() as usize
}

fn split_eq_low_bits(bits: usize) -> usize {
    if bits <= 2 {
        0
    } else {
        bits / 2
    }
}

impl HostedCyclesCapacity {
    /// One alpha per gather and two fields per term, plus folded low weights
    /// and split equality tables. Budget before interning or dropping zero terms.
    pub(crate) fn projected_fields(gathers: &[SourceGather], live: usize) -> usize {
        gathers.len()
            + gathers
                .iter()
                .flat_map(|gather| gather.omega.table_tensors())
                .map(|tensor| {
                    let len = window_len(tensor, live);
                    if len == 0 {
                        return 0;
                    }
                    let high = effective_high_bits(len, tensor.low_log());
                    let split = split_eq_low_bits(high);
                    let equality = match (high, split) {
                        (0, _) => 0,
                        (_, 0) => 1 << high,
                        _ => (1 << split) + (1 << (high - split)),
                    };
                    2 + len.min(tensor.low_records()) + equality
                })
                .sum::<usize>()
    }
}

fn tail_factor(point: &[F128], eff_bits: usize) -> Result<F128, ScheduleError> {
    let tail = point.get(eff_bits..).ok_or_else(shape_error)?;
    Ok(tail
        .iter()
        .fold(F128::one(), |acc, &r| acc * (F128::one() + r)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RankSource {
    Integer,
    Crossing(usize),
    Calls(usize),
}

/// An image under construction; [`Self::finish`] writes its first fields.
pub(super) struct Builder<'a> {
    runs: Vec<Run<'a>>,
    shared: Vec<SharedCycles<'a>>,
    maps: Vec<(RankSource, usize, usize)>,
    bit_folds: Vec<BitFoldEntry>,
    stored_folds: Vec<StoredBitFold>,
    stored_eqs: Vec<StoredSplitEq>,
    pub(super) cycles: usize,
    len: usize,
    bytecode_rows: usize,
    pub(super) words: usize,
    pub(super) sheets: usize,
}

impl<'a> Builder<'a> {
    pub(super) fn new(cycles: usize, lift: Vec<F128>, bytecode_rows: usize) -> Self {
        let mut image = Self {
            runs: Vec::new(),
            shared: Vec::new(),
            maps: Vec::new(),
            bit_folds: Vec::new(),
            stored_folds: Vec::new(),
            stored_eqs: Vec::new(),
            cycles,
            len: META_FIELDS,
            bytecode_rows,
            words: 0,
            sheets: 0,
        };
        let _ = image.push(Source::Fields(lift.into()));
        image
    }

    /// Appends `source` and returns its first field.
    fn push(&mut self, source: Source<'a>) -> usize {
        let start = self.len;
        let len = source.len();
        if len != 0 {
            self.runs.push(Run { start, source });
            self.len += len;
        }
        start
    }

    fn word(&mut self, word: usize) -> Result<u32, ScheduleError> {
        if word >= MAX_WORDS {
            return Err(shape_error());
        }
        self.words = self.words.max(word + 1);
        narrow(word)
    }

    fn bit(&mut self, col: usize) -> Result<u32, ScheduleError> {
        self.sheets = self.sheets.max(col / SHEET_COLUMNS + 1);
        narrow(col)
    }

    fn native(&mut self, kind: NativeKind, flags: u32) -> Result<F128, ScheduleError> {
        let desc = match kind {
            NativeKind::Word(word) => descriptor(WORD | flags, self.word(word)?, 0),
            NativeKind::Read(NativeRead::Inc) => {
                descriptor(WORD | flags, self.word(TraceLayout::inc_word())?, 0)
            }
            NativeKind::Read(NativeRead::Bit(col)) => descriptor(BIT | flags, self.bit(col)?, 0),
            NativeKind::Affine(affine) => {
                let word = self.word(affine.native_word())?;
                let read = match affine.relation().reads()[0] {
                    Read::Inc => u64::from(self.word(TraceLayout::inc_word())?) << 1,
                    Read::Column(col) => (u64::from(self.bit(col)?) << 1) | 1,
                };
                descriptor(AFFINE | flags, word, read)
            }
            NativeKind::Fetched(field) => {
                let field = match field {
                    Fetched::Imm => 0,
                    Fetched::Branch => 1,
                    Fetched::Advice => 2,
                };
                descriptor(FETCHED | flags, field, 0)
            }
            NativeKind::Position { chunk, one_hot } => descriptor(
                if one_hot { ONE_HOT } else { POSITION } | flags,
                self.bit(usize::from(chunk.start()))?,
                chunk.indicators() as u64,
            ),
        };
        Ok(desc)
    }

    pub(super) fn projection(
        &mut self,
        view: CycleColumnSpec<'a>,
        flags: u32,
    ) -> Result<Option<F128>, ScheduleError> {
        match view {
            CycleColumnSpec::Native { cycles, kind } if cycles == self.cycles => {
                self.native(kind, flags).map(Some)
            }
            CycleColumnSpec::Sparse { cycles, entries } if cycles == self.cycles => {
                let increasing = entries.par_windows(2).all(|pair| pair[0].0 < pair[1].0);
                if !increasing || entries.last().is_some_and(|&(cycle, _)| cycle >= cycles) {
                    return Err(shape_error());
                }
                let len = narrow(entries.len())?;
                let start = self.push(Source::Entries(entries)) as u64;
                let buckets = buckets(bucket_count(cycles, entries.len()), |start| {
                    entries.partition_point(|&(index, _)| index < start)
                });
                let layout = if buckets.is_empty() { 0 } else { BUCKETED };
                let _ = self.push(Source::Fields(buckets.into()));
                Ok(Some(descriptor(SPARSE_WORD | flags | layout, len, start)))
            }
            CycleColumnSpec::Dense(values) if values.len() == self.cycles => Ok(None),
            CycleColumnSpec::Native { .. }
            | CycleColumnSpec::Sparse { .. }
            | CycleColumnSpec::Dense(_) => Err(shape_error()),
        }
    }

    fn sorted_indices(&mut self, indices: CycleList<'a, u32>) -> Result<(u32, u32), ScheduleError> {
        let count = bucket_count(self.cycles, indices.len);
        let layout = if count == 0 { 0 } else { BUCKETED };
        for run in &self.runs {
            if let Source::Indices(previous) = &run.source {
                if previous.same(&indices) {
                    return Ok((narrow(run.start)?, layout));
                }
            }
        }
        let buckets = buckets(count, |start| indices.lower(start));
        let start = narrow(self.push(Source::Indices(indices)))?;
        let _ = self.push(Source::Fields(buckets.into()));
        Ok((start, layout))
    }

    /// The descriptor of `len` weights, from their cycles' and values' first fields.
    fn weighted(
        len: usize,
        cycles: u32,
        values: usize,
        layout: u32,
    ) -> Result<F128, ScheduleError> {
        let values = narrow(values)?;
        let data = u64::from(cycles) | (u64::from(values) << 32);
        Ok(descriptor(WEIGHTED | layout, narrow(len)?, data))
    }

    pub(super) fn weights(
        &mut self,
        weights: &'a SparseCycleColumn,
    ) -> Result<F128, ScheduleError> {
        // The column's constructor keeps its cycles below this domain.
        if weights.domain_len() != self.cycles {
            return Err(shape_error());
        }
        match weights.storage() {
            CycleColumnStorage::Sparse(support) => {
                let indices = CycleList::new(support.segments().map(|(indices, _)| indices));
                let len = indices.len;
                let _ = narrow(len)?;
                let (cycles, layout) = self.sorted_indices(indices)?;
                let values = self.len;
                for (_, fields) in support.segments() {
                    let _ = self.push(Source::Fields(fields.into()));
                }
                Self::weighted(len, cycles, values, layout)
            }
            CycleColumnStorage::Dense(values) => {
                let start = self.push(Source::Fields(values.into()));
                Ok(descriptor(DENSE_WEIGHT, 0, start as u64))
            }
        }
    }

    /// The first field of `spans` (first record and count) of a cycle map,
    /// packed once for every read that names them.
    pub(super) fn pushed_cycles(
        &mut self,
        cycles: &'a [usize],
        spans: Vec<(usize, usize)>,
    ) -> Result<u32, ScheduleError> {
        if let Some(shared) = self
            .shared
            .iter()
            .find(|shared| std::ptr::eq(shared.cycles, cycles) && shared.spans == spans)
        {
            return Ok(shared.at);
        }
        let slices = spans
            .iter()
            .map(|&(start, len)| cycles.get(start..)?.get(..len))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(shape_error)?;
        let domain = self.cycles;
        let outside = |slice: &&[usize]| {
            slice
                .par_chunks(FILL)
                .any(|chunk| chunk.iter().any(|&cycle| cycle >= domain))
        };
        if slices.iter().any(outside) {
            return Err(shape_error());
        }
        let list = CycleList::new(slices.into_iter());
        let at = narrow(self.push(Source::Cycles(list)))?;
        self.shared.push(SharedCycles { cycles, spans, at });
        Ok(at)
    }

    pub(super) fn pushed(&mut self, read: &'a PushedRead) -> Result<F128, ScheduleError> {
        let spans: Vec<_> = read
            .spans()
            .map(|(start, weights)| (start, weights.len()))
            .collect();
        let len = spans.iter().map(|&(_, len)| len).sum();
        let cycles = self.pushed_cycles(read.cycles(), spans)?;
        let values = self.len;
        for (_, weights) in read.spans() {
            let _ = self.push(Source::Fields(weights.into()));
        }
        Self::weighted(len, cycles, values, 0)
    }

    pub(super) fn integer_cycles(&mut self, live: usize) -> Result<u32, ScheduleError> {
        self.reserve_map(RankSource::Integer, live)
    }

    pub(super) fn reserve_map(
        &mut self,
        source: RankSource,
        live: usize,
    ) -> Result<u32, ScheduleError> {
        if self.maps.iter().any(|&(kind, _, _)| kind == source)
            || live == 0
            || live
                > if matches!(source, RankSource::Calls(_)) {
                    2 * self.cycles.next_multiple_of(LANES)
                } else {
                    self.cycles
                }
        {
            return Err(shape_error());
        }
        let at = self.len;
        self.maps.push((source, at, live));
        self.len = at
            .checked_add(live.div_ceil(LANES))
            .ok_or_else(shape_error)?;
        narrow(at)
    }

    pub(super) fn integer_coverage(at: u32, live: usize) -> Result<F128, ScheduleError> {
        Ok(descriptor(UNIT_WEIGHTS, narrow(live)?, u64::from(at)))
    }

    pub(super) fn unit_weights(&mut self, cycles: &'a [usize]) -> Result<F128, ScheduleError> {
        let len = cycles.len();
        let at = self.pushed_cycles(cycles, vec![(0, len)])?;
        Ok(descriptor(UNIT_WEIGHTS, narrow(len)?, u64::from(at)))
    }

    pub(super) fn projected_weight(
        &mut self,
        sparse_descs: Vec<F128>,
    ) -> Result<F128, ScheduleError> {
        let count = narrow(sparse_descs.len())?;
        let off = if sparse_descs.is_empty() {
            0
        } else {
            self.push(Source::Fields(sparse_descs.into())) as u64
        };
        Ok(descriptor(PROJECTED, count, off))
    }

    fn push_offset26(&mut self, source: Source<'a>) -> Result<u32, ScheduleError> {
        let start = self.push(source);
        if start >= OFFSET26_LIMIT {
            return Err(shape_error());
        }
        Ok(start as u32)
    }

    fn fold_tensor(
        &mut self,
        tensor: &OmegaTensor,
        r_bit: &[F128],
    ) -> Result<Vec<F128>, ScheduleError> {
        let table = tensor.table();
        let ptr = table.as_ptr().addr();
        let len = table.len();
        let bits = tensor.bits();
        if let Some(entry) = self
            .bit_folds
            .iter()
            .find(|e| e.ptr == ptr && e.len == len && e.bits == bits)
        {
            return Ok(entry.values.clone());
        }
        let mut unscaled = tensor.clone();
        unscaled.coefficient = F128::one();
        let values = unscaled.fold_bits(r_bit).map_err(|_| shape_error())?;
        self.bit_folds.push(BitFoldEntry {
            ptr,
            len,
            bits,
            values: values.clone(),
        });
        Ok(values)
    }

    fn intern_folded(&mut self, slice: &[F128]) -> Result<u32, ScheduleError> {
        if let Some(entry) = self
            .stored_folds
            .iter()
            .find(|e| e.values.as_slice() == slice)
        {
            return Ok(entry.at);
        }
        let values = slice.to_vec();
        let at = self.push_offset26(Source::Fields(values.clone().into()))?;
        self.stored_folds.push(StoredBitFold { values, at });
        Ok(at)
    }

    fn intern_split_eq(&mut self, point: &[F128]) -> Result<(u32, u32), ScheduleError> {
        let eff_bits = point.len();
        if eff_bits == 0 || eff_bits > 30 {
            return Err(shape_error());
        }
        let lo_bits = split_eq_low_bits(eff_bits);
        if let Some(entry) = self.stored_eqs.iter().find(|e| e.point.as_slice() == point) {
            return Ok((entry.at, lo_bits as u32));
        }
        let table = if lo_bits == 0 {
            equality(point)
        } else {
            let mut split = equality(&point[..lo_bits]);
            split.extend(equality(&point[lo_bits..]));
            split
        };
        let at = self.push_offset26(Source::Fields(table.into()))?;
        self.stored_eqs.push(StoredSplitEq {
            point: point.to_vec(),
            at,
        });
        Ok((at, lo_bits as u32))
    }

    pub(super) fn cycle_map(&mut self, map: CycleMap<'a>) -> Result<u32, ScheduleError> {
        match map {
            CycleMap::Integer(n) => self.integer_cycles(n),
            CycleMap::Crossing(slot, n) => self.reserve_map(RankSource::Crossing(slot), n),
            CycleMap::Shared(cycles) => self.pushed_cycles(cycles, vec![(0, cycles.len())]),
            CycleMap::Straddle(records) => {
                if records.par_iter().any(|record| record.cycle >= self.cycles) {
                    return Err(shape_error());
                }
                narrow(self.push(Source::Straddles(records)))
            }
        }
    }

    pub(super) fn compile_projected_gather(
        &mut self,
        gather: &SourceGather,
        alpha: F128,
        r_bit: &[F128],
        map: CycleMap<'a>,
        col_idx: Option<usize>,
    ) -> Result<CompiledGather, ScheduleError> {
        let mut drafts: Vec<TermDraft> = Vec::new();
        for tensor in gather.omega.table_tensors() {
            let Some((start, end)) = map.window(tensor) else {
                continue;
            };
            let len = end - start;
            let low_log = tensor.low_log();
            let eff_bits = effective_high_bits(len, low_log);
            let mut coeff = tensor.coefficient * tail_factor(tensor.point(), eff_bits)?;
            if coeff.is_zero() {
                continue;
            }
            if low_log >= 32 {
                return Err(shape_error());
            }
            let folded = self.fold_tensor(tensor, r_bit)?;
            let used_low = len.min(1usize << low_log);
            let active_folded = &folded[..used_low];
            let folded_packed = if active_folded.iter().all(|&v| v == active_folded[0]) {
                coeff *= active_folded[0];
                if coeff.is_zero() {
                    continue;
                }
                if eff_bits == 0 {
                    0u32
                } else {
                    (low_log as u32) << 26
                }
            } else {
                let off = self.intern_folded(active_folded)?;
                off | ((low_log as u32) << 26) | (1u32 << 31)
            };
            let eq_packed = if eff_bits == 0 {
                0u32
            } else {
                let point = tensor.point().get(..eff_bits).ok_or_else(shape_error)?;
                let (off, lo_bits) = self.intern_split_eq(point)?;
                off | (lo_bits << 26) | (1u32 << 31)
            };
            let start_u32 = narrow(start)?;
            let len_u32 = narrow(len)?;
            if let Some(existing) = drafts.iter_mut().find(|d| {
                d.start == start_u32
                    && d.len == len_u32
                    && d.folded_packed == folded_packed
                    && d.eq_packed == eq_packed
            }) {
                existing.coeff += coeff;
            } else {
                drafts.push(TermDraft {
                    start: start_u32,
                    len: len_u32,
                    folded_packed,
                    eq_packed,
                    coeff,
                });
            }
        }
        drafts.retain(|d| !d.coeff.is_zero());
        Ok(CompiledGather {
            alpha,
            col_idx,
            drafts,
        })
    }

    pub(super) fn finish_projected_gather(
        &mut self,
        compiled: CompiledGather,
        cycles_off: u32,
        sole: bool,
    ) -> Result<F128, ScheduleError> {
        if compiled.drafts.is_empty() {
            return Ok(zero_descriptor());
        }
        let terms_count = compiled.drafts.len();
        if terms_count >= (1 << 24) {
            return Err(shape_error());
        }
        let mut fields = Vec::with_capacity(1 + 2 * terms_count);
        fields.push(compiled.alpha);
        for draft in compiled.drafts {
            fields.push(packed(
                u64::from(draft.start) | (u64::from(draft.len) << 32),
                u64::from(draft.folded_packed) | (u64::from(draft.eq_packed) << 32),
            ));
            fields.push(draft.coeff);
        }
        let alpha_off = self.push(Source::Fields(fields.into()));
        let terms_off = narrow(alpha_off + 1)?;
        let col = match compiled.col_idx {
            Some(c) if !compiled.alpha.is_zero() => narrow(c)?,
            _ => u32::MAX,
        };
        let lo = u64::from(if sole { SOLE_GATHER } else { PROJECTED_GATHER })
            | ((terms_count as u64) << 8)
            | (u64::from(cycles_off) << 32);
        let hi = u64::from(terms_off) | (u64::from(col) << 32);
        Ok(packed(lo, hi))
    }

    pub(super) fn weight_endpoint(
        &mut self,
        opening: CycleWeightOpening,
        columns: usize,
    ) -> Result<F128, ScheduleError> {
        let slot = endpoint(opening.column, columns, true)?;
        let scale = self.push(Source::Fields(vec![opening.inverse].into()));
        Ok(descriptor(WEIGHT_ENDPOINT, slot, scale as u64))
    }

    pub(super) fn endpoints(
        &mut self,
        out: &CycleOutputSpec<'a>,
        reads: &[Option<F128>],
        descriptors: &mut Vec<Option<F128>>,
        columns: usize,
    ) -> Result<Option<F128>, ScheduleError> {
        if !out.weight_openings.is_empty() && out.weight_openings.len() != out.pushed_reads.len() {
            return Err(shape_error());
        }
        for (i, read) in out.pushed_reads.iter().enumerate() {
            let opening = out.weight_openings.get(i).copied().flatten();
            let entry = match opening {
                Some(opening) if read.spans().any(|(_, weights)| !weights.is_empty()) => {
                    self.weight_endpoint(opening, columns)?
                }
                _ => self.pushed(read)?,
            };
            descriptors.push(Some(entry));
        }
        descriptors.extend_from_slice(reads);
        for &slot in out.scalar_slots {
            descriptors.push(Some(descriptor(
                SOURCE_ENDPOINT,
                endpoint(slot, columns, false)?,
                0,
            )));
        }
        for coverage in out.coverage {
            descriptors.push(Some(self.pushed(coverage)?));
        }
        out.cached_coverage_cycles
            .map(|cycles| self.unit_weights(cycles))
            .transpose()
    }

    /// Appends the projection and endpoint descriptors and the fields that locate them.
    pub(super) fn finish(
        mut self,
        projections: Vec<F128>,
        mut endpoints: Vec<F128>,
        wire_fields: usize,
    ) -> Image<'a> {
        // A read of a source already folded by this member needs no terminal trace scan.
        for entry in &mut endpoints {
            if matches!(
                entry.to_raw() as u32 & 255,
                WORD | BIT | AFFINE | FETCHED | POSITION | ONE_HOT
            ) {
                if let Some(slot) = projections
                    .iter()
                    .step_by(2)
                    .position(|source| source == entry)
                {
                    *entry = descriptor(SOURCE_ENDPOINT, (slot * 2) as u32, 0);
                }
            }
        }
        let mut table = |fields: Vec<F128>| {
            let count = fields.len() as u64;
            packed(self.push(Source::Fields(fields.into())) as u64, count)
        };
        let meta = vec![
            table(projections),
            table(endpoints),
            packed(wire_fields as u64, self.bytecode_rows as u64),
        ];
        self.runs.insert(
            0,
            Run {
                start: 0,
                source: Source::Fields(meta.into()),
            },
        );
        Image {
            link_sources: Vec::new(),
            runs: self.runs,
            maps: self.maps,
            len: self.len,
        }
    }
}

/// The fields of one program's input table.
#[derive(Debug)]
pub(super) struct Image<'a> {
    pub(super) link_sources: Vec<(Option<LinkSource>, u32)>,
    /// Host runs cover the image except the resident cycle interval.
    maps: Vec<(RankSource, usize, usize)>,
    runs: Vec<Run<'a>>,
    len: usize,
}

impl Image<'_> {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn upload(
        &self,
        ctx: &ProofContext,
        input: &DeviceTable<F128>,
        maps: &RankMaps,
    ) -> Result<(), ScheduleError> {
        let fill = |first, fields: &mut [F128]| self.fill(first, fields);
        if self.maps.is_empty() {
            return ctx.stage_with(input, self.len(), fill);
        }
        let mut spans = Vec::with_capacity(self.maps.len());
        for &(source, start, live) in &self.maps {
            let cycles = match source {
                RankSource::Calls(slot) => maps.crossing_calls.get(slot).and_then(Option::as_ref),
                RankSource::Integer => maps.integer.as_ref(),
                RankSource::Crossing(slot) => maps.crossings.get(slot).and_then(Option::as_ref),
            }
            .filter(|t| t.len() == live)
            .ok_or_else(shape_error)?;
            spans.push((start, cycles));
        }
        ctx.stage_with_indices(input, &spans, fill)
    }

    /// Writes fields `first..first + out.len()` on the host's threads.
    pub(super) fn fill(&self, first: usize, out: &mut [F128]) -> Result<(), ScheduleError> {
        if first
            .checked_add(out.len())
            .is_none_or(|end| end > self.len)
        {
            return Err(shape_error());
        }
        if self
            .maps
            .iter()
            .any(|&(_, at, live)| first < at + live.div_ceil(LANES) && first + out.len() > at)
        {
            return Err(shape_error());
        }
        out.par_chunks_mut(FILL)
            .enumerate()
            .for_each(|(chunk, out)| self.write(first + chunk * FILL, out));
        Ok(())
    }

    fn write(&self, mut at: usize, mut out: &mut [F128]) {
        let first = self.runs.partition_point(|run| run.end() <= at);
        for run in &self.runs[first..] {
            let (fields, rest) = out.split_at_mut(out.len().min(run.end() - at));
            run.source.write(at - run.start, fields);
            at += fields.len();
            out = rest;
            if out.is_empty() {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use binary_jolt_verifier::bitz::bridge::claims::SourceId;
    use binary_jolt_verifier::bitz::bridge::weights::{Omega, WORD_BITS};

    use super::*;

    // keep: (b) Native gathers must fit the plan across partial low rows and equality splits.
    #[test]
    fn projected_gathers_fit_live_prefixes() -> Result<(), Box<dyn Error>> {
        let tensor = OmegaTensor::new(
            0,
            vec![F128::from_raw(3); 8],
            TableBits::Word,
            (1..=(4_u128 << WORD_BITS)).map(F128::from_raw).collect(),
        )?;
        let gathers = [SourceGather {
            source: SourceId::Rs1Value,
            omega: Omega::tensors(vec![tensor])?,
            value: F128::zero(),
        }];
        for live in [1, 3, 4, 5, 11, 17, 257, 1023, 1024] {
            let mut image = Builder::new(1024, Vec::new(), 0);
            let map = CycleMap::Integer(live);
            let at = image.cycle_map(map)?;
            let budget = image.len + HostedCyclesCapacity::projected_fields(&gathers, live);
            for gather in &gathers {
                let compiled = image.compile_projected_gather(
                    gather,
                    F128::one(),
                    &[F128::zero(); WORD_BITS],
                    map,
                    Some(0),
                )?;
                let _ = image.finish_projected_gather(compiled, at, true)?;
            }
            assert!(image.len <= budget, "live prefix {live}");
        }
        Ok(())
    }

    // keep: (d) The resident rank map must occupy the same fields as the packed CPU image.
    #[test]
    fn resident_integer_interval_matches_host_cycle_image() -> Result<(), ScheduleError> {
        let cycles = [7, 1, 11, 4, 8];
        let mut host = Builder::new(16, vec![F128::one()], 0);
        let expected = host.unit_weights(&cycles)?;
        let reference = host.finish(vec![F128::one()], vec![expected], 1);
        let mut fields = vec![F128::zero(); reference.len()];
        reference.fill(0, &mut fields)?;

        let mut device = Builder::new(16, vec![F128::one()], 0);
        assert!(device.integer_cycles(0).is_err());
        assert!(device.integer_cycles(17).is_err());
        let at = device.integer_cycles(cycles.len())?;
        assert!(device.integer_cycles(cycles.len()).is_err());
        let unit = Builder::integer_coverage(at, cycles.len())?;
        assert_eq!(unit, expected);
        let image = device.finish(vec![F128::one()], vec![unit], 1);
        assert_eq!(image.len(), reference.len());
        let start = at as usize;
        assert_eq!(image.maps, [(RankSource::Integer, start, cycles.len())]);
        let mut actual = vec![F128::zero(); image.len()];
        assert!(image.fill(0, &mut actual).is_err());
        let (head, rest) = actual.split_at_mut(start);
        let (map, tail) = rest.split_at_mut(cycles.len().div_ceil(LANES));
        image.fill(0, head)?;
        image.fill(start + map.len(), tail)?;
        for (field, chunk) in map.iter_mut().zip(cycles.chunks(LANES)) {
            let mut bytes = [0_u8; 16];
            for (lane, &cycle) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                lane.copy_from_slice(&(cycle as u32).to_le_bytes());
            }
            *field = F128::from_raw(u128::from_le_bytes(bytes));
        }
        assert_eq!(actual, fields);
        Ok(())
    }

    // keep: (d) Host descriptors between independently placed rank maps retain their offsets.
    #[test]
    fn interleaved_rank_maps_leave_only_host_runs_writable() -> Result<(), ScheduleError> {
        let mut host = Builder::new(16, vec![F128::one()], 0);
        let mut device = Builder::new(16, vec![F128::one()], 0);
        let rows = [&[2, 5, 6, 7, 8][..], &[0, 1, 3][..], &[4, 9][..]];
        let mut gaps = Vec::new();
        for (slot, cycles) in rows.into_iter().enumerate() {
            let source = if slot < 2 {
                RankSource::Crossing(slot)
            } else {
                RankSource::Integer
            };
            let start = host.pushed_cycles(cycles, vec![(0, cycles.len())])?;
            assert_eq!(device.reserve_map(source, cycles.len())?, start);
            assert!(device.reserve_map(source, cycles.len()).is_err());
            let value = F128::from_raw(19 + slot as u128);
            let gap = device.push(Source::Fields(vec![value].into()));
            assert_eq!(gap, host.push(Source::Fields(vec![value].into())));
            gaps.push((gap, value));
        }
        let image = device.finish(vec![], vec![], 0);
        assert_eq!(image.len(), host.finish(vec![], vec![], 0).len());
        for (gap, value) in gaps {
            let mut field = [F128::zero()];
            assert!(image.fill(gap - 1, &mut field).is_err());
            image.fill(gap, &mut field)?;
            assert_eq!(field, [value]);
        }
        Ok(())
    }
}
