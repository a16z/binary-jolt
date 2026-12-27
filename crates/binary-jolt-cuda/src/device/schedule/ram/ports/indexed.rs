//! Family-ranked RAM history and its Read and late projection leases.

pub mod overlay;
pub mod replay;
pub mod resident;
use super::history::{HistoryIdentity, KeccakHistory, KeccakPartition};
use super::{invalid, DeviceTable, ScheduleError};
use super::{Layout, RamTrace};
use crate::device::ExpandedTrace;

use binary_jolt_arith::straddle::Family;
use binary_jolt_kernels::source::layout::TraceLayout;
use jolt_field::F128;
use replay::{Receipt, ReplayPlan};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MIB: usize = 1 << 20;
const FAMILIES: usize = 16;
const TILE: usize = 256;
const MAX_RULES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Kind {
    Load = 1,
    Store = 2,
    Bigint = 5,
}

/// Crossing keys are cycle | base<<32 | pair<<57. Payloads contain old0,
/// old1 and, for stores, the two XOR changes. X headers contain
/// cycle | flavour<<26 and three remapped bases.
#[derive(Clone, Debug)]
pub enum FamilyHistory {
    Crossing {
        family: Family,
        keys: DeviceTable<u64>,
        words: DeviceTable<u64>,
    },
    EmptyKeccak(KeccakPartition),
    Keccak(KeccakHistory),
    Bigint {
        headers: DeviceTable<u32>,
        old: DeviceTable<u64>,
        deltas: DeviceTable<u64>,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct Stream {
    headers: u64,
    old: u64,
    deltas: u64,
    start: u32,
    live: u32,
    kind: u32,
    stride: u16,
    delta_width: u16,
    first_rule: u32,
    rule_count: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct Streams {
    fault: u64,
    families: [Stream; FAMILIES],
    count: u32,
    groups: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct RawHistory {
    pub(crate) native_old: u64,
    pub(crate) native_inc: u64,
    pub(crate) status: u64,
    pub(crate) records: u64,
    directory: u64,
    occurrences: u64,
    writers: u64,
    streams: Streams,
}

fn address<T>(table: &DeviceTable<T>) -> u64 {
    table.device().addr() as u64
}

fn aligned(count: usize, width: usize) -> Result<usize, ScheduleError> {
    count
        .checked_mul(width)
        .and_then(|n| n.checked_next_multiple_of(256))
        .ok_or_else(invalid)
}

#[derive(Clone, Copy, Debug)]
struct Extents {
    groups: usize,
    tiles: usize,
    maps: usize,
    summaries: usize,
}
impl Extents {
    fn new(log_t: u32, groups: usize) -> Result<Self, ScheduleError> {
        if !(1..=26).contains(&log_t) || groups > 1 << log_t {
            return Err(invalid());
        }
        let cycles = 1usize << log_t;
        let tiles = cycles.div_ceil(TILE);
        if aligned(groups, 1)? > 4 * MIB || aligned(tiles + 1, 4)? > 2 * MIB {
            return Err(invalid());
        }
        Ok(Self {
            groups,
            tiles,
            maps: cycles.div_ceil(64),
            summaries: tiles.div_ceil(TILE) + tiles.div_ceil(TILE * TILE),
        })
    }
}

#[derive(Debug)]
struct Retained {
    identity: HistoryIdentity,
    receipt: Receipt,
    final_words: DeviceTable<F128>,
    plan: Arc<ReplayPlan>,
    leases: Vec<Option<FamilyTables>>,
    rules: DeviceTable<F128>,
    masks: [Option<DeviceTable<u64>>; 2],
}

impl Retained {
    fn matches(&self, expected: HistoryIdentity, invocation: u64) -> bool {
        self.identity == expected && self.receipt.invocation() == invocation
    }
}

/// A packed incoming image retains the logical word count selected at admission.
/// The final high half of an odd image must be zero. History checks it on device.
#[derive(Clone, Debug)]
pub struct IncomingImage {
    table: DeviceTable<F128>,
    words: usize,
}

impl IncomingImage {
    pub fn new(table: DeviceTable<F128>, words: usize) -> Result<Self, ScheduleError> {
        if words > 1 << 25 || table.len() != words.div_ceil(2) {
            return Err(invalid());
        }
        Ok(Self {
            table: table.into_read_only(),
            words,
        })
    }

    fn matches(&self, other: &Self) -> bool {
        self.words == other.words && self.table.lease.same_claim(&other.table.lease)
    }
}

const TRACE_COLUMNS: usize = TraceLayout::TRACE_WORDS + TraceLayout::DELAYED_WORDS;

#[derive(Debug)]
struct ReplayColumns {
    index: DeviceTable<u32>,
    words: [DeviceTable<u64>; TRACE_COLUMNS],
}

impl ReplayColumns {
    fn native(&self) -> [&DeviceTable<u64>; 3] {
        [
            TraceLayout::ram_read_value(),
            TraceLayout::inc_word(),
            TraceLayout::rd_pre_value(),
        ]
        .map(|slot| &self.words[slot])
    }

    fn matches(&self, index: &DeviceTable<u32>, words: &[DeviceTable<u64>]) -> bool {
        self.index.lease.same_claim(&index.lease)
            && self.words.len() == words.len()
            && self
                .words
                .iter()
                .zip(words)
                .all(|(a, b)| a.lease.same_claim(&b.lease))
    }
}

#[derive(Debug)]
pub struct IndexedHistory {
    columns: ReplayColumns,
    claimed: AtomicBool,
    streams: Streams,
    retained: Arc<Retained>,
    incoming: IncomingImage,
    trace: DeviceTable<F128>,
    order: Arc<[DeviceTable<F128>]>,
    local: Option<DeviceTable<u8>>,
    bases: DeviceTable<u32>,
    initial: DeviceTable<F128>,
    address: DeviceTable<F128>,
}

impl IndexedHistory {
    pub fn invocation(&self) -> u64 {
        self.retained.receipt.invocation()
    }
    pub fn identity(&self) -> HistoryIdentity {
        self.retained.identity
    }
    fn uses_prefix(&self, supplied: bool) -> bool {
        self.retained
            .plan
            .recipes()
            .iter()
            .zip(self.retained.plan.population())
            .any(|(rule, population)| rule[2] == 0 && (supplied || population.live != 0))
    }

    pub fn crossing_dimensions(&self) -> [Option<(usize, usize)>; 2] {
        [Kind::Load, Kind::Store].map(|kind| {
            let plan = &self.retained.plan;
            let rule = plan.recipes().iter().find(|rule| rule[2] == kind as u32)?;
            let live = plan.rank_range(rule[1] as usize).ok()?.len();
            Some((rule[3] as usize, live))
        })
    }

    pub fn masks(&self) -> [Option<&DeviceTable<u64>>; 2] {
        self.retained.masks.each_ref().map(Option::as_ref)
    }
    pub fn matches_incoming(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
        incoming: &IncomingImage,
    ) -> bool {
        self.retained.matches(expected, invocation) && self.incoming.matches(incoming)
    }
    pub fn matches_expansion(&self, invocation: u64, trace: &ExpandedTrace) -> bool {
        self.invocation() == invocation
            && trace.belongs_to_proof(self.identity().proof)
            && self.columns.matches(trace.index(), trace.words())
            && trace
                .ram_trace()
                .is_some_and(|ram| self.trace.lease.same_claim(&ram.table().lease))
    }
    pub fn failure(&self) -> &DeviceTable<u32> {
        self.retained.receipt.failure()
    }
}

/// Only the router that produced the weights can attest their draw lease.
/// The ordered recipes include each family's placement exponent and flavour.
#[derive(Clone, Debug)]
pub struct IndexedPrefix {
    owner: Arc<Retained>,
    bit: DeviceTable<F128>,
    fields: DeviceTable<F128>,
}

impl IndexedPrefix {
    fn matches(&self, history: &IndexedHistory, bit: &DeviceTable<F128>) -> bool {
        Arc::ptr_eq(&self.owner, &history.retained)
            && self.bit.lease.same_claim(&bit.lease)
            && self.fields.is_read_only()
            && !self.fields.is_empty()
            && bit.ctx.same_context(&self.fields.ctx)
            && !self.fields.lease.same_claim(&bit.lease)
    }
}

fn require_prefix(virtual_reads: bool, supplied: bool, bound: bool) -> Result<(), ScheduleError> {
    if supplied != virtual_reads || supplied != bound {
        return Err(ScheduleError::Unsupported {
            op_index: 0,
            op: "indexed RAM requires the matching router prefix and bit draws",
        });
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct IndexedPorts {
    pub(super) history: Arc<IndexedHistory>,
    pub(super) prefix: Option<DeviceTable<F128>>,
    pub(super) bit: DeviceTable<F128>,
    pub(super) address: DeviceTable<F128>,
}

impl IndexedPorts {
    pub fn from_router(
        history: IndexedHistory,
        expected: HistoryIdentity,
        invocation: u64,
        bit: DeviceTable<F128>,
        prefix: Option<IndexedPrefix>,
    ) -> Result<Self, ScheduleError> {
        require_prefix(
            history.uses_prefix(prefix.is_some()),
            prefix.is_some(),
            prefix.as_ref().is_some_and(|p| p.matches(&history, &bit)),
        )?;
        let fields = prefix.map(|p| p.fields);
        let _ = history
            .retained
            .plan
            .overlay(fields.as_ref().map_or(0, DeviceTable::len))?;
        if !history.retained.matches(expected, invocation)
            || bit.len() != 6
            || !history.initial.ctx.same_context(&bit.ctx)
        {
            return Err(invalid());
        }
        Ok(Self {
            address: history.address.clone(),
            history: Arc::new(history),
            bit: bit.into_read_only(),
            prefix: fields,
        })
    }
    pub fn identity(&self) -> HistoryIdentity {
        self.history.identity()
    }
    pub(super) fn rules(&self) -> DeviceTable<F128> {
        self.history.retained.rules.clone()
    }
    pub(super) fn matches_trace(&self, trace: &RamTrace) -> bool {
        trace.table().lease.same_claim(&self.history.trace.lease)
    }
    pub(super) fn claim(&self) -> bool {
        !self.history.claimed.swap(true, Ordering::AcqRel)
    }
    pub(super) fn accepts(&self, layout: &Layout) -> bool {
        let id = self.identity();
        layout.log_t == id.log_t as usize
            && layout.bits == id.address_bits as usize
            && layout.rules == self.history.retained.plan.recipes()
            && layout.counts == self.history.retained.plan.counts()
            && self
                .prefix
                .as_ref()
                .is_none_or(|p| p.len() == layout.prefix_capacity)
            && self.prefix.is_some() == self.history.uses_prefix(self.prefix.is_some())
    }
    pub(super) fn raw_inputs(&self) -> Vec<DeviceTable<F128>> {
        let mut tables = self.history.order.to_vec();
        tables.extend([self.address.clone(), self.bit.clone()]);
        tables
    }
    pub(super) fn pack(&self) -> Pack {
        Pack {
            streams: self.history.streams,
            local: self.history.local.as_ref().map_or(0, address),
            bases: address(&self.history.bases),
            bit: address(&self.bit),
        }
    }
    pub(super) fn ranks(&self) -> impl Iterator<Item = DeviceTable<F128>> + '_ {
        self.history
            .local
            .iter()
            .map(DeviceTable::ordered_fields)
            .chain([self.history.bases.ordered_fields()])
    }
    pub(super) fn projection(&self, records: Option<&DeviceTable<u64>>) -> IndexedProjection {
        IndexedProjection {
            retained: Arc::clone(&self.history.retained),
            records: records.cloned().map(DeviceTable::into_read_only),
            prefix: self.prefix.clone(),
            address: self.address.clone().into_read_only(),
            bit: self.bit.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct IndexedProjection {
    retained: Arc<Retained>,
    records: Option<DeviceTable<u64>>,
    prefix: Option<DeviceTable<F128>>,
    address: DeviceTable<F128>,
    bit: DeviceTable<F128>,
}
impl IndexedProjection {
    pub(super) fn matches(&self, expected: HistoryIdentity, invocation: u64) -> bool {
        self.retained.matches(expected, invocation)
    }

    /// Use the invocation saved at replay reservation. Retries can share
    /// the full history identity. Check the returned fault at certificate drain.
    pub fn pending_image(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
    ) -> Result<(&DeviceTable<F128>, &DeviceTable<u32>), ScheduleError> {
        if !self.matches(expected, invocation) {
            return Err(invalid());
        }
        Ok((&self.retained.final_words, self.retained.receipt.failure()))
    }
    pub fn invocation(&self) -> u64 {
        self.retained.receipt.invocation()
    }
    pub fn records(&self) -> Option<&DeviceTable<u64>> {
        self.records.as_ref()
    }
    pub fn prefix(&self) -> Option<&DeviceTable<F128>> {
        self.prefix.as_ref()
    }
    pub fn address(&self) -> &DeviceTable<F128> {
        &self.address
    }
    pub fn bit(&self) -> &DeviceTable<F128> {
        &self.bit
    }
    pub fn identity(&self) -> HistoryIdentity {
        self.retained.identity
    }
    pub fn recipes(&self) -> &[[u32; 8]] {
        self.retained.plan.recipes()
    }
    pub fn family(&self, slot: usize) -> Result<RetainedFamily<'_>, ScheduleError> {
        let (live, stride) = self.retained.plan.family_shape(slot)?;
        let tables = self.retained.leases.get(slot).ok_or_else(invalid)?.as_ref();
        if tables.is_some() != (live != 0) {
            return Err(invalid());
        }
        Ok(RetainedFamily {
            tables,
            live,
            stride,
        })
    }
}

/// One packed key per crossing or four u32 words per Keccak or bigint call.
#[derive(Clone, Debug)]
pub enum RetainedHeaders {
    Crossing(DeviceTable<u64>),
    Call(DeviceTable<u32>),
}

type FamilyTables = (RetainedHeaders, DeviceTable<u64>);

pub struct RetainedFamily<'a> {
    tables: Option<&'a FamilyTables>,
    live: usize,
    stride: usize,
}

impl RetainedFamily<'_> {
    pub fn headers(&self) -> Option<&RetainedHeaders> {
        self.tables.map(|(headers, _)| headers)
    }
    /// Bigint retains only deltas after Read. Other families retain old words and changes.
    pub fn data(&self) -> Option<&DeviceTable<u64>> {
        self.tables.map(|(_, data)| data)
    }
    pub fn live(&self) -> usize {
        self.live
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct Pack {
    pub(super) streams: Streams,
    local: u64,
    bases: u64,
    bit: u64,
}

#[cfg(all(test, feature = "test-utils"))]
impl RawHistory {
    pub(crate) fn crossing_test(
        records: u64,
        directory: u64,
        occurrences: u64,
        writers: u64,
        [headers, payload]: [u64; 2],
        groups: u32,
        fault: u64,
    ) -> Self {
        let mut streams = Streams {
            fault,
            count: 1,
            groups,
            ..Streams::default()
        };
        streams.families[0] = Stream {
            headers,
            old: payload,
            live: groups,
            kind: Kind::Store as u32,
            stride: 4,
            delta_width: 2,
            ..Stream::default()
        };
        Self {
            records,
            directory,
            occurrences,
            writers,
            streams,
            ..Self::default()
        }
    }
}

// keep: (e) An unbound table cannot authorize a virtual read even at the expected capacity.
#[cfg(test)]
#[test]
fn only_router_bound_prefixes_authorize_virtual_reads() {
    for supplied in [false, true] {
        assert!(require_prefix(true, supplied, false).is_err());
    }
    assert!(require_prefix(false, true, true).is_err());
    assert!(require_prefix(true, true, true).is_ok());
    assert!(require_prefix(false, false, false).is_ok());
}

// keep: (e) A stale or partial terminal stamp must fail even with no device fault.
#[cfg(test)]
#[test]
fn drain_requires_both_terminal_absorptions() -> Result<(), ScheduleError> {
    let stamps = [7, 11];
    let complete = [3, 7, 8, 0, 0, 0, 7, stamps[0], 7, stamps[1]];
    let check = |words: &[u64]| super::check_completion(words, 3, 7, 8, stamps);
    check(&complete)?;
    for word in [0, 1, 2, 6, 7, 8, 9] {
        let mut stale = complete;
        stale[word] -= 1;
        assert!(check(&stale).is_err());
    }
    assert!(check(&complete[..8]).is_err());
    Ok(())
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use std::error::Error;

// keep: (e) A packed last field does not determine how many incoming words were admitted.
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
#[test]
fn incoming_extent_is_part_of_the_image() -> Result<(), Box<dyn Error>> {
    use super::{ProofContext, Shape};
    use crate::device::MEMORY_VALUE;

    let mut shape = Shape::new(9, 1, Vec::new());
    let a = shape.table(128, 0..=MEMORY_VALUE)?;
    let b = shape.table(128, 0..=MEMORY_VALUE)?;
    let ctx = ProofContext::unsubmitted(&shape)?;
    let table = ctx.reserve(a, 128)?;
    let even = IncomingImage::new(table.clone(), 256)?;
    assert!(even.matches(&even.clone()));
    assert!(!even.matches(&IncomingImage::new(table.clone(), 255)?));
    assert!(!even.matches(&IncomingImage::new(ctx.reserve(b, 128)?, 256)?));
    assert!(IncomingImage::new(table.clone(), 254).is_err());
    assert!(IncomingImage::new(table, 257).is_err());
    Ok(())
}
