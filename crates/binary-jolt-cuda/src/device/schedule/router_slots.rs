//! Shared fold program, crossing bitmaps, resident trace handles, and prefix
//! gather metadata for `router.slots` and `router.cycles`.
//!
//! Execution and batch orchestration live in [`crate::device::engine::router_slots`].

mod hosted;
mod program;

use std::ffi::c_void;
use std::ptr;

use binary_jolt_arith::straddle::Family;
use binary_jolt_kernels::memory::ports::RamPortEvents;
use binary_jolt_transcript::schedule::Failure;
use jolt_field::F128;
use rayon::prelude::*;

use super::ram::ports::history::HistoryIdentity;
use super::ScheduleError;
use crate::device::budget::{OUTER, ROUTER_CYCLES};
use crate::device::context::{lock, LeaseToken};
pub(crate) use crate::device::expand::TraceOrigin;
use crate::device::expand::TraceRows;
use crate::device::plan::TableId;
use crate::device::{whir, DeviceTable, ExpandedTrace, ProofContext, Shape};
pub(crate) use hosted::{validate_gather, PrefixPlan};
pub use hosted::{validate_resident_gather_fields, ResidentGatherPlan, ResidentPrefixTables};
pub(crate) use program::SelectorProgram;
#[cfg(feature = "cuda")]
pub(crate) use program::{Addresses, FoldArgs, MAX_TRACE_WORDS};
pub use program::{FoldProgram, Unsupported, MAX_COLUMNS, MAX_SOURCES};

/// Router shapes, in `ROUTERS` order.
pub const SHAPES: usize = 5;

const CROSSING_PARALLEL_MIN_RECORDS: usize = 8_192;

/// Planned arena tables for staging Z3 crossing bitmaps from `RamPortEvents`.
#[derive(Clone, Debug)]
pub(crate) struct CrossingUploadLayout {
    maps: [TableId<u64>; 2],
    fault: TableId<u32>,
    words: usize,
    log_t: u32,
}

#[derive(Debug)]
pub(crate) struct CrossingInput {
    source: RamPortEvents,
    log_t: u32,
    bitmaps: [Vec<u64>; 2],
    counts: [usize; 2],
}

impl CrossingUploadLayout {
    pub(crate) fn prepare_input(
        &self,
        ram_ports: &RamPortEvents,
    ) -> Result<CrossingInput, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let cycles = 1_usize.checked_shl(self.log_t).ok_or_else(refuse)?;
        let mut bitmaps = [vec![0_u64; self.words], vec![0_u64; self.words]];
        let mut counts = [0_usize; 2];
        let load_id = Family::StraddleLoad.ram_port_id();
        let store_id = Family::StraddleStore.ram_port_id();
        let record_count = ram_ports.record_count();
        if record_count < CROSSING_PARALLEL_MIN_RECORDS {
            for (cycle, words) in ram_ports.records() {
                if cycle >= cycles {
                    return Err(refuse());
                }
                for word in words {
                    if word.id.lane != 0 {
                        continue;
                    }
                    if word.id.family == load_id {
                        bitmaps[0][cycle >> 6] |= 1_u64 << (cycle & 63);
                        counts[0] += 1;
                    } else if word.id.family == store_id {
                        bitmaps[1][cycle >> 6] |= 1_u64 << (cycle & 63);
                        counts[1] += 1;
                    }
                }
            }
        } else {
            let Some((last_cycle, _)) = ram_ports.record_at(record_count - 1) else {
                return Err(refuse());
            };
            if last_cycle >= cycles {
                return Err(refuse());
            }
            let target_chunks = rayon::current_num_threads()
                .saturating_mul(4)
                .clamp(1, (record_count / 4_096).max(1));
            let step = record_count.div_ceil(target_chunks);
            let mut ranges = Vec::with_capacity(target_chunks);
            let mut lo = 0_usize;
            while lo < record_count {
                let mut hi = lo.saturating_add(step).min(record_count);
                if hi < record_count {
                    let boundary_word = ram_ports.record_at(hi - 1).ok_or_else(refuse)?.0 >> 6;
                    while hi < record_count {
                        let next_word = ram_ports.record_at(hi).ok_or_else(refuse)?.0 >> 6;
                        if next_word != boundary_word {
                            break;
                        }
                        hi += 1;
                    }
                }
                let end_word = if hi < record_count {
                    let last_word = ram_ports.record_at(hi - 1).ok_or_else(refuse)?.0 >> 6;
                    last_word.checked_add(1).ok_or_else(refuse)?
                } else {
                    self.words
                };
                ranges.push((lo, hi, end_word));
                lo = hi;
            }
            let [ref mut load_map, ref mut store_map] = bitmaps;
            let mut load_rem = load_map.as_mut_slice();
            let mut store_rem = store_map.as_mut_slice();
            let mut word_base = 0_usize;
            let mut tasks = Vec::with_capacity(ranges.len());
            for (lo, hi, end_word) in ranges {
                let split = end_word.checked_sub(word_base).ok_or_else(refuse)?;
                let (load_slice, next_load) =
                    load_rem.split_at_mut_checked(split).ok_or_else(refuse)?;
                let (store_slice, next_store) =
                    store_rem.split_at_mut_checked(split).ok_or_else(refuse)?;
                load_rem = next_load;
                store_rem = next_store;
                tasks.push((lo, hi, word_base, load_slice, store_slice));
                word_base = end_word;
            }
            counts = tasks
                .into_par_iter()
                .try_fold(
                    || [0_usize; 2],
                    |mut acc, (lo, hi, base, load_slice, store_slice)| {
                        for index in lo..hi {
                            let (cycle, words) = ram_ports.record_at(index).ok_or_else(refuse)?;
                            if cycle >= cycles {
                                return Err(refuse());
                            }
                            let word_idx = (cycle >> 6).checked_sub(base).ok_or_else(refuse)?;
                            let bit = 1_u64 << (cycle & 63);
                            for word in words {
                                if word.id.lane != 0 {
                                    continue;
                                }
                                if word.id.family == load_id {
                                    *load_slice.get_mut(word_idx).ok_or_else(refuse)? |= bit;
                                    acc[0] += 1;
                                } else if word.id.family == store_id {
                                    *store_slice.get_mut(word_idx).ok_or_else(refuse)? |= bit;
                                    acc[1] += 1;
                                }
                            }
                        }
                        Ok(acc)
                    },
                )
                .try_reduce(|| [0_usize; 2], |a, b| Ok([a[0] + b[0], a[1] + b[1]]))?;
        }
        Ok(CrossingInput {
            source: ram_ports.clone(),
            log_t: self.log_t,
            bitmaps,
            counts,
        })
    }

    pub(crate) fn declare(shape: &mut Shape) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t();
        let cycles = 1_usize
            .checked_shl(log_t)
            .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
        let words = cycles.div_ceil(64);
        let live = OUTER..=ROUTER_CYCLES;
        Ok(Self {
            maps: [
                shape.table::<u64>(words, live.clone())?,
                shape.table::<u64>(words, live.clone())?,
            ],
            fault: shape.table::<u32>(1, live)?,
            words,
            log_t,
        })
    }

    /// Uploads load/store straddle bitmaps from `ram_ports` into the planned
    /// read-only device tables under the caller's pre-scatter `invocation`.
    pub(crate) fn upload_from_ports(
        &self,
        ctx: &ProofContext,
        identity: HistoryIdentity,
        invocation: u64,
        declared: [Option<usize>; 2],
        ram_ports: &RamPortEvents,
        trace: &ExpandedTrace,
    ) -> Result<CrossingMaps, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        identity.check()?;
        if identity.log_t != self.log_t {
            return Err(refuse());
        }
        let prepared = lock(&trace.crossing_input).take();
        let input = match prepared {
            Some(input) if input.log_t == self.log_t && input.source.shares_source(ram_ports) => {
                input
            }
            _ => self.prepare_input(ram_ports)?,
        };
        let records = [0, 1].map(|i| declared[i].map(|exp| (exp, input.counts[i])));
        let fault = DeviceTable::from_host(ctx, self.fault, &[0_u32])?.into_read_only();
        let mut masks: [Option<DeviceTable<u64>>; 2] = [None, None];
        for i in 0..2 {
            if records[i].is_some() {
                let map = DeviceTable::from_host(ctx, self.maps[i], &input.bitmaps[i])?;
                masks[i] = Some(map.into_read_only());
            }
        }
        let mut maps = CrossingMaps::from_validated_bitmaps(
            ctx,
            identity,
            invocation,
            records,
            [masks[0].as_ref(), masks[1].as_ref()],
            &fault,
            trace,
        )?;
        maps.counted_ports = Some(input.source);
        Ok(maps)
    }
}

/// Validated placed crossing count maps ordered for device router folds and
/// cycle endpoints without host witness materialization. Retains validated
/// trace identity and crossing dimensions for downstream re-checks.
#[derive(Clone, Debug)]
pub struct CrossingMaps {
    pub(crate) maps: [Option<DeviceTable<F128>>; 2],
    pub(crate) fault: DeviceTable<F128>,
    pub(crate) addresses: [*const c_void; 2],
    pub(crate) fault_address: *const c_void,
    pub(crate) present: [bool; 2],
    identity: HistoryIdentity,
    invocation: u64,
    records: [Option<(usize, usize)>; 2],
    counted_ports: Option<RamPortEvents>,
    index_lease: LeaseToken,
    words_leases: Vec<LeaseToken>,
    ram_lease: Option<LeaseToken>,
}

// SAFETY: device pointers inside `CrossingMaps` are immutable read-only arena
// addresses backed by the cloned `DeviceTable` leases owned by the same struct.
unsafe impl Send for CrossingMaps {}
// SAFETY: all fields are immutable after construction.
unsafe impl Sync for CrossingMaps {}

impl CrossingMaps {
    fn from_validated_bitmaps(
        ctx: &ProofContext,
        expected: HistoryIdentity,
        invocation: u64,
        records: [Option<(usize, usize)>; 2],
        masks: [Option<&DeviceTable<u64>>; 2],
        fault: &DeviceTable<u32>,
        trace: &ExpandedTrace,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let cycles = 1usize.checked_shl(expected.log_t).ok_or_else(refuse)?;
        let words = cycles.div_ceil(64);
        if fault.is_empty() || !fault.is_read_only() || !ctx.same_context(&fault.ctx) {
            return Err(refuse());
        }
        let mut remaining = cycles;
        for (record, map) in records.into_iter().zip(masks) {
            match (record, map) {
                (None, None) => {}
                (Some((log, live)), Some(map))
                    if log <= expected.log_t as usize
                        && (1..=1usize << log).contains(&live)
                        && live <= remaining
                        && map.len() == words
                        && map.is_read_only()
                        && !map.lease.same_claim(&fault.lease)
                        && ctx.same_context(&map.ctx) =>
                {
                    remaining -= live;
                }
                _ => return Err(refuse()),
            }
        }
        if let [Some(load), Some(store)] = masks {
            if load.lease.same_claim(&store.lease) {
                return Err(refuse());
            }
        }
        let ram_lease = trace.ram_trace().map(|ram| ram.table().lease.token());
        let present = masks.map(|map| map.is_some());
        let addresses = masks.map(|map| map.map_or(ptr::null(), DeviceTable::device));
        let fault_address = fault.device();
        let maps = masks.map(|map| map.map(DeviceTable::ordered_fields));
        let index_lease = trace.index().lease.token();
        let words_leases = trace
            .words()
            .iter()
            .map(|word| word.lease.token())
            .collect();
        Ok(Self {
            maps,
            fault: fault.ordered_fields(),
            addresses,
            fault_address,
            present,
            identity: expected,
            invocation,
            records,
            counted_ports: None,
            index_lease,
            words_leases,
            ram_lease,
        })
    }

    pub fn any_present(&self) -> bool {
        self.present[0] || self.present[1]
    }

    pub fn identity(&self) -> HistoryIdentity {
        self.identity
    }

    pub fn invocation(&self) -> u64 {
        self.invocation
    }

    pub fn records(&self) -> [Option<(usize, usize)>; 2] {
        self.records
    }

    pub(crate) fn counted_from(&self, ports: &RamPortEvents) -> bool {
        self.counted_ports
            .as_ref()
            .is_some_and(|source| source.shares_source(ports))
    }

    /// Re-verifies that these crossing maps belong to `ctx`, `trace`, `log_t`,
    /// `expected_invocation`, and the live index, word, and RAM trace leases.
    pub fn matches_trace(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        log_t: usize,
        expected_invocation: u64,
    ) -> bool {
        self.invocation == expected_invocation
            && self.identity.log_t as usize == log_t
            && ctx.same_context(&self.fault.ctx)
            && self
                .maps
                .iter()
                .flatten()
                .all(|table| ctx.same_context(&table.ctx))
            && trace.belongs_to_proof(self.identity.proof)
            && self.index_lease.matches(&trace.index().lease)
            && trace.words().len() == self.words_leases.len()
            && trace
                .words()
                .iter()
                .zip(&self.words_leases)
                .all(|(word, token)| token.matches(&word.lease))
            && self.ram_lease.as_ref().is_none_or(|token| {
                trace
                    .ram_trace()
                    .is_some_and(|ram| token.matches(&ram.table().lease))
            })
    }

    /// Checks that each declared straddle family's `(exponent, live_count)`
    /// matches these maps exactly.
    pub fn matches_records(&self, declared: [Option<(usize, usize)>; 2]) -> bool {
        self.records == declared
    }
}

/// The resident inputs of a fold: the expanded trace words and bytecode index,
/// and what the expansion read them from.
pub(crate) struct Resident<'a> {
    #[cfg(feature = "cuda")]
    words: &'a [DeviceTable<u64>],
    index: &'a DeviceTable<u32>,
    rows: &'a TraceRows,
    #[cfg(feature = "cuda")]
    constant_suffix: Option<usize>,
}

/// The device addresses of a [`Resident`] that one fold reads.
#[cfg(feature = "cuda")]
pub(crate) struct ResidentAddresses {
    pub(crate) words: [*const c_void; MAX_TRACE_WORDS],
    pub(crate) index: *const c_void,
    pub(crate) rows: *const c_void,
}

impl<'a> Resident<'a> {
    /// The inputs of a trace lent by [`crate::CudaSession::with_expanded_trace`].
    pub(crate) fn of(trace: &'a ExpandedTrace) -> Option<Self> {
        Some(Self {
            #[cfg(feature = "cuda")]
            words: trace.words(),
            index: trace.index(),
            rows: trace.rows()?,
            #[cfg(feature = "cuda")]
            constant_suffix: trace.constant_suffix(),
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn words(&self) -> &'a [DeviceTable<u64>] {
        self.words
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn index(&self) -> &'a DeviceTable<u32> {
        self.index
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn rows(&self) -> &'a TraceRows {
        self.rows
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn constant_suffix(&self) -> Option<usize> {
        self.constant_suffix
    }

    /// The addresses a fold of `program` over `cycles` cycles reads on `ctx`.
    /// Refuses a trace whose tables belong to another proof context, a trace
    /// of another length, layout or bytecode table, and committed rows that
    /// miss a sheet the program reads or lack a matching claim in `ctx`.
    #[cfg(feature = "cuda")]
    pub(crate) fn addresses(
        &self,
        ctx: &ProofContext,
        program: &FoldProgram,
        cycles: usize,
    ) -> Result<ResidentAddresses, ScheduleError> {
        let refuse = |op| Err(ScheduleError::Unsupported { op_index: 0, op });
        let ours = self.words.iter().all(|word| word.ctx.same_context(ctx));
        if !ours {
            return refuse("a trace of another proof context");
        }
        let sized = self.words.iter().all(|word| word.len() == cycles)
            && (program.trace_words()..=MAX_TRACE_WORDS).contains(&self.words.len());
        if !sized {
            return refuse("a trace of another length or word count");
        }
        let rows = self.rows_address(ctx, program.origin(), program.sheets(), cycles)?;
        let mut words = [ptr::null(); MAX_TRACE_WORDS];
        for (slot, word) in words.iter_mut().zip(self.words) {
            *slot = word.device();
        }
        Ok(ResidentAddresses {
            words,
            index: self.index_address(),
            rows,
        })
    }

    pub(crate) fn index_address(&self) -> *const c_void {
        self.index.device()
    }

    pub(crate) fn rows_address(
        &self,
        ctx: &ProofContext,
        origin: &TraceOrigin,
        sheets: usize,
        cycles: usize,
    ) -> Result<*const c_void, ScheduleError> {
        let refuse = |op| Err(ScheduleError::Unsupported { op_index: 0, op });
        if !self.index.ctx.same_context(ctx) {
            return refuse("a trace of another proof context");
        }
        if self.index.len() != cycles {
            return refuse("a trace of another length or word count");
        }
        if self.rows.origin.layout != origin.layout {
            return refuse("a trace of another layout");
        }
        if self.rows.origin.bytecode != origin.bytecode {
            return refuse("a trace of another bytecode table");
        }
        if !self.rows.claim.belongs_to(ctx.whir_workspace()) {
            return refuse("committed rows without a matching live claim");
        }
        let staged = self.rows.claim.rows();
        let covered = sheets
            .checked_mul(cycles)
            .is_some_and(|read| read <= self.rows.native)
            && self.rows.native <= staged;
        if !covered {
            return refuse("committed rows that miss a sheet the fold reads");
        }
        let Some(offset) = whir::rows_offset(&ctx.device().plan, staged) else {
            return refuse("committed rows the plan does not hold");
        };
        let rows = ctx.device().arena.addr().wrapping_add(offset as usize);
        Ok(ptr::with_exposed_provenance(rows))
    }
}

#[cfg(test)]
mod tests {
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_kernels::memory::ports::{
        RamPortAccess, RamPortEvents, RamPortId, RamPortWord,
    };

    use super::{CrossingUploadLayout, CROSSING_PARALLEL_MIN_RECORDS};
    use crate::device::Shape;

    // keep: (c) parallel crossing bitmap construction matches sequential word-by-word scan
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixture fits declared crossing layout")]
    fn crossing_input_parallel_matches_sequential() {
        let log_t = 15;
        let cycles = 1_usize << log_t;
        let load_id = Family::StraddleLoad.ram_port_id();
        let store_id = Family::StraddleStore.ram_port_id();
        let mut events = Vec::with_capacity(CROSSING_PARALLEL_MIN_RECORDS * 3);
        let mut load_rec = 0_usize;
        let mut store_rec = 0_usize;
        let mut expected_maps = [vec![0_u64; cycles / 64], vec![0_u64; cycles / 64]];
        let mut expected_counts = [0_usize; 2];
        for cycle in 0..(CROSSING_PARALLEL_MIN_RECORDS + 513) {
            let slot = cycle % 3;
            if slot == 0 {
                for lane in 0..2 {
                    events.push((
                        cycle,
                        RamPortWord {
                            id: RamPortId {
                                family: load_id,
                                record: load_rec,
                                port: 0,
                                lane,
                            },
                            address: lane,
                            access: RamPortAccess::Read { old: Some(0) },
                        },
                    ));
                }
                expected_maps[0][cycle >> 6] |= 1_u64 << (cycle & 63);
                expected_counts[0] += 1;
                load_rec += 1;
            } else if slot == 1 {
                for lane in 0..2 {
                    events.push((
                        cycle,
                        RamPortWord {
                            id: RamPortId {
                                family: store_id,
                                record: store_rec,
                                port: 0,
                                lane,
                            },
                            address: lane,
                            access: RamPortAccess::Write {
                                old: Some(0),
                                delta: 1,
                            },
                        },
                    ));
                }
                expected_maps[1][cycle >> 6] |= 1_u64 << (cycle & 63);
                expected_counts[1] += 1;
                store_rec += 1;
            } else {
                events.push((
                    cycle,
                    RamPortWord {
                        id: RamPortId {
                            family: 99,
                            record: cycle,
                            port: 0,
                            lane: 0,
                        },
                        address: 0,
                        access: RamPortAccess::Read { old: Some(0) },
                    },
                ));
            }
        }
        let ports = RamPortEvents::new(cycles, 4, events).unwrap();
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let layout = CrossingUploadLayout::declare(&mut shape).unwrap();
        let input = layout.prepare_input(&ports).unwrap();
        assert_eq!(input.counts, expected_counts);
        assert_eq!(input.bitmaps, expected_maps);

        let mut small_shape = Shape::new((log_t - 2) as u32, 1, Vec::new());
        let small_layout = CrossingUploadLayout::declare(&mut small_shape).unwrap();
        assert!(small_layout.prepare_input(&ports).is_err());
    }
}
