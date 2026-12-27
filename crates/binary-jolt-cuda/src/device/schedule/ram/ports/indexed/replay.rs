//! Invocation counter and retained replay plan metadata.

use super::super::RamPortCounts;
use super::overlay::Buffer;
use super::{invalid, DeviceTable, Kind, ScheduleError};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const RECEIPT_WORDS: usize = 4;
static NEXT_INVOCATION: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_invocation() -> Result<u64, ScheduleError> {
    NEXT_INVOCATION
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| invalid())
}

/// Receipt leases retained by an already-prepared indexed history.
#[derive(Clone, Debug)]
pub(crate) struct Receipt {
    pub(super) invocation: u64,
    pub(super) completion: DeviceTable<u64>,
    pub(super) fault: DeviceTable<u32>,
}

impl Receipt {
    pub(crate) fn invocation(&self) -> u64 {
        self.invocation
    }
    pub(crate) fn completion(&self) -> &DeviceTable<u64> {
        &self.completion
    }
    pub(crate) fn failure(&self) -> &DeviceTable<u32> {
        &self.fault
    }
}

/// Counts refer to live records before dyadic placement. Keep a zero for
/// each active flavour with no occurrences in this cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Population {
    pub family: usize,
    pub flag: usize,
    pub live: usize,
}

#[derive(Clone, Debug)]
pub struct ReplayPlan {
    log_t: u32,
    address_bits: usize,
    streams: Vec<StreamPlan>,
    rules: Vec<[u32; 8]>,
    populations: Vec<Population>,
    counts: RamPortCounts,
    crossings: [bool; 2],
}

#[derive(Clone, Debug)]
struct StreamPlan {
    kind: Kind,
    records: Range<usize>,
    stride: usize,
    delta_width: usize,
}

impl StreamPlan {
    fn payloads(&self, slot: usize) -> impl Iterator<Item = (Buffer, usize)> {
        let n = self.records.len();
        let keys = matches!(self.kind, Kind::Load | Kind::Store);
        let words = self.kind != Kind::Bigint;
        [
            (Buffer::Keys(slot), usize::from(keys) * n),
            (Buffer::Payload(slot), usize::from(words) * n * self.stride),
        ]
        .into_iter()
        .filter(|&(_, count)| count != 0)
    }
}

impl ReplayPlan {
    pub fn dimensions(&self) -> (u32, usize) {
        (self.log_t, self.address_bits)
    }
    pub fn counts(&self) -> RamPortCounts {
        self.counts
    }
    pub fn cycle_maps(&self) -> [bool; 2] {
        self.crossings
    }
    pub fn population(&self) -> &[Population] {
        &self.populations
    }
    pub fn recipes(&self) -> &[[u32; 8]] {
        &self.rules
    }
    pub(super) fn payloads(&self) -> impl Iterator<Item = (Buffer, usize)> + '_ {
        self.streams
            .iter()
            .enumerate()
            .flat_map(|(i, s)| s.payloads(i))
    }
    pub(super) fn family_shape(&self, slot: usize) -> Result<(usize, usize), ScheduleError> {
        let stream = self.streams.get(slot).ok_or_else(invalid)?;
        let stride = if stream.kind == Kind::Bigint {
            stream.delta_width
        } else {
            stream.stride
        };
        Ok((stream.records.len(), stride))
    }

    pub fn rank_range(&self, slot: usize) -> Result<Range<usize>, ScheduleError> {
        self.streams
            .get(slot)
            .map(|s| s.records.clone())
            .ok_or_else(invalid)
    }
}
