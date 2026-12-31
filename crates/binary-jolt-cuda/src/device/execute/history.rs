use std::ptr;

use binary_jolt_kernels::memory::ports::RamPortEvents;
use binary_jolt_prover::plane::DeviceExecId;

use super::{ExecError, ExecSidecarArena};
use crate::device::context::RegionLease;
use crate::device::ffi::Handle;
use crate::device::DeviceTable;

#[cfg_attr(test, derive(Clone))]
#[derive(Debug)]
pub(crate) struct ExecHistory {
    pub(crate) execution: DeviceExecId,
    pub(crate) source: RamPortEvents,
    pub(crate) events: DeviceTable<u64>,
    pub(crate) deltas: Option<DeviceTable<u64>>,
    pub(crate) calls: u32,
    pub(crate) call_words: usize,
    pub(crate) writers: usize,
    pub(crate) crossings: [usize; 2],
}

#[repr(C)]
pub(super) struct History {
    events: Handle,
    deltas: Handle,
    ports: Handle,
    crossings: Handle,
    calls: u32,
    straddles: u32,
}

impl ExecSidecarArena {
    pub(crate) fn history_sizes(&self) -> (u32, u32, u64) {
        (self.count, self.straddle_count, self.post_words)
    }

    pub(super) fn history(&self) -> Result<History, ExecError> {
        let events = self.history.as_ref().map(|h| &h.events);
        let deltas = self.history.as_ref().and_then(|h| h.deltas.as_ref());
        let groups = self.count as usize + self.straddle_count as usize;
        if events.map_or(0, DeviceTable::len) != 6 * groups
            || deltas.map_or(0, DeviceTable::len) as u64 != self.post_words
            || (self.count != 0 && deltas.is_none())
        {
            return Err(ExecError::Geometry("RAM history allocation"));
        }
        let base = self.scratch.device_mut();
        Ok(History {
            events: events.map_or(ptr::null_mut(), DeviceTable::device_mut),
            deltas: deltas.map_or(ptr::null_mut(), DeviceTable::device_mut),
            ports: base.wrapping_byte_add(self.ports),
            crossings: base.wrapping_byte_add(self.straddles),
            calls: self.count,
            straddles: self.straddle_count,
        })
    }

    pub(super) fn history_leases(&self) -> impl Iterator<Item = &RegionLease> + Clone {
        self.history
            .iter()
            .flat_map(|h| std::iter::once(&h.events.lease).chain(h.deltas.iter().map(|t| &t.lease)))
    }
}
