//! A crossing in public rank order points back into replay. Reserved ranks have
//! no source row and contribute the same zero terms as a neutral host record.
use super::straddle::{live_reads, record, CrossingIndex, StraddleRead};
use super::PortRecord;
use crate::family::{DeviceRecords, DeviceStraddle};
use binary_jolt_arith::straddle::Family;
use binary_jolt_kernels::memory::ports::RamPortError;
use binary_jolt_kernels::router::cycle::{CycleSupport, Gathered};
use jolt_field::{One, F128};
use jolt_kernels::KernelError;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Rank {
    pub index: CrossingIndex,
    pub pair: u8,
}

#[derive(Debug, PartialEq)]
enum Storage {
    Host(Arc<Vec<PortRecord>>, Arc<Vec<StraddleRead>>),
    Indexed {
        inputs: Arc<DeviceRecords>,
        family: Family,
        ranks: Vec<Option<Rank>>,
        live: usize,
    },
    Placed {
        ranks: usize,
        live: usize,
    },
}

/// Crossing rows in the descriptor's tile order.
#[derive(Clone, Debug, PartialEq)]
pub struct StraddleRows(Arc<Storage>);

impl Default for StraddleRows {
    fn default() -> Self {
        Self::host(Arc::default(), Arc::default())
    }
}

impl StraddleRows {
    pub(crate) fn host(records: Arc<Vec<PortRecord>>, reads: Arc<Vec<StraddleRead>>) -> Self {
        Self(Arc::new(Storage::Host(records, reads)))
    }

    pub(super) fn indexed(
        inputs: Arc<DeviceRecords>,
        family: Family,
        ranks: Vec<Option<Rank>>,
    ) -> Self {
        let live = ranks.iter().flatten().count();
        Self(Arc::new(Storage::Indexed {
            inputs,
            family,
            ranks,
            live,
        }))
    }

    pub(super) fn resident(ranks: usize, live: usize) -> Self {
        Self(Arc::new(Storage::Placed { ranks, live }))
    }

    pub(crate) fn placed(&self) -> bool {
        matches!(&*self.0, Storage::Placed { .. })
    }

    pub fn len(&self) -> usize {
        match &*self.0 {
            Storage::Host(rows, _) => rows.len(),
            Storage::Indexed { ranks, .. } => ranks.len(),
            Storage::Placed { ranks, .. } => *ranks,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of occupied ranks, excluding reserved rows.
    pub fn live(&self) -> usize {
        match &*self.0 {
            Storage::Host(_, reads) => live_reads(reads),
            Storage::Indexed { live, .. } | Storage::Placed { live, .. } => *live,
        }
    }

    pub(crate) fn into_host_buffers(self) -> (Option<Vec<PortRecord>>, Option<Vec<StraddleRead>>) {
        match Arc::try_unwrap(self.0) {
            Ok(Storage::Host(rows, reads)) => {
                (Arc::try_unwrap(rows).ok(), Arc::try_unwrap(reads).ok())
            }
            _ => (None, None),
        }
    }

    pub(crate) fn host_slices(&self) -> Option<(&[PortRecord], &[StraddleRead])> {
        match &*self.0 {
            Storage::Host(rows, reads) => Some((rows, reads)),
            Storage::Indexed { .. } | Storage::Placed { .. } => None,
        }
    }

    pub(crate) fn valid_lengths(&self) -> bool {
        !self.placed()
            && self
                .host_slices()
                .is_none_or(|(rows, reads)| rows.len() == reads.len())
    }

    pub(crate) fn active(&self, rank: usize) -> bool {
        match &*self.0 {
            Storage::Host(rows, _) => rows[rank].flavour.is_some(),
            Storage::Indexed { ranks, .. } => ranks[rank].is_some(),
            Storage::Placed { .. } => false,
        }
    }

    pub(crate) fn active_count(&self) -> usize {
        match &*self.0 {
            Storage::Host(rows, _) => rows.iter().filter(|r| r.flavour.is_some()).count(),
            Storage::Indexed { live, .. } | Storage::Placed { live, .. } => *live,
        }
    }

    pub(crate) fn ordinal(&self, rank: usize) -> Option<usize> {
        match &*self.0 {
            Storage::Host(_, reads) => reads[rank].ordinal,
            Storage::Placed { .. } => None,
            Storage::Indexed { ranks, .. } => ranks[rank].map(|r| r.index.ordinal as usize),
        }
    }

    pub(crate) fn cycle(&self, rank: usize) -> Option<usize> {
        Some(match &*self.0 {
            Storage::Placed { .. } => return None,
            Storage::Host(rows, _) => rows[rank].cycle,
            Storage::Indexed { inputs, ranks, .. } => {
                ranks[rank].map_or(0, |r| r.row(inputs).cycle as usize)
            }
        })
    }

    pub(crate) fn read(&self, rank: usize) -> Option<StraddleRead> {
        Some(match &*self.0 {
            Storage::Placed { .. } => return None,
            Storage::Host(_, reads) => reads[rank],
            Storage::Indexed {
                inputs,
                family,
                ranks,
                ..
            } => {
                let Some(entry) = ranks[rank] else {
                    return Some(StraddleRead::default());
                };
                let row = entry.row(inputs);
                StraddleRead {
                    old: row.pre,
                    source: if *family == Family::StraddleStore {
                        row.rd_pre
                    } else {
                        row.rd_pre ^ row.inc
                    },
                    ordinal: Some(entry.index.ordinal as usize),
                }
            }
        })
    }

    pub(crate) fn delta(&self, rank: usize) -> Option<&[u64]> {
        match &*self.0 {
            Storage::Placed { .. } => None,
            Storage::Host(rows, _) => {
                let [(_, words)] = rows[rank].words.as_slice() else {
                    return None;
                };
                Some(words)
            }
            Storage::Indexed {
                inputs,
                family,
                ranks,
                ..
            } => {
                if *family != Family::StraddleStore {
                    return None;
                }
                Some(ranks[rank].map_or(&[0; 2], |r| &r.row(inputs).delta))
            }
        }
    }

    /// Only the host band writer and host port engine require owned lane vectors.
    pub(crate) fn port_records(&self) -> Option<Arc<Vec<PortRecord>>> {
        Some(match &*self.0 {
            Storage::Placed { .. } => return None,
            Storage::Host(rows, _) => Arc::clone(rows),
            Storage::Indexed {
                inputs,
                family,
                ranks,
                ..
            } => {
                let store = *family == Family::StraddleStore;
                Arc::new(
                    ranks
                        .iter()
                        .map(|entry| {
                            let Some(r) = entry else {
                                return PortRecord {
                                    flavour: None,
                                    ..record(0, 0, 0, store.then_some([0; 2]))
                                };
                            };
                            let s = r.row(inputs);
                            record(
                                usize::from(r.pair),
                                s.cycle as usize,
                                s.ram_index as usize,
                                store.then_some(s.delta),
                            )
                        })
                        .collect(),
                )
            }
        })
    }

    pub(crate) fn indexed_counts(&self) -> Result<CycleSupport, KernelError<F128>> {
        let Storage::Indexed {
            inputs,
            family,
            live,
            ..
        } = &*self.0
        else {
            return Err(KernelError::backend(RamPortError::Shape));
        };
        let store = *family == Family::StraddleStore;
        if *live == 0 {
            return Ok(CycleSupport::default());
        }
        let cycles: Vec<_> = inputs
            .sidecars
            .straddles
            .host_rows()
            .iter()
            .filter(|s| (s.kind_code > 8) == store)
            .map(|s| s.cycle)
            .collect();
        if cycles.len() != *live {
            return Err(KernelError::backend(RamPortError::Shape));
        }
        let mut counts = CycleSupport::gather(*live, 1, |ordinal, pushes| {
            pushes.push(0, cycles[ordinal], F128::one());
            Ok::<(), KernelError<F128>>(())
        })?;
        Ok(counts
            .pop()
            .map_or_else(CycleSupport::default, Gathered::into_support))
    }
}

impl Rank {
    fn row(self, inputs: &DeviceRecords) -> &DeviceStraddle {
        &inputs.sidecars.straddles.host_rows()[self.index.row as usize]
    }
}
