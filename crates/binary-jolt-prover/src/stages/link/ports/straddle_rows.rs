use super::straddle::{live_reads, StraddleRead};
use super::PortRecord;
use std::sync::Arc;

#[derive(Debug, PartialEq)]
enum Storage {
    Host(Arc<Vec<PortRecord>>, Arc<Vec<StraddleRead>>),
    Placed { ranks: usize, live: usize },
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

    pub(super) fn resident(ranks: usize, live: usize) -> Self {
        Self(Arc::new(Storage::Placed { ranks, live }))
    }

    pub(crate) fn placed(&self) -> bool {
        matches!(&*self.0, Storage::Placed { .. })
    }

    pub fn len(&self) -> usize {
        match &*self.0 {
            Storage::Host(rows, _) => rows.len(),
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
            Storage::Placed { live, .. } => *live,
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
            Storage::Placed { .. } => None,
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
            Storage::Placed { .. } => false,
        }
    }

    pub(crate) fn active_count(&self) -> usize {
        match &*self.0 {
            Storage::Host(rows, _) => rows.iter().filter(|r| r.flavour.is_some()).count(),
            Storage::Placed { live, .. } => *live,
        }
    }

    pub(crate) fn ordinal(&self, rank: usize) -> Option<usize> {
        match &*self.0 {
            Storage::Host(_, reads) => reads[rank].ordinal,
            Storage::Placed { .. } => None,
        }
    }

    pub(crate) fn cycle(&self, rank: usize) -> Option<usize> {
        Some(match &*self.0 {
            Storage::Placed { .. } => return None,
            Storage::Host(rows, _) => rows[rank].cycle,
        })
    }

    pub(crate) fn read(&self, rank: usize) -> Option<StraddleRead> {
        Some(match &*self.0 {
            Storage::Placed { .. } => return None,
            Storage::Host(_, reads) => reads[rank],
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
        }
    }

    /// Only the host band writer and host port engine require owned lane vectors.
    pub(crate) fn port_records(&self) -> Option<Arc<Vec<PortRecord>>> {
        Some(match &*self.0 {
            Storage::Placed { .. } => return None,
            Storage::Host(rows, _) => Arc::clone(rows),
        })
    }
}
