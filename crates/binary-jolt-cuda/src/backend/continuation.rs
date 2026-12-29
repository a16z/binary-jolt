mod advice;
mod snapshot;

pub use snapshot::SnapshotSlotInit;
pub(crate) use snapshot::{finish_snapshot_contexts, SnapshotRegistry};

#[cfg(all(test, feature = "cuda"))]
mod tests;
