//! The Binary Jolt zero-knowledge prover. It drives the existing prover stages
//! with a seed, adds a one-time pad to every element it sends, proves the
//! recorded checks on hidden values, and commits and opens with the hiding
//! commitment through `binary-jolt-pcs`.

#![forbid(unsafe_code)]

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::print_stdout,
    reason = "a panic is how a test fails, and the test prints its count table"
)]
mod differential;
pub mod residual;
mod seed;

pub use seed::{
    Boundary, CommitmentOrdinal, Event, EventOrdinal, Seed, Session, StateSalt, StreamError,
    Streams, TreeLevel, BRIDGE_CELLS,
};
