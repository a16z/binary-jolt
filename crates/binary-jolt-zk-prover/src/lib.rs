//! The Binary Jolt zero-knowledge prover. It drives the existing prover stages
//! with a seed, adds a one-time pad to every element it sends, proves the
//! recorded checks on hidden values, and commits and opens with the hiding
//! commitment through `binary-jolt-pcs`.

#![forbid(unsafe_code)]

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a panic is how a test fails"
)]
mod differential;
mod hiding;
mod pads;
pub mod residual;
mod seed;

pub use hiding::{Hiding, HidingError};
pub use pads::{pads, PadError, Padding};
pub use seed::{
    Boundary, CommitmentOrdinal, Event, EventOrdinal, Seed, Session, StateSalt, StreamError,
    Streams, TreeLevel, BRIDGE_CELLS,
};
