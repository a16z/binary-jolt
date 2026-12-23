//! The Binary Jolt zero-knowledge verifier. It replays the stage verifier on
//! values hidden by one-time pads, checks the proof that the recorded checks
//! hold, and opens the hiding commitment. It depends on no prover crate, so it
//! builds wherever `binary-jolt-verifier` builds, including the zkVM guest.

#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]
#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

mod tag;

pub use tag::tag;
