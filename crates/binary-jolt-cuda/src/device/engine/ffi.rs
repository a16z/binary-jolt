//! Generated C FFI table and launch ABI descriptors for `cuda/engine/`.
//!
//! Paired Rust `#[repr(C)]` and C++ structs, compile-time layout assertions, and
//! `extern "C"` entry signatures are generated from one schema in
//! `build/engine_codegen.rs` (`$OUT_DIR/engine_abi.rs` and `$OUT_DIR/engine_abi.cuh`).

use std::mem::{align_of, offset_of, size_of};

use crate::device::DeviceCopy;

include!(concat!(env!("OUT_DIR"), "/engine_abi.rs"));

/// Row variables bound first by `spartan.outer`.
pub const ROW_VARS: usize = 6;

/// Sticky fault bit set in [`ChunkState::fault`] when a batch schedule faults.
pub const CHUNK_FAULT_SCHEDULE: u32 = 1 << 0;
/// Sticky fault bit set when `bj_outer_resident`'s status exceeds the patch limit or signals malformed rows.
pub const CHUNK_FAULT_OUTER_STATUS: u32 = 1 << 1;
/// Sticky fault bit reserved for stage-level device fault checks.
pub const CHUNK_FAULT_STAGE: u32 = 1 << 2;

#[cfg(feature = "cuda")]
mod constants {
    use std::ptr;

    use super::{launch::MultiPlainQuadShape, TailMember, ABSENT};

    pub(crate) const SINK_GRUEN_CUBIC: u32 = 0;
    pub(crate) const SINK_DEG2_DIRECT: u32 = 1;
    pub(crate) const SINK_DIRECT_POLY: u32 = 2;
    pub(crate) const SINK_SAMPLE_EVAL: u32 = 3;
    pub(crate) const SINK_OMITTED_LINEAR: u32 = 4;

    pub(crate) const SINK_RESET_WIRE: u32 = 1 << 0;
    pub(crate) const SINK_FINISH_ROUND: u32 = 1 << 1;
    pub(crate) const SINK_AT_ONE: u32 = 1 << 2;
    pub(crate) const SINK_GRUEN_FIRST: u32 = 1 << 3;
    pub(crate) const SINK_CLAIM_KNOWN: u32 = 1 << 4;
    pub(crate) const SINK_PREWEIGHTED: u32 = 1 << 5;

    pub(crate) const MEMBER_CLAIM_KNOWN: u32 = 1 << 1;

    pub(crate) const FUSED_WRITE_OUT: u32 = 1 << 0;
    pub(crate) const FUSED_ZERO_HIGH: u32 = 1 << 1;

    pub(crate) const MULTI_SHAPE_BIND: u32 = 1 << 0;
    pub(crate) const MULTI_SHAPE_ACTIVE: u32 = 1 << 1;
    pub(crate) const MULTI_SHAPE_TOTAL: u32 = 1 << 2;

    pub(crate) const TAIL_PRESENT: u32 = 1 << 0;
    pub(crate) const TAIL_STARTS_GRUEN: u32 = 1 << 1;

    pub(crate) const ACTION_OPS: u32 = 0;
    pub(crate) const ACTION_DIRECT_SINK: u32 = 1;
    pub(crate) const ACTION_WRITE_CLAIM: u32 = 2;
    pub(crate) const ACTION_COPY_OUTPUT: u32 = 3;
    pub(crate) const ACTION_CHUNK_LOAD: u32 = 4;
    pub(crate) const ACTION_CHUNK_STORE: u32 = 5;
    pub(crate) const ACTION_CHECK_U128_BOUND: u32 = 6;
    pub(crate) const ACTION_CHUNK_FINALIZE: u32 = 7;
    pub(crate) const CHUNK_STORE_WRITE_TRAILER: u32 = 1 << 31;

    impl TailMember {
        /// Returns an inactive member descriptor with zeroed device addresses and [`ABSENT`] slots.
        pub(crate) fn empty() -> Self {
            Self {
                terminal_out_slot: ABSENT,
                terminal_challenge_slot: ABSENT,
                ..Self::default()
            }
        }
    }

    impl MultiPlainQuadShape {
        pub(crate) fn zeroed() -> Self {
            Self {
                fold_in: ptr::null(),
                weight_in: ptr::null(),
                fold_out: ptr::null_mut(),
                weight_out: ptr::null_mut(),
                items: 0,
                first_block: 0,
                blocks: 0,
                mode: 0,
                pad: 0,
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub use launch::RoundSink;
#[cfg(feature = "cuda")]
pub(crate) use {
    constants::{
        ACTION_CHECK_U128_BOUND, ACTION_CHUNK_FINALIZE, ACTION_CHUNK_LOAD, ACTION_CHUNK_STORE,
        ACTION_COPY_OUTPUT, ACTION_DIRECT_SINK, ACTION_OPS, ACTION_WRITE_CLAIM,
        CHUNK_STORE_WRITE_TRAILER, FUSED_WRITE_OUT, FUSED_ZERO_HIGH, MEMBER_CLAIM_KNOWN,
        MULTI_SHAPE_ACTIVE, MULTI_SHAPE_BIND, MULTI_SHAPE_TOTAL, SINK_AT_ONE, SINK_CLAIM_KNOWN,
        SINK_DEG2_DIRECT, SINK_DIRECT_POLY, SINK_FINISH_ROUND, SINK_GRUEN_CUBIC, SINK_GRUEN_FIRST,
        SINK_OMITTED_LINEAR, SINK_PREWEIGHTED, SINK_RESET_WIRE, SINK_SAMPLE_EVAL, TAIL_PRESENT,
        TAIL_STARTS_GRUEN,
    },
    launch::{
        ops, EqJob, FusedRoundArgs, MultiPlainQuadArgs, MultiPlainQuadShape,
        MultiPlainQuadTerminalArgs, OuterDecodeArgs, OuterRowsArgs, OuterTerminalArgs,
        RouterSlotsGatherExitArgs, RouterSlotsGatherRoundArgs, ScheduleOpsArgs, TailArgs,
    },
};
