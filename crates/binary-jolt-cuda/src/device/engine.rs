//! Phase P2 declaration-driven GPU sumcheck batch engine.
//!
//! Provides the shared declarative batch model ([`BatchDecl`] / [`MemberDecl`] /
//! [`Expr`]), schedule lowerer and receipt codec ([`LoweredSchedule`]), core FFI
//! ABI structs and constants, and the [`BatchSession`] lifecycle runner over
//! `cuda/engine/{common.cuh,eq.cu,round.cu}`.

mod decl;
mod error;
mod ffi;
mod plan;
mod runner;
#[cfg(test)]
mod tests;

pub use decl::{
    BatchDecl, BindOrder, EvalDecl, Expr, MemberDecl, PhaseDecl, PhaseKind, PointRef, ScalarRef,
    Strategy, SummandKind, TableRef, MAX_MEMBERS,
};
pub use error::EngineError;
pub use ffi::{
    BatchState, EngineCommand, EqJob, FusedRoundArgs, MemberState, RawF128, RoundSink,
    ScheduleOpsArgs, SpongeState, TailArgs, TailMember, ABSENT, FUSED_WRITE_OUT, FUSED_ZERO_HIGH,
    MAX_POINT_BITS, MAX_TAIL_ROUNDS, SINK_AT_ONE, SINK_CLAIM_KNOWN, SINK_DEG2_CACHED,
    SINK_DEG2_DIRECT, SINK_DEG2_PACKED, SINK_FINISH_ROUND, SINK_GRUEN_CUBIC, SINK_GRUEN_FIRST,
    SINK_GRUEN_QUARTIC, SINK_GRUEN_RESIDENT_ZERO, SINK_RESET_WIRE, TAIL_PRESENT, TAIL_STARTS_GRUEN,
};
pub use plan::{
    compute_tail_start, grid_blocks, split_point_layout, suffix_fields, suffix_windows, EqWindow,
    LoweredSchedule, PositiveGrind, RoundOpPlan, BLOCK_THREADS, MAX_BLOCKS, TAIL_PAIRS,
};
pub use runner::{
    BatchSession, CoreStorage, EqMode, EqProtection, EqSource, TableLease, ENGINE_PARTIALS_FIELDS,
};
