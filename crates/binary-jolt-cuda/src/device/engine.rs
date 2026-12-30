//! Phase P2 schedule-driven GPU sumcheck batch engine.
//!
//! Provides schedule lowering ([`LoweredSchedule`], [`MemberSpec`]), paired arena-shape /
//! live table declarations ([`define_tables!`], [`CoreStorage`]), receipt replay
//! ([`replay_run`], [`replay_run_filtered`]), and the `cuda`-gated checked [`BatchSession`]
//! lifecycle runner ([`BatchSession::execute`], [`MemberHooks`]) over
//! `cuda/engine/{common.cuh,eq.cu,round.cu}`.

mod chunk;
mod decl;
mod ffi;
pub mod outer;
mod plan;
pub mod router_slots;
#[cfg(feature = "cuda")]
mod runner;
mod tables;
#[cfg(test)]
mod tests;

pub use crate::define_tables;
pub use chunk::ChunkStorage;
#[cfg(feature = "cuda")]
pub use chunk::{ChunkReceipt, ChunkTranscript};
pub use decl::{MemberSpec, SummandKind};
pub use ffi::{
    CHUNK_FAULT_OUTER_STATUS, CHUNK_FAULT_SCHEDULE, CHUNK_FAULT_STAGE, MAX_DEGREE,
    MAX_MULTI_SHAPES, MAX_POINT_BITS, MAX_TAIL_ROUNDS, WIRE_SLOTS,
};
pub use outer::{
    bank_fields, outer_member_spec, row_fields, OuterLens, OuterTables, RowPatches, LANE_ROWS,
    OUTER_OUTPUTS, OUTER_ROW_VARS, ROW_PATCH_FIELDS,
};
#[cfg(feature = "cuda")]
pub use outer::{OuterLive, OuterRunTables, OuterStepper, StandaloneOuterHooks};
pub use plan::{
    compute_tail_start, grid_blocks, replay_run, replay_run_filtered, split_point_layout,
    suffix_fields, suffix_windows, CoreStorage, EqWindow, ExitOpPlan, LoweredSchedule,
    PositiveGrind, RoundOpPlan, BLOCK_THREADS, ENGINE_PARTIALS_FIELDS, MAX_BLOCKS, TAIL_PAIRS,
};
pub use router_slots::{RouterSlotsBatch, RouterSlotsPrefix, RouterSlotsRunInputs};
#[cfg(feature = "cuda")]
pub use runner::{
    BatchSession, DirectRoundSpec, EqMode, EqProtection, EqSource, ExternalLaunch,
    ExternalSinkMode, ExternalSinkSpec, FusedGruenSpec, FusedRoundSpec, MemberHooks,
    MultiPlainQuadRoundSpec, MultiPlainQuadShapeSpec, MultiPlainQuadTerminalShape, PolyInput,
    RoundSink, RoundStep, TableAccess, TailGruenSpec, TailMemberSpec, TailTerminalSpec,
};
#[cfg(feature = "cuda")]
pub use tables::reserve_array;
pub use tables::{declare_array, table_bytes};
