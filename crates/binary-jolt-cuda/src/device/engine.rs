//! Phase P2 declaration-driven GPU sumcheck batch engine.
//!
//! Replaces per-family schedule state machines with one declarative batch model
//! ([`BatchDecl`] / [`MemberDecl`] / [`Expr`]), one unified FFI table, one
//! equality builder, one fused bind-and-evaluate kernel, and one single-CTA tail
//! kernel. Currently instantiated for `spartan.outer` (`RowsFirst` and `BitsLate`)
//! and `memory.read` (`registers_read_checking` + `ram_read_checking` + optional
//! `ram_output_check`).

#[cfg(all(feature = "cuda", feature = "test-utils"))]
pub mod baseline;
#[cfg(all(feature = "cuda", feature = "test-utils"))]
pub mod bisect;
mod decl;
mod error;
mod ffi;
mod memory_read;
mod outer;
mod plan;
mod runner;

pub use decl::{
    eval_spartan_outer_expr, BatchDecl, BindOrder, EvalDecl, Expr, MemberDecl, PhaseDecl,
    PhaseKind, PointRef, ScalarRef, Strategy, SummandKind, TableRef, MAX_MEMBERS,
};
pub use error::EngineError;
pub use memory_read::{
    memory_read_decl, run_memory_read, MemoryReadInputs, MemoryReadShape, RamOutputInputs,
};
pub use outer::{run_spartan_outer, spartan_outer_decl, OuterInputs, OuterShape};
pub use plan::{
    batch_pad_weight, compute_tail_start, gruen_step_no_at_one, itoh_tsujii_inv,
    less_than_point_cpu, protected_mask_cpu, split_point_layout, suffix_fields, suffix_windows,
    summarize_memory_read_plan, summarize_outer_plan, BatchPlanSummary, EqWindow, LoweredSchedule,
    PositiveGrind, RoundOpPlan,
};
pub use runner::{CoreStorage, EngineMetrics, ENGINE_PARTIALS_FIELDS};
