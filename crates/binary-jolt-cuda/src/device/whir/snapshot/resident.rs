//! Device-resident checkpoint validation, outgoing snapshot packing,
//! scheduled identity graph transfer, and two-copy worker certificate wire
//! assembly.

use std::ffi::c_void;
#[cfg(all(test, feature = "test-utils"))]
use std::mem::size_of;

use binary_jolt_prover::continuation::worker_authorization_digest as prover_worker_authorization_digest;
#[cfg(test)]
use binary_jolt_verifier::advice::{AdviceError, AdviceIdentity, AdviceRegion};
#[cfg(test)]
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::snapshot::{SnapshotContext, SnapshotRequest};
#[cfg(test)]
use binary_jolt_verifier::snapshot::{SnapshotError, SnapshotIdentity};
#[cfg(test)]
use binary_jolt_verifier::whir::params::Schedule;
#[cfg(test)]
use binary_jolt_verifier::whir::wire::WhirCommitment;
use jolt_field::F128;
use thiserror::Error;

#[cfg(all(test, feature = "test-utils"))]
use crate::device::budget::MAX_CHECKPOINTS_PER_CUT;
use crate::device::budget::WORKER_AUTH_BYTES;
use crate::device::ffi::{bjg_c2_pack_advice, bjg_c2_pack_snapshot};
#[cfg(test)]
use crate::device::schedule::joint_abi::{PlanBinding, ProofGeneration};
use crate::device::{DeviceTable, GpuError, ProofContext};

#[cfg(all(test, feature = "test-utils"))]
pub const C2_VALIDATE_FAILURE_BIT: u32 = 1 << 4;
pub const C2_PACK_FAILURE_BIT: u32 = 1 << 5;
pub const C2_ADVICE_PACK_FAILURE_BIT: u32 = 1 << 6;
#[cfg(all(test, feature = "test-utils"))]
pub const PRODUCTION_MAX_SEGMENT_ROWS: u64 = 1_024;
#[cfg(test)]
pub const MAX_IDENTITY_COPY_NODES: usize = 2;

#[cfg(all(test, feature = "test-utils"))]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceCheckpoint {
    /// `x1..x31` at `[0..31)`, `x32` at `[31]`.
    pub registers: [u64; 32],
    pub pc: u64,
    pub row: u64,
    pub tape_cursor: u64,
    pub word_zero: u64,
    pub port_cursor: u64,
    pub post_cursor: u64,
    pub output_len: u64,
    pub flags: u64,
}
#[cfg(all(test, feature = "test-utils"))]
const _: () = assert!(size_of::<SourceCheckpoint>() == 320);

#[cfg(all(test, feature = "test-utils"))]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreCheckpoint {
    /// `x0 = 0` at `[0]`, `x1..x31` at `[1..32)`.
    pub registers: [u64; 32],
    pub word_zero: u64,
    pub tape_offset: u64,
}
#[cfg(all(test, feature = "test-utils"))]
const _: () = assert!(size_of::<CoreCheckpoint>() == 272);

#[cfg(all(test, feature = "test-utils"))]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ValidationSummary {
    pub x32: u64,
    pub abs_row: u64,
    pub rebased_port: u64,
    pub rebased_post: u64,
}
#[cfg(all(test, feature = "test-utils"))]
const _: () = assert!(size_of::<ValidationSummary>() == 32);

#[cfg(all(test, feature = "test-utils"))]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ValidateArgs {
    pub source: *const SourceCheckpoint,
    pub replacements: *const SourceCheckpoint,
    pub cores: *mut CoreCheckpoint,
    pub summaries: *mut ValidationSummary,
    pub failure_latch: *mut u32,
    pub checkpoint_count: u64,
    pub interior_count: u64,
    pub cut_row_origin: u64,
    pub cut_tape_origin: u64,
    pub cut_port_origin: u64,
    pub cut_post_origin: u64,
    pub cut_rows_end: u64,
    pub cut_tape_end: u64,
    pub cut_port_end: u64,
    pub cut_post_end: u64,
    pub expected_entry_x32: u64,
    pub expected_exit_x32: u64,
    pub max_segment_rows: u64,
    pub replacement_index: [u32; 2],
    pub replacement_count: u32,
    pub failure_bit: u32,
}
#[cfg(all(test, feature = "test-utils"))]
const _: () = assert!(size_of::<ValidateArgs>() == 160);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PackSnapshotArgs {
    pub final_ram: *const u64,
    pub packed_rows: *mut u64,
    pub out_used_words: *mut u64,
    pub failure_latch: *mut u32,
    pub ram_words: u64,
    pub snapshot_words: u64,
    pub expected_exponent: u32,
    pub failure_bit: u32,
}
const _: () = assert!(size_of::<PackSnapshotArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AdvicePackArgs {
    pub framed_bytes: *const u8,
    pub packed_rows: *mut u64,
    pub failure_latch: *mut u32,
    pub byte_length: u64,
    pub padded_words: u64,
    pub failure_bit: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<AdvicePackArgs>() == 48);

#[cfg(all(test, feature = "test-utils"))]
extern "C" {
    fn bjg_c2_validate_checkpoints_host(args: *const ValidateArgs);
    fn bjg_c2_pack_snapshot_host(args: *const PackSnapshotArgs);
    fn bjg_c2_pack_advice_host(args: *const AdvicePackArgs);
}

/// Logical validation traffic `B = 592t + S_write + S_read + B_other`.
#[cfg(all(test, feature = "test-utils"))]
pub const fn validation_traffic_bytes(
    checkpoints: u64,
    summary_stride_bytes: u64,
    other_bytes: u64,
) -> Option<u64> {
    let Some(core_io) = checkpoints.checked_mul(592) else {
        return None;
    };
    let Some(summary_io) = checkpoints.checked_mul(summary_stride_bytes) else {
        return None;
    };
    let Some(summary_rw) = summary_io.checked_mul(2) else {
        return None;
    };
    let Some(total) = core_io.checked_add(summary_rw) else {
        return None;
    };
    total.checked_add(other_bytes)
}

#[derive(Debug, Error)]
pub enum C2Error {
    #[error("C2 checkpoint validation rejected: {reason}")]
    Validation { reason: &'static str },
    #[cfg(test)]
    #[error("C2 identity transfer invalid: {reason}")]
    Identity { reason: &'static str },
    #[cfg(test)]
    #[error("C2 Stage B binding mismatch: {reason}")]
    Binding { reason: &'static str },
    #[error("C2 worker authorization digest or adjacency mismatch")]
    Authorization,
    #[cfg(test)]
    #[error(transparent)]
    Advice(#[from] AdviceError),
    #[cfg(test)]
    #[error(transparent)]
    Snapshot(#[from] SnapshotError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Submits device outgoing snapshot packing and extent reduction (`cuda.c.pack`).
pub fn submit_pack_snapshot<'a>(
    ctx: &ProofContext,
    args: &PackSnapshotArgs,
    tables: impl Iterator<Item = &'a DeviceTable<F128>> + Clone,
) -> Result<(), C2Error> {
    if args.failure_bit == 0
        || !(5..=31).contains(&args.expected_exponent)
        || args.snapshot_words != 1_u64 << args.expected_exponent
        || (cfg!(feature = "cuda")
            && (args.packed_rows.is_null()
                || args.out_used_words.is_null()
                || args.failure_latch.is_null()
                || (args.ram_words > 0 && args.final_ram.is_null())))
    {
        return Err(C2Error::Validation {
            reason: "snapshot pack exponent, word count, failure mask, or device pointer invalid",
        });
    }
    let _span = tracing::info_span!("cuda.c.pack").entered();
    ctx.launch("cuda.c.pack", tables, |stream| {
        // SAFETY: caller bound `final_ram`, `packed_rows`, `out_used_words`, and `failure_latch`.
        unsafe { bjg_c2_pack_snapshot((&raw const *args).cast::<c_void>(), stream) }
    })?;
    Ok(())
}

/// Submits device genesis advice packing (`cuda.c.advice_pack`).
pub fn submit_pack_advice<'a>(
    ctx: &ProofContext,
    args: &AdvicePackArgs,
    tables: impl Iterator<Item = &'a DeviceTable<F128>> + Clone,
) -> Result<(), C2Error> {
    if args.failure_bit == 0
        || args.byte_length == 0
        || !args.padded_words.is_power_of_two()
        || args.padded_words < 32
        || args.byte_length.div_ceil(8) > args.padded_words
        || (cfg!(feature = "cuda")
            && (args.framed_bytes.is_null()
                || args.packed_rows.is_null()
                || args.failure_latch.is_null()))
    {
        return Err(C2Error::Validation {
            reason: "advice pack byte length, padded word count, failure mask, or device pointer invalid",
        });
    }
    let _span = tracing::info_span!("cuda.c.advice_pack").entered();
    ctx.launch("cuda.c.advice_pack", tables, |stream| {
        // SAFETY: caller bound `framed_bytes`, `packed_rows`, and `failure_latch` to `ctx`.
        unsafe { bjg_c2_pack_advice((&raw const *args).cast::<c_void>(), stream) }
    })?;
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
pub fn run_validate_checkpoints_host(
    args: &ValidateArgs,
    production_bound: bool,
) -> Result<(), C2Error> {
    if production_bound
        && (args.checkpoint_count == 0
            || args.checkpoint_count as usize > MAX_CHECKPOINTS_PER_CUT
            || args.max_segment_rows == 0
            || args.max_segment_rows > PRODUCTION_MAX_SEGMENT_ROWS)
    {
        return Err(C2Error::Validation {
            reason: "checkpoint count or max segment rows exceeds production bound",
        });
    }
    // SAFETY: host test supplies valid slices covering all extents in `args`.
    unsafe { bjg_c2_validate_checkpoints_host(args) };
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
pub fn run_pack_snapshot_host(args: &PackSnapshotArgs) {
    // SAFETY: host test supplies valid slices covering all extents in `args`.
    unsafe { bjg_c2_pack_snapshot_host(args) };
}

#[cfg(all(test, feature = "test-utils"))]
pub fn run_pack_advice_host(args: &AdvicePackArgs) {
    // SAFETY: host test supplies valid slices covering all extents in `args`.
    unsafe { bjg_c2_pack_advice_host(args) };
}

/// Accounting for identities read back during the first-pass WHIR commit
/// (`device/whir.rs` root download at `tree.end() - 32` and, for Johnson
/// schedules, commit-sample download at `answers`) with zero duplicate Stage B
/// readback.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentityTransferResult {
    pub advice: Option<AdviceIdentity>,
    pub outgoing_snapshot: Option<SnapshotIdentity>,
    pub transferred_bytes: usize,
    pub oracles: usize,
    pub nodes: usize,
    pub waits: usize,
}

#[cfg(test)]
impl IdentityTransferResult {
    pub fn from_committed(
        role: Role,
        advice: Option<AdviceIdentity>,
        outgoing_snapshot: Option<SnapshotIdentity>,
    ) -> Result<Self, C2Error> {
        if role.has_input() && advice.is_some() {
            return Err(C2Error::Identity {
                reason: "imported role cannot commit genesis advice",
            });
        }
        if role.has_output() != outgoing_snapshot.is_some() {
            return Err(C2Error::Identity {
                reason: "outgoing snapshot presence disagrees with cut role",
            });
        }
        let mut transferred_bytes = 0usize;
        let mut oracles = 0usize;
        let mut nodes = 0usize;
        if let Some(id) = &advice {
            let schedule = id.region().schedule()?;
            let samples = schedule.commit_samples();
            if id.commitment().samples.len() != samples {
                return Err(C2Error::Identity {
                    reason: "advice identity sample count disagrees with schedule",
                });
            }
            transferred_bytes += WhirCommitment::canonical_length(&schedule);
            oracles += 1;
            nodes += 1 + usize::from(samples > 0);
        }
        if let Some(id) = outgoing_snapshot {
            let schedule =
                Schedule::snapshot(id.geometry()?.log_rows).map_err(|_| C2Error::Identity {
                    reason: "invalid snapshot schedule",
                })?;
            let samples = schedule.commit_samples();
            let actual = id.samples().map_or(0, |s| s.len());
            if actual != samples {
                return Err(C2Error::Identity {
                    reason: "snapshot identity sample count disagrees with schedule",
                });
            }
            transferred_bytes += WhirCommitment::canonical_length(&schedule);
            oracles += 1;
            nodes += 1 + usize::from(samples > 0);
        }
        Ok(Self {
            advice,
            outgoing_snapshot,
            transferred_bytes,
            oracles,
            nodes,
            waits: nodes,
        })
    }
}

/// Stage B binding reservation verified before emitting any commitment preamble.
/// Binds source generation and complete resident identities (region/n, root,
/// and commit samples) alongside plan and proof generation so stale sources or
/// mismatched roots/samples are rejected.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBBinding {
    pub plan: PlanBinding,
    pub proof_generation: ProofGeneration,
    pub source_generation: u64,
    pub expected_advice: Option<AdviceIdentity>,
    pub expected_outgoing_snapshot: Option<SnapshotIdentity>,
}

#[cfg(test)]
impl StageBBinding {
    pub fn verify_completion(
        &self,
        observed_plan: PlanBinding,
        observed_advice_region: Option<AdviceRegion>,
        observed_proof_gen: ProofGeneration,
        observed_source_gen: u64,
        identities: &IdentityTransferResult,
    ) -> Result<(), C2Error> {
        if observed_plan != self.plan
            || observed_proof_gen != self.proof_generation
            || observed_source_gen != self.source_generation
        {
            return Err(C2Error::Binding {
                reason: "plan, proof generation, or source generation changed after Stage A",
            });
        }
        if self.plan.role.has_input() && self.expected_advice.is_some() {
            return Err(C2Error::Binding {
                reason: "imported role cannot bind genesis advice identity",
            });
        }
        if self.expected_advice.as_ref().map(AdviceIdentity::region) != observed_advice_region {
            return Err(C2Error::Binding {
                reason: "advice identity region disagrees with admitted lease",
            });
        }
        if self.plan.role.has_output() != self.expected_outgoing_snapshot.is_some() {
            return Err(C2Error::Binding {
                reason: "outgoing snapshot binding disagrees with cut role",
            });
        }
        if self.plan.role.has_output() != self.plan.snapshot_out_log_words.is_some()
            || self.expected_outgoing_snapshot.map(|id| id.n()) != self.plan.snapshot_out_log_words
        {
            return Err(C2Error::Binding {
                reason: "outgoing snapshot exponent disagrees with admitted plan",
            });
        }
        let valid_waits = if identities.nodes == 0 {
            identities.waits == 0
        } else {
            identities.waits >= 1 && identities.waits <= identities.nodes
        };
        if identities.oracles > MAX_IDENTITY_COPY_NODES
            || identities.nodes > 2 * MAX_IDENTITY_COPY_NODES
            || !valid_waits
        {
            return Err(C2Error::Binding {
                reason: "identity transfer exceeded oracle, span, or completion-wait bounds",
            });
        }
        if self.plan.role == Role::Last
            && (identities.transferred_bytes != 0
                || identities.oracles != 0
                || identities.nodes != 0
                || identities.waits != 0)
        {
            return Err(C2Error::Binding {
                reason: "Role::Last must perform zero identity transfer and zero waits",
            });
        }
        if identities.advice.as_ref() != self.expected_advice.as_ref() {
            return Err(C2Error::Binding {
                reason: "completed advice identity (region, root, or samples) disagrees with Stage B binding",
            });
        }
        if identities.outgoing_snapshot != self.expected_outgoing_snapshot {
            return Err(C2Error::Binding {
                reason: "completed outgoing snapshot identity (n, root, or samples) disagrees with Stage B binding",
            });
        }
        Ok(())
    }
}

/// Computes the 32-byte domain-separated, length-framed SHA3-256 worker
/// authorization digest by calling the single prover owner.
pub fn worker_authorization_digest(
    context: &SnapshotContext,
    generation: u64,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
) -> Result<[u8; 32], C2Error> {
    let digest = prover_worker_authorization_digest(context, generation, out, input, seals)
        .map_err(|_| C2Error::Authorization)?;
    debug_assert_eq!(digest.len() as u64, WORKER_AUTH_BYTES);
    Ok(digest)
}
