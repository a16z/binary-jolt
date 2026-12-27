//! Checked proof-generation and plan binding identities for resident snapshots.

use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::HashSuite;

/// Monotonic non-zero proof generation bound outside structural capture keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProofGeneration(pub u64);

/// Checked cut plan identity shared by resident snapshot binding and completion checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanBinding {
    pub layout_generation: u64,
    pub suite: HashSuite,
    pub program_digest: [u8; 32],
    pub key_digest: [u8; 32],
    pub role: Role,
    pub log_t: u32,
    pub committed_sheets: u32,
    pub final_pc: u64,
    pub snapshot_in_log_words: Option<u8>,
    pub snapshot_out_log_words: Option<u8>,
}
