//! Trace sizing shared by the recursion node provers in `binary-jolt-recursion` and the census.
#![expect(non_snake_case, reason = "dimension names follow the cycle layout")]

use binary_jolt_arith::{
    family::capacity::{RecordEntries, RecordType},
    padded_len, BitsRow, Bytecode, CycleFacts,
};
use binary_jolt_isa::SourceTraceRow;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_trace::Execution;
use binary_jolt_verifier::{
    advice::AdviceRegion, join::union::NODE_TRACE_MAX_LOG, key::ProgramMetadata,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryLayout};
use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

/// Host memory the CPU node prover may spend on trace collection through the witness.
pub const HOST_BYTES: u64 = 48_u64 << 30;

/// Rows a node trace may reach on any prover.
pub(crate) const TRACE_CAP: usize = 1 << NODE_TRACE_MAX_LOG;

/// Bytes one padded row costs from source collection through the CPU witness.
pub const fn bytes_per_row() -> u64 {
    (size_of::<SourceTraceRow>()
        + size_of::<CycleFacts>()
        + size_of::<BitsRow>()
        + TraceLayout::TRACE_WORDS * size_of::<u64>()
        + size_of::<u128>()) as u64
}

/// [`TRACE_CAP`], lowered so that the CPU collection model fits in [`HOST_BYTES`].
pub fn host_row_cap() -> usize {
    usize::try_from(HOST_BYTES / bytes_per_row()).map_or(TRACE_CAP, |rows| rows.min(TRACE_CAP))
}

#[derive(Debug, PartialEq, Eq)]
pub enum NodeRowsError {
    Overflow,
    AboveShape { log_T: u8, largest: u8 },
    AboveCap { rows: usize, cap: usize },
    NoStall { pc: u64 },
}

impl Display for NodeRowsError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Overflow => write!(f, "node trace length overflows"),
            Self::AboveShape { log_T, largest } => write!(
                f,
                "node trace needs T{log_T}, above the largest accepted T{largest}"
            ),
            Self::AboveCap { rows, cap } => {
                write!(
                    f,
                    "node trace of {rows} padded rows exceeds the {cap}-row cap"
                )
            }
            Self::NoStall { pc } => write!(f, "node trace ends at {pc:#x}, not at a halt"),
        }
    }
}

impl Error for NodeRowsError {}

/// The smallest power of two that fits the execution and both row limits.
pub fn node_exponent(expanded_rows: usize, row_cap: usize) -> Result<u8, NodeRowsError> {
    let rows = padded_len(expanded_rows).ok_or(NodeRowsError::Overflow)?;
    let log_T = u8::try_from(rows.ilog2()).map_err(|_| NodeRowsError::Overflow)?;
    if log_T > NODE_TRACE_MAX_LOG {
        return Err(NodeRowsError::AboveShape {
            log_T,
            largest: NODE_TRACE_MAX_LOG,
        });
    }
    if rows > row_cap {
        return Err(NodeRowsError::AboveCap { rows, cap: row_cap });
    }
    Ok(log_T)
}

/// Cover the accessed words, committed image and full supplied advice.
pub fn ram_exponent(
    layout: &MemoryLayout,
    metadata: &ProgramMetadata,
    region: AdviceRegion,
    highest: Option<u64>,
) -> Result<u8, NodeRowsError> {
    let high = highest.unwrap_or(RAM_START_ADDRESS).max(RAM_START_ADDRESS);
    let words = layout
        .remapped_word_address(high)
        .map_err(|_| NodeRowsError::Overflow)?
        .checked_add(1)
        .ok_or(NodeRowsError::Overflow)?
        .max(metadata.image_start + (1_u64 << metadata.geometry.log_image_words()))
        .max(region.start_word() + region.byte_length().div_ceil(8))
        .max(1 << metadata.profile.configuration().min_log_ram());
    let size = words
        .checked_next_power_of_two()
        .ok_or(NodeRowsError::Overflow)?;
    u8::try_from(size.ilog2()).map_err(|_| NodeRowsError::Overflow)
}

/// Appends the adapter's stall row until `execution` has `2^log_T` rows. The stall names only
/// `x0` and touches no RAM, so RAM size and Keccak records do not change. A longer execution is
/// left for the caller's length check.
// The better home is a minimum exponent in `binary_jolt_trace::adapt_with_keccak_records`.
pub fn pad_execution(
    execution: &mut Execution,
    bytecode: &Bytecode,
    log_T: u8,
) -> Result<(), NodeRowsError> {
    let rows = padded_rows(log_T)?;
    if rows > TRACE_CAP {
        return Err(NodeRowsError::AboveCap {
            rows,
            cap: TRACE_CAP,
        });
    }
    if let Some(missing) = rows.checked_sub(execution.facts.len()).filter(|&n| n > 0) {
        let pc = execution.final_pc();
        let stall = CycleFacts::stall(bytecode, pc).ok_or(NodeRowsError::NoStall { pc })?;
        execution.facts.reserve_exact(missing);
        execution.facts.extend(std::iter::repeat_n(stall, missing));
    }
    Ok(())
}

fn padded_rows(log_T: u8) -> Result<usize, NodeRowsError> {
    1_usize
        .checked_shl(u32::from(log_T))
        .ok_or(NodeRowsError::Overflow)
}

/// Child proof dimensions that determine the node verifier work without executing the guest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChildRowShape {
    pub(crate) log_T: u8,
    pub(crate) proof_bytes: usize,
    pub(crate) certificate_bytes: usize,
    pub(crate) keccak_capacity_sum: u64,
    pub(crate) m_capacity_sum: u64,
    pub(crate) bigint_flavours: u32,
    pub(crate) bigint_capacity_sum: u64,
    pub(crate) straddle_classes: u32,
}

impl ChildRowShape {
    pub(crate) fn from_records(
        log_T: u8,
        records: &RecordEntries,
        proof_bytes: usize,
        certificate_bytes: usize,
    ) -> Self {
        let mut shape = Self {
            log_T,
            proof_bytes,
            certificate_bytes,
            ..Self::default()
        };
        for entry in records {
            let cap = u64::from(entry.capacity());
            match entry.ty() {
                RecordType::Keccak(_) => {
                    shape.keccak_capacity_sum = shape.keccak_capacity_sum.saturating_add(cap);
                }
                RecordType::M(_) => {
                    shape.m_capacity_sum = shape.m_capacity_sum.saturating_add(cap);
                }
                RecordType::Bigint(_) => {
                    shape.bigint_flavours = shape.bigint_flavours.saturating_add(1);
                    shape.bigint_capacity_sum = shape.bigint_capacity_sum.saturating_add(cap);
                }
                RecordType::StraddleLoad(_) | RecordType::StraddleStore(_) => {
                    shape.straddle_classes = shape.straddle_classes.saturating_add(1);
                }
                RecordType::GfMultiply(_) | RecordType::CarrylessMultiply(_) => {}
            }
        }
        shape
    }
}

// Conservative lower bound calibrated below measured node trace counts across
// Xbigint base chunks, non-bigint tails, and recursive joins so pre-splitting
// catches overflowing groups without false splits.
const FIXED_NODE_ROWS_LB: usize = 200_000;
const ROWS_PER_PROOF_BYTE_LB: usize = 5;
const ROWS_PER_CERT_BYTE_LB: usize = 9;
const ROWS_PER_LOG_T_LB: usize = 120_000;
const ROWS_PER_KECCAK_BIT_LB: usize = 45_000;
const ROWS_PER_M_BIT_LB: usize = 230_000;
const BIGINT_FIXED_ROWS_LB: usize = 6_500_000;
const ROWS_PER_BIGINT_FLAVOUR_LB: usize = 210_000;
const ROWS_PER_BIGINT_BIT_LB: usize = 70_000;
const ROWS_PER_STRADDLE_CLASS_LB: usize = 60_000;

fn bit_len(value: u64) -> usize {
    value.bit_width() as usize
}

/// Conservative lower bound on expanded node rows spent verifying `child`.
pub(crate) fn estimate_child_rows_lower_bound(child: &ChildRowShape) -> usize {
    let bigint = if child.bigint_flavours > 0 {
        BIGINT_FIXED_ROWS_LB
            .saturating_add(
                (child.bigint_flavours as usize).saturating_mul(ROWS_PER_BIGINT_FLAVOUR_LB),
            )
            .saturating_add(
                bit_len(child.bigint_capacity_sum).saturating_mul(ROWS_PER_BIGINT_BIT_LB),
            )
    } else {
        0
    };
    child
        .proof_bytes
        .saturating_mul(ROWS_PER_PROOF_BYTE_LB)
        .saturating_add(
            child
                .certificate_bytes
                .saturating_mul(ROWS_PER_CERT_BYTE_LB),
        )
        .saturating_add(usize::from(child.log_T).saturating_mul(ROWS_PER_LOG_T_LB))
        .saturating_add(bit_len(child.keccak_capacity_sum).saturating_mul(ROWS_PER_KECCAK_BIT_LB))
        .saturating_add(bit_len(child.m_capacity_sum).saturating_mul(ROWS_PER_M_BIT_LB))
        .saturating_add(bigint)
        .saturating_add(
            (child.straddle_classes as usize).saturating_mul(ROWS_PER_STRADDLE_CLASS_LB),
        )
}

/// Conservative lower bound on expanded node rows for a group of children.
pub(crate) fn estimate_node_rows_lower_bound(children: &[ChildRowShape]) -> usize {
    if children.is_empty() {
        return 0;
    }
    children.iter().fold(FIXED_NODE_ROWS_LB, |total, child| {
        total.saturating_add(estimate_child_rows_lower_bound(child))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(
        log_T: u8,
        proof_bytes: usize,
        certificate_bytes: usize,
        keccak_capacity_sum: u64,
        m_capacity_sum: u64,
        bigint: (u32, u64),
        straddle_classes: u32,
    ) -> ChildRowShape {
        ChildRowShape {
            log_T,
            proof_bytes,
            certificate_bytes,
            keccak_capacity_sum,
            m_capacity_sum,
            bigint_flavours: bigint.0,
            bigint_capacity_sum: bigint.1,
            straddle_classes,
        }
    }

    // keep: (c) child-shape row lower bound separates overflowing Xbigint leaves from fitting groups
    #[test]
    fn child_shape_lower_bound_separates_overflows_and_fits() {
        let cap = TRACE_CAP;
        // Measured shapes from block 26437503 (563b40d): [0, 4] overflows, [0, 2] and [2, 4] fit.
        let b26437503 = [
            shape(26, 699_800, 0, 98_304, 354_432, (6, 381_824), 25),
            shape(26, 578_144, 275_091, 7_168, 639_088, (6, 185_424), 20),
            shape(26, 559_464, 274_803, 40_960, 469_120, (4, 34_008), 24),
            shape(21, 456_560, 274_069, 5_120, 40, (0, 0), 16),
        ];
        assert!(estimate_node_rows_lower_bound(&b26437503) > cap);
        assert!(estimate_node_rows_lower_bound(&b26437503[0..2]) <= cap);
        assert!(estimate_node_rows_lower_bound(&b26437503[2..4]) <= cap);

        // Measured shapes from block 26437503 (4xT26 Xbigint): [0, 3] overflows, [0, 1] and [1, 3] fit.
        let full_xbigint = [
            shape(26, 694_744, 0, 98_304, 148_746, (4, 792_192), 25),
            shape(26, 578_720, 276_211, 5_120, 538_784, (6, 212_160), 20),
            shape(26, 559_040, 275_507, 6_144, 508_096, (4, 68_016), 19),
        ];
        assert!(estimate_node_rows_lower_bound(&full_xbigint) > cap);
        assert!(estimate_node_rows_lower_bound(&full_xbigint[0..1]) <= cap);
        assert!(estimate_node_rows_lower_bound(&full_xbigint[1..3]) <= cap);

        let no_bigint_four = [
            shape(26, 695_000, 0, 24_576, 500_000, (0, 0), 25),
            shape(26, 580_000, 275_000, 24_576, 500_000, (0, 0), 25),
            shape(26, 580_000, 275_000, 24_576, 500_000, (0, 0), 25),
            shape(26, 580_000, 275_000, 24_576, 500_000, (0, 0), 25),
        ];
        assert!(estimate_node_rows_lower_bound(&no_bigint_four) <= cap);

        let rec_four = [shape(26, 640_000, 0, 12_288, 400_000, (0, 0), 25); 4];
        assert!(estimate_node_rows_lower_bound(&rec_four) <= cap);
    }
}
