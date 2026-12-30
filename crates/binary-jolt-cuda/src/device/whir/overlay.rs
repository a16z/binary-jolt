//! Growth sheets start clear before the executor places family records.
use super::{rows_offset, FoldedWhirError};
use crate::device::context::ProofContext;
use crate::device::ffi::bjg_ingress_fill_row;
use binary_jolt_arith::BitsRow;
use std::mem::size_of;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct IngressFillArgs {
    pub(super) dst: u64,
    pub(super) count: u64,
    pub(super) row: [u64; 4],
}

const _: () = assert!(size_of::<IngressFillArgs>() == 48);

/// Zeroes growth sheets `[native_rows .. total_rows)` directly in device-resident
/// `committed rows`.
pub(crate) fn zero_committed_tail(
    ctx: &ProofContext,
    offset: u64,
    native_rows: usize,
    total_rows: usize,
) -> Result<(), FoldedWhirError> {
    if rows_offset(&ctx.device().plan, total_rows) != Some(offset) || native_rows > total_rows {
        return Err(FoldedWhirError::Binding);
    }
    if total_rows == native_rows {
        return Ok(());
    }
    let row_byte_offset = native_rows
        .checked_mul(size_of::<BitsRow>())
        .and_then(|bytes| offset.checked_add(bytes as u64))
        .ok_or(FoldedWhirError::Geometry)?;
    let end = total_rows
        .checked_mul(size_of::<BitsRow>())
        .and_then(|bytes| offset.checked_add(bytes as u64))
        .ok_or(FoldedWhirError::Geometry)?;
    if end > ctx.device().plan.bytes() {
        return Err(FoldedWhirError::Geometry);
    }
    let dst_off = usize::try_from(row_byte_offset).map_err(|_| FoldedWhirError::Geometry)?;
    let fill_args = IngressFillArgs {
        dst: ctx.device().arena.wrapping_byte_add(dst_off).addr() as u64,
        count: (total_rows - native_rows) as u64,
        row: [0; 4],
    };
    ctx.launch_leases("bjg_ingress_fill_row", std::iter::empty(), |stream| {
        // SAFETY: `fill_args.dst` spans `[native_rows .. total_rows)` in `committed rows`.
        unsafe { bjg_ingress_fill_row((&raw const fill_args).cast(), stream) }
    })
    .map_err(FoldedWhirError::from)
}
