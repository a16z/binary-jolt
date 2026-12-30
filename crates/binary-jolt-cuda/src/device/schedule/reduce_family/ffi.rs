//! The launcher of `cuda/device/reduce_family.cu`.

use super::FamilyArgs;
use crate::device::ffi::{Handle, Status};

mod raw {
    use super::*;

    extern "C" {
        #[link_name = "bjg_reduce_family"]
        pub(super) fn bjg_reduce_family(
            args: *const FamilyArgs,
            kernel: u32,
            stream: Handle,
        ) -> Status;
    }
}

/// Enqueues launch `kernel` (bind, rows, tables or finish) of one family round.
///
/// # Safety
/// `args` points to arguments whose addresses are live device memory of the
/// lengths the job program reads and writes.
pub(super) unsafe fn bjg_reduce_family(
    args: *const FamilyArgs,
    kernel: u32,
    stream: Handle,
) -> Status {
    crate::device::telemetry::called("bjg_reduce_family");
    // SAFETY: forwarded from the caller; the launcher copies the arguments.
    unsafe { raw::bjg_reduce_family(args, kernel, stream) }
}
