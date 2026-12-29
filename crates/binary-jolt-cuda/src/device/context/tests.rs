#[cfg(feature = "cuda")]
use super::GpuError;
use super::{lock, OpError, Placement, RegionLease, Submission, Transfer};
use std::sync::{Arc, Mutex};

// keep: (a) clones share one lease and only its final drop returns the region
#[test]
fn cloned_region_releases_once() -> Result<(), OpError> {
    let state = Arc::new(Mutex::new(Submission::new(1)));
    let placement = Placement {
        offset: 0,
        len: 16,
        bytes: 256,
        shares: Vec::new(),
        adoption: None,
        input: None,
        persistent: false,
    };
    let reserve = || RegionLease::claim(&state, &mut lock(&state), 0, &placement, 256);
    let first = reserve()?;
    let second = first.clone();
    let third = second.clone();
    assert_eq!(first.address(), third.address());
    drop(first);
    drop(second);
    assert!(matches!(reserve(), Err(OpError::Taken { index: 0 })));
    drop(third);
    let reused = reserve()?;
    assert!(matches!(reserve(), Err(OpError::Taken { index: 0 })));
    drop(reused);
    assert!(reserve().is_ok());
    Ok(())
}

// keep: (c) consumers wait for their own pending DMA generation across aliases
#[test]
fn copy_wait_selects_only_relevant_transfers() {
    let mut state = Submission::new(3);
    let tables = [vec![2], Vec::new(), vec![0]].map(|shares| Placement {
        offset: 0,
        len: 16,
        bytes: 256,
        shares,
        adoption: None,
        input: None,
        persistent: false,
    });
    state.uses[0].copy = Some(Transfer { serial: 1, slot: 0 });
    state.uses[1].copy = Some(Transfer { serial: 2, slot: 1 });
    assert_eq!(
        state
            .copy_dependency([0].into_iter(), &tables)
            .map(|copy| copy.slot),
        Some(0)
    );
    assert_eq!(
        state
            .copy_dependency([2].into_iter(), &tables)
            .map(|copy| copy.slot),
        Some(0)
    );
    assert_eq!(
        state
            .copy_dependency([0, 1].into_iter(), &tables)
            .map(|copy| copy.slot),
        Some(1)
    );
    state.compute_waited_copy = 1;
    assert!(state.copy_dependency([2].into_iter(), &tables).is_none());
    state.copy_complete = 2;
    assert!(state.copy_dependency([1].into_iter(), &tables).is_none());
}

// keep: (a) a real CUDA error becomes the proof's sticky sync error
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn cuda_fault_is_sticky() -> Result<(), GpuError> {
    use crate::device::ffi::cuda_set_device;
    use crate::device::{Device, Shape};
    let device = Device::new(0, &Shape::new(0, 1, Vec::new()))?;
    let ctx = device.begin()?;
    let result = ctx.selected(|_, state| {
        // SAFETY: CUDA reports an invalid ordinal as an error status.
        state.check("cudaSetDevice", unsafe { cuda_set_device(i32::MAX) })
    });
    assert!(matches!(result, Err(GpuError::Device(_))));
    assert_eq!(ctx.sync(), result);
    Ok(())
}
