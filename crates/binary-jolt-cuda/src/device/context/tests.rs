use super::{Arc, ContextInner, DeviceInner, GpuError, Mutex, ProofContext, Submission};
use crate::device::ArenaPlan;
use std::error::Error;

impl ProofContext {
    // Use only the lease table. No device storage backs these addresses.
    pub(crate) fn for_lease_test(plan: ArenaPlan) -> Self {
        let device = Arc::new(DeviceInner::empty(0, 0, plan));
        Self {
            inner: Arc::new(ContextInner {
                state: Arc::new(Mutex::new(Submission::new(device.plan.tables.len()))),
                whir: Arc::default(),
                timeline: Mutex::default(),
                device,
            }),
        }
    }
}

// keep: (a) a real CUDA error becomes the proof's sticky sync error
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn cuda_fault_is_sticky() -> Result<(), Box<dyn Error>> {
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

// keep: (b) concurrent consumers binding a deduplicated static_input TableId share one read-only claim
#[cfg(feature = "test-utils")]
#[test]
fn bind_static_table_shares_live_deduplicated_claim() -> Result<(), Box<dyn Error>> {
    use super::OpError;
    use crate::device::budget::fits;
    use crate::device::plan::{PlanBuilder, StaticInput};
    use crate::device::Shape;
    use jolt_field::F128;

    let mut builder = PlanBuilder::new();
    let dedup_a = builder.static_input::<F128>(StaticInput::Fetched, 16, 1..=2, true)?;
    let dedup_b = builder.static_input::<F128>(StaticInput::Fetched, 16, 1..=2, true)?;
    assert_eq!(dedup_a, dedup_b);

    let mut shape = Shape::new(8, 1, Vec::new());
    let first_id = shape.static_input(StaticInput::Fetched, 16, 1..=2)?;

    let ctx = ProofContext::for_lease_test(fits(&shape)?);
    let digest = [0x5Au8; 32];
    let other_digest = [0xA5u8; 32];
    let mut staged = 0usize;

    let a = ctx.bind_static_table(first_id, 16, digest, |_| {
        staged += 1;
        Ok(())
    })?;
    assert!(a.is_read_only());
    let b = ctx.bind_static_table(first_id, 16, digest, |_| {
        staged += 1;
        Ok(())
    })?;
    assert!(b.is_read_only());
    assert!(a.lease.same_claim(&b.lease));
    assert_eq!(staged, 1);

    assert!(matches!(
        ctx.bind_static_table(first_id, 16, other_digest, |_| Ok(())),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    assert!(matches!(
        ctx.bind_static_table(first_id, 8, digest, |_| Ok(())),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    assert!(matches!(
        ctx.reserve(first_id, 16),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));

    drop(a);
    let c = ctx.bind_static_table(first_id, 16, digest, |_| {
        staged += 1;
        Ok(())
    })?;
    assert!(c.lease.same_claim(&b.lease));
    assert_eq!(staged, 1);

    drop(b);
    drop(c);
    let d = ctx.bind_static_table(first_id, 16, other_digest, |_| {
        staged += 1;
        Ok(())
    })?;
    assert_eq!(staged, 2);
    drop(d);
    Ok(())
}
