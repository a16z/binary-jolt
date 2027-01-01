use super::{admit, device_halt, fits, GpuError, OpError, Shape};
use crate::device::PlanError;
use crate::CudaError;
use binary_jolt_verifier::statement::Halt;
use std::error::Error;

// keep: (a) a session admits only the allocated shape, unchanged
#[test]
fn session_admits_only_the_allocated_plan() -> Result<(), Box<dyn Error>> {
    let declare = || -> Result<Shape, PlanError> {
        let mut shape = Shape::new(10, 1, Vec::new());
        let _ = shape.table::<u64>(64, 0..=2)?;
        Ok(shape)
    };
    let (mut allocated_shape, foreign) = (declare()?, declare()?);
    let allocated = fits(&allocated_shape)?;
    assert_eq!(allocated.bytes(), fits(&foreign)?.bytes());
    assert_eq!(admit(&allocated, &allocated_shape, None), Ok(()));
    assert_eq!(
        admit(&allocated, &allocated_shape, Some(&allocated)),
        Ok(())
    );
    let refused = Err(GpuError::Op(OpError::ForeignPlan));
    assert_eq!(admit(&allocated, &foreign, None), refused);
    assert_eq!(admit(&allocated, &foreign, Some(&allocated)), refused);
    let _ = allocated_shape.table::<u64>(64, 3..=3)?;
    assert_eq!(admit(&allocated, &allocated_shape, None), refused);
    assert_eq!(
        admit(&allocated, &allocated_shape, Some(&allocated)),
        refused
    );
    assert!(super::bitz::check_placement(true, true, false).is_err());
    assert!(super::bitz::check_placement(true, false, true).is_err());
    Ok(())
}

// keep: (a) the device prover refuses a hidden halt, whose stall term its tables omit
#[test]
fn hidden_halt_is_refused() {
    assert_eq!(device_halt(Halt::Padded { final_pc: 4 }), Ok(()));
    assert_eq!(device_halt(Halt::Hidden), Err(CudaError::ZeroKnowledge));
}
