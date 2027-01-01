use std::sync::Arc;

use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::{BytecodeView, TraceGeometry, TraceView};
use binary_jolt_kernels::source::TraceDecodePlan;
use jolt_field::F128;
use jolt_kernels::KernelError;

use super::DigitWord;

#[derive(Clone)]
pub(crate) enum ReplayInput<D: DigitWord> {
    Host(Arc<TraceView<D>>),
    DeviceOnly {
        layout: Arc<TraceLayout>,
        bytecode: Arc<BytecodeView>,
        cycles: usize,
        decode_plan: TraceDecodePlan,
    },
}
impl<D: DigitWord> ReplayInput<D> {
    pub(crate) fn host(&self) -> Result<&Arc<TraceView<D>>, KernelError<F128>> {
        match self {
            Self::Host(trace) => Ok(trace),
            Self::DeviceOnly { .. } => Err(KernelError::InvariantViolation {
                reason: "resident-only witness has no host replay trace",
            }),
        }
    }
    pub(crate) fn bytecode(&self) -> &Arc<BytecodeView> {
        match self {
            Self::Host(trace) => trace.bytecode(),
            Self::DeviceOnly { bytecode, .. } => bytecode,
        }
    }
}
impl<D: DigitWord> TraceGeometry<D> for ReplayInput<D> {
    fn layout(&self) -> &Arc<TraceLayout> {
        match self {
            Self::Host(trace) => trace.layout(),
            Self::DeviceOnly { layout, .. } => layout,
        }
    }
    fn cycles(&self) -> usize {
        match self {
            Self::Host(trace) => trace.cycles(),
            Self::DeviceOnly { cycles, .. } => *cycles,
        }
    }
    fn bytecode_rows(&self) -> usize {
        self.bytecode().rows()
    }
    fn decode_plan(&self) -> TraceDecodePlan {
        match self {
            Self::Host(trace) => trace.decode_plan(),
            Self::DeviceOnly { decode_plan, .. } => decode_plan.clone(),
        }
    }
}
