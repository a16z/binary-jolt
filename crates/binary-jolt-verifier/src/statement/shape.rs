//! The execution shape of an admitted proof: the row policy and the checked values
//! that select its stages (`specs/zk-integration.md`, "Shape").

use crate::continuation::{Continuation, Role};
use binary_jolt_arith::TraceExponent;

/// The mode of the trace commitment and its openings. A hiding opening grinds before
/// each draw of a column point over private columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HidingMode {
    Clear,
    Hiding,
}

/// Whether the header carries an execution field or a hidden-shape stage proves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    Public,
    Hidden,
}

/// What admission fixes from the row's backend for each of its proofs. The row's
/// configuration, program modes and record domains stay in its descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub hiding: HidingMode,
    /// The final PC, and the cut of a chunk with an output.
    pub halt: Visibility,
    /// The activity of each record class: its live count, or a Keccak class's
    /// committed operation bits.
    pub activity: Visibility,
    /// The advice length; a hidden length takes the capacity's place.
    pub advice: Visibility,
}

impl Policy {
    pub const CLEAR: Self = Self::uniform(HidingMode::Clear, Visibility::Public);
    pub const HIDDEN: Self = Self::uniform(HidingMode::Hiding, Visibility::Hidden);

    const fn uniform(hiding: HidingMode, fields: Visibility) -> Self {
        Self {
            hiding,
            halt: fields,
            activity: fields,
            advice: fields,
        }
    }
}

/// How the proof ends its trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Halt {
    /// The header's final PC, which a First chunk cut before `2^log_T` sets to the pad PC.
    Padded { final_pc: u64 },
    /// The stall and endpoint stages prove the halt.
    Hidden,
}

/// The cut of a First or Middle chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// A chunk with `t_c < 2^log_T` cycles before `pc_out`.
    Public { t_c: u64, pc_out: u64 },
    /// The cut stage proves it.
    Hidden,
}

/// The row policy with the checked values that it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub policy: Policy,
    pub halt: Halt,
    pub cut: Option<Cut>,
}

impl Shape {
    pub(crate) fn new(
        policy: Policy,
        (role, continuation): (Role, Option<&Continuation>),
        final_pc: u64,
        log_T: TraceExponent,
    ) -> Self {
        let (halt, cut) = match policy.halt {
            Visibility::Public => {
                let cut = continuation.and_then(|block| {
                    let (t_c, pc_out) = (block.t_c()?, block.pc_out()?);
                    let cycles = 1_u64.checked_shl(log_T.get().into())?;
                    (t_c < cycles).then_some(Cut::Public { t_c, pc_out })
                });
                (Halt::Padded { final_pc }, cut)
            }
            Visibility::Hidden => (Halt::Hidden, role.has_output().then_some(Cut::Hidden)),
        };
        Self { policy, halt, cut }
    }
}
