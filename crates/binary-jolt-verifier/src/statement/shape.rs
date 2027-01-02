//! The execution shape of an admitted proof: the row policy and the checked values
//! that select its stages (`specs/zk-integration.md`, "Shape").

use super::Statement;
use crate::admission::descriptor::RegistrationDescriptor;
use crate::advice::AdviceRegion;
use binary_jolt_arith::family::capacity::Declared;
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
    /// The advice length; under a hidden length the capacity sizes the region.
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

/// The activity of one declared class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activity {
    /// The clear entry's live count.
    Counted(u32),
    /// A clear Keccak class, whose committed operation bits carry its activity.
    Committed,
    /// The records host proves it for a hosted class, and BitZ for MUL.
    Hidden,
}

/// The length of present advice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    /// The header's length, checked as `0 < length ≤ capacity`.
    Public(u64),
    /// The header carries only the capacity.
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
    /// The shape of `statement` under the policy of `row`; an absent row is clear.
    pub(crate) fn new(
        row: Option<&RegistrationDescriptor>,
        statement: &Statement,
        final_pc: u64,
        log_T: TraceExponent,
    ) -> Self {
        let policy = row.map_or(Policy::CLEAR, RegistrationDescriptor::policy);
        let (halt, cut) = match policy.halt {
            Visibility::Public => {
                let cut = statement.continuation.as_ref().and_then(|block| {
                    let t_c = block.short_cut(log_T.get())?;
                    Some(Cut::Public {
                        t_c,
                        pc_out: block.pc_out()?,
                    })
                });
                (Halt::Padded { final_pc }, cut)
            }
            Visibility::Hidden => (
                Halt::Hidden,
                statement.role().has_output().then_some(Cut::Hidden),
            ),
        };
        Self { policy, halt, cut }
    }

    /// The activity of a checked declaration: a clear entry or a kind-8 reservation. `None`
    /// for a clear class that needs a live count and comes without one.
    pub fn activity(&self, declared: impl Declared) -> Option<Activity> {
        let counted = declared.reservation().ty().has_count();
        match (self.policy.activity, declared.live_count()) {
            (Visibility::Hidden, _) => Some(Activity::Hidden),
            (Visibility::Public, Some(live)) => Some(Activity::Counted(live)),
            (Visibility::Public, None) => (!counted).then_some(Activity::Committed),
        }
    }

    /// The length of the checked advice `region`.
    pub fn advice(&self, region: AdviceRegion) -> Advice {
        match self.policy.advice {
            Visibility::Public => Advice::Public(region.byte_length()),
            Visibility::Hidden => Advice::Hidden,
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed declarations and layout")]
mod tests {
    use super::*;
    use binary_jolt_arith::family::capacity::{RecordEntry, RecordType, Reservation};
    use binary_jolt_arith::keccak::KeccakPartition;
    use common::jolt_device::{MemoryConfig, MemoryLayout};

    // keep: (a) the views keep the variants that the header and advice readers distinguish.
    #[test]
    fn views_keep_each_checked_variant() {
        let shape = |policy| Shape {
            policy,
            halt: Halt::Hidden,
            cut: None,
        };
        let (clear, hidden) = (shape(Policy::CLEAR), shape(Policy::HIDDEN));
        let counted = RecordEntry::new(RecordType::GfMultiply(0), 4, Some(3)).unwrap();
        let keccak = RecordEntry::new(RecordType::Keccak(KeccakPartition::Sponge), 4, None);
        let activities = [counted, keccak.unwrap()].map(|entry| clear.activity(entry));
        assert_eq!(
            activities,
            [Some(Activity::Counted(3)), Some(Activity::Committed)]
        );
        let uncounted = Reservation::new(RecordType::GfMultiply(0), 4).unwrap();
        assert_eq!(clear.activity(uncounted), None);
        let layout = MemoryLayout::try_new(&MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 256,
            stack_size: 8,
            heap_size: 8,
            program_size: Some(32),
        })
        .unwrap();
        let region = |length| AdviceRegion::new(&layout, length).unwrap();
        let lengths = [1, 2].map(|length| clear.advice(region(length)));
        assert_eq!(lengths, [Advice::Public(1), Advice::Public(2)]);
        assert_eq!(hidden.advice(region(2)), Advice::Hidden);
    }
}
