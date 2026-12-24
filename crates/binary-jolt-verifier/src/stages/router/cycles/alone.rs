//! Cycle members checked alone, with no native member.

use crate::domain::{StageDomain, Sum};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::stages::engine::{Endpoint, Hosted, HostedOnly, Member};
use crate::stages::hosted::{HostSchedule, HostedMember};
use binary_jolt_transcript::event::Action;
use jolt_field::F128;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{ClearDomain, FieldTranscript};

struct Alone<'m>(&'m dyn HostedMember);

impl<D: StageDomain<Value = F128>> Hosted<D, F128, Vec<F128>> for Alone<'_> {
    fn degrees(&self) -> &[usize] {
        self.0.degrees()
    }

    fn input(&self, &claim: &F128, _: &mut D) -> Result<F128, BinaryJoltVerifierError> {
        Ok(claim)
    }

    fn terminal(&self, _: &Vec<F128>, point: &[F128], _: &mut D) -> Result<Sum<F128>, BinaryJoltVerifierError> {
        Ok(Sum::new(self.0.expected_final_claim(point)?))
    }
}

/// The outputs a member sends: those in its plan's `Send` slots.
pub fn sent_outputs(outputs: &[F128], actions: &[Action]) -> Result<Vec<F128>, BinaryJoltVerifierError> {
    if outputs.len() != actions.len() {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let sent = outputs.iter().zip(actions).filter(|&(_, &action)| action == Action::Send);
    Ok(sent.map(|(&output, _)| output).collect())
}

/// Verifies `members` as a hosted-only `router.cycles` batch: each absorbs
/// its input claim, sends its outputs in the `Send` slots of its actions,
/// and ends at its own final claim.
pub fn verify_alone<T: FieldTranscript<F128>>(
    members: &[(&dyn HostedMember, Vec<Action>)],
    rounds: &CompressedSumcheckProof<F128>,
    transcript: &mut T,
) -> Result<Vec<Endpoint>, BinaryJoltVerifierError> {
    let degrees: Vec<_> = members.iter().map(|(member, _)| member.degrees()).collect();
    let schedule = HostSchedule::standalone(&degrees)?.into_schedule();
    let alone: Vec<_> = members.iter().map(|&(member, _)| Alone(member)).collect();
    let sent = (members.iter())
        .map(|(member, actions)| sent_outputs(member.output_claims(), actions))
        .collect::<Result<Vec<_>, _>>()?;
    let supplied = (alone.iter().zip(members).zip(&sent))
        .map(|((alone, (member, _)), sent)| {
            let alone: Member<'_, ClearDomain> = alone;
            (alone, member.input_claim(), sent.len())
        })
        .collect();
    HostedOnly::new("router.cycles", &schedule, supplied).verify(transcript, rounds, sent.concat())
}
