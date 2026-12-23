//! Native compressed rounds in challenge order. The admitted degrees fix every span.

use super::*;
use crate::{
    bitz::bridge::ports::prefix::{ExitShape, PortExit},
    domain::StageDomain,
    error::BinaryJoltVerifierError,
    grinding::GrindBits,
    proof::stream::{Channel, Source},
    stages::{append_output_values, hosted::PrefixExit},
};
use binary_jolt_transcript::event::{Encoding, EventId, Message};
use jolt_transcript::ClearDomain;
use jolt_verifier::VerifierError;

type Read<T> = Result<T, BinaryJoltVerifierError>;

/// The single exit of all router prefix members, and the continued native claim.
pub struct SlotReduction<V = F128> {
    pub point: Vec<F128>,
    pub value: V,
    pub residual: V,
    pub exit: V,
    pub port_exit: PortExit<V>,
}

struct Reduction<V> {
    point: Vec<F128>,
    claim: V,
    coefficients: Vec<F128>,
}

impl<V> Reduction<V> {
    fn new(rounds: usize, claim: V) -> Read<Self> {
        let mut point = Vec::new();
        point
            .try_reserve_exact(rounds)
            .map_err(|_| ProofDecodeError::Length)?;
        Ok(Self {
            point,
            claim,
            coefficients: Vec::new(),
        })
    }
}

impl<'a, S: Source<'a>, T: FieldTranscript<F128>> Channel<'a, S, T> {
    pub fn reduce_rounds(
        &mut self,
        stage: &str,
        degrees: &DegreeSchedule,
        claimed_sum: F128,
    ) -> Read<EvaluationClaim<F128>> {
        let (point, value) =
            self.reduce_rounds_in(stage, degrees, claimed_sum, &mut ClearDomain)?;
        Ok(EvaluationClaim::new(point, value))
    }

    pub fn reduce_rounds_in<D: StageDomain>(
        &mut self,
        stage: &str,
        degrees: &DegreeSchedule,
        claimed_sum: D::Value,
        domain: &mut D,
    ) -> Read<(Vec<F128>, D::Value)> {
        let mut state = Reduction::new(degrees.num_rounds(), claimed_sum)?;
        self.reduce_window(stage, &mut state, degrees.degrees(), domain)?;
        Ok((state.point, state.claim))
    }

    /// `providers` counts the occupied Bigint and Keccak port providers together.
    pub fn reduce_prefix(
        &mut self,
        stage: &str,
        schedule: &PrefixExit,
        claimed_sum: F128,
        providers: impl Into<ExitShape>,
    ) -> Read<SlotReduction> {
        self.reduce_prefix_with(
            stage,
            schedule,
            claimed_sum,
            providers,
            &mut ClearDomain,
            |_| {},
        )
    }

    /// The exit's width names its event before the exit is read, so this
    /// takes the shape itself.
    pub fn reduce_prefix_in<D: StageDomain>(
        &mut self,
        stage: &str,
        schedule: &PrefixExit,
        claimed_sum: D::Value,
        providers: ExitShape,
        domain: &mut D,
    ) -> Read<SlotReduction<D::Value>> {
        let receive = |domain: &mut D| {
            domain.receive(&EventId {
                stage,
                message: Message::Exit,
                member: 0,
                occurrence: 0,
                encoding: Encoding::Claims,
                width: providers.width(),
            });
        };
        self.reduce_prefix_with(stage, schedule, claimed_sum, providers, domain, receive)
    }

    /// Converts `providers` after the native exit read, so a truncated exit
    /// returns before the conversion runs.
    #[inline]
    fn reduce_prefix_with<D: StageDomain>(
        &mut self,
        stage: &str,
        schedule: &PrefixExit,
        claimed_sum: D::Value,
        providers: impl Into<ExitShape>,
        domain: &mut D,
        receive: impl FnOnce(&mut D),
    ) -> Read<SlotReduction<D::Value>> {
        let mut state = Reduction::new(schedule.degrees().len(), claimed_sum)?;
        let (head, tail) = schedule
            .degrees()
            .split_at_checked(schedule.exit())
            .ok_or(ProofDecodeError::ProofShape)?;
        self.reduce_window(stage, &mut state, head.iter().copied(), domain)?;

        receive(domain);
        let exit = self.private_scalar(domain)?;
        let residual = domain.add(&state.claim, &exit);
        let providers = providers.into();
        let port_exit = if !providers.memory {
            PortExit {
                memory: None,
                deltas: Vec::new(),
            }
        } else {
            let memory = self.private_scalar(domain)?;
            let deltas = self.stream.vector(providers.increments)?;
            append_output_values(&mut self.transcript, &deltas);
            PortExit {
                memory: Some(memory),
                deltas: domain.private_vector(deltas)?.values,
            }
        };
        state.claim = exit.clone();
        self.reduce_window(stage, &mut state, tail.iter().copied(), domain)?;
        Ok(SlotReduction {
            point: state.point,
            value: state.claim,
            residual,
            exit,
            port_exit,
        })
    }

    fn reduce_window<D: StageDomain>(
        &mut self,
        stage: &str,
        state: &mut Reduction<D::Value>,
        widths: impl Iterator<Item = usize>,
        domain: &mut D,
    ) -> Read<()> {
        let error = |source: SumcheckError<F128>| VerifierError::StageClaimSumcheckFailed {
            stage: stage.to_owned(),
            reason: source.to_string(),
        };
        let mut previous = None;
        for width in widths {
            if width == 0 {
                return Err(ProofDecodeError::ProofShape.into());
            }
            let (bits, grind) = match previous {
                Some((last, price)) if last == width => price,
                _ => {
                    let bits = round_pow_bits::<F128, T>(width).map_err(error)?;
                    let grind = if bits == 0 {
                        None
                    } else {
                        Some(
                            GrindBits::new(bits)
                                .ok_or(ProofDecodeError::GrindingDifficulty { bits })?,
                        )
                    };
                    previous = Some((width, (bits, grind)));
                    (bits, grind)
                }
            };
            let (fields, nonce) = self.stream.round(width, grind)?;
            let coefficients = &mut state.coefficients;
            coefficients.clear();
            coefficients
                .try_reserve_exact(width)
                .map_err(|_| ProofDecodeError::Length)?;
            coefficients.extend(fields.lanes().map(F128::from_raw));
            append_scheduled_round(&mut self.transcript, coefficients);
            self.transcript
                .check_public_grind(bits, nonce.map(u64::from))
                .map_err(|_| {
                    error(SumcheckError::ProofOfWorkRejected {
                        round: state.point.len(),
                    })
                })?;
            let challenge = self
                .transcript
                .challenge()
                .map_err(|source| error(source.into()))?;
            domain.receive(&EventId {
                stage,
                message: Message::Round,
                member: 0,
                occurrence: state.point.len(),
                encoding: Encoding::ScheduledRound,
                width,
            });
            let sent = domain.coefficients(coefficients)?;
            state.claim = round::evaluate(
                domain,
                WireFormat::Compressed,
                &sent,
                &state.claim,
                challenge,
            )
            .ok_or(ProofDecodeError::ProofShape)?;
            state.point.push(challenge);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
