//! Native router folds and the optional word-bit prefix share one reduction.

use super::{
    draw_mix, error, Mix, PendingCycleClaim, PrefixExit, SourceGather, GATHER_DEGREES, STAGE,
    WORD_BITS,
};
use crate::{
    bitz::bridge::ports::prefix::{ExitShape, PortExit},
    commitment::BitsCommitmentScheme,
    domain::StageDomain,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    proof::stream::{Channel, Source},
    stages::{
        append_output_values,
        memory::read::ports::RamMemoryRead,
        router::slots::{
            verify::{lane_inputs, output_point, slot_batch, Output},
            RouterShortLaneInputClaims, RouterShortOutputClaims, RouterSlotsBatchOutputClaims,
            RouterSlotsBatchSumchecks,
        },
        spartan::lane::{
            Output as SpartanOuterBatchOutput, SpartanLaneBatchOutputPoints,
            SpartanOuterOutputClaims,
        },
    },
    statement::CheckedInputs,
};
use binary_jolt_transcript::event::{Encoding, EventId, Message};
use jolt_field::F128;
use jolt_transcript::{ClearDomain, FieldTranscript};
use jolt_verifier::VerifierError;

/// A single exit shared by M, Bigint and Keccak. Cycle gathers use the residual.
pub struct Prefix<V = F128> {
    pub exit: V,
    pub port_exit: PortExit<V>,
    pub pending: PendingCycleClaim<V>,
}

/// The five folds share the short point. The optional prefix also carries the RAM target.
pub struct SlotOutput<V> {
    pub x: Vec<F128>,
    pub claims: RouterShortOutputClaims<V>,
    pub prefix: Option<Prefix<V>>,
}

impl SlotOutput<F128> {
    fn into_clear(self) -> (Output, Option<Prefix>) {
        let memory = self
            .prefix
            .as_ref()
            .and_then(|prefix| prefix.port_exit.memory)
            .map(|target| RamMemoryRead {
                target,
                ..RamMemoryRead::default()
            });
        let output = Output {
            x: self.x,
            claims: RouterSlotsBatchOutputClaims {
                router_short: self.claims,
            },
            memory,
        };
        (output, self.prefix)
    }
}

/// Gathers are ordered M, Bigint, Keccak. The admitted port plan gives the
/// number of increments, which can differ from the number of gathers.
pub fn verify_stream<'a, B: BitsCommitmentScheme, S: Source<'a>, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, B>,
    channel: &mut Channel<'a, S, T>,
    spartan_outer: &SpartanOuterBatchOutput,
    gathers: &[SourceGather],
    providers: usize,
) -> Result<(Output, Option<Prefix>), BinaryJoltVerifierError> {
    verify_stream_with(
        checked,
        channel,
        spartan_outer,
        gathers,
        providers,
        &mut ClearDomain,
    )
}

/// [`verify_stream`] with `domain` reading the sent elements.
pub(crate) fn verify_stream_with<
    'a,
    B: BitsCommitmentScheme,
    S: Source<'a>,
    T: FieldTranscript<F128>,
    D: StageDomain<Value = F128>,
>(
    checked: &CheckedInputs<'_, B>,
    channel: &mut Channel<'a, S, T>,
    spartan_outer: &SpartanOuterBatchOutput,
    gathers: &[SourceGather],
    providers: usize,
    domain: &mut D,
) -> Result<(Output, Option<Prefix>), BinaryJoltVerifierError> {
    verify_stream_in(
        checked,
        channel,
        &spartan_outer.claims.spartan_outer,
        &spartan_outer.points,
        gathers,
        providers,
        domain,
    )
    .map(SlotOutput::into_clear)
}

/// Consume the outer cells and registered gathers without rereading their values.
pub fn verify_stream_in<
    'a,
    B: BitsCommitmentScheme,
    S: Source<'a>,
    T: FieldTranscript<F128>,
    D: StageDomain,
>(
    checked: &CheckedInputs<'_, B>,
    channel: &mut Channel<'a, S, T>,
    outer: &SpartanOuterOutputClaims<D::Value>,
    points: &SpartanLaneBatchOutputPoints<F128>,
    gathers: &[SourceGather<D::Value>],
    providers: usize,
    domain: &mut D,
) -> Result<SlotOutput<D::Value>, BinaryJoltVerifierError> {
    let batch = checked
        .preprocessing()
        .route_tensors(checked.layout(), checked.families().has_straddle_load())
        .and_then(|routes| slot_batch(checked, points, routes))
        .map_err(|source| error(source.to_string()))?;
    verify_inputs(
        &batch,
        &lane_inputs(outer),
        channel,
        gathers,
        ExitShape {
            memory: providers != 0
                || checked
                    .families()
                    .straddle_records()
                    .iter()
                    .any(Option::is_some),
            increments: providers,
        },
        domain,
    )
}

fn verify_inputs<'a, S: Source<'a>, T: FieldTranscript<F128>, D: StageDomain>(
    batch: &RouterSlotsBatchSumchecks<F128>,
    inputs: &RouterShortLaneInputClaims<D::Value>,
    channel: &mut Channel<'a, S, T>,
    gathers: &[SourceGather<D::Value>],
    providers: ExitShape,
    domain: &mut D,
) -> Result<SlotOutput<D::Value>, BinaryJoltVerifierError> {
    let input_points = batch.input_points();
    if gathers.is_empty() && providers.memory {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let challenges = batch.draw_challenges(&mut channel.transcript)?;
    let native = batch.geometry()?;
    let member = &batch.router_short;
    let input = member.input_in(domain, inputs, &challenges.router_short)?;
    record!(scalar("lane_a", challenges.router_short.lane_a));
    record!(scalar("lane_b", challenges.router_short.lane_b));
    domain.record_scalar("claim.input", &input);
    let Mix {
        coefficient,
        alphas,
        claimed,
    } = draw_mix(&mut channel.transcript, &input, gathers, domain)?;
    record!(message("round"));
    let (point, value, prefix) = if gathers.is_empty() {
        let (point, value) =
            channel.reduce_rounds_in(STAGE, native.degree_schedule(), claimed, domain)?;
        (point, value, None)
    } else {
        let degrees = vec![GATHER_DEGREES.as_slice(); gathers.len()];
        let schedule = PrefixExit::new(native.max_num_vars, native.max_degree, &degrees)?;
        let reduced = channel.reduce_prefix_in(STAGE, &schedule, claimed, providers, domain)?;
        let r_bit = reduced
            .point
            .get(..WORD_BITS)
            .ok_or(ProofDecodeError::ProofShape)?;
        let prefix = Prefix {
            exit: reduced.exit,
            port_exit: reduced.port_exit,
            pending: PendingCycleClaim {
                r_bit: r_bit.to_vec(),
                alphas,
                residual: reduced.residual,
            },
        };
        (reduced.point, reduced.value, Some(prefix))
    };
    domain.record_reduction(&value, &point);
    let points = batch.derive_opening_points(&point, &input_points)?;
    let wire = channel.stream.values()?;
    let encoded = RouterSlotsBatchOutputClaims {
        router_short: RouterShortOutputClaims::from(wire),
    };
    batch.validate_output_claims(&encoded)?;
    batch.validate_aliases(&encoded)?;
    record!(openings(&encoded, &points));
    domain.receive(&EventId {
        stage: STAGE,
        message: Message::Output,
        member: 0,
        occurrence: 0,
        encoding: Encoding::Claims,
        width: wire.len(),
    });
    let claims = RouterShortOutputClaims::from(domain.private_array(wire)?);
    let term = member.output_in(
        domain,
        &input_points.router_short,
        &claims,
        &points.router_short,
        &challenges.router_short,
    )?;
    let expected = domain.scale(&term, coefficient);
    domain.record_scalar("claim.output", &term);
    domain.record_scalar("claim.expected", &expected);
    domain
        .check_zero(domain.add(&expected, &value))
        .map_err(|source| {
            D::error(source, || {
                if prefix.is_none() {
                    VerifierError::StageClaimOutputMismatch { stage: 3 }.into()
                } else {
                    error("the reduced claim disagrees with the native outputs".to_owned()).into()
                }
            })
        })?;
    append_output_values(&mut channel.transcript, &batch.opening_values(&encoded));
    let x = output_point(&points).map_err(|source| error(source.to_string()))?;
    if let Some(prefix) = &prefix {
        if x.get(..WORD_BITS) != Some(prefix.pending.r_bit.as_slice()) {
            return Err(
                error("the prefix endpoint is not the native word-bit point".to_owned()).into(),
            );
        }
    }
    Ok(SlotOutput { x, claims, prefix })
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "fixed lane shape and honest zero rounds"
)]
mod tests {
    use super::*;
    use crate::{
        bitz::bridge::{claims::SourceId, weights::Omega},
        proof::stream::Stream,
        public::routes::{RouteTensors, SHORT_VARIABLES},
        stages::router::slots::RouterSlotsBatchInputClaims,
        transcript::recorded_fixture,
    };
    use binary_jolt_arith::{Configuration, Layout, LANE_ROW_VARIABLES};
    use binary_jolt_transcript::sumcheck::append_scheduled_round;
    use jolt_sumcheck::grind_round;
    use jolt_transcript::Transcript;
    use jolt_verifier::stages::relations::ConcreteSumcheck;
    use std::sync::Arc;

    // keep: (d) the shared exit interrupts the rounds once, only with active gathers
    #[test]
    fn router_slots_stream_binds_gathers_and_port_exit_once() {
        let zero = F128::default();
        let layout = Layout::new_with_configuration(4, 5, 1 << 31, Configuration::RV64I).unwrap();
        let routes = Arc::new(RouteTensors::lane(&layout, false).unwrap());
        for (count, providers) in [(0, 0), (1, 0), (2, 2)] {
            let batch = RouterSlotsBatchSumchecks::new(
                vec![zero; LANE_ROW_VARIABLES],
                vec![zero],
                Arc::clone(&routes),
                &layout,
            )
            .unwrap();
            let mut prover = recorded_fixture(b"slots-stream");
            let challenges = batch.draw_challenges(&mut prover).unwrap();
            let mut claims = RouterSlotsBatchInputClaims {
                router_short: Default::default(),
            };
            claims.router_short.cz = batch
                .router_short
                .input_claim(&claims.router_short, &challenges.router_short)
                .unwrap();
            let _coefficient = prover.challenge().unwrap();
            let gathers = [SourceId::RamPre, SourceId::RamPost]
                .into_iter()
                .take(count)
                .map(|source| SourceGather {
                    source,
                    omega: Omega::default(),
                    value: zero,
                })
                .collect::<Vec<_>>();
            let alphas = if count == 0 {
                Vec::new()
            } else {
                vec![prover.challenge().unwrap(); count]
            };
            let mut bytes = Vec::new();
            let mut point = Vec::new();
            let memory = F128::from_raw(13);
            let deltas = [F128::from_raw(23), F128::from_raw(47)];
            for round in 0..SHORT_VARIABLES {
                if round == WORD_BITS && count != 0 {
                    for field in [zero, memory, deltas[0], deltas[1]]
                        .into_iter()
                        .take(if providers == 0 { 1 } else { 4 })
                    {
                        bytes.extend(field.to_raw().to_le_bytes());
                        prover.append(&field);
                    }
                }
                bytes.extend([0; 32]);
                append_scheduled_round(&mut prover, &[zero; 2]);
                let mut nonces = Vec::new();
                grind_round::<F128, _>(2, round, &mut nonces, &mut prover).unwrap();
                for nonce in nonces {
                    bytes.extend(nonce.to_le_bytes());
                }
                point.push(prover.challenge().unwrap());
            }
            for _ in 0..5 {
                bytes.extend([0; 16]);
                prover.append(&zero);
            }
            let mut channel = Channel {
                stream: Stream::new(&bytes, 72),
                transcript: recorded_fixture(b"slots-stream"),
            };
            let (output, prefix) = verify_inputs(
                &batch,
                &claims.router_short,
                &mut channel,
                &gathers,
                providers.into(),
                &mut ClearDomain,
            )
            .unwrap()
            .into_clear();
            channel.stream.finish().unwrap();
            assert_eq!(channel.transcript.events(), prover.events());
            assert_eq!(output.x, point);
            assert_eq!(
                output.memory.map(|m| m.target),
                (providers != 0).then_some(memory)
            );
            assert_eq!(prefix.is_some(), count != 0);
            if let Some(prefix) = prefix {
                assert_eq!(prefix.exit, zero);
                assert_eq!(prefix.pending.alphas, alphas);
                assert_eq!(prefix.pending.residual, zero);
                assert_eq!(prefix.pending.r_bit, point.split_at(WORD_BITS).0);
                assert_eq!(prefix.port_exit.deltas, deltas.split_at(providers).0);
            }
        }
    }
}
