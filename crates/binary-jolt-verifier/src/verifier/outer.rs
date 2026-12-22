//! The outer batch draws its coefficients before reading any member endpoints.

use crate::{
    bitz::{
        auxiliary::{reduce::AuxDraw, AuxPending},
        front::{FrontError, IntegerFront},
        prepared::ArithmeticShape,
        sparse::{EndpointValues, SparsePrologue},
    },
    domain::{StageDomain, Sum},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::{GrindBits, StreamPhases},
    proof::stream::{Channel, Source},
    stages::{
        append_output_values,
        hosted::{
            self,
            gf::{self, ProductEndpoint},
            HostInput, HostedEndpoint,
        },
        reduce::cycles::columns::PARTIALS,
        spartan::lane::{
            spartan_outer::EQ_TAU,
            verify::{self, LaneValues, Output},
            SpartanLaneBatchInputClaims, SpartanLaneBatchOutputPoints, SpartanOuterOutputClaims,
        },
    },
};
use binary_jolt_arith::family::capacity::RecordEntries;
use jolt_field::F128;
use jolt_transcript::{ClearDomain, FieldTranscript};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;

pub fn verify_outer_stream<'a, S: Source<'a>, T: FieldTranscript<F128>>(
    log_T: usize,
    arithmetic: Option<(&mut IntegerFront, &ArithmeticShape)>,
    channel: &mut Channel<'a, S, T>,
    phases: &mut StreamPhases,
) -> Result<(Output, Option<AuxPending>), BinaryJoltVerifierError> {
    let (output, auxiliary, _) = verify_batch(
        log_T,
        arithmetic,
        &RecordEntries::default(),
        channel,
        phases,
    )?;
    Ok((output, auxiliary))
}

type Verified = (Output, Option<AuxPending>, Vec<ProductEndpoint>);

pub(crate) fn verify_outer_with_products<'a, S: Source<'a>, T: FieldTranscript<F128>>(
    log_T: usize,
    arithmetic: Option<(&mut IntegerFront, &ArithmeticShape)>,
    records: &RecordEntries,
    channel: &mut Channel<'a, S, T>,
    phases: &mut StreamPhases,
) -> Result<Verified, BinaryJoltVerifierError> {
    verify_batch(log_T, arithmetic, records, channel, phases)
}

fn verify_batch<'a, S: Source<'a>, T: FieldTranscript<F128>>(
    log_T: usize,
    arithmetic: Option<(&mut IntegerFront, &ArithmeticShape)>,
    records: &RecordEntries,
    channel: &mut Channel<'a, S, T>,
    phases: &mut StreamPhases,
) -> Result<Verified, BinaryJoltVerifierError> {
    let (mut front, prologue) = if let Some((front, shape)) = arithmetic {
        let bits = shape.sparse.prologue_bits()?;
        let grind = if bits == 0 {
            None
        } else {
            Some(GrindBits::new(bits).ok_or(ProofDecodeError::GrindingDifficulty { bits })?)
        };
        let nonce = channel.stream.nonce(grind)?.map(u64::from);
        let prologue = SparsePrologue::verify(
            &shape.layout,
            &shape.sparse,
            front.decoder.iter(),
            nonce,
            &mut channel.transcript,
        )
        .map_err(FrontError::from)?;
        (Some(front), Some(prologue))
    } else {
        (None, None)
    };
    let auxiliary = match front.as_deref() {
        Some(front) => match &front.auxiliary {
            Some(committed) => Some(
                AuxDraw::new(
                    committed.source(),
                    &front.normalized.auxiliary,
                    &mut channel.transcript,
                )
                .map_err(FrontError::from)?,
            ),
            None if front.normalized.auxiliary.is_empty() => None,
            None => return Err(FrontError::Shape.into()),
        },
        None => None,
    };
    let OuterOutput {
        claims,
        points,
        sparse: values,
        partials,
        products,
        endpoints,
    } = verify_outer_in(
        log_T,
        prologue.as_ref(),
        auxiliary.as_ref(),
        records,
        channel,
        phases,
        &mut ClearDomain,
    )?;
    let (endpoints, tail) = endpoints
        .split_at_checked(values.len())
        .ok_or(FrontError::Shape)?;
    if let (Some(front), Some(prologue)) = (front.as_deref_mut(), prologue) {
        let sparse = prologue
            .register(
                endpoints.iter().map(|endpoint| endpoint.point.as_slice()),
                &values,
            )
            .map_err(FrontError::from)?;
        front
            .normalized
            .append_sparse(sparse)
            .map_err(FrontError::from)?;
    }
    let pending = match (
        front.and_then(|front| front.auxiliary.take()),
        partials,
        tail,
    ) {
        (Some(committed), Some(partials), [endpoint]) => Some(
            committed
                .into_pending(&endpoint.point, partials)
                .map_err(FrontError::from)?,
        ),
        (None, None, []) => None,
        _ => return Err(FrontError::Shape.into()),
    };
    Ok((
        Output {
            claims: verify::expand(&claims),
            points,
        },
        pending,
        products,
    ))
}

/// The sparse and auxiliary endpoints still need registration in their respective bridges.
pub struct OuterOutput<V> {
    pub claims: SpartanOuterOutputClaims<V>,
    pub points: SpartanLaneBatchOutputPoints<F128>,
    pub sparse: Vec<EndpointValues<V>>,
    pub partials: Option<[V; PARTIALS]>,
    pub products: Vec<ProductEndpoint<V>>,
    /// Sparse members followed by the optional auxiliary member.
    pub endpoints: Vec<HostedEndpoint>,
}

pub fn verify_outer_in<'a, S: Source<'a>, T: FieldTranscript<F128>, D: StageDomain>(
    log_T: usize,
    prologue: Option<&SparsePrologue<D::Value>>,
    auxiliary: Option<&AuxDraw<'_, D::Value>>,
    records: &RecordEntries,
    channel: &mut Channel<'a, S, T>,
    phases: &mut StreamPhases,
    domain: &mut D,
) -> Result<OuterOutput<D::Value>, BinaryJoltVerifierError> {
    let products = gf::rounds(records).collect::<Vec<_>>();
    let product_rounds = products.iter().map(|&(_, n)| n).collect::<Vec<_>>();
    let (batch, product_tau) = phases.with(
        &mut channel.stream,
        &mut channel.transcript,
        |transcript, vectors| verify::draw_outer(log_T, &product_rounds, transcript, vectors),
    )?;
    let challenges = batch.draw_challenges(&mut channel.transcript)?;
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let input_points = batch.empty_input_points();
    let claim = batch
        .spartan_outer
        .input_claim(&inputs.spartan_outer, &challenges.spartan_outer)?;
    let sparse = prologue.map_or(&[][..], SparsePrologue::members);
    let product_degrees = product_rounds
        .into_iter()
        .map(gf::degrees)
        .collect::<Vec<_>>();
    let hosts = sparse
        .iter()
        .map(|member| HostInput::derived(member.degrees(), member.input_claim()))
        .chain(
            auxiliary
                .iter()
                .map(|draw| HostInput::derived(draw.degrees(), draw.input_in(domain))),
        )
        .chain(
            product_degrees
                .iter()
                .map(|degrees| HostInput::derived(degrees, domain.constant(F128::default()))),
        )
        .collect::<Vec<_>>();
    let rounds = hosted::reduce_derived(
        "spartan.outer",
        &batch.geometry()?,
        &[domain.constant(claim)],
        &hosts,
        channel,
        domain,
    )?;
    let points = batch.derive_opening_points(rounds.native_point(), &input_points)?;
    let wire = channel.stream.values()?;
    let [az, bz, cz] = wire;
    let encoded = verify::expand(&LaneValues { az, bz, cz });
    batch.validate_aliases(&encoded)?;
    record!(openings(&encoded, &points));
    let [az, bz, cz] = domain.private_array(wire)?;
    let claims = SpartanOuterOutputClaims { az, bz, cz };
    let weight = batch.spartan_outer.derive_output_term(
        &EQ_TAU,
        &input_points.spartan_outer,
        &points.spartan_outer,
        &challenges.spartan_outer,
    )?;
    let mut term = Sum::new(claims.cz.clone());
    term.add_product(domain, claims.az.clone(), claims.bz.clone())?;
    let term = term.scale(domain, weight);
    domain.record_scalar("claim.output", &term.affine);
    let mut deferred = Vec::new();
    let mut values = Vec::with_capacity(sparse.len());
    for member in sparse {
        let shape = member.endpoint_shape();
        let fields = shape.from_values(&channel.stream.vector(shape.values().len())?)?;
        values.push(fields.bind(domain)?);
        domain.defer_wire(&mut deferred, fields.values());
    }
    let partials = if auxiliary.is_some() {
        let fields = channel.stream.values::<PARTIALS>()?;
        domain.defer_wire(&mut deferred, &fields);
        Some(domain.private_array(fields)?)
    } else {
        None
    };
    let mut product_values = Vec::with_capacity(products.len());
    for _ in &products {
        let fields = channel.stream.values()?;
        product_values.push(domain.private_array(fields)?);
        domain.defer_wire(&mut deferred, &fields);
    }
    let mut endpoints = rounds.check_in(
        "spartan.outer",
        &[term],
        hosts.len(),
        domain,
        |index, point, domain| {
            if let Some(member) = sparse.get(index) {
                let fields = values.get(index).ok_or(ProofDecodeError::ProofShape)?;
                return member.terminal_in(domain, point, fields);
            }
            let index = index - sparse.len();
            if let (0, Some(aux), Some(fields)) = (index, auxiliary, &partials) {
                return aux
                    .terminal_in(domain, point, fields)
                    .map(Sum::new)
                    .map_err(|error| {
                        VerifierError::StageClaimSumcheckFailed {
                            stage: "spartan.outer".to_owned(),
                            reason: error.to_string(),
                        }
                        .into()
                    });
            }
            let index = index
                .checked_sub(usize::from(auxiliary.is_some()))
                .ok_or(ProofDecodeError::ProofShape)?;
            let tau = product_tau.get(index).ok_or(ProofDecodeError::ProofShape)?;
            let fields = product_values
                .get(index)
                .ok_or(ProofDecodeError::ProofShape)?;
            gf::terminal(domain, tau, point, fields)
        },
    )?;
    let transcript = &mut channel.transcript;
    append_output_values(transcript, &wire);
    domain.append_deferred(
        transcript,
        &deferred,
        values
            .iter()
            .map(EndpointValues::values)
            .chain(partials.as_ref().map(|fields| fields.as_slice()))
            .chain(product_values.iter().map(|fields| fields.as_slice())),
    );
    let start = endpoints
        .len()
        .checked_sub(products.len())
        .ok_or(FrontError::Shape)?;
    let products = products
        .iter()
        .zip(product_values)
        .zip(endpoints.drain(start..))
        .map(|((&(family, _), values), endpoint)| ProductEndpoint {
            family,
            point: endpoint.point,
            values,
        })
        .collect();
    Ok(OuterOutput {
        claims,
        points,
        sparse: values,
        partials,
        products,
        endpoints,
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed seven-round zero relation")]
mod tests {
    use super::*;
    use crate::{
        grinding::{GroupKind, PhaseGroups, PhaseSite, PhaseTable, PlannedPhase, VectorProver},
        proof::stream::Stream,
        transcript::{recorded_fixture, RecordedTranscript},
    };
    use binary_jolt_transcript::sumcheck::append_scheduled_round;
    use jolt_sumcheck::grind_round;
    use jolt_transcript::{ClaimDomain, ClaimMismatch, Transcript};
    use std::cell::Cell;

    fn outer_proof(a: F128) -> (Vec<PlannedPhase>, Vec<u8>, RecordedTranscript) {
        let mut phase = PhaseGroups::new(PhaseSite::F2);
        phase.push(GroupKind::Point { len: 7 }, 0);
        let plan = PhaseTable::for_phases([phase]).unwrap().planned_phases();
        let mut prover = recorded_fixture(b"outer-stream");
        let mut vectors = VectorProver::for_statement(plan.clone());
        let mut bytes = Vec::new();
        let batch = verify::from_log_T(
            1,
            &mut prover,
            &mut vectors.writing(|word| bytes.extend(word.to_le_bytes())),
        )
        .unwrap();
        let _challenges = batch.draw_challenges(&mut prover).unwrap();
        let zero = F128::default();
        let _weight = prover.challenge().unwrap();
        for round in 0..7 {
            bytes.extend([0; 48]);
            append_scheduled_round(&mut prover, &[zero; 3]);
            let mut nonces = Vec::new();
            grind_round::<F128, _>(3, round, &mut nonces, &mut prover).unwrap();
            for nonce in nonces {
                bytes.extend(nonce.to_le_bytes());
            }
            let _challenge = prover.challenge().unwrap();
        }
        for value in [a, a, a * a] {
            bytes.extend(value.to_raw().to_le_bytes());
            prover.append(&value);
        }
        (plan, bytes, prover)
    }

    #[derive(Clone)]
    struct Value(F128);

    #[derive(Default, Debug, PartialEq)]
    struct Counts {
        reads: usize,
        affine: Cell<usize>,
        products: usize,
        checks: usize,
    }

    impl ClaimDomain<F128> for Counts {
        type Value = Value;
        type Error = ClaimMismatch;
        fn constant(&self, x: F128) -> Value {
            self.affine.update(|n| n + 1);
            Value(x)
        }
        fn add(&self, x: &Value, y: &Value) -> Value {
            self.constant(x.0 + y.0)
        }
        fn scale(&self, x: &Value, y: F128) -> Value {
            self.constant(x.0 * y)
        }
        fn define_auxiliary(&mut self, x: Value) -> Result<Value, ClaimMismatch> {
            self.affine.update(|n| n + 1);
            Ok(x)
        }
        fn product(&mut self, x: Value, y: Value) -> Result<Value, ClaimMismatch> {
            self.products += 1;
            Ok(Value(x.0 * y.0))
        }
        fn products_into(
            &mut self,
            first: (Value, Value),
            rest: Vec<(Value, Value)>,
            target: Value,
        ) -> Result<(), ClaimMismatch> {
            let mut total = target.0;
            for (x, y) in std::iter::once(first).chain(rest) {
                total += self.product(x, y)?.0;
            }
            self.check_zero(Value(total))
        }
        fn check_zero(&mut self, value: Value) -> Result<(), ClaimMismatch> {
            self.checks += 1;
            ClearDomain.check_zero(value.0)
        }
    }

    impl StageDomain for Counts {
        fn private(&mut self, wire: F128) -> Result<Value, BinaryJoltVerifierError> {
            self.reads += 1;
            Ok(Value(wire))
        }
        fn error(
            _: ClaimMismatch,
            mismatch: impl FnOnce() -> BinaryJoltVerifierError,
        ) -> BinaryJoltVerifierError {
            mismatch()
        }
    }

    // keep: (c) private lane values cannot change the outer read or operation counts
    #[test]
    fn outer_work_depends_only_on_shape() {
        let count = |a| {
            let (plan, bytes, prover) = outer_proof(a);
            let mut channel = Channel {
                stream: Stream::new(&bytes, 48),
                transcript: recorded_fixture(b"outer-stream"),
            };
            let mut phases = StreamPhases::new(plan);
            let mut counts = Counts::default();
            let output = verify_outer_in(
                1,
                None,
                None,
                &RecordEntries::default(),
                &mut channel,
                &mut phases,
                &mut counts,
            )
            .unwrap();
            phases.finish().unwrap();
            channel.stream.finish().unwrap();
            assert_eq!(channel.transcript.events(), prover.events());
            assert_eq!(output.claims.az.0, a);
            assert_eq!((counts.reads, counts.products, counts.checks), (24, 1, 1));
            counts
        };
        assert_eq!(count(F128::default()), count(F128::from_raw(17)));
    }

    // keep: (d) F2, coefficients, round grinds and single-field output absorbs share one cursor
    #[test]
    fn outer_stream_replays_zero_relation() {
        let zero = F128::default();
        let (plan, mut bytes, prover) = outer_proof(zero);
        let read = |bytes: &[u8]| {
            let mut channel = Channel {
                stream: Stream::new(bytes, 48),
                transcript: recorded_fixture(b"outer-stream"),
            };
            let mut phases = StreamPhases::new(plan.clone());
            let (output, aux) = verify_outer_stream(1, None, &mut channel, &mut phases)?;
            phases.finish()?;
            channel.stream.finish()?;
            assert!(aux.is_none());
            assert_eq!(output.claims.spartan_outer.az, zero);
            assert_eq!(channel.transcript.events(), prover.events());
            Ok::<_, BinaryJoltVerifierError>(())
        };
        read(&bytes).unwrap();
        let _ = bytes.pop();
        assert!(matches!(read(&bytes), Err(BinaryJoltVerifierError::Wire {
            at, error: ProofDecodeError::Truncated
        }) if at == bytes.len() + 1));
    }
}
