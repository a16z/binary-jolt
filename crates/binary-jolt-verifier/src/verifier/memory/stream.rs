//! Each batch checks its terminal before binding its output cells.
use super::{
    advice, continuation, memory_bytecode, memory_image, memory_read, memory_value, AdvisedRam,
    LateInputs, Memory, TensorClaim, VerifiedRead,
};
use crate::stages::memory::read::verify::ReadInputs;
use crate::{
    advice::AdvisedExecutionBinding,
    commitment::BitsCommitmentScheme,
    domain::{clear, clear_all, clear_ref, StageDomain},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    stages::link::binary::gf::RecordReduction as ProductReduction,
    stages::link::keccak::framework::EarlyMembers,
    stages::memory::bytecode::verify::{AddressInputs, Sender, Shape},
    stages::memory::value::verify::SnapshotEvaluations,
    stages::reduce::ports::prepare_ports_stream,
    statement::CheckedInputs,
    transcript::SessionTranscript,
    verifier::{reduce::in_batch, CycleSession, RouterSession},
};
use jolt_field::F128;

type Read<T> = Result<T, BinaryJoltVerifierError>;

const KECCAK: &str = "Keccak port links";
const PRODUCTS: &str = "binary product records";

#[expect(
    clippy::type_complexity,
    reason = "the memory claims and the tensor claims"
)]
pub(in crate::verifier) fn verify<S: BitsCommitmentScheme, T: SessionTranscript, D: StageDomain>(
    checked: &CheckedInputs<'_, S>,
    binding: Option<AdvisedExecutionBinding<'_>>,
    router: &mut RouterSession<'_, '_, T, S::VerifierState, D::Value>,
    cycles: &CycleSession<D::Value>,
    domain: &mut D,
) -> Read<(Memory<D::Value>, Option<Vec<TensorClaim>>)> {
    let channel = &mut router.channel;
    let r_bit = router
        .slots
        .x
        .get(..6)
        .ok_or(ProofDecodeError::ProofShape)?;
    let r_3 = cycles.output.r_3();
    let VerifiedRead {
        output: read,
        input_evaluation,
    } = memory_read::verify::verify_stream(
        checked,
        channel,
        &mut router.phases,
        &router.slots,
        &cycles.output,
        ReadInputs::upstream(&router.slots, &cycles.output),
        domain,
    )
    .map_err(|error| in_batch(error, "memory.read"))?;
    let image = (checked.static_geometry().is_some() && !checked.role().has_input())
        .then(|| {
            memory_image::verify::verify_stream(checked, channel, &router.slots, &read, domain)
        })
        .transpose()
        .map_err(|error| in_batch(error, "memory.image"))?;
    let address = read.a_ram().map_err(|_| ProofDecodeError::ProofShape)?;
    record!(read_points(&read, address));
    let advice_eval = binding
        .filter(|_| router.genesis.is_some())
        .map(|advice| {
            let region = advice.identity.region();
            advice::reduction::verify_stream(&region, address, r_bit, channel, domain)
        })
        .transpose()?;
    let requests =
        continuation::requests_with(checked, address, r_bit, &mut channel.transcript, |input| {
            let sent = channel.stream.vector(256)?;
            domain.receive(&continuation::snapshot_event(input).1);
            let columns = domain.coefficients(&sent)?.into_owned();
            let columns = clear_all(columns, "continuation snapshots")?.into_boxed_slice();
            let columns = columns
                .try_into()
                .map_err(|_| ProofDecodeError::ProofShape)?;
            Ok((columns, sent))
        })?;
    record!(stage("memory.value"));
    let snapshot = |value: Option<F128>| value.map(|v| clear(v, "continuation snapshots"));
    let snapshots = SnapshotEvaluations {
        input: snapshot(requests.evaluations.input).transpose()?,
        output: snapshot(requests.evaluations.output).transpose()?,
    };
    let value = memory_value::verify::verify_stream(
        checked,
        channel,
        &router.slots,
        &read,
        image.as_ref(),
        &snapshots,
        AdvisedRam {
            genesis: advice_eval.as_ref().map(|(eval, _)| eval.clone()),
        },
        |address, bit| {
            input_evaluation
                .as_ref()
                .and_then(|eval| eval.at(address, bit))
        },
        domain,
    )
    .map_err(|error| in_batch(error, "memory.value"))?;

    record!(stage("memory.bytecode"));
    let bytecode_error = |error| in_batch(error, "memory.bytecode");
    let upstream = (&router.slots, &cycles.output, &read, &value);
    let lanes = cycles.bigint_values.as_ref().map(|b| b.lane_claims());
    let (batch, claims) = memory_bytecode::verify::upstream_cells(checked, upstream, lanes)
        .map_err(bytecode_error)?;
    let points = memory_bytecode::verify::input_points(&batch);
    let challenges =
        memory_bytecode::verify::draw_host_challenges(checked, &batch, &mut channel.transcript)
            .map_err(bytecode_error)?;
    let families = checked.families();
    let early_links = if families.keccak_ports().is_empty() {
        Vec::new()
    } else {
        let values = clear_ref(&cycles.values.ports, KECCAK)?;
        checked.keccak_port_link((&cycles.output.ports, values), (r_bit, r_3))?
    };
    let early = router
        .keccak
        .as_mut()
        .map(|chain| {
            chain.draw_records(
                &early_links,
                &mut channel.transcript,
                &mut router.phases,
                &mut channel.stream,
                &mut *domain,
            )
        })
        .transpose()
        .map_err(bytecode_error)?;
    let addresses = early
        .as_ref()
        .map_or_else(Vec::new, |e| e.addresses.clone());
    if router.products.len() != cycles.products.len() || cycles.integer.len() > 1 {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let mut products = Vec::with_capacity(router.products.len());
    for (reg, (weights, count)) in router.products.iter().zip(&cycles.products) {
        products.push(router.phases.with(
            &mut channel.stream,
            &mut channel.transcript,
            |t, v| {
                reg.prepare(
                    families,
                    checked.records()?,
                    (
                        weights,
                        *count,
                        (value.claims.registers_val_evaluation.inc_hi.clone())
                            .map(|inc_hi| clear(inc_hi, PRODUCTS))
                            .transpose()?,
                    ),
                    (r_bit, r_3, value.r_5()),
                    (t, v),
                )
            },
        )?);
    }
    let late = LateInputs {
        draws: &cycles.output.ports,
        values: &cycles.values.ports,
        r_3,
        keccak_addresses: &addresses,
    };
    let deltas = router.prefix.as_ref().map(|p| &p.port_exit.deltas);
    let prefix = cycles.port_prefix(
        router.bigint.as_ref(),
        router.hash.as_ref(),
        &router.straddles,
        deltas,
        families,
    )?;
    #[cfg(feature = "test-utils")]
    let mut endpoint_start = None;
    let ((bytecode, keccak_endpoints, keccak_values, integer, binary, bigint_claims), ports) =
        prepare_ports_stream(
            checked,
            (&read, &value),
            prefix.as_ref(),
            (r_bit, late, Some(&cycles.output)),
            channel,
            &mut router.phases,
            |channel, held| {
                let keccak = early.as_ref().map_or_else(Vec::new, EarlyMembers::senders);
                let records = (products.iter())
                    .map(|product| clear_ref(&product.record, PRODUCTS))
                    .collect::<Read<Vec<&ProductReduction<D::Value>>>>()?;
                let (partitions, keccak_count) =
                    (keccak.len(), keccak.iter().map(|p| p.1.len()).sum());
                let senders = (keccak.into_iter())
                    .map(|partition| Box::new(partition) as Box<dyn Sender<D> + '_>)
                    .chain(cycles.integer.iter().map(|r| Box::new(r) as _))
                    .chain(records.into_iter().map(|record| Box::new(record) as _))
                    .chain(cycles.bigint.iter().map(|r| Box::new(r) as _))
                    .chain(held.iter().map(|family| Box::new(family) as _));
                let shape = Shape {
                    senders: senders.collect(),
                    columns: None,
                };
                let inputs = AddressInputs::new(&batch, &claims, &points)?;
                let (output, spans, endpoints) = memory_bytecode::verify::verify(
                    checked,
                    inputs,
                    &challenges,
                    &shape,
                    (channel, &mut *domain),
                )?;
                domain.record_fields("bytecode_folds", &output.bytecode_folds.values(domain));
                #[cfg(feature = "test-utils")]
                {
                    endpoint_start = crate::test_utils::grind_audit::rounds_end();
                }
                let (mut ends, mut spans) = (endpoints.into_iter(), spans.into_iter());
                let keccak: Vec<_> = ends.by_ref().take(keccak_count).collect();
                let keccak_values: Vec<_> = spans.by_ref().take(partitions).collect();
                let mut sent = ends.zip(spans);
                let mut integer = Vec::new();
                for (record, (end, span)) in cycles.integer.iter().zip(sent.by_ref()) {
                    let span = clear_all(span, "M record reduction")?;
                    integer.extend(record.verifier_claims(&end.point, &span)?);
                }
                let mut binary = Vec::new();
                for (product, (end, span)) in products.iter().zip(sent.by_ref()) {
                    binary.extend(product.finish(&end.point, &clear_all(span, PRODUCTS)?)?);
                }
                let binary = (!families.binary().is_empty()).then_some(binary);
                let mut bigint = Vec::new();
                for (record, (end, span)) in cycles.bigint.iter().zip(sent) {
                    let span = clear_all(span, "Xbigint record reduction")?;
                    bigint.extend(record.verifier_claims(&end.point, &span)?);
                }
                Ok((output, keccak, keccak_values, integer, binary, bigint))
            },
        )
        .map_err(bytecode_error)?;
    #[cfg(feature = "test-utils")]
    crate::test_utils::grind_audit::record_memory(endpoint_start, channel.stream.position());
    if !cycles.bigint.is_empty() {
        router
            .bigint_claims
            .get_or_insert_default()
            .extend(bigint_claims);
    }
    if let Some(chain) = &mut router.keccak {
        let values = (keccak_values.into_iter())
            .map(|values| clear_all(values, KECCAK))
            .collect::<Read<Vec<_>>>()?;
        chain.finish_records(r_3, &keccak_endpoints, values.iter().map(Vec::as_slice))?;
    }
    Ok((
        Memory {
            read,
            image,
            value,
            bytecode,
            requests,
            binary,
            ports,
            advice_eval,
        },
        router.coverage.as_ref().map(|_| integer),
    ))
}
