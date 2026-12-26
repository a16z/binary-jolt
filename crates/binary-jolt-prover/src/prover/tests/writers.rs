use super::plan_agreement::addi_chunks;
use super::sends::Unpad;
use crate::backend::BinaryJoltBackend;
use crate::commitment::BitsCommitmentProver;
use crate::plane::BinaryJoltWitness;
use crate::prover::{prove, prove_with_sends, wire_log, ProverPreprocessing, StageSink};
use crate::witness_fixtures::bigint_fixture::Call;
use crate::witness_fixtures::{bigint_fixture, binary_fixture};
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_transcript::event::{EventId, Sends};
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::RecordedTranscript;
use binary_jolt_verifier::verifier::{
    replay_bytes_in, replay_chunk_bytes, ByteAdmission, Chunk, Single, VerifyRequest,
};
use jolt_field::F128;
use std::borrow::Cow;

/// The wire items that carry stage fields.
const FIELD_KINDS: [&str; 5] = ["fields", "output", "input", "exit", "address"];
/// Fields that still bypass the sink: the Keccak wrapper's lanes, flags and
/// split values, and the schedule executor's rounds and computed values,
/// which serve the Keccak circuit and the WHIR opening.
const UNROUTED: [&str; 5] = [
    "keccak.output_lanes",
    "keccak.output_flags",
    "keccak.split",
    "round",
    "computed",
];

#[derive(Default)]
struct Sent(Vec<String>, Vec<u8>);

impl StageSink for Sent {}

impl Sends<F128> for Sent {
    fn send<'f>(&mut self, event: &EventId<'_>, fields: &'f [F128]) -> Cow<'f, [F128]> {
        self.0.push(format!("{event:?}"));
        self.1
            .extend(fields.iter().flat_map(|f| f.to_raw().to_le_bytes()));
        Cow::Borrowed(fields)
    }
}

#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "a panic fails the test"
)]
fn sends_every_field<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    chunk: bool,
) where
    S::TraceParameters: Default,
{
    let (mut sent, backend) = (Sent::default(), BinaryJoltBackend::optimized());
    let (proof, items) = wire_log::capture(|| {
        prove_with_sends(preprocessing, statement, witness, &backend, &mut sent).unwrap()
    });
    assert_eq!(
        proof,
        prove(preprocessing, statement, witness, &backend).unwrap()
    );
    let [items] = items.as_slice() else {
        panic!("one wire")
    };
    let wire = (items.iter())
        .filter(|i| FIELD_KINDS.contains(&i.kind) && !UNROUTED.contains(&i.label))
        .flat_map(|i| &proof[i.range.clone()]);
    assert!(wire.eq(&sent.1), "a stage field bypassed the sink");
    let mut ids = sent.0.clone();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), sent.0.len(), "two sends share an identity");
    let (verifier, mut replay) = (preprocessing.verifier(), Unpad::default());
    if chunk {
        let request = VerifyRequest::chunk_bytes(verifier, statement, &proof, Chunk::default());
        let _ = replay_chunk_bytes::<RecordedTranscript, _, _>(request, &mut replay).unwrap();
    } else {
        let admission = (ByteAdmission::Execution, Single::default());
        let request = VerifyRequest::bytes(verifier, statement, &proof, admission.0, admission.1);
        let _ = replay_bytes_in::<RecordedTranscript, _, _>(request, &mut replay).unwrap();
    }
    assert_eq!(
        replay.received, sent.0,
        "the receives differ from the sends"
    );
}

// keep: (c) every stage field of an M, Keccak and Xbigint, BitZ and chunk
// proof leaves through the sink in wire order under a distinct identity, the
// replay receives exactly the sends, and the sink leaves the clear proof
// unchanged.
#[test]
fn every_stage_field_passes_through_the_sink() {
    let m = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zbc)
        .with(Addon::Xgf128);
    let binary = binary_fixture::prepare(m.with(Addon::Zicclsm), ProgramMode::Public);
    sends_every_field(
        &binary.preprocessing,
        &binary.statement,
        &binary.witness,
        false,
    );

    let config = bigint_fixture::configuration(true).with(Addon::M);
    let row = bigint_fixture::descriptor_with_configuration(config).encode();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row).unwrap();
    let calls = [Call::MulMod(0, [21, 0, 0, 0], [37, 0, 0, 0]), Call::Keccak];
    let bigint = bigint_fixture::trace_configured_calls(6, &calls, config, &admission);
    sends_every_field(
        &bigint.preprocessing,
        &bigint.statement,
        &bigint.witness,
        false,
    );

    let (preprocessing, chunks) = addi_chunks();
    let chunk = &chunks[0];
    sends_every_field(&preprocessing, &chunk.statement, &chunk.witness, true);
}
