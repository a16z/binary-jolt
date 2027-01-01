use super::*;
#[cfg(feature = "test-utils")]
use crate::continuation::ChunkSealer;
use crate::continuation::ProvenChunk;
use crate::prover::{
    commit_cpu_trace, open_cpu_trace, ClearSends, CpuBackend, LinearTraceRequest, ProvingBackend,
    TraceCommitInput,
};
use crate::{
    backend::BinaryJoltBackend,
    commitment::{BitsCommitmentProver, PcsDispatchError},
    plane::DigitWord,
};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::transcript::PreparedTranscript;
use std::cell::Cell;

// keep: (b) the by-value CPU path skipped WHIR codeword deferral for continuation chunks
#[test]
fn cpu_defers_whir_once_per_continuation_commit() {
    use crate::commitment::whir::TRACE_DEFERRALS;
    use crate::continuation::chunk_execution;
    use crate::prover::{prove, prove_owned};

    let cfg = Configuration::RV64I.with(Addon::M);
    let mut words = vec![asm::addi(0, 0, 0); 35];
    words.push(asm::jolt_success());
    let (prep, stmt, facts) = committed_program(&words, cfg, Some(&rows::fixture(cfg, 2).unwrap()));
    let params = prep.registered_parameters().unwrap();
    let kernels = BinaryJoltBackend::optimized();
    for (log_t, count) in [
        (TraceExponent::literal::<5>(), 2),
        (TraceExponent::literal::<6>(), 1),
    ] {
        let run =
            chunk_execution(&prep, &stmt, log_t, &facts[..words.len()], None, &params).unwrap();
        assert_eq!(run.chunks.len(), count);
        for chunk in run.chunks {
            let statement = &chunk.statement;
            let expected = usize::from(count > 1);
            TRACE_DEFERRALS.set(0);
            let ordinary = prove(&prep, statement, &chunk.witness, &kernels).unwrap();
            assert_eq!(TRACE_DEFERRALS.replace(0), expected);
            let explicit = prove_owned(
                &prep,
                statement,
                chunk.witness,
                &kernels,
                &CpuBackend,
                |_| {},
            )
            .unwrap();
            assert_eq!(TRACE_DEFERRALS.replace(0), expected);
            assert_eq!(ordinary, explicit);
        }
    }
}

type State<S> = <S as BitsCommitmentProver>::DispatchState;
struct CountingBackend(Cell<(usize, usize)>);

impl ProvingBackend for CountingBackend {
    type Sink = ClearSends;
    type Oracle<S: BitsCommitmentProver> = State<S>;

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, State<S>), PcsDispatchError> {
        self.0
            .update(|(commits, deferred)| (commits + 1, deferred + usize::from(input.defer)));
        let rows = input.host_rows()?;
        commit_cpu_trace(input.commit, rows, transcript, input.defer)
    }

    fn open_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: State<S>,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
        _: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError> {
        open_cpu_trace(setup, oracle, request, transcript, wire)
    }
}

// keep: (d) a borrowed proving backend preserves RV64IM chunk, certificate and seal bytes
#[test]
fn rv64im_stream_uses_backend_for_every_chunk_and_preserves_wire() {
    let cfg = Configuration::RV64I.with(Addon::M);
    let mut words = vec![asm::addi(5, 0, 3), mul(6, 5, 5)];
    words.resize(62, asm::addi(0, 0, 0));
    words.extend([mul(6, 6, 5), asm::jolt_success()]);
    let (prep, stmt, facts) = committed_program(&words, cfg, Some(&rows::fixture(cfg, 2).unwrap()));
    let parameters = Default::default();
    let kernels = BinaryJoltBackend::optimized();
    let proving = CountingBackend(Cell::default());
    let builder = || {
        ChunkBuilder::new(
            &prep,
            &stmt,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )
        .unwrap()
    };
    let mut cpu = builder().into_prover(&kernels);
    let mut counted = builder()
        .into_prover_with_backend(&kernels, &proving)
        .unwrap();

    let vp = prep.verifier();
    let wire = |mut proved: ProvenChunk, finished| {
        let seal = proved.verify_receipt(vp, None).unwrap().seal().unwrap();
        let certificate = proved.take_certificate_wire().unwrap().map(|w| w.bytes);
        assert_eq!(certificate.is_some(), finished > 1);
        let statement = proved.chunk.statement;
        let bytes = proved.chunk.proof;
        (statement, bytes, certificate, seal)
    };
    let assert_parity = |expected, actual, finished| {
        assert_eq!(proving.0.get(), (finished, finished));
        assert_eq!(wire(actual, finished), wire(expected, finished));
    };
    let mut cuts = facts[..words.len()].iter().filter_map(|&fact| {
        let (expected, actual) = (cpu.push(fact).unwrap(), counted.push(fact).unwrap());
        assert_eq!(actual.is_some(), expected.is_some());
        expected.zip(actual)
    });
    let (expected, actual) = cuts.next().unwrap();
    assert_parity(expected, actual, 1);
    assert!(cuts.next().is_none());
    assert_parity(cpu.finish().unwrap(), counted.finish().unwrap(), 2);
    #[cfg(feature = "test-utils")]
    let _method = ChunkSealer::<WhirBits>::sharing_advice_of;
}
