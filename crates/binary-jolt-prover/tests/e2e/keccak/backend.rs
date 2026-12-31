use super::compiled;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{BitsCommitmentProver, PcsDispatchError},
    error::BinaryJoltProverError,
    optimized::source::SourcePreparation,
    plane::DigitWord,
    prover::{backend::*, prove_admitted_in},
};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::{
    commitment::BitsCommitmentScheme, program::ProgramMode, transcript::PreparedTranscript,
};
use rayon::ThreadPoolBuilder;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::sync_channel,
    },
    thread,
    time::Duration,
};

struct CountingShards(AtomicUsize);

impl ProvingBackend for CountingShards {
    type Sink = ClearSends;
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        let rows = input.host_rows()?;
        commit_cpu_trace(input.commit, rows, transcript, input.defer)
    }

    fn open_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: S::DispatchState,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Output,
        _: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError> {
        open_cpu_trace(setup, oracle, request, transcript, wire)
    }

    fn front<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        op: FrontOp<'_, '_, '_, S, T, D, Self::Sink>,
    ) -> Result<FrontOut, BinaryJoltProverError> {
        if matches!(op, FrontOp::KeccakPortShards { .. }) {
            let _ = self.0.fetch_add(1, Ordering::Relaxed);
        }
        CpuBackend.front(op)
    }
}

// keep: (a) the public proof entry dispatches the shard override once, with the CPU proof bytes
#[test]
fn overridden_port_shards_run_once_and_keep_the_cpu_proof_bytes() {
    let prepared = compiled(ProgramMode::Committed);
    let backend = CountingShards(AtomicUsize::new(0));
    let proof = prove_admitted_in(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        None,
        &BinaryJoltBackend::optimized(),
        &backend,
        &Default::default(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap();
    assert_eq!(backend.0.load(Ordering::Relaxed), 1);
    assert_eq!(proof, prepared.prove().unwrap());
}

struct ResidentHashPreparation(AtomicBool);

impl ProvingBackend for ResidentHashPreparation {
    type Sink = ClearSends;
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        let rows = input.host_rows()?;
        commit_cpu_trace(input.commit, rows, transcript, input.defer)
    }

    fn open_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: S::DispatchState,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Output,
        _: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError> {
        open_cpu_trace(setup, oracle, request, transcript, wire)
    }

    fn query<S: BitsCommitmentScheme>(
        &self,
        op: BackendQuery<'_, '_, S>,
    ) -> Result<QueryOut, BinaryJoltProverError> {
        match op {
            BackendQuery::HasResidentPorts { .. } => {
                Ok(QueryOut::Bool(self.0.swap(false, Ordering::Relaxed)))
            }
            other => CpuBackend.query(other),
        }
    }
}

// keep: (b) resident Keccak preparation must not deadlock a single-worker Rayon pool
#[test]
fn resident_hash_preparation_completes_on_one_worker_global_pool() {
    let _ = ThreadPoolBuilder::new().num_threads(1).build_global();
    let prepared = compiled(ProgramMode::Committed);
    let expected = prepared.prove().unwrap();
    let (tx, rx) = sync_channel(1);
    let helper = thread::spawn(move || {
        let (result, ()) = rayon::join(
            move || {
                assert!(rayon::current_thread_index().is_some());
                let backend = ResidentHashPreparation(AtomicBool::new(true));
                let proof = prove_admitted_in(
                    &prepared.preprocessing,
                    &prepared.statement,
                    &prepared.witness,
                    None,
                    &BinaryJoltBackend::optimized(),
                    &backend,
                    &Default::default(),
                    SourcePreparation::Cpu,
                    |_| {},
                );
                (proof, !backend.0.load(Ordering::Relaxed))
            },
            || (),
        );
        let _ = tx.send(result);
    });
    let (proof, entered_resident) = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("resident hash preparation deadlocked on a one-worker Rayon pool");
    helper.join().unwrap();
    assert!(entered_resident);
    assert_eq!(proof.unwrap(), expected);
}
