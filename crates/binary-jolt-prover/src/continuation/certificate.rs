use super::{
    resources,
    scheduler::Task,
    seal::{ChunkTasks, SealSnapshot},
    ChunkingError, ProvenChunk,
};
use crate::error::BinaryJoltProverError;
use binary_jolt_verifier::{
    continuation::Continuation,
    hash_suite::HashSuite,
    join::ChunkProof,
    snapshot::{SnapshotCertificate, SnapshotContext, SnapshotRequest},
    verifier::VerifiedChunk,
};
use jolt_field::CanonicalBytes;
use std::{
    error::Error as StdError,
    io::{Error as IoError, Result as IoResult},
    marker::PhantomData,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{channel, Receiver},
        Arc, Mutex, PoisonError, Weak,
    },
};

const WORKER_AUTH_DOMAIN: &[u8] = b"binary-jolt.c2.worker-auth.v1";

/// Computes the 32-byte domain-separated, length-framed SHA3-256 worker
/// authorization digest over the verified seam pair, generation, and seals.
/// This is a local consistency check outside every protocol transcript.
pub fn worker_authorization_digest(
    context: &SnapshotContext,
    generation: u64,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
) -> Result<[u8; 32], ChunkingError> {
    if context.cut == 0
        || generation == 0
        || out.chunk.checked_add(1) != Some(context.cut)
        || input.chunk != context.cut
        || out.snapshot != input.snapshot
    {
        return Err(ChunkingError::Dimension);
    }
    out.validate()?;
    input.validate()?;
    let mut payload = Vec::with_capacity(9_000);
    push_framed(&mut payload, WORKER_AUTH_DOMAIN);
    push_framed(&mut payload, &context.identity.session_id(false));
    push_framed(&mut payload, &context.key_digest);
    payload.extend_from_slice(&context.cut.to_le_bytes());
    payload.extend_from_slice(&generation.to_le_bytes());

    payload.push(out.snapshot.n());
    payload.extend_from_slice(&out.snapshot.root());
    match out.snapshot.samples() {
        None => payload.extend_from_slice(&0_u32.to_le_bytes()),
        Some(samples) => {
            payload.extend_from_slice(&2_u32.to_le_bytes());
            for sample in samples {
                let mut buf = [0_u8; 16];
                sample.to_bytes_le(&mut buf);
                payload.extend_from_slice(&buf);
            }
        }
    }

    for request in [out, input] {
        payload.extend_from_slice(&request.chunk.to_le_bytes());
        payload.extend_from_slice(&(request.row_point.len() as u32).to_le_bytes());
        for &coord in &request.row_point {
            let mut buf = [0_u8; 16];
            coord.to_bytes_le(&mut buf);
            payload.extend_from_slice(&buf);
        }
        for &coord in &request.column_point {
            let mut buf = [0_u8; 16];
            coord.to_bytes_le(&mut buf);
            payload.extend_from_slice(&buf);
        }
        for &col in request.columns.as_ref() {
            let mut buf = [0_u8; 16];
            col.to_bytes_le(&mut buf);
            payload.extend_from_slice(&buf);
        }
    }

    push_framed(&mut payload, &seals[0]);
    push_framed(&mut payload, &seals[1]);
    Ok(HashSuite::Sha3_256.digest(&payload))
}

fn push_framed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

pub(super) enum ChunkReceipt {
    Verified(VerifiedChunk),
}

impl ChunkReceipt {
    fn request_in(&self) -> Option<&SnapshotRequest> {
        match self {
            Self::Verified(receipt) => receipt.request_in(),
        }
    }

    fn request_out(&self) -> Option<&SnapshotRequest> {
        match self {
            Self::Verified(receipt) => receipt.request_out(),
        }
    }

    fn seal(&self) -> Option<[u8; 32]> {
        match self {
            Self::Verified(receipt) => receipt.seal(),
        }
    }
}

pub(super) struct CertificateInput {
    pub context: SnapshotContext,
    pub generation: u64,
    pub authorization: [u8; 32],
    pub out: SnapshotRequest,
    pub input: SnapshotRequest,
    pub seals: [[u8; 32]; 2],
}

impl CertificateInput {
    pub fn new(
        context: SnapshotContext,
        generation: u64,
        previous: &ChunkReceipt,
        receipt: &ChunkReceipt,
    ) -> Result<Self, ChunkingError> {
        let out = previous
            .request_out()
            .ok_or(ChunkingError::Dimension)?
            .clone();
        let input = receipt
            .request_in()
            .ok_or(ChunkingError::Dimension)?
            .clone();
        let seals = [
            previous.seal().ok_or(ChunkingError::Dimension)?,
            receipt.seal().ok_or(ChunkingError::Dimension)?,
        ];
        let authorization =
            worker_authorization_digest(&context, generation, &out, &input, &seals)?;
        Ok(Self {
            context,
            generation,
            authorization,
            out,
            input,
            seals,
        })
    }

    pub fn open(&self, snapshot: SealSnapshot) -> Result<SnapshotCertificate, ChunkingError> {
        // Recompute authorization from immutable seam inputs before opening.
        let expected = worker_authorization_digest(
            &self.context,
            self.generation,
            &self.out,
            &self.input,
            &self.seals,
        )?;
        if expected != self.authorization {
            snapshot.cancel();
            return Err(ChunkingError::Dimension);
        }
        tracing::info_span!(
            "continuation.certificate.open",
            chunk = u64::from(self.context.cut)
        )
        .in_scope(|| {
            resources::record_snapshot("opening_snapshot", snapshot.host());
            let result = snapshot.prove_certificate_authorized(
                &self.context,
                self.generation,
                self.authorization,
                &self.out,
                &self.input,
                &self.seals,
            );
            resources::record_snapshot("opening_snapshot", None);
            result
        })
    }
}

type CertificateResult = Result<SnapshotCertificate, ChunkingError>;

type CancelHook = Weak<dyn Fn() + Send + Sync>;

/// Tracks copy tasks for one stream. Cancellation invalidates their results
/// even if a task finished before the consumer collected its certificate.
pub struct CertificateWorker {
    tasks: ChunkTasks,
    cancelled: Arc<AtomicBool>,
    active_cancel: Arc<Mutex<Option<CancelHook>>>,
    caller: PhantomData<Rc<()>>,
}

fn cancelled_error() -> ChunkingError {
    worker_error(IoError::other("snapshot certificate worker cancelled"))
}

impl CertificateWorker {
    pub fn new() -> IoResult<Self> {
        if rayon::current_thread_index().is_some() {
            return Err(IoError::other(
                "certificate worker must start outside Rayon",
            ));
        }
        Ok(Self {
            tasks: ChunkTasks::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
            active_cancel: Arc::default(),
            caller: PhantomData,
        })
    }

    /// Invalidates queued and buffered results, cancels the in-flight copy
    /// and waits for the scheduler to release all snapshot leases.
    pub fn cancel_and_drain(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        let hook = self
            .active_cancel
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .and_then(|hook| hook.upgrade());
        if let Some(cancel) = hook {
            cancel();
        }
        self.tasks.drain();
    }

    pub(super) fn submit(
        &self,
        snapshot: SealSnapshot,
        input: CertificateInput,
    ) -> Result<PendingCertificate, ChunkingError> {
        if self.cancelled.load(Ordering::Acquire) {
            snapshot.cancel();
            return Err(cancelled_error());
        }
        let (result, receive) = channel();
        let cancelled = Arc::clone(&self.cancelled);
        let active = Arc::clone(&self.active_cancel);
        let _submit = tracing::info_span!("continuation.certificate.submit").entered();
        self.tasks
            .submit(Task::Certificate, move || {
                // The copy engine runs one opening at a time. A strong reference here
                // after completion would keep a retired device slot unavailable.
                let hook = snapshot.cancel_handle();
                *active.lock().unwrap_or_else(PoisonError::into_inner) =
                    hook.as_ref().map(Arc::downgrade);
                if cancelled.load(Ordering::Acquire) {
                    snapshot.cancel();
                    let _ = result.send(Err(cancelled_error()));
                    return;
                }
                let certificate = tracing::info_span!(
                    "continuation.certificate.worker",
                    chunk = u64::from(input.context.cut)
                )
                .in_scope(|| input.open(snapshot));
                drop(hook);
                let _ = result.send(certificate);
            })
            .map_err(worker_error)?;
        Ok(PendingCertificate::Scheduled {
            result: receive,
            cancelled: Arc::clone(&self.cancelled),
        })
    }
}

impl Drop for CertificateWorker {
    fn drop(&mut self) {
        self.tasks.drain();
    }
}

fn worker_error(error: impl StdError + Send + Sync + 'static) -> ChunkingError {
    BinaryJoltProverError::Scheme(Box::new(error)).into()
}

pub(super) enum PendingCertificate {
    Ready(SnapshotCertificate),
    Scheduled {
        result: Receiver<CertificateResult>,
        cancelled: Arc<AtomicBool>,
    },
}

impl PendingCertificate {
    pub(super) fn resolve(self, chunk: u32) -> Result<SnapshotCertificate, ChunkingError> {
        match self {
            Self::Ready(certificate) => Ok(certificate),
            Self::Scheduled { result, cancelled } => {
                if rayon::current_thread_index().is_some() {
                    return Err(worker_error(IoError::other(
                        "certificate wait must run outside Rayon",
                    )));
                }
                if cancelled.load(Ordering::Acquire) {
                    return Err(cancelled_error());
                }
                let certificate = tracing::info_span!("continuation.certificate.wait", chunk)
                    .in_scope(|| result.recv())
                    .map_err(worker_error)??;
                if cancelled.load(Ordering::Acquire) {
                    return Err(cancelled_error());
                }
                Ok(certificate)
            }
        }
    }
}

/// A verified chunk waiting for its incoming snapshot certificate. A certificate
/// error invalidates the execution, including previously published chunks.
pub struct PendingChunk {
    pub(super) chunk: ChunkProof,
    pub(super) certificate: Option<PendingCertificate>,
}

impl PendingChunk {
    /// Waits outside Rayon for the certificate before releasing the proof.
    pub fn finish(self) -> Result<ProvenChunk, ChunkingError> {
        let chunk = self
            .chunk
            .statement
            .continuation
            .as_ref()
            .map_or(0, Continuation::index);
        let certificate = self
            .certificate
            .map(|pending| pending.resolve(chunk))
            .transpose()?;
        Ok(ProvenChunk {
            chunk: self.chunk,
            certificate,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuation::ResidentSnapshot;
    use binary_jolt_arith::Configuration;
    use binary_jolt_kernels::column_pass::column_pass;
    use binary_jolt_pcs::snapshot::Snapshot;
    use binary_jolt_verifier::{
        snapshot::SnapshotIdentity,
        transcript::{Identity, ProgramMode},
    };
    use jolt_field::F128;
    use std::sync::{Barrier, Condvar};

    struct BlockingSnapshot {
        id: SnapshotIdentity,
        entered: Arc<Barrier>,
        cancelled: Arc<(Mutex<bool>, Condvar)>,
    }

    impl ResidentSnapshot for BlockingSnapshot {
        fn identity(&self) -> SnapshotIdentity {
            self.id
        }

        fn cancel(&self) {
            let (lock, cvar) = &*self.cancelled;
            *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
            cvar.notify_all();
        }

        fn cancel_handle(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
            let state = Arc::clone(&self.cancelled);
            Some(Arc::new(move || {
                let (lock, cvar) = &*state;
                *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
                cvar.notify_all();
            }))
        }

        fn prove_certificate(
            self: Box<Self>,
            context: &SnapshotContext,
            out: &SnapshotRequest,
            input: &SnapshotRequest,
            seals: &[[u8; 32]; 2],
        ) -> Result<SnapshotCertificate, ChunkingError> {
            let _ = self.entered.wait();
            let (lock, cvar) = &*self.cancelled;
            let mut flag = lock.lock().unwrap_or_else(PoisonError::into_inner);
            while !*flag {
                flag = cvar.wait(flag).unwrap_or_else(PoisonError::into_inner);
            }
            drop(flag);
            let cpu = Snapshot::commit(&[1_u64; 32])?;
            Ok(cpu.prove_certificate(context, out, input, seals)?)
        }
    }

    fn sample_input(cpu: &Snapshot) -> CertificateInput {
        let context = SnapshotContext {
            identity: Identity::new(Configuration::RV64I, ProgramMode::Public, 1),
            key_digest: [5; 32],
            cut: 1,
        };
        let req = |chunk, seed: u128| {
            let row_point = vec![F128::from_raw(seed); 3];
            #[expect(clippy::unwrap_used, reason = "fixed 32-word snapshot fixture")]
            let columns = Box::new(column_pass(cpu.rows(), &row_point).unwrap());
            SnapshotRequest {
                chunk,
                snapshot: cpu.identity(),
                row_point,
                column_point: [F128::from_raw(seed + 1); 8],
                columns,
            }
        };
        let (out, input) = (req(0, 7), req(1, 19));
        let seals = [[1; 32], [2; 32]];
        #[expect(clippy::unwrap_used, reason = "valid adjacent cut fixture")]
        let authorization = worker_authorization_digest(&context, 1, &out, &input, &seals).unwrap();
        CertificateInput {
            context,
            generation: 1,
            authorization,
            out,
            input,
            seals,
        }
    }

    // keep: (e) cancel_and_drain propagates to both in-flight and buffered certificates so neither can resolve Ok.
    #[test]
    #[expect(clippy::unwrap_used, reason = "deterministic cancellation race test")]
    fn cancel_and_drain_rejects_in_flight_and_buffered_certificates() {
        let cpu = Snapshot::commit(&[1_u64; 32]).unwrap();
        let entered = Arc::new(Barrier::new(2));
        let cancelled = Arc::new((Mutex::new(false), Condvar::new()));
        let snap = SealSnapshot::Resident(Box::new(BlockingSnapshot {
            id: cpu.identity(),
            entered: Arc::clone(&entered),
            cancelled: Arc::clone(&cancelled),
        }));

        // In-flight cancellation race: worker is blocked mid-open until cancel_and_drain fires its cancel_handle.
        let mut worker = CertificateWorker::new().unwrap();
        let pending = worker.submit(snap, sample_input(&cpu)).unwrap();
        let _ = entered.wait();
        worker.cancel_and_drain();
        assert!(*cancelled.0.lock().unwrap());
        assert!(pending.resolve(1).is_err());

        // The copy engine starts the second job after the first has buffered its result.
        // Cancel while the second opening is in flight.
        let mut worker2 = CertificateWorker::new().unwrap();
        let snap_buffered = SealSnapshot::Host(Box::new(Snapshot::commit(&[1_u64; 32]).unwrap()));
        let pending_buffered = worker2.submit(snap_buffered, sample_input(&cpu)).unwrap();
        let entered2 = Arc::new(Barrier::new(2));
        let cancelled2 = Arc::new((Mutex::new(false), Condvar::new()));
        let snap_gate = SealSnapshot::Resident(Box::new(BlockingSnapshot {
            id: cpu.identity(),
            entered: Arc::clone(&entered2),
            cancelled: Arc::clone(&cancelled2),
        }));
        let pending_gate = worker2.submit(snap_gate, sample_input(&cpu)).unwrap();
        let _ = entered2.wait();
        let queued_cancel = Arc::new((Mutex::new(false), Condvar::new()));
        let queued = SealSnapshot::Resident(Box::new(BlockingSnapshot {
            id: cpu.identity(),
            entered: Arc::new(Barrier::new(1)),
            cancelled: Arc::clone(&queued_cancel),
        }));
        let pending_queued = worker2.submit(queued, sample_input(&cpu)).unwrap();
        worker2.cancel_and_drain();
        assert!(*cancelled2.0.lock().unwrap());
        assert!(*queued_cancel.0.lock().unwrap());
        assert!(pending_buffered.resolve(1).is_err());
        assert!(pending_gate.resolve(1).is_err());
        assert!(pending_queued.resolve(1).is_err());
    }
}
