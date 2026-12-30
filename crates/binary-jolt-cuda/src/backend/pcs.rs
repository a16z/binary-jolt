//! Ownership of staged trace rows, committed oracles and their opening dispatch.

use std::error::Error as StdError;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::ptr;
use std::sync::{Arc, PoisonError};

use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::commitment::{BitsCommitmentProver, PcsDispatchError};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::BinaryWitnessView;
use binary_jolt_prover::prover::{TraceCommit, TraceOpeningRequest};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::commitment::BitsWire;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::F128;

use super::{device, CudaOracle, CudaResidentRows, CudaSession, DeviceOracle};
use crate::device::telemetry::Stage;
use crate::device::whir::PopulatedAuxiliaryRows;
use crate::device::whir::{
    self, FoldedAuxiliaryOracle, FoldedWhirError, RecordRows, RecordRowsLease, RowsClaim,
    WhirWorkspace,
};
use crate::device::{DeviceTable, OpError};

/// Committed rows that a [`CudaSession`] keeps for its trace expansion. They
/// share the claim under which ingress staged them, so no other ingress can
/// replace the region's contents before expansion publishes the trace under
/// that claim, whether the CPU or the device committed them.
pub(super) struct StagedRows {
    /// The staged host rows, or `None` for device-executed chunks.
    pub(super) host: Option<Arc<[BitsRow]>>,
    pub(super) row_count: usize,
    pub(super) claim: RowsClaim,
    pub(super) owner: Arc<()>,
}

impl StagedRows {
    pub(super) fn new(resident: &CudaResidentRows) -> Self {
        Self {
            host: resident.host.clone(),
            row_count: resident.row_count,
            claim: resident.claimed.share(),
            owner: Arc::new(()),
        }
    }

    /// Whether the region still holds `witness`'s rows under `workspace`'s claim.
    pub(super) fn holds_witness(
        &self,
        workspace: &Arc<WhirWorkspace>,
        witness: BinaryWitnessView<'_>,
        total_rows: usize,
    ) -> bool {
        if !self.claim.belongs_to(workspace) {
            return false;
        }
        match witness.bits() {
            Ok(native) => self.host.as_ref().is_some_and(|host| {
                ptr::eq(host.as_ptr(), native.as_ptr()) && native.len() <= host.len()
            }),
            Err(_) => {
                self.host.is_none()
                    && self.row_count == total_rows
                    && self.claim.rows() == total_rows
            }
        }
    }
}

impl Debug for StagedRows {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("StagedRows")
            .field("rows", &self.row_count)
            .finish_non_exhaustive()
    }
}

pub(super) fn scheme(error: impl StdError + Send + Sync + 'static) -> PcsDispatchError {
    PcsDispatchError::Scheme(Box::new(error))
}

pub(super) struct CudaAuxiliaryCommitted {
    pub(super) source: AuxSource,
    pub(super) oracle: FoldedAuxiliaryOracle,
}

impl CudaAuxiliaryCommitted {
    pub(super) fn commit<T: PreparedTranscript>(
        source: &AuxSource,
        rows: PopulatedAuxiliaryRows,
        transcript: &mut T,
    ) -> Result<(Vec<u8>, Self), BinaryJoltProverError> {
        let (root, oracle) = rows.commit(transcript).map_err(device)?;
        let mut commitment = Vec::new();
        BitsWire::write(&root, &mut commitment);
        Ok((
            commitment,
            Self {
                source: source.clone(),
                oracle,
            },
        ))
    }
}

impl CudaSession<'_> {
    pub(super) fn record_rows_lease(&self) -> Option<Arc<RecordRows>> {
        self.record_rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()?
            .upgrade()
    }

    pub(super) fn committed_record_rows(
        &self,
        expanded: &RowsClaim,
        integer_rows: Option<&Arc<[BitsRow]>>,
    ) -> Result<Option<DeviceTable<F128>>, BinaryJoltProverError> {
        let Some(records) = self.record_rows_lease() else {
            return Ok(None);
        };
        if !records.matches(self.context.whir_workspace(), expanded, integer_rows) {
            return Ok(None);
        }
        let Some(id) = self.context.device().plan.committed_rows() else {
            return Ok(None);
        };
        let len = expanded
            .rows()
            .checked_mul(2)
            .ok_or_else(|| device(OpError::Address))?;
        let table = self
            .context
            .reserve(id, len)
            .map_err(device)?
            .into_read_only();
        Ok(Some(table))
    }

    #[cfg(test)]
    pub(crate) fn stage_test_rows(
        &self,
        host: &Arc<[BitsRow]>,
    ) -> Result<CudaResidentRows, BinaryJoltProverError> {
        let Some(offset) = whir::rows_offset(&self.context.device().plan, host.len()) else {
            return Err(self.fail_device_stage("ingress"));
        };
        if self.shape.is_strict_release() {
            return Err(self.fail_device_stage("ingress"));
        }
        let claimed = whir::stage_rows(&self.context, offset, host.len(), host.as_flattened())
            .map_err(device)?;
        self.record(0);
        Ok(CudaResidentRows {
            proof: None,
            claimed,
            host: Some(Arc::clone(host)),
            row_count: host.len(),
        })
    }

    pub(super) fn commit_resident_trace_impl<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        resident: CudaResidentRows,
        transcript: &mut T,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        if resident.host.is_some() || !resident.claimed.belongs_to(self.context.whir_workspace()) {
            return Err(scheme(FoldedWhirError::Binding));
        }
        let proof_id = resident
            .proof
            .ok_or_else(|| scheme(FoldedWhirError::Binding))?;
        let binding = self
            .proofs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .commit_proof(proof_id)?
            .ok_or_else(|| scheme(FoldedWhirError::Binding))?;
        let mut committed = self.track_for(Some(proof_id), Stage::Commit, || {
            self.measure(1, || {
                let owner = self.keep_rows_after_commit().then(|| {
                    let staged = StagedRows::new(&resident);
                    let owner = Arc::clone(&staged.owner);
                    self.staged
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .rows = Some(staged);
                    owner
                });
                self.commit_claimed_rows(commit, resident, transcript)
                    .inspect_err(|_| self.release_staged(owner.as_ref()))
            })
        })?;
        *committed.1.binding() = Some(binding);
        self.check_strict_bigint_commit_shape(committed.1.device_shape())
            .map_err(scheme)?;
        Ok(committed)
    }

    /// Commits ingress's rows on the device, failing closed when the plan does
    /// not admit the commit shape.
    fn commit_claimed_rows<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        resident: CudaResidentRows,
        transcript: &mut T,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let device = S::whir().and_then(|types| {
            let parameters = (types.parameters)(commit.parameters);
            CheckedCommitShape::trace(commit.geometry, parameters, commit.trace_opening)
                .ok()
                .map(|shape| shape.with_hash_suite(commit.suite))
                .filter(|shape| whir::admits(&self.context.device().plan, shape))
                .map(|shape| (types, shape))
        });
        let record_rows = self.shape.holds_record_rows().then(|| {
            let lease = RecordRowsLease::new_device(&resident.claimed);
            *self
                .record_rows
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(lease.downgrade());
            lease
        });
        let Some((types, shape)) = device else {
            return Err(scheme(self.fail_device_stage("whir.commit")));
        };
        let committed_shape = shape.clone();
        let (commitment, oracle) = {
            let _span = tracing::info_span!("cuda.whir.commit").entered();
            whir::commit_claimed_with(&self.context, resident.claimed, shape, transcript, None)
                .map_err(scheme)?
        };
        self.record(1);
        self.note_whir_commit_completion();
        Ok((
            (types.commitment)(commitment),
            CudaOracle::new(DeviceOracle {
                binding: None,
                shape: committed_shape,
                oracle: oracle.retain_record_rows(record_rows),
            }),
        ))
    }

    pub(super) fn open_rows<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        _setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), PcsDispatchError> {
        let oracle = oracle.device.oracle;
        if !oracle.belongs_to(self.context.whir_workspace()) {
            return Err(scheme(FoldedWhirError::Binding));
        }
        drop(self.take_staged());
        drop(
            self.record_rows
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        let Some(types) = S::whir() else {
            return Err(PcsDispatchError::DeviceOracle);
        };
        match request {
            TraceOpeningRequest::Public(trace) => {
                oracle.open_stream(trace, transcript, wire).map_err(scheme)
            }
            TraceOpeningRequest::Committed {
                trace,
                static_state: state,
                statics,
            } => oracle
                .open_committed_stream(
                    (types.static_state)(state),
                    trace,
                    statics,
                    transcript,
                    wire,
                )
                .map_err(scheme),
        }
        .inspect_err(|_| {
            let generation = self.resident_session_binding().active_generation;
            if generation != 0 {
                self.poison_resident_generation(generation);
            }
        })?;
        self.note_whir_main_open_completion();
        Ok(())
    }

    pub(super) fn release_staged(&self, owner: Option<&Arc<()>>) {
        if let Some(owner) = owner {
            let mut staged = self.staged.lock().unwrap_or_else(PoisonError::into_inner);
            drop(staged.rows.take_if(|rows| Arc::ptr_eq(&rows.owner, owner)));
        }
    }

    pub(super) fn take_staged(&self) -> Option<StagedRows> {
        self.staged
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .rows
            .take()
    }
}
