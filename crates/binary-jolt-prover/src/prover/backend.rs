//! The proving backend, which places each batch that has a device implementation.

use super::advice;
pub use super::advice::{AdviceCommitmentState, AdviceReductionRequest, ResidentAdviceCommitment};
#[cfg(not(target_os = "zkvm"))]
use super::bigint::SharedKeccakDriver;
use super::bigint::{ResidentBigintBridge, ResidentBigintRun};
use crate::backend::BinaryJoltBackend;
use crate::bitz::auxiliary;
use crate::bitz::front::{error, shape};
pub use crate::bitz::front::{
    AuxiliaryCommitted, BitzAuxiliaryState, FrontTicket, FrontTicketKey, FrontTicketMeta,
    IntegerRun, IntegerSlot,
};
use crate::bitz::piop::{BigintRows, IntegerMask};
use crate::commitment::{driver::BitsCommitmentDriver, BitsCommitmentProver, PcsDispatchError};
use crate::continuation::ContinuationSnapshots;
use crate::error::BinaryJoltProverError;
use crate::family::{FamilyWitness, ResidentBigintSource};
use crate::plane::{BinaryJoltPlane, BinaryJoltWitness, BinaryWitnessView, DigitWord, TraceRef};
pub use crate::stages::hosted::device::*;
pub use crate::stages::hosted::{HostedOutcome, HostedProver, HostedRecording};
#[cfg(not(target_os = "zkvm"))]
pub use crate::stages::link::keccak::{
    framework::KeccakChain,
    port_link::{prove_link_shards, prove_link_shards_stream, PortPartition, ShardPartition},
    KeccakProverError,
};
pub use crate::stages::memory::read::{prepare_memory_read, PreparedMemoryRead};
pub use crate::stages::router::cycles::{prepare_router_cycles, LinkWitness, PreparedRouterCycles};
use crate::stages::{
    memory::{
        bytecode as memory_bytecode, image as memory_image, read as memory_read,
        value as memory_value,
    },
    reduce::cycles as reduce_cycles,
    router::{cycles as router_cycles, slots as router_slots},
    spartan::lane as spartan_outer,
};
use crate::state::{BinaryProofState, ProofScope};
use binary_jolt_arith::linear::LinearEquations;
use binary_jolt_arith::{BitsRow, Configuration, ROW_WORDS};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_kernels::memory::RamPortEvents;
pub use binary_jolt_transcript::event::{ClearSends, Sends};
pub use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::advice::{AdviceError, AdviceRegion};
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::bridge::ports::OwnedPortPrefix;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::bridge::weights::OmegaTensor;
use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::commitment::{
    BitsCommitmentScheme, BitsGeometry, BitsOpening, StaticOpening,
};
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::hash_suite::HashSuite;
pub use binary_jolt_verifier::proof::{
    BatchProof, BitsColumns, BytecodeAddressValues, ImageBatchProof, ReadCheckingValues,
    RouterCycleValues, RouterFoldValues, ValEvaluationValues,
};
pub use binary_jolt_verifier::stages::hosted::{HostSchedule, PrefixExit};
#[cfg(not(target_os = "zkvm"))]
pub use binary_jolt_verifier::stages::link::{
    keccak::{Proof as KeccakNativeProof, RoutedClaims, Routing, SplitTargets},
    keccak_port::{
        link::{EarlyLink, LinkGeometry},
        KeccakPortRecord, KeccakPortShape,
    },
};
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::stages::reduce::cycles::family::FamilyMember;
pub use binary_jolt_verifier::stages::{
    memory::{
        bytecode::{verify::BigintLaneClaims, Output as MemoryBytecodeBatchOutput},
        image::Output as MemoryImageBatchOutput,
        read::{ports::RamMemoryRead, Output as MemoryReadBatchOutput},
        value::{
            verify::{AdvisedRam, SnapshotEvaluations},
            Output as MemoryValueBatchOutput,
        },
    },
    reduce::cycles::{
        bits_reduction::BitsColumnClaim, family::TensorClaim, Output as ReduceCyclesBatchOutput,
    },
    router::{cycles::Output as RouterCyclesBatchOutput, slots::Output as RouterSlotsBatchOutput},
    spartan::lane::{verify::LaneValues, Output as SpartanOuterBatchOutput},
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::params::TraceOpening;
use binary_jolt_verifier::whir::wire::WhirCommitment;
use jolt_field::F128;
use jolt_kernels::KernelContext;
use std::io::{Error as IoError, ErrorKind};
use std::marker::PhantomData;
use std::sync::Arc;

pub(crate) mod driver;
mod inputs;
pub use inputs::*;

/// Commits trace rows on the CPU and optionally releases regenerable codeword
/// storage for a continuation chunk.
pub fn commit_cpu_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
    commit: TraceCommit<'_, S>,
    rows: &Arc<[BitsRow]>,
    transcript: &mut T,
    defer: bool,
) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
    let (commitment, state) = S::commit_trace(commit, rows, transcript)?;
    let state = if defer {
        S::defer_trace_codeword(state)
    } else {
        state
    };
    Ok((commitment, state))
}

/// Opens a CPU trace oracle, proving linear equations when requested.
pub fn open_cpu_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
    setup: &S::ProverSetup,
    state: S::DispatchState,
    request: LinearTraceRequest<'_, '_, S>,
    transcript: &mut T,
    wire: &mut Output,
) -> Result<(), PcsDispatchError> {
    if request.equations.is_empty() {
        S::open_trace(setup, state, request.request, transcript, wire)
    } else {
        S::open_linear_trace(setup, state, request, transcript, wire)
    }
}

/// Places each batch that has a device implementation.
///
/// Each default method runs the CPU implementation, and [`CpuBackend`] keeps
/// every default. A device backend overrides these eight entry points so the
/// backend type fixes placement at compile time.
pub trait ProvingBackend {
    /// The trace commitment state carried from [`Self::commit_trace`] to
    /// [`Self::open_trace`].
    type Oracle<S: BitsCommitmentProver>;

    /// Receives every element a stream method sends, in order, before it is
    /// written and bound. A clear proof uses [`ClearSends`].
    type Sink: StageSink;

    /// Continuation snapshot and zero-knowledge masking hooks.
    fn hooks(&self) -> BackendHooks<'_> {
        BackendHooks::default()
    }

    /// Session capability checks, residency queries, and lifecycle signals.
    fn query<S: BitsCommitmentScheme>(
        &self,
        op: BackendQuery<'_, '_, S>,
    ) -> Result<QueryOut, BinaryJoltProverError> {
        match op {
            BackendQuery::CheckConfiguration(_)
            | BackendQuery::ReleaseBigintResident(_)
            | BackendQuery::RecordSharedKeccakSplit { .. }
            | BackendQuery::CheckHostBigintRegistration { .. } => Ok(QueryOut::Unit),
            #[cfg(not(target_os = "zkvm"))]
            BackendQuery::CrossingBitSums { .. } => Err(shape()),
            BackendQuery::HasResidentPorts { .. } => Ok(QueryOut::Bool(false)),
            BackendQuery::PromoteBigintResident { .. } => Ok(QueryOut::Promoted(None)),
        }
    }

    /// Stages and commits the trace rows, returning the commitment and oracle.
    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, Self::Oracle<S>), PcsDispatchError>;

    /// Consumes the oracle to open the trace (and any linear equations) on the
    /// proof stream.
    fn open_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: Self::Oracle<S>,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Output,
        sends: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError>;

    /// Commits, reduces, or opens genesis advice.
    fn advice<T: PreparedTranscript>(
        &self,
        op: AdviceOp<'_, '_, T, Self::Sink>,
    ) -> Result<AdviceOut, BinaryJoltProverError> {
        match op {
            AdviceOp::Commit {
                region,
                rows,
                transcript,
            } => Ok(AdviceOut::Committed(Box::new(advice::commit(
                region, rows, transcript,
            )?))),
            AdviceOp::Reduce {
                state,
                expected_generation,
                request,
                transcript,
                wire,
                sends,
            } => {
                if expected_generation.is_some() {
                    return Err(AdviceError::Identity.into());
                }
                let reduced = advice::reduce_stream(state, request, (transcript, wire, sends))?;
                Ok(AdviceOut::Reduced(Box::new(reduced)))
            }
            AdviceOp::Open {
                state,
                expected_generation,
                opening,
                transcript,
                wire,
                sends: _,
            } => {
                if expected_generation.is_some() {
                    return Err(AdviceError::Identity.into());
                }
                advice::open_committed_stream(state, opening, transcript, wire)?;
                Ok(AdviceOut::Opened)
            }
        }
    }

    /// Runs arithmetic front, Xbigint resident setup, auxiliary commitment /
    /// opening, and Keccak port shard operations.
    fn front<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        op: FrontOp<'_, '_, '_, S, T, D, Self::Sink>,
    ) -> Result<FrontOut, BinaryJoltProverError> {
        match op {
            FrontOp::PrepareIntegerTrace { .. } | FrontOp::PrepareBigintResident { .. } => {
                Ok(FrontOut::Unit)
            }
            FrontOp::ProveBitz {
                checked,
                input,
                transcript,
                wire,
                sends,
            } => {
                let run = match input {
                    BitzInput::Device => return Err(shape()),
                    BitzInput::Prepared(slot) => IntegerRun::prove_with_backend_stream(
                        slot,
                        checked.prepared_integer()?,
                        self,
                        transcript,
                        (Some(wire), sends),
                        #[cfg(not(target_os = "zkvm"))]
                        None,
                    )?,
                    BitzInput::Bigint { rows, witness } => {
                        let rows = rows.try_into().map_err(|_| shape())?;
                        IntegerRun::prove_bigint_with_backend_stream(
                            checked,
                            rows,
                            witness,
                            self,
                            transcript,
                            (Some(wire), sends),
                            #[cfg(not(target_os = "zkvm"))]
                            None,
                        )?
                    }
                    #[cfg(not(target_os = "zkvm"))]
                    BitzInput::Shared(adapter) => {
                        adapter.prove_cpu(checked, self, transcript, (Some(wire), sends))?
                    }
                };
                Ok(FrontOut::IntegerRun(Box::new(run)))
            }
            FrontOp::ProveBigintResident {
                checked,
                bridge,
                transcript,
                vectors,
                #[cfg(not(target_os = "zkvm"))]
                keccak,
                wire,
            } => {
                let run = bridge.prove_arithmetic(
                    checked.families(),
                    transcript.integer_prover_transcript(),
                    vectors,
                )?;
                run.validate_front(checked.bigint_plan(), checked.bigint_auxiliary())?;
                run.send_component(wire)?;
                #[cfg(not(target_os = "zkvm"))]
                if let Some(driver) = keccak {
                    bridge.drive_shared_keccak(
                        checked.families(),
                        driver,
                        transcript.integer_prover_transcript(),
                    )?;
                }
                Ok(FrontOut::IntegerRun(Box::new(run)))
            }
            FrontOp::RegisterBigintResident {
                checked,
                bridge,
                normalized,
                transcript,
                vectors,
            } => {
                let run = bridge.register(
                    checked.families(),
                    normalized,
                    transcript.integer_prover_transcript(),
                    vectors,
                )?;
                Ok(FrontOut::BigintRun(run))
            }
            FrontOp::BindPlacedOuter { run, .. } => Ok(FrontOut::IntegerRun(Box::new(run))),
            FrontOp::CommitBitzAuxiliary {
                source,
                rows,
                transcript,
            } => {
                let (bytes, committed) =
                    auxiliary::commit(source.clone(), rows, transcript).map_err(error)?;
                Ok(FrontOut::AuxiliaryCommitted(Box::new(
                    AuxiliaryCommitted::Cpu(bytes, Box::new(committed)),
                )))
            }
            FrontOp::OpenBitzAuxiliary { .. } => {
                Err(BinaryJoltProverError::Device(Box::new(IoError::new(
                    ErrorKind::Unsupported,
                    "the proving backend does not support device BitZ auxiliary opening",
                ))))
            }
            #[cfg(not(target_os = "zkvm"))]
            FrontOp::KeccakPortShards {
                partitions,
                events,
                transcript,
                vectors,
                wire,
                sends,
            } => {
                let host = partitions
                    .iter()
                    .copied()
                    .map(ShardPartition::host)
                    .collect::<Result<Vec<_>, _>>()?;
                let shards =
                    prove_link_shards_stream(&host, events, (transcript, vectors), (wire, sends))?;
                Ok(FrontOut::KeccakShards(Box::new(shards)))
            }
        }
    }

    /// Lets a device prepare immutable Outer inputs alongside the preceding proof.
    fn with_outer_preparation<S: BitsCommitmentScheme, R>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        _proof: ProofScope,
        _witness: BinaryWitnessView<'_>,
        prove: impl FnOnce() -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        prove()
    }

    /// Runs a sumcheck batch or resident column reduction on the proof stream.
    fn prove_batch<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        op: BatchOp<'_, '_, '_, S, T, D, Self::Sink>,
    ) -> Result<BatchOut, BinaryJoltProverError> {
        match op {
            BatchOp::Outer {
                checked,
                kernels,
                witness: _,
                transcript,
                vectors,
                wire,
                sends,
            } => {
                let output = spartan_outer::prove_stream(
                    checked, kernels, transcript, vectors, wire, sends,
                )?;
                Ok(BatchOut::Outer(Box::new(output)))
            }
            BatchOp::RouterSlots {
                checked,
                kernels,
                witness: _,
                transcript,
                outer,
                wire,
                sends,
            } => {
                let output =
                    router_slots::prove_stream(checked, kernels, transcript, outer, wire, sends)?;
                Ok(BatchOut::RouterSlots(Box::new(output)))
            }
            BatchOp::RouterCycles {
                checked,
                kernels,
                witness,
                transcript,
                vectors,
                wire,
                outer,
                slots,
                sends,
            } => {
                let output = router_cycles::prove_with_ports_stream(
                    checked,
                    kernels,
                    (transcript, vectors, wire),
                    outer,
                    slots,
                    witness,
                    sends,
                )?;
                Ok(BatchOut::RouterCycles(Box::new(output)))
            }
            BatchOp::MemoryRead {
                checked,
                kernels,
                transcript,
                vectors,
                wire,
                inputs,
                sends,
            } => {
                let output = memory_read::prove_stream(
                    checked,
                    kernels,
                    (transcript, vectors, wire),
                    inputs,
                    sends,
                )?;
                Ok(BatchOut::MemoryRead(Box::new(output)))
            }
            BatchOp::MemoryImage {
                checked,
                kernels,
                witness: _,
                transcript,
                wire,
                slots,
                read,
                sends,
            } => {
                let output = memory_image::prove_stream(
                    checked, kernels, transcript, slots, read, wire, sends,
                )?;
                Ok(BatchOut::MemoryImage(Box::new(output)))
            }
            BatchOp::MemoryValue {
                checked,
                kernels,
                transcript,
                wire,
                inputs,
                sends,
            } => {
                let output = memory_value::prove_stream(
                    checked,
                    kernels,
                    (transcript, wire),
                    inputs,
                    sends,
                )?;
                Ok(BatchOut::MemoryValue(Box::new(output)))
            }
            BatchOp::MemoryBytecode {
                checked,
                kernels,
                transcript,
                wire,
                inputs,
                host,
                sends,
            } => {
                let output = memory_bytecode::prove_stream(
                    checked,
                    kernels,
                    (transcript, wire),
                    inputs,
                    host,
                    sends,
                )?;
                Ok(BatchOut::MemoryBytecode(Box::new(output)))
            }
            BatchOp::ReduceCycles {
                checked,
                kernels,
                transcript,
                wire,
                inputs,
                families,
                host,
                sends,
            } => {
                let output = reduce_cycles::prove_stream(
                    checked,
                    kernels,
                    (transcript, wire),
                    inputs,
                    families,
                    host,
                    sends,
                )?;
                Ok(BatchOut::ReduceCycles(Box::new(output)))
            }
            BatchOp::ReduceColumns { .. } => Ok(BatchOut::ReduceColumns(Box::new(None))),
        }
    }
}

/// A send sink with one step between the last stage send and the opening.
pub trait StageSink: Sends<F128> {
    /// Writes and binds what follows the stage sends, on the proof's own
    /// transcript and wire. The clear sink writes and binds nothing.
    fn conclude<T: PreparedTranscript>(
        &mut self,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), BinaryJoltProverError> {
        let _ = (transcript, wire);
        Ok(())
    }
}

impl StageSink for ClearSends {}

/// The CPU proof session. It holds no state and runs every batch's CPU stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

impl ProvingBackend for CpuBackend {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Sink = ClearSends;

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
}

/// The CPU proof session with every sent element passed through a sink `E`,
/// and the pads of its prime sends if it hides them.
pub struct SinkBackend<'m, E>(PhantomData<fn() -> E>, Option<&'m dyn IntegerMask>);

impl<'m, E> SinkBackend<'m, E> {
    pub fn masked(mask: &'m dyn IntegerMask) -> Self {
        Self(PhantomData, Some(mask))
    }
}

impl<E> Default for SinkBackend<'_, E> {
    fn default() -> Self {
        Self(PhantomData, None)
    }
}

impl<E> Clone for SinkBackend<'_, E> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<E> Copy for SinkBackend<'_, E> {}

impl<E: StageSink> ProvingBackend for SinkBackend<'_, E> {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Sink = E;

    fn hooks(&self) -> BackendHooks<'_> {
        BackendHooks {
            snapshots: None,
            integer_mask: self.1,
        }
    }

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
}
