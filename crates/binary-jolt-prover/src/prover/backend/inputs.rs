//! Inputs shared by the CPU and device proving backends.

use super::*;
use crate::bitz::exponent::Stream;

/// The CPU kernel registry that a proof over digit word `D` hands each
/// [`ProvingBackend`] method.
pub type CpuKernels<'a, D> =
    KernelContext<'a, F128, BinaryJoltBackend<F128, D>, BinaryJoltPlane, BinaryProofState<D>>;

/// Optional backend hooks inspected by continuation streaming and ZK masking.
#[derive(Default)]
pub struct BackendHooks<'a> {
    /// Snapshot commitment and column evaluation for a continuation stream.
    pub snapshots: Option<&'a dyn ContinuationSnapshots>,
    /// The pads of a zero-knowledge proof's prime sends.
    pub integer_mask: Option<&'a dyn IntegerMask>,
}

/// Session-level capability checks, residency queries, and lifecycle signals.
pub enum BackendQuery<'a, 'c, S: BitsCommitmentScheme> {
    /// Checks configuration support before any proof work on the device.
    CheckConfiguration(Configuration),
    #[cfg(not(target_os = "zkvm"))]
    CrossingBitSums {
        checked: &'a CheckedInputs<'c, S>,
        proof: ProofScope,
        slot: usize,
        tiles: &'a [OmegaTensor],
    },
    /// Returns `true` when this backend lowers hosted port families symbolically
    /// on device and reads `memory.read` from compact device port prefixes.
    HasResidentPorts {
        checked: &'a CheckedInputs<'c, S>,
        proof: ProofScope,
    },
    /// Optionally promotes a host-staged [`FamilyWitness`] Xbigint source into a
    /// device-resident [`ResidentBigintSource`].
    PromoteBigintResident {
        checked: &'a CheckedInputs<'c, S>,
        proof: ProofScope,
        family: &'a FamilyWitness,
    },
    /// Retires this proof's staged bigint resources on exit, including aborts
    /// before bytecode. Backends that release at last use must tolerate a repeat.
    ReleaseBigintResident(ProofScope),
    /// Records a completed shared-Keccak K6 split before bigint registration
    /// on `SharedKeccak` routes.
    RecordSharedKeccakSplit {
        checked: &'a CheckedInputs<'c, S>,
        vector_draws: usize,
        proof_fields: usize,
    },
    /// Checks whether host bigint registration is allowed before `Run::register`.
    CheckHostBigintRegistration { checked: &'a CheckedInputs<'c, S> },
}

/// Result of [`ProvingBackend::query`].
pub enum QueryOut {
    Unit,
    Bool(bool),
    Promoted(Option<ResidentBigintSource>),
    CrossingBitSums(Vec<F128>),
}

impl QueryOut {
    pub fn into_unit(self) -> Result<(), BinaryJoltProverError> {
        match self {
            Self::Unit => Ok(()),
            Self::Bool(_) | Self::Promoted(_) | Self::CrossingBitSums(_) => Err(shape()),
        }
    }

    pub fn into_bool(self) -> Result<bool, BinaryJoltProverError> {
        match self {
            Self::Bool(value) => Ok(value),
            Self::Unit | Self::Promoted(_) | Self::CrossingBitSums(_) => Err(shape()),
        }
    }

    pub fn into_promoted(self) -> Result<Option<ResidentBigintSource>, BinaryJoltProverError> {
        match self {
            Self::Promoted(value) => Ok(value),
            Self::Unit | Self::Bool(_) | Self::CrossingBitSums(_) => Err(shape()),
        }
    }
}

/// Checked geometry and staged trace inputs for [`ProvingBackend::commit_trace`].
pub struct TraceCommitInput<'a, 'c, S: BitsCommitmentProver, D: DigitWord> {
    pub checked: &'a CheckedInputs<'c, S>,
    pub commit: TraceCommit<'a, S>,
    pub(crate) trace: TraceRef<'a, D>,
    pub proof: ProofScope,
    pub family: Option<&'a FamilyWitness>,
    /// Release regenerable CPU codeword storage when proving a continuation chunk.
    pub defer: bool,
}

impl<'a, S: BitsCommitmentProver, D: DigitWord> TraceCommitInput<'a, '_, S, D> {
    pub fn witness(&self) -> BinaryWitnessView<'a> {
        self.trace.plane_view()
    }

    pub fn host_rows(&self) -> Result<&'a Arc<[BitsRow]>, PcsDispatchError> {
        self.witness().bits.host().map_err(|error| {
            PcsDispatchError::Scheme(Box::new(BinaryJoltProverError::Prover(error.into())))
        })
    }
}

/// Genesis advice operations dispatched through [`ProvingBackend::advice`].
pub enum AdviceOp<'a, 'q, T: PreparedTranscript, E: StageSink> {
    /// Commits the packed advice once and retains the genesis oracle.
    Commit {
        region: AdviceRegion,
        rows: &'a Arc<[[u64; ROW_WORDS]]>,
        transcript: &'a mut T,
    },
    /// Reduces the genesis advice evaluation to the committed columns, enforcing
    /// `expected_generation` when present.
    Reduce {
        state: &'a AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'a>,
        transcript: &'a mut T,
        wire: &'a mut Output,
        sends: &'a mut E,
    },
    /// Opens the advice oracle at the reduced genesis claim, enforcing
    /// `expected_generation` when present.
    Open {
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &'a BitsOpening<'q>,
        transcript: &'a mut T,
        wire: &'a mut Output,
        sends: &'a mut E,
    },
}

/// Result of [`ProvingBackend::advice`].
pub enum AdviceOut {
    Committed(Box<(WhirCommitment, AdviceCommitmentState)>),
    Reduced(Box<(F128, ColumnsClaim)>),
    Opened,
}

impl AdviceOut {
    pub fn into_committed(
        self,
    ) -> Result<(WhirCommitment, AdviceCommitmentState), BinaryJoltProverError> {
        match self {
            Self::Committed(value) => Ok(*value),
            Self::Reduced(_) | Self::Opened => Err(shape()),
        }
    }

    pub fn into_reduced(self) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        match self {
            Self::Reduced(value) => Ok(*value),
            Self::Committed(_) | Self::Opened => Err(shape()),
        }
    }

    pub fn into_opened(self) -> Result<(), BinaryJoltProverError> {
        match self {
            Self::Opened => Ok(()),
            Self::Committed(_) | Self::Reduced(_) => Err(shape()),
        }
    }
}

/// Arithmetic front, Xbigint resident setup, BitZ auxiliary, and Keccak port
/// shard operations dispatched through [`ProvingBackend::front`].
pub enum FrontOp<
    'a,
    'c,
    'k,
    S: BitsCommitmentScheme,
    T: PreparedTranscript,
    D: DigitWord,
    E: StageSink,
> {
    /// Lets a device expand the committed rows once for both BitZ and the outer batch.
    PrepareIntegerTrace {
        kernels: &'a CpuKernels<'k, D>,
        witness: BinaryWitnessView<'a>,
    },
    /// Proves BitZ arithmetic after trace commitment, advancing the shared
    /// transcript and stream to the bound source splits.
    ProveBitz {
        checked: &'a CheckedInputs<'c, S>,
        input: BitzInput<'a>,
        transcript: &'a mut T,
        wire: &'a mut Output,
        sends: &'a mut E,
    },
    /// Prepares device-resident bigint execution before `BigintSchedule::prepare`.
    PrepareBigintResident {
        checked: &'a CheckedInputs<'c, S>,
        proof: ProofScope,
        active_cycles: usize,
        family: Option<&'a FamilyWitness>,
        transcript: &'a mut T,
    },
    /// Proves or consumes resident bigint arithmetic on the active backend.
    ProveBigintResident {
        checked: &'a CheckedInputs<'c, S>,
        bridge: &'a dyn ResidentBigintBridge,
        transcript: &'a mut T,
        vectors: &'a mut VectorProver,
        #[cfg(not(target_os = "zkvm"))]
        keccak: Option<&'a mut dyn SharedKeccakDriver>,
        wire: &'a mut Output,
    },
    /// Registers resident bigint records after arithmetic completes and before
    /// `BindPlacedOuter` binds any deferred sparse prologue.
    RegisterBigintResident {
        checked: &'a CheckedInputs<'c, S>,
        bridge: &'a dyn ResidentBigintBridge,
        normalized: &'a NormalizedLeaves,
        transcript: &'a mut T,
        vectors: &'a mut VectorProver,
    },
    /// Binds any deferred resident sparse prologue after X registration
    /// completes and before `spartan.outer` draws its challenges.
    BindPlacedOuter {
        checked: &'a CheckedInputs<'c, S>,
        run: IntegerRun,
        transcript: &'a mut T,
    },
    /// Binds and commits the completed auxiliary rows before the exponent proof.
    CommitBitzAuxiliary {
        source: &'a AuxSource,
        rows: Arc<[[u64; 4]]>,
        transcript: &'a mut T,
    },
    /// Opens a device auxiliary root on the stream.
    OpenBitzAuxiliary {
        state: BitzAuxiliaryState,
        claim: &'a ColumnsClaim,
        transcript: &'a mut T,
        wire: &'a mut Output,
        sends: &'a mut E,
    },
    /// Emits routed messages, native Keccak GKR, and split targets on the stream.
    #[cfg(not(target_os = "zkvm"))]
    KeccakPortShards {
        partitions: &'a [PortPartition<'a>],
        events: &'a RamPortEvents,
        transcript: &'a mut T,
        vectors: &'a mut VectorProver,
        wire: &'a mut Output,
        sends: &'a mut E,
    },
}

/// Result of [`ProvingBackend::front`].
pub enum FrontOut {
    Unit,
    IntegerRun(Box<IntegerRun>),
    BigintRun(Box<dyn ResidentBigintRun>),
    AuxiliaryCommitted(Box<AuxiliaryCommitted>),
    #[cfg(not(target_os = "zkvm"))]
    KeccakShards(Box<(KeccakNativeProof, RoutedClaims)>),
}

impl FrontOut {
    pub fn into_unit(self) -> Result<(), BinaryJoltProverError> {
        match self {
            Self::Unit => Ok(()),
            Self::IntegerRun(_) | Self::BigintRun(_) | Self::AuxiliaryCommitted(_) => Err(shape()),
            #[cfg(not(target_os = "zkvm"))]
            Self::KeccakShards(_) => Err(shape()),
        }
    }

    pub fn into_integer_run(self) -> Result<IntegerRun, BinaryJoltProverError> {
        match self {
            Self::IntegerRun(value) => Ok(*value),
            Self::Unit | Self::BigintRun(_) | Self::AuxiliaryCommitted(_) => Err(shape()),
            #[cfg(not(target_os = "zkvm"))]
            Self::KeccakShards(_) => Err(shape()),
        }
    }

    pub fn into_bigint_run(self) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
        match self {
            Self::BigintRun(value) => Ok(value),
            Self::Unit | Self::IntegerRun(_) | Self::AuxiliaryCommitted(_) => Err(shape()),
            #[cfg(not(target_os = "zkvm"))]
            Self::KeccakShards(_) => Err(shape()),
        }
    }

    pub fn into_auxiliary_committed(self) -> Result<AuxiliaryCommitted, BinaryJoltProverError> {
        match self {
            Self::AuxiliaryCommitted(value) => Ok(*value),
            Self::Unit | Self::IntegerRun(_) | Self::BigintRun(_) => Err(shape()),
            #[cfg(not(target_os = "zkvm"))]
            Self::KeccakShards(_) => Err(shape()),
        }
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn into_keccak_shards(
        self,
    ) -> Result<(KeccakNativeProof, RoutedClaims), BinaryJoltProverError> {
        match self {
            Self::KeccakShards(value) => Ok(*value),
            Self::Unit | Self::IntegerRun(_) | Self::BigintRun(_) | Self::AuxiliaryCommitted(_) => {
                Err(shape())
            }
        }
    }
}

/// Host callback run during `memory.bytecode` to finish hosted address claims.
pub type BytecodeHostCallback<'a, T, D, E> = &'a mut dyn FnMut(
    &mut T,
    &mut CpuKernels<'_, D>,
    &mut Output,
    &mut E,
)
    -> Result<(), BinaryJoltProverError>;

/// Family-claim callback run during `reduce.cycles`.
pub type ReduceFamiliesCallback<'a, T> =
    &'a mut dyn FnMut(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>;

/// Host callback run during `reduce.cycles` after drawing family challenges.
pub type ReduceHostCallback<'a, T, D> = &'a mut dyn FnMut(
    Vec<TensorClaim>,
    &mut T,
    &mut CpuKernels<'_, D>,
) -> Result<(), BinaryJoltProverError>;

/// Sumcheck batch operations dispatched through [`ProvingBackend::prove_batch`].
pub enum BatchOp<
    'a,
    'c,
    'k,
    S: BitsCommitmentScheme,
    T: PreparedTranscript,
    D: DigitWord,
    E: StageSink,
> {
    Outer {
        checked: &'a CheckedInputs<'c, S>,
        kernels: &'a mut CpuKernels<'k, D>,
        witness: BinaryWitnessView<'a>,
        transcript: &'a mut T,
        vectors: &'a mut VectorProver,
        wire: &'a mut Output,
        sends: &'a mut E,
    },
    RouterSlots {
        checked: &'a CheckedInputs<'c, S>,
        kernels: &'a mut CpuKernels<'k, D>,
        witness: BinaryWitnessView<'a>,
        transcript: &'a mut T,
        outer: &'a SpartanOuterBatchOutput,
        wire: &'a mut Output,
        sends: &'a mut E,
    },
    RouterCycles {
        checked: &'a CheckedInputs<'c, S>,
        kernels: &'a mut CpuKernels<'k, D>,
        witness: LinkWitness<'a>,
        transcript: &'a mut T,
        vectors: &'a mut VectorProver,
        wire: &'a mut Output,
        outer: &'a SpartanOuterBatchOutput,
        slots: &'a RouterSlotsBatchOutput,
        sends: &'a mut E,
    },
    MemoryRead {
        checked: &'a CheckedInputs<'c, S>,
        kernels: &'a mut CpuKernels<'k, D>,
        transcript: &'a mut T,
        vectors: &'a mut VectorProver,
        wire: &'a mut Output,
        inputs: MemoryReadInputs<'a>,
        sends: &'a mut E,
    },
    MemoryImage {
        checked: &'a CheckedInputs<'c, S>,
        kernels: &'a mut CpuKernels<'k, D>,
        witness: BinaryWitnessView<'a>,
        transcript: &'a mut T,
        wire: &'a mut Output,
        slots: &'a RouterSlotsBatchOutput,
        read: &'a MemoryReadBatchOutput,
        sends: &'a mut E,
    },
    MemoryValue {
        checked: &'a CheckedInputs<'c, S>,
        kernels: &'a mut CpuKernels<'k, D>,
        transcript: &'a mut T,
        wire: &'a mut Output,
        inputs: MemoryValueInputs<'a>,
        sends: &'a mut E,
    },
    MemoryBytecode {
        checked: &'a CheckedInputs<'c, S>,
        kernels: &'a mut CpuKernels<'k, D>,
        transcript: &'a mut T,
        wire: &'a mut Output,
        inputs: MemoryBytecodeInputs<'a>,
        host: BytecodeHostCallback<'a, T, D, E>,
        sends: &'a mut E,
    },
    ReduceCycles {
        checked: &'a CheckedInputs<'c, S>,
        kernels: &'a mut CpuKernels<'k, D>,
        transcript: &'a mut T,
        wire: &'a mut Output,
        inputs: ReduceCyclesInputs<'a>,
        families: ReduceFamiliesCallback<'a, T>,
        host: ReduceHostCallback<'a, T, D>,
        sends: &'a mut E,
    },
    ReduceColumns {
        member: &'a FamilyMember,
        point: &'a [F128],
        columns: &'a [F128],
        coefficient: F128,
        residual: F128,
        transcript: &'a mut T,
        wire: &'a mut Output,
        sends: &'a mut E,
    },
}

/// Result of [`ProvingBackend::prove_batch`].
pub enum BatchOut {
    Outer(Box<SpartanOuterBatchOutput>),
    RouterSlots(Box<RouterSlotsBatchOutput>),
    RouterCycles(Box<(RouterCycleValues, RouterCyclesBatchOutput)>),
    MemoryRead(Box<MemoryReadBatchOutput>),
    MemoryImage(Box<MemoryImageBatchOutput>),
    MemoryValue(Box<MemoryValueBatchOutput>),
    MemoryBytecode(Box<MemoryBytecodeBatchOutput>),
    ReduceCycles(Box<(BitsColumns, ReduceCyclesBatchOutput)>),
    ReduceColumns(Box<Option<ColumnsClaim>>),
}

impl BatchOut {
    pub fn into_outer(self) -> Result<SpartanOuterBatchOutput, BinaryJoltProverError> {
        match self {
            Self::Outer(value) => Ok(*value),
            Self::RouterSlots(_)
            | Self::RouterCycles(_)
            | Self::MemoryRead(_)
            | Self::MemoryImage(_)
            | Self::MemoryValue(_)
            | Self::MemoryBytecode(_)
            | Self::ReduceCycles(_)
            | Self::ReduceColumns(_) => Err(shape()),
        }
    }

    pub fn into_router_slots(self) -> Result<RouterSlotsBatchOutput, BinaryJoltProverError> {
        match self {
            Self::RouterSlots(value) => Ok(*value),
            Self::Outer(_)
            | Self::RouterCycles(_)
            | Self::MemoryRead(_)
            | Self::MemoryImage(_)
            | Self::MemoryValue(_)
            | Self::MemoryBytecode(_)
            | Self::ReduceCycles(_)
            | Self::ReduceColumns(_) => Err(shape()),
        }
    }

    pub fn into_router_cycles(
        self,
    ) -> Result<(RouterCycleValues, RouterCyclesBatchOutput), BinaryJoltProverError> {
        match self {
            Self::RouterCycles(value) => Ok(*value),
            Self::Outer(_)
            | Self::RouterSlots(_)
            | Self::MemoryRead(_)
            | Self::MemoryImage(_)
            | Self::MemoryValue(_)
            | Self::MemoryBytecode(_)
            | Self::ReduceCycles(_)
            | Self::ReduceColumns(_) => Err(shape()),
        }
    }

    pub fn into_memory_read(self) -> Result<MemoryReadBatchOutput, BinaryJoltProverError> {
        match self {
            Self::MemoryRead(value) => Ok(*value),
            Self::Outer(_)
            | Self::RouterSlots(_)
            | Self::RouterCycles(_)
            | Self::MemoryImage(_)
            | Self::MemoryValue(_)
            | Self::MemoryBytecode(_)
            | Self::ReduceCycles(_)
            | Self::ReduceColumns(_) => Err(shape()),
        }
    }

    pub fn into_memory_image(self) -> Result<MemoryImageBatchOutput, BinaryJoltProverError> {
        match self {
            Self::MemoryImage(value) => Ok(*value),
            Self::Outer(_)
            | Self::RouterSlots(_)
            | Self::RouterCycles(_)
            | Self::MemoryRead(_)
            | Self::MemoryValue(_)
            | Self::MemoryBytecode(_)
            | Self::ReduceCycles(_)
            | Self::ReduceColumns(_) => Err(shape()),
        }
    }

    pub fn into_memory_value(self) -> Result<MemoryValueBatchOutput, BinaryJoltProverError> {
        match self {
            Self::MemoryValue(value) => Ok(*value),
            Self::Outer(_)
            | Self::RouterSlots(_)
            | Self::RouterCycles(_)
            | Self::MemoryRead(_)
            | Self::MemoryImage(_)
            | Self::MemoryBytecode(_)
            | Self::ReduceCycles(_)
            | Self::ReduceColumns(_) => Err(shape()),
        }
    }

    pub fn into_memory_bytecode(self) -> Result<MemoryBytecodeBatchOutput, BinaryJoltProverError> {
        match self {
            Self::MemoryBytecode(value) => Ok(*value),
            Self::Outer(_)
            | Self::RouterSlots(_)
            | Self::RouterCycles(_)
            | Self::MemoryRead(_)
            | Self::MemoryImage(_)
            | Self::MemoryValue(_)
            | Self::ReduceCycles(_)
            | Self::ReduceColumns(_) => Err(shape()),
        }
    }

    pub fn into_reduce_cycles(
        self,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        match self {
            Self::ReduceCycles(value) => Ok(*value),
            Self::Outer(_)
            | Self::RouterSlots(_)
            | Self::RouterCycles(_)
            | Self::MemoryRead(_)
            | Self::MemoryImage(_)
            | Self::MemoryValue(_)
            | Self::MemoryBytecode(_)
            | Self::ReduceColumns(_) => Err(shape()),
        }
    }

    pub fn into_reduce_columns(self) -> Result<Option<ColumnsClaim>, BinaryJoltProverError> {
        match self {
            Self::ReduceColumns(value) => Ok(*value),
            Self::Outer(_)
            | Self::RouterSlots(_)
            | Self::RouterCycles(_)
            | Self::MemoryRead(_)
            | Self::MemoryImage(_)
            | Self::MemoryValue(_)
            | Self::MemoryBytecode(_)
            | Self::ReduceCycles(_) => Err(shape()),
        }
    }
}

/// The checked geometry of one trace commit, shared by every backend.
pub struct TraceCommit<'a, S: BitsCommitmentDriver> {
    pub setup: &'a S::ProverSetup,
    pub suite: HashSuite,
    pub parameters: &'a S::TraceParameters,
    pub geometry: BitsGeometry,
    pub trace_opening: TraceOpening,
}

/// The two openings the trace oracle answers: the trace alone for a public
/// program, or the trace with the program's static faces when it is committed.
pub enum TraceOpeningRequest<'a, 'q, S: BitsCommitmentDriver> {
    Public(&'a BitsOpening<'q>),
    Committed {
        trace: &'a BitsOpening<'q>,
        static_state: &'a S::StaticProverState,
        statics: &'a StaticOpening<'q>,
    },
}

/// A trace opening request and the linear equations its opening proves with
/// it. A request converted from [`TraceOpeningRequest`] has none.
pub struct LinearTraceRequest<'a, 'q, S: BitsCommitmentDriver> {
    pub request: TraceOpeningRequest<'a, 'q, S>,
    pub equations: LinearEquations<'q>,
}

impl<'a, 'q, S: BitsCommitmentDriver> From<TraceOpeningRequest<'a, 'q, S>>
    for LinearTraceRequest<'a, 'q, S>
{
    fn from(request: TraceOpeningRequest<'a, 'q, S>) -> Self {
        Self {
            request,
            equations: LinearEquations::empty(),
        }
    }
}

/// Trace and upstream claims for the memory read checks.
pub struct MemoryReadInputs<'a> {
    #[cfg(not(target_os = "zkvm"))]
    pub port_prefix: Option<&'a OwnedPortPrefix>,
    pub witness: BinaryWitnessView<'a>,
    pub router_slots: &'a RouterSlotsBatchOutput,
    pub router_cycles: &'a RouterCyclesBatchOutput,
    pub memory: Option<RamMemoryRead<F128>>,
}

/// Trace, upstream claims, and continuation inputs for the memory value checks.
pub struct MemoryValueInputs<'a> {
    pub witness: BinaryWitnessView<'a>,
    pub router_slots: &'a RouterSlotsBatchOutput,
    pub memory_read: &'a MemoryReadBatchOutput,
    pub memory_image: Option<&'a MemoryImageBatchOutput>,
    pub snapshots: &'a SnapshotEvaluations,
    pub advice: AdvisedRam,
}

/// Trace and upstream claims for bytecode address reduction.
pub struct MemoryBytecodeInputs<'a> {
    pub witness: BinaryWitnessView<'a>,
    pub router_slots: &'a RouterSlotsBatchOutput,
    pub router_cycles: &'a RouterCyclesBatchOutput,
    pub memory_read: &'a MemoryReadBatchOutput,
    pub memory_value: &'a MemoryValueBatchOutput,
    pub bigint_lanes: Option<BigintLaneClaims>,
    /// A zero-knowledge row's stall read `p(r_3)`.
    pub stall: Option<F128>,
}

/// Trace and upstream claims for the terminal cycle reduction.
pub struct ReduceCyclesInputs<'a> {
    pub witness: BinaryWitnessView<'a>,
    pub router_slots: &'a RouterSlotsBatchOutput,
    pub router_cycles: &'a RouterCyclesBatchOutput,
    pub memory_read: &'a MemoryReadBatchOutput,
    pub memory_value: &'a MemoryValueBatchOutput,
    pub memory_bytecode: &'a MemoryBytecodeBatchOutput,
    pub bridge: Option<BitsColumnClaim<F128>>,
}

/// Scoped chain and vector cursor access for shared BitZ/Keccak ticks.
#[cfg(not(target_os = "zkvm"))]
pub(crate) trait SharedChainAccess {
    fn has_shared_ticks(&self) -> bool;

    fn with_chain(
        &mut self,
        run: &mut dyn FnMut(
            &mut KeccakChain<'_>,
            &mut VectorProver,
        ) -> Result<IntegerRun, BinaryJoltProverError>,
    ) -> Result<IntegerRun, BinaryJoltProverError>;
}

#[cfg(not(target_os = "zkvm"))]
impl SharedChainAccess for (&mut KeccakChain<'_>, &mut VectorProver) {
    fn has_shared_ticks(&self) -> bool {
        self.0.has_shared_ticks()
    }

    fn with_chain(
        &mut self,
        run: &mut dyn FnMut(
            &mut KeccakChain<'_>,
            &mut VectorProver,
        ) -> Result<IntegerRun, BinaryJoltProverError>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        run(self.0, self.1)
    }
}

/// Witness source carried by [`SharedBitzAdapter`].
#[cfg(not(target_os = "zkvm"))]
#[non_exhaustive]
pub enum SharedBitzSource<'a> {
    Prepared(&'a IntegerSlot),
    Bigint {
        rows: &'a [BigintRows],
        witness: &'a BinaryJoltWitness,
    },
    Device,
}

/// Scoped adapter pairing an arithmetic source with an optional shared-tick
/// Keccak chain and protected vector cursor.
#[cfg(not(target_os = "zkvm"))]
pub struct SharedBitzAdapter<'a> {
    source: SharedBitzSource<'a>,
    chain: Option<&'a mut dyn SharedChainAccess>,
}

#[cfg(not(target_os = "zkvm"))]
impl<'a> SharedBitzAdapter<'a> {
    pub(crate) fn new(
        source: SharedBitzSource<'a>,
        chain: Option<&'a mut dyn SharedChainAccess>,
    ) -> Self {
        Self { source, chain }
    }

    pub fn source(&self) -> &SharedBitzSource<'a> {
        &self.source
    }

    pub fn has_shared_ticks(&self) -> bool {
        self.chain
            .as_ref()
            .is_some_and(|chain| chain.has_shared_ticks())
    }

    /// Runs a device-resident BitZ closure inside this adapter's shared-Keccak
    /// ticked envelope (`prove_ticked_resident_deferred`), exposing the live
    /// [`SharedKeccakDriver`] in verifier tick order.
    pub fn with_shared_keccak<T: PreparedTranscript>(
        self,
        transcript: &mut T,
        sends: &mut dyn Sends<F128>,
        prove: impl FnOnce(
            &mut T,
            &mut VectorProver,
            Option<&mut dyn SharedKeccakDriver>,
        ) -> Result<IntegerRun, BinaryJoltProverError>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let Some(chain) = self.chain else {
            return Err(BinaryJoltProverError::Device(Box::new(IoError::new(
                ErrorKind::InvalidInput,
                "shared Keccak adapter carries no chain",
            ))));
        };
        let mut prove = Some(prove);
        chain.with_chain(&mut |keccak, vectors| {
            let prove = prove.take().ok_or_else(shape)?;
            keccak.prove_ticked_resident_deferred(
                (transcript, vectors),
                |transcript, vectors, driver| prove(transcript, vectors, Some(driver)),
                &mut *sends,
            )
        })
    }

    /// Unwraps the host source and optional chain cursor for the CPU oracle.
    pub(crate) fn prove_cpu<S: BitsCommitmentScheme, T: PreparedTranscript>(
        self,
        checked: &CheckedInputs<'_, S>,
        proving: &(impl ProvingBackend + ?Sized),
        transcript: &mut T,
        (mut wire, sends): Stream<'_>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        match (self.source, self.chain) {
            (SharedBitzSource::Device, _) => return Err(shape()),
            (SharedBitzSource::Prepared(slot), Some(chain)) => {
                let prepared = checked.prepared_integer()?;
                chain.with_chain(&mut |keccak, vectors| {
                    IntegerRun::prove_with_backend_stream(
                        slot,
                        prepared,
                        proving,
                        transcript,
                        (wire.as_deref_mut(), &mut *sends),
                        Some((keccak, vectors)),
                    )
                })
            }
            (SharedBitzSource::Prepared(slot), None) => IntegerRun::prove_with_backend_stream(
                slot,
                checked.prepared_integer()?,
                proving,
                transcript,
                (wire, sends),
                None,
            ),
            (SharedBitzSource::Bigint { rows, witness }, Some(chain)) => {
                let rows: &[BigintRows; BIGINT_CLASSES] = rows.try_into().map_err(|_| shape())?;
                chain.with_chain(&mut |keccak, vectors| {
                    IntegerRun::prove_bigint_with_backend_stream(
                        checked,
                        rows,
                        witness,
                        proving,
                        transcript,
                        (wire.as_deref_mut(), &mut *sends),
                        Some((keccak, vectors)),
                    )
                })
            }
            (SharedBitzSource::Bigint { rows, witness }, None) => {
                let rows = rows.try_into().map_err(|_| shape())?;
                IntegerRun::prove_bigint_with_backend_stream(
                    checked,
                    rows,
                    witness,
                    proving,
                    transcript,
                    (wire, sends),
                    None,
                )
            }
        }
    }
}

/// Witness inputs for the arithmetic front. The checked descriptor supplies
/// the schedule and table geometry for the selected input.
#[non_exhaustive]
pub enum BitzInput<'a> {
    /// Prepared native integer records, possibly empty.
    /// Read the plan and layout from [`CheckedInputs::prepared_integer`].
    Prepared(&'a IntegerSlot),
    /// Packed bigint rows by descriptor class, with the native records from the same trace.
    /// Read the plan and layout from [`CheckedInputs::bigint_plan`] and
    /// [`CheckedInputs::bigint_layout`].
    Bigint {
        rows: &'a [BigintRows],
        witness: &'a BinaryJoltWitness,
    },
    /// Scoped front input carrying a host source with an optional shared
    /// Keccak chain cursor.
    #[cfg(not(target_os = "zkvm"))]
    Shared(SharedBitzAdapter<'a>),
    /// Device-resident strict BitZ front without host witness tables.
    Device,
}
