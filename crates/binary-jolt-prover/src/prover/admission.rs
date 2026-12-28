//! Admission: the checked statement, the trace recoded at the selected layout
//! and a present family's records, computed before the proof begins.

mod owned;

use super::{advice::AdviceReplay, bigint::RecordInput, ProverPreprocessing};
use crate::bitz::front::shape;
use crate::continuation::capacity::CapacityPolicy;
use crate::family::{
    self, BigintRecordSource, BigintRecords, FamilyCallCounts, PreparedBaseRows,
    ResidentBigintSource, TraceCalls,
};
use crate::integer::{IntegerRecords, IntegerWitnessError};
use crate::stages::link::ports::straddle::{straddle_counts, StraddleEvents};
use crate::stages::link::ports::straddle_records;
use crate::{
    commitment::driver::BitsCommitmentDriver,
    error::{BinaryJoltProverError, CapacityError as ProverCapacityError},
    family::FamilyWitness,
    plane::{
        BinaryJoltWitness, CycleReader, DigitWord, RelayoutTrace, TraceRef, Witness, WitnessId,
        WitnessTrace,
    },
};
use binary_jolt_arith::family::capacity::{CapacityError, RecordEntries, RecordType};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, BitsRow, Configuration, Layout, TraceExponent};
#[cfg(all(test, feature = "test-utils"))]
use binary_jolt_isa::PortCycle;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::advice::{
    AdviceError, AdviceIdentity, AdviceRegion, CheckedAdvisedExecution,
};
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::bitz::piop::BigintCounts;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DescriptorDigest},
        DescriptorPolicy,
    },
    commitment::BitsCommitmentScheme,
    continuation::Continuation,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    hosting::Hosting,
    proof::check_frontend,
    snapshot::SnapshotIdentity,
    statement::{CheckedInputs, FamilyDescriptor, Statement},
};
use rayon::{
    prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator, ParallelSlice},
    ThreadPool,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

fn catch_worker_panic<T>(
    stage: &'static str,
    work: impl FnOnce() -> Result<T, BinaryJoltProverError>,
) -> Result<T, BinaryJoltProverError> {
    catch_unwind(AssertUnwindSafe(work))
        .unwrap_or(Err(BinaryJoltProverError::WorkerPanic { stage }))
}

pub(super) fn run_in_pool<T: Send>(
    pool: Option<&ThreadPool>,
    stage: &'static str,
    work: impl FnOnce() -> T + Send,
) -> Result<T, BinaryJoltProverError> {
    catch_unwind(AssertUnwindSafe(|| match pool {
        Some(pool) => pool.install(work),
        None => work(),
    }))
    .map_err(|_| BinaryJoltProverError::WorkerPanic { stage })
}

/// Stage B resident admission inputs validated against verifier owners without
/// constructing host `BinaryJoltWitness` or `FamilyWitness` buffers.
pub struct ResidentAdmissionSpec<'a> {
    pub statement: &'a Statement,
    pub log_T: TraceExponent,
    pub log_K_ram: u8,
    pub final_pc: u64,
    pub exponents: &'a [u8],
    pub integer_counts: Option<[u64; MOpcode::ALL.len()]>,
    pub bigint_header: Option<BigintHeader>,
    pub require_release_policy: bool,
}

/// Admits a device-resident statement directly through verifier-owned header,
/// release-policy, frontend-member-cap (`check_frontend`), and
/// chain checks without running any host witness scan.
pub fn admit_resident_statement<'a, S: BitsCommitmentDriver>(
    preprocessing: &'a ProverPreprocessing<S>,
    spec: ResidentAdmissionSpec<'a>,
) -> Result<CheckedInputs<'a, S::Scheme>, BinaryJoltProverError> {
    let _admit = tracing::info_span!("rv64i.admit.resident").entered();
    let verifier = preprocessing.verifier();
    let metadata = verifier.program().metadata();
    let configuration = metadata.profile.configuration();
    let _ = verifier
        .integer_registration()
        .map_err(BinaryJoltVerifierError::from)?;
    if spec.require_release_policy {
        let shape_err = || {
            BinaryJoltProverError::from(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::ProofShape,
            ))
        };
        if *verifier.admission().policy() != DescriptorPolicy::release() || verifier.key().is_none()
        {
            return Err(shape_err());
        }
        let release_full = Configuration::ALL_ON.with(Addon::Xbigint);
        if configuration == release_full {
            let expected = rows::scoped_eth_block_for(release_full, verifier.hash_suite())
                .map_err(|_| shape_err())?;
            if verifier
                .registration()
                .map_err(BinaryJoltVerifierError::from)?
                != Some(&expected)
            {
                return Err(shape_err());
            }
        }
    }
    let checked = if let Some(counts) = spec.integer_counts.filter(|_| !configuration.xbigint()) {
        CheckedInputs::of_integer_header(
            verifier,
            spec.statement,
            spec.log_T,
            spec.log_K_ram,
            spec.exponents,
            spec.final_pc,
            &counts,
        )?
    } else {
        let base = CheckedInputs::of_header(
            verifier,
            spec.statement,
            spec.log_T,
            spec.log_K_ram,
            spec.exponents,
            spec.final_pc,
        )?;
        if configuration.xbigint() {
            base.with_key_bigint_counts(spec.bigint_header.ok_or_else(shape)?)?
        } else {
            base
        }
    };
    let hosting = checked.hosting().map_err(BinaryJoltVerifierError::from)?;
    let _ = check_frontend(&checked, &hosting)?;
    let _ = checked.chains().map_err(BinaryJoltVerifierError::from)?;
    Ok(checked)
}

/// A present family's records and any previously built committed table.
pub(super) type AdmittedFamily<'a> = (&'a FamilyWitness, Option<&'a Arc<[BitsRow]>>);

/// What admitting a narrow witness computed: the selected family plan, the
/// trace recoded at its layout, and a present family's records with their
/// committed table. [`Self::checked`] rebuilds the checked statement from the
/// plan without walking the trace, so a pipeline admits each chunk on its
/// producer thread and the proof starts at commitment.
///
/// A proof reuses an admission only for the witness it was computed for:
/// clones share the witness's [`WitnessId`], and every constructor and
/// transformation renews it. In-crate tests that assign witness fields
/// directly prove without a stored admission.
pub struct WitnessAdmission {
    statement: Statement,
    advice_digest: Option<[u8; 32]>,
    witness: WitnessId,
    basis: Basis,
    log_K_ram: u8,
    selection: Selection,
    relaid: Option<RelayoutTrace<u64>>,
    family: Option<(FamilyWitness, Arc<[BitsRow]>)>,
    #[cfg(feature = "test-utils")]
    recoded_from: Option<Layout>,
}

/// What admission reads besides the witness and statement: the commitment
/// scheme and the program its initial-RAM checks use.
#[derive(PartialEq, Eq)]
struct Basis {
    scheme: &'static str,
    program: [u8; 32],
    descriptor: Option<DescriptorDigest>,
}

impl Basis {
    fn of<S: BitsCommitmentDriver>(
        preprocessing: &ProverPreprocessing<S>,
    ) -> Result<Self, BinaryJoltProverError> {
        Ok(Self {
            scheme: std::any::type_name::<S::Scheme>(),
            descriptor: preprocessing.descriptor_digest(),
            program: *preprocessing.program().binding_digest(),
        })
    }
}

pub(super) struct Selection {
    declared: RecordEntries,
    calls: FamilyCallCounts,
    straddles: [u64; RecordType::STRADDLE_CLASSES],
    arithmetic: BigintHeader,
}

#[derive(Clone, Copy)]
pub(super) enum AdmissionRows {
    Supplied,
    PreflightedCommitted,
    PreflightedNative,
}

impl Selection {
    fn checked<'a, S: BitsCommitmentDriver>(
        &self,
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        final_pc: u64,
        advised: bool,
    ) -> Result<CheckedInputs<'a, S::Scheme>, BinaryJoltVerifierError> {
        CheckedInputs::of_record_header(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            self.declared.clone(),
            final_pc,
            advised,
        )
    }
}

impl WitnessAdmission {
    /// Rebind the original unpadded census without rescanning the trace.
    pub fn record_entries(&self, policy: &CapacityPolicy) -> Result<RecordEntries, CapacityError> {
        self.selection.calls.declare(
            &self.selection.arithmetic.integer_counts,
            &self.selection.arithmetic.counts,
            &self.selection.straddles,
            policy,
        )
    }

    /// The capacity vector admitted for this witness, including any run profile.
    pub fn declared_records(&self) -> Option<&RecordEntries> {
        Some(&self.selection.declared)
    }

    pub(crate) fn set_snapshot_out(&mut self, identity: SnapshotIdentity) {
        if let Some(
            Continuation::First { snapshot_out, .. } | Continuation::Middle { snapshot_out, .. },
        ) = self.statement.continuation.as_mut()
        {
            *snapshot_out = identity;
        }
    }

    /// Admits `witness` under `statement`, with the checked inputs of its proof.
    pub fn new<'a, S: BitsCommitmentDriver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<(CheckedInputs<'a, S::Scheme>, Self), BinaryJoltProverError> {
        Self::new_with_advice(preprocessing, statement, witness, None)
    }

    /// Admits a narrow witness with a device-resident bigint source, keeping
    /// bigint records resident instead of placing host `BigintRecords`.
    pub fn new_with_resident_bigint<'a, S: BitsCommitmentDriver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        resident: ResidentBigintSource,
    ) -> Result<(CheckedInputs<'a, S::Scheme>, Self), BinaryJoltProverError> {
        Self::with_rows_and_records(
            preprocessing,
            statement,
            witness,
            AdmissionRows::Supplied,
            IntegerAdmission::Full,
            Some(RecordInput::Resident(resident)),
        )
    }

    pub(super) fn new_with_advice<'a, S: BitsCommitmentDriver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        advice: Option<&AdviceReplay>,
    ) -> Result<(CheckedInputs<'a, S::Scheme>, Self), BinaryJoltProverError> {
        Self::with_rows_and_records(
            preprocessing,
            statement,
            witness,
            AdmissionRows::Supplied,
            advice.map_or(IntegerAdmission::Full, IntegerAdmission::Untrusted),
            None,
        )
    }

    fn with_rows_and_records<'a, S: BitsCommitmentDriver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        storage: AdmissionRows,
        purpose: IntegerAdmission<'_>,
        records: Option<RecordInput>,
    ) -> Result<(CheckedInputs<'a, S::Scheme>, Self), BinaryJoltProverError> {
        let ((checked, log_K_ram, trace, family), selection) = admit_with_purpose_in_pool(
            preprocessing,
            statement,
            witness,
            purpose,
            storage,
            records,
            None,
        )?;
        let configuration = checked.layout().configuration();
        let canonical = match storage {
            AdmissionRows::PreflightedNative if !configuration.xbigint() => {
                trace.relayout(checked.layout())?
            }
            _ => None,
        };
        let trace = canonical
            .as_ref()
            .map_or(trace, |relaid| relaid.trace_ref(trace));
        let family = family
            .map(|family| {
                let rows = match family.bigint_source() {
                    Some(BigintRecordSource::Resident(_)) => {
                        family.resident_native_trace(trace, checked.families())?
                    }
                    _ => family.committed_trace(trace, checked.families())?,
                };
                Ok::<_, BinaryJoltProverError>((family, rows))
            })
            .transpose()?;
        let relaid = match canonical {
            Some(canonical) => Some(canonical),
            None if trace.plane_view().layout() != checked.layout() => {
                if let Some((_, rows)) = &family {
                    trace.with_relayout_rows(checked.layout(), Arc::clone(rows))?
                } else {
                    let rows = trace.native_rows(checked.layout(), witness.cycle_count())?;
                    trace.with_relayout_rows(checked.layout(), rows)?
                }
            }
            None => None,
        };
        let admission = Self {
            statement: statement.clone(),
            advice_digest: None,
            witness: witness.id.clone(),
            basis: Basis::of(preprocessing)?,
            log_K_ram,
            selection,
            relaid,
            family,
            #[cfg(feature = "test-utils")]
            recoded_from: None,
        };
        Ok((checked, admission))
    }

    pub(super) fn new_genesis<'a, S: BitsCommitmentDriver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &'a BinaryJoltWitness,
        source: &AdviceReplay,
        context: &CheckedAdvisedExecution,
        storage: AdmissionRows,
    ) -> Result<(CheckedInputs<'a, S::Scheme>, Self), BinaryJoltProverError> {
        let (checked, mut admission) = Self::with_rows_and_records(
            preprocessing,
            statement,
            witness,
            storage,
            IntegerAdmission::Untrusted(source),
            None,
        )?;
        admission.bind_genesis(source, context)?;
        Ok((checked, admission))
    }

    pub(super) fn bind_genesis(
        &mut self,
        source: &AdviceReplay,
        context: &CheckedAdvisedExecution,
    ) -> Result<(), AdviceError> {
        if source.identity() != context.identity() || has_continuation_input(&self.statement) {
            return Err(AdviceError::Admission);
        }
        self.advice_digest = Some(*context.digest());
        Ok(())
    }

    pub(super) fn new_resident_genesis<'a, S: BitsCommitmentDriver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &'a BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
        storage: AdmissionRows,
    ) -> Result<(CheckedInputs<'a, S::Scheme>, Self), BinaryJoltProverError> {
        Self::new_advised(
            preprocessing,
            statement,
            witness,
            context,
            storage,
            false,
            IntegerAdmission::ResidentGenesis(context.identity()),
        )
    }

    pub(super) fn new_imported<'a, S: BitsCommitmentDriver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &'a BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
        storage: AdmissionRows,
    ) -> Result<(CheckedInputs<'a, S::Scheme>, Self), BinaryJoltProverError> {
        Self::new_advised(
            preprocessing,
            statement,
            witness,
            context,
            storage,
            true,
            IntegerAdmission::Imported,
        )
    }

    fn new_advised<'a, S: BitsCommitmentDriver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &'a BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
        storage: AdmissionRows,
        expect_input: bool,
        purpose: IntegerAdmission<'_>,
    ) -> Result<(CheckedInputs<'a, S::Scheme>, Self), BinaryJoltProverError> {
        if has_continuation_input(statement) != expect_input {
            return Err(AdviceError::Admission.into());
        }
        let (checked, mut admission) =
            Self::with_rows_and_records(preprocessing, statement, witness, storage, purpose, None)?;
        admission.advice_digest = Some(*context.digest());
        Ok((checked, admission))
    }

    pub(super) fn admits_advised<S: BitsCommitmentDriver>(
        &self,
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: &BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
    ) -> Result<bool, BinaryJoltProverError> {
        self.matches_basis(Some(*context.digest()), preprocessing, statement, witness)
    }

    /// Whether this admission was computed for `witness` under `statement` and `preprocessing`.
    pub(super) fn admits<S: BitsCommitmentDriver>(
        &self,
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<bool, BinaryJoltProverError> {
        self.matches_basis(None, preprocessing, statement, witness)
    }

    fn matches_basis<S: BitsCommitmentDriver>(
        &self,
        advice_digest: Option<[u8; 32]>,
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<bool, BinaryJoltProverError> {
        Ok(self.advice_digest == advice_digest
            && self.witness.same(&witness.id)
            && self.statement == *statement
            && self.basis == Basis::of(preprocessing)?)
    }

    /// The checked statement, rebuilt from the selected plan without walking
    /// the trace: the proving thread's part of `rv64i.admit`.
    pub(super) fn checked<'a, S: BitsCommitmentDriver>(
        &self,
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<CheckedInputs<'a, S::Scheme>, BinaryJoltProverError> {
        self.checked_with_advice(preprocessing, statement, witness, false)
    }

    pub(super) fn checked_advised<'a, S: BitsCommitmentDriver>(
        &self,
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<CheckedInputs<'a, S::Scheme>, BinaryJoltProverError> {
        self.checked_with_advice(preprocessing, statement, witness, true)
    }

    fn checked_with_advice<'a, S: BitsCommitmentDriver>(
        &self,
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        advice: bool,
    ) -> Result<CheckedInputs<'a, S::Scheme>, BinaryJoltProverError> {
        let _admit = tracing::info_span!("rv64i.admit").entered();
        let log_T = witness.trace_exponent()?;
        Ok(self.selection.checked(
            preprocessing,
            statement,
            log_T,
            self.log_K_ram,
            witness.final_pc,
            advice,
        )?)
    }

    /// The admitted trace, recoded at the selected layout when it differs.
    pub(super) fn trace<'a>(
        &'a self,
        witness: &'a BinaryJoltWitness,
    ) -> Result<TraceRef<'a, u64>, BinaryJoltProverError> {
        let WitnessTrace::Narrow(packed) = &witness.trace else {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        };
        let trace = TraceRef::new(witness.view(), packed);
        Ok(self
            .relaid
            .as_ref()
            .map_or(trace, |relaid| relaid.trace_ref(trace)))
    }

    /// The layout the producer recoded the witness from, when it differed
    /// from the selected one.
    #[cfg(feature = "test-utils")]
    pub fn recoded_from(&self) -> Option<&Layout> {
        self.recoded_from.as_ref()
    }

    pub(super) fn log_K_ram(&self) -> u8 {
        self.log_K_ram
    }

    #[cfg(feature = "test-utils")]
    pub fn family_for_test(&self) -> Option<(&FamilyWitness, &Arc<[BitsRow]>)> {
        self.family.as_ref().map(|(family, rows)| (family, rows))
    }

    pub(super) fn family(&self) -> Option<AdmittedFamily<'_>> {
        self.family
            .as_ref()
            .map(|(family, rows)| (family, Some(rows)))
    }

    pub(super) fn has_owned_buffers(&self) -> bool {
        self.relaid.is_some() || self.family.is_some()
    }

    pub(crate) fn has_relaid(&self) -> bool {
        self.relaid.is_some()
    }

    pub(crate) fn family_rows(&self) -> Option<&Arc<[BitsRow]>> {
        self.family.as_ref().map(|(_, rows)| rows)
    }
}

/// A present family's records and the committed table holding them.
#[cfg(any(test, feature = "test-utils"))]
pub type CommittedFamily = (FamilyWitness, Arc<[BitsRow]>);

/// The admitted family exponents and any records and committed table.
#[cfg(any(test, feature = "test-utils"))]
pub fn family_commitment<S: BitsCommitmentDriver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) -> Result<(Vec<u8>, Option<CommittedFamily>), BinaryJoltProverError> {
    let (checked, _, trace, family) = admit(preprocessing, statement, witness)?;
    let exponents = checked.families().exponents();
    let Some(family) = family else {
        return Ok((exponents, None));
    };
    let rows = family.committed_trace(trace, checked.families())?;
    Ok((exponents, Some((family, rows))))
}

/// The checked statement, the RAM exponent, the admitted trace and, for a
/// present family, its witness.
pub(super) type Admitted<'a, 'w, S, D = u64> = (
    CheckedInputs<'a, <S as BitsCommitmentDriver>::Scheme>,
    u8,
    TraceRef<'w, D>,
    Option<FamilyWitness>,
);

pub(super) type AdmittedOwned<'a, 'w, S> =
    (Admitted<'a, 'w, S>, Selection, Option<PreparedBaseRows>);

fn has_continuation_input(statement: &Statement) -> bool {
    statement
        .continuation
        .as_ref()
        .is_some_and(Continuation::has_input)
}

/// Checks the statement and witness geometry and prepares the family records.
#[cfg(any(test, feature = "test-utils"))]
pub(super) fn admit<'a, 'w, S: BitsCommitmentDriver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
) -> Result<Admitted<'a, 'w, S>, BinaryJoltProverError> {
    admit_with_purpose_in_pool(
        preprocessing,
        statement,
        witness,
        IntegerAdmission::Full,
        AdmissionRows::Supplied,
        None,
        None,
    )
    .map(|(admitted, _)| admitted)
}

#[derive(Clone, Copy)]
pub(super) enum IntegerAdmission<'a> {
    Full,
    Untrusted(&'a AdviceReplay),
    ResidentGenesis(&'a AdviceIdentity),
    Imported,
}

fn admit_with_purpose_in_pool<'a, 'w, S: BitsCommitmentDriver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    records: Option<RecordInput>,
    pool: Option<&ThreadPool>,
) -> Result<(Admitted<'a, 'w, S>, Selection), BinaryJoltProverError> {
    match &witness.trace {
        WitnessTrace::Narrow(packed) => admit_counted_in_pool(
            preprocessing,
            statement,
            witness,
            packed,
            purpose,
            storage,
            records,
            pool,
        ),
        WitnessTrace::Wide(_) => {
            let log_K_ram = ram_exponent(witness)?;
            let checked = CheckedInputs::of_statement(
                preprocessing,
                statement,
                witness.trace_exponent()?,
                log_K_ram,
                witness.final_pc,
            )?;
            if checked.layout().log_sheets() != 0 {
                return Err(BinaryJoltProverError::UnsupportedTraceWidth {
                    log_sheets: checked.layout().log_sheets(),
                });
            }
            let _ = validate_trace_width::<u64>(checked.layout())?;
            Err(BinaryJoltProverError::RowCount {
                expected: 1usize << checked.log_T(),
                bits: witness.bits.len(),
                words: witness.cycle_count(),
            })
        }
    }
}

fn ram_exponent(witness: &BinaryJoltWitness) -> Result<u8, BinaryJoltProverError> {
    u8::try_from(witness.layout.log_K_ram()).map_err(|_| BinaryJoltProverError::RamDimension {
        log_K_ram: witness.layout.log_K_ram(),
    })
}

type ScannedHeader<'a, 'w, S> = (
    CheckedInputs<'a, <S as BitsCommitmentDriver>::Scheme>,
    u8,
    FamilyInputs<'w>,
    Selection,
);

fn scan_and_select<'a, 'w, S: BitsCommitmentDriver, D: DigitWord>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    packed: &'w Witness<D>,
    purpose: IntegerAdmission<'_>,
    records: Option<RecordInput>,
    pool: Option<&ThreadPool>,
) -> Result<ScannedHeader<'a, 'w, S>, BinaryJoltProverError> {
    let log_K_ram = ram_exponent(witness)?;
    let log_T = witness.trace_exponent()?;
    let configuration = preprocessing.program().metadata().profile.configuration();
    let _ = preprocessing
        .integer_registration()
        .map_err(BinaryJoltVerifierError::from)?;
    let inputs = run_in_pool(pool, "witness admission scan", || {
        FamilyInputs::scan(configuration, witness, packed, records)
    })??;
    let calls = inputs
        .calls
        .as_ref()
        .map(TraceCalls::counts)
        .unwrap_or_default();
    let straddles = if configuration.zicclsm() {
        straddle_counts(&inputs.straddles)
    } else {
        [0; RecordType::STRADDLE_CLASSES]
    };
    let counts = inputs.arithmetic_counts();
    let declared = calls
        .declare(
            &counts.integer_counts,
            &counts.counts,
            &straddles,
            witness.capacity_policy(),
        )
        .map_err(|_| ProverCapacityError::Resource("record profile"))?;
    let selection = Selection {
        declared,
        calls,
        straddles,
        arithmetic: counts,
    };
    let checked = tracing::info_span!("rv64i.admit.header_plan").in_scope(|| {
        selection.checked(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            witness.final_pc,
            !matches!(purpose, IntegerAdmission::Full),
        )
    })?;
    Ok((checked, log_K_ram, inputs, selection))
}

pub(super) fn admit_owned_with_base_in_pool<'a, 'w, S: BitsCommitmentDriver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    pool: Option<&ThreadPool>,
    can_reuse_in_place: bool,
) -> Result<AdmittedOwned<'a, 'w, S>, BinaryJoltProverError> {
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        return admit_with_purpose_in_pool(
            preprocessing,
            statement,
            witness,
            purpose,
            storage,
            None,
            pool,
        )
        .map(|(admitted, selection)| (admitted, selection, None));
    };
    let _admit = tracing::info_span!("rv64i.admit").entered();
    let (checked, log_K_ram, inputs, selection) = scan_and_select(
        preprocessing,
        statement,
        witness,
        packed,
        purpose,
        None,
        pool,
    )?;
    let trace_layout = validate_witness_geometry(&checked, witness, packed)?;
    let ram_check = (!checked.role().has_input()).then_some((
        witness.initial_ram.as_slice(),
        checked.input_words(),
        preprocessing.image_slice(),
    ));
    let after_ram = validate_witness_state(&checked, witness).and_then(|()| {
        if let AdmissionRows::Supplied = storage {
            let hosting = checked.hosting().map_err(BinaryJoltVerifierError::from)?;
            let _ = check_frontend(&checked, &hosting)?;
        }
        Ok(())
    });
    if let Err(error) = after_ram {
        if let Some((ram, input, image)) = ram_check {
            catch_worker_panic("witness admission validate", || {
                check_initial_ram(ram, input, image, purpose)
            })?;
        }
        return Err(error);
    }
    let trace = TraceRef::new(witness.view(), packed);
    let families = checked.families();
    let bigint = checked.layout().configuration().xbigint();
    let has_family = bigint || families.has_live_records();
    let rows_needed = (1_usize << families.log_T()) << families.placement().log_committed_sheets();
    let layout_changed = witness.layout != *checked.layout();
    let preserve_native_bits =
        matches!(storage, AdmissionRows::PreflightedNative) && !bigint && !layout_changed;
    let preallocate_rows = has_family
        && !preserve_native_bits
        && (witness.bits().len() != rows_needed || (layout_changed && !can_reuse_in_place));
    let routes = &preprocessing.statics.routes;
    let layout = checked.layout();
    let straddle_load = families.has_straddle_load();
    let (ram_res, family_res, base_rows_res) =
        run_in_pool(pool, "witness admission build", || {
            let (mut ram_res, mut family_res, mut base_rows_res) = (Ok(()), Ok(None), Ok(None));
            rayon::in_place_scope(|scope| {
                if let Some((ram, input, image)) = ram_check {
                    scope.spawn(|_| ram_res = check_initial_ram(ram, input, image, purpose));
                }
                if preallocate_rows {
                    scope.spawn(|_| {
                        base_rows_res = family::prepare_base_rows(trace, families).map(Some);
                    });
                }
                scope.spawn(|_| {
                    let _ = routes.route_shapes(&trace_layout, layout, straddle_load);
                });
                if has_family {
                    family_res = inputs.build_checked(families, bigint);
                }
            });
            (ram_res, family_res, base_rows_res)
        })?;
    ram_res?;
    Ok((
        (checked, log_K_ram, trace, family_res?),
        selection,
        base_rows_res?,
    ))
}

pub(super) fn admit_typed_with_records<'a, 'w, S: BitsCommitmentDriver, D: DigitWord>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    packed: &'w Witness<D>,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    records: Option<RecordInput>,
) -> Result<Admitted<'a, 'w, S, D>, BinaryJoltProverError> {
    admit_counted_in_pool(
        preprocessing,
        statement,
        witness,
        packed,
        purpose,
        storage,
        records,
        None,
    )
    .map(|(admitted, _)| admitted)
}

#[expect(
    clippy::too_many_arguments,
    reason = "optional pool bounds background chunk admission off the global Rayon pool"
)]
fn admit_counted_in_pool<'a, 'w, S: BitsCommitmentDriver, D: DigitWord>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    packed: &'w Witness<D>,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    records: Option<RecordInput>,
    pool: Option<&ThreadPool>,
) -> Result<(Admitted<'a, 'w, S, D>, Selection), BinaryJoltProverError> {
    let _admit = tracing::info_span!("rv64i.admit").entered();
    let (checked, log_K_ram, inputs, selection) = scan_and_select(
        preprocessing,
        statement,
        witness,
        packed,
        purpose,
        records,
        pool,
    )?;
    catch_worker_panic("witness admission validate", || {
        let _ = validate_witness_geometry(&checked, witness, packed)?;
        if !checked.role().has_input() {
            check_initial_ram(
                witness.initial_ram.as_slice(),
                checked.input_words(),
                preprocessing.image_slice(),
                purpose,
            )?;
        }
        validate_witness_state(&checked, witness)
    })?;
    let trace = TraceRef::new(witness.view(), packed);
    let hosting = matches!(storage, AdmissionRows::Supplied)
        .then(|| checked.hosting().map_err(BinaryJoltVerifierError::from))
        .transpose()?;
    let family = inputs.build(&checked, hosting.as_deref(), trace, pool)?;
    Ok(((checked, log_K_ram, trace, family), selection))
}

enum BigintInput {
    None,
    Resident(ResidentBigintSource),
    Placed(Result<Box<BigintRecords>, BinaryJoltProverError>),
}

/// Live records needed to select the header, before any family is padded or encoded.
struct FamilyInputs<'w> {
    witness: &'w BinaryJoltWitness,
    calls: Option<TraceCalls>,
    straddles: StraddleEvents,
    integer: Option<&'w Arc<IntegerRecords>>,
    record_counts: Option<BigintCounts>,
    bigint: BigintInput,
}

impl<'w> FamilyInputs<'w> {
    fn scan<D: DigitWord>(
        configuration: Configuration,
        witness: &'w BinaryJoltWitness,
        packed: &Witness<D>,
        records: Option<RecordInput>,
    ) -> Result<Self, BinaryJoltProverError> {
        let integer = configuration
            .m()
            .then(|| {
                witness
                    .integer_records()
                    .ok_or(IntegerWitnessError::MissingRecords)
                    .map_err(family::failure)
            })
            .transpose()?;
        let record_counts = records.as_ref().map(RecordInput::counts);
        let (mut bigint, place_input) = match records {
            _ if !configuration.xbigint() => (BigintInput::None, None),
            Some(RecordInput::Resident(resident)) => (BigintInput::Resident(resident), None),
            other => (BigintInput::None, Some(other)),
        };
        let reader = CycleReader::new(witness.view(), &packed.trace);
        let mut calls = Ok(None);
        let mut straddles = Ok(StraddleEvents::default());
        rayon::in_place_scope(|scope| {
            if let Some(input) = place_input {
                scope.spawn(|_| {
                    bigint =
                        BigintInput::Placed(BigintRecords::place(witness, input).map(Box::new));
                });
            }
            if configuration.zicclsm() {
                scope.spawn(|_| straddles = StraddleEvents::scan(&reader));
            }
            if configuration.zbc()
                || configuration.xgf128()
                || configuration.port_calls()
                || configuration.zicclsm()
            {
                calls = witness_family_calls(&reader, witness).map(Some);
            }
        });
        Ok(Self {
            witness,
            calls: calls?,
            straddles: straddles?,
            integer,
            record_counts,
            bigint,
        })
    }

    fn arithmetic_counts(&self) -> BigintHeader {
        let counts = self.record_counts.unwrap_or_else(|| {
            self.calls
                .as_ref()
                .map_or_else(Default::default, |calls| calls.bigint_counts)
        });
        BigintHeader {
            counts,
            integer_counts: self.integer.map_or_else(Default::default, |records| {
                records.counts().map(|count| count as u64)
            }),
        }
    }

    fn build<S: BitsCommitmentScheme, D: DigitWord>(
        self,
        checked: &CheckedInputs<'_, S>,
        hosting: Option<&Hosting>,
        _trace: TraceRef<'_, D>,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<FamilyWitness>, BinaryJoltProverError> {
        if let Some(hosting) = hosting {
            let _ = check_frontend(checked, hosting)?;
        }
        let families = checked.families();
        let bigint = checked.layout().configuration().xbigint();
        if bigint {
            let _ = validate_trace_width::<D>(checked.layout())?;
        } else if !families.has_live_records() {
            return Ok(None);
        }
        run_in_pool(pool, "witness admission build", || {
            self.build_checked(families, bigint)
        })?
    }

    fn build_checked(
        self,
        families: &FamilyDescriptor,
        bigint: bool,
    ) -> Result<Option<FamilyWitness>, BinaryJoltProverError> {
        let calls = self.calls.unwrap_or_else(TraceCalls::empty);
        let has_straddles = families.straddle_records().iter().any(Option::is_some);
        let straddles = self.straddles;
        let (family_res, straddle_res) = rayon::join(
            || FamilyWitness::new(&calls, families),
            || {
                if has_straddles {
                    straddle_records(families, straddles).map(Some)
                } else {
                    Ok(None)
                }
            },
        );
        let family = family_res?;
        let live = families.has_bigint_records() || families.has_integer_records();
        let bigint_source = match self.bigint {
            BigintInput::Resident(resident) if bigint => {
                live.then_some(BigintRecordSource::Resident(resident))
            }
            BigintInput::Placed(placed) if bigint => {
                let placed = placed?;
                live.then_some(BigintRecordSource::Host(placed))
            }
            _ => None,
        };
        let placed_straddles = straddle_res?;
        let mut family = if bigint {
            FamilyWitness::with_bigint_source(family, bigint_source, self.integer.cloned())
        } else if let Some(integer) = self.integer {
            family.map(|f| f.with_integer_records(Arc::clone(integer)))
        } else {
            family
        };
        if let Some((straddle_rows, straddle_reads)) = placed_straddles {
            let family = family.as_mut().ok_or_else(shape)?;
            family.straddle_witness = Some(Arc::new(self.witness.clone()));
            family.straddles = straddle_rows;
            family.straddle_reads = straddle_reads;
        }
        Ok(family)
    }
}

fn validate_trace_width<D: DigitWord>(
    layout: &Layout,
) -> Result<TraceLayout, BinaryJoltProverError> {
    let trace_layout = TraceLayout::new(layout);
    let _ = trace_layout
        .fields()
        .packed::<D>()
        .map_err(BinaryJoltKernelError::from)?;
    Ok(trace_layout)
}

fn validate_witness_geometry<S: BitsCommitmentScheme, D: DigitWord>(
    checked: &CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
    packed: &Witness<D>,
) -> Result<TraceLayout, BinaryJoltProverError> {
    let trace_layout = validate_trace_width::<D>(checked.layout())?;
    let expected = 1_usize << checked.log_T();
    // Validate the supplied table before recoding its address indicators at
    // the selected family layout, which may use fewer trace sheets.
    let log_rows = checked.log_T() + witness.layout.log_sheets();
    let bits = witness.view().bits.len();
    if bits != 1usize << log_rows || packed.trace.cycles() != expected {
        return Err(BinaryJoltProverError::RowCount {
            expected,
            bits,
            words: witness.cycle_count(),
        });
    }
    if witness.layout.log_K_bytecode() != checked.log_K_bytecode()
        || witness.layout.log_K_ram() != checked.log_K_ram()
        || witness.layout.lowest_address() != checked.layout().lowest_address()
    {
        return Err(BinaryJoltProverError::OutputLayoutMismatch);
    }
    Ok(trace_layout)
}

fn validate_witness_state<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
) -> Result<(), BinaryJoltProverError> {
    if let Some(registers) = checked.continuation().and_then(Continuation::r_in) {
        if witness.initial_registers() != registers {
            return Err(BinaryJoltProverError::InitialRegisters);
        }
    } else if witness.initial_registers().iter().any(|&word| word != 0) {
        return Err(BinaryJoltProverError::InitialRegisters);
    }
    let expected = 1_usize << checked.log_K_ram();
    if witness.final_ram.len() != expected {
        return Err(BinaryJoltProverError::FinalRamLength {
            expected,
            found: witness.final_ram.len(),
        });
    }
    Ok(())
}

const PAR_RAM_WORDS: usize = 16_384;

fn program_words_match(
    program_words: &[(u64, u64)],
    input_words: &[(u64, u64)],
    image_slice: &[(u64, u64)],
) -> bool {
    if input_words.len().checked_add(image_slice.len()) != Some(program_words.len()) {
        return false;
    }
    let (inputs, image) = program_words.split_at(input_words.len());
    inputs == input_words
        && image
            .par_chunks(PAR_RAM_WORDS)
            .zip(image_slice.par_chunks(PAR_RAM_WORDS))
            .all(|(left, right)| left == right)
}

fn validate_witness_initial_ram_resident(
    initial_ram: &[(u64, u64)],
    input_words: &[(u64, u64)],
    image_slice: &[(u64, u64)],
    region: AdviceRegion,
) -> Result<(), BinaryJoltProverError> {
    let start = region.start_word();
    let end = start
        .checked_add(region.byte_length().div_ceil(8))
        .ok_or(AdviceError::Replay)?;
    let split = initial_ram
        .par_iter()
        .position_first(|&(addr, _)| addr < start || addr >= end)
        .unwrap_or(initial_ram.len());
    let (advice_words, program_words) = initial_ram.split_at(split);
    let rem_bits = (region.byte_length() % 8) * 8;
    let last_word_mask = if rem_bits == 0 {
        u64::MAX
    } else {
        (1_u64 << rem_bits) - 1
    };
    let (valid_prefix, program_matches) = rayon::join(
        || {
            advice_words
                .par_chunks(PAR_RAM_WORDS)
                .enumerate()
                .all(|(chunk_idx, chunk)| {
                    let mut prev = (chunk_idx * PAR_RAM_WORDS)
                        .checked_sub(1)
                        .and_then(|i| advice_words.get(i))
                        .map(|&(addr, _)| addr);
                    chunk.iter().all(|&(addr, word)| {
                        let ok = prev.is_none_or(|p| p < addr)
                            && word != 0
                            && (addr + 1 < end || (word & !last_word_mask) == 0);
                        prev = Some(addr);
                        ok
                    })
                })
        },
        || program_words_match(program_words, input_words, image_slice),
    );
    (valid_prefix && program_matches)
        .then_some(())
        .ok_or_else(|| AdviceError::Replay.into())
}

fn check_initial_ram(
    initial_ram: &[(u64, u64)],
    input_words: &[(u64, u64)],
    image_slice: &[(u64, u64)],
    purpose: IntegerAdmission<'_>,
) -> Result<(), BinaryJoltProverError> {
    match purpose {
        IntegerAdmission::Full | IntegerAdmission::Imported => {
            program_words_match(initial_ram, input_words, image_slice)
                .then_some(())
                .ok_or(BinaryJoltProverError::InitialRamMismatch)
        }
        IntegerAdmission::Untrusted(advice) => {
            let program_len = input_words
                .len()
                .checked_add(image_slice.len())
                .ok_or(AdviceError::Replay)?;
            let split = initial_ram
                .len()
                .checked_sub(program_len)
                .ok_or(AdviceError::Replay)?;
            let (advice_words, program_words) = initial_ram.split_at(split);
            let (advice_ok, program_ok) = rayon::join(
                || advice_words.iter().copied().eq(advice.words()),
                || program_words_match(program_words, input_words, image_slice),
            );
            (advice_ok && program_ok)
                .then_some(())
                .ok_or_else(|| AdviceError::Replay.into())
        }
        IntegerAdmission::ResidentGenesis(identity) => validate_witness_initial_ram_resident(
            initial_ram,
            input_words,
            image_slice,
            identity.region(),
        ),
    }
}

fn witness_family_calls<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    witness: &BinaryJoltWitness,
) -> Result<TraceCalls, BinaryJoltProverError> {
    let _scan = tracing::info_span!("rv64i.admit.family_scan").entered();
    family::scan_family(
        reader,
        Some(witness.port_calls()),
        witness.precompile_records.as_ref(),
        true,
    )
}

#[cfg(all(test, feature = "test-utils"))]
fn scan_family_calls<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    ports: &[PortCycle],
) -> Result<TraceCalls, BinaryJoltProverError> {
    let _scan = tracing::info_span!("rv64i.admit.family_scan").entered();
    family::scan_family(reader, Some(ports), None, false)
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "invalid admission fixtures fail their tests"
)]
mod precompile_tests;

#[cfg(test)]
mod tests {
    use super::{run_in_pool, BinaryJoltProverError};
    use rayon::ThreadPoolBuilder;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DropFlag<'a>(&'a AtomicBool);

    impl Drop for DropFlag<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    // keep: (b) admission pool converts Rayon worker panics into errors after sibling cleanup
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "regression test builds a local Rayon pool"
    )]
    fn run_in_pool_converts_rayon_join_panic_to_error() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let trigger = true;
        for selected in [None, Some(&pool)] {
            let sibling_cleaned = AtomicBool::new(false);
            let guard = DropFlag(&sibling_cleaned);
            let result = run_in_pool(selected, "witness admission scan", move || {
                rayon::join(
                    move || {
                        assert!(!trigger, "injected admission worker panic");
                    },
                    move || drop(guard),
                )
            });
            assert!(sibling_cleaned.load(Ordering::Acquire));
            assert!(matches!(
                result,
                Err(BinaryJoltProverError::WorkerPanic {
                    stage: "witness admission scan"
                })
            ));
        }
    }
}
