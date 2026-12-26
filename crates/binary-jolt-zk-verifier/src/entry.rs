//! The checked entry of a zero-knowledge execution proof. It reads the kind-8
//! header in wire order, checks each field against the trusted row and
//! schedule as it reads it, derives the session identifiers and refuses before
//! the body, which no reader checks yet.

#![expect(
    non_snake_case,
    reason = "protocol dimensions retain their mathematical names"
)]

use binary_jolt_arith::{
    family::capacity::{RecordType, Reservations},
    TraceExponent,
};
use binary_jolt_verifier::{
    admission::descriptor::{
        contains, envelope, ContinuationScope, DescriptorDigest, DomainError,
        RegistrationDescriptor,
    },
    advice::{AdviceError, AdvicePolicy, AdviceRegion},
    commitment::BitsCommitmentScheme,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{read_reservations, FormatError, ProofKind},
    key::ProgramMetadata,
    preprocessing::VerifierPreprocessing,
    proof::{
        admit_declarations, at_field, format_error, padded, read_advice_binding, read_ram_exponent,
        read_trace_exponent,
    },
    statement::Statement,
    transcript::{BinaryJoltVerifierTranscript, Identity, ProgramMode},
};
use binary_jolt_zk_common::{domain, Profile, Role, CATALOGUE, ZK_BACKEND};
use instance::Inputs;
use std::convert::Infallible;
use thiserror::Error;

mod instance;

/// The marker byte that opens a standalone commitment frame.
const COMMITMENT_MARKER: u8 = 0xff;
const NONCE_BYTES: usize = 16;
const FIELD_BYTES: usize = 16;

#[derive(Debug, Error)]
pub enum EntryError {
    #[error(transparent)]
    Verifier(#[from] BinaryJoltVerifierError),
    /// No reader checks the body yet, and on an advised row no schedule
    /// frames the advice commitment.
    #[error("the zero-knowledge body has no reader yet")]
    Unscheduled,
}

impl From<DomainError> for EntryError {
    fn from(error: DomainError) -> Self {
        BinaryJoltVerifierError::from(error).into()
    }
}

/// The advice commitment frame that the row's schedule fixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdviceFrame {
    pub component_set: u8,
    pub answers: usize,
}

/// The trusted inputs of one entry: the admitted row, the program's metadata and
/// digest, the statement, the caller's advice policy and horizon limit and, on an
/// advised row, the schedule's frame. Only [`Context::new`] builds one, so the
/// row's restrictions have accepted the program.
pub struct Context<'a> {
    row: &'a RegistrationDescriptor,
    metadata: &'a ProgramMetadata,
    program: &'a [u8; 32],
    statement: &'a Statement,
    policy: AdvicePolicy,
    horizon_max: u32,
    advice: Option<AdviceFrame>,
}

impl<'a> Context<'a> {
    /// The context of the row `digest` that `preprocessing` admitted. The row and the
    /// scheme `S` must both name the ZK backend, and the row's restrictions must accept
    /// the program. No schedule has an advice role yet, so no row has a frame.
    pub fn new<S: BitsCommitmentScheme>(
        preprocessing: &'a VerifierPreprocessing<S>,
        digest: &DescriptorDigest,
        statement: &'a Statement,
        policy: AdvicePolicy,
        horizon_max: u32,
    ) -> Result<Self, DomainError> {
        let row = preprocessing.admission().resolve_row(digest)?;
        if preprocessing
            .descriptor_digest()
            .is_some_and(|selected| selected != *digest)
        {
            return Err(DomainError::Context("key registration"));
        }
        if S::BACKEND_ID != Some(ZK_BACKEND) {
            return Err(DomainError::Context("commitment backend"));
        }
        let program = preprocessing.program();
        let metadata = program.metadata();
        row.validate_metadata::<S>(metadata, program.mode())?;
        Ok(Self {
            row,
            metadata,
            program: program.binding_digest(),
            statement,
            policy,
            horizon_max,
            advice: None,
        })
    }
}

/// The advised fields: the horizon, the carried execution digest, the advice
/// region of the layout's capacity, and the advice identity `I(advice)`.
pub struct AdvisedHeader<'a> {
    pub horizon: u32,
    pub execution_digest: &'a [u8; 32],
    pub region: AdviceRegion,
    pub nonce: &'a [u8; NONCE_BYTES],
    pub root: &'a [u8; 32],
    pub answers: &'a [u8],
}

/// The session identifiers of a Single execution and of its advice commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sessions {
    pub execution: [u8; 32],
    pub advice: Option<[u8; 32]>,
}

/// A checked header, which authenticates nothing until the body binds it.
pub struct Header<'a> {
    pub log_T: TraceExponent,
    pub log_K_ram: u8,
    pub reservations: Reservations,
    pub advice: Option<AdvisedHeader<'a>>,
    pub nonce: &'a [u8; NONCE_BYTES],
    pub sessions: Sessions,
    pub body_offset: usize,
}

/// The session ID of `role` under `row`: the first 32 bytes of SHAKE128 over
/// `D(role) || LE32(1) || W(suite, profile, mode, trace set)`.
pub fn session_id(row: &RegistrationDescriptor, role: Role) -> Result<[u8; 32], DomainError> {
    let fields = row.fields();
    let mode = match fields.program_modes {
        1 => ProgramMode::Public,
        2 => ProgramMode::Committed,
        _ => return Err(DomainError::Unknown("program modes")),
    };
    let set =
        u8::try_from(fields.parameter_set).map_err(|_| DomainError::Unknown("parameter set"))?;
    let identity = Identity::new(fields.configuration, mode, set).with_hash_suite(row.hash_suite());
    Ok(identity.id_for_domain(&domain(role.suffix())))
}

/// Whether the row is a ZK Single whose scope carries advice. A clear row
/// admits no kind-8 proof.
fn single_scope(row: &RegistrationDescriptor, total: usize) -> Result<bool, EntryError> {
    let fields = row.fields();
    if fields.commitment_backend != ZK_BACKEND {
        let kind = FormatError::DisallowedKind(ProofKind::ZkExecution as u8);
        return Err(format_error(total, kind).into());
    }
    if !CATALOGUE
        .iter()
        .any(|set| u16::from(set.id) == fields.parameter_set && set.profile == Profile::Single)
    {
        return Err(DomainError::Context("parameter set").into());
    }
    if fields.continuation_scope == ContinuationScope::SingleOnly {
        Ok(false)
    } else if fields.continuation_scope == ContinuationScope::SingleAdvised {
        Ok(true)
    } else {
        Err(DomainError::Context("continuation scope").into())
    }
}

fn truncated(at: usize) -> EntryError {
    at_field(at, ProofDecodeError::Truncated).into()
}

fn invalid(error: DomainError) -> EntryError {
    BinaryJoltVerifierError::InvalidHeader(error).into()
}

fn split<const N: usize>(bytes: &[u8], total: usize) -> Result<(&[u8; N], &[u8]), EntryError> {
    bytes
        .split_first_chunk()
        .ok_or_else(|| truncated(total - bytes.len()))
}

/// Reads and checks the header of `bytes` up to the body.
pub fn inspect<'a>(bytes: &'a [u8], context: &Context<'_>) -> Result<Header<'a>, EntryError> {
    let total = bytes.len();
    let at = |rest: &[u8]| total - rest.len();
    let row = context.row;
    let payload = ProofKind::ZkExecution
        .read(bytes)
        .map_err(|error| format_error(total, error))?;
    let advised = single_scope(row, total)?;
    if context.statement.continuation.is_some() {
        return Err(DomainError::Context("continuation scope").into());
    }
    context
        .policy
        .check(advised)
        .map_err(BinaryJoltVerifierError::from)?;
    let body =
        envelope::read_digest(payload, row.digest()).map_err(|e| at_field(at(payload), e))?;
    let (log_T, rest) = read_trace_exponent(body, Some(row)).map_err(|e| at_field(at(body), e))?;
    let (log_K_ram, mut rest) = read_ram_exponent(rest).map_err(|e| at_field(at(rest), e))?;
    if !contains(row.fields().sizes.ram_bits, usize::from(log_K_ram)) {
        return Err(invalid(DomainError::Dimension("RAM")));
    }
    let statement = context.statement;
    statement.check_memory(context.metadata, log_K_ram)?;
    row.validate_statement_caps(statement, None, None)
        .map_err(invalid)?;
    let configuration = row.fields().configuration;
    let enabled = |ty: RecordType| ty.enabled_in(configuration);
    let reservations = read_reservations(&mut rest, enabled).map_err(|error| {
        if let ProofDecodeError::Truncated = error {
            truncated(at(rest))
        } else {
            invalid(DomainError::Declarations)
        }
    })?;
    admit_declarations(row, log_T, &context.metadata.families, &reservations)?;
    let advice = if advised {
        let (fields, tail) = read_advised(rest, total, context)?;
        rest = tail;
        Some(fields)
    } else {
        None
    };
    let (nonce, tail) = split::<NONCE_BYTES>(rest, total)?;
    let body = padded(tail, total)?;
    let sessions = Sessions {
        execution: session_id(row, Role::Single)?,
        advice: advised
            .then(|| session_id(row, Role::AdviceCommit))
            .transpose()?,
    };
    Ok(Header {
        log_T,
        log_K_ram,
        reservations,
        advice,
        nonce,
        sessions,
        body_offset: at(body),
    })
}

/// Reads `LE32(n_max) || E || LE64(A) || advice_nonce || ff || byte(set) ||
/// root || answers`. The fixed-width block `n_max || E || A` is read whole
/// before its fields are checked, and `A` must be the layout's advice capacity.
fn read_advised<'a>(
    bytes: &'a [u8],
    total: usize,
    context: &Context<'_>,
) -> Result<(AdvisedHeader<'a>, &'a [u8]), EntryError> {
    let layout = &context.statement.device.memory_layout;
    let mut start = 0;
    let widths = [size_of::<u32>(), size_of::<[u8; 32]>(), size_of::<u64>()];
    for width in widths {
        if bytes.len() < start + width {
            return Err(truncated(total - bytes.len() + start));
        }
        start += width;
    }
    let (horizon, execution_digest, rest) = read_advice_binding(bytes, total, 0)?;
    context.row.validate_horizon(horizon).map_err(invalid)?;
    if horizon > context.horizon_max {
        return Err(invalid(DomainError::Resource("execution horizon")));
    }
    let (capacity, rest) = split::<{ size_of::<u64>() }>(rest, total)?;
    let capacity = u64::from_le_bytes(*capacity);
    if capacity != layout.max_untrusted_advice_size {
        return Err(BinaryJoltVerifierError::from(AdviceError::Region).into());
    }
    let region = AdviceRegion::new(layout, capacity).map_err(BinaryJoltVerifierError::from)?;
    let (nonce, rest) = split::<NONCE_BYTES>(rest, total)?;
    let (&[marker, set], rest) = split::<2>(rest, total)?;
    if marker != COMMITMENT_MARKER {
        return Err(BinaryJoltVerifierError::from(ProofDecodeError::Scheme).into());
    }
    let frame = context.advice.ok_or(EntryError::Unscheduled)?;
    if set != frame.component_set {
        return Err(DomainError::Context("parameter set").into());
    }
    let (root, rest) = split::<32>(rest, total)?;
    let (answers, rest) = rest
        .split_at_checked(frame.answers.saturating_mul(FIELD_BYTES))
        .ok_or_else(|| truncated(total - rest.len() + rest.len() / FIELD_BYTES * FIELD_BYTES))?;
    let fields = AdvisedHeader {
        horizon,
        execution_digest,
        region,
        nonce,
        root,
        answers,
    };
    Ok((fields, rest))
}

/// Checks every field before the body and, without advice, opens the execution
/// session with its instance, then refuses: no reader checks the body yet.
pub fn verify(bytes: &[u8], context: &Context<'_>) -> Result<Infallible, EntryError> {
    let header = inspect(bytes, context)?;
    if header.advice.is_none() {
        let instance = Inputs::single(context, &header).instance();
        let instance = instance.map_err(BinaryJoltVerifierError::from)?;
        let id = header.sessions.execution.into();
        let _session = BinaryJoltVerifierTranscript::new(&id, &instance, &[]);
    }
    Err(EntryError::Unscheduled)
}

#[cfg(test)]
mod tests;
