//! The session roles of the zero-knowledge registry, the session IDs that an
//! admitted row gives them, and the side and object codes of private trees.

use super::{Identity, ProgramMode};
use crate::admission::descriptor::{DomainError, RegistrationDescriptor};
use binary_jolt_transcript::event::domain;

/// A session role of the ZK registry. Codes 0 to 3 are the execution roles of
/// the clear continuation registry; the others exist only in the ZK registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionRole {
    Single,
    First,
    Middle,
    Last,
    LastNode,
    StaticKey,
    AdviceCommit,
    Boundary,
    CutCommit,
    CutEquality,
}

impl SessionRole {
    pub const fn code(self) -> u64 {
        match self {
            Self::Single => 0,
            Self::First => 1,
            Self::Middle => 2,
            Self::Last => 3,
            Self::LastNode => 4,
            Self::StaticKey => 5,
            Self::AdviceCommit => 6,
            Self::Boundary => 7,
            Self::CutCommit => 8,
            Self::CutEquality => 9,
        }
    }

    /// The suffix of the session's domain label.
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Single => "transcript",
            Self::First => "first",
            Self::Middle => "middle",
            Self::Last => "last",
            Self::LastNode => "last-node",
            Self::StaticKey => "static-key",
            Self::AdviceCommit => "advice-commit",
            Self::Boundary => "boundary",
            Self::CutCommit => "cut-commit",
            Self::CutEquality => "cut-equality",
        }
    }

    /// The session ID of this role under `row`: the first 32 bytes of SHAKE128
    /// over `D(role) || LE32(1) || W(suite, profile, mode, trace set)`.
    pub fn id(self, row: &RegistrationDescriptor) -> Result<[u8; 32], DomainError> {
        let fields = row.fields();
        let mode = match fields.program_modes {
            1 => ProgramMode::Public,
            2 => ProgramMode::Committed,
            _ => return Err(DomainError::Unknown("program modes")),
        };
        let set = u8::try_from(fields.parameter_set);
        let set = set.map_err(|_| DomainError::Unknown("parameter set"))?;
        let identity = Identity::new(fields.configuration, mode, set);
        let identity = identity.with_hash_suite(row.hash_suite());
        Ok(identity.id_for_domain(&domain(self.suffix())))
    }
}

/// The side of a cut that a boundary object belongs to. Word zero means no side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Outgoing,
    Incoming,
}

impl Side {
    pub const fn code(self) -> u64 {
        match self {
            Self::Outgoing => 1,
            Self::Incoming => 2,
        }
    }
}

/// The object that a private tree commits to. Word zero means no object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Object {
    Ram,
    State,
    Trace,
    Advice,
    Auxiliary,
    Certificate,
    Join,
    OpeningMask,
}

impl Object {
    pub const fn code(self) -> u64 {
        match self {
            Self::Ram => 1,
            Self::State => 2,
            Self::Trace => 3,
            Self::Advice => 4,
            Self::Auxiliary => 5,
            Self::Certificate => 6,
            Self::Join => 7,
            Self::OpeningMask => 8,
        }
    }
}

/// The object of a cut's boundary commitment and of its equality sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutObject {
    Ram,
    State,
}

impl CutObject {
    pub const fn object(self) -> Object {
        match self {
            Self::Ram => Object::Ram,
            Self::State => Object::State,
        }
    }
}
