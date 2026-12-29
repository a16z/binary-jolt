//! The explicit candidate lists of the generators. A generation sees only the sets of its
//! list, so a set registered later cannot change a table generated from an older list.

use binary_jolt_verifier::continuation::Role as Chunk;
use binary_jolt_verifier::whir::params::{ParameterSet, SetRole};
use thiserror::Error;

/// The clear parameter sets, in id order: trace sets 1 to 6 and auxiliary sets 7 to 10.
pub const LEGACY_IDS: [u8; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
/// The zero-knowledge trace set of single proofs (S7, Identifiers and ownership): one
/// native private source on the first trace set's rate and shrink `(1, 2)`. The verifier's
/// clear registry does not hold it.
pub const ZK_TRACE_SET: u8 = 128;
/// The zero-knowledge set of flat chunks with state tables, whose private trace rows share
/// the trace set's rate and shrink.
pub const ZK_CHUNK_SET: u8 = 130;

/// The chunk roles with private trace rows, each on the set that [`private_set`] names:
/// Single, and First until the Middle and Last fronts exist.
pub const ZK_ROLES: [Chunk; 2] = [Chunk::Single, Chunk::First];

/// The set whose component a private trace row of `role` names.
pub fn private_set(role: Chunk) -> u8 {
    match role {
        Chunk::Single => ZK_TRACE_SET,
        Chunk::First | Chunk::Middle | Chunk::Last => ZK_CHUNK_SET,
    }
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CandidatesError {
    #[error("parameter set {0} is not registered")]
    Unregistered(u8),
    #[error("parameter set {0} does not follow a smaller id")]
    Order(u8),
}

/// The parameter sets one generation may use: clear sets in strictly ascending id order,
/// or the zero-knowledge sets of [`ZK_ROLES`] alone, never both. Generation, selection,
/// certification and rendering read the same list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidates {
    sets: Vec<ParameterSet>,
    zk: bool,
}

impl Candidates {
    pub fn new(ids: &[u8]) -> Result<Self, CandidatesError> {
        let mut sets: Vec<ParameterSet> = Vec::with_capacity(ids.len());
        for &id in ids {
            let set = ParameterSet::new(id).map_err(|_| CandidatesError::Unregistered(id))?;
            if sets.last().is_some_and(|last| last.id() >= id) {
                return Err(CandidatesError::Order(id));
            }
            sets.push(set);
        }
        Ok(Self { sets, zk: false })
    }

    /// The zero-knowledge list: the sets of [`ZK_ROLES`] and no clear set.
    pub fn zk() -> Self {
        Self {
            sets: Vec::new(),
            zk: true,
        }
    }

    /// The zero-knowledge sets of this list, one per role of [`ZK_ROLES`].
    pub fn zk_sets(&self) -> Option<[u8; 2]> {
        self.zk.then(|| ZK_ROLES.map(private_set))
    }

    /// The clear generators' list, [`LEGACY_IDS`].
    #[expect(clippy::expect_used, reason = "the verifier registers every legacy id")]
    pub fn legacy() -> Self {
        Self::new(&LEGACY_IDS).expect("legacy sets are registered in id order")
    }

    /// Every candidate, trace and auxiliary.
    pub fn sets(&self) -> &[ParameterSet] {
        &self.sets
    }

    /// The [`SetRole::Trace`] candidates: the configured sets, sources and join tails of the
    /// committed selection.
    pub fn trace(&self) -> Vec<ParameterSet> {
        self.sets
            .iter()
            .copied()
            .filter(|set| set.role() == SetRole::Trace)
            .collect()
    }
}
