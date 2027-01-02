//! The static key of a WHIR program key: a clear commitment on backend 1, or
//! the slot of a hiding key on [`HIDING_BACKEND`] (`specs/zk-formats.md`, S7).

use super::params::{ParameterSet, Schedule};
use super::wire::WhirCommitment;
use crate::admission::descriptor::HIDING_BACKEND;
use crate::commitment::{ByteSink, StaticGeometry, StaticWire};

/// The marker byte of a private commitment frame and of a hiding key's slot.
pub const COMMITMENT_MARKER: u8 = 0xff;

/// The static key of the row's backend, which selects its grammar and its
/// static commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WhirStaticKey {
    Clear(WhirCommitment),
    Hiding(StaticSlot),
}

impl WhirStaticKey {
    pub fn root(&self) -> &[u8; 32] {
        match self {
            Self::Clear(key) => &key.root,
            Self::Hiding(slot) => &slot.root,
        }
    }
}

impl From<WhirCommitment> for WhirStaticKey {
    fn from(key: WhirCommitment) -> Self {
        Self::Clear(key)
    }
}

/// A hiding key's static slot `byte(convention) || ff || byte(set) || root`.
/// A freshly committed slot has no convention until its key takes the row's.
/// The static table has no commit samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticSlot {
    pub convention: Option<u8>,
    pub root: [u8; 32],
}

impl StaticSlot {
    /// The static component's set: the Single set, the only one version 1 admits.
    pub const SET: u8 = 128;

    pub fn commitment(&self) -> WhirCommitment {
        WhirCommitment {
            parameters: ParameterSet::UNPREFIXED,
            root: self.root,
            samples: Vec::new(),
        }
    }
}

impl StaticWire for WhirStaticKey {
    fn write(&self, out: &mut impl ByteSink) {
        match self {
            Self::Clear(key) => key.write_canonical(out),
            Self::Hiding(slot) => {
                out.append(&[
                    slot.convention.unwrap_or_default(),
                    COMMITMENT_MARKER,
                    StaticSlot::SET,
                ]);
                out.append(&slot.root);
            }
        }
    }

    fn read(bytes: &[u8], geometry: StaticGeometry, backend: u16) -> Option<Self> {
        match (backend, bytes) {
            (1, _) => {
                let schedule = Schedule::static_table(geometry).ok()?;
                WhirCommitment::decode(bytes, &schedule, ParameterSet::UNPREFIXED).map(Self::Clear)
            }
            (HIDING_BACKEND, [convention, COMMITMENT_MARKER, StaticSlot::SET, root @ ..]) => {
                let (convention, root) = (Some(*convention), root.try_into().ok()?);
                Some(Self::Hiding(StaticSlot { convention, root }))
            }
            _ => None,
        }
    }

    fn admits(&mut self, backend: u16, c: u8) -> bool {
        match self {
            Self::Clear(_) => backend == 1,
            Self::Hiding(slot) => {
                backend == HIDING_BACKEND && *slot.convention.get_or_insert(c) == c
            }
        }
    }
}
