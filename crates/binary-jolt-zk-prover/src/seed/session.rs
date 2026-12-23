//! Scoped handles over the seed streams. A session numbers the roots it
//! creates and admits each event once; a tree level and an event fix every
//! selector word except the slot.

use super::{StreamError, Streams, Words};
use binary_jolt_zk_common::{Object, Role, Side, Stream};
use jolt_field::{Ring, F128};
use std::num::NonZeroU32;
use std::ops::Range;

/// The random packing cells `t_1..t_127, r_b` and the derived `b_b = r_b²`.
pub const BRIDGE_CELLS: usize = 129;

/// The expanded event number of a send: its position on the session's merged
/// stage tape, counting skips and local boundary events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct EventOrdinal(u64);

impl EventOrdinal {
    pub const fn new(event: u64) -> Self {
        Self(event)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The number of a new root within the session that creates it. Only
/// [`Session`] hands these out, one per new root.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CommitmentOrdinal(u64);

impl CommitmentOrdinal {
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One session of the proof: its role, its index and, for a boundary
/// session, the side and object it commits.
pub struct Session<'a> {
    streams: &'a Streams,
    role: Role,
    words: Words,
    roots: u64,
    last_event: Option<u64>,
}

impl<'a> Session<'a> {
    pub(super) fn new(streams: &'a Streams, words: Words, role: Role) -> Self {
        Self {
            streams,
            role,
            words,
            roots: 0,
            last_event: None,
        }
    }

    /// The public nonce that starts this session's instance.
    pub fn proof_nonce(&self) -> [u8; 16] {
        let mut nonce = [0; 16];
        self.streams
            .fill(Stream::ProofNonce, &self.words, &mut nonce);
        nonce
    }

    /// The residual mask cells `cells` of an execution session, in S2's local order.
    pub fn binary_mask(&self, cells: Range<u64>) -> Vec<F128> {
        self.streams.fields(Stream::BinaryMask, self.words, cells)
    }

    pub fn cover_a(&self, cells: Range<u64>) -> Vec<F128> {
        self.streams.fields(Stream::CoverA, self.words, cells)
    }

    pub fn cover_b(&self, cells: Range<u64>) -> Vec<F128> {
        self.streams.fields(Stream::CoverB, self.words, cells)
    }

    pub fn target_pad(&self, cells: Range<u64>) -> Vec<F128> {
        self.streams.fields(Stream::TargetPad, self.words, cells)
    }

    /// The send at `event`. Events must arrive in increasing order, so no
    /// two sends of a session share a tuple.
    pub fn event(&mut self, event: EventOrdinal) -> Result<Event<'a>, StreamError> {
        if self.role == Role::CutEquality {
            return Err(StreamError::EqualityNeedsObject);
        }
        self.admit(event)?;
        Ok(self.send_event(event, Words::default()))
    }

    /// The cut equality send at `event` for the given side and object.
    pub fn equality_event(
        &mut self,
        event: EventOrdinal,
        side: Side,
        object: Object,
    ) -> Result<Event<'a>, StreamError> {
        if self.role != Role::CutEquality {
            return Err(StreamError::EqualityOnly);
        }
        self.admit(event)?;
        let owner = Words {
            side: side.code(),
            object: object.code(),
            ..Words::default()
        };
        Ok(self.send_event(event, owner))
    }

    /// The first level of a new standalone tree over `object`. A boundary
    /// session passes the object it commits.
    pub fn standalone(&mut self, object: Object) -> TreeLevel<'a> {
        let words = Words {
            object: object.code(),
            ..self.words
        };
        self.root(words, 0)
    }

    /// The level that a transition in this session creates from `previous`,
    /// keeping its side and object.
    pub fn transition(&mut self, previous: &TreeLevel<'_>) -> TreeLevel<'a> {
        let words = Words {
            side: previous.words.side,
            object: previous.words.object,
            ..self.words
        };
        self.root(words, previous.words.level + 1)
    }

    /// The level that a synchronized join in this session creates from
    /// sources at the level of `previous`.
    pub fn join(&mut self, previous: &TreeLevel<'_>) -> TreeLevel<'a> {
        let words = Words {
            side: 0,
            object: Object::Join.code(),
            ..self.words
        };
        self.root(words, previous.words.level + 1)
    }

    fn admit(&mut self, event: EventOrdinal) -> Result<(), StreamError> {
        if let Some(previous) = self.last_event.filter(|&previous| event.0 <= previous) {
            return Err(StreamError::EventOrder {
                event: event.0,
                previous,
            });
        }
        self.last_event = Some(event.0);
        Ok(())
    }

    fn send_event(&self, event: EventOrdinal, owner: Words) -> Event<'a> {
        let words = Words {
            role: self.words.role,
            index: self.words.index,
            event: event.0,
            ..owner
        };
        Event {
            streams: self.streams,
            words,
        }
    }

    fn root(&mut self, words: Words, level: u64) -> TreeLevel<'a> {
        let commitment = self.roots;
        self.roots += 1;
        TreeLevel {
            streams: self.streams,
            role: self.role,
            words: Words {
                level,
                event: commitment,
                lane: 0,
                slot: 0,
                ..words
            },
        }
    }
}

/// One send event. Drawing its vector consumes it.
pub struct Event<'a> {
    streams: &'a Streams,
    words: Words,
}

impl Event<'_> {
    /// The pads of a binary send of `width` fields, one per vector element.
    pub fn binary_send(self, width: usize) -> Vec<F128> {
        self.streams
            .fields(Stream::BinarySend, self.words, 0..width as u64)
    }

    /// The pads of an intermediate block of `width` fields.
    pub fn intermediate(self, width: usize) -> Vec<F128> {
        self.streams
            .fields(Stream::Intermediate, self.words, 0..width as u64)
    }

    /// The integer pads of a prime send of `lanes` residues, each `width`
    /// bits, low bits first.
    pub fn integer_pads(self, width: NonZeroU32, lanes: usize) -> Vec<Vec<u8>> {
        (0..lanes as u64)
            .map(|slot| {
                let words = Words { slot, ..self.words };
                self.streams.bits(Stream::IntegerPad, words, width.get())
            })
            .collect()
    }
}

/// One level of a private tree: the root that a session creates, with its
/// role, index, side, object, level and commitment ordinal fixed.
pub struct TreeLevel<'a> {
    streams: &'a Streams,
    role: Role,
    words: Words,
}

impl TreeLevel<'_> {
    pub fn commitment(&self) -> CommitmentOrdinal {
        CommitmentOrdinal(self.words.event)
    }

    pub fn level(&self) -> u64 {
        self.words.level
    }

    /// The ordinary mask cells of `lane`, by row within its mask block.
    pub fn opening_mask(&self, lane: u64, rows: Range<u64>) -> Vec<F128> {
        self.lane_fields(Stream::OpeningMask, lane, rows)
    }

    /// The second boundary mask cells of `lane`, which cut equality consumes.
    pub fn boundary_mask_cut(&self, lane: u64, rows: Range<u64>) -> Result<Vec<F128>, StreamError> {
        if self.role != Role::Boundary {
            return Err(StreamError::NotBoundary);
        }
        Ok(self.lane_fields(Stream::BoundaryMaskCut, lane, rows))
    }

    /// The seed cells of `lane`, including rounding, by row within its seed block.
    pub fn lane_seed(&self, lane: u64, rows: Range<u64>) -> Vec<F128> {
        self.lane_fields(Stream::LaneSeed, lane, rows)
    }

    /// The sample pads, indexed across the whole level.
    pub fn sample_mask(&self, pads: Range<u64>) -> Vec<F128> {
        self.lane_fields(Stream::SampleMask, 0, pads)
    }

    /// The coefficients of the last tree's independent mask vector `m_star`.
    pub fn base_mask(&self, coefficients: Range<u64>) -> Vec<F128> {
        self.lane_fields(Stream::BaseMask, 0, coefficients)
    }

    /// The bridge cells `t_1..t_127, r_b, b_b` of a trace or certificate tree.
    /// Slots 0 to 127 are drawn; `b_b` is derived, never drawn.
    pub fn bridge(&self) -> [F128; BRIDGE_CELLS] {
        let mut cells = [F128::from_raw(0); BRIDGE_CELLS];
        let (drawn, derived) = cells.split_at_mut(BRIDGE_CELLS - 1);
        for (slot, cell) in (0..).zip(drawn.iter_mut()) {
            *cell = self
                .streams
                .field(Stream::Bridge, Words { slot, ..self.words });
        }
        if let (Some(r_b), Some(b_b)) = (drawn.last(), derived.first_mut()) {
            *b_b = r_b.square();
        }
        cells
    }

    fn lane_fields(&self, stream: Stream, lane: u64, slots: Range<u64>) -> Vec<F128> {
        self.streams
            .fields(stream, Words { lane, ..self.words }, slots)
    }
}
