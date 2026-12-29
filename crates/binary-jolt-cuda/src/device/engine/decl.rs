//! Compact batch member layout metadata ([`MemberSpec`], [`SummandKind`]).

use super::ffi::{MAX_DEGREE, WIRE_SLOTS};
use crate::device::schedule::ScheduleError;

const _: () = assert!(MAX_DEGREE < WIRE_SLOTS);

pub(crate) fn shape_error(op: &'static str) -> ScheduleError {
    ScheduleError::Unsupported { op_index: 0, op }
}

fn require(cond: bool, msg: &'static str) -> Result<(), ScheduleError> {
    if cond {
        Ok(())
    } else {
        Err(shape_error(msg))
    }
}

/// Codegen summand family matching `cuda/engine/round.cu::SummandKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SummandKind {
    SpartanOuter = 0,
    PairQuad = 1,
    PlainQuad = 2,
}

impl SummandKind {
    pub const fn cols(self) -> usize {
        match self {
            Self::SpartanOuter => 3,
            Self::PairQuad | Self::PlainQuad => 2,
        }
    }

    pub const fn degree(self) -> u8 {
        match self {
            Self::SpartanOuter | Self::PairQuad => 3,
            Self::PlainQuad => 2,
        }
    }

    pub const fn is_gruen(self) -> bool {
        matches!(self, Self::SpartanOuter | Self::PairQuad)
    }
}

/// Minimal per-member layout metadata not encoded in a transcript `Schedule`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberSpec {
    pub offset: usize,
    pub rounds: usize,
    pub gruen_start: usize,
    pub summand: Option<SummandKind>,
    pub initial_claim_known: bool,
    pub degrees: Vec<u8>,
}

impl MemberSpec {
    pub fn plain(offset: usize, rounds: usize) -> Self {
        Self {
            offset,
            rounds,
            gruen_start: rounds,
            summand: None,
            initial_claim_known: false,
            degrees: Vec::new(),
        }
    }

    pub fn plain_banked(offset: usize, rounds: usize, summand: SummandKind) -> Self {
        Self {
            summand: Some(summand),
            ..Self::plain(offset, rounds)
        }
    }

    pub fn gruen(
        offset: usize,
        rounds: usize,
        summand: SummandKind,
        initial_claim_known: bool,
    ) -> Self {
        Self {
            offset,
            rounds,
            gruen_start: 0,
            summand: Some(summand),
            initial_claim_known,
            degrees: Vec::new(),
        }
    }

    /// Consumer lane: `p2-migrate-outer-v2`.
    pub fn with_gruen_start(mut self, gruen_start: usize) -> Self {
        self.gruen_start = gruen_start;
        self
    }

    /// Consumer lane: `p2-migrate-outer-v2`.
    pub fn with_degrees(mut self, degrees: Vec<u8>) -> Self {
        self.degrees = degrees;
        self
    }

    pub const fn is_scalar(&self) -> bool {
        self.rounds == 0
    }

    pub const fn end(&self) -> usize {
        self.offset + self.rounds
    }

    pub const fn is_active(&self, batch_round: usize) -> bool {
        batch_round >= self.offset && batch_round < self.end()
    }

    pub const fn is_gruen_at(&self, local_round: usize) -> bool {
        local_round >= self.gruen_start && local_round < self.rounds
    }

    pub fn degree_at(&self, local_round: usize) -> Option<u8> {
        if local_round >= self.rounds {
            return None;
        }
        if !self.degrees.is_empty() {
            return self.degrees.get(local_round).copied();
        }
        if self.is_gruen_at(local_round) {
            self.summand.map(SummandKind::degree)
        } else {
            self.summand
                .filter(|s| !s.is_gruen())
                .map(SummandKind::degree)
        }
    }

    pub(crate) fn validate(&self, total_rounds: usize) -> Result<(), ScheduleError> {
        let end = self
            .offset
            .checked_add(self.rounds)
            .ok_or_else(|| shape_error("member round range overflows"))?;
        if self.is_scalar() {
            require(self.offset == total_rounds, "scalar offset != total_rounds")?;
            require(
                self.gruen_start == 0 && self.summand.is_none() && self.degrees.is_empty(),
                "scalar member cannot declare phases, summand, or degrees",
            )?;
            return Ok(());
        }
        require(end <= total_rounds, "member end exceeds batch round count")?;
        require(self.gruen_start <= self.rounds, "gruen_start > rounds")?;
        if self.gruen_start < self.rounds {
            require(
                self.summand.is_some_and(SummandKind::is_gruen),
                "Gruen rounds require a Gruen summand",
            )?;
        } else if let Some(s) = self.summand {
            require(!s.is_gruen(), "plain member cannot use a Gruen summand")?;
        }
        if !self.degrees.is_empty() {
            require(
                self.degrees.len() == self.rounds,
                "degree list length mismatch",
            )?;
            for (local, &d) in self.degrees.iter().enumerate() {
                require(
                    d > 0 && usize::from(d) <= MAX_DEGREE,
                    "degree out of bounds",
                )?;
                if self.is_gruen_at(local) {
                    require(
                        self.summand.is_some_and(|s| s.degree() == d),
                        "Gruen round degree does not match summand",
                    )?;
                } else if let Some(s) = self.summand.filter(|s| !s.is_gruen()) {
                    require(s.degree() == d, "plain banked degree mismatch")?;
                }
            }
        }
        Ok(())
    }
}
