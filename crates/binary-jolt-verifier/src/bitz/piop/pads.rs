//! The integer pads of a ZK proof (`specs/zk-bitz.md`, "Integer pads"): one
//! pad per padded residue of the prime-field phase in send order, then the
//! residual's two free cells.

use std::num::NonZeroU32;

use super::layout::IntegerLayout;
use super::residual::RESIDUAL_ROUNDS;

/// Pad bits above `b = 128 - r_max`.
const PAD_MARGIN: u32 = 136;

/// The padded events and pad width `b + 136` of one integer layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerPads {
    outer_rounds: usize,
    equation_slots: usize,
    inner_rounds: usize,
    width: NonZeroU32,
}

impl IntegerPads {
    /// The pads of `layout` under a schedule whose largest row exponent,
    /// including the pad reduction and the merged terminal, is `r_max`.
    /// `None` unless `r_max < 128`.
    pub fn new(layout: &IntegerLayout, r_max: u8) -> Option<Self> {
        let b = 128u32.checked_sub(r_max.into()).filter(|&b| b > 0)?;
        Some(Self {
            outer_rounds: layout.log_slots(),
            equation_slots: layout.equation_slots(),
            inner_rounds: layout.log_bits(),
            width: NonZeroU32::new(b + PAD_MARGIN)?,
        })
    }

    /// The lanes of each padded event in send order: the outer pairs, the
    /// triples, the inner pairs, `u`, the residual pairs, and last the
    /// endpoint event, whose two pads are the free cells `P_a` and `P_b`.
    pub fn events(&self) -> impl Iterator<Item = usize> {
        let pairs = |rounds| std::iter::repeat_n(2, rounds);
        pairs(self.outer_rounds)
            .chain([3 * self.equation_slots])
            .chain(pairs(self.inner_rounds))
            .chain([1])
            .chain(pairs(RESIDUAL_ROUNDS))
            .chain([2])
    }

    /// `L`, the pads of all events.
    pub fn residues(&self) -> usize {
        self.events().sum()
    }

    /// The pad indices of `P_a` and `P_b`.
    pub fn free_cells(&self) -> [usize; 2] {
        let residues = self.residues();
        [residues - 2, residues - 1]
    }

    /// `b + 136`: each pad is uniform below `2^(b+136)`.
    pub fn width(&self) -> NonZeroU32 {
        self.width
    }

    /// `J_bits = L(b+136)`, bit `j` of pad `i` at `i(b+136) + j`. A proof
    /// without arithmetic has no integer pads.
    pub fn bits(&self) -> u64 {
        self.residues() as u64 * u64::from(self.width.get())
    }
}
