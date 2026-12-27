//! The recording domain of the integer PIOP over its prime field
//! (`specs/zk-bitz.md`, "Integer pads"): the sent residue `v_hat_i` is the
//! affine value `v_hat_i - P_i` of pad `i` in send order, and each check is
//! an affine row in the pads.

use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_verifier::bitz::piop::IntegerPads;
use binary_jolt_verifier::domain::PrimeDomain;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::ClaimDomain;
use binary_jolt_zk_common::{AffineRow, PadIndex, ResidualVar};

/// Why a prime-field phase does not record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PrimeError {
    #[error("the prime-field phase of a ZK proof takes no hidden product")]
    Product,
    #[error("the proof reads {read} padded residues where the shape has {planned}")]
    Sends { read: usize, planned: usize },
}

/// The rows of one prime-field phase over the pads of an [`IntegerPads`].
pub struct PrimeRecording<'q> {
    fq: ProofPrime<'q>,
    free: [usize; 2],
    next: usize,
    rows: Vec<AffineRow<Residue<'q>>>,
}

impl<'q> PrimeRecording<'q> {
    pub fn new(fq: ProofPrime<'q>, pads: &IntegerPads) -> Self {
        Self {
            fq,
            free: pads.free_cells(),
            next: 0,
            rows: Vec::new(),
        }
    }

    /// The recorded rows, once the sends have read every pad before the free
    /// cells.
    pub fn finish(self) -> Result<Vec<AffineRow<Residue<'q>>>, PrimeError> {
        let [planned, _] = self.free;
        if self.next == planned {
            Ok(self.rows)
        } else {
            Err(PrimeError::Sends {
                read: self.next,
                planned,
            })
        }
    }
}

impl<'q> ClaimDomain<Residue<'q>> for PrimeRecording<'q> {
    type Value = AffineRow<Residue<'q>>;
    type Error = PrimeError;

    fn constant(&self, value: Residue<'q>) -> Self::Value {
        AffineRow::constant(value)
    }

    fn add(&self, lhs: &Self::Value, rhs: &Self::Value) -> Self::Value {
        lhs.add_scaled(rhs, self.fq.one())
    }

    fn scale(&self, value: &Self::Value, scale: Residue<'q>) -> Self::Value {
        value.scale(scale)
    }

    fn define_auxiliary(&mut self, _: Self::Value) -> Result<Self::Value, PrimeError> {
        Err(PrimeError::Product)
    }

    fn product(&mut self, _: Self::Value, _: Self::Value) -> Result<Self::Value, PrimeError> {
        Err(PrimeError::Product)
    }

    fn products_into(
        &mut self,
        _: (Self::Value, Self::Value),
        _: Vec<(Self::Value, Self::Value)>,
        _: Self::Value,
    ) -> Result<(), PrimeError> {
        Err(PrimeError::Product)
    }

    fn check_zero(&mut self, row: Self::Value) -> Result<(), PrimeError> {
        self.rows.push(row);
        Ok(())
    }
}

impl<'q> PrimeDomain<'q> for PrimeRecording<'q> {
    fn private(&mut self, wire: Residue<'q>) -> Self::Value {
        let pad = PadIndex(self.next);
        self.next += 1;
        AffineRow::masked(wire, pad)
    }

    fn error(
        _: PrimeError,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError {
        mismatch()
    }

    fn free_cells(&self) -> Option<[Self::Value; 2]> {
        Some(
            self.free
                .map(|pad| AffineRow::variable(ResidualVar::Pad(PadIndex(pad)))),
        )
    }
}
