//! The integer PIOP's sent residues as values of a domain over its prime field,
//! and the recording domain of that phase (`specs/zk-bitz.md`, "Integer pads"):
//! the sent residue `v_hat_i` is the affine value `v_hat_i - P_i` of pad `i` in
//! send order, and each check is an affine row in the pads. The sends follow
//! the shape's events in order.

use crate::bitz::front::FrontError;
use crate::bitz::piop::{IntegerPads, PiopError, PiopSend};
use crate::error::BinaryJoltVerifierError;
use binary_jolt_integer::{ProofPrime, Residue};
use jolt_field::Ring;
use jolt_transcript::{ClaimDomain, ClearDomain};
use jolt_zk::masking::{AffineRow, PadIndex, ResidualVar};

/// The counterpart of [`StageDomain`](super::StageDomain) under the proof's
/// modulus: a sent residue is a value that the checks add, scale by public
/// residues and multiply through the domain.
pub trait PrimeDomain<'q>: ClaimDomain<Residue<'q>> {
    fn private(&mut self, wire: Residue<'q>) -> Self::Value;

    /// Preserve the PIOP's mismatch error for clear comparisons.
    fn error(
        error: Self::Error,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError;

    /// Names the sent vector that the next private reads decode.
    fn receive(&mut self, _send: PiopSend) {}

    /// The free cells `P_a` and `P_b` of a padded domain, whose PIOP checks
    /// its outer terminal by the prime-field residual after `u`.
    fn free_cells(&self) -> Option<[Self::Value; 2]> {
        None
    }

    /// The [`BatchedTarget`] of a bit query value, or none when the value is
    /// not public up to the pads.
    fn batched_target(&self, value: &Self::Value) -> Option<BatchedTarget<'q>>;

    fn sub(&self, x: &Self::Value, y: &Self::Value) -> Self::Value {
        self.add(x, &self.scale(y, -Residue::from_u64(1)))
    }
}

/// A bit query value `u_* - sum_i lambda_i P_i` as its public target `u_*`
/// and the weights `lambda_i` of the integer pads in send order
/// (`specs/zk-bitz.md`, "From prime-field checks to the exponent circuit").
/// A clear value has no pads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchedTarget<'q> {
    pub target: Residue<'q>,
    pub weights: Vec<Residue<'q>>,
}

impl<'q> PrimeDomain<'q> for ClearDomain {
    fn private(&mut self, wire: Residue<'q>) -> Residue<'q> {
        wire
    }

    fn batched_target(&self, value: &Residue<'q>) -> Option<BatchedTarget<'q>> {
        Some(BatchedTarget {
            target: *value,
            weights: Vec::new(),
        })
    }

    fn error(
        _: Self::Error,
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError {
        mismatch()
    }

    fn sub(&self, x: &Residue<'q>, y: &Residue<'q>) -> Residue<'q> {
        *x - *y
    }
}

/// Work over the prime-field domain that a stage domain pairs with.
pub trait PrimeWork<'q> {
    type Output;

    /// The proof's prime and the integer pads of a zero-knowledge schedule.
    fn pads(&self) -> (ProofPrime<'q>, Option<&IntegerPads>);

    fn run<P: PrimeDomain<'q>>(
        self,
        prime: &mut P,
    ) -> Result<Self::Output, BinaryJoltVerifierError>;
}

/// Why a prime-field phase does not record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PrimeError {
    #[error("the prime-field phase of a ZK proof takes no hidden product")]
    Product,
    #[error(transparent)]
    Pads(#[from] PiopError),
    #[error("send {0} of the prime-field phase is not the shape's next event")]
    Order(usize),
    #[error("send {0} of the prime-field phase reads other than its planned lanes")]
    Width(usize),
}

/// Runs `work` over the [`PrimeRecording`] of its schedule's pads, the prime-field phase of a
/// stage domain that hides values. Every check of the phase batches into the bit query, so it
/// records no row (`specs/zk-bitz.md`, "From prime-field checks to the exponent circuit").
pub(super) fn record<'q, W: PrimeWork<'q>>(work: W) -> Result<W::Output, BinaryJoltVerifierError> {
    let (fq, pads) = work.pads();
    let mut recording = PrimeRecording::new(fq, pads.ok_or(FrontError::Shape)?)?;
    let output = work.run(&mut recording)?;
    let rows = recording.finish()?;
    rows.is_empty()
        .then_some(output)
        .ok_or_else(|| FrontError::Shape.into())
}

impl From<PrimeError> for BinaryJoltVerifierError {
    fn from(error: PrimeError) -> Self {
        match error {
            PrimeError::Pads(error) => FrontError::Piop(error),
            PrimeError::Product | PrimeError::Order(_) | PrimeError::Width(_) => FrontError::Shape,
        }
        .into()
    }
}

/// The rows of one prime-field phase over the pads of an [`IntegerPads`].
pub struct PrimeRecording<'q> {
    fq: ProofPrime<'q>,
    free: [usize; 2],
    events: Vec<(PiopSend, usize)>,
    received: usize,
    /// The private reads left to the last received event.
    left: usize,
    next: usize,
    fault: Option<PrimeError>,
    rows: Vec<AffineRow<Residue<'q>>>,
}

impl<'q> PrimeRecording<'q> {
    /// Fails unless the pads fit `fq`'s modulus.
    pub fn new(fq: ProofPrime<'q>, pads: &IntegerPads) -> Result<Self, PrimeError> {
        pads.check_modulus(&fq)?;
        Ok(Self {
            fq,
            free: pads.free_cells(),
            events: pads.events().collect(),
            received: 0,
            left: 0,
            next: 0,
            fault: None,
            rows: Vec::new(),
        })
    }

    /// The recorded rows, once the proof has sent every event of the shape in
    /// order with its planned reads.
    pub fn finish(self) -> Result<Vec<AffineRow<Residue<'q>>>, PrimeError> {
        if let Some(fault) = self.fault {
            return Err(fault);
        }
        if self.left != 0 {
            return Err(PrimeError::Width(self.received.saturating_sub(1)));
        }
        if self.received != self.events.len() {
            return Err(PrimeError::Order(self.received));
        }
        Ok(self.rows)
    }

    fn fail(&mut self, fault: PrimeError) {
        self.fault = self.fault.or(Some(fault));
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
    /// The endpoint's two lanes are the free cells, so it takes no private
    /// read.
    fn receive(&mut self, send: PiopSend) {
        if self.left != 0 {
            self.fail(PrimeError::Width(self.received.saturating_sub(1)));
        }
        let planned = self.events.get(self.received).copied();
        if let Some((_, lanes)) = planned.filter(|&(event, _)| event == send) {
            self.left = if send == PiopSend::Endpoint { 0 } else { lanes };
        } else {
            self.fail(PrimeError::Order(self.received));
        }
        self.received += 1;
    }

    fn private(&mut self, wire: Residue<'q>) -> Self::Value {
        if let Some(left) = self.left.checked_sub(1) {
            self.left = left;
        } else {
            self.fail(PrimeError::Width(self.received.saturating_sub(1)));
        }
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

    /// The constant is `u_*`, and `lambda_i` is minus the coefficient of
    /// pad i; any other variable leaves the value hidden.
    fn batched_target(&self, value: &Self::Value) -> Option<BatchedTarget<'q>> {
        let mut weights = vec![self.fq.zero(); self.free[1] + 1];
        for &(variable, coefficient) in &value.terms {
            let ResidualVar::Pad(PadIndex(pad)) = variable else {
                return None;
            };
            let weight = weights.get_mut(pad)?;
            *weight = self.fq.sub(*weight, coefficient);
        }
        Some(BatchedTarget {
            target: value.constant,
            weights,
        })
    }

    fn free_cells(&self) -> Option<[Self::Value; 2]> {
        Some(
            self.free
                .map(|pad| AffineRow::variable(ResidualVar::Pad(PadIndex(pad)))),
        )
    }
}
