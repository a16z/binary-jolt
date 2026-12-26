//! The integer PIOP's sent residues as values of a domain over its prime field.

use super::Read;
use crate::bitz::piop::PiopSend;
use crate::error::BinaryJoltVerifierError;
use binary_jolt_integer::Residue;
use jolt_field::Ring;
use jolt_transcript::{ClaimDomain, ClearDomain};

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

    fn sub(&self, x: &Self::Value, y: &Self::Value) -> Self::Value {
        self.add(x, &self.scale(y, -Residue::from_u64(1)))
    }

    /// The sent residue `wire`, read as `value`, where the clear exponent
    /// circuit consumes it: the one crossing out of this domain.
    fn reveal(
        &mut self,
        check: &'static str,
        value: Self::Value,
        wire: Residue<'q>,
    ) -> Read<Residue<'q>>;
}

impl<'q> PrimeDomain<'q> for ClearDomain {
    fn private(&mut self, wire: Residue<'q>) -> Residue<'q> {
        wire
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

    fn reveal(&mut self, _: &'static str, value: Residue<'q>, _: Residue<'q>) -> Read<Residue<'q>> {
        Ok(value)
    }
}

/// Work over the prime-field domain that a stage domain pairs with.
pub trait PrimeWork {
    type Output;

    fn run<P: for<'q> PrimeDomain<'q>>(self, prime: &mut P) -> Self::Output;
}
