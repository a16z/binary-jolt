//! The `memory` stage.
use binary_jolt_verifier::grinding::private_column_loss;
use jolt_field::F128;
use jolt_sumcheck::{grind_round, SumcheckError};
use jolt_transcript::{FieldTranscript, ProverTranscript};

pub mod advice;
#[rustfmt::skip]
pub mod read;
#[rustfmt::skip]
pub mod image;
#[rustfmt::skip]
pub mod value;
#[rustfmt::skip]
pub mod bytecode;

/// The nonce of a zero-knowledge proof's grind before a static face's or the advice
/// source's column point, and none for a clear proof.
pub fn column_nonces<T: FieldTranscript<F128> + ProverTranscript>(
    zk: bool,
    transcript: &mut T,
) -> Result<Vec<u64>, SumcheckError<F128>> {
    let mut nonces = Vec::new();
    if zk {
        grind_round::<F128, _>(private_column_loss(0), 0, &mut nonces, transcript)?;
    }
    Ok(nonces)
}
