//! The batched target of the integer PIOP's masked body, which the prover's
//! pad block reads.

use binary_jolt_integer::ProofPrime;
use binary_jolt_verifier::bitz::front::FrontError;
use binary_jolt_verifier::bitz::leaves::query_tensor;
use binary_jolt_verifier::bitz::piop::{IntegerLayout, IntegerPads};
use binary_jolt_verifier::domain::{BatchedTarget, PrimeDomain, PrimeRecording};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::proof::stream::Stream;
use binary_jolt_verifier::transcript::SessionTranscript;

/// The [`BatchedTarget`] of the masked PIOP body `body` over `layout` and its
/// pads `shape`, which the verifier records on its replay from `transcript`,
/// the state before the body. The prover's pad block reads its weights.
pub fn batch<'q, T: SessionTranscript>(
    fq: &ProofPrime<'q>,
    (layout, shape): (&IntegerLayout, &IntegerPads),
    body: &[u8],
    transcript: &mut T,
) -> Result<BatchedTarget<'q>, BinaryJoltVerifierError> {
    let mut recording = PrimeRecording::new(*fq, shape)?;
    let mut stream = Stream::new(body, 0);
    let query = transcript.integer_query_stream(fq, layout, &mut stream, &mut recording)?;
    stream.finish()?;
    let tensor = query_tensor(fq, layout, &query).map_err(FrontError::from)?;
    let batched = recording.batched_target(&tensor.target);
    let rows = recording.finish()?;
    batched
        .filter(|_| rows.is_empty())
        .ok_or_else(|| FrontError::Shape.into())
}
