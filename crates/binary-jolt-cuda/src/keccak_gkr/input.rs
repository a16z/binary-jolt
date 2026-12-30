//! Map a joint domain to two block-aligned prefixes without materializing the gap.

use binary_jolt_keccak::Shape;
use jolt_field::F128;

use super::cuda::CudaDriver;
use super::launch::Address;
use super::{Groups, KeccakGkrBackend, KeccakGkrError, KeccakGkrInputs, BLOCK, LANES};
use crate::device::DeviceTable;

type State = [u64; LANES];

pub(super) fn partition_counts(
    shape: Shape,
    short: Option<usize>,
    sponge: Option<usize>,
) -> Result<[usize; 2], KeccakGkrError> {
    match (short, sponge) {
        (Some(a), Some(b)) if shape.n() >= 2 * BLOCK => Ok([a, b]),
        (Some(n), None) | (None, Some(n)) => Ok(Groups::single(shape.n(), n)),
        _ => Err(KeccakGkrError::Partitions),
    }
}

pub(super) struct Lanes<'a> {
    pub shape: Shape,
    pub counts: [usize; 2],
    parts: [&'a [State]; 2],
}

impl<'a> Lanes<'a> {
    pub(super) fn new(inputs: KeccakGkrInputs<'a>) -> Result<Self, KeccakGkrError> {
        match inputs {
            KeccakGkrInputs::Permutations { shape, inputs } => Self::single(shape, inputs),
            KeccakGkrInputs::Partitions {
                shape,
                short,
                sponge,
            } => match (short, sponge) {
                (Some(a), Some(b)) => Ok(Self {
                    shape,
                    counts: partition_counts(shape, Some(a.len()), Some(b.len()))?,
                    parts: [a, b],
                }),
                (Some(inputs), None) | (None, Some(inputs)) => Self::single(shape, inputs),
                (None, None) => Err(KeccakGkrError::Partitions),
            },
        }
    }

    fn single(shape: Shape, inputs: &'a [State]) -> Result<Self, KeccakGkrError> {
        let counts = partition_counts(shape, Some(inputs.len()), None)?;
        let (a, b) = inputs.split_at(counts[0]);
        Ok(Self {
            shape,
            counts,
            parts: [a, b],
        })
    }

    pub(super) fn upload(
        &self,
        driver: &mut CudaDriver,
        mut dst: Address,
    ) -> Result<(), KeccakGkrError> {
        // Bound the driver's retained host copies even for multi-GiB uploads.
        const CHUNK: usize = 64 * BLOCK;
        let mut bytes = Vec::new();
        for (half, count) in self.counts.into_iter().enumerate() {
            for start in (0..count).step_by(CHUNK) {
                let n = (count - start).min(CHUNK);
                bytes.clear();
                bytes.extend(
                    self.parts[half][start..start + n]
                        .iter()
                        .flatten()
                        .flat_map(|w| w.to_le_bytes()),
                );
                driver.upload(dst + (start * size_of::<State>()) as u64, &bytes)?;
                driver.synchronize()?;
            }
            dst += (count.div_ceil(BLOCK) * BLOCK * size_of::<State>()) as u64;
        }
        Ok(())
    }
}

impl KeccakGkrBackend {
    /// Seed the joint table and open the final permutation lanes at the low routing point.
    pub(crate) fn shared(
        shape: Shape,
        inputs: &[&[State]],
        point: &[F128],
        arena: DeviceTable<u8>,
    ) -> Result<(Self, Vec<[F128; LANES]>), KeccakGkrError> {
        if !(1..=2).contains(&inputs.len())
            || point.len() != shape.n_log() - (inputs.len() - 1)
            || inputs.iter().any(|part| part.len() > 1 << point.len())
        {
            return Err(KeccakGkrError::Partitions);
        }
        let mut packed;
        let source = match inputs {
            [single] => KeccakGkrInputs::Permutations {
                shape,
                inputs: single,
            },
            [short, sponge] if shape.n() == BLOCK => {
                // Both 256-row corners share one transpose block.
                packed = short.to_vec();
                packed.resize(BLOCK / 2, [0; LANES]);
                packed.extend_from_slice(sponge);
                KeccakGkrInputs::Permutations {
                    shape,
                    inputs: &packed,
                }
            }
            [short, sponge] => KeccakGkrInputs::Partitions {
                shape,
                short: Some(short),
                sponge: Some(sponge),
            },
            _ => return Err(KeccakGkrError::Partitions),
        };
        let mut backend = Self::seed(CudaDriver::in_arena(arena), source, Some(point))?;
        let outputs = backend.download_field(
            backend.buffers.opening + size_of::<[F128; LANES]>() as u64,
            LANES * inputs.len(),
        )?;
        Ok((backend, outputs.as_chunks::<LANES>().0.to_vec()))
    }
}
