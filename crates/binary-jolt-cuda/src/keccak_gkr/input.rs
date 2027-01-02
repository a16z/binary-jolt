//! Map a joint domain to two block-aligned prefixes without materializing the gap.

use binary_jolt_keccak::Shape;
use jolt_field::F128;

use super::cuda::CudaDriver;
use super::{Groups, KeccakGkrBackend, KeccakGkrError, BLOCK, LANES};
use crate::device::{bytes_of, DeviceTable};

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
    fn single(shape: Shape, inputs: &'a [State]) -> Result<Self, KeccakGkrError> {
        let counts = partition_counts(shape, Some(inputs.len()), None)?;
        let (a, b) = inputs.split_at(counts[0]);
        Ok(Self {
            shape,
            counts,
            parts: [a, b],
        })
    }

    fn pair(shape: Shape, short: &'a [State], sponge: &'a [State]) -> Result<Self, KeccakGkrError> {
        Ok(Self {
            shape,
            counts: partition_counts(shape, Some(short.len()), Some(sponge.len()))?,
            parts: [short, sponge],
        })
    }

    pub(super) fn upload(
        &self,
        arena: &DeviceTable<u8>,
        mut offset: usize,
    ) -> Result<(), KeccakGkrError> {
        const _: () = assert!(cfg!(target_endian = "little"));
        // The context owns the pinned staging until DMA completes and orders
        // the witness kernel after both transfers, including copy-stream writes.
        for part in self.parts {
            if !part.is_empty() {
                arena
                    .ctx
                    .write_host_at(arena, offset, bytes_of(part.as_flattened()))?;
                offset += part.len().next_multiple_of(BLOCK) * size_of::<State>();
            }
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
        let lanes = match inputs {
            [single] => Lanes::single(shape, single)?,
            [short, sponge] if shape.n() == BLOCK => {
                // Both 256-row corners share one transpose block.
                packed = short.to_vec();
                packed.resize(BLOCK / 2, [0; LANES]);
                packed.extend_from_slice(sponge);
                Lanes::single(shape, &packed)?
            }
            [short, sponge] => Lanes::pair(shape, short, sponge)?,
            _ => return Err(KeccakGkrError::Partitions),
        };
        let mut backend = Self::seed(CudaDriver::in_arena(arena), lanes, point)?;
        let _read = tracing::info_span!("cuda.keccak.witness.opening").entered();
        let outputs = backend.download_field(
            backend.buffers.opening + size_of::<[F128; LANES]>() as u64,
            LANES * inputs.len(),
        )?;
        Ok((backend, outputs.as_chunks::<LANES>().0.to_vec()))
    }
}
