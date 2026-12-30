use super::{PlannedChunk, Replay, SEGMENTS_PER_TASK};

impl PlannedChunk {
    /// Row and per-domain record destinations in this chunk's buffers.
    pub fn fragment_offsets(&self) -> impl Iterator<Item = (usize, Vec<u64>)> + '_ {
        let stride = self.cut.record_counts.len();

        let segments = match &self.replay {
            Replay::Segments(data) => Some(data),
            Replay::Started(_) => None,
        };
        segments.into_iter().flat_map(move |replay| {
            let mut running = vec![0_u64; stride];
            replay
                .fragments
                .iter()
                .enumerate()
                .map(move |(i, fragment)| {
                    if i.is_multiple_of(SEGMENTS_PER_TASK) {
                        let task = i / SEGMENTS_PER_TASK;
                        running.copy_from_slice(
                            &replay.fragment_record_offsets[task * stride..(task + 1) * stride],
                        );
                    }
                    let current = running.clone();
                    if fragment.split.is_none() {
                        let data = fragment.data.as_deref().unwrap_or(&replay.data);
                        let start = (fragment.entry as usize).saturating_mul(stride);
                        if let Some(added) = data.record_counts.get(start..start + stride) {
                            for (dst, &delta) in running.iter_mut().zip(added) {
                                *dst += delta;
                            }
                        }
                    }
                    (fragment.output_offset, current)
                })
        })
    }
}
