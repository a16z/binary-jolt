use std::time::{Duration, Instant};

use super::{PlannedChunk, SEGMENTS_PER_TASK};

impl PlannedChunk {
    /// Row and per-domain record destinations in this chunk's buffers.
    pub fn fragment_offsets(&self) -> impl Iterator<Item = (usize, Vec<u64>)> + '_ {
        let stride = self.cut.record_counts.len();
        let mut running = vec![0_u64; stride];
        self.fragments.iter().enumerate().map(move |(i, fragment)| {
            if i.is_multiple_of(SEGMENTS_PER_TASK) {
                let task = i / SEGMENTS_PER_TASK;
                running.copy_from_slice(
                    &self.fragment_record_offsets[task * stride..(task + 1) * stride],
                );
            }
            let current = running.clone();
            if fragment.split.is_none() {
                let data = fragment.data.as_deref().unwrap_or(&self.data);
                let start = (fragment.entry as usize).saturating_mul(stride);
                if let Some(added) = data.record_counts.get(start..start + stride) {
                    for (dst, &delta) in running.iter_mut().zip(added) {
                        *dst += delta;
                    }
                }
            }
            (fragment.output_offset, current)
        })
    }
}

use super::{
    chunk_role, BitsCommitmentProver, ChunkingError, CutChunk, DeferredSegment, DrainStatus,
    HaltSuccessor, PlannedCut, Scout, ScoutCutter, ScoutProbePool, Segment, SCOUT_BATCH_SIZE,
    SEGMENT_ROWS,
};

impl CutChunk {
    pub fn matches_recording(&self, recording: &PlannedChunk) -> bool {
        let other = &recording.cut;
        self.index == other.index
            && self.admitted_rows() == other.admitted_rows()
            && self.is_terminal() == other.is_terminal()
            && self.log_K_ram() == other.log_K_ram()
            && self.record_counts == other.record_counts
            && self.census == other.census
            && self.sizing.as_ref().and_then(|s| s.declared.as_ref())
                == recording.declared_profile()
    }
}

impl<S: BitsCommitmentProver> ScoutCutter<'_, S> {
    pub fn initial_image(&self) -> &[(u64, u64)] {
        &self.initial_ram
    }

    /// Measurement restricted to whole-segment cuts. A refusal or unresolved
    /// probe invalidates the run, including any speculative recordings.
    pub fn count_aligned(
        mut self,
        scout: &mut Scout,
        pieces: usize,
        mut checkpoint: impl FnMut(&Scout, usize, usize),
        mut publish: impl FnMut(PlannedCut, CutChunk),
    ) -> Result<Duration, ChunkingError> {
        let mut native = Duration::ZERO;
        let width = self.record_domains()?.count();
        if !self.cutter.can_defer_joint_checks() || pieces == 0 {
            return Err(ChunkingError::Dimension);
        }
        let mut pool = ScoutProbePool::new::<S>(
            self.cutter.preprocessing.verifier(),
            &scout.expander(),
            self.cutter.preprocessing.shared_bytecode(),
            &self.cutter.statement.device.memory_layout,
            #[cfg(test)]
            None,
        )
        .ok_or(ChunkingError::Dimension)?;
        let mut batch = vec![Segment::default(); SCOUT_BATCH_SIZE];
        loop {
            let limit = self.cutter.row_limit();
            let stride = limit / pieces;
            if stride == 0 || !stride.is_multiple_of(SEGMENT_ROWS) || stride * pieces != limit {
                return Err(ChunkingError::Dimension);
            }
            let mut terminal = false;
            while self.cutter.row_count() < limit {
                let row = self.cutter.row_count();
                if row.is_multiple_of(stride) {
                    checkpoint(scout, self.cutter.index, row / stride);
                }
                let cap = ((stride - row % stride) / SEGMENT_ROWS).min(SCOUT_BATCH_SIZE);
                scout.clear_data();
                let before = Instant::now();
                let (produced, _) = scout.next_segments_into(&mut batch[..cap])?;
                native += before.elapsed();
                if scout.pending_refusal().is_some()
                    || !scout.data().ports.is_empty()
                    || !scout.data().post_words.is_empty()
                {
                    return Err(ChunkingError::Dimension);
                }
                // In the counting object the cursor indexes domain IDs only.
                let mut order = scout.data().tape.as_slice();
                for seg in &batch[..produced] {
                    let census = &seg.census;
                    let start = census.record_start as usize;
                    let added = &scout.data().record_counts[start..start + width];
                    let (ids, rest) = order
                        .split_at_checked(census.tape_words as usize)
                        .ok_or(ChunkingError::Dimension)?;
                    order = rest;
                    let (joint, probes, m) =
                        match self.cutter.classify_deferred_segment(census, added) {
                            DeferredSegment::FastAccepted { .. } => continue,
                            DeferredSegment::NeedProbes {
                                joint,
                                probes,
                                m_added,
                            } => (joint, probes, m_added),
                            DeferredSegment::NeedReplay { state, m_added } => {
                                let (budget, joint) = *state;
                                // The final RAM minimum covers every earlier access. Probe
                                // every distinct reserved record prefix at this minimum.
                                let ram = joint
                                    .after_access(census.highest_word)
                                    .ok_or(ChunkingError::Dimension)?;
                                let mut counts = vec![0; width];
                                let mut probes = vec![(budget.totals().reserved().census()?, ram)];
                                for &id in ids {
                                    *counts
                                        .get_mut(id as usize)
                                        .ok_or(ChunkingError::Dimension)? += 1;
                                    let next =
                                        budget.project_segment(&counts)?.reserved().census()?;
                                    if probes.last() != Some(&(next, ram)) {
                                        probes.push((next, ram));
                                    }
                                }
                                if counts != added {
                                    return Err(ChunkingError::Dimension);
                                }
                                (Box::new(joint), probes, m_added)
                            }
                            DeferredSegment::SyncRequired => return Err(ChunkingError::Dimension),
                        };
                    if !self.cutter.commit_deferred_segment(census, added, m) {
                        return Err(ChunkingError::Dimension);
                    }
                    pool.submit_probes(joint, probes);
                }
                if !order.is_empty() {
                    return Err(ChunkingError::Dimension);
                }
                pool.flush_staged();
                if scout.dimensions().ends_in_halt || produced == 0 {
                    terminal = true;
                    break;
                }
            }
            if !matches!(pool.drain_blocking(), DrainStatus::Admitted) {
                return Err(ChunkingError::Dimension);
            }
            let end = scout.checkpoint();
            let halted = HaltSuccessor::ends_at(self.bytecode, end.pc, self.panic);
            if terminal != halted {
                return Err(ChunkingError::Stall);
            }
            let cut = self.cutter.close_prefix(terminal)?;
            publish(
                PlannedCut {
                    end: end.row,
                    role: chunk_role(cut.index, terminal),
                    log_K_ram: cut.log_K_ram().ok_or(ChunkingError::Dimension)?,
                },
                cut,
            );
            if terminal {
                pool.shutdown()?;
                return Ok(native);
            }
        }
    }
}
