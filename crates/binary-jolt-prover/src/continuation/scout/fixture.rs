use super::{ChunkRam, PlannedChunk};
use binary_jolt_tracer::segment::{Checkpoint, SegmentData};
use sha3::{Digest, Sha3_256};

/// Parity digests of a `PlannedChunk` covering its cut plan, all `SegmentData`
/// bytes, and its outgoing RAM image.
#[derive(Clone, Debug)]
pub struct ChunkParityDigest {
    pub plan_sha256: String,
    pub segment_data_sha256: String,
    pub ram_sha256: String,
    pub checkpoints: usize,
    pub tape_words: usize,
    pub ports: usize,
    pub post_words: usize,
    pub fragments: usize,
}

fn hash_checkpoint(h: &mut Sha3_256, cp: &Checkpoint) {
    for r in cp.registers {
        h.update(r.to_le_bytes());
    }
    h.update(cp.pc.to_le_bytes());
    h.update(cp.row.to_le_bytes());
    h.update(cp.tape_cursor.to_le_bytes());
    h.update(cp.word_zero.to_le_bytes());
}

fn hash_segment_data(h: &mut Sha3_256, data: &SegmentData) {
    h.update(data.tape_origin.to_le_bytes());
    h.update((data.checkpoints.len() as u64).to_le_bytes());
    for cp in &data.checkpoints {
        hash_checkpoint(h, cp);
    }
    h.update((data.tape.len() as u64).to_le_bytes());
    for &w in &data.tape {
        h.update(w.to_le_bytes());
    }
    h.update((data.ports.len() as u64).to_le_bytes());
    for p in &data.ports {
        h.update(p.cycle.to_le_bytes());
        h.update(p.post_start.to_le_bytes());
        h.update(p.post_count.to_le_bytes());
    }
    h.update((data.post_words.len() as u64).to_le_bytes());
    for &w in &data.post_words {
        h.update(w.to_le_bytes());
    }
    h.update((data.record_counts.len() as u64).to_le_bytes());
    for &w in &data.record_counts {
        h.update(w.to_le_bytes());
    }
}

impl PlannedChunk {
    /// Row and per-domain record destinations in this chunk's buffers.
    pub fn fragment_offsets(&self) -> impl Iterator<Item = (usize, &[u64])> {
        let stride = self.cut.record_counts.len();
        self.fragments.iter().enumerate().map(move |(i, fragment)| {
            (
                fragment.output_offset,
                &self.fragment_record_offsets[i * stride..(i + 1) * stride],
            )
        })
    }

    /// Computes cryptographic digests of the plan, all `SegmentData` slabs, and RAM image.
    pub fn parity_digest(&self) -> ChunkParityDigest {
        let mut plan_h = Sha3_256::new();
        plan_h.update((self.cut.index as u64).to_le_bytes());
        plan_h.update((self.cut.admitted_rows() as u64).to_le_bytes());
        plan_h.update([u8::from(self.is_terminal()), self.log_K_ram]);
        hash_checkpoint(&mut plan_h, &self.start);
        hash_checkpoint(&mut plan_h, &self.end);
        plan_h.update((self.cut.record_counts.len() as u64).to_le_bytes());
        for &c in &self.cut.record_counts {
            plan_h.update(c.to_le_bytes());
        }
        if let Some(profile) = self.declared_profile() {
            plan_h.update([1u8]);
            for (ty, cap) in profile.iter() {
                plan_h.update([ty.id()]);
                plan_h.update(cap.to_le_bytes());
            }
        } else {
            plan_h.update([0u8]);
        }
        plan_h.update((self.fragment_record_offsets.len() as u64).to_le_bytes());
        for &o in &self.fragment_record_offsets {
            plan_h.update(o.to_le_bytes());
        }
        plan_h.update((self.fragments.len() as u64).to_le_bytes());
        for f in &self.fragments {
            plan_h.update((f.output_offset as u64).to_le_bytes());
            plan_h.update(f.entry.to_le_bytes());
            plan_h.update(f.exit.to_le_bytes());
            plan_h.update(f.ports.start.to_le_bytes());
            plan_h.update(f.ports.end.to_le_bytes());
            if let Some(split) = &f.split {
                plan_h.update([1u8]);
                for cur in split {
                    hash_checkpoint(&mut plan_h, &cur.checkpoint);
                    plan_h.update((cur.output_len as u64).to_le_bytes());
                    plan_h.update([u8::from(cur.panicked)]);
                    plan_h.update(cur.port_cursor.to_le_bytes());
                    plan_h.update(cur.post_cursor.to_le_bytes());
                }
            } else {
                plan_h.update([0u8]);
            }
        }

        let mut seg_h = Sha3_256::new();
        hash_segment_data(&mut seg_h, &self.data);
        let mut seen_ptrs: Vec<*const SegmentData> = Vec::new();
        for f in &self.fragments {
            if let Some(arc) = &f.data {
                let ptr = std::sync::Arc::as_ptr(arc);
                if let Some(idx) = seen_ptrs.iter().position(|&p| p == ptr) {
                    seg_h.update([2u8]);
                    seg_h.update((idx as u64).to_le_bytes());
                } else {
                    seen_ptrs.push(ptr);
                    seg_h.update([1u8]);
                    hash_segment_data(&mut seg_h, arc);
                }
            } else {
                seg_h.update([0u8]);
            }
        }

        let mut ram_h = Sha3_256::new();
        match self.ram.as_ref() {
            Some(ChunkRam::Boundary(img)) => {
                ram_h.update([1u8]);
                let sparse = img.sparse();
                ram_h.update((sparse.len() as u64).to_le_bytes());
                for (addr, val) in sparse {
                    ram_h.update(addr.to_le_bytes());
                    ram_h.update(val.to_le_bytes());
                }
            }
            Some(ChunkRam::Terminal(scout)) => {
                ram_h.update([2u8]);
                ram_h.update(scout.dimensions().trace_length.to_le_bytes());
                ram_h.update((scout.device().outputs.len() as u64).to_le_bytes());
                ram_h.update(&scout.device().outputs);
                ram_h.update([u8::from(scout.panicked())]);
            }
            None => {
                ram_h.update([0u8]);
            }
        }

        ChunkParityDigest {
            plan_sha256: hex::encode(plan_h.finalize()),
            segment_data_sha256: hex::encode(seg_h.finalize()),
            ram_sha256: hex::encode(ram_h.finalize()),
            checkpoints: self.data.checkpoints.len(),
            tape_words: self.data.tape.len(),
            ports: self.data.ports.len(),
            post_words: self.data.post_words.len(),
            fragments: self.fragments.len(),
        }
    }
}
