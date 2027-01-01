//! Replay checkpoints for the native two-pass measurement.
use super::{RamVersion, Scout, SegmentError, PAGE_WORDS};
use crate::source_trace::{checkpoint::SourceCheckpoint, ram::RamWords};
use jolt_program::execution::ExecutionDimensions;

pub struct NativeSnapshot {
    state: SourceCheckpoint,
    dimensions: ExecutionDimensions,
    ram: RamVersion,
    touched: usize,
    words: usize,
}

impl Scout {
    /// No writes to a dirty bitmap on the execution path. Compare only the
    /// materialized prefix, sharing unchanged pages with the last checkpoint.
    pub fn snapshot_native(&self, previous: &mut RamVersion) -> (NativeSnapshot, usize) {
        const N: usize = PAGE_WORDS as usize;
        static ZERO: [u64; N] = [0; N];
        let (words, touched) = self.execution.cpu.ram.data.flat_parts();
        let ram = &words[..touched];
        let mut changed = Vec::new();
        for (i, page) in ram.chunks(N).enumerate() {
            let old = previous.words_from(i * N);
            if !page.starts_with(old) || page[old.len()..] != ZERO[..page.len() - old.len()] {
                changed.push(i as u64);
            }
        }
        *previous = previous.refresh_flat(ram, &changed);
        (
            NativeSnapshot {
                state: SourceCheckpoint::capture(&self.execution.cpu),
                dimensions: self.dimensions(),
                ram: previous.clone(),
                touched,
                words: words.len(),
            },
            changed.len(),
        )
    }

    /// The worker starts with the same ELF, memory layout and immutable advice.
    pub fn restore_native(&mut self, snapshot: &NativeSnapshot) -> Result<(), SegmentError> {
        if self.execution.dimensions.trace_length != 0
            || self.execution.cpu.ram.data.flat_parts().0.len() != snapshot.words
        {
            return Err(SegmentError::Geometry);
        }
        let mut words = vec![0; snapshot.words];
        for (i, page) in words[..snapshot.touched]
            .chunks_mut(PAGE_WORDS as usize)
            .enumerate()
        {
            let src = snapshot.ram.words_from(i * PAGE_WORDS as usize);
            page[..src.len()].copy_from_slice(src);
        }
        self.execution.cpu.ram.data = RamWords::from_flat(words, snapshot.touched);
        snapshot.state.install(&mut self.execution.cpu);
        self.execution.dimensions = snapshot.dimensions;
        Ok(())
    }
}
