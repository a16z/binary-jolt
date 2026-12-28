use std::mem::size_of;
use std::sync::Arc;

use binary_jolt_arith::{Bytecode, Variant};
use binary_jolt_kernels::source::layout::{PackedFields, TraceLayout};
use binary_jolt_pcs::par_concat_into;

use crate::{
    continuation::{PrecomputedConstantSuffix, PrecomputedExpandInput},
    plane::DigitWord,
};

/// Cycles one GPU warp expands sequentially (`cuda/device/expand.cu::kSegment`).
pub(super) const SEGMENT: usize = 1024;
/// Architectural registers tracked by the device expansion kernel (`x0..x31`).
pub(super) const REGISTERS: usize = 32;
/// Words per segment checkpoint: `x0..x31`, initial word-0 carry, tape offset.
pub(super) const CHECKPOINT_WORDS: usize = REGISTERS + 2;
/// Expanded words without Zicclsm delayed columns.
pub(super) const BASE_WORDS: usize = 6;
/// Expanded words with Zicclsm delayed columns (`prev_address`, `prev_ft2`).
pub(super) const MAX_WORDS: usize = 8;

/// Recycled host allocations for single-pass [`PrecomputedExpandInput`] emission.
#[derive(Default)]
pub(in crate::continuation) struct ExpandInputScratch {
    pub(super) checkpoints: Vec<u64>,
    pub(super) explicit: Vec<u64>,
    pub(super) tape: Vec<u64>,
    pub(super) patches: Vec<u64>,
}

impl ExpandInputScratch {
    pub(in crate::continuation) fn from_precomputed(
        input: PrecomputedExpandInput,
        max_checkpoints: usize,
        max_explicit: usize,
        max_tape: usize,
        max_patches: usize,
    ) -> Self {
        let keep = |mut vec: Vec<u64>, limit: usize| {
            if vec.capacity() <= limit {
                vec.clear();
                vec
            } else {
                Vec::new()
            }
        };
        Self {
            checkpoints: keep(input.checkpoints, max_checkpoints),
            explicit: keep(input.explicit, max_explicit),
            tape: keep(input.tape, max_tape),
            patches: keep(input.patches, max_patches),
        }
    }
}

/// Static instruction fields needed by the single-pass expand-input emitter.
#[derive(Clone, Copy, Default)]
pub(super) struct EmitMeta {
    pub(super) pc: u64,
    pub(super) rs1: u8,
    pub(super) rs2: u8,
    pub(super) rd: u8,
    /// Source-instruction `rd` (`0` when absent or outside `0..32`), whose
    /// post-step register value is `ExpandStep::rd_post_value`.
    pub(super) op_rd: u8,
    pub(super) is_store: bool,
}

/// Padding row metadata needed to finalize the constant tail and suffix.
#[derive(Clone, Copy)]
pub(super) struct PaddingEmitInfo {
    pub(super) bytecode_index: u32,
    pub(super) meta: EmitMeta,
    pub(super) ram_index: u64,
    pub(super) words: [u64; TraceLayout::TRACE_WORDS],
    pub(super) suffix_words: [u64; MAX_WORDS],
}

impl PaddingEmitInfo {
    fn is_trivial_constant(&self) -> bool {
        self.meta.rs1 == 0
            && self.meta.rs2 == 0
            && self.meta.rd == 0
            && !self.meta.is_store
            && self.ram_index == 0
            && self.words[0] == 0
            && self.words[1] == 0
            && self.words[2] == 0
            && self.words[4] == self.meta.pc
            && self.words[5] == 0
    }
}

struct SegmentHeader {
    segment_index: usize,
    regs: [u64; REGISTERS],
    initial_carry: u64,
    local_tape_offset: usize,
}

/// Per-task single-pass expand-input fragments produced inside `trace.expand`.
pub(super) struct TaskExpandOutput {
    start: usize,
    end: usize,
    explicit_word_start: usize,
    explicit_bits: Vec<u64>,
    leading_tape: Vec<u64>,
    leading_reg_patches: Vec<u64>,
    leading_carry: u64,
    tape: Vec<u64>,
    segments: Vec<SegmentHeader>,
    patches: Vec<u64>,
    first_pc: u64,
    last_next_pc: u64,
    end_carry: u64,
    end_model_regs: [u64; REGISTERS],
    end_actual_regs: [u64; REGISTERS],
    trailing_diverged: bool,
}

/// Stateful per-task emitter mirroring `cuda/device/expand.cu` in one pass.
pub(super) struct TaskExpandEmitter {
    start: usize,
    next_cycle: usize,
    segment_mask: usize,
    segment_shift: u32,
    explicit_word_start: usize,
    explicit_bits: Vec<u64>,
    in_leading: bool,
    leading_carry: u64,
    leading_tape: Vec<u64>,
    leading_reg_patches: Vec<u64>,
    tape: Vec<u64>,
    segments: Vec<SegmentHeader>,
    patches: Vec<u64>,
    actual_regs: [u64; REGISTERS],
    model_regs: [u64; REGISTERS],
    model_diverged: bool,
    carry: u64,
    first_pc: u64,
    prev_next_pc: u64,
}

impl TaskExpandEmitter {
    pub(super) fn new(start: usize, count: usize, cycles: usize) -> Self {
        let segment = SEGMENT.min(cycles).max(1);
        debug_assert!(segment.is_power_of_two());
        let end = start + count;
        let explicit_word_start = start >> 6;
        let explicit_words = if count == 0 {
            0
        } else {
            end.div_ceil(64) - explicit_word_start
        };
        let segment_mask = segment - 1;
        let in_leading = (start & segment_mask) != 0;
        let seg_cap = count.div_ceil(segment) + 1;
        Self {
            start,
            next_cycle: start,
            segment_mask,
            segment_shift: segment.trailing_zeros(),
            explicit_word_start,
            explicit_bits: vec![0_u64; explicit_words],
            in_leading,
            leading_carry: 0,
            leading_tape: Vec::new(),
            leading_reg_patches: Vec::new(),
            tape: Vec::with_capacity(count / 4),
            segments: Vec::with_capacity(seg_cap),
            patches: Vec::new(),
            actual_regs: [0; REGISTERS],
            model_regs: [0; REGISTERS],
            model_diverged: false,
            carry: 0,
            first_pc: 0,
            prev_next_pc: 0,
        }
    }

    #[inline]
    pub(super) fn begin_fragment(&mut self, entry_registers: &[u64; 32], entry_word_zero: u64) {
        self.actual_regs[0] = 0;
        self.actual_regs[1..REGISTERS].copy_from_slice(&entry_registers[..REGISTERS - 1]);
        if self.next_cycle == self.start && self.in_leading {
            self.model_regs = self.actual_regs;
            self.model_diverged = false;
            self.carry = entry_word_zero;
            self.leading_carry = entry_word_zero;
        } else if self.actual_regs != self.model_regs {
            self.model_diverged = true;
        }
    }

    #[cold]
    #[inline(never)]
    fn record_reg_patches(
        &mut self,
        cycle: usize,
        rs1: (u64, u64),
        rs2: (u64, u64),
        rd: (u64, u64),
    ) {
        let dst = if self.in_leading {
            &mut self.leading_reg_patches
        } else {
            &mut self.patches
        };
        let key_base = (cycle as u64) << 3;
        if rs1.0 != rs1.1 {
            dst.push(key_base);
            dst.push(rs1.1);
        }
        if rs2.0 != rs2.1 {
            dst.push(key_base | 1);
            dst.push(rs2.1);
        }
        if rd.0 != rd.1 {
            dst.push(key_base | 2);
            dst.push(rd.1);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "hot single-pass step avoids constructing intermediate structs"
    )]
    #[inline(always)]
    pub(super) fn step(
        &mut self,
        cycle: usize,
        meta: EmitMeta,
        rs1_value: u64,
        rs2_value: u64,
        rd_pre_value: u64,
        rd_post_value: u64,
        ram_index: u64,
        ram_read: u64,
        word_zero: u64,
        inc: u64,
        next_pc: u64,
        gf_hi_post: Option<u64>,
    ) {
        if cycle & self.segment_mask == 0 {
            self.in_leading = false;
            self.model_regs = self.actual_regs;
            self.model_diverged = false;
            self.carry = word_zero;
            self.segments.push(SegmentHeader {
                segment_index: cycle >> self.segment_shift,
                regs: self.actual_regs,
                initial_carry: word_zero,
                local_tape_offset: self.tape.len(),
            });
        }

        let rs1 = usize::from(meta.rs1);
        let rs2 = usize::from(meta.rs2);
        let rd = usize::from(meta.rd);
        let m_rs1 = self.model_regs[rs1];
        let m_rs2 = self.model_regs[rs2];
        let m_rd = self.model_regs[rd];
        if ((m_rs1 ^ rs1_value) | (m_rs2 ^ rs2_value) | (m_rd ^ rd_pre_value)) != 0 {
            self.record_reg_patches(
                cycle,
                (m_rs1, rs1_value),
                (m_rs2, rs2_value),
                (m_rd, rd_pre_value),
            );
        }

        if ram_read != self.carry {
            let word_idx = (cycle >> 6) - self.explicit_word_start;
            self.explicit_bits[word_idx] |= 1_u64 << (cycle & 63);
            if self.in_leading {
                self.leading_tape.push(ram_read);
            } else {
                self.tape.push(ram_read);
            }
        }
        if ram_index == 0 {
            self.carry = ram_read;
        }

        if cycle == self.start {
            self.first_pc = meta.pc;
        } else if self.prev_next_pc != meta.pc {
            self.patches.push((((cycle - 1) as u64) << 3) | 4);
            self.patches.push(self.prev_next_pc);
        }
        self.prev_next_pc = next_pc;

        if meta.op_rd != 0 {
            let op_rd = usize::from(meta.op_rd);
            self.actual_regs[op_rd] = rd_post_value;
            if meta.is_store || op_rd != rd {
                self.model_diverged = true;
            }
        }
        if let Some(hi_post) = gf_hi_post {
            let hi_reg = usize::from(meta.op_rd) + 1;
            if hi_reg < REGISTERS {
                self.actual_regs[hi_reg] = hi_post;
            }
            self.model_diverged = true;
        }
        if !meta.is_store && rd != 0 {
            let updated = self.model_regs[rd] ^ inc;
            self.model_regs[rd] = updated;
            if updated != self.actual_regs[rd] {
                self.model_diverged = true;
            }
        }
        self.next_cycle = cycle + 1;
    }

    pub(super) fn finish(self) -> TaskExpandOutput {
        TaskExpandOutput {
            start: self.start,
            end: self.next_cycle,
            explicit_word_start: self.explicit_word_start,
            explicit_bits: self.explicit_bits,
            leading_tape: self.leading_tape,
            leading_reg_patches: self.leading_reg_patches,
            leading_carry: self.leading_carry,
            tape: self.tape,
            segments: self.segments,
            patches: self.patches,
            first_pc: self.first_pc,
            last_next_pc: self.prev_next_pc,
            end_carry: self.carry,
            end_model_regs: self.model_regs,
            end_actual_regs: self.actual_regs,
            trailing_diverged: self.model_diverged,
        }
    }
}

#[cold]
fn fix_leading_carry<D: DigitWord>(
    task: &mut TaskExpandOutput,
    lead_end: usize,
    initial_carry: u64,
    ram_reads: &[u64],
    digits: &[D],
    fields: PackedFields<'_, D>,
) -> Option<()> {
    let ram_field = fields.fields().ram_index();
    for cycle in task.start..lead_end {
        let word_idx = (cycle >> 6) - task.explicit_word_start;
        task.explicit_bits[word_idx] &= !(1_u64 << (cycle & 63));
    }
    task.leading_tape.clear();
    let mut carry = initial_carry;
    for cycle in task.start..lead_end {
        let ram_read = *ram_reads.get(cycle)?;
        let ram_index = fields.read(ram_field, *digits.get(cycle)?);
        if ram_read != carry {
            let word_idx = (cycle >> 6) - task.explicit_word_start;
            task.explicit_bits[word_idx] |= 1_u64 << (cycle & 63);
            task.leading_tape.push(ram_read);
        }
        if ram_index == 0 {
            carry = ram_read;
        }
    }
    if lead_end == task.end {
        task.end_carry = carry;
    }
    Some(())
}

#[cold]
fn fix_leading_registers<D: DigitWord>(
    task: &mut TaskExpandOutput,
    lead_end: usize,
    initial_model: [u64; REGISTERS],
    words: &[Vec<u64>; TraceLayout::TRACE_WORDS],
    digits: &[D],
    fields: PackedFields<'_, D>,
    bytecode: &Bytecode,
) -> Option<()> {
    let bc_field = fields.fields().bytecode_index();
    let rows = bytecode.rows();
    task.leading_reg_patches.clear();
    let mut model = initial_model;
    for cycle in task.start..lead_end {
        let bc_index = usize::try_from(fields.read(bc_field, *digits.get(cycle)?)).ok()?;
        let row = rows.get(bc_index)?;
        let rs1 = usize::from(row.rs1);
        let rs2 = usize::from(row.rs2);
        let rd = usize::from(row.rd);
        if rs1 >= REGISTERS || rs2 >= REGISTERS || rd >= REGISTERS {
            return None;
        }
        let is_store = row.variant.is_some_and(Variant::is_store);
        let want_rs1 = *words[0].get(cycle)?;
        let want_rs2 = *words[1].get(cycle)?;
        let want_rd = *words[2].get(cycle)?;
        let key_base = (cycle as u64) << 3;
        if model[rs1] != want_rs1 {
            task.leading_reg_patches.push(key_base);
            task.leading_reg_patches.push(want_rs1);
        }
        if model[rs2] != want_rs2 {
            task.leading_reg_patches.push(key_base | 1);
            task.leading_reg_patches.push(want_rs2);
        }
        if model[rd] != want_rd {
            task.leading_reg_patches.push(key_base | 2);
            task.leading_reg_patches.push(want_rd);
        }
        if !is_store && rd != 0 {
            model[rd] ^= *words[5].get(cycle)?;
        }
    }
    if lead_end == task.end {
        task.end_model_regs = model;
        task.trailing_diverged = model != task.end_actual_regs;
    }
    Some(())
}

/// Combines per-task expand fragments, handles any cross-task partial segments
/// and padding tail, and assembles a [`PrecomputedExpandInput`] in recycled
/// buffers.
#[expect(
    clippy::too_many_arguments,
    reason = "finalizes single-pass expand outputs directly from the completed chunk columns"
)]
pub(super) fn finalize_expand_input<D: DigitWord>(
    cycles: usize,
    admitted_rows: usize,
    zicclsm: bool,
    tasks: Vec<TaskExpandOutput>,
    padding: Option<&PaddingEmitInfo>,
    words: &[Vec<u64>; TraceLayout::TRACE_WORDS],
    digits: &[D],
    fields: PackedFields<'_, D>,
    bytecode: &Bytecode,
    scratch: ExpandInputScratch,
) -> Option<Arc<PrecomputedExpandInput>> {
    if cycles == 0 || !cycles.is_power_of_two() || admitted_rows > cycles {
        return None;
    }
    let segment = SEGMENT.min(cycles);
    let word_count = if zicclsm { MAX_WORDS } else { BASE_WORDS };
    let (prefix, suffix) = if admitted_rows < cycles {
        let pad = padding?;
        let start = (admitted_rows + 2).max(4).next_power_of_two();
        if start < cycles {
            (
                start,
                Some(PrecomputedConstantSuffix {
                    start,
                    index: pad.bytecode_index,
                    words: pad.suffix_words,
                }),
            )
        } else {
            (cycles, None)
        }
    } else {
        (cycles, None)
    };
    let segments = prefix.div_ceil(segment);
    let explicit_words = prefix.div_ceil(64);

    let mut tasks: Vec<TaskExpandOutput> = tasks.into_iter().filter(|t| t.start < t.end).collect();
    let mut expected_cycle = 0_usize;
    for task in &tasks {
        if task.start != expected_cycle || task.end > admitted_rows {
            return None;
        }
        expected_cycle = task.end;
    }
    if expected_cycle != admitted_rows {
        return None;
    }

    // Reconcile any partial leading segment across unaligned task boundaries.
    let mut running_carry = 0_u64;
    let mut running_model_regs = [0_u64; REGISTERS];
    let mut running_actual_regs = [0_u64; REGISTERS];
    let mut running_diverged = false;
    for task in &mut tasks {
        if task.start % segment != 0 {
            let lead_end = task.end.min((task.start / segment + 1) * segment);
            if running_carry != task.leading_carry {
                fix_leading_carry(task, lead_end, running_carry, &words[3], digits, fields)?;
            }
            if running_diverged {
                fix_leading_registers(
                    task,
                    lead_end,
                    running_model_regs,
                    words,
                    digits,
                    fields,
                    bytecode,
                )?;
            }
        }
        running_carry = task.end_carry;
        running_model_regs = task.end_model_regs;
        running_actual_regs = task.end_actual_regs;
        running_diverged = task.trailing_diverged;
    }

    let ExpandInputScratch {
        mut checkpoints,
        mut explicit,
        mut tape,
        mut patches,
    } = scratch;
    checkpoints.clear();
    checkpoints.resize(segments * CHECKPOINT_WORDS, 0);
    explicit.clear();
    explicit.resize(explicit_words, 0);
    patches.clear();

    let mut tape_parts: Vec<Vec<u64>> = Vec::with_capacity(tasks.len() * 2 + 1);
    let mut total_tape = 0_usize;
    let mut prev_end_next_pc: Option<(usize, u64)> = None;

    for task in tasks {
        if let Some((prev_last, prev_next_pc)) = prev_end_next_pc {
            if prev_next_pc != task.first_pc {
                patches.push(((prev_last as u64) << 3) | 4);
                patches.push(prev_next_pc);
            }
        }
        prev_end_next_pc = Some((task.end - 1, task.last_next_pc));

        let dst = &mut explicit
            [task.explicit_word_start..task.explicit_word_start + task.explicit_bits.len()];
        for (d, &s) in dst.iter_mut().zip(&task.explicit_bits) {
            *d |= s;
        }

        let leading_len = task.leading_tape.len();
        if leading_len != 0 {
            tape_parts.push(task.leading_tape);
            total_tape += leading_len;
        }
        let owned_base = total_tape;
        for header in &task.segments {
            let base = header.segment_index * CHECKPOINT_WORDS;
            let slot = checkpoints.get_mut(base..base + CHECKPOINT_WORDS)?;
            slot[..REGISTERS].copy_from_slice(&header.regs);
            slot[0] = 0;
            slot[REGISTERS] = header.initial_carry;
            slot[REGISTERS + 1] = (owned_base + header.local_tape_offset) as u64;
        }
        let owned_len = task.tape.len();
        if owned_len != 0 {
            tape_parts.push(task.tape);
            total_tape += owned_len;
        }
        patches.extend_from_slice(&task.leading_reg_patches);
        patches.extend_from_slice(&task.patches);
    }

    let last_next_pc = if admitted_rows < cycles {
        let pad = padding?;
        if let Some((prev_last, prev_next_pc)) = prev_end_next_pc {
            if prev_next_pc != pad.meta.pc {
                patches.push(((prev_last as u64) << 3) | 4);
                patches.push(prev_next_pc);
            }
        }
        let mut pad_tape = Vec::new();
        let pad_seg_align = (admitted_rows.div_ceil(segment) * segment).min(prefix);
        let pad_step_end = if pad.is_trivial_constant() {
            pad_seg_align
        } else {
            prefix
        };
        let pad_tape_base = total_tape;
        let rs1 = usize::from(pad.meta.rs1);
        let rs2 = usize::from(pad.meta.rs2);
        let rd = usize::from(pad.meta.rd);
        let mut carry = running_carry;
        let mut model = running_model_regs;
        for cycle in admitted_rows..pad_step_end {
            if cycle % segment == 0 {
                let seg = cycle / segment;
                let base = seg * CHECKPOINT_WORDS;
                let slot = checkpoints.get_mut(base..base + CHECKPOINT_WORDS)?;
                slot[..REGISTERS].copy_from_slice(&running_actual_regs);
                slot[0] = 0;
                slot[REGISTERS] = pad.words[3];
                slot[REGISTERS + 1] = (pad_tape_base + pad_tape.len()) as u64;
                carry = pad.words[3];
                model = running_actual_regs;
            }
            let key_base = (cycle as u64) << 3;
            if model[rs1] != pad.words[0] {
                patches.push(key_base);
                patches.push(pad.words[0]);
            }
            if model[rs2] != pad.words[1] {
                patches.push(key_base | 1);
                patches.push(pad.words[1]);
            }
            if model[rd] != pad.words[2] {
                patches.push(key_base | 2);
                patches.push(pad.words[2]);
            }
            if pad.words[3] != carry {
                explicit[cycle >> 6] |= 1_u64 << (cycle & 63);
                pad_tape.push(pad.words[3]);
            }
            if pad.ram_index == 0 {
                carry = pad.words[3];
            }
            if cycle + 1 < cycles && pad.words[4] != pad.meta.pc {
                patches.push(key_base | 4);
                patches.push(pad.words[4]);
            }
            if !pad.meta.is_store && rd != 0 {
                model[rd] ^= pad.words[5];
            }
        }
        if !pad_tape.is_empty() {
            total_tape += pad_tape.len();
            tape_parts.push(pad_tape);
        }
        if pad_step_end < prefix {
            let first_full_seg = pad_step_end / segment;
            for seg in first_full_seg..segments {
                let base = seg * CHECKPOINT_WORDS;
                let slot = checkpoints.get_mut(base..base + CHECKPOINT_WORDS)?;
                slot[..REGISTERS].copy_from_slice(&running_actual_regs);
                slot[0] = 0;
                slot[REGISTERS] = pad.words[3];
                slot[REGISTERS + 1] = total_tape as u64;
            }
        }
        pad.words[4]
    } else {
        prev_end_next_pc?.1
    };

    if tape.capacity() < total_tape {
        let target = total_tape.saturating_add(total_tape / 8);
        tape.clear();
        tape.reserve_exact(target);
    }
    par_concat_into(&tape_parts, &mut tape);
    debug_assert_eq!(tape.len(), total_tape);
    debug_assert_eq!(checkpoints.len(), segments * CHECKPOINT_WORDS);
    debug_assert_eq!(explicit.len(), explicit_words);
    debug_assert_eq!(patches.len() % 2, 0);

    Some(Arc::new(PrecomputedExpandInput {
        checkpoints,
        explicit,
        tape,
        patches,
        last_next_pc,
        suffix,
        cycles,
        prefix,
        word_count,
    }))
}

pub(in crate::continuation) const MAX_RECYCLE_EXPAND_CHECKPOINTS: usize =
    (64 << 20) / size_of::<u64>();
pub(in crate::continuation) const MAX_RECYCLE_EXPAND_EXPLICIT: usize =
    (32 << 20) / size_of::<u64>();
pub(in crate::continuation) const MAX_RECYCLE_EXPAND_TAPE: usize = (640 << 20) / size_of::<u64>();
pub(in crate::continuation) const MAX_RECYCLE_EXPAND_PATCHES: usize = (64 << 20) / size_of::<u64>();

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "parity assertions unwrap deterministic test fixtures"
)]
mod tests {
    use std::array;
    use std::collections::BTreeMap;

    use binary_jolt_arith::{Addon, Configuration, KeccakCall, TraceExponent};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_kernels::source::layout::TraceLayout;
    use binary_jolt_tracer::{segment::Scout, BinaryJoltProgram};
    use binary_jolt_verifier::{
        admission::{descriptor::rows, Admission, DescriptorPolicy},
        statement::Statement,
        whir::WhirBits,
    };
    use common::jolt_device::{JoltDevice, MemoryConfig};
    use jolt_program::execution::TraceInputs;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    use super::*;
    use crate::{
        continuation::{ChunkBuilder, ChunkingError},
        plane::{BinaryJoltWitness, WitnessReader, WitnessTrace},
        prover::ProverPreprocessing,
        witness_fixtures::asm,
    };

    /// Verifies every cycle `0..cycles` of `pre` against `witness` using the exact
    /// expansion equations of `cuda/device/expand.cu` (registers, carry/tape,
    /// next_pc, patches, and constant suffix).
    fn assert_precomputed_matches_witness(
        witness: &BinaryJoltWitness,
        pre: &PrecomputedExpandInput,
    ) {
        let cycles = witness.cycle_count();
        let zicclsm = witness.layout().configuration().zicclsm();
        let word_count = if zicclsm { MAX_WORDS } else { BASE_WORDS };
        assert_eq!(pre.cycles, cycles);
        assert_eq!(pre.word_count, word_count);
        let segment = SEGMENT.min(cycles);
        let segments = pre.prefix.div_ceil(segment);
        assert_eq!(pre.checkpoints.len(), segments * CHECKPOINT_WORDS);
        assert_eq!(pre.explicit.len(), pre.prefix.div_ceil(64));
        assert_eq!(pre.patches.len() % 2, 0);

        let WitnessReader::Narrow(reader) = witness.reader() else {
            panic!("test witness must be narrow");
        };
        let mut truth = vec![[0_u64; MAX_WORDS]; cycles];
        reader.trace_words_into(0, &mut truth).unwrap();

        let mut patch_map: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for &[key, val] in pre.patches.as_chunks::<2>().0 {
            let cycle = (key >> 3) as usize;
            let word = (key & 7) as usize;
            assert!(
                patch_map.insert((cycle, word), val).is_none(),
                "duplicate patch at cycle {cycle} word {word}"
            );
        }

        let rows = witness.bytecode().rows();
        let layout = witness.layout();
        let bits = witness.bits();
        let bc_at = |c: usize| layout.bytecode_index(&bits[c]) as usize;
        let ram_at = |c: usize| layout.ram_index(&bits[c]);

        for seg in 0..segments {
            let begin = seg * segment;
            let end = (begin + segment).min(pre.prefix);
            let cp = &pre.checkpoints[seg * CHECKPOINT_WORDS..(seg + 1) * CHECKPOINT_WORDS];
            assert_eq!(cp[0], 0);
            let mut regs = [0_u64; REGISTERS];
            regs.copy_from_slice(&cp[..REGISTERS]);
            let mut carry = cp[REGISTERS];
            let mut tape_off = cp[REGISTERS + 1] as usize;
            for c in begin..end {
                let row = &rows[bc_at(c)];
                let rs1 = usize::from(row.rs1);
                let rs2 = usize::from(row.rs2);
                let rd = usize::from(row.rd);
                let store = row.variant.is_some_and(Variant::is_store);
                let inc = bits[c][0];
                let explicit = ((pre.explicit[c / 64] >> (c % 64)) & 1) != 0;
                let ram_read = if explicit {
                    let v = pre.tape[tape_off];
                    tape_off += 1;
                    v
                } else {
                    carry
                };
                if ram_at(c) == 0 {
                    carry = ram_read;
                }
                let next_pc = if c + 1 < cycles {
                    rows[bc_at(c + 1)].pc
                } else {
                    pre.last_next_pc
                };
                let mut got = [
                    if rs1 == 0 { 0 } else { regs[rs1] },
                    if rs2 == 0 { 0 } else { regs[rs2] },
                    if rd == 0 { 0 } else { regs[rd] },
                    ram_read,
                    next_pc,
                    inc,
                ];
                for (w, val) in got.iter_mut().enumerate() {
                    if let Some(&patched) = patch_map.get(&(c, w)) {
                        *val = patched;
                    }
                }
                assert_eq!(got, truth[c][..BASE_WORDS], "word mismatch at cycle {c}");
                if !store && rd != 0 {
                    regs[rd] ^= inc;
                }
            }
        }

        if let Some(suffix) = pre.suffix {
            assert_eq!(suffix.start, pre.prefix);
            for (c, truth_row) in truth.iter().enumerate().take(cycles).skip(suffix.start) {
                assert_eq!(bc_at(c) as u32, suffix.index, "suffix index at cycle {c}");
                assert_eq!(
                    suffix.words[..word_count],
                    truth_row[..word_count],
                    "suffix words at cycle {c}"
                );
            }
        } else {
            assert_eq!(pre.prefix, cycles);
        }
    }

    // keep: (c) single-pass PrecomputedExpandInput reconstructs multi-chunk Zicclsm + Xgf128 + Xkeccak traces bit-for-bit
    #[test]
    fn precomputed_expand_input_reconstructs_multi_chunk_gf_and_zicclsm_traces() {
        let config = Configuration::ALL_ON.with(Addon::Xbigint);
        let row = rows::scoped_eth_block(config).unwrap();
        let policy =
            DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max);
        let admission = Admission::admit(policy, &row.encode()).unwrap();

        // Exercises non-zero registers, FMUL128 pair writes to x8:x9 followed by
        // reading x9 (emitting register patches), unaligned loads/stores, stores
        // to RAM word 0, Keccak port calls, and >3 chunks of 128 cycles with both
        // nonterminal and terminal padding.
        let mut words = vec![
            asm::auipc(10, 8),
            asm::addi(2, 0, 7),
            asm::addi(3, 0, 11),
            asm::addi(4, 0, 13),
            asm::addi(5, 0, 17),
            asm::addi(11, 0, 18),
        ];
        // Loop body (18 iterations -> >220 cycles -> 2..3 chunks at log_T = 7).
        let loop_start = words.len();
        words.extend([
            0xc041_040b, // FMUL128 x8:x9, x2:x3, x4:x5
            asm::add(12, 8, 9),
            asm::sd(10, 12, 1),
            asm::ld(13, 10, 1),
            asm::sd(10, 13, 16),
            asm::add(2, 2, 9),
            KeccakCall::KeccakF.word(),
            asm::addi(11, 11, -1),
        ]);
        let back_offset = -(((words.len() - loop_start) * 4) as i32);
        words.push(asm::bne(11, 0, back_offset));
        words.push(asm::jolt_success());

        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 1 << 17,
            program_size: None,
        };
        let (prep, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::DataHoles,
            (),
            true,
            row.fields().configuration,
            &admission,
        )
        .unwrap();
        let (decoded, memory, protected) = admitted.into_parts();
        let statement = Statement {
            continuation: None,
            device: JoltDevice::new(&memory),
        };
        let source = BinaryJoltProgram::from_rv64_image_with_profile(
            elf,
            Vec::new(),
            decoded,
            prep.bytecode().configuration().source_profile(),
        );
        let inputs = TraceInputs::new(vec![11], vec![], vec![], memory);
        let params = prep.registered_parameters().unwrap();
        let trace = TraceExponent::literal::<7>();
        let (scout, mut assembler) = ChunkBuilder::new(&prep, &statement, trace, None, &params)
            .unwrap()
            .with_ram_exponent(14)
            .unwrap()
            .into_scout_stages()
            .unwrap();
        let scout = scout.with_chunk0_streaming();
        let mut checked_chunks = 0_usize;
        let mut saw_gf_patches = false;
        let result = scout.plan_execution(
            |domains, ram_image| {
                Ok(Scout::for_program(
                    &source,
                    prep.bytecode(),
                    DecodeMode::DataHoles,
                    Some(protected.clone()),
                    inputs.clone(),
                    domains,
                    ram_image,
                )?)
            },
            |_| Ok(()),
            |plan| {
                let chunk = assembler.assemble_planned(plan, || {})?;
                let pre = chunk
                    .precomputed_expand_input()
                    .expect("scout expansion must emit PrecomputedExpandInput");
                assert_precomputed_matches_witness(chunk.witness(), pre);
                if pre.patch_count() > 0 {
                    saw_gf_patches = true;
                }
                checked_chunks += 1;
                Ok::<_, ChunkingError>(true)
            },
        );
        let _ = result.unwrap();
        assert!(checked_chunks >= 2, "expected multiple chunks");
        assert!(saw_gf_patches, "expected FMUL128 register patches");
    }

    // keep: (c) unaligned cross-task carry and GfPair register divergence are reconciled bit-for-bit
    #[test]
    fn finalize_reconciles_unaligned_carry_and_gf_divergence_across_tasks() {
        let config = Configuration::ALL_ON.with(Addon::Xbigint);
        let row = rows::scoped_eth_block(config).unwrap();
        let policy =
            DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max);
        let admission = Admission::admit(policy, &row.encode()).unwrap();
        let words_asm = [
            asm::addi(2, 0, 5),
            asm::addi(3, 0, 9),
            asm::addi(4, 0, 11),
            asm::addi(5, 0, 13),
            0xc041_040b, // FMUL128 x8:x9, x2:x3, x4:x5
            asm::add(6, 9, 8),
            asm::jolt_success(),
        ];
        let elf = build_elf64(&words_asm, &[], StrtabOrder::GnuLd);
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 1 << 14,
            program_size: None,
        };
        let (prep, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::DataHoles,
            (),
            true,
            row.fields().configuration,
            &admission,
        )
        .unwrap();
        let (decoded, memory, protected) = admitted.into_parts();
        let statement = Statement {
            continuation: None,
            device: JoltDevice::new(&memory),
        };
        let source = BinaryJoltProgram::from_rv64_image_with_profile(
            elf,
            Vec::new(),
            decoded,
            prep.bytecode().configuration().source_profile(),
        );
        let inputs = TraceInputs::new(vec![], vec![], vec![], memory);
        let params = prep.registered_parameters().unwrap();
        let trace = TraceExponent::literal::<4>();
        let (scout, mut assembler) = ChunkBuilder::new(&prep, &statement, trace, None, &params)
            .unwrap()
            .with_ram_exponent(12)
            .unwrap()
            .into_scout_stages()
            .unwrap();
        let mut chunk_opt = None;
        let _ = scout
            .plan_execution(
                |domains, ram_image| {
                    Ok(Scout::for_program(
                        &source,
                        prep.bytecode(),
                        DecodeMode::DataHoles,
                        Some(protected.clone()),
                        inputs.clone(),
                        domains,
                        ram_image,
                    )?)
                },
                |_| Ok(()),
                |plan| {
                    chunk_opt = Some(assembler.assemble_planned(plan, || {})?);
                    Ok::<_, ChunkingError>(true)
                },
            )
            .unwrap();
        let chunk = chunk_opt.unwrap();
        let witness = chunk.witness();
        let cycles = witness.cycle_count();
        let WitnessTrace::Narrow(packed) = &witness.trace else {
            panic!("expected narrow witness");
        };
        let slice = packed.trace.as_slice();
        let fields = slice.fields();
        let cols: [Vec<u64>; TraceLayout::TRACE_WORDS] =
            array::from_fn(|i| slice.word_column(i).to_vec());
        let digits = slice.digits().to_vec();
        let bc_rows = witness.bytecode().rows();

        // Split the single 16-cycle segment across two unaligned tasks right after
        // cycle 4 (FMUL128), and inject a carry mismatch on task 1's leading carry.
        let split = 5;
        let mut t0 = TaskExpandEmitter::new(0, split, cycles);
        let mut t1 = TaskExpandEmitter::new(split, cycles - split, cycles);
        let mut regs = [0_u64; REGISTERS];
        t0.begin_fragment(&[0; 32], 0);
        for c in 0..cycles {
            let bc = fields.read(fields.fields().bytecode_index(), digits[c]) as usize;
            let ram_idx = fields.read(fields.fields().ram_index(), digits[c]);
            let bc_row = &bc_rows[bc];
            let is_store = bc_row.variant.is_some_and(Variant::is_store);
            let meta = EmitMeta {
                pc: bc_row.pc,
                rs1: bc_row.rs1,
                rs2: bc_row.rs2,
                rd: bc_row.rd,
                op_rd: if is_store { 0 } else { bc_row.rd },
                is_store,
            };
            let rd_post = if !is_store && bc_row.rd != 0 {
                cols[2][c] ^ cols[5][c]
            } else {
                cols[2][c]
            };
            let gf_hi_post = (c == 4).then(|| {
                // `cols[0][5]` reads `x9` (`rs1` of `add x6, x9, x8`), giving the true post-FMUL128 x9!
                cols[0][5]
            });
            if c == split {
                let mut entry = [0_u64; 32];
                entry[..31].copy_from_slice(&regs[1..32]);
                // Deliberately pass a stale word_zero so `running_carry != leading_carry`.
                t1.begin_fragment(&entry, 0xdead_beef);
            }
            let emitter = if c < split { &mut t0 } else { &mut t1 };
            emitter.step(
                c, meta, cols[0][c], cols[1][c], cols[2][c], rd_post, ram_idx, cols[3][c],
                cols[3][c], cols[5][c], cols[4][c], gf_hi_post,
            );
            if !is_store && bc_row.rd != 0 {
                regs[usize::from(bc_row.rd)] = rd_post;
            }
            if let Some(hi) = gf_hi_post {
                regs[usize::from(bc_row.rd) + 1] = hi;
            }
        }
        let pre = finalize_expand_input(
            cycles,
            cycles,
            witness.layout().configuration().zicclsm(),
            vec![t0.finish(), t1.finish()],
            None,
            &cols,
            &digits,
            fields,
            witness.bytecode(),
            ExpandInputScratch::default(),
        )
        .unwrap();
        assert_precomputed_matches_witness(witness, &pre);
    }
}
