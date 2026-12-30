//! Execution-only census for the proposed Xmem instructions.

use super::{
    ram::AccessWidth, InstructionTable, JoltProgram, RamWrite, SourceExecution,
    SourceExecutionError, SourceTraceError, SourceTracerBackend, TraceError, TraceInputs,
    TraceOutput, INSTRUCTION_BYTES,
};

const COPY: u32 = 0xf200_302b;
const RS1_RS2: u32 = 0x01ff_8000;
const SWAP: u32 = 0xf000_302b;
const WORDS: usize = 4;

#[derive(Debug, Default)]
pub struct XmemCounts {
    pub copies: usize,
    pub swaps: usize,
}

impl SourceTracerBackend {
    /// Count Xmem on a guest with a single, immutable RV64IM text section.
    /// Only this measurement entry point interprets the two proposed encodings.
    /// It cannot emit trace rows or precompile records.
    pub fn xmem_census(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput<XmemCounts>, SourceExecutionError> {
        let mut execution = self.start_execution(program, inputs)?;
        let mut counts = XmemCounts::default();
        loop {
            let result = execution.program.run_steps_inner::<false>(
                &mut execution.cpu,
                &mut execution.dimensions,
                |_, _| {},
                None,
                None,
                |_| {},
            );
            match result {
                Err(SourceTraceError::PcOutsideProgram { .. }) => {
                    execution.xmem_step(&mut counts)?;
                }
                Err(error) => return Err(error.into()),
                Ok(_) => return Ok(execution.into_output(counts)),
            }
        }
    }
}

impl SourceExecution {
    pub(super) fn xmem_step(
        &mut self,
        counts: &mut XmemCounts,
    ) -> Result<(), SourceExecutionError> {
        let cpu = &mut self.cpu;
        let pc = cpu.read_pc();
        let missing = SourceTraceError::PcOutsideProgram { pc };
        // DataHoles omits both encodings. Inside the code interval the tracer
        // already checked the initial image and forbids all value changes.
        if !pc.is_multiple_of(INSTRUCTION_BYTES)
            || !usize::try_from(pc / 8).is_ok_and(|i| self.program.table.code_words.contains(&i))
        {
            return Err(missing.into());
        }
        let word = (cpu.ram.peek_doubleword_raw(pc & !7) >> ((pc & 4) * 8)) as u32;
        let (swap, count) = match word & !RS1_RS2 {
            COPY => (false, &mut counts.copies),
            SWAP => (true, &mut counts.swaps),
            _ => return Err(missing.into()),
        };
        let a = cpu.read_register(((word >> 15) & 31) as u8) as u64;
        let d = cpu.read_register(((word >> 20) & 31) as u8) as u64;
        InstructionTable::check_port(cpu, pc, a, WORDS, swap)?;
        InstructionTable::check_port(cpu, pc, d, WORDS, true)?;
        if swap && (a == d || (a ^ d) & 31 != 0) {
            return Err(TraceError::Backend(
                "Xmem exchange requires distinct bases congruent modulo 32",
            )
            .into());
        }
        let snapshot = |base| -> [u64; WORDS] {
            std::array::from_fn(|i| cpu.ram.peek_doubleword_raw(base + 8 * i as u64))
        };
        let src = snapshot(a);
        let dst = snapshot(d);
        let delta: [u64; WORDS] = std::array::from_fn(|i| src[i] ^ dst[i]);
        let writes = || {
            [(d, dst), (a, src)]
                .into_iter()
                .take(1 + usize::from(swap))
                .flat_map(|(base, old)| {
                    old.into_iter()
                        .zip(delta)
                        .enumerate()
                        .map(move |(i, (before, change))| RamWrite {
                            address: base + 8 * i as u64,
                            pre_value: before,
                            post_value: before ^ change,
                        })
                })
        };
        // A fault in the last lane must leave the first port untouched.
        for write in writes() {
            self.program
                .check_store_word(&cpu.ram, pc, write.address, write)?;
        }
        for write in writes() {
            cpu.ram.apply_observed_store(
                write.address,
                AccessWidth::Doubleword,
                write.post_value,
                write,
                None,
            );
        }
        for base in [a, d] {
            self.dimensions.ram_bounds.observe(base);
            self.dimensions
                .ram_bounds
                .observe(base + 8 * (WORDS as u64 - 1));
        }
        *count += 1;
        self.dimensions.trace_length += 1;
        cpu.trace_len += 1;
        cpu.update_pc(pc.wrapping_add(INSTRUCTION_BYTES));
        Ok(())
    }
}
