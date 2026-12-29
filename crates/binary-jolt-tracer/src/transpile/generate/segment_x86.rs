use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
};

use binary_jolt_arith::{integer::MOpcode, MemoryCall};
use binary_jolt_isa::{BinaryMultiply, SourceTraceError, INSTRUCTION_BYTES};
use jolt_riscv::SourceInstructionKind as Kind;
use tracer::instruction::Instruction;

use super::{
    base::write_base_preamble,
    segment::{reachable, write_segment_ports, SegmentCodegen},
    BASE_MEMORY,
};
use crate::{
    segment::RecordDomains,
    source_trace::InstructionTable,
    transpile::{NativeBasePlan, TranspileError},
};

mod emit;
mod step;

use emit::{emit_asm_shards, RegMap, StructOffsets, X86_MAX_BB_LEN};
use step::{step_opcode, write_step_tables};

const MIN_NOP_RANGE_LEN: usize = 4;

pub(in crate::transpile) struct X86Source {
    pub runtime_c: String,
    pub dispatch_asm: String,
    pub shard_asms: Vec<String>,
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn generate(
    instructions: &[Instruction],
    entry: u64,
    allow_misaligned: bool,
    table: &InstructionTable,
    plan: NativeBasePlan<'_>,
    domains: &RecordDomains,
) -> Result<X86Source, TranspileError> {
    let segment = SegmentCodegen::new(domains);
    let keep = reachable(instructions, entry);
    let emitted = || {
        instructions.iter().enumerate().filter(|(index, _)| {
            keep.as_deref()
                .and_then(|rows| rows.get(*index))
                .copied()
                .unwrap_or(true)
        })
    };
    let fixture_ports = plan.is_fixture();
    let is_native_call = |instruction: &Instruction| -> bool {
        table.native_call(instruction)
            || (fixture_ports
                && instruction
                    .source_instruction()
                    .row()
                    .inline
                    .and_then(MemoryCall::from_key)
                    .is_some())
    };

    // Split emitted instructions into ordinary instructions and long uncounted NOP padding runs.
    let mut ordinary: Vec<(usize, &Instruction)> = Vec::new();
    let mut nop_ranges: Vec<(u64, u64)> = Vec::new();
    let mut pending_nops: Vec<(usize, &Instruction)> = Vec::new();
    fn flush_nops<'a>(
        pending: &mut Vec<(usize, &'a Instruction)>,
        ordinary: &mut Vec<(usize, &'a Instruction)>,
        nop_ranges: &mut Vec<(u64, u64)>,
    ) {
        if pending.len() >= MIN_NOP_RANGE_LEN {
            let start = pending[0].1.address();
            let end = pending[pending.len() - 1]
                .1
                .address()
                .wrapping_add(INSTRUCTION_BYTES);
            nop_ranges.push((start, end));
        } else {
            ordinary.extend(pending.iter().copied());
        }
        pending.clear();
    }

    let is_uncounted_nop = |instruction: &Instruction| -> bool {
        let source = instruction.source_instruction();
        let o = source.row().operands;
        !is_native_call(instruction)
            && source.kind() == Kind::ADDI
            && o.rd == Some(0)
            && o.rs1 == Some(0)
            && o.imm == 0
            && segment.domain(instruction.address()).is_none()
    };

    for (index, instruction) in emitted() {
        let source = instruction.source_instruction();
        if source.row().is_compressed {
            return Err(SourceTraceError::UnsupportedInstruction {
                pc: instruction.address(),
                kind: source.kind(),
            }
            .into());
        }
        if is_uncounted_nop(instruction) {
            let contiguous = pending_nops.last().is_none_or(|&(_, prev)| {
                prev.address().wrapping_add(INSTRUCTION_BYTES) == instruction.address()
            });
            if !contiguous {
                flush_nops(&mut pending_nops, &mut ordinary, &mut nop_ranges);
            }
            pending_nops.push((index, instruction));
        } else {
            flush_nops(&mut pending_nops, &mut ordinary, &mut nop_ranges);
            ordinary.push((index, instruction));
        }
    }
    flush_nops(&mut pending_nops, &mut ordinary, &mut nop_ranges);

    // Collect basic-block entry targets: ELF entry, branch/JAL targets, JAL ra fallthroughs,
    // any non-NOP immediately following alignment NOP padding, and AUIPC/LUI+ADDI/JALR code addresses.
    let mut block_targets: HashSet<u64> = HashSet::new();
    let _ = block_targets.insert(entry);
    let mut reg_hi: [(u64, usize); 32] = [(0, 0); 32];
    for (pos, &(_, instruction)) in ordinary.iter().enumerate() {
        if pos > 0 && is_uncounted_nop(ordinary[pos - 1].1) && !is_uncounted_nop(instruction) {
            let _ = block_targets.insert(instruction.address());
        }
        let source = instruction.source_instruction();
        let kind = source.kind();
        let o = source.row().operands;
        if matches!(
            kind,
            Kind::BEQ
                | Kind::BNE
                | Kind::BLT
                | Kind::BGE
                | Kind::BLTU
                | Kind::BGEU
                | Kind::JAL
        ) {
            let imm = o.imm as u64;
            let _ = block_targets.insert(instruction.address().wrapping_add(imm));
            if kind == Kind::JAL && o.rd == Some(1) {
                let _ = block_targets.insert(instruction.address().wrapping_add(INSTRUCTION_BYTES));
            }
        } else if matches!(kind, Kind::AUIPC | Kind::LUI) {
            if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
                let val = if kind == Kind::AUIPC {
                    instruction.address().wrapping_add(o.imm as u64)
                } else {
                    o.imm as u64
                };
                reg_hi[usize::from(rd)] = (val, pos + 1);
            }
        } else if matches!(kind, Kind::ADDI | Kind::JALR) {
            if let Some(rs1) = o.rs1.filter(|&r| (1..32).contains(&r)) {
                let (base, stamp) = reg_hi[usize::from(rs1)];
                if stamp > 0 && pos + 1 - stamp <= 8 {
                    let addr = base.wrapping_add(o.imm as u64);
                    if addr & 3 == 0 {
                        let _ = block_targets.insert(addr);
                    }
                }
            }
            if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
                reg_hi[usize::from(rd)].1 = 0;
            }
        } else if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
            reg_hi[usize::from(rd)].1 = 0;
        }
    }

    let is_standalone = |inst: &Instruction| -> bool {
        let source = inst.source_instruction();
        let kind = source.kind();
        if matches!(kind, Kind::JoltSuccess | Kind::EBREAK | Kind::ECALL) {
            return true;
        }
        if is_native_call(inst) {
            return source
                .row()
                .inline
                .and_then(BinaryMultiply::from_key)
                .is_none();
        }
        step_opcode(inst, false).is_none()
    };
    let ends_block = |inst: &Instruction| -> bool {
        matches!(
            inst.source_instruction().kind(),
            Kind::BEQ
                | Kind::BNE
                | Kind::BLT
                | Kind::BGE
                | Kind::BLTU
                | Kind::BGEU
                | Kind::JAL
                | Kind::JALR
        )
    };

    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut block_starts: HashMap<u64, usize> = HashMap::new();
    let mut pos = 0;
    while pos < ordinary.len() {
        let start = pos;
        let (start_idx, start_inst) = ordinary[start];
        let _ = block_starts.insert(start_inst.address(), start_idx);
        if is_standalone(start_inst) || ends_block(start_inst) {
            pos += 1;
        } else {
            pos += 1;
            while pos < ordinary.len() && pos - start < X86_MAX_BB_LEN {
                let prev_pc = ordinary[pos - 1].1.address();
                let (_, next_inst) = ordinary[pos];
                let next_pc = next_inst.address();
                if next_pc != prev_pc.wrapping_add(INSTRUCTION_BYTES)
                    || is_standalone(next_inst)
                    || block_targets.contains(&next_pc)
                {
                    break;
                }
                pos += 1;
                if ends_block(next_inst) {
                    break;
                }
            }
        }
        blocks.push((start, pos));
    }

    let regmap = RegMap::from_instructions(&ordinary);
    let (dispatch_asm, shard_asms) = emit_asm_shards(
        &ordinary,
        &blocks,
        &block_starts,
        &nop_ranges,
        &segment,
        &regmap,
        allow_misaligned,
        is_native_call,
    )?;

    let has_gf = ordinary.iter().any(|&(_, inst)| {
        is_native_call(inst)
            && inst
                .source_instruction()
                .row()
                .inline
                .and_then(BinaryMultiply::from_key)
                .is_some()
    });
    let runtime_c = build_runtime_c(
        &ordinary,
        &blocks,
        &nop_ranges,
        &segment,
        allow_misaligned,
        has_gf,
        is_native_call,
    );

    Ok(X86Source {
        runtime_c,
        dispatch_asm,
        shard_asms,
    })
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn build_runtime_c(
    ordinary: &[(usize, &Instruction)],
    blocks: &[(usize, usize)],
    nop_ranges: &[(u64, u64)],
    segment: &SegmentCodegen,
    allow_misaligned: bool,
    has_gf: bool,
    is_native_call: impl Fn(&Instruction) -> bool,
) -> String {
    let off = StructOffsets::compute();
    let ram_bytes = if allow_misaligned { 96 } else { 72 };
    let row = if allow_misaligned {
        ",row_base,added,captures"
    } else {
        ""
    };
    let mut out = format!(
        r#"#include <stdint.h>
#include <stddef.h>
typedef struct {{ uint64_t pc,next_pc,a,b,old,result,address,pre,post; uint32_t index; uint8_t rs1,rs2,rd,tags; }} Row;
typedef struct {{ uint64_t x[32],pc,count; }} State;
typedef struct {{ uint64_t address,pre,post,loaded,second_pre,second_post; uint64_t *ram; }} Mem;
typedef struct {{ uint64_t *ram; uint64_t fast_end,canary_start,canary_end,lowest,ram0,log_base,min_address,max_address{row}; }} FastRam;
static inline uint64_t jolt_sltu(uint64_t a,uint64_t b) {{
    uint64_t r=(uint64_t)(a<b);
#if defined(__clang__) && __clang_major__ == 18
    __asm__("" : "+r"(r));
#endif
    return r;
}}
typedef int (*Memory)(void*,uint32_t,uint64_t,uint64_t,Mem*);
_Static_assert(sizeof(Row)==80,"source row ABI");
_Static_assert(offsetof(Row,index)==72,"source row ABI");
_Static_assert(sizeof(State)==272,"native state ABI");
_Static_assert(sizeof(FastRam)=={ram_bytes},"native RAM ABI");
_Static_assert(sizeof(Mem)==56,"native memory ABI");
typedef struct {{ uint64_t *next, m_counts[{}], *ram, ram_end, store_floor, min_address, max_address; }} NodeLog;
_Static_assert(sizeof(NodeLog)=={},"native node log ABI");
"#,
        MOpcode::ALL.len(),
        (MOpcode::ALL.len() + 6) * 8,
    );
    out.push_str("#define JOLT_X86_SINGLE_TU 1\n");
    segment.preamble(&mut out);
    write_base_preamble(&mut out, allow_misaligned, true);
    if has_gf {
        out.push_str("#define JOLT_HAS_GF 1\n");
        out.push_str(include_str!("segment/gf.h"));
    }
    writeln!(
        out,
        "_Static_assert(offsetof(BaseLog, common.ram) == {}, \"x86 BaseLog.ram\");\n\
         _Static_assert(offsetof(BaseLog, common.min_address) == {}, \"x86 BaseLog.min_address\");\n\
         _Static_assert(offsetof(BaseLog, common.max_address) == {}, \"x86 BaseLog.max_address\");\n\
         _Static_assert(offsetof(BaseLog, source_row) == {}, \"x86 BaseLog.source_row\");\n\
         _Static_assert(offsetof(BaseLog, segment) == {}, \"x86 BaseLog.segment\");\n\
         _Static_assert(offsetof(BaseLog, lowest) == {}, \"x86 BaseLog.lowest\");\n\
         _Static_assert(offsetof(SegmentLog, ram_words) == 0, \"x86 Seg.ram_words\");\n\
         _Static_assert(offsetof(SegmentLog, ram_span) == 8, \"x86 Seg.ram_span\");\n\
         _Static_assert(offsetof(SegmentLog, store_lo) == 32, \"x86 Seg.store_lo\");\n\
         _Static_assert(offsetof(SegmentLog, store_words) == 40, \"x86 Seg.store_words\");\n\
         _Static_assert(offsetof(SegmentLog, store_span) == 48, \"x86 Seg.store_span\");\n\
         _Static_assert(offsetof(SegmentLog, store_bias) == 56, \"x86 Seg.store_bias\");\n\
         _Static_assert(offsetof(SegmentLog, store_word_bias) == 64, \"x86 Seg.store_word_bias\");\n\
         _Static_assert(offsetof(SegmentLog, ram_word_bias) == 72, \"x86 Seg.ram_word_bias\");\n\
         _Static_assert(offsetof(SegmentLog, counts) == 80, \"x86 Seg.counts\");\n\
         _Static_assert(offsetof(SegmentLog, tape) == 88, \"x86 Seg.tape\");\n\
         _Static_assert(offsetof(SegmentLog, dirty_marks) == 96, \"x86 Seg.dirty_marks\");\n\
         _Static_assert(offsetof(SegmentLog, census) == 104, \"x86 Seg.census\");\n\
         _Static_assert(offsetof(SegmentLog, calls) == 112, \"x86 Seg.calls\");\n\
         _Static_assert(offsetof(Census, highest_word) == 32, \"x86 Census.highest_word\");\n\
         _Static_assert(offsetof(Census, nonzero_delta) == 48, \"x86 Census.nonzero_delta\");\n\
         _Static_assert(offsetof(CallCounts, keccak) == 0 && offsetof(CallCounts, bigint) == 32, \"x86 CallCounts\");",
        off.base_ram,
        off.base_min_addr,
        off.base_max_addr,
        off.base_source_row,
        off.base_seg,
        off.base_lowest,
    )
    .unwrap();
    out.push_str(BASE_MEMORY);
    write_segment_ports(&mut out, ordinary.iter().map(|&(_, inst)| inst));
    write_step_tables(
        &mut out,
        ordinary,
        blocks,
        nop_ranges,
        segment,
        is_native_call,
    );
    out.push_str(include_str!("segment_x86/runtime.c"));
    out
}
