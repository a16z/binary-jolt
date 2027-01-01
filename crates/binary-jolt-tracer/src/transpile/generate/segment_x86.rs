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

impl X86Source {
    pub(super) fn for_capture(mut self, count_only: bool) -> Self {
        if count_only {
            self.runtime_c.insert_str(0, "#define JOLT_COUNT_ONLY 1\n");
            for unit in self.shard_asms.iter_mut().chain([&mut self.dispatch_asm]) {
                unit.insert_str(0, ".set JOLT_COUNT_ONLY,1\n");
            }
        }
        self
    }
}

pub(super) fn generate(
    instructions: &[Instruction],
    entry: u64,
    elf_bytes: &[u8],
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
    let fixture_ports = matches!(plan, NativeBasePlan::Fixture(_));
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
    // any non-NOP immediately following alignment NOP padding, AUIPC/LUI+ADDI/JALR code addresses,
    // ELF symbol functions, and .rodata/.data text addresses. Also detect Duff's-device JALR sites.
    let mut block_targets: HashSet<u64> = HashSet::new();
    let _ = block_targets.insert(entry);
    let mut min_pc = u64::MAX;
    let mut max_pc = 0_u64;
    for &(_, inst) in &ordinary {
        let pc = inst.address();
        min_pc = min_pc.min(pc);
        max_pc = max_pc.max(pc);
    }
    if min_pc <= max_pc {
        extract_elf_code_targets(elf_bytes, min_pc, max_pc, &mut block_targets);
    }
    let mut reg_hi: [(u64, usize); 32] = [(0, 0); 32];
    let mut auipc_derived: [usize; 32] = [0; 32];
    let mut mid_ranges: Vec<(u64, u64)> = Vec::new();
    for (pos, &(_, instruction)) in ordinary.iter().enumerate() {
        let pc = instruction.address();
        if pos > 0 && is_uncounted_nop(ordinary[pos - 1].1) && !is_uncounted_nop(instruction) {
            let _ = block_targets.insert(pc);
        }
        let source = instruction.source_instruction();
        let kind = source.kind();
        let o = source.row().operands;
        if matches!(
            kind,
            Kind::BEQ | Kind::BNE | Kind::BLT | Kind::BGE | Kind::BLTU | Kind::BGEU | Kind::JAL
        ) {
            let imm = o.imm as u64;
            let _ = block_targets.insert(pc.wrapping_add(imm));
            if kind == Kind::JAL && o.rd == Some(1) {
                let _ = block_targets.insert(pc.wrapping_add(INSTRUCTION_BYTES));
            }
        } else if matches!(kind, Kind::AUIPC | Kind::LUI) {
            if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
                let val = if kind == Kind::AUIPC {
                    pc.wrapping_add(o.imm as u64)
                } else {
                    o.imm as u64
                };
                reg_hi[usize::from(rd)] = (val, pos + 1);
                auipc_derived[usize::from(rd)] = if kind == Kind::AUIPC { pos + 1 } else { 0 };
            }
        } else if matches!(kind, Kind::ADDI | Kind::JALR) {
            if let Some(rs1) = o.rs1.filter(|&r| (1..32).contains(&r)) {
                let (base, stamp) = reg_hi[usize::from(rs1)];
                if stamp > 0 && pos + 1 - stamp <= 8 {
                    let addr = base.wrapping_add(o.imm as u64);
                    if addr.trailing_zeros() >= 2 {
                        let _ = block_targets.insert(addr);
                    }
                }
                let astamp = auipc_derived[usize::from(rs1)];
                if kind == Kind::JALR
                    && o.rd.unwrap_or(0) == 0
                    && astamp > 0
                    && pos + 1 - astamp <= 10
                {
                    mid_ranges.push((pc.saturating_sub(256), pc.saturating_add(1024)));
                }
                if kind == Kind::ADDI {
                    if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
                        auipc_derived[usize::from(rd)] = if astamp > 0 && pos + 1 - astamp <= 8 {
                            pos + 1
                        } else {
                            0
                        };
                    }
                }
            } else if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
                auipc_derived[usize::from(rd)] = 0;
            }
            if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
                reg_hi[usize::from(rd)].1 = 0;
                if kind == Kind::JALR {
                    auipc_derived[usize::from(rd)] = 0;
                }
            }
        } else if matches!(kind, Kind::ADD | Kind::SUB) {
            if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
                let s1 = o
                    .rs1
                    .filter(|&r| (1..32).contains(&r))
                    .map_or(0, |r| auipc_derived[usize::from(r)]);
                let s2 = o
                    .rs2
                    .filter(|&r| (1..32).contains(&r))
                    .map_or(0, |r| auipc_derived[usize::from(r)]);
                let live = (s1 > 0 && pos + 1 - s1 <= 8) || (s2 > 0 && pos + 1 - s2 <= 8);
                auipc_derived[usize::from(rd)] = if live { pos + 1 } else { 0 };
                reg_hi[usize::from(rd)].1 = 0;
            }
        } else if let Some(rd) = o.rd.filter(|&r| (1..32).contains(&r)) {
            reg_hi[usize::from(rd)].1 = 0;
            auipc_derived[usize::from(rd)] = 0;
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

    let mut mid_entries: HashMap<u64, usize> = HashMap::new();
    if !mid_ranges.is_empty() {
        for &(start, end) in &blocks {
            for &(idx, inst) in &ordinary[start + 1..end] {
                let pc = inst.address();
                if mid_ranges.iter().any(|&(lo, hi)| pc >= lo && pc <= hi) {
                    let _ = mid_entries.insert(pc, idx);
                }
            }
        }
    }

    let regmap = RegMap::from_instructions(&ordinary);
    let (dispatch_asm, shard_asms) = emit_asm_shards(
        &ordinary,
        &blocks,
        &block_starts,
        &mid_entries,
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
         _Static_assert(offsetof(SegmentLog, data_store_lo) == 168, \"x86 Seg.data_store_lo\");\n\
         _Static_assert(offsetof(SegmentLog, data_store_hi) == 176, \"x86 Seg.data_store_hi\");\n\
         _Static_assert(offsetof(SegmentLog, io_regions) == 184, \"x86 Seg.io_regions\");\n\
         _Static_assert(offsetof(SegmentLog, batch) == 280, \"x86 Seg.batch\");\n\
         _Static_assert(offsetof(BatchLog, checkpoints) == 8 && offsetof(BatchLog, max_segments) == 112 && offsetof(BatchLog, produced) == 120 && offsetof(BatchLog, stop_after_seg) == 128, \"x86 BatchLog\");\n\
         _Static_assert(offsetof(SegmentIoRegion, bytes) == 0 && offsetof(SegmentIoRegion, start) == 8 && offsetof(SegmentIoRegion, len) == 16 && offsetof(SegmentIoRegion, end) == 24, \"x86 IoRegion\");\n\
         _Static_assert(offsetof(Census, straddles) == 16, \"x86 Census.straddles\");\n\
         _Static_assert(offsetof(Census, highest_word) == 32, \"x86 Census.highest_word\");\n\
         _Static_assert(offsetof(Census, nonzero_delta) == 48, \"x86 Census.nonzero_delta\");\n\
         _Static_assert(offsetof(CallCounts, keccak) == 0 && offsetof(CallCounts, bigint) == 32, \"x86 CallCounts\");",
        off.ram,
        off.min_addr,
        off.max_addr,
        off.source_row,
        off.seg,
        off.lowest,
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

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(off..off.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(off..off.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(off..off.checked_add(8)?)?.try_into().ok()?,
    ))
}

fn extract_elf_code_targets(elf: &[u8], min_pc: u64, max_pc: u64, targets: &mut HashSet<u64>) {
    if elf.get(0..6) != Some(&[0x7f, b'E', b'L', b'F', 2, 1]) {
        return;
    }
    let (Some(shoff), Some(shentsize), Some(shnum)) = (
        read_u64_le(elf, 40).and_then(|v| usize::try_from(v).ok()),
        read_u16_le(elf, 58).map(usize::from),
        read_u16_le(elf, 60).map(usize::from),
    ) else {
        return;
    };
    if shentsize < 64 {
        return;
    }
    for i in 0..shnum {
        let Some(off) = i.checked_mul(shentsize).and_then(|d| shoff.checked_add(d)) else {
            break;
        };
        let (Some(sh_type), Some(sh_flags), Some(sh_offset), Some(sh_size), Some(sh_entsize)) = (
            read_u32_le(elf, off + 4),
            read_u64_le(elf, off + 8),
            read_u64_le(elf, off + 24).and_then(|v| usize::try_from(v).ok()),
            read_u64_le(elf, off + 32).and_then(|v| usize::try_from(v).ok()),
            read_u64_le(elf, off + 56).and_then(|v| usize::try_from(v).ok()),
        ) else {
            continue;
        };
        let Some(end) = sh_offset.checked_add(sh_size) else {
            continue;
        };
        let Some(data) = elf.get(sh_offset..end) else {
            continue;
        };
        if (sh_type == 2 || sh_type == 11) && sh_entsize >= 24 {
            for entry in data.chunks_exact(sh_entsize) {
                if let (Some(&st_info), Some(st_value)) = (entry.get(4), read_u64_le(entry, 8)) {
                    if (st_info & 0x0f) == 2
                        && st_value.is_multiple_of(4)
                        && (min_pc..=max_pc).contains(&st_value)
                    {
                        let _ = targets.insert(st_value);
                    }
                }
            }
        } else if sh_type == 1 && (sh_flags & 2) != 0 && (sh_flags & 4) == 0 {
            for &arr in data.as_chunks::<4>().0 {
                let v = u64::from(u32::from_le_bytes(arr));
                if v.is_multiple_of(4) && (min_pc..=max_pc).contains(&v) {
                    let _ = targets.insert(v);
                }
            }
            for &arr in data.as_chunks::<8>().0 {
                let v = u64::from_le_bytes(arr);
                if v.is_multiple_of(4) && (min_pc..=max_pc).contains(&v) {
                    let _ = targets.insert(v);
                }
            }
        }
    }
}
