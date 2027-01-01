use std::fmt::Write;

use binary_jolt_arith::{straddle::source_kind, AccessKind};
use binary_jolt_isa::BinaryMultiply;
use jolt_riscv::SourceInstructionKind as Kind;
use tracer::instruction::Instruction;

use super::super::{access::width, literal, segment::SegmentCodegen};

pub(super) const NO_DOMAIN_U32: u32 = u8::MAX as u32 + 1;
const MAX_DENSE_STEP_SLOTS: usize = 4_000_000;
const STEP_INVALID_META: u32 = u32::MAX;

// The low four bits match the high word of a native memory site.
const STEP_ACCESS: u8 = 0x50;
const STORE: u8 = 8;

pub(super) fn access_flags(kind: Kind) -> u8 {
    let sign = matches!(kind, Kind::LB | Kind::LH | Kind::LW);
    let store = matches!(kind, Kind::SB | Kind::SH | Kind::SW | Kind::SD);
    width(kind).trailing_zeros() as u8 | (u8::from(sign) << 2) | (u8::from(store) * STORE)
}

pub(super) fn step_opcode(instruction: &Instruction, is_native_call: bool) -> Option<u8> {
    let source = instruction.source_instruction();
    if is_native_call {
        return match source.row().inline.and_then(BinaryMultiply::from_key)? {
            BinaryMultiply::Clmul => Some(63),
            BinaryMultiply::Clmulh => Some(64),
            BinaryMultiply::Clmulr => Some(65),
            BinaryMultiply::Fmul128 => Some(66),
            BinaryMultiply::Fmacc128 => Some(67),
            BinaryMultiply::Fhorner128 => Some(68),
        };
    }
    Some(match source.kind() {
        Kind::FENCE => 0,
        Kind::ADD => 1,
        Kind::ADDI => 2,
        Kind::SUB => 3,
        Kind::ADDW => 4,
        Kind::ADDIW => 5,
        Kind::SUBW => 6,
        Kind::AND => 7,
        Kind::ANDI => 8,
        Kind::OR => 9,
        Kind::ORI => 10,
        Kind::XOR => 11,
        Kind::XORI => 12,
        Kind::SLT => 13,
        Kind::SLTI => 14,
        Kind::SLTU => 15,
        Kind::SLTIU => 16,
        Kind::LUI => 17,
        Kind::AUIPC => 18,
        Kind::SLL => 19,
        Kind::SLLI => 20,
        Kind::SRL => 21,
        Kind::SRLI => 22,
        Kind::SRA => 23,
        Kind::SRAI => 24,
        Kind::SLLW => 25,
        Kind::SLLIW => 26,
        Kind::SRLW => 27,
        Kind::SRLIW => 28,
        Kind::SRAW => 29,
        Kind::SRAIW => 30,
        Kind::MUL => 31,
        Kind::MULH => 32,
        Kind::MULHSU => 33,
        Kind::MULHU => 34,
        Kind::MULW => 35,
        Kind::DIV => 36,
        Kind::DIVU => 37,
        Kind::REM => 38,
        Kind::REMU => 39,
        Kind::DIVW => 40,
        Kind::DIVUW => 41,
        Kind::REMW => 42,
        Kind::REMUW => 43,
        kind @ (Kind::LB
        | Kind::LBU
        | Kind::LH
        | Kind::LHU
        | Kind::LW
        | Kind::LWU
        | Kind::LD
        | Kind::SB
        | Kind::SH
        | Kind::SW
        | Kind::SD) => STEP_ACCESS | access_flags(kind),
        Kind::BEQ => 55,
        Kind::BNE => 56,
        Kind::BLT => 57,
        Kind::BGE => 58,
        Kind::BLTU => 59,
        Kind::BGEU => 60,
        Kind::JAL => 61,
        Kind::JALR => 62,
        _ => return None,
    })
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn write_step_tables(
    out: &mut String,
    ordinary: &[(usize, &Instruction)],
    blocks: &[(usize, usize)],
    nop_ranges: &[(u64, u64)],
    segment: &SegmentCodegen,
    is_native_call: impl Fn(&Instruction) -> bool,
) {
    writeln!(
        out,
        "#define STEP_ACCESS {STEP_ACCESS}U\n#define STEP_STORE {STORE}U"
    )
    .unwrap();

    writeln!(
        out,
        "typedef struct {{ uint64_t start, end; }} StepNopRange;"
    )
    .unwrap();
    writeln!(out, "#define STEP_NOP_COUNT {}U", nop_ranges.len()).unwrap();
    if nop_ranges.is_empty() {
        out.push_str("static const StepNopRange step_nops[1] = {{0, 0}};\n");
    } else {
        out.push_str("static const StepNopRange step_nops[] = {\n");
        for &(start, end) in nop_ranges {
            writeln!(out, "{{{},{}}},", literal(start), literal(end)).unwrap();
        }
        out.push_str("};\n");
    }

    let mut halt_pcs: Vec<u64> = ordinary
        .iter()
        .filter_map(|&(_, inst)| {
            matches!(
                inst.source_instruction().kind(),
                Kind::JoltSuccess | Kind::EBREAK
            )
            .then_some(inst.address())
        })
        .collect();
    halt_pcs.sort_unstable();
    halt_pcs.dedup();
    writeln!(out, "#define STEP_HALT_COUNT {}U", halt_pcs.len()).unwrap();
    if halt_pcs.is_empty() {
        out.push_str("static const uint64_t step_halt_pcs[1] = {0};\n");
    } else {
        out.push_str("static const uint64_t step_halt_pcs[] = {\n");
        for pc in halt_pcs {
            writeln!(out, "{},", literal(pc)).unwrap();
        }
        out.push_str("};\n");
    }

    let mut entries: Vec<(u64, u32, i32, u32)> = Vec::new();
    for &(start, end) in blocks {
        if end - start <= 1 {
            continue;
        }
        for (j, &(index, instruction)) in ordinary[start..end].iter().enumerate() {
            let is_last = j + 1 == end - start;
            let source = instruction.source_instruction();
            let o = source.row().operands;
            let pc = instruction.address();
            let op = step_opcode(instruction, is_native_call(instruction)).unwrap_or(0);
            let rd = u32::from(o.rd.unwrap_or(0)) & 31;
            let rs1 = u32::from(o.rs1.unwrap_or(0)) & 31;
            let rs2 = u32::from(o.rs2.unwrap_or(0)) & 31;
            // Memory instructions need only a base and one value register.
            // Pack the straddle selector in the remaining register field.
            let (rd, rs2) = if op >= STEP_ACCESS {
                const { assert!(AccessKind::ALL.len() <= 32) };
                let store = op & STORE != 0;
                let kind = source_kind(source.kind(), if store { 0 } else { rd as u8 });
                (
                    if store { rs2 } else { rd },
                    kind.map_or(0, |k| k.index() as u32),
                )
            } else {
                (rd, rs2)
            };
            let domain = segment.domain(pc).map_or(NO_DOMAIN_U32, u32::from) & 511;
            // Control transfers always end a block. Only they need a self-jump flag.
            let end_or_repeat = if (55..=62).contains(&op) {
                instruction
                    .try_jolt_instruction_row()
                    .is_ok_and(|row| row.self_jump_repeats())
            } else {
                is_last
            };
            let meta = u32::from(op)
                | (rd << 7)
                | (rs1 << 12)
                | (rs2 << 17)
                | (domain << 22)
                | (u32::from(end_or_repeat) << 31);
            entries.push((pc, index as u32, o.imm as i32, meta));
        }
    }
    entries.sort_unstable_by_key(|&(pc, _, _, _)| pc);

    let dense_slots = match (entries.first(), entries.last()) {
        (Some(&(first, _, _, _)), Some(&(last, _, _, _))) => {
            let span = last.wrapping_sub(first);
            let count = (span >> 2).saturating_add(1);
            if span.trailing_zeros() >= 2 && count <= MAX_DENSE_STEP_SLOTS as u64 {
                Some((first, count as usize))
            } else {
                None
            }
        }
        _ => None,
    };

    writeln!(out, "#define STEP_INVALID_META {}U", STEP_INVALID_META).unwrap();
    if let Some((text_base, slots)) = dense_slots {
        writeln!(out, "#define STEP_DENSE 1").unwrap();
        writeln!(out, "#define STEP_TEXT_BASE {}", literal(text_base)).unwrap();
        writeln!(out, "#define STEP_PC_IS_U32 1").unwrap();
        writeln!(out, "#define STEP_INST_COUNT {}U", slots).unwrap();
        out.push_str("typedef struct { int32_t imm; uint32_t meta; } StepInst;\n");
        let mut table = vec![(0_i32, STEP_INVALID_META); slots];
        let mut sites = Vec::new();
        for (pc, site, imm, meta) in entries {
            let slot = ((pc - text_base) >> 2) as usize;
            table[slot] = (imm, meta);
            if meta & 127 >= u32::from(STEP_ACCESS) {
                sites.push((slot as u32, site));
            }
        }
        out.push_str("static const StepInst step_table[] = {\n");
        for (imm, meta) in table {
            writeln!(out, "{{{imm},{meta}U}},").unwrap();
        }
        out.push_str("};\n");
        // A gap in the ELF can break the relation between a PC and its callback index.
        let bias = sites
            .first()
            .map_or(0, |&(slot, site)| site.wrapping_sub(slot));
        if sites
            .iter()
            .all(|&(slot, site)| site.wrapping_sub(slot) == bias)
        {
            writeln!(out, "#define STEP_SITE(pos) ((uint32_t)(pos) + {bias}U)").unwrap();
        } else {
            out.push_str("static const uint32_t step_sites[STEP_INST_COUNT] = {\n");
            for (slot, site) in sites {
                writeln!(out, "[{slot}] = {site}U,").unwrap();
            }
            out.push_str("};\n#define STEP_SITE(pos) step_sites[(pos)]\n");
        }
    } else {
        let (text_base, pc_is_u32) = match (entries.first(), entries.last()) {
            (Some(&(first, _, _, _)), Some(&(last, _, _, _))) => {
                (first, last.wrapping_sub(first) <= u64::from(u32::MAX))
            }
            _ => (0, true),
        };
        out.push_str("#define STEP_DENSE 0\n#define STEP_SITE(pos) step_table[(pos)].site\n");
        writeln!(out, "#define STEP_TEXT_BASE {}", literal(text_base)).unwrap();
        writeln!(out, "#define STEP_PC_IS_U32 {}", u8::from(pc_is_u32)).unwrap();
        writeln!(out, "#define STEP_INST_COUNT {}U", entries.len()).unwrap();
        if pc_is_u32 {
            out.push_str(
                "typedef struct { uint32_t pc_off; uint32_t site; int32_t imm; uint32_t meta; } StepInst;\n",
            );
        } else {
            out.push_str(
                "typedef struct { uint64_t pc_off; uint32_t site; int32_t imm; uint32_t meta; } StepInst;\n",
            );
        }
        if entries.is_empty() {
            out.push_str("static const StepInst step_table[1] = {{0,0,0,0}};\n");
        } else {
            out.push_str("static const StepInst step_table[] = {\n");
            for (pc, site, imm, meta) in entries {
                let off = pc - text_base;
                if pc_is_u32 {
                    writeln!(out, "{{{off}U,{site}U,{imm},{meta}U}},").unwrap();
                } else {
                    writeln!(out, "{{{},{site}U,{imm},{meta}U}},", literal(off)).unwrap();
                }
            }
            out.push_str("};\n");
        }
    }
}
