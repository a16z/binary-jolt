use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    fmt::Write,
};

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_isa::{BinaryMultiply, PortCall, INSTRUCTION_BYTES};
use common::constants::RAM_START_ADDRESS;
use jolt_riscv::SourceInstructionKind as Kind;
use tracer::instruction::Instruction;

use super::super::{access::width, segment::SegmentCodegen};
use super::step::{access_flags, NO_DOMAIN_U32};
use crate::transpile::TranspileError;

// Bound the amount of interpreter work when a checkpoint splits a block.
pub(super) const X86_MAX_BB_LEN: usize = 8;
const MAX_JTAB_SLOTS: usize = 4_000_000;
const BLOCKS_PER_SHARD: usize = 4096;

// Frame layout relative to `rbp = rsp_base + 128` (`FRAME_SIZE = 504`).
const FRAME_SIZE: i32 = 504;
const OFF_LOAD_LO: i32 = 0;
const OFF_LOAD_WORDS: i32 = 8;
const OFF_LOAD_SPAN: i32 = 16;
const OFF_STORE_LO_FAST: i32 = 24;
const OFF_STORE_WORDS_FAST: i32 = 32;
const OFF_STORE_SPAN_FAST: i32 = 40;
const OFF_STORE_REL_BIAS: i32 = 48;
const OFF_REL_WORD_BIAS: i32 = 56;
const OFF_EXTRA_SPILL: i32 = 64;
const OFF_DIRTY_MARKS: i32 = 72;
const OFF_COUNTS: i32 = 80;
const OFF_SHADOW_DEPTH: i32 = 88;
const OFF_CENSUS_NZ_BASE: i32 = 96;
const OFF_RSP_BASE: i32 = 104;
const OFF_SEG: i32 = 112;
const OFF_BASE: i32 = 120;
const OFF_STATE: i32 = 184;
const OFF_BUDGET: i32 = 192;
const OFF_START_ROW: i32 = 200;
const OFF_COLD_A: i32 = 208;
const OFF_BASE_MEM: i32 = 216;
const OFF_LOADED: i32 = 240;
const OFF_COLD_DESC: i32 = 248;
const OFF_BASES: i32 = 256;
const OFF_SAVE_REGS: i32 = 280;
const OFF_COLD_B: i32 = 328;
const OFF_IO0_LO: i32 = 336;
const OFF_IO0_SPAN: i32 = 344;
const OFF_IO0_PTR: i32 = 352;
const OFF_BATCH: i32 = 360;
const OFF_BATCH_PC: i32 = 368;

const OFF_SEG_RAM_WORDS: i32 = 0;
const OFF_SEG_RAM_SPAN: i32 = 8;
const OFF_SEG_STORE_LO: i32 = 32;
const OFF_SEG_STORE_WORDS: i32 = 40;
const OFF_SEG_STORE_SPAN: i32 = 48;
const OFF_SEG_RAM_WORD_BIAS: i32 = 72;
const OFF_SEG_COUNTS: i32 = 80;
const OFF_SEG_TAPE: i32 = 88;
const OFF_SEG_DIRTY_MARKS: i32 = 96;
const OFF_SEG_CENSUS: i32 = 104;
const OFF_SEG_CALLS: i32 = 112;
const OFF_SEG_DATA_LO: i32 = 168;
const OFF_SEG_DATA_HI: i32 = 176;
const OFF_SEG_IO0: i32 = 184;
const OFF_CENSUS_STRADDLES: i32 = 16;
const OFF_CENSUS_HI_WORD: i32 = 32;
const OFF_CENSUS_NZ: i32 = 48;

pub(super) struct StructOffsets {
    pub ram: i32,
    pub min_addr: i32,
    pub max_addr: i32,
    pub source_row: i32,
    pub seg: i32,
    pub lowest: i32,
}

impl StructOffsets {
    pub(super) fn compute() -> Self {
        let m = MOpcode::ALL.len() as i32;
        let node_size = (m + 6) * 8;
        Self {
            ram: (m + 1) * 8,
            min_addr: (m + 4) * 8,
            max_addr: (m + 5) * 8,
            source_row: node_size + 8,
            seg: node_size + 16,
            lowest: node_size + 48,
        }
    }
}

#[derive(Clone, Copy)]
struct PhysReg {
    r64: &'static str,
    r32: &'static str,
    r16: &'static str,
    r8: &'static str,
}

// r15 holds the highest observed word relative to r14, or -1 before the first access.
// The C helpers preserve it across calls. Changes to the RAM window rebase it.
const PINNED_POOL: [PhysReg; 7] = [
    PhysReg {
        r64: "rbx",
        r32: "ebx",
        r16: "bx",
        r8: "bl",
    },
    PhysReg {
        r64: "rsi",
        r32: "esi",
        r16: "si",
        r8: "sil",
    },
    PhysReg {
        r64: "rdi",
        r32: "edi",
        r16: "di",
        r8: "dil",
    },
    PhysReg {
        r64: "r8",
        r32: "r8d",
        r16: "r8w",
        r8: "r8b",
    },
    PhysReg {
        r64: "r9",
        r32: "r9d",
        r16: "r9w",
        r8: "r9b",
    },
    PhysReg {
        r64: "r10",
        r32: "r10d",
        r16: "r10w",
        r8: "r10b",
    },
    PhysReg {
        r64: "r11",
        r32: "r11d",
        r16: "r11w",
        r8: "r11b",
    },
];

#[derive(Clone, Copy)]
enum RegLoc {
    Zero,
    Pinned(PhysReg),
    Spilled(i32),
}

pub(super) struct RegMap {
    locs: [RegLoc; 32],
}

impl RegMap {
    pub(super) fn from_instructions(ordinary: &[(usize, &Instruction)]) -> Self {
        let mut counts = [0_u64; 32];
        for &(_, inst) in ordinary {
            let o = inst.source_instruction().row().operands;
            for r in [o.rs1, o.rs2, o.rd].into_iter().flatten() {
                if (1..32).contains(&r) {
                    counts[usize::from(r)] += 1;
                }
            }
        }
        // Static counts underweight the temporaries in the guest dispatch loop.
        let mut regs: Vec<usize> = (1..32).collect();
        regs.sort_by_key(|&r| {
            let hot = matches!(r, 2 | 5..=7 | 10 | 11 | 13 | 17);
            Reverse((hot && counts[r] != 0, counts[r]))
        });

        let mut locs = [RegLoc::Zero; 32];
        for (rank, &r) in regs.iter().enumerate() {
            locs[r] = if let Some(&reg) = PINNED_POOL.get(rank) {
                RegLoc::Pinned(reg)
            } else if rank == PINNED_POOL.len() {
                RegLoc::Spilled(OFF_EXTRA_SPILL)
            } else if rank < 24 {
                // 16 hot spilled registers in [rbp - 128 .. rbp - 8] (disp8).
                RegLoc::Spilled(-128 + ((rank - 8) as i32) * 8)
            } else {
                // 7 coldest spilled registers in [rbp + 128 .. rbp + 176].
                RegLoc::Spilled(128 + ((rank - 24) as i32) * 8)
            };
        }
        Self { locs }
    }

    fn loc(&self, r: u8) -> RegLoc {
        self.locs
            .get(usize::from(r))
            .copied()
            .unwrap_or(RegLoc::Zero)
    }
}

fn disp(off: i32) -> String {
    if off >= 0 {
        format!("+{off}")
    } else {
        format!("{off}")
    }
}

fn mem64(off: i32) -> String {
    format!("qword ptr [rbp{}]", disp(off))
}

fn mem32(off: i32) -> String {
    format!("dword ptr [rbp{}]", disp(off))
}

fn mem16(off: i32) -> String {
    format!("word ptr [rbp{}]", disp(off))
}

fn mem8(off: i32) -> String {
    format!("byte ptr [rbp{}]", disp(off))
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_load_imm(out: &mut String, r64: &str, r32: &str, val: u64) {
    if val == 0 {
        writeln!(out, "xor {r32},{r32}").unwrap();
    } else if val <= u64::from(u32::MAX) {
        writeln!(out, "mov {r32},{val}").unwrap();
    } else if let Ok(v32) = i32::try_from(val as i64) {
        writeln!(out, "mov {r64},{v32}").unwrap();
    } else {
        writeln!(out, "movabs {r64},{val}").unwrap();
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_load_reg(out: &mut String, dst64: &str, dst32: &str, loc: RegLoc) {
    match loc {
        RegLoc::Zero => writeln!(out, "xor {dst32},{dst32}").unwrap(),
        RegLoc::Pinned(p) => {
            if p.r64 != dst64 {
                writeln!(out, "mov {dst64},{}", p.r64).unwrap();
            }
        }
        RegLoc::Spilled(off) => writeln!(out, "mov {dst64},{}", mem64(off)).unwrap(),
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_load_reg32(out: &mut String, dst32: &str, loc: RegLoc) {
    match loc {
        RegLoc::Zero => writeln!(out, "xor {dst32},{dst32}").unwrap(),
        RegLoc::Pinned(p) => {
            if p.r32 != dst32 {
                writeln!(out, "mov {dst32},{}", p.r32).unwrap();
            }
        }
        RegLoc::Spilled(off) => writeln!(out, "mov {dst32},{}", mem32(off)).unwrap(),
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_store_reg(out: &mut String, loc: RegLoc, src64: &str) {
    match loc {
        RegLoc::Zero => {}
        RegLoc::Pinned(p) => {
            if p.r64 != src64 {
                writeln!(out, "mov {},{src64}", p.r64).unwrap();
            }
        }
        RegLoc::Spilled(off) => writeln!(out, "mov {},{src64}", mem64(off)).unwrap(),
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_store_imm(out: &mut String, loc: RegLoc, val: u64) {
    match loc {
        RegLoc::Zero => {}
        RegLoc::Pinned(p) => emit_load_imm(out, p.r64, p.r32, val),
        RegLoc::Spilled(off) => {
            if let Ok(v32) = i32::try_from(val as i64) {
                writeln!(out, "mov {},{v32}", mem64(off)).unwrap();
            } else {
                emit_load_imm(out, "rax", "eax", val);
                writeln!(out, "mov {},rax", mem64(off)).unwrap();
            }
        }
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_count(out: &mut String, domain: Option<u8>) {
    if let Some(d) = domain {
        let off = i32::from(d) * 8;
        writeln!(
            out,
            "mov rdx,{}\ninc qword ptr [rdx+{off}]",
            mem64(OFF_COUNTS)
        )
        .unwrap();
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_ea(out: &mut String, rs1: RegLoc, imm: i64, sub_const: u64) {
    let combined = (imm as u64).wrapping_sub(sub_const) as i64;
    match rs1 {
        RegLoc::Zero => emit_load_imm(out, "rax", "eax", combined as u64),
        RegLoc::Pinned(p) => {
            if let Ok(d32) = i32::try_from(combined) {
                if d32 == 0 {
                    writeln!(out, "mov rax,{}", p.r64).unwrap();
                } else {
                    writeln!(out, "lea rax,[{}{}]", p.r64, disp(d32)).unwrap();
                }
            } else {
                if let Ok(i32_imm) = i32::try_from(imm) {
                    if i32_imm == 0 {
                        writeln!(out, "mov rax,{}", p.r64).unwrap();
                    } else {
                        writeln!(out, "lea rax,[{}{}]", p.r64, disp(i32_imm)).unwrap();
                    }
                } else {
                    emit_load_imm(out, "rax", "eax", imm as u64);
                    writeln!(out, "add rax,{}", p.r64).unwrap();
                }
                if sub_const != 0 {
                    emit_load_imm(out, "rdx", "edx", sub_const);
                    out.push_str("sub rax,rdx\n");
                }
            }
        }
        RegLoc::Spilled(off) => {
            writeln!(out, "mov rax,{}", mem64(off)).unwrap();
            if let Ok(d32) = i32::try_from(combined) {
                if d32 != 0 {
                    writeln!(out, "add rax,{d32}").unwrap();
                }
            } else {
                if let Ok(i32_imm) = i32::try_from(imm) {
                    if i32_imm != 0 {
                        writeln!(out, "add rax,{i32_imm}").unwrap();
                    }
                } else {
                    emit_load_imm(out, "rdx", "edx", imm as u64);
                    out.push_str("add rax,rdx\n");
                }
                if sub_const != 0 {
                    emit_load_imm(out, "rdx", "edx", sub_const);
                    out.push_str("sub rax,rdx\n");
                }
            }
        }
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_edge(
    out: &mut String,
    dest: u64,
    next_block_pc: Option<u64>,
    block_starts: &HashMap<u64, usize>,
) {
    if next_block_pc == Some(dest) && block_starts.contains_key(&dest) {
        return;
    }
    if let Some(&idx) = block_starts.get(&dest) {
        writeln!(out, "jmp jolt_b_{idx}").unwrap();
    } else {
        emit_load_imm(out, "rcx", "ecx", dest);
        out.push_str("jmp jolt_x86_dispatch\n");
    }
}

fn jcc_name(kind: Kind) -> Option<&'static str> {
    match kind {
        Kind::BEQ => Some("je"),
        Kind::BNE => Some("jne"),
        Kind::BLT => Some("jl"),
        Kind::BGE => Some("jge"),
        Kind::BLTU => Some("jb"),
        Kind::BGEU => Some("jae"),
        _ => None,
    }
}

fn invert_jcc(cc: &'static str) -> &'static str {
    match cc {
        "je" => "jne",
        "jne" => "je",
        "jl" => "jge",
        "jge" => "jl",
        "jb" => "jae",
        "jae" => "jb",
        _ => unreachable!(),
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_cmp(out: &mut String, rs1: RegLoc, rs2: RegLoc) {
    match (rs1, rs2) {
        (RegLoc::Pinned(p1), RegLoc::Pinned(p2)) => {
            writeln!(out, "cmp {},{}", p1.r64, p2.r64).unwrap();
        }
        (RegLoc::Pinned(p1), RegLoc::Spilled(o2)) => {
            writeln!(out, "cmp {},{}", p1.r64, mem64(o2)).unwrap();
        }
        (RegLoc::Pinned(p1), RegLoc::Zero) => writeln!(out, "test {},{}", p1.r64, p1.r64).unwrap(),
        (RegLoc::Spilled(o1), RegLoc::Pinned(p2)) => {
            writeln!(out, "cmp {},{}", mem64(o1), p2.r64).unwrap();
        }
        (RegLoc::Spilled(o1), RegLoc::Zero) => writeln!(out, "cmp {},0", mem64(o1)).unwrap(),
        (RegLoc::Spilled(o1), RegLoc::Spilled(o2)) => {
            writeln!(out, "mov rax,{}\ncmp rax,{}", mem64(o1), mem64(o2)).unwrap();
        }
        (RegLoc::Zero, RegLoc::Zero) => out.push_str("xor eax,eax\ncmp rax,0\n"),
        (RegLoc::Zero, RegLoc::Pinned(p2)) => {
            writeln!(out, "xor eax,eax\ncmp rax,{}", p2.r64).unwrap();
        }
        (RegLoc::Zero, RegLoc::Spilled(o2)) => {
            writeln!(out, "xor eax,eax\ncmp rax,{}", mem64(o2)).unwrap();
        }
    }
}

fn is_alu_kind(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::FENCE
            | Kind::LUI
            | Kind::AUIPC
            | Kind::ADDI
            | Kind::ADD
            | Kind::SUB
            | Kind::ADDIW
            | Kind::ADDW
            | Kind::SUBW
            | Kind::AND
            | Kind::OR
            | Kind::XOR
            | Kind::ANDI
            | Kind::ORI
            | Kind::XORI
            | Kind::SLT
            | Kind::SLTU
            | Kind::SLTI
            | Kind::SLTIU
            | Kind::SLLI
            | Kind::SRLI
            | Kind::SRAI
            | Kind::SLL
            | Kind::SRL
            | Kind::SRA
            | Kind::SLLIW
            | Kind::SRLIW
            | Kind::SRAIW
            | Kind::SLLW
            | Kind::SRLW
            | Kind::SRAW
            | Kind::MUL
            | Kind::MULW
            | Kind::MULH
            | Kind::MULHU
            | Kind::MULHSU
            | Kind::DIV
            | Kind::REM
            | Kind::DIVU
            | Kind::REMU
            | Kind::DIVW
            | Kind::REMW
            | Kind::DIVUW
            | Kind::REMUW
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "decoded operands and output target for one ALU instruction"
)]
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_alu(
    out: &mut String,
    kind: Kind,
    pc: u64,
    rd: RegLoc,
    rs1: RegLoc,
    rs2: RegLoc,
    imm: i64,
    label_id: usize,
) -> bool {
    if !is_alu_kind(kind) {
        return false;
    }
    if matches!(rd, RegLoc::Zero) {
        return true;
    }
    let imm32 = imm as i32;
    match kind {
        Kind::FENCE => {}
        Kind::LUI => emit_store_imm(out, rd, imm as u64),
        Kind::AUIPC => emit_store_imm(out, rd, pc.wrapping_add(imm as u64)),
        Kind::ADDI => match (rd, rs1, imm32) {
            (_, RegLoc::Zero, _) => emit_store_imm(out, rd, imm as u64),
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), 0) => {
                if pd.r64 != p1.r64 {
                    writeln!(out, "mov {},{}", pd.r64, p1.r64).unwrap();
                }
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), d) => {
                writeln!(out, "lea {},[{}{}]", pd.r64, p1.r64, disp(d)).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), d) => {
                writeln!(out, "mov {},{}", pd.r64, mem64(o1)).unwrap();
                if d != 0 {
                    writeln!(out, "add {},{d}", pd.r64).unwrap();
                }
            }
            (RegLoc::Spilled(od), RegLoc::Pinned(p1), 0) => {
                writeln!(out, "mov {},{}", mem64(od), p1.r64).unwrap();
            }
            (RegLoc::Spilled(od), RegLoc::Spilled(o1), d) if od == o1 => {
                if d != 0 {
                    writeln!(out, "add {},{d}", mem64(od)).unwrap();
                }
            }
            _ => {
                emit_load_reg(out, "rax", "eax", rs1);
                if imm32 != 0 {
                    writeln!(out, "add rax,{imm32}").unwrap();
                }
                emit_store_reg(out, rd, "rax");
            }
        },
        Kind::ADD => match (rd, rs1, rs2) {
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) => {
                writeln!(out, "lea {},[{}+{}]", pd.r64, p1.r64, p2.r64).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) if pd.r64 == p1.r64 => {
                writeln!(out, "add {},{}", pd.r64, mem64(o2)).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) if pd.r64 == p2.r64 => {
                writeln!(out, "add {},{}", pd.r64, mem64(o1)).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) => {
                writeln!(
                    out,
                    "mov {},{}\nadd {},{}",
                    pd.r64,
                    p1.r64,
                    pd.r64,
                    mem64(o2)
                )
                .unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) => {
                writeln!(
                    out,
                    "mov {},{}\nadd {},{}",
                    pd.r64,
                    p2.r64,
                    pd.r64,
                    mem64(o1)
                )
                .unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Spilled(o2)) => {
                writeln!(
                    out,
                    "mov {},{}\nadd {},{}",
                    pd.r64,
                    mem64(o1),
                    pd.r64,
                    mem64(o2)
                )
                .unwrap();
            }
            (RegLoc::Spilled(od), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) if od == o1 => {
                writeln!(out, "add {},{}", mem64(od), p2.r64).unwrap();
            }
            (RegLoc::Spilled(od), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) if od == o2 => {
                writeln!(out, "add {},{}", mem64(od), p1.r64).unwrap();
            }
            (_, RegLoc::Zero, _) => {
                emit_load_reg(out, "rax", "eax", rs2);
                emit_store_reg(out, rd, "rax");
            }
            (_, _, RegLoc::Zero) => {
                emit_load_reg(out, "rax", "eax", rs1);
                emit_store_reg(out, rd, "rax");
            }
            _ => {
                emit_load_reg(out, "rax", "eax", rs1);
                match rs2 {
                    RegLoc::Pinned(p2) => writeln!(out, "add rax,{}", p2.r64).unwrap(),
                    RegLoc::Spilled(o2) => writeln!(out, "add rax,{}", mem64(o2)).unwrap(),
                    RegLoc::Zero => {}
                }
                emit_store_reg(out, rd, "rax");
            }
        },
        Kind::SUB => match (rd, rs1, rs2) {
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) if pd.r64 == p1.r64 => {
                writeln!(out, "sub {},{}", pd.r64, p2.r64).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) if pd.r64 == p1.r64 => {
                writeln!(out, "sub {},{}", pd.r64, mem64(o2)).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) if pd.r64 != p2.r64 => {
                writeln!(out, "mov {},{}\nsub {},{}", pd.r64, p1.r64, pd.r64, p2.r64).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) => {
                writeln!(
                    out,
                    "mov {},{}\nsub {},{}",
                    pd.r64,
                    p1.r64,
                    pd.r64,
                    mem64(o2)
                )
                .unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) if pd.r64 != p2.r64 => {
                writeln!(
                    out,
                    "mov {},{}\nsub {},{}",
                    pd.r64,
                    mem64(o1),
                    pd.r64,
                    p2.r64
                )
                .unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Spilled(o2)) => {
                writeln!(
                    out,
                    "mov {},{}\nsub {},{}",
                    pd.r64,
                    mem64(o1),
                    pd.r64,
                    mem64(o2)
                )
                .unwrap();
            }
            (RegLoc::Spilled(od), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) if od == o1 => {
                writeln!(out, "sub {},{}", mem64(od), p2.r64).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Zero, RegLoc::Pinned(p2)) if pd.r64 == p2.r64 => {
                writeln!(out, "neg {}", pd.r64).unwrap();
            }
            _ => {
                emit_load_reg(out, "rax", "eax", rs1);
                match rs2 {
                    RegLoc::Pinned(p2) => writeln!(out, "sub rax,{}", p2.r64).unwrap(),
                    RegLoc::Spilled(o2) => writeln!(out, "sub rax,{}", mem64(o2)).unwrap(),
                    RegLoc::Zero => {}
                }
                emit_store_reg(out, rd, "rax");
            }
        },
        Kind::ADDIW => match (rd, rs1) {
            (_, RegLoc::Zero) => emit_store_imm(out, rd, i64::from(imm32) as u64),
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1)) if pd.r64 == p1.r64 => {
                if imm32 != 0 {
                    writeln!(out, "add {},{imm32}", pd.r32).unwrap();
                }
                writeln!(out, "movsxd {},{}", pd.r64, pd.r32).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1)) => {
                if imm32 == 0 {
                    writeln!(out, "movsxd {},{}", pd.r64, p1.r32).unwrap();
                } else {
                    writeln!(
                        out,
                        "lea {},[{}{}]\nmovsxd {},{}",
                        pd.r32,
                        p1.r64,
                        disp(imm32),
                        pd.r64,
                        pd.r32
                    )
                    .unwrap();
                }
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1)) => {
                if imm32 == 0 {
                    writeln!(out, "movsxd {},{}", pd.r64, mem32(o1)).unwrap();
                } else {
                    writeln!(
                        out,
                        "mov {},{}\nadd {},{imm32}\nmovsxd {},{}",
                        pd.r32,
                        mem32(o1),
                        pd.r32,
                        pd.r64,
                        pd.r32
                    )
                    .unwrap();
                }
            }
            _ => {
                emit_load_reg32(out, "eax", rs1);
                if imm32 != 0 {
                    writeln!(out, "add eax,{imm32}").unwrap();
                }
                out.push_str("movsxd rax,eax\n");
                emit_store_reg(out, rd, "rax");
            }
        },
        Kind::ADDW => match (rd, rs1, rs2) {
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) => {
                writeln!(
                    out,
                    "lea {},[{}+{}]\nmovsxd {},{}",
                    pd.r32, p1.r64, p2.r64, pd.r64, pd.r32
                )
                .unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) if pd.r64 == p1.r64 => {
                writeln!(
                    out,
                    "add {},{}\nmovsxd {},{}",
                    pd.r32,
                    mem32(o2),
                    pd.r64,
                    pd.r32
                )
                .unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) if pd.r64 == p2.r64 => {
                writeln!(
                    out,
                    "add {},{}\nmovsxd {},{}",
                    pd.r32,
                    mem32(o1),
                    pd.r64,
                    pd.r32
                )
                .unwrap();
            }
            _ => {
                emit_load_reg32(out, "eax", rs1);
                match rs2 {
                    RegLoc::Pinned(p2) => writeln!(out, "add eax,{}", p2.r32).unwrap(),
                    RegLoc::Spilled(o2) => writeln!(out, "add eax,{}", mem32(o2)).unwrap(),
                    RegLoc::Zero => {}
                }
                out.push_str("movsxd rax,eax\n");
                emit_store_reg(out, rd, "rax");
            }
        },
        Kind::SUBW => match (rd, rs1, rs2) {
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) if pd.r64 == p1.r64 => {
                writeln!(
                    out,
                    "sub {},{}\nmovsxd {},{}",
                    pd.r32, p2.r32, pd.r64, pd.r32
                )
                .unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) if pd.r64 == p1.r64 => {
                writeln!(
                    out,
                    "sub {},{}\nmovsxd {},{}",
                    pd.r32,
                    mem32(o2),
                    pd.r64,
                    pd.r32
                )
                .unwrap();
            }
            _ => {
                emit_load_reg32(out, "eax", rs1);
                match rs2 {
                    RegLoc::Pinned(p2) => writeln!(out, "sub eax,{}", p2.r32).unwrap(),
                    RegLoc::Spilled(o2) => writeln!(out, "sub eax,{}", mem32(o2)).unwrap(),
                    RegLoc::Zero => {}
                }
                out.push_str("movsxd rax,eax\n");
                emit_store_reg(out, rd, "rax");
            }
        },
        Kind::AND | Kind::OR | Kind::XOR => {
            let op = match kind {
                Kind::AND => "and",
                Kind::OR => "or",
                _ => "xor",
            };
            match (rd, rs1, rs2) {
                (_, RegLoc::Zero, _) | (_, _, RegLoc::Zero) if kind == Kind::AND => {
                    emit_store_imm(out, rd, 0);
                }
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2))
                    if pd.r64 == p1.r64 =>
                {
                    writeln!(out, "{op} {},{}", pd.r64, p2.r64).unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2))
                    if pd.r64 == p2.r64 =>
                {
                    writeln!(out, "{op} {},{}", pd.r64, p1.r64).unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) => {
                    writeln!(out, "mov {},{}\n{op} {},{}", pd.r64, p1.r64, pd.r64, p2.r64).unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2))
                    if pd.r64 == p1.r64 =>
                {
                    writeln!(out, "{op} {},{}", pd.r64, mem64(o2)).unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Pinned(p2))
                    if pd.r64 == p2.r64 =>
                {
                    writeln!(out, "{op} {},{}", pd.r64, mem64(o1)).unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) => {
                    writeln!(
                        out,
                        "mov {},{}\n{op} {},{}",
                        pd.r64,
                        p1.r64,
                        pd.r64,
                        mem64(o2)
                    )
                    .unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) => {
                    writeln!(
                        out,
                        "mov {},{}\n{op} {},{}",
                        pd.r64,
                        p2.r64,
                        pd.r64,
                        mem64(o1)
                    )
                    .unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Spilled(o2)) => {
                    writeln!(
                        out,
                        "mov {},{}\n{op} {},{}",
                        pd.r64,
                        mem64(o1),
                        pd.r64,
                        mem64(o2)
                    )
                    .unwrap();
                }
                (RegLoc::Spilled(od), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) if od == o1 => {
                    writeln!(out, "{op} {},{}", mem64(od), p2.r64).unwrap();
                }
                (RegLoc::Spilled(od), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) if od == o2 => {
                    writeln!(out, "{op} {},{}", mem64(od), p1.r64).unwrap();
                }
                _ => {
                    emit_load_reg(out, "rax", "eax", rs1);
                    match rs2 {
                        RegLoc::Pinned(p2) => writeln!(out, "{op} rax,{}", p2.r64).unwrap(),
                        RegLoc::Spilled(o2) => writeln!(out, "{op} rax,{}", mem64(o2)).unwrap(),
                        RegLoc::Zero => {}
                    }
                    emit_store_reg(out, rd, "rax");
                }
            }
        }
        Kind::ANDI | Kind::ORI | Kind::XORI => {
            let op = match kind {
                Kind::ANDI => "and",
                Kind::ORI => "or",
                _ => "xor",
            };
            match (rd, rs1) {
                (_, RegLoc::Zero) => {
                    let v = if kind == Kind::ANDI { 0 } else { imm as u64 };
                    emit_store_imm(out, rd, v);
                }
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1)) if pd.r64 == p1.r64 => {
                    writeln!(out, "{op} {},{imm32}", pd.r64).unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1)) => {
                    writeln!(out, "mov {},{}\n{op} {},{imm32}", pd.r64, p1.r64, pd.r64).unwrap();
                }
                (RegLoc::Pinned(pd), RegLoc::Spilled(o1)) => {
                    writeln!(out, "mov {},{}\n{op} {},{imm32}", pd.r64, mem64(o1), pd.r64).unwrap();
                }
                (RegLoc::Spilled(od), RegLoc::Spilled(o1)) if od == o1 => {
                    writeln!(out, "{op} {},{imm32}", mem64(od)).unwrap();
                }
                _ => {
                    emit_load_reg(out, "rax", "eax", rs1);
                    writeln!(out, "{op} rax,{imm32}").unwrap();
                    emit_store_reg(out, rd, "rax");
                }
            }
        }
        Kind::SLT | Kind::SLTU => {
            let setcc = if kind == Kind::SLT { "setl" } else { "setb" };
            out.push_str("xor edx,edx\n");
            emit_cmp(out, rs1, rs2);
            writeln!(out, "{setcc} dl").unwrap();
            emit_store_reg(out, rd, "rdx");
        }
        Kind::SLTI | Kind::SLTIU => {
            let setcc = if kind == Kind::SLTI { "setl" } else { "setb" };
            match rs1 {
                RegLoc::Zero => {
                    let v = if kind == Kind::SLTI {
                        u64::from(0_i64 < imm)
                    } else {
                        u64::from(0_u64 < (imm as u64))
                    };
                    emit_store_imm(out, rd, v);
                }
                RegLoc::Pinned(p1) => {
                    writeln!(out, "xor edx,edx\ncmp {},{imm32}\n{setcc} dl", p1.r64).unwrap();
                    emit_store_reg(out, rd, "rdx");
                }
                RegLoc::Spilled(o1) => {
                    writeln!(out, "xor edx,edx\ncmp {},{imm32}\n{setcc} dl", mem64(o1)).unwrap();
                    emit_store_reg(out, rd, "rdx");
                }
            }
        }
        Kind::SLLI | Kind::SRLI | Kind::SRAI => {
            let shamt = (imm as u64) & 63;
            let op = match kind {
                Kind::SLLI => "shl",
                Kind::SRLI => "shr",
                _ => "sar",
            };
            match (rd, rs1) {
                (_, RegLoc::Zero) => emit_store_imm(out, rd, 0),
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1)) if pd.r64 == p1.r64 => {
                    if shamt != 0 {
                        writeln!(out, "{op} {},{shamt}", pd.r64).unwrap();
                    }
                }
                (RegLoc::Pinned(pd), RegLoc::Pinned(p1)) => {
                    writeln!(out, "mov {},{}", pd.r64, p1.r64).unwrap();
                    if shamt != 0 {
                        writeln!(out, "{op} {},{shamt}", pd.r64).unwrap();
                    }
                }
                (RegLoc::Pinned(pd), RegLoc::Spilled(o1)) => {
                    writeln!(out, "mov {},{}", pd.r64, mem64(o1)).unwrap();
                    if shamt != 0 {
                        writeln!(out, "{op} {},{shamt}", pd.r64).unwrap();
                    }
                }
                (RegLoc::Spilled(od), RegLoc::Spilled(o1)) if od == o1 => {
                    if shamt != 0 {
                        writeln!(out, "{op} {},{shamt}", mem64(od)).unwrap();
                    }
                }
                _ => {
                    emit_load_reg(out, "rax", "eax", rs1);
                    if shamt != 0 {
                        writeln!(out, "{op} rax,{shamt}").unwrap();
                    }
                    emit_store_reg(out, rd, "rax");
                }
            }
        }
        Kind::SLL | Kind::SRL | Kind::SRA => {
            let op = match kind {
                Kind::SLL => "shlx",
                Kind::SRL => "shrx",
                _ => "sarx",
            };
            match (rs1, rs2) {
                (RegLoc::Zero, _) => emit_store_imm(out, rd, 0),
                (_, RegLoc::Zero) => {
                    emit_load_reg(out, "rax", "eax", rs1);
                    emit_store_reg(out, rd, "rax");
                }
                (RegLoc::Pinned(p1), RegLoc::Pinned(p2)) => {
                    if let RegLoc::Pinned(pd) = rd {
                        writeln!(out, "{op} {},{},{}", pd.r64, p1.r64, p2.r64).unwrap();
                    } else {
                        writeln!(out, "{op} rax,{},{}", p1.r64, p2.r64).unwrap();
                        emit_store_reg(out, rd, "rax");
                    }
                }
                (RegLoc::Spilled(o1), RegLoc::Pinned(p2)) => {
                    if let RegLoc::Pinned(pd) = rd {
                        writeln!(out, "{op} {},{},{}", pd.r64, mem64(o1), p2.r64).unwrap();
                    } else {
                        writeln!(out, "{op} rax,{},{}", mem64(o1), p2.r64).unwrap();
                        emit_store_reg(out, rd, "rax");
                    }
                }
                (_, RegLoc::Spilled(o2)) => {
                    writeln!(out, "mov rcx,{}", mem64(o2)).unwrap();
                    match rs1 {
                        RegLoc::Pinned(p1) => writeln!(out, "{op} rax,{},rcx", p1.r64).unwrap(),
                        RegLoc::Spilled(o1) => writeln!(out, "{op} rax,{},rcx", mem64(o1)).unwrap(),
                        RegLoc::Zero => unreachable!(),
                    }
                    emit_store_reg(out, rd, "rax");
                }
            }
        }
        Kind::SLLIW | Kind::SRLIW | Kind::SRAIW => {
            let shamt = (imm as u64) & 31;
            let op = match kind {
                Kind::SLLIW => "shl",
                Kind::SRLIW => "shr",
                _ => "sar",
            };
            emit_load_reg32(out, "eax", rs1);
            if shamt != 0 {
                writeln!(out, "{op} eax,{shamt}").unwrap();
            }
            out.push_str("movsxd rax,eax\n");
            emit_store_reg(out, rd, "rax");
        }
        Kind::SLLW | Kind::SRLW | Kind::SRAW => {
            let op = match kind {
                Kind::SLLW => "shlx",
                Kind::SRLW => "shrx",
                _ => "sarx",
            };
            match (rs1, rs2) {
                (RegLoc::Zero, _) => emit_store_imm(out, rd, 0),
                (_, RegLoc::Zero) => {
                    emit_load_reg32(out, "eax", rs1);
                    out.push_str("movsxd rax,eax\n");
                    emit_store_reg(out, rd, "rax");
                }
                _ => {
                    emit_load_reg32(out, "ecx", rs2);
                    match rs1 {
                        RegLoc::Pinned(p1) => writeln!(out, "{op} eax,{},ecx", p1.r32).unwrap(),
                        RegLoc::Spilled(o1) => writeln!(out, "{op} eax,{},ecx", mem32(o1)).unwrap(),
                        RegLoc::Zero => unreachable!(),
                    }
                    out.push_str("movsxd rax,eax\n");
                    emit_store_reg(out, rd, "rax");
                }
            }
        }
        Kind::MUL => match (rd, rs1, rs2) {
            (_, RegLoc::Zero, _) | (_, _, RegLoc::Zero) => emit_store_imm(out, rd, 0),
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) if pd.r64 == p1.r64 => {
                writeln!(out, "imul {},{}", pd.r64, p2.r64).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) if pd.r64 == p2.r64 => {
                writeln!(out, "imul {},{}", pd.r64, p1.r64).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Pinned(p2)) => {
                writeln!(out, "mov {},{}\nimul {},{}", pd.r64, p1.r64, pd.r64, p2.r64).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) if pd.r64 == p1.r64 => {
                writeln!(out, "imul {},{}", pd.r64, mem64(o2)).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) if pd.r64 == p2.r64 => {
                writeln!(out, "imul {},{}", pd.r64, mem64(o1)).unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Pinned(p1), RegLoc::Spilled(o2)) => {
                writeln!(
                    out,
                    "mov {},{}\nimul {},{}",
                    pd.r64,
                    p1.r64,
                    pd.r64,
                    mem64(o2)
                )
                .unwrap();
            }
            (RegLoc::Pinned(pd), RegLoc::Spilled(o1), RegLoc::Pinned(p2)) => {
                writeln!(
                    out,
                    "mov {},{}\nimul {},{}",
                    pd.r64,
                    p2.r64,
                    pd.r64,
                    mem64(o1)
                )
                .unwrap();
            }
            _ => {
                emit_load_reg(out, "rax", "eax", rs1);
                match rs2 {
                    RegLoc::Pinned(p2) => writeln!(out, "imul rax,{}", p2.r64).unwrap(),
                    RegLoc::Spilled(o2) => writeln!(out, "imul rax,{}", mem64(o2)).unwrap(),
                    RegLoc::Zero => unreachable!(),
                }
                emit_store_reg(out, rd, "rax");
            }
        },
        Kind::MULW => {
            emit_load_reg32(out, "eax", rs1);
            match rs2 {
                RegLoc::Pinned(p2) => writeln!(out, "imul eax,{}", p2.r32).unwrap(),
                RegLoc::Spilled(o2) => writeln!(out, "imul eax,{}", mem32(o2)).unwrap(),
                RegLoc::Zero => out.push_str("xor eax,eax\n"),
            }
            out.push_str("movsxd rax,eax\n");
            emit_store_reg(out, rd, "rax");
        }
        Kind::MULH | Kind::MULHU => {
            if matches!(rs1, RegLoc::Zero) || matches!(rs2, RegLoc::Zero) {
                emit_store_imm(out, rd, 0);
            } else {
                let op = if kind == Kind::MULH { "imul" } else { "mul" };
                emit_load_reg(out, "rax", "eax", rs1);
                match rs2 {
                    RegLoc::Pinned(p2) => writeln!(out, "{op} {}", p2.r64).unwrap(),
                    RegLoc::Spilled(o2) => writeln!(out, "{op} {}", mem64(o2)).unwrap(),
                    RegLoc::Zero => unreachable!(),
                }
                emit_store_reg(out, rd, "rdx");
            }
        }
        Kind::MULHSU => {
            if matches!(rs1, RegLoc::Zero) || matches!(rs2, RegLoc::Zero) {
                emit_store_imm(out, rd, 0);
            } else {
                emit_load_reg(out, "rcx", "ecx", rs1);
                emit_load_reg(out, "rax", "eax", rs2);
                out.push_str("mul rcx\nsar rcx,63\n");
                match rs2 {
                    RegLoc::Pinned(p2) => writeln!(out, "and rcx,{}", p2.r64).unwrap(),
                    RegLoc::Spilled(o2) => writeln!(out, "and rcx,{}", mem64(o2)).unwrap(),
                    RegLoc::Zero => unreachable!(),
                }
                out.push_str("sub rdx,rcx\n");
                emit_store_reg(out, rd, "rdx");
            }
        }
        Kind::DIV | Kind::REM => {
            let is_rem = kind == Kind::REM;
            emit_load_reg(out, "rcx", "ecx", rs2);
            emit_load_reg(out, "rax", "eax", rs1);
            writeln!(
                out,
                "test rcx,rcx\njz .L_div0_{label_id}\ncmp rcx,-1\nje .L_divm1_{label_id}\ncqo\nidiv rcx\njmp .L_divd_{label_id}\n\
                 .L_div0_{label_id}:"
            )
            .unwrap();
            if is_rem {
                out.push_str("mov rdx,rax\n");
            } else {
                out.push_str("mov rax,-1\n");
            }
            writeln!(out, "jmp .L_divd_{label_id}\n.L_divm1_{label_id}:").unwrap();
            if is_rem {
                out.push_str("xor edx,edx\n");
            } else {
                out.push_str("neg rax\n");
            }
            writeln!(out, ".L_divd_{label_id}:").unwrap();
            emit_store_reg(out, rd, if is_rem { "rdx" } else { "rax" });
        }
        Kind::DIVU | Kind::REMU => {
            let is_rem = kind == Kind::REMU;
            emit_load_reg(out, "rcx", "ecx", rs2);
            emit_load_reg(out, "rax", "eax", rs1);
            writeln!(
                out,
                "test rcx,rcx\njz .L_div0_{label_id}\nxor edx,edx\ndiv rcx\njmp .L_divd_{label_id}\n\
                 .L_div0_{label_id}:"
            )
            .unwrap();
            if is_rem {
                out.push_str("mov rdx,rax\n");
            } else {
                out.push_str("mov rax,-1\n");
            }
            writeln!(out, ".L_divd_{label_id}:").unwrap();
            emit_store_reg(out, rd, if is_rem { "rdx" } else { "rax" });
        }
        Kind::DIVW | Kind::REMW => {
            let is_rem = kind == Kind::REMW;
            emit_load_reg32(out, "ecx", rs2);
            emit_load_reg32(out, "eax", rs1);
            writeln!(
                out,
                "test ecx,ecx\njz .L_div0_{label_id}\nmovsxd rcx,ecx\nmovsxd rax,eax\ncqo\nidiv rcx\n"
            )
            .unwrap();
            if is_rem {
                writeln!(
                    out,
                    "movsxd rdx,edx\njmp .L_divd_{label_id}\n.L_div0_{label_id}:\nmovsxd rdx,eax\n.L_divd_{label_id}:"
                )
                .unwrap();
                emit_store_reg(out, rd, "rdx");
            } else {
                writeln!(
                    out,
                    "movsxd rax,eax\njmp .L_divd_{label_id}\n.L_div0_{label_id}:\nmov rax,-1\n.L_divd_{label_id}:"
                )
                .unwrap();
                emit_store_reg(out, rd, "rax");
            }
        }
        Kind::DIVUW | Kind::REMUW => {
            let is_rem = kind == Kind::REMUW;
            emit_load_reg32(out, "ecx", rs2);
            emit_load_reg32(out, "eax", rs1);
            writeln!(
                out,
                "test ecx,ecx\njz .L_div0_{label_id}\nxor edx,edx\ndiv ecx\n"
            )
            .unwrap();
            if is_rem {
                writeln!(
                    out,
                    "movsxd rdx,edx\njmp .L_divd_{label_id}\n.L_div0_{label_id}:\nmovsxd rdx,eax\n.L_divd_{label_id}:"
                )
                .unwrap();
                emit_store_reg(out, rd, "rdx");
            } else {
                writeln!(
                    out,
                    "movsxd rax,eax\njmp .L_divd_{label_id}\n.L_div0_{label_id}:\nmov rax,-1\n.L_divd_{label_id}:"
                )
                .unwrap();
                emit_store_reg(out, rd, "rax");
            }
        }
        _ => return false,
    }
    true
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_load_xmm_lo(out: &mut String, xmm: &str, loc: RegLoc) {
    match loc {
        RegLoc::Zero => writeln!(out, "pxor {xmm},{xmm}").unwrap(),
        RegLoc::Pinned(p) => writeln!(out, "movq {xmm},{}", p.r64).unwrap(),
        RegLoc::Spilled(off) => writeln!(out, "movq {xmm},{}", mem64(off)).unwrap(),
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_pinsrq_hi(out: &mut String, xmm: &str, loc: RegLoc) {
    match loc {
        RegLoc::Zero => writeln!(out, "xor eax,eax\npinsrq {xmm},rax,1").unwrap(),
        RegLoc::Pinned(p) => writeln!(out, "pinsrq {xmm},{},1", p.r64).unwrap(),
        RegLoc::Spilled(off) => writeln!(out, "pinsrq {xmm},{},1", mem64(off)).unwrap(),
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_binary_multiply(
    out: &mut String,
    binary: BinaryMultiply,
    rd: u8,
    rs1: u8,
    rs2: u8,
    regmap: &RegMap,
) {
    match binary {
        BinaryMultiply::Clmul | BinaryMultiply::Clmulh | BinaryMultiply::Clmulr => {
            if rd == 0 {
                return;
            }
            emit_load_xmm_lo(out, "xmm0", regmap.loc(rs1));
            emit_load_xmm_lo(out, "xmm1", regmap.loc(rs2));
            out.push_str("pclmulqdq xmm0,xmm1,0\n");
            match binary {
                BinaryMultiply::Clmul => match regmap.loc(rd) {
                    RegLoc::Pinned(p) => writeln!(out, "movq {},xmm0", p.r64).unwrap(),
                    RegLoc::Spilled(off) => writeln!(out, "movq {},xmm0", mem64(off)).unwrap(),
                    RegLoc::Zero => {}
                },
                BinaryMultiply::Clmulh => match regmap.loc(rd) {
                    RegLoc::Pinned(p) => writeln!(out, "pextrq {},xmm0,1", p.r64).unwrap(),
                    RegLoc::Spilled(off) => writeln!(out, "pextrq {},xmm0,1", mem64(off)).unwrap(),
                    RegLoc::Zero => {}
                },
                BinaryMultiply::Clmulr => {
                    out.push_str("movq rax,xmm0\npextrq rdx,xmm0,1\nshrd rax,rdx,63\n");
                    emit_store_reg(out, regmap.loc(rd), "rax");
                }
                _ => unreachable!(),
            }
        }
        BinaryMultiply::Fmul128 | BinaryMultiply::Fmacc128 | BinaryMultiply::Fhorner128 => {
            let (a0, a1, b0, b1) = match binary {
                BinaryMultiply::Fhorner128 => (rd, rd + 1, rs1, rs1 + 1),
                _ => (rs1, rs1 + 1, rs2, rs2 + 1),
            };
            emit_load_xmm_lo(out, "xmm0", regmap.loc(a0));
            emit_pinsrq_hi(out, "xmm0", regmap.loc(a1));
            emit_load_xmm_lo(out, "xmm1", regmap.loc(b0));
            emit_pinsrq_hi(out, "xmm1", regmap.loc(b1));
            let xor = match binary {
                BinaryMultiply::Fmacc128 => Some(rd),
                BinaryMultiply::Fhorner128 => Some(rs2),
                _ => None,
            };
            if let Some(xr) = xor {
                emit_load_xmm_lo(out, "xmm6", regmap.loc(xr));
                emit_pinsrq_hi(out, "xmm6", regmap.loc(xr + 1));
            }
            out.push_str("call jolt_x86_gf128\n");
            if xor.is_some() {
                out.push_str("pxor xmm0,xmm6\n");
            }
            if rd != 0 {
                match regmap.loc(rd) {
                    RegLoc::Pinned(p) => writeln!(out, "movq {},xmm0", p.r64).unwrap(),
                    RegLoc::Spilled(off) => writeln!(out, "movq {},xmm0", mem64(off)).unwrap(),
                    RegLoc::Zero => {}
                }
            }
            if rd + 1 < 32 {
                match regmap.loc(rd + 1) {
                    RegLoc::Pinned(p) => writeln!(out, "pextrq {},xmm0,1", p.r64).unwrap(),
                    RegLoc::Spilled(off) => {
                        writeln!(out, "pextrq {},xmm0,1", mem64(off)).unwrap();
                    }
                    RegLoc::Zero => {}
                }
            }
        }
    }
}

fn cold_load_helper(kind: Kind) -> &'static str {
    match kind {
        Kind::LHU => "jolt_x86_cold_load_lhu",
        Kind::LH => "jolt_x86_cold_load_lh",
        Kind::LWU => "jolt_x86_cold_load_lwu",
        Kind::LW => "jolt_x86_cold_load_lw",
        Kind::LD => "jolt_x86_cold_load_ld",
        _ => "jolt_x86_cold_access",
    }
}

fn reg64_to_32(reg: &str) -> Option<&'static str> {
    match reg {
        "rax" => Some("eax"),
        "rbx" => Some("ebx"),
        "rcx" => Some("ecx"),
        "rdx" => Some("edx"),
        "rsi" => Some("esi"),
        "rdi" => Some("edi"),
        "r8" => Some("r8d"),
        "r9" => Some("r9d"),
        "r10" => Some("r10d"),
        "r11" => Some("r11d"),
        _ => None,
    }
}

fn is_gpr32(reg: &str) -> bool {
    matches!(
        reg,
        "eax" | "ebx" | "ecx" | "edx" | "esi" | "edi" | "r8d" | "r9d" | "r10d" | "r11d"
    )
}

/// Eliminates adjacent store-then-reload forwarding stalls on `[rbp...]` frame slots
/// within one straight-line basic block. Never crosses labels, branches, or calls.
fn peephole_block(block: &str, out: &mut String) {
    let mut cached: Option<(&str, &str)> = None;
    for line in block.lines() {
        if let Some((slot_off, reg64)) = cached {
            let mem64_pat = format!("qword ptr [rbp{slot_off}]");
            let mem32_pat = format!("dword ptr [rbp{slot_off}]");
            if let Some(rest) = line.strip_prefix("mov ") {
                if let Some((dst, src)) = rest.split_once(',') {
                    if src == mem64_pat && reg64_to_32(dst).is_some() {
                        if dst == reg64 {
                            // Redundant reload into the same register: omit and keep cache.
                            continue;
                        }
                        out.push_str("mov ");
                        out.push_str(dst);
                        out.push(',');
                        out.push_str(reg64);
                        out.push('\n');
                        cached = None;
                        continue;
                    }
                    if src == mem32_pat && is_gpr32(dst) {
                        if let Some(reg32) = reg64_to_32(reg64) {
                            out.push_str("mov ");
                            out.push_str(dst);
                            out.push(',');
                            out.push_str(reg32);
                            out.push('\n');
                            cached = None;
                            continue;
                        }
                    }
                }
            } else if let Some(rest) = line.strip_prefix("movsxd ") {
                if let Some((dst, src)) = rest.split_once(',') {
                    if src == mem32_pat && reg64_to_32(dst).is_some() {
                        if let Some(reg32) = reg64_to_32(reg64) {
                            out.push_str("movsxd ");
                            out.push_str(dst);
                            out.push(',');
                            out.push_str(reg32);
                            out.push('\n');
                            cached = None;
                            continue;
                        }
                    }
                }
            } else if let Some(rest) = line.strip_prefix("cmp ") {
                if let Some((lhs, rhs)) = rest.split_once(',') {
                    if rhs == mem64_pat && reg64_to_32(lhs).is_some() {
                        out.push_str("cmp ");
                        out.push_str(lhs);
                        out.push(',');
                        out.push_str(reg64);
                        out.push('\n');
                        cached = None;
                        continue;
                    }
                    if lhs == mem64_pat && rhs == "0" {
                        out.push_str("test ");
                        out.push_str(reg64);
                        out.push(',');
                        out.push_str(reg64);
                        out.push('\n');
                        cached = None;
                        continue;
                    }
                    if lhs == mem64_pat
                        && (reg64_to_32(rhs).is_some() || rhs.parse::<i32>().is_ok())
                    {
                        out.push_str("cmp ");
                        out.push_str(reg64);
                        out.push(',');
                        out.push_str(rhs);
                        out.push('\n');
                        cached = None;
                        continue;
                    }
                }
            } else if let Some((op, rest)) = line.split_once(' ') {
                if matches!(op, "add" | "sub" | "and" | "or" | "xor" | "imul") {
                    if let Some((dst, src)) = rest.split_once(',') {
                        if src == mem64_pat && reg64_to_32(dst).is_some() {
                            out.push_str(op);
                            out.push(' ');
                            out.push_str(dst);
                            out.push(',');
                            out.push_str(reg64);
                            out.push('\n');
                            cached = None;
                            continue;
                        }
                    }
                } else if matches!(op, "shlx" | "shrx" | "sarx") {
                    let mut parts = rest.splitn(3, ',');
                    if let (Some(dst), Some(src), Some(cnt)) =
                        (parts.next(), parts.next(), parts.next())
                    {
                        if src == mem64_pat && reg64_to_32(dst).is_some() {
                            out.push_str(op);
                            out.push(' ');
                            out.push_str(dst);
                            out.push(',');
                            out.push_str(reg64);
                            out.push(',');
                            out.push_str(cnt);
                            out.push('\n');
                            cached = None;
                            continue;
                        }
                    }
                }
            }
        }

        out.push_str(line);
        out.push('\n');

        cached = line
            .strip_prefix("mov qword ptr [rbp")
            .and_then(|rest| rest.split_once("],"))
            .filter(|&(_, reg)| reg64_to_32(reg).is_some());
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_max_word(out: &mut String, word: &str) {
    writeln!(out, "cmp {word},r15\ncmovg r15,{word}").unwrap();
}

#[expect(
    clippy::too_many_arguments,
    reason = "all static instruction facts for one load"
)]
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_load(
    out: &mut String,
    cold: &mut String,
    rodata: &mut String,
    id: usize,
    site: u64,
    meta: u64,
    pc: u64,
    kind: Kind,
    rd: RegLoc,
    rs1: RegLoc,
    imm: i64,
    row_off: usize,
    allow_misaligned: bool,
    domain: Option<u8>,
) {
    let w = width(kind);
    let signed = matches!(kind, Kind::LB | Kind::LH | Kind::LW);
    let sink_spilled = domain.is_none() && matches!(rd, RegLoc::Spilled(_));
    if w == 8 {
        emit_ea(out, rs1, imm, 0);
        writeln!(
            out,
            "sub rax,{}\nror rax,3\ncmp rax,{}\njae .L_cold_{id}",
            mem64(OFF_LOAD_LO),
            mem64(OFF_LOAD_WORDS),
        )
        .unwrap();
        emit_max_word(out, "rax");
        match rd {
            RegLoc::Pinned(p) => {
                writeln!(
                    out,
                    "mov {},[r14+rax*8]\nmov [r13],{}\nadd r13,8",
                    p.r64, p.r64
                )
                .unwrap();
            }
            RegLoc::Spilled(off) => {
                out.push_str("mov rdx,[r14+rax*8]\nmov [r13],rdx\nadd r13,8\n");
                if !sink_spilled {
                    writeln!(out, "mov {},rdx", mem64(off)).unwrap();
                }
            }
            RegLoc::Zero => {
                out.push_str("mov rdx,[r14+rax*8]\nmov [r13],rdx\nadd r13,8\n");
            }
        }
    } else {
        emit_ea(out, rs1, imm, 0);
        writeln!(
            out,
            "sub rax,{}\ncmp rax,{}\njae .L_cold_{id}",
            mem64(OFF_LOAD_LO),
            mem64(OFF_LOAD_SPAN),
        )
        .unwrap();
        if w > 1 {
            out.push_str("mov ecx,eax\nand ecx,7\n");
        } else if !matches!(rd, RegLoc::Zero) {
            // SHRX uses only six bits. Both window bases are word aligned.
            out.push_str("mov ecx,eax\n");
        }
        if w == 2 {
            if allow_misaligned {
                writeln!(out, "cmp ecx,6\nja .L_cold_{id}").unwrap();
            } else {
                writeln!(out, "test ecx,1\njnz .L_cold_{id}").unwrap();
            }
        } else if w == 4 {
            if allow_misaligned {
                writeln!(out, "cmp ecx,4\nja .L_cold_{id}").unwrap();
            } else {
                writeln!(out, "test ecx,3\njnz .L_cold_{id}").unwrap();
            }
        }
        out.push_str("shr rax,3\n");
        emit_max_word(out, "rax");
        out.push_str("mov rdx,[r14+rax*8]\n");
        if w == 1 && domain.is_none() {
            writeln!(out, ".L_byte_{id}:").unwrap();
        }
        out.push_str("mov [r13],rdx\nadd r13,8\n");
        if !matches!(rd, RegLoc::Zero) {
            out.push_str("shl ecx,3\nshrx rdx,rdx,rcx\n");
            match (w, signed) {
                (1, false) => out.push_str("movzx edx,dl\n"),
                (1, true) => out.push_str("movsx rdx,dl\n"),
                (2, false) => out.push_str("movzx edx,dx\n"),
                (2, true) => out.push_str("movsx rdx,dx\n"),
                (4, false) => out.push_str("mov edx,edx\n"),
                (4, true) => out.push_str("movsxd rdx,edx\n"),
                _ => unreachable!(),
            }
            if !sink_spilled {
                emit_store_reg(out, rd, "rdx");
            }
        }
    }
    emit_count(out, domain);
    writeln!(out, ".L_adone_{id}:").unwrap();
    if sink_spilled {
        emit_store_reg(out, rd, "rdx");
    }

    // Cold stubs in `.text.unlikely` and descriptor in `.rodata`.
    writeln!(cold, ".L_cold_{id}:").unwrap();
    if w == 1 && domain.is_none() {
        // The cached advice span excludes partial words. Until a RAM access
        // establishes a higher maximum the general path must observe the word.
        writeln!(
            cold,
            "add rax,{}\nsub rax,{}\ncmp rax,{}\njae 1f\ntest r15,r15\njs 1f\n\
             mov ecx,eax\nand rax,-8\nadd rax,{}\nmov rdx,[rax]\njmp .L_byte_{id}\n1:",
            mem64(OFF_LOAD_LO),
            mem64(OFF_IO0_LO),
            mem64(OFF_IO0_SPAN),
            mem64(OFF_IO0_PTR),
        )
        .unwrap();
    }
    emit_load_reg(cold, "rax", "eax", rs1);
    if w > 1 && domain.is_none() {
        let helper = cold_load_helper(kind);
        writeln!(cold, "lea rcx,[rip+.L_desc_{id}]\ncall {helper}").unwrap();
    } else {
        writeln!(
            cold,
            "xor edx,edx\nlea rcx,[rip+.L_desc_{id}]\ncall jolt_x86_cold_access"
        )
        .unwrap();
    }
    if !sink_spilled {
        emit_store_reg(cold, rd, "rdx");
    }
    writeln!(cold, "jmp .L_adone_{id}").unwrap();

    writeln!(
        rodata,
        ".L_desc_{id}:\n.quad {site},{meta},{pc}\n.long {},{row_off}",
        imm as i32
    )
    .unwrap();
}

// CF from cmp(word, 1) is [word == 0]. Accumulate old_zero - new_zero
// in rcx across a whole run. Keep each tape write before its possibly aliased SD.
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_sd_preimage(out: &mut String, slot: &str, dst: &str) {
    writeln!(out, "mov rdx,{slot}\nmov {dst},rdx\ncmp rdx,1").unwrap();
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_sd_word(out: &mut String, slot: &str, dst: &str, src: RegLoc) {
    emit_sd_preimage(out, slot, dst);
    let value = match src {
        RegLoc::Zero => {
            writeln!(out, "mov qword ptr {slot},0\nadc rcx,-1").unwrap();
            return;
        }
        RegLoc::Pinned(p) => p.r64,
        RegLoc::Spilled(off) => {
            writeln!(out, "mov rdx,{}", mem64(off)).unwrap();
            "rdx"
        }
    };
    emit_sd_update(out, slot, value);
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_sd_update(out: &mut String, slot: &str, value: &str) {
    writeln!(
        out,
        "mov {slot},{value}\nadc rcx,0\ncmp {value},1\nsbb rcx,0"
    )
    .unwrap();
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_store_census(out: &mut String, span_words: u64) {
    writeln!(
        out,
        "add rax,{}\nmov rdx,rax\nshr rdx,12\nadd rdx,{}\nmov byte ptr [rdx],1",
        mem64(OFF_REL_WORD_BIAS),
        mem64(OFF_DIRTY_MARKS),
    )
    .unwrap();
    if span_words != 0 {
        writeln!(
            out,
            "lea rdx,[rax+{span_words}]\nshr rdx,12\nadd rdx,{}\nmov byte ptr [rdx],1",
            mem64(OFF_DIRTY_MARKS),
        )
        .unwrap();
    }
    writeln!(
        out,
        "lzcnt rax,rax\nneg rax\nmov rdx,{}\nadd [rdx+rax*8],rcx",
        mem64(OFF_CENSUS_NZ_BASE),
    )
    .unwrap();
}

#[expect(
    clippy::too_many_arguments,
    reason = "all static instruction facts for one store"
)]
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_store(
    out: &mut String,
    cold: &mut String,
    rodata: &mut String,
    id: usize,
    site: u64,
    meta: u64,
    pc: u64,
    kind: Kind,
    rs1: RegLoc,
    rs2: RegLoc,
    imm: i64,
    row_off: usize,
    allow_misaligned: bool,
    domain: Option<u8>,
) {
    let w = width(kind);
    if w == 8 {
        emit_ea(out, rs1, imm, 0);
        writeln!(
            out,
            "sub rax,{}\nror rax,3\ncmp rax,{}\njae .L_cold_{id}\n\
             add rax,{}",
            mem64(OFF_STORE_LO_FAST),
            mem64(OFF_STORE_WORDS_FAST),
            mem64(OFF_STORE_REL_BIAS),
        )
        .unwrap();
        emit_max_word(out, "rax");
        out.push_str("xor ecx,ecx\n");
        emit_sd_word(out, "[r14+rax*8]", "[r13]", rs2);
        out.push_str("add r13,8\n");
    } else {
        emit_ea(out, rs1, imm, 0);
        writeln!(
            out,
            "sub rax,{}\ncmp rax,{}\njae .L_cold_{id}\nmov ecx,eax\nand ecx,7",
            mem64(OFF_STORE_LO_FAST),
            mem64(OFF_STORE_SPAN_FAST),
        )
        .unwrap();
        if w == 2 {
            if allow_misaligned {
                writeln!(out, "cmp ecx,6\nja .L_cold_{id}").unwrap();
            } else {
                writeln!(out, "test ecx,1\njnz .L_cold_{id}").unwrap();
            }
        } else if w == 4 {
            if allow_misaligned {
                writeln!(out, "cmp ecx,4\nja .L_cold_{id}").unwrap();
            } else {
                writeln!(out, "test ecx,3\njnz .L_cold_{id}").unwrap();
            }
        }
        writeln!(out, "shr rax,3\nadd rax,{}", mem64(OFF_STORE_REL_BIAS)).unwrap();
        emit_max_word(out, "rax");
        writeln!(
            out,
            "mov rdx,[r14+rax*8]\nmov [r13],rdx\nadd r13,8\nmov {},rax\nshl ecx,3",
            mem64(OFF_LOADED),
        )
        .unwrap();
        let mask: u32 = match w {
            1 => 0xff,
            2 => 0xffff,
            4 => 0xffff_ffff,
            _ => unreachable!(),
        };
        writeln!(out, "mov eax,{mask}\nshlx rax,rax,rcx\nandn rdx,rax,rdx").unwrap();
        if !matches!(rs2, RegLoc::Zero) {
            match (w, rs2) {
                (1, RegLoc::Pinned(p)) => writeln!(out, "movzx eax,{}", p.r8).unwrap(),
                (1, RegLoc::Spilled(off)) => writeln!(out, "movzx eax,{}", mem8(off)).unwrap(),
                (2, RegLoc::Pinned(p)) => writeln!(out, "movzx eax,{}", p.r16).unwrap(),
                (2, RegLoc::Spilled(off)) => writeln!(out, "movzx eax,{}", mem16(off)).unwrap(),
                (4, RegLoc::Pinned(p)) => writeln!(out, "mov eax,{}", p.r32).unwrap(),
                (4, RegLoc::Spilled(off)) => writeln!(out, "mov eax,{}", mem32(off)).unwrap(),
                _ => unreachable!(),
            }
            out.push_str("shlx rax,rax,rcx\nor rdx,rax\n");
        }
        writeln!(
            out,
            "mov rax,{}\nmov [r14+rax*8],rdx\ncmp rdx,1\nsbb rcx,rcx\n\
             cmp qword ptr [r13-8],1\nadc rcx,0",
            mem64(OFF_LOADED),
        )
        .unwrap();
    }
    emit_store_census(out, 0);
    emit_count(out, domain);
    writeln!(out, ".L_adone_{id}:").unwrap();

    writeln!(cold, ".L_cold_{id}:").unwrap();
    emit_load_reg(cold, "rax", "eax", rs1);
    emit_load_reg(cold, "rdx", "edx", rs2);
    writeln!(
        cold,
        "lea rcx,[rip+.L_desc_{id}]\ncall jolt_x86_cold_access\njmp .L_adone_{id}"
    )
    .unwrap();

    writeln!(
        rodata,
        ".L_desc_{id}:\n.quad {site},{meta},{pc}\n.long {},{row_off}",
        imm as i32
    )
    .unwrap();
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_run_bounds(
    out: &mut String,
    base: RegLoc,
    min: i64,
    span: u64,
    lo: i32,
    words: i32,
    miss: &str,
) {
    emit_ea(out, base, min, 0);
    writeln!(
        out,
        "sub rax,{}\nror rax,3\ncmp rax,{}\njae {miss}",
        mem64(lo),
        mem64(words)
    )
    .unwrap();
    if span != 0 {
        writeln!(
            out,
            "lea rcx,[rax+{span}]\ncmp rcx,{}\njae {miss}",
            mem64(words)
        )
        .unwrap();
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_store_bounds(out: &mut String, base: RegLoc, min: i64, span: u64, miss: &str) {
    emit_run_bounds(
        out,
        base,
        min,
        span,
        OFF_STORE_LO_FAST,
        OFF_STORE_WORDS_FAST,
        miss,
    );
    writeln!(out, "add rax,{}", mem64(OFF_STORE_REL_BIAS)).unwrap();
    if span != 0 {
        writeln!(
            out,
            "mov rdx,rax\nadd rdx,{}\nlea rcx,[rdx+{span}]\n\
             lzcnt rdx,rdx\nlzcnt rcx,rcx\ncmp rdx,rcx\njne {miss}",
            mem64(OFF_REL_WORD_BIAS),
        )
        .unwrap();
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_copy_run(
    out: &mut String,
    tail: &[(usize, &Instruction)],
    segment: &SegmentCodegen,
    regmap: &RegMap,
    is_native_call: &impl Fn(&Instruction) -> bool,
) -> usize {
    let (pairs, _) = tail.as_chunks::<2>();
    if pairs.len() < 3 {
        return 0;
    }
    let (id, first) = tail[0];
    let load = first.source_instruction().row().operands;
    let store = tail[1].1.source_instruction().row().operands;
    let tmp = load.rd.unwrap_or(0);
    if tmp == 0 || load.rs1 == Some(tmp) || store.rs1 == Some(tmp) {
        return 0;
    }
    let mut min = load.imm as i64;
    let mut max = min;
    let mut count = 0;
    for &[(_, ld), (_, sd)] in pairs {
        let l = ld.source_instruction().row().operands;
        let s = sd.source_instruction().row().operands;
        let offset = l.imm as i64;
        if ld.source_instruction().kind() != Kind::LD
            || sd.source_instruction().kind() != Kind::SD
            || is_native_call(ld)
            || is_native_call(sd)
            || segment.domain(ld.address()).is_some()
            || segment.domain(sd.address()).is_some()
            || l.rd != Some(tmp)
            || s.rs2 != Some(tmp)
            || l.rs1 != load.rs1
            || s.rs1 != store.rs1
            || l.imm != s.imm
            || offset % 8 != 0
            || !(-2048..=2040).contains(&offset)
        {
            break;
        }
        min = min.min(offset);
        max = max.max(offset);
        count += 1;
    }
    if count < 3 {
        return 0;
    }

    // Both guards precede all mutations. Stores span at most two dirty pages
    // and one census bin. A jump into the run enters the scalar code below.
    let miss = format!(".L_copy_miss_{id}");
    let span = ((max - min) / 8) as u64;
    emit_run_bounds(
        out,
        regmap.loc(load.rs1.unwrap_or(0)),
        min,
        span,
        OFF_LOAD_LO,
        OFF_LOAD_WORDS,
        &miss,
    );
    out.push_str("movq xmm0,rax\n");
    emit_store_bounds(out, regmap.loc(store.rs1.unwrap_or(0)), min, span, &miss);
    writeln!(
        out,
        "movq rdx,xmm0\nmov rcx,rax\ncmp rcx,rdx\ncmovb rcx,rdx\n\
        add rcx,{span}\ncmp rcx,r15\ncmovg r15,rcx\nxor ecx,ecx\n\
        movq xmm0,r12\nlea r12,[r14+rdx*8]"
    )
    .unwrap();
    for (i, pair) in pairs[..count].iter().enumerate() {
        let offset = pair[0].1.source_instruction().row().operands.imm as i64 - min;
        let slot = format!("[r14+rax*8+{offset}]");
        // Preserve CF across the source read. Earlier stores can alias this load.
        emit_sd_preimage(out, &slot, &format!("[r13+{}]", i * 16 + 8));
        writeln!(out, "mov rdx,[r12+{offset}]\nmov [r13+{}],rdx", i * 16).unwrap();
        emit_sd_update(out, &slot, "rdx");
    }
    emit_store_reg(out, regmap.loc(tmp), "rdx");
    writeln!(out, "movq r12,xmm0\nadd r13,{}", count * 16).unwrap();
    emit_store_census(out, span);
    writeln!(out, ".pushsection .text.unlikely,\"ax\",@progbits\n{miss}:").unwrap();
    count * 2
}

#[expect(
    clippy::too_many_arguments,
    reason = "all static instruction facts for one coalesced LD run"
)]
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_ld_run(
    out: &mut String,
    cold: &mut String,
    rodata: &mut String,
    run: &[(usize, &Instruction)],
    start_row_off: usize,
    rs1: RegLoc,
    min_imm: i64,
    max_imm: i64,
    segment: &SegmentCodegen,
    regmap: &RegMap,
    allow_misaligned: bool,
) {
    let first_id = run[0].0;
    let span_words = ((max_imm - min_imm) / 8) as u64;
    emit_run_bounds(
        out,
        rs1,
        min_imm,
        span_words,
        OFF_LOAD_LO,
        OFF_LOAD_WORDS,
        &format!(".L_rld_cold_{first_id}"),
    );
    emit_max_word(out, if span_words == 0 { "rax" } else { "rcx" });
    writeln!(out, "lea rax,[r14+rax*8]\n.L_rld_body_{first_id}:").unwrap();
    for (m, &(_, inst)) in run.iter().enumerate() {
        let o = inst.source_instruction().row().operands;
        let byte_off = (o.imm as i64) - min_imm;
        let tape_off = m * 8;
        let rd = regmap.loc(o.rd.unwrap_or(0));
        let src = if byte_off == 0 {
            "[rax]".to_string()
        } else {
            format!("[rax+{byte_off}]")
        };
        let dst = if tape_off == 0 {
            "[r13]".to_string()
        } else {
            format!("[r13+{tape_off}]")
        };
        match rd {
            RegLoc::Pinned(p) => {
                writeln!(out, "mov {},{src}\nmov {dst},{}", p.r64, p.r64).unwrap();
            }
            RegLoc::Spilled(off) => {
                writeln!(out, "mov rdx,{src}\nmov {dst},rdx\nmov {},rdx", mem64(off)).unwrap();
            }
            RegLoc::Zero => {
                writeln!(out, "mov rdx,{src}\nmov {dst},rdx").unwrap();
            }
        }
    }
    writeln!(out, "add r13,{}\n.L_rld_done_{first_id}:", run.len() * 8).unwrap();

    writeln!(cold, ".L_rld_cold_{first_id}:").unwrap();
    // All offsets are multiples of eight, so a crossing run shares one
    // byte offset. Loads to x0 can select a different straddle domain.
    let class = |inst: &Instruction| {
        let rd = inst.source_instruction().row().operands.rd.unwrap_or(0);
        segment.access_metadata(inst.address(), Kind::LD, rd) >> 32
    };
    let selector = class(run[0].1);
    if allow_misaligned && run.iter().all(|&(_, inst)| class(inst) == selector) {
        emit_ea(cold, rs1, min_imm, 0);
        writeln!(
            cold,
            "mov edx,{span_words}\ncall jolt_x86_ld_window\njc .L_rld_scalar_{first_id}\n\
             test ecx,ecx\njz .L_rld_body_{first_id}"
        )
        .unwrap();
        for (m, &(_, inst)) in run.iter().enumerate() {
            let o = inst.source_instruction().row().operands;
            let offset = o.imm as i64 - min_imm;
            writeln!(
                cold,
                "movdqu xmm0,[rax+{offset}]\nmovdqu [r13+{}],xmm0",
                m * 16
            )
            .unwrap();
            let rd = regmap.loc(o.rd.unwrap_or(0));
            if !matches!(rd, RegLoc::Zero) {
                writeln!(cold, "mov rdx,[rax+rcx+{offset}]").unwrap();
                emit_store_reg(cold, rd, "rdx");
            }
        }
        let count = run.len();
        writeln!(
            cold,
            "add r13,{}\nmov rdx,{}\nmov rdx,[rdx+{OFF_SEG_CENSUS}]\n\
             add qword ptr [rdx+{OFF_CENSUS_STRADDLES}],{count}\n\
             lea rax,[rip+jolt_x86_straddle_domains]\nmovzx edx,word ptr [rax+rcx*2+{}]\n\
             cmp edx,{NO_DOMAIN_U32}\njae .L_rld_done_{first_id}\n\
             mov rax,{}\nadd qword ptr [rax+rdx*8],{count}\njmp .L_rld_done_{first_id}\n\
             .L_rld_scalar_{first_id}:",
            count * 16,
            mem64(OFF_SEG),
            selector * 16,
            mem64(OFF_COUNTS),
        )
        .unwrap();
    }
    for (m, &(id, inst)) in run.iter().enumerate() {
        let o = inst.source_instruction().row().operands;
        let rd_u8 = o.rd.unwrap_or(0);
        let rd = regmap.loc(rd_u8);
        let pc = inst.address();
        let imm = o.imm as i64;
        let site = id as u64 | (3_u64 << 32);
        let meta = segment.access_metadata(pc, Kind::LD, rd_u8);
        emit_load_reg(cold, "rax", "eax", rs1);
        writeln!(
            cold,
            "lea rcx,[rip+.L_desc_{id}]\ncall jolt_x86_cold_load_ld"
        )
        .unwrap();
        emit_store_reg(cold, rd, "rdx");
        writeln!(
            rodata,
            ".L_desc_{id}:\n.quad {site},{meta},{pc}\n.long {},{}",
            imm as i32,
            start_row_off + m
        )
        .unwrap();
    }
    writeln!(cold, "jmp .L_rld_done_{first_id}").unwrap();
}

#[expect(
    clippy::too_many_arguments,
    reason = "all static instruction facts for one coalesced SD run"
)]
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_sd_run(
    out: &mut String,
    cold: &mut String,
    rodata: &mut String,
    run: &[(usize, &Instruction)],
    start_row_off: usize,
    rs1: RegLoc,
    min_imm: i64,
    max_imm: i64,
    segment: &SegmentCodegen,
    regmap: &RegMap,
) {
    let first_id = run[0].0;
    let span_words = ((max_imm - min_imm) / 8) as u64;
    emit_store_bounds(
        out,
        rs1,
        min_imm,
        span_words,
        &format!(".L_rsd_cold_{first_id}"),
    );
    if span_words != 0 {
        writeln!(out, "lea rcx,[rax+{span_words}]").unwrap();
        emit_max_word(out, "rcx");
    } else {
        emit_max_word(out, "rax");
    }
    out.push_str("xor ecx,ecx\n");
    for (m, &(_, inst)) in run.iter().enumerate() {
        let o = inst.source_instruction().row().operands;
        let byte_off = (o.imm as i64) - min_imm;
        let tape_off = m * 8;
        let rs2 = regmap.loc(o.rs2.unwrap_or(0));
        let slot = if byte_off == 0 {
            "[r14+rax*8]".to_string()
        } else {
            format!("[r14+rax*8+{byte_off}]")
        };
        let dst = if tape_off == 0 {
            "[r13]".to_string()
        } else {
            format!("[r13+{tape_off}]")
        };
        emit_sd_word(out, &slot, &dst, rs2);
    }
    writeln!(out, "add r13,{}", run.len() * 8).unwrap();
    emit_store_census(out, span_words);
    writeln!(out, ".L_rsd_done_{first_id}:").unwrap();

    writeln!(cold, ".L_rsd_cold_{first_id}:").unwrap();
    for (m, &(id, inst)) in run.iter().enumerate() {
        let o = inst.source_instruction().row().operands;
        let rs2 = regmap.loc(o.rs2.unwrap_or(0));
        let pc = inst.address();
        let imm = o.imm as i64;
        let site = id as u64 | (3_u64 << 32) | (1_u64 << 35);
        let meta = segment.access_metadata(pc, Kind::SD, 0);
        emit_load_reg(cold, "rax", "eax", rs1);
        emit_load_reg(cold, "rdx", "edx", rs2);
        writeln!(
            cold,
            "lea rcx,[rip+.L_desc_{id}]\ncall jolt_x86_cold_access"
        )
        .unwrap();
        writeln!(
            rodata,
            ".L_desc_{id}:\n.quad {site},{meta},{pc}\n.long {},{}",
            imm as i32,
            start_row_off + m
        )
        .unwrap();
    }
    writeln!(cold, "jmp .L_rsd_done_{first_id}").unwrap();
}

// These instructions use only RAX for scratch. Counters and native calls need RDX or RCX.
fn has_free_scratch(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::LUI
            | Kind::AUIPC
            | Kind::ADDI
            | Kind::ADD
            | Kind::SUB
            | Kind::AND
            | Kind::OR
            | Kind::XOR
            | Kind::ANDI
            | Kind::ORI
            | Kind::XORI
            | Kind::SLLI
            | Kind::SRLI
            | Kind::SRAI
    )
}

fn emit_alu_run(out: &mut String, run: &[(usize, &Instruction)], regmap: &RegMap) {
    let mut inputs = [false; 32];
    let mut written = [false; 32];
    let mut saved = [0_usize; 32];
    for &(_, inst) in run {
        let o = inst.source_instruction().row().operands;
        for r in [o.rs1, o.rs2].into_iter().flatten() {
            if matches!(regmap.loc(r), RegLoc::Spilled(_)) {
                let i = usize::from(r);
                if written[i] || inputs[i] {
                    saved[i] += 1;
                } else {
                    inputs[i] = true;
                }
            }
        }
        let rd = o.rd.unwrap_or(0);
        if matches!(regmap.loc(rd), RegLoc::Spilled(_)) {
            let i = usize::from(rd);
            saved[i] += usize::from(written[i]);
            written[i] = true;
        }
    }

    let mut local = RegMap { locs: regmap.locs };
    let mut stores = [None; 2];
    let scratch = [
        PhysReg {
            r64: "rcx",
            r32: "ecx",
            r16: "cx",
            r8: "cl",
        },
        PhysReg {
            r64: "rdx",
            r32: "edx",
            r16: "dx",
            r8: "dl",
        },
    ];
    for (store, reg) in stores.iter_mut().zip(scratch) {
        let Some(i) = (1..32).filter(|&i| saved[i] != 0).max_by_key(|&i| saved[i]) else {
            break;
        };
        saved[i] = 0;
        if inputs[i] {
            emit_load_reg(out, reg.r64, reg.r32, regmap.locs[i]);
        }
        if written[i] {
            *store = Some((regmap.locs[i], reg.r64));
        }
        local.locs[i] = RegLoc::Pinned(reg);
    }

    for &(index, inst) in run {
        let source = inst.source_instruction();
        let o = source.row().operands;
        let emitted = emit_alu(
            out,
            source.kind(),
            inst.address(),
            local.loc(o.rd.unwrap_or(0)),
            local.loc(o.rs1.unwrap_or(0)),
            local.loc(o.rs2.unwrap_or(0)),
            o.imm as i64,
            index,
        );
        debug_assert!(emitted);
    }
    for (slot, reg) in stores.into_iter().flatten() {
        emit_store_reg(out, slot, reg);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "codegen state for emitting all x86 asm shards"
)]
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn emit_asm_shards(
    ordinary: &[(usize, &Instruction)],
    blocks: &[(usize, usize)],
    block_starts: &HashMap<u64, usize>,
    mid_entries: &HashMap<u64, usize>,
    nop_ranges: &[(u64, u64)],
    segment: &SegmentCodegen,
    regmap: &RegMap,
    allow_misaligned: bool,
    is_native_call: impl Fn(&Instruction) -> bool,
) -> Result<(String, Vec<String>), TranspileError> {
    let mut min_pc = u64::MAX;
    let mut max_pc = 0_u64;
    for &(_, inst) in ordinary {
        let pc = inst.address();
        min_pc = min_pc.min(pc);
        max_pc = max_pc.max(pc);
    }
    for &(start, end) in nop_ranges {
        if end > start {
            min_pc = min_pc.min(start);
            max_pc = max_pc.max(end - INSTRUCTION_BYTES);
        }
    }
    let slots = if min_pc <= max_pc {
        ((max_pc - min_pc) / INSTRUCTION_BYTES) as usize + 1
    } else {
        0
    };
    let jtab_bounds = (slots > 0 && slots <= MAX_JTAB_SLOTS)
        .then_some((min_pc, (slots as u64) * INSTRUCTION_BYTES));

    let mut shards = Vec::new();
    let mut all_block_pcs: Vec<(u64, usize)> = Vec::with_capacity(blocks.len());
    for &(start, _) in blocks {
        let (idx, inst) = ordinary[start];
        all_block_pcs.push((inst.address(), idx));
    }

    for (shard_idx, block_chunk) in blocks.chunks(BLOCKS_PER_SHARD).enumerate() {
        let mut text = String::with_capacity(block_chunk.len() * 128);
        let mut block_buf = String::with_capacity(2048);
        let mut cold = String::with_capacity(block_chunk.len() * 64);
        let mut rodata = String::with_capacity(block_chunk.len() * 32);
        text.push_str(".intel_syntax noprefix\n.section .text,\"ax\",@progbits\n");

        for (local_b, &(start, end)) in block_chunk.iter().enumerate() {
            block_buf.clear();
            let block_len = end - start;
            let (start_idx, start_inst) = ordinary[start];
            let start_pc = start_inst.address();
            let next_block_pc = block_chunk
                .get(local_b + 1)
                .map(|&(ns, _)| ordinary[ns].1.address());

            writeln!(
                block_buf,
                ".globl jolt_b_{start_idx}\n.hidden jolt_b_{start_idx}\njolt_b_{start_idx}:"
            )
            .unwrap();

            let start_kind = start_inst.source_instruction().kind();
            if block_len == 1 && matches!(start_kind, Kind::JoltSuccess | Kind::EBREAK) {
                emit_load_imm(&mut block_buf, "rcx", "ecx", start_pc);
                block_buf.push_str("xor eax,eax\njmp jolt_x86_exit\n");
                text.push_str(&block_buf);
                continue;
            }

            if block_len == 1 {
                writeln!(block_buf, "test r12,r12\njz .L_b0_{start_idx}").unwrap();
                writeln!(cold, ".L_b0_{start_idx}:").unwrap();
                emit_load_imm(&mut cold, "rcx", "ecx", start_pc);
                cold.push_str("mov eax,1\njmp jolt_x86_exit\n");
            } else {
                writeln!(block_buf, "cmp r12,{block_len}\njb .L_st_{start_idx}").unwrap();
                writeln!(cold, ".L_st_{start_idx}:").unwrap();
                emit_load_imm(&mut cold, "rcx", "ecx", start_pc);
                cold.push_str("jmp jolt_x86_slow_step\n");
            }

            let block_slice = &ordinary[start..end];
            let mut j = 0_usize;
            let mut copy_end = 0;
            while j < block_len {
                let (index, instruction) = block_slice[j];
                let source = instruction.source_instruction();
                let kind = source.kind();
                let o = source.row().operands;
                let pc = instruction.address();
                let imm = o.imm as i64;
                let domain = segment.domain(pc);
                let rd_u8 = o.rd.unwrap_or(0);
                let rs1_u8 = o.rs1.unwrap_or(0);
                let rs2_u8 = o.rs2.unwrap_or(0);
                let rd = regmap.loc(rd_u8);
                let rs1 = regmap.loc(rs1_u8);
                let rs2 = regmap.loc(rs2_u8);

                if j > 0 && mid_entries.contains_key(&pc) {
                    writeln!(block_buf, ".L_mid_{index}:").unwrap();
                    let rem_len = block_len - j;
                    writeln!(
                        cold,
                        ".globl jolt_m_{index}\n.hidden jolt_m_{index}\njolt_m_{index}:\n\
                         cmp r12,{rem_len}\njb .L_mst_{index}\n\
                         add r12,{j}\njmp .L_mid_{index}\n\
                         .L_mst_{index}:"
                    )
                    .unwrap();
                    emit_load_imm(&mut cold, "rcx", "ecx", pc);
                    cold.push_str("jmp jolt_x86_slow_step\n");
                }

                if j >= copy_end
                    && has_free_scratch(kind)
                    && domain.is_none()
                    && !is_native_call(instruction)
                {
                    let mut k = j + 1;
                    while k < block_len {
                        let (_, next) = block_slice[k];
                        if !has_free_scratch(next.source_instruction().kind())
                            || mid_entries.contains_key(&next.address())
                            || segment.domain(next.address()).is_some()
                            || is_native_call(next)
                        {
                            break;
                        }
                        k += 1;
                    }
                    if k > j + 1 {
                        emit_alu_run(&mut block_buf, &block_slice[j..k], regmap);
                        j = k;
                        if j == block_len {
                            let next_pc = block_slice[j - 1]
                                .1
                                .address()
                                .wrapping_add(INSTRUCTION_BYTES);
                            writeln!(block_buf, "sub r12,{block_len}").unwrap();
                            emit_edge(&mut block_buf, next_pc, next_block_pc, block_starts);
                        }
                        continue;
                    }
                }

                if j >= copy_end && kind == Kind::LD {
                    copy_end = j + emit_copy_run(
                        &mut block_buf,
                        &block_slice[j..],
                        segment,
                        regmap,
                        &is_native_call,
                    );
                }

                // Coalesce runs of consecutive aligned LD or SD sharing one base register.
                if j >= copy_end
                    && !is_native_call(instruction)
                    && matches!(kind, Kind::LD | Kind::SD)
                    && domain.is_none()
                    && rs1_u8 != 0
                    && imm % 8 == 0
                {
                    let mut min_imm = imm;
                    let mut max_imm = imm;
                    let mut k = 1_usize;
                    let mut clobbered = kind == Kind::LD && rd_u8 == rs1_u8;
                    while !clobbered && k < 16 && j + k < block_len {
                        let (_, next_inst) = block_slice[j + k];
                        let ns = next_inst.source_instruction();
                        if is_native_call(next_inst)
                            || ns.kind() != kind
                            || segment.domain(next_inst.address()).is_some()
                            || mid_entries.contains_key(&next_inst.address())
                        {
                            break;
                        }
                        let no = ns.row().operands;
                        let nimm = no.imm as i64;
                        if no.rs1.unwrap_or(0) != rs1_u8 || nimm % 8 != 0 {
                            break;
                        }
                        let cand_min = min_imm.min(nimm);
                        let cand_max = max_imm.max(nimm);
                        if cand_max - cand_min > 4088 {
                            break;
                        }
                        min_imm = cand_min;
                        max_imm = cand_max;
                        if kind == Kind::LD && no.rd.unwrap_or(0) == rs1_u8 {
                            clobbered = true;
                        }
                        k += 1;
                    }
                    if k >= 2 {
                        let run = &block_slice[j..j + k];
                        if kind == Kind::LD {
                            emit_ld_run(
                                &mut block_buf,
                                &mut cold,
                                &mut rodata,
                                run,
                                j,
                                rs1,
                                min_imm,
                                max_imm,
                                segment,
                                regmap,
                                allow_misaligned,
                            );
                        } else {
                            emit_sd_run(
                                &mut block_buf,
                                &mut cold,
                                &mut rodata,
                                run,
                                j,
                                rs1,
                                min_imm,
                                max_imm,
                                segment,
                                regmap,
                            );
                        }
                        let last_fallthrough =
                            run[k - 1].1.address().wrapping_add(INSTRUCTION_BYTES);
                        j += k;
                        if j == block_len {
                            writeln!(block_buf, "sub r12,{block_len}").unwrap();
                            emit_edge(
                                &mut block_buf,
                                last_fallthrough,
                                next_block_pc,
                                block_starts,
                            );
                        }
                        continue;
                    }
                }

                let is_last = j + 1 == block_len;
                let fallthrough = pc.wrapping_add(INSTRUCTION_BYTES);
                let target = pc.wrapping_add(imm as u64);
                let row_off = j;
                j += 1;

                if is_native_call(instruction) {
                    if let Some(binary) = source.row().inline.and_then(BinaryMultiply::from_key) {
                        let (Some(rd_n), Some(rs1_n), Some(rs2_n)) = (o.rd, o.rs1, o.rs2) else {
                            return Err(TranspileError::TraceLog("native segment binary operands"));
                        };
                        emit_binary_multiply(&mut block_buf, binary, rd_n, rs1_n, rs2_n, regmap);
                        emit_count(&mut block_buf, domain);
                        if is_last {
                            writeln!(block_buf, "sub r12,{block_len}").unwrap();
                            emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                        }
                    } else if let Some(call) = source.row().inline.and_then(PortCall::from_key) {
                        let call_off: u32 = match call {
                            PortCall::Keccak(flavour) => (flavour as u32) * 8,
                            PortCall::Bigint(_) => 32,
                        };
                        let dom_u32 = domain.map_or(NO_DOMAIN_U32, u32::from);
                        writeln!(
                            block_buf,
                            "lea rcx,[rip+.L_pdesc_{index}]\ncall jolt_x86_port_call"
                        )
                        .unwrap();
                        emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                        writeln!(
                            rodata,
                            ".L_pdesc_{index}:\n.quad {pc}\n.long {},{call_off},{dom_u32},0",
                            call.advice_code()
                        )
                        .unwrap();
                    } else {
                        emit_load_imm(&mut block_buf, "rcx", "ecx", pc);
                        block_buf.push_str("mov eax,3\njmp jolt_x86_exit\n");
                    }
                    continue;
                }

                if kind == Kind::ECALL {
                    emit_load_imm(&mut block_buf, "rcx", "ecx", pc);
                    block_buf.push_str("mov eax,3\njmp jolt_x86_exit\n");
                    continue;
                }

                let is_load = matches!(
                    kind,
                    Kind::LB | Kind::LBU | Kind::LH | Kind::LHU | Kind::LW | Kind::LWU | Kind::LD
                );
                let is_store = matches!(kind, Kind::SB | Kind::SH | Kind::SW | Kind::SD);
                let repeats = instruction
                    .try_jolt_instruction_row()
                    .is_ok_and(|row| row.self_jump_repeats());

                if is_load {
                    let site = index as u64 | (u64::from(access_flags(kind)) << 32);
                    let meta = segment.access_metadata(pc, kind, rd_u8);
                    emit_load(
                        &mut block_buf,
                        &mut cold,
                        &mut rodata,
                        index,
                        site,
                        meta,
                        pc,
                        kind,
                        rd,
                        rs1,
                        imm,
                        row_off,
                        allow_misaligned,
                        domain,
                    );
                    if is_last {
                        writeln!(block_buf, "sub r12,{block_len}").unwrap();
                        emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                    }
                } else if is_store {
                    let site = index as u64 | (u64::from(access_flags(kind)) << 32);
                    let meta = segment.access_metadata(pc, kind, 0);
                    emit_store(
                        &mut block_buf,
                        &mut cold,
                        &mut rodata,
                        index,
                        site,
                        meta,
                        pc,
                        kind,
                        rs1,
                        rs2,
                        imm,
                        row_off,
                        allow_misaligned,
                        domain,
                    );
                    if j == copy_end {
                        writeln!(
                            block_buf,
                            "jmp .L_copy_done_{index}\n.popsection\n.L_copy_done_{index}:"
                        )
                        .unwrap();
                    }
                    if is_last {
                        writeln!(block_buf, "sub r12,{block_len}").unwrap();
                        emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                    }
                } else if let Some(cc) = jcc_name(kind) {
                    if repeats && target == pc {
                        emit_cmp(&mut block_buf, rs1, rs2);
                        writeln!(block_buf, "{cc} .L_self_{index}").unwrap();
                        writeln!(cold, ".L_self_{index}:").unwrap();
                        if row_off > 0 {
                            writeln!(cold, "sub r12,{row_off}").unwrap();
                        }
                        emit_load_imm(&mut cold, "rcx", "ecx", pc);
                        cold.push_str("mov eax,6\njmp jolt_x86_exit\n");
                        emit_count(&mut block_buf, domain);
                        writeln!(block_buf, "sub r12,{block_len}").unwrap();
                        emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                    } else {
                        emit_count(&mut block_buf, domain);
                        writeln!(block_buf, "sub r12,{block_len}").unwrap();
                        emit_cmp(&mut block_buf, rs1, rs2);
                        if let Some(&tidx) = block_starts.get(&target) {
                            if next_block_pc == Some(target) {
                                let inv = invert_jcc(cc);
                                if let Some(&fidx) = block_starts.get(&fallthrough) {
                                    writeln!(block_buf, "{inv} jolt_b_{fidx}").unwrap();
                                } else {
                                    writeln!(block_buf, "{inv} .L_bf_{index}").unwrap();
                                    writeln!(cold, ".L_bf_{index}:").unwrap();
                                    emit_load_imm(&mut cold, "rcx", "ecx", fallthrough);
                                    cold.push_str("jmp jolt_x86_dispatch\n");
                                }
                            } else {
                                writeln!(block_buf, "{cc} jolt_b_{tidx}").unwrap();
                                emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                            }
                        } else {
                            writeln!(block_buf, "{cc} .L_bt_{index}").unwrap();
                            emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                            writeln!(cold, ".L_bt_{index}:").unwrap();
                            emit_load_imm(&mut cold, "rcx", "ecx", target);
                            cold.push_str("jmp jolt_x86_dispatch\n");
                        }
                    }
                } else if kind == Kind::JAL {
                    if repeats && target == pc {
                        if row_off > 0 {
                            writeln!(block_buf, "sub r12,{row_off}").unwrap();
                        }
                        emit_load_imm(&mut block_buf, "rcx", "ecx", pc);
                        block_buf.push_str("mov eax,6\njmp jolt_x86_exit\n");
                    } else {
                        emit_store_imm(&mut block_buf, rd, fallthrough);
                        emit_count(&mut block_buf, domain);
                        writeln!(block_buf, "sub r12,{block_len}").unwrap();
                        if rd_u8 == 1
                            && block_starts.contains_key(&target)
                            && block_starts.contains_key(&fallthrough)
                        {
                            let tidx = block_starts[&target];
                            writeln!(
                                block_buf,
                                "cmp {},64\njae jolt_b_{tidx}\ninc {}",
                                mem64(OFF_SHADOW_DEPTH),
                                mem64(OFF_SHADOW_DEPTH),
                            )
                            .unwrap();
                            emit_load_imm(&mut block_buf, "rax", "eax", fallthrough);
                            writeln!(block_buf, "push rax\ncall jolt_b_{tidx}").unwrap();
                            emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                        } else {
                            emit_edge(&mut block_buf, target, next_block_pc, block_starts);
                        }
                    }
                } else if kind == Kind::JALR {
                    emit_ea(&mut block_buf, rs1, imm, 0);
                    block_buf.push_str("and rax,-2\nmov rcx,rax\n");
                    if repeats {
                        emit_load_imm(&mut block_buf, "rdx", "edx", pc);
                        writeln!(block_buf, "cmp rcx,rdx\nje .L_self_{index}").unwrap();
                        writeln!(cold, ".L_self_{index}:").unwrap();
                        if row_off > 0 {
                            writeln!(cold, "sub r12,{row_off}").unwrap();
                        }
                        emit_load_imm(&mut cold, "rcx", "ecx", pc);
                        cold.push_str("mov eax,6\njmp jolt_x86_exit\n");
                    }
                    emit_store_imm(&mut block_buf, rd, fallthrough);
                    emit_count(&mut block_buf, domain);
                    writeln!(block_buf, "sub r12,{block_len}").unwrap();
                    if rd_u8 == 0 && rs1_u8 == 1 && imm == 0 {
                        writeln!(
                            block_buf,
                            "cmp {},0\nje jolt_x86_dispatch\n\
                             cmp rcx,[rsp+8]\njne jolt_x86_rsb_miss\n\
                             dec {}\nret 8",
                            mem64(OFF_SHADOW_DEPTH),
                            mem64(OFF_SHADOW_DEPTH),
                        )
                        .unwrap();
                    } else if let Some((jmin, jspan)) = jtab_bounds {
                        block_buf.push_str("mov rax,rcx\n");
                        emit_load_imm(&mut block_buf, "rdx", "edx", jmin);
                        writeln!(block_buf, "sub rax,rdx\ntest eax,3\njnz .L_jc_out_{index}")
                            .unwrap();
                        emit_load_imm(&mut block_buf, "rdx", "edx", jspan);
                        writeln!(
                            block_buf,
                            "cmp rax,rdx\njae .L_jc_out_{index}\n\
                             lea rdx,[rip+jolt_x86_jtab]\n\
                             add rdx,rax\n\
                             movsxd rax,dword ptr [rdx]\n\
                             add rax,rdx"
                        )
                        .unwrap();
                        if rd_u8 == 1 && block_starts.contains_key(&fallthrough) {
                            writeln!(
                                block_buf,
                                "cmp {},64\njae .L_jc_nosb_{index}\ninc {}",
                                mem64(OFF_SHADOW_DEPTH),
                                mem64(OFF_SHADOW_DEPTH),
                            )
                            .unwrap();
                            emit_load_imm(&mut block_buf, "rdx", "edx", fallthrough);
                            block_buf.push_str("push rdx\ncall rax\n");
                            emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                            writeln!(cold, ".L_jc_nosb_{index}:\njmp rax").unwrap();
                        } else {
                            block_buf.push_str("jmp rax\n");
                        }
                        writeln!(cold, ".L_jc_out_{index}:\njmp jolt_x86_outside_text").unwrap();
                    } else if rd_u8 == 1 && block_starts.contains_key(&fallthrough) {
                        writeln!(
                            block_buf,
                            "cmp {},64\njae jolt_x86_dispatch\ninc {}",
                            mem64(OFF_SHADOW_DEPTH),
                            mem64(OFF_SHADOW_DEPTH),
                        )
                        .unwrap();
                        emit_load_imm(&mut block_buf, "rdx", "edx", fallthrough);
                        block_buf.push_str("push rdx\ncall jolt_x86_dispatch\n");
                        emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                    } else {
                        block_buf.push_str("jmp jolt_x86_dispatch\n");
                    }
                } else if emit_alu(&mut block_buf, kind, pc, rd, rs1, rs2, imm, index) {
                    emit_count(&mut block_buf, domain);
                    if is_last {
                        writeln!(block_buf, "sub r12,{block_len}").unwrap();
                        emit_edge(&mut block_buf, fallthrough, next_block_pc, block_starts);
                    }
                } else {
                    emit_load_imm(&mut block_buf, "rcx", "ecx", pc);
                    block_buf.push_str("mov eax,3\njmp jolt_x86_exit\n");
                }
            }
            peephole_block(&block_buf, &mut text);
        }

        if !cold.is_empty() {
            text.push_str(".section .text.unlikely,\"ax\",@progbits\n");
            text.push_str(&cold);
        }
        if !rodata.is_empty() {
            text.push_str(".section .rodata,\"a\",@progbits\n.p2align 3\n");
            text.push_str(&rodata);
        }
        text.push_str(".section .note.GNU-stack,\"\",@progbits\n");
        let _ = shard_idx;
        shards.push(text);
    }

    let dispatch = emit_dispatch_asm(
        ordinary,
        blocks,
        block_starts,
        mid_entries,
        nop_ranges,
        regmap,
        allow_misaligned,
    );
    Ok((dispatch, shards))
}

// The descriptor selects the table row, and rcx holds the byte offset. Clobbers r10 and r11.
#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_crossing_count(s: &mut String) {
    writeln!(
        s,
        "mov r10,{}\nmov r10,[r10+{OFF_SEG_CENSUS}]\ninc qword ptr [r10+{OFF_CENSUS_STRADDLES}]\n\
         mov r10,{}\nmov r10d,[r10+12]\nlea r10,[rcx+r10*8]\n\
         lea r11,[rip+jolt_x86_straddle_domains]\nmovzx r10d,word ptr [r11+r10*2]\n\
         cmp r10d,{NO_DOMAIN_U32}\njae 2f\n\
         mov r11,{}\ninc qword ptr [r11+r10*8]\n2:",
        mem64(OFF_SEG),
        mem64(OFF_COLD_DESC),
        mem64(OFF_COUNTS),
    )
    .unwrap();
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_crossing_store(s: &mut String) {
    // Both words must fit the cached writable window before any observation changes.
    writeln!(
        s,
        ".L_cross_store:\nsub r8,{}\njb .L_cold_to_c\nshr r8,3\n\
         lea rax,[r8+1]\ncmp rax,{}\njae .L_cold_to_c\n\
         add r8,{}\nlea rax,[r8+1]\ncmp rax,r15\ncmovg r15,rax\n\
         lea r9,[r14+r8*8]\nmov eax,r11d",
        mem64(OFF_STORE_LO_FAST),
        mem64(OFF_STORE_WORDS_FAST),
        mem64(OFF_STORE_REL_BIAS),
    )
    .unwrap();
    emit_crossing_count(s);

    // BZHI keeps all bits for SD. The high part shifts by (-8 * offset) mod 64.
    writeln!(
        s,
        "shl eax,3\nmov rdx,-1\nbzhi rax,rdx,rax\nmov rdx,{}\nand rdx,rax\n\
         shl ecx,3\nshlx r10,rax,rcx\nandn r10,r10,[r9]\nshlx r11,rdx,rcx\nor r10,r11\n\
         neg ecx\nshrx rax,rax,rcx\nandn r11,rax,[r9+8]\nshrx rdx,rdx,rcx\nor r11,rdx",
        mem64(OFF_COLD_B),
    )
    .unwrap();
    // Adjacent words may be on different dirty pages or have different address widths.
    for (word, value) in [(0, "r10"), (1, "r11")] {
        let slot = format!("[r9+{}]", word * 8);
        writeln!(s, "lea rax,[r8+{word}]\nxor ecx,ecx").unwrap();
        emit_sd_preimage(s, &slot, &format!("[r13+{}]", word * 8));
        emit_sd_update(s, &slot, value);
        emit_store_census(s, 0);
    }
    s.push_str("add r13,16\njmp .L_cold_fast_ret\n");
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
fn emit_dispatch_asm(
    ordinary: &[(usize, &Instruction)],
    blocks: &[(usize, usize)],
    block_starts: &HashMap<u64, usize>,
    mid_entries: &HashMap<u64, usize>,
    nop_ranges: &[(u64, u64)],
    regmap: &RegMap,
    allow_misaligned: bool,
) -> String {
    let off = StructOffsets::compute();
    let mut s = String::with_capacity(64 * 1024);
    s.push_str(".intel_syntax noprefix\n.section .text,\"ax\",@progbits\n");

    // Public entry points:
    //   int jolt_execute(State *s, uint64_t budget, BaseLog *base, void *ctx, Memory memory)
    //   int jolt_execute_batch(..., BatchLog *batch)
    writeln!(
        s,
        ".globl jolt_execute\n\
         .type jolt_execute,@function\n\
         jolt_execute:\n\
         xor r9d,r9d\n\
         .globl jolt_execute_batch\n\
         .type jolt_execute_batch,@function\n\
         jolt_execute_batch:\n\
         push rbp\npush rbx\npush r12\npush r13\npush r14\npush r15\n\
         sub rsp,{FRAME_SIZE}\n\
         lea rbp,[rsp+128]\n\
         mov {},r9\n\
         mov {},rdi\n\
         mov {},rsi\n\
         mov {},rdx\n\
         mov {},rdx\n\
         mov {},rcx\n\
         mov {},r8\n\
         mov {},rsp\n\
         mov {},0\n\
         mov rax,[rdx+{}]\n\
         mov {},rax\n\
         add rax,rsi\n\
         mov [rdx+{}],rax\n\
         mov r9,[rdx+{}]\n\
         mov {},r9\n\
         mov rax,[r9+{OFF_SEG_DIRTY_MARKS}]\nmov {},rax\n\
         mov rax,[r9+{OFF_SEG_COUNTS}]\nmov {},rax",
        mem64(OFF_BATCH),
        mem64(OFF_STATE),
        mem64(OFF_BUDGET),
        mem64(OFF_BASE),
        mem64(OFF_BASE_MEM),
        mem64(OFF_BASE_MEM + 8),
        mem64(OFF_BASE_MEM + 16),
        mem64(OFF_RSP_BASE),
        mem64(OFF_SHADOW_DEPTH),
        off.source_row,
        mem64(OFF_START_ROW),
        off.source_row,
        off.seg,
        mem64(OFF_SEG),
        mem64(OFF_DIRTY_MARKS),
        mem64(OFF_COUNTS),
    )
    .unwrap();

    let nz_off = OFF_CENSUS_NZ + 64 * 8;
    writeln!(
        s,
        "mov rax,[r9+{OFF_SEG_CENSUS}]\nadd rax,{nz_off}\nmov {},rax\n\
         mov r12,rsi\nmov r13,[r9+{OFF_SEG_TAPE}]\n\
         call jolt_x86_refresh_obs\n\
         mov rdi,{}\nmov rcx,[rdi+256]",
        mem64(OFF_CENSUS_NZ_BASE),
        mem64(OFF_STATE),
    )
    .unwrap();

    // Load guest registers x[1..32] from State *s (currently in rdi); load rdi itself last.
    let mut rdi_guest: Option<u8> = None;
    for r in 1_u8..32 {
        let s_off = i32::from(r) * 8;
        match regmap.loc(r) {
            RegLoc::Zero => {}
            RegLoc::Pinned(p) if p.r64 == "rdi" => rdi_guest = Some(r),
            RegLoc::Pinned(p) => writeln!(s, "mov {},[rdi+{s_off}]", p.r64).unwrap(),
            RegLoc::Spilled(foff) => {
                writeln!(s, "mov rax,[rdi+{s_off}]\nmov {},rax", mem64(foff)).unwrap();
            }
        }
    }
    if let Some(r) = rdi_guest {
        writeln!(s, "mov rdi,[rdi+{}]", i32::from(r) * 8).unwrap();
    }
    s.push_str("jmp jolt_x86_dispatch\n");

    // Determine flat jump-table geometry vs sparse fallback.
    let mut min_pc = u64::MAX;
    let mut max_pc = 0_u64;
    for &(_, inst) in ordinary {
        let pc = inst.address();
        min_pc = min_pc.min(pc);
        max_pc = max_pc.max(pc);
    }
    for &(start, end) in nop_ranges {
        if end > start {
            min_pc = min_pc.min(start);
            max_pc = max_pc.max(end - INSTRUCTION_BYTES);
        }
    }
    let slots = if min_pc <= max_pc {
        ((max_pc - min_pc) / INSTRUCTION_BYTES) as usize + 1
    } else {
        0
    };
    let use_jtab = slots > 0 && slots <= MAX_JTAB_SLOTS;

    // jolt_x86_dispatch: rcx = next_pc
    s.push_str(".globl jolt_x86_dispatch\n.hidden jolt_x86_dispatch\njolt_x86_dispatch:\n");
    if use_jtab {
        let span_bytes = (slots as u64) * INSTRUCTION_BYTES;
        s.push_str("mov rax,rcx\n");
        emit_load_imm(&mut s, "rdx", "edx", min_pc);
        s.push_str("sub rax,rdx\ntest eax,3\njnz jolt_x86_outside_text\n");
        emit_load_imm(&mut s, "rdx", "edx", span_bytes);
        s.push_str(
            "cmp rax,rdx\njae jolt_x86_outside_text\n\
             lea rdx,[rip+jolt_x86_jtab]\n\
             add rdx,rax\n\
             movsxd rax,dword ptr [rdx]\n\
             add rax,rdx\n\
             jmp rax\n",
        );
    } else {
        // Sparse binary-search dispatch over sorted (pc, rel_target) entries.
        let count = blocks.len();
        s.push_str("test ecx,3\njnz jolt_x86_outside_text\n");
        if count > 0 {
            writeln!(
                s,
                "lea rdx,[rip+jolt_x86_sparse]\n\
                 push r11\npush r10\nxor r10d,r10d\nmov r11d,{count}\n\
                 .L_sp_loop:\ncmp r10,r11\njae .L_sp_miss\n\
                 lea rax,[r10+r11]\nshr rax,1\n\
                 shl rax,4\ncmp rcx,[rdx+rax]\nje .L_sp_hit\nja .L_sp_hi\n\
                 shr rax,4\nmov r11,rax\njmp .L_sp_loop\n\
                 .L_sp_hi:\nshr rax,4\nlea r10,[rax+1]\njmp .L_sp_loop\n\
                 .L_sp_hit:\nadd rdx,rax\nadd rdx,8\nmovsxd rax,dword ptr [rdx]\nadd rax,rdx\n\
                 pop r10\npop r11\njmp rax\n\
                 .L_sp_miss:\npop r10\npop r11\n"
            )
            .unwrap();
        }
        s.push_str("test r12,r12\njz jolt_x86_outside_text\njmp jolt_x86_slow_step\n");
    }

    // jolt_x86_rsb_miss
    writeln!(
        s,
        ".globl jolt_x86_rsb_miss\n.hidden jolt_x86_rsb_miss\njolt_x86_rsb_miss:\n\
         mov rsp,{}\nmov {},0\njmp jolt_x86_dispatch",
        mem64(OFF_RSP_BASE),
        mem64(OFF_SHADOW_DEPTH),
    )
    .unwrap();

    // jolt_x86_outside_text: rcx = pc
    s.push_str(
        ".globl jolt_x86_outside_text\n.hidden jolt_x86_outside_text\njolt_x86_outside_text:\n\
         mov eax,2\ntest r12,r12\njnz jolt_x86_exit\ntest ecx,3\njnz jolt_x86_exit\n\
         mov eax,1\njmp jolt_x86_exit\n",
    );

    // jolt_x86_flush_max: flushes r15 into node->max_address (clobbers rax, rdx).
    writeln!(
        s,
        ".globl jolt_x86_flush_max\n.hidden jolt_x86_flush_max\njolt_x86_flush_max:\n\
         mov rax,r15\ntest rax,rax\njs 1f\n\
         shl rax,3\nadd rax,{}\n\
         mov rdx,{}\ncmp rax,[rdx+{}]\njbe 1f\nmov [rdx+{}],rax\n1:\nret",
        mem64(OFF_LOAD_LO),
        mem64(OFF_BASE),
        off.max_addr,
        off.max_addr,
    )
    .unwrap();

    // jolt_x86_refresh_obs: refreshes r14 and single-check frame bounds from node & seg
    // (clobbers rax, rcx, rdx, r8, r9, r10, r11; updates r14).
    writeln!(
        s,
        ".globl jolt_x86_refresh_obs\n.hidden jolt_x86_refresh_obs\njolt_x86_refresh_obs:\n\
         mov rdx,{}\nmov r9,{}\nmov rax,[rdx+{}]",
        mem64(OFF_BASE),
        mem64(OFF_SEG),
        off.min_addr,
    )
    .unwrap();
    emit_load_imm(&mut s, "r10", "r10d", RAM_START_ADDRESS);
    writeln!(
        s,
        "cmp rax,r10\njbe .L_ro_min0\n\
         sub rax,r10\nadd rax,7\njnc 1f\nmov rax,-1\n1:\nshr rax,3\njmp .L_ro_clamp\n\
         .L_ro_min0:\nxor eax,eax\n\
         .L_ro_clamp:\n\
         mov r8,[r9+{OFF_SEG_RAM_WORDS}]\ncmp rax,r8\ncmova rax,r8\n\
         mov r11,[rdx+{}]\nlea r14,[r11+rax*8]\n\
         lea rcx,[r10+rax*8]\nmov {},rcx\n\
         sub r8,rax\nmov {},r8\n\
         mov r8,[r9+{OFF_SEG_RAM_SPAN}]\nmov r11,rax\nshl r11,3\nsub r8,r11\nmov {},r8\n\
         mov r8,[r9+{OFF_SEG_RAM_WORD_BIAS}]\nadd r8,rax\nmov {},r8\n\
         mov r11,[r9+{OFF_SEG_STORE_LO}]\ncmp rcx,r11\nja .L_ro_store_clamped\n\
         mov {},r11\n\
         mov r8,[r9+{OFF_SEG_STORE_WORDS}]\nmov {},r8\n\
         mov r8,[r9+{OFF_SEG_STORE_SPAN}]\nmov {},r8\n\
         sub r11,rcx\nshr r11,3\nmov {},r11\njmp .L_ro_max\n\
         .L_ro_store_clamped:\n\
         mov {},rcx\nmov {},0\n\
         mov r8,rcx\nsub r8,r11\n\
         mov r10,[r9+{OFF_SEG_STORE_SPAN}]\nsub r10,r8\njnc 2f\nxor r10d,r10d\n2:\n\
         mov {},r10\n\
         shr r8,3\nmov r10,[r9+{OFF_SEG_STORE_WORDS}]\nsub r10,r8\njnc 3f\nxor r10d,r10d\n3:\n\
         mov {},r10\n\
         .L_ro_max:\n\
         mov rax,[rdx+{}]\ncmp rax,rcx\njb .L_ro_max_neg\n\
         sub rax,rcx\nshr rax,3\nmov r15,rax\njmp .L_ro_io0\n\
         .L_ro_max_neg:\nmov r15,-1\n\
         .L_ro_io0:\n\
         mov r10,[r9+{OFF_SEG_IO0}]\ntest r10,r10\njz .L_ro_io0_empty\n\
         mov r11,[r9+{}+8]\n\
         mov r8,[r9+{}+16]\nand r8,-8\njz .L_ro_io0_empty\n\
         add r8,r11\n\
         mov rax,[rdx+{}]\n\
         cmp rax,r11\njbe .L_ro_io0_use_start\n\
         cmp rax,r8\njae .L_ro_io0_empty\n\
         add rax,7\nand rax,-8\n\
         cmp rax,r8\njae .L_ro_io0_empty\n\
         jmp .L_ro_io0_set\n\
         .L_ro_io0_use_start:\nmov rax,r11\n\
         .L_ro_io0_set:\n\
         mov {},rax\n\
         sub r8,rax\nmov {},r8\n\
         sub rax,r11\nadd r10,rax\nmov {},r10\nret\n\
         .L_ro_io0_empty:\n\
         mov {},0\nmov {},0\nmov {},0\nret",
        off.ram,
        mem64(OFF_LOAD_LO),
        mem64(OFF_LOAD_WORDS),
        mem64(OFF_LOAD_SPAN),
        mem64(OFF_REL_WORD_BIAS),
        mem64(OFF_STORE_LO_FAST),
        mem64(OFF_STORE_WORDS_FAST),
        mem64(OFF_STORE_SPAN_FAST),
        mem64(OFF_STORE_REL_BIAS),
        mem64(OFF_STORE_LO_FAST),
        mem64(OFF_STORE_REL_BIAS),
        mem64(OFF_STORE_SPAN_FAST),
        mem64(OFF_STORE_WORDS_FAST),
        off.max_addr,
        OFF_SEG_IO0,
        OFF_SEG_IO0,
        off.min_addr,
        mem64(OFF_IO0_LO),
        mem64(OFF_IO0_SPAN),
        mem64(OFF_IO0_PTR),
        mem64(OFF_IO0_LO),
        mem64(OFF_IO0_SPAN),
        mem64(OFF_IO0_PTR),
    )
    .unwrap();

    // jolt_x86_gf128: xmm0 = [a1, a0], xmm1 = [b1, b0] -> xmm0 = gf128(a, b)
    s.push_str(
        ".globl jolt_x86_gf128\n.hidden jolt_x86_gf128\njolt_x86_gf128:\n\
         movdqa xmm2,xmm0\npclmulqdq xmm2,xmm1,0x00\n\
         movdqa xmm3,xmm0\npclmulqdq xmm3,xmm1,0x11\n\
         pshufd xmm4,xmm0,0x4e\npxor xmm4,xmm0\n\
         pshufd xmm5,xmm1,0x4e\npxor xmm5,xmm1\n\
         pclmulqdq xmm4,xmm5,0x00\npxor xmm4,xmm2\npxor xmm4,xmm3\n\
         movdqa xmm5,xmm4\npsrldq xmm5,8\npxor xmm3,xmm5\n\
         pslldq xmm4,8\npxor xmm2,xmm4\n\
         mov eax,0x87\nmovq xmm5,rax\n\
         movdqa xmm4,xmm3\npclmulqdq xmm4,xmm5,0x00\npxor xmm2,xmm4\n\
         pclmulqdq xmm3,xmm5,0x01\n\
         movdqa xmm4,xmm3\npslldq xmm4,8\npxor xmm2,xmm4\n\
         pclmulqdq xmm3,xmm5,0x01\npxor xmm2,xmm3\n\
         movdqa xmm0,xmm2\nret\n",
    );

    if allow_misaligned {
        // rax is the lowest guest address and rdx the span in words. Return
        // the first complete word and byte offset, or carry before any update.
        writeln!(
            s,
            ".globl jolt_x86_ld_window\n.hidden jolt_x86_ld_window\njolt_x86_ld_window:\n\
             mov ecx,eax\nand ecx,7\nsub rax,{0}\njb .L_ld_window_io\n\
             test ecx,ecx\njz .L_ld_window_miss\nshr rax,3\nlea rdx,[rax+rdx+1]\n\
             cmp rdx,{1}\njae .L_ld_window_miss\ncmp rdx,r15\ncmovg r15,rdx\n\
             lea rax,[r14+rax*8]\nclc\nret\n\
             .L_ld_window_io:\nadd rax,{0}\nsub rax,{2}\njb .L_ld_window_miss\n\
             lea rdx,[rdx*8+7]\nadd rdx,rax\njc .L_ld_window_miss\n\
             cmp rdx,{3}\njae .L_ld_window_miss\ncmp r15,0\njl .L_ld_window_miss\n\
             and rax,-8\nadd rax,{4}\nclc\nret\n.L_ld_window_miss:\nstc\nret",
            mem64(OFF_LOAD_LO),
            mem64(OFF_LOAD_WORDS),
            mem64(OFF_IO0_LO),
            mem64(OFF_IO0_SPAN),
            mem64(OFF_IO0_PTR),
        )
        .unwrap();
    }

    // Specialized zero-spill cold load helpers for `domain.is_none()` loads.
    // Use only scratch regs (`rax`, `rcx`, `rdx`) for L1 Zicclsm RAM straddles and L2 `io_regions[0]`.
    s.push_str(".L_cl_fb_saved:\n");
    writeln!(
        s,
        "mov rax,{}\nmov rcx,{}\nxor edx,edx\njmp jolt_x86_cold_access",
        mem64(OFF_COLD_A),
        mem64(OFF_COLD_DESC),
    )
    .unwrap();
    for (name, w, ext) in [
        ("lhu", 2_u32, "movzx edx,dx\n"),
        ("lh", 2_u32, "movsx rdx,dx\n"),
        ("lwu", 4_u32, "mov edx,edx\n"),
        ("lw", 4_u32, "movsxd rdx,edx\n"),
        ("ld", 8_u32, ""),
    ] {
        writeln!(
            s,
            ".globl jolt_x86_cold_load_{name}\n\
             .hidden jolt_x86_cold_load_{name}\n\
             jolt_x86_cold_load_{name}:\n\
             mov {},rax\n\
             mov {},rcx\n\
             movsxd rdx,dword ptr [rcx+24]\n\
             add rdx,rax",
            mem64(OFF_COLD_A),
            mem64(OFF_COLD_DESC),
        )
        .unwrap();
        if allow_misaligned {
            // Both words must be readable before the unaligned value and its tape
            // pair can share a base. Partial advice words need the zero-padding path.
            writeln!(
                s,
                "mov rax,rdx\n\
                 sub rax,{}\n\
                 jb .L_cl_io_{name}\n\
                 mov ecx,eax\n\
                 and ecx,7\n\
                 cmp ecx,{}\n\
                 jbe .L_cl_fb_saved\n\
                 shr rax,3\n\
                 lea rdx,[rax+1]\n\
                 cmp rdx,{}\n\
                 jae .L_cl_fb_saved\n\
                 cmp rdx,r15\ncmovg r15,rdx\n\
                 lea rax,[r14+rax*8]\n\
                 .L_cl_pair_{name}:\n\
                 movdqu xmm0,[rax]\n\
                 movq xmm1,[rax+rcx]\n\
                 movdqu [r13],xmm0\n\
                 add r13,16\n\
                 mov rdx,{}\n\
                 mov rdx,[rdx+{OFF_SEG_CENSUS}]\n\
                 inc qword ptr [rdx+{OFF_CENSUS_STRADDLES}]\n\
                 mov rdx,{}\n\
                 mov edx,[rdx+12]\n\
                 lea rdx,[rcx+rdx*8]\n\
                 lea rax,[rip+jolt_x86_straddle_domains]\n\
                 movzx edx,word ptr [rax+rdx*2]\n\
                 cmp edx,{NO_DOMAIN_U32}\n\
                 jae 2f\n\
                 mov rax,{}\n\
                 inc qword ptr [rax+rdx*8]\n\
                 2:\n\
                 movq rdx,xmm1\n\
                 {ext}ret",
                mem64(OFF_LOAD_LO),
                8 - w,
                mem64(OFF_LOAD_WORDS),
                mem64(OFF_SEG),
                mem64(OFF_COLD_DESC),
                mem64(OFF_COUNTS),
            )
            .unwrap();
        }
        writeln!(
            s,
            ".L_cl_io_{name}:\n\
             mov ecx,edx\n\
             and ecx,7\n\
             sub rdx,{}\n\
             cmp rdx,{}\n\
             jae .L_cl_fb_saved\n\
             cmp r15,0\n\
             jl .L_cl_fb_saved\n\
             and rdx,-8",
            mem64(OFF_IO0_LO),
            mem64(OFF_IO0_SPAN),
        )
        .unwrap();
        if allow_misaligned {
            writeln!(
                s,
                "cmp ecx,{}\n\
                 jbe 3f\n\
                 lea rax,[rdx+8]\n\
                 cmp rax,{}\n\
                 jae .L_cl_fb_saved\n\
                 mov rax,rdx\n\
                 add rax,{}\n\
                 jmp .L_cl_pair_{name}\n\
                 3:",
                8 - w,
                mem64(OFF_IO0_SPAN),
                mem64(OFF_IO0_PTR),
            )
            .unwrap();
        } else {
            writeln!(s, "test ecx,{}\njnz .L_cl_fb_saved", w - 1).unwrap();
        }
        writeln!(
            s,
            "add rdx,{}\nmov rdx,[rdx]\nmov [r13],rdx\nadd r13,8",
            mem64(OFF_IO0_PTR),
        )
        .unwrap();
        if w < 8 {
            writeln!(s, "shl ecx,3\nshrx rdx,rdx,rcx\n{ext}ret").unwrap();
        } else {
            s.push_str("ret\n");
        }
    }

    // jolt_x86_cold_access: rax = a, rdx = b, rcx = &X86AccessDesc -> rdx = loaded (or exits on error)
    writeln!(
        s,
        ".globl jolt_x86_cold_access\n.hidden jolt_x86_cold_access\njolt_x86_cold_access:\n\
         mov {},rax\nmov {},rdx\nmov {},rcx\n\
         mov {},r8\nmov {},r9\nmov {},r10\nmov {},r11\n\
         movsxd r8,dword ptr [rcx+24]\nadd r8,rax\n\
         mov r9,[rcx]\n\
         mov rcx,r9\nshr rcx,32\nand ecx,3\nmov r11d,1\nshl r11d,cl\n\
         bt r9,35\njc .L_cold_store",
        mem64(OFF_COLD_A),
        mem64(OFF_COLD_B),
        mem64(OFF_COLD_DESC),
        mem64(OFF_SAVE_REGS + 16),
        mem64(OFF_SAVE_REGS + 24),
        mem64(OFF_SAVE_REGS + 32),
        mem64(OFF_SAVE_REGS + 40),
    )
    .unwrap();
    if allow_misaligned {
        // Sub-case L1: Zicclsm RAM straddle load.
        writeln!(
            s,
            "mov r10,r8\nsub r10,{}\njb .L_cold_try_io\n\
             cmp r10,{}\njae .L_cold_to_c\n\
             lea rax,[r10+r11]\ncmp rax,{}\nja .L_cold_to_c\n\
             mov ecx,r8d\nand ecx,7\nlea eax,[rcx+r11]\ncmp eax,8\njbe .L_cold_to_c\n\
             shr r10,3\nlea rax,[r10+1]\ncmp rax,r15\ncmovg r15,rax\n\
             mov rax,[r14+r10*8]\nmov rdx,[r14+r10*8+8]\n\
             mov [r13],rax\nmov [r13+8],rdx\nadd r13,16",
            mem64(OFF_LOAD_LO),
            mem64(OFF_LOAD_SPAN),
            mem64(OFF_LOAD_SPAN),
        )
        .unwrap();
        emit_crossing_count(&mut s);
        s.push_str("shl ecx,3\nshrd rax,rdx,cl\nmov rdx,rax\njmp .L_cold_extract\n");
    }
    // Sub-case L2: io_regions[0] non-straddling load via frame-cached bounds.
    s.push_str(".L_cold_try_io:\n");
    if !allow_misaligned {
        s.push_str("lea eax,[r11-1]\ntest r8d,eax\njnz .L_cold_to_c\n");
    }
    writeln!(
        s,
        "mov ecx,r8d\nand ecx,7\nlea eax,[rcx+r11]\ncmp eax,8\nja .L_cold_to_c\n\
         mov rax,r8\nsub rax,{}\ncmp rax,{}\njae .L_cold_to_c\n\
         cmp r15,0\njl .L_cold_to_c\n\
         and rax,-8\n\
         mov r10,{}\nmov rdx,[r10+rax]\n\
         mov [r13],rdx\nadd r13,8\n\
         mov r10,{}\nmov eax,dword ptr [r10+8]\ncmp eax,{NO_DOMAIN_U32}\njae 4f\n\
         mov r10,{}\ninc qword ptr [r10+rax*8]\n4:\n\
         shl ecx,3\nshrx rdx,rdx,rcx\n\
         .L_cold_extract:\n\
         mov rcx,r9\nshr rcx,32\nand ecx,3\n\
         mov eax,8\nshl eax,cl\n\
         mov ecx,64\nsub ecx,eax\n\
         shlx rdx,rdx,rcx\n\
         shrx r10,rdx,rcx\n\
         sarx rdx,rdx,rcx\n\
         bt r9,34\ncmovnc rdx,r10\n\
         .L_cold_fast_ret:\n\
         mov r8,{}\nmov r9,{}\nmov r10,{}\nmov r11,{}\nret",
        mem64(OFF_IO0_LO),
        mem64(OFF_IO0_SPAN),
        mem64(OFF_IO0_PTR),
        mem64(OFF_COLD_DESC),
        mem64(OFF_COUNTS),
        mem64(OFF_SAVE_REGS + 16),
        mem64(OFF_SAVE_REGS + 24),
        mem64(OFF_SAVE_REGS + 32),
        mem64(OFF_SAVE_REGS + 40),
    )
    .unwrap();

    s.push_str(".L_cold_store:\n");
    if allow_misaligned {
        s.push_str("mov ecx,r8d\nand ecx,7\nlea eax,[rcx+r11]\ncmp eax,8\nja .L_cross_store\n");
    } else {
        s.push_str("lea eax,[r11-1]\ntest r8d,eax\njnz .L_cold_to_c\nmov ecx,r8d\nand ecx,7\n");
    }
    // Non-crossing store to .data or .bss.
    writeln!(
        s,
        "mov r10,{}\ncmp r8,[r10+{OFF_SEG_DATA_LO}]\njb .L_cold_to_c\n\
         cmp r8,[r10+{OFF_SEG_DATA_HI}]\njae .L_cold_to_c\n\
         mov rdx,r8\nand rdx,-8\n\
         mov rax,{}\ncmp rdx,[rax+{}]\njb .L_cold_to_c\n\
         cmp rdx,[rax+{}]\njbe 5f\nmov [rax+{}],rdx\n5:",
        mem64(OFF_SEG),
        mem64(OFF_BASE),
        off.min_addr,
        off.max_addr,
        off.max_addr,
    )
    .unwrap();
    emit_load_imm(&mut s, "r9", "r9d", RAM_START_ADDRESS);
    writeln!(
        s,
        "sub rdx,r9\nshr rdx,3\n\
         mov rax,[rax+{}]\nlea r9,[rax+rdx*8]\n\
         mov rax,[r9]\nmov [r13],rax\nadd r13,8\n\
         cmp r11d,8\njne .L_cold_store_sub\n\
         mov r10,{}\njmp .L_cold_store_wr\n\
         .L_cold_store_sub:\n\
         shl r11d,3\nmov r10d,1\nshlx r10,r10,r11\ndec r10\n\
         shl ecx,3\nmov r11,{}\nand r11,r10\nshlx r11,r11,rcx\n\
         shlx r10,r10,rcx\nandn r10,r10,rax\nor r10,r11\n\
         .L_cold_store_wr:\n\
         mov [r9],r10\n\
         mov r11,{}\nadd rdx,[r11+{OFF_SEG_RAM_WORD_BIAS}]\n\
         mov r9,rdx\nshr r9,12\nmov r11,{}\nmov byte ptr [r11+r9],1\n\
         test rax,rax\nsete al\ntest r10,r10\nsete cl\ncmp al,cl\nje 6f\n\
         movzx ecx,cl\nneg rcx\nor rcx,1\n\
         lzcnt r9,rdx\nneg r9\nshl r9,3\nadd r9,{}\nadd qword ptr [r9],rcx\n6:\n\
         mov r10,{}\nmov eax,dword ptr [r10+8]\ncmp eax,{NO_DOMAIN_U32}\njae .L_cold_fast_ret\n\
         mov r10,{}\ninc qword ptr [r10+rax*8]\njmp .L_cold_fast_ret",
        off.ram,
        mem64(OFF_COLD_B),
        mem64(OFF_COLD_B),
        mem64(OFF_SEG),
        mem64(OFF_DIRTY_MARKS),
        mem64(OFF_CENSUS_NZ_BASE),
        mem64(OFF_COLD_DESC),
        mem64(OFF_COUNTS),
    )
    .unwrap();

    if allow_misaligned {
        emit_crossing_store(&mut s);
    }
    // The general handler also updates the cached window after a new minimum address.
    writeln!(
        s,
        ".L_cold_to_c:\n\
         mov {},rsi\nmov {},rdi\n\
         call jolt_x86_flush_max\n\
         mov rsi,{}\nmov [rsi+{OFF_SEG_TAPE}],r13\n\
         lea rdi,[rbp+{}]\nmov rsi,{}\nmov rdx,{}\nmov rcx,{}\nmov r8,r12\nlea r9,[rbp+{}]\n\
         sub rsp,8\ncall jolt_x86_access_c\nadd rsp,8\n\
         mov {},eax\n\
         mov rdx,{}\nmov r13,[rdx+{OFF_SEG_TAPE}]\n\
         call jolt_x86_refresh_obs\n\
         mov rsi,{}\nmov rdi,{}\nmov r8,{}\nmov r9,{}\nmov r10,{}\nmov r11,{}\n\
         mov eax,{}\ntest eax,eax\njnz .L_cold_acc_err\nmov rdx,{}\nret\n\
         .L_cold_acc_err:\nmov rax,{}\nmov edx,dword ptr [rax+28]\nsub r12,rdx\n\
         mov rcx,qword ptr [rax+16]\nmov eax,4\njmp jolt_x86_exit",
        mem64(OFF_SAVE_REGS),
        mem64(OFF_SAVE_REGS + 8),
        mem64(OFF_SEG),
        OFF_BASE_MEM,
        mem64(OFF_COLD_DESC),
        mem64(OFF_COLD_A),
        mem64(OFF_COLD_B),
        OFF_LOADED,
        mem32(OFF_COLD_A),
        mem64(OFF_SEG),
        mem64(OFF_SAVE_REGS),
        mem64(OFF_SAVE_REGS + 8),
        mem64(OFF_SAVE_REGS + 16),
        mem64(OFF_SAVE_REGS + 24),
        mem64(OFF_SAVE_REGS + 32),
        mem64(OFF_SAVE_REGS + 40),
        mem32(OFF_COLD_A),
        mem64(OFF_LOADED),
        mem64(OFF_COLD_DESC),
    )
    .unwrap();

    // jolt_x86_port_call: rcx = &X86PortDesc
    s.push_str(".globl jolt_x86_port_call\n.hidden jolt_x86_port_call\njolt_x86_port_call:\n");
    for (idx, reg) in [10_u8, 11, 12].into_iter().enumerate() {
        emit_load_reg(&mut s, "rax", "eax", regmap.loc(reg));
        writeln!(s, "mov {},rax", mem64(OFF_BASES + (idx as i32) * 8)).unwrap();
    }
    writeln!(
        s,
        "mov {},rsi\nmov {},rdi\nmov {},r8\nmov {},r9\nmov {},r10\nmov {},r11\n\
         mov {},rcx\n\
         call jolt_x86_flush_max\n\
         mov rdx,{}\nmov rax,[rdx+{}]\nmov {},rax\nmov rax,[rdx+{}]\nmov {},rax\n\
         mov rsi,{}\nmov [rsi+{OFF_SEG_TAPE}],r13\n\
         mov rcx,{}\n\
         lea rdi,[rbp+{}]\nmov rsi,[rcx]\nmov rax,{}\nmov rdx,[rax+{}]\nsub rdx,r12\n\
         mov r8d,dword ptr [rcx+8]\nlea rcx,[rbp+{}]\n\
         sub rsp,8\ncall jolt_segment_port\nadd rsp,8\n\
         mov {},eax\n\
         mov rdx,{}\nmov r13,[rdx+{OFF_SEG_TAPE}]\n\
         mov rdx,{}\n\
         mov rax,[rdx+{}]\ncmp rax,{}\njne .L_port_refresh\n\
         mov rax,[rdx+{}]\ncmp rax,{}\njne .L_port_refresh\n\
         mov rax,[rdx+{}]\nmov rcx,{}\ncmp rax,rcx\njb .L_port_after_obs\n\
         sub rax,rcx\nshr rax,3\ncmp rax,r15\ncmovg r15,rax\njmp .L_port_after_obs\n\
         .L_port_refresh:\n\
         call jolt_x86_refresh_obs\n\
         .L_port_after_obs:\n\
         mov rsi,{}\nmov rdi,{}\nmov r8,{}\nmov r9,{}\nmov r10,{}\nmov r11,{}\n\
         mov eax,{}\ntest eax,eax\njnz .L_port_err\n\
         mov rax,{}\nmov ecx,dword ptr [rax+12]\nmov rdx,{}\nmov rdx,[rdx+{OFF_SEG_CALLS}]\n\
         inc qword ptr [rdx+rcx]\n\
         mov ecx,dword ptr [rax+16]\ncmp ecx,{NO_DOMAIN_U32}\njae 1f\n\
         mov rdx,{}\ninc qword ptr [rdx+rcx*8]\n1:\ndec r12\nret\n\
         .L_port_err:\nmov rax,{}\nmov rcx,[rax]\nmov eax,4\njmp jolt_x86_exit",
        mem64(OFF_SAVE_REGS),
        mem64(OFF_SAVE_REGS + 8),
        mem64(OFF_SAVE_REGS + 16),
        mem64(OFF_SAVE_REGS + 24),
        mem64(OFF_SAVE_REGS + 32),
        mem64(OFF_SAVE_REGS + 40),
        mem64(OFF_COLD_DESC),
        mem64(OFF_BASE),
        off.min_addr,
        mem64(OFF_COLD_A),
        off.ram,
        mem64(OFF_COLD_B),
        mem64(OFF_SEG),
        mem64(OFF_COLD_DESC),
        OFF_BASE_MEM,
        mem64(OFF_BASE),
        off.source_row,
        OFF_BASES,
        mem32(OFF_LOADED),
        mem64(OFF_SEG),
        mem64(OFF_BASE),
        off.min_addr,
        mem64(OFF_COLD_A),
        off.ram,
        mem64(OFF_COLD_B),
        off.max_addr,
        mem64(OFF_LOAD_LO),
        mem64(OFF_SAVE_REGS),
        mem64(OFF_SAVE_REGS + 8),
        mem64(OFF_SAVE_REGS + 16),
        mem64(OFF_SAVE_REGS + 24),
        mem64(OFF_SAVE_REGS + 32),
        mem64(OFF_SAVE_REGS + 40),
        mem32(OFF_LOADED),
        mem64(OFF_COLD_DESC),
        mem64(OFF_SEG),
        mem64(OFF_COUNTS),
        mem64(OFF_COLD_DESC),
    )
    .unwrap();

    // jolt_x86_slow_step: rcx = pc (reached on rem < block_len, mid-block jump, or NOP range)
    writeln!(
        s,
        ".globl jolt_x86_slow_step\n.hidden jolt_x86_slow_step\njolt_x86_slow_step:\n\
         test r12,r12\njz .L_step_ret1\n\
         mov rsp,{}\nmov {},0\n\
         mov rdx,{}\nmov qword ptr [rdx],0\nmov [rdx+256],rcx",
        mem64(OFF_RSP_BASE),
        mem64(OFF_SHADOW_DEPTH),
        mem64(OFF_STATE),
    )
    .unwrap();
    for r in 1_u8..32 {
        let s_off = i32::from(r) * 8;
        match regmap.loc(r) {
            RegLoc::Zero => {}
            RegLoc::Pinned(p) => writeln!(s, "mov [rdx+{s_off}],{}", p.r64).unwrap(),
            RegLoc::Spilled(foff) => {
                writeln!(s, "mov rax,{}\nmov [rdx+{s_off}],rax", mem64(foff)).unwrap();
            }
        }
    }
    writeln!(
        s,
        "call jolt_x86_flush_max\n\
         mov rdx,{}\nmov rax,[rdx+{}]\nmov {},rax\nmov rax,[rdx+{}]\nmov {},rax\n\
         mov rax,{}\nmov [rax+{OFF_SEG_TAPE}],r13\n\
         mov {},r12\n\
         mov rdi,{}\nlea rsi,[rbp+{}]\nlea rdx,[rbp+{}]\n\
         call jolt_x86_step_c\n\
         mov r12,{}\n\
         cmp eax,5\njne .L_step_exit_ready\n\
         mov rdx,{}\nmov r13,[rdx+{OFF_SEG_TAPE}]\n\
         mov rax,[rdx+{OFF_SEG_COUNTS}]\nmov {},rax\n\
         mov rax,[rdx+{OFF_SEG_CENSUS}]\nadd rax,{nz_off}\nmov {},rax\n\
         mov rdx,{}\nmov rax,[rdx+{}]\nsub rax,{}\nmov {},rax\n\
         mov rax,[rdx+{}]\ncmp rax,{}\njne .L_step_refresh\n\
         mov rax,[rdx+{}]\ncmp rax,{}\njne .L_step_refresh\n\
         mov rax,[rdx+{}]\nmov rcx,{}\ncmp rax,rcx\njb .L_step_max_neg\n\
         sub rax,rcx\nshr rax,3\nmov r15,rax\njmp .L_step_after_obs\n\
         .L_step_max_neg:\nmov r15,-1\njmp .L_step_after_obs\n\
         .L_step_refresh:\ncall jolt_x86_refresh_obs\n\
         .L_step_after_obs:\n\
         mov rdx,{}\nmov rcx,[rdx+256]",
        mem64(OFF_BASE),
        off.min_addr,
        mem64(OFF_COLD_A),
        off.ram,
        mem64(OFF_COLD_B),
        mem64(OFF_SEG),
        mem64(OFF_COLD_DESC),
        mem64(OFF_STATE),
        OFF_COLD_DESC,
        OFF_BASE_MEM,
        mem64(OFF_COLD_DESC),
        mem64(OFF_SEG),
        mem64(OFF_COUNTS),
        mem64(OFF_CENSUS_NZ_BASE),
        mem64(OFF_BASE),
        off.source_row,
        mem64(OFF_BUDGET),
        mem64(OFF_START_ROW),
        off.min_addr,
        mem64(OFF_COLD_A),
        off.ram,
        mem64(OFF_COLD_B),
        off.max_addr,
        mem64(OFF_LOAD_LO),
        mem64(OFF_STATE),
    )
    .unwrap();
    // Reload spilled regs first via r8, then pinned regs (preserving rcx = pc).
    for r in 1_u8..32 {
        let s_off = i32::from(r) * 8;
        if let RegLoc::Spilled(foff) = regmap.loc(r) {
            writeln!(s, "mov r8,[rdx+{s_off}]\nmov {},r8", mem64(foff)).unwrap();
        }
    }
    for r in 1_u8..32 {
        let s_off = i32::from(r) * 8;
        if let RegLoc::Pinned(p) = regmap.loc(r) {
            writeln!(s, "mov {},[rdx+{s_off}]", p.r64).unwrap();
        }
    }
    writeln!(
        s,
        "jmp jolt_x86_dispatch\n\
         .L_step_exit_ready:\n\
         mov {},eax\njmp .L_exit_state_ready\n\
         .L_step_ret1:\nmov eax,1\njmp jolt_x86_exit",
        mem32(OFF_LOADED),
    )
    .unwrap();

    // jolt_x86_exit: eax = status, rcx = final_pc
    writeln!(
        s,
        ".globl jolt_x86_exit\n.hidden jolt_x86_exit\njolt_x86_exit:\n\
         mov rsp,{}\nmov {},eax\n\
         cmp eax,1\njne .L_exit_spill\n\
         mov rdx,{}\ntest rdx,rdx\njz .L_exit_spill\n\
         cmp qword ptr [rdx+128],0\njne .L_exit_spill\n\
         mov rax,[rdx+120]\ninc rax\ncmp rax,[rdx+112]\njae .L_exit_spill\n\
         mov {},0\nmov {},rcx\n\
         mov {},rsi\nmov {},rdi\nmov {},r8\nmov {},r9\nmov {},r10\nmov {},r11\n\
         mov rax,{}\nmov [rax+{OFF_SEG_TAPE}],r13\n\
         call jolt_x86_flush_max\n\
         mov rax,{}\nmov rdx,[rax+120]\nimul rdx,rdx,288\nmov rdi,[rax+8]\nadd rdi,rdx",
        mem64(OFF_RSP_BASE),
        mem32(OFF_LOADED),
        mem64(OFF_BATCH),
        mem64(OFF_SHADOW_DEPTH),
        mem64(OFF_BATCH_PC),
        mem64(OFF_SAVE_REGS),
        mem64(OFF_SAVE_REGS + 8),
        mem64(OFF_SAVE_REGS + 16),
        mem64(OFF_SAVE_REGS + 24),
        mem64(OFF_SAVE_REGS + 32),
        mem64(OFF_SAVE_REGS + 40),
        mem64(OFF_SEG),
        mem64(OFF_BATCH),
    )
    .unwrap();
    for r in 1_u8..32 {
        let cp_off = i32::from(r - 1) * 8;
        match regmap.loc(r) {
            RegLoc::Zero => {}
            RegLoc::Pinned(p) => {
                let saved = match p.r64 {
                    "rsi" => Some(OFF_SAVE_REGS),
                    "rdi" => Some(OFF_SAVE_REGS + 8),
                    "r8" => Some(OFF_SAVE_REGS + 16),
                    "r9" => Some(OFF_SAVE_REGS + 24),
                    "r10" => Some(OFF_SAVE_REGS + 32),
                    "r11" => Some(OFF_SAVE_REGS + 40),
                    _ => None,
                };
                if let Some(save_off) = saved {
                    writeln!(s, "mov rax,{}\nmov [rdi+{cp_off}],rax", mem64(save_off)).unwrap();
                } else {
                    writeln!(s, "mov [rdi+{cp_off}],{}", p.r64).unwrap();
                }
            }
            RegLoc::Spilled(foff) => {
                writeln!(s, "mov rax,{}\nmov [rdi+{cp_off}],rax", mem64(foff)).unwrap();
            }
        }
    }
    writeln!(
        s,
        "mov rdi,{}\nmov rsi,{}\nmov rdx,{}\ncall jolt_x86_batch_next_c\n\
         mov rdx,{}\nmov rax,[rdx+{OFF_SEG_COUNTS}]\nmov {},rax\n\
         mov rax,[rdx+{OFF_SEG_CENSUS}]\nadd rax,{nz_off}\nmov {},rax\n\
         mov rdx,{}\nmov r12,{}\nmov rax,[rdx+{}]\nsub rax,r12\nmov {},rax\n\
         mov r15,-1\nmov rcx,{}\n\
         mov rsi,{}\nmov rdi,{}\nmov r8,{}\nmov r9,{}\nmov r10,{}\nmov r11,{}\n\
         jmp jolt_x86_dispatch\n\
         .L_exit_spill:\n\
         mov rdx,{}\nmov qword ptr [rdx],0\nmov [rdx+256],rcx",
        mem64(OFF_BASE),
        mem64(OFF_BATCH),
        mem64(OFF_BATCH_PC),
        mem64(OFF_SEG),
        mem64(OFF_COUNTS),
        mem64(OFF_CENSUS_NZ_BASE),
        mem64(OFF_BASE),
        mem64(OFF_BUDGET),
        off.source_row,
        mem64(OFF_START_ROW),
        mem64(OFF_BATCH_PC),
        mem64(OFF_SAVE_REGS),
        mem64(OFF_SAVE_REGS + 8),
        mem64(OFF_SAVE_REGS + 16),
        mem64(OFF_SAVE_REGS + 24),
        mem64(OFF_SAVE_REGS + 32),
        mem64(OFF_SAVE_REGS + 40),
        mem64(OFF_STATE),
    )
    .unwrap();
    for r in 1_u8..32 {
        let s_off = i32::from(r) * 8;
        match regmap.loc(r) {
            RegLoc::Zero => {}
            RegLoc::Pinned(p) => writeln!(s, "mov [rdx+{s_off}],{}", p.r64).unwrap(),
            RegLoc::Spilled(foff) => {
                writeln!(s, "mov rax,{}\nmov [rdx+{s_off}],rax", mem64(foff)).unwrap();
            }
        }
    }
    writeln!(
        s,
        "mov rsi,{}\nmov [rsi+{OFF_SEG_TAPE}],r13\n\
         call jolt_x86_flush_max\n\
         .L_exit_state_ready:\n\
         mov rdx,{}\ntest rdx,rdx\njz .L_exit_single\n\
         mov rdi,{}\nmov rsi,{}\nmov rcx,r12\ncall jolt_x86_batch_finish_c\n\
         jmp .L_exit_epilogue\n\
         .L_exit_single:\n\
         mov rdx,{}\nmov rsi,{}\n\
         mov r8,{}\nsub r8,r12\nmov [rdx+264],r8\n\
         mov r9,{}\nmov r10,{}\nadd r10,r8\nmov [r9+{}],r10\n\
         mov r10,[r9+{}]\ntest r10,r10\njz .L_no_hiw\n\
         mov r11,[r9+{}]\ncmp r10,r11\njb .L_no_hiw\n\
         sub r10,r11\nshr r10,3\n\
         mov r11,[rsi+{OFF_SEG_CENSUS}]\ncmp r10,[r11+{OFF_CENSUS_HI_WORD}]\njbe .L_no_hiw\n\
         mov [r11+{OFF_CENSUS_HI_WORD}],r10\n\
         .L_no_hiw:\n\
         .L_exit_epilogue:\n\
         mov eax,{}\nadd rsp,{FRAME_SIZE}\n\
         pop r15\npop r14\npop r13\npop r12\npop rbx\npop rbp\nret",
        mem64(OFF_SEG),
        mem64(OFF_BATCH),
        mem64(OFF_STATE),
        mem64(OFF_BASE),
        mem64(OFF_STATE),
        mem64(OFF_SEG),
        mem64(OFF_BUDGET),
        mem64(OFF_BASE),
        mem64(OFF_START_ROW),
        off.source_row,
        off.max_addr,
        off.lowest,
        mem32(OFF_LOADED),
    )
    .unwrap();

    // Emit jump table or sparse lookup table in .rodata.
    s.push_str(".section .rodata,\"a\",@progbits\n.p2align 3\n");
    if use_jtab {
        let mut mid_pcs = HashSet::new();
        for &(start, end) in blocks {
            for &(_, inst) in &ordinary[start + 1..end] {
                let _ = mid_pcs.insert(inst.address());
            }
        }
        let mut slot_entries: Vec<Option<usize>> = vec![None; slots];
        let mut mid_slot_entries: Vec<Option<usize>> = vec![None; slots];
        let mut is_slow = vec![false; slots];
        for (&pc, &idx) in block_starts {
            let slot = ((pc - min_pc) / INSTRUCTION_BYTES) as usize;
            slot_entries[slot] = Some(idx);
        }
        for (&pc, &idx) in mid_entries {
            let slot = ((pc - min_pc) / INSTRUCTION_BYTES) as usize;
            mid_slot_entries[slot] = Some(idx);
        }
        for pc in mid_pcs {
            let slot = ((pc - min_pc) / INSTRUCTION_BYTES) as usize;
            is_slow[slot] = true;
        }
        for &(start, end) in nop_ranges {
            let mut pc = start;
            while pc < end {
                let slot = ((pc - min_pc) / INSTRUCTION_BYTES) as usize;
                is_slow[slot] = true;
                pc += INSTRUCTION_BYTES;
            }
        }
        s.push_str(".p2align 2\n.globl jolt_x86_jtab\n.hidden jolt_x86_jtab\njolt_x86_jtab:\n");
        for slot in 0..slots {
            if let Some(idx) = slot_entries[slot] {
                writeln!(s, ".long jolt_b_{idx}-.").unwrap();
            } else if let Some(idx) = mid_slot_entries[slot] {
                writeln!(s, ".long jolt_m_{idx}-.").unwrap();
            } else if is_slow[slot] {
                s.push_str(".long jolt_x86_slow_step-.\n");
            } else {
                s.push_str(".long jolt_x86_outside_text-.\n");
            }
        }
    } else if !blocks.is_empty() {
        let mut sorted: Vec<(u64, usize)> = blocks
            .iter()
            .map(|&(start, _)| (ordinary[start].1.address(), ordinary[start].0))
            .collect();
        sorted.sort_unstable_by_key(|&(pc, _)| pc);
        s.push_str(".p2align 4\njolt_x86_sparse:\n");
        for (pc, idx) in sorted {
            writeln!(s, ".quad {pc}\n.long jolt_b_{idx}-.,0").unwrap();
        }
    }
    s.push_str(".section .note.GNU-stack,\"\",@progbits\n");
    s
}
