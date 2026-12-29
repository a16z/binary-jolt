//! Single-pass device segment execution: executes scout segments on the GPU
//! from checkpoints, an immutable validated program table, the RAM tape, and
//! port records, checking replay invariants with a sticky device fault.

#[cfg(test)]
mod tests;

use std::ffi::{c_int, c_void};
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::mem::{size_of, zeroed};
use std::ptr;
use std::time::Instant;

use binary_jolt_arith::bytecode::{MemoryCall, Mode, INSTRUCTION_BYTES};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::{
    BitsBuilder, BitsRow, Bytecode, BytecodeRow, Chunk, Configuration, CycleFacts, Layout, Variant,
    WORD_BYTES,
};
use binary_jolt_isa::PortCall;
use binary_jolt_kernels::source::layout::TraceLayout;
use thiserror::Error;

use crate::device::ffi::{
    cuda_event_create_with_flags, cuda_event_destroy, cuda_event_elapsed_time, cuda_event_record,
    cuda_free, cuda_malloc, cuda_memcpy, cuda_memset_async, cuda_set_device,
    cuda_stream_create_with_flags, cuda_stream_destroy, cuda_stream_synchronize, Handle, Status,
    MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE, STREAM_NON_BLOCKING, SUCCESS,
};

pub const NO_RECORD_DOMAIN: u8 = 0xff;
pub const MAX_ADDRESS_CHUNKS: usize = 12;
pub const STRADDLE_KIND_SLOTS: usize = 12;
pub const EXEC_WORDS: usize = 8;

const INST_FLAG_STORE: u8 = 1 << 0;
const INST_FLAG_SELF_JUMP_CONTINUES: u8 = 1 << 2;

extern "C" {
    fn bjg_execute_segments(args: *const ExecArgs, stream: Handle) -> Status;
    fn bjg_example_probe(
        args: *const ExecArgs,
        stream: Handle,
        id: u32,
        order: *const u32,
        info: *mut c_int,
    ) -> Status;
}

/// Dense device opcode table mirroring `bjc::exec::ExecOp` in `types.cuh`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecOp {
    Invalid = 0,
    Noop = 1,
    Add = 2,
    Sub = 3,
    Addw = 4,
    Subw = 5,
    And = 6,
    Or = 7,
    Xor = 8,
    Slt = 9,
    Sltu = 10,
    Sll = 11,
    Srl = 12,
    Sra = 13,
    Sllw = 14,
    Srlw = 15,
    Sraw = 16,
    Auipc = 17,
    Beq = 18,
    Bne = 19,
    Blt = 20,
    Bge = 21,
    Bltu = 22,
    Bgeu = 23,
    Jal = 24,
    Jalr = 25,
    Lb = 26,
    Lh = 27,
    Lw = 28,
    Ld = 29,
    Lbu = 30,
    Lhu = 31,
    Lwu = 32,
    Load1X0 = 33,
    Load2X0 = 34,
    Load4X0 = 35,
    Load8X0 = 36,
    Sb = 37,
    Sh = 38,
    Sw = 39,
    Sd = 40,
    MulM = 41,
    Clmul = 42,
    Gf128 = 43,
    PortCall = 44,
    Halt = 45,
    Unsupported = 46,
}

/// Sticky fault codes mirroring `bjc::exec::ExecFaultCode`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecFaultCode {
    None = 0,
    Geometry = 1,
    PcOutsideProgram = 2,
    InvalidInstruction = 3,
    EndedWithoutHalt = 4,
    TapeExhausted = 5,
    AddressOutsideRam = 6,
    UnalignedAccess = 7,
    RamWordIndexMismatch = 8,
    OutOfBounds = 9,
    PortOutput = 10,
    ExitMismatch = 11,
    RecordCountMismatch = 12,
    BinaryRegisterPair = 13,
}

impl ExecFaultCode {
    pub const fn from_raw(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Geometry),
            2 => Some(Self::PcOutsideProgram),
            3 => Some(Self::InvalidInstruction),
            4 => Some(Self::EndedWithoutHalt),
            5 => Some(Self::TapeExhausted),
            6 => Some(Self::AddressOutsideRam),
            7 => Some(Self::UnalignedAccess),
            8 => Some(Self::RamWordIndexMismatch),
            9 => Some(Self::OutOfBounds),
            10 => Some(Self::PortOutput),
            11 => Some(Self::ExitMismatch),
            12 => Some(Self::RecordCountMismatch),
            13 => Some(Self::BinaryRegisterPair),
            _ => None,
        }
    }
}

impl Display for ExecFaultCode {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let name = match self {
            Self::None => "none",
            Self::Geometry => "geometry",
            Self::PcOutsideProgram => "pc_outside_program",
            Self::InvalidInstruction => "invalid_instruction",
            Self::EndedWithoutHalt => "ended_without_halt",
            Self::TapeExhausted => "tape_exhausted",
            Self::AddressOutsideRam => "address_outside_ram",
            Self::UnalignedAccess => "unaligned_access",
            Self::RamWordIndexMismatch => "ram_word_index_mismatch",
            Self::OutOfBounds => "out_of_bounds",
            Self::PortOutput => "port_output",
            Self::ExitMismatch => "exit_mismatch",
            Self::RecordCountMismatch => "record_count_mismatch",
            Self::BinaryRegisterPair => "binary_register_pair",
        };
        f.write_str(name)
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExecInst {
    imm: u64,
    op: u8,
    rs1: u8,
    rs2: u8,
    rd: u8,
    selector: u8,
    aux: u8,
    record_domain: u8,
    flags: u8,
}
const _: () = assert!(size_of::<ExecInst>() == 16);

impl ExecInst {
    const fn invalid() -> Self {
        Self {
            imm: 0,
            op: ExecOp::Invalid as u8,
            rs1: 0,
            rs2: 0,
            rd: 0,
            selector: 0,
            aux: 0,
            record_domain: NO_RECORD_DOMAIN,
            flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecCheckpoint {
    pub registers: [u64; 32],
    pub pc: u64,
    pub row: u64,
    pub tape_cursor: u64,
    pub word_zero: u64,
}
const _: () = assert!(size_of::<ExecCheckpoint>() == 288);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecPortRecord {
    pub cycle: u64,
    pub post_start: u64,
    pub post_count: u64,
}
const _: () = assert!(size_of::<ExecPortRecord>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecRecordExpect {
    pub domain: u16,
    pub count: u16,
}
const _: () = assert!(size_of::<ExecRecordExpect>() == 4);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExecSegment {
    entry_ckpt: u32,
    exit_ckpt: u32,
    output_offset: u32,
    port_start: u32,
    port_end: u32,
    rec_start: u32,
    rec_end: u32,
    rec_total: u32,
}
const _: () = assert!(size_of::<ExecSegment>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExecBitChunk {
    col_start: u16,
    src_shift: u8,
    mask: u8,
}
const _: () = assert!(size_of::<ExecBitChunk>() == 4);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExecBoundary {
    last_addr: u64,
    last_ft1: u64,
    last_ft2: u64,
    row_count: u32,
    pad: u32,
}
const _: () = assert!(size_of::<ExecBoundary>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecFault {
    pub code: u32,
    pub segment: u32,
    pub row: u64,
    pub pc: u64,
}
const _: () = assert!(size_of::<ExecFault>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecStats {
    pub covered_segments: u64,
    pub covered_rows: u64,
}
const _: () = assert!(size_of::<ExecStats>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExecPadding {
    words: [u64; EXEC_WORDS],
    digit_lo: u64,
    digit_hi: u64,
    bits0: [u64; 4],
    bits1: [u64; 4],
    ram_trace: u64,
    bytecode_index: u32,
    enabled: u32,
}
const _: () = assert!(size_of::<ExecPadding>() == 160);

/// Validated padding row bound to the [`ExecProgram`] and [`Layout`] that built it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckedPadding {
    raw: ExecPadding,
    layout: Layout,
    pc_base: u64,
    program_extent: usize,
}

impl CheckedPadding {
    fn matches_program(&self, program: &ExecProgram) -> bool {
        self.layout == program.layout
            && self.pc_base == program.pc_base
            && self.program_extent == program.instructions.len()
            && self.raw.enabled == 1
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ExecArgs {
    program: *const ExecInst,
    checkpoints: *const ExecCheckpoint,
    segments: *const ExecSegment,
    tape: *const u64,
    ports: *const ExecPortRecord,
    post_words: *const u64,
    expected_records: *const ExecRecordExpect,

    record_scratch: *mut u16,
    boundaries: *mut ExecBoundary,
    fault: *mut ExecFault,
    stats: *mut ExecStats,

    words: [*mut u64; EXEC_WORDS],
    digits_lo: *mut u64,
    digits_hi: *mut u64,
    index: *mut u32,
    ram_trace: *mut u64,
    bits0: *mut u64,
    bits1: *mut u64,

    pc_base: u64,
    program_extent: u64,
    lowest_address: u64,
    ram_address_limit: u64,
    word_zero_address: u64,
    tape_origin: u64,
    tape_len: u64,
    post_words_len: u64,
    clmad_zero: u64,

    checkpoint_count: u32,
    segment_count: u32,
    total_ports: u32,
    expected_records_len: u32,
    admitted_rows: u32,
    cycles: u32,
    max_segment_rows: u32,
    domain_count: u32,
    record_scratch_stride: u32,
    reserved0: u32,

    ram_shift: u8,
    pos_shift: u8,
    keys_differ_shift: u8,
    should_branch_shift: u8,
    jalr_low_bit_shift: u8,
    variant_shift: u8,

    zicclsm: u8,
    two_sheets: u8,
    bc_chunk_count: u8,
    ram_chunk_count: u8,
    pad0: [u8; 6],

    bc_chunks: [ExecBitChunk; MAX_ADDRESS_CHUNKS],
    ram_chunks: [ExecBitChunk; MAX_ADDRESS_CHUNKS],
    straddle_domains: [[u8; 8]; STRADDLE_KIND_SLOTS],

    padding: ExecPadding,
}
const _: () = assert!(size_of::<ExecArgs>() == 680);

#[derive(Debug, Error)]
pub enum ExecError {
    #[error("unsupported layout or bytecode geometry: {0}")]
    Geometry(&'static str),
    #[error("integer overflow converting {0}")]
    Overflow(&'static str),
    #[error("CUDA call {call} failed with status {status}")]
    Cuda { call: &'static str, status: Status },
    #[error("device replay fault {code:?} in segment {segment} at row {row} pc {pc:#x}")]
    Fault {
        code: Option<ExecFaultCode>,
        raw_code: u32,
        segment: u32,
        row: u64,
        pc: u64,
    },
    #[error(
        "incomplete device coverage: segments {covered_segments}/{expected_segments}, rows {covered_rows}/{expected_rows}"
    )]
    IncompleteCoverage {
        covered_segments: u64,
        expected_segments: u64,
        covered_rows: u64,
        expected_rows: u64,
    },
}

/// Record-domain assignment supplied by the scout/budget for per-segment count
/// checking on the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecRecordDomains {
    pub starts: Vec<(u64, Option<u8>)>,
    pub straddles: [u8; RecordType::STRADDLE_CLASSES],
    pub count: usize,
}

/// Immutable validated static program table and layout geometry.
#[derive(Clone, Debug)]
pub struct ExecProgram {
    layout: Layout,
    instructions: Vec<ExecInst>,
    pc_base: u64,
    lowest_address: u64,
    ram_address_limit: u64,
    ram_shift: u8,
    pos_shift: u8,
    keys_differ_shift: u8,
    should_branch_shift: u8,
    jalr_low_bit_shift: u8,
    variant_shift: u8,
    wide_digits: bool,
    zicclsm: bool,
    two_sheets: bool,
    bc_chunk_count: u8,
    ram_chunk_count: u8,
    bc_chunks: [ExecBitChunk; MAX_ADDRESS_CHUNKS],
    ram_chunks: [ExecBitChunk; MAX_ADDRESS_CHUNKS],
    domain_count: u32,
    straddle_domains: [[u8; 8]; STRADDLE_KIND_SLOTS],
}

impl ExecProgram {
    pub fn build(
        bytecode: &Bytecode,
        layout: &Layout,
        domains: &ExecRecordDomains,
    ) -> Result<Self, ExecError> {
        let _ = BitsBuilder::new(layout, bytecode)
            .map_err(|_| ExecError::Geometry("BitsBuilder rejected layout"))?;
        if layout.should_branch() != 64 || layout.jalr_low_bit() != 65 || layout.keys_differ() != 80
        {
            return Err(ExecError::Geometry("fixed column indices mismatch"));
        }
        if layout.log_K_bytecode() > 32 {
            return Err(ExecError::Geometry("log_K_bytecode exceeds 32"));
        }
        if layout.log_K_ram() > 32 {
            return Err(ExecError::Geometry("log_K_ram exceeds 32"));
        }
        let decoded = bytecode.decoded_rows();
        let bc_limit = 1_u64
            .checked_shl(
                u32::try_from(layout.log_K_bytecode())
                    .map_err(|_| ExecError::Overflow("log_K_bytecode"))?,
            )
            .ok_or(ExecError::Overflow("bytecode capacity"))?;
        if (decoded.len() as u64) > bc_limit {
            return Err(ExecError::Geometry(
                "bytecode rows exceed layout log_K_bytecode",
            ));
        }

        let bc_ra = layout.bytecode_ra();
        let ram_ra = layout.ram_ra();
        if bc_ra.len() > MAX_ADDRESS_CHUNKS || ram_ra.len() > MAX_ADDRESS_CHUNKS {
            return Err(ExecError::Geometry(
                "address chunks exceed MAX_ADDRESS_CHUNKS",
            ));
        }
        if domains.count == 0 {
            return Err(ExecError::Geometry("record domains are required"));
        }
        if domains.count > usize::from(NO_RECORD_DOMAIN) {
            return Err(ExecError::Geometry("record domain count exceeds 255"));
        }

        let trace_layout = TraceLayout::new(layout);
        let fields = trace_layout.fields();
        if fields.bytecode_index().shift() != 0 {
            return Err(ExecError::Geometry("bytecode_index digit shift is nonzero"));
        }
        let wide_digits = fields.required_bits() > 64;

        let bc_chunks = pack_bit_chunks(bc_ra)?;
        let ram_chunks = pack_bit_chunks(ram_ra)?;

        let mut straddle_domains = [[NO_RECORD_DOMAIN; 8]; STRADDLE_KIND_SLOTS];
        for family in Family::ALL {
            for &pair in family.pairs() {
                let ordinal = RecordType::straddle_ordinal(pair)
                    .ok_or(ExecError::Geometry("straddle ordinal missing"))?;
                let kind_code = kind_code(pair.kind)
                    .ok_or(ExecError::Geometry("straddle kind code missing"))?;
                let dom = *domains
                    .straddles
                    .get(ordinal)
                    .ok_or(ExecError::Geometry("straddle ordinal out of bounds"))?;
                if usize::from(dom) >= domains.count {
                    return Err(ExecError::Geometry("straddle domain out of bounds"));
                }
                let row = straddle_domains
                    .get_mut(usize::from(kind_code))
                    .ok_or(ExecError::Geometry("straddle kind slot out of bounds"))?;
                let slot = row
                    .get_mut(usize::from(pair.offset))
                    .ok_or(ExecError::Geometry("straddle offset out of bounds"))?;
                *slot = dom;
            }
        }

        let mut pc_domains = vec![NO_RECORD_DOMAIN; decoded.len()];
        for &(pc, dom) in &domains.starts {
            if let Some(d) = dom {
                if usize::from(d) >= domains.count {
                    return Err(ExecError::Geometry("start domain out of bounds"));
                }
                if let Some(slot) = bytecode.index_of_pc(pc) {
                    if let Some(dst) = pc_domains.get_mut(slot) {
                        *dst = d;
                    }
                }
            }
        }

        let config = layout.configuration();
        let mut instructions = Vec::with_capacity(decoded.len());
        for (slot, row) in decoded.iter().enumerate() {
            let domain = pc_domains.get(slot).copied().unwrap_or(NO_RECORD_DOMAIN);
            instructions.push(lower_exec_inst(row, config, domain)?);
        }

        Ok(Self {
            layout: layout.clone(),
            instructions,
            pc_base: bytecode.pc_base(),
            lowest_address: bytecode.lowest_address(),
            ram_address_limit: WORD_BYTES << layout.log_K_ram(),
            ram_shift: u8::try_from(fields.ram_index().shift())
                .map_err(|_| ExecError::Overflow("ram_shift"))?,
            pos_shift: u8::try_from(fields.position().shift())
                .map_err(|_| ExecError::Overflow("pos_shift"))?,
            keys_differ_shift: u8::try_from(fields.keys_differ().shift())
                .map_err(|_| ExecError::Overflow("keys_differ_shift"))?,
            should_branch_shift: u8::try_from(fields.should_branch().shift())
                .map_err(|_| ExecError::Overflow("should_branch_shift"))?,
            jalr_low_bit_shift: u8::try_from(fields.jalr_low_bit().shift())
                .map_err(|_| ExecError::Overflow("jalr_low_bit_shift"))?,
            variant_shift: u8::try_from(fields.variant().shift())
                .map_err(|_| ExecError::Overflow("variant_shift"))?,
            wide_digits,
            zicclsm: config.zicclsm(),
            two_sheets: layout.log_sheets() != 0,
            bc_chunk_count: u8::try_from(bc_ra.len())
                .map_err(|_| ExecError::Overflow("bc_chunk_count"))?,
            ram_chunk_count: u8::try_from(ram_ra.len())
                .map_err(|_| ExecError::Overflow("ram_chunk_count"))?,
            bc_chunks,
            ram_chunks,
            domain_count: u32::try_from(domains.count)
                .map_err(|_| ExecError::Overflow("domain_count"))?,
            straddle_domains,
        })
    }

    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    pub const fn instructions_len(&self) -> usize {
        self.instructions.len()
    }

    pub fn program_bytes(&self) -> usize {
        self.instructions
            .len()
            .saturating_mul(size_of::<ExecInst>())
    }

    pub const fn lowest_address(&self) -> u64 {
        self.lowest_address
    }

    pub const fn wide_digits(&self) -> bool {
        self.wide_digits
    }

    pub const fn zicclsm(&self) -> bool {
        self.zicclsm
    }

    pub const fn two_sheets(&self) -> bool {
        self.two_sheets
    }

    pub const fn domain_count(&self) -> u32 {
        self.domain_count
    }

    /// Encodes the constant padding tail row bound to this program's validated
    /// layout for a short chunk (`planned_rows < cycles`).
    pub fn build_padding(
        &self,
        bytecode: &Bytecode,
        fact: &CycleFacts,
        word_zero: u64,
    ) -> Result<CheckedPadding, ExecError> {
        if bytecode.pc_base() != self.pc_base
            || bytecode.lowest_address() != self.lowest_address
            || bytecode.decoded_rows().len() != self.instructions.len()
        {
            return Err(ExecError::Geometry("padding bytecode mismatches program"));
        }
        let builder = BitsBuilder::new(&self.layout, bytecode)
            .map_err(|_| ExecError::Geometry("BitsBuilder rejected layout"))?;
        let index = fact.bytecode_index as usize;
        let row = bytecode
            .rows()
            .get(index)
            .ok_or(ExecError::Geometry("padding bytecode index out of bounds"))?;
        let variant = row
            .variant
            .ok_or(ExecError::Geometry("padding row has no variant"))?;
        let selector = self
            .layout
            .configuration()
            .selector(variant)
            .ok_or(ExecError::Geometry("padding variant not in configuration"))?;

        let first = builder
            .bits_row_with_advice(fact, 0)
            .map_err(|_| ExecError::Geometry("padding bits sheet 0 failed"))?;
        let bits1 = if self.two_sheets {
            builder
                .bits_row_with_advice(fact, 1)
                .map_err(|_| ExecError::Geometry("padding bits sheet 1 failed"))?
                .bits
        } else {
            BitsRow::default()
        };

        let parts = first.parts;
        let ram_read = if variant.access().is_some() {
            fact.ram_pre_value
        } else {
            word_zero
        };
        let mut words = [
            fact.rs1_value,
            fact.rs2_value,
            fact.rd_pre_value,
            ram_read,
            fact.next_pc,
            parts.inc,
            0,
            0,
        ];
        if self.zicclsm {
            words[6] = (parts.ram_index << 3) ^ (u64::from(parts.pos) & 7);
            words[7] = row.fall_through_pc;
        }

        let mut digit: u128 = u128::from(fact.bytecode_index);
        digit |= u128::from(parts.ram_index) << self.ram_shift;
        digit |= u128::from(parts.pos) << self.pos_shift;
        digit |= u128::from(parts.keys_differ) << self.keys_differ_shift;
        digit |= u128::from(parts.should_branch) << self.should_branch_shift;
        digit |= u128::from(parts.jalr_low_bit) << self.jalr_low_bit_shift;
        digit |= u128::from(selector as u64) << self.variant_shift;

        let ram_trace = parts.ram_index | (u64::from(variant.is_store()) << 63);
        Ok(CheckedPadding {
            raw: ExecPadding {
                words,
                digit_lo: digit as u64,
                digit_hi: (digit >> 64) as u64,
                bits0: first.bits,
                bits1,
                ram_trace,
                bytecode_index: fact.bytecode_index,
                enabled: 1,
            },
            layout: self.layout.clone(),
            pc_base: self.pc_base,
            program_extent: self.instructions.len(),
        })
    }
}

fn pack_bit_chunks(chunks: &[Chunk]) -> Result<[ExecBitChunk; MAX_ADDRESS_CHUNKS], ExecError> {
    let mut out = [ExecBitChunk::default(); MAX_ADDRESS_CHUNKS];
    let mut src_shift = 0_u8;
    for (dst, chunk) in out.iter_mut().zip(chunks) {
        let bits = chunk.bits();
        if bits == 0 || bits > 6 {
            return Err(ExecError::Geometry("chunk width outside 1..=6"));
        }
        *dst = ExecBitChunk {
            col_start: chunk.start(),
            src_shift,
            mask: (1_u8 << bits) - 1,
        };
        src_shift = src_shift
            .checked_add(bits)
            .ok_or(ExecError::Overflow("bit chunk shift"))?;
    }
    Ok(out)
}

fn port_spec_id(call: MemoryCall) -> Option<u8> {
    let port_call = match call {
        MemoryCall::Keccak(k) => PortCall::Keccak(k),
        MemoryCall::Bigint(b) => PortCall::Bigint(b),
    };
    let ports: Vec<_> = port_call.ports().collect();
    match ports.as_slice() {
        [p0] if p0.base_register == 10 && p0.words == 25 && p0.access.writes() => Some(0),
        [p0, p1]
            if p0.base_register == 10
                && p0.words == 25
                && p0.access.writes()
                && p1.base_register == 11
                && p1.words == 17
                && !p1.access.writes() =>
        {
            Some(1)
        }
        [p0, p1, p2]
            if p0.base_register == 10
                && p0.words == 4
                && !p0.access.writes()
                && p1.base_register == 11
                && p1.words == 4
                && !p1.access.writes()
                && p2.base_register == 12
                && p2.words == 4
                && p2.access.writes() =>
        {
            Some(2)
        }
        [p0, p1]
            if p0.base_register == 10
                && p0.words == 4
                && !p0.access.writes()
                && p1.base_register == 11
                && p1.words == 4
                && p1.access.writes() =>
        {
            Some(3)
        }
        _ => None,
    }
}

fn lower_exec_inst(
    row: &BytecodeRow,
    config: Configuration,
    record_domain: u8,
) -> Result<ExecInst, ExecError> {
    let Some(variant) = row.variant else {
        return Ok(ExecInst::invalid());
    };
    if row.rs1 >= 32 || row.rs2 >= 32 || row.rd >= 32 {
        return Err(ExecError::Geometry("register index exceeds x31"));
    }
    if row.fall_through_pc != row.pc.wrapping_add(INSTRUCTION_BYTES) {
        return Err(ExecError::Geometry("non-canonical fall_through_pc"));
    }
    let selector = config
        .selector(variant)
        .ok_or(ExecError::Geometry("variant missing from configuration"))?;
    let selector = u8::try_from(selector).map_err(|_| ExecError::Overflow("selector"))?;

    let access_kind_code = || {
        variant
            .line_for(config)
            .access
            .and_then(|access| access.kind)
            .and_then(kind_code)
            .unwrap_or(0)
    };
    let canonical_target = row.pc_plus_imm == row.pc.wrapping_add(row.imm);

    let (op, aux) = match variant {
        Variant::NOOP => (ExecOp::Noop, 0),
        Variant::ADD => (ExecOp::Add, 0),
        Variant::SUB => (ExecOp::Sub, 0),
        Variant::ADDW => (ExecOp::Addw, 0),
        Variant::SUBW => (ExecOp::Subw, 0),
        Variant::AND => (ExecOp::And, 0),
        Variant::OR => (ExecOp::Or, 0),
        Variant::XOR => (ExecOp::Xor, 0),
        Variant::SLT => (ExecOp::Slt, 0),
        Variant::SLTU => (ExecOp::Sltu, 0),
        Variant::SLL => (ExecOp::Sll, 0),
        Variant::SRL => (ExecOp::Srl, 0),
        Variant::SRA => (ExecOp::Sra, 0),
        Variant::SLLW => (ExecOp::Sllw, 0),
        Variant::SRLW => (ExecOp::Srlw, 0),
        Variant::SRAW => (ExecOp::Sraw, 0),
        Variant::AUIPC if canonical_target => (ExecOp::Auipc, 0),
        Variant::BEQ if canonical_target => (ExecOp::Beq, 0),
        Variant::BNE if canonical_target => (ExecOp::Bne, 0),
        Variant::BLT if canonical_target => (ExecOp::Blt, 0),
        Variant::BGE if canonical_target => (ExecOp::Bge, 0),
        Variant::BLTU if canonical_target => (ExecOp::Bltu, 0),
        Variant::BGEU if canonical_target => (ExecOp::Bgeu, 0),
        Variant::JAL | Variant::JAL_X0 if canonical_target => (ExecOp::Jal, 0),
        Variant::JALR | Variant::JALR_X0 => (ExecOp::Jalr, 0),
        Variant::LB => (ExecOp::Lb, access_kind_code()),
        Variant::LH => (ExecOp::Lh, access_kind_code()),
        Variant::LW => (ExecOp::Lw, access_kind_code()),
        Variant::LD => (ExecOp::Ld, access_kind_code()),
        Variant::LBU => (ExecOp::Lbu, access_kind_code()),
        Variant::LHU => (ExecOp::Lhu, access_kind_code()),
        Variant::LWU => (ExecOp::Lwu, access_kind_code()),
        Variant::LOAD1_X0 => (ExecOp::Load1X0, access_kind_code()),
        Variant::LOAD2_X0 => (ExecOp::Load2X0, access_kind_code()),
        Variant::LOAD4_X0 => (ExecOp::Load4X0, access_kind_code()),
        Variant::LOAD8_X0 => (ExecOp::Load8X0, access_kind_code()),
        Variant::SB => (ExecOp::Sb, access_kind_code()),
        Variant::SH => (ExecOp::Sh, access_kind_code()),
        Variant::SW => (ExecOp::Sw, access_kind_code()),
        Variant::SD => (ExecOp::Sd, access_kind_code()),
        Variant::ADVICE => match (row.mode, row.call) {
            (Some(Mode::Mul(opcode)), None) => {
                let idx = MOpcode::ALL
                    .iter()
                    .position(|&candidate| candidate == opcode)
                    .ok_or(ExecError::Geometry("unknown MOpcode"))?;
                (ExecOp::MulM, idx as u8)
            }
            (Some(Mode::Cl(flavour)), None) if flavour < 3 => (ExecOp::Clmul, flavour),
            (Some(Mode::Gf(flavour)), None) if flavour < 3 => (ExecOp::Gf128, flavour),
            (None, Some(call)) => match port_spec_id(call) {
                Some(id) => (ExecOp::PortCall, id),
                None => (ExecOp::Unsupported, 0),
            },
            _ => (ExecOp::Unsupported, 0),
        },
        Variant::SUCCESS | Variant::EBREAK => (ExecOp::Halt, 0),
        Variant::AUIPC
        | Variant::BEQ
        | Variant::BNE
        | Variant::BLT
        | Variant::BGE
        | Variant::BLTU
        | Variant::BGEU
        | Variant::JAL
        | Variant::JAL_X0
        | Variant::ECALL
        | Variant::CAPADDR
        | Variant::CAPRET => (ExecOp::Unsupported, 0),
    };

    // Bytecode lowering moved JALR's source `rs1` into `row.rs2`.
    let self_jump_continues = variant == Variant::JALR
        && row.rd != 0
        && row.rd == row.rs2
        && (row.fall_through_pc.wrapping_add(row.imm) & !1) != row.pc;

    let mut flags = 0_u8;
    if variant.is_store() {
        flags |= INST_FLAG_STORE;
    }
    if self_jump_continues {
        flags |= INST_FLAG_SELF_JUMP_CONTINUES;
    }

    Ok(ExecInst {
        imm: row.imm,
        op: op as u8,
        rs1: row.rs1,
        rs2: row.rs2,
        rd: row.rd,
        selector,
        aux,
        record_domain,
        flags,
    })
}

/// CSR slice bounds and total expected records for one segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecRecordSpan {
    pub start: u32,
    pub end: u32,
    pub total: u32,
}

/// CSR-compressed expected record counts across all segments of a chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackedRecords {
    pub entries: Vec<ExecRecordExpect>,
    pub spans: Vec<ExecRecordSpan>,
}

/// Compresses dense per-segment record counts (`domain_count` words per segment)
/// into CSR `(domain, count)` entries and per-segment spans.
pub fn pack_expected_records(
    dense_counts: &[u64],
    record_starts: &[u64],
    domain_count: usize,
) -> Result<PackedRecords, ExecError> {
    if domain_count == 0 {
        return Err(ExecError::Geometry("record domains are required"));
    }
    let mut entries = Vec::new();
    let mut spans = Vec::with_capacity(record_starts.len());
    for &start in record_starts {
        let base = usize::try_from(start).map_err(|_| ExecError::Overflow("record_start"))?;
        let end = base
            .checked_add(domain_count)
            .ok_or(ExecError::Overflow("record_end"))?;
        let slice = dense_counts
            .get(base..end)
            .ok_or(ExecError::Geometry("record_counts slice out of bounds"))?;
        let rec_start =
            u32::try_from(entries.len()).map_err(|_| ExecError::Overflow("rec_start"))?;
        let mut total = 0_u32;
        for (domain, &count) in slice.iter().enumerate() {
            if count != 0 {
                let domain_u16 =
                    u16::try_from(domain).map_err(|_| ExecError::Overflow("record domain"))?;
                let count_u16 =
                    u16::try_from(count).map_err(|_| ExecError::Overflow("record count"))?;
                entries.push(ExecRecordExpect {
                    domain: domain_u16,
                    count: count_u16,
                });
                total = total
                    .checked_add(u32::from(count_u16))
                    .ok_or(ExecError::Overflow("record total"))?;
            }
        }
        let rec_end = u32::try_from(entries.len()).map_err(|_| ExecError::Overflow("rec_end"))?;
        spans.push(ExecRecordSpan {
            start: rec_start,
            end: rec_end,
            total,
        });
    }
    Ok(PackedRecords { entries, spans })
}

/// Unchecked per-segment descriptor passed to [`ExecChunkInput::new`].
/// Output row offsets are derived by the checked constructor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecSegmentSpec {
    pub entry_ckpt: u32,
    pub exit_ckpt: u32,
    pub port_start: u32,
    pub port_end: u32,
    pub rec_span: ExecRecordSpan,
}

/// Unchecked chunk specification validated by [`ExecChunkInput::new`].
#[derive(Clone, Debug)]
pub struct ExecChunkSpec {
    pub checkpoints: Vec<ExecCheckpoint>,
    pub segments: Vec<ExecSegmentSpec>,
    pub tape: Vec<u64>,
    pub tape_origin: u64,
    pub ports: Vec<ExecPortRecord>,
    pub post_words: Vec<u64>,
    pub expected_records: Vec<ExecRecordExpect>,
    pub planned_rows: u32,
    pub cycles: u32,
    pub max_segment_rows: u32,
    pub padding: Option<CheckedPadding>,
}

/// Validated, immutable chunk partition ready for device segment execution.
#[derive(Clone, Debug)]
pub struct ExecChunkInput {
    layout: Layout,
    pc_base: u64,
    program_extent: usize,
    domain_count: u32,
    checkpoints: Vec<ExecCheckpoint>,
    segments: Vec<ExecSegment>,
    tape: Vec<u64>,
    tape_origin: u64,
    ports: Vec<ExecPortRecord>,
    post_words: Vec<u64>,
    expected_records: Vec<ExecRecordExpect>,
    admitted_rows: u32,
    cycles: u32,
    max_segment_rows: u32,
    padding: ExecPadding,
}

/// Exact byte breakdown of the per-chunk H2D upload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecH2dBreakdown {
    pub program_bytes: usize,
    pub checkpoints_bytes: usize,
    pub segments_bytes: usize,
    pub tape_bytes: usize,
    pub ports_bytes: usize,
    pub post_words_bytes: usize,
    pub expected_records_bytes: usize,
}

impl ExecH2dBreakdown {
    pub const fn per_chunk_bytes(self) -> usize {
        self.checkpoints_bytes
            + self.segments_bytes
            + self.tape_bytes
            + self.ports_bytes
            + self.post_words_bytes
            + self.expected_records_bytes
    }

    pub const fn total_with_program_bytes(self) -> usize {
        self.per_chunk_bytes() + self.program_bytes
    }
}

impl ExecChunkInput {
    /// Validates a single ordered partition of `spec.planned_rows` across
    /// `spec.segments`, checking adjacent checkpoint states, monotone row and
    /// tape cursors, contiguous port assignments, CSR record expectations,
    /// final length, and padding for every short chunk. Output row offsets are
    /// derived here and kept private.
    pub fn new(program: &ExecProgram, spec: ExecChunkSpec) -> Result<Self, ExecError> {
        if spec.segments.is_empty() {
            return Err(ExecError::Geometry("segment list is empty"));
        }
        if spec.cycles == 0 {
            return Err(ExecError::Geometry("cycles must be nonzero"));
        }
        if spec.max_segment_rows == 0 {
            return Err(ExecError::Geometry("max_segment_rows must be nonzero"));
        }
        if spec.planned_rows > spec.cycles {
            return Err(ExecError::Geometry("planned_rows exceeds cycles"));
        }
        let _ = u32::try_from(spec.checkpoints.len())
            .map_err(|_| ExecError::Overflow("checkpoint_count"))?;
        let _ =
            u32::try_from(spec.segments.len()).map_err(|_| ExecError::Overflow("segment_count"))?;
        let _ = u32::try_from(spec.ports.len()).map_err(|_| ExecError::Overflow("total_ports"))?;
        let _ = u32::try_from(spec.expected_records.len())
            .map_err(|_| ExecError::Overflow("expected_records_len"))?;

        let padding = if spec.planned_rows < spec.cycles {
            let pad = spec
                .padding
                .ok_or(ExecError::Geometry("short chunk requires padding"))?;
            if !pad.matches_program(program) {
                return Err(ExecError::Geometry("padding does not match program layout"));
            }
            pad.raw
        } else {
            if spec.padding.is_some() {
                return Err(ExecError::Geometry("full chunk must not supply padding"));
            }
            ExecPadding::default()
        };

        let tape_len = spec.tape.len() as u64;
        let post_words_len = spec.post_words.len() as u64;
        let domain_count = program.domain_count;

        let mut segments = Vec::with_capacity(spec.segments.len());
        let mut offset = 0_u32;
        let mut prev_exit: Option<ExecCheckpoint> = None;
        let mut expected_port_start = 0_u32;

        for seg in &spec.segments {
            let entry = *spec
                .checkpoints
                .get(seg.entry_ckpt as usize)
                .ok_or(ExecError::Geometry("entry checkpoint out of bounds"))?;
            let exit = *spec
                .checkpoints
                .get(seg.exit_ckpt as usize)
                .ok_or(ExecError::Geometry("exit checkpoint out of bounds"))?;
            if entry.registers[31] != 0 || exit.registers[31] != 0 {
                return Err(ExecError::Geometry("checkpoint slot 31 must be zero"));
            }
            if let Some(prev) = prev_exit {
                if entry != prev {
                    return Err(ExecError::Geometry("adjacent checkpoint state mismatch"));
                }
            }
            let rows64 = exit
                .row
                .checked_sub(entry.row)
                .ok_or(ExecError::Geometry("segment row underflow"))?;
            if rows64 > u64::from(spec.max_segment_rows) {
                return Err(ExecError::Geometry("segment exceeds max_segment_rows"));
            }
            let rows = u32::try_from(rows64).map_err(|_| ExecError::Overflow("segment rows"))?;

            let tape_start = entry
                .tape_cursor
                .checked_sub(spec.tape_origin)
                .ok_or(ExecError::Geometry("entry tape cursor before tape_origin"))?;
            let tape_end = exit
                .tape_cursor
                .checked_sub(spec.tape_origin)
                .ok_or(ExecError::Geometry("exit tape cursor before tape_origin"))?;
            if tape_end < tape_start || tape_end > tape_len {
                return Err(ExecError::Geometry("tape slice out of bounds"));
            }

            if seg.port_start != expected_port_start {
                return Err(ExecError::Geometry("non-contiguous port range"));
            }
            if seg.port_start > seg.port_end || (seg.port_end as usize) > spec.ports.len() {
                return Err(ExecError::Geometry("port range out of bounds"));
            }
            let mut prev_port_cycle: Option<u64> = None;
            let port_slice = spec
                .ports
                .get(seg.port_start as usize..seg.port_end as usize)
                .ok_or(ExecError::Geometry("port range out of bounds"))?;
            for port in port_slice {
                if port.cycle < entry.row || port.cycle >= exit.row {
                    return Err(ExecError::Geometry("port cycle outside segment"));
                }
                if prev_port_cycle.is_some_and(|prev| port.cycle <= prev) {
                    return Err(ExecError::Geometry("port cycles not strictly increasing"));
                }
                if port.post_start > post_words_len
                    || port.post_count > post_words_len - port.post_start
                {
                    return Err(ExecError::Geometry("port post_words slice out of bounds"));
                }
                prev_port_cycle = Some(port.cycle);
            }
            expected_port_start = seg.port_end;

            let rec_start = seg.rec_span.start as usize;
            let rec_end = seg.rec_span.end as usize;
            if rec_start > rec_end || rec_end > spec.expected_records.len() {
                return Err(ExecError::Geometry("expected records slice out of bounds"));
            }
            let rec_slice = spec
                .expected_records
                .get(rec_start..rec_end)
                .ok_or(ExecError::Geometry("expected records slice out of bounds"))?;
            let mut prev_dom: Option<u16> = None;
            let mut rec_sum = 0_u32;
            for entry_rec in rec_slice {
                if prev_dom.is_some_and(|prev| entry_rec.domain <= prev) {
                    return Err(ExecError::Geometry(
                        "expected record domains not strictly increasing",
                    ));
                }
                if u32::from(entry_rec.domain) >= domain_count {
                    return Err(ExecError::Geometry("expected record domain out of bounds"));
                }
                rec_sum = rec_sum
                    .checked_add(u32::from(entry_rec.count))
                    .ok_or(ExecError::Overflow("expected record sum"))?;
                prev_dom = Some(entry_rec.domain);
            }
            if rec_sum != seg.rec_span.total || seg.rec_span.total > rows {
                return Err(ExecError::Geometry("expected record total mismatch"));
            }

            segments.push(ExecSegment {
                entry_ckpt: seg.entry_ckpt,
                exit_ckpt: seg.exit_ckpt,
                output_offset: offset,
                port_start: seg.port_start,
                port_end: seg.port_end,
                rec_start: seg.rec_span.start,
                rec_end: seg.rec_span.end,
                rec_total: seg.rec_span.total,
            });
            offset = offset
                .checked_add(rows)
                .ok_or(ExecError::Overflow("admitted_rows"))?;
            prev_exit = Some(exit);
        }

        if expected_port_start as usize != spec.ports.len() {
            return Err(ExecError::Geometry("trailing unassigned ports"));
        }
        if offset != spec.planned_rows {
            return Err(ExecError::Geometry(
                "segment partition does not match planned_rows",
            ));
        }

        Ok(Self {
            layout: program.layout.clone(),
            pc_base: program.pc_base,
            program_extent: program.instructions.len(),
            domain_count: program.domain_count,
            checkpoints: spec.checkpoints,
            segments,
            tape: spec.tape,
            tape_origin: spec.tape_origin,
            ports: spec.ports,
            post_words: spec.post_words,
            expected_records: spec.expected_records,
            admitted_rows: offset,
            cycles: spec.cycles,
            max_segment_rows: spec.max_segment_rows,
            padding,
        })
    }

    fn matches_program(&self, program: &ExecProgram) -> bool {
        self.layout == program.layout
            && self.pc_base == program.pc_base
            && self.program_extent == program.instructions.len()
            && self.domain_count == program.domain_count
    }

    pub const fn admitted_rows(&self) -> u32 {
        self.admitted_rows
    }

    pub const fn cycles(&self) -> u32 {
        self.cycles
    }

    pub const fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub fn segment_output_offset(&self, index: usize) -> Option<u32> {
        self.segments.get(index).map(|seg| seg.output_offset)
    }

    pub fn h2d_breakdown(&self, program_bytes: usize) -> ExecH2dBreakdown {
        ExecH2dBreakdown {
            program_bytes,
            checkpoints_bytes: self
                .checkpoints
                .len()
                .saturating_mul(size_of::<ExecCheckpoint>()),
            segments_bytes: self.segments.len().saturating_mul(size_of::<ExecSegment>()),
            tape_bytes: self.tape.len().saturating_mul(size_of::<u64>()),
            ports_bytes: self.ports.len().saturating_mul(size_of::<ExecPortRecord>()),
            post_words_bytes: self.post_words.len().saturating_mul(size_of::<u64>()),
            expected_records_bytes: self
                .expected_records
                .len()
                .saturating_mul(size_of::<ExecRecordExpect>()),
        }
    }
}

/// Device pointers assembled into a checked 680-byte [`ExecArgs`].
struct ExecLaunchPointers {
    program: *const ExecInst,
    checkpoints: *const ExecCheckpoint,
    segments: *const ExecSegment,
    tape: *const u64,
    ports: *const ExecPortRecord,
    post_words: *const u64,
    expected_records: *const ExecRecordExpect,
    record_scratch: *mut u16,
    boundaries: *mut ExecBoundary,
    fault: *mut ExecFault,
    stats: *mut ExecStats,
    words: [*mut u64; EXEC_WORDS],
    digits_lo: *mut u64,
    digits_hi: *mut u64,
    index: *mut u32,
    ram_trace: *mut u64,
    bits0: *mut u64,
    bits1: *mut u64,
}

fn record_scratch_stride(domain_count: u32) -> u32 {
    (domain_count + 7) & !7
}

/// Builds a checked 680-byte [`ExecArgs`] independently of allocation and
/// benchmark timing.
fn build_exec_args(
    program: &ExecProgram,
    chunk: &ExecChunkInput,
    ptrs: &ExecLaunchPointers,
) -> Result<ExecArgs, ExecError> {
    if !chunk.matches_program(program) {
        return Err(ExecError::Geometry("chunk does not match program"));
    }
    if ptrs.program.is_null()
        || ptrs.checkpoints.is_null()
        || ptrs.segments.is_null()
        || ptrs.record_scratch.is_null()
        || ptrs.fault.is_null()
        || ptrs.stats.is_null()
        || ptrs.index.is_null()
        || ptrs.ram_trace.is_null()
        || ptrs.bits0.is_null()
    {
        return Err(ExecError::Geometry("missing required device buffer"));
    }
    for ptr in &ptrs.words[..6] {
        if ptr.is_null() {
            return Err(ExecError::Geometry("missing core word output buffer"));
        }
    }
    if program.zicclsm
        && (ptrs.boundaries.is_null() || ptrs.words[6].is_null() || ptrs.words[7].is_null())
    {
        return Err(ExecError::Geometry("missing Zicclsm delayed buffers"));
    }
    if program.two_sheets && ptrs.bits1.is_null() {
        return Err(ExecError::Geometry("missing second bit-sheet buffer"));
    }
    if !ptrs.digits_lo.is_null() && program.wide_digits && ptrs.digits_hi.is_null() {
        return Err(ExecError::Geometry("missing wide digit output buffer"));
    }

    let scratch_stride = record_scratch_stride(program.domain_count);
    Ok(ExecArgs {
        program: ptrs.program,
        checkpoints: ptrs.checkpoints,
        segments: ptrs.segments,
        tape: ptrs.tape,
        ports: ptrs.ports,
        post_words: ptrs.post_words,
        expected_records: ptrs.expected_records,

        record_scratch: ptrs.record_scratch,
        boundaries: ptrs.boundaries,
        fault: ptrs.fault,
        stats: ptrs.stats,

        words: ptrs.words,
        digits_lo: ptrs.digits_lo,
        digits_hi: ptrs.digits_hi,
        index: ptrs.index,
        ram_trace: ptrs.ram_trace,
        bits0: ptrs.bits0,
        bits1: ptrs.bits1,

        pc_base: program.pc_base,
        program_extent: program.instructions.len() as u64,
        lowest_address: program.lowest_address,
        ram_address_limit: program.ram_address_limit,
        word_zero_address: program.lowest_address,
        tape_origin: chunk.tape_origin,
        tape_len: chunk.tape.len() as u64,
        post_words_len: chunk.post_words.len() as u64,
        clmad_zero: 0,

        checkpoint_count: u32::try_from(chunk.checkpoints.len())
            .map_err(|_| ExecError::Overflow("checkpoint_count"))?,
        segment_count: u32::try_from(chunk.segments.len())
            .map_err(|_| ExecError::Overflow("segment_count"))?,
        total_ports: u32::try_from(chunk.ports.len())
            .map_err(|_| ExecError::Overflow("total_ports"))?,
        expected_records_len: u32::try_from(chunk.expected_records.len())
            .map_err(|_| ExecError::Overflow("expected_records_len"))?,
        admitted_rows: chunk.admitted_rows,
        cycles: chunk.cycles,
        max_segment_rows: chunk.max_segment_rows,
        domain_count: program.domain_count,
        record_scratch_stride: scratch_stride,
        reserved0: 0,

        ram_shift: program.ram_shift,
        pos_shift: program.pos_shift,
        keys_differ_shift: program.keys_differ_shift,
        should_branch_shift: program.should_branch_shift,
        jalr_low_bit_shift: program.jalr_low_bit_shift,
        variant_shift: program.variant_shift,

        zicclsm: u8::from(program.zicclsm),
        two_sheets: u8::from(program.two_sheets),
        bc_chunk_count: program.bc_chunk_count,
        ram_chunk_count: program.ram_chunk_count,
        pad0: [0; 6],

        bc_chunks: program.bc_chunks,
        ram_chunks: program.ram_chunks,
        straddle_domains: program.straddle_domains,

        padding: chunk.padding,
    })
}

/// Host-downloaded outputs, completion counters, H2D accounting, and CUDA event
/// timing from one validated chunk execution. Only returned when zero faults
/// occurred and every segment and row completed.
#[derive(Debug)]
pub struct ExecRunOutput {
    pub words: [Vec<u64>; EXEC_WORDS],
    pub digits_lo: Vec<u64>,
    pub digits_hi: Vec<u64>,
    pub index: Vec<u32>,
    pub ram_trace: Vec<u64>,
    pub bits0: Vec<BitsRow>,
    pub bits1: Vec<BitsRow>,
    pub stats: ExecStats,
    pub h2d: ExecH2dBreakdown,
    pub best_kernel_ms: f32,
    pub sample_ms: Vec<f32>,
}

struct DeviceBuf {
    ptr: Handle,
    bytes: usize,
}

impl DeviceBuf {
    fn alloc(bytes: usize) -> Result<Self, ExecError> {
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                bytes: 0,
            });
        }
        let mut ptr = ptr::null_mut();
        // SAFETY: `ptr` is a valid writable out pointer on the selected CUDA device.
        check_cuda("cudaMalloc", unsafe { cuda_malloc(&raw mut ptr, bytes) })?;
        Ok(Self { ptr, bytes })
    }

    fn from_slice<T>(slice: &[T]) -> Result<Self, ExecError> {
        let bytes = slice
            .len()
            .checked_mul(size_of::<T>())
            .ok_or(ExecError::Overflow("device buffer size"))?;
        let buf = Self::alloc(bytes)?;
        if bytes != 0 {
            // SAFETY: `buf.ptr` holds `bytes` device bytes and `slice` is valid for `bytes` host bytes.
            check_cuda("cudaMemcpy(H2D)", unsafe {
                cuda_memcpy(
                    buf.ptr,
                    slice.as_ptr().cast::<c_void>(),
                    bytes,
                    MEMCPY_HOST_TO_DEVICE,
                )
            })?;
        }
        Ok(buf)
    }

    fn zero_async(&self, stream: Handle) -> Result<(), ExecError> {
        if self.bytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` owns `self.bytes` device bytes on the active device and stream.
        check_cuda("cudaMemsetAsync", unsafe {
            cuda_memset_async(self.ptr, 0, self.bytes, stream)
        })
    }

    fn download_vec<T: Clone + Default>(&self, count: usize) -> Result<Vec<T>, ExecError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or(ExecError::Overflow("download size"))?;
        if bytes > self.bytes {
            return Err(ExecError::Geometry("download exceeds allocation"));
        }
        let mut out = vec![T::default(); count];
        // SAFETY: `out` has `bytes` writable host bytes and `self.ptr` has at least `bytes` device bytes.
        check_cuda("cudaMemcpy(D2H)", unsafe {
            cuda_memcpy(
                out.as_mut_ptr().cast::<c_void>(),
                self.ptr.cast_const(),
                bytes,
                MEMCPY_DEVICE_TO_HOST,
            )
        })?;
        Ok(out)
    }

    fn download_pod<T>(&self) -> Result<T, ExecError> {
        let bytes = size_of::<T>();
        if bytes > self.bytes {
            return Err(ExecError::Geometry("POD download exceeds allocation"));
        }
        // SAFETY: caller only downloads C POD structs matching device representations.
        let mut value: T = unsafe { zeroed() };
        // SAFETY: `value` is writable for `bytes` bytes and `self.ptr` holds `bytes` device bytes.
        check_cuda("cudaMemcpy(D2H)", unsafe {
            cuda_memcpy(
                (&raw mut value).cast::<c_void>(),
                self.ptr.cast_const(),
                bytes,
                MEMCPY_DEVICE_TO_HOST,
            )
        })?;
        Ok(value)
    }

    fn as_ptr<T>(&self) -> *const T {
        self.ptr.cast::<T>().cast_const()
    }

    fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr.cast::<T>()
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `cuda_malloc` and is freed once.
            let _ = unsafe { cuda_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

struct StreamAndEvents {
    stream: Handle,
    start: Handle,
    stop: Handle,
}

impl StreamAndEvents {
    fn new() -> Result<Self, ExecError> {
        let mut out = Self {
            stream: ptr::null_mut(),
            start: ptr::null_mut(),
            stop: ptr::null_mut(),
        };
        // SAFETY: all out pointers are writable on the selected device; `Drop` cleans partial setup.
        unsafe {
            check_cuda(
                "cudaStreamCreateWithFlags",
                cuda_stream_create_with_flags(&raw mut out.stream, STREAM_NON_BLOCKING),
            )?;
            check_cuda(
                "cudaEventCreateWithFlags",
                cuda_event_create_with_flags(&raw mut out.start, 0),
            )?;
            check_cuda(
                "cudaEventCreateWithFlags",
                cuda_event_create_with_flags(&raw mut out.stop, 0),
            )?;
        }
        Ok(out)
    }
}

impl Drop for StreamAndEvents {
    fn drop(&mut self) {
        // SAFETY: non-null handles were created by this struct and are destroyed once.
        unsafe {
            if !self.stop.is_null() {
                let _ = cuda_event_destroy(self.stop);
            }
            if !self.start.is_null() {
                let _ = cuda_event_destroy(self.start);
            }
            if !self.stream.is_null() {
                let _ = cuda_stream_destroy(self.stream);
            }
        }
    }
}

fn check_cuda(call: &'static str, status: Status) -> Result<(), ExecError> {
    if status == SUCCESS {
        Ok(())
    } else {
        Err(ExecError::Cuda { call, status })
    }
}

/// Standalone CUDA launcher for single-pass segment execution and parity runs.
pub struct DeviceExecutor {
    ordinal: c_int,
}

#[doc(hidden)]
pub struct ExecProbe {
    pub id: u32,
    pub sorted: bool,
    pub info: [c_int; 5],
    pub samples: Vec<f32>,
}

impl DeviceExecutor {
    pub fn new(ordinal: usize) -> Result<Self, ExecError> {
        let ordinal =
            c_int::try_from(ordinal).map_err(|_| ExecError::Overflow("device ordinal"))?;
        // SAFETY: selects the CUDA device on the calling thread.
        check_cuda("cudaSetDevice", unsafe { cuda_set_device(ordinal) })?;
        Ok(Self { ordinal })
    }

    pub fn run_chunk(
        &self,
        program: &ExecProgram,
        chunk: &ExecChunkInput,
        benchmark_iters: usize,
    ) -> Result<ExecRunOutput, ExecError> {
        self.run_chunk_with_probes(program, chunk, benchmark_iters, &mut [])
            .map(|(out, _)| out)
    }

    #[doc(hidden)]
    pub fn run_chunk_with_probes(
        &self,
        program: &ExecProgram,
        chunk: &ExecChunkInput,
        benchmark_iters: usize,
        probes: &mut [ExecProbe],
    ) -> Result<(ExecRunOutput, f64), ExecError> {
        if !chunk.matches_program(program) {
            return Err(ExecError::Geometry("chunk does not match program"));
        }
        // SAFETY: bind the owning CUDA device on the calling thread.
        check_cuda("cudaSetDevice", unsafe { cuda_set_device(self.ordinal) })?;
        let cuda = StreamAndEvents::new()?;

        let d_program = DeviceBuf::from_slice(&program.instructions)?;
        let d_checkpoints = DeviceBuf::from_slice(&chunk.checkpoints)?;
        let d_segments = DeviceBuf::from_slice(&chunk.segments)?;
        let d_tape = DeviceBuf::from_slice(&chunk.tape)?;
        let d_ports = DeviceBuf::from_slice(&chunk.ports)?;
        let d_post_words = DeviceBuf::from_slice(&chunk.post_words)?;
        let d_expected = DeviceBuf::from_slice(&chunk.expected_records)?;

        let scratch_stride = record_scratch_stride(program.domain_count);
        let scratch_elems = chunk
            .segments
            .len()
            .checked_mul(scratch_stride as usize)
            .ok_or(ExecError::Overflow("record_scratch elements"))?;
        let d_record_scratch = DeviceBuf::alloc(
            scratch_elems
                .checked_mul(size_of::<u16>())
                .ok_or(ExecError::Overflow("record_scratch bytes"))?,
        )?;

        let d_boundaries = if program.zicclsm {
            DeviceBuf::alloc(
                chunk
                    .segments
                    .len()
                    .checked_mul(size_of::<ExecBoundary>())
                    .ok_or(ExecError::Overflow("boundaries bytes"))?,
            )?
        } else {
            DeviceBuf::alloc(0)?
        };
        let d_fault = DeviceBuf::alloc(size_of::<ExecFault>())?;
        let d_stats = DeviceBuf::alloc(size_of::<ExecStats>())?;

        let cycles = chunk.cycles as usize;
        let u64_bytes = cycles
            .checked_mul(size_of::<u64>())
            .ok_or(ExecError::Overflow("cycle u64 bytes"))?;
        let mut d_words = Vec::with_capacity(EXEC_WORDS);
        for w in 0..EXEC_WORDS {
            let need = w < 6 || program.zicclsm;
            d_words.push(DeviceBuf::alloc(if need { u64_bytes } else { 0 })?);
        }
        let d_digits_lo = DeviceBuf::alloc(u64_bytes)?;
        let d_digits_hi = DeviceBuf::alloc(if program.wide_digits { u64_bytes } else { 0 })?;
        let d_index = DeviceBuf::alloc(
            cycles
                .checked_mul(size_of::<u32>())
                .ok_or(ExecError::Overflow("index bytes"))?,
        )?;
        let d_ram_trace = DeviceBuf::alloc(u64_bytes)?;
        let bits_bytes = cycles
            .checked_mul(size_of::<BitsRow>())
            .ok_or(ExecError::Overflow("bits bytes"))?;
        let d_bits0 = DeviceBuf::alloc(bits_bytes)?;
        let d_bits1 = DeviceBuf::alloc(if program.two_sheets { bits_bytes } else { 0 })?;

        let mut word_ptrs = [ptr::null_mut(); EXEC_WORDS];
        for (dst, buf) in word_ptrs.iter_mut().zip(&d_words) {
            *dst = buf.as_mut_ptr::<u64>();
        }
        let ptrs = ExecLaunchPointers {
            program: d_program.as_ptr(),
            checkpoints: d_checkpoints.as_ptr(),
            segments: d_segments.as_ptr(),
            tape: d_tape.as_ptr(),
            ports: d_ports.as_ptr(),
            post_words: d_post_words.as_ptr(),
            expected_records: d_expected.as_ptr(),
            record_scratch: d_record_scratch.as_mut_ptr(),
            boundaries: d_boundaries.as_mut_ptr(),
            fault: d_fault.as_mut_ptr(),
            stats: d_stats.as_mut_ptr(),
            words: word_ptrs,
            digits_lo: d_digits_lo.as_mut_ptr(),
            digits_hi: d_digits_hi.as_mut_ptr(),
            index: d_index.as_mut_ptr(),
            ram_trace: d_ram_trace.as_mut_ptr(),
            bits0: d_bits0.as_mut_ptr(),
            bits1: d_bits1.as_mut_ptr(),
        };
        let args = build_exec_args(program, chunk, &ptrs)?;

        let measure =
            |launch: &mut dyn FnMut(bool) -> Status| -> Result<(Vec<f32>, ExecStats), ExecError> {
                d_fault.zero_async(cuda.stream)?;
                let mut samples = Vec::with_capacity(benchmark_iters.max(1));
                let mut stats = ExecStats::default();
                for iteration in 0..=benchmark_iters.max(1) {
                    let warmup = iteration == 0;
                    // SAFETY: the stream and events belong to this device and outlive the launch.
                    unsafe {
                        check_cuda(
                            "cudaStreamSynchronize",
                            cuda_stream_synchronize(cuda.stream),
                        )?;
                        check_cuda(
                            "cudaEventRecord(start)",
                            cuda_event_record(cuda.start, cuda.stream),
                        )?;
                        d_record_scratch.zero_async(cuda.stream)?;
                        d_stats.zero_async(cuda.stream)?;
                        check_cuda("execute segments", launch(warmup))?;
                        check_cuda(
                            "cudaEventRecord(stop)",
                            cuda_event_record(cuda.stop, cuda.stream),
                        )?;
                        check_cuda(
                            "cudaStreamSynchronize",
                            cuda_stream_synchronize(cuda.stream),
                        )?;
                        if !warmup {
                            let mut ms = 0.0_f32;
                            check_cuda(
                                "cudaEventElapsedTime",
                                cuda_event_elapsed_time(&raw mut ms, cuda.start, cuda.stop),
                            )?;
                            samples.push(ms);
                        }
                    }
                    let fault: ExecFault = d_fault.download_pod()?;
                    if fault.code != 0 {
                        return Err(ExecError::Fault {
                            code: ExecFaultCode::from_raw(fault.code),
                            raw_code: fault.code,
                            segment: fault.segment,
                            row: fault.row,
                            pc: fault.pc,
                        });
                    }
                    stats = d_stats.download_pod()?;
                    let expected_segments = chunk.segments.len() as u64;
                    let expected_rows = u64::from(chunk.admitted_rows);
                    if stats.covered_segments != expected_segments
                        || stats.covered_rows != expected_rows
                    {
                        return Err(ExecError::IncompleteCoverage {
                            covered_segments: stats.covered_segments,
                            expected_segments,
                            covered_rows: stats.covered_rows,
                            expected_rows,
                        });
                    }
                }
                Ok((samples, stats))
            };

        // SAFETY: all pointers refer to live device allocations sized for the checked arguments.
        let (sample_ms, stats) =
            measure(&mut |_| unsafe { bjg_execute_segments(&raw const args, cuda.stream) })?;
        let best_ms = sample_ms.iter().copied().fold(f32::INFINITY, f32::min);

        let mut words: [Vec<u64>; EXEC_WORDS] = Default::default();
        for (w, (dst, buf)) in words.iter_mut().zip(&d_words).enumerate() {
            if w < 6 || program.zicclsm {
                *dst = buf.download_vec(cycles)?;
            }
        }
        let digits_lo = d_digits_lo.download_vec(cycles)?;
        let digits_hi = if program.wide_digits {
            d_digits_hi.download_vec(cycles)?
        } else {
            Vec::new()
        };
        let index = d_index.download_vec(cycles)?;
        let ram_trace = d_ram_trace.download_vec(cycles)?;
        let bits0 = d_bits0.download_vec(cycles)?;
        let bits1 = if program.two_sheets {
            d_bits1.download_vec(cycles)?
        } else {
            Vec::new()
        };

        let mut sort_ms = 0.0;
        if !probes.is_empty() {
            if !program.zicclsm
                || chunk.admitted_rows != 1 << 26
                || chunk.cycles != chunk.admitted_rows
                || chunk.segments.len() != 65536
                || chunk
                    .segments
                    .iter()
                    .enumerate()
                    .any(|(i, seg)| seg.output_offset as usize != i * 1024)
            {
                return Err(ExecError::Geometry(
                    "probes require 65536 complete segments",
                ));
            }
            let start = Instant::now();
            let mut order: Vec<u32> = (0..args.segment_count).collect();
            order.sort_unstable_by_key(|&id| {
                let seg = chunk.segments[id as usize];
                let entry = &chunk.checkpoints[seg.entry_ckpt as usize];
                let exit = &chunk.checkpoints[seg.exit_ckpt as usize];
                (
                    entry.pc,
                    exit.pc,
                    exit.tape_cursor - entry.tape_cursor,
                    seg.rec_total,
                )
            });
            sort_ms = start.elapsed().as_secs_f64() * 1e3;
            let d_order = DeviceBuf::from_slice(&order)?;
            for probe in probes {
                let order_ptr = if probe.sorted {
                    d_order.as_ptr()
                } else {
                    ptr::null()
                };
                let (samples, _) = measure(&mut |warmup| {
                    let info = if warmup {
                        probe.info.as_mut_ptr()
                    } else {
                        ptr::null_mut()
                    };
                    // SAFETY: validated full segments, a permutation of their IDs, and five output integers.
                    unsafe {
                        bjg_example_probe(&raw const args, cuda.stream, probe.id, order_ptr, info)
                    }
                })?;
                probe.samples = samples;
            }
        }
        Ok((
            ExecRunOutput {
                words,
                digits_lo,
                digits_hi,
                index,
                ram_trace,
                bits0,
                bits1,
                stats,
                h2d: chunk.h2d_breakdown(program.program_bytes()),
                best_kernel_ms: best_ms,
                sample_ms,
            },
            sort_ms,
        ))
    }
}
