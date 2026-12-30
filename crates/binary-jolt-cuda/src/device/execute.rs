//! Device segment execution decodes the tape and replays scout segments
//! from checkpoints, an immutable validated program table, the RAM tape, and
//! port records, checking replay invariants with a sticky device fault.

mod admission;
mod bigint;
#[cfg(test)]
mod context;
mod history;
pub(crate) use history::ExecHistory;
mod place;
#[cfg(test)]
pub(crate) use place::check_placement_rules;
mod tape;

pub(crate) use bigint::ExecSidecarArena;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub use context::{
    execute_segments_on_context, poison_exec_outputs, read_committed_sheet, read_exec_raw_sidecars,
    read_exec_status, upload_exec_chunk, ExecArena, ExecContextOutputs, ExecPreparedChunk,
    ExecRawSidecars, ExecUploadedChunk,
};

use std::fmt::{Display, Formatter, Result as FmtResult};
use std::iter;
use std::mem::{align_of, size_of};
#[cfg(test)]
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use binary_jolt_arith::bytecode::{MemoryCall, Mode, INSTRUCTION_BYTES};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::{
    BitsBuilder, BitsRow, Bytecode, BytecodeRow, Chunk, Configuration, CycleFacts, Layout, Variant,
    LOG_T_MAX, SHEET_COLUMNS, WORD_BYTES,
};
use binary_jolt_isa::{BigintFlavour, PortCall, PortCycle, PortWords};
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::continuation::DevicePlannedChunk;
pub use binary_jolt_prover::family::{
    DeviceBinaryOp, DeviceMOp, DevicePortCall, DeviceSelectorCounts, DeviceSidecars, DeviceStraddle,
};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_tracer::segment::{RecordDomains, Segment, SegmentData};
use jolt_field::F128;
use rayon::prelude::*;
use tape::{PackedTape, TapePool};
use thiserror::Error;

use crate::device::context::{ProofContext, RegionLease};
use crate::device::error::GpuError;
use crate::device::expand::{ConstantSuffix, ExpandLayout};
use crate::device::ffi::{bjg_execute_segments, Handle};
use crate::device::plan::TableId;
use crate::device::schedule::ram::{RamTrace, MAX_POINT_BITS};
use crate::device::table::DeviceTable;
use crate::device::whir::{self, ClaimedRows};

pub const NO_RECORD_DOMAIN: u8 = 0xff;
pub const MAX_ADDRESS_CHUNKS: usize = 12;
pub const STRADDLE_KIND_SLOTS: usize = 12;
pub const EXEC_WORDS: usize = 8;
pub const SELECTOR_ROWS: usize = Variant::SELECTOR_ROWS;
pub const BINARY_KIND_CARRYLESS: u8 = 0;
pub const BINARY_KIND_GF: u8 = 1;

const EXEC_THREADS: u32 = 64;
const MAX_CYCLES: u32 = 1_u32 << LOG_T_MAX;
const INST_FLAG_STORE: u8 = 1 << 0;
const INST_FLAG_SELF_JUMP_CONTINUES: u8 = 1 << 2;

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
    SidecarOverflow = 14,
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
            14 => Some(Self::SidecarOverflow),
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
            Self::SidecarOverflow => "sidecar_overflow",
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
    m_start: u32,
    m_end: u32,
    straddle_start: u32,
    straddle_end: u32,
    binary_start: u32,
    binary_end: u32,
    keccak_start: u32,
}
const _: () = assert!(size_of::<ExecSegment>() == 60);

/// Device-internal port call record carrying `tape_off` into `chunk.tape`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::pub_underscore_fields,
    reason = "explicit C ABI padding field matching CUDA repr(C) layout"
)]
pub struct ExecSidecarPortRaw {
    pub first_addr: [u64; 3],
    pub tape_off: u64,
    pub cycle: u32,
    pub post_start: u32,
    pub advice_code: u16,
    pub pre_len: u16,
    pub post_len: u16,
    pub port_count: u8,
    pub _pad: u8,
}
const _: () = assert!(size_of::<ExecSidecarPortRaw>() == 48);

const _: () = assert!(size_of::<DeviceMOp>() == 24);
const _: () = assert!(size_of::<DevicePortCall>() == 48);
const _: () = assert!(size_of::<DeviceStraddle>() == 64);
const _: () = assert!(size_of::<DeviceBinaryOp>() == 72);
const _: () = assert!(size_of::<DeviceSelectorCounts>() == 512);

/// Per-chunk sidecar counts derived from expected record counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecSidecarCounts {
    pub m: u32,
    pub port: u32,
    pub straddle: u32,
    pub binary: u32,
}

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
    reserved: [u64; 2],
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
    selector: u8,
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
    decoded_tape: *mut u64,
    fault: *mut ExecFault,
    stats: *mut ExecStats,

    words: [*mut u64; EXEC_WORDS],
    reserved_words: [u64; 2],
    index: *mut u32,
    ram_trace: *mut u64,
    bits0: *mut u64,
    bits1: *mut u64,
    sidecar_m: *mut DeviceMOp,
    sidecar_port: *mut ExecSidecarPortRaw,
    sidecar_straddle: *mut DeviceStraddle,
    sidecar_binary: *mut DeviceBinaryOp,
    selector_counts: *mut u64,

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
    sidecar_m_cap: u32,
    sidecar_port_cap: u32,
    sidecar_straddle_cap: u32,
    sidecar_binary_cap: u32,
    packed_tape_words: u32,

    reserved: [u8; 6],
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
const _: () = assert!(size_of::<ExecArgs>() == 736);

#[derive(Debug, Error)]
pub enum ExecError {
    #[error("unsupported layout or bytecode geometry: {0}")]
    Geometry(&'static str),
    #[error("integer overflow converting {0}")]
    Overflow(&'static str),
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
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Record-domain assignment supplied by the scout/budget for per-segment count
/// checking on the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecRecordDomains {
    pub starts: Vec<(u64, Option<u8>)>,
    pub straddles: [u8; RecordType::STRADDLE_CLASSES],
    pub count: usize,
}

impl ExecRecordDomains {
    pub fn from_record_domains(domains: &RecordDomains) -> Self {
        Self {
            starts: domains.starts().to_vec(),
            straddles: domains.straddles(),
            count: domains.count(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomainKind {
    Unassigned,
    M(u8),
    Keccak(KeccakPartition),
    Bigint(u8),
    Straddle(Option<u8>),
    Binary,
    Ambiguous,
}

fn assign_domain_kind(kinds: &mut [DomainKind], domain: u8, kind: DomainKind) {
    if domain == NO_RECORD_DOMAIN {
        return;
    }
    if let Some(slot) = kinds.get_mut(usize::from(domain)) {
        *slot = match *slot {
            DomainKind::Unassigned => kind,
            existing if existing == kind => existing,
            DomainKind::Straddle(_) if matches!(kind, DomainKind::Straddle(_)) => {
                DomainKind::Straddle(None)
            }
            _ => DomainKind::Ambiguous,
        };
    }
}

static NEXT_EXEC_PROGRAM_ID: AtomicU64 = AtomicU64::new(1);

/// Immutable validated static program table and layout geometry.
#[derive(Clone, Debug)]
pub struct ExecProgram {
    tape_pool: TapePool,
    program_id: u64,
    binding_digest: Option<[u8; 32]>,
    layout: Layout,
    instructions: Vec<ExecInst>,
    pc_base: u64,
    lowest_address: u64,
    ram_address_limit: u64,
    zicclsm: bool,
    two_sheets: bool,
    bc_chunk_count: u8,
    ram_chunk_count: u8,
    bc_chunks: [ExecBitChunk; MAX_ADDRESS_CHUNKS],
    ram_chunks: [ExecBitChunk; MAX_ADDRESS_CHUNKS],
    domain_count: u32,
    domain_kinds: Vec<DomainKind>,
    straddle_domains: [[u8; 8]; STRADDLE_KIND_SLOTS],
}

impl ExecProgram {
    pub fn build_bound<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
        layout: &Layout,
        domains: &ExecRecordDomains,
    ) -> Result<Self, ExecError> {
        let mut program = Self::build(preprocessing.bytecode(), layout, domains)?;
        program.binding_digest = Some(*preprocessing.program().binding_digest());
        Ok(program)
    }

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

        let sheets = 1usize << layout.log_sheets();
        let bc_chunks = pack_bit_chunks(bc_ra, sheets)?;
        let ram_chunks = pack_bit_chunks(ram_ra, sheets)?;

        let config = layout.configuration();
        let mut domain_kinds = vec![DomainKind::Unassigned; domains.count];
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
                if config.zicclsm() {
                    assign_domain_kind(
                        &mut domain_kinds,
                        dom,
                        DomainKind::Straddle(Some(ordinal as u8)),
                    );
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

        let mut instructions = Vec::with_capacity(decoded.len());
        for (slot, row) in decoded.iter().enumerate() {
            let domain = pc_domains.get(slot).copied().unwrap_or(NO_RECORD_DOMAIN);
            let inst = lower_exec_inst(row, config, domain)?;
            let kind = match inst.op {
                op if op == ExecOp::MulM as u8 => DomainKind::M(inst.aux),
                op if op == ExecOp::PortCall as u8 => match row.call {
                    Some(MemoryCall::Bigint(flavour)) => DomainKind::Bigint(flavour.index()),
                    Some(MemoryCall::Keccak(call)) => DomainKind::Keccak(KeccakPartition::of(call)),
                    None => return Err(ExecError::Geometry("missing port call")),
                },
                op if op == ExecOp::Clmul as u8 || op == ExecOp::Gf128 as u8 => DomainKind::Binary,
                _ => DomainKind::Ambiguous,
            };
            assign_domain_kind(&mut domain_kinds, domain, kind);
            instructions.push(inst);
        }

        Ok(Self {
            tape_pool: TapePool::default(),
            program_id: NEXT_EXEC_PROGRAM_ID.fetch_add(1, Ordering::Relaxed),
            binding_digest: None,
            layout: layout.clone(),
            instructions,
            pc_base: bytecode.pc_base(),
            lowest_address: bytecode.lowest_address(),
            ram_address_limit: WORD_BYTES << layout.log_K_ram(),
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
            domain_kinds,
            straddle_domains,
        })
    }

    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    pub const fn binding_digest(&self) -> Option<[u8; 32]> {
        self.binding_digest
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
        if row.mode.is_some() || row.call.is_some() {
            return Err(ExecError::Geometry("padding row must not emit sidecars"));
        }
        let variant = row
            .variant
            .ok_or(ExecError::Geometry("padding row has no variant"))?;
        let selector = self
            .layout
            .configuration()
            .selector(variant)
            .ok_or(ExecError::Geometry("padding variant not in configuration"))?;
        let selector_u8 = u8::try_from(selector)
            .ok()
            .filter(|&s| usize::from(s) < SELECTOR_ROWS)
            .ok_or(ExecError::Geometry("padding selector out of bounds"))?;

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

        let ram_trace = parts.ram_index | (u64::from(variant.is_store()) << 63);
        Ok(CheckedPadding {
            raw: ExecPadding {
                words,
                reserved: [0; 2],
                bits0: first.bits,
                bits1,
                ram_trace,
                bytecode_index: fact.bytecode_index,
                enabled: 1,
            },
            selector: selector_u8,
            layout: self.layout.clone(),
            pc_base: self.pc_base,
            program_extent: self.instructions.len(),
        })
    }
}

fn pack_bit_chunks(
    chunks: &[Chunk],
    sheets: usize,
) -> Result<[ExecBitChunk; MAX_ADDRESS_CHUNKS], ExecError> {
    if !(1..=2).contains(&sheets) {
        return Err(ExecError::Geometry("unsupported native sheet count"));
    }
    let mut out = [ExecBitChunk::default(); MAX_ADDRESS_CHUNKS];
    let mut src_shift = 0_u8;
    for (dst, chunk) in out.iter_mut().zip(chunks) {
        let bits = chunk.bits();
        if bits == 0 || bits > 6 {
            return Err(ExecError::Geometry("chunk width outside 1..=6"));
        }
        if chunk.start() < 64
            || usize::from(chunk.start()) + chunk.indicators() > sheets * SHEET_COLUMNS
        {
            return Err(ExecError::Geometry(
                "address chunk outside native indicator columns",
            ));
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

fn port_spec_id(port_call: PortCall) -> Option<u8> {
    let ports: Vec<_> = port_call.ports().collect();
    if ports.iter().any(|p| p.ram_first_word != 0) {
        return None;
    }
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
    if usize::from(selector) >= SELECTOR_ROWS {
        return Err(ExecError::Geometry("selector exceeds SELECTOR_ROWS"));
    }

    let access_kind_code = || {
        variant
            .line_for(config)
            .access
            .and_then(|access| access.kind)
            .and_then(kind_code)
            .unwrap_or(0)
    };
    let canonical_target = row.pc_plus_imm == row.pc.wrapping_add(row.imm);
    let mut imm = row.imm;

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
                if row.rd == 0 {
                    return Err(ExecError::Geometry("RV64M row has rd == 0"));
                }
                let idx = MOpcode::ALL
                    .iter()
                    .position(|&candidate| candidate == opcode)
                    .ok_or(ExecError::Geometry("unknown MOpcode"))?;
                (ExecOp::MulM, idx as u8)
            }
            (Some(Mode::Cl(flavour)), None) if flavour < 3 => {
                if row.rd == 0 {
                    return Err(ExecError::Geometry("carryless row has rd == 0"));
                }
                (ExecOp::Clmul, flavour)
            }
            (Some(Mode::Gf(flavour)), None) if flavour < 3 => (ExecOp::Gf128, flavour),
            (None, Some(call)) => {
                let pc = match call {
                    MemoryCall::Keccak(k) => PortCall::Keccak(k),
                    MemoryCall::Bigint(b) => PortCall::Bigint(b),
                };
                match port_spec_id(pc) {
                    Some(id) => {
                        let code = u16::try_from(pc.advice_code())
                            .map_err(|_| ExecError::Overflow("port advice_code"))?;
                        if row.imm != 0 && row.imm != u64::from(code) {
                            return Err(ExecError::Geometry("port call advice code mismatch"));
                        }
                        imm = u64::from(code);
                        (ExecOp::PortCall, id)
                    }
                    None => (ExecOp::Unsupported, 0),
                }
            }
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
        imm,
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

/// The input and decoded tape coexist during decode. Every raw tape that fit
/// the original scratch region must fit with its codes and literal payload.
/// Both regions are transient and can be reused at commitment.
pub(super) fn exec_scratch_words(cycles: usize) -> Option<usize> {
    let raw = cycles.saturating_mul(2).clamp(1 << 19, 1 << 27);
    let encoded = tape::max_packed_words(raw)?.checked_next_multiple_of(32)?;
    raw.checked_add(encoded)
}

/// Compresses dense per-segment record counts (`domain_count` words per segment)
/// into CSR `(domain, count)` entries and per-segment spans. Each domain
/// may occur at most 65,535 times in one segment.
pub fn pack_expected_records(
    dense_counts: &[u64],
    record_starts: &[u64],
    domain_count: usize,
) -> Result<PackedRecords, ExecError> {
    if domain_count == 0 {
        return Err(ExecError::Geometry("record domains are required"));
    }
    let mut records = PackedRecords {
        entries: Vec::new(),
        spans: Vec::with_capacity(record_starts.len()),
    };
    for &start in record_starts {
        let base = usize::try_from(start).map_err(|_| ExecError::Overflow("record_start"))?;
        let end = base
            .checked_add(domain_count)
            .ok_or(ExecError::Overflow("record_end"))?;
        let slice = dense_counts
            .get(base..end)
            .ok_or(ExecError::Geometry("record_counts slice out of bounds"))?;
        records.push_counts(slice.iter().copied().map(Ok))?;
    }
    Ok(records)
}

impl PackedRecords {
    fn push_counts(
        &mut self,
        counts: impl Iterator<Item = Result<u64, ExecError>>,
    ) -> Result<(), ExecError> {
        let start =
            u32::try_from(self.entries.len()).map_err(|_| ExecError::Overflow("rec_start"))?;
        let mut total = 0_u32;
        for (domain, count) in counts.enumerate() {
            let count = count?;
            if count != 0 {
                let domain =
                    u16::try_from(domain).map_err(|_| ExecError::Overflow("record domain"))?;
                let count =
                    u16::try_from(count).map_err(|_| ExecError::Overflow("record count"))?;
                self.entries.push(ExecRecordExpect { domain, count });
                total = total
                    .checked_add(u32::from(count))
                    .ok_or(ExecError::Overflow("record total"))?;
            }
        }
        let end = u32::try_from(self.entries.len()).map_err(|_| ExecError::Overflow("rec_end"))?;
        self.spans.push(ExecRecordSpan { start, end, total });
        Ok(())
    }
}

/// Derives CSR per-segment record counts from cumulative `fragment_record_offsets`
/// (zero at segment 0) and chunk-end `total_record_counts` (`cut.record_counts`).
pub fn pack_expected_records_from_offsets(
    fragment_record_offsets: &[u64],
    total_record_counts: &[u64],
) -> Result<PackedRecords, ExecError> {
    let domains = total_record_counts.len();
    if domains == 0 {
        return Err(ExecError::Geometry("record domains are required"));
    }
    let rows = fragment_record_offsets.chunks_exact(domains);
    if rows.len() == 0 || !rows.remainder().is_empty() {
        return Err(ExecError::Geometry(
            "fragment_record_offsets length invalid",
        ));
    }
    if fragment_record_offsets[..domains].iter().any(|&v| v != 0) {
        return Err(ExecError::Geometry("first fragment_record_offsets nonzero"));
    }
    // Workers emit sparse counts directly. Only their span indices need
    // rebasing, and the ordered collection preserves fragment order.
    let stride = domains
        .checked_mul(256)
        .ok_or(ExecError::Overflow("record stride"))?;
    let batches = fragment_record_offsets
        .par_chunks(stride)
        .enumerate()
        .map(|(i, batch)| {
            let mut out = PackedRecords::default();
            for (j, current) in batch.chunks_exact(domains).enumerate() {
                let next = i * stride + (j + 1) * domains;
                let end = fragment_record_offsets[next..]
                    .get(..domains)
                    .unwrap_or(total_record_counts);
                out.push_counts(current.iter().zip(end).map(|(&a, &b)| {
                    b.checked_sub(a)
                        .ok_or(ExecError::Geometry("non-monotone fragment_record_offsets"))
                }))?;
            }
            Ok::<_, ExecError>(out)
        })
        .collect::<Result<Vec<_>, _>>()?;
    join_record_batches(batches, rows.len())
}

fn join_record_batches(
    batches: Vec<PackedRecords>,
    segments: usize,
) -> Result<PackedRecords, ExecError> {
    let mut out = PackedRecords {
        entries: Vec::with_capacity(batches.iter().map(|p| p.entries.len()).sum()),
        spans: Vec::with_capacity(segments),
    };
    for batch in batches {
        let base =
            u32::try_from(out.entries.len()).map_err(|_| ExecError::Overflow("rec_start"))?;
        for span in batch.spans {
            let end = base
                .checked_add(span.end)
                .ok_or(ExecError::Overflow("rec_end"))?;
            out.spans.push(ExecRecordSpan {
                start: base + span.start,
                end,
                total: span.total,
            });
        }
        out.entries.extend(batch.entries);
    }
    Ok(out)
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

/// The trust boundary for `bjg_execute_segments`. The private CUDA ABI
/// accepts only descriptors constructed by `validate_partition`. It derives
/// disjoint row and sidecar ranges by checked prefix sums, checks adjacent
/// checkpoints and rejects gaps or overlaps in the caller's port ranges.
/// Both arena adapters upload those immutable descriptors under an exclusive
/// scratch lease. The device checks bounds within each assigned range.
#[derive(Clone, Debug)]
pub struct ExecChunkInput {
    program_id: u64,
    binding_digest: Option<[u8; 32]>,
    layout: Layout,
    pc_base: u64,
    program_extent: usize,
    domain_count: u32,
    domain_kinds: Vec<DomainKind>,
    checkpoints: Vec<ExecCheckpoint>,
    segments: Vec<ExecSegment>,
    tape: Vec<u64>,
    packed_tape: Arc<PackedTape>,
    tape_origin: u64,
    ports: Vec<ExecPortRecord>,
    post_words: Vec<u64>,
    expected_records: Vec<ExecRecordExpect>,
    admitted_rows: u32,
    cycles: u32,
    max_segment_rows: u32,
    padding: ExecPadding,
    padding_selector: u8,
    sidecar_counts: ExecSidecarCounts,
    m_counts: [u64; MOpcode::ALL.len()],
    bigint_counts: [u32; BigintFlavour::COUNT],
    keccak_counts: [u32; 2],
    crossing_counts: [u32; RecordType::STRADDLE_CLASSES],
}

struct Partition {
    segments: Vec<ExecSegment>,
    sidecar_counts: ExecSidecarCounts,
    m_counts: [u64; MOpcode::ALL.len()],
    bigint_counts: [u32; BigintFlavour::COUNT],
    keccak_counts: [u32; 2],
    crossing_counts: [u32; RecordType::STRADDLE_CLASSES],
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
        Self::from_partition(program, spec, None)
    }

    fn from_partition(
        program: &ExecProgram,
        spec: ExecChunkSpec,
        planned: Option<&[u64]>,
    ) -> Result<Self, ExecError> {
        if spec.segments.is_empty() {
            return Err(ExecError::Geometry("segment list is empty"));
        }
        if spec.cycles == 0 || spec.cycles > MAX_CYCLES {
            return Err(ExecError::Geometry("cycles outside 1..=2^LOG_T_MAX"));
        }
        if spec.max_segment_rows == 0 || spec.max_segment_rows > u32::MAX / EXEC_THREADS {
            return Err(ExecError::Geometry(
                "max_segment_rows outside 1..=u32::MAX/EXEC_THREADS",
            ));
        }
        if spec.planned_rows > spec.cycles {
            return Err(ExecError::Geometry("planned_rows exceeds cycles"));
        }
        let _ = u32::try_from(spec.checkpoints.len())
            .map_err(|_| ExecError::Overflow("checkpoint_count"))?;
        let _ =
            u32::try_from(spec.segments.len()).map_err(|_| ExecError::Overflow("segment_count"))?;
        let _ = u32::try_from(spec.ports.len()).map_err(|_| ExecError::Overflow("total_ports"))?;
        let _ = u32::try_from(spec.post_words.len())
            .map_err(|_| ExecError::Overflow("post_words_len"))?;
        let _ = u32::try_from(spec.expected_records.len())
            .map_err(|_| ExecError::Overflow("expected_records_len"))?;

        let (padding, padding_selector) = if spec.planned_rows < spec.cycles {
            let pad = spec
                .padding
                .as_ref()
                .ok_or(ExecError::Geometry("short chunk requires padding"))?;
            if !pad.matches_program(program) {
                return Err(ExecError::Geometry("padding does not match program layout"));
            }
            (pad.raw, pad.selector)
        } else {
            if spec.padding.is_some() {
                return Err(ExecError::Geometry("full chunk must not supply padding"));
            }
            (ExecPadding::default(), 0)
        };

        let (partition, packed_tape) = rayon::join(
            || Self::validate_partition(program, &spec, planned),
            || tape::pack(&program.tape_pool, &spec.tape),
        );
        let Partition {
            segments,
            sidecar_counts,
            m_counts,
            bigint_counts,
            keccak_counts,
            crossing_counts,
        } = partition?;
        Ok(Self {
            program_id: program.program_id,
            binding_digest: program.binding_digest,
            layout: program.layout.clone(),
            pc_base: program.pc_base,
            program_extent: program.instructions.len(),
            domain_count: program.domain_count,
            domain_kinds: program.domain_kinds.clone(),
            checkpoints: spec.checkpoints,
            segments,
            packed_tape: packed_tape?,
            tape: spec.tape,
            tape_origin: spec.tape_origin,
            ports: spec.ports,
            post_words: spec.post_words,
            expected_records: spec.expected_records,
            admitted_rows: spec.planned_rows,
            cycles: spec.cycles,
            max_segment_rows: spec.max_segment_rows,
            padding,
            padding_selector,
            sidecar_counts,
            m_counts,
            bigint_counts,
            keccak_counts,
            crossing_counts,
        })
    }

    fn validate_partition(
        program: &ExecProgram,
        spec: &ExecChunkSpec,
        planned: Option<&[u64]>,
    ) -> Result<Partition, ExecError> {
        let mut by_domain = vec![0_u64; program.domain_kinds.len()];
        let tape_len = spec.tape.len() as u64;
        let post_words_len = spec.post_words.len() as u64;

        let mut segments = Vec::with_capacity(spec.segments.len());
        let mut offset = 0_u32;
        let mut prev_exit: Option<&ExecCheckpoint> = None;
        let mut expected_port_start = 0_u32;
        let mut totals = ExecSidecarCounts::default();
        let mut crossing_counts = [0_u32; RecordType::STRADDLE_CLASSES];
        let mut m_counts = [0_u64; MOpcode::ALL.len()];
        let mut bigint_counts = [0_u32; BigintFlavour::COUNT];
        let mut keccak_counts = [0_u32; 2];
        let mut keccak = 0_u32;

        for seg in &spec.segments {
            let entry = spec
                .checkpoints
                .get(seg.entry_ckpt as usize)
                .ok_or(ExecError::Geometry("entry checkpoint out of bounds"))?;
            let exit = spec
                .checkpoints
                .get(seg.exit_ckpt as usize)
                .ok_or(ExecError::Geometry("exit checkpoint out of bounds"))?;
            if entry.registers[31] != 0 || exit.registers[31] != 0 {
                return Err(ExecError::Geometry("checkpoint slot 31 must be zero"));
            }
            if let Some(prev) = prev_exit {
                if !ptr::eq(entry, prev) && entry != prev {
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
            let mut seg_sc = ExecSidecarCounts::default();
            let keccak_start = keccak;
            for entry_rec in rec_slice {
                if prev_dom.is_some_and(|prev| entry_rec.domain <= prev) {
                    return Err(ExecError::Geometry(
                        "expected record domains not strictly increasing",
                    ));
                }
                let kind = *program
                    .domain_kinds
                    .get(usize::from(entry_rec.domain))
                    .ok_or(ExecError::Geometry("expected record domain out of bounds"))?;
                if entry_rec.count != 0 {
                    let count = u32::from(entry_rec.count);
                    by_domain[usize::from(entry_rec.domain)] += u64::from(count);
                    let dst = match kind {
                        DomainKind::M(op) => {
                            m_counts[usize::from(op)] += u64::from(count);
                            &mut seg_sc.m
                        }
                        DomainKind::Keccak(partition) => {
                            keccak = keccak
                                .checked_add(count)
                                .ok_or(ExecError::Overflow("Keccak calls"))?;
                            keccak_counts[partition.index()] += count;
                            &mut seg_sc.port
                        }
                        DomainKind::Bigint(class) => {
                            let total = &mut bigint_counts[usize::from(class)];
                            *total = total
                                .checked_add(count)
                                .ok_or(ExecError::Overflow("bigint class"))?;
                            &mut seg_sc.port
                        }
                        DomainKind::Straddle(class) => {
                            if let Some(class) = class {
                                let total = &mut crossing_counts[usize::from(class)];
                                *total = total
                                    .checked_add(count)
                                    .ok_or(ExecError::Overflow("crossing class"))?;
                            }
                            &mut seg_sc.straddle
                        }
                        DomainKind::Binary => &mut seg_sc.binary,
                        DomainKind::Unassigned | DomainKind::Ambiguous => {
                            return Err(ExecError::Geometry("nonzero count in non-sidecar domain"));
                        }
                    };
                    *dst = dst
                        .checked_add(count)
                        .ok_or(ExecError::Overflow("sidecar"))?;
                    rec_sum = rec_sum
                        .checked_add(count)
                        .ok_or(ExecError::Overflow("expected record sum"))?;
                }
                prev_dom = Some(entry_rec.domain);
            }
            if rec_sum != seg.rec_span.total || seg.rec_span.total > rows {
                return Err(ExecError::Geometry("expected record total mismatch"));
            }
            if seg_sc.port != seg.port_end - seg.port_start {
                return Err(ExecError::Geometry("segment port count mismatch"));
            }
            let add = |a: u32, b: u32, l| a.checked_add(b).ok_or(ExecError::Overflow(l));
            let m_end = add(totals.m, seg_sc.m, "chunk M sidecar count")?;
            let straddle_end = add(totals.straddle, seg_sc.straddle, "chunk straddle count")?;
            let binary_end = add(totals.binary, seg_sc.binary, "chunk binary sidecar count")?;

            segments.push(ExecSegment {
                entry_ckpt: seg.entry_ckpt,
                exit_ckpt: seg.exit_ckpt,
                output_offset: offset,
                port_start: seg.port_start,
                port_end: seg.port_end,
                rec_start: seg.rec_span.start,
                rec_end: seg.rec_span.end,
                rec_total: seg.rec_span.total,
                keccak_start,
                m_start: totals.m,
                m_end,
                straddle_start: totals.straddle,
                straddle_end,
                binary_start: totals.binary,
                binary_end,
            });
            totals.m = m_end;
            totals.straddle = straddle_end;
            totals.binary = binary_end;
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

        if planned.is_some_and(|expected| expected != by_domain) {
            return Err(ExecError::Geometry(
                "fragment counts disagree with planned cut",
            ));
        }
        totals.port = expected_port_start;
        Ok(Partition {
            segments,
            sidecar_counts: totals,
            m_counts,
            bigint_counts,
            keccak_counts,
            crossing_counts,
        })
    }

    fn matches_program(&self, program: &ExecProgram) -> bool {
        self.program_id == program.program_id
            && self.binding_digest == program.binding_digest
            && self.layout == program.layout
            && self.pc_base == program.pc_base
            && self.program_extent == program.instructions.len()
            && self.domain_count == program.domain_count
            && self.domain_kinds == program.domain_kinds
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

    pub const fn sidecar_counts(&self) -> ExecSidecarCounts {
        self.sidecar_counts
    }

    pub fn segment_output_offset(&self, index: usize) -> Option<u32> {
        self.segments.get(index).map(|seg| seg.output_offset)
    }

    #[cfg(test)]
    pub(super) fn segment_sidecar_spans(&self, index: usize) -> Option<[Range<u32>; 4]> {
        self.segments.get(index).map(|s| {
            [
                s.m_start..s.m_end,
                s.port_start..s.port_end,
                s.straddle_start..s.straddle_end,
                s.binary_start..s.binary_end,
            ]
        })
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn shrink_segment_m_end_for_test(&mut self, index: usize) -> bool {
        self.segments.get_mut(index).is_some_and(|seg| {
            let ok = seg.m_end > seg.m_start;
            if ok {
                seg.m_end -= 1;
            }
            ok
        })
    }

    pub fn h2d_breakdown(&self, program_bytes: usize) -> ExecH2dBreakdown {
        ExecH2dBreakdown {
            program_bytes,
            checkpoints_bytes: self
                .checkpoints
                .len()
                .saturating_mul(size_of::<ExecCheckpoint>()),
            segments_bytes: self.segments.len().saturating_mul(size_of::<ExecSegment>()),
            tape_bytes: self.packed_tape.len().saturating_mul(size_of::<u64>()),
            ports_bytes: self.ports.len().saturating_mul(size_of::<ExecPortRecord>()),
            post_words_bytes: self.post_words.len().saturating_mul(size_of::<u64>()),
            expected_records_bytes: self
                .expected_records
                .len()
                .saturating_mul(size_of::<ExecRecordExpect>()),
        }
    }

    pub fn into_post_words(self) -> Vec<u64> {
        self.post_words
    }

    /// Builds a validated [`ExecChunkInput`] directly from unsplit scout segments
    /// and a single [`SegmentData`] slab, moving `tape` and `post_words` without copying.
    pub fn from_segment_data(
        program: &ExecProgram,
        bytecode: &Bytecode,
        segments: &[Segment],
        data: SegmentData,
        cycles: usize,
        final_pc: u64,
    ) -> Result<Self, ExecError> {
        if segments.is_empty() {
            return Err(ExecError::Geometry("segment list is empty"));
        }
        let cycles_u32 = u32::try_from(cycles).map_err(|_| ExecError::Overflow("cycles"))?;
        let checkpoints: Vec<ExecCheckpoint> = data
            .checkpoints
            .iter()
            .map(|ckpt| ExecCheckpoint {
                registers: ckpt.registers,
                pc: ckpt.pc,
                row: ckpt.row,
                tape_cursor: ckpt.tape_cursor,
                word_zero: ckpt.word_zero,
            })
            .collect();
        let ports: Vec<ExecPortRecord> = data
            .ports
            .iter()
            .map(|port| ExecPortRecord {
                cycle: port.cycle,
                post_start: port.post_start,
                post_count: port.post_count,
            })
            .collect();
        let record_starts: Vec<u64> = segments.iter().map(|s| s.census.record_start).collect();
        let packed = pack_expected_records(
            &data.record_counts,
            &record_starts,
            program.domain_count as usize,
        )?;

        let mut exec_segments = Vec::with_capacity(segments.len());
        let mut admitted_rows = 0_usize;
        let mut max_segment_rows = 1_u32;
        let mut last_exit = 0_usize;

        for (seg, rec_span) in segments.iter().zip(packed.spans) {
            let entry_idx = usize::try_from(seg.entry).map_err(|_| ExecError::Overflow("entry"))?;
            let exit_idx = usize::try_from(seg.exit).map_err(|_| ExecError::Overflow("exit"))?;
            let entry_ckpt = checkpoints.get(entry_idx).ok_or(ExecError::Geometry(
                "segment entry checkpoint out of bounds",
            ))?;
            let exit_ckpt = checkpoints
                .get(exit_idx)
                .ok_or(ExecError::Geometry("segment exit checkpoint out of bounds"))?;
            let rows64 = exit_ckpt
                .row
                .checked_sub(entry_ckpt.row)
                .ok_or(ExecError::Geometry("segment row underflow"))?;
            if rows64 != seg.census.rows {
                return Err(ExecError::Geometry("segment census row mismatch"));
            }
            let rows32 = u32::try_from(rows64).map_err(|_| ExecError::Overflow("segment rows"))?;
            max_segment_rows = max_segment_rows.max(rows32);
            let rows_usize =
                usize::try_from(rows64).map_err(|_| ExecError::Overflow("segment rows"))?;
            admitted_rows = admitted_rows
                .checked_add(rows_usize)
                .ok_or(ExecError::Overflow("admitted_rows"))?;
            last_exit = exit_idx;

            let port_start =
                u32::try_from(seg.port_start).map_err(|_| ExecError::Overflow("port_start"))?;
            let port_end =
                u32::try_from(seg.port_end).map_err(|_| ExecError::Overflow("port_end"))?;
            exec_segments.push(ExecSegmentSpec {
                entry_ckpt: u32::try_from(entry_idx)
                    .map_err(|_| ExecError::Overflow("entry_ckpt"))?,
                exit_ckpt: u32::try_from(exit_idx).map_err(|_| ExecError::Overflow("exit_ckpt"))?,
                port_start,
                port_end,
                rec_span,
            });
        }

        let planned_rows_u32 =
            u32::try_from(admitted_rows).map_err(|_| ExecError::Overflow("admitted_rows"))?;
        let end_word_zero = checkpoints
            .get(last_exit)
            .ok_or(ExecError::Geometry("missing final exit checkpoint"))?
            .word_zero;
        let padding = if admitted_rows < cycles {
            let fact = CycleFacts::stall(bytecode, final_pc)
                .ok_or(ExecError::Geometry("no stall instruction at final_pc"))?;
            Some(program.build_padding(bytecode, &fact, end_word_zero)?)
        } else {
            None
        };

        Self::new(
            program,
            ExecChunkSpec {
                checkpoints,
                segments: exec_segments,
                tape: data.tape,
                tape_origin: data.tape_origin,
                ports,
                post_words: data.post_words,
                expected_records: packed.entries,
                planned_rows: planned_rows_u32,
                cycles: cycles_u32,
                max_segment_rows,
                padding,
            },
        )
    }

    /// Builds a validated [`ExecChunkInput`] directly from a scouted [`DevicePlannedChunk`],
    /// handling partial/split first and last fragments and short-chunk padding.
    pub fn from_device_planned(
        program: &ExecProgram,
        bytecode: &Bytecode,
        planned: &DevicePlannedChunk,
        cycles: usize,
    ) -> Result<Self, ExecError> {
        let frag_count = planned.fragment_count();
        if frag_count == 0 {
            return Err(ExecError::Geometry("planned chunk has no fragments"));
        }
        let admitted_rows = planned.admitted_rows();
        let cycles_u32 = u32::try_from(cycles).map_err(|_| ExecError::Overflow("cycles"))?;
        let planned_rows_u32 =
            u32::try_from(admitted_rows).map_err(|_| ExecError::Overflow("admitted_rows"))?;

        let fragments = tracing::info_span!("cuda.exec.pack.fragments", frag_count).entered();
        let mut checkpoints = Vec::with_capacity(frag_count + 1);
        let mut segments = Vec::with_capacity(frag_count);
        let mut record_slices = Vec::with_capacity(frag_count);
        let mut tape_slices = Vec::with_capacity(frag_count);
        let mut ports = Vec::with_capacity(planned.bulk_data().ports.len());
        let mut post_slices = Vec::with_capacity(planned.bulk_data().ports.len());
        let mut post_len = 0_usize;
        let mut tape_origin = 0_u64;
        let mut max_segment_rows = 1_u32;

        for idx in 0..frag_count {
            let item = planned
                .fragment(idx)
                .map_err(|_| ExecError::Geometry("invalid planned fragment"))?;
            record_slices.push(item.record_counts);
            let frag = item.fragment;
            let entry = ExecCheckpoint {
                registers: frag.entry.registers,
                pc: frag.entry.pc,
                row: frag.entry.row,
                tape_cursor: frag.entry.tape_cursor,
                word_zero: frag.entry.word_zero,
            };
            let exit = ExecCheckpoint {
                registers: frag.exit.registers,
                pc: frag.exit.pc,
                row: frag.exit.row,
                tape_cursor: frag.exit.tape_cursor,
                word_zero: frag.exit.word_zero,
            };
            if idx == 0 {
                tape_origin = entry.tape_cursor;
                checkpoints.push(entry);
            } else if checkpoints.last() != Some(&entry) {
                return Err(ExecError::Geometry("non-contiguous planned fragments"));
            }
            checkpoints.push(exit);

            let rows64 = exit
                .row
                .checked_sub(entry.row)
                .ok_or(ExecError::Geometry("fragment row underflow"))?;
            let rows32 = u32::try_from(rows64).map_err(|_| ExecError::Overflow("fragment rows"))?;
            max_segment_rows = max_segment_rows.max(rows32);

            let expected_tape = exit
                .tape_cursor
                .checked_sub(entry.tape_cursor)
                .ok_or(ExecError::Geometry("fragment tape cursor underflow"))?;
            if expected_tape != frag.tape.len() as u64 {
                return Err(ExecError::Geometry("fragment tape length mismatch"));
            }
            tape_slices.push(frag.tape);

            let port_start =
                u32::try_from(ports.len()).map_err(|_| ExecError::Overflow("port_start"))?;
            for port in frag.ports {
                let src_start = usize::try_from(port.post_start)
                    .map_err(|_| ExecError::Overflow("port post_start"))?;
                let src_count = usize::try_from(port.post_count)
                    .map_err(|_| ExecError::Overflow("port post_count"))?;
                let src_end = src_start
                    .checked_add(src_count)
                    .ok_or(ExecError::Overflow("port post_end"))?;
                let slice = frag
                    .post_words
                    .get(src_start..src_end)
                    .ok_or(ExecError::Geometry("fragment post_words out of bounds"))?;
                let rebased = post_len as u64;
                post_len = post_len
                    .checked_add(slice.len())
                    .ok_or(ExecError::Overflow("post_words_len"))?;
                post_slices.push(slice);
                ports.push(ExecPortRecord {
                    cycle: port.cycle,
                    post_start: rebased,
                    post_count: port.post_count,
                });
            }
            let port_end =
                u32::try_from(ports.len()).map_err(|_| ExecError::Overflow("port_end"))?;

            segments.push(ExecSegmentSpec {
                entry_ckpt: u32::try_from(idx).map_err(|_| ExecError::Overflow("entry_ckpt"))?,
                exit_ckpt: u32::try_from(idx + 1).map_err(|_| ExecError::Overflow("exit_ckpt"))?,
                port_start,
                port_end,
                rec_span: ExecRecordSpan::default(),
            });
        }
        drop(fragments);

        let totals = planned.record_counts();
        if totals.len() != program.domain_count as usize {
            return Err(ExecError::Geometry("fragment record domain count mismatch"));
        }
        let tape_len = usize::try_from(checkpoints[frag_count].tape_cursor - tape_origin)
            .map_err(|_| ExecError::Overflow("tape length"))?;
        let gather = tracing::info_span!(
            "cuda.exec.pack.gather",
            tape_len,
            post_len,
            domains = totals.len()
        )
        .entered();
        let (tape, (post_words, records)) = rayon::join(
            || tape::gather(&tape_slices, tape_len),
            || {
                rayon::join(
                    || tape::gather(&post_slices, post_len),
                    || {
                        let batches = record_slices
                            .par_chunks(256)
                            .map(|group| {
                                let mut out = PackedRecords::default();
                                for counts in group {
                                    out.push_counts(counts.iter().copied().map(Ok))?;
                                }
                                Ok::<_, ExecError>(out)
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        join_record_batches(batches, frag_count)
                    },
                )
            },
        );
        let tape = tape?;
        let post_words = post_words?;
        let records = records?;
        for (segment, span) in segments.iter_mut().zip(records.spans) {
            segment.rec_span = span;
        }
        drop(gather);

        let padding = if admitted_rows < cycles {
            let fact = planned
                .padding_fact(bytecode)
                .map_err(|_| ExecError::Geometry("failed to derive padding fact"))?;
            Some(program.build_padding(bytecode, &fact, planned.end_word_zero())?)
        } else {
            None
        };

        let _encode = tracing::info_span!("cuda.exec.pack.encode").entered();
        Self::from_partition(
            program,
            ExecChunkSpec {
                checkpoints,
                segments,
                tape,
                tape_origin,
                ports,
                post_words,
                expected_records: records.entries,
                planned_rows: planned_rows_u32,
                cycles: cycles_u32,
                max_segment_rows,
                padding,
            },
            Some(totals),
        )
    }
}

fn slice_u64(buf: &[u64], start: u64, len: u16) -> Result<&[u64], ExecError> {
    let start = usize::try_from(start).map_err(|_| ExecError::Overflow("port slice"))?;
    let end = start
        .checked_add(usize::from(len))
        .ok_or(ExecError::Overflow("port slice"))?;
    buf.get(start..end)
        .ok_or(ExecError::Geometry("port slice out of bounds"))
}

fn validate_port_header(call: &DevicePortCall) -> Result<PortCall, ExecError> {
    if call.pad != [0; 5] {
        return Err(ExecError::Geometry("nonzero DevicePortCall padding"));
    }
    let port_call = PortCall::from_advice_code(u32::from(call.advice_code))
        .ok_or(ExecError::Geometry("unknown port call advice_code"))?;
    let (mut n, mut pre, mut post, mut writers) = (0_u8, 0_usize, 0_usize, 0_u8);
    for p in port_call.ports() {
        n += 1;
        pre += p.words;
        if p.access.writes() {
            (writers, post) = (writers + 1, p.words);
        }
    }
    if writers != 1
        || call.port_count != n
        || usize::from(call.pre_len) != pre
        || usize::from(call.post_len) != post
    {
        return Err(ExecError::Geometry("port sidecar shape mismatch"));
    }
    if call
        .first_addr
        .get(usize::from(n)..)
        .is_some_and(|rest| rest.iter().any(|&a| a != 0))
    {
        return Err(ExecError::Geometry("nonzero unused port first_addr"));
    }
    Ok(port_call)
}

fn unpack_port_sidecars(
    raw: &[ExecSidecarPortRaw],
    tape: &[u64],
    post_words: &[u64],
) -> Result<(Vec<DevicePortCall>, Vec<u64>), ExecError> {
    if raw.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut pre_offs = Vec::with_capacity(raw.len());
    let mut total_pre = 0_usize;
    for e in raw {
        if e._pad != 0 {
            return Err(ExecError::Geometry("nonzero port sidecar padding"));
        }
        pre_offs.push(u32::try_from(total_pre).map_err(|_| ExecError::Overflow("port pre_off"))?);
        total_pre = total_pre
            .checked_add(usize::from(e.pre_len))
            .ok_or(ExecError::Overflow("port_pre_words"))?;
    }

    const UNPACK_CHUNK: usize = 4_096;
    let mut calls = vec![DevicePortCall::default(); raw.len()];
    let mut pre = vec![0_u64; total_pre];

    let num_chunks = raw.len().div_ceil(UNPACK_CHUNK);
    let mut pre_slices = Vec::with_capacity(num_chunks);
    let mut rest = pre.as_mut_slice();
    for chunk_idx in 0..num_chunks {
        let first = chunk_idx * UNPACK_CHUNK;
        let next = ((chunk_idx + 1) * UNPACK_CHUNK).min(raw.len());
        let start = pre_offs[first] as usize;
        let end = if next < raw.len() {
            pre_offs[next] as usize
        } else {
            total_pre
        };
        let (head, tail) = rest.split_at_mut(end - start);
        pre_slices.push((start, head));
        rest = tail;
    }

    raw.par_chunks(UNPACK_CHUNK)
        .zip(pre_offs.par_chunks(UNPACK_CHUNK))
        .zip(calls.par_chunks_mut(UNPACK_CHUNK))
        .zip(pre_slices.into_par_iter())
        .try_for_each(
            |(((raw_chunk, off_chunk), call_chunk), (base_pre, pre_out))| {
                for ((e, &pre_off), dst_call) in
                    raw_chunk.iter().zip(off_chunk).zip(call_chunk.iter_mut())
                {
                    let call = DevicePortCall {
                        first_addr: e.first_addr,
                        cycle: e.cycle,
                        pre_off,
                        post_start: e.post_start,
                        advice_code: e.advice_code,
                        pre_len: e.pre_len,
                        post_len: e.post_len,
                        port_count: e.port_count,
                        pad: [0; 5],
                    };
                    let _ = validate_port_header(&call)?;
                    let _ = slice_u64(post_words, u64::from(e.post_start), e.post_len)?;
                    let src = slice_u64(tape, e.tape_off, e.pre_len)?;
                    let local_start = (pre_off as usize) - base_pre;
                    pre_out[local_start..local_start + src.len()].copy_from_slice(src);
                    *dst_call = call;
                }
                Ok::<(), ExecError>(())
            },
        )?;
    Ok((calls, pre))
}

/// Reconstructs a full [`PortCycle`] (with writer `xor_deltas = pre ^ post`).
pub fn port_call_to_port_cycle(
    call: &DevicePortCall,
    pre_words: &[u64],
    post_words: &[u64],
) -> Result<PortCycle, ExecError> {
    let port_call = validate_port_header(call)?;
    let call_pre = slice_u64(pre_words, u64::from(call.pre_off), call.pre_len)?;
    let call_post = slice_u64(post_words, u64::from(call.post_start), call.post_len)?;
    let (mut ports, mut cur) = (Vec::with_capacity(usize::from(call.port_count)), 0_usize);
    for (idx, desc) in port_call.ports().enumerate() {
        let slice = call_pre
            .get(cur..cur + desc.words)
            .ok_or(ExecError::Geometry("port pre_words truncated"))?;
        let &first_address = call
            .first_addr
            .get(idx)
            .ok_or(ExecError::Geometry("port index out of bounds"))?;
        let xor_deltas = desc
            .access
            .writes()
            .then(|| slice.iter().zip(call_post).map(|(&a, &b)| a ^ b).collect());
        ports.push(PortWords {
            first_address,
            pre_words: slice.to_vec(),
            xor_deltas,
        });
        cur += desc.words;
    }
    Ok(PortCycle {
        cycle: call.cycle as usize,
        call: port_call,
        ports,
    })
}

fn finalize_selector_counts(
    mut counts: [u64; SELECTOR_ROWS],
    admitted_rows: u32,
    cycles: u32,
    padding_selector: u8,
) -> Result<DeviceSelectorCounts, ExecError> {
    if admitted_rows > cycles {
        return Err(ExecError::Geometry("admitted_rows exceeds cycles"));
    }
    let sum = counts.iter().try_fold(0_u64, |a, &c| {
        a.checked_add(c).ok_or(ExecError::Overflow("selector sum"))
    })?;
    if sum != u64::from(admitted_rows) {
        return Err(ExecError::Geometry("selector count sum mismatch"));
    }
    let pad = u64::from(cycles - admitted_rows);
    if pad != 0 {
        let slot = counts
            .get_mut(usize::from(padding_selector))
            .ok_or(ExecError::Geometry("padding selector out of bounds"))?;
        *slot = slot
            .checked_add(pad)
            .ok_or(ExecError::Overflow("padding selector count"))?;
    }
    Ok(DeviceSelectorCounts { counts })
}

/// Device pointers assembled into a checked 736-byte [`ExecArgs`].
struct ExecLaunchPointers {
    program: *const ExecInst,
    checkpoints: *const ExecCheckpoint,
    segments: *const ExecSegment,
    tape: *const u64,
    ports: *const ExecPortRecord,
    post_words: *const u64,
    expected_records: *const ExecRecordExpect,
    record_scratch: *mut u16,
    decoded_tape: *mut u64,
    fault: *mut ExecFault,
    stats: *mut ExecStats,
    words: [*mut u64; EXEC_WORDS],
    index: *mut u32,
    ram_trace: *mut u64,
    bits0: *mut u64,
    bits1: *mut u64,
    sidecar_m: *mut DeviceMOp,
    sidecar_port: *mut ExecSidecarPortRaw,
    sidecar_straddle: *mut DeviceStraddle,
    sidecar_binary: *mut DeviceBinaryOp,
    selector_counts: *mut u64,
}

fn record_scratch_stride(domain_count: u32) -> u32 {
    (domain_count + 7) & !7
}

/// Builds the checked 736-byte argument block for the arena launch.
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
        || (!chunk.tape.is_empty() && (ptrs.tape.is_null() || ptrs.decoded_tape.is_null()))
        || ptrs.record_scratch.is_null()
        || ptrs.fault.is_null()
        || ptrs.stats.is_null()
        || ptrs.index.is_null()
        || ptrs.ram_trace.is_null()
        || ptrs.bits0.is_null()
        || ptrs.selector_counts.is_null()
    {
        return Err(ExecError::Geometry("missing required device buffer"));
    }
    let sc = chunk.sidecar_counts;
    if (sc.m > 0 && ptrs.sidecar_m.is_null())
        || (sc.port > 0 && ptrs.sidecar_port.is_null())
        || (sc.straddle > 0 && ptrs.sidecar_straddle.is_null())
        || (sc.binary > 0 && ptrs.sidecar_binary.is_null())
    {
        return Err(ExecError::Geometry(
            "missing required sidecar device buffer",
        ));
    }
    for ptr in &ptrs.words[..6] {
        if ptr.is_null() {
            return Err(ExecError::Geometry("missing core word output buffer"));
        }
    }
    if program.zicclsm && (ptrs.words[6].is_null() || ptrs.words[7].is_null()) {
        return Err(ExecError::Geometry("missing Zicclsm delayed buffers"));
    }
    if program.two_sheets && ptrs.bits1.is_null() {
        return Err(ExecError::Geometry("missing second bit-sheet buffer"));
    }
    Ok(ExecArgs {
        program: ptrs.program,
        checkpoints: ptrs.checkpoints,
        segments: ptrs.segments,
        tape: ptrs.tape,
        ports: ptrs.ports,
        post_words: ptrs.post_words,
        expected_records: ptrs.expected_records,

        record_scratch: ptrs.record_scratch,
        decoded_tape: ptrs.decoded_tape,
        fault: ptrs.fault,
        stats: ptrs.stats,

        words: ptrs.words,
        reserved_words: [0; 2],
        index: ptrs.index,
        ram_trace: ptrs.ram_trace,
        bits0: ptrs.bits0,
        bits1: ptrs.bits1,
        sidecar_m: ptrs.sidecar_m,
        sidecar_port: ptrs.sidecar_port,
        sidecar_straddle: ptrs.sidecar_straddle,
        sidecar_binary: ptrs.sidecar_binary,
        selector_counts: ptrs.selector_counts,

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
        record_scratch_stride: record_scratch_stride(program.domain_count),
        sidecar_m_cap: sc.m,
        sidecar_port_cap: sc.port,
        sidecar_straddle_cap: sc.straddle,
        sidecar_binary_cap: sc.binary,
        packed_tape_words: u32::try_from(chunk.packed_tape.len())
            .map_err(|_| ExecError::Overflow("packed tape words"))?,

        reserved: [0; 6],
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

// The production and test arenas lease their own output tables. Both use the
// same validated arguments and enqueue the same sequence on the compute stream.
fn enqueue_segments<'a>(
    ctx: &ProofContext,
    leases: impl Iterator<Item = &'a RegionLease> + Clone,
    args: &ExecArgs,
) -> Result<(), ExecError> {
    ctx.launch_leases("bjg_execute_segments", leases, |stream| {
        // SAFETY: all pointers refer to live leased tables or committed rows
        // reserved by the caller for the duration of stream execution.
        unsafe { bjg_execute_segments((&raw const *args).cast(), stream) }
    })?;
    Ok(())
}

/// Arena-resident outputs produced by [`execute_planned_segments`].
pub(crate) struct ArenaExecOutput {
    pub words: Vec<DeviceTable<u64>>,
    pub index: DeviceTable<u32>,
    pub ram_trace: Option<RamTrace>,
    pub sidecars: DeviceSidecars,
    pub arena: ExecSidecarArena,
    pub constant_suffix: Option<ConstantSuffix>,
}

struct ScratchBump {
    cursor: usize,
    cap: usize,
}

impl ScratchBump {
    fn new(cap: usize) -> Self {
        Self { cursor: 0, cap }
    }

    fn alloc(&mut self, bytes: usize, label: &'static str) -> Result<usize, ExecError> {
        let start = (self.cursor + 255) & !255;
        let end = start.checked_add(bytes).ok_or(ExecError::Overflow(label))?;
        if end > self.cap {
            return Err(ExecError::Overflow(label));
        }
        self.cursor = end;
        Ok(start)
    }

    fn alloc_typed<T>(
        &mut self,
        count: usize,
        label: &'static str,
    ) -> Result<(usize, usize), ExecError> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or(ExecError::Overflow(label))?;
        if bytes == 0 {
            return Ok((0, 0));
        }
        let off = self.alloc(bytes, label)?;
        Ok((off, bytes))
    }
}

const _: () = assert!(align_of::<ExecInst>() == 16 && size_of::<ExecInst>() == 16);

/// # Safety
/// Every byte of a value, including any explicit padding, must be initialized.
/// Uploads only read the representation and never construct a value from bytes.
unsafe trait Upload: Copy {}

// SAFETY: integer scalars and arrays have no padding.
unsafe impl Upload for u32 {}
// SAFETY: u64 has no padding.
unsafe impl Upload for u64 {}
// SAFETY: the array has two contiguous u64 elements.
unsafe impl Upload for [u64; 2] {}
// SAFETY: 36 contiguous u64 words, checked by the size assertion.
unsafe impl Upload for ExecCheckpoint {}
// SAFETY: 14 contiguous u32 fields.
unsafe impl Upload for ExecSegment {}
// SAFETY: three contiguous u64 fields.
unsafe impl Upload for ExecPortRecord {}
// SAFETY: two contiguous u16 fields.
unsafe impl Upload for ExecRecordExpect {}

fn pod_bytes<T: Upload>(slice: &[T]) -> &[u8] {
    // SAFETY: Upload guarantees initialized bytes, borrowed for the life of the slice.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

/// Executes `chunk` directly into the proof arena's `committed rows`, `words`,
/// `index`, and `ram_trace` tables, using `layout.exec_scratch()` as temporary
/// staging and returning the decoded host sidecars.
pub(crate) fn execute_planned_segments(
    ctx: &ProofContext,
    layout: &ExpandLayout,
    ram_trace_id: Option<TableId<F128>>,
    claim: &ClaimedRows,
    total_rows: usize,
    program: &ExecProgram,
    chunk: &ExecChunkInput,
) -> Result<ArenaExecOutput, ExecError> {
    let _span = tracing::info_span!(
        "cuda.exec.segments",
        cycles = chunk.cycles,
        admitted_rows = chunk.admitted_rows,
        segments = chunk.segments.len()
    )
    .entered();
    if !chunk.matches_program(program) {
        return Err(ExecError::Geometry("chunk does not match program"));
    }
    let cycles = chunk.cycles as usize;
    if cycles != layout.cycles() {
        return Err(ExecError::Geometry("chunk cycles mismatch expand layout"));
    }
    let native_rows = cycles
        .checked_mul(if program.two_sheets { 2 } else { 1 })
        .ok_or(ExecError::Overflow("native_rows"))?;
    if !claim.belongs_to(ctx.whir_workspace())
        || claim.rows() != total_rows
        || total_rows < native_rows
    {
        return Err(ExecError::Geometry("committed rows claim mismatch"));
    }
    let rows_offset = whir::rows_offset(&ctx.device().plan, total_rows)
        .ok_or(ExecError::Geometry("committed rows offset mismatch"))?;
    let word_count = if program.zicclsm { 8 } else { 6 };
    if layout.words_ids().len() != word_count {
        return Err(ExecError::Geometry("expand word table count mismatch"));
    }

    // Reserve the transient ExecInst program table (live only during EXPAND).
    let prog_u64_len = program.instructions.len() * 2;
    // SAFETY: `ExecInst` is `#[repr(C)]`, 16 bytes, 8-byte aligned, with no padding.
    let prog_u64 = unsafe {
        std::slice::from_raw_parts(program.instructions.as_ptr().cast::<u64>(), prog_u64_len)
    };
    let prog_tbl = ctx.reserve(layout.exec_program(), prog_u64.len().max(1))?;

    // Reserve resident output tables (`words`, `index`, and optional `ram_trace`).
    let words: Vec<DeviceTable<u64>> = layout
        .words_ids()
        .iter()
        .map(|&id| ctx.reserve(id, cycles))
        .collect::<Result<_, _>>()?;
    let index = ctx.reserve(layout.index_id(), cycles)?;
    let ram_bits = program.layout.log_K_ram();
    let ram_trace_tbl = ram_trace_id
        .filter(|_| (1..=MAX_POINT_BITS).contains(&ram_bits) && cycles >= 2)
        .map(|id| ctx.reserve(id, cycles / 2))
        .transpose()?;

    // Sub-allocate inputs, scratch, and sidecars inside `layout.exec_scratch()`.
    let scratch_cap_words = layout.exec_scratch_words();
    let scratch = ctx.reserve(layout.exec_scratch(), scratch_cap_words)?;
    let scratch_bytes = scratch_cap_words
        .checked_mul(size_of::<u64>())
        .ok_or(ExecError::Overflow("exec_scratch bytes"))?;
    let mut bump = ScratchBump::new(scratch_bytes);

    let (ckpt_off, _) =
        bump.alloc_typed::<ExecCheckpoint>(chunk.checkpoints.len(), "checkpoints")?;
    let (seg_off, _) = bump.alloc_typed::<ExecSegment>(chunk.segments.len(), "segments")?;
    let (tape_off, tape_bytes) = bump.alloc_typed::<u64>(chunk.packed_tape.len(), "packed tape")?;
    let (ports_off, ports_bytes) =
        bump.alloc_typed::<ExecPortRecord>(chunk.ports.len(), "ports")?;
    let (post_off, post_bytes) = bump.alloc_typed::<u64>(chunk.post_words.len(), "post_words")?;
    let (exp_off, exp_bytes) =
        bump.alloc_typed::<ExecRecordExpect>(chunk.expected_records.len(), "expected_records")?;

    // Contiguous zero-initialized region: fault, stats, selector_counts, record_scratch.
    let scratch_stride = record_scratch_stride(program.domain_count);
    let rec_scratch_bytes = chunk
        .segments
        .len()
        .checked_mul(scratch_stride as usize)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or(ExecError::Overflow("record_scratch"))?
        .max(16);
    let fault_off = bump.alloc(size_of::<ExecFault>(), "fault")?;
    let stats_off = bump.alloc(size_of::<ExecStats>(), "stats")?;
    let sel_off = bump.alloc(size_of::<[u64; SELECTOR_ROWS]>(), "selector_counts")?;
    let rec_scratch_off = bump.alloc(rec_scratch_bytes, "record_scratch")?;
    let zero_end = bump.cursor;

    let (decoded_off, decoded_bytes) = bump.alloc_typed::<u64>(chunk.tape.len(), "decoded tape")?;
    let (fallback_ram_off, fallback_ram_bytes) = if ram_trace_tbl.is_none() {
        bump.alloc_typed::<u64>(cycles, "fallback_ram_trace")?
    } else {
        (0, 0)
    };

    let sc = chunk.sidecar_counts;
    let (m_off, m_bytes) = bump.alloc_typed::<DeviceMOp>(sc.m as usize, "sidecar_m")?;
    let (port_off, port_bytes) =
        bump.alloc_typed::<ExecSidecarPortRaw>(sc.port as usize, "sidecar_port")?;
    let (straddle_off, straddle_bytes) =
        bump.alloc_typed::<DeviceStraddle>(sc.straddle as usize, "sidecar_straddle")?;
    let (bin_off, bin_bytes) =
        bump.alloc_typed::<DeviceBinaryOp>(sc.binary as usize, "sidecar_binary")?;

    // Upload inputs and zero scratch.
    {
        let _upload = tracing::info_span!("cuda.exec.segments.upload").entered();
        if !prog_u64.is_empty() {
            ctx.write_host_at(&prog_tbl, 0, prog_u64)?;
        }
        ctx.write_host_bytes_at(&scratch, ckpt_off, pod_bytes(&chunk.checkpoints))?;
        ctx.write_host_bytes_at(&scratch, seg_off, pod_bytes(&chunk.segments))?;
        if tape_bytes != 0 {
            ctx.write_host_bytes_at(&scratch, tape_off, pod_bytes::<u64>(&chunk.packed_tape))?;
        }
        if ports_bytes != 0 {
            ctx.write_host_bytes_at(&scratch, ports_off, pod_bytes(&chunk.ports))?;
        }
        if post_bytes != 0 {
            ctx.write_host_bytes_at(&scratch, post_off, pod_bytes(&chunk.post_words))?;
        }
        if exp_bytes != 0 {
            ctx.write_host_bytes_at(&scratch, exp_off, pod_bytes(&chunk.expected_records))?;
        }
        ctx.zero_bytes_at(&scratch, fault_off, zero_end - fault_off)?;
    }

    let base_scratch = scratch.device_mut();
    let ptr_at = |off: usize, bytes: usize| -> Handle {
        if bytes == 0 {
            ptr::null_mut()
        } else {
            base_scratch.wrapping_byte_add(off)
        }
    };

    let mut word_ptrs = [ptr::null_mut(); EXEC_WORDS];
    for (dst, tbl) in word_ptrs.iter_mut().zip(&words) {
        *dst = tbl.device_mut().cast::<u64>();
    }
    let ram_trace_ptr = match &ram_trace_tbl {
        Some(tbl) => tbl.device_mut().cast::<u64>(),
        None => ptr_at(fallback_ram_off, fallback_ram_bytes).cast::<u64>(),
    };
    let rows_start =
        usize::try_from(rows_offset).map_err(|_| ExecError::Overflow("rows_offset"))?;
    let bits0 = ctx
        .device()
        .arena
        .wrapping_byte_add(rows_start)
        .cast::<u64>();
    let bits1 = if program.two_sheets {
        bits0.wrapping_byte_add(
            cycles
                .checked_mul(size_of::<BitsRow>())
                .ok_or(ExecError::Overflow("bits1 offset"))?,
        )
    } else {
        ptr::null_mut()
    };

    let ptrs = ExecLaunchPointers {
        program: prog_tbl.device().cast::<ExecInst>(),
        checkpoints: base_scratch
            .wrapping_byte_add(ckpt_off)
            .cast::<ExecCheckpoint>(),
        segments: base_scratch
            .wrapping_byte_add(seg_off)
            .cast::<ExecSegment>(),
        tape: ptr_at(tape_off, tape_bytes).cast::<u64>(),
        ports: ptr_at(ports_off, ports_bytes).cast::<ExecPortRecord>(),
        post_words: ptr_at(post_off, post_bytes).cast::<u64>(),
        expected_records: ptr_at(exp_off, exp_bytes).cast::<ExecRecordExpect>(),
        record_scratch: base_scratch
            .wrapping_byte_add(rec_scratch_off)
            .cast::<u16>(),
        decoded_tape: ptr_at(decoded_off, decoded_bytes).cast::<u64>(),
        fault: base_scratch
            .wrapping_byte_add(fault_off)
            .cast::<ExecFault>(),
        stats: base_scratch
            .wrapping_byte_add(stats_off)
            .cast::<ExecStats>(),
        words: word_ptrs,
        index: index.device_mut().cast::<u32>(),
        ram_trace: ram_trace_ptr,
        bits0,
        bits1,
        sidecar_m: ptr_at(m_off, m_bytes).cast::<DeviceMOp>(),
        sidecar_port: ptr_at(port_off, port_bytes).cast::<ExecSidecarPortRaw>(),
        sidecar_straddle: ptr_at(straddle_off, straddle_bytes).cast::<DeviceStraddle>(),
        sidecar_binary: ptr_at(bin_off, bin_bytes).cast::<DeviceBinaryOp>(),
        selector_counts: base_scratch.wrapping_byte_add(sel_off).cast::<u64>(),
    };
    let args = build_exec_args(program, chunk, &ptrs)?;

    {
        let _run = tracing::info_span!("cuda.exec.segments.kernel").entered();
        let leases = iter::once(&prog_tbl.lease)
            .chain(iter::once(&scratch.lease))
            .chain(words.iter().map(|tbl| &tbl.lease))
            .chain(iter::once(&index.lease))
            .chain(ram_trace_tbl.as_ref().map(|tbl| &tbl.lease));
        enqueue_segments(ctx, leases, &args)?;
    }

    let sidecars = tracing::info_span!("cuda.exec.admission")
        .in_scope(|| admission::records(&scratch, &args, chunk))?;
    let arena = ExecSidecarArena {
        crossing_calls: Default::default(),
        crossing_words: Default::default(),
        crossing_cycles: Default::default(),
        integer_cycles: None,
        history: None,
        scratch,
        mul: m_off,
        straddles: straddle_off,
        m_count: sc.m,
        straddle_count: sc.straddle,
        crossing_counts: chunk.crossing_counts,
        end: bump.cursor.next_multiple_of(256),
        ports: port_off,
        decoded: decoded_off,
        post: post_off,
        count: sc.port,
        bigint_calls: chunk.bigint_counts.iter().sum(),
        bigint_words: BigintFlavour::all()
            .map(|flavour| {
                let width = PortCall::Bigint(flavour)
                    .ports()
                    .map(|p| p.words)
                    .sum::<usize>();
                width * chunk.bigint_counts[usize::from(flavour.index())] as usize
            })
            .sum(),
        tape_words: args.tape_len,
        post_words: args.post_words_len,
        cycles: args.cycles,
        lowest: args.lowest_address,
        ram_words: args.ram_address_limit / WORD_BYTES,
    };
    drop(prog_tbl);

    let constant_suffix = if chunk.admitted_rows < chunk.cycles {
        let start = (chunk.admitted_rows as usize + 2)
            .max(4)
            .next_power_of_two();
        (start < cycles).then_some(ConstantSuffix {
            start,
            index: chunk.padding.bytecode_index,
            words: chunk.padding.words,
        })
    } else {
        None
    };

    let ram_trace =
        ram_trace_tbl.map(|tbl| RamTrace::from_expansion(tbl, ram_bits, cycles.ilog2() as usize));

    Ok(ArenaExecOutput {
        words,
        index,
        ram_trace,
        sidecars,
        arena,
        constant_suffix,
    })
}
