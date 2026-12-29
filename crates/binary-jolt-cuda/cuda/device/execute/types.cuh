// Shared POD types and constants for single-pass device segment execution.

#pragma once

#include <cstdint>

namespace bjc::exec {

constexpr uint32_t kNoRecordDomain = 0xffu;
constexpr uint32_t kMaxAddressChunks = 12u;
constexpr uint32_t kStraddleKindSlots = 12u;
constexpr uint32_t kWords = 8u;
constexpr uint32_t kSelectorRows = 64u;
constexpr uint32_t kMaxCycles = 1u << 31;
constexpr uint8_t kBinaryKindCarryless = 0u;
constexpr uint8_t kBinaryKindGf = 1u;

// ExecInst::flags bits.
constexpr uint8_t kInstFlagStore = 1u << 0;
constexpr uint8_t kInstFlagSelfJumpContinues = 1u << 2;

// Dense opcodes covering every lowered RV64I, Zicclsm, RV64M, Zbc, Xgf128, and
// port-call row in `Bytecode::decoded_rows()`.
enum ExecOp : uint8_t {
  kOpInvalid = 0,
  kOpNoop,
  kOpAdd,
  kOpSub,
  kOpAddw,
  kOpSubw,
  kOpAnd,
  kOpOr,
  kOpXor,
  kOpSlt,
  kOpSltu,
  kOpSll,
  kOpSrl,
  kOpSra,
  kOpSllw,
  kOpSrlw,
  kOpSraw,
  kOpAuipc,
  kOpBeq,
  kOpBne,
  kOpBlt,
  kOpBge,
  kOpBltu,
  kOpBgeu,
  kOpJal,
  kOpJalr,
  kOpLb,
  kOpLh,
  kOpLw,
  kOpLd,
  kOpLbu,
  kOpLhu,
  kOpLwu,
  kOpLoad1X0,
  kOpLoad2X0,
  kOpLoad4X0,
  kOpLoad8X0,
  kOpSb,
  kOpSh,
  kOpSw,
  kOpSd,
  kOpMulM,
  kOpClmul,
  kOpGf128,
  kOpPortCall,
  kOpHalt,
  kOpUnsupported,
};

enum ExecFaultCode : uint32_t {
  kFaultNone = 0,
  kFaultGeometry = 1,
  kFaultPcOutsideProgram = 2,
  kFaultInvalidInstruction = 3,
  kFaultEndedWithoutHalt = 4,
  kFaultTapeExhausted = 5,
  kFaultAddressOutsideRam = 6,
  kFaultUnalignedAccess = 7,
  kFaultRamWordIndexMismatch = 8,
  kFaultOutOfBounds = 9,
  kFaultPortOutput = 10,
  kFaultExitMismatch = 11,
  kFaultRecordCountMismatch = 12,
  kFaultBinaryRegisterPair = 13,
  kFaultSidecarOverflow = 14,
};

// Compact 16-byte instruction entry indexed by `(pc - pc_base) >> 2`.
struct alignas(16) ExecInst {
  uint64_t imm;
  uint8_t op;
  uint8_t rs1;
  uint8_t rs2;
  uint8_t rd;
  uint8_t selector;
  uint8_t aux;
  uint8_t record_domain;
  uint8_t flags;
};
static_assert(sizeof(ExecInst) == 16);

// Exact layout of `binary_jolt_tracer::segment::Checkpoint`.
struct ExecCheckpoint {
  uint64_t registers[32];
  uint64_t pc;
  uint64_t row;
  uint64_t tape_cursor;
  uint64_t word_zero;
};
static_assert(sizeof(ExecCheckpoint) == 288);

// Exact layout of `binary_jolt_tracer::segment::PortRecord`.
struct ExecPortRecord {
  uint64_t cycle;
  uint64_t post_start;
  uint64_t post_count;
};
static_assert(sizeof(ExecPortRecord) == 24);

// One sparse expected `(domain, count)` entry for per-segment record checking.
struct ExecRecordExpect {
  uint16_t domain;
  uint16_t count;
};
static_assert(sizeof(ExecRecordExpect) == 4);

// Per-segment descriptor indexing checkpoints, ports, output rows, CSR expected
// record counts, and disjoint non-atomic sidecar write ranges.
struct ExecSegment {
  uint32_t entry_ckpt;
  uint32_t exit_ckpt;
  uint32_t output_offset;
  uint32_t port_start;
  uint32_t port_end;
  uint32_t rec_start;
  uint32_t rec_end;
  uint32_t rec_total;
  uint32_t m_start;
  uint32_t m_end;
  uint32_t straddle_start;
  uint32_t straddle_end;
  uint32_t binary_start;
  uint32_t binary_end;
};
static_assert(sizeof(ExecSegment) == 56);

// Compact sidecar records matching the prover's `Device*` contract.
struct DeviceMOp {
  uint64_t advice;
  uint32_t cycle;
  uint32_t bc_idx;
  uint8_t opcode;
  uint8_t _pad[7];
};
static_assert(sizeof(DeviceMOp) == 24);

// Device-internal port record carrying `tape_off` into `chunk.tape`; host packs
// `pre_words` from `chunk.tape` into `DevicePortCall`.
struct ExecSidecarPortRaw {
  uint64_t first_addr[3];
  uint64_t tape_off;
  uint32_t cycle;
  uint32_t post_start;
  uint16_t advice_code;
  uint16_t pre_len;
  uint16_t post_len;
  uint8_t port_count;
  uint8_t _pad;
};
static_assert(sizeof(ExecSidecarPortRaw) == 48);

struct DeviceStraddle {
  uint64_t ram_index;
  uint64_t rd_pre;
  uint64_t inc;
  uint64_t pre[2];
  uint64_t delta[2];
  uint32_t cycle;
  uint8_t kind_code;
  uint8_t offset;
  uint8_t _pad[2];
};
static_assert(sizeof(DeviceStraddle) == 64);

struct DeviceBinaryOp {
  uint64_t rs1;
  uint64_t rs2;
  uint64_t rd_pre;
  uint64_t inc;
  uint64_t rs1_hi;
  uint64_t rs2_hi;
  uint64_t rd_hi_pre;
  uint64_t rd_hi_post;
  uint32_t cycle;
  uint8_t kind;
  uint8_t flavour;
  uint8_t _pad[2];
};
static_assert(sizeof(DeviceBinaryOp) == 72);

// One RA indicator chunk used when writing `BitsRow` directly from the kernel.
struct ExecBitChunk {
  uint16_t col_start;
  uint8_t src_shift;
  uint8_t mask;
};
static_assert(sizeof(ExecBitChunk) == 4);

// Cross-segment boundary tuple written by each segment when Zicclsm delayed
// words (`words[6]`, `words[7]`) are requested.
struct ExecBoundary {
  uint64_t last_addr;
  uint64_t last_ft1;
  uint64_t last_ft2;
  uint32_t row_count;
  uint32_t pad;
};
static_assert(sizeof(ExecBoundary) == 32);

// Sticky device fault latched on the first failing check.
struct ExecFault {
  uint32_t code;
  uint32_t segment;
  uint64_t row;
  uint64_t pc;
};
static_assert(sizeof(ExecFault) == 24);

// Per-chunk completion counters written by the device kernel.
struct ExecStats {
  uint64_t covered_segments;
  uint64_t covered_rows;
};
static_assert(sizeof(ExecStats) == 16);

// Constant tail row used when `admitted_rows < cycles`.
struct ExecPadding {
  uint64_t words[kWords];
  uint64_t digit_lo;
  uint64_t digit_hi;
  uint64_t bits0[4];
  uint64_t bits1[4];
  uint64_t ram_trace;
  uint32_t bytecode_index;
  uint32_t enabled;
};
static_assert(sizeof(ExecPadding) == 160);

struct ExecArgs {
  // Inputs
  const ExecInst* program;
  const ExecCheckpoint* checkpoints;
  const ExecSegment* segments;
  const uint64_t* tape;
  const ExecPortRecord* ports;
  const uint64_t* post_words;
  const ExecRecordExpect* expected_records;

  // Scratch and status
  uint16_t* record_scratch;
  ExecBoundary* boundaries;
  ExecFault* fault;
  ExecStats* stats;

  // Digits are optional. Words 6 and 7 require Zicclsm, bits1 a second sheet.
  // Sparse arrays may be null only when the corresponding capacity is zero.
  // The caller clears the 64 selector counters before each execution.
  uint64_t* words[kWords];
  uint64_t* digits_lo;
  uint64_t* digits_hi;
  uint32_t* index;
  uint64_t* ram_trace;
  uint64_t* bits0;
  uint64_t* bits1;
  DeviceMOp* sidecar_m;
  ExecSidecarPortRaw* sidecar_port;
  DeviceStraddle* sidecar_straddle;
  DeviceBinaryOp* sidecar_binary;
  uint64_t* selector_counts;

  // Program and chunk scalar parameters
  uint64_t pc_base;
  uint64_t program_extent;
  uint64_t lowest_address;
  uint64_t ram_address_limit;
  uint64_t word_zero_address;
  uint64_t tape_origin;
  uint64_t tape_len;
  uint64_t post_words_len;
  uint64_t clmad_zero;

  uint32_t checkpoint_count;
  uint32_t segment_count;
  uint32_t total_ports;
  uint32_t expected_records_len;
  uint32_t admitted_rows;
  uint32_t cycles;
  uint32_t max_segment_rows;
  uint32_t domain_count;
  uint32_t record_scratch_stride;
  uint32_t sidecar_m_cap;
  uint32_t sidecar_port_cap;
  uint32_t sidecar_straddle_cap;
  uint32_t sidecar_binary_cap;
  uint32_t reserved0;

  // Digit packing shifts (matching `DigitFields`)
  uint8_t ram_shift;
  uint8_t pos_shift;
  uint8_t keys_differ_shift;
  uint8_t should_branch_shift;
  uint8_t jalr_low_bit_shift;
  uint8_t variant_shift;

  uint8_t zicclsm;
  uint8_t two_sheets;
  uint8_t bc_chunk_count;
  uint8_t ram_chunk_count;
  uint8_t pad0[6];

  ExecBitChunk bc_chunks[kMaxAddressChunks];
  ExecBitChunk ram_chunks[kMaxAddressChunks];
  uint8_t straddle_domains[kStraddleKindSlots][8];

  ExecPadding padding;
};

static_assert(sizeof(ExecArgs) == 736);

}  // namespace bjc::exec
