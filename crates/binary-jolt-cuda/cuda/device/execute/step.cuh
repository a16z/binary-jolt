// Single-step device replay, wide sidecar writers, and warp-level segment helpers.

#pragma once

#include <cstddef>
#include <cstdint>

#define BITZ_M_FN __device__ __forceinline__
#include "device_trace_m_generated.cuh"
#undef BITZ_M_FN

#include "f128.cuh"
#include "types.cuh"

namespace bjc::exec {

constexpr unsigned kWarpThreads = 32u;
constexpr unsigned kFullMask = 0xffffffffu;

static_assert(offsetof(DeviceMOp, advice) == 0 && offsetof(DeviceMOp, cycle) == 8 &&
              offsetof(DeviceMOp, bc_idx) == 12 && offsetof(DeviceMOp, opcode) == 16 &&
              sizeof(DeviceMOp) == 24);
static_assert(offsetof(DeviceStraddle, ram_index) == 0 && offsetof(DeviceStraddle, rd_pre) == 8 &&
              offsetof(DeviceStraddle, inc) == 16 && offsetof(DeviceStraddle, pre) == 24 &&
              offsetof(DeviceStraddle, delta) == 40 && offsetof(DeviceStraddle, cycle) == 56 &&
              offsetof(DeviceStraddle, kind_code) == 60 && offsetof(DeviceStraddle, offset) == 61 &&
              sizeof(DeviceStraddle) == 64);
static_assert(offsetof(ExecSidecarPortRaw, first_addr) == 0 &&
              offsetof(ExecSidecarPortRaw, tape_off) == 24 &&
              offsetof(ExecSidecarPortRaw, cycle) == 32 &&
              offsetof(ExecSidecarPortRaw, post_start) == 36 &&
              offsetof(ExecSidecarPortRaw, advice_code) == 40 &&
              offsetof(ExecSidecarPortRaw, pre_len) == 42 &&
              offsetof(ExecSidecarPortRaw, post_len) == 44 &&
              offsetof(ExecSidecarPortRaw, port_count) == 46 && sizeof(ExecSidecarPortRaw) == 48);
static_assert(offsetof(DeviceBinaryOp, rs1) == 0 && offsetof(DeviceBinaryOp, rd_hi_post) == 56 &&
              offsetof(DeviceBinaryOp, cycle) == 64 && offsetof(DeviceBinaryOp, kind) == 68 &&
              offsetof(DeviceBinaryOp, flavour) == 69 && sizeof(DeviceBinaryOp) == 72);

// StorePolicy: 0 = streaming evict-first (`__stcs`), 1 = normal write-back (`.wb`).
template <int StorePolicy>
__device__ __forceinline__ void st_u64(uint64_t* p, uint64_t v) {
  if constexpr (StorePolicy == 0) {
    __stcs(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
  } else {
    *p = v;
  }
}

template <int StorePolicy>
__device__ __forceinline__ void st_u32(uint32_t* p, uint32_t v) {
  if constexpr (StorePolicy == 0) {
    __stcs(reinterpret_cast<unsigned int*>(p), static_cast<unsigned int>(v));
  } else {
    *p = v;
  }
}

template <int StorePolicy>
__device__ __forceinline__ void st_u2_u32(uint32_t* p, uint32_t a, uint32_t b) {
  if constexpr (StorePolicy == 0) {
    __stcs(reinterpret_cast<uint2*>(p), make_uint2(a, b));
  } else {
    *reinterpret_cast<uint2*>(p) = make_uint2(a, b);
  }
}

template <int StorePolicy>
__device__ __forceinline__ void st_u4_u64(uint64_t* p, uint64_t a, uint64_t b) {
  if constexpr (StorePolicy == 0) {
    __stcs(reinterpret_cast<uint4*>(p),
           make_uint4(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32),
                      static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32)));
  } else {
    *reinterpret_cast<ulonglong2*>(p) = make_ulonglong2(a, b);
  }
}

__device__ __forceinline__ void store_sidecar_m_wide(DeviceMOp* dst, uint64_t advice,
                                                     uint32_t cycle, uint32_t bc_idx,
                                                     uint8_t opcode) {
  uint64_t* p = reinterpret_cast<uint64_t*>(dst);
  p[0] = advice;
  p[1] = static_cast<uint64_t>(cycle) | (static_cast<uint64_t>(bc_idx) << 32);
  p[2] = static_cast<uint64_t>(opcode);
}

__device__ __forceinline__ void store_sidecar_straddle_wide(DeviceStraddle* dst, uint64_t ram_index,
                                                            uint64_t rd_pre, uint64_t inc,
                                                            uint64_t pre0, uint64_t pre1,
                                                            uint64_t d0, uint64_t d1,
                                                            uint32_t cycle, uint8_t kind_code,
                                                            uint8_t offset) {
  const uint64_t w7 = static_cast<uint64_t>(cycle) | (static_cast<uint64_t>(kind_code) << 32) |
                      (static_cast<uint64_t>(offset) << 40);
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    ulonglong2* p = reinterpret_cast<ulonglong2*>(dst);
    p[0] = make_ulonglong2(ram_index, rd_pre);
    p[1] = make_ulonglong2(inc, pre0);
    p[2] = make_ulonglong2(pre1, d0);
    p[3] = make_ulonglong2(d1, w7);
  } else {
    uint64_t* p = reinterpret_cast<uint64_t*>(dst);
    p[0] = ram_index;
    p[1] = rd_pre;
    p[2] = inc;
    p[3] = pre0;
    p[4] = pre1;
    p[5] = d0;
    p[6] = d1;
    p[7] = w7;
  }
}

__device__ __forceinline__ void store_sidecar_port_wide(ExecSidecarPortRaw* dst, uint64_t addr0,
                                                        uint64_t addr1, uint64_t addr2,
                                                        uint64_t tape_off, uint32_t cycle,
                                                        uint32_t post_start, uint16_t advice_code,
                                                        uint16_t pre_len, uint16_t post_len,
                                                        uint8_t port_count) {
  const uint64_t w4 = static_cast<uint64_t>(cycle) | (static_cast<uint64_t>(post_start) << 32);
  const uint64_t w5 = static_cast<uint64_t>(advice_code) | (static_cast<uint64_t>(pre_len) << 16) |
                      (static_cast<uint64_t>(post_len) << 32) |
                      (static_cast<uint64_t>(port_count) << 48);
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    ulonglong2* p = reinterpret_cast<ulonglong2*>(dst);
    p[0] = make_ulonglong2(addr0, addr1);
    p[1] = make_ulonglong2(addr2, tape_off);
    p[2] = make_ulonglong2(w4, w5);
  } else {
    uint64_t* p = reinterpret_cast<uint64_t*>(dst);
    p[0] = addr0;
    p[1] = addr1;
    p[2] = addr2;
    p[3] = tape_off;
    p[4] = w4;
    p[5] = w5;
  }
}

__device__ __forceinline__ void store_sidecar_binary_wide(DeviceBinaryOp* dst, uint64_t rs1,
                                                          uint64_t rs2, uint64_t rd_pre,
                                                          uint64_t inc, uint64_t rs1_hi,
                                                          uint64_t rs2_hi, uint64_t rd_hi_pre,
                                                          uint64_t rd_hi_post, uint32_t cycle,
                                                          uint8_t kind, uint8_t flavour) {
  uint64_t* p = reinterpret_cast<uint64_t*>(dst);
  p[0] = rs1;
  p[1] = rs2;
  p[2] = rd_pre;
  p[3] = inc;
  p[4] = rs1_hi;
  p[5] = rs2_hi;
  p[6] = rd_hi_pre;
  p[7] = rd_hi_post;
  p[8] = static_cast<uint64_t>(cycle) | (static_cast<uint64_t>(kind) << 32) |
         (static_cast<uint64_t>(flavour) << 40);
}

// Checks port register alignment/bounds and extracts `(writer_base, writer_words, total_tape_words)`
// and per-port base addresses for the four ISA port shapes without local-memory array indexing.
template <typename RegFile>
__device__ __forceinline__ bool resolve_port_call(uint8_t id, const RegFile& regs,
                                                  uint64_t& addr0, uint64_t& addr1,
                                                  uint64_t& addr2, uint8_t& port_count,
                                                  uint64_t& writer_base, uint32_t& writer_words,
                                                  uint32_t& total_tape_words) {
  auto check = [](uint64_t base, uint32_t words) -> bool {
    const uint64_t last_off = static_cast<uint64_t>(words - 1u) * 8ull;
    return (base & 7ull) == 0 && base <= UINT64_MAX - last_off;
  };
  addr0 = addr1 = addr2 = 0;
  switch (id) {
    case 0: {
      const uint64_t b0 = regs.get(10);
      if (!check(b0, 25)) return false;
      addr0 = b0;
      port_count = 1u;
      writer_base = b0;
      writer_words = 25;
      total_tape_words = 25;
      return true;
    }
    case 1: {
      const uint64_t b0 = regs.get(10);
      const uint64_t b1 = regs.get(11);
      if (!check(b0, 25) || !check(b1, 17)) return false;
      addr0 = b0;
      addr1 = b1;
      port_count = 2u;
      writer_base = b0;
      writer_words = 25;
      total_tape_words = 42;
      return true;
    }
    case 2: {
      const uint64_t b0 = regs.get(10);
      const uint64_t b1 = regs.get(11);
      const uint64_t b2 = regs.get(12);
      if (!check(b0, 4) || !check(b1, 4) || !check(b2, 4)) return false;
      addr0 = b0;
      addr1 = b1;
      addr2 = b2;
      port_count = 3u;
      writer_base = b2;
      writer_words = 4;
      total_tape_words = 12;
      return true;
    }
    case 3: {
      const uint64_t b0 = regs.get(10);
      const uint64_t b1 = regs.get(11);
      if (!check(b0, 4) || !check(b1, 4)) return false;
      addr0 = b0;
      addr1 = b1;
      port_count = 2u;
      writer_base = b1;
      writer_words = 4;
      total_tape_words = 8;
      return true;
    }
    default:
      return false;
  }
}

__device__ __forceinline__ uint32_t clz64(uint64_t x) {
  return static_cast<uint32_t>(__clzll(static_cast<long long>(x)));
}

__device__ __forceinline__ ExecInst load_inst(const ExecInst* program, uint64_t slot) {
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(program + slot));
  ExecInst inst;
  inst.imm = static_cast<uint64_t>(raw.x) | (static_cast<uint64_t>(raw.y) << 32);
  inst.op = static_cast<uint8_t>(raw.z & 0xffu);
  inst.rs1 = static_cast<uint8_t>((raw.z >> 8) & 0xffu);
  inst.rs2 = static_cast<uint8_t>((raw.z >> 16) & 0xffu);
  inst.rd = static_cast<uint8_t>((raw.z >> 24) & 0xffu);
  inst.selector = static_cast<uint8_t>(raw.w & 0xffu);
  inst.aux = static_cast<uint8_t>((raw.w >> 8) & 0xffu);
  inst.record_domain = static_cast<uint8_t>((raw.w >> 16) & 0xffu);
  inst.flags = static_cast<uint8_t>((raw.w >> 24) & 0xffu);
  return inst;
}

__device__ __forceinline__ uint64_t load_u64_ro(const uint64_t* ptr, uint64_t idx) {
  return __ldg(ptr + idx);
}

__device__ __forceinline__ void or_shift128(uint64_t& lo, uint64_t& hi, uint64_t val,
                                            uint8_t shift) {
  if (val == 0) return;
  if (shift == 0) {
    lo |= val;
  } else if (shift < 64) {
    lo |= val << shift;
    hi |= val >> (64 - shift);
  } else {
    hi |= val << (shift - 64);
  }
}

template <bool TwoSheets>
__device__ __forceinline__ void apply_bit_chunks(const ExecBitChunk* chunks, uint8_t count,
                                                 uint64_t index, uint64_t& b0_1, uint64_t& b0_2,
                                                 uint64_t& b0_3, uint64_t& b1_0, uint64_t& b1_1,
                                                 uint64_t& b1_2, uint64_t& b1_3) {
#pragma unroll
  for (uint8_t i = 0; i < kMaxAddressChunks; ++i) {
    if (i >= count) break;
    const ExecBitChunk c = chunks[i];
    const uint32_t d =
        static_cast<uint32_t>(index >> c.src_shift) & static_cast<uint32_t>(c.mask);
    const uint32_t col = static_cast<uint32_t>(c.col_start) + d - 1u;
    const uint64_t bit = (d != 0u) ? (1ull << (col & 63u)) : 0ull;
    // Address chunks start at column >= 81, so sheet-0 word 0 (Inc) is never targeted.
    const uint32_t w = col >> 6;
    b0_1 |= (w == 1u) ? bit : 0ull;
    b0_2 |= (w == 2u) ? bit : 0ull;
    b0_3 |= (w == 3u) ? bit : 0ull;
    if constexpr (TwoSheets) {
      b1_0 |= (w == 4u) ? bit : 0ull;
      b1_1 |= (w == 5u) ? bit : 0ull;
      b1_2 |= (w == 6u) ? bit : 0ull;
      b1_3 |= (w == 7u) ? bit : 0ull;
    }
  }
}

__device__ __forceinline__ uint64_t pack_digits_lo_only(const ExecArgs& a, uint32_t bc,
                                                        uint64_t ram, uint16_t meta) {
  const uint32_t pos = meta & 63u;
  const uint32_t kd = (meta >> 6) & 1u;
  const uint32_t sb = (meta >> 7) & 1u;
  const uint32_t jlb = (meta >> 8) & 1u;
  const uint32_t sel = (meta >> 10) & 63u;
  return static_cast<uint64_t>(bc) | (ram << a.ram_shift) |
         (static_cast<uint64_t>(pos) << a.pos_shift) |
         (static_cast<uint64_t>(kd) << a.keys_differ_shift) |
         (static_cast<uint64_t>(sb) << a.should_branch_shift) |
         (static_cast<uint64_t>(jlb) << a.jalr_low_bit_shift) |
         (static_cast<uint64_t>(sel) << a.variant_shift);
}

__device__ __forceinline__ void pack_digits_wide(const ExecArgs& a, uint32_t bc, uint64_t ram,
                                                 uint16_t meta, uint64_t& d_lo, uint64_t& d_hi) {
  const uint32_t pos = meta & 63u;
  const uint32_t kd = (meta >> 6) & 1u;
  const uint32_t sb = (meta >> 7) & 1u;
  const uint32_t jlb = (meta >> 8) & 1u;
  const uint32_t sel = (meta >> 10) & 63u;
  d_lo = bc;
  d_hi = 0;
  or_shift128(d_lo, d_hi, ram, a.ram_shift);
  or_shift128(d_lo, d_hi, pos, a.pos_shift);
  or_shift128(d_lo, d_hi, kd, a.keys_differ_shift);
  or_shift128(d_lo, d_hi, sb, a.should_branch_shift);
  or_shift128(d_lo, d_hi, jlb, a.jalr_low_bit_shift);
  or_shift128(d_lo, d_hi, sel, a.variant_shift);
}

struct WarpRegFile {
  uint64_t (&table)[31][kWarpThreads];
  unsigned tid;

  __device__ __forceinline__ uint64_t get(uint32_t reg) const { return table[reg - 1u][tid]; }
  __device__ __forceinline__ void set(uint32_t reg, uint64_t val) { table[reg - 1u][tid] = val; }
};

struct StepRow {
  uint64_t rs1;
  uint64_t rs2;
  uint64_t rd_pre;
  uint64_t ram_read;
  uint64_t next_pc;
  uint64_t inc;
  uint64_t fall_through;
  uint32_t bc_index;
  uint32_t ram_index;
  uint16_t meta;  // pos:6 | kd:1 | sb:1 | jlb:1 | is_store:1 | sel:6
};

struct SidecarCursors {
  uint32_t m_cur;
  uint32_t straddle_cur;
  uint32_t binary_cur;
};

struct WarpSegState {
  ExecSegment seg;
  uint64_t entry_row;
  uint64_t exit_row;
  uint64_t exit_pc;
  uint64_t exit_word_zero;
  uint64_t tape_end;
  uint64_t pc;
  uint64_t tape_cursor;
  uint64_t word_zero;
  uint32_t rows;
  uint32_t out_base;
  uint32_t port_cursor;
  SidecarCursors sc;
  uint32_t rec_total;
  uint16_t* rec_counts;
  bool faulted;
  uint32_t fault_code;
  uint64_t fault_row;
  uint64_t fault_pc;
};

__device__ __forceinline__ void latch_fault(ExecFault* fault, uint32_t code, uint32_t segment,
                                            uint64_t row, uint64_t pc) {
  if (fault == nullptr) return;
  if (atomicCAS(&fault->code, 0u, code) == 0u) {
    fault->segment = segment;
    fault->row = row;
    fault->pc = pc;
  }
}

template <typename RegFile>
__device__ __forceinline__ uint32_t exec_one_step(const ExecArgs& a, const ExecSegment& seg,
                                                  RegFile& regs, uint16_t* rec_counts,
                                                  uint64_t abs_row, uint64_t row_idx, uint64_t& pc,
                                                  uint64_t& tape_cursor, uint64_t tape_end,
                                                  uint64_t& word_zero, uint32_t& port_cursor,
                                                  SidecarCursors& sc, uint32_t& rec_total,
                                                  bool zicclsm, StepRow& row_out) {
  const uint64_t pc_off = pc - a.pc_base;
  if (pc < a.pc_base || (pc_off & 3ull) != 0) return kFaultPcOutsideProgram;
  const uint64_t bc_index64 = pc_off >> 2;
  if (bc_index64 >= a.program_extent) return kFaultPcOutsideProgram;

  const ExecInst inst = load_inst(a.program, bc_index64);
  if (inst.op == kOpHalt) return kFaultExitMismatch;
  if (inst.op == kOpInvalid || inst.op == kOpUnsupported ||
      (inst.rs1 | inst.rs2 | inst.rd) >= 32u || inst.selector >= kSelectorRows) {
    return kFaultInvalidInstruction;
  }

  const uint64_t rs1_val = inst.rs1 == 0 ? 0ull : regs.get(inst.rs1);
  const uint64_t rs2_val = inst.rs2 == 0 ? 0ull : regs.get(inst.rs2);
  const uint64_t rd_pre = inst.rd == 0 ? 0ull : regs.get(inst.rd);
  const uint64_t pre_word_zero = word_zero;
  const uint64_t fall_through = pc + 4ull;
  uint64_t next_pc = fall_through;
  uint64_t rd_post = rd_pre;
  uint64_t inc = 0;
  uint64_t ram_read_val = pre_word_zero;
  uint64_t ram_index = 0;
  uint32_t pos = 0;
  uint32_t keys_differ = 0;
  uint32_t should_branch = 0;
  uint32_t jalr_low_bit = 0;
  uint32_t rec_domain = inst.record_domain;
  bool write_rd = false;
  bool check_self_jump = false;

  const uint64_t imm = inst.imm;
  const uint8_t op = inst.op;

  if (op >= kOpLb && op <= kOpSd) {
    const uint8_t fl = inst.flags;
    const bool is_store = (fl & kInstFlagStore) != 0u;
    const uint32_t width = 1u << ((fl >> kInstFlagMemWidthShift) & 3u);
    const uint64_t relative_address = rs2_val + imm;
    const uint64_t ea = relative_address + a.lowest_address;
    if (ea > UINT64_MAX - static_cast<uint64_t>(width - 1u)) return kFaultOutOfBounds;
    if (relative_address >= a.ram_address_limit) return kFaultAddressOutsideRam;
    if (!zicclsm && (relative_address & static_cast<uint64_t>(width - 1u)) != 0) {
      return kFaultUnalignedAccess;
    }
    const uint64_t aligned = ea & ~7ull;
    const uint64_t expected_idx = relative_address >> 3;
    const uint64_t actual_idx =
        aligned < a.lowest_address ? 0ull : ((aligned - a.lowest_address) >> 3);
    if (expected_idx != actual_idx) return kFaultRamWordIndexMismatch;

    const uint32_t offset = static_cast<uint32_t>(relative_address & 7ull);
    const bool straddles = (offset + width) > 8u;
    if (straddles) {
      if (inst.aux == 0u || inst.aux >= kStraddleKindSlots) return kFaultInvalidInstruction;
      rec_domain = a.straddle_domains[inst.aux][offset];
    }

    const uint64_t need_words = straddles ? 2ull : 1ull;
    if (tape_cursor + need_words > tape_end) return kFaultTapeExhausted;
    const uint64_t first = load_u64_ro(a.tape, tape_cursor++);
    const uint64_t second = straddles ? load_u64_ro(a.tape, tape_cursor++) : 0ull;

    ram_index = expected_idx;
    pos = offset;
    ram_read_val = first;

    const uint32_t shift = offset * 8u;
    uint64_t straddle_d0 = 0;
    uint64_t straddle_d1 = 0;
    if (!is_store) {
      uint64_t raw = first >> shift;
      if (straddles) raw |= second << (64u - shift);
      const uint32_t top_shift = 64u - width * 8u;
      if ((fl & kInstFlagMemSigned) != 0u) {
        rd_post = static_cast<uint64_t>(static_cast<int64_t>(raw << top_shift) >> top_shift);
      } else {
        rd_post = (raw << top_shift) >> top_shift;
      }
      write_rd = (fl & kInstFlagWriteRd) != 0u;
    } else {
      const uint64_t mask = (width == 8u) ? ~0ull : ((1ull << (width * 8u)) - 1ull);
      const uint64_t val = rd_pre & mask;
      const uint64_t first_post = (first & ~(mask << shift)) | (val << shift);
      if (aligned == a.word_zero_address) word_zero = first_post;
      if (straddles) {
        const uint32_t hi_bits = (offset + width - 8u) * 8u;
        const uint64_t hi_mask = (1ull << hi_bits) - 1ull;
        const uint64_t second_post = (second & ~hi_mask) | (val >> (64u - shift));
        if (aligned + 8ull == a.word_zero_address) word_zero = second_post;
        straddle_d0 = first ^ first_post;
        straddle_d1 = second ^ second_post;
        inc = 0;
      } else {
        inc = first ^ first_post;
      }
    }
    if (straddles) {
      if (sc.straddle_cur >= seg.straddle_end) return kFaultSidecarOverflow;
      const uint64_t s_inc = (!is_store && write_rd && inst.rd != 0) ? (rd_pre ^ rd_post) : 0ull;
      store_sidecar_straddle_wide(&a.sidecar_straddle[sc.straddle_cur++], expected_idx, rd_pre,
                                  s_inc, first, second, straddle_d0, straddle_d1,
                                  static_cast<uint32_t>(row_idx), inst.aux,
                                  static_cast<uint8_t>(offset));
    }
  } else if (op <= kOpAuipc) {
    if (op <= kOpXor) {
      const uint64_t rhs = rs2_val ^ imm;
      switch (op) {
        case kOpNoop:
          break;
        case kOpAdd:
          rd_post = rs1_val + rhs;
          write_rd = true;
          break;
        case kOpSub:
          rd_post = rs1_val - rs2_val;
          write_rd = true;
          break;
        case kOpAddw:
          rd_post = static_cast<uint64_t>(static_cast<int64_t>(
              static_cast<int32_t>(static_cast<uint32_t>(rs1_val) + static_cast<uint32_t>(rhs))));
          write_rd = true;
          break;
        case kOpSubw:
          rd_post = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(
              static_cast<uint32_t>(rs1_val) - static_cast<uint32_t>(rs2_val))));
          write_rd = true;
          break;
        case kOpAnd:
          rd_post = rs1_val & rhs;
          write_rd = true;
          break;
        case kOpOr:
          rd_post = rs1_val | rhs;
          write_rd = true;
          break;
        case kOpXor:
          rd_post = rs1_val ^ rhs;
          write_rd = true;
          break;
        default:
          break;
      }
    } else if (op <= kOpSltu) {
      const uint64_t right = rs2_val ^ imm;
      const uint64_t diff = rs1_val ^ right;
      keys_differ = diff != 0ull ? 1u : 0u;
      pos = diff != 0ull ? (63u - clz64(diff)) : 0u;
      const bool lt = (op == kOpSltu)
                          ? (rs1_val < right)
                          : (static_cast<int64_t>(rs1_val) < static_cast<int64_t>(right));
      rd_post = lt ? 1ull : 0ull;
      write_rd = true;
    } else if (op <= kOpSraw) {
      const uint32_t stype = static_cast<uint32_t>(op - kOpSll);
      const uint64_t shamt_mask = (stype >= 3u) ? 31ull : 63ull;
      pos = static_cast<uint32_t>((rs1_val ^ imm) & shamt_mask);
      switch (stype) {
        case 0:
          rd_post = rs2_val << pos;
          break;
        case 1:
          rd_post = rs2_val >> pos;
          break;
        case 2:
          rd_post = static_cast<uint64_t>(static_cast<int64_t>(rs2_val) >> pos);
          break;
        case 3:
          rd_post = static_cast<uint64_t>(
              static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(rs2_val) << pos)));
          break;
        case 4:
          rd_post = static_cast<uint64_t>(
              static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(rs2_val) >> pos)));
          break;
        default:
          rd_post = static_cast<uint64_t>(
              static_cast<int64_t>(static_cast<int32_t>(rs2_val) >> pos));
          break;
      }
      write_rd = true;
    } else {
      rd_post = pc + imm;
      write_rd = true;
    }
  } else if (op <= kOpBgeu) {
    const uint64_t diff = rs1_val ^ rs2_val;
    keys_differ = diff != 0ull ? 1u : 0u;
    pos = diff != 0ull ? (63u - clz64(diff)) : 0u;
    const uint32_t btype = static_cast<uint32_t>(op - kOpBeq);
    const bool lt = (btype >= 4u)
                        ? (rs1_val < rs2_val)
                        : (static_cast<int64_t>(rs1_val) < static_cast<int64_t>(rs2_val));
    const uint32_t base_cond = (btype < 2u) ? (keys_differ ^ 1u) : static_cast<uint32_t>(lt);
    should_branch = base_cond ^ (btype & 1u);
    if (should_branch != 0u) {
      next_pc = pc + imm;
      check_self_jump = (next_pc == pc);
    }
  } else if (op <= kOpJalr) {
    if (op == kOpJal) {
      next_pc = pc + imm;
    } else {
      const uint64_t raw = rs2_val + imm;
      jalr_low_bit = static_cast<uint32_t>(raw & 1ull);
      next_pc = raw & ~1ull;
    }
    check_self_jump = (next_pc == pc);
    rd_post = fall_through;
    write_rd = true;
  } else if (op == kOpMulM) {
    if (inst.rd == 0u || inst.aux >= 13u) return kFaultInvalidInstruction;
    if (sc.m_cur >= seg.m_end) return kFaultSidecarOverflow;
    const binary_jolt_m::Record rec = binary_jolt_m::encode(inst.aux, rs1_val, rs2_val);
#ifdef BJG_EXEC_FAULT_SKIP_SIDECAR
    if (sc.m_cur == 0u) {
      ++sc.m_cur;
    } else {
      store_sidecar_m_wide(&a.sidecar_m[sc.m_cur++], rec.advice, static_cast<uint32_t>(row_idx),
                           static_cast<uint32_t>(bc_index64), inst.aux);
    }
#else
    store_sidecar_m_wide(&a.sidecar_m[sc.m_cur++], rec.advice, static_cast<uint32_t>(row_idx),
                         static_cast<uint32_t>(bc_index64), inst.aux);
#endif
    rd_post = rec.rd;
    pos = static_cast<uint32_t>(rec.position & 63ull);
    should_branch = rec.zero_divisor != 0 ? 1u : 0u;
    jalr_low_bit = rec.overflow != 0 ? 1u : 0u;
    keys_differ = rec.keys_differ != 0 ? 1u : 0u;
    write_rd = true;
  } else if (op == kOpClmul) {
    if (inst.rd == 0u || inst.aux >= 3u) return kFaultInvalidInstruction;
    if (sc.binary_cur >= seg.binary_end) return kFaultSidecarOverflow;
    const uint64_t zero = a.clmad_zero;
    const uint64_t lo = bjc::clmad_lo(rs1_val ^ zero, rs2_val ^ zero);
    const uint64_t hi = bjc::clmad_hi(rs1_val ^ zero, rs2_val ^ zero);
    rd_post = (inst.aux == 0) ? lo : (inst.aux == 1) ? hi : ((lo >> 63) | (hi << 1));
    store_sidecar_binary_wide(&a.sidecar_binary[sc.binary_cur++], rs1_val, rs2_val, rd_pre,
                              rd_pre ^ rd_post, 0ull, 0ull, 0ull, 0ull,
                              static_cast<uint32_t>(row_idx), kBinaryKindCarryless, inst.aux);
    write_rd = true;
  } else if (op == kOpGf128) {
    if (inst.aux >= 3u) return kFaultInvalidInstruction;
    if (inst.rd < 2 || inst.rd > 30 || (inst.rd & 1u) != 0 || inst.rs1 < 2 || inst.rs1 > 30 ||
        (inst.rs1 & 1u) != 0 || inst.rs2 < 2 || inst.rs2 > 30 || (inst.rs2 & 1u) != 0) {
      return kFaultBinaryRegisterPair;
    }
    if (sc.binary_cur >= seg.binary_end) return kFaultSidecarOverflow;
    const bjc::F128 left{rs1_val, regs.get(inst.rs1 + 1u)};
    const bjc::F128 right{rs2_val, regs.get(inst.rs2 + 1u)};
    const bjc::F128 old{rd_pre, regs.get(inst.rd + 1u)};
    bjc::F128 lhs = left;
    bjc::F128 rhs = right;
    bjc::F128 addend{0, 0};
    if (inst.aux == 1) {
      addend = old;
    } else if (inst.aux == 2) {
      lhs = old;
      rhs = left;
      addend = right;
    }
    const bjc::F128 prod = bjc::f128_mul(lhs, rhs, a.clmad_zero);
    const bjc::F128 res{prod.lo ^ addend.lo, prod.hi ^ addend.hi};
    store_sidecar_binary_wide(&a.sidecar_binary[sc.binary_cur++], rs1_val, rs2_val, rd_pre,
                              rd_pre ^ res.lo, left.hi, right.hi, old.hi, res.hi,
                              static_cast<uint32_t>(row_idx), kBinaryKindGf, inst.aux);
    regs.set(inst.rd + 1u, res.hi);
    rd_post = res.lo;
    write_rd = true;
  } else if (op == kOpPortCall) {
    if (inst.aux > 3u || inst.imm > UINT16_MAX) return kFaultInvalidInstruction;
    uint64_t addr0 = 0, addr1 = 0, addr2 = 0, writer_base = 0;
    uint8_t port_count = 0;
    uint32_t writer_words = 0, total_tape_words = 0;
    if (!resolve_port_call(inst.aux, regs, addr0, addr1, addr2, port_count, writer_base,
                           writer_words, total_tape_words)) {
      return kFaultOutOfBounds;
    }
    if (tape_cursor + total_tape_words > tape_end) return kFaultTapeExhausted;
    const uint64_t tape_off = tape_cursor;
    tape_cursor += total_tape_words;
    if (port_cursor >= seg.port_end) return kFaultSidecarOverflow;
    const ExecPortRecord pr = a.ports[port_cursor];
    if (pr.cycle != abs_row || pr.post_count != writer_words ||
        pr.post_start > a.post_words_len || pr.post_count > a.post_words_len - pr.post_start ||
        pr.post_start > UINT32_MAX) {
      return kFaultPortOutput;
    }
    store_sidecar_port_wide(&a.sidecar_port[port_cursor++], addr0, addr1, addr2, tape_off,
                            static_cast<uint32_t>(row_idx), static_cast<uint32_t>(pr.post_start),
                            static_cast<uint16_t>(inst.imm),
                            static_cast<uint16_t>(total_tape_words),
                            static_cast<uint16_t>(writer_words), port_count);
    if (a.word_zero_address >= writer_base) {
      const uint64_t diff = a.word_zero_address - writer_base;
      if ((diff & 7ull) == 0 && (diff >> 3) < writer_words) {
        word_zero = load_u64_ro(a.post_words, pr.post_start + (diff >> 3));
      }
    }
  }

  if (write_rd && inst.rd != 0) {
    regs.set(inst.rd, rd_post);
    inc = rd_pre ^ rd_post;
  }

  if (check_self_jump && (inst.flags & kInstFlagSelfJumpContinues) == 0) {
    return kFaultEndedWithoutHalt;
  }

  if (rec_domain != kNoRecordDomain) {
    if (rec_domain >= a.domain_count) return kFaultRecordCountMismatch;
    rec_counts[rec_domain] = static_cast<uint16_t>(rec_counts[rec_domain] + 1u);
    ++rec_total;
  }

  const uint32_t is_store_bit = (inst.flags & kInstFlagStore) != 0 ? 1u : 0u;
  row_out.rs1 = rs1_val;
  row_out.rs2 = rs2_val;
  row_out.rd_pre = rd_pre;
  row_out.ram_read = ram_read_val;
  row_out.next_pc = next_pc;
  row_out.inc = inc;
  row_out.fall_through = fall_through;
  row_out.bc_index = static_cast<uint32_t>(bc_index64);
  row_out.ram_index = static_cast<uint32_t>(ram_index);
  row_out.meta = static_cast<uint16_t>((pos & 63u) | (keys_differ << 6) | (should_branch << 7) |
                                       (jalr_low_bit << 8) | (is_store_bit << 9) |
                                       (static_cast<uint32_t>(inst.selector & 63u) << 10));
  pc = next_pc;
  return kFaultNone;
}

template <bool Delayed, typename RegFile>
__device__ __forceinline__ void init_warp_seg(const ExecArgs& a, uint32_t seg_idx, bool in_grid,
                                              RegFile& regs, WarpSegState& st) {
  st.faulted = !in_grid;
  st.fault_code = kFaultNone;
  st.fault_row = 0;
  st.fault_pc = 0;
  st.rows = 0;
  st.out_base = 0;
  st.rec_total = 0;
  st.rec_counts = nullptr;
  st.sc = SidecarCursors{0, 0, 0};

  if (!in_grid) return;

  // Zero boundary before any early return so reused memory never exposes a stale row_count.
  if constexpr (Delayed) {
    if (a.boundaries != nullptr) a.boundaries[seg_idx] = ExecBoundary{0, 0, 0, 0, 0};
  }
  st.seg = a.segments[seg_idx];
  if (st.seg.entry_ckpt >= a.checkpoint_count || st.seg.exit_ckpt >= a.checkpoint_count) {
    st.faulted = true;
    st.fault_code = kFaultGeometry;
    return;
  }
  const ExecCheckpoint& entry = a.checkpoints[st.seg.entry_ckpt];
  const ExecCheckpoint& exit_ck = a.checkpoints[st.seg.exit_ckpt];
  st.entry_row = entry.row;
  st.exit_row = exit_ck.row;
  st.exit_pc = exit_ck.pc;
  st.exit_word_zero = exit_ck.word_zero;
  st.out_base = st.seg.output_offset;
  if (st.exit_row < st.entry_row || (st.exit_row - st.entry_row) > a.max_segment_rows ||
      static_cast<uint64_t>(st.out_base) + (st.exit_row - st.entry_row) > a.admitted_rows ||
      entry.tape_cursor < a.tape_origin || exit_ck.tape_cursor < entry.tape_cursor ||
      (exit_ck.tape_cursor - a.tape_origin) > a.tape_len ||
      st.seg.port_start > st.seg.port_end || st.seg.port_end > a.total_ports ||
      st.seg.port_end > a.sidecar_port_cap || st.seg.rec_start > st.seg.rec_end ||
      st.seg.rec_end > a.expected_records_len || st.seg.m_start > st.seg.m_end ||
      st.seg.m_end > a.sidecar_m_cap || st.seg.straddle_start > st.seg.straddle_end ||
      st.seg.straddle_end > a.sidecar_straddle_cap || st.seg.binary_start > st.seg.binary_end ||
      st.seg.binary_end > a.sidecar_binary_cap) {
    st.faulted = true;
    st.fault_code = kFaultGeometry;
    return;
  }
  if (entry.registers[31] != 0 || exit_ck.registers[31] != 0) {
    st.faulted = true;
    st.fault_code = kFaultExitMismatch;
    st.fault_row = st.entry_row;
    st.fault_pc = entry.pc;
    return;
  }
  st.rows = static_cast<uint32_t>(st.exit_row - st.entry_row);
  st.tape_cursor = entry.tape_cursor - a.tape_origin;
  st.tape_end = exit_ck.tape_cursor - a.tape_origin;
  st.pc = entry.pc;
  st.word_zero = entry.word_zero;
  st.port_cursor = st.seg.port_start;
  st.sc = SidecarCursors{st.seg.m_start, st.seg.straddle_start, st.seg.binary_start};
  st.rec_counts = a.record_scratch + static_cast<uint64_t>(seg_idx) * a.record_scratch_stride;
  for (uint32_t r = 0; r < 31; ++r) regs.set(r + 1u, entry.registers[r]);
}

template <bool Delayed, typename RegFile>
__device__ __forceinline__ void finish_warp_seg(const ExecArgs& a, uint32_t seg_idx, bool in_grid,
                                                unsigned tid, const RegFile& regs, WarpSegState& st,
                                                uint64_t prev_addr, uint64_t prev_ft1,
                                                uint64_t prev_ft2, uint32_t* s_sel) {
  if (in_grid) {
    if (!st.faulted) {
      bool ok = (st.pc == st.exit_pc) && (st.tape_cursor == st.tape_end) &&
                (st.word_zero == st.exit_word_zero) && (st.port_cursor == st.seg.port_end);
      if (ok) {
        const ExecCheckpoint& exit_ck = a.checkpoints[st.seg.exit_ckpt];
        for (uint32_t r = 0; r < 31; ++r) {
          if (regs.get(r + 1u) != exit_ck.registers[r]) {
            ok = false;
            break;
          }
        }
      }
      if (!ok) {
        st.faulted = true;
        st.fault_code = kFaultExitMismatch;
        st.fault_row = st.exit_row;
        st.fault_pc = st.pc;
      } else {
        bool rec_ok = (st.rec_total == st.seg.rec_total) && (st.sc.m_cur == st.seg.m_end) &&
                      (st.sc.straddle_cur == st.seg.straddle_end) &&
                      (st.sc.binary_cur == st.seg.binary_end);
        if (rec_ok) {
          uint32_t checked_sum = 0;
          int32_t prev_dom = -1;
          for (uint32_t i = st.seg.rec_start; i < st.seg.rec_end; ++i) {
            const ExecRecordExpect e = a.expected_records[i];
            if (static_cast<int32_t>(e.domain) <= prev_dom || e.domain >= a.domain_count ||
                st.rec_counts[e.domain] != e.count) {
              rec_ok = false;
              break;
            }
            prev_dom = static_cast<int32_t>(e.domain);
            checked_sum += e.count;
          }
          if (checked_sum != st.seg.rec_total) rec_ok = false;
        }
        if (!rec_ok) {
          st.faulted = true;
          st.fault_code = kFaultRecordCountMismatch;
          st.fault_row = st.exit_row;
          st.fault_pc = st.pc;
        }
      }
    }
    if (st.faulted) {
      latch_fault(a.fault, st.fault_code, seg_idx, st.fault_row, st.fault_pc);
    } else if constexpr (Delayed) {
      if (a.boundaries != nullptr) {
        a.boundaries[seg_idx] = ExecBoundary{prev_addr, prev_ft1, prev_ft2, st.rows, 0};
      }
    }
  }

  if (a.stats != nullptr) {
    const uint32_t ok_flag = (in_grid && !st.faulted) ? 1u : 0u;
    const uint32_t ok_mask = __ballot_sync(kFullMask, ok_flag != 0u);
    uint32_t sum_rows = ok_flag ? st.rows : 0u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_rows += __shfl_down_sync(kFullMask, sum_rows, off);
    }
    if (tid == 0u && ok_mask != 0u) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_segments),
                static_cast<unsigned long long>(__popc(ok_mask)));
      atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_rows),
                static_cast<unsigned long long>(sum_rows));
    }
  }

  if (s_sel != nullptr && a.selector_counts != nullptr) {
    __syncwarp();
    const uint32_t c0 = s_sel[tid];
    const uint32_t c1 = s_sel[tid + 32u];
    if (c0 != 0u) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&a.selector_counts[tid]),
                static_cast<unsigned long long>(c0));
    }
    if (c1 != 0u) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&a.selector_counts[tid + 32u]),
                static_cast<unsigned long long>(c1));
    }
  }
}

// Leader-only per-selector accumulation across converged active lanes (race-free without atomics).
__device__ __forceinline__ void accumulate_converged_selector(uint32_t* s_sel, unsigned tid,
                                                              bool active, uint32_t sel) {
  const uint32_t ok_mask = __ballot_sync(kFullMask, active);
  if (active) {
    const uint32_t peers = __match_any_sync(ok_mask, sel);
    if (tid == static_cast<unsigned>(__ffs(peers) - 1)) {
      s_sel[sel] += static_cast<uint32_t>(__popc(peers));
    }
  }
  __syncwarp();
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t o = __shfl_xor_sync(kFullMask, v, off);
    if (o > v) v = o;
  }
  return v;
}

}  // namespace bjc::exec
