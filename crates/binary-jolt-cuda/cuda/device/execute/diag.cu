// Experimental Box 3 high-speed single-pass & full-line (K=16) kernel suite.
// Temporary during experimentation; deleted before the final single-path commit.

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "step.cuh"

namespace {

using namespace bjc::exec;

constexpr unsigned kWarpThreads = 32u;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr unsigned kPass2Threads = 256u;

// Layout assertions for wide sidecar stores.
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

// StorePolicy: 0 = __stcs (evict-first), 1 = normal st.global (.wb).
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
__device__ __forceinline__ void st_u16(uint16_t* p, uint16_t v) {
  if constexpr (StorePolicy == 0) {
    __stcs(p, v);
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

template <unsigned Width>
struct WarpRegFileT {
  uint64_t (&table)[31][Width];
  unsigned tid;

  __device__ __forceinline__ uint64_t get(uint32_t reg) const { return table[reg - 1u][tid]; }
  __device__ __forceinline__ void set(uint32_t reg, uint64_t val) { table[reg - 1u][tid] = val; }
};

__device__ __forceinline__ void latch_fault_v3(ExecFault* fault, uint32_t code, uint32_t segment,
                                               uint64_t row, uint64_t pc) {
  if (fault == nullptr) return;
  if (atomicCAS(&fault->code, 0u, code) == 0u) {
    fault->segment = segment;
    fault->row = row;
    fault->pc = pc;
  }
}

// Warp-uniform early exit inside unrolled constant-memory chunk table.
template <bool TwoSheets>
__device__ __forceinline__ void apply_bit_chunks_v3(const ExecBitChunk* chunks, uint8_t count,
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

struct StepRowV3 {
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

struct TapePrefetch {
  uint64_t cached;
  bool valid;
};

template <bool PrefetchTape>
__device__ __forceinline__ uint64_t read_tape_word(const uint64_t* tape, uint64_t& cursor,
                                                   uint64_t end, TapePrefetch& tp) {
  if constexpr (!PrefetchTape) {
    return load_u64_ro(tape, cursor++);
  } else {
    if (tp.valid) {
      tp.valid = false;
      ++cursor;
      return tp.cached;
    }
    const uint64_t* ptr = tape + cursor;
    if (((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) && (cursor + 2ull <= end)) {
      const ulonglong2 pair = __ldg(reinterpret_cast<const ulonglong2*>(ptr));
      ++cursor;
      tp.cached = pair.y;
      tp.valid = true;
      return pair.x;
    }
    return load_u64_ro(tape, cursor++);
  }
}

// Unified branchless single-step execution with wide sidecar stores and optional tape prefetch.
template <bool EmitSidecars, bool PrefetchTape, typename RegFile>
__device__ __forceinline__ uint32_t exec_one_step_v3(
    const ExecArgs& a, const ExecSegment& seg, RegFile& regs, uint16_t* rec_counts,
    uint64_t abs_row, uint64_t row_idx, uint64_t& pc, uint64_t& tape_cursor, uint64_t tape_end,
    TapePrefetch& tp, uint64_t& word_zero, uint32_t& port_cursor, SidecarCursors& sc,
    uint32_t& rec_total, bool zicclsm, StepRowV3& row_out) {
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
    const uint64_t first = read_tape_word<PrefetchTape>(a.tape, tape_cursor, tape_end, tp);
    const uint64_t second =
        straddles ? read_tape_word<PrefetchTape>(a.tape, tape_cursor, tape_end, tp) : 0ull;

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
    if constexpr (EmitSidecars) {
      if (straddles) {
        if (sc.straddle_cur >= seg.straddle_end) return kFaultSidecarOverflow;
        const uint64_t s_inc =
            (!is_store && write_rd && inst.rd != 0) ? (rd_pre ^ rd_post) : 0ull;
        store_sidecar_straddle_wide(&a.sidecar_straddle[sc.straddle_cur++], expected_idx, rd_pre,
                                    s_inc, first, second, straddle_d0, straddle_d1,
                                    static_cast<uint32_t>(row_idx), inst.aux,
                                    static_cast<uint8_t>(offset));
      }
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
    if constexpr (EmitSidecars) {
      if (sc.m_cur >= seg.m_end) return kFaultSidecarOverflow;
    }
    const binary_jolt_m::Record rec = binary_jolt_m::encode(inst.aux, rs1_val, rs2_val);
    if constexpr (EmitSidecars) {
      store_sidecar_m_wide(&a.sidecar_m[sc.m_cur++], rec.advice, static_cast<uint32_t>(row_idx),
                           static_cast<uint32_t>(bc_index64), inst.aux);
    }
    rd_post = rec.rd;
    pos = static_cast<uint32_t>(rec.position & 63ull);
    should_branch = rec.zero_divisor != 0 ? 1u : 0u;
    jalr_low_bit = rec.overflow != 0 ? 1u : 0u;
    keys_differ = rec.keys_differ != 0 ? 1u : 0u;
    write_rd = true;
  } else if (op == kOpClmul) {
    if (inst.rd == 0u || inst.aux >= 3u) return kFaultInvalidInstruction;
    if constexpr (EmitSidecars) {
      if (sc.binary_cur >= seg.binary_end) return kFaultSidecarOverflow;
    }
    const uint64_t zero = a.clmad_zero;
    const uint64_t lo = bjc::clmad_lo(rs1_val ^ zero, rs2_val ^ zero);
    const uint64_t hi = bjc::clmad_hi(rs1_val ^ zero, rs2_val ^ zero);
    rd_post = (inst.aux == 0) ? lo : (inst.aux == 1) ? hi : ((lo >> 63) | (hi << 1));
    if constexpr (EmitSidecars) {
      store_sidecar_binary_wide(&a.sidecar_binary[sc.binary_cur++], rs1_val, rs2_val, rd_pre,
                                rd_pre ^ rd_post, 0ull, 0ull, 0ull, 0ull,
                                static_cast<uint32_t>(row_idx), kBinaryKindCarryless, inst.aux);
    }
    write_rd = true;
  } else if (op == kOpGf128) {
    if (inst.aux >= 3u) return kFaultInvalidInstruction;
    if (inst.rd < 2 || inst.rd > 30 || (inst.rd & 1u) != 0 || inst.rs1 < 2 || inst.rs1 > 30 ||
        (inst.rs1 & 1u) != 0 || inst.rs2 < 2 || inst.rs2 > 30 || (inst.rs2 & 1u) != 0) {
      return kFaultBinaryRegisterPair;
    }
    if constexpr (EmitSidecars) {
      if (sc.binary_cur >= seg.binary_end) return kFaultSidecarOverflow;
    }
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
    if constexpr (EmitSidecars) {
      store_sidecar_binary_wide(&a.sidecar_binary[sc.binary_cur++], rs1_val, rs2_val, rd_pre,
                                rd_pre ^ res.lo, left.hi, right.hi, old.hi, res.hi,
                                static_cast<uint32_t>(row_idx), kBinaryKindGf, inst.aux);
    }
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
    if constexpr (PrefetchTape) tp.valid = false;
    if (port_cursor >= seg.port_end) return kFaultSidecarOverflow;
    const ExecPortRecord pr = a.ports[port_cursor];
    if (pr.cycle != abs_row || pr.post_count != writer_words ||
        pr.post_start > a.post_words_len || pr.post_count > a.post_words_len - pr.post_start ||
        pr.post_start > UINT32_MAX) {
      return kFaultPortOutput;
    }
    if constexpr (EmitSidecars) {
      store_sidecar_port_wide(&a.sidecar_port[port_cursor], addr0, addr1, addr2, tape_off,
                              static_cast<uint32_t>(row_idx), static_cast<uint32_t>(pr.post_start),
                              static_cast<uint16_t>(inst.imm),
                              static_cast<uint16_t>(total_tape_words),
                              static_cast<uint16_t>(writer_words), port_count);
    }
    ++port_cursor;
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
  TapePrefetch tp;
  bool faulted;
  uint32_t fault_code;
  uint64_t fault_row;
  uint64_t fault_pc;
};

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
  st.tp = TapePrefetch{0, false};

  if (!in_grid) return;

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

template <bool Delayed, bool EmitSidecars, typename RegFile>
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
        bool rec_ok = (st.rec_total == st.seg.rec_total);
        if constexpr (EmitSidecars) {
          rec_ok = rec_ok && (st.sc.m_cur == st.seg.m_end) &&
                   (st.sc.straddle_cur == st.seg.straddle_end) &&
                   (st.sc.binary_cur == st.seg.binary_end);
        }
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
      latch_fault_v3(a.fault, st.fault_code, seg_idx, st.fault_row, st.fault_pc);
    } else {
      if constexpr (Delayed) {
        if (a.boundaries != nullptr) {
          a.boundaries[seg_idx] = ExecBoundary{prev_addr, prev_ft1, prev_ft2, st.rows, 0};
        }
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

  if constexpr (EmitSidecars) {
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
}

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

// ============================================================================
// Candidates 40..44 & 50: Single-Pass K=8 All-SMEM, 32 segs/warp, 4w/SM
//   WordPolicy: 0 = __stcs, 1 = .wb
//   BitsPolicy: 0 = __stcs, 1 = .wb
//   SelMode:    0 = converged flush __match_any_sync, 1 = replay SMEM atomicAdd (no lockstep)
//   DoStores:   false = compute/staging/shuffle floor probe (40)
//   PrefetchTape: true = 2-word LDG.E.128 per-segment tape prefetch (50)
// ============================================================================
template <bool Delayed, bool TwoSheets, int WordPolicy, int BitsPolicy, int SelMode, bool DoStores,
          bool PrefetchTape>
__global__ void __launch_bounds__(kWarpThreads, 4)
    v3_k8_32seg_4w_kernel(const __grid_constant__ ExecArgs a) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w[6][8][kWarpThreads];
  __shared__ uint32_t s_bc[8][kWarpThreads];
  __shared__ uint32_t s_ram[8][kWarpThreads];
  __shared__ uint16_t s_meta[8][kWarpThreads];
  __shared__ uint32_t s_sel[kSelectorRows];

  const unsigned tid = threadIdx.x;
  const bool track_sel = DoStores && (a.selector_counts != nullptr);
  if (track_sel) {
    s_sel[tid] = 0u;
    s_sel[tid + 32u] = 0u;
    __syncwarp();
  }

  const uint32_t seg_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = seg_idx < a.segment_count;

  WarpRegFileT<kWarpThreads> regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool do_digits = a.digits_lo != nullptr;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);
  uint64_t probe_sink = 0;

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 8u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;

    // 1. Async 8-step replay (ZERO per-step warp lockstep!).
    for (uint32_t r = 0; r < 8u; ++r) {
      const uint32_t local_row = batch + r;
      if (!st.faulted && local_row < st.rows) {
        StepRowV3 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v3<DoStores, PrefetchTape>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.tp, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
        } else {
          const unsigned sw = tid ^ (r << 1);
          s_w[0][r][sw] = row.rs1;
          s_w[1][r][sw] = row.rs2;
          s_w[2][r][sw] = row.rd_pre;
          s_w[3][r][sw] = row.ram_read;
          s_w[4][r][sw] = row.next_pc;
          s_w[5][r][sw] = row.inc;
          s_bc[r][sw] = row.bc_index;
          s_ram[r][sw] = row.ram_index;
          s_meta[r][sw] = row.meta;
          if constexpr (SelMode == 1) {
            if (track_sel) atomicAdd(&s_sel[(row.meta >> 10) & 63u], 1u);
          }
          if constexpr (Delayed) {
            prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
            prev_ft2 = prev_ft1;
            prev_ft1 = row.fall_through;
          }
        }
      }
    }

    __syncwarp();

    // 2a. Vectorized 16B flush of words[0..7], index, ram_trace, digits (4 iters x 8 segs).
    {
      const unsigned seg_off = tid >> 2;
      const unsigned p = tid & 3u;
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;

      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw0 = s ^ (r0 << 1);
        const unsigned sw1 = sw0 ^ 2u;
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 8u) ? (s_rows - batch) : 8u)
                                 : 0u;
        const bool both_vec = ((s_out & 1u) == 0u) && (r1 < cnt);
        const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;

        uint32_t bc0 = 0, bc1 = 0, ram0 = 0, ram1 = 0;
        uint16_t m0 = 0, m1 = 0;
        if (both_vec) {
          bc0 = s_bc[r0][sw0];
          bc1 = s_bc[r1][sw1];
          ram0 = s_ram[r0][sw0];
          ram1 = s_ram[r1][sw1];
          m0 = s_meta[r0][sw0];
          m1 = s_meta[r1][sw1];
          if constexpr (DoStores) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u4_u64<WordPolicy>(&a.words[c][base_row], s_w[c][r0][sw0], s_w[c][r1][sw1]);
            }
            st_u2_u32<WordPolicy>(&a.index[base_row], bc0, bc1);
            st_u4_u64<WordPolicy>(
                &a.ram_trace[base_row],
                static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
                static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u4_u64<WordPolicy>(&a.digits_lo[base_row],
                                      pack_digits_lo_only(a, bc0, ram0, m0),
                                      pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl0, dh0, dl1, dh1;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u4_u64<WordPolicy>(&a.digits_lo[base_row], dl0, dl1);
                st_u4_u64<WordPolicy>(&a.digits_hi[base_row], dh0, dh1);
              }
            }
          } else {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) probe_sink ^= s_w[c][r0][sw0] ^ s_w[c][r1][sw1];
            probe_sink ^= static_cast<uint64_t>(bc0 ^ bc1 ^ ram0 ^ ram1 ^ m0 ^ m1);
          }
        } else if constexpr (DoStores) {
          if (r0 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<WordPolicy>(&a.words[c][base_row], s_w[c][r0][sw0]);
            }
            bc0 = s_bc[r0][sw0];
            ram0 = s_ram[r0][sw0];
            m0 = s_meta[r0][sw0];
            st_u32<WordPolicy>(&a.index[base_row], bc0);
            st_u64<WordPolicy>(&a.ram_trace[base_row],
                               static_cast<uint64_t>(ram0) |
                                   (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<WordPolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<WordPolicy>(&a.digits_lo[base_row], dl0);
                st_u64<WordPolicy>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<WordPolicy>(&a.words[c][base_row + 1ull], s_w[c][r1][sw1]);
            }
            bc1 = s_bc[r1][sw1];
            ram1 = s_ram[r1][sw1];
            m1 = s_meta[r1][sw1];
            st_u32<WordPolicy>(&a.index[base_row + 1ull], bc1);
            st_u64<WordPolicy>(&a.ram_trace[base_row + 1ull],
                               static_cast<uint64_t>(ram1) |
                                   (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<WordPolicy>(&a.digits_lo[base_row + 1ull],
                                   pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<WordPolicy>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<WordPolicy>(&a.digits_hi[base_row + 1ull], dh1);
              }
            }
          }
        }

        if constexpr (Delayed) {
          const uint64_t c_addr = __shfl_sync(kFullMask, batch_c_addr, s);
          const uint64_t c_ft1 = __shfl_sync(kFullMask, batch_c_ft1, s);
          const uint64_t c_ft2 = __shfl_sync(kFullMask, batch_c_ft2, s);
          const uint64_t oa0 = (static_cast<uint64_t>(ram0) << 3) ^ (m0 & 7u);
          const uint64_t oa1 = (static_cast<uint64_t>(ram1) << 3) ^ (m1 & 7u);
          const uint64_t ft0 = a.pc_base + (static_cast<uint64_t>(bc0) << 2) + 4ull;
          const uint64_t ft1 = a.pc_base + (static_cast<uint64_t>(bc1) << 2) + 4ull;
          const uint64_t sh_addr = __shfl_up_sync(kFullMask, oa1, 1, 4);
          const uint64_t sh_ft0 = __shfl_up_sync(kFullMask, ft0, 1, 4);
          const uint64_t sh_ft1 = __shfl_up_sync(kFullMask, ft1, 1, 4);
          const uint64_t w6_0 = (p == 0u) ? c_addr : sh_addr;
          const uint64_t w6_1 = oa0;
          const uint64_t w7_0 = (p == 0u) ? c_ft2 : sh_ft0;
          const uint64_t w7_1 = (p == 0u) ? c_ft1 : sh_ft1;
          if constexpr (DoStores) {
            if (both_vec) {
              const bool b0p0 = (batch == 0u && p == 0u);
              st_u4_u64<WordPolicy>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
              st_u4_u64<WordPolicy>(&a.words[7][base_row], b0p0 ? 0ull : w7_0, b0p0 ? 0ull : w7_1);
            } else {
              if (r0 < cnt && (batch + r0 >= 1u)) st_u64<WordPolicy>(&a.words[6][base_row], w6_0);
              if (r1 < cnt && (batch + r1 >= 1u)) {
                st_u64<WordPolicy>(&a.words[6][base_row + 1ull], w6_1);
              }
              if (r0 < cnt && (batch + r0 >= 2u)) st_u64<WordPolicy>(&a.words[7][base_row], w7_0);
              if (r1 < cnt && (batch + r1 >= 2u)) {
                st_u64<WordPolicy>(&a.words[7][base_row + 1ull], w7_1);
              }
            }
          } else {
            probe_sink ^= w6_0 ^ w6_1 ^ w7_0 ^ w7_1;
          }
        }
      }
    }

    // 2b. Converged BitsRow + selector flush (8 iters x 4 segs, 1 lane = 1 row).
    {
      const unsigned group_id = tid >> 3;  // 0..3
      const unsigned r = tid & 7u;         // 0..7
      for (unsigned s_base = 0; s_base < 16u; s_base += 2u) {
        const unsigned s = s_base + (group_id & 1u) + ((group_id >> 1) << 4);
        const unsigned sw = s ^ (r << 1);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 8u) ? (s_rows - batch) : 8u)
                                 : 0u;
        const bool active = r < cnt;
        uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
        uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        uint32_t sel_v = 0u;
        if (active) {
          inc_v = s_w[5][r][sw];
          const uint32_t bc_v = s_bc[r][sw];
          const uint32_t ram_v = s_ram[r][sw];
          const uint16_t meta_v = s_meta[r][sw];
          sel_v = (meta_v >> 10) & 63u;
          const uint32_t pos = meta_v & 63u;
          const uint32_t kd = (meta_v >> 6) & 1u;
          const uint32_t sb = (meta_v >> 7) & 1u;
          const uint32_t jlb = (meta_v >> 8) & 1u;
          const uint32_t pos_lo = pos & 7u;
          const uint32_t pos_hi = pos >> 3;
          b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
                 (static_cast<uint64_t>(kd) << 16);
          if (pos_lo != 0u) b0_1 |= 1ull << (pos_lo + 1u);
          if (pos_hi != 0u) b0_1 |= 1ull << (pos_hi + 8u);
          apply_bit_chunks_v3<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                         b1_0, b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks_v3<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
          }
        }
        if constexpr (SelMode == 0 && DoStores) {
          if (track_sel) accumulate_converged_selector(s_sel, tid, active, sel_v);
        }
#pragma unroll
        for (unsigned pair = 0; pair < 2u; ++pair) {
          const unsigned half = tid >> 4;
          const unsigned sub = tid & 15u;
          const unsigned g = pair * 2u + half;
          const unsigned src_lane = g * 8u + (sub >> 1);
          const uint32_t g_base = __shfl_sync(kFullMask, s_out, g * 8u);
          const uint32_t g_cnt = __shfl_sync(kFullMask, cnt, g * 8u);
          const uint64_t q0 = __shfl_sync(kFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kFullMask, b0_3, src_lane);
          if ((sub >> 1) < g_cnt) {
            const uint64_t oa = (sub & 1u) ? q2 : q0;
            const uint64_t ob = (sub & 1u) ? q3 : q1;
            if constexpr (DoStores) {
              st_u4_u64<BitsPolicy>(
                  a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
            } else {
              probe_sink ^= oa ^ ob;
            }
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
            if ((sub >> 1) < g_cnt) {
              const uint64_t oa = (sub & 1u) ? p2 : p0;
              const uint64_t ob = (sub & 1u) ? p3 : p1;
              if constexpr (DoStores) {
                st_u4_u64<BitsPolicy>(
                    a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
              } else {
                probe_sink ^= oa ^ ob;
              }
            }
          }
        }
      }
    }
    __syncwarp();
  }

  if constexpr (!DoStores) {
    if (probe_sink == 0xdeadbeefcafebabeULL && tid == 0u) a.words[0][0] = probe_sink;
  }
  finish_warp_seg<Delayed, DoStores>(a, seg_idx, in_grid, tid, regs, st, prev_addr, prev_ft1,
                                     prev_ft2, track_sel ? s_sel : nullptr);
}

// ============================================================================
// Candidates 45/46/47: Single-Pass K=16 FULL 128 B L2 CACHE LINES, 16 segs/warp!
//   SMEM = 19,072 B -> 5w/SM (100 KB carveout) or 3w/SM (64 KB carveout / 64 KB L1).
//   Lanes 0..15 replay (2x less divergence); ALL 32 lanes flush 4 x 128 B full L2 lines
//   for words[0..7]/ram_trace and 512 B (4 full lines!) per warp instruction for bits0!
//   XOR swizzle: sw = s ^ ((r >> 1) << 1) -> 0 bank conflicts on replay & flush!
// ============================================================================
template <bool Delayed, bool TwoSheets, int WordPolicy, int BitsPolicy, int MinBlocks>
__global__ void __launch_bounds__(kWarpThreads, MinBlocks)
    v3_k16_16seg_kernel(const __grid_constant__ ExecArgs a) {
  constexpr unsigned kSegs = 16u;
  __shared__ uint64_t s_regs[31][kSegs];
  __shared__ uint64_t s_w[6][16][kSegs];
  __shared__ uint32_t s_bc[16][kSegs];
  __shared__ uint32_t s_ram[16][kSegs];
  __shared__ uint16_t s_meta[16][kSegs];
  __shared__ uint32_t s_sel[kSelectorRows];

  const unsigned tid = threadIdx.x;
  const bool track_sel = a.selector_counts != nullptr;
  if (track_sel) {
    s_sel[tid] = 0u;
    s_sel[tid + 32u] = 0u;
    __syncwarp();
  }

  const uint32_t seg_idx = blockIdx.x * kSegs + tid;
  const bool in_grid = (tid < kSegs) && (seg_idx < a.segment_count);

  WarpRegFileT<kSegs> regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool do_digits = a.digits_lo != nullptr;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 16u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;

    // 1. Replay 16 steps on lanes 0..15 (ZERO per-step lockstep).
    if (!st.faulted) {
      for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t local_row = batch + r;
        if (local_row >= st.rows) break;
        StepRowV3 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v3<true, false>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.tp, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
          break;
        }
        const unsigned sw = tid ^ r;
        s_w[0][r][sw] = row.rs1;
        s_w[1][r][sw] = row.rs2;
        s_w[2][r][sw] = row.rd_pre;
        s_w[3][r][sw] = row.ram_read;
        s_w[4][r][sw] = row.next_pc;
        s_w[5][r][sw] = row.inc;
        s_bc[r][sw] = row.bc_index;
        s_ram[r][sw] = row.ram_index;
        s_meta[r][sw] = row.meta;
        if constexpr (Delayed) {
          prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
          prev_ft2 = prev_ft1;
          prev_ft1 = row.fall_through;
        }
      }
    }

    __syncwarp();

    // 2a. Full 128 B L2-line flush: 4 segs x 8 lanes x 16 B = 4 complete 128 B lines / instr!
    {
      const unsigned seg_off = tid >> 3;  // 0..3
      const unsigned p = tid & 7u;        // 0..7 -> rows 2p, 2p+1
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;

      for (unsigned s_base = 0; s_base < kSegs; s_base += 4u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw0 = s ^ r0;
        const unsigned sw1 = sw0 ^ 1u;
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 16u) ? (s_rows - batch) : 16u)
                                 : 0u;
        const bool both_vec = ((s_out & 1u) == 0u) && (r1 < cnt);
        const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;

        uint32_t bc0 = 0, bc1 = 0, ram0 = 0, ram1 = 0;
        uint16_t m0 = 0, m1 = 0;
        if (both_vec) {
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) {
            st_u4_u64<WordPolicy>(&a.words[c][base_row], s_w[c][r0][sw0], s_w[c][r1][sw1]);
          }
          bc0 = s_bc[r0][sw0];
          bc1 = s_bc[r1][sw1];
          ram0 = s_ram[r0][sw0];
          ram1 = s_ram[r1][sw1];
          m0 = s_meta[r0][sw0];
          m1 = s_meta[r1][sw1];
          // Index is 64 B/seg (half L2 line), so always .wb to coalesce with next batch.
          st_u2_u32<1>(&a.index[base_row], bc0, bc1);
          st_u4_u64<WordPolicy>(
              &a.ram_trace[base_row],
              static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
              static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
          if (do_digits) {
            if (!wide_digits) {
              st_u4_u64<WordPolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0),
                                    pack_digits_lo_only(a, bc1, ram1, m1));
            } else {
              uint64_t dl0, dh0, dl1, dh1;
              pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
              pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
              st_u4_u64<WordPolicy>(&a.digits_lo[base_row], dl0, dl1);
              st_u4_u64<WordPolicy>(&a.digits_hi[base_row], dh0, dh1);
            }
          }
        } else {
          if (r0 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<WordPolicy>(&a.words[c][base_row], s_w[c][r0][sw0]);
            }
            bc0 = s_bc[r0][sw0];
            ram0 = s_ram[r0][sw0];
            m0 = s_meta[r0][sw0];
            st_u32<1>(&a.index[base_row], bc0);
            st_u64<WordPolicy>(&a.ram_trace[base_row],
                               static_cast<uint64_t>(ram0) |
                                   (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<WordPolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<WordPolicy>(&a.digits_lo[base_row], dl0);
                st_u64<WordPolicy>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<WordPolicy>(&a.words[c][base_row + 1ull], s_w[c][r1][sw1]);
            }
            bc1 = s_bc[r1][sw1];
            ram1 = s_ram[r1][sw1];
            m1 = s_meta[r1][sw1];
            st_u32<1>(&a.index[base_row + 1ull], bc1);
            st_u64<WordPolicy>(&a.ram_trace[base_row + 1ull],
                               static_cast<uint64_t>(ram1) |
                                   (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<WordPolicy>(&a.digits_lo[base_row + 1ull],
                                   pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<WordPolicy>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<WordPolicy>(&a.digits_hi[base_row + 1ull], dh1);
              }
            }
          }
        }

        if constexpr (Delayed) {
          const uint64_t c_addr = __shfl_sync(kFullMask, batch_c_addr, s);
          const uint64_t c_ft1 = __shfl_sync(kFullMask, batch_c_ft1, s);
          const uint64_t c_ft2 = __shfl_sync(kFullMask, batch_c_ft2, s);
          const uint64_t oa0 = (static_cast<uint64_t>(ram0) << 3) ^ (m0 & 7u);
          const uint64_t oa1 = (static_cast<uint64_t>(ram1) << 3) ^ (m1 & 7u);
          const uint64_t ft0 = a.pc_base + (static_cast<uint64_t>(bc0) << 2) + 4ull;
          const uint64_t ft1 = a.pc_base + (static_cast<uint64_t>(bc1) << 2) + 4ull;
          const uint64_t sh_addr = __shfl_up_sync(kFullMask, oa1, 1, 8);
          const uint64_t sh_ft0 = __shfl_up_sync(kFullMask, ft0, 1, 8);
          const uint64_t sh_ft1 = __shfl_up_sync(kFullMask, ft1, 1, 8);
          const uint64_t w6_0 = (p == 0u) ? c_addr : sh_addr;
          const uint64_t w6_1 = oa0;
          const uint64_t w7_0 = (p == 0u) ? c_ft2 : sh_ft0;
          const uint64_t w7_1 = (p == 0u) ? c_ft1 : sh_ft1;
          if (both_vec) {
            const bool b0p0 = (batch == 0u && p == 0u);
            st_u4_u64<WordPolicy>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
            st_u4_u64<WordPolicy>(&a.words[7][base_row], b0p0 ? 0ull : w7_0, b0p0 ? 0ull : w7_1);
          } else {
            if (r0 < cnt && (batch + r0 >= 1u)) st_u64<WordPolicy>(&a.words[6][base_row], w6_0);
            if (r1 < cnt && (batch + r1 >= 1u)) {
              st_u64<WordPolicy>(&a.words[6][base_row + 1ull], w6_1);
            }
            if (r0 < cnt && (batch + r0 >= 2u)) st_u64<WordPolicy>(&a.words[7][base_row], w7_0);
            if (r1 < cnt && (batch + r1 >= 2u)) {
              st_u64<WordPolicy>(&a.words[7][base_row + 1ull], w7_1);
            }
          }
        }
      }
    }

    // 2b. Full 512 B warp-contiguous BitsRow + converged selector flush (8 iters x 2 segs).
    {
      const unsigned group_id = tid >> 4;  // 0..1
      const unsigned r = tid & 15u;        // 0..15
      for (unsigned s_base = 0; s_base < kSegs; s_base += 2u) {
        const unsigned s = s_base + group_id;
        const unsigned sw = s ^ r;
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 16u) ? (s_rows - batch) : 16u)
                                 : 0u;
        const bool active = r < cnt;
        uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
        uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        uint32_t sel_v = 0u;
        if (active) {
          inc_v = s_w[5][r][sw];
          const uint32_t bc_v = s_bc[r][sw];
          const uint32_t ram_v = s_ram[r][sw];
          const uint16_t meta_v = s_meta[r][sw];
          sel_v = (meta_v >> 10) & 63u;
          const uint32_t pos = meta_v & 63u;
          const uint32_t kd = (meta_v >> 6) & 1u;
          const uint32_t sb = (meta_v >> 7) & 1u;
          const uint32_t jlb = (meta_v >> 8) & 1u;
          const uint32_t pos_lo = pos & 7u;
          const uint32_t pos_hi = pos >> 3;
          b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
                 (static_cast<uint64_t>(kd) << 16);
          if (pos_lo != 0u) b0_1 |= 1ull << (pos_lo + 1u);
          if (pos_hi != 0u) b0_1 |= 1ull << (pos_hi + 8u);
          apply_bit_chunks_v3<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                         b1_0, b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks_v3<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
          }
        }
        if (track_sel) accumulate_converged_selector(s_sel, tid, active, sel_v);
#pragma unroll
        for (unsigned g = 0; g < 2u; ++g) {
          // ALL 32 lanes cooperate on 1 segment's 16 rows = 512 contiguous bytes (4 L2 lines)!
          const unsigned src_lane = g * 16u + (tid >> 1);
          const uint32_t g_base = __shfl_sync(kFullMask, s_out, g * 16u);
          const uint32_t g_cnt = __shfl_sync(kFullMask, cnt, g * 16u);
          const uint64_t q0 = __shfl_sync(kFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kFullMask, b0_3, src_lane);
          if ((tid >> 1) < g_cnt) {
            const uint64_t oa = (tid & 1u) ? q2 : q0;
            const uint64_t ob = (tid & 1u) ? q3 : q1;
            st_u4_u64<BitsPolicy>(
                a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + tid * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
            if ((tid >> 1) < g_cnt) {
              const uint64_t oa = (tid & 1u) ? p2 : p0;
              const uint64_t ob = (tid & 1u) ? p3 : p1;
              st_u4_u64<BitsPolicy>(
                  a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + tid * 2ull, oa, ob);
            }
          }
        }
      }
    }
    __syncwarp();
  }

  finish_warp_seg<Delayed, true>(a, seg_idx, in_grid, tid, regs, st, prev_addr, prev_ft1, prev_ft2,
                                 track_sel ? s_sel : nullptr);
}

__device__ __forceinline__ void set_reg16(uint64_t (&arr)[16], uint32_t r, uint64_t v) {
  switch (r) {
    case 0: arr[0] = v; break;
    case 1: arr[1] = v; break;
    case 2: arr[2] = v; break;
    case 3: arr[3] = v; break;
    case 4: arr[4] = v; break;
    case 5: arr[5] = v; break;
    case 6: arr[6] = v; break;
    case 7: arr[7] = v; break;
    case 8: arr[8] = v; break;
    case 9: arr[9] = v; break;
    case 10: arr[10] = v; break;
    case 11: arr[11] = v; break;
    case 12: arr[12] = v; break;
    case 13: arr[13] = v; break;
    case 14: arr[14] = v; break;
    default: arr[15] = v; break;
  }
}

// Helper: flush one 64-bit column staged in `vals[16]` via 4 KB `s_xpose[16][32]` (128 B full lines).
template <int WordPolicy>
__device__ __forceinline__ void flush_reg_col16(uint64_t* dst,
                                                uint64_t (&s_xpose)[16][kWarpThreads],
                                                unsigned tid, uint32_t out_base, uint32_t rows,
                                                bool faulted, uint32_t batch,
                                                const uint64_t vals[16]) {
#pragma unroll
  for (unsigned r = 0; r < 16u; ++r) {
    s_xpose[r][tid ^ r] = vals[r];
  }
  __syncwarp();
  const unsigned seg_off = tid >> 3;
  const unsigned p = tid & 7u;
  const unsigned r0 = p << 1;
  const unsigned r1 = r0 | 1u;
  for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 4u) {
    const unsigned s = s_base + seg_off;
    const unsigned sw0 = s ^ r0;
    const unsigned sw1 = sw0 ^ 1u;
    const uint32_t s_out = __shfl_sync(kFullMask, out_base, s);
    const uint32_t s_rows = __shfl_sync(kFullMask, rows, s);
    const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(faulted), s);
    const uint32_t cnt = (!s_fault && batch < s_rows)
                             ? ((s_rows - batch < 16u) ? (s_rows - batch) : 16u)
                             : 0u;
    const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;
    if (((s_out & 1u) == 0u) && (r1 < cnt)) {
      st_u4_u64<WordPolicy>(&dst[base_row], s_xpose[r0][sw0], s_xpose[r1][sw1]);
    } else {
      if (r0 < cnt) st_u64<WordPolicy>(&dst[base_row], s_xpose[r0][sw0]);
      if (r1 < cnt) st_u64<WordPolicy>(&dst[base_row + 1ull], s_xpose[r1][sw1]);
    }
  }
  __syncwarp();
}

// ============================================================================
// Candidate 48: Single-Pass K=16 HYBRID (4 cols SMEM + 2 cols regs), 32 segs/warp, 3w/SM!
//   SMEM = 29,696 B -> 3w/SM (3 * 29,696 = 89,088 <= 101,376 B).
// ============================================================================
template <bool Delayed, bool TwoSheets, int WordPolicy, int BitsPolicy>
__global__ void __launch_bounds__(kWarpThreads, 3)
    v3_k16_32seg_3w_hyb_kernel(const __grid_constant__ ExecArgs a) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w4[4][16][kWarpThreads];  // [0..3]=w0..w3; [0] reused for w4, [1] for w5/inc
  __shared__ uint32_t s_bc[16][kWarpThreads];
  __shared__ uint32_t s_ram[16][kWarpThreads];
  __shared__ uint16_t s_meta[16][kWarpThreads];
  __shared__ uint32_t s_sel[kSelectorRows];

  const unsigned tid = threadIdx.x;
  const bool track_sel = a.selector_counts != nullptr;
  if (track_sel) {
    s_sel[tid] = 0u;
    s_sel[tid + 32u] = 0u;
    __syncwarp();
  }

  const uint32_t seg_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = seg_idx < a.segment_count;

  WarpRegFileT<kWarpThreads> regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool do_digits = a.digits_lo != nullptr;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 16u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;

    uint64_t r_w4[16], r_w5[16];
#pragma unroll
    for (unsigned r = 0; r < 16u; ++r) {
      r_w4[r] = 0;
      r_w5[r] = 0;
    }

    if (!st.faulted) {
      for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t local_row = batch + r;
        if (local_row >= st.rows) break;
        StepRowV3 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v3<true, false>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.tp, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
          break;
        }
        const unsigned sw = tid ^ r;
        s_w4[0][r][sw] = row.rs1;
        s_w4[1][r][sw] = row.rs2;
        s_w4[2][r][sw] = row.rd_pre;
        s_w4[3][r][sw] = row.ram_read;
        set_reg16(r_w4, r, row.next_pc);
        set_reg16(r_w5, r, row.inc);
        s_bc[r][sw] = row.bc_index;
        s_ram[r][sw] = row.ram_index;
        s_meta[r][sw] = row.meta;
        if constexpr (Delayed) {
          prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
          prev_ft2 = prev_ft1;
          prev_ft1 = row.fall_through;
        }
      }
    }

    __syncwarp();

    // Flush w0..w3, index, ram_trace, digits, w6..w7 (8 iters x 4 segs, 128 B full lines).
    {
      const unsigned seg_off = tid >> 3;
      const unsigned p = tid & 7u;
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 4u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw0 = s ^ r0;
        const unsigned sw1 = sw0 ^ 1u;
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 16u) ? (s_rows - batch) : 16u)
                                 : 0u;
        const bool both_vec = ((s_out & 1u) == 0u) && (r1 < cnt);
        const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;

        uint32_t bc0 = 0, bc1 = 0, ram0 = 0, ram1 = 0;
        uint16_t m0 = 0, m1 = 0;
        if (both_vec) {
#pragma unroll
          for (unsigned c = 0; c < 4u; ++c) {
            st_u4_u64<WordPolicy>(&a.words[c][base_row], s_w4[c][r0][sw0], s_w4[c][r1][sw1]);
          }
          bc0 = s_bc[r0][sw0];
          bc1 = s_bc[r1][sw1];
          ram0 = s_ram[r0][sw0];
          ram1 = s_ram[r1][sw1];
          m0 = s_meta[r0][sw0];
          m1 = s_meta[r1][sw1];
          st_u2_u32<1>(&a.index[base_row], bc0, bc1);
          st_u4_u64<WordPolicy>(
              &a.ram_trace[base_row],
              static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
              static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
          if (do_digits) {
            if (!wide_digits) {
              st_u4_u64<WordPolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0),
                                    pack_digits_lo_only(a, bc1, ram1, m1));
            } else {
              uint64_t dl0, dh0, dl1, dh1;
              pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
              pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
              st_u4_u64<WordPolicy>(&a.digits_lo[base_row], dl0, dl1);
              st_u4_u64<WordPolicy>(&a.digits_hi[base_row], dh0, dh1);
            }
          }
        } else {
          if (r0 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 4u; ++c) {
              st_u64<WordPolicy>(&a.words[c][base_row], s_w4[c][r0][sw0]);
            }
            bc0 = s_bc[r0][sw0];
            ram0 = s_ram[r0][sw0];
            m0 = s_meta[r0][sw0];
            st_u32<1>(&a.index[base_row], bc0);
            st_u64<WordPolicy>(&a.ram_trace[base_row],
                               static_cast<uint64_t>(ram0) |
                                   (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<WordPolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<WordPolicy>(&a.digits_lo[base_row], dl0);
                st_u64<WordPolicy>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 4u; ++c) {
              st_u64<WordPolicy>(&a.words[c][base_row + 1ull], s_w4[c][r1][sw1]);
            }
            bc1 = s_bc[r1][sw1];
            ram1 = s_ram[r1][sw1];
            m1 = s_meta[r1][sw1];
            st_u32<1>(&a.index[base_row + 1ull], bc1);
            st_u64<WordPolicy>(&a.ram_trace[base_row + 1ull],
                               static_cast<uint64_t>(ram1) |
                                   (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<WordPolicy>(&a.digits_lo[base_row + 1ull],
                                   pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<WordPolicy>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<WordPolicy>(&a.digits_hi[base_row + 1ull], dh1);
              }
            }
          }
        }
        if constexpr (Delayed) {
          const uint64_t c_addr = __shfl_sync(kFullMask, batch_c_addr, s);
          const uint64_t c_ft1 = __shfl_sync(kFullMask, batch_c_ft1, s);
          const uint64_t c_ft2 = __shfl_sync(kFullMask, batch_c_ft2, s);
          const uint64_t oa0 = (static_cast<uint64_t>(ram0) << 3) ^ (m0 & 7u);
          const uint64_t oa1 = (static_cast<uint64_t>(ram1) << 3) ^ (m1 & 7u);
          const uint64_t ft0 = a.pc_base + (static_cast<uint64_t>(bc0) << 2) + 4ull;
          const uint64_t ft1 = a.pc_base + (static_cast<uint64_t>(bc1) << 2) + 4ull;
          const uint64_t sh_addr = __shfl_up_sync(kFullMask, oa1, 1, 8);
          const uint64_t sh_ft0 = __shfl_up_sync(kFullMask, ft0, 1, 8);
          const uint64_t sh_ft1 = __shfl_up_sync(kFullMask, ft1, 1, 8);
          const uint64_t w6_0 = (p == 0u) ? c_addr : sh_addr;
          const uint64_t w6_1 = oa0;
          const uint64_t w7_0 = (p == 0u) ? c_ft2 : sh_ft0;
          const uint64_t w7_1 = (p == 0u) ? c_ft1 : sh_ft1;
          if (both_vec) {
            const bool b0p0 = (batch == 0u && p == 0u);
            st_u4_u64<WordPolicy>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
            st_u4_u64<WordPolicy>(&a.words[7][base_row], b0p0 ? 0ull : w7_0, b0p0 ? 0ull : w7_1);
          } else {
            if (r0 < cnt && (batch + r0 >= 1u)) st_u64<WordPolicy>(&a.words[6][base_row], w6_0);
            if (r1 < cnt && (batch + r1 >= 1u)) {
              st_u64<WordPolicy>(&a.words[6][base_row + 1ull], w6_1);
            }
            if (r0 < cnt && (batch + r0 >= 2u)) st_u64<WordPolicy>(&a.words[7][base_row], w7_0);
            if (r1 < cnt && (batch + r1 >= 2u)) {
              st_u64<WordPolicy>(&a.words[7][base_row + 1ull], w7_1);
            }
          }
        }
      }
    }
    __syncwarp();

    // Flush w4 via s_w4[0], and w5 (inc) via s_w4[1] (kept in s_w4[1] for bits0).
    flush_reg_col16<WordPolicy>(a.words[4], s_w4[0], tid, st.out_base, st.rows, st.faulted, batch,
                                r_w4);
    flush_reg_col16<WordPolicy>(a.words[5], s_w4[1], tid, st.out_base, st.rows, st.faulted, batch,
                                r_w5);

    // Full 512 B warp-contiguous BitsRow + converged selector flush (16 iters x 2 segs).
    {
      const unsigned group_id = tid >> 4;
      const unsigned r = tid & 15u;
      for (unsigned s_base = 0; s_base < 16u; ++s_base) {
        const unsigned s = s_base + (group_id << 4);
        const unsigned sw = s ^ r;
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 16u) ? (s_rows - batch) : 16u)
                                 : 0u;
        const bool active = r < cnt;
        uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
        uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        uint32_t sel_v = 0u;
        if (active) {
          inc_v = s_w4[1][r][sw];
          const uint32_t bc_v = s_bc[r][sw];
          const uint32_t ram_v = s_ram[r][sw];
          const uint16_t meta_v = s_meta[r][sw];
          sel_v = (meta_v >> 10) & 63u;
          const uint32_t pos = meta_v & 63u;
          const uint32_t kd = (meta_v >> 6) & 1u;
          const uint32_t sb = (meta_v >> 7) & 1u;
          const uint32_t jlb = (meta_v >> 8) & 1u;
          const uint32_t pos_lo = pos & 7u;
          const uint32_t pos_hi = pos >> 3;
          b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
                 (static_cast<uint64_t>(kd) << 16);
          if (pos_lo != 0u) b0_1 |= 1ull << (pos_lo + 1u);
          if (pos_hi != 0u) b0_1 |= 1ull << (pos_hi + 8u);
          apply_bit_chunks_v3<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                         b1_0, b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks_v3<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
          }
        }
        if (track_sel) accumulate_converged_selector(s_sel, tid, active, sel_v);
#pragma unroll
        for (unsigned g = 0; g < 2u; ++g) {
          const unsigned src_lane = g * 16u + (tid >> 1);
          const uint32_t g_base = __shfl_sync(kFullMask, s_out, g * 16u);
          const uint32_t g_cnt = __shfl_sync(kFullMask, cnt, g * 16u);
          const uint64_t q0 = __shfl_sync(kFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kFullMask, b0_3, src_lane);
          if ((tid >> 1) < g_cnt) {
            const uint64_t oa = (tid & 1u) ? q2 : q0;
            const uint64_t ob = (tid & 1u) ? q3 : q1;
            st_u4_u64<BitsPolicy>(
                a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + tid * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
            if ((tid >> 1) < g_cnt) {
              const uint64_t oa = (tid & 1u) ? p2 : p0;
              const uint64_t ob = (tid & 1u) ? p3 : p1;
              st_u4_u64<BitsPolicy>(
                  a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + tid * 2ull, oa, ob);
            }
          }
        }
      }
    }
    __syncwarp();
  }

  finish_warp_seg<Delayed, true>(a, seg_idx, in_grid, tid, regs, st, prev_addr, prev_ft1, prev_ft2,
                                 track_sel ? s_sel : nullptr);
}

// ============================================================================
// Candidate 49: Single-Pass K=16 ALL-SMEM, 32 segs/warp, 2w/SM!
//   SMEM = 37,888 B -> 2w/SM. Zero register staging, 100% fused 128 B full-line flush.
// ============================================================================
template <bool Delayed, bool TwoSheets, int WordPolicy, int BitsPolicy>
__global__ void __launch_bounds__(kWarpThreads, 2)
    v3_k16_32seg_2w_allsmem_kernel(const __grid_constant__ ExecArgs a) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w[6][16][kWarpThreads];
  __shared__ uint32_t s_bc[16][kWarpThreads];
  __shared__ uint32_t s_ram[16][kWarpThreads];
  __shared__ uint16_t s_meta[16][kWarpThreads];
  __shared__ uint32_t s_sel[kSelectorRows];

  const unsigned tid = threadIdx.x;
  const bool track_sel = a.selector_counts != nullptr;
  if (track_sel) {
    s_sel[tid] = 0u;
    s_sel[tid + 32u] = 0u;
    __syncwarp();
  }

  const uint32_t seg_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = seg_idx < a.segment_count;

  WarpRegFileT<kWarpThreads> regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool do_digits = a.digits_lo != nullptr;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 16u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;

    if (!st.faulted) {
      for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t local_row = batch + r;
        if (local_row >= st.rows) break;
        StepRowV3 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v3<true, false>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.tp, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
          break;
        }
        const unsigned sw = tid ^ r;
        s_w[0][r][sw] = row.rs1;
        s_w[1][r][sw] = row.rs2;
        s_w[2][r][sw] = row.rd_pre;
        s_w[3][r][sw] = row.ram_read;
        s_w[4][r][sw] = row.next_pc;
        s_w[5][r][sw] = row.inc;
        s_bc[r][sw] = row.bc_index;
        s_ram[r][sw] = row.ram_index;
        s_meta[r][sw] = row.meta;
        if constexpr (Delayed) {
          prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
          prev_ft2 = prev_ft1;
          prev_ft1 = row.fall_through;
        }
      }
    }

    __syncwarp();

    {
      const unsigned seg_off = tid >> 3;
      const unsigned p = tid & 7u;
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 4u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw0 = s ^ r0;
        const unsigned sw1 = sw0 ^ 1u;
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 16u) ? (s_rows - batch) : 16u)
                                 : 0u;
        const bool both_vec = ((s_out & 1u) == 0u) && (r1 < cnt);
        const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;

        uint32_t bc0 = 0, bc1 = 0, ram0 = 0, ram1 = 0;
        uint16_t m0 = 0, m1 = 0;
        if (both_vec) {
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) {
            st_u4_u64<WordPolicy>(&a.words[c][base_row], s_w[c][r0][sw0], s_w[c][r1][sw1]);
          }
          bc0 = s_bc[r0][sw0];
          bc1 = s_bc[r1][sw1];
          ram0 = s_ram[r0][sw0];
          ram1 = s_ram[r1][sw1];
          m0 = s_meta[r0][sw0];
          m1 = s_meta[r1][sw1];
          st_u2_u32<1>(&a.index[base_row], bc0, bc1);
          st_u4_u64<WordPolicy>(
              &a.ram_trace[base_row],
              static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
              static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
          if (do_digits) {
            if (!wide_digits) {
              st_u4_u64<WordPolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0),
                                    pack_digits_lo_only(a, bc1, ram1, m1));
            } else {
              uint64_t dl0, dh0, dl1, dh1;
              pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
              pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
              st_u4_u64<WordPolicy>(&a.digits_lo[base_row], dl0, dl1);
              st_u4_u64<WordPolicy>(&a.digits_hi[base_row], dh0, dh1);
            }
          }
        } else {
          if (r0 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<WordPolicy>(&a.words[c][base_row], s_w[c][r0][sw0]);
            }
            bc0 = s_bc[r0][sw0];
            ram0 = s_ram[r0][sw0];
            m0 = s_meta[r0][sw0];
            st_u32<1>(&a.index[base_row], bc0);
            st_u64<WordPolicy>(&a.ram_trace[base_row],
                               static_cast<uint64_t>(ram0) |
                                   (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<WordPolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<WordPolicy>(&a.digits_lo[base_row], dl0);
                st_u64<WordPolicy>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<WordPolicy>(&a.words[c][base_row + 1ull], s_w[c][r1][sw1]);
            }
            bc1 = s_bc[r1][sw1];
            ram1 = s_ram[r1][sw1];
            m1 = s_meta[r1][sw1];
            st_u32<1>(&a.index[base_row + 1ull], bc1);
            st_u64<WordPolicy>(&a.ram_trace[base_row + 1ull],
                               static_cast<uint64_t>(ram1) |
                                   (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<WordPolicy>(&a.digits_lo[base_row + 1ull],
                                   pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<WordPolicy>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<WordPolicy>(&a.digits_hi[base_row + 1ull], dh1);
              }
            }
          }
        }
        if constexpr (Delayed) {
          const uint64_t c_addr = __shfl_sync(kFullMask, batch_c_addr, s);
          const uint64_t c_ft1 = __shfl_sync(kFullMask, batch_c_ft1, s);
          const uint64_t c_ft2 = __shfl_sync(kFullMask, batch_c_ft2, s);
          const uint64_t oa0 = (static_cast<uint64_t>(ram0) << 3) ^ (m0 & 7u);
          const uint64_t oa1 = (static_cast<uint64_t>(ram1) << 3) ^ (m1 & 7u);
          const uint64_t ft0 = a.pc_base + (static_cast<uint64_t>(bc0) << 2) + 4ull;
          const uint64_t ft1 = a.pc_base + (static_cast<uint64_t>(bc1) << 2) + 4ull;
          const uint64_t sh_addr = __shfl_up_sync(kFullMask, oa1, 1, 8);
          const uint64_t sh_ft0 = __shfl_up_sync(kFullMask, ft0, 1, 8);
          const uint64_t sh_ft1 = __shfl_up_sync(kFullMask, ft1, 1, 8);
          const uint64_t w6_0 = (p == 0u) ? c_addr : sh_addr;
          const uint64_t w6_1 = oa0;
          const uint64_t w7_0 = (p == 0u) ? c_ft2 : sh_ft0;
          const uint64_t w7_1 = (p == 0u) ? c_ft1 : sh_ft1;
          if (both_vec) {
            const bool b0p0 = (batch == 0u && p == 0u);
            st_u4_u64<WordPolicy>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
            st_u4_u64<WordPolicy>(&a.words[7][base_row], b0p0 ? 0ull : w7_0, b0p0 ? 0ull : w7_1);
          } else {
            if (r0 < cnt && (batch + r0 >= 1u)) st_u64<WordPolicy>(&a.words[6][base_row], w6_0);
            if (r1 < cnt && (batch + r1 >= 1u)) {
              st_u64<WordPolicy>(&a.words[6][base_row + 1ull], w6_1);
            }
            if (r0 < cnt && (batch + r0 >= 2u)) st_u64<WordPolicy>(&a.words[7][base_row], w7_0);
            if (r1 < cnt && (batch + r1 >= 2u)) {
              st_u64<WordPolicy>(&a.words[7][base_row + 1ull], w7_1);
            }
          }
        }
      }
    }

    {
      const unsigned group_id = tid >> 4;
      const unsigned r = tid & 15u;
      for (unsigned s_base = 0; s_base < 16u; ++s_base) {
        const unsigned s = s_base + (group_id << 4);
        const unsigned sw = s ^ r;
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 16u) ? (s_rows - batch) : 16u)
                                 : 0u;
        const bool active = r < cnt;
        uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
        uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        uint32_t sel_v = 0u;
        if (active) {
          inc_v = s_w[5][r][sw];
          const uint32_t bc_v = s_bc[r][sw];
          const uint32_t ram_v = s_ram[r][sw];
          const uint16_t meta_v = s_meta[r][sw];
          sel_v = (meta_v >> 10) & 63u;
          const uint32_t pos = meta_v & 63u;
          const uint32_t kd = (meta_v >> 6) & 1u;
          const uint32_t sb = (meta_v >> 7) & 1u;
          const uint32_t jlb = (meta_v >> 8) & 1u;
          const uint32_t pos_lo = pos & 7u;
          const uint32_t pos_hi = pos >> 3;
          b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
                 (static_cast<uint64_t>(kd) << 16);
          if (pos_lo != 0u) b0_1 |= 1ull << (pos_lo + 1u);
          if (pos_hi != 0u) b0_1 |= 1ull << (pos_hi + 8u);
          apply_bit_chunks_v3<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                         b1_0, b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks_v3<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
          }
        }
        if (track_sel) accumulate_converged_selector(s_sel, tid, active, sel_v);
#pragma unroll
        for (unsigned g = 0; g < 2u; ++g) {
          const unsigned src_lane = g * 16u + (tid >> 1);
          const uint32_t g_base = __shfl_sync(kFullMask, s_out, g * 16u);
          const uint32_t g_cnt = __shfl_sync(kFullMask, cnt, g * 16u);
          const uint64_t q0 = __shfl_sync(kFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kFullMask, b0_3, src_lane);
          if ((tid >> 1) < g_cnt) {
            const uint64_t oa = (tid & 1u) ? q2 : q0;
            const uint64_t ob = (tid & 1u) ? q3 : q1;
            st_u4_u64<BitsPolicy>(
                a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + tid * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
            if ((tid >> 1) < g_cnt) {
              const uint64_t oa = (tid & 1u) ? p2 : p0;
              const uint64_t ob = (tid & 1u) ? p3 : p1;
              st_u4_u64<BitsPolicy>(
                  a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + tid * 2ull, oa, ob);
            }
          }
        }
      }
    }
    __syncwarp();
  }

  finish_warp_seg<Delayed, true>(a, seg_idx, in_grid, tid, regs, st, prev_addr, prev_ft1, prev_ft2,
                                 track_sel ? s_sel : nullptr);
}

// ============================================================================
// Candidate 51: Improved Two-Pass (.wb Pass 1 + 32 B full-sector aux_meta16 + wide sidecars)
// ============================================================================
__global__ void __launch_bounds__(kWarpThreads, 4)
    v3_pass1_k8_4w_wb_kernel(const __grid_constant__ ExecArgs a, uint16_t* aux_meta16) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w[6][8][kWarpThreads];
  __shared__ uint32_t s_bc[8][kWarpThreads];
  __shared__ uint32_t s_ram[8][kWarpThreads];
  __shared__ uint16_t s_meta[16][kWarpThreads];  // double-depth -> 32 B full sectors for aux_meta16!

  const unsigned tid = threadIdx.x;
  const uint32_t seg_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = seg_idx < a.segment_count;

  WarpRegFileT<kWarpThreads> regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<false>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  const bool zicclsm = a.zicclsm != 0;

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 8u) {
    const unsigned m_half = batch & 8u;  // 0 or 8
    if (!st.faulted) {
      for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t local_row = batch + r;
        if (local_row >= st.rows) break;
        StepRowV3 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v3<true, false>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.tp, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
          break;
        }
        const unsigned sw = tid ^ (r << 1);
        s_w[0][r][sw] = row.rs1;
        s_w[1][r][sw] = row.rs2;
        s_w[2][r][sw] = row.rd_pre;
        s_w[3][r][sw] = row.ram_read;
        s_w[4][r][sw] = row.next_pc;
        s_w[5][r][sw] = row.inc;
        s_bc[r][sw] = row.bc_index;
        s_ram[r][sw] = row.ram_index;
        s_meta[m_half + r][tid] = row.meta;
      }
    }
    __syncwarp();
    const unsigned seg_off = tid >> 2;
    const unsigned p = tid & 3u;
    const unsigned r0 = p << 1;
    const unsigned r1 = r0 | 1u;
    for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
      const unsigned s = s_base + seg_off;
      const unsigned sw0 = s ^ (r0 << 1);
      const unsigned sw1 = sw0 ^ 2u;
      const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
      const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
      const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
      const uint32_t cnt = (!s_fault && batch < s_rows)
                               ? ((s_rows - batch < 8u) ? (s_rows - batch) : 8u)
                               : 0u;
      const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;
      if (((s_out & 1u) == 0u) && r1 < cnt) {
#pragma unroll
        for (unsigned c = 0; c < 6u; ++c) {
          st_u4_u64<1>(&a.words[c][base_row], s_w[c][r0][sw0], s_w[c][r1][sw1]);
        }
        st_u2_u32<1>(&a.index[base_row], s_bc[r0][sw0], s_bc[r1][sw1]);
        const uint16_t m0 = s_meta[m_half + r0][s];
        const uint16_t m1 = s_meta[m_half + r1][s];
        st_u4_u64<1>(
            &a.ram_trace[base_row],
            static_cast<uint64_t>(s_ram[r0][sw0]) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
            static_cast<uint64_t>(s_ram[r1][sw1]) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
      } else {
        if (r0 < cnt) {
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) st_u64<1>(&a.words[c][base_row], s_w[c][r0][sw0]);
          st_u32<1>(&a.index[base_row], s_bc[r0][sw0]);
          const uint16_t m0 = s_meta[m_half + r0][s];
          st_u64<1>(&a.ram_trace[base_row], static_cast<uint64_t>(s_ram[r0][sw0]) |
                                                (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
        }
        if (r1 < cnt) {
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) {
            st_u64<1>(&a.words[c][base_row + 1ull], s_w[c][r1][sw1]);
          }
          st_u32<1>(&a.index[base_row + 1ull], s_bc[r1][sw1]);
          const uint16_t m1 = s_meta[m_half + r1][s];
          st_u64<1>(&a.ram_trace[base_row + 1ull],
                    static_cast<uint64_t>(s_ram[r1][sw1]) |
                        (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
        }
      }
    }

    // Flush aux_meta16 every 2 batches (16 rows = 32 B full sector, 4 lanes x 8 B per seg!).
    if (m_half != 0u || (batch + 8u) >= warp_max_rows) {
      const uint32_t batch16 = (m_half != 0u) ? (batch - 8u) : batch;
      const uint32_t max16 = (m_half != 0u) ? 16u : 8u;
      const unsigned r4 = p << 2;  // 0, 4, 8, 12
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
        const unsigned s = s_base + seg_off;
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt16 = (!s_fault && batch16 < s_rows)
                                   ? ((s_rows - batch16 < max16) ? (s_rows - batch16) : max16)
                                   : 0u;
        const uint64_t row_m = static_cast<uint64_t>(s_out) + batch16 + r4;
        if (((s_out & 3u) == 0u) && (r4 + 3u < cnt16)) {
          const uint64_t packed = static_cast<uint64_t>(s_meta[r4][s]) |
                                  (static_cast<uint64_t>(s_meta[r4 + 1u][s]) << 16) |
                                  (static_cast<uint64_t>(s_meta[r4 + 2u][s]) << 32) |
                                  (static_cast<uint64_t>(s_meta[r4 + 3u][s]) << 48);
          st_u64<1>(reinterpret_cast<uint64_t*>(&aux_meta16[row_m]), packed);
        } else {
          for (unsigned k = 0; k < 4u; ++k) {
            if (r4 + k < cnt16) st_u16<1>(&aux_meta16[row_m + k], s_meta[r4 + k][s]);
          }
        }
      }
    }
    __syncwarp();
  }

  finish_warp_seg<false, true>(a, seg_idx, in_grid, tid, regs, st, 0, 0, 0, nullptr);
}

template <bool Delayed, bool TwoSheets>
__global__ void __launch_bounds__(kPass2Threads)
    v3_pass2_expand16_kernel(const __grid_constant__ ExecArgs a, const uint16_t* aux_meta16) {
  __shared__ uint32_t s_sel[kSelectorRows];
  const unsigned tid = threadIdx.x;
  const bool track_sel = a.selector_counts != nullptr;
  if (track_sel) {
    if (tid < kSelectorRows) s_sel[tid] = 0u;
    __syncthreads();
  }

  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kPass2Threads + tid;
  const unsigned lane = tid & 31u;
  const uint64_t warp_base = row - lane;
  const bool in_range = row < a.cycles;
  const bool is_exec = row < a.admitted_rows;

  uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
  uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
  uint64_t own_addr = 0, ft = 0;
  uint32_t sel_v = 0;

  if (is_exec) {
    inc_v = __ldg(a.words[5] + row);
    const uint32_t bc_v = __ldg(a.index + row);
    const uint64_t rt = __ldg(a.ram_trace + row);
    const uint16_t meta_v = __ldg(aux_meta16 + row);
    const uint64_t ram_v = rt & ~(1ull << 63);
    const uint32_t pos = meta_v & 63u;
    const uint32_t kd = (meta_v >> 6) & 1u;
    const uint32_t sb = (meta_v >> 7) & 1u;
    const uint32_t jlb = (meta_v >> 8) & 1u;
    sel_v = (meta_v >> 10) & 63u;

    own_addr = (ram_v << 3) ^ (pos & 7u);
    ft = a.pc_base + (static_cast<uint64_t>(bc_v) << 2) + 4ull;

    if (a.digits_lo != nullptr) {
      if (a.digits_hi == nullptr) {
        st_u64<0>(&a.digits_lo[row], pack_digits_lo_only(a, bc_v, ram_v, meta_v));
      } else {
        uint64_t d_lo, d_hi;
        pack_digits_wide(a, bc_v, ram_v, meta_v, d_lo, d_hi);
        st_u64<0>(&a.digits_lo[row], d_lo);
        st_u64<0>(&a.digits_hi[row], d_hi);
      }
    }

    const uint32_t pos_lo = pos & 7u;
    const uint32_t pos_hi = pos >> 3;
    b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
           (static_cast<uint64_t>(kd) << 16);
    if (pos_lo != 0u) b0_1 |= 1ull << (pos_lo + 1u);
    if (pos_hi != 0u) b0_1 |= 1ull << (pos_hi + 8u);
    apply_bit_chunks_v3<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3, b1_0,
                                   b1_1, b1_2, b1_3);
    if (ram_v != 0u) {
      apply_bit_chunks_v3<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2, b0_3, b1_0,
                                     b1_1, b1_2, b1_3);
    }
  } else if (in_range) {
#pragma unroll
    for (unsigned w = 0; w < 6u; ++w) st_u64<0>(&a.words[w][row], a.padding.words[w]);
    if (a.digits_lo != nullptr) st_u64<0>(&a.digits_lo[row], a.padding.digit_lo);
    if (a.digits_lo != nullptr && a.digits_hi != nullptr) {
      st_u64<0>(&a.digits_hi[row], a.padding.digit_hi);
    }
    st_u32<0>(&a.index[row], a.padding.bytecode_index);
    st_u64<0>(&a.ram_trace[row], a.padding.ram_trace);
    inc_v = a.padding.bits0[0];
    b0_1 = a.padding.bits0[1];
    b0_2 = a.padding.bits0[2];
    b0_3 = a.padding.bits0[3];
    if constexpr (TwoSheets) {
      b1_0 = a.padding.bits1[0];
      b1_1 = a.padding.bits1[1];
      b1_2 = a.padding.bits1[2];
      b1_3 = a.padding.bits1[3];
    }
    own_addr = a.padding.words[6];
    ft = a.padding.words[7];
  }

  if (track_sel) {
    const uint32_t exec_mask = __ballot_sync(kFullMask, is_exec);
    if (is_exec) {
      const uint32_t peers = __match_any_sync(exec_mask, sel_v);
      if (lane == static_cast<unsigned>(__ffs(peers) - 1)) {
        atomicAdd(&s_sel[sel_v], static_cast<uint32_t>(__popc(peers)));
      }
    }
  }

  if (warp_base < a.cycles) {
    if constexpr (Delayed) {
      const uint64_t sh_addr = __shfl_up_sync(kFullMask, own_addr, 1);
      const uint64_t sh_ft2 = __shfl_up_sync(kFullMask, ft, 2);
      if (in_range) {
        uint64_t w6 = 0;
        if (row >= 1ull) {
          if (lane >= 1u) {
            w6 = sh_addr;
          } else if (row - 1ull < a.admitted_rows) {
            const uint64_t r1 = __ldg(a.ram_trace + (row - 1ull)) & ~(1ull << 63);
            const uint16_t m1 = __ldg(aux_meta16 + (row - 1ull));
            w6 = (r1 << 3) ^ (m1 & 7u);
          } else {
            w6 = a.padding.words[6];
          }
        }
        uint64_t w7 = 0;
        if (row >= 2ull) {
          if (lane >= 2u) {
            w7 = sh_ft2;
          } else if (row - 2ull < a.admitted_rows) {
            const uint32_t bc2 = __ldg(a.index + (row - 2ull));
            w7 = a.pc_base + (static_cast<uint64_t>(bc2) << 2) + 4ull;
          } else {
            w7 = a.padding.words[7];
          }
        }
        st_u64<0>(&a.words[6][row], w6);
        st_u64<0>(&a.words[7][row], w7);
      }
    }

#pragma unroll
    for (unsigned half = 0; half < 2u; ++half) {
      const unsigned src_lane = half * 16u + (lane >> 1);
      const uint64_t out_row = warp_base + half * 16u + (lane >> 1);
      const uint64_t q0 = __shfl_sync(kFullMask, inc_v, src_lane);
      const uint64_t q1 = __shfl_sync(kFullMask, b0_1, src_lane);
      const uint64_t q2 = __shfl_sync(kFullMask, b0_2, src_lane);
      const uint64_t q3 = __shfl_sync(kFullMask, b0_3, src_lane);
      if (out_row < a.cycles) {
        const uint64_t oa = (lane & 1u) ? q2 : q0;
        const uint64_t ob = (lane & 1u) ? q3 : q1;
        st_u4_u64<0>(a.bits0 + (warp_base + half * 16u) * 4ull + lane * 2ull, oa, ob);
      }
      if constexpr (TwoSheets) {
        const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
        const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
        const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
        const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
        if (out_row < a.cycles) {
          const uint64_t oa = (lane & 1u) ? p2 : p0;
          const uint64_t ob = (lane & 1u) ? p3 : p1;
          st_u4_u64<0>(a.bits1 + (warp_base + half * 16u) * 4ull + lane * 2ull, oa, ob);
        }
      }
    }
  }

  if (track_sel) {
    __syncthreads();
    if (tid < kSelectorRows) {
      const uint32_t c = s_sel[tid];
      if (c != 0u) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&a.selector_counts[tid]),
                  static_cast<unsigned long long>(c));
      }
    }
  }
}

// Tail helpers: coalesced padding fill + safe delayed boundary fixup.
__global__ void __launch_bounds__(256)
    diag_fixup_delayed_v3_kernel(const __grid_constant__ ExecArgs a) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx > a.segment_count) return;
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  uint32_t found = 0;
  for (uint32_t p = idx; p > 0 && found < 2u; --p) {
    const ExecBoundary b = a.boundaries[p - 1u];
    if (b.row_count == 0) continue;
    if (found == 0) {
      prev_addr = b.last_addr;
      prev_ft1 = b.last_ft1;
      if (b.row_count >= 2u) {
        prev_ft2 = b.last_ft2;
        found = 2u;
      } else {
        found = 1u;
      }
    } else {
      prev_ft2 = b.last_ft1;
      found = 2u;
    }
  }
  if (idx < a.segment_count) {
    const ExecBoundary cur = a.boundaries[idx];
    if (cur.row_count == 0) return;
    const ExecSegment seg = a.segments[idx];
    if (seg.entry_ckpt >= a.checkpoint_count || seg.exit_ckpt >= a.checkpoint_count) return;
    const uint64_t entry_row = a.checkpoints[seg.entry_ckpt].row;
    const uint64_t exit_row = a.checkpoints[seg.exit_ckpt].row;
    if (exit_row < entry_row) return;
    const uint64_t seg_rows = exit_row - entry_row;
    const uint64_t base = static_cast<uint64_t>(seg.output_offset);
    if (seg_rows > a.max_segment_rows || base >= a.admitted_rows ||
        seg_rows > static_cast<uint64_t>(a.admitted_rows) - base) {
      return;
    }
    const uint64_t span_rows = static_cast<uint64_t>(cur.row_count) < seg_rows
                                   ? static_cast<uint64_t>(cur.row_count)
                                   : seg_rows;
    if (span_rows == 0) return;
    if (a.words[6] != nullptr) a.words[6][base] = base >= 1ull ? prev_addr : 0ull;
    if (a.words[7] != nullptr) {
      a.words[7][base] = base >= 2ull ? prev_ft2 : 0ull;
      if (span_rows >= 2ull) a.words[7][base + 1ull] = base + 1ull >= 2ull ? prev_ft1 : 0ull;
    }
  } else if (a.padding.enabled != 0 && a.admitted_rows < a.cycles) {
    const uint64_t base = static_cast<uint64_t>(a.admitted_rows);
    if (a.words[6] != nullptr) a.words[6][base] = base >= 1ull ? prev_addr : 0ull;
    if (a.words[7] != nullptr) {
      a.words[7][base] = base >= 2ull ? prev_ft2 : 0ull;
      if (base + 1ull < a.cycles) a.words[7][base + 1ull] = base + 1ull >= 2ull ? prev_ft1 : 0ull;
    }
  }
}

__global__ void __launch_bounds__(256)
    diag_fill_padding_v3_kernel(const __grid_constant__ ExecArgs a) {
  const uint64_t first = static_cast<uint64_t>(a.admitted_rows) +
                         static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);
  const bool two_sheets = a.two_sheets != 0;
  for (uint64_t row = first; row < a.cycles; row += stride) {
#pragma unroll
    for (unsigned w = 0; w < kWords; ++w) {
      if (a.words[w] != nullptr) st_u64<0>(&a.words[w][row], a.padding.words[w]);
    }
    if (a.digits_lo != nullptr) st_u64<0>(&a.digits_lo[row], a.padding.digit_lo);
    if (wide_digits) st_u64<0>(&a.digits_hi[row], a.padding.digit_hi);
    if (a.index != nullptr) st_u32<0>(&a.index[row], a.padding.bytecode_index);
    if (a.ram_trace != nullptr) st_u64<0>(&a.ram_trace[row], a.padding.ram_trace);
    if (a.bits0 != nullptr) {
      st_u4_u64<0>(a.bits0 + row * 4ull, a.padding.bits0[0], a.padding.bits0[1]);
      st_u4_u64<0>(a.bits0 + row * 4ull + 2ull, a.padding.bits0[2], a.padding.bits0[3]);
    }
    if (two_sheets && a.bits1 != nullptr) {
      st_u4_u64<0>(a.bits1 + row * 4ull, a.padding.bits1[0], a.padding.bits1[1]);
      st_u4_u64<0>(a.bits1 + row * 4ull + 2ull, a.padding.bits1[2], a.padding.bits1[3]);
    }
  }
}

int launch_tail_passes_v3(const ExecArgs& a, cudaStream_t stream) {
  if (a.padding.enabled != 0 && a.admitted_rows < a.cycles) {
    const uint64_t rem = static_cast<uint64_t>(a.cycles - a.admitted_rows);
    const uint64_t needed = (rem + 255ull) / 256ull;
    const unsigned pad_blocks = static_cast<unsigned>(needed < 65535ull ? needed : 65535ull);
    diag_fill_padding_v3_kernel<<<pad_blocks, 256, 0, stream>>>(a);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  if (a.zicclsm != 0) {
    const unsigned fix_blocks = (a.segment_count + 1u + 255u) / 256u;
    diag_fixup_delayed_v3_kernel<<<fix_blocks, 256, 0, stream>>>(a);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  return int(cudaSuccess);
}

template <typename KernelFn>
void launch_warp_v3(KernelFn fn, unsigned blocks, int carveout, const ExecArgs& a, int* out_active,
                    cudaStream_t stream) {
  cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
  if (out_active != nullptr) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active, fn, kWarpThreads, 0);
  }
  fn<<<blocks, kWarpThreads, 0, stream>>>(a);
}

}  // namespace

extern "C" int bjg_exec_device_props(int* sm_count, int* max_smem_per_sm,
                                     int* max_smem_per_block, int* l2_bytes) {
  int dev = 0;
  if (cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) return int(e);
  if (sm_count != nullptr) {
    cudaDeviceGetAttribute(sm_count, cudaDevAttrMultiProcessorCount, dev);
  }
  if (max_smem_per_sm != nullptr) {
    cudaDeviceGetAttribute(max_smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  }
  if (max_smem_per_block != nullptr) {
    cudaDeviceGetAttribute(max_smem_per_block, cudaDevAttrMaxSharedMemoryPerBlock, dev);
  }
  if (l2_bytes != nullptr) {
    cudaDeviceGetAttribute(l2_bytes, cudaDevAttrL2CacheSize, dev);
  }
  return int(cudaGetLastError());
}

extern "C" int bjg_exec_unpack_tape_2bit(const uint64_t*, const uint32_t*, const uint16_t*,
                                         uint64_t*, uint64_t, cudaStream_t) {
  return int(cudaSuccess);
}

extern "C" int bjg_execute_diag(const ExecArgs* args, uint32_t mode, uint32_t extra_param,
                                const uint32_t*, uint16_t* aux_meta16,
                                int* out_active_blocks_per_sm, float* out_pass1_ms,
                                float* out_pass2_ms, cudaStream_t stream) {
  if (args == nullptr) return int(cudaErrorInvalidValue);
  const ExecArgs a = *args;
  const unsigned blocks32 = (a.segment_count + kWarpThreads - 1u) / kWarpThreads;
  const unsigned blocks16 = (a.segment_count + 15u) / 16u;
  const bool delayed = a.zicclsm != 0;
  const bool two_sheets = a.two_sheets != 0;
  if (out_pass1_ms != nullptr) *out_pass1_ms = 0.0f;
  if (out_pass2_ms != nullptr) *out_pass2_ms = 0.0f;

  switch (mode) {
    case 40: {
      // Compute/staging/shuffle floor probe (no global stores).
      launch_warp_v3(v3_k8_32seg_4w_kernel<true, false, 0, 0, 0, false, false>, blocks32,
                     cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      return int(cudaGetLastError());
    }
    case 41: {
      // K=8 32-seg 4w/SM: extra_param 0=stcs, 1=stnormal(.wb), 2=stmixed(.wb+bits_cs),
      // 3=stmixed+atomic_sel, 4=stmixed+tape_prefetch2.
      if (extra_param == 0u) {
        launch_warp_v3(v3_k8_32seg_4w_kernel<true, false, 0, 0, 0, true, false>, blocks32,
                       cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      } else if (extra_param == 1u) {
        launch_warp_v3(v3_k8_32seg_4w_kernel<true, false, 1, 1, 0, true, false>, blocks32,
                       cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      } else if (extra_param == 2u) {
        launch_warp_v3(v3_k8_32seg_4w_kernel<true, false, 1, 0, 0, true, false>, blocks32,
                       cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      } else if (extra_param == 3u) {
        launch_warp_v3(v3_k8_32seg_4w_kernel<true, false, 1, 0, 1, true, false>, blocks32,
                       cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      } else {
        launch_warp_v3(v3_k8_32seg_4w_kernel<true, false, 1, 0, 0, true, true>, blocks32,
                       cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes_v3(a, stream);
    }
    case 45: {
      // K=16 16-seg/warp FULL 128 B L2 lines:
      // extra_param 0=5w/SM stcs, 1=5w/SM stnormal(.wb), 2=3w/SM 64KB L1 carveout stcs.
      if (extra_param == 0u) {
        launch_warp_v3(v3_k16_16seg_kernel<true, false, 0, 0, 5>, blocks16,
                       cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      } else if (extra_param == 1u) {
        launch_warp_v3(v3_k16_16seg_kernel<true, false, 1, 1, 5>, blocks16,
                       cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      } else {
        // 50% carveout on CC 12.0 selects 64 KB SMEM + 64 KB L1 (3 * 19,072 = 57,216 B -> 3w/SM).
        launch_warp_v3(v3_k16_16seg_kernel<true, false, 0, 0, 3>, blocks16, 50, a,
                       out_active_blocks_per_sm, stream);
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes_v3(a, stream);
    }
    case 48: {
      // K=16 32-seg/warp 3w/SM hybrid (4 cols SMEM + 2 cols regs), 128 B full L2 lines.
      launch_warp_v3(v3_k16_32seg_3w_hyb_kernel<true, false, 0, 0>, blocks32,
                     cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes_v3(a, stream);
    }
    case 49: {
      // K=16 32-seg/warp 2w/SM all-SMEM, 128 B full L2 lines.
      launch_warp_v3(v3_k16_32seg_2w_allsmem_kernel<true, false, 0, 0>, blocks32,
                     cudaSharedmemCarveoutMaxShared, a, out_active_blocks_per_sm, stream);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes_v3(a, stream);
    }
    case 51: {
      // Improved Two-Pass (.wb Pass 1 + 32 B full-sector aux_meta16 + wide sidecars).
      if (aux_meta16 == nullptr) return int(cudaErrorInvalidValue);
      cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
      const bool measure_split = (out_pass1_ms != nullptr && out_pass2_ms != nullptr);
      if (measure_split) {
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventCreate(&e2);
        cudaEventRecord(e0, stream);
      }
      cudaFuncSetAttribute(v3_pass1_k8_4w_wb_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      if (out_active_blocks_per_sm != nullptr) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm,
                                                      v3_pass1_k8_4w_wb_kernel, kWarpThreads, 0);
      }
      v3_pass1_k8_4w_wb_kernel<<<blocks32, kWarpThreads, 0, stream>>>(a, aux_meta16);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      if (measure_split) cudaEventRecord(e1, stream);

      const unsigned p2_blocks = static_cast<unsigned>(
          (static_cast<uint64_t>(a.cycles) + kPass2Threads - 1ull) / kPass2Threads);
      if (delayed && !two_sheets) {
        v3_pass2_expand16_kernel<true, false><<<p2_blocks, kPass2Threads, 0, stream>>>(a,
                                                                                       aux_meta16);
      } else if (delayed && two_sheets) {
        v3_pass2_expand16_kernel<true, true><<<p2_blocks, kPass2Threads, 0, stream>>>(a,
                                                                                      aux_meta16);
      } else if (!delayed && !two_sheets) {
        v3_pass2_expand16_kernel<false, false><<<p2_blocks, kPass2Threads, 0, stream>>>(a,
                                                                                        aux_meta16);
      } else {
        v3_pass2_expand16_kernel<false, true><<<p2_blocks, kPass2Threads, 0, stream>>>(a,
                                                                                       aux_meta16);
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      if (measure_split) {
        cudaEventRecord(e2, stream);
        cudaEventSynchronize(e2);
        cudaEventElapsedTime(out_pass1_ms, e0, e1);
        cudaEventElapsedTime(out_pass2_ms, e1, e2);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaEventDestroy(e2);
      }
      return int(cudaSuccess);
    }
    default:
      return int(cudaErrorInvalidValue);
  }
}
