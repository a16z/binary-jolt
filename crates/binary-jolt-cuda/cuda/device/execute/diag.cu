// Experimental Box 2 high-occupancy coalesced kernels, sidecar contract
// ablations, cache-policy ablations, and 2-bit tape unpack benchmark.
// Temporary during experimentation; deleted before the final single-path commit.

#include <cstdint>
#include <cuda_runtime.h>

#include "step.cuh"

namespace {

using namespace bjc::exec;

constexpr unsigned kWarpThreads = 32u;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr unsigned kPass2Threads = 256u;

// StorePolicy: 0 = __stcs (evict-first), 1 = normal st.global, 2 = st.global.L1::no_allocate.
template <int StorePolicy>
__device__ __forceinline__ void st_u64(uint64_t* p, uint64_t v) {
  if constexpr (StorePolicy == 0) {
    __stcs(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
  } else if constexpr (StorePolicy == 1) {
    *p = v;
  } else {
    asm volatile("st.global.L1::no_allocate.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
  }
}

template <int StorePolicy>
__device__ __forceinline__ void st_u32(uint32_t* p, uint32_t v) {
  if constexpr (StorePolicy == 0) {
    __stcs(reinterpret_cast<unsigned int*>(p), static_cast<unsigned int>(v));
  } else if constexpr (StorePolicy == 1) {
    *p = v;
  } else {
    asm volatile("st.global.L1::no_allocate.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
  }
}

template <int StorePolicy>
__device__ __forceinline__ void st_u16(uint16_t* p, uint16_t v) {
  if constexpr (StorePolicy == 0) {
    __stcs(p, v);
  } else if constexpr (StorePolicy == 1) {
    *p = v;
  } else {
    asm volatile("st.global.L1::no_allocate.u16 [%0], %1;" ::"l"(p), "h"(v) : "memory");
  }
}

template <int StorePolicy>
__device__ __forceinline__ void st_u2_u32(uint32_t* p, uint32_t a, uint32_t b) {
  if constexpr (StorePolicy == 0) {
    __stcs(reinterpret_cast<uint2*>(p), make_uint2(a, b));
  } else if constexpr (StorePolicy == 1) {
    *reinterpret_cast<uint2*>(p) = make_uint2(a, b);
  } else {
    asm volatile("st.global.L1::no_allocate.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(a), "r"(b)
                 : "memory");
  }
}

template <int StorePolicy>
__device__ __forceinline__ void st_u4_u64(uint64_t* p, uint64_t a, uint64_t b) {
  if constexpr (StorePolicy == 0) {
    __stcs(reinterpret_cast<uint4*>(p),
           make_uint4(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32),
                      static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32)));
  } else if constexpr (StorePolicy == 1) {
    *reinterpret_cast<ulonglong2*>(p) = make_ulonglong2(a, b);
  } else {
    asm volatile("st.global.L1::no_allocate.v2.u64 [%0], {%1, %2};" ::"l"(p), "l"(a), "l"(b)
                 : "memory");
  }
}

struct WarpRegFile {
  uint64_t (&table)[31][kWarpThreads];
  unsigned tid;

  __device__ __forceinline__ uint64_t get(uint32_t reg) const { return table[reg - 1u][tid]; }
  __device__ __forceinline__ void set(uint32_t reg, uint64_t val) { table[reg - 1u][tid] = val; }
};

__device__ __forceinline__ void latch_fault_v2(ExecFault* fault, uint32_t code, uint32_t segment,
                                               uint64_t row, uint64_t pc) {
  if (fault == nullptr) return;
  if (atomicCAS(&fault->code, 0u, code) == 0u) {
    fault->segment = segment;
    fault->row = row;
    fault->pc = pc;
  }
}

template <bool TwoSheets>
__device__ __forceinline__ void apply_bit_chunks_v2(const ExecBitChunk* chunks, uint8_t count,
                                                    uint64_t index, uint64_t& b0_1, uint64_t& b0_2,
                                                    uint64_t& b0_3, uint64_t& b1_0, uint64_t& b1_1,
                                                    uint64_t& b1_2, uint64_t& b1_3) {
#pragma unroll
  for (uint8_t i = 0; i < kMaxAddressChunks; ++i) {
    if (i < count) {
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

struct StepRowV2 {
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

// Unified branchless single-step execution with exact sidecar emission.
template <bool EmitSidecars>
__device__ __forceinline__ uint32_t exec_one_step_v2(
    const ExecArgs& a, const ExecSegment& seg, WarpRegFile& regs, uint16_t* rec_counts,
    uint64_t abs_row, uint64_t row_idx, uint64_t& pc, uint64_t& tape_cursor, uint64_t tape_end,
    uint64_t& word_zero, uint32_t& port_cursor, SidecarCursors& sc, uint32_t& rec_total,
    bool zicclsm, StepRowV2& row_out) {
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
    // Unified branchless load + store (15 opcodes -> 1 handler).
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
    if constexpr (EmitSidecars) {
      if (straddles) {
        if (sc.straddle_cur >= seg.straddle_end) return kFaultSidecarOverflow;
        const uint64_t s_inc =
            (!is_store && write_rd && inst.rd != 0) ? (rd_pre ^ rd_post) : 0ull;
        a.sidecar_straddle[sc.straddle_cur++] = DeviceStraddle{
            expected_idx, rd_pre, s_inc, {first, second}, {straddle_d0, straddle_d1},
            static_cast<uint32_t>(row_idx), inst.aux, static_cast<uint8_t>(offset), {0u, 0u},
        };
      }
    }
  } else if (op <= kOpAuipc) {
    if (op <= kOpXor) {
      // Fast ALU core: Noop, Add, Sub, Addw, Subw, And, Or, Xor.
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
      // Unified SLT / SLTU.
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
      // Compact 6-shift handler.
      const uint32_t stype = static_cast<uint32_t>(op - kOpSll);  // 0..5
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
      // kOpAuipc
      rd_post = pc + imm;
      write_rd = true;
    }
  } else if (op <= kOpBgeu) {
    // Unified branchless 6-way branch (Beq, Bne, Blt, Bge, Bltu, Bgeu).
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
      a.sidecar_m[sc.m_cur++] = DeviceMOp{
          rec.advice, static_cast<uint32_t>(row_idx), static_cast<uint32_t>(bc_index64), inst.aux,
          {0u, 0u, 0u, 0u, 0u, 0u, 0u},
      };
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
      a.sidecar_binary[sc.binary_cur++] = DeviceBinaryOp{
          rs1_val, rs2_val, rd_pre, rd_pre ^ rd_post, 0ull, 0ull, 0ull, 0ull,
          static_cast<uint32_t>(row_idx), kBinaryKindCarryless, inst.aux, {0u, 0u},
      };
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
      a.sidecar_binary[sc.binary_cur++] = DeviceBinaryOp{
          rs1_val, rs2_val, rd_pre, rd_pre ^ res.lo, left.hi, right.hi, old.hi, res.hi,
          static_cast<uint32_t>(row_idx), kBinaryKindGf, inst.aux, {0u, 0u},
      };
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
    if (port_cursor >= seg.port_end) return kFaultSidecarOverflow;
    const ExecPortRecord pr = a.ports[port_cursor];
    if (pr.cycle != abs_row || pr.post_count != writer_words ||
        pr.post_start > a.post_words_len || pr.post_count > a.post_words_len - pr.post_start ||
        pr.post_start > UINT32_MAX) {
      return kFaultPortOutput;
    }
    if constexpr (EmitSidecars) {
      a.sidecar_port[port_cursor] = ExecSidecarPortRaw{
          {addr0, addr1, addr2}, tape_off, static_cast<uint32_t>(row_idx),
          static_cast<uint32_t>(pr.post_start), static_cast<uint16_t>(inst.imm),
          static_cast<uint16_t>(total_tape_words), static_cast<uint16_t>(writer_words),
          port_count, 0u,
      };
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

// Common segment setup and exit helpers shared across 1-warp CTA kernels.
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

template <bool Delayed>
__device__ __forceinline__ void init_warp_seg(const ExecArgs& a, uint32_t seg_idx, bool in_grid,
                                              WarpRegFile& regs, WarpSegState& st) {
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

template <bool Delayed, bool EmitSidecars>
__device__ __forceinline__ void finish_warp_seg(const ExecArgs& a, uint32_t seg_idx, bool in_grid,
                                                unsigned tid, const WarpRegFile& regs,
                                                WarpSegState& st, uint64_t prev_addr,
                                                uint64_t prev_ft1, uint64_t prev_ft2,
                                                uint32_t* s_sel) {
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
      latch_fault_v2(a.fault, st.fault_code, seg_idx, st.fault_row, st.fault_pc);
    } else {
      if constexpr (Delayed) {
        if (a.boundaries != nullptr) {
          a.boundaries[seg_idx] = ExecBoundary{prev_addr, prev_ft1, prev_ft2, st.rows, 0};
        }
      }
    }
  }

  // Warp-aggregated stats flush (1 atomicAdd per warp instead of 32).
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

__device__ __forceinline__ void accumulate_warp_selector(uint32_t* s_sel, unsigned tid,
                                                         bool ok_step, uint32_t sel) {
  const uint32_t ok_mask = __ballot_sync(kFullMask, ok_step);
  if (ok_step) {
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
// Candidate 20/21/22/32: Single-Pass K=8 All-SMEM, 4 Warps/SM, Vectorized st_u4
//   SMEM = 23,040 B (23 KB aligned -> 4 * 23,552 = 94,208 <= 101,376 B -> 4w/SM)
//   XOR swizzle: idx = s ^ ((r >> 1) << 3) -> 0 bank conflicts on write & st_u4 read.
// ============================================================================
template <bool Delayed, bool TwoSheets, bool EmitSidecars, int StorePolicy>
__global__ void __launch_bounds__(kWarpThreads, 4)
    v2_k8_4w_vec_kernel(const __grid_constant__ ExecArgs a, const uint32_t* seg_order) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w[6][8][kWarpThreads];
  __shared__ uint32_t s_bc[8][kWarpThreads];
  __shared__ uint32_t s_ram[8][kWarpThreads];
  __shared__ uint16_t s_meta[8][kWarpThreads];
  __shared__ uint32_t s_sel[kSelectorRows];

  const unsigned tid = threadIdx.x;
  const bool track_sel = EmitSidecars && (a.selector_counts != nullptr);
  if (track_sel) {
    s_sel[tid] = 0u;
    s_sel[tid + 32u] = 0u;
    __syncwarp();
  }

  const uint32_t launch_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = launch_idx < a.segment_count;
  const uint32_t seg_idx =
      in_grid ? ((seg_order != nullptr) ? seg_order[launch_idx] : launch_idx) : 0u;

  WarpRegFile regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool do_digits = a.digits_lo != nullptr;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 8u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;

    // 1. Replay 8 consecutive steps per segment into XOR-swizzled SMEM.
    for (uint32_t r = 0; r < 8u; ++r) {
      const uint32_t local_row = batch + r;
      bool ok_step = false;
      uint32_t sel_v = 0u;
      if (!st.faulted && local_row < st.rows) {
        StepRowV2 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v2<EmitSidecars>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
        } else {
          const unsigned sw = tid ^ ((r >> 1) << 3);
          s_w[0][r][sw] = row.rs1;
          s_w[1][r][sw] = row.rs2;
          s_w[2][r][sw] = row.rd_pre;
          s_w[3][r][sw] = row.ram_read;
          s_w[4][r][sw] = row.next_pc;
          s_w[5][r][sw] = row.inc;
          s_bc[r][sw] = row.bc_index;
          s_ram[r][sw] = row.ram_index;
          s_meta[r][sw] = row.meta;
          sel_v = (row.meta >> 10) & 63u;
          ok_step = true;
          if constexpr (Delayed) {
            prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
            prev_ft2 = prev_ft1;
            prev_ft1 = row.fall_through;
          }
        }
      }
      if constexpr (EmitSidecars) {
        if (track_sel) accumulate_warp_selector(s_sel, tid, ok_step, sel_v);
      }
    }

    __syncwarp();

    // 2a. Vectorized 16B (st_u4) flush of words[0..7], index, ram_trace, digits:
    //     4 lanes per segment (2 rows/lane) -> 8 segments in parallel -> ONLY 4 iterations!
    {
      const unsigned seg_off = tid >> 2;  // 0..7
      const unsigned p = tid & 3u;        // 0..3 -> rows 2p, 2p+1
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;

      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw = s ^ (p << 3);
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
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) {
            st_u4_u64<StorePolicy>(&a.words[c][base_row], s_w[c][r0][sw], s_w[c][r1][sw]);
          }
          bc0 = s_bc[r0][sw];
          bc1 = s_bc[r1][sw];
          ram0 = s_ram[r0][sw];
          ram1 = s_ram[r1][sw];
          m0 = s_meta[r0][sw];
          m1 = s_meta[r1][sw];
          st_u2_u32<StorePolicy>(&a.index[base_row], bc0, bc1);
          const uint64_t rt0 =
              static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63);
          const uint64_t rt1 =
              static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63);
          st_u4_u64<StorePolicy>(&a.ram_trace[base_row], rt0, rt1);
          if (do_digits) {
            if (!wide_digits) {
              st_u4_u64<StorePolicy>(&a.digits_lo[base_row],
                                     pack_digits_lo_only(a, bc0, ram0, m0),
                                     pack_digits_lo_only(a, bc1, ram1, m1));
            } else {
              uint64_t dl0, dh0, dl1, dh1;
              pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
              pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
              st_u4_u64<StorePolicy>(&a.digits_lo[base_row], dl0, dl1);
              st_u4_u64<StorePolicy>(&a.digits_hi[base_row], dh0, dh1);
            }
          }
        } else {
          // Scalar fallback only for odd-aligned segments or odd final row.
          if (r0 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) st_u64<StorePolicy>(&a.words[c][base_row], s_w[c][r0][sw]);
            bc0 = s_bc[r0][sw];
            ram0 = s_ram[r0][sw];
            m0 = s_meta[r0][sw];
            st_u32<StorePolicy>(&a.index[base_row], bc0);
            st_u64<StorePolicy>(&a.ram_trace[base_row],
                                static_cast<uint64_t>(ram0) |
                                    (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<StorePolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<StorePolicy>(&a.digits_lo[base_row], dl0);
                st_u64<StorePolicy>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<StorePolicy>(&a.words[c][base_row + 1ull], s_w[c][r1][sw]);
            }
            bc1 = s_bc[r1][sw];
            ram1 = s_ram[r1][sw];
            m1 = s_meta[r1][sw];
            st_u32<StorePolicy>(&a.index[base_row + 1ull], bc1);
            st_u64<StorePolicy>(&a.ram_trace[base_row + 1ull],
                                static_cast<uint64_t>(ram1) |
                                    (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<StorePolicy>(&a.digits_lo[base_row + 1ull],
                                    pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<StorePolicy>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<StorePolicy>(&a.digits_hi[base_row + 1ull], dh1);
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
          if (both_vec) {
            const bool b0p0 = (batch == 0u && p == 0u);
            st_u4_u64<StorePolicy>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
            st_u4_u64<StorePolicy>(&a.words[7][base_row], b0p0 ? 0ull : w7_0, b0p0 ? 0ull : w7_1);
          } else {
            if (r0 < cnt && (batch + r0 >= 1u)) st_u64<StorePolicy>(&a.words[6][base_row], w6_0);
            if (r1 < cnt && (batch + r1 >= 1u)) {
              st_u64<StorePolicy>(&a.words[6][base_row + 1ull], w6_1);
            }
            if (r0 < cnt && (batch + r0 >= 2u)) st_u64<StorePolicy>(&a.words[7][base_row], w7_0);
            if (r1 < cnt && (batch + r1 >= 2u)) {
              st_u64<StorePolicy>(&a.words[7][base_row + 1ull], w7_1);
            }
          }
        }
      }
    }

    // 2b. Dedicated low-register BitsRow flush: 4 segments/iter (8 lanes/seg),
    //     256B contiguous st_u4 bursts per segment (512B per warp store).
    {
      const unsigned group_id = tid >> 3;  // 0..3
      const unsigned r = tid & 7u;         // 0..7
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 4u) {
        const unsigned s = s_base + group_id;
        const unsigned sw = s ^ ((r >> 1) << 3);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 8u) ? (s_rows - batch) : 8u)
                                 : 0u;
        const bool active = r < cnt;
        uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
        uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        if (active) {
          inc_v = s_w[5][r][sw];
          const uint32_t bc_v = s_bc[r][sw];
          const uint32_t ram_v = s_ram[r][sw];
          const uint16_t meta_v = s_meta[r][sw];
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
          apply_bit_chunks_v2<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                         b1_0, b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks_v2<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
          }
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
            st_u4_u64<StorePolicy>(
                a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
            if ((sub >> 1) < g_cnt) {
              const uint64_t oa = (sub & 1u) ? p2 : p0;
              const uint64_t ob = (sub & 1u) ? p3 : p1;
              st_u4_u64<StorePolicy>(
                  a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
            }
          }
        }
      }
    }
    __syncwarp();
  }

  finish_warp_seg<Delayed, EmitSidecars>(a, seg_idx, in_grid, tid, regs, st, prev_addr, prev_ft1,
                                         prev_ft2, track_sel ? s_sel : nullptr);
}

// XOR swizzle for s_bc[8][32] that is bank-conflict-free for ALL 3 access patterns:
//   (1) replay write (s = tid, fixed r8),
//   (2) 4-row read (s = s_base + 0..15, p4 = 0..1, fixed bc_half),
//   (3) 8-row index flush (s = s_base + 0..7, p8 = 0..3).
__device__ __forceinline__ unsigned swizzle_bc8(unsigned s, unsigned r8) {
  return s ^ ((r8 & 2u) << 3) ^ ((r8 & 4u) << 1);
}

// ============================================================================
// Candidate 23/24: Single-Pass K=4 (u64) + K=8 (index) All-SMEM, 6 Warps/SM!
//   SMEM = 16,128 B (16 KB aligned -> 6 * 16,384 = 98,304 <= 101,376 B -> 6w/SM!)
//   Every output writes 100% full 32B / 128B sectors (zero partial-sector amp).
// ============================================================================
template <bool Delayed, bool TwoSheets, int StorePolicy>
__global__ void __launch_bounds__(kWarpThreads, 6)
    v2_k4idx8_6w_vec_kernel(const __grid_constant__ ExecArgs a, const uint32_t* seg_order) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w[6][4][kWarpThreads];
  __shared__ uint32_t s_bc[8][kWarpThreads];
  __shared__ uint32_t s_ram[4][kWarpThreads];
  __shared__ uint16_t s_meta[4][kWarpThreads];
  __shared__ uint32_t s_sel[kSelectorRows];

  const unsigned tid = threadIdx.x;
  const bool track_sel = a.selector_counts != nullptr;
  if (track_sel) {
    s_sel[tid] = 0u;
    s_sel[tid + 32u] = 0u;
    __syncwarp();
  }

  const uint32_t launch_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = launch_idx < a.segment_count;
  const uint32_t seg_idx =
      in_grid ? ((seg_order != nullptr) ? seg_order[launch_idx] : launch_idx) : 0u;

  WarpRegFile regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool do_digits = a.digits_lo != nullptr;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 4u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;
    const unsigned bc_half = batch & 4u;  // 0 or 4

    // 1. Replay 4 consecutive steps per segment.
    for (uint32_t r = 0; r < 4u; ++r) {
      const uint32_t local_row = batch + r;
      bool ok_step = false;
      uint32_t sel_v = 0u;
      if (!st.faulted && local_row < st.rows) {
        StepRowV2 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v2<true>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
        } else {
          const unsigned sw4 = tid ^ ((r >> 1) << 4);
          s_w[0][r][sw4] = row.rs1;
          s_w[1][r][sw4] = row.rs2;
          s_w[2][r][sw4] = row.rd_pre;
          s_w[3][r][sw4] = row.ram_read;
          s_w[4][r][sw4] = row.next_pc;
          s_w[5][r][sw4] = row.inc;
          s_bc[bc_half + r][swizzle_bc8(tid, bc_half + r)] = row.bc_index;
          s_ram[r][sw4] = row.ram_index;
          s_meta[r][sw4] = row.meta;
          sel_v = (row.meta >> 10) & 63u;
          ok_step = true;
          if constexpr (Delayed) {
            prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
            prev_ft2 = prev_ft1;
            prev_ft1 = row.fall_through;
          }
        }
      }
      if (track_sel) accumulate_warp_selector(s_sel, tid, ok_step, sel_v);
    }

    __syncwarp();

    // 2a. Vectorized 16B (st_u4) flush of words[0..7], ram_trace, digits:
    //     2 lanes per segment -> 16 segments in parallel -> ONLY 2 iterations! (32B full sectors)
    {
      const unsigned seg_off = tid >> 1;  // 0..15
      const unsigned p = tid & 1u;        // 0..1 -> rows 2p, 2p+1
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;

      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 16u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw4 = s ^ (p << 4);
        const unsigned sw_bc = swizzle_bc8(s, bc_half + r0);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 4u) ? (s_rows - batch) : 4u)
                                 : 0u;
        const bool both_vec = ((s_out & 1u) == 0u) && (r1 < cnt);
        const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;

        uint32_t bc0 = 0, bc1 = 0, ram0 = 0, ram1 = 0;
        uint16_t m0 = 0, m1 = 0;
        if (both_vec) {
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) {
            st_u4_u64<StorePolicy>(&a.words[c][base_row], s_w[c][r0][sw4], s_w[c][r1][sw4]);
          }
          bc0 = s_bc[bc_half + r0][sw_bc];
          bc1 = s_bc[bc_half + r1][sw_bc];
          ram0 = s_ram[r0][sw4];
          ram1 = s_ram[r1][sw4];
          m0 = s_meta[r0][sw4];
          m1 = s_meta[r1][sw4];
          const uint64_t rt0 =
              static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63);
          const uint64_t rt1 =
              static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63);
          st_u4_u64<StorePolicy>(&a.ram_trace[base_row], rt0, rt1);
          if (do_digits) {
            if (!wide_digits) {
              st_u4_u64<StorePolicy>(&a.digits_lo[base_row],
                                     pack_digits_lo_only(a, bc0, ram0, m0),
                                     pack_digits_lo_only(a, bc1, ram1, m1));
            } else {
              uint64_t dl0, dh0, dl1, dh1;
              pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
              pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
              st_u4_u64<StorePolicy>(&a.digits_lo[base_row], dl0, dl1);
              st_u4_u64<StorePolicy>(&a.digits_hi[base_row], dh0, dh1);
            }
          }
        } else {
          if (r0 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) st_u64<StorePolicy>(&a.words[c][base_row], s_w[c][r0][sw4]);
            bc0 = s_bc[bc_half + r0][sw_bc];
            ram0 = s_ram[r0][sw4];
            m0 = s_meta[r0][sw4];
            st_u64<StorePolicy>(&a.ram_trace[base_row],
                                static_cast<uint64_t>(ram0) |
                                    (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<StorePolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<StorePolicy>(&a.digits_lo[base_row], dl0);
                st_u64<StorePolicy>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<StorePolicy>(&a.words[c][base_row + 1ull], s_w[c][r1][sw4]);
            }
            bc1 = s_bc[bc_half + r1][sw_bc];
            ram1 = s_ram[r1][sw4];
            m1 = s_meta[r1][sw4];
            st_u64<StorePolicy>(&a.ram_trace[base_row + 1ull],
                                static_cast<uint64_t>(ram1) |
                                    (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<StorePolicy>(&a.digits_lo[base_row + 1ull],
                                    pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<StorePolicy>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<StorePolicy>(&a.digits_hi[base_row + 1ull], dh1);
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
          const uint64_t sh_addr = __shfl_up_sync(kFullMask, oa1, 1, 2);
          const uint64_t sh_ft0 = __shfl_up_sync(kFullMask, ft0, 1, 2);
          const uint64_t sh_ft1 = __shfl_up_sync(kFullMask, ft1, 1, 2);
          const uint64_t w6_0 = (p == 0u) ? c_addr : sh_addr;
          const uint64_t w6_1 = oa0;
          const uint64_t w7_0 = (p == 0u) ? c_ft2 : sh_ft0;
          const uint64_t w7_1 = (p == 0u) ? c_ft1 : sh_ft1;
          if (both_vec) {
            const bool b0p0 = (batch == 0u && p == 0u);
            st_u4_u64<StorePolicy>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
            st_u4_u64<StorePolicy>(&a.words[7][base_row], b0p0 ? 0ull : w7_0, b0p0 ? 0ull : w7_1);
          } else {
            if (r0 < cnt && (batch + r0 >= 1u)) st_u64<StorePolicy>(&a.words[6][base_row], w6_0);
            if (r1 < cnt && (batch + r1 >= 1u)) {
              st_u64<StorePolicy>(&a.words[6][base_row + 1ull], w6_1);
            }
            if (r0 < cnt && (batch + r0 >= 2u)) st_u64<StorePolicy>(&a.words[7][base_row], w7_0);
            if (r1 < cnt && (batch + r1 >= 2u)) {
              st_u64<StorePolicy>(&a.words[7][base_row + 1ull], w7_1);
            }
          }
        }
      }
    }

    // 2b. Flush index (`uint32_t`) every 2nd batch (or final batch) as 32B FULL SECTORS!
    if (bc_half != 0u || (batch + 4u) >= warp_max_rows) {
      const uint32_t batch8 = (bc_half != 0u) ? (batch - 4u) : batch;
      const uint32_t max8 = (bc_half != 0u) ? 8u : 4u;
      const unsigned seg_off = tid >> 2;  // 0..7
      const unsigned p8 = tid & 3u;       // 0..3 -> rows 2*p8, 2*p8+1
      const unsigned r0 = p8 << 1;
      const unsigned r1 = r0 | 1u;
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw = swizzle_bc8(s, r0);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt8 = (!s_fault && batch8 < s_rows)
                                  ? ((s_rows - batch8 < max8) ? (s_rows - batch8) : max8)
                                  : 0u;
        const uint64_t row_i = static_cast<uint64_t>(s_out) + batch8 + r0;
        if (((s_out & 1u) == 0u) && r1 < cnt8) {
          st_u2_u32<StorePolicy>(&a.index[row_i], s_bc[r0][sw], s_bc[r1][sw]);
        } else {
          if (r0 < cnt8) st_u32<StorePolicy>(&a.index[row_i], s_bc[r0][sw]);
          if (r1 < cnt8) st_u32<StorePolicy>(&a.index[row_i + 1ull], s_bc[r1][sw]);
        }
      }
    }

    // 2c. BitsRow flush: 8 segments/iter (4 lanes/seg), 2 passes of 4 segments -> 128B full lines.
    {
      const unsigned group_id = tid >> 2;  // 0..7
      const unsigned r = tid & 3u;         // 0..3
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
        const unsigned s = s_base + group_id;
        const unsigned sw4 = s ^ ((r >> 1) << 4);
        const unsigned sw_bc = swizzle_bc8(s, bc_half + r);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 4u) ? (s_rows - batch) : 4u)
                                 : 0u;
        uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
        uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        if (r < cnt) {
          inc_v = s_w[5][r][sw4];
          const uint32_t bc_v = s_bc[bc_half + r][sw_bc];
          const uint32_t ram_v = s_ram[r][sw4];
          const uint16_t meta_v = s_meta[r][sw4];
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
          apply_bit_chunks_v2<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                         b1_0, b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks_v2<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
          }
        }
#pragma unroll
        for (unsigned pair = 0; pair < 2u; ++pair) {
          const unsigned seg_slot = tid >> 3;
          const unsigned sub = tid & 7u;
          const unsigned g = pair * 4u + seg_slot;
          const unsigned src_lane = g * 4u + (sub >> 1);
          const uint32_t g_base = __shfl_sync(kFullMask, s_out, g * 4u);
          const uint32_t g_cnt = __shfl_sync(kFullMask, cnt, g * 4u);
          const uint64_t q0 = __shfl_sync(kFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kFullMask, b0_3, src_lane);
          if ((sub >> 1) < g_cnt) {
            const uint64_t oa = (sub & 1u) ? q2 : q0;
            const uint64_t ob = (sub & 1u) ? q3 : q1;
            st_u4_u64<StorePolicy>(
                a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
            if ((sub >> 1) < g_cnt) {
              const uint64_t oa = (sub & 1u) ? p2 : p0;
              const uint64_t ob = (sub & 1u) ? p3 : p1;
              st_u4_u64<StorePolicy>(
                  a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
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

// Helper: flush one 64-bit column staged in thread-private `vals[4]` via 1KB `s_xpose[4][32]`.
template <int StorePolicy>
__device__ __forceinline__ void flush_reg_col4(uint64_t* dst, uint64_t (&s_xpose)[4][kWarpThreads],
                                               unsigned tid, uint32_t out_base, uint32_t rows,
                                               bool faulted, uint32_t batch, uint64_t v0,
                                               uint64_t v1, uint64_t v2, uint64_t v3) {
  const unsigned sw0 = tid;
  const unsigned sw2 = tid ^ 16u;
  s_xpose[0][sw0] = v0;
  s_xpose[1][sw0] = v1;
  s_xpose[2][sw2] = v2;
  s_xpose[3][sw2] = v3;
  __syncwarp();
  const unsigned seg_off = tid >> 1;
  const unsigned p = tid & 1u;
  const unsigned r0 = p << 1;
  const unsigned r1 = r0 | 1u;
  for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 16u) {
    const unsigned s = s_base + seg_off;
    const unsigned sw = s ^ (p << 4);
    const uint32_t s_out = __shfl_sync(kFullMask, out_base, s);
    const uint32_t s_rows = __shfl_sync(kFullMask, rows, s);
    const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(faulted), s);
    const uint32_t cnt = (!s_fault && batch < s_rows)
                             ? ((s_rows - batch < 4u) ? (s_rows - batch) : 4u)
                             : 0u;
    const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;
    if (((s_out & 1u) == 0u) && (r1 < cnt)) {
      st_u4_u64<StorePolicy>(&dst[base_row], s_xpose[r0][sw], s_xpose[r1][sw]);
    } else {
      if (r0 < cnt) st_u64<StorePolicy>(&dst[base_row], s_xpose[r0][sw]);
      if (r1 < cnt) st_u64<StorePolicy>(&dst[base_row + 1ull], s_xpose[r1][sw]);
    }
  }
  __syncwarp();
}

// ============================================================================
// Candidate 25/26/29/30/31: Single-Pass K=4 + idx8 REGISTER-STAGED, 8 Warps/SM!!
//   SMEM = 11,264 B (11 KB -> 8 * 11,264 = 90,112 <= 101,376 B -> 8 WARPS/SM!!)
//   w0..w5 staged in 48 thread-private registers during replay (ZERO SMEM writes),
//   flushed column-by-column through 1 KB s_xpose[4][32] as 32B full sectors!
// ============================================================================
template <bool Delayed, bool TwoSheets, int StorePolicy>
__global__ void __launch_bounds__(kWarpThreads, 8)
    v2_k4idx8_8w_reg_kernel(const __grid_constant__ ExecArgs a, const uint32_t* seg_order) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_xpose[4][kWarpThreads];
  __shared__ uint64_t s_aux[4][kWarpThreads];  // ram:32 | (meta:16 << 32)
  __shared__ uint32_t s_bc[8][kWarpThreads];
  __shared__ uint32_t s_sel[kSelectorRows];

  const unsigned tid = threadIdx.x;
  const bool track_sel = a.selector_counts != nullptr;
  if (track_sel) {
    s_sel[tid] = 0u;
    s_sel[tid + 32u] = 0u;
    __syncwarp();
  }

  const uint32_t launch_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = launch_idx < a.segment_count;
  const uint32_t seg_idx =
      in_grid ? ((seg_order != nullptr) ? seg_order[launch_idx] : launch_idx) : 0u;

  WarpRegFile regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool do_digits = a.digits_lo != nullptr;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 4u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;
    const unsigned bc_half = batch & 4u;

    uint64_t w0[4], w1[4], w2[4], w3[4], w4[4], w5[4];
#pragma unroll
    for (unsigned r = 0; r < 4u; ++r) {
      w0[r] = w1[r] = w2[r] = w3[r] = w4[r] = w5[r] = 0;
    }

    // 1. Replay 4 steps into thread-private registers (+ s_aux & s_bc in SMEM).
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
      const uint32_t local_row = batch + r;
      bool ok_step = false;
      uint32_t sel_v = 0u;
      if (!st.faulted && local_row < st.rows) {
        StepRowV2 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v2<true>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
        } else {
          w0[r] = row.rs1;
          w1[r] = row.rs2;
          w2[r] = row.rd_pre;
          w3[r] = row.ram_read;
          w4[r] = row.next_pc;
          w5[r] = row.inc;
          const unsigned sw4 = tid ^ ((r >> 1) << 4);
          s_aux[r][sw4] =
              static_cast<uint64_t>(row.ram_index) | (static_cast<uint64_t>(row.meta) << 32);
          s_bc[bc_half + r][swizzle_bc8(tid, bc_half + r)] = row.bc_index;
          sel_v = (row.meta >> 10) & 63u;
          ok_step = true;
          if constexpr (Delayed) {
            prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
            prev_ft2 = prev_ft1;
            prev_ft1 = row.fall_through;
          }
        }
      }
      if (track_sel) accumulate_warp_selector(s_sel, tid, ok_step, sel_v);
    }

    // 2a. Flush words[0..4] through 1 KB s_xpose[4][32] as 32B full sectors.
    flush_reg_col4<StorePolicy>(a.words[0], s_xpose, tid, st.out_base, st.rows, st.faulted, batch,
                                w0[0], w0[1], w0[2], w0[3]);
    flush_reg_col4<StorePolicy>(a.words[1], s_xpose, tid, st.out_base, st.rows, st.faulted, batch,
                                w1[0], w1[1], w1[2], w1[3]);
    flush_reg_col4<StorePolicy>(a.words[2], s_xpose, tid, st.out_base, st.rows, st.faulted, batch,
                                w2[0], w2[1], w2[2], w2[3]);
    flush_reg_col4<StorePolicy>(a.words[3], s_xpose, tid, st.out_base, st.rows, st.faulted, batch,
                                w3[0], w3[1], w3[2], w3[3]);
    flush_reg_col4<StorePolicy>(a.words[4], s_xpose, tid, st.out_base, st.rows, st.faulted, batch,
                                w4[0], w4[1], w4[2], w4[3]);

    // 2b. Stage w5 (inc) into s_xpose[4][32] and KEEP it there for both words[5] AND bits0!
    {
      const unsigned sw0 = tid;
      const unsigned sw2 = tid ^ 16u;
      s_xpose[0][sw0] = w5[0];
      s_xpose[1][sw0] = w5[1];
      s_xpose[2][sw2] = w5[2];
      s_xpose[3][sw2] = w5[3];
    }
    __syncwarp();

    // Flush words[5], ram_trace, digits, words[6..7] in one 2-iteration vectorized sweep.
    {
      const unsigned seg_off = tid >> 1;
      const unsigned p = tid & 1u;
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 16u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw4 = s ^ (p << 4);
        const unsigned sw_bc = swizzle_bc8(s, bc_half + r0);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 4u) ? (s_rows - batch) : 4u)
                                 : 0u;
        const bool both_vec = ((s_out & 1u) == 0u) && (r1 < cnt);
        const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;

        uint32_t bc0 = 0, bc1 = 0, ram0 = 0, ram1 = 0;
        uint16_t m0 = 0, m1 = 0;
        if (both_vec) {
          st_u4_u64<StorePolicy>(&a.words[5][base_row], s_xpose[r0][sw4], s_xpose[r1][sw4]);
          const uint64_t aux0 = s_aux[r0][sw4];
          const uint64_t aux1 = s_aux[r1][sw4];
          ram0 = static_cast<uint32_t>(aux0);
          ram1 = static_cast<uint32_t>(aux1);
          m0 = static_cast<uint16_t>(aux0 >> 32);
          m1 = static_cast<uint16_t>(aux1 >> 32);
          bc0 = s_bc[bc_half + r0][sw_bc];
          bc1 = s_bc[bc_half + r1][sw_bc];
          st_u4_u64<StorePolicy>(
              &a.ram_trace[base_row],
              static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
              static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
          if (do_digits) {
            if (!wide_digits) {
              st_u4_u64<StorePolicy>(&a.digits_lo[base_row],
                                     pack_digits_lo_only(a, bc0, ram0, m0),
                                     pack_digits_lo_only(a, bc1, ram1, m1));
            } else {
              uint64_t dl0, dh0, dl1, dh1;
              pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
              pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
              st_u4_u64<StorePolicy>(&a.digits_lo[base_row], dl0, dl1);
              st_u4_u64<StorePolicy>(&a.digits_hi[base_row], dh0, dh1);
            }
          }
        } else {
          if (r0 < cnt) {
            st_u64<StorePolicy>(&a.words[5][base_row], s_xpose[r0][sw4]);
            const uint64_t aux0 = s_aux[r0][sw4];
            ram0 = static_cast<uint32_t>(aux0);
            m0 = static_cast<uint16_t>(aux0 >> 32);
            bc0 = s_bc[bc_half + r0][sw_bc];
            st_u64<StorePolicy>(&a.ram_trace[base_row],
                                static_cast<uint64_t>(ram0) |
                                    (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<StorePolicy>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<StorePolicy>(&a.digits_lo[base_row], dl0);
                st_u64<StorePolicy>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
            st_u64<StorePolicy>(&a.words[5][base_row + 1ull], s_xpose[r1][sw4]);
            const uint64_t aux1 = s_aux[r1][sw4];
            ram1 = static_cast<uint32_t>(aux1);
            m1 = static_cast<uint16_t>(aux1 >> 32);
            bc1 = s_bc[bc_half + r1][sw_bc];
            st_u64<StorePolicy>(&a.ram_trace[base_row + 1ull],
                                static_cast<uint64_t>(ram1) |
                                    (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<StorePolicy>(&a.digits_lo[base_row + 1ull],
                                    pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<StorePolicy>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<StorePolicy>(&a.digits_hi[base_row + 1ull], dh1);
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
          const uint64_t sh_addr = __shfl_up_sync(kFullMask, oa1, 1, 2);
          const uint64_t sh_ft0 = __shfl_up_sync(kFullMask, ft0, 1, 2);
          const uint64_t sh_ft1 = __shfl_up_sync(kFullMask, ft1, 1, 2);
          const uint64_t w6_0 = (p == 0u) ? c_addr : sh_addr;
          const uint64_t w6_1 = oa0;
          const uint64_t w7_0 = (p == 0u) ? c_ft2 : sh_ft0;
          const uint64_t w7_1 = (p == 0u) ? c_ft1 : sh_ft1;
          if (both_vec) {
            const bool b0p0 = (batch == 0u && p == 0u);
            st_u4_u64<StorePolicy>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
            st_u4_u64<StorePolicy>(&a.words[7][base_row], b0p0 ? 0ull : w7_0, b0p0 ? 0ull : w7_1);
          } else {
            if (r0 < cnt && (batch + r0 >= 1u)) st_u64<StorePolicy>(&a.words[6][base_row], w6_0);
            if (r1 < cnt && (batch + r1 >= 1u)) {
              st_u64<StorePolicy>(&a.words[6][base_row + 1ull], w6_1);
            }
            if (r0 < cnt && (batch + r0 >= 2u)) st_u64<StorePolicy>(&a.words[7][base_row], w7_0);
            if (r1 < cnt && (batch + r1 >= 2u)) {
              st_u64<StorePolicy>(&a.words[7][base_row + 1ull], w7_1);
            }
          }
        }
      }
    }

    // 2c. Flush index every 2nd batch (32B full sectors).
    if (bc_half != 0u || (batch + 4u) >= warp_max_rows) {
      const uint32_t batch8 = (bc_half != 0u) ? (batch - 4u) : batch;
      const uint32_t max8 = (bc_half != 0u) ? 8u : 4u;
      const unsigned seg_off = tid >> 2;
      const unsigned p8 = tid & 3u;
      const unsigned r0 = p8 << 1;
      const unsigned r1 = r0 | 1u;
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw = swizzle_bc8(s, r0);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt8 = (!s_fault && batch8 < s_rows)
                                  ? ((s_rows - batch8 < max8) ? (s_rows - batch8) : max8)
                                  : 0u;
        const uint64_t row_i = static_cast<uint64_t>(s_out) + batch8 + r0;
        if (((s_out & 1u) == 0u) && r1 < cnt8) {
          st_u2_u32<StorePolicy>(&a.index[row_i], s_bc[r0][sw], s_bc[r1][sw]);
        } else {
          if (r0 < cnt8) st_u32<StorePolicy>(&a.index[row_i], s_bc[r0][sw]);
          if (r1 < cnt8) st_u32<StorePolicy>(&a.index[row_i + 1ull], s_bc[r1][sw]);
        }
      }
    }

    // 2d. BitsRow flush using s_xpose (inc), s_aux (ram+meta), s_bc (bc).
    {
      const unsigned group_id = tid >> 2;
      const unsigned r = tid & 3u;
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
        const unsigned s = s_base + group_id;
        const unsigned sw4 = s ^ ((r >> 1) << 4);
        const unsigned sw_bc = swizzle_bc8(s, bc_half + r);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 4u) ? (s_rows - batch) : 4u)
                                 : 0u;
        uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
        uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        if (r < cnt) {
          inc_v = s_xpose[r][sw4];
          const uint64_t aux_v = s_aux[r][sw4];
          const uint32_t ram_v = static_cast<uint32_t>(aux_v);
          const uint16_t meta_v = static_cast<uint16_t>(aux_v >> 32);
          const uint32_t bc_v = s_bc[bc_half + r][sw_bc];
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
          apply_bit_chunks_v2<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                         b1_0, b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks_v2<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
          }
        }
#pragma unroll
        for (unsigned pair = 0; pair < 2u; ++pair) {
          const unsigned seg_slot = tid >> 3;
          const unsigned sub = tid & 7u;
          const unsigned g = pair * 4u + seg_slot;
          const unsigned src_lane = g * 4u + (sub >> 1);
          const uint32_t g_base = __shfl_sync(kFullMask, s_out, g * 4u);
          const uint32_t g_cnt = __shfl_sync(kFullMask, cnt, g * 4u);
          const uint64_t q0 = __shfl_sync(kFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kFullMask, b0_3, src_lane);
          if ((sub >> 1) < g_cnt) {
            const uint64_t oa = (sub & 1u) ? q2 : q0;
            const uint64_t ob = (sub & 1u) ? q3 : q1;
            st_u4_u64<StorePolicy>(
                a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
            if ((sub >> 1) < g_cnt) {
              const uint64_t oa = (sub & 1u) ? p2 : p0;
              const uint64_t ob = (sub & 1u) ? p3 : p1;
              st_u4_u64<StorePolicy>(
                  a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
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

// Helper: flush one 64-bit column staged in thread-private `vals[8]` via 2KB `s_xpose[8][32]`.
template <int StorePolicy>
__device__ __forceinline__ void flush_reg_col8(uint64_t* dst, uint64_t (&s_xpose)[8][kWarpThreads],
                                               unsigned tid, uint32_t out_base, uint32_t rows,
                                               bool faulted, uint32_t batch, const uint64_t vals[8]) {
#pragma unroll
  for (unsigned r = 0; r < 8u; ++r) {
    s_xpose[r][tid ^ ((r >> 1) << 3)] = vals[r];
  }
  __syncwarp();
  const unsigned seg_off = tid >> 2;
  const unsigned p = tid & 3u;
  const unsigned r0 = p << 1;
  const unsigned r1 = r0 | 1u;
  for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
    const unsigned s = s_base + seg_off;
    const unsigned sw = s ^ (p << 3);
    const uint32_t s_out = __shfl_sync(kFullMask, out_base, s);
    const uint32_t s_rows = __shfl_sync(kFullMask, rows, s);
    const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(faulted), s);
    const uint32_t cnt = (!s_fault && batch < s_rows)
                             ? ((s_rows - batch < 8u) ? (s_rows - batch) : 8u)
                             : 0u;
    const uint64_t base_row = static_cast<uint64_t>(s_out) + batch + r0;
    if (((s_out & 1u) == 0u) && (r1 < cnt)) {
      st_u4_u64<StorePolicy>(&dst[base_row], s_xpose[r0][sw], s_xpose[r1][sw]);
    } else {
      if (r0 < cnt) st_u64<StorePolicy>(&dst[base_row], s_xpose[r0][sw]);
      if (r1 < cnt) st_u64<StorePolicy>(&dst[base_row + 1ull], s_xpose[r1][sw]);
    }
  }
  __syncwarp();
}

// ============================================================================
// Candidate 27: Single-Pass K=8 HYBRID (3 cols SMEM + 3 cols Regs) -> 6 Warps/SM!
//   Wait: 2 cols SMEM (s_w2 = 4KB: w0, w1) + 4 cols in regs? Check SMEM:
//   s_regs (7,936) + s_w2 (4,096) + s_bc (1,024) + s_ram (1,024) + s_meta (512) + s_sel (256)
//   = 14,848 B -> rounds to 15,360 B -> 6 * 15,360 = 92,160 <= 101,376 B -> 6 WARPS/SM!
//   Wait: to keep registers well under 255 (0 spills!), put 3 cols in SMEM?
//   3 cols SMEM: 7936 + 6144 + 1024 + 1024 + 512 + 256 = 16,896 B -> 5w/SM (5*17408=87040).
//   Let's use 2 cols SMEM (w0, w1) + 4 cols regs (w2, w3, w4, w5: 64 regs) -> 6w/SM!
// ============================================================================
template <bool Delayed, bool TwoSheets>
__global__ void __launch_bounds__(kWarpThreads, 6)
    v2_k8_6w_hyb_kernel(const __grid_constant__ ExecArgs a, const uint32_t* seg_order) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w2[2][8][kWarpThreads];  // [0]=w0 (reused as xpose), [1]=w1 (reused as inc)
  __shared__ uint32_t s_bc[8][kWarpThreads];
  __shared__ uint32_t s_ram[8][kWarpThreads];
  __shared__ uint16_t s_meta[8][kWarpThreads];
  __shared__ uint32_t s_sel[kSelectorRows];

  const unsigned tid = threadIdx.x;
  const bool track_sel = a.selector_counts != nullptr;
  if (track_sel) {
    s_sel[tid] = 0u;
    s_sel[tid + 32u] = 0u;
    __syncwarp();
  }

  const uint32_t launch_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = launch_idx < a.segment_count;
  const uint32_t seg_idx =
      in_grid ? ((seg_order != nullptr) ? seg_order[launch_idx] : launch_idx) : 0u;

  WarpRegFile regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool do_digits = a.digits_lo != nullptr;
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 8u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;

    uint64_t r_w2[8], r_w3[8], r_w4[8], r_w5[8];
#pragma unroll
    for (unsigned r = 0; r < 8u; ++r) r_w2[r] = r_w3[r] = r_w4[r] = r_w5[r] = 0;

#pragma unroll
    for (uint32_t r = 0; r < 8u; ++r) {
      const uint32_t local_row = batch + r;
      bool ok_step = false;
      uint32_t sel_v = 0u;
      if (!st.faulted && local_row < st.rows) {
        StepRowV2 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v2<true>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
        } else {
          const unsigned sw = tid ^ ((r >> 1) << 3);
          s_w2[0][r][sw] = row.rs1;
          s_w2[1][r][sw] = row.rs2;
          r_w2[r] = row.rd_pre;
          r_w3[r] = row.ram_read;
          r_w4[r] = row.next_pc;
          r_w5[r] = row.inc;
          s_bc[r][sw] = row.bc_index;
          s_ram[r][sw] = row.ram_index;
          s_meta[r][sw] = row.meta;
          sel_v = (row.meta >> 10) & 63u;
          ok_step = true;
          if constexpr (Delayed) {
            prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
            prev_ft2 = prev_ft1;
            prev_ft1 = row.fall_through;
          }
        }
      }
      if (track_sel) accumulate_warp_selector(s_sel, tid, ok_step, sel_v);
    }

    __syncwarp();

    // Flush w0, w1, index, ram_trace, digits, w6, w7 from SMEM first.
    {
      const unsigned seg_off = tid >> 2;
      const unsigned p = tid & 3u;
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
        const unsigned s = s_base + seg_off;
        const unsigned sw = s ^ (p << 3);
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
          st_u4_u64<0>(&a.words[0][base_row], s_w2[0][r0][sw], s_w2[0][r1][sw]);
          st_u4_u64<0>(&a.words[1][base_row], s_w2[1][r0][sw], s_w2[1][r1][sw]);
          bc0 = s_bc[r0][sw];
          bc1 = s_bc[r1][sw];
          ram0 = s_ram[r0][sw];
          ram1 = s_ram[r1][sw];
          m0 = s_meta[r0][sw];
          m1 = s_meta[r1][sw];
          st_u2_u32<0>(&a.index[base_row], bc0, bc1);
          st_u4_u64<0>(&a.ram_trace[base_row],
                       static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
                       static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
          if (do_digits) {
            if (!wide_digits) {
              st_u4_u64<0>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0),
                           pack_digits_lo_only(a, bc1, ram1, m1));
            } else {
              uint64_t dl0, dh0, dl1, dh1;
              pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
              pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
              st_u4_u64<0>(&a.digits_lo[base_row], dl0, dl1);
              st_u4_u64<0>(&a.digits_hi[base_row], dh0, dh1);
            }
          }
        } else {
          if (r0 < cnt) {
            st_u64<0>(&a.words[0][base_row], s_w2[0][r0][sw]);
            st_u64<0>(&a.words[1][base_row], s_w2[1][r0][sw]);
            bc0 = s_bc[r0][sw];
            ram0 = s_ram[r0][sw];
            m0 = s_meta[r0][sw];
            st_u32<0>(&a.index[base_row], bc0);
            st_u64<0>(&a.ram_trace[base_row],
                      static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<0>(&a.digits_lo[base_row], pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<0>(&a.digits_lo[base_row], dl0);
                st_u64<0>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
            st_u64<0>(&a.words[0][base_row + 1ull], s_w2[0][r1][sw]);
            st_u64<0>(&a.words[1][base_row + 1ull], s_w2[1][r1][sw]);
            bc1 = s_bc[r1][sw];
            ram1 = s_ram[r1][sw];
            m1 = s_meta[r1][sw];
            st_u32<0>(&a.index[base_row + 1ull], bc1);
            st_u64<0>(&a.ram_trace[base_row + 1ull],
                      static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if (do_digits) {
              if (!wide_digits) {
                st_u64<0>(&a.digits_lo[base_row + 1ull], pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<0>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<0>(&a.digits_hi[base_row + 1ull], dh1);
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
          if (both_vec) {
            const bool b0p0 = (batch == 0u && p == 0u);
            st_u4_u64<0>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
            st_u4_u64<0>(&a.words[7][base_row], b0p0 ? 0ull : w7_0, b0p0 ? 0ull : w7_1);
          } else {
            if (r0 < cnt && (batch + r0 >= 1u)) st_u64<0>(&a.words[6][base_row], w6_0);
            if (r1 < cnt && (batch + r1 >= 1u)) st_u64<0>(&a.words[6][base_row + 1ull], w6_1);
            if (r0 < cnt && (batch + r0 >= 2u)) st_u64<0>(&a.words[7][base_row], w7_0);
            if (r1 < cnt && (batch + r1 >= 2u)) st_u64<0>(&a.words[7][base_row + 1ull], w7_1);
          }
        }
      }
    }
    __syncwarp();

    // Flush w2, w3, w4, w5 via s_w2[0] (keep w5 in s_w2[1] for bits0).
    flush_reg_col8<0>(a.words[2], s_w2[0], tid, st.out_base, st.rows, st.faulted, batch, r_w2);
    flush_reg_col8<0>(a.words[3], s_w2[0], tid, st.out_base, st.rows, st.faulted, batch, r_w3);
    flush_reg_col8<0>(a.words[4], s_w2[0], tid, st.out_base, st.rows, st.faulted, batch, r_w4);
    flush_reg_col8<0>(a.words[5], s_w2[1], tid, st.out_base, st.rows, st.faulted, batch, r_w5);

    // BitsRow flush using s_w2[1] (still holds w5 = inc!), s_bc, s_ram, s_meta.
    {
      const unsigned group_id = tid >> 3;
      const unsigned r = tid & 7u;
      for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 4u) {
        const unsigned s = s_base + group_id;
        const unsigned sw = s ^ ((r >> 1) << 3);
        const uint32_t s_out = __shfl_sync(kFullMask, st.out_base, s);
        const uint32_t s_rows = __shfl_sync(kFullMask, st.rows, s);
        const uint32_t s_fault = __shfl_sync(kFullMask, static_cast<uint32_t>(st.faulted), s);
        const uint32_t cnt = (!s_fault && batch < s_rows)
                                 ? ((s_rows - batch < 8u) ? (s_rows - batch) : 8u)
                                 : 0u;
        uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
        uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        if (r < cnt) {
          inc_v = s_w2[1][r][sw];
          const uint32_t bc_v = s_bc[r][sw];
          const uint32_t ram_v = s_ram[r][sw];
          const uint16_t meta_v = s_meta[r][sw];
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
          apply_bit_chunks_v2<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                         b1_0, b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks_v2<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
          }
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
            st_u4_u64<0>(a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa,
                         ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kFullMask, b1_3, src_lane);
            if ((sub >> 1) < g_cnt) {
              const uint64_t oa = (sub & 1u) ? p2 : p0;
              const uint64_t ob = (sub & 1u) ? p3 : p1;
              st_u4_u64<0>(a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull,
                           oa, ob);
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
// Candidate 28: Two-Pass with 4w/SM Pass 1 + uint16_t aux_meta (134MB) + Pass 2
// ============================================================================
__global__ void __launch_bounds__(kWarpThreads, 4)
    v2_pass1_k8_4w_kernel(const __grid_constant__ ExecArgs a, const uint32_t* seg_order,
                          uint16_t* aux_meta16) {
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w[6][8][kWarpThreads];
  __shared__ uint32_t s_bc[8][kWarpThreads];
  __shared__ uint32_t s_ram[8][kWarpThreads];
  __shared__ uint16_t s_meta[8][kWarpThreads];

  const unsigned tid = threadIdx.x;
  const uint32_t launch_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = launch_idx < a.segment_count;
  const uint32_t seg_idx =
      in_grid ? ((seg_order != nullptr) ? seg_order[launch_idx] : launch_idx) : 0u;

  WarpRegFile regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<false>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  const bool zicclsm = a.zicclsm != 0;

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 8u) {
    for (uint32_t r = 0; r < 8u; ++r) {
      const uint32_t local_row = batch + r;
      if (!st.faulted && local_row < st.rows) {
        StepRowV2 row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step_v2<true>(
            a, st.seg, regs, st.rec_counts, st.entry_row + local_row, row_idx, st.pc,
            st.tape_cursor, st.tape_end, st.word_zero, st.port_cursor, st.sc, st.rec_total,
            zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
        } else {
          const unsigned sw = tid ^ ((r >> 1) << 3);
          s_w[0][r][sw] = row.rs1;
          s_w[1][r][sw] = row.rs2;
          s_w[2][r][sw] = row.rd_pre;
          s_w[3][r][sw] = row.ram_read;
          s_w[4][r][sw] = row.next_pc;
          s_w[5][r][sw] = row.inc;
          s_bc[r][sw] = row.bc_index;
          s_ram[r][sw] = row.ram_index;
          s_meta[r][sw] = row.meta;
        }
      }
    }
    __syncwarp();
    const unsigned seg_off = tid >> 2;
    const unsigned p = tid & 3u;
    const unsigned r0 = p << 1;
    const unsigned r1 = r0 | 1u;
    for (unsigned s_base = 0; s_base < kWarpThreads; s_base += 8u) {
      const unsigned s = s_base + seg_off;
      const unsigned sw = s ^ (p << 3);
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
          st_u4_u64<0>(&a.words[c][base_row], s_w[c][r0][sw], s_w[c][r1][sw]);
        }
        st_u2_u32<0>(&a.index[base_row], s_bc[r0][sw], s_bc[r1][sw]);
        const uint16_t m0 = s_meta[r0][sw];
        const uint16_t m1 = s_meta[r1][sw];
        st_u4_u64<0>(
            &a.ram_trace[base_row],
            static_cast<uint64_t>(s_ram[r0][sw]) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
            static_cast<uint64_t>(s_ram[r1][sw]) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
        const uint32_t m01 = static_cast<uint32_t>(m0) | (static_cast<uint32_t>(m1) << 16);
        st_u32<0>(reinterpret_cast<uint32_t*>(&aux_meta16[base_row]), m01);
      } else {
        if (r0 < cnt) {
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) st_u64<0>(&a.words[c][base_row], s_w[c][r0][sw]);
          st_u32<0>(&a.index[base_row], s_bc[r0][sw]);
          const uint16_t m0 = s_meta[r0][sw];
          st_u64<0>(&a.ram_trace[base_row], static_cast<uint64_t>(s_ram[r0][sw]) |
                                                (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
          st_u16<0>(&aux_meta16[base_row], m0);
        }
        if (r1 < cnt) {
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) st_u64<0>(&a.words[c][base_row + 1ull], s_w[c][r1][sw]);
          st_u32<0>(&a.index[base_row + 1ull], s_bc[r1][sw]);
          const uint16_t m1 = s_meta[r1][sw];
          st_u64<0>(&a.ram_trace[base_row + 1ull], static_cast<uint64_t>(s_ram[r1][sw]) |
                                                       (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
          st_u16<0>(&aux_meta16[base_row + 1ull], m1);
        }
      }
    }
    __syncwarp();
  }

  finish_warp_seg<false, true>(a, seg_idx, in_grid, tid, regs, st, 0, 0, 0, nullptr);
}

template <bool Delayed, bool TwoSheets>
__global__ void __launch_bounds__(kPass2Threads)
    v2_pass2_expand16_kernel(const __grid_constant__ ExecArgs a, const uint16_t* aux_meta16) {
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
    apply_bit_chunks_v2<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3, b1_0,
                                   b1_1, b1_2, b1_3);
    if (ram_v != 0u) {
      apply_bit_chunks_v2<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2, b0_3, b1_0,
                                     b1_1, b1_2, b1_3);
    }
  } else if (in_range) {
#pragma unroll
    for (unsigned w = 0; w < 6u; ++w) st_u64<0>(&a.words[w][row], a.padding.words[w]);
    if (a.digits_lo != nullptr) st_u64<0>(&a.digits_lo[row], a.padding.digit_lo);
    if (a.digits_hi != nullptr) st_u64<0>(&a.digits_hi[row], a.padding.digit_hi);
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

// ============================================================================
// Warp-Parallel 2-Bit Tape Unpack Kernel (256-word superblocks, 1 warp/superblock)
//   Format: 8 consecutive 32-word blocks share 1 uint32_t base offset into payload_u16.
//   Tag bits per word: 00 = 0 (0 u16s), 01 = u16 (1 u16), 10 = u32 (2 u16s), 11 = u64 (4 u16s).
// ============================================================================
__global__ void __launch_bounds__(256)
    bjg_unpack_tape_2bit_kernel(const uint64_t* __restrict__ tags,
                                const uint32_t* __restrict__ super_offsets,
                                const uint16_t* __restrict__ payload_u16,
                                uint64_t* __restrict__ out_tape, uint64_t tape_len) {
  const uint32_t warp_id = (blockIdx.x * 256u + threadIdx.x) >> 5;
  const unsigned lane = threadIdx.x & 31u;
  const uint64_t super_word_base = static_cast<uint64_t>(warp_id) * 256ull;
  if (super_word_base >= tape_len) return;

  uint32_t cur_u16 = __ldg(super_offsets + warp_id);
  const uint64_t tag_base = static_cast<uint64_t>(warp_id) * 8ull;

#pragma unroll
  for (unsigned b = 0; b < 8u; ++b) {
    const uint64_t word_idx = super_word_base + static_cast<uint64_t>(b) * 32ull + lane;
    if (super_word_base + static_cast<uint64_t>(b) * 32ull >= tape_len) break;

    const uint64_t tag64 = __ldg(tags + tag_base + b);
    const uint32_t t = static_cast<uint32_t>((tag64 >> (lane * 2u)) & 3ull);
    // Size in u16s: t=0->0, t=1->1, t=2->2, t=3->4.
    const uint32_t sz = (t == 0u) ? 0u : (1u << (t - 1u));

    // Warp inclusive prefix sum of sz (5 cycles).
    uint32_t pref = sz;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t o = __shfl_up_sync(kFullMask, pref, off);
      if (lane >= static_cast<unsigned>(off)) pref += o;
    }
    const uint32_t lane_off = cur_u16 + (pref - sz);
    cur_u16 += __shfl_sync(kFullMask, pref, 31);

    if (word_idx < tape_len) {
      uint64_t val = 0ull;
      if (t == 1u) {
        val = static_cast<uint64_t>(__ldg(payload_u16 + lane_off));
      } else if (t == 2u) {
        const uint64_t h0 = __ldg(payload_u16 + lane_off);
        const uint64_t h1 = __ldg(payload_u16 + lane_off + 1u);
        val = h0 | (h1 << 16);
      } else if (t == 3u) {
        const uint64_t h0 = __ldg(payload_u16 + lane_off);
        const uint64_t h1 = __ldg(payload_u16 + lane_off + 1u);
        const uint64_t h2 = __ldg(payload_u16 + lane_off + 2u);
        const uint64_t h3 = __ldg(payload_u16 + lane_off + 3u);
        val = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
      }
      st_u64<0>(&out_tape[word_idx], val);
    }
  }
}

// Tail helpers matching production fill_padding + fixup_delayed (with st_u4 coalesced padding!).
__global__ void __launch_bounds__(256)
    diag_fixup_delayed_v2_kernel(const __grid_constant__ ExecArgs a) {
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
    const uint64_t base = static_cast<uint64_t>(seg.output_offset);
    if (a.words[6] != nullptr) a.words[6][base] = base >= 1ull ? prev_addr : 0ull;
    if (a.words[7] != nullptr) {
      a.words[7][base] = base >= 2ull ? prev_ft2 : 0ull;
      if (cur.row_count >= 2u) a.words[7][base + 1ull] = base + 1ull >= 2ull ? prev_ft1 : 0ull;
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
    diag_fill_padding_v2_kernel(const __grid_constant__ ExecArgs a) {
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

int launch_tail_passes_v2(const ExecArgs& a, cudaStream_t stream) {
  if (a.padding.enabled != 0 && a.admitted_rows < a.cycles) {
    const uint64_t rem = static_cast<uint64_t>(a.cycles - a.admitted_rows);
    const uint64_t needed = (rem + 255ull) / 256ull;
    const unsigned pad_blocks = static_cast<unsigned>(needed < 65535ull ? needed : 65535ull);
    diag_fill_padding_v2_kernel<<<pad_blocks, 256, 0, stream>>>(a);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  if (a.zicclsm != 0) {
    const unsigned fix_blocks = (a.segment_count + 1u + 255u) / 256u;
    diag_fixup_delayed_v2_kernel<<<fix_blocks, 256, 0, stream>>>(a);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  return int(cudaSuccess);
}

template <typename KernelFn>
void launch_warp_kernel(KernelFn fn, unsigned blocks, const ExecArgs& a, const uint32_t* seg_order,
                        int* out_active, cudaStream_t stream) {
  cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  if (out_active != nullptr) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active, fn, kWarpThreads, 0);
  }
  fn<<<blocks, kWarpThreads, 0, stream>>>(a, seg_order);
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

extern "C" int bjg_exec_unpack_tape_2bit(const uint64_t* tags, const uint32_t* super_offsets,
                                         const uint16_t* payload_u16, uint64_t* out_tape,
                                         uint64_t tape_len, cudaStream_t stream) {
  if (tape_len == 0ull) return int(cudaSuccess);
  if (tags == nullptr || super_offsets == nullptr || out_tape == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t superblocks = (tape_len + 255ull) / 256ull;
  const uint64_t warps_per_block = 8ull;
  const unsigned blocks =
      static_cast<unsigned>((superblocks + warps_per_block - 1ull) / warps_per_block);
  bjg_unpack_tape_2bit_kernel<<<blocks, 256, 0, stream>>>(tags, super_offsets, payload_u16,
                                                          out_tape, tape_len);
  return int(cudaGetLastError());
}

extern "C" int bjg_execute_diag(const ExecArgs* args, uint32_t mode, uint32_t extra_param,
                                const uint32_t* seg_order, uint16_t* aux_meta16,
                                int* out_active_blocks_per_sm, float* out_pass1_ms,
                                float* out_pass2_ms, cudaStream_t stream) {
  if (args == nullptr) return int(cudaErrorInvalidValue);
  const ExecArgs a = *args;
  const unsigned blocks32 = (a.segment_count + kWarpThreads - 1u) / kWarpThreads;
  const bool delayed = a.zicclsm != 0;
  const bool two_sheets = a.two_sheets != 0;
  if (out_pass1_ms != nullptr) *out_pass1_ms = 0.0f;
  if (out_pass2_ms != nullptr) *out_pass2_ms = 0.0f;

  switch (mode) {
    case 20: {
      // K=8 all-SMEM 4w/SM vectorized st_u4. extra_param: 0=emit_sidecars, 1=no_sidecars.
      if (extra_param == 0u) {
        if (delayed && !two_sheets) {
          launch_warp_kernel(v2_k8_4w_vec_kernel<true, false, true, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        } else if (delayed && two_sheets) {
          launch_warp_kernel(v2_k8_4w_vec_kernel<true, true, true, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        } else if (!delayed && !two_sheets) {
          launch_warp_kernel(v2_k8_4w_vec_kernel<false, false, true, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        } else {
          launch_warp_kernel(v2_k8_4w_vec_kernel<false, true, true, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        }
      } else {
        if (delayed && !two_sheets) {
          launch_warp_kernel(v2_k8_4w_vec_kernel<true, false, false, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        } else {
          launch_warp_kernel(v2_k8_4w_vec_kernel<false, false, false, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        }
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes_v2(a, stream);
    }
    case 23: {
      // K=4 + idx8 all-SMEM 6w/SM vectorized st_u4.
      if (delayed && !two_sheets) {
        launch_warp_kernel(v2_k4idx8_6w_vec_kernel<true, false, 0>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      } else if (delayed && two_sheets) {
        launch_warp_kernel(v2_k4idx8_6w_vec_kernel<true, true, 0>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      } else if (!delayed && !two_sheets) {
        launch_warp_kernel(v2_k4idx8_6w_vec_kernel<false, false, 0>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      } else {
        launch_warp_kernel(v2_k4idx8_6w_vec_kernel<false, true, 0>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes_v2(a, stream);
    }
    case 25: {
      // K=4 + idx8 REG-STAGED 8w/SM vectorized st_u4. extra_param = StorePolicy (0=cs, 1=normal, 2=noalloc).
      if (extra_param == 1u) {
        launch_warp_kernel(v2_k4idx8_8w_reg_kernel<true, false, 1>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      } else if (extra_param == 2u) {
        launch_warp_kernel(v2_k4idx8_8w_reg_kernel<true, false, 2>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      } else {
        if (delayed && !two_sheets) {
          launch_warp_kernel(v2_k4idx8_8w_reg_kernel<true, false, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        } else if (delayed && two_sheets) {
          launch_warp_kernel(v2_k4idx8_8w_reg_kernel<true, true, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        } else if (!delayed && !two_sheets) {
          launch_warp_kernel(v2_k4idx8_8w_reg_kernel<false, false, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        } else {
          launch_warp_kernel(v2_k4idx8_8w_reg_kernel<false, true, 0>, blocks32, a, seg_order,
                             out_active_blocks_per_sm, stream);
        }
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes_v2(a, stream);
    }
    case 27: {
      // K=8 HYBRID (2 cols SMEM + 4 cols regs) 6w/SM vectorized st_u4.
      if (delayed && !two_sheets) {
        launch_warp_kernel(v2_k8_6w_hyb_kernel<true, false>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      } else if (delayed && two_sheets) {
        launch_warp_kernel(v2_k8_6w_hyb_kernel<true, true>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      } else if (!delayed && !two_sheets) {
        launch_warp_kernel(v2_k8_6w_hyb_kernel<false, false>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      } else {
        launch_warp_kernel(v2_k8_6w_hyb_kernel<false, true>, blocks32, a, seg_order,
                           out_active_blocks_per_sm, stream);
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes_v2(a, stream);
    }
    case 28: {
      // Two-Pass K=8 4w/SM Pass 1 + uint16_t aux_meta + Pass 2 (with selector_counts).
      if (aux_meta16 == nullptr) return int(cudaErrorInvalidValue);
      cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
      const bool measure_split = (out_pass1_ms != nullptr && out_pass2_ms != nullptr);
      if (measure_split) {
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventCreate(&e2);
        cudaEventRecord(e0, stream);
      }
      cudaFuncSetAttribute(v2_pass1_k8_4w_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      if (out_active_blocks_per_sm != nullptr) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm,
                                                      v2_pass1_k8_4w_kernel, kWarpThreads, 0);
      }
      v2_pass1_k8_4w_kernel<<<blocks32, kWarpThreads, 0, stream>>>(a, seg_order, aux_meta16);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      if (measure_split) cudaEventRecord(e1, stream);

      const unsigned p2_blocks = static_cast<unsigned>(
          (static_cast<uint64_t>(a.cycles) + kPass2Threads - 1ull) / kPass2Threads);
      if (delayed && !two_sheets) {
        v2_pass2_expand16_kernel<true, false><<<p2_blocks, kPass2Threads, 0, stream>>>(a,
                                                                                       aux_meta16);
      } else if (delayed && two_sheets) {
        v2_pass2_expand16_kernel<true, true><<<p2_blocks, kPass2Threads, 0, stream>>>(a,
                                                                                      aux_meta16);
      } else if (!delayed && !two_sheets) {
        v2_pass2_expand16_kernel<false, false><<<p2_blocks, kPass2Threads, 0, stream>>>(a,
                                                                                        aux_meta16);
      } else {
        v2_pass2_expand16_kernel<false, true><<<p2_blocks, kPass2Threads, 0, stream>>>(a,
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
