// Experimental diagnostic and prototype kernels for Box 1 profiling.
// Temporary during experimentation; deleted before final single-path commit.

#include <cstdint>
#include <cuda_runtime.h>

#include "step.cuh"

namespace {

using namespace bjc::exec;

constexpr unsigned kDiagFullMask = 0xffffffffu;
constexpr unsigned kDiagThreads64 = 64u;
constexpr unsigned kDiagThreads32 = 32u;
constexpr unsigned kDiagPass2Threads = 256u;
constexpr unsigned kMaxFastRecs = 8u;

__device__ __forceinline__ void stcs_u64(uint64_t* p, uint64_t v) {
  __stcs(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
}

__device__ __forceinline__ void stcs_u32(uint32_t* p, uint32_t v) {
  __stcs(reinterpret_cast<unsigned int*>(p), static_cast<unsigned int>(v));
}

__device__ __forceinline__ void stcs_u4(uint64_t* p, uint64_t a, uint64_t b) {
  __stcs(reinterpret_cast<uint4*>(p),
         make_uint4(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32),
                    static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32)));
}

template <unsigned Threads>
struct DiagRegFile {
  uint64_t (&table)[31][Threads];
  unsigned tid;

  __device__ __forceinline__ uint64_t get(uint32_t reg) const { return table[reg - 1u][tid]; }
  __device__ __forceinline__ void set(uint32_t reg, uint64_t val) { table[reg - 1u][tid] = val; }
};

__device__ __forceinline__ void diag_latch_fault(ExecFault* fault, uint32_t code, uint32_t segment,
                                                 uint64_t row, uint64_t pc) {
  if (fault == nullptr) return;
  if (atomicCAS(&fault->code, 0u, code) == 0u) {
    fault->segment = segment;
    fault->row = row;
    fault->pc = pc;
  }
}

template <bool TwoSheets>
__device__ __forceinline__ void apply_bit_chunks_branchless(
    const ExecBitChunk* chunks, uint8_t count, uint64_t index, uint64_t& b0_1, uint64_t& b0_2,
    uint64_t& b0_3, uint64_t& b1_0, uint64_t& b1_1, uint64_t& b1_2, uint64_t& b1_3) {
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

// Sparse per-thread record tracker in shared memory (falls back to global
// record_scratch only when a segment has more than `kMaxFastRecs` distinct
// expected domains).
template <unsigned Threads>
struct SparseRecTracker {
  uint32_t (&entries)[kMaxFastRecs][Threads];
  unsigned tid;
  uint32_t num_fast;
  bool use_fast;
  uint16_t* global_counts;

  __device__ __forceinline__ bool init(const ExecArgs& a, const ExecSegment& seg, uint32_t seg_idx) {
    const uint32_t n = seg.rec_end - seg.rec_start;
    global_counts = a.record_scratch + static_cast<uint64_t>(seg_idx) * a.record_scratch_stride;
    if (n <= kMaxFastRecs) {
      use_fast = true;
      num_fast = n;
      int32_t prev_dom = -1;
      uint32_t sum = 0;
      for (uint32_t i = 0; i < n; ++i) {
        const ExecRecordExpect e = a.expected_records[seg.rec_start + i];
        if (static_cast<int32_t>(e.domain) <= prev_dom || e.domain >= a.domain_count) {
          return false;
        }
        prev_dom = static_cast<int32_t>(e.domain);
        sum += e.count;
        entries[i][tid] = (static_cast<uint32_t>(e.domain) << 16) | static_cast<uint32_t>(e.count);
      }
      return sum == seg.rec_total;
    }
    use_fast = false;
    num_fast = 0;
    return true;
  }

  __device__ __forceinline__ bool hit(uint32_t domain, uint32_t domain_count) {
    if (domain >= domain_count) return false;
    if (use_fast) {
      for (uint32_t i = 0; i < num_fast; ++i) {
        const uint32_t v = entries[i][tid];
        if ((v >> 16) == domain) {
          const uint32_t rem = v & 0xffffu;
          if (rem == 0u) return false;
          entries[i][tid] = v - 1u;
          return true;
        }
      }
      return false;
    }
    global_counts[domain] = static_cast<uint16_t>(global_counts[domain] + 1u);
    return true;
  }

  __device__ __forceinline__ bool verify_exit(const ExecArgs& a, const ExecSegment& seg,
                                              uint32_t rec_total) const {
    if (rec_total != seg.rec_total) return false;
    if (use_fast) {
      // Every entry started with sum == seg.rec_total and decremented without
      // underflow exactly rec_total times, so every remaining count is zero.
      return true;
    }
    uint32_t checked_sum = 0;
    int32_t prev_dom = -1;
    for (uint32_t i = seg.rec_start; i < seg.rec_end; ++i) {
      const ExecRecordExpect e = a.expected_records[i];
      if (static_cast<int32_t>(e.domain) <= prev_dom || e.domain >= a.domain_count ||
          global_counts[e.domain] != e.count) {
        return false;
      }
      prev_dom = static_cast<int32_t>(e.domain);
      checked_sum += e.count;
    }
    return checked_sum == seg.rec_total;
  }
};

// ============================================================================
// Single-step execution helper returning compact row fields without storing.
// ============================================================================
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
  uint32_t meta;  // pos:6 | keys_differ:1 | should_branch:1 | jalr_low_bit:1 | is_store:1 | selector<<16
};

template <typename RegFile, typename RecTracker>
__device__ __forceinline__ uint32_t exec_one_step(const ExecArgs& a, RegFile& regs,
                                                  RecTracker& rec_tracker, uint64_t abs_row,
                                                  uint64_t& pc, uint64_t& tape_cursor,
                                                  uint64_t tape_end, uint64_t& word_zero,
                                                  uint32_t& port_cursor, uint32_t port_end,
                                                  uint32_t& rec_total, bool zicclsm,
                                                  StepRow& row_out) {
  const uint64_t pc_off = pc - a.pc_base;
  if (pc < a.pc_base || (pc_off & 3ull) != 0) return kFaultPcOutsideProgram;
  const uint64_t bc_index64 = pc_off >> 2;
  if (bc_index64 >= a.program_extent) return kFaultPcOutsideProgram;

  const ExecInst inst = load_inst(a.program, bc_index64);
  if (inst.op == kOpHalt) return kFaultExitMismatch;
  if (inst.op == kOpInvalid || inst.op == kOpUnsupported ||
      (inst.rs1 | inst.rs2 | inst.rd) >= 32u) {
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

  if (op <= kOpAuipc) {
    switch (op) {
      case kOpNoop:
        break;
      case kOpAdd:
        rd_post = rs1_val + (rs2_val ^ imm);
        write_rd = true;
        break;
      case kOpSub:
        rd_post = rs1_val - rs2_val;
        write_rd = true;
        break;
      case kOpAddw:
        rd_post = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(
            static_cast<uint32_t>(rs1_val) + static_cast<uint32_t>(rs2_val ^ imm))));
        write_rd = true;
        break;
      case kOpSubw:
        rd_post = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(
            static_cast<uint32_t>(rs1_val) - static_cast<uint32_t>(rs2_val))));
        write_rd = true;
        break;
      case kOpAnd:
        rd_post = rs1_val & (rs2_val ^ imm);
        write_rd = true;
        break;
      case kOpOr:
        rd_post = rs1_val | (rs2_val ^ imm);
        write_rd = true;
        break;
      case kOpXor:
        rd_post = rs1_val ^ (rs2_val ^ imm);
        write_rd = true;
        break;
      case kOpSlt: {
        const uint64_t left = rs1_val ^ (1ull << 63);
        const uint64_t right = (rs2_val ^ imm) ^ (1ull << 63);
        const uint64_t diff = left ^ right;
        keys_differ = diff != 0 ? 1u : 0u;
        pos = diff != 0 ? (63u - clz64(diff)) : 0u;
        rd_post =
            (static_cast<int64_t>(rs1_val) < static_cast<int64_t>(rs2_val ^ imm)) ? 1ull : 0ull;
        write_rd = true;
        break;
      }
      case kOpSltu: {
        const uint64_t right = rs2_val ^ imm;
        const uint64_t diff = rs1_val ^ right;
        keys_differ = diff != 0 ? 1u : 0u;
        pos = diff != 0 ? (63u - clz64(diff)) : 0u;
        rd_post = rs1_val < right ? 1ull : 0ull;
        write_rd = true;
        break;
      }
      case kOpSll:
        pos = static_cast<uint32_t>((rs1_val ^ imm) & 63ull);
        rd_post = rs2_val << pos;
        write_rd = true;
        break;
      case kOpSrl:
        pos = static_cast<uint32_t>((rs1_val ^ imm) & 63ull);
        rd_post = rs2_val >> pos;
        write_rd = true;
        break;
      case kOpSra:
        pos = static_cast<uint32_t>((rs1_val ^ imm) & 63ull);
        rd_post = static_cast<uint64_t>(static_cast<int64_t>(rs2_val) >> pos);
        write_rd = true;
        break;
      case kOpSllw:
        pos = static_cast<uint32_t>((rs1_val ^ imm) & 31ull);
        rd_post = static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(rs2_val) << pos)));
        write_rd = true;
        break;
      case kOpSrlw:
        pos = static_cast<uint32_t>((rs1_val ^ imm) & 31ull);
        rd_post = static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(rs2_val) >> pos)));
        write_rd = true;
        break;
      case kOpSraw:
        pos = static_cast<uint32_t>((rs1_val ^ imm) & 31ull);
        rd_post = static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<int32_t>(rs2_val) >> pos));
        write_rd = true;
        break;
      case kOpAuipc:
        rd_post = pc + imm;
        write_rd = true;
        break;
      default:
        break;
    }
  } else if (op <= kOpJalr) {
    switch (op) {
      case kOpBeq:
      case kOpBne: {
        const uint64_t diff = rs1_val ^ rs2_val;
        keys_differ = diff != 0 ? 1u : 0u;
        pos = diff != 0 ? (63u - clz64(diff)) : 0u;
        should_branch = (op == kOpBeq) ? (keys_differ ^ 1u) : keys_differ;
        if (should_branch != 0) {
          next_pc = pc + imm;
          check_self_jump = (next_pc == pc);
        }
        break;
      }
      case kOpBlt:
      case kOpBge: {
        const uint64_t left = rs1_val ^ (1ull << 63);
        const uint64_t right = rs2_val ^ (1ull << 63);
        const uint64_t diff = left ^ right;
        keys_differ = diff != 0 ? 1u : 0u;
        pos = diff != 0 ? (63u - clz64(diff)) : 0u;
        const uint32_t less = (keys_differ != 0 && ((right >> pos) & 1ull) != 0) ? 1u : 0u;
        should_branch = (op == kOpBlt) ? less : (less ^ 1u);
        if (should_branch != 0) {
          next_pc = pc + imm;
          check_self_jump = (next_pc == pc);
        }
        break;
      }
      case kOpBltu:
      case kOpBgeu: {
        const uint64_t diff = rs1_val ^ rs2_val;
        keys_differ = diff != 0 ? 1u : 0u;
        pos = diff != 0 ? (63u - clz64(diff)) : 0u;
        const uint32_t less = (keys_differ != 0 && ((rs2_val >> pos) & 1ull) != 0) ? 1u : 0u;
        should_branch = (op == kOpBltu) ? less : (less ^ 1u);
        if (should_branch != 0) {
          next_pc = pc + imm;
          check_self_jump = (next_pc == pc);
        }
        break;
      }
      case kOpJal:
        next_pc = pc + imm;
        check_self_jump = (next_pc == pc);
        rd_post = fall_through;
        write_rd = true;
        break;
      case kOpJalr: {
        const uint64_t raw = rs2_val + imm;
        jalr_low_bit = static_cast<uint32_t>(raw & 1ull);
        next_pc = raw & ~1ull;
        check_self_jump = (next_pc == pc);
        rd_post = fall_through;
        write_rd = true;
        break;
      }
      default:
        break;
    }
  } else if (op <= kOpSd) {
    const bool is_store = op >= kOpSb;
    uint32_t width = 8u;
    if (op == kOpLb || op == kOpLbu || op == kOpLoad1X0 || op == kOpSb) {
      width = 1u;
    } else if (op == kOpLh || op == kOpLhu || op == kOpLoad2X0 || op == kOpSh) {
      width = 2u;
    } else if (op == kOpLw || op == kOpLwu || op == kOpLoad4X0 || op == kOpSw) {
      width = 4u;
    }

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

    const uint64_t mask = (width == 8u) ? ~0ull : ((1ull << (width * 8u)) - 1ull);
    const uint32_t shift = offset * 8u;

    if (!is_store) {
      uint64_t raw = first >> shift;
      if (straddles) raw |= second << ((8u - offset) * 8u);
      raw &= mask;
      switch (op) {
        case kOpLb:
          rd_post = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw)));
          write_rd = true;
          break;
        case kOpLh:
          rd_post = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw)));
          write_rd = true;
          break;
        case kOpLw:
          rd_post = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw)));
          write_rd = true;
          break;
        case kOpLd:
        case kOpLbu:
        case kOpLhu:
        case kOpLwu:
          rd_post = raw;
          write_rd = true;
          break;
        default:
          break;
      }
    } else {
      const uint64_t val = rd_pre & mask;
      const uint64_t first_post = (first & ~(mask << shift)) | (val << shift);
      if (aligned == a.word_zero_address) word_zero = first_post;
      if (straddles) {
        const uint32_t hi_bits = (offset + width - 8u) * 8u;
        const uint64_t hi_mask = (1ull << hi_bits) - 1ull;
        const uint64_t second_post = (second & ~hi_mask) | (val >> ((8u - offset) * 8u));
        if (aligned + 8ull == a.word_zero_address) word_zero = second_post;
        inc = 0;
      } else {
        inc = first ^ first_post;
      }
    }
  } else if (op == kOpMulM) {
    const binary_jolt_m::Record rec = binary_jolt_m::encode(inst.aux, rs1_val, rs2_val);
    rd_post = rec.rd;
    pos = static_cast<uint32_t>(rec.position & 63ull);
    should_branch = rec.zero_divisor != 0 ? 1u : 0u;
    jalr_low_bit = rec.overflow != 0 ? 1u : 0u;
    keys_differ = rec.keys_differ != 0 ? 1u : 0u;
    write_rd = true;
  } else if (op == kOpClmul) {
    const uint64_t zero = a.clmad_zero;
    const uint64_t lo = bjc::clmad_lo(rs1_val ^ zero, rs2_val ^ zero);
    const uint64_t hi = bjc::clmad_hi(rs1_val ^ zero, rs2_val ^ zero);
    rd_post = (inst.aux == 0) ? lo : (inst.aux == 1) ? hi : ((lo >> 63) | (hi << 1));
    write_rd = true;
  } else if (op == kOpGf128) {
    if (inst.rd < 2 || inst.rd > 30 || (inst.rd & 1u) != 0 || inst.rs1 < 2 || inst.rs1 > 30 ||
        (inst.rs1 & 1u) != 0 || inst.rs2 < 2 || inst.rs2 > 30 || (inst.rs2 & 1u) != 0) {
      return kFaultBinaryRegisterPair;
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
    regs.set(inst.rd + 1u, res.hi);
    rd_post = res.lo;
    write_rd = true;
  } else if (op == kOpPortCall) {
    if (inst.aux > 3u) return kFaultInvalidInstruction;
    uint64_t writer_base = 0;
    uint32_t writer_words = 0;
    uint32_t total_tape_words = 0;
    if (!resolve_port_call(inst.aux, regs, writer_base, writer_words, total_tape_words)) {
      return kFaultOutOfBounds;
    }
    if (tape_cursor + total_tape_words > tape_end) return kFaultTapeExhausted;
    tape_cursor += total_tape_words;
    if (port_cursor >= port_end) return kFaultPortOutput;
    const ExecPortRecord pr = a.ports[port_cursor++];
    if (pr.cycle != abs_row || pr.post_count != writer_words ||
        pr.post_start > a.post_words_len || pr.post_count > a.post_words_len - pr.post_start) {
      return kFaultPortOutput;
    }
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
    if (!rec_tracker.hit(rec_domain, a.domain_count)) return kFaultRecordCountMismatch;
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
  row_out.meta = (pos & 63u) | (keys_differ << 6) | (should_branch << 7) | (jalr_low_bit << 8) |
                 (is_store_bit << 9) | (static_cast<uint32_t>(inst.selector) << 16);

  pc = next_pc;
  return kFaultNone;
}

// Global record tracker adapter matching baseline behavior.
struct GlobalRecTracker {
  uint16_t* counts;
  __device__ __forceinline__ bool init(const ExecArgs& a, const ExecSegment&, uint32_t seg_idx) {
    counts = a.record_scratch + static_cast<uint64_t>(seg_idx) * a.record_scratch_stride;
    return true;
  }
  __device__ __forceinline__ bool hit(uint32_t domain, uint32_t domain_count) {
    if (domain >= domain_count) return false;
    counts[domain] = static_cast<uint16_t>(counts[domain] + 1u);
    return true;
  }
  __device__ __forceinline__ bool verify_exit(const ExecArgs& a, const ExecSegment& seg,
                                              uint32_t rec_total) const {
    if (rec_total != seg.rec_total) return false;
    uint32_t checked_sum = 0;
    int32_t prev_dom = -1;
    for (uint32_t i = seg.rec_start; i < seg.rec_end; ++i) {
      const ExecRecordExpect e = a.expected_records[i];
      if (static_cast<int32_t>(e.domain) <= prev_dom || e.domain >= a.domain_count ||
          counts[e.domain] != e.count) {
        return false;
      }
      prev_dom = static_cast<int32_t>(e.domain);
      checked_sum += e.count;
    }
    return checked_sum == seg.rec_total;
  }
};

// ============================================================================
// Diagnostic Kernel 1: No-stores ablation (modes 1, 2, 3, 4)
//   ComputeBits=true/false, SmemRec=true/false, optional seg_order.
// ============================================================================
template <bool ComputeBits, bool SmemRec>
__global__ void __launch_bounds__(kDiagThreads64, 6)
    diag_no_stores_kernel(const __grid_constant__ ExecArgs a, const uint32_t* seg_order,
                          uint64_t* sink_out) {
  __shared__ uint64_t s_regs[31][kDiagThreads64];
  __shared__ uint32_t s_rec[SmemRec ? kMaxFastRecs : 1][kDiagThreads64];
  const unsigned tid = threadIdx.x;
  const uint32_t launch_idx = blockIdx.x * kDiagThreads64 + tid;
  if (launch_idx >= a.segment_count) return;
  const uint32_t seg_idx = (seg_order != nullptr) ? seg_order[launch_idx] : launch_idx;

  const ExecSegment seg = a.segments[seg_idx];
  const ExecCheckpoint& entry = a.checkpoints[seg.entry_ckpt];
  const ExecCheckpoint& exit_ck = a.checkpoints[seg.exit_ckpt];
  const uint32_t rows = static_cast<uint32_t>(exit_ck.row - entry.row);
  const uint64_t tape_start = entry.tape_cursor - a.tape_origin;
  const uint64_t tape_end = exit_ck.tape_cursor - a.tape_origin;

  DiagRegFile<kDiagThreads64> regs{s_regs, tid};
  for (uint32_t r = 0; r < 31; ++r) regs.set(r + 1u, entry.registers[r]);

  uint64_t pc = entry.pc;
  uint64_t tape_cursor = tape_start;
  uint64_t word_zero = entry.word_zero;
  uint32_t port_cursor = seg.port_start;
  uint32_t rec_total = 0;
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  uint64_t sink = 0;
  const bool zicclsm = a.zicclsm != 0;

  if constexpr (SmemRec) {
    SparseRecTracker<kDiagThreads64> rec{s_rec, tid, 0, false, nullptr};
    if (!rec.init(a, seg, seg_idx)) {
      diag_latch_fault(a.fault, kFaultRecordCountMismatch, seg_idx, entry.row, pc);
      return;
    }
    for (uint32_t local_row = 0; local_row < rows; ++local_row) {
      StepRow row;
      const uint32_t fc =
          exec_one_step(a, regs, rec, entry.row + local_row, pc, tape_cursor, tape_end, word_zero,
                        port_cursor, seg.port_end, rec_total, zicclsm, row);
      if (fc != kFaultNone) {
        diag_latch_fault(a.fault, fc, seg_idx, entry.row + local_row, pc);
        return;
      }
      sink ^= row.rs1 ^ row.rs2 ^ row.rd_pre ^ row.ram_read ^ row.next_pc ^ row.inc ^
              (static_cast<uint64_t>(row.bc_index) | (static_cast<uint64_t>(row.ram_index) << 32)) ^
              row.meta ^ prev_addr ^ prev_ft2;
      prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
      prev_ft2 = prev_ft1;
      prev_ft1 = row.fall_through;
    }
    bool ok = (pc == exit_ck.pc) && (tape_cursor == tape_end) &&
              (word_zero == exit_ck.word_zero) && (port_cursor == seg.port_end);
    for (uint32_t r = 0; ok && r < 31; ++r) {
      if (regs.get(r + 1u) != exit_ck.registers[r]) ok = false;
    }
    if (!ok) {
      diag_latch_fault(a.fault, kFaultExitMismatch, seg_idx, exit_ck.row, pc);
      return;
    }
    if (!rec.verify_exit(a, seg, rec_total)) {
      diag_latch_fault(a.fault, kFaultRecordCountMismatch, seg_idx, exit_ck.row, pc);
      return;
    }
  } else {
    GlobalRecTracker rec{};
    rec.init(a, seg, seg_idx);
    for (uint32_t local_row = 0; local_row < rows; ++local_row) {
      StepRow row;
      const uint32_t fc =
          exec_one_step(a, regs, rec, entry.row + local_row, pc, tape_cursor, tape_end, word_zero,
                        port_cursor, seg.port_end, rec_total, zicclsm, row);
      if (fc != kFaultNone) {
        diag_latch_fault(a.fault, fc, seg_idx, entry.row + local_row, pc);
        return;
      }
      uint64_t extra = 0;
      if constexpr (ComputeBits) {
        const uint32_t pos = row.meta & 63u;
        const uint32_t kd = (row.meta >> 6) & 1u;
        const uint32_t sb = (row.meta >> 7) & 1u;
        const uint32_t jlb = (row.meta >> 8) & 1u;
        const uint32_t sel = (row.meta >> 16) & 0xffu;
        const uint64_t d = static_cast<uint64_t>(row.bc_index) |
                           (static_cast<uint64_t>(row.ram_index) << a.ram_shift) |
                           (static_cast<uint64_t>(pos) << a.pos_shift) |
                           (static_cast<uint64_t>(kd) << a.keys_differ_shift) |
                           (static_cast<uint64_t>(sb) << a.should_branch_shift) |
                           (static_cast<uint64_t>(jlb) << a.jalr_low_bit_shift) |
                           (static_cast<uint64_t>(sel) << a.variant_shift);
        const uint32_t pos_lo = pos & 7u;
        const uint32_t pos_hi = pos >> 3;
        uint64_t b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
                        (static_cast<uint64_t>(kd) << 16);
        if (pos_lo != 0) b0_1 |= 1ull << (pos_lo + 1u);
        if (pos_hi != 0) b0_1 |= 1ull << (pos_hi + 8u);
        uint64_t b0_2 = 0, b0_3 = 0, b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
        apply_bit_chunks(a.bc_chunks, a.bc_chunk_count, row.bc_index, b0_1, b0_2, b0_3, b1_0, b1_1,
                         b1_2, b1_3, a.two_sheets != 0);
        if (row.ram_index != 0) {
          apply_bit_chunks(a.ram_chunks, a.ram_chunk_count, row.ram_index, b0_1, b0_2, b0_3, b1_0,
                           b1_1, b1_2, b1_3, a.two_sheets != 0);
        }
        extra = d ^ b0_1 ^ b0_2 ^ b0_3 ^ b1_0 ^ b1_1 ^ b1_2 ^ b1_3;
      }
      sink ^= row.rs1 ^ row.rs2 ^ row.rd_pre ^ row.ram_read ^ row.next_pc ^ row.inc ^
              (static_cast<uint64_t>(row.bc_index) | (static_cast<uint64_t>(row.ram_index) << 32)) ^
              row.meta ^ prev_addr ^ prev_ft2 ^ extra;
      prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
      prev_ft2 = prev_ft1;
      prev_ft1 = row.fall_through;
    }
    bool ok = (pc == exit_ck.pc) && (tape_cursor == tape_end) &&
              (word_zero == exit_ck.word_zero) && (port_cursor == seg.port_end);
    for (uint32_t r = 0; ok && r < 31; ++r) {
      if (regs.get(r + 1u) != exit_ck.registers[r]) ok = false;
    }
    if (!ok) {
      diag_latch_fault(a.fault, kFaultExitMismatch, seg_idx, exit_ck.row, pc);
      return;
    }
    if (!rec.verify_exit(a, seg, rec_total)) {
      diag_latch_fault(a.fault, kFaultRecordCountMismatch, seg_idx, exit_ck.row, pc);
      return;
    }
  }

  if (sink_out != nullptr && sink == 0xdeadbeefcafebabeull) {
    sink_out[0] = sink;
  }
  if (a.stats != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_segments), 1ull);
    atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_rows),
              static_cast<unsigned long long>(rows));
  }
}

// ============================================================================
// Diagnostic Kernel 2: Baseline-structure variants (scratch stores, no-bits,
// streaming st.global.cs + uint4, dynamic-SMEM occupancy cap, 32 threads/block)
// ============================================================================
template <unsigned Threads, int MinBlocks, bool WriteBits, bool ScratchRing, bool UseStcs>
__global__ void __launch_bounds__(Threads, MinBlocks)
    diag_strided_variant_kernel(const __grid_constant__ ExecArgs a) {
  __shared__ uint64_t s_regs[31][Threads];
  const unsigned tid = threadIdx.x;
  const uint32_t seg_idx = blockIdx.x * Threads + tid;
  if (seg_idx >= a.segment_count) return;

  if (a.boundaries != nullptr) {
    a.boundaries[seg_idx] = ExecBoundary{0, 0, 0, 0, 0};
  }
  const ExecSegment seg = a.segments[seg_idx];
  const ExecCheckpoint& entry = a.checkpoints[seg.entry_ckpt];
  const ExecCheckpoint& exit_ck = a.checkpoints[seg.exit_ckpt];
  const uint32_t rows = static_cast<uint32_t>(exit_ck.row - entry.row);
  const uint64_t tape_start = entry.tape_cursor - a.tape_origin;
  const uint64_t tape_end = exit_ck.tape_cursor - a.tape_origin;

  DiagRegFile<Threads> regs{s_regs, tid};
  for (uint32_t r = 0; r < 31; ++r) regs.set(r + 1u, entry.registers[r]);
  GlobalRecTracker rec{};
  rec.init(a, seg, seg_idx);

  uint64_t pc = entry.pc;
  uint64_t tape_cursor = tape_start;
  uint64_t word_zero = entry.word_zero;
  uint32_t port_cursor = seg.port_start;
  uint32_t rec_total = 0;
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool two_sheets = a.two_sheets != 0;

  for (uint32_t local_row = 0; local_row < rows; ++local_row) {
    StepRow row;
    const uint32_t fc =
        exec_one_step(a, regs, rec, entry.row + local_row, pc, tape_cursor, tape_end, word_zero,
                      port_cursor, seg.port_end, rec_total, zicclsm, row);
    if (fc != kFaultNone) {
      diag_latch_fault(a.fault, fc, seg_idx, entry.row + local_row, pc);
      return;
    }

    const uint64_t row_idx =
        ScratchRing ? (static_cast<uint64_t>(seg_idx & 4095u) << 4) | (local_row & 15u)
                    : (static_cast<uint64_t>(seg.output_offset) + local_row);

    const uint32_t pos = row.meta & 63u;
    const uint32_t kd = (row.meta >> 6) & 1u;
    const uint32_t sb = (row.meta >> 7) & 1u;
    const uint32_t jlb = (row.meta >> 8) & 1u;
    const uint32_t is_store = (row.meta >> 9) & 1u;
    const uint32_t sel = (row.meta >> 16) & 0xffu;
    const uint64_t own_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (pos & 7u);
    const uint64_t rt =
        static_cast<uint64_t>(row.ram_index) | (static_cast<uint64_t>(is_store) << 63);

    if constexpr (UseStcs) {
      stcs_u64(&a.words[0][row_idx], row.rs1);
      stcs_u64(&a.words[1][row_idx], row.rs2);
      stcs_u64(&a.words[2][row_idx], row.rd_pre);
      stcs_u64(&a.words[3][row_idx], row.ram_read);
      stcs_u64(&a.words[4][row_idx], row.next_pc);
      stcs_u64(&a.words[5][row_idx], row.inc);
      if (zicclsm) {
        if (local_row >= 1u) stcs_u64(&a.words[6][row_idx], prev_addr);
        if (local_row >= 2u) stcs_u64(&a.words[7][row_idx], prev_ft2);
      }
      if (a.digits_lo != nullptr) {
        const uint64_t d = static_cast<uint64_t>(row.bc_index) |
                           (static_cast<uint64_t>(row.ram_index) << a.ram_shift) |
                           (static_cast<uint64_t>(pos) << a.pos_shift) |
                           (static_cast<uint64_t>(kd) << a.keys_differ_shift) |
                           (static_cast<uint64_t>(sb) << a.should_branch_shift) |
                           (static_cast<uint64_t>(jlb) << a.jalr_low_bit_shift) |
                           (static_cast<uint64_t>(sel) << a.variant_shift);
        stcs_u64(&a.digits_lo[row_idx], d);
      }
      stcs_u32(&a.index[row_idx], row.bc_index);
      stcs_u64(&a.ram_trace[row_idx], rt);
    } else {
      a.words[0][row_idx] = row.rs1;
      a.words[1][row_idx] = row.rs2;
      a.words[2][row_idx] = row.rd_pre;
      a.words[3][row_idx] = row.ram_read;
      a.words[4][row_idx] = row.next_pc;
      a.words[5][row_idx] = row.inc;
      if (zicclsm) {
        if (local_row >= 1u) a.words[6][row_idx] = prev_addr;
        if (local_row >= 2u) a.words[7][row_idx] = prev_ft2;
      }
      if (a.digits_lo != nullptr) {
        const uint64_t d = static_cast<uint64_t>(row.bc_index) |
                           (static_cast<uint64_t>(row.ram_index) << a.ram_shift) |
                           (static_cast<uint64_t>(pos) << a.pos_shift) |
                           (static_cast<uint64_t>(kd) << a.keys_differ_shift) |
                           (static_cast<uint64_t>(sb) << a.should_branch_shift) |
                           (static_cast<uint64_t>(jlb) << a.jalr_low_bit_shift) |
                           (static_cast<uint64_t>(sel) << a.variant_shift);
        a.digits_lo[row_idx] = d;
      }
      a.index[row_idx] = row.bc_index;
      a.ram_trace[row_idx] = rt;
    }

    if constexpr (WriteBits) {
      const uint32_t pos_lo = pos & 7u;
      const uint32_t pos_hi = pos >> 3;
      uint64_t b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
                      (static_cast<uint64_t>(kd) << 16);
      if (pos_lo != 0) b0_1 |= 1ull << (pos_lo + 1u);
      if (pos_hi != 0) b0_1 |= 1ull << (pos_hi + 8u);
      uint64_t b0_2 = 0, b0_3 = 0, b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
      if (two_sheets) {
        apply_bit_chunks_branchless<true>(a.bc_chunks, a.bc_chunk_count, row.bc_index, b0_1, b0_2,
                                          b0_3, b1_0, b1_1, b1_2, b1_3);
        if (row.ram_index != 0) {
          apply_bit_chunks_branchless<true>(a.ram_chunks, a.ram_chunk_count, row.ram_index, b0_1,
                                            b0_2, b0_3, b1_0, b1_1, b1_2, b1_3);
        }
      } else {
        apply_bit_chunks_branchless<false>(a.bc_chunks, a.bc_chunk_count, row.bc_index, b0_1, b0_2,
                                           b0_3, b1_0, b1_1, b1_2, b1_3);
        if (row.ram_index != 0) {
          apply_bit_chunks_branchless<false>(a.ram_chunks, a.ram_chunk_count, row.ram_index, b0_1,
                                             b0_2, b0_3, b1_0, b1_1, b1_2, b1_3);
        }
      }
      uint64_t* dst0 = a.bits0 + row_idx * 4ull;
      if constexpr (UseStcs) {
        stcs_u4(dst0, row.inc, b0_1);
        stcs_u4(dst0 + 2, b0_2, b0_3);
      } else {
        dst0[0] = row.inc;
        dst0[1] = b0_1;
        dst0[2] = b0_2;
        dst0[3] = b0_3;
      }
      if (two_sheets && a.bits1 != nullptr) {
        uint64_t* dst1 = a.bits1 + row_idx * 4ull;
        if constexpr (UseStcs) {
          stcs_u4(dst1, b1_0, b1_1);
          stcs_u4(dst1 + 2, b1_2, b1_3);
        } else {
          dst1[0] = b1_0;
          dst1[1] = b1_1;
          dst1[2] = b1_2;
          dst1[3] = b1_3;
        }
      }
    }

    prev_addr = own_addr;
    prev_ft2 = prev_ft1;
    prev_ft1 = row.fall_through;
  }

  bool ok = (pc == exit_ck.pc) && (tape_cursor == tape_end) && (word_zero == exit_ck.word_zero) &&
            (port_cursor == seg.port_end);
  for (uint32_t r = 0; ok && r < 31; ++r) {
    if (regs.get(r + 1u) != exit_ck.registers[r]) ok = false;
  }
  if (!ok) {
    diag_latch_fault(a.fault, kFaultExitMismatch, seg_idx, exit_ck.row, pc);
    return;
  }
  if (!rec.verify_exit(a, seg, rec_total)) {
    diag_latch_fault(a.fault, kFaultRecordCountMismatch, seg_idx, exit_ck.row, pc);
    return;
  }
  if (a.boundaries != nullptr) {
    a.boundaries[seg_idx] = ExecBoundary{prev_addr, prev_ft1, prev_ft2, rows, 0};
  }
  if (a.stats != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_segments), 1ull);
    atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_rows),
              static_cast<unsigned long long>(rows));
  }
}

// ============================================================================
// Diagnostic Kernel 3: Synthetic zero-divergence uniform-ADD benchmark
// ============================================================================
template <bool DoStores>
__global__ void __launch_bounds__(kDiagThreads64, 6)
    diag_synth_alu_kernel(const __grid_constant__ ExecArgs a, uint64_t* sink_out) {
  __shared__ uint64_t s_regs[31][kDiagThreads64];
  const unsigned tid = threadIdx.x;
  const uint32_t seg_idx = blockIdx.x * kDiagThreads64 + tid;
  if (seg_idx >= a.segment_count) return;
  const uint64_t base = static_cast<uint64_t>(seg_idx) * 1024ull;
  if (base + 1024ull > a.cycles) return;

  for (uint32_t r = 0; r < 31; ++r) s_regs[r][tid] = seg_idx + r + 1ull;
  uint64_t pc = a.pc_base;
  uint64_t sink = 0;
  for (uint32_t r = 0; r < 1024u; ++r) {
    const uint64_t rs1 = s_regs[0][tid];
    const uint64_t rs2 = s_regs[1][tid];
    const uint64_t rd_pre = s_regs[2][tid];
    const uint64_t rd_post = rs1 + rs2;
    s_regs[2][tid] = rd_post;
    const uint64_t inc = rd_pre ^ rd_post;
    const uint64_t next_pc = pc + 4ull;
    if constexpr (DoStores) {
      const uint64_t row_idx = base + r;
      a.words[0][row_idx] = rs1;
      a.words[1][row_idx] = rs2;
      a.words[2][row_idx] = rd_pre;
      a.words[3][row_idx] = 0ull;
      a.words[4][row_idx] = next_pc;
      a.words[5][row_idx] = inc;
      if (a.words[6] != nullptr) a.words[6][row_idx] = 0ull;
      if (a.words[7] != nullptr) a.words[7][row_idx] = pc;
      if (a.digits_lo != nullptr) a.digits_lo[row_idx] = r;
      a.index[row_idx] = r;
      a.ram_trace[row_idx] = 0ull;
      uint64_t* dst0 = a.bits0 + row_idx * 4ull;
      dst0[0] = inc;
      dst0[1] = 1ull;
      dst0[2] = 0ull;
      dst0[3] = 0ull;
    } else {
      sink ^= rs1 ^ rs2 ^ rd_pre ^ inc ^ next_pc;
    }
    pc = next_pc;
  }
  if constexpr (!DoStores) {
    if (sink_out != nullptr && sink == 0xdeadbeefcafebabeull) sink_out[0] = sink;
  }
}

// ============================================================================
// Prototype Design A: Single-Pass SMEM-Staged Warp-Coalesced 128B/64B Flush
//   32 threads/block (1 warp per CTA), K=16 (40.7 KB SMEM) or K=8 (25.2 KB).
//   Sparse SMEM record tracker, branchless apply_bit_chunks, 512B/256B
//   contiguous uint4 __stcs bit writes, full CPU parity verified.
// ============================================================================
template <bool Delayed, bool TwoSheets, unsigned K>
__global__ void __launch_bounds__(kDiagThreads32, K == 16u ? 2 : (K == 8u ? 4 : 6))
    proto_smem_coalesce_kernel(const __grid_constant__ ExecArgs a, const uint32_t* seg_order) {
  static_assert(K == 16u || K == 8u || K == 4u);
  __shared__ uint64_t s_regs[31][kDiagThreads32];
  __shared__ uint32_t s_rec[kMaxFastRecs][kDiagThreads32];
  __shared__ uint64_t s_w[6][K][33];
  __shared__ uint32_t s_u32[3][K][33];  // [0]=bc_index, [1]=ram_index, [2]=meta

  const unsigned tid = threadIdx.x;  // 0..31
  const uint32_t launch_idx = blockIdx.x * kDiagThreads32 + tid;
  const bool in_grid = launch_idx < a.segment_count;
  const uint32_t seg_idx = in_grid ? ((seg_order != nullptr) ? seg_order[launch_idx] : launch_idx)
                                   : 0u;

  bool faulted = !in_grid;
  uint32_t fault_code = kFaultNone;
  uint64_t fault_row = 0;
  uint64_t fault_pc = 0;

  ExecSegment seg{};
  uint64_t entry_row = 0;
  uint64_t exit_row = 0;
  uint64_t exit_pc = 0;
  uint64_t exit_word_zero = 0;
  uint64_t tape_end = 0;
  uint32_t rows = 0;
  uint32_t out_base = 0;
  uint64_t pc = 0;
  uint64_t tape_cursor = 0;
  uint64_t word_zero = 0;
  uint32_t port_cursor = 0;
  uint32_t rec_total = 0;

  DiagRegFile<kDiagThreads32> regs{s_regs, tid};
  SparseRecTracker<kDiagThreads32> rec{s_rec, tid, 0, false, nullptr};

  if (in_grid) {
    if constexpr (Delayed) {
      if (a.boundaries != nullptr) a.boundaries[seg_idx] = ExecBoundary{0, 0, 0, 0, 0};
    }
    seg = a.segments[seg_idx];
    if (seg.entry_ckpt >= a.checkpoint_count || seg.exit_ckpt >= a.checkpoint_count) {
      faulted = true;
      fault_code = kFaultGeometry;
    } else {
      const ExecCheckpoint& entry = a.checkpoints[seg.entry_ckpt];
      const ExecCheckpoint& exit_ck = a.checkpoints[seg.exit_ckpt];
      entry_row = entry.row;
      exit_row = exit_ck.row;
      exit_pc = exit_ck.pc;
      exit_word_zero = exit_ck.word_zero;
      out_base = seg.output_offset;
      if (exit_row < entry_row || (exit_row - entry_row) > a.max_segment_rows ||
          static_cast<uint64_t>(out_base) + (exit_row - entry_row) > a.admitted_rows ||
          entry.tape_cursor < a.tape_origin || exit_ck.tape_cursor < entry.tape_cursor ||
          (exit_ck.tape_cursor - a.tape_origin) > a.tape_len ||
          seg.port_start > seg.port_end || seg.port_end > a.total_ports ||
          seg.rec_start > seg.rec_end || seg.rec_end > a.expected_records_len) {
        faulted = true;
        fault_code = kFaultGeometry;
      } else if (entry.registers[31] != 0 || exit_ck.registers[31] != 0) {
        faulted = true;
        fault_code = kFaultExitMismatch;
        fault_row = entry_row;
        fault_pc = entry.pc;
      } else if (!rec.init(a, seg, seg_idx)) {
        faulted = true;
        fault_code = kFaultRecordCountMismatch;
        fault_row = entry_row;
        fault_pc = entry.pc;
      } else {
        rows = static_cast<uint32_t>(exit_row - entry_row);
        tape_cursor = entry.tape_cursor - a.tape_origin;
        tape_end = exit_ck.tape_cursor - a.tape_origin;
        pc = entry.pc;
        word_zero = entry.word_zero;
        port_cursor = seg.port_start;
        for (uint32_t r = 0; r < 31; ++r) regs.set(r + 1u, entry.registers[r]);
      }
    }
  }

  // Warp-max rows so all 32 lanes stay converged at every batch flush.
  uint32_t warp_max_rows = faulted ? 0u : rows;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t other = __shfl_xor_sync(kDiagFullMask, warp_max_rows, off);
    if (other > warp_max_rows) warp_max_rows = other;
  }

  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool wide_digits = a.digits_hi != nullptr;

  for (uint32_t batch = 0; batch < warp_max_rows; batch += K) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;

    // 1. Replay K consecutive steps per segment into bank-conflict-free SMEM.
    for (uint32_t r = 0; r < K; ++r) {
      const uint32_t local_row = batch + r;
      if (!faulted && local_row < rows) {
        StepRow row;
        const uint32_t fc =
            exec_one_step(a, regs, rec, entry_row + local_row, pc, tape_cursor, tape_end,
                          word_zero, port_cursor, seg.port_end, rec_total, zicclsm, row);
        if (fc != kFaultNone) {
          faulted = true;
          fault_code = fc;
          fault_row = (fc == kFaultExitMismatch) ? exit_row : (entry_row + local_row);
          fault_pc = pc;
        } else {
          s_w[0][r][tid] = row.rs1;
          s_w[1][r][tid] = row.rs2;
          s_w[2][r][tid] = row.rd_pre;
          s_w[3][r][tid] = row.ram_read;
          s_w[4][r][tid] = row.next_pc;
          s_w[5][r][tid] = row.inc;
          s_u32[0][r][tid] = row.bc_index;
          s_u32[1][r][tid] = row.ram_index;
          s_u32[2][r][tid] = row.meta;
          if constexpr (Delayed) {
            prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
            prev_ft2 = prev_ft1;
            prev_ft1 = row.fall_through;
          }
        }
      }
    }

    __syncwarp();

    // 2. Warp-cooperative coalesced flush (2 segments at a time for K=16, 4 for K=8).
    constexpr unsigned kGroups = kDiagThreads32 / K;  // 2 for K=16, 4 for K=8
    const unsigned group_id = tid / K;
    const unsigned r = tid & (K - 1u);

    for (unsigned s_base = 0; s_base < kDiagThreads32; s_base += kGroups) {
      const unsigned s = s_base + group_id;
      const uint32_t s_out = __shfl_sync(kDiagFullMask, out_base, s);
      const uint32_t s_rows = __shfl_sync(kDiagFullMask, rows, s);
      const uint32_t s_fault = __shfl_sync(kDiagFullMask, static_cast<uint32_t>(faulted), s);
      const uint32_t cnt = (!s_fault && batch < s_rows)
                               ? ((s_rows - batch < K) ? (s_rows - batch) : K)
                               : 0u;
      const bool active = r < cnt;
      const uint64_t row_idx = static_cast<uint64_t>(s_out) + batch + r;

      uint64_t inc_v = 0;
      uint32_t bc_v = 0;
      uint32_t ram_v = 0;
      uint32_t meta_v = 0;
      if (active) {
        stcs_u64(&a.words[0][row_idx], s_w[0][r][s]);
        stcs_u64(&a.words[1][row_idx], s_w[1][r][s]);
        stcs_u64(&a.words[2][row_idx], s_w[2][r][s]);
        stcs_u64(&a.words[3][row_idx], s_w[3][r][s]);
        stcs_u64(&a.words[4][row_idx], s_w[4][r][s]);
        inc_v = s_w[5][r][s];
        stcs_u64(&a.words[5][row_idx], inc_v);
        bc_v = s_u32[0][r][s];
        ram_v = s_u32[1][r][s];
        meta_v = s_u32[2][r][s];
        stcs_u32(&a.index[row_idx], bc_v);
        const uint64_t is_store = (meta_v >> 9) & 1u;
        stcs_u64(&a.ram_trace[row_idx], static_cast<uint64_t>(ram_v) | (is_store << 63));
      }

      if constexpr (Delayed) {
        const uint64_t c_addr = __shfl_sync(kDiagFullMask, batch_c_addr, s);
        const uint64_t c_ft1 = __shfl_sync(kDiagFullMask, batch_c_ft1, s);
        const uint64_t c_ft2 = __shfl_sync(kDiagFullMask, batch_c_ft2, s);
        const uint64_t own_addr = (static_cast<uint64_t>(ram_v) << 3) ^ (meta_v & 7u);
        const uint64_t ft = a.pc_base + (static_cast<uint64_t>(bc_v) << 2) + 4ull;
        const uint64_t sh_addr = __shfl_up_sync(kDiagFullMask, own_addr, 1, K);
        const uint64_t sh_ft2 = __shfl_up_sync(kDiagFullMask, ft, 2, K);
        const uint64_t w6 = (r == 0u) ? c_addr : sh_addr;
        const uint64_t w7 = (r == 0u) ? c_ft2 : (r == 1u ? c_ft1 : sh_ft2);
        if (active && (batch + r >= 1u)) stcs_u64(&a.words[6][row_idx], w6);
        if (active && (batch + r >= 2u)) stcs_u64(&a.words[7][row_idx], w7);
      }

      const uint32_t pos = meta_v & 63u;
      const uint32_t kd = (meta_v >> 6) & 1u;
      const uint32_t sb = (meta_v >> 7) & 1u;
      const uint32_t jlb = (meta_v >> 8) & 1u;
      const uint32_t sel = (meta_v >> 16) & 0xffu;

      if (active && a.digits_lo != nullptr) {
        if (!wide_digits) {
          const uint64_t d = static_cast<uint64_t>(bc_v) |
                             (static_cast<uint64_t>(ram_v) << a.ram_shift) |
                             (static_cast<uint64_t>(pos) << a.pos_shift) |
                             (static_cast<uint64_t>(kd) << a.keys_differ_shift) |
                             (static_cast<uint64_t>(sb) << a.should_branch_shift) |
                             (static_cast<uint64_t>(jlb) << a.jalr_low_bit_shift) |
                             (static_cast<uint64_t>(sel) << a.variant_shift);
          stcs_u64(&a.digits_lo[row_idx], d);
        } else {
          uint64_t d_lo = bc_v, d_hi = 0;
          or_shift128(d_lo, d_hi, ram_v, a.ram_shift);
          or_shift128(d_lo, d_hi, pos, a.pos_shift);
          or_shift128(d_lo, d_hi, kd, a.keys_differ_shift);
          or_shift128(d_lo, d_hi, sb, a.should_branch_shift);
          or_shift128(d_lo, d_hi, jlb, a.jalr_low_bit_shift);
          or_shift128(d_lo, d_hi, sel, a.variant_shift);
          stcs_u64(&a.digits_lo[row_idx], d_lo);
          stcs_u64(&a.digits_hi[row_idx], d_hi);
        }
      }

      // Compute branchless BitsRow across all 32 lanes, then shuffle into
      // 100%-contiguous 512B/256B aligned uint4 streaming stores!
      const uint32_t pos_lo = pos & 7u;
      const uint32_t pos_hi = pos >> 3;
      uint64_t b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
                      (static_cast<uint64_t>(kd) << 16);
      if (pos_lo != 0u) b0_1 |= 1ull << (pos_lo + 1u);
      if (pos_hi != 0u) b0_1 |= 1ull << (pos_hi + 8u);
      uint64_t b0_2 = 0, b0_3 = 0, b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
      if (active) {
        apply_bit_chunks_branchless<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2,
                                               b0_3, b1_0, b1_1, b1_2, b1_3);
        if (ram_v != 0u) {
          apply_bit_chunks_branchless<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1,
                                                 b0_2, b0_3, b1_0, b1_1, b1_2, b1_3);
        }
      }

      if constexpr (K == 16u) {
        // Flush s_base (lanes 0..15) then s_base+1 (lanes 16..31) as 512B contiguous uint4 stores.
#pragma unroll
        for (unsigned g = 0; g < 2u; ++g) {
          const unsigned src_lane = g * 16u + (tid >> 1);
          const uint32_t g_base = __shfl_sync(kDiagFullMask, s_out, g * 16u);
          const uint32_t g_cnt = __shfl_sync(kDiagFullMask, cnt, g * 16u);
          const uint64_t q0 = __shfl_sync(kDiagFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kDiagFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kDiagFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kDiagFullMask, b0_3, src_lane);
          if ((tid >> 1) < g_cnt) {
            const uint64_t oa = (tid & 1u) ? q2 : q0;
            const uint64_t ob = (tid & 1u) ? q3 : q1;
            stcs_u4(a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + tid * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kDiagFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kDiagFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kDiagFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kDiagFullMask, b1_3, src_lane);
            if ((tid >> 1) < g_cnt) {
              const uint64_t oa = (tid & 1u) ? p2 : p0;
              const uint64_t ob = (tid & 1u) ? p3 : p1;
              stcs_u4(a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + tid * 2ull, oa,
                      ob);
            }
          }
        }
      } else if constexpr (K == 8u) {
        // K == 8: 2 pairs of segments, each pair writes two 256B contiguous uint4 runs.
#pragma unroll
        for (unsigned pair = 0; pair < 2u; ++pair) {
          const unsigned half = tid >> 4;  // 0 or 1
          const unsigned sub = tid & 15u;  // 0..15 -> row = sub>>1 (0..7), word_half = sub&1
          const unsigned g = pair * 2u + half;
          const unsigned src_lane = g * 8u + (sub >> 1);
          const uint32_t g_base = __shfl_sync(kDiagFullMask, s_out, g * 8u);
          const uint32_t g_cnt = __shfl_sync(kDiagFullMask, cnt, g * 8u);
          const uint64_t q0 = __shfl_sync(kDiagFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kDiagFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kDiagFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kDiagFullMask, b0_3, src_lane);
          if ((sub >> 1) < g_cnt) {
            const uint64_t oa = (sub & 1u) ? q2 : q0;
            const uint64_t ob = (sub & 1u) ? q3 : q1;
            stcs_u4(a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kDiagFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kDiagFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kDiagFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kDiagFullMask, b1_3, src_lane);
            if ((sub >> 1) < g_cnt) {
              const uint64_t oa = (sub & 1u) ? p2 : p0;
              const uint64_t ob = (sub & 1u) ? p3 : p1;
              stcs_u4(a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa,
                      ob);
            }
          }
        }
      } else {
        // K == 4: 2 passes of 4 segments each; every 8 lanes write one 128B contiguous uint4 line.
#pragma unroll
        for (unsigned pair = 0; pair < 2u; ++pair) {
          const unsigned seg_slot = tid >> 3;  // 0..3
          const unsigned sub = tid & 7u;       // 0..7 -> row = sub>>1 (0..3), word_half = sub&1
          const unsigned g = pair * 4u + seg_slot;
          const unsigned src_lane = g * 4u + (sub >> 1);
          const uint32_t g_base = __shfl_sync(kDiagFullMask, s_out, g * 4u);
          const uint32_t g_cnt = __shfl_sync(kDiagFullMask, cnt, g * 4u);
          const uint64_t q0 = __shfl_sync(kDiagFullMask, inc_v, src_lane);
          const uint64_t q1 = __shfl_sync(kDiagFullMask, b0_1, src_lane);
          const uint64_t q2 = __shfl_sync(kDiagFullMask, b0_2, src_lane);
          const uint64_t q3 = __shfl_sync(kDiagFullMask, b0_3, src_lane);
          if ((sub >> 1) < g_cnt) {
            const uint64_t oa = (sub & 1u) ? q2 : q0;
            const uint64_t ob = (sub & 1u) ? q3 : q1;
            stcs_u4(a.bits0 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
          }
          if constexpr (TwoSheets) {
            const uint64_t p0 = __shfl_sync(kDiagFullMask, b1_0, src_lane);
            const uint64_t p1 = __shfl_sync(kDiagFullMask, b1_1, src_lane);
            const uint64_t p2 = __shfl_sync(kDiagFullMask, b1_2, src_lane);
            const uint64_t p3 = __shfl_sync(kDiagFullMask, b1_3, src_lane);
            if ((sub >> 1) < g_cnt) {
              const uint64_t oa = (sub & 1u) ? p2 : p0;
              const uint64_t ob = (sub & 1u) ? p3 : p1;
              stcs_u4(a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa,
                      ob);
            }
          }
        }
      }
    }
    __syncwarp();
  }

  // Exit verification & boundary publish.
  if (in_grid) {
    if (!faulted) {
      bool ok = (pc == exit_pc) && (tape_cursor == tape_end) && (word_zero == exit_word_zero) &&
                (port_cursor == seg.port_end);
      if (ok) {
        const ExecCheckpoint& exit_ck = a.checkpoints[seg.exit_ckpt];
        for (uint32_t r = 0; r < 31; ++r) {
          if (regs.get(r + 1u) != exit_ck.registers[r]) {
            ok = false;
            break;
          }
        }
      }
      if (!ok) {
        faulted = true;
        fault_code = kFaultExitMismatch;
        fault_row = exit_row;
        fault_pc = pc;
      } else if (!rec.verify_exit(a, seg, rec_total)) {
        faulted = true;
        fault_code = kFaultRecordCountMismatch;
        fault_row = exit_row;
        fault_pc = pc;
      }
    }
    if (faulted) {
      diag_latch_fault(a.fault, fault_code, seg_idx, fault_row, fault_pc);
    } else {
      if constexpr (Delayed) {
        if (a.boundaries != nullptr) {
          a.boundaries[seg_idx] = ExecBoundary{prev_addr, prev_ft1, prev_ft2, rows, 0};
        }
      }
      if (a.stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_segments), 1ull);
        atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_rows),
                  static_cast<unsigned long long>(rows));
      }
    }
  }
}

// ============================================================================
// Prototype Design B2: Two-Pass
//   Pass 1: Ultra-lean coalesced core replay (K=16 SMEM flush, zero bits/digits/delayed)
//   Pass 2: 256-thread row-parallel coalesced bits + digits + words[6..7] + padding
// ============================================================================
template <unsigned K>
__global__ void __launch_bounds__(kDiagThreads32, K == 16u ? 2 : 4)
    proto_pass1_replay_kernel(const __grid_constant__ ExecArgs a, const uint32_t* seg_order,
                              uint32_t* aux_meta) {
  static_assert(K == 16u || K == 8u);
  __shared__ uint64_t s_regs[31][kDiagThreads32];
  __shared__ uint32_t s_rec[kMaxFastRecs][kDiagThreads32];
  __shared__ uint64_t s_w[6][K][33];
  __shared__ uint32_t s_u32[3][K][33];

  const unsigned tid = threadIdx.x;
  const uint32_t launch_idx = blockIdx.x * kDiagThreads32 + tid;
  const bool in_grid = launch_idx < a.segment_count;
  const uint32_t seg_idx = in_grid ? ((seg_order != nullptr) ? seg_order[launch_idx] : launch_idx)
                                   : 0u;

  bool faulted = !in_grid;
  uint32_t fault_code = kFaultNone;
  uint64_t fault_row = 0;
  uint64_t fault_pc = 0;

  ExecSegment seg{};
  uint64_t entry_row = 0, exit_row = 0, exit_pc = 0, exit_word_zero = 0, tape_end = 0;
  uint32_t rows = 0, out_base = 0;
  uint64_t pc = 0, tape_cursor = 0, word_zero = 0;
  uint32_t port_cursor = 0, rec_total = 0;

  DiagRegFile<kDiagThreads32> regs{s_regs, tid};
  SparseRecTracker<kDiagThreads32> rec{s_rec, tid, 0, false, nullptr};

  if (in_grid) {
    seg = a.segments[seg_idx];
    if (seg.entry_ckpt >= a.checkpoint_count || seg.exit_ckpt >= a.checkpoint_count) {
      faulted = true;
      fault_code = kFaultGeometry;
    } else {
      const ExecCheckpoint& entry = a.checkpoints[seg.entry_ckpt];
      const ExecCheckpoint& exit_ck = a.checkpoints[seg.exit_ckpt];
      entry_row = entry.row;
      exit_row = exit_ck.row;
      exit_pc = exit_ck.pc;
      exit_word_zero = exit_ck.word_zero;
      out_base = seg.output_offset;
      if (exit_row < entry_row || (exit_row - entry_row) > a.max_segment_rows ||
          static_cast<uint64_t>(out_base) + (exit_row - entry_row) > a.admitted_rows ||
          entry.tape_cursor < a.tape_origin || exit_ck.tape_cursor < entry.tape_cursor ||
          (exit_ck.tape_cursor - a.tape_origin) > a.tape_len ||
          seg.port_start > seg.port_end || seg.port_end > a.total_ports ||
          seg.rec_start > seg.rec_end || seg.rec_end > a.expected_records_len) {
        faulted = true;
        fault_code = kFaultGeometry;
      } else if (entry.registers[31] != 0 || exit_ck.registers[31] != 0) {
        faulted = true;
        fault_code = kFaultExitMismatch;
        fault_row = entry_row;
        fault_pc = entry.pc;
      } else if (!rec.init(a, seg, seg_idx)) {
        faulted = true;
        fault_code = kFaultRecordCountMismatch;
        fault_row = entry_row;
        fault_pc = entry.pc;
      } else {
        rows = static_cast<uint32_t>(exit_row - entry_row);
        tape_cursor = entry.tape_cursor - a.tape_origin;
        tape_end = exit_ck.tape_cursor - a.tape_origin;
        pc = entry.pc;
        word_zero = entry.word_zero;
        port_cursor = seg.port_start;
        for (uint32_t r = 0; r < 31; ++r) regs.set(r + 1u, entry.registers[r]);
      }
    }
  }

  uint32_t warp_max_rows = faulted ? 0u : rows;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t other = __shfl_xor_sync(kDiagFullMask, warp_max_rows, off);
    if (other > warp_max_rows) warp_max_rows = other;
  }

  const bool zicclsm = a.zicclsm != 0;
  for (uint32_t batch = 0; batch < warp_max_rows; batch += K) {
    for (uint32_t r = 0; r < K; ++r) {
      const uint32_t local_row = batch + r;
      if (!faulted && local_row < rows) {
        StepRow row;
        const uint32_t fc =
            exec_one_step(a, regs, rec, entry_row + local_row, pc, tape_cursor, tape_end,
                          word_zero, port_cursor, seg.port_end, rec_total, zicclsm, row);
        if (fc != kFaultNone) {
          faulted = true;
          fault_code = fc;
          fault_row = (fc == kFaultExitMismatch) ? exit_row : (entry_row + local_row);
          fault_pc = pc;
        } else {
          s_w[0][r][tid] = row.rs1;
          s_w[1][r][tid] = row.rs2;
          s_w[2][r][tid] = row.rd_pre;
          s_w[3][r][tid] = row.ram_read;
          s_w[4][r][tid] = row.next_pc;
          s_w[5][r][tid] = row.inc;
          s_u32[0][r][tid] = row.bc_index;
          s_u32[1][r][tid] = row.ram_index;
          s_u32[2][r][tid] = row.meta;
        }
      }
    }
    __syncwarp();
    constexpr unsigned kGroups = kDiagThreads32 / K;
    const unsigned group_id = tid / K;
    const unsigned r = tid & (K - 1u);
    for (unsigned s_base = 0; s_base < kDiagThreads32; s_base += kGroups) {
      const unsigned s = s_base + group_id;
      const uint32_t s_out = __shfl_sync(kDiagFullMask, out_base, s);
      const uint32_t s_rows = __shfl_sync(kDiagFullMask, rows, s);
      const uint32_t s_fault = __shfl_sync(kDiagFullMask, static_cast<uint32_t>(faulted), s);
      const uint32_t cnt = (!s_fault && batch < s_rows)
                               ? ((s_rows - batch < K) ? (s_rows - batch) : K)
                               : 0u;
      if (r < cnt) {
        const uint64_t row_idx = static_cast<uint64_t>(s_out) + batch + r;
        stcs_u64(&a.words[0][row_idx], s_w[0][r][s]);
        stcs_u64(&a.words[1][row_idx], s_w[1][r][s]);
        stcs_u64(&a.words[2][row_idx], s_w[2][r][s]);
        stcs_u64(&a.words[3][row_idx], s_w[3][r][s]);
        stcs_u64(&a.words[4][row_idx], s_w[4][r][s]);
        stcs_u64(&a.words[5][row_idx], s_w[5][r][s]);
        const uint32_t bc_v = s_u32[0][r][s];
        const uint32_t ram_v = s_u32[1][r][s];
        const uint32_t meta_v = s_u32[2][r][s];
        stcs_u32(&a.index[row_idx], bc_v);
        const uint64_t is_store = (meta_v >> 9) & 1u;
        stcs_u64(&a.ram_trace[row_idx], static_cast<uint64_t>(ram_v) | (is_store << 63));
        stcs_u32(&aux_meta[row_idx], meta_v);
      }
    }
    __syncwarp();
  }

  if (in_grid) {
    if (!faulted) {
      bool ok = (pc == exit_pc) && (tape_cursor == tape_end) && (word_zero == exit_word_zero) &&
                (port_cursor == seg.port_end);
      if (ok) {
        const ExecCheckpoint& exit_ck = a.checkpoints[seg.exit_ckpt];
        for (uint32_t r = 0; r < 31; ++r) {
          if (regs.get(r + 1u) != exit_ck.registers[r]) {
            ok = false;
            break;
          }
        }
      }
      if (!ok) {
        faulted = true;
        fault_code = kFaultExitMismatch;
        fault_row = exit_row;
        fault_pc = pc;
      } else if (!rec.verify_exit(a, seg, rec_total)) {
        faulted = true;
        fault_code = kFaultRecordCountMismatch;
        fault_row = exit_row;
        fault_pc = pc;
      }
    }
    if (faulted) {
      diag_latch_fault(a.fault, fault_code, seg_idx, fault_row, fault_pc);
    } else if (a.stats != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_segments), 1ull);
      atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_rows),
                static_cast<unsigned long long>(rows));
    }
  }
}

template <bool Delayed, bool TwoSheets>
__global__ void __launch_bounds__(kDiagPass2Threads)
    proto_pass2_expand_kernel(const __grid_constant__ ExecArgs a, const uint32_t* aux_meta) {
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kDiagPass2Threads + threadIdx.x;
  const unsigned lane = threadIdx.x & 31u;
  const uint64_t warp_base = row - lane;
  if (warp_base >= a.cycles) return;
  const bool in_range = row < a.cycles;
  const bool is_exec = row < a.admitted_rows;

  uint64_t inc_v = 0, b0_1 = 0, b0_2 = 0, b0_3 = 0;
  uint64_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
  uint64_t own_addr = 0;
  uint64_t ft = 0;

  if (is_exec) {
    inc_v = __ldg(a.words[5] + row);
    const uint32_t bc_v = __ldg(a.index + row);
    const uint64_t rt = __ldg(a.ram_trace + row);
    const uint32_t meta_v = __ldg(aux_meta + row);
    const uint64_t ram_v = rt & ~(1ull << 63);
    const uint32_t pos = meta_v & 63u;
    const uint32_t kd = (meta_v >> 6) & 1u;
    const uint32_t sb = (meta_v >> 7) & 1u;
    const uint32_t jlb = (meta_v >> 8) & 1u;
    const uint32_t sel = (meta_v >> 16) & 0xffu;

    own_addr = (ram_v << 3) ^ (pos & 7u);
    ft = a.pc_base + (static_cast<uint64_t>(bc_v) << 2) + 4ull;

    if (a.digits_lo != nullptr) {
      if (a.digits_hi == nullptr) {
        const uint64_t d = static_cast<uint64_t>(bc_v) | (ram_v << a.ram_shift) |
                           (static_cast<uint64_t>(pos) << a.pos_shift) |
                           (static_cast<uint64_t>(kd) << a.keys_differ_shift) |
                           (static_cast<uint64_t>(sb) << a.should_branch_shift) |
                           (static_cast<uint64_t>(jlb) << a.jalr_low_bit_shift) |
                           (static_cast<uint64_t>(sel) << a.variant_shift);
        stcs_u64(&a.digits_lo[row], d);
      } else {
        uint64_t d_lo = bc_v, d_hi = 0;
        or_shift128(d_lo, d_hi, ram_v, a.ram_shift);
        or_shift128(d_lo, d_hi, pos, a.pos_shift);
        or_shift128(d_lo, d_hi, kd, a.keys_differ_shift);
        or_shift128(d_lo, d_hi, sb, a.should_branch_shift);
        or_shift128(d_lo, d_hi, jlb, a.jalr_low_bit_shift);
        or_shift128(d_lo, d_hi, sel, a.variant_shift);
        stcs_u64(&a.digits_lo[row], d_lo);
        stcs_u64(&a.digits_hi[row], d_hi);
      }
    }

    const uint32_t pos_lo = pos & 7u;
    const uint32_t pos_hi = pos >> 3;
    b0_1 = static_cast<uint64_t>(sb) | (static_cast<uint64_t>(jlb) << 1) |
           (static_cast<uint64_t>(kd) << 16);
    if (pos_lo != 0u) b0_1 |= 1ull << (pos_lo + 1u);
    if (pos_hi != 0u) b0_1 |= 1ull << (pos_hi + 8u);
    apply_bit_chunks_branchless<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3,
                                           b1_0, b1_1, b1_2, b1_3);
    if (ram_v != 0u) {
      apply_bit_chunks_branchless<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2,
                                             b0_3, b1_0, b1_1, b1_2, b1_3);
    }
  } else if (in_range) {
    // Padding suffix row.
#pragma unroll
    for (unsigned w = 0; w < 6u; ++w) stcs_u64(&a.words[w][row], a.padding.words[w]);
    if (a.digits_lo != nullptr) stcs_u64(&a.digits_lo[row], a.padding.digit_lo);
    if (a.digits_hi != nullptr) stcs_u64(&a.digits_hi[row], a.padding.digit_hi);
    stcs_u32(&a.index[row], a.padding.bytecode_index);
    stcs_u64(&a.ram_trace[row], a.padding.ram_trace);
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

  if constexpr (Delayed) {
    const uint64_t sh_addr = __shfl_up_sync(kDiagFullMask, own_addr, 1);
    const uint64_t sh_ft2 = __shfl_up_sync(kDiagFullMask, ft, 2);
    if (in_range) {
      uint64_t w6 = 0;
      if (row >= 1ull) {
        if (lane >= 1u) {
          w6 = sh_addr;
        } else if (row - 1ull < a.admitted_rows) {
          const uint64_t r1 = __ldg(a.ram_trace + (row - 1ull)) & ~(1ull << 63);
          const uint32_t m1 = __ldg(aux_meta + (row - 1ull));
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
      stcs_u64(&a.words[6][row], w6);
      stcs_u64(&a.words[7][row], w7);
    }
  }

  // Coalesced 512B contiguous uint4 streaming stores for bits0 (and bits1).
#pragma unroll
  for (unsigned half = 0; half < 2u; ++half) {
    const unsigned src_lane = half * 16u + (lane >> 1);
    const uint64_t out_row = warp_base + half * 16u + (lane >> 1);
    const uint64_t q0 = __shfl_sync(kDiagFullMask, inc_v, src_lane);
    const uint64_t q1 = __shfl_sync(kDiagFullMask, b0_1, src_lane);
    const uint64_t q2 = __shfl_sync(kDiagFullMask, b0_2, src_lane);
    const uint64_t q3 = __shfl_sync(kDiagFullMask, b0_3, src_lane);
    if (out_row < a.cycles) {
      const uint64_t oa = (lane & 1u) ? q2 : q0;
      const uint64_t ob = (lane & 1u) ? q3 : q1;
      stcs_u4(a.bits0 + (warp_base + half * 16u) * 4ull + lane * 2ull, oa, ob);
    }
    if constexpr (TwoSheets) {
      const uint64_t p0 = __shfl_sync(kDiagFullMask, b1_0, src_lane);
      const uint64_t p1 = __shfl_sync(kDiagFullMask, b1_1, src_lane);
      const uint64_t p2 = __shfl_sync(kDiagFullMask, b1_2, src_lane);
      const uint64_t p3 = __shfl_sync(kDiagFullMask, b1_3, src_lane);
      if (out_row < a.cycles) {
        const uint64_t oa = (lane & 1u) ? p2 : p0;
        const uint64_t ob = (lane & 1u) ? p3 : p1;
        stcs_u4(a.bits1 + (warp_base + half * 16u) * 4ull + lane * 2ull, oa, ob);
      }
    }
  }
}

// Local helper matching production fill_padding + fixup_delayed for single-pass variants.
__global__ void __launch_bounds__(256)
    diag_fixup_delayed_kernel(const __grid_constant__ ExecArgs a) {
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
    diag_fill_padding_kernel(const __grid_constant__ ExecArgs a) {
  const uint64_t first = static_cast<uint64_t>(a.admitted_rows) +
                         static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
  const bool wide_digits = a.digits_hi != nullptr;
  const bool two_sheets = a.two_sheets != 0;
  for (uint64_t row = first; row < a.cycles; row += stride) {
#pragma unroll
    for (unsigned w = 0; w < kWords; ++w) {
      if (a.words[w] != nullptr) stcs_u64(&a.words[w][row], a.padding.words[w]);
    }
    if (a.digits_lo != nullptr) stcs_u64(&a.digits_lo[row], a.padding.digit_lo);
    if (wide_digits) stcs_u64(&a.digits_hi[row], a.padding.digit_hi);
    if (a.index != nullptr) stcs_u32(&a.index[row], a.padding.bytecode_index);
    if (a.ram_trace != nullptr) stcs_u64(&a.ram_trace[row], a.padding.ram_trace);
    if (a.bits0 != nullptr) {
      stcs_u4(a.bits0 + row * 4ull, a.padding.bits0[0], a.padding.bits0[1]);
      stcs_u4(a.bits0 + row * 4ull + 2ull, a.padding.bits0[2], a.padding.bits0[3]);
    }
    if (two_sheets && a.bits1 != nullptr) {
      stcs_u4(a.bits1 + row * 4ull, a.padding.bits1[0], a.padding.bits1[1]);
      stcs_u4(a.bits1 + row * 4ull + 2ull, a.padding.bits1[2], a.padding.bits1[3]);
    }
  }
}

int launch_tail_passes(const ExecArgs& a, cudaStream_t stream) {
  if (a.padding.enabled != 0 && a.admitted_rows < a.cycles) {
    const uint64_t rem = static_cast<uint64_t>(a.cycles - a.admitted_rows);
    const uint64_t needed = (rem + 255ull) / 256ull;
    const unsigned pad_blocks = static_cast<unsigned>(needed < 65535ull ? needed : 65535ull);
    diag_fill_padding_kernel<<<pad_blocks, 256, 0, stream>>>(a);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  if (a.zicclsm != 0) {
    const unsigned fix_blocks = (a.segment_count + 1u + 255u) / 256u;
    diag_fixup_delayed_kernel<<<fix_blocks, 256, 0, stream>>>(a);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  return int(cudaSuccess);
}

// Compute dynamic SMEM padding to cap occupancy at `target_blocks_per_sm` on this GPU.
template <typename KernelFn>
size_t compute_smem_pad_for_cap(KernelFn fn, int threads, int target_cap, int* out_active) {
  int dev = 0;
  cudaGetDevice(&dev);
  int max_smem_sm = 0;
  cudaDeviceGetAttribute(&max_smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  cudaFuncAttributes attr{};
  cudaFuncGetAttributes(&attr, fn);
  const size_t stat = attr.sharedSizeBytes;
  size_t dyn = 0;
  if (target_cap > 0 && max_smem_sm > 0) {
    // Choose total SMEM per block strictly larger than max_smem_sm / (target_cap + 1),
    // rounded up to 256B, so at most `target_cap` blocks fit per SM.
    const size_t want_total =
        ((static_cast<size_t>(max_smem_sm) / static_cast<size_t>(target_cap + 1)) + 512u) &
        ~size_t(255u);
    if (want_total > stat) dyn = want_total - stat;
    if (stat + dyn > 48u * 1024u) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(dyn));
    }
  }
  int active = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, dyn);
  if (out_active != nullptr) *out_active = active;
  return dyn;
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

extern "C" int bjg_execute_diag(const ExecArgs* args, uint32_t mode, uint32_t extra_param,
                                const uint32_t* seg_order, uint64_t* sink_u64,
                                uint32_t* aux_meta, int* out_active_blocks_per_sm,
                                float* out_pass1_ms, float* out_pass2_ms, cudaStream_t stream) {
  if (args == nullptr) return int(cudaErrorInvalidValue);
  const ExecArgs a = *args;
  const unsigned blocks64 = (a.segment_count + kDiagThreads64 - 1u) / kDiagThreads64;
  const unsigned blocks32 = (a.segment_count + kDiagThreads32 - 1u) / kDiagThreads32;
  const bool delayed = a.zicclsm != 0;
  const bool two_sheets = a.two_sheets != 0;
  if (out_pass1_ms != nullptr) *out_pass1_ms = 0.0f;
  if (out_pass2_ms != nullptr) *out_pass2_ms = 0.0f;

  switch (mode) {
    case 1: {
      // 02_no_stores_full_compute
      auto fn = diag_no_stores_kernel<true, false>;
      if (out_active_blocks_per_sm != nullptr) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn, kDiagThreads64,
                                                      0);
      }
      fn<<<blocks64, kDiagThreads64, 0, stream>>>(a, seg_order, sink_u64);
      return int(cudaGetLastError());
    }
    case 2: {
      // 03_no_stores_replay_only
      auto fn = diag_no_stores_kernel<false, false>;
      if (out_active_blocks_per_sm != nullptr) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn, kDiagThreads64,
                                                      0);
      }
      fn<<<blocks64, kDiagThreads64, 0, stream>>>(a, seg_order, sink_u64);
      return int(cudaGetLastError());
    }
    case 3: {
      // 04_no_stores_smem_rec (and 05 with seg_order != null)
      auto fn = diag_no_stores_kernel<false, true>;
      if (out_active_blocks_per_sm != nullptr) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn, kDiagThreads64,
                                                      0);
      }
      fn<<<blocks64, kDiagThreads64, 0, stream>>>(a, seg_order, sink_u64);
      return int(cudaGetLastError());
    }
    case 5: {
      // 06_scratch_stores_l2
      auto fn = diag_strided_variant_kernel<kDiagThreads64, 6, true, true, false>;
      if (out_active_blocks_per_sm != nullptr) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn, kDiagThreads64,
                                                      0);
      }
      fn<<<blocks64, kDiagThreads64, 0, stream>>>(a);
      return int(cudaGetLastError());
    }
    case 6: {
      // 07_no_bits
      auto fn = diag_strided_variant_kernel<kDiagThreads64, 6, false, false, false>;
      if (out_active_blocks_per_sm != nullptr) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn, kDiagThreads64,
                                                      0);
      }
      fn<<<blocks64, kDiagThreads64, 0, stream>>>(a);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes(a, stream);
    }
    case 8: {
      // 09/10/11: occupancy cap sweep via dynamic SMEM padding (extra_param = target blocks/SM)
      auto fn = diag_strided_variant_kernel<kDiagThreads64, 1, true, false, false>;
      const size_t dyn =
          compute_smem_pad_for_cap(fn, kDiagThreads64, static_cast<int>(extra_param),
                                   out_active_blocks_per_sm);
      fn<<<blocks64, kDiagThreads64, dyn, stream>>>(a);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes(a, stream);
    }
    case 11: {
      // 11b_blk32_strided (32 threads/block baseline strided, optional cap in extra_param)
      auto fn = diag_strided_variant_kernel<kDiagThreads32, 1, true, false, false>;
      const size_t dyn =
          compute_smem_pad_for_cap(fn, kDiagThreads32, static_cast<int>(extra_param),
                                   out_active_blocks_per_sm);
      fn<<<blocks32, kDiagThreads32, dyn, stream>>>(a);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes(a, stream);
    }
    case 12: {
      // 12_store_cs_vec (streaming st.global.cs + uint4 bits0, optional cap in extra_param)
      if (extra_param == 0u) {
        auto fn = diag_strided_variant_kernel<kDiagThreads64, 6, true, false, true>;
        if (out_active_blocks_per_sm != nullptr) {
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn,
                                                        kDiagThreads64, 0);
        }
        fn<<<blocks64, kDiagThreads64, 0, stream>>>(a);
      } else {
        auto fn = diag_strided_variant_kernel<kDiagThreads64, 1, true, false, true>;
        const size_t dyn =
            compute_smem_pad_for_cap(fn, kDiagThreads64, static_cast<int>(extra_param),
                                     out_active_blocks_per_sm);
        fn<<<blocks64, kDiagThreads64, dyn, stream>>>(a);
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes(a, stream);
    }
    case 13: {
      // 13_synth_alu (extra_param: 1=with stores, 0=no stores)
      if (extra_param != 0u) {
        auto fn = diag_synth_alu_kernel<true>;
        if (out_active_blocks_per_sm != nullptr) {
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn,
                                                        kDiagThreads64, 0);
        }
        fn<<<blocks64, kDiagThreads64, 0, stream>>>(a, sink_u64);
      } else {
        auto fn = diag_synth_alu_kernel<false>;
        if (out_active_blocks_per_sm != nullptr) {
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn,
                                                        kDiagThreads64, 0);
        }
        fn<<<blocks64, kDiagThreads64, 0, stream>>>(a, sink_u64);
      }
      return int(cudaGetLastError());
    }
    case 14: {
      // 14_proto_smem_coalesce: extra_param = K (16, 8, or 4)
      auto launch_smem = [&](auto fn) {
        if (out_active_blocks_per_sm != nullptr) {
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(out_active_blocks_per_sm, fn,
                                                        kDiagThreads32, 0);
        }
        fn<<<blocks32, kDiagThreads32, 0, stream>>>(a, seg_order);
      };
      if (extra_param == 4u) {
        if (delayed && !two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<true, false, 4u>);
        } else if (delayed && two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<true, true, 4u>);
        } else if (!delayed && !two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<false, false, 4u>);
        } else {
          launch_smem(proto_smem_coalesce_kernel<false, true, 4u>);
        }
      } else if (extra_param == 8u) {
        if (delayed && !two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<true, false, 8u>);
        } else if (delayed && two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<true, true, 8u>);
        } else if (!delayed && !two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<false, false, 8u>);
        } else {
          launch_smem(proto_smem_coalesce_kernel<false, true, 8u>);
        }
      } else {
        if (delayed && !two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<true, false, 16u>);
        } else if (delayed && two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<true, true, 16u>);
        } else if (!delayed && !two_sheets) {
          launch_smem(proto_smem_coalesce_kernel<false, false, 16u>);
        } else {
          launch_smem(proto_smem_coalesce_kernel<false, true, 16u>);
        }
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      return launch_tail_passes(a, stream);
    }
    case 15: {
      // 15_proto_twopass (Pass 1 lean coalesced replay K=16 or 8 + Pass 2 coalesced expand)
      if (aux_meta == nullptr) return int(cudaErrorInvalidValue);
      cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
      const bool measure_split = (out_pass1_ms != nullptr && out_pass2_ms != nullptr);
      if (measure_split) {
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventCreate(&e2);
        cudaEventRecord(e0, stream);
      }
      if (extra_param == 8u) {
        if (out_active_blocks_per_sm != nullptr) {
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              out_active_blocks_per_sm, proto_pass1_replay_kernel<8u>, kDiagThreads32, 0);
        }
        proto_pass1_replay_kernel<8u><<<blocks32, kDiagThreads32, 0, stream>>>(a, seg_order,
                                                                               aux_meta);
      } else {
        if (out_active_blocks_per_sm != nullptr) {
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              out_active_blocks_per_sm, proto_pass1_replay_kernel<16u>, kDiagThreads32, 0);
        }
        proto_pass1_replay_kernel<16u><<<blocks32, kDiagThreads32, 0, stream>>>(a, seg_order,
                                                                                aux_meta);
      }
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      if (measure_split) cudaEventRecord(e1, stream);

      const unsigned p2_blocks =
          static_cast<unsigned>((static_cast<uint64_t>(a.cycles) + kDiagPass2Threads - 1ull) /
                                kDiagPass2Threads);
      if (delayed && !two_sheets) {
        proto_pass2_expand_kernel<true, false><<<p2_blocks, kDiagPass2Threads, 0, stream>>>(
            a, aux_meta);
      } else if (delayed && two_sheets) {
        proto_pass2_expand_kernel<true, true><<<p2_blocks, kDiagPass2Threads, 0, stream>>>(
            a, aux_meta);
      } else if (!delayed && !two_sheets) {
        proto_pass2_expand_kernel<false, false><<<p2_blocks, kDiagPass2Threads, 0, stream>>>(
            a, aux_meta);
      } else {
        proto_pass2_expand_kernel<false, true><<<p2_blocks, kDiagPass2Threads, 0, stream>>>(
            a, aux_meta);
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
