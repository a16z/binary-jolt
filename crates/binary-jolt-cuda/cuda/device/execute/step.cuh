// Single-segment device replay and column encoding.

#pragma once

#include <cstdint>

#define BITZ_M_FN __device__ __forceinline__
#include "device_trace_m_generated.cuh"
#undef BITZ_M_FN

#include "f128.cuh"
#include "types.cuh"

namespace bjc::exec {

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
      // KeccakF: x10 (25 words, read/write).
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
      // KeccakFXor: x10 (25 words, read/write), x11 (17 words, read).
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
      // Sha3_256_64 / Keccak256_64 / BigintMulMod: x10, x11 (4w read), x12 (4w write).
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
      // BigintInvMod: x10 (4w read), x11 (4w write).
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

enum class Probe { Normal, NoSparse, Streaming, PackedIndex, PackedStreaming, Compact, CompactPacked };

template <Probe P>
__device__ __forceinline__ void apply_bit_chunks(const ExecBitChunk* chunks, uint8_t count,
                                                 uint64_t index, uint64_t& b0_1, uint64_t& b0_2,
                                                 uint64_t& b0_3, uint64_t& b1_0, uint64_t& b1_1,
                                                 uint64_t& b1_2, uint64_t& b1_3, bool two_sheets) {
  if constexpr (P == Probe::Compact || P == Probe::CompactPacked) {
#pragma unroll 1
    for (unsigned i = 0; i < count; ++i) {
      const ExecBitChunk c = chunks[i];
      const unsigned digit = (static_cast<uint32_t>(index) >> c.src_shift) & c.mask;
      const unsigned col = c.col_start + digit - 1u;
      const uint64_t bit = uint64_t(digit != 0) << (col & 63u);
      const unsigned w = col >> 6;
      b0_1 |= w == 1 ? bit : 0;
      b0_2 |= w == 2 ? bit : 0;
      b0_3 |= w == 3 ? bit : 0;
      b1_0 |= w == 4 ? bit : 0;
      b1_1 |= w == 5 ? bit : 0;
      b1_2 |= w == 6 ? bit : 0;
      b1_3 |= w == 7 ? bit : 0;
    }
    return;
  }
#pragma unroll
  for (uint8_t i = 0; i < kMaxAddressChunks; ++i) {
    if (i < count) {
      const ExecBitChunk c = chunks[i];
      const uint32_t d =
          static_cast<uint32_t>(index >> c.src_shift) & static_cast<uint32_t>(c.mask);
      if (d != 0) {
        const uint32_t col = static_cast<uint32_t>(c.col_start) + d - 1u;
        const uint32_t sheet = col >> 8;
        const uint32_t local = col & 255u;
        const uint64_t bit = 1ull << (local & 63u);
        const uint32_t w = local >> 6;
        if (sheet == 0) {
          // Address chunks start at column >= 81, so sheet-0 word 0 (Inc) is never hit.
          if (w == 1u) {
            b0_1 |= bit;
          } else if (w == 2u) {
            b0_2 |= bit;
          } else {
            b0_3 |= bit;
          }
        } else if (two_sheets) {
          if (w == 0u) {
            b1_0 |= bit;
          } else if (w == 1u) {
            b1_1 |= bit;
          } else if (w == 2u) {
            b1_2 |= bit;
          } else {
            b1_3 |= bit;
          }
        }
      }
    }
  }
}

struct SegmentOutcome {
  uint32_t fault_code;
  uint32_t rows;
  uint64_t fault_row;
  uint64_t fault_pc;
};

template <Probe P>
__device__ __forceinline__ void store_sector(uint64_t* dst, uint64_t x, uint64_t y, uint64_t z,
                                             uint64_t w) {
  if constexpr (P == Probe::Streaming || P == Probe::PackedStreaming) {
    asm volatile("st.global.L2::evict_first.v4.u64 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "l"(x), "l"(y), "l"(z), "l"(w) : "memory");
  } else {
    asm volatile("st.global.v4.u64 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "l"(x), "l"(y), "l"(z), "l"(w) : "memory");
  }
}

// A segment owns only [begin,end). Scalar edges keep adjacent threads from
// touching the same word, including when the segment starts mid-sector.
template <Probe P>
struct Quad {
  uint64_t x, y, z;

  __device__ __forceinline__ void push(uint64_t* dst, uint32_t row, uint64_t value,
                                        uint32_t begin, uint32_t end) {
    if ((row & ~3u) < begin || (row | 3u) >= end) {
      dst[row] = value;
    } else if ((row & 3u) == 3u) {
      store_sector<P>(dst + (row - 3u), x, y, z, value);
    }
    x = y;
    y = z;
    z = value;
  }
};

template <Probe P, typename RegFile>
__device__ __forceinline__ SegmentOutcome execute_segment_body(const ExecArgs& a, uint32_t seg_idx,
                                                               RegFile& regs,
                                                               uint32_t* s_selectors) {
  SegmentOutcome out{kFaultNone, 0, 0, 0};
  if (a.record_scratch == nullptr || a.domain_count == 0 ||
      a.record_scratch_stride < a.domain_count) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  const ExecSegment seg = a.segments[seg_idx];
  if (seg.entry_ckpt >= a.checkpoint_count || seg.exit_ckpt >= a.checkpoint_count) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  const ExecCheckpoint& entry = a.checkpoints[seg.entry_ckpt];
  const ExecCheckpoint& exit_ck = a.checkpoints[seg.exit_ckpt];
  if (exit_ck.row < entry.row) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  const uint64_t rows64 = exit_ck.row - entry.row;
  if (rows64 > a.max_segment_rows ||
      static_cast<uint64_t>(seg.output_offset) + rows64 > a.admitted_rows) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  if (entry.tape_cursor < a.tape_origin || exit_ck.tape_cursor < entry.tape_cursor) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  const uint64_t tape_start = entry.tape_cursor - a.tape_origin;
  const uint64_t tape_end = exit_ck.tape_cursor - a.tape_origin;
  if (tape_end > a.tape_len) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  if (seg.port_start > seg.port_end || seg.port_end > a.total_ports ||
      seg.port_end > a.sidecar_port_cap) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  if (seg.m_start > seg.m_end || seg.m_end > a.sidecar_m_cap ||
      seg.straddle_start > seg.straddle_end || seg.straddle_end > a.sidecar_straddle_cap ||
      seg.binary_start > seg.binary_end || seg.binary_end > a.sidecar_binary_cap) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  if (seg.rec_start > seg.rec_end || seg.rec_end > a.expected_records_len) {
    out.fault_code = kFaultGeometry;
    return out;
  }
  if (entry.registers[31] != 0 || exit_ck.registers[31] != 0) {
    out.fault_code = kFaultExitMismatch;
    out.fault_row = entry.row;
    out.fault_pc = entry.pc;
    return out;
  }

  const uint32_t rows = static_cast<uint32_t>(rows64);
  out.rows = rows;

  for (uint32_t r = 0; r < 31; ++r) {
    regs.set(r + 1u, entry.registers[r]);
  }

  uint64_t pc = entry.pc;
  uint64_t tape_cursor = tape_start;
  uint64_t word_zero = entry.word_zero;
  uint32_t port_cursor = seg.port_start;
  uint32_t m_cur = seg.m_start;
  uint32_t straddle_cur = seg.straddle_start;
  uint32_t binary_cur = seg.binary_start;
  uint32_t rec_total = 0;
  uint16_t* rec_counts =
      a.record_scratch + static_cast<uint64_t>(seg_idx) * a.record_scratch_stride;

  const uint32_t begin = seg.output_offset;
  const uint32_t end = begin + rows;
  Quad<P> pending[11]{};
  uint4 indices{}, older{};

  const bool wide_digits = a.digits_hi != nullptr;
  const bool two_sheets = a.two_sheets != 0;
  const bool zicclsm = a.zicclsm != 0;

  for (uint32_t local_row = 0; local_row < rows; ++local_row) {
    const uint64_t abs_row = entry.row + local_row;
    const uint32_t row_idx = begin + local_row;
    const uint64_t pc_off = pc - a.pc_base;
    if (pc < a.pc_base || (pc_off & 3ull) != 0) {
      out.fault_code = kFaultPcOutsideProgram;
      out.fault_row = abs_row;
      out.fault_pc = pc;
      return out;
    }
    const uint64_t bc_index = pc_off >> 2;
    if (bc_index >= a.program_extent) {
      out.fault_code = kFaultPcOutsideProgram;
      out.fault_row = abs_row;
      out.fault_pc = pc;
      return out;
    }

    const ExecInst inst = load_inst(a.program, bc_index);
    if (inst.op == kOpHalt) {
      out.fault_code = kFaultExitMismatch;
      out.fault_row = exit_ck.row;
      out.fault_pc = pc;
      return out;
    }
    if (inst.op == kOpInvalid || inst.op == kOpUnsupported ||
        (inst.rs1 | inst.rs2 | inst.rd) >= 32u || inst.selector >= kSelectorRows) {
      out.fault_code = kFaultInvalidInstruction;
      out.fault_row = abs_row;
      out.fault_pc = pc;
      return out;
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
      // Single-row ALU, shift, SLT/SLTU, AUIPC, NOOP.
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
          rd_post = static_cast<uint64_t>(
              static_cast<int64_t>(static_cast<int32_t>(
                  static_cast<uint32_t>(rs1_val) + static_cast<uint32_t>(rs2_val ^ imm))));
          write_rd = true;
          break;
        case kOpSubw:
          rd_post = static_cast<uint64_t>(
              static_cast<int64_t>(static_cast<int32_t>(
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
          rd_post = (static_cast<int64_t>(rs1_val) < static_cast<int64_t>(rs2_val ^ imm)) ? 1ull
                                                                                          : 0ull;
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
      // Branches and jumps.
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
      // Loads and stores (aligned and Zicclsm straddles).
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
      if (ea > UINT64_MAX - static_cast<uint64_t>(width - 1u)) {
        out.fault_code = kFaultOutOfBounds;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      if (relative_address >= a.ram_address_limit) {
        out.fault_code = kFaultAddressOutsideRam;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      if (!zicclsm && (relative_address & static_cast<uint64_t>(width - 1u)) != 0) {
        out.fault_code = kFaultUnalignedAccess;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      const uint64_t aligned = ea & ~7ull;
      const uint64_t expected_idx = relative_address >> 3;
      const uint64_t actual_idx = aligned < a.lowest_address ? 0ull : ((aligned - a.lowest_address) >> 3);
      if (expected_idx != actual_idx) {
        out.fault_code = kFaultRamWordIndexMismatch;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }

      const uint32_t offset = static_cast<uint32_t>(relative_address & 7ull);
      const bool straddles = (offset + width) > 8u;
      if (straddles) {
        if (inst.aux == 0u || inst.aux >= kStraddleKindSlots) {
          out.fault_code = kFaultInvalidInstruction;
          out.fault_row = abs_row;
          out.fault_pc = pc;
          return out;
        }
        rec_domain = a.straddle_domains[inst.aux][offset];
      }

      const uint64_t need_words = straddles ? 2ull : 1ull;
      if (tape_cursor + need_words > tape_end) {
        out.fault_code = kFaultTapeExhausted;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      const uint64_t first = load_u64_ro(a.tape, tape_cursor++);
      const uint64_t second = straddles ? load_u64_ro(a.tape, tape_cursor++) : 0ull;

      ram_index = expected_idx;
      pos = offset;
      ram_read_val = first;

      const uint64_t mask = (width == 8u) ? ~0ull : ((1ull << (width * 8u)) - 1ull);
      const uint32_t shift = offset * 8u;

      uint64_t straddle_d0 = 0;
      uint64_t straddle_d1 = 0;
      if (!is_store) {
        uint64_t raw = first >> shift;
        if (straddles) {
          raw |= second << ((8u - offset) * 8u);
        }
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
            // LOAD*_X0: rd == 0, no register write.
            break;
        }
      } else {
        const uint64_t val = rd_pre & mask;
        const uint64_t first_post = (first & ~(mask << shift)) | (val << shift);
        if (aligned == a.word_zero_address) {
          word_zero = first_post;
        }
        if (straddles) {
          const uint32_t hi_bits = (offset + width - 8u) * 8u;
          const uint64_t hi_mask = (1ull << hi_bits) - 1ull;
          const uint64_t second_post =
              (second & ~hi_mask) | (val >> ((8u - offset) * 8u));
          if (aligned + 8ull == a.word_zero_address) {
            word_zero = second_post;
          }
          straddle_d0 = first ^ first_post;
          straddle_d1 = second ^ second_post;
          inc = 0;
        } else {
          inc = first ^ first_post;
        }
      }
      if (straddles) {
        if (straddle_cur >= seg.straddle_end) {
          return SegmentOutcome{kFaultSidecarOverflow, rows, abs_row, pc};
        }
        const uint64_t s_inc =
            (!is_store && write_rd && inst.rd != 0) ? (rd_pre ^ rd_post) : 0ull;
        if constexpr (P != Probe::NoSparse) a.sidecar_straddle[straddle_cur] = DeviceStraddle{
            expected_idx, rd_pre, s_inc, {first, second}, {straddle_d0, straddle_d1},
            row_idx, inst.aux, static_cast<uint8_t>(offset), {0u, 0u},
        };
        ++straddle_cur;
      }
    } else if (op == kOpMulM) {
      if (inst.rd == 0u || inst.aux >= 13u) {
        return SegmentOutcome{kFaultInvalidInstruction, rows, abs_row, pc};
      }
      if (m_cur >= seg.m_end) return SegmentOutcome{kFaultSidecarOverflow, rows, abs_row, pc};
      const binary_jolt_m::Record rec = binary_jolt_m::encode(inst.aux, rs1_val, rs2_val);
      if constexpr (P != Probe::NoSparse) a.sidecar_m[m_cur] = DeviceMOp{
          rec.advice, row_idx, static_cast<uint32_t>(bc_index), inst.aux,
          {0u, 0u, 0u, 0u, 0u, 0u, 0u},
      };
      ++m_cur;
      rd_post = rec.rd;
      pos = static_cast<uint32_t>(rec.position & 63ull);
      should_branch = rec.zero_divisor != 0 ? 1u : 0u;
      jalr_low_bit = rec.overflow != 0 ? 1u : 0u;
      keys_differ = rec.keys_differ != 0 ? 1u : 0u;
      write_rd = true;
    } else if (op == kOpClmul) {
      if (inst.rd == 0u || inst.aux >= 3u) {
        return SegmentOutcome{kFaultInvalidInstruction, rows, abs_row, pc};
      }
      if (binary_cur >= seg.binary_end) {
        return SegmentOutcome{kFaultSidecarOverflow, rows, abs_row, pc};
      }
      const uint64_t zero = a.clmad_zero;
      const uint64_t lo = bjc::clmad_lo(rs1_val ^ zero, rs2_val ^ zero);
      const uint64_t hi = bjc::clmad_hi(rs1_val ^ zero, rs2_val ^ zero);
      if (inst.aux == 0) {
        rd_post = lo;
      } else if (inst.aux == 1) {
        rd_post = hi;
      } else {
        rd_post = (lo >> 63) | (hi << 1);
      }
      if constexpr (P != Probe::NoSparse) a.sidecar_binary[binary_cur] = DeviceBinaryOp{
          rs1_val, rs2_val, rd_pre, rd_pre ^ rd_post, 0ull, 0ull, 0ull, 0ull,
          row_idx, kBinaryKindCarryless, inst.aux, {0u, 0u},
      };
      ++binary_cur;
      write_rd = true;
    } else if (op == kOpGf128) {
      if (inst.aux >= 3u) return SegmentOutcome{kFaultInvalidInstruction, rows, abs_row, pc};
      if (inst.rd < 2 || inst.rd > 30 || (inst.rd & 1u) != 0 ||
          inst.rs1 < 2 || inst.rs1 > 30 || (inst.rs1 & 1u) != 0 ||
          inst.rs2 < 2 || inst.rs2 > 30 || (inst.rs2 & 1u) != 0) {
        out.fault_code = kFaultBinaryRegisterPair;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      if (binary_cur >= seg.binary_end) {
        return SegmentOutcome{kFaultSidecarOverflow, rows, abs_row, pc};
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
      if constexpr (P != Probe::NoSparse) a.sidecar_binary[binary_cur] = DeviceBinaryOp{
          rs1_val, rs2_val, rd_pre, rd_pre ^ res.lo, left.hi, right.hi, old.hi, res.hi,
          row_idx, kBinaryKindGf, inst.aux, {0u, 0u},
      };
      ++binary_cur;
      regs.set(inst.rd + 1u, res.hi);
      rd_post = res.lo;
      write_rd = true;
    } else if (op == kOpPortCall) {
      if (inst.aux > 3u || inst.imm > UINT16_MAX) {
        out.fault_code = kFaultInvalidInstruction;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      uint64_t addr0 = 0, addr1 = 0, addr2 = 0, writer_base = 0;
      uint8_t port_count = 0;
      uint32_t writer_words = 0, total_tape_words = 0;
      if (!resolve_port_call(inst.aux, regs, addr0, addr1, addr2, port_count, writer_base,
                             writer_words, total_tape_words)) {
        out.fault_code = kFaultOutOfBounds;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      if (tape_cursor + total_tape_words > tape_end) {
        out.fault_code = kFaultTapeExhausted;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      const uint64_t tape_off = tape_cursor;
      tape_cursor += total_tape_words;
      if (port_cursor >= seg.port_end) {
        out.fault_code = kFaultSidecarOverflow;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      const ExecPortRecord pr = a.ports[port_cursor];
      if (pr.cycle != abs_row || pr.post_count != writer_words ||
          pr.post_start > a.post_words_len || pr.post_count > a.post_words_len - pr.post_start ||
          pr.post_start > UINT32_MAX) {
        out.fault_code = kFaultPortOutput;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      if constexpr (P != Probe::NoSparse) a.sidecar_port[port_cursor] = ExecSidecarPortRaw{
          {addr0, addr1, addr2}, tape_off, row_idx,
          static_cast<uint32_t>(pr.post_start), static_cast<uint16_t>(inst.imm),
          static_cast<uint16_t>(total_tape_words), static_cast<uint16_t>(writer_words),
          port_count, 0u,
      };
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
      out.fault_code = kFaultEndedWithoutHalt;
      out.fault_row = abs_row;
      out.fault_pc = pc;
      return out;
    }

    if (rec_domain != kNoRecordDomain) {
      if (rec_domain >= a.domain_count) {
        out.fault_code = kFaultRecordCountMismatch;
        out.fault_row = abs_row;
        out.fault_pc = pc;
        return out;
      }
      rec_counts[rec_domain] = static_cast<uint16_t>(rec_counts[rec_domain] + 1u);
      ++rec_total;
    }

    if (s_selectors != nullptr) {
      atomicAdd(&s_selectors[inst.selector], 1u);
    }

    pending[0].push(a.words[0], row_idx, rs1_val, begin, end);
    pending[1].push(a.words[1], row_idx, rs2_val, begin, end);
    pending[2].push(a.words[2], row_idx, rd_pre, begin, end);
    pending[3].push(a.words[3], row_idx, ram_read_val, begin, end);
    pending[4].push(a.words[4], row_idx, next_pc, begin, end);
    pending[5].push(a.words[5], row_idx, inc, begin, end);

    // Each producing row writes its own delayed values, including across
    // segment boundaries. Clip the last group at the allocated cycle count.
    if (zicclsm) {
      const uint64_t own_addr = (ram_index << 3) ^ static_cast<uint64_t>(pos & 7u);
      if (row_idx + 1u < a.cycles) {
        pending[6].push(a.words[6], row_idx + 1u, own_addr, begin + 1u, min(end + 1u, a.cycles));
      }
      if (row_idx + 2u < a.cycles) {
        pending[7].push(a.words[7], row_idx + 2u, fall_through, begin + 2u, min(end + 2u, a.cycles));
      }
    }

    if (a.digits_lo != nullptr) {
      if (!wide_digits) {
        const uint64_t d = bc_index | (ram_index << a.ram_shift) |
                           (static_cast<uint64_t>(pos) << a.pos_shift) |
                           (static_cast<uint64_t>(keys_differ) << a.keys_differ_shift) |
                           (static_cast<uint64_t>(should_branch) << a.should_branch_shift) |
                           (static_cast<uint64_t>(jalr_low_bit) << a.jalr_low_bit_shift) |
                           (static_cast<uint64_t>(inst.selector) << a.variant_shift);
        pending[8].push(a.digits_lo, row_idx, d, begin, end);
      } else {
        uint64_t d_lo = bc_index;
        uint64_t d_hi = 0;
        or_shift128(d_lo, d_hi, ram_index, a.ram_shift);
        or_shift128(d_lo, d_hi, static_cast<uint64_t>(pos), a.pos_shift);
        or_shift128(d_lo, d_hi, static_cast<uint64_t>(keys_differ), a.keys_differ_shift);
        or_shift128(d_lo, d_hi, static_cast<uint64_t>(should_branch), a.should_branch_shift);
        or_shift128(d_lo, d_hi, static_cast<uint64_t>(jalr_low_bit), a.jalr_low_bit_shift);
        or_shift128(d_lo, d_hi, static_cast<uint64_t>(inst.selector), a.variant_shift);
        pending[8].push(a.digits_lo, row_idx, d_lo, begin, end);
        pending[9].push(a.digits_hi, row_idx, d_hi, begin, end);
      }
    }

    const uint32_t index = static_cast<uint32_t>(bc_index);
    older = make_uint4(older.y, older.z, older.w, indices.x);
    indices = make_uint4(indices.y, indices.z, indices.w, index);
    if constexpr (P == Probe::PackedIndex || P == Probe::PackedStreaming || P == Probe::CompactPacked) {
      if ((row_idx & ~7u) < begin || (row_idx | 7u) >= end) {
        a.index[row_idx] = index;
      } else if ((row_idx & 7u) == 7u) {
        asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                     :: "l"(a.index + (row_idx - 7u)), "r"(older.x), "r"(older.y), "r"(older.z),
                        "r"(older.w), "r"(indices.x), "r"(indices.y), "r"(indices.z), "r"(indices.w)
                     : "memory");
      }
    } else if ((row_idx & ~3u) < begin || (row_idx | 3u) >= end) {
      a.index[row_idx] = index;
    } else if ((row_idx & 3u) == 3u) {
      reinterpret_cast<uint4*>(a.index)[row_idx >> 2] = indices;
    }
    const bool is_store = (inst.flags & kInstFlagStore) != 0;
    const uint64_t trace = ram_index | (static_cast<uint64_t>(is_store) << 63);
    pending[10].push(a.ram_trace, row_idx, trace, begin, end);

    const uint32_t pos_lo = pos & 7u;
    const uint32_t pos_hi = pos >> 3;
    uint64_t b0_1 = static_cast<uint64_t>(should_branch) |
                    (static_cast<uint64_t>(jalr_low_bit) << 1) |
                    (static_cast<uint64_t>(keys_differ) << 16);
    if (pos_lo != 0) b0_1 |= 1ull << (pos_lo + 1u);
    if (pos_hi != 0) b0_1 |= 1ull << (pos_hi + 8u);
    uint64_t b0_2 = 0;
    uint64_t b0_3 = 0;
    uint64_t b1_0 = 0;
    uint64_t b1_1 = 0;
    uint64_t b1_2 = 0;
    uint64_t b1_3 = 0;
    apply_bit_chunks<P>(a.bc_chunks, a.bc_chunk_count, bc_index, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2,
                     b1_3, two_sheets);
    if (ram_index != 0) {
      apply_bit_chunks<P>(a.ram_chunks, a.ram_chunk_count, ram_index, b0_1, b0_2, b0_3, b1_0, b1_1,
                       b1_2, b1_3, two_sheets);
    }
    store_sector<P>(a.bits0 + row_idx * 4ull, inc, b0_1, b0_2, b0_3);
    if (two_sheets) store_sector<P>(a.bits1 + row_idx * 4ull, b1_0, b1_1, b1_2, b1_3);

    pc = next_pc;
  }

  // Exit state check: PC, tape cursor, word zero, port cursor, and x1..x31.
  bool ok = (pc == exit_ck.pc) && (tape_cursor == tape_end) &&
            (word_zero == exit_ck.word_zero) && (port_cursor == seg.port_end);
  if (ok) {
    for (uint32_t r = 0; r < 31; ++r) {
      if (regs.get(r + 1u) != exit_ck.registers[r]) {
        ok = false;
        break;
      }
    }
  }
  if (!ok) {
    out.fault_code = kFaultExitMismatch;
    out.fault_row = exit_ck.row;
    out.fault_pc = pc;
    return out;
  }

  // Record-count check: exact sparse counts plus sum equality proves all
  // omitted domains have count 0.
  if (rec_total != seg.rec_total || m_cur != seg.m_end ||
      straddle_cur != seg.straddle_end || binary_cur != seg.binary_end) {
    out.fault_code = kFaultRecordCountMismatch;
    out.fault_row = exit_ck.row;
    out.fault_pc = pc;
    return out;
  }
  uint32_t checked_sum = 0;
  int32_t prev_dom = -1;
  for (uint32_t i = seg.rec_start; i < seg.rec_end; ++i) {
    const ExecRecordExpect e = a.expected_records[i];
    if (static_cast<int32_t>(e.domain) <= prev_dom || e.domain >= a.domain_count ||
        rec_counts[e.domain] != e.count) {
      out.fault_code = kFaultRecordCountMismatch;
      out.fault_row = exit_ck.row;
      out.fault_pc = pc;
      return out;
    }
    prev_dom = static_cast<int32_t>(e.domain);
    checked_sum += e.count;
  }
  if (checked_sum != seg.rec_total) {
    out.fault_code = kFaultRecordCountMismatch;
    out.fault_row = exit_ck.row;
    out.fault_pc = pc;
    return out;
  }

  return out;
}

}  // namespace bjc::exec
