// Single-pass warp-coalesced device segment execution: 32 segments per warp,
// K=8 row staging in bank-conflict-free shared memory (4 warps/SM on 100 KB
// carveout), mixed `.wb` / `__stcs` L2 store policy, converged bit-sheet and
// selector flushes, plus Zicclsm boundary fixup and vectorized padding fill.

#include <cstdint>
#include <cuda_runtime.h>

#include "execute/step.cuh"

namespace {

using namespace bjc::exec;

constexpr unsigned kAuxThreads = 256u;
constexpr uint64_t kMaxFillBlocks = 65535ull;

// Partial-line tables (64 B words/ram_trace, 32 B index) use `.wb` so two consecutive
// K=8 batches coalesce into one 128 B L2 line; 256 B bits0/bits1 use `__stcs`.
constexpr int kWordStorePolicy = 1;
constexpr int kBitsStorePolicy = 0;

template <bool Delayed, bool TwoSheets, bool WriteDigits>
__global__ void __launch_bounds__(kWarpThreads, 4)
    bjg_exec_segments_kernel(const __grid_constant__ ExecArgs a) {
  // Static SMEM = 23,040 B (4 blocks/SM on 100 KB carveout with 1 KB driver reserve/block).
  __shared__ uint64_t s_regs[31][kWarpThreads];
  __shared__ uint64_t s_w[6][8][kWarpThreads];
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

  const uint32_t seg_idx = blockIdx.x * kWarpThreads + tid;
  const bool in_grid = seg_idx < a.segment_count;

  WarpRegFile regs{s_regs, tid};
  WarpSegState st;
  init_warp_seg<Delayed>(a, seg_idx, in_grid, regs, st);

  const uint32_t warp_max_rows = warp_max_u32(st.faulted ? 0u : st.rows);
  uint64_t prev_addr = 0, prev_ft1 = 0, prev_ft2 = 0;
  const bool zicclsm = a.zicclsm != 0;
  const bool wide_digits = WriteDigits && (a.digits_hi != nullptr);

  for (uint32_t batch = 0; batch < warp_max_rows; batch += 8u) {
    const uint64_t batch_c_addr = prev_addr;
    const uint64_t batch_c_ft1 = prev_ft1;
    const uint64_t batch_c_ft2 = prev_ft2;

    if (!st.faulted && batch < st.rows) {
      for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t local_row = batch + r;
        if (local_row >= st.rows) break;
        StepRow row;
        const uint64_t row_idx = static_cast<uint64_t>(st.out_base) + local_row;
        const uint32_t fc = exec_one_step(a, st.seg, regs, st.rec_counts, st.entry_row + local_row,
                                          row_idx, st.pc, st.tape_cursor, st.tape_end, st.word_zero,
                                          st.port_cursor, st.sc, st.rec_total, zicclsm, row);
        if (fc != kFaultNone) {
          st.faulted = true;
          st.fault_code = fc;
          st.fault_row = (fc == kFaultExitMismatch) ? st.exit_row : (st.entry_row + local_row);
          st.fault_pc = st.pc;
          break;
        }
        // XOR swizzle `tid ^ (r << 1)` pairs with bit-4 segment grouping below for 0 SMEM bank
        // conflicts across 64-bit `s_w`, 32-bit `s_bc`/`s_ram`, and 16-bit `s_meta`.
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
        if constexpr (Delayed) {
          prev_addr = (static_cast<uint64_t>(row.ram_index) << 3) ^ (row.meta & 7u);
          prev_ft2 = prev_ft1;
          prev_ft1 = row.fall_through;
        }
      }
    }

    __syncwarp();

    {
      const unsigned seg_off = tid >> 2;
      const unsigned p = tid & 3u;
      const unsigned r0 = p << 1;
      const unsigned r1 = r0 | 1u;

      for (unsigned s_base = 0; s_base < 16u; s_base += 4u) {
        const unsigned s = s_base + (seg_off & 3u) + ((seg_off >> 2) << 4);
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
#pragma unroll
          for (unsigned c = 0; c < 6u; ++c) {
            st_u4_u64<kWordStorePolicy>(&a.words[c][base_row], s_w[c][r0][sw0], s_w[c][r1][sw1]);
          }
          st_u2_u32<kWordStorePolicy>(&a.index[base_row], bc0, bc1);
          st_u4_u64<kWordStorePolicy>(
              &a.ram_trace[base_row],
              static_cast<uint64_t>(ram0) | (static_cast<uint64_t>((m0 >> 9) & 1u) << 63),
              static_cast<uint64_t>(ram1) | (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
          if constexpr (WriteDigits) {
            if (!wide_digits) {
              st_u4_u64<kWordStorePolicy>(&a.digits_lo[base_row],
                                          pack_digits_lo_only(a, bc0, ram0, m0),
                                          pack_digits_lo_only(a, bc1, ram1, m1));
            } else {
              uint64_t dl0, dh0, dl1, dh1;
              pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
              pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
              st_u4_u64<kWordStorePolicy>(&a.digits_lo[base_row], dl0, dl1);
              st_u4_u64<kWordStorePolicy>(&a.digits_hi[base_row], dh0, dh1);
            }
          }
        } else {
          if (r0 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<kWordStorePolicy>(&a.words[c][base_row], s_w[c][r0][sw0]);
            }
            bc0 = s_bc[r0][sw0];
            ram0 = s_ram[r0][sw0];
            m0 = s_meta[r0][sw0];
            st_u32<kWordStorePolicy>(&a.index[base_row], bc0);
            st_u64<kWordStorePolicy>(&a.ram_trace[base_row],
                                     static_cast<uint64_t>(ram0) |
                                         (static_cast<uint64_t>((m0 >> 9) & 1u) << 63));
            if constexpr (WriteDigits) {
              if (!wide_digits) {
                st_u64<kWordStorePolicy>(&a.digits_lo[base_row],
                                         pack_digits_lo_only(a, bc0, ram0, m0));
              } else {
                uint64_t dl0, dh0;
                pack_digits_wide(a, bc0, ram0, m0, dl0, dh0);
                st_u64<kWordStorePolicy>(&a.digits_lo[base_row], dl0);
                st_u64<kWordStorePolicy>(&a.digits_hi[base_row], dh0);
              }
            }
          }
          if (r1 < cnt) {
#pragma unroll
            for (unsigned c = 0; c < 6u; ++c) {
              st_u64<kWordStorePolicy>(&a.words[c][base_row + 1ull], s_w[c][r1][sw1]);
            }
            bc1 = s_bc[r1][sw1];
            ram1 = s_ram[r1][sw1];
            m1 = s_meta[r1][sw1];
            st_u32<kWordStorePolicy>(&a.index[base_row + 1ull], bc1);
            st_u64<kWordStorePolicy>(&a.ram_trace[base_row + 1ull],
                                     static_cast<uint64_t>(ram1) |
                                         (static_cast<uint64_t>((m1 >> 9) & 1u) << 63));
            if constexpr (WriteDigits) {
              if (!wide_digits) {
                st_u64<kWordStorePolicy>(&a.digits_lo[base_row + 1ull],
                                         pack_digits_lo_only(a, bc1, ram1, m1));
              } else {
                uint64_t dl1, dh1;
                pack_digits_wide(a, bc1, ram1, m1, dl1, dh1);
                st_u64<kWordStorePolicy>(&a.digits_lo[base_row + 1ull], dl1);
                st_u64<kWordStorePolicy>(&a.digits_hi[base_row + 1ull], dh1);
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
            st_u4_u64<kWordStorePolicy>(&a.words[6][base_row], b0p0 ? 0ull : w6_0, w6_1);
            st_u4_u64<kWordStorePolicy>(&a.words[7][base_row], b0p0 ? 0ull : w7_0,
                                        b0p0 ? 0ull : w7_1);
          } else {
            if (r0 < cnt && (batch + r0 >= 1u)) {
              st_u64<kWordStorePolicy>(&a.words[6][base_row], w6_0);
            }
            if (r1 < cnt && (batch + r1 >= 1u)) {
              st_u64<kWordStorePolicy>(&a.words[6][base_row + 1ull], w6_1);
            }
            if (r0 < cnt && (batch + r0 >= 2u)) {
              st_u64<kWordStorePolicy>(&a.words[7][base_row], w7_0);
            }
            if (r1 < cnt && (batch + r1 >= 2u)) {
              st_u64<kWordStorePolicy>(&a.words[7][base_row + 1ull], w7_1);
            }
          }
        }
      }
    }

    {
      const unsigned group_id = tid >> 3;
      const unsigned r = tid & 7u;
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
          apply_bit_chunks<TwoSheets>(a.bc_chunks, a.bc_chunk_count, bc_v, b0_1, b0_2, b0_3, b1_0,
                                      b1_1, b1_2, b1_3);
          if (ram_v != 0u) {
            apply_bit_chunks<TwoSheets>(a.ram_chunks, a.ram_chunk_count, ram_v, b0_1, b0_2, b0_3,
                                        b1_0, b1_1, b1_2, b1_3);
          }
        }
        if (track_sel) accumulate_converged_selector(s_sel, tid, active, sel_v);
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
            st_u4_u64<kBitsStorePolicy>(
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
              st_u4_u64<kBitsStorePolicy>(
                  a.bits1 + (static_cast<uint64_t>(g_base) + batch) * 4ull + sub * 2ull, oa, ob);
            }
          }
        }
      }
    }
    __syncwarp();
  }

  finish_warp_seg<Delayed>(a, seg_idx, in_grid, tid, regs, st, prev_addr, prev_ft1, prev_ft2,
                           track_sel ? s_sel : nullptr);
}

// Fills cross-segment Zicclsm delayed words (`words[6]` at `local_row == 0`,
// `words[7]` at `local_row == 0, 1`) and the first two padding rows.
__global__ void __launch_bounds__(kAuxThreads)
    bjg_exec_fixup_delayed_kernel(const __grid_constant__ ExecArgs a) {
  const uint32_t idx = blockIdx.x * kAuxThreads + threadIdx.x;
  if (idx > a.segment_count) return;

  uint64_t prev_addr = 0;
  uint64_t prev_ft1 = 0;
  uint64_t prev_ft2 = 0;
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
    if (a.words[6] != nullptr) {
      a.words[6][base] = base >= 1ull ? prev_addr : 0ull;
    }
    if (a.words[7] != nullptr) {
      a.words[7][base] = base >= 2ull ? prev_ft2 : 0ull;
      if (span_rows >= 2ull) {
        a.words[7][base + 1ull] = base + 1ull >= 2ull ? prev_ft1 : 0ull;
      }
    }
  } else if (a.padding.enabled != 0 && a.admitted_rows < a.cycles) {
    const uint64_t base = static_cast<uint64_t>(a.admitted_rows);
    if (a.words[6] != nullptr) {
      a.words[6][base] = base >= 1ull ? prev_addr : 0ull;
    }
    if (a.words[7] != nullptr) {
      a.words[7][base] = base >= 2ull ? prev_ft2 : 0ull;
      if (base + 1ull < a.cycles) {
        a.words[7][base + 1ull] = base + 1ull >= 2ull ? prev_ft1 : 0ull;
      }
    }
  }
}

__global__ void __launch_bounds__(kAuxThreads)
    bjg_exec_fill_padding_kernel(const __grid_constant__ ExecArgs a) {
  const uint64_t first = static_cast<uint64_t>(a.admitted_rows) +
                         static_cast<uint64_t>(blockIdx.x) * kAuxThreads + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kAuxThreads;
  const bool has_digits = a.digits_lo != nullptr;
  const bool wide_digits = has_digits && (a.digits_hi != nullptr);
  const bool two_sheets = a.two_sheets != 0;
  const bool has_w6 = a.words[6] != nullptr;
  const bool has_w7 = a.words[7] != nullptr;
  for (uint64_t row = first; row < a.cycles; row += stride) {
#pragma unroll
    for (unsigned w = 0; w < 6u; ++w) {
      st_u64<0>(&a.words[w][row], a.padding.words[w]);
    }
    if (has_w6) st_u64<0>(&a.words[6][row], a.padding.words[6]);
    if (has_w7) st_u64<0>(&a.words[7][row], a.padding.words[7]);
    if (has_digits) st_u64<0>(&a.digits_lo[row], a.padding.digit_lo);
    if (wide_digits) st_u64<0>(&a.digits_hi[row], a.padding.digit_hi);
    st_u32<0>(&a.index[row], a.padding.bytecode_index);
    st_u64<0>(&a.ram_trace[row], a.padding.ram_trace);
    uint64_t* dst0 = a.bits0 + row * 4ull;
    st_u4_u64<0>(dst0, a.padding.bits0[0], a.padding.bits0[1]);
    st_u4_u64<0>(dst0 + 2ull, a.padding.bits0[2], a.padding.bits0[3]);
    if (two_sheets && a.bits1 != nullptr) {
      uint64_t* dst1 = a.bits1 + row * 4ull;
      st_u4_u64<0>(dst1, a.padding.bits1[0], a.padding.bits1[1]);
      st_u4_u64<0>(dst1 + 2ull, a.padding.bits1[2], a.padding.bits1[3]);
    }
  }
}

template <bool Delayed, bool TwoSheets, bool WriteDigits>
cudaError_t launch_segments(const ExecArgs& args, unsigned blocks, cudaStream_t stream) {
  auto* fn = bjg_exec_segments_kernel<Delayed, TwoSheets, WriteDigits>;
  if (cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
      e != cudaSuccess) {
    return e;
  }
  fn<<<blocks, kWarpThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace

extern "C" int bjg_execute_segments(const ExecArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->program == nullptr || args->checkpoints == nullptr ||
      args->segments == nullptr || args->fault == nullptr || args->record_scratch == nullptr ||
      args->bits0 == nullptr || args->index == nullptr || args->ram_trace == nullptr ||
      args->segment_count == 0 || args->domain_count == 0 ||
      args->record_scratch_stride < args->domain_count || args->admitted_rows > args->cycles ||
      args->cycles > kMaxCycles || args->max_segment_rows == 0 ||
      args->max_segment_rows > (UINT32_MAX / kWarpThreads) ||
      args->program_extent > (1ull << 32) || args->ram_address_limit > (1ull << 35) ||
      args->bc_chunk_count > kMaxAddressChunks || args->ram_chunk_count > kMaxAddressChunks ||
      args->sidecar_port_cap != args->total_ports ||
      (args->sidecar_m_cap > 0 && args->sidecar_m == nullptr) ||
      (args->sidecar_port_cap > 0 && args->sidecar_port == nullptr) ||
      (args->sidecar_straddle_cap > 0 && args->sidecar_straddle == nullptr) ||
      (args->sidecar_binary_cap > 0 && args->sidecar_binary == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  for (unsigned w = 0; w < 6u; ++w) {
    if (args->words[w] == nullptr) return int(cudaErrorInvalidValue);
  }
  if (args->two_sheets != 0 && args->bits1 == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  if (args->admitted_rows < args->cycles && args->padding.enabled == 0) {
    return int(cudaErrorInvalidValue);
  }
  const bool delayed = args->zicclsm != 0;
  if (delayed && (args->boundaries == nullptr || args->words[6] == nullptr ||
                  args->words[7] == nullptr)) {
    return int(cudaErrorInvalidValue);
  }

  const unsigned blocks = (args->segment_count + kWarpThreads - 1u) / kWarpThreads;
  const bool two_sheets = args->two_sheets != 0;
  const bool write_digits = args->digits_lo != nullptr;
  cudaError_t err = cudaSuccess;
  if (delayed) {
    if (two_sheets) {
      err = write_digits ? launch_segments<true, true, true>(*args, blocks, stream)
                         : launch_segments<true, true, false>(*args, blocks, stream);
    } else {
      err = write_digits ? launch_segments<true, false, true>(*args, blocks, stream)
                         : launch_segments<true, false, false>(*args, blocks, stream);
    }
  } else {
    if (two_sheets) {
      err = write_digits ? launch_segments<false, true, true>(*args, blocks, stream)
                         : launch_segments<false, true, false>(*args, blocks, stream);
    } else {
      err = write_digits ? launch_segments<false, false, true>(*args, blocks, stream)
                         : launch_segments<false, false, false>(*args, blocks, stream);
    }
  }
  if (err != cudaSuccess) return int(err);

  if (args->padding.enabled != 0 && args->admitted_rows < args->cycles) {
    const uint64_t rem = static_cast<uint64_t>(args->cycles - args->admitted_rows);
    const uint64_t needed = (rem + kAuxThreads - 1ull) / kAuxThreads;
    const unsigned pad_blocks =
        static_cast<unsigned>(needed < kMaxFillBlocks ? needed : kMaxFillBlocks);
    bjg_exec_fill_padding_kernel<<<pad_blocks, kAuxThreads, 0, stream>>>(*args);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }

  if (delayed) {
    const unsigned fix_blocks = (args->segment_count + 1u + kAuxThreads - 1u) / kAuxThreads;
    bjg_exec_fixup_delayed_kernel<<<fix_blocks, kAuxThreads, 0, stream>>>(*args);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }

  return int(cudaGetLastError());
}
