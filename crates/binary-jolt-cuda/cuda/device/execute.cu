// Single-pass device segment execution: one thread per 1,024-row segment,
// transposed register file in shared memory, exact replay checks with a sticky
// device fault, and optional Zicclsm boundary fixup and padding-tail fill.

#include <cstdint>
#include <cuda_runtime.h>

#include "execute/step.cuh"

namespace {

using namespace bjc::exec;

constexpr unsigned kExecThreads = 64u;
constexpr unsigned kAuxThreads = 256u;
constexpr uint64_t kMaxFillBlocks = 65535ull;

struct SharedRegFile {
  uint64_t (&table)[31][kExecThreads];
  unsigned tid;

  __device__ __forceinline__ uint64_t get(uint32_t reg) const {
    return table[reg - 1u][tid];
  }

  __device__ __forceinline__ void set(uint32_t reg, uint64_t val) {
    table[reg - 1u][tid] = val;
  }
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

template <bool Delayed>
__global__ void __launch_bounds__(kExecThreads, 6)
    bjg_exec_segments_kernel(const __grid_constant__ ExecArgs a) {
  __shared__ uint64_t s_regs[31][kExecThreads];
  __shared__ uint32_t s_selectors[kSelectorRows];
  __shared__ uint64_t s_cov_segs;
  __shared__ uint64_t s_cov_rows;

  static_assert(kExecThreads == kSelectorRows);
  const unsigned tid = threadIdx.x;
  const bool track_stats = a.stats != nullptr;
  const bool track_selectors = a.selector_counts != nullptr;
  if (track_stats || track_selectors) {
    if (track_selectors) {
      s_selectors[tid] = 0u;
    }
    if (track_stats && tid == 0) {
      s_cov_segs = 0;
      s_cov_rows = 0;
    }
    __syncthreads();
  }

  const uint32_t seg_idx = blockIdx.x * kExecThreads + tid;
  if (seg_idx < a.segment_count) {
    SharedRegFile regs{s_regs, tid};
    const SegmentOutcome out = execute_segment_body<Delayed>(
        a, seg_idx, regs, track_selectors ? s_selectors : nullptr);
    if (out.fault_code != kFaultNone) {
      latch_fault(a.fault, out.fault_code, seg_idx, out.fault_row, out.fault_pc);
    } else if (track_stats) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&s_cov_segs), 1ull);
      atomicAdd(reinterpret_cast<unsigned long long*>(&s_cov_rows),
                static_cast<unsigned long long>(out.rows));
    }
  }

  if (track_stats || track_selectors) {
    __syncthreads();
    if (track_selectors) {
      const uint32_t count = s_selectors[tid];
      if (count != 0u) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&a.selector_counts[tid]),
                  static_cast<unsigned long long>(count));
      }
    }
    if (track_stats && tid == 0) {
      if (s_cov_segs != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_segments),
                  static_cast<unsigned long long>(s_cov_segs));
      }
      if (s_cov_rows != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_rows),
                  static_cast<unsigned long long>(s_cov_rows));
      }
    }
  }
}

// Fills cross-segment Zicclsm delayed words (`words[6]` at `local_row == 0`,
// `words[7]` at `local_row == 0, 1`) and the first two padding rows.
__global__ void __launch_bounds__(kAuxThreads)
    bjg_exec_fixup_delayed_kernel(const __grid_constant__ ExecArgs a) {
  const uint32_t idx = blockIdx.x * kAuxThreads + threadIdx.x;
  if (idx > a.segment_count) return;

  // Find up to two preceding non-empty segments' trailing values.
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
  const bool wide_digits = (a.digits_lo != nullptr) && (a.digits_hi != nullptr);
  const bool two_sheets = a.two_sheets != 0;
  for (uint64_t row = first; row < a.cycles; row += stride) {
#pragma unroll
    for (unsigned w = 0; w < kWords; ++w) {
      if (a.words[w] != nullptr) a.words[w][row] = a.padding.words[w];
    }
    if (a.digits_lo != nullptr) a.digits_lo[row] = a.padding.digit_lo;
    if (wide_digits) a.digits_hi[row] = a.padding.digit_hi;
    if (a.index != nullptr) a.index[row] = a.padding.bytecode_index;
    if (a.ram_trace != nullptr) a.ram_trace[row] = a.padding.ram_trace;
    if (a.bits0 != nullptr) {
      uint64_t* dst = a.bits0 + row * 4ull;
      dst[0] = a.padding.bits0[0];
      dst[1] = a.padding.bits0[1];
      dst[2] = a.padding.bits0[2];
      dst[3] = a.padding.bits0[3];
    }
    if (two_sheets && a.bits1 != nullptr) {
      uint64_t* dst = a.bits1 + row * 4ull;
      dst[0] = a.padding.bits1[0];
      dst[1] = a.padding.bits1[1];
      dst[2] = a.padding.bits1[2];
      dst[3] = a.padding.bits1[3];
    }
  }
}

}  // namespace

extern "C" int bjg_execute_segments(const ExecArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->program == nullptr || args->checkpoints == nullptr ||
      args->segments == nullptr || args->fault == nullptr || args->record_scratch == nullptr ||
      args->bits0 == nullptr || args->index == nullptr || args->ram_trace == nullptr ||
      args->segment_count == 0 || args->domain_count == 0 ||
      args->record_scratch_stride < args->domain_count || args->admitted_rows > args->cycles ||
      args->cycles > kMaxCycles || args->max_segment_rows == 0 ||
      args->max_segment_rows > (UINT32_MAX / kExecThreads) ||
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

  const unsigned blocks = (args->segment_count + kExecThreads - 1u) / kExecThreads;
  if (delayed) {
    bjg_exec_segments_kernel<true><<<blocks, kExecThreads, 0, stream>>>(*args);
  } else {
    bjg_exec_segments_kernel<false><<<blocks, kExecThreads, 0, stream>>>(*args);
  }
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);

  if (args->padding.enabled != 0 && args->admitted_rows < args->cycles) {
    const uint64_t rem = static_cast<uint64_t>(args->cycles - args->admitted_rows);
    const uint64_t needed = (rem + kAuxThreads - 1ull) / kAuxThreads;
    const unsigned pad_blocks = static_cast<unsigned>(needed < kMaxFillBlocks ? needed : kMaxFillBlocks);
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
