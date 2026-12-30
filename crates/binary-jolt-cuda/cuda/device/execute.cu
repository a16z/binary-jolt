// Each thread replays one segment and writes complete sectors in cycle order.
// A disjoint set of blocks fills the padding suffix on the final launch.

#include <cstdint>
#include <cuda_runtime.h>

#include "execute/step.cuh"
#include "execute/bigint.cuh"
#include "execute/admission.cuh"
#include "execute/place.cuh"
#include "execute/keccak.cuh"

namespace {

using namespace bjc::exec;

constexpr unsigned kExecThreads = 64u;
// Three batches for 65,536 segments at 64 threads per block.
constexpr unsigned kBatchBlocks = 342;
constexpr unsigned kMaxFillBlocks = 4096;
constexpr unsigned kTapeGroup = 8192;
constexpr unsigned kTapeTile = 1024;
static_assert(kTapeGroup % kTapeTile == 0);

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

// Validate the whole partition before any thread writes. A malformed middle
// segment can otherwise let two non-neighbouring segments write the same row.
__global__ void check_partition(const __grid_constant__ ExecArgs a) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.segment_count) return;
  const auto& seg = a.segments[i];
  bool valid = seg.entry_ckpt < a.checkpoint_count && seg.exit_ckpt < a.checkpoint_count &&
               seg.port_start <= seg.port_end && seg.m_start <= seg.m_end &&
               seg.straddle_start <= seg.straddle_end && seg.binary_start <= seg.binary_end;
  if (valid) {
    const auto start = a.checkpoints[seg.entry_ckpt].row;
    const auto end = a.checkpoints[seg.exit_ckpt].row;
    const auto limit = i + 1 == a.segment_count ? a.admitted_rows : a.segments[i + 1].output_offset;
    valid = (i != 0 || seg.output_offset == 0) && start <= end &&
            seg.output_offset <= limit && end - start == limit - seg.output_offset;
    if (i != 0) {
      const auto& prev = a.segments[i - 1];
      valid = valid && prev.port_end <= seg.port_start && prev.m_end <= seg.m_start &&
              prev.straddle_end <= seg.straddle_start && prev.binary_end <= seg.binary_start;
    }
  }
  if (!valid) latch_fault(a.fault, kFaultGeometry, i, 0, 0);
}

__device__ __forceinline__ void fill_padding(const ExecArgs& a, unsigned block, unsigned blocks) {
  const uint32_t first = a.admitted_rows + block * kExecThreads + threadIdx.x;
  for (uint32_t row = first; row < a.cycles; row += blocks * kExecThreads) {
#pragma unroll
    for (unsigned w = 0; w < 6; ++w) a.words[w][row] = a.padding.words[w];
    if (a.zicclsm) {
      if (row + 1u < a.cycles) a.words[6][row + 1u] = a.padding.words[6];
      if (row + 2u < a.cycles) a.words[7][row + 2u] = a.padding.words[7];
    }
    a.index[row] = a.padding.bytecode_index;
    a.ram_trace[row] = a.padding.ram_trace;
    const uint64_t* b = a.padding.bits0;
    store_sector(a.bits0 + row * 4ull, b[0], b[1], b[2], b[3]);
    if (a.two_sheets) {
      b = a.padding.bits1;
      store_sector(a.bits1 + row * 4ull, b[0], b[1], b[2], b[3]);
    }
  }
}

// Each group starts at a u32 offset in the packed buffer. Codes below
// 0x8000 are immediate. The two other tags name a one- or two-word literal.
__device__ __forceinline__ void unpack_tile(const ExecArgs& a) {
  const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * kTapeTile;
  const uint64_t header = a.tape[begin / kTapeGroup];
  const uint64_t base = header & ((1ull << 48) - 1);
  const uint64_t count = header >> 48;
  const uint64_t limit = base + count;
  const uint64_t groups = (a.tape_len + kTapeGroup - 1) / kTapeGroup;
  const auto* codes = reinterpret_cast<const uint16_t*>(a.tape + groups);
  const auto* dict = reinterpret_cast<const uint32_t*>(a.tape);
  const uint64_t first_literal = 2ull * (groups + (a.tape_len + 3) / 4);
  // A group of immediates can have an empty dictionary at the very end.
  if (base < first_literal || count > 2u * kTapeGroup ||
      limit > 2ull * a.packed_tape_words || (base & 1u)) {
    if (threadIdx.x == 0) latch_fault(a.fault, kFaultGeometry, 0, begin, 0);
    for (uint64_t i = begin + threadIdx.x; i < min(begin + kTapeTile, a.tape_len);
         i += kExecThreads) {
      a.decoded_tape[i] = 0;
    }
    return;
  }
#pragma unroll
  for (unsigned k = 0; k < kTapeTile; k += kExecThreads) {
    const uint64_t i = begin + k + threadIdx.x;
    if (i < a.tape_len) {
      const unsigned code = codes[i];
      uint64_t v = code;
      if (code >= 0x8000u) {
        const uint64_t off = base + (code & 0x3fffu);
        const bool wide = code >= 0xc000u;
        if (off + unsigned(wide) >= limit) {
          latch_fault(a.fault, kFaultGeometry, 0, i, 0);
          a.decoded_tape[i] = 0;
          continue;
        }
        v = dict[off];
        if (wide) v |= uint64_t(dict[off + 1]) << 32;
      }
      a.decoded_tape[i] = v;
    }
  }
}

__global__ void __launch_bounds__(kExecThreads, 4)
    bjg_exec_segments_kernel(const __grid_constant__ ExecArgs a, unsigned first, unsigned blocks) {
  if (blocks == 0) {
    unpack_tile(a);
    return;
  }
  if (blockIdx.x >= blocks) {
    fill_padding(a, blockIdx.x - blocks, gridDim.x - blocks);
    return;
  }
  const uint32_t seg_idx = (first + blockIdx.x) * kExecThreads + threadIdx.x;
  if (a.zicclsm && seg_idx == 0) {
    a.words[6][0] = 0;
    a.words[7][0] = 0;
    if (a.cycles > 1) a.words[7][1] = 0;
  }
  __shared__ uint64_t s_regs[31][kExecThreads];
  __shared__ uint32_t s_selectors[kSelectorRows];
  __shared__ uint64_t s_cov_segs;
  __shared__ uint64_t s_cov_rows;

  const unsigned tid = threadIdx.x;
  const bool track_stats = a.stats != nullptr;
  static_assert(kExecThreads == kSelectorRows);
  s_selectors[tid] = 0;
  if (track_stats && tid == 0) {
    s_cov_segs = 0;
    s_cov_rows = 0;
  }
  __syncthreads();

  if (seg_idx < a.segment_count && atomicAdd(&a.fault->code, 0u) == kFaultNone) {
    SharedRegFile regs{s_regs, tid};
    const SegmentOutcome out = execute_segment_body(a, seg_idx, regs, s_selectors);
    if (out.fault_code != kFaultNone) {
      latch_fault(a.fault, out.fault_code, seg_idx, out.fault_row, out.fault_pc);
    } else if (track_stats) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&s_cov_segs), 1ull);
      atomicAdd(reinterpret_cast<unsigned long long*>(&s_cov_rows),
                static_cast<unsigned long long>(out.rows));
    }
  }

  __syncthreads();
  const uint32_t count = s_selectors[tid];
  if (count != 0u) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&a.selector_counts[tid]),
              static_cast<unsigned long long>(count));
  }
  if (track_stats && tid == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_segments),
              static_cast<unsigned long long>(s_cov_segs));
    atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats->covered_rows),
              static_cast<unsigned long long>(s_cov_rows));
  }
}

// Bound the number of simultaneously open output streams. The blocks in
// each grid cover consecutive segments and always use the original offsets.
int launch_batches(const ExecArgs& a, cudaStream_t stream) {
  check_partition<<<(a.segment_count - 1u) / 256u + 1u, 256, 0, stream>>>(a);
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  // The unpack grid has no replay blocks. Stream order makes its decoded
  // tape visible to every subsequent batch without a device synchronization.
  if (a.tape_len != 0) {
    const unsigned tiles = (a.tape_len + kTapeTile - 1) / kTapeTile;
    bjg_exec_segments_kernel<<<tiles, kExecThreads, 0, stream>>>(a, 0, 0);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  const unsigned blocks = (a.segment_count - 1u) / kExecThreads + 1u;
  const unsigned tail = (a.cycles - a.admitted_rows + kExecThreads - 1u) / kExecThreads;
  for (unsigned first = 0; first < blocks; first += kBatchBlocks) {
    const unsigned batch = min(blocks - first, kBatchBlocks);
    const unsigned fill = first + batch == blocks ? min(tail, kMaxFillBlocks) : 0u;
    bjg_exec_segments_kernel<<<batch + fill, kExecThreads, 0, stream>>>(a, first, batch);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  return int(cudaSuccess);
}

}  // namespace

extern "C" int bjg_execute_segments(const ExecArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->program == nullptr || args->checkpoints == nullptr ||
      args->segments == nullptr || args->fault == nullptr || args->record_scratch == nullptr ||
      args->bits0 == nullptr || args->index == nullptr || args->ram_trace == nullptr ||
      args->segment_count == 0 || args->domain_count == 0 ||
      (args->total_ports && !args->ports) || (args->post_words_len && !args->post_words) ||
      (args->expected_records_len && !args->expected_records) ||
      args->record_scratch_stride < args->domain_count || args->admitted_rows > args->cycles ||
      args->cycles == 0 || args->cycles > kMaxCycles || args->max_segment_rows == 0 ||
      args->max_segment_rows > (UINT32_MAX / kExecThreads) ||
      args->bc_chunk_count > kMaxAddressChunks || args->ram_chunk_count > kMaxAddressChunks ||
      args->selector_counts == nullptr || args->sidecar_port_cap != args->total_ports ||
      (args->sidecar_m_cap > 0 && args->sidecar_m == nullptr) ||
      (args->sidecar_port_cap > 0 && args->sidecar_port == nullptr) ||
      (args->sidecar_straddle_cap > 0 && args->sidecar_straddle == nullptr) ||
      (args->sidecar_binary_cap > 0 && args->sidecar_binary == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  if ((reinterpret_cast<uintptr_t>(args->program) & 15u) ||
      ((reinterpret_cast<uintptr_t>(args->tape) |
        reinterpret_cast<uintptr_t>(args->decoded_tape)) & 7u)) {
    return int(cudaErrorInvalidValue);
  }
  if (args->tape_len != 0 &&
      (!args->tape || !args->decoded_tape || args->tape_len > 4ull * args->packed_tape_words ||
       (args->tape_len + kTapeGroup - 1) / kTapeGroup + (args->tape_len + 3) / 4 >
           args->packed_tape_words)) {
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
  if (args->zicclsm && (!args->words[6] || !args->words[7])) return int(cudaErrorInvalidValue);

  // All vector writes use a naturally aligned base in the arena.
  uintptr_t vectors = reinterpret_cast<uintptr_t>(args->bits0) |
                      reinterpret_cast<uintptr_t>(args->bits1) |
                      reinterpret_cast<uintptr_t>(args->ram_trace) |
                      reinterpret_cast<uintptr_t>(args->index);
  for (auto* ptr : args->words) vectors |= reinterpret_cast<uintptr_t>(ptr);
  if ((vectors & 31u) != 0) return int(cudaErrorInvalidValue);
  return launch_batches(*args, stream);
}
