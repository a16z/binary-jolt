#pragma once

#include "bigint/ports.cuh"
#include "launch.cuh"

namespace bjg {

struct RecordLine {
  F128 low, slope;

  __device__ __forceinline__ F128 at(unsigned x) const {
    return f128_add(low, bjc::bigint_ports::mul_small(slope, x));
  }
};

// Each group of W lanes contributes one value per sample. Only warp zero
// needs the block totals, with sample x in lane x.
template <unsigned W>
__device__ __forceinline__ F128 record_block_sum(F128 value) {
  static_assert(W <= 32 && (W & (W - 1)) == 0);
  __shared__ F128 sums[kWarps][W];
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
#pragma unroll
  for (unsigned d = 16; d >= W; d >>= 1) value = f128_add(value, shuffle_xor(value, d));
  if (lane < W) sums[warp][lane] = value;
  __syncthreads();
  F128 total{0, 0};
  if (threadIdx.x < W) {
#pragma unroll
    for (unsigned w = 0; w < kWarps; ++w) total = f128_add(total, sums[w][lane]);
  }
  return total;
}

// Publish a contiguous row of partials per block. The last arrival acquires
// all rows and returns their sum in its first warp for interpolation.
template <unsigned W>
__device__ __forceinline__ bool record_grid_sum(F128& value, unsigned width, Scratch scratch) {
  const unsigned tid = threadIdx.x;
  value = record_block_sum<W>(value);
  if (gridDim.x == 1u) return tid < 32u;

  __shared__ bool last;
  cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*scratch.counter);
  if (tid < 32u) {
    if (tid < width) scratch.partials[blockIdx.x * width + tid] = value;
    __syncwarp();
    if (tid == 0) last = counter.fetch_add(1u, cuda::memory_order_acq_rel) == gridDim.x - 1u;
  }
  __syncthreads();
  if (!last) return false;

  const unsigned x = tid % W;
  value = {0, 0};
  if (x < width) {
    for (unsigned b = tid / W; b < gridDim.x; b += kBlockThreads / W) {
      const ulonglong2 p = __ldcg(
          reinterpret_cast<const ulonglong2*>(&scratch.partials[b * width + x]));
      value = f128_add(value, F128{p.x, p.y});
    }
  }
  value = record_block_sum<W>(value);
  if (tid == 0) counter.store(0u, cuda::memory_order_relaxed);
  return tid < 32u;
}

}  // namespace bjg
