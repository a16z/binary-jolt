#pragma once

#include "types.cuh"

namespace bjc::exec {

constexpr unsigned kPortTile = 256;

struct PortSelection {
  const ExecSidecarPortRaw* ports;
  unsigned* offsets;
  unsigned* fault;
  unsigned count, live, first, second;

  __device__ bool selected(unsigned i) const {
    if (i >= count) return false;
    const unsigned code = ports[i].advice_code;
    return code == first || code == second;
  }
};

__global__ void count_ports(PortSelection a) {
  const unsigned i = blockIdx.x * kPortTile + threadIdx.x;
  const unsigned count = __syncthreads_count(a.selected(i));
  if (threadIdx.x == 0) a.offsets[blockIdx.x] = count;
}

// The scan covers one count per tile. The stream orders it before the scatter.
__global__ void scan_ports(PortSelection a, unsigned tiles) {
  unsigned n = 0;
  for (unsigned i = 0; i < tiles; ++i) {
    const unsigned count = a.offsets[i];
    a.offsets[i] = n;
    n += count;
  }
  if (n != a.live) atomicCAS(a.fault, 0u, unsigned(kFaultRecordCountMismatch));
}

__device__ __forceinline__ unsigned port_rank(PortSelection a) {
  const unsigned i = blockIdx.x * kPortTile + threadIdx.x;
  const bool hit = a.selected(i);
  const unsigned mask = __ballot_sync(0xffffffffu, hit);
  const unsigned warp = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  __shared__ unsigned counts[kPortTile / 32];
  if (lane == 0) counts[warp] = __popc(mask);
  __syncthreads();
  if (!hit) return a.live;
  unsigned rank = a.offsets[blockIdx.x] + __popc(mask & ((1u << lane) - 1u));
  for (unsigned j = 0; j < warp; ++j) rank += counts[j];
  if (rank >= a.live) {
    atomicExch(a.fault, unsigned(kFaultRecordCountMismatch));
    return a.live;
  }
  return rank;
}

inline int prefix_ports(PortSelection a, cudaStream_t stream) {
  if (!a.count) return int(cudaSuccess);
  const unsigned tiles = (a.count + kPortTile - 1) / kPortTile;
  count_ports<<<tiles, kPortTile, 0, stream>>>(a);
  if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
  scan_ports<<<1, 1, 0, stream>>>(a, tiles);
  return int(cudaGetLastError());
}

}  // namespace bjc::exec
