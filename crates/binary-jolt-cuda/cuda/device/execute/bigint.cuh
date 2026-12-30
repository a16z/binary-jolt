#pragma once

#include "types.cuh"

namespace bjc::exec {

struct BigintViewArgs {
  const ExecSidecarPortRaw* ports;
  const uint64_t* tape;
  const uint64_t* post;
  uint32_t* offsets;
  uint32_t* headers;
  uint64_t* old;
  uint64_t* deltas;
  uint32_t* fault;
  uint64_t tape_words;
  uint64_t post_words;
  uint64_t lowest;
  uint32_t count;
  uint32_t live;
  uint32_t cycles;
  uint32_t ram_words;
  uint32_t code;
  uint32_t flavour;
  uint32_t accessors;
  uint32_t writer;
};
static_assert(sizeof(BigintViewArgs) == 120);

constexpr unsigned kPortTile = 256;

__global__ void count_ports(BigintViewArgs a) {
  const unsigned i = blockIdx.x * kPortTile + threadIdx.x;
  const unsigned count = __syncthreads_count(i < a.count && a.ports[i].advice_code == a.code);
  if (threadIdx.x == 0) a.offsets[blockIdx.x] = count;
}

// The scan covers one count per tile. The stream orders it before the scatter.
__global__ void scan_ports(BigintViewArgs a, unsigned tiles) {
  unsigned n = 0;
  for (unsigned i = 0; i < tiles; ++i) {
    const unsigned count = a.offsets[i];
    a.offsets[i] = n;
    n += count;
  }
  if (n != a.live) a.fault[0] = kFaultRecordCountMismatch;
}

__global__ void gather_ports(BigintViewArgs a) {
  const unsigned i = blockIdx.x * kPortTile + threadIdx.x;
  const bool hit = i < a.count && a.ports[i].advice_code == a.code;
  const unsigned mask = __ballot_sync(0xffffffffu, hit);
  const unsigned warp = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  __shared__ unsigned counts[kPortTile / 32];
  if (lane == 0) counts[warp] = __popc(mask);
  __syncthreads();
  if (!hit) return;
  unsigned rank = a.offsets[blockIdx.x] + __popc(mask & ((1u << lane) - 1u));
  for (unsigned j = 0; j < warp; ++j) rank += counts[j];
  const auto& p = a.ports[i];
  const unsigned words = a.accessors * 4;
  if (rank >= a.live || p.cycle >= a.cycles || p.port_count != a.accessors ||
      p.pre_len != words || p.post_len != 4 || p.tape_off > a.tape_words ||
      words > a.tape_words - p.tape_off || p.post_start > a.post_words ||
      4 > a.post_words - p.post_start) {
    atomicExch(a.fault, kFaultPortOutput);
    return;
  }
  auto* header = a.headers + rank * 4;
  header[0] = p.cycle | (a.flavour << 26);
  for (unsigned j = 0; j < 3; ++j) {
    const uint64_t base = p.first_addr[j] - a.lowest;
    if (j < a.accessors &&
        (p.first_addr[j] < a.lowest || (base & 7u) || base / 8 > a.ram_words - 4)) {
      atomicExch(a.fault, kFaultAddressOutsideRam);
      return;
    }
    header[1 + j] = j < a.accessors ? static_cast<uint32_t>(base / 8) : 0;
  }
  const auto* pre = a.tape + p.tape_off;
  for (unsigned j = 0; j < words; ++j) a.old[rank * words + j] = pre[j];
  for (unsigned j = 0; j < 4; ++j) {
    a.deltas[rank * 4 + j] = pre[4 * a.writer + j] ^ a.post[p.post_start + j];
  }
}

}  // namespace bjc::exec

extern "C" int bjg_exec_bigint_view(const bjc::exec::BigintViewArgs* args, cudaStream_t stream) {
  using namespace bjc::exec;
  if (!args || !args->ports || !args->tape || !args->post || !args->offsets ||
      !args->headers || !args->old || !args->deltas || !args->fault ||
      args->accessors < 2 || args->accessors > 3 || args->writer >= args->accessors ||
      args->cycles > (1u << 26) || args->flavour >= 64 || args->ram_words < 4 ||
      !args->count || args->count > args->cycles || args->live > args->count) {
    return int(cudaErrorInvalidValue);
  }
  const unsigned tiles = (args->count + kPortTile - 1) / kPortTile;
  count_ports<<<tiles, kPortTile, 0, stream>>>(*args);
  if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
  scan_ports<<<1, 1, 0, stream>>>(*args, tiles);
  if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
  gather_ports<<<tiles, kPortTile, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
