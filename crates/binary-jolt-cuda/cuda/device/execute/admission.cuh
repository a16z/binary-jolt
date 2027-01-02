#pragma once

#include "types.cuh"

namespace bjc::exec {

struct AdmissionWindow {
  unsigned first;
  unsigned count;
  unsigned codes[4];
  unsigned keccak;
};

// Scout prefixes give each segment a disjoint interval of Keccak ranks.
// Xbigint stays in the executor arena for the class gathers and RAM history.
__global__ void project_admission(const __grid_constant__ ExecArgs a, uint64_t* dst,
                                  AdmissionWindow w) {
  const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ unsigned fault;
  if (threadIdx.x == 0) fault = atomicAdd(&a.fault->code, 0u);
  __syncthreads();
  if (fault != 0) return;
  if (j < a.segment_count) {
    const auto& seg = a.segments[j];
    unsigned rank = seg.keccak_start;
    const unsigned end = j + 1 < a.segment_count ? a.segments[j + 1].keccak_start : w.keccak;
    for (unsigned i = seg.port_start; i < seg.port_end; ++i) {
      const auto& p = a.sidecar_port[i];
      const auto code = p.advice_code;
      if (code != w.codes[0] && code != w.codes[1] &&
          code != w.codes[2] && code != w.codes[3]) continue;
      if (rank >= end) {
        atomicCAS(&a.fault->code, 0u, unsigned(kFaultRecordCountMismatch));
        return;
      }
      const unsigned index = rank++ - w.first;
      if (index >= w.count) continue;
      auto* row = dst + 4 * index;
      const auto base = [&](unsigned k) -> uint64_t {
        return k < p.port_count ? (p.first_addr[k] - a.lowest_address) / 8 : 0;
      };
      const auto x = base(0), y = base(1), z = base(2);
      if ((x | y | z) >= (a.ram_address_limit / 8) || p.port_count > 3 ||
          p.pre_len > 255 || p.post_len > 63) {
        atomicCAS(&a.fault->code, 0u, unsigned(kFaultPortOutput));
        return;
      }
      row[0] = x | (y << 32);
      row[1] = z | (uint64_t(code) << 32) | (uint64_t(p.pre_len) << 48) |
               (uint64_t(p.port_count) << 56) | (uint64_t(p.post_len) << 58);
      row[2] = p.tape_off;
      row[3] = p.cycle | (uint64_t(p.post_start) << 32);
    }
    if (rank != end) atomicCAS(&a.fault->code, 0u, unsigned(kFaultRecordCountMismatch));
  }
}

}  // namespace bjc::exec

extern "C" int bjg_exec_admission(const bjc::exec::ExecArgs* a, uint64_t* dst,
                                  size_t capacity, unsigned first,
                                  unsigned count, const unsigned* codes,
                                  unsigned keccak, cudaStream_t stream) {
  using namespace bjc::exec;
  if (!a || !a->fault || !a->segments || !a->sidecar_port || !codes || !dst ||
      !count || first > keccak || count > keccak - first || count > capacity / 4 ||
      keccak > a->sidecar_port_cap || a->cycles > (1u << 28) ||
      a->ram_address_limit > (8ull << 32) || !a->segment_count ||
      a->segment_count > (1u << 28)) return int(cudaErrorInvalidValue);
  AdmissionWindow w{first, count, {}, keccak};
  for (unsigned k = 0; k < 4; ++k) w.codes[k] = codes[k];
  project_admission<<<(a->segment_count + 255) / 256, 256, 0, stream>>>(*a, dst, w);
  return int(cudaGetLastError());
}
