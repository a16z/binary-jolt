#pragma once

#include "types.cuh"

namespace bjc::exec {

struct AdmissionWindow {
  unsigned first[2];
  unsigned count[2];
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
  if (j < a.segment_count && w.count[0]) {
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
      const unsigned index = rank++ - w.first[0];
      if (index >= w.count[0]) continue;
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
  dst += 4 * w.count[0];
  if (j < w.count[1]) {
    auto* row = dst + 9 * j;
    const auto& b = a.sidecar_binary[w.first[1] + j];
    row[0] = b.rs1;
    row[1] = b.rs2;
    row[2] = b.rd_pre;
    row[3] = b.inc;
    row[4] = b.rs1_hi;
    row[5] = b.rs2_hi;
    row[6] = b.rd_hi_pre;
    row[7] = b.rd_hi_post;
    row[8] = b.cycle | (uint64_t(b.kind) << 32) | (uint64_t(b.flavour) << 40);
  }
}

}  // namespace bjc::exec

extern "C" int bjg_exec_admission(const bjc::exec::ExecArgs* a, uint64_t* dst,
                                  size_t capacity, const unsigned* first,
                                  const unsigned* count, const unsigned* codes,
                                  unsigned keccak, cudaStream_t stream) {
  using namespace bjc::exec;
  if (!a || !a->fault || !a->segments || !codes || keccak > a->sidecar_port_cap ||
      !dst || !first || !count || a->cycles > (1u << 28) ||
      a->ram_address_limit > (8ull << 32)) return int(cudaErrorInvalidValue);
  const unsigned limits[] = {keccak, a->sidecar_binary_cap};
  const void* inputs[] = {a->sidecar_port, a->sidecar_binary};
  constexpr size_t widths[] = {4, 9};
  AdmissionWindow w{};
  w.keccak = keccak;
  for (unsigned k = 0; k < 4; ++k) w.codes[k] = codes[k];
  for (unsigned k = 0; k < 2; ++k) {
    if (first[k] > limits[k] || count[k] > limits[k] - first[k] ||
        (count[k] && !inputs[k]) || count[k] > capacity / widths[k]) {
      return int(cudaErrorInvalidValue);
    }
    capacity -= count[k] * widths[k];
    w.first[k] = first[k];
    w.count[k] = count[k];
  }
  const unsigned rows = w.count[0] && a->segment_count > w.count[1]
                            ? a->segment_count : w.count[1];
  if (!rows || rows > (1u << 28)) return int(cudaErrorInvalidValue);
  project_admission<<<(rows + 255) / 256, 256, 0, stream>>>(*a, dst, w);
  return int(cudaGetLastError());
}
