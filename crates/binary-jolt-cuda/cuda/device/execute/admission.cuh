#pragma once

#include "types.cuh"

namespace bjc::exec {

struct AdmissionWindow {
  unsigned first[4];
  unsigned count[4];
};

// Port cycles and post ranges already belong to the scout. Keep the original
// sidecars in the arena and publish only the sparse admission fields.
__global__ void project_admission(const __grid_constant__ ExecArgs a, uint64_t* dst,
                                  AdmissionWindow w) {
  unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
  if (a.fault->code != 0) return;
  if (j < w.count[0]) {
    auto* row = dst + 2 * j;
    const auto& m = a.sidecar_m[w.first[0] + j];
    row[0] = m.advice;
    row[1] = m.cycle | (uint64_t(m.opcode) << 28) | (uint64_t(m.bc_idx) << 32);
    return;
  }
  dst += 2 * w.count[0];
  j -= w.count[0];
  if (j < w.count[1]) {
    auto* row = dst + 3 * j;
    const auto& p = a.sidecar_port[w.first[1] + j];
    const auto base = [&](unsigned k) -> uint64_t {
      return k < p.port_count ? (p.first_addr[k] - a.lowest_address) / 8 : 0;
    };
    const auto x = base(0), y = base(1), z = base(2);
    const bool valid = (x | y | z) < (a.ram_address_limit / 8);
    row[0] = x | (y << 32);
    row[1] = z | (uint64_t(p.advice_code) << 32) | (uint64_t(p.pre_len) << 48) |
             (uint64_t(valid ? p.port_count : 0) << 56);
    row[2] = p.tape_off;
    return;
  }
  dst += 3 * w.count[1];
  j -= w.count[1];
  if (j < w.count[2]) {
    auto* row = dst + 7 * j;
    const auto& s = a.sidecar_straddle[w.first[2] + j];
    row[0] = s.cycle | (uint64_t(s.kind_code) << 32) | (uint64_t(s.offset) << 40);
    row[1] = s.ram_index;
    row[2] = s.rd_pre;
    row[3] = s.pre[0];
    row[4] = s.pre[1];
    row[5] = s.kind_code <= 8 ? s.inc : s.delta[0];
    row[6] = s.delta[1];
    return;
  }
  dst += 7 * w.count[2];
  j -= w.count[2];
  if (j < w.count[3]) {
    auto* row = dst + 9 * j;
    const auto& b = a.sidecar_binary[w.first[3] + j];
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
                                  const unsigned* count, cudaStream_t stream) {
  using namespace bjc::exec;
  if (!a || !a->fault || !dst || !first || !count || a->cycles > (1u << 28) ||
      a->ram_address_limit > (8ull << 32)) return int(cudaErrorInvalidValue);
  const unsigned limits[] = {a->sidecar_m_cap, a->sidecar_port_cap,
                             a->sidecar_straddle_cap, a->sidecar_binary_cap};
  const void* inputs[] = {a->sidecar_m, a->sidecar_port, a->sidecar_straddle, a->sidecar_binary};
  constexpr size_t widths[] = {2, 3, 7, 9};
  AdmissionWindow w{};
  size_t rows = 0;
  for (unsigned k = 0; k < 4; ++k) {
    if (first[k] > limits[k] || count[k] > limits[k] - first[k] ||
        (count[k] && !inputs[k]) || count[k] > capacity / widths[k]) {
      return int(cudaErrorInvalidValue);
    }
    capacity -= count[k] * widths[k];
    rows += count[k];
    w.first[k] = first[k];
    w.count[k] = count[k];
  }
  if (!rows || rows > (1u << 28)) return int(cudaErrorInvalidValue);
  project_admission<<<(rows + 255) / 256, 256, 0, stream>>>(*a, dst, w);
  return int(cudaGetLastError());
}
