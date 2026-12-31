#pragma once

#include "history.cuh"

#include "port_rank.cuh"

namespace bjc::exec {

struct BigintViewArgs {
  History history;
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
static_assert(sizeof(BigintViewArgs) == 160);

__host__ __device__ inline PortSelection select_bigint(const BigintViewArgs& a) {
  return {a.ports, a.offsets, a.fault, a.count, a.live, a.code, a.code};
}

__global__ void gather_ports(BigintViewArgs a) {
  const unsigned rank = port_rank(select_bigint(a));
  if (rank >= a.live) return;
  const unsigned i = blockIdx.x * kPortTile + threadIdx.x;
  const auto& p = a.ports[i];
  const unsigned words = a.accessors * 4;
  if (p.cycle >= a.cycles || p.port_count != a.accessors ||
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
  a.history.call(i, rank, a.lowest, a.ram_words, pre + 4 * a.writer, a.post,
                 a.post_words, a.fault);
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
  if (int e = prefix_ports(select_bigint(*args), stream)) return e;
  gather_ports<<<tiles, kPortTile, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
