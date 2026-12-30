#pragma once

#include "place.cuh"
#include "sha3.cuh"

namespace bjc::exec {

struct Keccak {
  const ExecSidecarPortRaw* ports;
  const uint64_t* tape;
  const uint64_t* post;
  const unsigned* indices;
  const Rule* rules;
  uint64_t* rows;
  unsigned* fault;
  uint64_t tape_words, post_words, lowest;
  unsigned port_count, live, capacity, rule_count, height, sponge, codes[2];
};
static_assert(sizeof(Keccak) == 112);

__global__ void place_keccak(const __grid_constant__ Keccak p) {
  unsigned rank = blockIdx.x * blockDim.x + threadIdx.x;
  if (rank >= p.capacity) return;
  uint64_t state[25] = {};
  const ExecSidecarPortRaw* call = nullptr;
  unsigned second = 0;
  if (rank < p.live) {
    unsigned index = p.indices[rank];
    if (index >= p.port_count) {
      atomicExch(p.fault, 1u);
      return;
    }
    call = p.ports + index;
    second = call->advice_code == p.codes[1];
    unsigned pre = p.sponge ? (second ? 42 : 25) : 12;
    unsigned post = p.sponge ? 25 : 4;
    if (call->advice_code != p.codes[second] || call->pre_len != pre || call->post_len != post ||
        call->tape_off > p.tape_words || pre > p.tape_words - call->tape_off ||
        call->post_start > p.post_words || post > p.post_words - call->post_start) {
      atomicExch(p.fault, 2u);
      return;
    }
    const auto* words = p.tape + call->tape_off;
    if (p.sponge) {
#pragma unroll
      for (unsigned j = 0; j < 25; ++j)
        state[j] = words[j] ^ ((second && j < 17) ? words[25 + j] : 0);
    } else {
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) state[j] = words[j];
      state[8] = second ? KECCAK_PAD : SHA3_PAD;
      state[16] = 1ull << 63;
    }
  }
  // Padding commits the round-12 checkpoint of the zero state.
  constexpr auto rc = keccak_round_constants();
#pragma unroll
  for (unsigned round = 0; round < 12; ++round) keccak_round(state, rc.values[round]);
  for (unsigned k = 0; k < p.rule_count; ++k) {
    const Rule& r = p.rules[k];
    if (rank < r.first || rank >= r.end) continue;
    uint64_t cell = uint64_t(rank - r.first + r.offset) << r.log_width;
    if (r.field == 5) {
      unsigned lanes = 1u << (r.log_width - 6);
#pragma unroll
      for (unsigned j = 0; j < 25; ++j)
        if (j >= r.shift && j - r.shift < lanes)
          put(p, r, cell + 64 * (j - r.shift), state[j]);
    } else if (call) {
      if (r.field == 6) {
        unsigned lanes = 1u << (r.log_width - 6);
        for (unsigned j = 0; j < lanes && r.shift + j < call->post_len; ++j) {
          auto old = p.tape[call->tape_off + (p.sponge ? 0 : 8) + r.shift + j];
          put(p, r, cell + 64 * j, old ^ p.post[call->post_start + r.shift + j]);
        }
      } else if (r.field == 7) {
        put(p, r, cell, 1u << second);
      } else {
        uint64_t value = call->cycle;
        if (r.field) {
          unsigned port = r.field == 1 ? 0 : r.field - 7;
          value = port < call->port_count ? (call->first_addr[port] - p.lowest) / 8 : 0;
        }
        unsigned digit = (value >> r.shift) & r.mask;
        if (digit >= r.lo && digit < r.hi)
          put(p, r, cell + r.local + digit - r.lo, 1);
      }
    }
  }
}

}  // namespace bjc::exec

extern "C" int bjg_exec_keccak(const bjc::exec::Keccak* p, cudaStream_t stream) {
  if (!p || !p->capacity || p->live > p->capacity || p->live > p->port_count ||
      !p->height || !p->rule_count || !p->rows || !p->rules || !p->fault ||
      !p->ports || !p->tape || !p->post || !p->indices) return int(cudaErrorInvalidValue);
  bjc::exec::place_keccak<<<(p->capacity - 1) / 128 + 1, 128, 0, stream>>>(*p);
  return int(cudaGetLastError());
}
