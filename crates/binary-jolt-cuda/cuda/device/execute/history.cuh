#pragma once

#include "types.cuh"

namespace bjc::exec {

// Replay emits two strictly cycle-ordered, disjoint sequences. An entry's
// merged ordinal is its own index plus the other sequence's lower bound.
template <typename Record>
__device__ unsigned preceding(const Record* records, unsigned n, unsigned cycle) {
  unsigned lo = 0;
  while (lo < n) {
    const unsigned mid = lo + (n - lo) / 2;
    if (records[mid].cycle < cycle) lo = mid + 1;
    else n = mid;
  }
  return lo;
}

struct History {
  uint64_t* events;
  uint64_t* deltas;
  const ExecSidecarPortRaw* ports;
  const DeviceStraddle* crossings;
  unsigned calls, straddles;

  __device__ void crossing(unsigned i, unsigned* fault) const {
    const auto& s = crossings[i];
    const unsigned before = preceding(ports, calls, s.cycle);
    if (before < calls && ports[before].cycle == s.cycle) {
      atomicCAS(fault, 0u, unsigned(kFaultPortOutput));
      return;
    }
    auto* out = events + 6ull * (i + before);
    out[0] = s.cycle | (uint64_t(s.kind_code) << 32) | (uint64_t(s.offset) << 40);
    out[1] = s.ram_index;
    out[2] = s.pre[0];
    out[3] = s.pre[1];
    out[4] = s.delta[0];
    out[5] = s.delta[1];
  }

  __device__ void call(unsigned i, unsigned rank, uint64_t lowest, uint64_t ram_words,
                       const uint64_t* old,
                       const uint64_t* post, uint64_t words, unsigned* fault) const {
    const auto& p = ports[i];
    const uint64_t end = i + 1 < calls ? ports[i + 1].post_start : words;
    if (p.port_count > 3 || (!i && p.post_start) || uint64_t(p.post_start) + p.post_len != end) {
      atomicCAS(fault, 0u, unsigned(kFaultPortOutput));
      return;
    }
    for (unsigned j = 0; j < p.port_count; ++j) {
      const uint64_t addr = p.first_addr[j];
      if (addr < lowest || ((addr - lowest) & 7u) || (addr - lowest) / 8 >= ram_words) {
        atomicCAS(fault, 0u, unsigned(kFaultPortOutput));
        return;
      }
    }
    auto* out = events + 6ull * (i + preceding(crossings, straddles, p.cycle));
    out[0] = p.cycle | (uint64_t(p.advice_code) << 32) | (1ull << 63);
    for (unsigned j = 0; j < 3; ++j)
      out[j + 1] = j < p.port_count ? (p.first_addr[j] - lowest) / 8 : 0;
    out[4] = p.post_start;
    out[5] = rank;
    for (unsigned j = 0; j < p.post_len; ++j)
      deltas[p.post_start + j] = old[j] ^ post[p.post_start + j];
  }
};
static_assert(sizeof(History) == 40);

}  // namespace bjc::exec
