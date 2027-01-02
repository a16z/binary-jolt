#pragma once

// In R0 and R1 each eight-row RAM representative still has four or two
// pairs. Equal subruns at the same low index share all but the three high
// equality weights. R2 still needs the original eight-row representatives.
struct RamPairs {
  F128* weights;
  unsigned* slots;
  unsigned* ids;
  unsigned capacity;

  __device__ RamPairs(const Args& a, const Dictionary& dict) {
    // R0 uses 5.25T bytes from A[21T/8,3T), beyond the digit products
    // ending by 2T + 9T/16. R1 uses 2.625T of B's 3T dead hash bytes.
    capacity = 1u << (a.log_t - 4 - a.round);
    weights = a.round ? reinterpret_cast<F128*>(dict.slots)
                      : a.dst + (uint64_t(21) << (a.log_t - 3));
    slots = reinterpret_cast<unsigned*>(weights + 3ull * capacity);
    ids = slots + capacity;
  }

  __device__ void clear(const Dictionary& dict) const {
    for (unsigned i = global_thread(); i < capacity; i += grid_stride()) {
      slots[i] = 0;
#pragma unroll
      for (int j = 0; j < 3; ++j) weights[j * capacity + i] = zero();
    }
    if (!global_thread()) dict.count[3] = 0;
  }

  __device__ const F128* lookup(const Dictionary& dict, unsigned t, unsigned low,
                                uint64_t& i) const {
    const unsigned id = ids[t];
    if (id < capacity) {
      i = slots[id] - 1;
      return weights + 3ull * id;
    }
    i = id - capacity;
    return dict.at(1, i >> low);
  }
};

template <unsigned Width>
__global__ void ram_pairs_kernel(const __grid_constant__ Args a) {
  const Dictionary dict(a);
  const RamPairs pairs(a, dict);
  const unsigned* codes = dict.codes + (uint64_t(1) << a.log_t);
  constexpr unsigned run = 8 / Width;
  const unsigned n = dict.count[1] * run;
  for (unsigned t = global_thread(); t < n; t += grid_stride()) {
    const unsigned active = __activemask();
    const unsigned g = dict.ids[dict.groups + t / run];
    const unsigned i = g * run + t % run;
    const unsigned row = i * Width;
    unsigned bad = 0, hash = i % run, variation = 0;
#pragma unroll
    for (unsigned k = 0; k < Width; ++k) {
      bad |= dict.escapes[row + k];
      const unsigned v = codes[row + k];
      variation |= v ^ codes[row];
      hash = (hash ^ v) * 0x85ebca6b;
      hash = (hash << 13) | (hash >> 19);
    }
    // Spread common idle runs across warps without forcing a long probe chain.
    if (!variation) hash ^= (t >> 5) & 1023;
    hash = (hash ^ (hash >> 16)) * 0x7feb352d;
    const unsigned slot = (hash ^ (hash >> 15)) & (pairs.capacity - 1);
    unsigned id = pairs.capacity + i;
    bool emit = true;
    const unsigned canonical = __ballot_sync(active, !(bad & 2));
    if (!(bad & 2)) {
      const unsigned same = __match_any_sync(canonical, slot);
      const unsigned leader = __ffs(same) - 1;
      unsigned owner = i;
      if ((threadIdx.x & 31) == leader) {
        const unsigned prior = atomicCAS(pairs.slots + slot, 0, i + 1);
        if (prior) owner = prior - 1;
      }
      owner = __shfl_sync(same, owner, leader);
      unsigned diff = (i ^ owner) & (run - 1);
#pragma unroll
      for (unsigned k = 0; k < Width; ++k)
        diff |= codes[row + k] ^ codes[owner * Width + k];
      if (!diff) {
        id = slot;
        emit = i == owner;
      }
    }
    const unsigned peers = __match_any_sync(active, id);
    if (id < pairs.capacity) {
      const F128* src = dict.at(1, g);
#pragma unroll
      for (unsigned j = 0; j < 3; ++j)
        xor_weight(pairs.weights + 3ull * id + j, src[j], peers);
    }
    const unsigned fresh = __ballot_sync(active, emit);
    if (emit) {
      const unsigned lane = threadIdx.x & 31, leader = __ffs(fresh) - 1;
      unsigned start = 0;
      if (lane == leader) start = atomicAdd(dict.count + 3, __popc(fresh));
      pairs.ids[__shfl_sync(fresh, start, leader) + __popc(fresh & ((1u << lane) - 1))] = id;
    }
  }
}
