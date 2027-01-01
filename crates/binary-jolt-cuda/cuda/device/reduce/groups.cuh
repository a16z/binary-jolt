#pragma once

// The original codes stay in B until R4. In R3 the new dictionary occupies
// the unused equality columns of A. R5 reads only the two maps there.
struct Dictionary {
  F128* weights{};
  unsigned* slots{};
  unsigned* ids{};
  unsigned* count{};
  unsigned* owners{};
  unsigned* ranks{};
  unsigned* codes{};
  uint8_t* escapes{};
  unsigned groups{};
  unsigned buckets{};

  __device__ explicit Dictionary(const Args& a) {
    const unsigned bits = group_bits(a);
    if (!a.decoded && !(bits == 5 && a.round <= 5)) return;
    groups = 1u << (a.log_t - bits);
    buckets = (bits == 5 ? 4 : 2) * groups;
    const uint64_t n = groups;
    weights = a.src;
    if (bits == 5) {
      // Four T/8 columns give 256 B per group for 8 fields and 21 u32s.
      // Bits still reads up to T fields in R3, even in a narrow layout.
      const uint64_t stride = a.round == 4 ? a.src_stride : a.dst_stride;
      const uint64_t used = uint64_t(kLeading + chunk_tables(a)) * stride;
      weights = (a.round == 4 ? a.src : a.dst) + (used < 32 * n ? 32 * n : used);
    }
    slots = reinterpret_cast<unsigned*>(weights + 8 * n);
    ids = slots + 3ull * buckets;
    count = reinterpret_cast<unsigned*>(a.scratch + kColumns + 32);
    if (bits == 5) {
      owners = ids + 3 * n;
      ranks = owners + 3 * n;
    }
    if (a.decoded) {
      const uint64_t initial = bits == 5 ? 4 * n : n;
      codes = reinterpret_cast<unsigned*>(a.src + 8 * initial) + 9 * initial;
      escapes = reinterpret_cast<uint8_t*>(codes + (uint64_t(3) << a.log_t));
    }
  }

  __device__ unsigned rank(unsigned side, unsigned g) const {
    const uint64_t offset = uint64_t(side) * groups;
    return ranks[offset + owners[offset + g]];
  }

  __device__ F128* at(unsigned side, unsigned g) const {
    return weights + 8ull * g + (side == 0 ? 0 : side == 1 ? 4 : 7);
  }

  __device__ void clear() const {
    for (uint64_t i = global_thread(); i < 8ull * groups; i += grid_stride()) weights[i] = zero();
    for (uint64_t i = global_thread(); i < 3ull * buckets; i += grid_stride()) slots[i] = 0;
    if (global_thread() < 3) count[threadIdx.x] = 0;
  }
};

__device__ __forceinline__ uint64_t indicators(const Args& a, unsigned c, uint64_t row) {
  const unsigned start = a.starts[c], offset = start & 63;
  const unsigned bits = (1u << a.widths[c]) - 1;
  const uint64_t* word = a.rows + 4 * row + (start >> 6);
  uint64_t x = word[0] >> offset;
  if (offset + bits > 64) x |= word[1] << (64 - offset);
  return x & ((uint64_t(1) << bits) - 1);
}

__device__ __forceinline__ void pack_row(const Args& a, const Dictionary& dict, uint64_t row) {
  unsigned first = 0, invalid = 0;
#pragma unroll
  for (unsigned side = 0; side < 3; ++side) {
    const unsigned end = side == 0 ? a.bytecode : side == 1 ? a.bytecode + a.ram : a.chunks;
    unsigned code = 0, shift = 0;
#pragma unroll 1
    for (unsigned c = first; c < end; ++c) {
      const uint64_t x = indicators(a, c, row);
      if (x & (x - 1)) invalid |= 1u << side;
      code |= unsigned(__ffsll(static_cast<long long>(x))) << shift;
      shift += a.widths[c];
    }
    dict.codes[(uint64_t(side) << a.log_t) + row] = code;
    first = end;
  }
  dict.escapes[row] = invalid;
}

__device__ __forceinline__ void xor_weight(F128* dst, F128 x, unsigned peers) {
  if (peers & (peers - 1)) {
    const unsigned lo = __reduce_xor_sync(peers, unsigned(x.lo));
    const unsigned lh = __reduce_xor_sync(peers, unsigned(x.lo >> 32));
    const unsigned hi = __reduce_xor_sync(peers, unsigned(x.hi));
    const unsigned hh = __reduce_xor_sync(peers, unsigned(x.hi >> 32));
    if ((threadIdx.x & 31) != unsigned(__ffs(peers) - 1)) return;
    x = {lo | (uint64_t(lh) << 32), hi | (uint64_t(hh) << 32)};
  }
  atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo), (unsigned long long)x.lo);
  atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi), (unsigned long long)x.hi);
}

// The table stores indices into immutable codes. Only an exact match can
// share work. On collision the group represents itself without probing.
__device__ __forceinline__ unsigned representative(const Args& a, const Dictionary& dict,
                                                    unsigned side, unsigned g, unsigned bad,
                                                    unsigned active) {
  const bool valid = !(bad & (1u << side));
  const unsigned canonical = __ballot_sync(active, valid);
  if (!valid) return g;
  const unsigned bits = group_bits(a), width = 1u << bits;
  const unsigned* codes = dict.codes + (uint64_t(side) << a.log_t);
  unsigned hash = 0x9e3779b9, variation = 0;
#pragma unroll 4
  for (unsigned i = 0; i < width; ++i) {
    const unsigned v = codes[(g << bits) + i];
    variation |= v ^ codes[g << bits];
    hash = (hash ^ v) * 0x85ebca6b;
    hash = (hash << 13) | (hash >> 19);
  }
  // A terminal stall can repeat millions of times. Keep a warp together
  // but distribute constant sequences across independent destinations.
  if (!variation) hash ^= (g >> 5) & 4095;
  hash = (hash ^ (hash >> 16)) * 0x7feb352d;
  hash ^= hash >> 15;
  const unsigned bucket = hash & (dict.buckets - 1);
  const unsigned same = __match_any_sync(canonical, bucket);
  const unsigned leader = __ffs(same) - 1;
  unsigned owner = g;
  if ((threadIdx.x & 31) == leader) {
    const unsigned prior = atomicCAS(dict.slots + uint64_t(side) * dict.buckets + bucket, 0, g + 1);
    if (prior) owner = prior - 1;
  }
  owner = __shfl_sync(same, owner, leader);
  if (g == owner) return g;
  unsigned diff = 0;
#pragma unroll 4
  for (unsigned i = 0; i < width; ++i)
    diff |= codes[(g << bits) + i] ^ codes[(owner << bits) + i];
  return diff ? g : owner;
}

__global__ void group_kernel(const __grid_constant__ Args a, F128Mul mul) {
  const Dictionary dict(a);
  if (a.round == 0) prepare_digit_products(a, mul);
  const unsigned bits = group_bits(a);
  const auto* carry = reinterpret_cast<const EqualityCarry*>(equality_scratch(a));
  // Both the stride and any group count above a warp are multiples of 32.
  const unsigned active = __ballot_sync(0xffffffffu, global_thread() < dict.groups);
  for (unsigned g = global_thread(); g < dict.groups; g += grid_stride()) {
    unsigned bad = 0;
#pragma unroll 4
    for (unsigned i = 0; i < (1u << bits); ++i) bad |= dict.escapes[(g << bits) + i];
    const F128 q3 = group_high(a, 0, g, mul);
    const F128 q4 = group_high(a, 1, g, mul);
    const F128 q5 = group_high(a, 2, g, mul);
    // At local row zero the shifted equality comes from the original
    // predecessor group. Later rounds multiply this sum by eq(draws, 0).
    const F128 prev = g ? mul(carry->previous, group_high(a, 0, g - 1, mul)) : carry->entry;
#pragma unroll 1
    for (unsigned side = 0; side < 3; ++side) {
      const unsigned id = representative(a, dict, side, g, bad, active);
      const uint64_t base = uint64_t(side) * dict.groups;
      if (dict.owners) dict.owners[base + g] = id;
      const unsigned peers = __match_any_sync(active, id);
      const unsigned fresh = __ballot_sync(active, id == g);
      if (id == g) {
        const unsigned lane = threadIdx.x & 31, leader = __ffs(fresh) - 1;
        unsigned start = 0;
        if (lane == leader) start = atomicAdd(dict.count + side, __popc(fresh));
        const unsigned slot = __shfl_sync(fresh, start, leader) + __popc(fresh & ((1u << lane) - 1));
        dict.ids[base + slot] = g;
        if (dict.ranks) dict.ranks[base + g] = slot;
      }
      F128* w = dict.at(side, id);
      xor_weight(w, q3, peers);
      if (side < 2) {
        xor_weight(w + 1, q4, peers);
        xor_weight(w + 2, q5, peers);
      }
      if (!side) xor_weight(w + 3, prev, peers);
    }
  }
}
