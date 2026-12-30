#pragma once

// Until R4 overwrites bank B, it holds eight fields and nine u32s per
// group, then three packed indices and an escape mask per original cycle.
struct Dictionary {
  F128* weights;
  unsigned* slots;
  unsigned* ids;
  unsigned* count;
  unsigned* codes;
  uint8_t* escapes;
  unsigned groups;

  __device__ explicit Dictionary(const Args& a) {
    if (!a.decoded) return;
    groups = 1u << (a.log_t - group_bits(a));
    const uint64_t n = groups;
    weights = a.src;
    slots = reinterpret_cast<unsigned*>(weights + 8 * n);
    ids = slots + 6 * n;
    count = reinterpret_cast<unsigned*>(a.scratch + kColumns + 32);
    codes = ids + 3 * n;
    escapes = reinterpret_cast<uint8_t*>(codes + (uint64_t(3) << a.log_t));
  }

  __device__ F128* at(unsigned side, unsigned g) const {
    return weights + 8ull * g + (side == 0 ? 0 : side == 1 ? 4 : 7);
  }

  __device__ void clear() const {
    for (uint64_t i = global_thread(); i < 8ull * groups; i += grid_stride()) weights[i] = zero();
    for (uint64_t i = global_thread(); i < 6ull * groups; i += grid_stride()) slots[i] = 0;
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

__device__ __forceinline__ void xor_weight(F128* dst, F128 x) {
  atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo), (unsigned long long)x.lo);
  atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi), (unsigned long long)x.hi);
}

// The table stores indices into immutable codes. Only an exact match can
// share work. On collision the group represents itself without probing.
__device__ __forceinline__ unsigned representative(const Args& a, const Dictionary& dict,
                                                    unsigned side, unsigned g, unsigned bad) {
  if (bad & (1u << side)) return g;
  const unsigned bits = group_bits(a), width = 1u << bits;
  const unsigned* codes = dict.codes + (uint64_t(side) << a.log_t);
  unsigned hash = 0x9e3779b9, any = 0;
  for (unsigned i = 0; i < width; ++i) {
    const unsigned v = codes[(g << bits) + i];
    any |= v;
    hash = (hash ^ v) * 0x85ebca6b;
    hash = (hash << 13) | (hash >> 19);
  }
  // Spread the common all-zero sequence across independent XOR locations.
  if (!any) hash ^= g & 255;
  hash = (hash ^ (hash >> 16)) * 0x7feb352d;
  hash ^= hash >> 15;
  const unsigned bucket = hash & (2 * dict.groups - 1);
  const unsigned prior = atomicCAS(dict.slots + 2ull * side * dict.groups + bucket, 0, g + 1);
  if (!prior) return g;
  unsigned diff = 0;
  for (unsigned i = 0; i < width; ++i)
    diff |= codes[(g << bits) + i] ^ codes[((prior - 1) << bits) + i];
  return diff ? g : prior - 1;
}

__global__ void group_kernel(const __grid_constant__ Args a, F128Mul mul) {
  const Dictionary dict(a);
  const unsigned bits = group_bits(a);
  const auto* carry = reinterpret_cast<const EqualityCarry*>(equality_scratch(a));
  for (unsigned g = global_thread(); g < dict.groups; g += grid_stride()) {
    unsigned bad = 0;
    for (unsigned i = 0; i < (1u << bits); ++i) bad |= dict.escapes[(g << bits) + i];
    const F128 q3 = group_high(a, 0, g, mul);
    const F128 q4 = group_high(a, 1, g, mul);
    const F128 q5 = group_high(a, 2, g, mul);
    // At local row zero the shifted equality comes from the original
    // predecessor group. Later rounds multiply this sum by eq(draws, 0).
    const F128 prev = g ? mul(carry->previous, group_high(a, 0, g - 1, mul)) : carry->entry;
#pragma unroll 1
    for (unsigned side = 0; side < 3; ++side) {
      const unsigned id = representative(a, dict, side, g, bad);
      if (id == g) {
        const unsigned slot = atomicAdd(dict.count + side, 1);
        dict.ids[uint64_t(side) * dict.groups + slot] = g;
      }
      F128* w = dict.at(side, id);
      xor_weight(w, q3);
      if (side < 2) {
        xor_weight(w + 1, q4);
        xor_weight(w + 2, q5);
      }
      if (!side) xor_weight(w + 3, prev);
    }
  }
}
