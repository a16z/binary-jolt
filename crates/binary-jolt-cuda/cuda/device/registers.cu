// Register members of the device schedule: the register read check of `memory.read` and
// the register value evaluation of `memory.value`. `src/device/schedule/registers.rs`
// documents each launch contract and mirrors the argument structs.
//
// A cycle's operands are one packed word: `rs1` in bits 0-5, `rs2` in 6-11, `rd` in
// 12-17 and the store flag in bit 18; a cycle that is not a store writes `inc[j]` into
// `rd` after its reads. Every challenge is a device read of a schedule draw slot, so no
// launch waits on the host. Sums are limbwise XOR.
//
// The address rounds of the read check use `sum_j S(j) raw_j = P_end raw_end + sum_w
// P_w inc_w` over a chunk of cycles, in characteristic two (`cuda/registers/registers.cu`):
// `raw_j` is a register's pre-write value at `j`, `P_w` the running sum of `S` through the
// write's cycle and `raw_end` the register after the chunk, its next checkpoint.

#include "ram/wire.cuh"

#include <stddef.h>

namespace bjg {

constexpr uint32_t kMaxAddressBits = 6;
constexpr uint32_t kMaxCycleBits = 32;
constexpr unsigned kFull = 0xffffffffu;

template <uint32_t BITS>
struct File {
  static constexpr uint32_t REGISTERS = 1u << BITS;
  static constexpr uint32_t MASK = REGISTERS - 1;
  static constexpr uint32_t SLOTS = REGISTERS / 32;
};

template <uint32_t BITS>
__device__ __forceinline__ uint32_t reg(uint32_t packed, uint32_t op) {
  return (packed >> (6 * op)) & File<BITS>::MASK;
}

__device__ __forceinline__ bool writes(uint32_t packed) { return ((packed >> 18) & 1) == 0; }

__device__ __forceinline__ bool is_pair(uint32_t packed) { return ((packed >> 19) & 1) != 0; }

// 4 KB shared nibble LUT extracted from an 8x256 `BitLinearMap` byte table.
__device__ __forceinline__ void build_nibble_lut_map(const F128* map, F128 (&lut)[16][16]) {
  for (unsigned t = threadIdx.x; t < 256u; t += blockDim.x) {
    const unsigned nib = t >> 4;
    const unsigned val = t & 15u;
    const unsigned byte = nib >> 1;
    const unsigned idx = (nib & 1u) ? (val << 4) : val;
    lut[nib][val] = map[256u * byte + idx];
  }
}

__device__ __forceinline__ F128 lift_nibble_lut(const F128 (&lut)[16][16], uint64_t word) {
  F128 acc = {0, 0};
  uint32_t lo = uint32_t(word);
  if (lo) {
#pragma unroll 1
    for (unsigned i = 0; i < 8; i += 2) {
      const F128 a0 = lut[i][lo & 15u];
      const F128 a1 = lut[i + 1][(lo >> 4) & 15u];
      acc = f128_add(acc, f128_add(a0, a1));
      lo >>= 8;
    }
  }
  uint32_t hi = uint32_t(word >> 32);
  if (hi) {
#pragma unroll 1
    for (unsigned i = 8; i < 16; i += 2) {
      const F128 a0 = lut[i][hi & 15u];
      const F128 a1 = lut[i + 1][(hi >> 4) & 15u];
      acc = f128_add(acc, f128_add(a0, a1));
      hi >>= 8;
    }
  }
  return acc;
}

__device__ __forceinline__ F128 lift_nibble_lut_narrow(const F128 (&lut)[16][16], uint64_t word) {
  F128 acc = {0, 0};
  uint32_t lo = uint32_t(word);
  if (lo) {
#pragma unroll 1
    for (unsigned i = 0; i < 8; ++i) {
      acc = f128_add(acc, lut[i][lo & 15u]);
      lo >>= 4;
    }
  }
  uint32_t hi = uint32_t(word >> 32);
  if (hi) {
#pragma unroll 1
    for (unsigned i = 8; i < 16; ++i) {
      acc = f128_add(acc, lut[i][hi & 15u]);
      hi >>= 4;
    }
  }
  return acc;
}

__device__ __forceinline__ F128 load_inc_hi(const F128* directory, const uint64_t* inc_hi,
                                            const F128 (&lut)[16][16], uint64_t cycle,
                                            uint32_t live_gf) {
  const F128 tile = directory[cycle >> 5];
  const uint32_t mask = uint32_t(tile.lo);
  const uint32_t lane = uint32_t(cycle & 31);
  if (((mask >> lane) & 1u) == 0) return {0, 0};
  const uint32_t base = uint32_t(tile.hi);
  const uint64_t rank = uint64_t(base) + uint64_t(__popc(mask & ((1u << lane) - 1)));
  if (rank >= uint64_t(live_gf)) return {0, 0};
  return lift_nibble_lut(lut, inc_hi[rank]);
}

__device__ __forceinline__ F128 one() { return {1, 0}; }

__device__ __forceinline__ F128 eq_bit(F128 coordinate, uint32_t bit) {
  return bit ? coordinate : F128{coordinate.lo ^ 1, coordinate.hi};
}

__device__ __forceinline__ F128 bind(F128 low, F128 high, F128 r, F128Mul mul) {
  return f128_add(low, mul(r, f128_add(low, high)));
}

__device__ __forceinline__ F128 bind_if_diff(F128 low, F128 high, F128 r, F128Mul mul) {
  const F128 diff = f128_add(low, high);
  if ((diff.lo | diff.hi) == 0) return low;
  return f128_add(low, mul(r, diff));
}

__device__ __forceinline__ F128 bind_store_pair(bool s0, bool s1, F128 r) {
  if (s0 == s1) return {uint64_t(s0), 0};
  return s0 ? F128{r.lo ^ 1, r.hi} : r;
}

__device__ __forceinline__ F128 shuffle_from(F128 v, unsigned lane) {
  const unsigned a = __shfl_sync(kFull, unsigned(v.lo), lane);
  const unsigned b = __shfl_sync(kFull, unsigned(v.lo >> 32), lane);
  const unsigned c = __shfl_sync(kFull, unsigned(v.hi), lane);
  const unsigned d = __shfl_sync(kFull, unsigned(v.hi >> 32), lane);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

// Coalesced bind of two 32-lane cycle registers `v0 = [0..31]`, `v1 = [32..63]`
// into 32 contiguous outputs `out[lane] = bind(cycle[2*lane], cycle[2*lane + 1], r)`.
__device__ __forceinline__ F128 bind_pair_32(F128 v0, F128 v1, F128 r, unsigned lane,
                                             F128Mul mul) {
  const bool odd = (lane & 1) != 0;
  const F128 recv = shuffle_xor(odd ? v0 : v1, 1);
  const F128 lo = odd ? recv : v0;
  const F128 hi = odd ? v1 : recv;
  const F128 diff = f128_add(lo, hi);
  F128 bound = lo;
  if (__any_sync(kFull, (diff.lo | diff.hi) != 0)) bound = f128_add(lo, mul(r, diff));
  const unsigned src = lane < 16 ? 2 * lane : 2 * (lane - 16) + 1;
  return shuffle_from(bound, src);
}

// Coalesced bind of 64 consecutive inputs `from[base .. base + 63]` into 32
// contiguous outputs `out[lane]` (`lane = 0..31`), zero SMEM.
__device__ __forceinline__ F128 bind_half_32(const F128* from, uint64_t base, F128 r,
                                             unsigned lane, F128Mul mul) {
  return bind_pair_32(from[base + lane], from[base + 32 + lane], r, lane, mul);
}

// Coalesced 2-level bind of 128 consecutive inputs `from[base .. base + 127]`
// by `r0` then `r1` into 32 contiguous outputs `out[lane]` (`lane = 0..31`), zero SMEM.
__device__ __forceinline__ F128 bind_quarter_32(const F128* from, uint64_t base, F128 r0, F128 r1,
                                                unsigned lane, F128Mul mul) {
  const F128 h0 = bind_half_32(from, base, r0, lane, mul);
  const F128 h1 = bind_half_32(from, base + 64, r0, lane, mul);
  const bool odd = (lane & 1) != 0;
  const F128 recv = shuffle_xor(odd ? h0 : h1, 1);
  const F128 lo = odd ? recv : h0;
  const F128 hi = odd ? h1 : recv;
  const F128 diff = f128_add(lo, hi);
  F128 bound = lo;
  if (__any_sync(kFull, (diff.lo | diff.hi) != 0)) bound = f128_add(lo, mul(r1, diff));
  const unsigned src = lane < 16 ? 2 * lane : 2 * (lane - 16) + 1;
  return shuffle_from(bound, src);
}

// Exchanges contiguous outputs `b0 = out[lane]`, `b1 = out[32 + lane]` across
// adjacent lanes so lane `j` gets pair `((j & 1) ? 16 : 0) + (j >> 1)`.
__device__ __forceinline__ void pair_32(F128 b0, F128 b1, unsigned lane, F128& x, F128& y) {
  const bool odd = (lane & 1) != 0;
  const F128 recv = shuffle_xor(odd ? b0 : b1, 1);
  x = odd ? recv : b0;
  y = odd ? b1 : recv;
}

__device__ __forceinline__ uint64_t shuffle_xor_u64(uint64_t v, int mask) {
  const unsigned lo = __shfl_xor_sync(kFull, unsigned(v), mask);
  const unsigned hi = __shfl_xor_sync(kFull, unsigned(v >> 32), mask);
  return uint64_t(lo) | (uint64_t(hi) << 32);
}

__device__ __forceinline__ void pair_32_u64(uint64_t b0, uint64_t b1, unsigned lane, uint64_t& x,
                                            uint64_t& y) {
  const bool odd = (lane & 1) != 0;
  const uint64_t recv = shuffle_xor_u64(odd ? b0 : b1, 1);
  x = odd ? recv : b0;
  y = odd ? b1 : recv;
}

__device__ __forceinline__ F128 bind_u64_pair(uint64_t w0, uint64_t w1, F128 r,
                                              const F128 (&lut)[16][16], F128Mul mul) {
  const F128 lo = lift_nibble_lut(lut, w0);
  const uint64_t diff_w = w0 ^ w1;
  if (diff_w == 0) return lo;
  return f128_add(lo, mul(r, lift_nibble_lut(lut, diff_w)));
}

template <bool Narrow = false>
__device__ __forceinline__ F128 bind_half_32_raw(const uint64_t* from, uint64_t base, F128 r,
                                                 unsigned lane, const F128 (&lut)[16][16],
                                                 F128Mul mul) {
  const uint64_t v0 = from[base + lane];
  const uint64_t v1 = from[base + 32 + lane];
  const bool odd = (lane & 1) != 0;
  const uint64_t recv = shuffle_xor_u64(odd ? v0 : v1, 1);
  const uint64_t lo_w = odd ? recv : v0;
  const uint64_t hi_w = odd ? v1 : recv;
  const uint64_t diff_w = lo_w ^ hi_w;
  F128 bound =
      lo_w ? (Narrow ? lift_nibble_lut_narrow(lut, lo_w) : lift_nibble_lut(lut, lo_w)) : F128{0, 0};
  if (__any_sync(kFull, diff_w != 0)) {
    if (diff_w != 0) {
      const F128 d = Narrow ? lift_nibble_lut_narrow(lut, diff_w) : lift_nibble_lut(lut, diff_w);
      bound = f128_add(bound, mul(r, d));
    }
  }
  const unsigned src = lane < 16 ? 2 * lane : 2 * (lane - 16) + 1;
  return shuffle_from(bound, src);
}

__device__ __forceinline__ F128 bind_quarter_32_raw(const uint64_t* from, uint64_t base, F128 r0,
                                                    F128 r1, unsigned lane,
                                                    const F128 (&lut)[16][16], F128Mul mul) {
  const F128 h0 = bind_half_32_raw<true>(from, base, r0, lane, lut, mul);
  const F128 h1 = bind_half_32_raw<true>(from, base + 64, r0, lane, lut, mul);
  return bind_pair_32(h0, h1, r1, lane, mul);
}

__device__ __forceinline__ void pair_32_u32(uint32_t b0, uint32_t b1, unsigned lane, uint32_t& x,
                                            uint32_t& y) {
  const bool odd = (lane & 1) != 0;
  const uint32_t recv = __shfl_xor_sync(kFull, odd ? b0 : b1, 1);
  x = odd ? recv : b0;
  y = odd ? b1 : recv;
}

__device__ __forceinline__ F128 peer_weight(F128 w, unsigned peers) {
  const uint64_t lo = uint64_t(__reduce_xor_sync(peers, unsigned(w.lo))) |
                      (uint64_t(__reduce_xor_sync(peers, unsigned(w.lo >> 32))) << 32);
  const uint64_t hi = uint64_t(__reduce_xor_sync(peers, unsigned(w.hi))) |
                      (uint64_t(__reduce_xor_sync(peers, unsigned(w.hi >> 32))) << 32);
  return {lo, hi};
}

__device__ __forceinline__ F128 shuffle_up(F128 v, unsigned offset) {
  const unsigned a = __shfl_up_sync(kFull, unsigned(v.lo), offset);
  const unsigned b = __shfl_up_sync(kFull, unsigned(v.lo >> 32), offset);
  const unsigned c = __shfl_up_sync(kFull, unsigned(v.hi), offset);
  const unsigned d = __shfl_up_sync(kFull, unsigned(v.hi >> 32), offset);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

__device__ __forceinline__ F128 shuffle_down(F128 v, unsigned offset) {
  const unsigned a = __shfl_down_sync(kFull, unsigned(v.lo), offset);
  const unsigned b = __shfl_down_sync(kFull, unsigned(v.lo >> 32), offset);
  const unsigned c = __shfl_down_sync(kFull, unsigned(v.hi), offset);
  const unsigned d = __shfl_down_sync(kFull, unsigned(v.hi >> 32), offset);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

__device__ __forceinline__ F128 warp_sum(F128 v) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) v = f128_add(v, shuffle_xor(v, offset));
  return v;
}

// `eq(point[0..count], x)` for `x = threadIdx.x`, coordinate `i` read from `point[i]`.
__device__ __forceinline__ F128 eq_at(const F128* const* point, uint32_t count, uint32_t x,
                                      F128Mul mul) {
  F128 w = one();
  for (uint32_t i = 0; i < count; ++i) w = mul(w, eq_bit(*point[i], (x >> i) & 1));
  return w;
}

// The pair weight `lo[i mod 2^lo_bits] hi[i >> lo_bits]` of a split table.
__device__ __forceinline__ F128 split_weight(const F128* eq, uint64_t lo_offset,
                                             uint64_t hi_offset, uint32_t lo_bits, uint64_t i,
                                             F128Mul mul) {
  const uint64_t mask = (uint64_t(1) << lo_bits) - 1;
  return mul(eq[lo_offset + (i & mask)], eq[hi_offset + (i >> lo_bits)]);
}

// Block-sums `N` values and writes them to `partials[N blockIdx.x ..]`.
template <int N>
__device__ __forceinline__ void write_partials(F128 (&values)[N], F128* partials) {
  block_reduce<N>(values);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) partials[uint64_t(N) * blockIdx.x + k] = values[k];
  }
}

// XORs `blocks` partial `N`-tuples; warp 0 holds the totals.
template <int N>
__device__ __forceinline__ void sum_partials(const F128* partials, uint64_t blocks,
                                             F128 (&values)[N]) {
#pragma unroll
  for (int k = 0; k < N; ++k) values[k] = {0, 0};
  for (uint64_t b = threadIdx.x; b < blocks; b += blockDim.x) {
#pragma unroll
    for (int k = 0; k < N; ++k) values[k] = f128_add(values[k], partials[N * b + k]);
  }
  block_reduce<N>(values);
}

struct RegistersPrefixArgs {
  F128* checkpoints;
  uint64_t chunks;
  uint32_t bits;
  uint32_t reserved;
};

struct RegistersScanArgs {
  const uint32_t* operands;
  const uint64_t* inc;
  const F128* inc_map;
  F128* checkpoints;
  const F128* eq;
  const F128* coefficients;
  F128* partials;
  F128* eq_c;
  const F128* bound[kMaxAddressBits];
  uint64_t chunks;
  uint64_t chunk_len;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t bit;
  uint32_t bits;
  uint32_t mode;
};

struct RegistersAddressMessageArgs {
  const F128* partials;
  const F128* coefficient;
  F128* out;
  uint64_t blocks;
};

struct RegistersPackedAddressMessageArgs {
  const F128* partials;
  F128* state;
  const F128* previous;
  const F128* coefficient;
  F128* out;
  uint64_t blocks;
  uint32_t mode;
  uint32_t reserved;
};

struct RegistersDecodeArgs {
  const uint32_t* operands;
  const uint64_t* inc;
  const F128* inc_map;
  const F128* checkpoints;
  const F128* coefficients;
  const F128* eq;
  F128* partials;
  F128* out[2];
  const F128* address[kMaxAddressBits];
  const F128* bound[2];
  uint64_t chunks;
  uint64_t chunk_len;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t cycle;
  uint32_t bits;
  uint32_t reserved;
};

struct RegistersRoundArgs {
  const F128* from[2];
  F128* to[2];
  const F128* eq;
  F128* partials;
  const F128* challenge;
  uint64_t pairs;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t blocks;
};

struct RegistersCycleMessageArgs {
  const F128* partials;
  const F128* coefficient;
  const F128* tau;
  F128* scalar;
  F128* out;
  const F128* bound;
  uint64_t blocks;
  uint32_t coordinate;
  uint32_t reset;
};

struct RegistersPointArgs {
  const F128* bound[kMaxCycleBits];
  F128* out;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t hi_bits;
};

struct RegistersClaimsArgs {
  const uint32_t* operands;
  const F128* eq;
  F128* partials;
  const F128* address[kMaxAddressBits];
  uint64_t cycles;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t bits;
  uint32_t reserved;
  uint32_t blocks;
};

struct RegistersFinishArgs {
  const F128* partials;
  const F128* value;
  F128* out;
  const F128* challenge;
  uint64_t blocks;
  F128* packet;
  uint32_t len;
  uint32_t reserved;
};

struct RegistersCopyArgs {
  const F128* packet;
  F128* out;
  uint32_t first;
  uint32_t len;
};

struct RegistersPairedDeltasArgs {
  const uint32_t* operands;
  const uint64_t* inc;
  const F128* directory;
  const uint64_t* inc_hi;
  const F128* inc_map;
  const F128* initial;
  F128* checkpoints;
  uint64_t chunks;
  uint64_t chunk_len;
  uint32_t bits;
  uint32_t live_gf;
};

struct RegistersPairedScanArgs {
  const uint32_t* operands;
  const uint64_t* inc;
  const F128* directory;
  const uint64_t* inc_hi;
  const F128* inc_map;
  const F128* checkpoints;
  const F128* eq;
  const F128* coefficients;
  F128* partials;
  const F128* bound[kMaxAddressBits];
  uint64_t chunks;
  uint64_t chunk_len;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t bit;
  uint32_t bits;
  uint32_t live_gf;
};

struct RegistersPairedDecodeArgs {
  const uint32_t* operands;
  const uint64_t* inc;
  const F128* directory;
  const uint64_t* inc_hi;
  const F128* inc_map;
  const F128* checkpoints;
  const F128* coefficients;
  const F128* eq;
  F128* partials;
  F128* out[4];
  const F128* address[kMaxAddressBits];
  const F128* bound[2];
  uint64_t chunks;
  uint64_t chunk_len;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t cycle;
  uint32_t bits;
  uint32_t live_gf;
};

struct RegistersPairedRoundArgs {
  const F128* from[4];
  F128* to[4];
  const F128* eq;
  F128* partials;
  const F128* challenge;
  uint64_t pairs;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t blocks;
};

static_assert(sizeof(RegistersPrefixArgs) == 24, "RegistersPrefixArgs layout");
static_assert(sizeof(RegistersScanArgs) == 152, "RegistersScanArgs layout");
static_assert(sizeof(RegistersAddressMessageArgs) == 32, "RegistersAddressMessageArgs layout");
static_assert(sizeof(RegistersPackedAddressMessageArgs) == 56,
              "RegistersPackedAddressMessageArgs layout");
static_assert(sizeof(RegistersDecodeArgs) == 184, "RegistersDecodeArgs layout");
static_assert(sizeof(RegistersRoundArgs) == 88, "RegistersRoundArgs layout");
static_assert(sizeof(RegistersCycleMessageArgs) == 64, "RegistersCycleMessageArgs layout");
static_assert(sizeof(RegistersPointArgs) == 280, "RegistersPointArgs layout");
static_assert(sizeof(RegistersClaimsArgs) == 104, "RegistersClaimsArgs layout");
static_assert(sizeof(RegistersFinishArgs) == 56, "RegistersFinishArgs layout");
static_assert(offsetof(RegistersFinishArgs, packet) == 40, "terminal packet offset");
static_assert(offsetof(RegistersFinishArgs, len) == 48, "terminal prefix offset");
static_assert(sizeof(RegistersCopyArgs) == 24, "RegistersCopyArgs layout");
static_assert(offsetof(RegistersCopyArgs, first) == 16, "terminal slice offset");
static_assert(sizeof(RegistersPairedDeltasArgs) == 80, "RegistersPairedDeltasArgs layout");
static_assert(sizeof(RegistersPairedScanArgs) == 160, "RegistersPairedScanArgs layout");
static_assert(sizeof(RegistersPairedDecodeArgs) == 216, "RegistersPairedDecodeArgs layout");
static_assert(sizeof(RegistersPairedRoundArgs) == 120, "RegistersPairedRoundArgs layout");

// Turns rows `1..=chunks` of deltas into checkpoints: row `c` the registers before chunk
// `c`, from the initial registers in row zero, and row `chunks` the final registers.
template <uint32_t BITS>
__global__ void registers_prefix(RegistersPrefixArgs a) {
  constexpr uint32_t REGISTERS = File<BITS>::REGISTERS;
  constexpr uint32_t ROWS = kBlockThreads / REGISTERS;
  __shared__ F128 tile[kBlockThreads];
  const uint32_t thread = threadIdx.x;
  const uint32_t k = thread % REGISTERS, row = thread / REGISTERS;
  F128 running = a.checkpoints[k];
  for (uint64_t first = 1; first <= a.chunks; first += ROWS) {
    const uint64_t chunk = first + row;
    tile[thread] = chunk <= a.chunks ? a.checkpoints[chunk * REGISTERS + k] : F128{0, 0};
    __syncthreads();
#pragma unroll
    for (uint32_t offset = REGISTERS; offset < kBlockThreads; offset <<= 1) {
      const F128 own = tile[thread];
      const F128 previous = thread >= offset ? tile[thread - offset] : F128{0, 0};
      __syncthreads();
      tile[thread] = f128_add(own, previous);
      __syncthreads();
    }
    if (chunk <= a.chunks) a.checkpoints[chunk * REGISTERS + k] = f128_add(running, tile[thread]);
    running = f128_add(running, tile[kBlockThreads - REGISTERS + k]);
    __syncthreads();
  }
}

// Inclusive prefix of `value` over this lane's `peers` at or below it, by pointer
// jumping; peers need not be adjacent. Every shuffle names the full warp.
__device__ __forceinline__ F128 peer_prefix(F128 value, unsigned peers) {
  const uint32_t lane = threadIdx.x & 31;
  const unsigned lower = peers & ((1u << lane) - 1);
  // Bit 5 carries `present`; low 5 bits carry `previous`.
  unsigned prev_pack = lower ? ((31u - __clz(lower)) | 32u) : lane;
  const unsigned count = __reduce_max_sync(kFull, __popc(peers));
  for (unsigned offset = 1; offset < count; offset <<= 1) {
    const unsigned src = prev_pack & 31u;
    const F128 tail = shuffle_from(value, src);
    if (prev_pack & 32u) value = f128_add(value, tail);
    if ((offset << 1) < count) prev_pack = __shfl_sync(kFull, prev_pack, src);
  }
  return value;
}

// Routes four-corner moment `term` (selector corner `own ^ d`, value corner `own`)
// into `[D_00, D_10, D_01, D_11, EX0, EX1, EY0, EY1, CROSS]` using constant indices so
// `v[9]` stays in registers.
__device__ __forceinline__ void route_packed(F128 (&v)[9], uint32_t d, uint32_t own, F128 term) {
  if (d == 0) {
    if (own == 0) v[0] = f128_add(v[0], term);
    else if (own == 1) v[1] = f128_add(v[1], term);
    else if (own == 2) v[2] = f128_add(v[2], term);
    else v[3] = f128_add(v[3], term);
  } else if (d == 1) {
    if (own < 2) v[4] = f128_add(v[4], term);
    else v[5] = f128_add(v[5], term);
  } else if (d == 2) {
    if (!(own & 1)) v[6] = f128_add(v[6], term);
    else v[7] = f128_add(v[7], term);
  } else {
    v[8] = f128_add(v[8], term);
  }
}

// Ternary slot `t0 + 3*t1 + 9*t2` for selector row `s_row` and value row `v_row` in `0..7`.
// For fixed `s_row`, this map is injective in `v_row`.
__device__ __forceinline__ uint32_t slot3_sv(uint32_t s_row, uint32_t v_row) {
  const uint32_t d = s_row ^ v_row;
  const uint32_t t0 = (d & 1u) ? 2u : (v_row & 1u);
  const uint32_t t1 = (d & 2u) ? 2u : ((v_row >> 1) & 1u);
  const uint32_t t2 = (d & 4u) ? 2u : ((v_row >> 2) & 1u);
  return t0 + 3u * t1 + 9u * t2;
}

// Adds chunk-end boundary terms `running_scaled[chunk][k ^ d] * checkpoint[chunk + 1][k]`
// into `partials` after `registers_prefix` finishes at `bit == 0`.
template <uint32_t BITS>
__global__ void registers_bit0_boundary(const F128* checkpoints, F128* partials, uint64_t chunks,
                                        F128Mul mul) {
  using F = File<BITS>;
  __shared__ F128 run[kWarps][F::REGISTERS];
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  F128 values[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) values[k] = {0, 0};
  if (chunk < chunks) {
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32u * slot;
      run[warp][k] = checkpoints[(chunks + 1 + chunk) * F::REGISTERS + k];
    }
    __syncwarp();
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32u * slot;
      const F128 end = checkpoints[(chunk + 1) * F::REGISTERS + k];
#pragma unroll
      for (uint32_t d = 0; d < 4; ++d)
        route_packed(values, d, k & 3u, mul(run[warp][k ^ d], end));
    }
  }
  block_reduce<9>(values);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < 9; ++k)
      partials[9ull * blockIdx.x + k] = f128_add(partials[9ull * blockIdx.x + k], values[k]);
  }
}

// Two-bit packed address scan for `(bit, bit + 1)`: produces the nine four-corner
// moments in one pass over operands and `inc`, answering round `bit` directly and
// caching the moments for round `bit + 1` with zero second scan. At `bit == 0`,
// also accumulates raw chunk deltas into `checkpoints[1..=chunks]` and saves scaled
// per-chunk `running` rows into `checkpoints[chunks + 1 ..= 2 * chunks]`.
template <uint32_t BITS>
__global__ void __launch_bounds__(kBlockThreads, 2)
    registers_scan_packed(RegistersScanArgs a, F128Mul mul) {
  using F = File<BITS>;
  __shared__ F128 control[4 * F::REGISTERS];
  __shared__ F128 running[kWarps][F::REGISTERS];
  __shared__ unsigned lanes[kWarps][3][F::REGISTERS];
  __shared__ unsigned long long raw_delta[kWarps][F::REGISTERS];
  __shared__ F128 inc_lut[16][16];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t & 31;
  const uint32_t bit = a.bit, mask = (1u << bit) - 1;
  if (t < F::REGISTERS) {
    const F128 w = eq_at(a.bound, bit, t, mul);
    control[t] = w;
#pragma unroll
    for (uint32_t op = 0; op < 3; ++op)
      control[F::REGISTERS * (1 + op) + t] = mul(a.coefficients[op], w);
  }
  __syncthreads();
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  const unsigned through = lane == 31 ? kFull : (2u << lane) - 1;
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  F128 values[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) values[k] = {0, 0};
  if (chunk < a.chunks) {
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      running[warp][lane + 32 * slot] = {0, 0};
      if (bit == 0) raw_delta[warp][lane + 32 * slot] = 0;
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) lanes[warp][op][lane + 32 * slot] = 0;
    }
    __syncwarp();
    const uint64_t start = chunk * a.chunk_len;
    const bool common = (start >> a.lo_bits) == ((start + a.chunk_len - 1) >> a.lo_bits);
    for (uint64_t offset = 0; offset < a.chunk_len; offset += 32) {
      const uint64_t left = a.chunk_len - offset;
      const uint32_t count = left < 32 ? uint32_t(left) : 32;
      uint32_t packed = 0;
      F128 v[3] = {{0, 0}, {0, 0}, {0, 0}}, write = {0, 0};
      if (lane < count) {
        const uint64_t cycle = start + offset + lane;
        packed = a.operands[cycle];
        const F128 e = common ? a.eq[cycle & lo_mask]
                              : mul(a.eq[cycle & lo_mask], a.eq[a.hi_offset + (cycle >> a.lo_bits)]);
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op)
          v[op] = mul(e, control[F::REGISTERS * (1 + op) + (reg<BITS>(packed, op) & mask)]);
        if (writes(packed)) {
          const uint64_t raw = a.inc[cycle];
          if (raw != 0) {
            const uint32_t rd = reg<BITS>(packed, 2);
            if (bit == 0) atomicXor(&raw_delta[warp][rd], static_cast<unsigned long long>(raw));
            const F128 inc = lift_nibble_lut(inc_lut, raw);
            write = bit ? mul(control[rd & mask], inc) : inc;
          }
        }
      }
      const uint32_t column = reg<BITS>(packed, 2) >> bit;
      const bool writing = lane < count && writes(packed);
      F128 prefix[3];
      unsigned peers[3];
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
        const uint32_t row = reg<BITS>(packed, op) >> bit;
        peers[op] = __match_any_sync(kFull, row);
        prefix[op] = peer_prefix(v[op], peers[op]);
        if (lane == 31 - __clz(peers[op])) lanes[warp][op][row] = peers[op];
      }
      __syncwarp();
      if (__any_sync(kFull, writing)) {
#pragma unroll
        for (uint32_t d = 0; d < 4; ++d) {
          const uint32_t row = column ^ d;
          F128 query = running[warp][row];
#pragma unroll
          for (uint32_t op = 0; op < 3; ++op) {
            const unsigned marked = lanes[warp][op][row] & through;
            const F128 tail = shuffle_from(prefix[op], marked ? 31 - __clz(marked) : lane);
            if (marked) query = f128_add(query, tail);
          }
          if (writing) route_packed(values, d, column & 3u, mul(query, write));
        }
      }
      __syncwarp();
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
        const uint32_t row = reg<BITS>(packed, op) >> bit;
        if (lane == 31 - __clz(peers[op])) {
          running[warp][row] = f128_add(running[warp][row], prefix[op]);
          lanes[warp][op][row] = 0;
        }
        __syncwarp();
      }
    }
    if (bit == 0) {
      const F128 high = common ? a.eq[a.hi_offset + (start >> a.lo_bits)] : one();
#pragma unroll
      for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
        const uint32_t k = lane + 32u * slot;
        if (chunk == 0) a.checkpoints[k] = a.coefficients[3u + k];
        const uint64_t rd_raw = raw_delta[warp][k];
        a.checkpoints[(chunk + 1) * F::REGISTERS + k] =
            rd_raw ? lift_nibble_lut(inc_lut, rd_raw) : F128{0, 0};
        a.checkpoints[(a.chunks + 1 + chunk) * F::REGISTERS + k] =
            common ? mul(running[warp][k], high) : running[warp][k];
      }
      if (common) {
#pragma unroll
        for (int k = 0; k < 9; ++k) values[k] = mul(values[k], high);
      }
    } else {
#pragma unroll
      for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
        const uint32_t k = lane + 32 * slot, own = k >> bit;
        const F128 end = mul(control[k & mask], a.checkpoints[(chunk + 1) * F::REGISTERS + k]);
#pragma unroll
        for (uint32_t d = 0; d < 4; ++d)
          route_packed(values, d, own & 3u, mul(running[warp][own ^ d], end));
      }
      if (common) {
        const F128 high = a.eq[a.hi_offset + (start >> a.lo_bits)];
#pragma unroll
        for (int k = 0; k < 9; ++k) values[k] = mul(values[k], high);
      }
    }
  }
  write_partials<9>(values, a.partials);
}

// Precomputes `eq(r_cycle_lo, i) * control[op][m]` into idle bank `a[0]` for
// `registers_scan_packed_fast<BITS, BIT>`.
// BIT = 0: `eq_c[op * lo_len + i]` (`3 * lo_len` fields).
// BIT = 2: tiled per 32-cycle step `eq_c[(i >> 5) * 384 + (op * 4 + m) * 32 + (i & 31)]`
// (`12 * lo_len` fields) for contiguous, bank-conflict-free cooperative SMEM loads.
template <uint32_t BIT>
__global__ void registers_scan_eq_c(RegistersScanArgs a, F128Mul mul) {
  static_assert(BIT == 0 || BIT == 2, "eq_c precompute supports bit 0 or 2");
  const uint64_t lo_len = uint64_t(1) << a.lo_bits;
  if constexpr (BIT == 0) {
    const F128 c0 = a.coefficients[0], c1 = a.coefficients[1], c2 = a.coefficients[2];
    for (uint64_t i = global_thread(); i < lo_len; i += grid_stride()) {
      const F128 e = a.eq[i];
      a.eq_c[i] = mul(e, c0);
      a.eq_c[lo_len + i] = mul(e, c1);
      a.eq_c[2 * lo_len + i] = mul(e, c2);
    }
  } else {
    __shared__ F128 c[3][4];
    if (threadIdx.x < 4u) {
      const F128 w = eq_at(a.bound, 2, threadIdx.x, mul);
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) c[op][threadIdx.x] = mul(a.coefficients[op], w);
    }
    __syncthreads();
    for (uint64_t i = global_thread(); i < lo_len; i += grid_stride()) {
      const F128 e = a.eq[i];
      const uint64_t tile_base = (i >> 5) * 384ull + (i & 31u);
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
#pragma unroll
        for (uint32_t m = 0; m < 4; ++m)
          a.eq_c[tile_base + (op * 4u + m) * 32u] = mul(e, c[op][m]);
      }
    }
  }
}

// Specialized two-bit packed address scan for `BIT = 0` or `BIT = 2`, when `a.eq_c`
// holds the precomputed `eq * control` table, `chunk_len == 2^lo_bits` (multiple of 32),
// and `chunks` is a nonzero multiple of `kWarps`.
template <uint32_t BITS, uint32_t BIT>
__global__ void __launch_bounds__(kBlockThreads, 2)
    registers_scan_packed_fast(RegistersScanArgs a, F128Mul mul) {
  static_assert(BIT == 0 || BIT == 2, "fast packed scan supports bit 0 or 2");
  using F = File<BITS>;
  constexpr uint32_t ROWS = F::REGISTERS >> BIT;
  constexpr uint32_t ROW_SLOTS = (ROWS + 31u) / 32u;
  constexpr uint32_t ROW_MASK = ROWS < 32u ? (ROWS - 1u) : 31u;
  __shared__ F128 running[kWarps][ROWS];
  __shared__ unsigned lanes[kWarps][3][ROWS];
  __shared__ unsigned long long raw_delta[BIT == 0 ? kWarps : 1][BIT == 0 ? F::REGISTERS : 1];
  __shared__ F128 w_eq[BIT == 2 ? 4 : 1];
  __shared__ F128 smem_eq_c[BIT == 2 ? 2 : 1][BIT == 2 ? 384 : 1];
  __shared__ F128 inc_lut[16][16];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t & 31;
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  const unsigned through = lane == 31u ? kFull : (2u << lane) - 1u;
  const uint64_t num_tiles = a.chunk_len >> 5;
  const uint64_t start = chunk * a.chunk_len;
#pragma unroll
  for (uint32_t slot = 0; slot < ROW_SLOTS; ++slot) {
    const uint32_t r = lane + 32u * slot;
    if constexpr (ROWS >= 32u) {
      running[warp][r] = {0, 0};
      if constexpr (BIT == 0) raw_delta[warp][r] = 0;
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) lanes[warp][op][r] = 0;
    } else if (r < ROWS) {
      running[warp][r] = {0, 0};
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) lanes[warp][op][r] = 0;
    }
  }
  if constexpr (BIT == 2) {
    (void)raw_delta;
    if (t < 4u) w_eq[t] = eq_at(a.bound, 2, t, mul);
    smem_eq_c[0][t] = a.eq_c[t];
    if (t < 128u) smem_eq_c[0][256u + t] = a.eq_c[256u + t];
  } else {
    (void)w_eq;
    (void)smem_eq_c;
  }
  __syncthreads();

  F128 values[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) values[k] = {0, 0};

  for (uint64_t tile = 0; tile < num_tiles; ++tile) {
    const uint64_t offset = tile << 5;
    const uint64_t cycle = start + offset + lane;
    const uint32_t packed = a.operands[cycle];
    F128 v[3];
    if constexpr (BIT == 0) {
      const uint64_t eq_idx = offset + lane;
      v[0] = a.eq_c[eq_idx];
      v[1] = a.eq_c[a.chunk_len + eq_idx];
      v[2] = a.eq_c[2 * a.chunk_len + eq_idx];
    } else {
      const uint32_t cur = uint32_t(tile & 1u);
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
        const uint32_t m = reg<BITS>(packed, op) & 3u;
        v[op] = smem_eq_c[cur][(op * 4u + m) * 32u + lane];
      }
      if (tile + 1 < num_tiles) {
        const F128* next_src = a.eq_c + (tile + 1) * 384ull;
        const uint32_t nxt = cur ^ 1u;
        smem_eq_c[nxt][t] = next_src[t];
        if (t < 128u) smem_eq_c[nxt][256u + t] = next_src[256u + t];
      }
    }
    F128 write = {0, 0};
    bool writing = false;
    if (writes(packed)) {
      const uint64_t raw = a.inc[cycle];
      if (raw != 0) {
        const uint32_t rd = reg<BITS>(packed, 2);
        if constexpr (BIT == 0) {
          atomicXor(&raw_delta[warp][rd], static_cast<unsigned long long>(raw));
        }
        const F128 inc = lift_nibble_lut(inc_lut, raw);
        writing = true;
        if constexpr (BIT == 2) {
          write = mul(w_eq[rd & 3u], inc);
        } else {
          write = inc;
        }
      }
    }

    F128 prefix[3];
#pragma unroll
    for (uint32_t op = 0; op < 3; ++op) {
      const uint32_t row = reg<BITS>(packed, op) >> BIT;
      const unsigned peers = __match_any_sync(kFull, row);
      prefix[op] = peer_prefix(v[op], peers);
      if (lane == 31u - __clz(peers)) lanes[warp][op][row] = peers;
    }
    __syncwarp();

    if (__any_sync(kFull, writing)) {
      const uint32_t column = reg<BITS>(packed, 2) >> BIT;
      const uint32_t own = column & 3u;
#pragma unroll
      for (uint32_t d = 0; d < 4; ++d) {
        const uint32_t row = column ^ d;
        F128 query = running[warp][row];
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op) {
          const unsigned marked = lanes[warp][op][row] & through;
          const F128 tail = shuffle_from(prefix[op], marked ? 31u - __clz(marked) : lane);
          if (marked) query = f128_add(query, tail);
        }
        if (writing) route_packed(values, d, own, mul(query, write));
      }
    }

    F128 add_run[ROW_SLOTS];
#pragma unroll
    for (uint32_t slot = 0; slot < ROW_SLOTS; ++slot) {
      const uint32_t r = (lane & ROW_MASK) + 32u * slot;
      F128 acc = {0, 0};
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
        const unsigned m = lanes[warp][op][r];
        const F128 tot = shuffle_from(prefix[op], m ? 31u - __clz(m) : lane);
        if (m) acc = f128_add(acc, tot);
      }
      add_run[slot] = acc;
    }
    __syncwarp();
#pragma unroll
    for (uint32_t slot = 0; slot < ROW_SLOTS; ++slot) {
      const uint32_t r = lane + 32u * slot;
      if constexpr (ROWS >= 32u) {
        running[warp][r] = f128_add(running[warp][r], add_run[slot]);
        lanes[warp][0][r] = 0;
        lanes[warp][1][r] = 0;
        lanes[warp][2][r] = 0;
      } else if (r < ROWS) {
        running[warp][r] = f128_add(running[warp][r], add_run[slot]);
        lanes[warp][0][r] = 0;
        lanes[warp][1][r] = 0;
        lanes[warp][2][r] = 0;
      }
    }
    if constexpr (BIT == 2) {
      __syncthreads();
    } else {
      __syncwarp();
    }
  }

  const F128 high = a.eq[a.hi_offset + chunk];
  if constexpr (BIT == 0) {
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32u * slot;
      if (chunk == 0) a.checkpoints[k] = a.coefficients[3u + k];
      const uint64_t rd_raw = raw_delta[warp][k];
      a.checkpoints[(chunk + 1) * F::REGISTERS + k] =
          rd_raw ? lift_nibble_lut(inc_lut, rd_raw) : F128{0, 0};
      a.checkpoints[(a.chunks + 1 + chunk) * F::REGISTERS + k] = mul(running[warp][k], high);
    }
  } else {
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32u * slot, own = k >> BIT;
      const F128 end = mul(w_eq[k & 3u], a.checkpoints[(chunk + 1) * F::REGISTERS + k]);
#pragma unroll
      for (uint32_t d = 0; d < 4; ++d)
        route_packed(values, d, own & 3u, mul(running[warp][own ^ d], end));
    }
  }
#pragma unroll
  for (int k = 0; k < 9; ++k) values[k] = mul(values[k], high);
  write_partials<9>(values, a.partials);
}

// Three-bit packed address scan for `BITS = 5, bit = 2` (answers rounds 2, 3, 4 in one pass):
// walks the 8 uniform selector rows with direct warp scans and keeps the 27 moments in SMEM.
__global__ void __launch_bounds__(kBlockThreads, 3)
    registers_scan_packed3_fast(RegistersScanArgs a, F128Mul mul) {
  __shared__ F128 running[kWarps][8];
  __shared__ F128 warp_sums[kWarps][27];
  __shared__ F128 w_eq[4];
  __shared__ F128 smem_eq_c[2][384];
  __shared__ F128 inc_lut[16][16];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t & 31;
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  const uint64_t num_tiles = a.chunk_len >> 5;
  const uint64_t start = chunk * a.chunk_len;
  if (lane < 8u) running[warp][lane] = {0, 0};
  if (lane < 27u) warp_sums[warp][lane] = {0, 0};
  if (t < 4u) w_eq[t] = eq_at(a.bound, 2, t, mul);
  smem_eq_c[0][t] = a.eq_c[t];
  if (t < 128u) smem_eq_c[0][256u + t] = a.eq_c[256u + t];
  __syncthreads();

  for (uint64_t tile = 0; tile < num_tiles; ++tile) {
    const uint64_t offset = tile << 5;
    const uint64_t cycle = start + offset + lane;
    const uint32_t packed = a.operands[cycle];
    const uint32_t cur = uint32_t(tile & 1u);
    F128 v[3];
#pragma unroll
    for (uint32_t op = 0; op < 3; ++op) {
      const uint32_t m = reg<5>(packed, op) & 3u;
      v[op] = smem_eq_c[cur][(op * 4u + m) * 32u + lane];
    }
    if (tile + 1 < num_tiles) {
      const F128* next_src = a.eq_c + (tile + 1) * 384ull;
      const uint32_t nxt = cur ^ 1u;
      smem_eq_c[nxt][t] = next_src[t];
      if (t < 128u) smem_eq_c[nxt][256u + t] = next_src[256u + t];
    }
    F128 write = {0, 0};
    bool writing = false;
    if (writes(packed)) {
      const uint64_t raw = a.inc[cycle];
      if (raw != 0) {
        writing = true;
        write = mul(w_eq[reg<5>(packed, 2) & 3u], lift_nibble_lut(inc_lut, raw));
      }
    }
    const uint32_t r0 = reg<5>(packed, 0) >> 2;
    const uint32_t r1 = reg<5>(packed, 1) >> 2;
    const uint32_t r2 = reg<5>(packed, 2) >> 2;
    const bool any_writing = __any_sync(kFull, writing);
    const uint32_t own = writing ? r2 : 8u;
    const unsigned own_peers = any_writing ? __match_any_sync(kFull, own) : 0u;
    const bool own_leader = writing && (lane == unsigned(__ffs(own_peers)) - 1u);

#pragma unroll
    for (uint32_t row = 0; row < 8u; ++row) {
      F128 s_row = {0, 0};
      if (r0 == row) s_row = f128_add(s_row, v[0]);
      if (r1 == row) s_row = f128_add(s_row, v[1]);
      if (r2 == row) s_row = f128_add(s_row, v[2]);
      F128 p_row = s_row;
      const bool any_s = __any_sync(kFull, (s_row.lo | s_row.hi) != 0);
      if (any_s) {
#pragma unroll
        for (unsigned o = 1; o < 32; o <<= 1) {
          const F128 up = shuffle_up(p_row, o);
          if (lane >= o) p_row = f128_add(p_row, up);
        }
      }
      const F128 cur_run = running[warp][row];
      const F128 q_row = any_s ? f128_add(cur_run, p_row) : cur_run;
      if (any_s) {
        const F128 tot = shuffle_from(p_row, 31);
        __syncwarp();
        if (lane == 0) running[warp][row] = f128_add(cur_run, tot);
      }
      if (any_writing && (any_s || (cur_run.lo | cur_run.hi) != 0)) {
        const F128 term = writing ? mul(q_row, write) : F128{0, 0};
        const F128 sum = peer_weight(term, own_peers);
        if (own_leader) {
          const uint32_t s = slot3_sv(row, own);
          warp_sums[warp][s] = f128_add(warp_sums[warp][s], sum);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }

  F128 end = mul(w_eq[lane & 3u], a.checkpoints[(chunk + 1) * 32u + lane]);
  end = f128_add(end, shuffle_xor(end, 1));
  end = f128_add(end, shuffle_xor(end, 2));
#pragma unroll
  for (uint32_t row = 0; row < 8u; ++row) {
    if ((lane & 3u) == 0) {
      const uint32_t s = slot3_sv(row, lane >> 2);
      warp_sums[warp][s] = f128_add(warp_sums[warp][s], mul(running[warp][row], end));
    }
    __syncwarp();
  }
  const F128 high = a.eq[a.hi_offset + chunk];
  if (lane < 27u) warp_sums[warp][lane] = mul(warp_sums[warp][lane], high);
  __syncthreads();
  if (t < 27u) {
    F128 acc = {0, 0};
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) acc = f128_add(acc, warp_sums[w][t]);
    a.partials[27ull * blockIdx.x + t] = acc;
  }
}

// General 3-bit packed address scan for `BITS = 5, bit = 2` on small shapes.
__global__ void __launch_bounds__(kBlockThreads, 2)
    registers_scan_packed3(RegistersScanArgs a, F128Mul mul) {
  __shared__ F128 control[4][4];
  __shared__ F128 running[kWarps][8];
  __shared__ F128 warp_sums[kWarps][27];
  __shared__ F128 inc_lut[16][16];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t & 31;
  if (t < 4u) {
    const F128 w = eq_at(a.bound, 2, t, mul);
    control[0][t] = w;
#pragma unroll
    for (uint32_t op = 0; op < 3; ++op) control[1 + op][t] = mul(a.coefficients[op], w);
  }
  if (lane < 8u) running[warp][lane] = {0, 0};
  if (lane < 27u) warp_sums[warp][lane] = {0, 0};
  __syncthreads();
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  if (chunk < a.chunks) {
    const uint64_t start = chunk * a.chunk_len;
    const bool common = (start >> a.lo_bits) == ((start + a.chunk_len - 1) >> a.lo_bits);
    for (uint64_t offset = 0; offset < a.chunk_len; offset += 32) {
      const uint64_t left = a.chunk_len - offset;
      const uint32_t count = left < 32 ? uint32_t(left) : 32;
      F128 v[3] = {{0, 0}, {0, 0}, {0, 0}}, write = {0, 0};
      uint32_t r0 = 8u, r1 = 8u, r2 = 8u;
      bool writing = false;
      if (lane < count) {
        const uint64_t cycle = start + offset + lane;
        const uint32_t packed = a.operands[cycle];
        const F128 e = common ? a.eq[cycle & lo_mask]
                              : mul(a.eq[cycle & lo_mask], a.eq[a.hi_offset + (cycle >> a.lo_bits)]);
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op)
          v[op] = mul(e, control[1 + op][reg<5>(packed, op) & 3u]);
        r0 = reg<5>(packed, 0) >> 2;
        r1 = reg<5>(packed, 1) >> 2;
        r2 = reg<5>(packed, 2) >> 2;
        if (writes(packed)) {
          const uint64_t raw = a.inc[cycle];
          if (raw != 0) {
            writing = true;
            write = mul(control[0][reg<5>(packed, 2) & 3u], lift_nibble_lut(inc_lut, raw));
          }
        }
      }
      const bool any_writing = __any_sync(kFull, writing);
      const uint32_t own = writing ? r2 : 8u;
      const unsigned own_peers = any_writing ? __match_any_sync(kFull, own) : 0u;
      const bool own_leader = writing && (lane == unsigned(__ffs(own_peers)) - 1u);
#pragma unroll
      for (uint32_t row = 0; row < 8u; ++row) {
        F128 s_row = {0, 0};
        if (r0 == row) s_row = f128_add(s_row, v[0]);
        if (r1 == row) s_row = f128_add(s_row, v[1]);
        if (r2 == row) s_row = f128_add(s_row, v[2]);
        F128 p_row = s_row;
        const bool any_s = __any_sync(kFull, (s_row.lo | s_row.hi) != 0);
        if (any_s) {
#pragma unroll
          for (unsigned o = 1; o < 32; o <<= 1) {
            const F128 up = shuffle_up(p_row, o);
            if (lane >= o) p_row = f128_add(p_row, up);
          }
        }
        const F128 cur_run = running[warp][row];
        const F128 q_row = any_s ? f128_add(cur_run, p_row) : cur_run;
        if (any_s) {
          const F128 tot = shuffle_from(p_row, 31);
          __syncwarp();
          if (lane == 0) running[warp][row] = f128_add(cur_run, tot);
        }
        if (any_writing && (any_s || (cur_run.lo | cur_run.hi) != 0)) {
          const F128 term = writing ? mul(q_row, write) : F128{0, 0};
          const F128 sum = peer_weight(term, own_peers);
          if (own_leader) {
            const uint32_t s = slot3_sv(row, own);
            warp_sums[warp][s] = f128_add(warp_sums[warp][s], sum);
          }
          __syncwarp();
        }
      }
      __syncwarp();
    }
    F128 end = mul(control[0][lane & 3u], a.checkpoints[(chunk + 1) * 32u + lane]);
    end = f128_add(end, shuffle_xor(end, 1));
    end = f128_add(end, shuffle_xor(end, 2));
#pragma unroll
    for (uint32_t row = 0; row < 8u; ++row) {
      if ((lane & 3u) == 0) {
        const uint32_t s = slot3_sv(row, lane >> 2);
        warp_sums[warp][s] = f128_add(warp_sums[warp][s], mul(running[warp][row], end));
      }
      __syncwarp();
    }
    if (common) {
      const F128 high = a.eq[a.hi_offset + (start >> a.lo_bits)];
      if (lane < 27u) warp_sums[warp][lane] = mul(warp_sums[warp][lane], high);
    }
  }
  __syncthreads();
  if (t < 27u) {
    F128 acc = {0, 0};
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) acc = f128_add(acc, warp_sums[w][t]);
    a.partials[27ull * blockIdx.x + t] = acc;
  }
}

// `[c0, c2, c1]` of an address round times the batching coefficient: `c0` the even
// diagonal, `c1` the cross sum and `c2 = diagonal + cross`.
__global__ void registers_address_message(RegistersAddressMessageArgs a, F128Mul mul) {
  F128 v[3];
  sum_partials<3>(a.partials, a.blocks, v);
  if (threadIdx.x != 0) return;
  const F128 c = *a.coefficient;
  a.out[0] = mul(c, v[0]);
  a.out[1] = mul(c, f128_add(v[2], v[1]));
  a.out[2] = mul(c, v[1]);
}

__global__ void registers_packed_address_message(RegistersPackedAddressMessageArgs a, F128Mul mul) {
  F128 even, cross, diag;
  if (a.mode == 1) {
    F128 m[9];
    sum_partials<9>(a.partials, a.blocks, m);
    if (threadIdx.x != 0) return;
#pragma unroll
    for (int k = 0; k < 9; ++k) a.state[k] = m[k];
    even = f128_add(m[0], m[2]);
    cross = f128_add(m[4], m[5]);
    diag = f128_add(f128_add(m[0], m[1]), f128_add(m[2], m[3]));
  } else if (a.mode == 2) {
    if (threadIdx.x != 0) return;
    const F128 r = *a.previous;
    const F128 sq = mul(r, r);
    const F128* m = a.state;
    even = f128_add(m[0], f128_add(mul(r, m[4]), mul(sq, f128_add(f128_add(m[0], m[1]), m[4]))));
    const F128 odd =
        f128_add(m[2], f128_add(mul(r, m[5]), mul(sq, f128_add(f128_add(m[2], m[3]), m[5]))));
    diag = f128_add(even, odd);
    cross = f128_add(m[6], f128_add(mul(r, m[8]), mul(sq, f128_add(f128_add(m[6], m[7]), m[8]))));
  } else if (a.mode == 3) {
    __shared__ F128 reduced[27];
    const uint32_t t = threadIdx.x;
    if (t < 27u) {
      F128 acc = {0, 0};
      for (uint64_t b = 0; b < a.blocks; ++b) acc = f128_add(acc, a.partials[27ull * b + t]);
      reduced[t] = acc;
      a.state[t] = acc;
    }
    __syncthreads();
    if (t != 0) return;
    even = f128_add(f128_add(reduced[0], reduced[3]), f128_add(reduced[9], reduced[12]));
    const F128 odd = f128_add(f128_add(reduced[1], reduced[4]), f128_add(reduced[10], reduced[13]));
    cross = f128_add(f128_add(reduced[2], reduced[5]), f128_add(reduced[11], reduced[14]));
    diag = f128_add(even, odd);
  } else {
    if (threadIdx.x != 0) return;
    const F128 r = *a.previous;
    const F128 sq = mul(r, r);
    const F128* m = a.state;
    F128 n[9];
#pragma unroll
    for (int u = 0; u < 9; ++u) {
      const F128 m0 = m[3 * u], m1 = m[3 * u + 1], m2 = m[3 * u + 2];
      n[u] = f128_add(m0, f128_add(mul(r, m2), mul(sq, f128_add(f128_add(m0, m1), m2))));
    }
    a.state[0] = n[0];
    a.state[1] = n[1];
    a.state[2] = n[3];
    a.state[3] = n[4];
    a.state[4] = n[2];
    a.state[5] = n[5];
    a.state[6] = n[6];
    a.state[7] = n[7];
    a.state[8] = n[8];
    even = f128_add(n[0], n[3]);
    const F128 odd = f128_add(n[1], n[4]);
    cross = f128_add(n[2], n[5]);
    diag = f128_add(even, odd);
  }
  const F128 c = *a.coefficient;
  a.out[0] = mul(c, even);
  a.out[1] = mul(c, f128_add(diag, cross));
  a.out[2] = mul(c, cross);
}

// Decodes 32 consecutive cycles `base_cycle + lane`, updating the warp running `base`.
template <uint32_t BITS>
__device__ __forceinline__ void decode_step_32(
    const RegistersDecodeArgs& a, const F128* weights,
    const F128 (&selectors)[3][File<BITS>::REGISTERS], const F128 (&inc_lut)[16][16],
    uint64_t base_cycle, uint32_t lane, F128Mul mul, F128& base, F128& s, F128& v) {
  const uint64_t cycle = base_cycle + lane;
  const uint32_t packed = a.operands[cycle];
  s = f128_add(selectors[0][reg<BITS>(packed, 0)],
               f128_add(selectors[1][reg<BITS>(packed, 1)], selectors[2][reg<BITS>(packed, 2)]));
  F128 d = {0, 0};
  if (writes(packed)) {
    const uint64_t raw = a.inc[cycle];
    if (raw != 0) d = mul(weights[reg<BITS>(packed, 2)], lift_nibble_lut(inc_lut, raw));
  }
  F128 scan = d;
#pragma unroll
  for (unsigned o = 1; o < 32; o <<= 1) {
    const F128 up = shuffle_up(scan, o);
    if (lane >= o) scan = f128_add(scan, up);
  }
  v = f128_add(base, f128_add(scan, d));
  base = f128_add(base, shuffle_from(scan, 31));
}

// Cycle round 0, 1, or 2 from the operands: each warp walks one chunk, a lane a cycle. The
// selector is `sum_op c_op eq(address, reg_op)` and the value `sum_k eq(address, k)
// Val(k, j)`, the chunk's checkpoint plus a warp prefix of the earlier writes. Rounds 1 and 2
// bind earlier cycle coordinates by `bound`. With `out` set, the round writes its level, the
// two entries of every pair, to bank `a`, or to the scratch when no fused round follows.
template <uint32_t BITS, uint32_t CYCLE>
__global__ void registers_decode(RegistersDecodeArgs a, F128Mul mul) {
  using F = File<BITS>;
  __shared__ F128 weights[F::REGISTERS];
  __shared__ F128 selectors[3][F::REGISTERS];
  __shared__ F128 inc_lut[16][16];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t & 31;
  if (t < F::REGISTERS) {
    const F128 w = eq_at(a.address, BITS, t, mul);
    weights[t] = w;
#pragma unroll
    for (uint32_t op = 0; op < 3; ++op) selectors[op][t] = mul(a.coefficients[op], w);
  }
  __syncthreads();
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  F128 values[3] = {{0, 0}, {0, 0}, {0, 0}};
  if (chunk < a.chunks) {
    F128Accumulator sums[3];
    const uint64_t start = chunk * a.chunk_len;
    F128 base = {0, 0};
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32 * slot;
      base = f128_add(base, mul(weights[k], a.checkpoints[chunk * F::REGISTERS + k]));
    }
    base = warp_sum(base);
    const F128 r0 = CYCLE >= 1 ? *a.bound[0] : F128{0, 0};
    const F128 r1 = CYCLE >= 2 ? *a.bound[1] : F128{0, 0};
    const uint64_t first_pair = start >> (CYCLE + 1);
    const uint64_t last_pair = (start + a.chunk_len - 1) >> (CYCLE + 1);
    const uint64_t hi_first = first_pair >> a.lo_bits;
    const bool common = hi_first == (last_pair >> a.lo_bits);
    const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
    const uint64_t pair_offset = ((lane & 1u) ? 16u : 0u) + (lane >> 1);
    const bool fast =
        common && (CYCLE == 0   ? ((a.chunk_len & 63u) == 0 && a.out[0] == nullptr)
                   : CYCLE == 1 ? ((a.chunk_len & 127u) == 0 && a.out[0] == nullptr)
                                : ((a.chunk_len & 255u) == 0));
    if (fast) {
      if constexpr (CYCLE == 0) {
        for (uint64_t offset = 0; offset < a.chunk_len; offset += 64) {
          F128 s0, v0, s1, v1;
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset, lane, mul, base, s0,
                               v0);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 32, lane, mul, base,
                               s1, v1);
          F128 sx, sy, vx, vy;
          pair_32(s0, s1, lane, sx, sy);
          pair_32(v0, v1, lane, vx, vy);
          const uint64_t i = ((start + offset) >> 1) + pair_offset;
          const F128 w = a.eq[a.lo_offset + (i & lo_mask)];
          const F128 ws = mul(w, sx), ws_h = mul(w, sy);
          sums[0].add(ws, vx, mul.zero);
          sums[1].add(f128_add(ws, ws_h), f128_add(vx, vy), mul.zero);
          sums[2].add(ws_h, vy, mul.zero);
        }
      } else if constexpr (CYCLE == 1) {
        for (uint64_t offset = 0; offset < a.chunk_len; offset += 128) {
          F128 s0, v0, s1, v1;
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset, lane, mul, base, s0,
                               v0);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 32, lane, mul, base,
                               s1, v1);
          const F128 bs0 = bind_pair_32(s0, s1, r0, lane, mul);
          const F128 bv0 = bind_pair_32(v0, v1, r0, lane, mul);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 64, lane, mul, base,
                               s0, v0);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 96, lane, mul, base,
                               s1, v1);
          const F128 bs1 = bind_pair_32(s0, s1, r0, lane, mul);
          const F128 bv1 = bind_pair_32(v0, v1, r0, lane, mul);
          F128 sx, sy, vx, vy;
          pair_32(bs0, bs1, lane, sx, sy);
          pair_32(bv0, bv1, lane, vx, vy);
          const uint64_t i = ((start + offset) >> 2) + pair_offset;
          const F128 w = a.eq[a.lo_offset + (i & lo_mask)];
          const F128 ws = mul(w, sx), ws_h = mul(w, sy);
          sums[0].add(ws, vx, mul.zero);
          sums[1].add(f128_add(ws, ws_h), f128_add(vx, vy), mul.zero);
          sums[2].add(ws_h, vy, mul.zero);
        }
      } else {
        for (uint64_t offset = 0; offset < a.chunk_len; offset += 256) {
          F128 s0, v0, s1, v1;
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset, lane, mul, base, s0,
                               v0);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 32, lane, mul, base,
                               s1, v1);
          const F128 hs0 = bind_pair_32(s0, s1, r0, lane, mul);
          const F128 hv0 = bind_pair_32(v0, v1, r0, lane, mul);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 64, lane, mul, base,
                               s0, v0);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 96, lane, mul, base,
                               s1, v1);
          const F128 hs1 = bind_pair_32(s0, s1, r0, lane, mul);
          const F128 hv1 = bind_pair_32(v0, v1, r0, lane, mul);
          const F128 qs0 = bind_pair_32(hs0, hs1, r1, lane, mul);
          const F128 qv0 = bind_pair_32(hv0, hv1, r1, lane, mul);
          const uint64_t out_base = (start + offset) >> 2;
          if (a.out[0] != nullptr) {
            a.out[0][out_base + lane] = qs0;
            a.out[1][out_base + lane] = qv0;
          }
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 128, lane, mul,
                               base, s0, v0);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 160, lane, mul,
                               base, s1, v1);
          const F128 hs2 = bind_pair_32(s0, s1, r0, lane, mul);
          const F128 hv2 = bind_pair_32(v0, v1, r0, lane, mul);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 192, lane, mul,
                               base, s0, v0);
          decode_step_32<BITS>(a, weights, selectors, inc_lut, start + offset + 224, lane, mul,
                               base, s1, v1);
          const F128 hs3 = bind_pair_32(s0, s1, r0, lane, mul);
          const F128 hv3 = bind_pair_32(v0, v1, r0, lane, mul);
          const F128 qs1 = bind_pair_32(hs2, hs3, r1, lane, mul);
          const F128 qv1 = bind_pair_32(hv2, hv3, r1, lane, mul);
          if (a.out[0] != nullptr) {
            a.out[0][out_base + 32 + lane] = qs1;
            a.out[1][out_base + 32 + lane] = qv1;
          }
          F128 sx, sy, vx, vy;
          pair_32(qs0, qs1, lane, sx, sy);
          pair_32(qv0, qv1, lane, vx, vy);
          const uint64_t i = ((start + offset) >> 3) + pair_offset;
          const F128 w = a.eq[a.lo_offset + (i & lo_mask)];
          const F128 ws = mul(w, sx), ws_h = mul(w, sy);
          sums[0].add(ws, vx, mul.zero);
          sums[1].add(f128_add(ws, ws_h), f128_add(vx, vy), mul.zero);
          sums[2].add(ws_h, vy, mul.zero);
        }
      }
      // Every pair in the chunk shares the same high equality factor.
      const F128 e_hi = a.eq[a.hi_offset + hi_first];
#pragma unroll
      for (int k = 0; k < 3; ++k) values[k] = mul(sums[k].reduce(), e_hi);
    } else {
      constexpr uint32_t stride = 1u << CYCLE, group = 2u << CYCLE;
      for (uint64_t offset = 0; offset < a.chunk_len; offset += 32) {
        const uint64_t left = a.chunk_len - offset;
        const uint32_t count = left < 32 ? uint32_t(left) : 32;
        const uint64_t cycle = start + offset + lane;
        F128 s = {0, 0}, d = {0, 0};
        if (lane < count) {
          const uint32_t packed = a.operands[cycle];
#pragma unroll
          for (uint32_t op = 0; op < 3; ++op) s = f128_add(s, selectors[op][reg<BITS>(packed, op)]);
          if (writes(packed)) {
            const uint64_t raw = a.inc[cycle];
            if (raw != 0) d = mul(weights[reg<BITS>(packed, 2)], lift_nibble_lut(inc_lut, raw));
          }
        }
        F128 scan = d;
#pragma unroll
        for (unsigned o = 1; o < 32; o <<= 1) {
          const F128 up = shuffle_up(scan, o);
          if (lane >= o) scan = f128_add(scan, up);
        }
        F128 v = f128_add(base, f128_add(scan, d));
        base = f128_add(base, shuffle_from(scan, 31));
        if constexpr (CYCLE >= 1) {
          s = bind(s, shuffle_down(s, 1), r0, mul);
          v = bind(v, shuffle_down(v, 1), r0, mul);
        }
        if constexpr (CYCLE >= 2) {
          s = bind(s, shuffle_down(s, 2), r1, mul);
          v = bind(v, shuffle_down(v, 2), r1, mul);
        }
        const F128 s_high = shuffle_down(s, stride), v_high = shuffle_down(v, stride);
        if (lane < count && (lane & (group - 1)) == 0) {
          const uint64_t i = cycle >> (CYCLE + 1);
          const F128 w = split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, i, mul);
          const F128 ws = mul(w, s), ws_h = mul(w, s_high);
          sums[0].add(ws, v, mul.zero);
          sums[1].add(f128_add(ws, ws_h), f128_add(v, v_high), mul.zero);
          sums[2].add(ws_h, v_high, mul.zero);
          if (a.out[0] != nullptr) {
            const uint64_t at = cycle >> CYCLE;
            a.out[0][at] = s;
            a.out[0][at + 1] = s_high;
            a.out[1][at] = v;
            a.out[1][at + 1] = v_high;
          }
        }
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) values[k] = sums[k].reduce();
    }
  }
  write_partials<3>(values, a.partials);
}

// A fused cycle round: binds the previous level's quads by the challenge into the other
// bank and sums `[q0, leading, q1]` of the selector-value product over the new pairs.
__global__ void registers_round(RegistersRoundArgs a, F128Mul mul) {
  const F128 r = *a.challenge;
  F128Accumulator sums[3];
  if (a.pairs >= 32 && (a.pairs & 31) == 0) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1) ? 16u : 0u) + (lane >> 1);
    for (uint64_t pair_base = warp_id * 32; pair_base < a.pairs;
         pair_base += total_warps * 32) {
      const uint64_t elem_base = 4 * pair_base;
      const uint64_t out_base = 2 * pair_base;
      F128 zero[2], high[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const F128 b0 = bind_half_32(a.from[k], elem_base, r, lane, mul);
        const F128 b1 = bind_half_32(a.from[k], elem_base + 64, r, lane, mul);
        a.to[k][out_base + lane] = b0;
        a.to[k][out_base + 32 + lane] = b1;
        pair_32(b0, b1, lane, zero[k], high[k]);
      }
      const F128 w =
          split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, pair_base + pair_offset, mul);
      const F128 wx0 = mul(w, zero[0]), wy0 = mul(w, high[0]);
      sums[0].add(wx0, zero[1], mul.zero);
      sums[1].add(f128_add(wx0, wy0), f128_add(zero[1], high[1]), mul.zero);
      sums[2].add(wy0, high[1], mul.zero);
    }
    F128 values[3] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce()};
    write_partials<3>(values, a.partials);
    return;
  }
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    F128 zero[2], high[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const F128* from = a.from[k] + 4 * i;
      zero[k] = bind(from[0], from[1], r, mul);
      high[k] = bind(from[2], from[3], r, mul);
      a.to[k][2 * i] = zero[k];
      a.to[k][2 * i + 1] = high[k];
    }
    const F128 w = split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, i, mul);
    const F128 wx0 = mul(w, zero[0]), wy0 = mul(w, high[0]);
    sums[0].add(wx0, zero[1], mul.zero);
    sums[1].add(f128_add(wx0, wy0), f128_add(zero[1], high[1]), mul.zero);
    sums[2].add(wy0, high[1], mul.zero);
  }
  F128 values[3] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce()};
  write_partials<3>(values, a.partials);
}

// `[c0, c2, c3, c1]` of `coefficient * l(X) q(X)` for a cycle round, as
// `binary_jolt_outer_message`: `l(X) = scalar eq(tau[coordinate], X)` and the scalar
// first folds the previous cycle round's `eq(tau, bound)`.
__global__ void registers_cycle_message(RegistersCycleMessageArgs a, F128Mul mul) {
  F128 v[3];
  sum_partials<3>(a.partials, a.blocks, v);
  if (threadIdx.x != 0) return;
  F128 s = one();
  if (!a.reset)
    s = mul(*a.scalar, f128_add(one(), f128_add(a.tau[a.coordinate - 1], *a.bound)));
  *a.scalar = s;
  const F128 q0 = v[0], lead = v[1], q1 = v[2];
  const F128 b = f128_add(f128_add(q0, q1), lead);
  const F128 l0 = mul(s, f128_add(one(), a.tau[a.coordinate]));
  const F128 c = *a.coefficient;
  a.out[0] = mul(c, mul(l0, q0));
  a.out[1] = mul(c, f128_add(mul(l0, lead), mul(s, b)));
  a.out[2] = mul(c, mul(s, lead));
  a.out[3] = mul(c, f128_add(mul(l0, b), mul(s, q0)));
}

// The split equality of the bound cycle point: `eq(bound[..lo_bits], x)` at `x`, then
// `eq(bound[lo_bits..], h)` at `hi_offset + h`.
__global__ void registers_point(RegistersPointArgs a, F128Mul mul) {
  const uint64_t lo = uint64_t(1) << a.lo_bits, total = lo + (uint64_t(1) << a.hi_bits);
  for (uint64_t x = global_thread(); x < total; x += grid_stride()) {
    const bool high = x >= lo;
    const uint64_t index = high ? x - lo : x;
    const uint32_t first = high ? a.lo_bits : 0, count = high ? a.hi_bits : a.lo_bits;
    F128 w = one();
    for (uint32_t i = 0; i < count; ++i)
      w = mul(w, eq_bit(*a.bound[first + i], uint32_t(index >> i) & 1));
    a.out[high ? a.hi_offset + index : x] = w;
  }
}

// `sum_j eq(cycle point, j) eq(address, reg_op(j))` for each operand, over all `BITS`
// address coordinates as the scan and decode select it: the verifier's terminal
// `eq(r_cycle, point) sum_op c_op ra_op registers_val` closes the relation only then.
template <uint32_t BITS>
__global__ void registers_claims(RegistersClaimsArgs a, F128Mul mul) {
  using F = File<BITS>;
  __shared__ F128 weights[F::REGISTERS];
  __shared__ unsigned long long hist[3][F::REGISTERS][2];
  const uint32_t t = threadIdx.x, lane = t & 31;
  if (t < F::REGISTERS) weights[t] = eq_at(a.address, BITS, t, mul);
  __syncthreads();
  const uint64_t lo_size = uint64_t(1) << a.lo_bits;
  if (a.lo_bits >= 5 && (a.cycles & (lo_size - 1)) == 0) {
    const uint64_t hi_tiles = a.cycles >> a.lo_bits;
    F128 values[3] = {{0, 0}, {0, 0}, {0, 0}};
    for (uint64_t h = blockIdx.x; h < hi_tiles; h += gridDim.x) {
      if (t < F::REGISTERS) {
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op) {
          hist[op][t][0] = 0;
          hist[op][t][1] = 0;
        }
      }
      __syncthreads();
      const uint64_t base = h << a.lo_bits;
      for (uint64_t lo = t; lo < lo_size; lo += blockDim.x) {
        const uint32_t packed = a.operands[base + lo];
        const F128 e_lo = a.eq[lo];
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op) {
          const uint32_t r = reg<BITS>(packed, op);
          const unsigned peers = __match_any_sync(kFull, r);
          const F128 sum = peer_weight(e_lo, peers);
          if (lane == unsigned(__ffs(peers)) - 1) {
            if (sum.lo) atomicXor(&hist[op][r][0], static_cast<unsigned long long>(sum.lo));
            if (sum.hi) atomicXor(&hist[op][r][1], static_cast<unsigned long long>(sum.hi));
          }
        }
      }
      __syncthreads();
      if (t < F::REGISTERS) {
        const F128 w = mul(weights[t], a.eq[a.hi_offset + h]);
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op) {
          const F128 hval = {hist[op][t][0], hist[op][t][1]};
          if (hval.lo | hval.hi) values[op] = f128_add(values[op], mul(w, hval));
        }
      }
      __syncthreads();
    }
    write_partials<3>(values, a.partials);
    return;
  }
  const uint64_t mask = lo_size - 1;
  F128Accumulator sums[3];
  for (uint64_t j = global_thread(); j < a.cycles; j += grid_stride()) {
    const uint32_t packed = a.operands[j];
    const F128 w = mul(a.eq[j & mask], a.eq[a.hi_offset + (j >> a.lo_bits)]);
#pragma unroll
    for (uint32_t op = 0; op < 3; ++op) sums[op].add(w, weights[reg<BITS>(packed, op)], mul.zero);
  }
  F128 values[3] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce()};
  write_partials<3>(values, a.partials);
}

constexpr uint32_t kReadOpenings = 4;

// Claims was the last reader of the split equality. The packet replaces it until
// the last absorb, even when other members share the current destination.
__global__ void registers_finish(RegistersFinishArgs a, F128Mul mul) {
  F128 v[3];
  sum_partials<3>(a.partials, a.blocks, v);
  if (threadIdx.x != 0) return;
  const F128 claims[kReadOpenings] = {
      v[0], v[1], v[2], bind(a.value[0], a.value[1], *a.challenge, mul)};
#pragma unroll
  for (uint32_t k = 0; k < kReadOpenings; ++k) {
    a.packet[k] = claims[k];
    if (k < a.len) a.out[k] = claims[k];
  }
}

__global__ void registers_copy(RegistersCopyArgs a) {
  const uint32_t k = threadIdx.x;
  if (k < a.len) a.out[k] = a.packet[a.first + k];
}

constexpr uint32_t kPairedReadOpenings = 8;

template <uint32_t BITS>
__global__ void registers_paired_deltas(RegistersPairedDeltasArgs a) {
  using F = File<BITS>;
  __shared__ F128 inc_lut[16][16];
  __shared__ unsigned long long sums[kWarps][F::REGISTERS][2];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
#pragma unroll
  for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
    sums[warp][lane + 32 * slot][0] = 0;
    sums[warp][lane + 32 * slot][1] = 0;
    if (chunk == 0) a.checkpoints[lane + 32 * slot] = a.initial[lane + 32 * slot];
  }
  __syncthreads();
  if (chunk >= a.chunks) return;
  const uint64_t start = chunk * a.chunk_len;
  for (uint64_t offset = lane; offset < a.chunk_len; offset += 32) {
    const uint64_t cycle = start + offset;
    const uint32_t packed = a.operands[cycle];
    if (writes(packed)) {
      const uint64_t raw = a.inc[cycle];
      if (raw != 0) {
        const F128 inc = lift_nibble_lut(inc_lut, raw);
        const uint32_t rd = reg<BITS>(packed, 2);
        atomicXor(&sums[warp][rd][0], static_cast<unsigned long long>(inc.lo));
        atomicXor(&sums[warp][rd][1], static_cast<unsigned long long>(inc.hi));
      }
    }
    if (is_pair(packed)) {
      const F128 hi = load_inc_hi(a.directory, a.inc_hi, inc_lut, cycle, a.live_gf);
      const uint32_t rd_hi = reg<BITS>(packed, 2) ^ 1u;
      atomicXor(&sums[warp][rd_hi][0], static_cast<unsigned long long>(hi.lo));
      atomicXor(&sums[warp][rd_hi][1], static_cast<unsigned long long>(hi.hi));
    }
  }
  __syncwarp();
#pragma unroll
  for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
    const uint32_t k = lane + 32 * slot;
    a.checkpoints[(chunk + 1) * F::REGISTERS + k] = {sums[warp][k][0], sums[warp][k][1]};
  }
}

template <uint32_t BITS>
__global__ void __launch_bounds__(kBlockThreads, 2)
    registers_paired_scan(RegistersPairedScanArgs a, F128Mul mul) {
  using F = File<BITS>;
  __shared__ F128 control[7 * F::REGISTERS];
  __shared__ F128 running[kWarps][F::REGISTERS];
  __shared__ unsigned lanes[kWarps][6][F::REGISTERS];
  __shared__ F128 inc_lut[16][16];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t & 31;
  const uint32_t bit = a.bit, mask = (1u << bit) - 1;
  if (t < F::REGISTERS) {
    const F128 w = eq_at(a.bound, bit, t, mul);
    control[t] = w;
#pragma unroll
    for (uint32_t op = 0; op < 6; ++op)
      control[F::REGISTERS * (1 + op) + t] = mul(a.coefficients[op], w);
  }
  __syncthreads();
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  const unsigned through = lane == 31 ? kFull : (2u << lane) - 1;
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  F128 values[3] = {{0, 0}, {0, 0}, {0, 0}};
  if (chunk < a.chunks) {
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      running[warp][lane + 32 * slot] = {0, 0};
#pragma unroll
      for (uint32_t op = 0; op < 6; ++op) lanes[warp][op][lane + 32 * slot] = 0;
    }
    __syncwarp();
    const uint64_t start = chunk * a.chunk_len;
    const bool common = (start >> a.lo_bits) == ((start + a.chunk_len - 1) >> a.lo_bits);
    for (uint64_t offset = 0; offset < a.chunk_len; offset += 32) {
      const uint64_t left = a.chunk_len - offset;
      const uint32_t count = left < 32 ? uint32_t(left) : 32;
      uint32_t packed = 0;
      F128 v[6] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}};
      F128 write_lo = {0, 0}, write_hi = {0, 0};
      if (lane < count) {
        const uint64_t cycle = start + offset + lane;
        packed = a.operands[cycle];
        const F128 e = common ? a.eq[cycle & lo_mask]
                              : mul(a.eq[cycle & lo_mask], a.eq[a.hi_offset + (cycle >> a.lo_bits)]);
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op)
          v[op] = mul(e, control[F::REGISTERS * (1 + op) + (reg<BITS>(packed, op) & mask)]);
        if (writes(packed)) {
          const uint64_t raw = a.inc[cycle];
          if (raw != 0) {
            const F128 inc = lift_nibble_lut(inc_lut, raw);
            write_lo = bit ? mul(control[reg<BITS>(packed, 2) & mask], inc) : inc;
          }
        }
        if (is_pair(packed)) {
#pragma unroll
          for (uint32_t op = 0; op < 3; ++op) {
            const uint32_t r = reg<BITS>(packed, op) ^ 1u;
            const F128 hi_v = mul(e, control[F::REGISTERS * (4 + op) + (r & mask)]);
            if (bit)
              v[op] = f128_add(v[op], hi_v);
            else
              v[3 + op] = hi_v;
          }
          const F128 hi = load_inc_hi(a.directory, a.inc_hi, inc_lut, cycle, a.live_gf);
          write_hi = bit ? mul(control[(reg<BITS>(packed, 2) ^ 1u) & mask], hi) : hi;
        }
      }
      const uint32_t col_lo = reg<BITS>(packed, 2) >> bit;
      const bool w_lo = lane < count && writes(packed);
      const bool w_hi = lane < count && is_pair(packed);
      const bool any_pair = bit == 0 && __any_sync(kFull, w_hi);
      const F128 combined = bit ? f128_add(write_lo, write_hi) : write_lo;
      const bool write_any = bit ? (w_lo || w_hi) : w_lo;
      uint32_t rows[6];
      F128 prefix[6];
      unsigned peers[6];
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
        rows[op] = reg<BITS>(packed, op) >> bit;
        peers[op] = __match_any_sync(kFull, rows[op]);
        prefix[op] = peer_prefix(v[op], peers[op]);
        if (lane == 31 - __clz(peers[op])) lanes[warp][op][rows[op]] = peers[op];
      }
      if (any_pair) {
#pragma unroll
        for (uint32_t op = 3; op < 6; ++op) {
          rows[op] = reg<BITS>(packed, op - 3) ^ 1u;
          peers[op] = __match_any_sync(kFull, rows[op]);
          prefix[op] = peer_prefix(v[op], peers[op]);
          if (lane == 31 - __clz(peers[op])) lanes[warp][op][rows[op]] = peers[op];
        }
      }
      __syncwarp();
      if (__any_sync(kFull, write_any) || any_pair) {
#pragma unroll
        for (uint32_t side = 0; side < 2; ++side) {
          const uint32_t row = col_lo ^ side;
          F128 query = running[warp][row];
#pragma unroll
          for (uint32_t op = 0; op < 3; ++op) {
            const unsigned marked = lanes[warp][op][row] & through;
            const F128 tail = shuffle_from(prefix[op], marked ? 31 - __clz(marked) : lane);
            if (marked) query = f128_add(query, tail);
          }
          if (any_pair) {
#pragma unroll
            for (uint32_t op = 3; op < 6; ++op) {
              const unsigned marked = lanes[warp][op][row] & through;
              const F128 tail = shuffle_from(prefix[op], marked ? 31 - __clz(marked) : lane);
              if (marked) query = f128_add(query, tail);
            }
          }
          if (write_any) {
            const F128 term = mul(query, combined);
            if (side) {
              values[1] = f128_add(values[1], term);
            } else {
              values[2] = f128_add(values[2], term);
              if (!(col_lo & 1)) values[0] = f128_add(values[0], term);
            }
          }
          // At bit 0, col_hi = col_lo ^ 1, so side 0 is cross for rd^1 and side 1 is same.
          if (any_pair && w_hi) {
            const F128 term = mul(query, write_hi);
            if (side == 0) {
              values[1] = f128_add(values[1], term);
            } else {
              values[2] = f128_add(values[2], term);
              if (!((col_lo ^ 1u) & 1)) values[0] = f128_add(values[0], term);
            }
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
        if (lane == 31 - __clz(peers[op])) {
          running[warp][rows[op]] = f128_add(running[warp][rows[op]], prefix[op]);
          lanes[warp][op][rows[op]] = 0;
        }
        __syncwarp();
      }
      if (any_pair) {
#pragma unroll
        for (uint32_t op = 3; op < 6; ++op) {
          if (lane == 31 - __clz(peers[op])) {
            running[warp][rows[op]] = f128_add(running[warp][rows[op]], prefix[op]);
            lanes[warp][op][rows[op]] = 0;
          }
          __syncwarp();
        }
      }
    }
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32 * slot, own = k >> bit;
      const F128 end = bit ? mul(control[k & mask], a.checkpoints[(chunk + 1) * F::REGISTERS + k])
                           : a.checkpoints[(chunk + 1) * F::REGISTERS + k];
      const F128 same = mul(running[warp][own], end);
      if (!(own & 1)) values[0] = f128_add(values[0], same);
      values[2] = f128_add(values[2], same);
      values[1] = f128_add(values[1], mul(running[warp][own ^ 1], end));
    }
    if (common) {
      const F128 high = a.eq[a.hi_offset + (start >> a.lo_bits)];
#pragma unroll
      for (int k = 0; k < 3; ++k) values[k] = mul(values[k], high);
    }
  }
  write_partials<3>(values, a.partials);
}

// Two-bit packed paired address scan for `(bit, bit + 1)` with `bit >= 1`: since
// `(r ^ 1) >> bit == r >> bit`, pair contributions fold into the three base ops
// before `peer_prefix`, producing nine four-corner moments in one pass.
template <uint32_t BITS>
__global__ void __launch_bounds__(kBlockThreads, 2)
    registers_paired_scan_packed(RegistersPairedScanArgs a, F128Mul mul) {
  using F = File<BITS>;
  __shared__ F128 control[7 * F::REGISTERS];
  __shared__ F128 running[kWarps][F::REGISTERS];
  __shared__ unsigned lanes[kWarps][3][F::REGISTERS];
  __shared__ F128 inc_lut[16][16];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t & 31;
  const uint32_t bit = a.bit, mask = (1u << bit) - 1;
  if (t < F::REGISTERS) {
    const F128 w = eq_at(a.bound, bit, t, mul);
    control[t] = w;
#pragma unroll
    for (uint32_t op = 0; op < 6; ++op)
      control[F::REGISTERS * (1 + op) + t] = mul(a.coefficients[op], w);
  }
  __syncthreads();
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  const unsigned through = lane == 31 ? kFull : (2u << lane) - 1;
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  F128 values[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) values[k] = {0, 0};
  if (chunk < a.chunks) {
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      running[warp][lane + 32 * slot] = {0, 0};
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) lanes[warp][op][lane + 32 * slot] = 0;
    }
    __syncwarp();
    const uint64_t start = chunk * a.chunk_len;
    const bool common = (start >> a.lo_bits) == ((start + a.chunk_len - 1) >> a.lo_bits);
    for (uint64_t offset = 0; offset < a.chunk_len; offset += 32) {
      const uint64_t left = a.chunk_len - offset;
      const uint32_t count = left < 32 ? uint32_t(left) : 32;
      uint32_t packed = 0;
      F128 v[3] = {{0, 0}, {0, 0}, {0, 0}}, write = {0, 0};
      if (lane < count) {
        const uint64_t cycle = start + offset + lane;
        packed = a.operands[cycle];
        const F128 e =
            common ? a.eq[cycle & lo_mask]
                   : mul(a.eq[cycle & lo_mask], a.eq[a.hi_offset + (cycle >> a.lo_bits)]);
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op)
          v[op] = mul(e, control[F::REGISTERS * (1 + op) + (reg<BITS>(packed, op) & mask)]);
        if (writes(packed)) {
          const uint64_t raw = a.inc[cycle];
          if (raw != 0) write = mul(control[reg<BITS>(packed, 2) & mask], lift_nibble_lut(inc_lut, raw));
        }
        if (is_pair(packed)) {
#pragma unroll
          for (uint32_t op = 0; op < 3; ++op) {
            const uint32_t r = reg<BITS>(packed, op) ^ 1u;
            v[op] = f128_add(v[op], mul(e, control[F::REGISTERS * (4 + op) + (r & mask)]));
          }
          const F128 hi = load_inc_hi(a.directory, a.inc_hi, inc_lut, cycle, a.live_gf);
          write = f128_add(write, mul(control[(reg<BITS>(packed, 2) ^ 1u) & mask], hi));
        }
      }
      const uint32_t column = reg<BITS>(packed, 2) >> bit;
      const bool writing = lane < count && (writes(packed) || is_pair(packed));
      F128 prefix[3];
      unsigned peers[3];
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
        const uint32_t row = reg<BITS>(packed, op) >> bit;
        peers[op] = __match_any_sync(kFull, row);
        prefix[op] = peer_prefix(v[op], peers[op]);
        if (lane == 31 - __clz(peers[op])) lanes[warp][op][row] = peers[op];
      }
      __syncwarp();
      if (__any_sync(kFull, writing)) {
#pragma unroll
        for (uint32_t d = 0; d < 4; ++d) {
          const uint32_t row = column ^ d;
          F128 query = running[warp][row];
#pragma unroll
          for (uint32_t op = 0; op < 3; ++op) {
            const unsigned marked = lanes[warp][op][row] & through;
            const F128 tail = shuffle_from(prefix[op], marked ? 31 - __clz(marked) : lane);
            if (marked) query = f128_add(query, tail);
          }
          if (writing) route_packed(values, d, column & 3u, mul(query, write));
        }
      }
      __syncwarp();
#pragma unroll
      for (uint32_t op = 0; op < 3; ++op) {
        const uint32_t row = reg<BITS>(packed, op) >> bit;
        if (lane == 31 - __clz(peers[op])) {
          running[warp][row] = f128_add(running[warp][row], prefix[op]);
          lanes[warp][op][row] = 0;
        }
        __syncwarp();
      }
    }
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32 * slot, own = k >> bit;
      const F128 end = mul(control[k & mask], a.checkpoints[(chunk + 1) * F::REGISTERS + k]);
#pragma unroll
      for (uint32_t d = 0; d < 4; ++d)
        route_packed(values, d, own & 3u, mul(running[warp][own ^ d], end));
    }
    if (common) {
      const F128 high = a.eq[a.hi_offset + (start >> a.lo_bits)];
#pragma unroll
      for (int k = 0; k < 9; ++k) values[k] = mul(values[k], high);
    }
  }
  write_partials<9>(values, a.partials);
}

// Accumulates cubic `Val(X) * (Lo(X) + Pair(X) * Hi(X))` weighted by `w` into `sums[0..4]`,
// using the 3-mul quadratic fast path when `Pair == 0` on both endpoints and 8 muls otherwise.
__device__ __forceinline__ void paired_cycle_pair(const F128 (&zero)[4], const F128 (&high)[4],
                                                  F128 w, F128Accumulator (&sums)[4], F128Mul mul) {
  const F128 lo0 = zero[0], dlo = f128_add(zero[0], high[0]);
  const F128 v0 = zero[1], dv = f128_add(zero[1], high[1]);
  if ((zero[2].lo | zero[2].hi | high[2].lo | high[2].hi) == 0) {
    const F128 c0 = mul(v0, lo0);
    const F128 c2 = mul(dv, dlo);
    const F128 c1 = f128_add(f128_add(mul(high[1], high[0]), c0), c2);
    sums[0].add(w, c0, mul.zero);
    sums[1].add(w, c1, mul.zero);
    sums[2].add(w, c2, mul.zero);
    return;
  }
  const F128 p0 = zero[2], dp = f128_add(zero[2], high[2]);
  const F128 h0 = zero[3], dh = f128_add(zero[3], high[3]);
  const F128 q0 = mul(p0, h0);
  const F128 s2 = mul(dp, dh);
  const F128 ph1 = mul(high[2], high[3]);
  const F128 s0 = f128_add(lo0, q0);
  const F128 s1 = f128_add(dlo, f128_add(f128_add(ph1, q0), s2));
  const F128 s_at1 = f128_add(high[0], ph1);
  const F128 c0 = mul(v0, s0);
  const F128 c3 = mul(dv, s2);
  const F128 v_at1 = mul(high[1], s_at1);
  const F128 c1 = f128_add(mul(v0, s1), mul(dv, s0));
  const F128 c2 = f128_add(f128_add(f128_add(v_at1, c0), c3), c1);
  sums[0].add(w, c0, mul.zero);
  sums[1].add(w, c1, mul.zero);
  sums[2].add(w, c2, mul.zero);
  sums[3].add(w, c3, mul.zero);
}

template <uint32_t BITS>
__global__ void registers_paired_decode(RegistersPairedDecodeArgs a, F128Mul mul) {
  using F = File<BITS>;
  __shared__ F128 weights[F::REGISTERS];
  __shared__ F128 selectors[3][F::REGISTERS];
  __shared__ F128 reflected[3][F::REGISTERS];
  __shared__ F128 inc_lut[16][16];
  build_nibble_lut_map(a.inc_map, inc_lut);
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t & 31;
  if (t < F::REGISTERS) {
    const F128 w = eq_at(a.address, BITS, t, mul);
    weights[t] = w;
#pragma unroll
    for (uint32_t op = 0; op < 3; ++op) {
      selectors[op][t] = mul(a.coefficients[op], w);
      reflected[op][t] = mul(a.coefficients[3 + op], w);
    }
  }
  __syncthreads();
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  F128Accumulator sums[4];
  if (chunk < a.chunks) {
    const uint64_t start = chunk * a.chunk_len;
    F128 base = {0, 0};
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32 * slot;
      base = f128_add(base, mul(weights[k], a.checkpoints[chunk * F::REGISTERS + k]));
    }
    base = warp_sum(base);
    const F128 r0 = a.cycle > 0 ? *a.bound[0] : F128{0, 0};
    const F128 r1 = a.cycle > 1 ? *a.bound[1] : F128{0, 0};
    const uint32_t stride = 1u << a.cycle, group = 2u << a.cycle;
    for (uint64_t offset = 0; offset < a.chunk_len; offset += 32) {
      const uint64_t left = a.chunk_len - offset;
      const uint32_t count = left < 32 ? uint32_t(left) : 32;
      const uint64_t cycle = start + offset + lane;
      F128 lo = {0, 0}, hi = {0, 0}, pr = {0, 0}, d = {0, 0};
      if (lane < count) {
        const uint32_t packed = a.operands[cycle];
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op) {
          const uint32_t r = reg<BITS>(packed, op);
          lo = f128_add(lo, selectors[op][r]);
          hi = f128_add(hi, reflected[op][r ^ 1u]);
        }
        if (writes(packed)) {
          const uint64_t raw = a.inc[cycle];
          if (raw != 0) d = mul(weights[reg<BITS>(packed, 2)], lift_nibble_lut(inc_lut, raw));
        }
        if (is_pair(packed)) {
          pr = one();
          const F128 inc_hi = load_inc_hi(a.directory, a.inc_hi, inc_lut, cycle, a.live_gf);
          d = f128_add(d, mul(weights[reg<BITS>(packed, 2) ^ 1u], inc_hi));
        }
      }
      F128 scan = d;
#pragma unroll
      for (unsigned o = 1; o < 32; o <<= 1) {
        const F128 up = shuffle_up(scan, o);
        if (lane >= o) scan = f128_add(scan, up);
      }
      F128 val = f128_add(base, f128_add(scan, d));
      base = f128_add(base, shuffle_from(scan, 31));
      F128 col[4] = {lo, val, pr, hi};
      if (a.cycle >= 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) col[k] = bind(col[k], shuffle_down(col[k], 1), r0, mul);
      }
      if (a.cycle >= 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) col[k] = bind(col[k], shuffle_down(col[k], 2), r1, mul);
      }
      F128 col_hi[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) col_hi[k] = shuffle_down(col[k], stride);
      if (lane < count && (lane & (group - 1)) == 0) {
        const uint64_t i = cycle >> (a.cycle + 1);
        const F128 w = split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, i, mul);
        paired_cycle_pair(col, col_hi, w, sums, mul);
        if (a.out[0] != nullptr) {
          const uint64_t at = cycle >> a.cycle;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            a.out[k][at] = col[k];
            a.out[k][at + 1] = col_hi[k];
          }
        }
      }
    }
  }
  F128 values[4] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce(), sums[3].reduce()};
  write_partials<4>(values, a.partials);
}

__global__ void registers_paired_round(RegistersPairedRoundArgs a, F128Mul mul) {
  const F128 r = *a.challenge;
  F128Accumulator sums[4];
  if (a.pairs >= 32 && (a.pairs & 31) == 0) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1) ? 16u : 0u) + (lane >> 1);
    for (uint64_t pair_base = warp_id * 32; pair_base < a.pairs;
         pair_base += total_warps * 32) {
      const uint64_t elem_base = 4 * pair_base;
      const uint64_t out_base = 2 * pair_base;
      F128 zero[4], high[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const F128 b0 = bind_half_32(a.from[k], elem_base, r, lane, mul);
        const F128 b1 = bind_half_32(a.from[k], elem_base + 64, r, lane, mul);
        a.to[k][out_base + lane] = b0;
        a.to[k][out_base + 32 + lane] = b1;
        pair_32(b0, b1, lane, zero[k], high[k]);
      }
      const F128 w =
          split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, pair_base + pair_offset, mul);
      paired_cycle_pair(zero, high, w, sums, mul);
    }
    F128 values[4] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce(), sums[3].reduce()};
    write_partials<4>(values, a.partials);
    return;
  }
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    F128 zero[4], high[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const F128* from = a.from[k] + 4 * i;
      zero[k] = bind(from[0], from[1], r, mul);
      high[k] = bind(from[2], from[3], r, mul);
      a.to[k][2 * i] = zero[k];
      a.to[k][2 * i + 1] = high[k];
    }
    const F128 w = split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, i, mul);
    paired_cycle_pair(zero, high, w, sums, mul);
  }
  F128 values[4] = {sums[0].reduce(), sums[1].reduce(), sums[2].reduce(), sums[3].reduce()};
  write_partials<4>(values, a.partials);
}

// `[p0, p2, p3, p4, p1]` of `coefficient * (l0 + s X) * (q0 + q1 X + q2 X^2 + q3 X^3)`.
__global__ void registers_paired_cycle_message(RegistersCycleMessageArgs a, F128Mul mul) {
  F128 q[4];
  sum_partials<4>(a.partials, a.blocks, q);
  if (threadIdx.x != 0) return;
  F128 s = one();
  if (!a.reset)
    s = mul(*a.scalar, f128_add(one(), f128_add(a.tau[a.coordinate - 1], *a.bound)));
  *a.scalar = s;
  const F128 l0 = mul(s, f128_add(one(), a.tau[a.coordinate]));
  const F128 c = *a.coefficient;
  const F128 p0 = mul(l0, q[0]);
  const F128 p1 = f128_add(mul(l0, q[1]), mul(s, q[0]));
  const F128 p2 = f128_add(mul(l0, q[2]), mul(s, q[1]));
  const F128 p3 = f128_add(mul(l0, q[3]), mul(s, q[2]));
  const F128 p4 = mul(s, q[3]);
  a.out[0] = mul(c, p0);
  a.out[1] = mul(c, p2);
  a.out[2] = mul(c, p3);
  a.out[3] = mul(c, p4);
  a.out[4] = mul(c, p1);
}

template <uint32_t BITS>
__global__ void registers_paired_claims(RegistersClaimsArgs a, F128Mul mul) {
  using F = File<BITS>;
  __shared__ F128 weights[F::REGISTERS];
  __shared__ unsigned long long hist[3][F::REGISTERS][2];
  const uint32_t t = threadIdx.x, lane = t & 31;
  if (t < F::REGISTERS) weights[t] = eq_at(a.address, BITS, t, mul);
  __syncthreads();
  const uint64_t lo_size = uint64_t(1) << a.lo_bits;
  if (a.lo_bits >= 5 && (a.cycles & (lo_size - 1)) == 0) {
    const uint64_t hi_tiles = a.cycles >> a.lo_bits;
    F128 values[7];
#pragma unroll
    for (int k = 0; k < 7; ++k) values[k] = {0, 0};
    for (uint64_t h = blockIdx.x; h < hi_tiles; h += gridDim.x) {
      if (t < F::REGISTERS) {
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op) {
          hist[op][t][0] = 0;
          hist[op][t][1] = 0;
        }
      }
      __syncthreads();
      const uint64_t base = h << a.lo_bits;
      F128 pair_lo = {0, 0};
      for (uint64_t lo = t; lo < lo_size; lo += blockDim.x) {
        const uint32_t packed = a.operands[base + lo];
        const F128 e_lo = a.eq[lo];
        if (is_pair(packed)) pair_lo = f128_add(pair_lo, e_lo);
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op) {
          const uint32_t r = reg<BITS>(packed, op);
          const unsigned peers = __match_any_sync(kFull, r);
          const F128 sum = peer_weight(e_lo, peers);
          if (lane == unsigned(__ffs(peers)) - 1) {
            if (sum.lo) atomicXor(&hist[op][r][0], static_cast<unsigned long long>(sum.lo));
            if (sum.hi) atomicXor(&hist[op][r][1], static_cast<unsigned long long>(sum.hi));
          }
        }
      }
      __syncthreads();
      const F128 e_hi = a.eq[a.hi_offset + h];
      if (pair_lo.lo | pair_lo.hi) values[3] = f128_add(values[3], mul(pair_lo, e_hi));
      if (t < F::REGISTERS) {
        const F128 w = mul(weights[t], e_hi);
        const F128 wr = mul(weights[t ^ 1u], e_hi);
#pragma unroll
        for (uint32_t op = 0; op < 3; ++op) {
          const F128 hval = {hist[op][t][0], hist[op][t][1]};
          if (hval.lo | hval.hi) {
            values[op] = f128_add(values[op], mul(w, hval));
            values[4 + op] = f128_add(values[4 + op], mul(wr, hval));
          }
        }
      }
      __syncthreads();
    }
    write_partials<7>(values, a.partials);
    return;
  }
  const uint64_t mask = lo_size - 1;
  F128Accumulator sums[7];
  for (uint64_t j = global_thread(); j < a.cycles; j += grid_stride()) {
    const uint32_t packed = a.operands[j];
    const F128 w = mul(a.eq[j & mask], a.eq[a.hi_offset + (j >> a.lo_bits)]);
#pragma unroll
    for (uint32_t op = 0; op < 3; ++op) {
      const uint32_t r = reg<BITS>(packed, op);
      sums[op].add(w, weights[r], mul.zero);
      sums[4 + op].add(w, weights[r ^ 1u], mul.zero);
    }
    if (is_pair(packed)) sums[3].add(w, one(), mul.zero);
  }
  F128 values[7];
#pragma unroll
  for (int k = 0; k < 7; ++k) values[k] = sums[k].reduce();
  write_partials<7>(values, a.partials);
}

__global__ void registers_paired_finish(RegistersFinishArgs a, F128Mul mul) {
  F128 v[7];
  sum_partials<7>(a.partials, a.blocks, v);
  if (threadIdx.x != 0) return;
  const F128 claims[kPairedReadOpenings] = {
      v[0], v[1], v[2], bind(a.value[0], a.value[1], *a.challenge, mul),
      v[3], v[4], v[5], v[6]};
#pragma unroll
  for (uint32_t k = 0; k < kPairedReadOpenings; ++k) {
    a.packet[k] = claims[k];
    if (k < a.len) a.out[k] = claims[k];
  }
}

}  // namespace bjg

#include "registers_value.cuh"

using namespace bjg;

namespace {

constexpr int kInvalidValue = 1;

inline unsigned chunk_grid(uint64_t chunks) {
  const uint64_t blocks = (chunks + kWarps - 1) / kWarps;
  return unsigned(blocks == 0 ? 1 : blocks);
}

}  // namespace

#define BJG_REGISTER_FILE(kernel, bits, grid, ...)                      \
  do {                                                                  \
    if ((bits) == 5) {                                                  \
      kernel<5><<<(grid), kBlockThreads, 0, cudaStream_t(stream)>>>(__VA_ARGS__); \
    } else if ((bits) == 6) {                                           \
      kernel<6><<<(grid), kBlockThreads, 0, cudaStream_t(stream)>>>(__VA_ARGS__); \
    } else {                                                            \
      return kInvalidValue;                                             \
    }                                                                   \
  } while (0)

extern "C" int bjg_registers_prefix(const RegistersPrefixArgs* args, void* stream) {
  BJG_REGISTER_FILE(registers_prefix, args->bits, 1, *args);
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_scan(const RegistersScanArgs* args, void* stream) {
  if (args->mode == 2 || args->mode == 4) {
    if (args->bit >= args->bits) return kInvalidValue;
    return int(cudaSuccess);
  }
  const F128Mul m = multiplier();
  const cudaStream_t s = cudaStream_t(stream);
  const uint64_t lo_len = args->lo_bits < 64u ? (uint64_t(1) << args->lo_bits) : 0ull;
  const unsigned grid = chunk_grid(args->chunks);
  const bool use_fast = args->eq_c != nullptr && (args->bit == 0u || args->bit == 2u) &&
                        args->chunks > 0u && (args->chunks & (kWarps - 1u)) == 0u &&
                        lo_len > 0u && args->chunk_len == lo_len &&
                        (args->chunk_len & 31u) == 0u;
  if (args->mode == 3) {
    if (args->bits != 5u || args->bit != 2u) return kInvalidValue;
    if (use_fast) {
      registers_scan_eq_c<2><<<grid_for(lo_len), kBlockThreads, 0, s>>>(*args, m);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
      registers_scan_packed3_fast<<<grid, kBlockThreads, 0, s>>>(*args, m);
      return int(cudaGetLastError());
    }
    registers_scan_packed3<<<grid, kBlockThreads, 0, s>>>(*args, m);
    return int(cudaGetLastError());
  }
  if (args->mode != 1 || args->bit + 1 >= args->bits || (args->bit & 1u) != 0)
    return kInvalidValue;
  if (use_fast) {
    if (args->bits != 5u && args->bits != 6u) return kInvalidValue;
    const unsigned eq_grid = grid_for(lo_len);
    if (args->bit == 0u) {
      registers_scan_eq_c<0><<<eq_grid, kBlockThreads, 0, s>>>(*args, m);
    } else {
      registers_scan_eq_c<2><<<eq_grid, kBlockThreads, 0, s>>>(*args, m);
    }
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
    if (args->bit == 0u) {
      if (args->bits == 5u) {
        registers_scan_packed_fast<5, 0><<<grid, kBlockThreads, 0, s>>>(*args, m);
      } else {
        registers_scan_packed_fast<6, 0><<<grid, kBlockThreads, 0, s>>>(*args, m);
      }
    } else {
      if (args->bits != 6u) return kInvalidValue;
      registers_scan_packed_fast<6, 2><<<grid, kBlockThreads, 0, s>>>(*args, m);
    }
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  } else {
    BJG_REGISTER_FILE(registers_scan_packed, args->bits, grid, *args, m);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  if (args->bit == 0u) {
    const RegistersPrefixArgs prefix = {args->checkpoints, args->chunks, args->bits, 0u};
    BJG_REGISTER_FILE(registers_prefix, args->bits, 1, prefix);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
    BJG_REGISTER_FILE(registers_bit0_boundary, args->bits, grid, args->checkpoints, args->partials,
                      args->chunks, m);
    return int(cudaGetLastError());
  }
  return int(cudaSuccess);
}

extern "C" int bjg_registers_address_message(const RegistersAddressMessageArgs* args,
                                             void* stream) {
  registers_address_message<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_packed_address_message(const RegistersPackedAddressMessageArgs* args,
                                                    void* stream) {
  if (args->mode < 1 || args->mode > 4 ||
      ((args->mode == 2 || args->mode == 4) && args->previous == nullptr))
    return kInvalidValue;
  const unsigned threads = args->mode == 1 ? kBlockThreads : 32;
  registers_packed_address_message<<<1, threads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_decode(const RegistersDecodeArgs* args, void* stream) {
  const unsigned grid = chunk_grid(args->chunks);
  if (args->cycle == 0) {
    if (args->bits == 5) {
      registers_decode<5, 0><<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
    } else if (args->bits == 6) {
      registers_decode<6, 0><<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
    } else {
      return kInvalidValue;
    }
    return int(cudaGetLastError());
  }
  if (args->cycle == 1) {
    if (args->bits == 5) {
      registers_decode<5, 1><<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
    } else if (args->bits == 6) {
      registers_decode<6, 1><<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
    } else {
      return kInvalidValue;
    }
    return int(cudaGetLastError());
  }
  if (args->cycle == 2) {
    if (args->bits == 5) {
      registers_decode<5, 2><<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
    } else if (args->bits == 6) {
      registers_decode<6, 2><<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
    } else {
      return kInvalidValue;
    }
    return int(cudaGetLastError());
  }
  return kInvalidValue;
}

extern "C" int bjg_registers_round(const RegistersRoundArgs* args, void* stream) {
  registers_round<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_cycle_message(const RegistersCycleMessageArgs* args, void* stream) {
  registers_cycle_message<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_point(const RegistersPointArgs* args, void* stream) {
  if (args->lo_bits + args->hi_bits > kMaxCycleBits) return kInvalidValue;
  const uint64_t total = (uint64_t(1) << args->lo_bits) + (uint64_t(1) << args->hi_bits);
  registers_point<<<grid_for(total), kBlockThreads, 0, cudaStream_t(stream)>>>(*args,
                                                                               multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_claims(const RegistersClaimsArgs* args, void* stream) {
  BJG_REGISTER_FILE(registers_claims, args->bits, args->blocks, *args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_finish(const RegistersFinishArgs* args, void* stream) {
  if (args->len == 0 || args->len > kReadOpenings) return kInvalidValue;
  registers_finish<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_copy(const RegistersCopyArgs* args, void* stream) {
  if (args->first == 0 || args->first >= kReadOpenings || args->len == 0 ||
      args->len > kReadOpenings - args->first)
    return kInvalidValue;
  registers_copy<<<1, 32, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_value_decode(const ValueDecodeArgs* args, void* stream) {
  if (args->cycle > 2) return kInvalidValue;
  const F128Mul m = multiplier();
  const cudaStream_t s = cudaStream_t(stream);
  const uint64_t lo_len = args->lo_bits < 64u ? (uint64_t(1) << args->lo_bits) : 0ull;
  const uint64_t total_warps = uint64_t(args->blocks) * kWarps;
  const uint64_t total_tiles = args->pairs >> 5;
  const uint64_t tiles_per_hi = lo_len >> 5;
  uint64_t chunk_tiles = tiles_per_hi;
  if (total_warps > 0u && tiles_per_hi > 0u && total_tiles < total_warps * tiles_per_hi) {
    chunk_tiles = total_tiles / total_warps;
  }
  const bool use_fast = (args->cycle == 2u || args->out[0] == nullptr) &&
                        args->lo_bits >= 5u && args->lo_bits <= 30u &&
                        total_tiles <= 0xffffffffull && args->pairs >= lo_len &&
                        (args->pairs & (lo_len - 1u)) == 0u && chunk_tiles > 0u &&
                        tiles_per_hi > 0u && (tiles_per_hi % chunk_tiles) == 0u;
  if (use_fast) {
    if (args->cycle == 0u) {
      if (args->bits == 5u) {
        value_decode<5, 0><<<args->blocks, kBlockThreads, 0, s>>>(*args, m);
      } else if (args->bits == 6u) {
        value_decode<6, 0><<<args->blocks, kBlockThreads, 0, s>>>(*args, m);
      } else {
        return kInvalidValue;
      }
    } else if (args->cycle == 1u) {
      if (args->bits == 5u) {
        value_decode<5, 1><<<args->blocks, kBlockThreads, 0, s>>>(*args, m);
      } else if (args->bits == 6u) {
        value_decode<6, 1><<<args->blocks, kBlockThreads, 0, s>>>(*args, m);
      } else {
        return kInvalidValue;
      }
    } else {
      if (args->bits == 5u) {
        value_decode<5, 2><<<args->blocks, kBlockThreads, 0, s>>>(*args, m);
      } else if (args->bits == 6u) {
        value_decode<6, 2><<<args->blocks, kBlockThreads, 0, s>>>(*args, m);
      } else {
        return kInvalidValue;
      }
    }
    return int(cudaGetLastError());
  }
  BJG_REGISTER_FILE(value_decode_fallback, args->bits, args->blocks, *args, m);
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_value_round(const ValueRoundArgs* args, void* stream) {
  value_round<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_value_message(const ValueMessageArgs* args, void* stream) {
  value_message<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_value_terminal(const ValueTerminalArgs* args, void* stream) {
  value_terminal<<<1, 32, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_deltas(const RegistersPairedDeltasArgs* args, void* stream) {
  if (uint64_t(args->live_gf) > args->chunks * args->chunk_len) return kInvalidValue;
  BJG_REGISTER_FILE(registers_paired_deltas, args->bits, chunk_grid(args->chunks), *args);
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_scan(const RegistersPairedScanArgs* args, void* stream) {
  if (args->bit >= args->bits || uint64_t(args->live_gf) > args->chunks * args->chunk_len)
    return kInvalidValue;
  BJG_REGISTER_FILE(registers_paired_scan, args->bits, chunk_grid(args->chunks), *args,
                    multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_scan_packed(const RegistersPairedScanArgs* args, void* stream) {
  if (args->bit == 0 || args->bit + 1 >= args->bits ||
      uint64_t(args->live_gf) > args->chunks * args->chunk_len)
    return kInvalidValue;
  BJG_REGISTER_FILE(registers_paired_scan_packed, args->bits, chunk_grid(args->chunks), *args,
                    multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_decode(const RegistersPairedDecodeArgs* args, void* stream) {
  if (args->cycle > 2 || uint64_t(args->live_gf) > args->chunks * args->chunk_len)
    return kInvalidValue;
  BJG_REGISTER_FILE(registers_paired_decode, args->bits, chunk_grid(args->chunks), *args,
                    multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_round(const RegistersPairedRoundArgs* args, void* stream) {
  registers_paired_round<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args,
                                                                                   multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_cycle_message(const RegistersCycleMessageArgs* args,
                                                  void* stream) {
  registers_paired_cycle_message<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args,
                                                                                multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_claims(const RegistersClaimsArgs* args, void* stream) {
  BJG_REGISTER_FILE(registers_paired_claims, args->bits, args->blocks, *args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_finish(const RegistersFinishArgs* args, void* stream) {
  if (args->len == 0 || args->len > kPairedReadOpenings) return kInvalidValue;
  registers_paired_finish<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_copy(const RegistersCopyArgs* args, void* stream) {
  if (args->first == 0 || args->first >= kPairedReadOpenings || args->len == 0 ||
      args->len > kPairedReadOpenings - args->first)
    return kInvalidValue;
  registers_copy<<<1, 32, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_value_decode(const PairedValueDecodeArgs* args, void* stream) {
  if (args->cycle > 3 || uint64_t(args->live_gf) > (args->pairs << (args->cycle + 1)))
    return kInvalidValue;
  BJG_REGISTER_FILE(paired_value_decode, args->bits, args->blocks, *args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_value_round(const PairedValueRoundArgs* args, void* stream) {
  paired_value_round<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bjg_registers_paired_value_terminal(const PairedValueTerminalArgs* args,
                                                   void* stream) {
  if (args->len == 0 || args->first >= kPairedValueOpenings ||
      args->len > kPairedValueOpenings - args->first)
    return kInvalidValue;
  paired_value_terminal<<<1, 32, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

namespace {
__global__ void memory_pad_tail(F128* wire, const F128* point, unsigned degree, F128Mul mul) {
  wire[0] = wire[1] = bjg::wire::bind(mul, wire, degree, *point);
}
}

extern "C" int bjg_memory_pad_tail(F128* wire, const F128* point, uint32_t degree, void* stream) {
  memory_pad_tail<<<1, 1, 0, cudaStream_t(stream)>>>(wire, point, degree, multiplier());
  return int(cudaGetLastError());
}

namespace {

__global__ void memory_gather_operands(const uint32_t* index, const uint32_t* statics,
                                       uint32_t* out, uint64_t rows, uint64_t cycles,
                                       uint64_t slots) {
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < slots; i += stride) {
    uint32_t value = 0;
    if (i < cycles) {
      const uint32_t fetched = index[i];
      if (fetched < rows) {
        value = statics[fetched];
      } else {
        asm volatile("trap;");
      }
    }
    out[i] = value;
  }
}

}  // namespace

extern "C" int bjg_memory_gather_operands(const uint32_t* index, const uint32_t* statics,
                                         uint32_t* out, uint64_t rows, uint64_t cycles,
                                         uint64_t slots, void* stream) {
  memory_gather_operands<<<grid_for(slots), kBlockThreads, 0, cudaStream_t(stream)>>>(
      index, statics, out, rows, cycles, slots);
  return int(cudaGetLastError());
}
