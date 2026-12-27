// `memory.read` batch producer kernels for the Phase P2 declaration-driven
// batch engine:
// - `registers_read_checking`: checkpoints, 1-bit / 2-bit packed address scan,
//   decoded cycle rounds 0..1, and terminal operand claims.
// - `ram_output_check`: decoded output rounds 0..1 and terminal I/O eval.
// - `ram_read_checking`: zero-atomic stable radix sort, segmented slice
//   checkpoints + fold, 1-bit / 2-bit packed address scan with protected-range
//   support, cycle prefix preparation, and decoded cycle rounds 0..1.
//
// Invariants: no atomic XORs, no multiplier-zero argument, no host compilation guards.
#include "common.cuh"

namespace bje {

constexpr uint32_t kMaxRegBits = 6;
constexpr uint32_t kMaxRamPhaseBits = 6;
constexpr uint32_t kMaxRamPhaseWidth = 1u << kMaxRamPhaseBits;
constexpr uint32_t kMaxProtRanges = 8;
constexpr uint64_t kRamStoreBit = uint64_t(1) << 63;
constexpr uint64_t kRamRecInitBit = uint64_t(1) << 62;
constexpr uint64_t kRamRecAddrMask = (uint64_t(1) << 30) - 1u;
constexpr uint64_t kRamCycleChunk = 4096;

template <uint32_t BITS>
struct RegFile {
  static constexpr uint32_t COUNT = 1u << BITS;
  static constexpr uint32_t MASK = COUNT - 1u;
  static constexpr uint32_t SLOTS = COUNT / 32u;
};

template <uint32_t BITS>
__device__ __forceinline__ uint32_t reg_of(uint32_t packed, uint32_t op) {
  return (packed >> (6u * op)) & RegFile<BITS>::MASK;
}

__device__ __forceinline__ bool reg_writes(uint32_t packed) {
  return ((packed >> 18u) & 1u) == 0u;
}

// Evaluates `eq(coords[0..count], x)` for `count > 0` without multiplying by `{1, 0}`.
__device__ __forceinline__ F128 eval_eq_small(const F128* coords, uint32_t count, uint32_t x) {
  F128 acc = eq_bit(coords[0], x & 1u);
  for (uint32_t k = 1u; k < count; ++k) {
    acc = f128_mul(acc, eq_bit(coords[k], (x >> k) & 1u));
  }
  return acc;
}

// Routes four-corner moment `term` (selector corner `own ^ d`, value corner `own`)
// into `[D00, D10, D01, D11, EX0, EX1, EY0, EY1, CROSS]`.
__device__ __forceinline__ void route_packed(F128 (&v)[9], uint32_t d, uint32_t own, F128 term) {
  if (d == 0u) {
    if (own == 0u) v[0] = f128_add(v[0], term);
    else if (own == 1u) v[1] = f128_add(v[1], term);
    else if (own == 2u) v[2] = f128_add(v[2], term);
    else v[3] = f128_add(v[3], term);
  } else if (d == 1u) {
    if (own < 2u) v[4] = f128_add(v[4], term);
    else v[5] = f128_add(v[5], term);
  } else if (d == 2u) {
    if ((own & 1u) == 0u) v[6] = f128_add(v[6], term);
    else v[7] = f128_add(v[7], term);
  } else {
    v[8] = f128_add(v[8], term);
  }
}

__device__ __forceinline__ uint64_t packed_word_at(const F128* words, uint64_t idx) {
  const F128 pair = load_nc(words + (idx >> 1));
  return (idx & 1ull) ? pair.hi : pair.lo;
}

__device__ __forceinline__ F128 lift_u64(const F128* weights, uint64_t word) {
  F128 sum = {0, 0};
  while (word != 0ull) {
    sum = f128_add(sum, weights[__ffsll(static_cast<long long>(word)) - 1]);
    word &= word - 1ull;
  }
  return sum;
}

__device__ __forceinline__ F128 ram_point_weight(const F128* table, uint32_t lo_bits,
                                                 uint32_t bits, uint64_t addr) {
  if (bits < 64u && (addr >> bits) != 0ull) __trap();
  const uint64_t lo_mask = (uint64_t(1) << lo_bits) - 1ull;
  return f128_mul(load_nc(table + (addr & lo_mask)),
                  load_nc(table + (uint64_t(1) << lo_bits) + (addr >> lo_bits)));
}

// --- 1. Registers: checkpoints, address scan, cycle decode, terminal claims ---

struct RegCheckpointsArgs {
  const uint32_t* operands;
  const F128* inc;
  const F128* initial;
  F128* checkpoints;
  uint64_t chunks;
  uint64_t chunk_len;
  uint32_t bits;
  uint32_t reserved;
};
static_assert(sizeof(RegCheckpointsArgs) == 56);

template <uint32_t BITS>
__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_reg_checkpoints_deltas_kernel(RegCheckpointsArgs a) {
  using F = RegFile<BITS>;
  __shared__ F128 sums[kWarps][F::COUNT];
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
#pragma unroll
  for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
    const uint32_t r = lane + 32u * slot;
    sums[warp][r] = {0, 0};
    if (chunk == 0ull) a.checkpoints[r] = load_nc(a.initial + r);
  }
  __syncwarp();
  if (chunk >= a.chunks) return;

  const uint64_t start = chunk * a.chunk_len;
  for (uint64_t offset = 0; offset < a.chunk_len; offset += 32u) {
    const bool active = (offset + lane) < a.chunk_len;
    const uint64_t cycle = start + offset + lane;
    const uint32_t packed = active ? __ldg(a.operands + cycle) : 0u;
    const bool writing = active && reg_writes(packed);
    const uint32_t key = writing ? reg_of<BITS>(packed, 2u) : F::COUNT;
    const F128 inc_val = writing ? load_nc(a.inc + cycle) : F128{0, 0};
    const unsigned peers = __match_any_sync(kFullWarp, key);
    const F128 total = peer_xor(inc_val, peers);
    if (writing && lane == unsigned(__ffs(peers)) - 1u) {
      sums[warp][key] = f128_add(sums[warp][key], total);
    }
    __syncwarp();
  }
#pragma unroll
  for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
    const uint32_t r = lane + 32u * slot;
    a.checkpoints[(chunk + 1ull) * F::COUNT + r] = sums[warp][r];
  }
}

template <uint32_t BITS>
__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_reg_checkpoints_prefix_kernel(F128* checkpoints, uint64_t chunks) {
  constexpr uint32_t COUNT = RegFile<BITS>::COUNT;
  constexpr uint32_t ROWS = kBlockThreads / COUNT;
  __shared__ F128 tile[kBlockThreads];
  const uint32_t t = threadIdx.x;
  const uint32_t k = t % COUNT;
  const uint32_t row = t / COUNT;
  F128 running = checkpoints[k];
  for (uint64_t first = 1ull; first <= chunks; first += ROWS) {
    const uint64_t chunk = first + row;
    tile[t] = chunk <= chunks ? checkpoints[chunk * COUNT + k] : F128{0, 0};
    __syncthreads();
#pragma unroll
    for (uint32_t offset = COUNT; offset < kBlockThreads; offset <<= 1) {
      const F128 own = tile[t];
      const F128 prev = t >= offset ? tile[t - offset] : F128{0, 0};
      __syncthreads();
      tile[t] = f128_add(own, prev);
      __syncthreads();
    }
    if (chunk <= chunks) checkpoints[chunk * COUNT + k] = f128_add(running, tile[t]);
    running = f128_add(running, tile[kBlockThreads - COUNT + k]);
    __syncthreads();
  }
}

struct RegScanArgs {
  const uint32_t* operands;
  const F128* inc;
  const F128* checkpoints;
  const F128* eq;
  const F128* coeffs;
  uint64_t chunks;
  uint64_t chunk_len;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t bit;
  uint32_t bits;
  uint32_t packed_mode;
  uint32_t bound_slots[kMaxRegBits];
  RoundSink sink;
};
static_assert(sizeof(RegScanArgs) == 192);

template <uint32_t BITS, bool PACKED>
__global__ void __launch_bounds__(kBlockThreads, 2) bje_reg_scan_kernel(RegScanArgs a) {
  using F = RegFile<BITS>;
  constexpr int kVals = PACKED ? 9 : 3;
  __shared__ F128 s_bound[kMaxRegBits];
  __shared__ F128 control[4u * F::COUNT];
  __shared__ F128 running[kWarps][F::COUNT];
  __shared__ unsigned lanes[kWarps][3][F::COUNT];

  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t bit = a.bit;
  const uint32_t mask = (1u << bit) - 1u;

  if (t < bit) s_bound[t] = load_nc(a.sink.data + a.bound_slots[t]);
  __syncthreads();
  if (t < F::COUNT) {
    if (bit == 0u) {
      control[t] = {1, 0};
#pragma unroll
      for (uint32_t op = 0; op < 3u; ++op) control[F::COUNT * (1u + op) + t] = load_nc(a.coeffs + op);
    } else {
      const F128 w = eval_eq_small(s_bound, bit, t);
      control[t] = w;
#pragma unroll
      for (uint32_t op = 0; op < 3u; ++op) {
        control[F::COUNT * (1u + op) + t] = f128_mul(load_nc(a.coeffs + op), w);
      }
    }
  }
  __syncthreads();

  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  const unsigned through = lane == 31u ? kFullWarp : (2u << lane) - 1u;
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1ull;

  F128 values[kVals];
#pragma unroll
  for (int k = 0; k < kVals; ++k) values[k] = {0, 0};

  if (chunk < a.chunks) {
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      running[warp][lane + 32u * slot] = {0, 0};
#pragma unroll
      for (uint32_t op = 0; op < 3u; ++op) lanes[warp][op][lane + 32u * slot] = 0u;
    }
    __syncwarp();
    const uint64_t start = chunk * a.chunk_len;
    const bool common = (start >> a.lo_bits) == ((start + a.chunk_len - 1ull) >> a.lo_bits);

    for (uint64_t offset = 0; offset < a.chunk_len; offset += 32u) {
      const uint64_t left = a.chunk_len - offset;
      const uint32_t count = left < 32u ? uint32_t(left) : 32u;
      uint32_t packed = 0u;
      F128 v[3] = {{0, 0}, {0, 0}, {0, 0}};
      F128 write = {0, 0};
      if (lane < count) {
        const uint64_t cycle = start + offset + lane;
        packed = __ldg(a.operands + cycle);
        const F128 e = common ? load_nc(a.eq + (cycle & lo_mask))
                              : f128_mul(load_nc(a.eq + (cycle & lo_mask)),
                                         load_nc(a.eq + a.hi_offset + (cycle >> a.lo_bits)));
#pragma unroll
        for (uint32_t op = 0; op < 3u; ++op) {
          v[op] = f128_mul(e, control[F::COUNT * (1u + op) + (reg_of<BITS>(packed, op) & mask)]);
        }
        if (reg_writes(packed)) {
          const F128 inc_v = load_nc(a.inc + cycle);
          write = bit ? f128_mul(control[reg_of<BITS>(packed, 2u) & mask], inc_v) : inc_v;
        }
      }
      const uint32_t column = reg_of<BITS>(packed, 2u) >> bit;
      const bool writing = lane < count && reg_writes(packed);
      F128 prefix[3];
      unsigned peers[3];
#pragma unroll
      for (uint32_t op = 0; op < 3u; ++op) {
        const uint32_t row = reg_of<BITS>(packed, op) >> bit;
        peers[op] = __match_any_sync(kFullWarp, row);
        prefix[op] = peer_prefix(v[op], peers[op]);
        if (lane == 31u - __clz(peers[op])) lanes[warp][op][row] = peers[op];
      }
      __syncwarp();
      if (__any_sync(kFullWarp, writing)) {
        constexpr uint32_t kDirs = PACKED ? 4u : 2u;
#pragma unroll
        for (uint32_t d = 0; d < kDirs; ++d) {
          const uint32_t row = column ^ d;
          F128 query = running[warp][row];
#pragma unroll
          for (uint32_t op = 0; op < 3u; ++op) {
            const unsigned marked = lanes[warp][op][row] & through;
            const F128 tail = shuffle_from(prefix[op], marked ? 31u - __clz(marked) : lane);
            if (marked) query = f128_add(query, tail);
          }
          if (writing) {
            const F128 term = f128_mul(query, write);
            if constexpr (PACKED) {
              route_packed(values, d, column & 3u, term);
            } else {
              if (d != 0u) {
                values[1] = f128_add(values[1], term);
              } else {
                values[2] = f128_add(values[2], term);
                if ((column & 1u) == 0u) values[0] = f128_add(values[0], term);
              }
            }
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (uint32_t op = 0; op < 3u; ++op) {
        const uint32_t row = reg_of<BITS>(packed, op) >> bit;
        if (lane == 31u - __clz(peers[op])) {
          running[warp][row] = f128_add(running[warp][row], prefix[op]);
          lanes[warp][op][row] = 0u;
        }
        __syncwarp();
      }
    }
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32u * slot;
      const uint32_t own = k >> bit;
      const F128 cp = load_nc(a.checkpoints + (chunk + 1ull) * F::COUNT + k);
      const F128 end = bit ? f128_mul(control[k & mask], cp) : cp;
      if constexpr (PACKED) {
#pragma unroll
        for (uint32_t d = 0; d < 4u; ++d) {
          route_packed(values, d, own & 3u, f128_mul(running[warp][own ^ d], end));
        }
      } else {
        const F128 same = f128_mul(running[warp][own], end);
        if ((own & 1u) == 0u) values[0] = f128_add(values[0], same);
        values[2] = f128_add(values[2], same);
        values[1] = f128_add(values[1], f128_mul(running[warp][own ^ 1u], end));
      }
    }
    if (common) {
      const F128 high = load_nc(a.eq + a.hi_offset + (start >> a.lo_bits));
#pragma unroll
      for (int k = 0; k < kVals; ++k) values[k] = f128_mul(values[k], high);
    }
  }
  if (grid_xor_cta<kVals>(values, a.sink.partials, &a.sink.state->arrival_counter)) {
    finish_round_sink<kVals>(a.sink, values);
  }
}

struct RegDecodeArgs {
  const uint32_t* operands;
  const F128* inc;
  const F128* checkpoints;
  const F128* coeffs;
  const F128* eq;
  F128* out[2];
  uint64_t chunks;
  uint64_t chunk_len;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t cycle_round;
  uint32_t bits;
  uint32_t challenge_slot;
  uint32_t address_slots[kMaxRegBits];
  RoundSink sink;
};
static_assert(sizeof(RegDecodeArgs) == 216);

template <uint32_t BITS>
__device__ __forceinline__ void reg_decode_step_32(
    const RegDecodeArgs& a, const F128* weights, const F128 (&selectors)[3][RegFile<BITS>::COUNT],
    uint64_t base_cycle, uint32_t lane, F128& base, F128& s, F128& v) {
  const uint64_t cycle = base_cycle + lane;
  const uint32_t packed = __ldg(a.operands + cycle);
  s = f128_add(selectors[0][reg_of<BITS>(packed, 0u)],
               f128_add(selectors[1][reg_of<BITS>(packed, 1u)],
                        selectors[2][reg_of<BITS>(packed, 2u)]));
  F128 d = {0, 0};
  if (reg_writes(packed)) d = f128_mul(weights[reg_of<BITS>(packed, 2u)], load_nc(a.inc + cycle));
  F128 scan = d;
#pragma unroll
  for (unsigned o = 1u; o < 32u; o <<= 1) {
    const F128 up = shuffle_up(scan, o);
    if (lane >= o) scan = f128_add(scan, up);
  }
  v = f128_add(base, f128_add(scan, d));
  base = f128_add(base, shuffle_from(scan, 31u));
}

template <uint32_t BITS, uint32_t CYCLE, bool AT_ONE>
__global__ void __launch_bounds__(kBlockThreads, 2) bje_reg_decode_kernel(RegDecodeArgs a) {
  using F = RegFile<BITS>;
  constexpr int kAccs = AT_ONE ? 3 : 2;
  __shared__ F128 s_addr[kMaxRegBits];
  __shared__ F128 weights[F::COUNT];
  __shared__ F128 selectors[3][F::COUNT];

  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
  if (t < BITS) s_addr[t] = load_nc(a.sink.data + a.address_slots[t]);
  __syncthreads();
  if (t < F::COUNT) {
    const F128 w = eval_eq_small(s_addr, BITS, t);
    weights[t] = w;
#pragma unroll
    for (uint32_t op = 0; op < 3u; ++op) {
      selectors[op][t] = f128_mul(load_nc(a.coeffs + op), w);
    }
  }
  __syncthreads();

  const FieldOps ops{};
  const uint64_t chunk = uint64_t(blockIdx.x) * kWarps + warp;
  F128 values[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) values[k] = {0, 0};

  if (chunk < a.chunks) {
    F128Accumulator acc[kAccs];
    const uint64_t start = chunk * a.chunk_len;
    F128 base = {0, 0};
#pragma unroll
    for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
      const uint32_t k = lane + 32u * slot;
      base = f128_add(base, f128_mul(weights[k], load_nc(a.checkpoints + chunk * F::COUNT + k)));
    }
    base = warp_xor(base);
    const F128 r = CYCLE ? load_nc(a.sink.data + a.challenge_slot) : F128{0, 0};
    const uint64_t first_pair = start >> (CYCLE + 1u);
    const uint64_t last_pair = (start + a.chunk_len - 1ull) >> (CYCLE + 1u);
    const uint64_t hi_first = first_pair >> a.lo_bits;
    const bool common = hi_first == (last_pair >> a.lo_bits);
    const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1ull;
    const uint64_t pair_offset = ((lane & 1u) ? 16u : 0u) + (lane >> 1);
    const bool fast = common && (CYCLE == 0u ? ((a.chunk_len & 63u) == 0u && a.out[0] == nullptr)
                                             : ((a.chunk_len & 127u) == 0u));
    auto add_moments = [&](F128 w, F128 sx, F128 sy, F128 vx, F128 vy) {
      const F128 x_p[2] = {sx, sy};
      const F128 y_p[2] = {vx, vy};
      F128 m[kAccs];
      if constexpr (AT_ONE) bje_recipe::pair_quad_moments_at_one(ops, x_p, y_p, m);
      else bje_recipe::pair_quad_moments(ops, x_p, y_p, m);
#pragma unroll
      for (int k = 0; k < kAccs; ++k) acc[k].add(w, m[k]);
    };

    if (fast) {
      if constexpr (CYCLE == 0u) {
        for (uint64_t offset = 0; offset < a.chunk_len; offset += 64u) {
          F128 s0, v0, s1, v1;
          reg_decode_step_32<BITS>(a, weights, selectors, start + offset, lane, base, s0, v0);
          reg_decode_step_32<BITS>(a, weights, selectors, start + offset + 32u, lane, base, s1, v1);
          F128 sx, sy, vx, vy;
          pair_32(s0, s1, lane, sx, sy);
          pair_32(v0, v1, lane, vx, vy);
          const uint64_t i = ((start + offset) >> 1) + pair_offset;
          add_moments(load_nc(a.eq + a.lo_offset + (i & lo_mask)), sx, sy, vx, vy);
        }
      } else {
        for (uint64_t offset = 0; offset < a.chunk_len; offset += 128u) {
          F128 s0, v0, s1, v1;
          reg_decode_step_32<BITS>(a, weights, selectors, start + offset, lane, base, s0, v0);
          reg_decode_step_32<BITS>(a, weights, selectors, start + offset + 32u, lane, base, s1, v1);
          const F128 bs0 = bind_pair_32(s0, s1, r, lane);
          const F128 bv0 = bind_pair_32(v0, v1, r, lane);
          const uint64_t out_base = (start + offset) >> 1;
          if (a.out[0] != nullptr) {
            a.out[0][out_base + lane] = bs0;
            a.out[1][out_base + lane] = bv0;
          }
          reg_decode_step_32<BITS>(a, weights, selectors, start + offset + 64u, lane, base, s0, v0);
          reg_decode_step_32<BITS>(a, weights, selectors, start + offset + 96u, lane, base, s1, v1);
          const F128 bs1 = bind_pair_32(s0, s1, r, lane);
          const F128 bv1 = bind_pair_32(v0, v1, r, lane);
          if (a.out[0] != nullptr) {
            a.out[0][out_base + 32u + lane] = bs1;
            a.out[1][out_base + 32u + lane] = bv1;
          }
          F128 sx, sy, vx, vy;
          pair_32(bs0, bs1, lane, sx, sy);
          pair_32(bv0, bv1, lane, vx, vy);
          const uint64_t i = ((start + offset) >> 2) + pair_offset;
          add_moments(load_nc(a.eq + a.lo_offset + (i & lo_mask)), sx, sy, vx, vy);
        }
      }
      const F128 e_hi = load_nc(a.eq + a.hi_offset + hi_first);
#pragma unroll
      for (int k = 0; k < kAccs; ++k) values[k] = f128_mul(acc[k].reduce(), e_hi);
    } else {
      constexpr uint32_t stride_lane = 1u << CYCLE;
      constexpr uint32_t group = 2u << CYCLE;
      for (uint64_t offset = 0; offset < a.chunk_len; offset += 32u) {
        const uint64_t left = a.chunk_len - offset;
        const uint32_t count = left < 32u ? uint32_t(left) : 32u;
        const uint64_t cycle = start + offset + lane;
        F128 s = {0, 0}, d = {0, 0};
        if (lane < count) {
          const uint32_t packed = __ldg(a.operands + cycle);
#pragma unroll
          for (uint32_t op = 0; op < 3u; ++op) s = f128_add(s, selectors[op][reg_of<BITS>(packed, op)]);
          if (reg_writes(packed)) d = f128_mul(weights[reg_of<BITS>(packed, 2u)], load_nc(a.inc + cycle));
        }
        F128 scan = d;
#pragma unroll
        for (unsigned o = 1u; o < 32u; o <<= 1) {
          const F128 up = shuffle_up(scan, o);
          if (lane >= o) scan = f128_add(scan, up);
        }
        F128 v = f128_add(base, f128_add(scan, d));
        base = f128_add(base, shuffle_from(scan, 31u));
        if constexpr (CYCLE == 1u) {
          const F128 s_next = shuffle_from(s, lane < 31u ? lane + 1u : 31u);
          const F128 v_next = shuffle_from(v, lane < 31u ? lane + 1u : 31u);
          s = bind_linear(s, s_next, r);
          v = bind_linear(v, v_next, r);
        }
        const uint32_t hi_lane = lane + stride_lane < 32u ? lane + stride_lane : 31u;
        const F128 s_high = shuffle_from(s, hi_lane);
        const F128 v_high = shuffle_from(v, hi_lane);
        if (lane < count && (lane & (group - 1u)) == 0u) {
          const uint64_t i = cycle >> (CYCLE + 1u);
          const F128 w = split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, i);
          add_moments(w, s, s_high, v, v_high);
          if constexpr (CYCLE == 0u) {
            if (a.out[0] != nullptr) {
              a.out[0][cycle] = s;
              a.out[0][cycle + 1u] = s_high;
              a.out[1][cycle] = v;
              a.out[1][cycle + 1u] = v_high;
            }
          }
        }
        if constexpr (CYCLE == 1u) {
          if (a.out[0] != nullptr) {
            const F128 s_packed = shuffle_from(s, (lane & 15u) << 1);
            const F128 v_packed = shuffle_from(v, (lane & 15u) << 1);
            if (lane < (count >> 1)) {
              const uint64_t out_base = (start + offset) >> 1;
              a.out[0][out_base + lane] = s_packed;
              a.out[1][out_base + lane] = v_packed;
            }
          }
        }
      }
#pragma unroll
      for (int k = 0; k < kAccs; ++k) values[k] = acc[k].reduce();
    }
  }
  if (grid_xor_cta<kAccs>(values, a.sink.partials, &a.sink.state->arrival_counter)) {
    finish_round_sink<kAccs>(a.sink, values);
  }
}

struct RegClaimsArgs {
  const uint32_t* operands;
  const F128* eq;
  const F128* val_pair;
  const Command* ops;
  F128* data;
  BatchState* state;
  F128* partials;
  uint64_t cycles;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t bits;
  uint32_t out_slot;
  uint32_t out_len;
  uint32_t final_challenge_slot;
  uint32_t op_begin;
  uint32_t op_end;
  uint32_t blocks;
  uint32_t address_slots[kMaxRegBits];
};
static_assert(sizeof(RegClaimsArgs) == 128);

template <uint32_t BITS>
__global__ void __launch_bounds__(kBlockThreads, 2) bje_reg_claims_kernel(RegClaimsArgs a) {
  using F = RegFile<BITS>;
  __shared__ F128 s_addr[kMaxRegBits];
  __shared__ F128 weights[F::COUNT];
  __shared__ F128 hist[kWarps][3][F::COUNT];

  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
  if (t < BITS) s_addr[t] = load_nc(a.data + a.address_slots[t]);
  __syncthreads();
  if (t < F::COUNT) weights[t] = eval_eq_small(s_addr, BITS, t);
  __syncthreads();

  F128 values[3] = {{0, 0}, {0, 0}, {0, 0}};
  const uint64_t lo_size = uint64_t(1) << a.lo_bits;
  if (a.lo_bits >= 5u && (a.cycles & (lo_size - 1ull)) == 0ull) {
    const uint64_t hi_tiles = a.cycles >> a.lo_bits;
    for (uint64_t h = blockIdx.x; h < hi_tiles; h += gridDim.x) {
#pragma unroll
      for (uint32_t slot = 0; slot < F::SLOTS; ++slot) {
        const uint32_t r = lane + 32u * slot;
#pragma unroll
        for (uint32_t op = 0; op < 3u; ++op) hist[warp][op][r] = {0, 0};
      }
      __syncwarp();
      const uint64_t base = h << a.lo_bits;
      for (uint64_t lo = t; lo < lo_size; lo += kBlockThreads) {
        const uint32_t packed = __ldg(a.operands + base + lo);
        const F128 e_lo = load_nc(a.eq + lo);
#pragma unroll
        for (uint32_t op = 0; op < 3u; ++op) {
          const uint32_t r = reg_of<BITS>(packed, op);
          const unsigned peers = __match_any_sync(kFullWarp, r);
          const F128 sum = peer_xor(e_lo, peers);
          if (lane == unsigned(__ffs(peers)) - 1u) {
            hist[warp][op][r] = f128_add(hist[warp][op][r], sum);
          }
        }
      }
      __syncthreads();
      if (t < F::COUNT) {
        const F128 w = f128_mul(weights[t], load_nc(a.eq + a.hi_offset + h));
#pragma unroll
        for (uint32_t op = 0; op < 3u; ++op) {
          F128 hval = {0, 0};
#pragma unroll
          for (uint32_t ww = 0; ww < kWarps; ++ww) hval = f128_add(hval, hist[ww][op][t]);
          if ((hval.lo | hval.hi) != 0ull) values[op] = f128_add(values[op], f128_mul(w, hval));
        }
      }
      __syncthreads();
    }
  } else {
    const uint64_t mask = lo_size - 1ull;
    F128Accumulator acc[3];
    const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + t;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t j = gtid; j < a.cycles; j += stride) {
      const uint32_t packed = __ldg(a.operands + j);
      const F128 w = f128_mul(load_nc(a.eq + (j & mask)),
                              load_nc(a.eq + a.hi_offset + (j >> a.lo_bits)));
#pragma unroll
      for (uint32_t op = 0; op < 3u; ++op) acc[op].add(w, weights[reg_of<BITS>(packed, op)]);
    }
#pragma unroll
    for (uint32_t op = 0; op < 3u; ++op) values[op] = acc[op].reduce();
  }

  if (grid_xor_cta<3>(values, a.partials, &a.state->arrival_counter)) {
    if (t == 0u && a.out_slot != kAbsent) {
      F128 claims[4] = {values[0], values[1], values[2], {0, 0}};
      if (a.val_pair != nullptr && a.final_challenge_slot != kAbsent) {
        const F128 r = load_nc(a.data + a.final_challenge_slot);
        claims[3] = bind_linear(load_nc(a.val_pair), load_nc(a.val_pair + 1), r);
      }
      for (uint32_t k = 0; k < a.out_len && k < 4u; ++k) a.data[a.out_slot + k] = claims[k];
    }
    __syncthreads();
    if (a.op_begin < a.op_end) {
      BatchState& st = *a.state;
      if (!st.sponge_initialized) {
        init_sponge_from_data(st.sponge, a.data);
        if (t == 0u) st.sponge_initialized = 1u;
        __syncthreads();
      }
      for (uint32_t i = a.op_begin; i < a.op_end; ++i) {
        if (__syncthreads_or(t == 0u && a.data[0].lo != 0)) return;
        execute_op(a.ops[i], i, a.data, st.sponge, st.wire, 0u);
      }
    }
  }
}

// --- 2. RAM Output Check: decode rounds 0..1 and terminal I/O sum ---

struct RamOutputDecodeArgs {
  const F128* words;
  const F128* io;
  const F128* lift;
  const F128* eq;
  F128* out[2];
  uint64_t start;
  uint64_t end;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint64_t pairs;
  uint32_t lo_bits;
  uint32_t bind_round;
  uint32_t challenge_slot;
  uint32_t write_out;
  RoundSink sink;
};
static_assert(sizeof(RamOutputDecodeArgs) == 192);

__device__ __forceinline__ void eval_output_pair(const RamOutputDecodeArgs& a, const F128* sw,
                                                 uint64_t pair_idx, F128 (&x)[2], F128 (&y)[2]) {
  const F128 w = load_nc(a.words + pair_idx);
  const uint64_t k0 = 2ull * pair_idx;
  const uint64_t k1 = k0 + 1ull;
  const bool in0 = k0 >= a.start && k0 < a.end;
  const bool in1 = k1 >= a.start && k1 < a.end;
  const uint64_t io0 = in0 ? packed_word_at(a.io, k0 - a.start) : 0ull;
  const uint64_t io1 = in1 ? packed_word_at(a.io, k1 - a.start) : 0ull;
  x[0] = {in0 ? 1ull : 0ull, 0ull};
  x[1] = lift_u64(sw, w.lo ^ io0);
  y[0] = {in1 ? 1ull : 0ull, 0ull};
  y[1] = lift_u64(sw, w.hi ^ io1);
}

template <bool BIND, bool AT_ONE>
__global__ void __launch_bounds__(kBlockThreads, 2)
    bje_ram_output_decode_kernel(RamOutputDecodeArgs a) {
  constexpr int kAccs = AT_ONE ? 3 : 2;
  __shared__ F128 sw[64];
  if (threadIdx.x < 64u) sw[threadIdx.x] = load_nc(a.lift + threadIdx.x);
  __syncthreads();

  const FieldOps ops{};
  const F128 r = BIND ? load_nc(a.sink.data + a.challenge_slot) : F128{0, 0};
  const bool write_out = (a.write_out != 0u) && (a.out[0] != nullptr);
  F128Accumulator acc[kAccs];

  const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = gtid; i < a.pairs; i += stride) {
    F128 x[2], y[2];
    if constexpr (!BIND) {
      eval_output_pair(a, sw, i, x, y);
    } else {
      F128 u[2], v[2];
      eval_output_pair(a, sw, 2ull * i, x, y);
      eval_output_pair(a, sw, 2ull * i + 1ull, u, v);
#pragma unroll
      for (int col = 0; col < 2; ++col) {
        x[col] = bind_linear(x[col], y[col], r);
        y[col] = bind_linear(u[col], v[col], r);
      }
    }
    if (write_out) {
#pragma unroll
      for (int col = 0; col < 2; ++col) {
        a.out[col][2ull * i] = x[col];
        a.out[col][2ull * i + 1ull] = y[col];
      }
    }
    const F128 w = split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, i);
    F128 m[kAccs];
    if constexpr (!BIND) {
      const bool in0 = x[0].lo != 0ull;
      const bool in1 = y[0].lo != 0ull;
      m[0] = in0 ? x[1] : F128{0, 0};
      m[1] = (in0 != in1) ? f128_add(x[1], y[1]) : F128{0, 0};
      if constexpr (AT_ONE) m[2] = in1 ? y[1] : F128{0, 0};
    } else {
      const F128 x_p[2] = {x[0], y[0]};
      const F128 y_p[2] = {x[1], y[1]};
      if constexpr (AT_ONE) bje_recipe::pair_quad_moments_at_one(ops, x_p, y_p, m);
      else bje_recipe::pair_quad_moments(ops, x_p, y_p, m);
    }
#pragma unroll
    for (int k = 0; k < kAccs; ++k) acc[k].add(w, m[k]);
  }
  F128 sums[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) sums[k] = acc[k].reduce();
  if (grid_xor_cta<kAccs>(sums, a.sink.partials, &a.sink.state->arrival_counter)) {
    finish_round_sink<kAccs>(a.sink, sums);
  }
}

struct RamOutputIoArgs {
  const F128* io;
  const F128* lift;
  const F128* eq;
  F128* partials;
  BatchState* state;
  uint64_t count;
  uint64_t start;
  uint32_t lo_bits;
  uint32_t point_bits;
  uint32_t member_idx;
  uint32_t blocks;
};
static_assert(sizeof(RamOutputIoArgs) == 72);

__global__ void __launch_bounds__(kBlockThreads, 4) bje_ram_output_io_kernel(RamOutputIoArgs a) {
  __shared__ F128 sw[64];
  if (threadIdx.x < 64u) sw[threadIdx.x] = load_nc(a.lift + threadIdx.x);
  __syncthreads();

  F128Accumulator acc;
  const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = gtid; i < a.count; i += stride) {
    const uint64_t word = packed_word_at(a.io, i);
    if (word != 0ull) {
      const F128 w = ram_point_weight(a.eq, a.lo_bits, a.point_bits, a.start + i);
      acc.add(w, lift_u64(sw, word));
    }
  }
  F128 v[1] = {acc.reduce()};
  if (grid_xor_cta<1>(v, a.partials, &a.state->arrival_counter)) {
    if (threadIdx.x == 0u) a.state->members[a.member_idx].base_val = v[0];
  }
}

// --- 3. RAM Read Checking: zero-atomic address sort/checkpoints/scan + cycle decode ---

__device__ __forceinline__ uint64_t pack_ram_record(uint32_t payload, uint64_t addr, bool is_init,
                                                    bool is_store) {
  return uint64_t(payload) | ((addr & kRamRecAddrMask) << 32u) |
         (is_init ? kRamRecInitBit : 0ull) | (is_store ? kRamStoreBit : 0ull);
}

__device__ __forceinline__ uint32_t ram_rec_payload(uint64_t rec) { return uint32_t(rec); }
__device__ __forceinline__ uint64_t ram_rec_addr(uint64_t rec) {
  return (rec >> 32u) & kRamRecAddrMask;
}
__device__ __forceinline__ bool ram_rec_is_init(uint64_t rec) {
  return (rec & kRamRecInitBit) != 0ull;
}
__device__ __forceinline__ bool ram_rec_is_store(uint64_t rec) {
  return (rec & kRamStoreBit) != 0ull;
}

struct RamAddrInitArgs {
  const F128* initial;
  const F128* trace_words;
  uint64_t* records;
  uint64_t initial_count;
  uint64_t cycles;
  uint32_t address_bits;
  uint32_t blocks;
};
static_assert(sizeof(RamAddrInitArgs) == 48);

__global__ void __launch_bounds__(kBlockThreads, 4) bje_ram_addr_init_kernel(RamAddrInitArgs a) {
  const uint64_t total = a.initial_count + a.cycles;
  const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = gtid; i < total; i += stride) {
    if (i < a.initial_count) {
      const F128 pair = load_nc(a.initial + i);
      if (a.address_bits < 64u && (pair.lo >> a.address_bits) != 0ull) __trap();
      a.records[i] = pack_ram_record(uint32_t(i), pair.lo, true, false);
    } else {
      const uint64_t c = i - a.initial_count;
      const uint64_t raw = packed_word_at(a.trace_words, c);
      const uint64_t addr = raw & ~kRamStoreBit;
      if (a.address_bits < 64u && (addr >> a.address_bits) != 0ull) __trap();
      a.records[i] = pack_ram_record(uint32_t(c), addr, false, (raw & kRamStoreBit) != 0ull);
    }
  }
}

struct RamAddrRadixArgs {
  const uint64_t* src;
  uint64_t* dst;
  uint64_t* counts;
  uint64_t count;
  uint64_t block_chunk;
  uint32_t shift;
  uint32_t blocks;
};
static_assert(sizeof(RamAddrRadixArgs) == 48);

__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_ram_radix_count_kernel(RamAddrRadixArgs a) {
  __shared__ uint32_t hist[kWarps][256];
  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) hist[w][t] = 0u;
  __syncthreads();

  const uint64_t start = uint64_t(blockIdx.x) * a.block_chunk;
  const uint64_t end = (start + a.block_chunk) < a.count ? (start + a.block_chunk) : a.count;
  for (uint64_t base = start; base < end; base += kBlockThreads) {
    const uint64_t idx = base + t;
    const bool active = idx < end;
    const uint32_t bkt = active ? uint32_t((ram_rec_addr(ldg_u64(a.src + idx)) >> a.shift) & 255u)
                                : 256u;
    const unsigned peers = __match_any_sync(kFullWarp, bkt);
    if (active && lane == unsigned(__ffs(peers)) - 1u) {
      hist[warp][bkt] += unsigned(__popc(peers));
    }
  }
  __syncthreads();
  uint64_t total = 0ull;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) total += hist[w][t];
  a.counts[uint64_t(t) * a.blocks + blockIdx.x] = total;
}

__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_ram_radix_prefix_kernel(uint64_t* counts, uint64_t total_entries) {
  __shared__ uint64_t warp_totals[kWarps];
  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
  uint64_t running = 0ull;
  for (uint64_t base = 0; base < total_entries; base += kBlockThreads) {
    const uint64_t idx = base + t;
    const uint64_t val = idx < total_entries ? counts[idx] : 0ull;
    uint64_t inc = val;
#pragma unroll
    for (unsigned o = 1u; o < 32u; o <<= 1) {
      const uint64_t up = __shfl_up_sync(kFullWarp, inc, o);
      if (lane >= o) inc += up;
    }
    if (lane == 31u) warp_totals[warp] = inc;
    __syncthreads();
    uint64_t prefix = running + (inc - val);
    uint64_t tile_sum = 0ull;
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) {
      if (w < warp) prefix += warp_totals[w];
      tile_sum += warp_totals[w];
    }
    if (idx < total_entries) counts[idx] = prefix;
    running += tile_sum;
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_ram_radix_scatter_kernel(RamAddrRadixArgs a) {
  __shared__ uint64_t offsets[256];
  __shared__ uint16_t warp_cnt[kWarps][256];
  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
  offsets[t] = a.counts[uint64_t(t) * a.blocks + blockIdx.x];
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) warp_cnt[w][t] = 0u;
  __syncthreads();

  const unsigned below_mask = (1u << lane) - 1u;
  const uint64_t start = uint64_t(blockIdx.x) * a.block_chunk;
  const uint64_t end = (start + a.block_chunk) < a.count ? (start + a.block_chunk) : a.count;
  for (uint64_t base = start; base < end; base += kBlockThreads) {
    const uint64_t idx = base + t;
    const bool active = idx < end;
    const uint64_t rec = active ? ldg_u64(a.src + idx) : 0ull;
    const uint32_t bkt = active ? uint32_t((ram_rec_addr(rec) >> a.shift) & 255u) : 256u;
    const unsigned peers = __match_any_sync(kFullWarp, bkt);
    const unsigned rank_in_warp = unsigned(__popc(peers & below_mask));
    if (active && lane == unsigned(__ffs(peers)) - 1u) {
      warp_cnt[warp][bkt] = uint16_t(__popc(peers));
    }
    __syncthreads();
    if (active) {
      uint32_t warp_off = 0u;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) {
        if (w < warp) warp_off += warp_cnt[w][bkt];
      }
      a.dst[offsets[bkt] + warp_off + rank_in_warp] = rec;
    }
    __syncthreads();
    uint32_t tile_tot = 0u;
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) {
      tile_tot += warp_cnt[w][t];
      warp_cnt[w][t] = 0u;
    }
    offsets[t] += tile_tot;
    __syncthreads();
  }
}

struct RamAddrCheckpointsArgs {
  const uint64_t* records;
  const F128* initial;
  const F128* lift;
  const F128* inc;
  const F128* addr_eq;
  F128* checkpoints;
  F128* slice_meta;
  uint64_t count;
  uint64_t slice_len;
  uint64_t slices;
  uint32_t phase_start;
  uint32_t phase_end;
  uint32_t addr_eq_lo;
  uint32_t phase_stride;
};
static_assert(sizeof(RamAddrCheckpointsArgs) == 96);

__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_ram_addr_slice_deltas_kernel(RamAddrCheckpointsArgs a) {
  __shared__ F128 sw[64];
  __shared__ F128 deltas[kWarps][kMaxRamPhaseWidth];
  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
  if (t < 64u) sw[t] = load_nc(a.lift + t);
  __syncthreads();

  const uint32_t width = 1u << (a.phase_end - a.phase_start);
  const uint32_t slot_mask = width - 1u;
  const uint64_t low_mask = a.phase_start ? ((uint64_t(1) << a.phase_start) - 1ull) : 0ull;
  const uint64_t eq_hi_off = uint64_t(1) << a.addr_eq_lo;

  for (uint64_t s = blockIdx.x; s < a.slices; s += gridDim.x) {
    if (lane < width) deltas[warp][lane] = {0, 0};
    if (lane + 32u < width) deltas[warp][lane + 32u] = {0, 0};
    __syncthreads();

    const uint64_t start = s * a.slice_len;
    const uint64_t end = (start + a.slice_len) < a.count ? (start + a.slice_len) : a.count;
    const uint64_t first_key = ram_rec_addr(ldg_u64(a.records + start)) >> a.phase_end;
    const uint64_t last_key = ram_rec_addr(ldg_u64(a.records + end - 1ull)) >> a.phase_end;
    if (t == 0u) a.slice_meta[s] = {first_key, last_key};

    for (uint64_t base = start; base < end; base += kBlockThreads) {
      const uint64_t idx = base + t;
      const bool in_range = idx < end;
      uint32_t key_slot = kMaxRamPhaseWidth;
      F128 val = {0, 0};
      if (in_range) {
        const uint64_t rec = ldg_u64(a.records + idx);
        const uint64_t addr = ram_rec_addr(rec);
        if ((addr >> a.phase_end) == last_key) {
          const bool is_init = ram_rec_is_init(rec);
          const bool is_store = ram_rec_is_store(rec);
          if (is_init || is_store) {
            key_slot = uint32_t((addr >> a.phase_start) & slot_mask);
            const uint32_t payload = ram_rec_payload(rec);
            const F128 raw_v =
                is_init ? lift_u64(sw, load_nc(a.initial + payload).hi) : load_nc(a.inc + payload);
            val = a.phase_start
                      ? f128_mul(split_weight(a.addr_eq, 0ull, eq_hi_off, a.addr_eq_lo,
                                              addr & low_mask),
                                 raw_v)
                      : raw_v;
          }
        }
      }
      const unsigned peers = __match_any_sync(kFullWarp, key_slot);
      const F128 sum = peer_xor(val, peers);
      if (key_slot < kMaxRamPhaseWidth && lane == unsigned(__ffs(peers)) - 1u) {
        deltas[warp][key_slot] = f128_add(deltas[warp][key_slot], sum);
      }
    }
    __syncthreads();
    if (t < width) {
      F128 acc = {0, 0};
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) acc = f128_add(acc, deltas[w][t]);
      a.checkpoints[s * a.phase_stride + t] = acc;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_ram_addr_slice_prefix_kernel(F128* checkpoints, const F128* slice_meta, uint64_t slices,
                                     uint32_t phase_stride) {
  __shared__ F128 warp_val[kWarps];
  __shared__ uint8_t warp_link[kWarps];
  const uint32_t slot = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;

  F128 prev_tile_out = {0, 0};
  for (uint64_t base = 0; base < slices; base += kBlockThreads) {
    const uint64_t s = base + t;
    const bool active = s < slices;
    const F128 meta = active ? load_nc(slice_meta + s) : F128{0, 0};
    const uint64_t fk = meta.lo;
    const uint64_t lk = meta.hi;
    const uint64_t prev_lk =
        active ? (s == 0ull ? UINT64_MAX : load_nc(slice_meta + s - 1ull).hi) : UINT64_MAX;
    const bool matches_prev = active && (s > 0ull) && (fk == prev_lk);
    const bool same_key = active && (fk == lk);
    uint8_t link = (matches_prev && same_key) ? 1u : 0u;
    F128 val = active ? checkpoints[s * phase_stride + slot] : F128{0, 0};

    // Inclusive segmented scan inside each warp: (link_L, val_L) o (link_R, val_R).
#pragma unroll
    for (unsigned o = 1u; o < 32u; o <<= 1) {
      const F128 up_v = shuffle_up(val, o);
      const unsigned up_l = __shfl_up_sync(kFullWarp, unsigned(link), o);
      if (lane >= o) {
        if (link) val = f128_add(val, up_v);
        link = uint8_t(link & up_l);
      }
    }
    if (lane == 31u) {
      warp_val[warp] = val;
      warp_link[warp] = link;
    }
    __syncthreads();

    // Propagate previous warps in CTA, plus previous tile carry.
    F128 carry_before_warp = prev_tile_out;
    for (uint32_t w = 0; w < warp; ++w) {
      carry_before_warp = warp_link[w] ? f128_add(carry_before_warp, warp_val[w]) : warp_val[w];
    }
    const F128 out_val = link ? f128_add(carry_before_warp, val) : val;

    // `carry_in[s]` needs `out_val[s - 1]` when `matches_prev`.
    __shared__ F128 tile_out[kBlockThreads];
    tile_out[t] = out_val;
    __syncthreads();
    if (active) {
      F128 carry_in = {0, 0};
      if (matches_prev) {
        carry_in = (t > 0u) ? tile_out[t - 1u] : prev_tile_out;
      }
      checkpoints[s * phase_stride + slot] = carry_in;
    }
    const uint32_t last_in_tile =
        (base + kBlockThreads <= slices) ? (kBlockThreads - 1u) : uint32_t(slices - base - 1ull);
    prev_tile_out = tile_out[last_in_tile];
    __syncthreads();
  }
}

struct RamAddrFoldArgs {
  F128* checkpoints;
  const F128* data;
  uint64_t slices;
  uint32_t cur_width;
  uint32_t phase_stride;
  uint32_t r0_slot;
  uint32_t r1_slot;
  uint32_t steps;  // 1 or 2
};
static_assert(sizeof(RamAddrFoldArgs) == 48);

__global__ void __launch_bounds__(kBlockThreads, 4) bje_ram_addr_fold_kernel(RamAddrFoldArgs a) {
  const F128 r0 = load_nc(a.data + a.r0_slot);
  const F128 r1 = a.steps == 2u ? load_nc(a.data + a.r1_slot) : F128{0, 0};
  const uint32_t new_width = a.cur_width >> a.steps;
  const uint32_t t = threadIdx.x;
  for (uint64_t s = blockIdx.x; s < a.slices; s += gridDim.x) {
    F128* cp = a.checkpoints + s * a.phase_stride;
    F128 res = {0, 0};
    if (t < new_width) {
      if (a.steps == 2u) {
        const F128 c0 = bind_linear(cp[4u * t], cp[4u * t + 1u], r0);
        const F128 c1 = bind_linear(cp[4u * t + 2u], cp[4u * t + 3u], r0);
        res = bind_linear(c0, c1, r1);
      } else {
        res = bind_linear(cp[2u * t], cp[2u * t + 1u], r0);
      }
    }
    __syncthreads();
    if (t < new_width) cp[t] = res;
    __syncthreads();
  }
}

struct RamAddrScanArgs {
  const uint64_t* records;
  const F128* initial;
  const F128* lift;
  const F128* inc;
  const F128* cycle_eq;
  const F128* addr_eq;
  const F128* checkpoints;
  const F128* ranges;
  const F128* gamma;
  uint64_t count;
  uint64_t slice_len;
  uint64_t slices;
  uint64_t cycle_eq_hi;
  uint32_t cycle_eq_lo;
  uint32_t addr_eq_lo;
  uint32_t bit;
  uint32_t phase_end;
  uint32_t phase_stride;
  uint32_t packed_mode;
  uint32_t range_count;
  uint32_t reserved;
  uint32_t bound_slots[kMaxPointBits];
  RoundSink sink;
};
static_assert(sizeof(RamAddrScanArgs) == 352);

template <bool PACKED, bool HAS_PROT>
__global__ void __launch_bounds__(kBlockThreads, (PACKED && HAS_PROT) ? 1 : 2)
    bje_ram_addr_scan_kernel(RamAddrScanArgs a) {
  constexpr int kVals = PACKED ? 9 : 3;
  constexpr uint32_t kCorners = PACKED ? 4u : 2u;
  __shared__ F128 sw[64];
  __shared__ F128 running[kWarps][kMaxRamPhaseWidth];
  __shared__ F128 masked[HAS_PROT ? kWarps : 1][HAS_PROT ? kMaxRamPhaseWidth : 1];
  __shared__ unsigned lanes_mask[kWarps][kMaxRamPhaseWidth];
  __shared__ uint64_t prot_hi[HAS_PROT ? 2u * kMaxProtRanges : 1];
  __shared__ F128 prot_eq[HAS_PROT ? 2u * kMaxProtRanges : 1];
  __shared__ F128 s_gamma;
  __shared__ F128 s_bound[kMaxPointBits];

  const uint32_t t = threadIdx.x;
  const uint32_t warp = t >> 5;
  const uint32_t lane = t & 31u;
  if (t < 64u) sw[t] = load_nc(a.lift + t);
  if constexpr (HAS_PROT) {
    if (t < a.bit) s_bound[t] = load_nc(a.sink.data + a.bound_slots[t]);
    if (t == 0u) s_gamma = load_nc(a.gamma);
  }
  __syncthreads();
  if constexpr (HAS_PROT) {
    if (t < 2u * a.range_count) {
      const F128 rg = load_nc(a.ranges + (t >> 1));
      const uint64_t boundary = (t & 1u) ? rg.hi : rg.lo;
      const uint64_t low_part = a.bit ? (boundary & ((uint64_t(1) << a.bit) - 1ull)) : 0ull;
      prot_hi[t] = boundary >> a.bit;
      prot_eq[t] = a.bit ? f128_mul(s_gamma, less_than_point(s_bound, a.bit, low_part))
                         : F128{0, 0};
    }
    __syncthreads();
  }

  const uint32_t rem_bits = a.phase_end - a.bit;
  const uint32_t cur_width = 1u << rem_bits;
  const uint32_t slot_mask = cur_width - 1u;
  const uint64_t low_mask = a.bit ? ((uint64_t(1) << a.bit) - 1ull) : 0ull;
  const uint64_t addr_eq_hi = uint64_t(1) << a.addr_eq_lo;
  const uint64_t cyc_lo_mask = (uint64_t(1) << a.cycle_eq_lo) - 1ull;
  const unsigned strictly_below = (1u << lane) - 1u;

  F128 values[kVals];
#pragma unroll
  for (int k = 0; k < kVals; ++k) values[k] = {0, 0};

  auto flush_masked = [&](uint64_t group_key) {
    if constexpr (HAS_PROT) {
      for (uint32_t slot = lane; slot < cur_width; slot += 32u) {
        const F128 ch = masked[warp][slot];
        if ((ch.lo | ch.hi) != 0ull) {
          const uint32_t own = slot & (kCorners - 1u);
          const uint64_t base = (group_key << rem_bits) + (slot - own);
#pragma unroll 1
          for (uint32_t d = 0; d < kCorners; ++d) {
            const uint64_t key = base + (own ^ d);
            F128 mask = {0, 0};
            for (uint32_t b = 0; b < 2u * a.range_count; ++b) {
              if (key < prot_hi[b]) mask = f128_add(mask, s_gamma);
              else if (key == prot_hi[b]) mask = f128_add(mask, prot_eq[b]);
            }
            const F128 term = f128_mul(ch, mask);
            if constexpr (PACKED) {
              route_packed(values, d, own, term);
            } else {
              if (d != 0u) {
                values[1] = f128_add(values[1], term);
              } else {
                values[2] = f128_add(values[2], term);
                if (own == 0u) values[0] = f128_add(values[0], term);
              }
            }
          }
          masked[warp][slot] = {0, 0};
        }
      }
      __syncwarp();
    }
  };

  const uint64_t warp_stride = uint64_t(gridDim.x) * kWarps;
  for (uint64_t s = uint64_t(blockIdx.x) * kWarps + warp; s < a.slices; s += warp_stride) {
    const uint64_t start = s * a.slice_len;
    const uint64_t end = (start + a.slice_len) < a.count ? (start + a.slice_len) : a.count;
    if (start >= end) continue;

    for (uint32_t slot = lane; slot < cur_width; slot += 32u) {
      running[warp][slot] = load_nc(a.checkpoints + s * a.phase_stride + slot);
      lanes_mask[warp][slot] = 0u;
      if constexpr (HAS_PROT) masked[warp][slot] = {0, 0};
    }
    __syncwarp();

    uint64_t cur_key = ram_rec_addr(ldg_u64(a.records + start)) >> a.phase_end;
    for (uint64_t offset = start; offset < end; offset += 32u) {
      const uint32_t count = (end - offset) < 32u ? uint32_t(end - offset) : 32u;
      const bool in_step = lane < count;
      const uint64_t rec = in_step ? ldg_u64(a.records + offset + lane) : 0ull;
      const uint64_t addr = in_step ? ram_rec_addr(rec) : 0ull;
      const uint64_t my_key = in_step ? (addr >> a.phase_end) : cur_key;
      const uint32_t my_slot = in_step ? uint32_t((addr >> a.bit) & slot_mask) : 0u;
      const bool my_init = in_step && ram_rec_is_init(rec);
      const bool my_store = in_step && !my_init && ram_rec_is_store(rec);
      const uint32_t my_payload = in_step ? ram_rec_payload(rec) : 0u;

      F128 eq_low = {1, 0};
      if (in_step && a.bit != 0u) {
        eq_low = split_weight(a.addr_eq, 0ull, addr_eq_hi, a.addr_eq_lo, addr & low_mask);
      }
      F128 delta_v = {0, 0};
      F128 w_j = {0, 0};
      if (in_step) {
        if (my_init) {
          const F128 lifted = lift_u64(sw, load_nc(a.initial + my_payload).hi);
          delta_v = a.bit ? f128_mul(eq_low, lifted) : lifted;
        } else {
          const F128 cyc_e = f128_mul(load_nc(a.cycle_eq + (my_payload & cyc_lo_mask)),
                                      load_nc(a.cycle_eq + a.cycle_eq_hi +
                                              (my_payload >> a.cycle_eq_lo)));
          w_j = a.bit ? f128_mul(cyc_e, eq_low) : cyc_e;
          if (my_store) {
            const F128 inc_v = load_nc(a.inc + my_payload);
            delta_v = a.bit ? f128_mul(eq_low, inc_v) : inc_v;
          }
        }
      }

      uint32_t run_start = 0u;
      while (run_start < count) {
        const uint32_t key_lo = __shfl_sync(kFullWarp, uint32_t(my_key), run_start);
        const uint32_t key_hi = __shfl_sync(kFullWarp, uint32_t(my_key >> 32u), run_start);
        const uint64_t run_key = uint64_t(key_lo) | (uint64_t(key_hi) << 32u);
        const unsigned same =
            __ballot_sync(kFullWarp, lane >= run_start && lane < count && my_key == run_key);
        const unsigned shifted = same >> run_start;
        const unsigned first_diff = __ffs(~shifted);
        const uint32_t run_end =
            (first_diff == 0u) ? count : ((run_start + first_diff - 1u < count)
                                              ? (run_start + first_diff - 1u)
                                              : count);

        if (run_key != cur_key) {
          flush_masked(cur_key);
          for (uint32_t slot = lane; slot < cur_width; slot += 32u) running[warp][slot] = {0, 0};
          __syncwarp();
          cur_key = run_key;
        }

        const bool active = lane >= run_start && lane < run_end;
        const uint32_t slot_key = active ? my_slot : 0xffffffffu;
        const unsigned peers = __match_any_sync(kFullWarp, slot_key);
        const F128 sub_delta = active ? delta_v : F128{0, 0};
        const F128 inc_prefix = peer_prefix(sub_delta, peers);
        const bool is_last_peer = active && (lane == 31u - __clz(peers));
        if (is_last_peer) lanes_mask[warp][my_slot] = peers;
        __syncwarp();

        const bool is_trace = active && !my_init;
#pragma unroll
        for (uint32_t d = 0; d < kCorners; ++d) {
          const uint32_t target = is_trace ? (my_slot ^ d) : 0u;
          F128 val = is_trace ? running[warp][target] : F128{0, 0};
          const unsigned marked = is_trace ? (lanes_mask[warp][target] & strictly_below) : 0u;
          const F128 tail = shuffle_from(inc_prefix, marked ? (31u - __clz(marked)) : lane);
          if (marked) val = f128_add(val, tail);
          if (is_trace) {
            const F128 term = f128_mul(w_j, val);
            if constexpr (PACKED) {
              route_packed(values, d, my_slot & 3u, term);
            } else {
              if (d != 0u) {
                values[1] = f128_add(values[1], term);
              } else {
                values[2] = f128_add(values[2], term);
                if ((my_slot & 1u) == 0u) values[0] = f128_add(values[0], term);
              }
            }
          }
        }
        if constexpr (HAS_PROT) {
          const F128 p_term =
              (is_trace && my_store) ? f128_mul(w_j, load_nc(a.inc + my_payload)) : F128{0, 0};
          const F128 p_sum = peer_xor(p_term, peers);
          if (active && lane == unsigned(__ffs(peers)) - 1u && (p_sum.lo | p_sum.hi) != 0ull) {
            masked[warp][my_slot] = f128_add(masked[warp][my_slot], p_sum);
          }
        }
        __syncwarp();
        if (is_last_peer) {
          running[warp][my_slot] = f128_add(running[warp][my_slot], inc_prefix);
          lanes_mask[warp][my_slot] = 0u;
        }
        __syncwarp();
        run_start = run_end;
      }
    }
    flush_masked(cur_key);
  }

  if (grid_xor_cta<kVals>(values, a.sink.partials, &a.sink.state->arrival_counter)) {
    finish_round_sink<kVals>(a.sink, values);
  }
}

// --- 4. RAM Cycle Prepare & Decode ---

struct RamCyclePrepareArgs {
  const F128* initial;
  const F128* lift;
  const F128* trace_words;
  const F128* inc;
  const F128* addr_eq;
  F128* chunks;
  F128* partials;
  BatchState* state;
  uint64_t initial_count;
  uint64_t cycles;
  uint64_t num_chunks;
  uint32_t addr_eq_lo;
  uint32_t address_bits;
  uint32_t member_idx;
  uint32_t init_blocks;
  uint32_t chunk_blocks;
  uint32_t reserved;
};
static_assert(sizeof(RamCyclePrepareArgs) == 112);

__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_ram_init_eval_kernel(RamCyclePrepareArgs a) {
  __shared__ F128 sw[64];
  if (threadIdx.x < 64u) sw[threadIdx.x] = load_nc(a.lift + threadIdx.x);
  __syncthreads();

  F128Accumulator acc;
  const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = gtid; i < a.initial_count; i += stride) {
    const F128 pair = load_nc(a.initial + i);
    if (pair.hi != 0ull) {
      const F128 w = ram_point_weight(a.addr_eq, a.addr_eq_lo, a.address_bits, pair.lo);
      acc.add(w, lift_u64(sw, pair.hi));
    }
  }
  F128 v[1] = {acc.reduce()};
  if (grid_xor_cta<1>(v, a.partials, &a.state->arrival_counter)) {
    if (threadIdx.x == 0u) a.state->members[a.member_idx].base_val = v[0];
  }
}

__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_ram_chunk_sums_kernel(RamCyclePrepareArgs a) {
  for (uint64_t c = blockIdx.x; c < a.num_chunks; c += gridDim.x) {
    const uint64_t start = c * kRamCycleChunk;
    const uint64_t end = (start + kRamCycleChunk) < a.cycles ? (start + kRamCycleChunk) : a.cycles;
    F128 total[1] = {{0, 0}};
    for (uint64_t k = start + threadIdx.x; k < end; k += kBlockThreads) {
      const uint64_t raw = packed_word_at(a.trace_words, k);
      const uint64_t addr = raw & ~kRamStoreBit;
      if ((raw & kRamStoreBit) != 0ull) {
        const F128 ra = ram_point_weight(a.addr_eq, a.addr_eq_lo, a.address_bits, addr);
        total[0] = f128_add(total[0], f128_mul(ra, load_nc(a.inc + k)));
      } else if (a.address_bits < 64u && (addr >> a.address_bits) != 0ull) {
        __trap();
      }
    }
    block_reduce<1>(total);
    if (threadIdx.x == 0u) a.chunks[c] = total[0];
  }
}

__global__ void __launch_bounds__(kBlockThreads, 4)
    bje_ram_chunk_scan_kernel(F128* chunks, uint64_t num_chunks, const BatchState* state,
                              uint32_t member_idx) {
  F128 running = state->members[member_idx].base_val;
  for (uint64_t base = 0; base < num_chunks; base += kBlockThreads) {
    const uint64_t c = base + threadIdx.x;
    const F128 sum = c < num_chunks ? chunks[c] : F128{0, 0};
    F128 tile_total;
    const F128 before = block_exclusive_xor(sum, tile_total);
    if (c < num_chunks) chunks[c] = f128_add(running, before);
    running = f128_add(running, tile_total);
  }
}

struct RamCycleDecodeArgs {
  const F128* trace_words;
  const F128* inc;
  const F128* addr_eq;
  const F128* chunks;
  const F128* eq;
  F128* out[2];
  uint64_t cycles;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t addr_eq_lo;
  uint32_t address_bits;
  uint32_t bind_round;
  uint32_t challenge_slot;
  uint32_t write_out;
  RoundSink sink;
};
static_assert(sizeof(RamCycleDecodeArgs) == 192);

template <bool BIND, bool AT_ONE>
__global__ void __launch_bounds__(kBlockThreads, 2)
    bje_ram_cycle_decode_kernel(RamCycleDecodeArgs a) {
  constexpr int kAccs = AT_ONE ? 3 : 2;
  const FieldOps ops{};
  const F128 r = BIND ? load_nc(a.sink.data + a.challenge_slot) : F128{0, 0};
  const F128 pw = a.sink.state->members[a.sink.member_idx].pw;
  const bool has_pw = (pw.lo | pw.hi) != 0ull;
  const F128 w_zero = f128_mul(load_nc(a.addr_eq), load_nc(a.addr_eq + (uint64_t(1) << a.addr_eq_lo)));
  const bool write_out = (a.write_out != 0u) && (a.out[0] != nullptr);
  const uint64_t num_chunks = (a.cycles + kRamCycleChunk - 1ull) / kRamCycleChunk;

  auto weight_cached = [&](uint64_t addr) -> F128 {
    if (addr == 0ull) return w_zero;
    return ram_point_weight(a.addr_eq, a.addr_eq_lo, a.address_bits, addr);
  };
  auto decode_one = [&](uint64_t k, uint64_t raw, F128& ra, F128& pw_t, F128& delta) {
    ra = weight_cached(raw & ~kRamStoreBit);
    pw_t = {0, 0};
    delta = {0, 0};
    if ((raw & kRamStoreBit) != 0ull) {
      const F128 inc_v = load_nc(a.inc + k);
      delta = f128_mul(ra, inc_v);
      if (has_pw) pw_t = f128_mul(pw, inc_v);
    }
  };
  auto decode_second = [&](uint64_t k, uint64_t prev_raw, uint64_t raw, F128 prev_ra, F128& ra,
                           F128& pw_t, F128& delta) {
    if ((prev_raw & ~kRamStoreBit) == (raw & ~kRamStoreBit)) {
      ra = prev_ra;
      pw_t = {0, 0};
      delta = {0, 0};
      if ((raw & kRamStoreBit) != 0ull) {
        const F128 inc_v = load_nc(a.inc + k);
        delta = f128_mul(ra, inc_v);
        if (has_pw) pw_t = f128_mul(pw, inc_v);
      }
    } else {
      decode_one(k, raw, ra, pw_t, delta);
    }
  };

  F128Accumulator acc[kAccs];
  for (uint64_t c = blockIdx.x; c < num_chunks; c += gridDim.x) {
    const uint64_t c_start = c * kRamCycleChunk;
    const uint64_t c_end = (c_start + kRamCycleChunk) < a.cycles ? (c_start + kRamCycleChunk) : a.cycles;
    F128 running = load_nc(a.chunks + c);
    if constexpr (!BIND) {
      const uint64_t p_start = c_start >> 1;
      const uint64_t p_end = c_end >> 1;
      for (uint64_t p_base = p_start; p_base < p_end; p_base += kBlockThreads) {
        const uint64_t i = p_base + threadIdx.x;
        const bool active = i < p_end;
        F128 ra0{}, ra1{}, pw0{}, pw1{}, d0{}, d1{}, pair_delta{};
        if (active) {
          const F128 tw = load_nc(a.trace_words + i);
          decode_one(2ull * i, tw.lo, ra0, pw0, d0);
          decode_second(2ull * i + 1ull, tw.lo, tw.hi, ra0, ra1, pw1, d1);
          pair_delta = f128_add(d0, d1);
        }
        F128 step_total;
        const F128 before = block_exclusive_xor(pair_delta, step_total);
        const F128 v_start = f128_add(running, before);
        running = f128_add(running, step_total);
        if (active) {
          const F128 val0 = f128_add(v_start, pw0);
          const F128 val1 = f128_add(v_start, f128_add(d0, pw1));
          if (write_out) {
            a.out[0][2ull * i] = ra0;
            a.out[0][2ull * i + 1ull] = ra1;
            a.out[1][2ull * i] = val0;
            a.out[1][2ull * i + 1ull] = val1;
          }
          const F128 w = split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, i);
          const F128 x_p[2] = {ra0, ra1};
          const F128 y_p[2] = {val0, val1};
          F128 m[kAccs];
          if constexpr (AT_ONE) bje_recipe::pair_quad_moments_at_one(ops, x_p, y_p, m);
          else bje_recipe::pair_quad_moments(ops, x_p, y_p, m);
#pragma unroll
          for (int k = 0; k < kAccs; ++k) acc[k].add(w, m[k]);
        }
      }
    } else {
      const uint64_t q_start = c_start >> 2;
      const uint64_t q_end = c_end >> 2;
      for (uint64_t q_base = q_start; q_base < q_end; q_base += kBlockThreads) {
        const uint64_t i = q_base + threadIdx.x;
        const bool active = i < q_end;
        F128 x_ra{}, y_ra{}, x_val_rel{}, y_val_rel{}, quad_delta{};
        if (active) {
          const F128 tw0 = load_nc(a.trace_words + 2ull * i);
          const F128 tw1 = load_nc(a.trace_words + 2ull * i + 1ull);
          F128 ra0, ra1, pw0, pw1, d0, d1;
          decode_one(4ull * i, tw0.lo, ra0, pw0, d0);
          decode_second(4ull * i + 1ull, tw0.lo, tw0.hi, ra0, ra1, pw1, d1);
          x_ra = (tw0.lo & ~kRamStoreBit) == (tw0.hi & ~kRamStoreBit) ? ra0 : bind_linear(ra0, ra1, r);
          const F128 d0_pw = f128_add(d0, f128_add(pw0, pw1));
          x_val_rel = (d0_pw.lo | d0_pw.hi) != 0ull ? f128_add(pw0, f128_mul(r, d0_pw)) : pw0;
          const F128 d01 = f128_add(d0, d1);

          F128 ra2, ra3, pw2, pw3, d2, d3;
          decode_one(4ull * i + 2ull, tw1.lo, ra2, pw2, d2);
          decode_second(4ull * i + 3ull, tw1.lo, tw1.hi, ra2, ra3, pw3, d3);
          y_ra = (tw1.lo & ~kRamStoreBit) == (tw1.hi & ~kRamStoreBit) ? ra2 : bind_linear(ra2, ra3, r);
          const F128 d2_pw = f128_add(d2, f128_add(pw2, pw3));
          const F128 y_local = (d2_pw.lo | d2_pw.hi) != 0ull ? f128_add(pw2, f128_mul(r, d2_pw)) : pw2;
          y_val_rel = f128_add(d01, y_local);
          quad_delta = f128_add(d01, f128_add(d2, d3));
        }
        F128 step_total;
        const F128 before = block_exclusive_xor(quad_delta, step_total);
        const F128 v_start = f128_add(running, before);
        running = f128_add(running, step_total);
        if (active) {
          const F128 val_x = f128_add(v_start, x_val_rel);
          const F128 val_y = f128_add(v_start, y_val_rel);
          if (write_out) {
            a.out[0][2ull * i] = x_ra;
            a.out[0][2ull * i + 1ull] = y_ra;
            a.out[1][2ull * i] = val_x;
            a.out[1][2ull * i + 1ull] = val_y;
          }
          const F128 w = split_weight(a.eq, a.lo_offset, a.hi_offset, a.lo_bits, i);
          const F128 x_p[2] = {x_ra, y_ra};
          const F128 y_p[2] = {val_x, val_y};
          F128 m[kAccs];
          if constexpr (AT_ONE) bje_recipe::pair_quad_moments_at_one(ops, x_p, y_p, m);
          else bje_recipe::pair_quad_moments(ops, x_p, y_p, m);
#pragma unroll
          for (int k = 0; k < kAccs; ++k) acc[k].add(w, m[k]);
        }
      }
    }
  }
  F128 sums[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) sums[k] = acc[k].reduce();
  if (grid_xor_cta<kAccs>(sums, a.sink.partials, &a.sink.state->arrival_counter)) {
    finish_round_sink<kAccs>(a.sink, sums);
  }
}

}  // namespace bje

// --- C FFI entrypoints ---

extern "C" int bje_reg_checkpoints(const bje::RegCheckpointsArgs* args, void* stream) {
  if (!args || (args->bits != 5u && args->bits != 6u) || args->chunks == 0u) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned blocks = unsigned((args->chunks + bje::kWarps - 1u) / bje::kWarps);
  if (args->bits == 5u) {
    bje::bje_reg_checkpoints_deltas_kernel<5><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return int(err);
    bje::bje_reg_checkpoints_prefix_kernel<5><<<1, bje::kBlockThreads, 0, s>>>(args->checkpoints,
                                                                               args->chunks);
  } else {
    bje::bje_reg_checkpoints_deltas_kernel<6><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return int(err);
    bje::bje_reg_checkpoints_prefix_kernel<6><<<1, bje::kBlockThreads, 0, s>>>(args->checkpoints,
                                                                               args->chunks);
  }
  return int(cudaGetLastError());
}

extern "C" int bje_reg_scan(const bje::RegScanArgs* args, void* stream) {
  if (!args || (args->bits != 5u && args->bits != 6u) || args->sink.blocks == 0u || !args->sink.state) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned blocks = args->sink.blocks;
  const bool packed = args->packed_mode != 0u;
  if (args->bits == 5u) {
    if (packed) bje::bje_reg_scan_kernel<5, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    else bje::bje_reg_scan_kernel<5, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  } else {
    if (packed) bje::bje_reg_scan_kernel<6, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    else bje::bje_reg_scan_kernel<6, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  }
  return int(cudaGetLastError());
}

extern "C" int bje_reg_decode(const bje::RegDecodeArgs* args, void* stream) {
  if (!args || (args->bits != 5u && args->bits != 6u) || args->cycle_round > 1u ||
      args->sink.blocks == 0u || !args->sink.state) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned blocks = args->sink.blocks;
  const bool at_one = (args->sink.flags & bje::kSinkAtOne) != 0u;
  if (args->bits == 5u) {
    if (args->cycle_round == 0u) {
      if (at_one) bje::bje_reg_decode_kernel<5, 0, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_reg_decode_kernel<5, 0, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    } else {
      if (at_one) bje::bje_reg_decode_kernel<5, 1, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_reg_decode_kernel<5, 1, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    }
  } else {
    if (args->cycle_round == 0u) {
      if (at_one) bje::bje_reg_decode_kernel<6, 0, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_reg_decode_kernel<6, 0, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    } else {
      if (at_one) bje::bje_reg_decode_kernel<6, 1, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_reg_decode_kernel<6, 1, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    }
  }
  return int(cudaGetLastError());
}

extern "C" int bje_reg_claims(const bje::RegClaimsArgs* args, void* stream) {
  if (!args || (args->bits != 5u && args->bits != 6u) || args->blocks == 0u || !args->state) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  if (args->bits == 5u) {
    bje::bje_reg_claims_kernel<5><<<args->blocks, bje::kBlockThreads, 0, s>>>(*args);
  } else {
    bje::bje_reg_claims_kernel<6><<<args->blocks, bje::kBlockThreads, 0, s>>>(*args);
  }
  return int(cudaGetLastError());
}

extern "C" int bje_ram_output_decode(const bje::RamOutputDecodeArgs* args, void* stream) {
  if (!args || args->bind_round > 1u || args->sink.blocks == 0u || !args->sink.state) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned blocks = args->sink.blocks;
  const bool at_one = (args->sink.flags & bje::kSinkAtOne) != 0u;
  if (args->bind_round == 0u) {
    if (at_one) bje::bje_ram_output_decode_kernel<false, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    else bje::bje_ram_output_decode_kernel<false, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  } else {
    if (at_one) bje::bje_ram_output_decode_kernel<true, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    else bje::bje_ram_output_decode_kernel<true, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  }
  return int(cudaGetLastError());
}

extern "C" int bje_ram_output_io(const bje::RamOutputIoArgs* args, void* stream) {
  if (!args || !args->state || args->blocks == 0u) return int(cudaErrorInvalidValue);
  bje::bje_ram_output_io_kernel<<<args->blocks, bje::kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_ram_addr_init(const bje::RamAddrInitArgs* args, void* stream) {
  if (!args || args->blocks == 0u) return int(cudaErrorInvalidValue);
  bje::bje_ram_addr_init_kernel<<<args->blocks, bje::kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_ram_addr_radix(const bje::RamAddrRadixArgs* args, void* stream) {
  if (!args || args->blocks == 0u || args->count == 0u) return int(cudaErrorInvalidValue);
  const auto s = cudaStream_t(stream);
  bje::bje_ram_radix_count_kernel<<<args->blocks, bje::kBlockThreads, 0, s>>>(*args);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return int(err);
  bje::bje_ram_radix_prefix_kernel<<<1, bje::kBlockThreads, 0, s>>>(
      args->counts, uint64_t(256u) * args->blocks);
  err = cudaGetLastError();
  if (err != cudaSuccess) return int(err);
  bje::bje_ram_radix_scatter_kernel<<<args->blocks, bje::kBlockThreads, 0, s>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_ram_addr_checkpoints(const bje::RamAddrCheckpointsArgs* args, void* stream) {
  if (!args || args->slices == 0u || args->phase_end <= args->phase_start ||
      (args->phase_end - args->phase_start) > bje::kMaxRamPhaseBits) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned delta_blocks =
      args->slices < bje::kMaxBlocks ? unsigned(args->slices) : bje::kMaxBlocks;
  const unsigned width = 1u << (args->phase_end - args->phase_start);
  bje::bje_ram_addr_slice_deltas_kernel<<<delta_blocks, bje::kBlockThreads, 0, s>>>(*args);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return int(err);
  bje::bje_ram_addr_slice_prefix_kernel<<<width, bje::kBlockThreads, 0, s>>>(
      args->checkpoints, args->slice_meta, args->slices, args->phase_stride);
  return int(cudaGetLastError());
}

extern "C" int bje_ram_addr_fold(const bje::RamAddrFoldArgs* args, void* stream) {
  if (!args || args->slices == 0u || (args->steps != 1u && args->steps != 2u)) {
    return int(cudaErrorInvalidValue);
  }
  const unsigned blocks = args->slices < bje::kMaxBlocks ? unsigned(args->slices) : bje::kMaxBlocks;
  bje::bje_ram_addr_fold_kernel<<<blocks, bje::kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_ram_addr_scan(const bje::RamAddrScanArgs* args, void* stream) {
  if (!args || !args->sink.state || args->sink.blocks == 0u || args->range_count > bje::kMaxProtRanges) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned blocks = args->sink.blocks;
  const bool packed = args->packed_mode != 0u;
  const bool has_prot = args->range_count != 0u;
  if (packed) {
    if (has_prot) bje::bje_ram_addr_scan_kernel<true, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    else bje::bje_ram_addr_scan_kernel<true, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  } else {
    if (has_prot) bje::bje_ram_addr_scan_kernel<false, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    else bje::bje_ram_addr_scan_kernel<false, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  }
  return int(cudaGetLastError());
}

extern "C" int bje_ram_cycle_prepare(const bje::RamCyclePrepareArgs* args, void* stream) {
  if (!args || !args->state || args->init_blocks == 0u || args->chunk_blocks == 0u ||
      args->num_chunks == 0u) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  bje::bje_ram_init_eval_kernel<<<args->init_blocks, bje::kBlockThreads, 0, s>>>(*args);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return int(err);
  bje::bje_ram_chunk_sums_kernel<<<args->chunk_blocks, bje::kBlockThreads, 0, s>>>(*args);
  err = cudaGetLastError();
  if (err != cudaSuccess) return int(err);
  bje::bje_ram_chunk_scan_kernel<<<1, bje::kBlockThreads, 0, s>>>(
      args->chunks, args->num_chunks, args->state, args->member_idx);
  return int(cudaGetLastError());
}

extern "C" int bje_ram_cycle_decode(const bje::RamCycleDecodeArgs* args, void* stream) {
  if (!args || !args->sink.state || args->sink.blocks == 0u || args->bind_round > 1u) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned blocks = args->sink.blocks;
  const bool at_one = (args->sink.flags & bje::kSinkAtOne) != 0u;
  if (args->bind_round == 0u) {
    if (at_one) bje::bje_ram_cycle_decode_kernel<false, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    else bje::bje_ram_cycle_decode_kernel<false, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  } else {
    if (at_one) bje::bje_ram_cycle_decode_kernel<true, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    else bje::bje_ram_cycle_decode_kernel<true, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  }
  return int(cudaGetLastError());
}
