// `spartan.outer` packed row rounds (0..5), decoded cycle rounds (0..1), and
// `BindOrder::BitsLate` streaming cycle rounds for the Phase P2 batch engine.
//
// Key improvements over `cuda/outer/first.cuh`:
// - Drops `at_one` (`sums[2]`) whenever `tau[j] != 0`, cutting 1/3 of lookups
//   and 12 live 64-bit accumulator registers across row rounds 1..5 and decoded
//   cycle rounds 0..1.
// - Runs regular cycles and irregular patches in ONE grid launch feeding
//   `RoundSink` directly (1 launch per round instead of 4).
// - No multiplier-zero argument, no host compilation guards, no atomic XORs.
#include "common.cuh"

namespace bje {

constexpr uint32_t kRowVars = 6;
constexpr uint32_t kLaneRows = 1u << kRowVars;
constexpr uint64_t kRowPatchFields = 1u + 3u * kLaneRows;
constexpr uint64_t kTheta4 = 1u << 4;

constexpr uint8_t kFlagRightKey = 1u;
constexpr uint8_t kFlagLessThan = 2u;
constexpr uint8_t kFlagIrregular = 4u;
constexpr uint8_t kFlagZero = 8u;
constexpr uint8_t kFlagConstA = 16u;
constexpr uint8_t kFlagConstB = 32u;

// --- Device-only row lookup helpers (adapted from `cuda/outer/lookup.cuh`) ---

constexpr uint32_t kRowLookupFields = 1024;
constexpr uint32_t kDecodeLookupFields = 8 * 256;

__device__ __forceinline__ uint32_t even_bits(uint64_t x) {
  x &= 0x5555555555555555ull;
  x = (x | (x >> 1)) & 0x3333333333333333ull;
  x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0Full;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFull;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFull;
  x = (x | (x >> 16)) & 0x00000000FFFFFFFFull;
  return uint32_t(x);
}

__host__ __device__ constexpr uint64_t alternate_mask(uint32_t k) {
  return ~0ull / ((1ull << (1u << k)) + 1u);
}

template <uint32_t ROUND>
__device__ __forceinline__ uint32_t alternate_groups(uint64_t x) {
  x &= alternate_mask(ROUND);
#pragma unroll
  for (uint32_t k = ROUND; k < 5u; ++k) x = (x | (x >> (1u << k))) & alternate_mask(k + 1u);
  return uint32_t(x);
}

__device__ __forceinline__ F128 high_byte_entry(const F128* high, uint32_t e) {
  const uint32_t base = 8u * (e >> 8), bits = e & 255u;
  F128 value = {0, 0};
  for (uint32_t i = 0; i < 8u; ++i)
    if ((bits >> i) & 1u) value = f128_add(value, high[base + i]);
  return value;
}

__device__ __forceinline__ F128 lift32(const F128* tables, uint32_t m) {
  F128 v = tables[m & 255u];
  v = f128_add(v, tables[256u + ((m >> 8) & 255u)]);
  v = f128_add(v, tables[512u + ((m >> 16) & 255u)]);
  return f128_add(v, tables[768u + (m >> 24)]);
}

__device__ __forceinline__ F128 lift64(const F128* tables, uint64_t word) {
  F128 v = {0, 0};
#pragma unroll
  for (uint32_t q = 0; q < 8u; ++q)
    v = f128_add(v, tables[256u * q + uint32_t((word >> (8u * q)) & 255u)]);
  return v;
}

__device__ __forceinline__ void lift_resident(const F128* tables, F128 theta, uint64_t a,
                                              uint64_t b, uint8_t flag, F128 (&out)[3]) {
  const bool ca = (flag & kFlagConstA) != 0u, cb = (flag & kFlagConstB) != 0u;
  out[0] = ca ? F128{a & 1u, 0} : lift64(tables, a);
  out[1] = cb ? F128{b & 1u, 0} : lift64(tables, b);
  if (flag & kFlagRightKey) out[1] = f128_add(out[1], theta);
  if (ca) out[2] = (a & 1u) ? out[1] : F128{0, 0};
  else if (cb) out[2] = (b & 1u) ? out[0] : F128{0, 0};
  else out[2] = lift64(tables, a & b);
}

__device__ __forceinline__ F128 checked_row_leading(const F128* tables, F128 high_theta, uint64_t a,
                                                    uint64_t b, bool right_key) {
  const uint64_t da = a ^ (a >> 1);
  const uint64_t db = b ^ (b >> 1);
  F128 lead = lift32(tables, even_bits(da & db));
  if (right_key && (da & 1u)) lead = f128_add(lead, high_theta);
  return lead;
}

template <bool AT_ONE>
__device__ __forceinline__ void row_cycle_first(const F128* tables, F128 high_theta, uint64_t a,
                                                uint64_t b, uint64_t c, bool right_key,
                                                bool less_than, F128* out) {
  const uint32_t a0 = even_bits(a), a1 = even_bits(a >> 1);
  const uint32_t b0 = even_bits(b), b1 = even_bits(b >> 1);
  const uint32_t c0 = even_bits(c);
  out[0] = lift32(tables, (a0 & b0) ^ c0);
  out[1] = lift32(tables, (a0 ^ a1) & (b0 ^ b1));
  if constexpr (AT_ONE) {
    const uint32_t c1 = even_bits(c >> 1);
    out[2] = lift32(tables, (a1 & b1) ^ c1);
  }
  if ((right_key && (a0 & 1u)) != less_than) out[0] = f128_add(out[0], high_theta);
  if (right_key && ((a0 ^ a1) & 1u)) out[1] = f128_add(out[1], high_theta);
}

template <uint32_t ROUND>
struct RowPairs {
  static constexpr uint32_t WIDTH = 1u << ROUND;
  static constexpr uint32_t ABOVE = 32u / WIDTH;
  static constexpr uint32_t TRIANGLE = 16u * 17u / 2u;
  static constexpr uint32_t PER_Y = 2u * TRIANGLE + 256u;
  static constexpr uint32_t MOMENT = ROUND < 3u ? 8u * 256u : ABOVE * PER_Y;
  static constexpr uint32_t C = MOMENT;
  static constexpr uint32_t THETA = C + 8u * 16u;
  static constexpr uint32_t FIELDS = THETA + 2u * 16u;
  static constexpr uint32_t SCRATCH = 128u;
};

template <uint32_t ROUND>
struct RowChunks {
  static constexpr uint32_t WIDTH = 1u << ROUND;
  static constexpr uint32_t BITS = ROUND >= 4u ? 8u : (WIDTH < 4u ? WIDTH : 4u);
  static constexpr uint32_t ENTRIES = 1u << BITS;
  static constexpr uint32_t PER_GROUP = WIDTH / BITS;
  static constexpr uint32_t ABOVE = 32u / WIDTH;
  static constexpr uint32_t SCALED = ROUND == 5u ? 0u : ABOVE * PER_GROUP * ENTRIES;
  static constexpr uint32_t FIELDS = SCALED + PER_GROUP * ENTRIES;
};

__host__ __device__ constexpr uint32_t row_table_fields(uint32_t round) {
  return round == 0u   ? kRowLookupFields
         : round == 1u ? RowPairs<1>::FIELDS
         : round == 2u ? RowPairs<2>::FIELDS
         : round == 3u ? RowPairs<3>::FIELDS
         : round == 4u ? RowChunks<4>::FIELDS
                       : RowChunks<5>::FIELDS;
}

__host__ __device__ constexpr uint32_t row_scratch_fields(uint32_t round) {
  return (round >= 1u && round <= 3u) ? RowPairs<1>::SCRATCH : 32u;
}

__device__ __forceinline__ F128 nibble_lift(const F128* low, uint32_t base, uint32_t limit,
                                            uint32_t n) {
  F128 v = {0, 0};
  for (uint32_t i = 0; i < 4u; ++i)
    if (((n >> i) & 1u) && base + i < limit) v = f128_add(v, low[base + i]);
  return v;
}

template <uint32_t ROUND>
__device__ __forceinline__ F128 pair_scratch_entry(const F128* low, const F128* high, uint32_t k) {
  using P = RowPairs<ROUND>;
  if constexpr (ROUND < 3u) {
    const uint32_t y = k >> P::WIDTH, n = k & ((1u << P::WIDTH) - 1u);
    if (y >= P::ABOVE) return {0, 0};
    return f128_mul(high[y], nibble_lift(low, 0u, P::WIDTH, n));
  } else {
    const uint32_t half = k >> 6, y = (k >> 4) & 3u, n = k & 15u;
    return f128_mul(high[y], nibble_lift(low, 4u * half, P::WIDTH, n));
  }
}

template <uint32_t ROUND>
__device__ __forceinline__ F128 scaled_row(const F128* scratch, uint32_t y, uint32_t x) {
  using P = RowPairs<ROUND>;
  if constexpr (ROUND < 3u) return scratch[(y << P::WIDTH) + (1u << x)];
  else return scratch[64u * (x >> 2) + 16u * y + (1u << (x & 3u))];
}

__device__ __forceinline__ uint32_t triangle_index(uint32_t s, uint32_t t) {
  const uint32_t lo = s < t ? s : t, hi = s < t ? t : s;
  return hi * (hi + 1u) / 2u + lo;
}

template <uint32_t ROUND>
__device__ __forceinline__ F128 pair_entry(const F128* low, const F128* scratch, F128 high_theta,
                                           uint32_t e, bool resident) {
  using P = RowPairs<ROUND>;
  constexpr uint32_t W = P::WIDTH;
  F128 value = {0, 0};
  if (e < P::MOMENT) {
    if constexpr (ROUND < 3u) {
      constexpr uint32_t mask = (1u << W) - 1u, per = 4u / W;
      const uint32_t p = e >> 8, u = e & 15u, v = (e >> 4) & 15u;
      for (uint32_t h = 0; h < per; ++h) {
        const uint32_t y = per * p + h;
        const F128 left = scratch[(y << W) + ((u >> (W * h)) & mask)];
        value = f128_add(value, f128_mul(left, nibble_lift(low, 0u, W, (v >> (W * h)) & mask)));
        if (resident)
          value = f128_add(value, scratch[(y << W) + (((u & v) >> (W * h)) & mask)]);
      }
    } else {
      const uint32_t y = e / P::PER_Y, r = e % P::PER_Y;
      if (r < 2u * P::TRIANGLE) {
        const uint32_t half = r / P::TRIANGLE;
        uint32_t t = 0, at = r % P::TRIANGLE;
        while ((t + 1u) * (t + 2u) / 2u <= at) ++t;
        const uint32_t s = at - t * (t + 1u) / 2u;
        value = f128_mul(scratch[64u * half + 16u * y + s], nibble_lift(low, 4u * half, W, t));
        if (resident) value = f128_add(value, scratch[64u * half + 16u * y + (s & t)]);
      } else {
        const uint32_t s = (r - 2u * P::TRIANGLE) & 15u, t = (r - 2u * P::TRIANGLE) >> 4;
        value = f128_mul(scratch[16u * y + s], nibble_lift(low, 4u, W, t));
      }
    }
  } else if (e < P::THETA) {
    const uint32_t p = (e - P::C) >> 4, n = (e - P::C) & 15u;
    for (uint32_t i = 0; i < 4u; ++i) {
      const uint32_t k = 4u * p + i;
      if ((n >> i) & 1u) value = f128_add(value, scaled_row<ROUND>(scratch, k / W, k % W));
    }
  } else if (e < P::FIELDS) {
    const uint32_t half = (e - P::THETA) >> 4, n = (e - P::THETA) & 15u;
    value = f128_mul(high_theta, nibble_lift(low, 4u * half, W, n));
  }
  return value;
}

template <uint32_t ROUND>
__device__ __forceinline__ F128 pair_moment(const F128* tables, uint32_t u, uint32_t v) {
  using P = RowPairs<ROUND>;
  F128 value = {0, 0};
  if constexpr (ROUND < 3u) {
#pragma unroll
    for (uint32_t p = 0; p < 8u; ++p)
      value = f128_add(
          value, tables[256u * p + (((u >> (4u * p)) & 15u) | (((v >> (4u * p)) & 15u) << 4))]);
  } else {
#pragma unroll
    for (uint32_t y = 0; y < P::ABOVE; ++y) {
      const F128* table = tables + y * P::PER_Y;
      const uint32_t ul = (u >> (8u * y)) & 15u, uh = (u >> (8u * y + 4u)) & 15u;
      const uint32_t vl = (v >> (8u * y)) & 15u, vh = (v >> (8u * y + 4u)) & 15u;
      value = f128_add(value, table[triangle_index(ul, vl)]);
      value = f128_add(value, table[P::TRIANGLE + triangle_index(uh, vh)]);
      value = f128_add(value, table[2u * P::TRIANGLE + (ul | (vh << 4))]);
      value = f128_add(value, table[2u * P::TRIANGLE + (vl | (uh << 4))]);
    }
  }
  return value;
}

template <uint32_t ROUND>
__device__ __forceinline__ F128 pair_c(const F128* tables, uint32_t c) {
  const F128* table = tables + RowPairs<ROUND>::C;
  F128 value = {0, 0};
#pragma unroll
  for (uint32_t p = 0; p < 8u; ++p) value = f128_add(value, table[16u * p + ((c >> (4u * p)) & 15u)]);
  return value;
}

template <uint32_t ROUND>
__device__ __forceinline__ F128 pair_theta(const F128* tables, uint32_t u) {
  using P = RowPairs<ROUND>;
  const F128* table = tables + P::THETA;
  if constexpr (P::WIDTH < 8u) return table[u & ((1u << P::WIDTH) - 1u)];
  else return f128_add(table[u & 15u], table[16u + ((u >> 4) & 15u)]);
}

template <uint32_t ROUND, bool AT_ONE>
__device__ __forceinline__ void row_cycle_pairs(const F128* tables, F128 high_theta, uint64_t a,
                                                uint64_t b, uint64_t c, bool right_key,
                                                bool less_than, F128* out, bool resident) {
  constexpr uint32_t W = RowPairs<ROUND>::WIDTH;
  const uint32_t a0 = alternate_groups<ROUND>(a), a1 = alternate_groups<ROUND>(a >> W);
  const uint32_t b0 = alternate_groups<ROUND>(b), b1 = alternate_groups<ROUND>(b >> W);
  const uint32_t da = a0 ^ a1, db = b0 ^ b1;
  out[0] = pair_moment<ROUND>(tables, a0, b0);
  out[1] = pair_moment<ROUND>(tables, da, db);
  if constexpr (AT_ONE) out[2] = pair_moment<ROUND>(tables, a1, b1);
  if (resident) {
    out[1] = f128_add(out[1], pair_c<ROUND>(tables, da & db));
  } else {
    out[0] = f128_add(out[0], pair_c<ROUND>(tables, alternate_groups<ROUND>(c)));
    if constexpr (AT_ONE) out[2] = f128_add(out[2], pair_c<ROUND>(tables, alternate_groups<ROUND>(c >> W)));
  }
  if (right_key) {
    out[0] = f128_add(out[0], pair_theta<ROUND>(tables, a0));
    out[1] = f128_add(out[1], pair_theta<ROUND>(tables, da));
  }
  if (less_than) out[0] = f128_add(out[0], high_theta);
}

template <uint32_t ROUND>
__device__ __forceinline__ F128 chunk_entry(const F128* low, const F128* scaled, uint32_t e) {
  using C = RowChunks<ROUND>;
  if constexpr (ROUND == 5u) {
    const uint32_t base = (e / C::ENTRIES) * C::BITS, bits = e % C::ENTRIES;
    F128 sum = {0, 0};
    for (uint32_t i = 0; i < C::BITS; ++i)
      if ((bits >> i) & 1u) sum = f128_add(sum, low[base + i]);
    return sum;
  } else {
    const bool in_scaled = e < C::SCALED;
    const uint32_t at = in_scaled ? e : e - C::SCALED;
    const uint32_t base = (at / C::ENTRIES) * C::BITS, bits = at % C::ENTRIES;
    F128 sum = {0, 0};
    for (uint32_t i = 0; i < C::BITS; ++i)
      if ((bits >> i) & 1u) sum = f128_add(sum, in_scaled ? scaled[base + i] : low[base + i]);
    return sum;
  }
}

template <uint32_t ROUND>
__device__ __forceinline__ F128 chunk_at(const F128* table, uint64_t word, uint32_t word_chunk,
                                         uint32_t table_chunk) {
  using C = RowChunks<ROUND>;
  return table[table_chunk * C::ENTRIES +
               uint32_t((word >> (word_chunk * C::BITS)) & (C::ENTRIES - 1u))];
}

template <uint32_t ROUND, bool AT_ONE>
__device__ __forceinline__ void row_cycle_chunks(const F128* scaled, const F128* unscaled,
                                                 F128 theta, F128 high_theta, uint64_t a,
                                                 uint64_t b, uint64_t c, bool right_key,
                                                 bool less_than, F128* out) {
  using C = RowChunks<ROUND>;
  if constexpr (ROUND == 5u) {
    F128 a0 = {0, 0}, a1 = {0, 0}, b0 = {0, 0}, b1 = {0, 0}, c0 = {0, 0}, c1 = {0, 0};
#pragma unroll
    for (uint32_t p = 0; p < C::PER_GROUP; ++p) {
      const uint32_t q0 = p, q1 = p + C::PER_GROUP;
      a0 = f128_add(a0, chunk_at<ROUND>(unscaled, a, q0, p));
      a1 = f128_add(a1, chunk_at<ROUND>(unscaled, a, q1, p));
      b0 = f128_add(b0, chunk_at<ROUND>(unscaled, b, q0, p));
      b1 = f128_add(b1, chunk_at<ROUND>(unscaled, b, q1, p));
      c0 = f128_add(c0, chunk_at<ROUND>(unscaled, c, q0, p));
      if constexpr (AT_ONE) c1 = f128_add(c1, chunk_at<ROUND>(unscaled, c, q1, p));
    }
    if (right_key) b0 = f128_add(b0, theta);
    const F128 m0 = f128_add(f128_mul(a0, b0), c0);
    out[0] = less_than ? f128_add(m0, high_theta) : m0;
    out[1] = f128_mul(f128_add(a0, a1), f128_add(b0, b1));
    if constexpr (AT_ONE) out[2] = f128_add(f128_mul(a1, b1), c1);
    return;
  }
  F128 p0 = {0, 0}, p1 = {0, 0}, p2 = {0, 0};
#pragma unroll 1
  for (uint32_t y = 0; y < C::ABOVE; ++y) {
    F128 a0 = {0, 0}, a1 = {0, 0}, b0 = {0, 0}, b1 = {0, 0};
#pragma unroll
    for (uint32_t p = 0; p < C::PER_GROUP; ++p) {
      const uint32_t q0 = 2u * y * C::PER_GROUP + p, q1 = q0 + C::PER_GROUP;
      const uint32_t tc = y * C::PER_GROUP + p;
      a0 = f128_add(a0, chunk_at<ROUND>(scaled, a, q0, tc));
      a1 = f128_add(a1, chunk_at<ROUND>(scaled, a, q1, tc));
      b0 = f128_add(b0, chunk_at<ROUND>(unscaled, b, q0, p));
      b1 = f128_add(b1, chunk_at<ROUND>(unscaled, b, q1, p));
      p0 = f128_add(p0, chunk_at<ROUND>(scaled, c, q0, tc));
      if constexpr (AT_ONE) p2 = f128_add(p2, chunk_at<ROUND>(scaled, c, q1, tc));
    }
    if (y == 0u && right_key) b0 = f128_add(b0, theta);
    p0 = f128_add(p0, f128_mul(a0, b0));
    p1 = f128_add(p1, f128_mul(f128_add(a0, a1), f128_add(b0, b1)));
    if constexpr (AT_ONE) p2 = f128_add(p2, f128_mul(a1, b1));
  }
  out[0] = less_than ? f128_add(p0, high_theta) : p0;
  out[1] = p1;
  if constexpr (AT_ONE) out[2] = p2;
}

// --- Row weights helper (zero unit-constant `clmad` on k == 0) ---

struct RowWeights {
  F128 low[kLaneRows / 2];
  F128 high[kLaneRows / 2];
  F128 theta;
};

__device__ __forceinline__ void build_eq_small(F128* dst, const F128* coords, uint32_t count) {
  if (count == 0u) {
    dst[0] = {1, 0};
    return;
  }
  const F128 r0 = coords[0];
  dst[0] = {r0.lo ^ 1u, r0.hi};
  dst[1] = r0;
  for (uint32_t k = 1u; k < count; ++k) {
    const F128 r = coords[k];
    const uint32_t half = 1u << k;
    for (uint32_t x = 0; x < half; ++x) {
      const F128 w = dst[x];
      const F128 hi = f128_mul(w, r);
      dst[x] = f128_add(w, hi);
      dst[x + half] = hi;
    }
  }
}

__device__ __forceinline__ void row_words(const uint64_t* words, uint64_t cycle, bool resident,
                                          uint64_t (&out)[3]) {
  if (resident) {
    const ulonglong2 ab = __ldg(reinterpret_cast<const ulonglong2*>(words) + cycle);
    out[0] = uint64_t(ab.x);
    out[1] = uint64_t(ab.y);
    out[2] = uint64_t(ab.x) & uint64_t(ab.y);
  } else {
    const uint64_t* src = words + 3u * cycle;
#pragma unroll
    for (int lane = 0; lane < 3; ++lane) out[lane] = ldg_u64(src + lane);
  }
}

// --- ABI structs for `bje_outer_rows`, `bje_outer_decode`, `bje_outer_bits_late` ---

struct OuterRowArgs {
  const uint64_t* words;
  const uint8_t* flags;
  const F128* patches;
  const F128* cycle_eq;
  uint64_t eq_lo_offset;
  uint64_t eq_hi_offset;
  uint64_t cycles;
  uint64_t patch_count;
  uint32_t eq_lo_bits;
  uint32_t round;
  uint32_t regular_blocks;
  uint32_t patch_blocks;
  uint32_t resident_words;
  uint32_t bound_slots[kRowVars - 1];
  RoundSink sink;
};
static_assert(sizeof(OuterRowArgs) == 192);

__device__ __forceinline__ void init_row_weights(const OuterRowArgs& args, RowWeights& w) {
  __shared__ F128 bound[kRowVars];
  if (threadIdx.x == 0u) {
    for (uint32_t k = 0; k < args.round; ++k) bound[k] = args.sink.data[args.bound_slots[k]];
    build_eq_small(w.low, bound, args.round);
    build_eq_small(w.high, args.sink.tau + args.round + 1u, kRowVars - 1u - args.round);
    w.theta = f128_mul(w.low[0], F128{kTheta4, 0});
  }
  __syncthreads();
}

template <uint32_t ROUND>
__device__ __forceinline__ void build_row_tables(const RowWeights& w, F128 high_theta, F128* scaled,
                                                 F128* tables, bool resident) {
  if constexpr (ROUND == 0u) {
    for (uint32_t e = threadIdx.x; e < kRowLookupFields; e += blockDim.x)
      tables[e] = high_byte_entry(w.high, e);
  } else if constexpr (ROUND <= 3u) {
    using P = RowPairs<ROUND>;
    for (uint32_t k = threadIdx.x; k < P::SCRATCH; k += blockDim.x)
      scaled[k] = pair_scratch_entry<ROUND>(w.low, w.high, k);
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < P::FIELDS; e += blockDim.x)
      tables[e] = pair_entry<ROUND>(w.low, scaled, high_theta, e, resident);
  } else if constexpr (ROUND == 4u) {
    using C = RowChunks<4>;
    for (uint32_t row = threadIdx.x; row < kLaneRows / 2u; row += blockDim.x)
      scaled[row] = f128_mul(w.low[row % C::WIDTH], w.high[row / C::WIDTH]);
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < C::FIELDS; e += blockDim.x)
      tables[e] = chunk_entry<4>(w.low, scaled, e);
  } else {
    using C = RowChunks<5>;
    for (uint32_t e = threadIdx.x; e < C::FIELDS; e += blockDim.x)
      tables[e] = chunk_entry<5>(w.low, scaled, e);
  }
  __syncthreads();
}

// Checked resident round 0 without irregular patches: 1 accumulator (`lead` only) + `RoundSink`.
__global__ void __launch_bounds__(kBlockThreads, 2)
    bje_outer_rows0_resident_kernel(OuterRowArgs args) {
  __shared__ RowWeights weights;
  __shared__ F128 tables[kRowLookupFields];
  __shared__ F128 high_theta;
  init_row_weights(args, weights);
  if (threadIdx.x == 0u) high_theta = f128_mul(weights.high[0], weights.theta);
  for (uint32_t e = threadIdx.x; e < kRowLookupFields; e += blockDim.x)
    tables[e] = high_byte_entry(weights.high, e);
  __syncthreads();

  constexpr uint8_t skip = kFlagIrregular | kFlagZero | kFlagConstA | kFlagConstB;
  F128 sums[1] = {{0, 0}};
  const uint64_t lo_size = uint64_t(1) << args.eq_lo_bits;
  if (args.eq_lo_bits >= 8u && (args.cycles & (lo_size - 1ull)) == 0ull) {
    const uint64_t hi_tiles = args.cycles >> args.eq_lo_bits;
    for (uint64_t h = blockIdx.x; h < hi_tiles; h += args.regular_blocks) {
      F128Accumulator acc;
      const uint64_t base = h << args.eq_lo_bits;
      for (uint64_t lo = threadIdx.x; lo < lo_size; lo += kBlockThreads) {
        const uint64_t c = base + lo;
        const uint8_t flag = __ldg(args.flags + c);
        if (flag & skip) continue;
        const ulonglong2 ab = __ldg(reinterpret_cast<const ulonglong2*>(args.words) + c);
        const F128 e_lo = load_nc(args.cycle_eq + args.eq_lo_offset + lo);
        acc.add(e_lo, checked_row_leading(tables, high_theta, uint64_t(ab.x), uint64_t(ab.y),
                                          (flag & kFlagRightKey) != 0u));
      }
      const F128 tile = acc.reduce();
      if ((tile.lo | tile.hi) != 0ull) {
        const F128 e_hi = load_nc(args.cycle_eq + args.eq_hi_offset + h);
        sums[0] = f128_add(sums[0], f128_mul(tile, e_hi));
      }
    }
  } else {
    F128Accumulator acc;
    const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(args.regular_blocks) * blockDim.x;
    for (uint64_t c = gtid; c < args.cycles; c += stride) {
      const uint8_t flag = __ldg(args.flags + c);
      if (flag & skip) continue;
      const ulonglong2 ab = __ldg(reinterpret_cast<const ulonglong2*>(args.words) + c);
      const F128 w = split_weight(args.cycle_eq, args.eq_lo_offset, args.eq_hi_offset,
                                  args.eq_lo_bits, c);
      acc.add(w, checked_row_leading(tables, high_theta, uint64_t(ab.x), uint64_t(ab.y),
                                     (flag & kFlagRightKey) != 0u));
    }
    sums[0] = acc.reduce();
  }
  if (grid_xor_cta<1>(sums, args.sink.partials, &args.sink.state->arrival_counter)) {
    finish_round_sink<1>(args.sink, sums);
  }
}

template <uint32_t ROUND, bool AT_ONE>
static __device__ __noinline__ void outer_rows_patch_pass(const OuterRowArgs* args_ptr,
                                                          const RowWeights* weights, F128* s_sums) {
  constexpr int kAccs = AT_ONE ? 3 : 2;
  const OuterRowArgs& args = *args_ptr;
  F128 acc[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) acc[k] = {0, 0};
  const uint32_t width = 1u << ROUND;
  const uint32_t above = (kLaneRows / 2u) / width;
  const uint64_t p_tid = uint64_t(blockIdx.x - args.regular_blocks) * blockDim.x + threadIdx.x;
  const uint64_t p_stride = uint64_t(args.patch_blocks) * blockDim.x;
  const FieldOps ops{};
  for (uint64_t p = p_tid; p < args.patch_count; p += p_stride) {
    const F128* patch = args.patches + kRowPatchFields * p;
    const uint64_t c = patch[0].lo;
    if (c >= args.cycles) continue;
    F128 cycle_m[kAccs];
#pragma unroll
    for (int k = 0; k < kAccs; ++k) cycle_m[k] = {0, 0};
#pragma unroll 1
    for (uint32_t y = 0; y < above; ++y) {
      F128 z[3] = {{0, 0}, {0, 0}, {0, 0}}, o[3] = {{0, 0}, {0, 0}, {0, 0}};
#pragma unroll 1
      for (int lane = 0; lane < 3; ++lane) {
        const F128* rows = patch + 1u + kLaneRows * lane + 2u * y * width;
#pragma unroll 1
        for (uint32_t x = 0; x < width; ++x) {
          const F128 lw = weights->low[x];
          z[lane] = f128_add(z[lane], f128_mul(lw, load_nc(rows + x)));
          o[lane] = f128_add(o[lane], f128_mul(lw, load_nc(rows + width + x)));
        }
      }
      const F128 hw = weights->high[y];
      const F128 a_p[2] = {z[0], o[0]}, b_p[2] = {z[1], o[1]}, c_p[2] = {z[2], o[2]};
      F128 pm[kAccs];
      if constexpr (AT_ONE) bje_recipe::spartan_outer_moments_at_one(ops, a_p, b_p, c_p, pm);
      else bje_recipe::spartan_outer_moments(ops, a_p, b_p, c_p, pm);
#pragma unroll
      for (int k = 0; k < kAccs; ++k) cycle_m[k] = f128_add(cycle_m[k], f128_mul(hw, pm[k]));
    }
    const F128 w =
        split_weight(args.cycle_eq, args.eq_lo_offset, args.eq_hi_offset, args.eq_lo_bits, c);
#pragma unroll
    for (int k = 0; k < kAccs; ++k) acc[k] = f128_add(acc[k], f128_mul(w, cycle_m[k]));
  }
  block_reduce<kAccs>(acc);
  if (threadIdx.x == 0u) {
#pragma unroll
    for (int k = 0; k < kAccs; ++k) s_sums[k] = acc[k];
  }
}

template <uint32_t ROUND, bool AT_ONE>
static __device__ __noinline__ void outer_rows_untiled_pass(const OuterRowArgs* args_ptr,
                                                            const RowWeights* weights,
                                                            const F128* tables, F128 high_theta,
                                                            F128* s_sums) {
  constexpr int kAccs = AT_ONE ? 3 : 2;
  const OuterRowArgs& args = *args_ptr;
  const bool resident = args.resident_words != 0u;
  const uint8_t skip =
      kFlagIrregular | (resident ? (kFlagZero | kFlagConstA | kFlagConstB) : 0u);
  F128 acc[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) acc[k] = {0, 0};
  const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(args.regular_blocks) * blockDim.x;
  for (uint64_t c = gtid; c < args.cycles; c += stride) {
    const uint8_t flag = __ldg(args.flags + c);
    if (flag & skip) continue;
    uint64_t words[3];
    row_words(args.words, c, resident, words);
    const uint64_t a = words[0], b = words[1], cw = words[2];
    const bool rk = (flag & kFlagRightKey) != 0u;
    const bool lt = (flag & kFlagLessThan) != 0u;
    F128 m[kAccs];
    if constexpr (ROUND == 0u) {
      row_cycle_first<AT_ONE>(tables, high_theta, a, b, cw, rk, lt, m);
    } else if constexpr (ROUND <= 3u) {
      row_cycle_pairs<ROUND, AT_ONE>(tables, high_theta, a, b, cw, rk, lt, m, resident);
    } else if constexpr (ROUND == 4u) {
      row_cycle_chunks<4, AT_ONE>(tables, tables + RowChunks<4>::SCALED, weights->theta,
                                  high_theta, a, b, cw, rk, lt, m);
    } else {
      row_cycle_chunks<5, AT_ONE>(tables, tables, weights->theta, weights->theta, a, b, cw, rk, lt,
                                  m);
    }
    const F128 w =
        split_weight(args.cycle_eq, args.eq_lo_offset, args.eq_hi_offset, args.eq_lo_bits, c);
#pragma unroll
    for (int k = 0; k < kAccs; ++k) acc[k] = f128_add(acc[k], f128_mul(w, m[k]));
  }
  block_reduce<kAccs>(acc);
  if (threadIdx.x == 0u) {
#pragma unroll
    for (int k = 0; k < kAccs; ++k) s_sums[k] = acc[k];
  }
}

struct OuterDirectAcc {
  F128 v{0, 0};
  __device__ __forceinline__ void add(F128 w, F128 x) { v = f128_add(v, f128_mul(w, x)); }
  __device__ __forceinline__ F128 reduce() const { return v; }
};

template <bool DEFERRED>
struct OuterAccSelect {
  using Type = F128Accumulator;
};

template <>
struct OuterAccSelect<false> {
  using Type = OuterDirectAcc;
};

// Unified regular + irregular-patch row round kernel ending directly in `RoundSink`.
template <uint32_t ROUND, bool AT_ONE>
__global__ void __launch_bounds__(kBlockThreads, AT_ONE ? 1 : 2)
    bje_outer_rows_kernel(OuterRowArgs args) {
  constexpr int kAccs = AT_ONE ? 3 : 2;
  using TileAcc = typename OuterAccSelect<!AT_ONE>::Type;
  __shared__ RowWeights weights;
  __shared__ F128 scaled[row_scratch_fields(ROUND)];
  __shared__ F128 tables[row_table_fields(ROUND)];
  __shared__ F128 high_theta;
  __shared__ OuterRowArgs s_args;
  __shared__ F128 s_sums[kAccs];
  init_row_weights(args, weights);
  if (threadIdx.x == 0u) s_args = args;
  if (threadIdx.x < uint32_t(kAccs)) s_sums[threadIdx.x] = {0, 0};
  const bool is_patch_block = blockIdx.x >= args.regular_blocks;
  if (!is_patch_block) {
    if (threadIdx.x == 0u) high_theta = f128_mul(weights.high[0], weights.theta);
    build_row_tables<ROUND>(weights, high_theta, scaled, tables, args.resident_words != 0u);
  } else {
    __syncthreads();
  }

  if (!is_patch_block) {
    const uint64_t lo_size = uint64_t(1) << args.eq_lo_bits;
    if (args.eq_lo_bits >= 8u && (args.cycles & (lo_size - 1ull)) == 0ull) {
      const bool resident = args.resident_words != 0u;
      const uint8_t skip =
          kFlagIrregular | (resident ? (kFlagZero | kFlagConstA | kFlagConstB) : 0u);
      const uint64_t hi_tiles = args.cycles >> args.eq_lo_bits;
      for (uint64_t h = blockIdx.x; h < hi_tiles; h += args.regular_blocks) {
        TileAcc tile_acc[kAccs];
        const uint64_t base = h << args.eq_lo_bits;
        for (uint64_t lo = threadIdx.x; lo < lo_size; lo += kBlockThreads) {
          const uint64_t c = base + lo;
          const uint8_t flag = __ldg(args.flags + c);
          if (flag & skip) continue;
          uint64_t words[3];
          row_words(args.words, c, resident, words);
          const uint64_t a = words[0], b = words[1], cw = words[2];
          const bool rk = (flag & kFlagRightKey) != 0u;
          const bool lt = (flag & kFlagLessThan) != 0u;
          F128 m[kAccs];
          if constexpr (ROUND == 0u) {
            row_cycle_first<AT_ONE>(tables, high_theta, a, b, cw, rk, lt, m);
          } else if constexpr (ROUND <= 3u) {
            row_cycle_pairs<ROUND, AT_ONE>(tables, high_theta, a, b, cw, rk, lt, m, resident);
          } else if constexpr (ROUND == 4u) {
            row_cycle_chunks<4, AT_ONE>(tables, tables + RowChunks<4>::SCALED, weights.theta,
                                        high_theta, a, b, cw, rk, lt, m);
          } else {
            row_cycle_chunks<5, AT_ONE>(tables, tables, weights.theta, weights.theta, a, b, cw, rk,
                                        lt, m);
          }
          const F128 e_lo = load_nc(args.cycle_eq + args.eq_lo_offset + lo);
#pragma unroll
          for (int k = 0; k < kAccs; ++k) tile_acc[k].add(e_lo, m[k]);
        }
        F128 tv[kAccs];
#pragma unroll
        for (int k = 0; k < kAccs; ++k) tv[k] = tile_acc[k].reduce();
        block_reduce<kAccs>(tv);
        if (threadIdx.x == 0u) {
          const F128 e_hi = load_nc(args.cycle_eq + args.eq_hi_offset + h);
#pragma unroll
          for (int k = 0; k < kAccs; ++k) {
            if ((tv[k].lo | tv[k].hi) != 0ull) s_sums[k] = f128_add(s_sums[k], f128_mul(tv[k], e_hi));
          }
        }
      }
    } else {
      outer_rows_untiled_pass<ROUND, AT_ONE>(&s_args, &weights, tables, high_theta, s_sums);
    }
  } else {
    outer_rows_patch_pass<ROUND, AT_ONE>(&s_args, &weights, s_sums);
  }
  __syncthreads();

  F128 sums[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) sums[k] = (threadIdx.x == 0u) ? s_sums[k] : F128{0, 0};
  if (grid_xor_cta<kAccs>(sums, args.sink.partials, &args.sink.state->arrival_counter)) {
    finish_round_sink<kAccs>(args.sink, sums);
  }
}

// --- Decoded cycle rounds 0 and 1 ---

struct OuterDecodeArgs {
  const uint64_t* words;
  const uint8_t* flags;
  const F128* patches;
  const F128* eq;
  F128* out[3];
  uint64_t eq_lo_offset;
  uint64_t eq_hi_offset;
  uint64_t cycles;
  uint64_t patch_count;
  uint64_t pairs;
  uint32_t eq_lo_bits;
  uint32_t cycle_round;
  uint32_t challenge_slot;
  uint32_t resident_words;
  uint32_t bound_slots[kRowVars];
  RoundSink sink;
};
static_assert(sizeof(OuterDecodeArgs) == 224);

struct DecodeWeights {
  F128 low[kLaneRows];
  F128 theta;
  F128 bytes[kDecodeLookupFields];
};

__device__ __forceinline__ void init_decode_weights(const OuterDecodeArgs& args, DecodeWeights& w) {
  __shared__ F128 bound[kRowVars];
  if (threadIdx.x == 0u) {
    for (uint32_t k = 0; k < kRowVars; ++k) bound[k] = args.sink.data[args.bound_slots[k]];
    build_eq_small(w.low, bound, kRowVars);
    w.theta = f128_mul(w.low[0], F128{kTheta4, 0});
  }
  __syncthreads();
  for (uint32_t e = threadIdx.x; e < kDecodeLookupFields; e += blockDim.x) {
    const uint32_t base = 8u * (e >> 8), bits = e & 255u;
    F128 v = {0, 0};
    for (uint32_t i = 0; i < 8u; ++i)
      if ((bits >> i) & 1u) v = f128_add(v, w.low[base + i]);
    w.bytes[e] = v;
  }
  __syncthreads();
}

template <bool PATCHES>
__device__ __forceinline__ void decode_cycle(const OuterDecodeArgs& args, const DecodeWeights& w,
                                             uint64_t c, uint8_t flag, F128 (&out)[3]) {
  if constexpr (PATCHES) {
    if (flag & kFlagIrregular) {
      uint64_t lo = 0, hi = args.patch_count;
      while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2u;
        if (args.patches[kRowPatchFields * mid].lo < c) lo = mid + 1u;
        else hi = mid;
      }
      const bool found = lo < args.patch_count && args.patches[kRowPatchFields * lo].lo == c;
#pragma unroll 1
      for (int lane = 0; lane < 3; ++lane) {
        F128 v = {0, 0};
        if (found) {
          const F128* rows = args.patches + kRowPatchFields * lo + 1u + kLaneRows * lane;
#pragma unroll 1
          for (uint32_t x = 0; x < kLaneRows; ++x)
            v = f128_add(v, f128_mul(w.low[x], load_nc(rows + x)));
        }
        out[lane] = v;
      }
      return;
    }
  }
  if (args.resident_words) {
    if (flag & kFlagZero) {
      out[0] = out[1] = out[2] = {0, 0};
      return;
    }
    const ulonglong2 ab = __ldg(reinterpret_cast<const ulonglong2*>(args.words) + c);
    lift_resident(w.bytes, w.theta, uint64_t(ab.x), uint64_t(ab.y), flag, out);
    return;
  }
  const uint64_t* src = args.words + 3u * c;
#pragma unroll
  for (int lane = 0; lane < 3; ++lane) out[lane] = lift64(w.bytes, ldg_u64(src + lane));
  if (flag & kFlagRightKey) out[1] = f128_add(out[1], w.theta);
  if (flag & kFlagLessThan) out[2] = f128_add(out[2], w.theta);
}

template <bool BIND, bool PATCHES, bool AT_ONE>
static __device__ __noinline__ void outer_decode_untiled_pass(const OuterDecodeArgs* s_args,
                                                              const DecodeWeights* weights,
                                                              F128 r, F128* s_sums) {
  constexpr int kAccs = AT_ONE ? 3 : 2;
  const OuterDecodeArgs& args = *s_args;
  const bool has_out = args.out[0] != nullptr;
  const FieldOps ops{};
  F128 acc[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) acc[k] = {0, 0};
  const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = gtid; i < args.pairs; i += stride) {
    const uint64_t first = (BIND ? 4u : 2u) * i;
    const uint32_t fl = BIND ? __ldg(reinterpret_cast<const uint32_t*>(args.flags + first))
                             : __ldg(reinterpret_cast<const uint16_t*>(args.flags + first));
    constexpr uint32_t zero_mask = (BIND ? 0x01010101u : 0x0101u) * kFlagZero;
    const bool all_zero = (args.resident_words != 0u) && ((fl & zero_mask) == zero_mask);
    F128 z[3], o[3];
    if (all_zero) {
#pragma unroll
      for (int lane = 0; lane < 3; ++lane) z[lane] = o[lane] = {0, 0};
    } else if constexpr (BIND) {
      F128 tmp[3];
      decode_cycle<PATCHES>(args, *weights, first, uint8_t(fl), z);
      decode_cycle<PATCHES>(args, *weights, first + 1u, uint8_t(fl >> 8), tmp);
#pragma unroll
      for (int lane = 0; lane < 3; ++lane) z[lane] = bind_linear(z[lane], tmp[lane], r);
      decode_cycle<PATCHES>(args, *weights, first + 2u, uint8_t(fl >> 16), o);
      decode_cycle<PATCHES>(args, *weights, first + 3u, uint8_t(fl >> 24), tmp);
#pragma unroll
      for (int lane = 0; lane < 3; ++lane) o[lane] = bind_linear(o[lane], tmp[lane], r);
    } else {
      decode_cycle<PATCHES>(args, *weights, first, uint8_t(fl), z);
      decode_cycle<PATCHES>(args, *weights, first + 1u, uint8_t(fl >> 8), o);
    }
    if (has_out) {
#pragma unroll
      for (int lane = 0; lane < 3; ++lane) {
        args.out[lane][2u * i] = z[lane];
        args.out[lane][2u * i + 1u] = o[lane];
      }
    }
    if (all_zero) continue;
    const F128 a_p[2] = {z[0], o[0]}, b_p[2] = {z[1], o[1]}, c_p[2] = {z[2], o[2]};
    F128 m[kAccs];
    if constexpr (AT_ONE) bje_recipe::spartan_outer_moments_at_one(ops, a_p, b_p, c_p, m);
    else bje_recipe::spartan_outer_moments(ops, a_p, b_p, c_p, m);
    const F128 w = split_weight(args.eq, args.eq_lo_offset, args.eq_hi_offset, args.eq_lo_bits, i);
#pragma unroll
    for (int k = 0; k < kAccs; ++k) acc[k] = f128_add(acc[k], f128_mul(w, m[k]));
  }
  block_reduce<kAccs>(acc);
  if (threadIdx.x == 0u) {
#pragma unroll
    for (int k = 0; k < kAccs; ++k) s_sums[k] = acc[k];
  }
}

template <bool BIND, bool PATCHES, bool AT_ONE>
__global__ void __launch_bounds__(kBlockThreads, 2) bje_outer_decode_kernel(OuterDecodeArgs args) {
  constexpr int kAccs = AT_ONE ? 3 : 2;
  using TileAcc = typename OuterAccSelect<!AT_ONE>::Type;
  __shared__ DecodeWeights weights;
  __shared__ OuterDecodeArgs s_args;
  __shared__ F128 s_sums[kAccs];
  if (threadIdx.x == 0u) s_args = args;
  if (threadIdx.x < uint32_t(kAccs)) s_sums[threadIdx.x] = {0, 0};
  init_decode_weights(args, weights);
  const F128 r = BIND ? load_nc(args.sink.data + args.challenge_slot) : F128{0, 0};
  const uint64_t lo_size = uint64_t(1) << args.eq_lo_bits;
  if (args.eq_lo_bits >= 8u && (args.pairs & (lo_size - 1ull)) == 0ull) {
    const bool has_out = args.out[0] != nullptr;
    const FieldOps ops{};
    const uint64_t hi_tiles = args.pairs >> args.eq_lo_bits;
    for (uint64_t h = blockIdx.x; h < hi_tiles; h += gridDim.x) {
      TileAcc tile_acc[kAccs];
      const uint64_t base = h << args.eq_lo_bits;
      for (uint64_t lo = threadIdx.x; lo < lo_size; lo += kBlockThreads) {
        const uint64_t i = base + lo;
        const uint64_t first = (BIND ? 4u : 2u) * i;
        const uint32_t fl = BIND ? __ldg(reinterpret_cast<const uint32_t*>(args.flags + first))
                                 : __ldg(reinterpret_cast<const uint16_t*>(args.flags + first));
        constexpr uint32_t zero_mask = (BIND ? 0x01010101u : 0x0101u) * kFlagZero;
        const bool all_zero = (args.resident_words != 0u) && ((fl & zero_mask) == zero_mask);
        F128 z[3], o[3];
        if (all_zero) {
#pragma unroll
          for (int lane = 0; lane < 3; ++lane) z[lane] = o[lane] = {0, 0};
        } else if constexpr (BIND) {
          F128 tmp[3];
          decode_cycle<PATCHES>(args, weights, first, uint8_t(fl), z);
          decode_cycle<PATCHES>(args, weights, first + 1u, uint8_t(fl >> 8), tmp);
#pragma unroll
          for (int lane = 0; lane < 3; ++lane) z[lane] = bind_linear(z[lane], tmp[lane], r);
          decode_cycle<PATCHES>(args, weights, first + 2u, uint8_t(fl >> 16), o);
          decode_cycle<PATCHES>(args, weights, first + 3u, uint8_t(fl >> 24), tmp);
#pragma unroll
          for (int lane = 0; lane < 3; ++lane) o[lane] = bind_linear(o[lane], tmp[lane], r);
        } else {
          decode_cycle<PATCHES>(args, weights, first, uint8_t(fl), z);
          decode_cycle<PATCHES>(args, weights, first + 1u, uint8_t(fl >> 8), o);
        }
        if (has_out) {
#pragma unroll
          for (int lane = 0; lane < 3; ++lane) {
            args.out[lane][2u * i] = z[lane];
            args.out[lane][2u * i + 1u] = o[lane];
          }
        }
        if (all_zero) continue;
        const F128 a_p[2] = {z[0], o[0]}, b_p[2] = {z[1], o[1]}, c_p[2] = {z[2], o[2]};
        F128 m[kAccs];
        if constexpr (AT_ONE) bje_recipe::spartan_outer_moments_at_one(ops, a_p, b_p, c_p, m);
        else bje_recipe::spartan_outer_moments(ops, a_p, b_p, c_p, m);
        const F128 e_lo = load_nc(args.eq + args.eq_lo_offset + lo);
#pragma unroll
        for (int k = 0; k < kAccs; ++k) tile_acc[k].add(e_lo, m[k]);
      }
      F128 tv[kAccs];
#pragma unroll
      for (int k = 0; k < kAccs; ++k) tv[k] = tile_acc[k].reduce();
      block_reduce<kAccs>(tv);
      if (threadIdx.x == 0u) {
        const F128 e_hi = load_nc(args.eq + args.eq_hi_offset + h);
#pragma unroll
        for (int k = 0; k < kAccs; ++k) {
          if ((tv[k].lo | tv[k].hi) != 0ull) s_sums[k] = f128_add(s_sums[k], f128_mul(tv[k], e_hi));
        }
      }
    }
  } else {
    outer_decode_untiled_pass<BIND, PATCHES, AT_ONE>(&s_args, &weights, r, s_sums);
  }
  __syncthreads();

  F128 sums[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) sums[k] = (threadIdx.x == 0u) ? s_sums[k] : F128{0, 0};
  if (grid_xor_cta<kAccs>(sums, args.sink.partials, &args.sink.state->arrival_counter)) {
    finish_round_sink<kAccs>(args.sink, sums);
  }
}

// --- `BindOrder::BitsLate`: bind cycles first, rows last (uses `[3][64 * len]` banks) ---
// Bank layout: `bank[lane][c * 64 + row]`. After `log_t` cycle rounds, binding
// the last 2 cycle entries leaves `[3][64]` which runs directly on `bje_tail_run`.

struct OuterBitsLateArgs {
  const uint64_t* words;
  const uint8_t* flags;
  const F128* patches;
  const F128* from[3];
  F128* to[3];
  const F128* eq;
  const F128* tau_rows;
  uint64_t eq_lo_offset;
  uint64_t eq_hi_offset;
  uint64_t cycles;
  uint64_t patch_count;
  uint64_t pairs;
  uint32_t eq_lo_bits;
  uint32_t mode;  // 0 = decode cycle 0 (from words/flags), 1 = fused cycle round, 2 = final cycle bind -> [3][64]
  uint32_t challenge_slot;
  uint32_t resident_words;
  RoundSink sink;
};
static_assert(sizeof(OuterBitsLateArgs) == 232);

__device__ __forceinline__ void unpack_cycle_row(const OuterBitsLateArgs& args, uint64_t c,
                                                 uint32_t row, F128 (&out)[3]) {
  if (c >= args.cycles) {
    out[0] = out[1] = out[2] = {0, 0};
    return;
  }
  const uint8_t flag = __ldg(args.flags + c);
  if (flag & kFlagIrregular) {
    uint64_t lo = 0, hi = args.patch_count;
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2u;
      if (args.patches[kRowPatchFields * mid].lo < c) lo = mid + 1u;
      else hi = mid;
    }
    if (lo < args.patch_count && args.patches[kRowPatchFields * lo].lo == c) {
      const F128* patch = args.patches + kRowPatchFields * lo + 1u;
      out[0] = load_nc(patch + row);
      out[1] = load_nc(patch + kLaneRows + row);
      out[2] = load_nc(patch + 2u * kLaneRows + row);
    } else {
      out[0] = out[1] = out[2] = {0, 0};
    }
    return;
  }
  if (args.resident_words) {
    if (flag & kFlagZero) {
      out[0] = out[1] = out[2] = {0, 0};
      return;
    }
    const ulonglong2 ab = __ldg(reinterpret_cast<const ulonglong2*>(args.words) + c);
    const uint64_t aw = uint64_t(ab.x), bw = uint64_t(ab.y);
    const bool ca = (flag & kFlagConstA) != 0u, cb = (flag & kFlagConstB) != 0u;
    const uint64_t a_bit = ca ? (aw & 1u) : ((aw >> row) & 1u);
    const uint64_t b_bit = cb ? (bw & 1u) : ((bw >> row) & 1u);
    const uint64_t rk = (row == 0u && (flag & kFlagRightKey)) ? kTheta4 : 0u;
    out[0] = {a_bit, 0};
    out[1] = {b_bit ^ rk, 0};
    out[2] = {ca ? (a_bit ? (b_bit ^ rk) : 0u) : (a_bit & b_bit), 0};
    return;
  }
  uint64_t w[3];
  row_words(args.words, c, false, w);
  out[0] = {(w[0] >> row) & 1u, 0};
  out[1] = {((w[1] >> row) & 1u) ^ ((row == 0u && (flag & kFlagRightKey)) ? kTheta4 : 0u), 0};
  out[2] = {((w[2] >> row) & 1u) ^ ((row == 0u && (flag & kFlagLessThan)) ? kTheta4 : 0u), 0};
}

template <bool AT_ONE>
__global__ void __launch_bounds__(kBlockThreads, 2)
    bje_outer_bits_late_kernel(OuterBitsLateArgs args) {
  constexpr int kAccs = AT_ONE ? 3 : 2;
  if (args.mode == 2u) {
    const F128 r = load_nc(args.sink.data + args.challenge_slot);
    if (blockIdx.x == 0u && threadIdx.x < kLaneRows) {
      const uint32_t row = threadIdx.x;
#pragma unroll
      for (int lane = 0; lane < 3; ++lane) {
        args.to[lane][row] =
            bind_linear(load_nc(args.from[lane] + row), load_nc(args.from[lane] + kLaneRows + row), r);
      }
    }
    return;
  }

  __shared__ F128 eq_row[kLaneRows];
  if (threadIdx.x == 0u) build_eq_small(eq_row, args.tau_rows, kRowVars);
  __syncthreads();

  const FieldOps ops{};
  const bool do_bind = args.mode == 1u;
  const F128 r = do_bind ? load_nc(args.sink.data + args.challenge_slot) : F128{0, 0};
  const bool write_out = args.to[0] != nullptr;
  F128Accumulator acc[kAccs];

  const uint64_t total = args.pairs * kLaneRows;
  const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t idx = gtid; idx < total; idx += stride) {
    const uint64_t pair = idx >> kRowVars;
    const uint32_t row = uint32_t(idx & (kLaneRows - 1u));
    F128 z[3], o[3];
    if (args.mode == 0u) {
      unpack_cycle_row(args, 2u * pair, row, z);
      unpack_cycle_row(args, 2u * pair + 1u, row, o);
    } else {
      const uint64_t base = (4u * pair) * kLaneRows + row;
#pragma unroll
      for (int lane = 0; lane < 3; ++lane) {
        z[lane] = bind_linear(load_nc(args.from[lane] + base),
                              load_nc(args.from[lane] + base + kLaneRows), r);
        o[lane] = bind_linear(load_nc(args.from[lane] + base + 2u * kLaneRows),
                              load_nc(args.from[lane] + base + 3u * kLaneRows), r);
      }
    }
    if (write_out) {
      const uint64_t dst = (2u * pair) * kLaneRows + row;
#pragma unroll
      for (int lane = 0; lane < 3; ++lane) {
        args.to[lane][dst] = z[lane];
        args.to[lane][dst + kLaneRows] = o[lane];
      }
    }
    const F128 wc = split_weight(args.eq, args.eq_lo_offset, args.eq_hi_offset, args.eq_lo_bits,
                                 pair);
    const F128 w = f128_mul(wc, eq_row[row]);
    const F128 a_p[2] = {z[0], o[0]}, b_p[2] = {z[1], o[1]}, c_p[2] = {z[2], o[2]};
    F128 m[kAccs];
    if constexpr (AT_ONE) bje_recipe::spartan_outer_moments_at_one(ops, a_p, b_p, c_p, m);
    else bje_recipe::spartan_outer_moments(ops, a_p, b_p, c_p, m);
#pragma unroll
    for (int k = 0; k < kAccs; ++k) acc[k].add(w, m[k]);
  }

  F128 sums[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) sums[k] = acc[k].reduce();
  if (grid_xor_cta<kAccs>(sums, args.sink.partials, &args.sink.state->arrival_counter)) {
    finish_round_sink<kAccs>(args.sink, sums);
  }
}

}  // namespace bje

extern "C" int bje_outer_rows(const bje::OuterRowArgs* args, void* stream) {
  if (!args || args->round >= bje::kRowVars || args->regular_blocks == 0u || !args->sink.state) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned blocks = args->regular_blocks + args->patch_blocks;
  const bool at_one = (args->sink.flags & bje::kSinkAtOne) != 0u;
  if (args->round == 0u && args->resident_words && args->patch_blocks == 0u &&
      args->sink.mode == bje::kSinkGruenResidentZero) {
    bje::bje_outer_rows0_resident_kernel<<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    return int(cudaGetLastError());
  }
  switch (args->round) {
    case 0:
      if (at_one) bje::bje_outer_rows_kernel<0, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_rows_kernel<0, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      break;
    case 1:
      if (at_one) bje::bje_outer_rows_kernel<1, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_rows_kernel<1, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      break;
    case 2:
      if (at_one) bje::bje_outer_rows_kernel<2, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_rows_kernel<2, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      break;
    case 3:
      if (at_one) bje::bje_outer_rows_kernel<3, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_rows_kernel<3, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      break;
    case 4:
      if (at_one) bje::bje_outer_rows_kernel<4, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_rows_kernel<4, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      break;
    default:
      if (at_one) bje::bje_outer_rows_kernel<5, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_rows_kernel<5, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      break;
  }
  return int(cudaGetLastError());
}

extern "C" int bje_outer_decode(const bje::OuterDecodeArgs* args, void* stream) {
  if (!args || args->cycle_round > 1u || args->sink.blocks == 0u || !args->sink.state) {
    return int(cudaErrorInvalidValue);
  }
  const auto s = cudaStream_t(stream);
  const unsigned blocks = args->sink.blocks;
  const bool at_one = (args->sink.flags & bje::kSinkAtOne) != 0u;
  const bool patches = args->patch_count != 0u;
  if (args->cycle_round == 0u) {
    if (patches) {
      if (at_one) bje::bje_outer_decode_kernel<false, true, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_decode_kernel<false, true, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    } else {
      if (at_one) bje::bje_outer_decode_kernel<false, false, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_decode_kernel<false, false, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    }
  } else {
    if (patches) {
      if (at_one) bje::bje_outer_decode_kernel<true, true, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_decode_kernel<true, true, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    } else {
      if (at_one) bje::bje_outer_decode_kernel<true, false, true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_outer_decode_kernel<true, false, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    }
  }
  return int(cudaGetLastError());
}

extern "C" int bje_outer_bits_late(const bje::OuterBitsLateArgs* args, void* stream) {
  if (!args || args->mode > 2u || !args->sink.state) return int(cudaErrorInvalidValue);
  const auto s = cudaStream_t(stream);
  if (args->mode == 2u) {
    bje::bje_outer_bits_late_kernel<false><<<1, bje::kBlockThreads, 0, s>>>(*args);
    return int(cudaGetLastError());
  }
  const unsigned blocks = args->sink.blocks;
  if (blocks == 0u) return int(cudaErrorInvalidValue);
  const bool at_one = (args->sink.flags & bje::kSinkAtOne) != 0u;
  if (at_one) bje::bje_outer_bits_late_kernel<true><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  else bje::bje_outer_bits_late_kernel<false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  return int(cudaGetLastError());
}
