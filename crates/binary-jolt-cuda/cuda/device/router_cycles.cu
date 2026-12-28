// Folded `router.cycles` rounds: the five native weighted members lifted from the
// resident trace words, the message that combines them, and the terminal binds. `src/device/schedule/router_cycles.rs`
// declares the argument layouts and `router_cycles/model.rs` mirrors every kernel
// on the host for the fake-driver parity tests.
//
// Columns are the five sources in shape order, the eight selector factors in
// factor order, then the additive column. Round k pairs entries 2p and 2p + 1 of
// the column bound by k challenges; the decoded rounds (k <= first write) bind
// those challenges on the fly over 2^k cycles per entry, loading 32 consecutive
// cycles per warp for unit-stride coalesced global reads and staging 4 KiB
// nibble-lift and scaled-factor tables in shared memory.

#include "launch.cuh"
#include "router_slots/selector.cuh"

namespace bjg {

constexpr unsigned kRcThreads = 128;
constexpr unsigned kRcWarps = kRcThreads / 32;
constexpr unsigned kRcFastThreads = 256;
constexpr unsigned kRcFastWarps = kRcFastThreads / 32;
constexpr unsigned kWordTables = 6;
constexpr uint32_t kEpHashSize = 2048;
constexpr uint32_t kEpHashMask = kEpHashSize - 1u;
constexpr int kShapes = 5;
constexpr int kFactors = 8;
constexpr int kColumns = kShapes + kFactors + 1;
constexpr int kMaxWords = 8;
constexpr int kMaxDigits = 32;
constexpr int kDecoded = 3;
constexpr int kReply = 5;
constexpr int kMaxLogT = 31;
constexpr int kOpeningsPerOp = 32;
constexpr int kBytecodeWords = 4;
constexpr int kEndpointWords = kMaxWords + kBytecodeWords;
constexpr int kScannedFields = kEndpointWords + 3;
constexpr int kEndpointRowStride = kBytecodeWords + 1;
constexpr int kFactorCacheLen = 257;
constexpr uint32_t kRcSmemFactors = 256;
// `Failure::RoundSum` in the schedule receipt (`SchedulePlan::receipt`).
constexpr uint64_t kRoundSum = 2;

// Run-state fields, as `state` in `router_cycles.rs`.
constexpr int kScale = 0;
constexpr int kInverse = 8;
constexpr int kAdditive = 16;
constexpr int kActive = 18;
constexpr int kScalar = 19;
constexpr int kClaim = 20;
constexpr int kMessage = 21;
constexpr int kPartials = kMessage + 6;
constexpr int kFactorCache = kPartials + kReply * kMaxBlocks;
constexpr int kRCycleInv = kFactorCache + kFactors * kFactorCacheLen;
constexpr int kBivarFields = kReply * kReply;

// `ImageArgs` in `router_cycles/image.rs`.
struct RcImage {
  uint64_t bytes, coefficients, rows, row_count, endpoints, count_weights;
  uint64_t digit_tables[kMaxDigits];
  uint64_t factor_tables[kFactors];
  uint32_t digit_lens[kMaxDigits];
  uint32_t factor_lens[kFactors];
  uint32_t factor_digit[kFactors];
  uint32_t sources[kShapes];
  uint32_t columns[kFactors];
  uint32_t word_terms[kMaxWords], digit_shapes[kMaxDigits];
  uint32_t words, digits, additive, selectors[kMaxDigits], inc_word, pad;
};

// `RoundArgs` in `router_cycles.rs`.
struct RcRoundArgs {
  uint64_t words[kMaxWords];
  uint64_t index, digits, flags, rows, cycles, image, state, eq, read, write, r_cycle;
  uint64_t draws[kDecoded];
  uint64_t pairs, prefix_pairs, read_last, read_stride, write_stride, lo_offset, hi_offset;
  uint64_t crossings[2], history_fault;
  uint32_t lo_bits, bound, decoded, blocks;
  RcImage layout;
};

// `ConfigureArgs` in `router_cycles.rs`.
struct RcConfigureArgs {
  uint64_t state, claims, image, r_cycle;
  uint64_t coefficients[kShapes];
  uint64_t factor_tables[kFactors];
  uint32_t factor_lens[kFactors];
  uint32_t kind[kFactors];
  uint32_t sources[kShapes];
  uint32_t additive_role, log_t, pad;
};

// `FinishArgs` in `router_cycles.rs`.
// `status` is the schedule's status field and `op` this round's op index: an
// inconsistent singular round fails the batch there, as the interpreter's own
// checks do.
struct RcFinishArgs {
  uint64_t state, r_cycle, out, bind, status, op;
  uint32_t blocks, round;
  uint64_t inv_a[2], inv_a1[2], a4[2];
};

// `EndpointArgs` in `router_cycles.rs`.
struct RcEndpointArgs {
  uint64_t words[kMaxWords], index, image, scratch, draws[kMaxLogT], cycles, prefix;
  uint64_t crossings[2], history_fault, hist, hist_cap;
  uint32_t words_len, blocks, log_t, skip_word_mask;
  RcImage layout;
};

// `TerminalArgs` in `router_cycles.rs`.
struct RcTerminalArgs {
  uint64_t bank, state, out, bind, stride, endpoint, image;
  uint32_t first, len, codes[kOpeningsPerOp];
  RcImage layout;
};

static_assert(sizeof(RcImage) == (6 + kMaxDigits + kFactors) * 8 +
              (5 + kShapes + 3 * kFactors + kMaxWords + 3 * kMaxDigits) * 4,
              "RcImage layout");
static_assert(sizeof(RcRoundArgs) == 32 * 8 + 4 * 4 + sizeof(RcImage), "RcRoundArgs layout");
static_assert(sizeof(RcConfigureArgs) == (4 + kShapes + kFactors) * 8 + (16 + kFactors) * 4,
              "RcConfigureArgs layout");
static_assert(sizeof(RcFinishArgs) == 6 * 8 + 2 * 4 + 6 * 8, "RcFinishArgs layout");
static_assert(sizeof(RcTerminalArgs) == 7 * 8 + (2 + kOpeningsPerOp) * 4 + sizeof(RcImage),
              "RcTerminalArgs layout");
static_assert(sizeof(RcEndpointArgs) == (kMaxWords + 10 + kMaxLogT) * 8 + 4 * 4 + sizeof(RcImage),
              "RcEndpointArgs layout");

__device__ __forceinline__ bool is_zero(F128 x) { return (x.lo | x.hi) == 0; }

__device__ __forceinline__ F128 rc_bind(F128 lo, F128 hi, F128 r, F128Mul mul) {
  const F128 delta = f128_add(lo, hi);
  return is_zero(delta) ? lo : f128_add(lo, mul(r, delta));
}

// Multiply by the polynomial indeterminate modulo x^128 + x^7 + x^2 + x + 1.
__device__ __forceinline__ F128 rc_mul_alpha(F128 d) {
  const uint64_t carry = uint64_t(0) - (d.hi >> 63);
  return {(d.lo << 1) ^ (carry & 0x87ull), (d.hi << 1) | (d.lo >> 63)};
}

__device__ __forceinline__ F128 load(uint64_t base, uint64_t index) {
  return reinterpret_cast<const F128*>(base)[index];
}

__device__ __forceinline__ void store(uint64_t base, uint64_t index, F128 value) {
  reinterpret_cast<F128*>(base)[index] = value;
}

__device__ __forceinline__ void rc_atomic_xor_f128(F128* dst, F128 val) {
  if (val.lo != 0) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo),
              static_cast<unsigned long long>(val.lo));
  }
  if (val.hi != 0) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi),
              static_cast<unsigned long long>(val.hi));
  }
}

// The omitted suffix starts at 2^low_bits. Its complement fixes all high bits to zero.
template <typename Draw>
__device__ F128 rc_suffix_mass(uint32_t bits, uint32_t low_bits, Draw draw, F128Mul mul) {
  const F128 one = {1, 0};
  F128 prefix = one;
  for (uint32_t bit = low_bits; bit < bits; ++bit) {
    prefix = mul(prefix, f128_add(one, draw(bit)));
  }
  return f128_add(one, prefix);
}

__device__ __forceinline__ uint64_t rc_spread32(uint32_t v) {
  uint64_t x = v;
  x = (x | (x << 16)) & 0x0000ffff0000ffffull;
  x = (x | (x << 8)) & 0x00ff00ff00ff00ffull;
  x = (x | (x << 4)) & 0x0f0f0f0f0f0f0f0full;
  x = (x | (x << 2)) & 0x3333333333333333ull;
  return (x | (x << 1)) & 0x5555555555555555ull;
}

__device__ __forceinline__ F128 rc_square(F128 x) {
  uint64_t c_lo = rc_spread32(uint32_t(x.lo));
  uint64_t c_hi = rc_spread32(uint32_t(x.lo >> 32));
  uint64_t d_lo = rc_spread32(uint32_t(x.hi));
  const uint64_t d_hi = rc_spread32(uint32_t(x.hi >> 32));
  d_lo ^= (d_hi >> 57) ^ (d_hi >> 62);
  c_hi ^= d_hi ^ (d_hi << 1) ^ (d_hi << 2) ^ (d_hi << 7);
  c_lo ^= d_lo ^ (d_lo << 1) ^ (d_lo << 2) ^ (d_lo << 7);
  c_hi ^= (d_lo >> 57) ^ (d_lo >> 62);
  return {c_lo, c_hi};
}

__device__ __forceinline__ F128 rc_sq_n(F128 x, int n) {
  for (int i = 0; i < n; ++i) x = rc_square(x);
  return x;
}

// x^(2^128 - 2) via Itoh-Tsujii chain (10 multiplies, 127 bitwise squarings).
__device__ F128 rc_inverse(F128 x, F128Mul mul) {
  const F128 a2 = mul(rc_square(x), x);
  const F128 a3 = mul(rc_square(a2), x);
  const F128 a6 = mul(rc_sq_n(a3, 3), a3);
  const F128 a12 = mul(rc_sq_n(a6, 6), a6);
  const F128 a15 = mul(rc_sq_n(a12, 3), a3);
  const F128 a30 = mul(rc_sq_n(a15, 15), a15);
  const F128 a60 = mul(rc_sq_n(a30, 30), a30);
  const F128 a63 = mul(rc_sq_n(a60, 3), a3);
  const F128 a126 = mul(rc_sq_n(a63, 63), a63);
  return rc_square(mul(rc_square(a126), x));
}

// Sums each lane over a `Warps * 32`-thread block; thread 0 holds the totals afterwards.
template <int N, unsigned Warps = kRcWarps>
__device__ __forceinline__ void rc_block_reduce(F128 (&v)[N]) {
  __shared__ F128 warp_sums[N][Warps];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < N; ++k) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v[k] = f128_add(v[k], shuffle_xor(v[k], offset));
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) warp_sums[k][warp] = v[k];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
      F128 s = {0, 0};
      for (unsigned w = 0; w < Warps; ++w) s = f128_add(s, warp_sums[k][w]);
      v[k] = s;
    }
  }
}

// Stages the 16x16 nibble lift table (4 KiB) from the linear 8x256 byte table.
__device__ __forceinline__ void rc_stage_nibble(F128* s_nibble, uint64_t image, uint64_t bytes) {
  for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) {
    const unsigned b = i >> 5;
    const unsigned hi = (i >> 4) & 1u;
    const unsigned v = i & 15u;
    s_nibble[i] = load(image, bytes + b * 256 + (hi ? (v << 4) : v));
  }
}

__device__ __forceinline__ F128 rc_lift_nibble(const F128* s_nibble, uint64_t word) {
  uint64_t lo = 0, hi = 0;
  if (uint32_t w0 = uint32_t(word)) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const F128 e = s_nibble[16 * n + ((w0 >> (4 * n)) & 15u)];
      lo ^= e.lo;
      hi ^= e.hi;
    }
  }
  if (uint32_t w1 = uint32_t(word >> 32)) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const F128 e = s_nibble[128 + 16 * n + ((w1 >> (4 * n)) & 15u)];
      lo ^= e.lo;
      hi ^= e.hi;
    }
  }
  return {lo, hi};
}

__device__ __forceinline__ uint32_t rc_digit(const RcRoundArgs& a, uint64_t cycle, uint32_t slot,
                                             uint64_t row_digits) {
  if (a.layout.endpoints) {
    return router_selector::column_digit(reinterpret_cast<const uint64_t*>(a.rows), a.cycles,
                                         a.layout.selectors[slot], cycle, row_digits);
  }
  const uint64_t at = cycle * a.layout.digits + slot;
  const uint64_t word = reinterpret_cast<const uint64_t*>(a.digits)[at >> 2];
  return uint32_t(word >> (16 * (at & 3))) & 0xffffu;
}

__device__ __forceinline__ uint64_t rc_endpoint_row(const RcImage& layout, uint32_t row) {
  return layout.endpoints + 1 + uint64_t(row) * kEndpointRowStride;
}

// The prefix ends with five recipes, each a constant and four word coefficients.
__global__ void rc_image(RcImage layout, const F128* program, F128* image, F128Mul mul) {
  __shared__ F128 s_nibble[256];
  rc_stage_nibble(s_nibble, reinterpret_cast<uint64_t>(image), layout.bytes);
  __syncthreads();
  const F128* recipes = image + layout.rows - kShapes * kEndpointRowStride;
  for (uint64_t row = global_thread(); row < layout.row_count; row += grid_stride()) {
    const F128 a = program[3 * row], b = program[3 * row + 1];
    const uint64_t words[kBytecodeWords] = {a.lo, a.hi, b.lo, b.hi};
    const uint64_t base = rc_endpoint_row(layout, uint32_t(row));
    F128 lifted[kBytecodeWords];
#pragma unroll
    for (int w = 0; w < kBytecodeWords; ++w) {
      lifted[w] = rc_lift_nibble(s_nibble, words[w]);
      image[base + w] = lifted[w];
    }
    image[base + kBytecodeWords] = program[3 * row + 2];
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      const F128* recipe = recipes + s * kEndpointRowStride;
      F128 value = recipe[0];
#pragma unroll
      for (int w = 0; w < kBytecodeWords; ++w) {
        if (!is_zero(recipe[w + 1])) value = f128_add(value, mul(recipe[w + 1], lifted[w]));
      }
      image[layout.rows + row * kShapes + s] = value;
    }
    if (row == 0) {
      const F128* variant = recipes + layout.sources[0] * kEndpointRowStride;
      image[layout.endpoints] = variant[0];
      const uint64_t end = layout.endpoints + 1 + layout.row_count * kEndpointRowStride;
#pragma unroll
      for (int w = 0; w < kBytecodeWords; ++w) image[end + w] = variant[w + 1];
    }
  }
}

// The entry at `index` of a register array, selected with constant indices so
// the array never spills to local memory.
__device__ __forceinline__ F128 rc_role(const F128 (&values)[kShapes], uint32_t index) {
  F128 out = {0, 0};
#pragma unroll
  for (int r = 0; r < kShapes; ++r) {
    if (index == uint32_t(r)) out = values[r];
  }
  return out;
}

struct RcRow {
  uint32_t index;
  uint64_t digits;
  bool exit;
};

__device__ __forceinline__ RcRow rc_row(const RcRoundArgs& a, uint64_t cycle) {
  const RcImage& L = a.layout;
  const uint32_t row = reinterpret_cast<const uint32_t*>(a.index)[cycle];
  const bool resident = L.endpoints && row < L.row_count;
  const uint64_t base = rc_endpoint_row(L, row);
  const F128 meta = resident ? load(a.image, base + kBytecodeWords) : F128{0, 0};
  const bool exit = L.additive && (L.endpoints
      ? (meta.hi & 1)
      : ((reinterpret_cast<const uint64_t*>(a.flags)[cycle >> 6] >> (cycle & 63)) & 1));
  return {row, meta.lo, exit};
}

__device__ __forceinline__ void rc_stage_factors(const RcRoundArgs& a, F128* s_factors,
                                                 uint32_t* s_fac_off, bool by_role) {
  if (threadIdx.x == 0) {
    uint32_t total = 0;
#pragma unroll
    for (int i = 0; i < kFactors; ++i) {
      const uint32_t f = by_role ? a.layout.columns[i] : uint32_t(i);
      const uint32_t len = a.layout.factor_lens[f];
      if (len <= kFactorCacheLen && total + len <= kRcSmemFactors) {
        s_fac_off[i] = total;
        total += len;
      } else {
        s_fac_off[i] = 0xffffffffu;
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kFactors; ++i) {
    const uint32_t off = s_fac_off[i];
    if (off != 0xffffffffu) {
      const uint32_t f = by_role ? a.layout.columns[i] : uint32_t(i);
      const uint32_t len = a.layout.factor_lens[f];
      for (uint32_t e = threadIdx.x; e < len; e += blockDim.x) {
        s_factors[off + e] = load(a.state, kFactorCache + uint64_t(f) * kFactorCacheLen + e);
      }
    }
  }
}

__device__ __forceinline__ F128 rc_factor_val(const RcRoundArgs& a, uint32_t f, uint32_t e,
                                              const F128* s_factors, uint32_t off, F128Mul mul) {
  const uint32_t len = a.layout.factor_lens[f];
  if (e == 0 || e >= len) return {0, 0};
  if (off != 0xffffffffu) return s_factors[off + e];
  return len <= kFactorCacheLen
      ? load(a.state, kFactorCache + uint64_t(f) * kFactorCacheLen + e)
      : mul(load(a.image, a.layout.factor_tables[f] + e), load(a.state, kScale + f));
}

__device__ __forceinline__ F128 rc_factor_cached(const RcRoundArgs& a, uint64_t cycle, RcRow row,
                                                 uint32_t f, const F128* s_factors, uint32_t off,
                                                 F128Mul mul) {
  const uint32_t e = rc_digit(a, cycle, a.layout.factor_digit[f], row.digits);
  return rc_factor_val(a, f, e, s_factors, off, mul);
}

constexpr uint32_t kAllShapes = (1u << kShapes) - 1;

__device__ void rc_sources_regs(const RcRoundArgs& a, uint64_t cycle, RcRow row, uint32_t mask,
                                const F128* s_nibble, F128 (&v)[kShapes], F128Mul mul) {
  const RcImage& L = a.layout;
  const uint64_t img = a.image;
  uint32_t word_mask = 0;
#pragma unroll
  for (int s = 0; s < kShapes; ++s) {
    v[s] = {0, 0};
    if (mask & (1u << s)) {
      word_mask |= 3u << (2 * s);
      if (row.index < L.row_count) v[s] = load(img, L.rows + uint64_t(row.index) * kShapes + s);
    }
  }
  for (uint32_t w = 0; w < L.words && w < kMaxWords; ++w) {
    const uint32_t terms = L.word_terms[w] & word_mask;
    if (terms == 0) continue;
    const uint64_t word = reinterpret_cast<const uint64_t*>(a.words[w])[cycle];
    if (word == 0) continue;
    const F128 lifted = rc_lift_nibble(s_nibble, word);
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      const uint32_t term = (terms >> (2 * s)) & 3;
      if (term == 1) v[s] = f128_add(v[s], lifted);
      if (term == 2) v[s] = f128_add(v[s], mul(load(img, L.coefficients + s * L.words + w), lifted));
    }
  }
  for (uint32_t k = 0; k < L.digits && k < kMaxDigits; ++k) {
    const uint32_t len = L.digit_lens[k];
    const uint32_t shapes = L.digit_shapes[k] & mask;
    if (shapes == 0) continue;
    const uint32_t e = rc_digit(a, cycle, k, row.digits);
    if (e >= len) continue;
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      if (shapes & (1u << s)) {
        v[s] = f128_add(v[s], load(img, L.digit_tables[k] + uint64_t(s) * len + e));
      }
    }
  }
  if (L.count_weights != 0 && (mask & (1u << L.sources[0])) != 0 &&
      (a.history_fault == 0 || *reinterpret_cast<const uint32_t*>(a.history_fault) == 0)) {
    const uint32_t variant = L.sources[0];
    F128 delta = {0, 0};
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      if (a.crossings[f] != 0 &&
          ((reinterpret_cast<const uint64_t*>(a.crossings[f])[cycle >> 6] >> (cycle & 63)) & 1ull) != 0) {
        delta = f128_add(delta, load(img, L.count_weights + f));
      }
    }
    if (!is_zero(delta)) {
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (variant == uint32_t(s)) v[s] = f128_add(v[s], delta);
      }
    }
  }
}

// Four consecutive fields of a later bind use separate 32-pair stripes.
__host__ __device__ __forceinline__ uint64_t rc_bank_index(uint64_t entry, uint64_t stride) {
  const uint64_t tile = stride < 128 ? stride : 128;
  const uint64_t mask = tile - 1;
  return tile < 4 ? entry : (entry & ~mask) + (entry & 3) * (tile / 4) + ((entry & mask) >> 2);
}

template <int bound>
__device__ __forceinline__ bool rc_need_q1(const RcRoundArgs& a) {
  // The finish kernel recovers q(1) from the running claim whenever l1 is nonzero.
  bool need_q1 = is_zero(load(a.r_cycle, 0)) || is_zero(load(a.state, kScalar));
  if constexpr (bound != 0) {
    constexpr int last = bound < 0 ? 0 : bound - 1;
    const F128 prev = load(a.r_cycle - sizeof(F128), 0);
    need_q1 |= is_zero(f128_add(f128_add(prev, F128{1, 0}), load(a.draws[last], 0)));
  }
  return need_q1;
}

__device__ __forceinline__ F128 rc_pair_weight(const RcRoundArgs& a, uint64_t p, uint64_t lo_mask,
                                               F128Mul mul, uint32_t first = 1) {
  return p == a.prefix_pairs
      ? rc_suffix_mass(__ffsll(a.pairs) - 1, __ffsll(p) - 1,
                       [&](uint32_t bit) { return load(a.r_cycle, first + bit); }, mul)
      : mul(load(a.eq, a.lo_offset + (p & lo_mask)), load(a.eq, a.hi_offset + (p >> a.lo_bits)));
}

template <int Halves>
__device__ __forceinline__ uint32_t rc_active_roles_warp(const F128 (*wb)[Halves], unsigned q,
                                                         const RcImage& L, uint32_t active) {
  auto present = [&](uint32_t col) {
    return !is_zero(wb[col][2 * q]) || !is_zero(wb[col][2 * q + 1]);
  };
  auto factor = [&](int f) { return present(kShapes + L.columns[f]); };
  if (!factor(0)) active &= ~1u;
  if (!factor(1)) active &= ~14u;
  if (!factor(2)) active &= ~6u;
  if (!factor(3)) active &= ~2u;
  if (!factor(4)) active &= ~4u;
  if (!factor(5)) active &= ~8u;
  if (!(factor(6) && factor(7)) && !(L.additive && present(kColumns - 1))) active &= ~16u;
  return active;
}

template <int Halves>
__device__ __forceinline__ F128 rc_at_warp(const F128 (*wb)[Halves], uint32_t col, unsigned q, int t) {
  const F128 l = wb[col][2 * q], h = wb[col][2 * q + 1];
  if (t == 0) return l;
  if (t == 1) return h;
  const F128 d = f128_add(l, h);
  const F128 at_alpha = f128_add(l, rc_mul_alpha(d));
  return t == 2 ? at_alpha : f128_add(at_alpha, d);
}

// One pair's reply slot `slot` in `{q(0), leading, q(α), q(α + 1), q(1)}`.
template <int Halves>
__device__ F128 rc_node_slot_warp(const F128 (*wb)[Halves], unsigned q, const RcImage& L,
                                  uint32_t active, unsigned slot, F128Mul mul) {
  if (slot == 1) {
    if (!(active & 6)) return {0, 0};
    auto slope = [&](uint32_t col) { return f128_add(wb[col][2 * q], wb[col][2 * q + 1]); };
    const F128 pair = mul(slope(kShapes + L.columns[1]), slope(kShapes + L.columns[2]));
    F128 trio = {0, 0};
    if (active & 2) trio = mul(slope(L.sources[1]), slope(kShapes + L.columns[3]));
    if (active & 4) trio = f128_add(trio, mul(slope(L.sources[2]), slope(kShapes + L.columns[4])));
    return mul(pair, trio);
  }
  const int t = slot == 0 ? 0 : (slot == 2 ? 2 : (slot == 3 ? 3 : 1));
  auto at = [&](uint32_t col) { return rc_at_warp(wb, col, q, t); };
  F128 total = {0, 0};
  if (active & 1) total = mul(at(L.sources[0]), at(kShapes + L.columns[0]));
  if (active & 14) {
    F128 inner = {0, 0};
    if (active & 6) {
      F128 trio = {0, 0};
      if (active & 2) trio = mul(at(L.sources[1]), at(kShapes + L.columns[3]));
      if (active & 4) trio = f128_add(trio, mul(at(L.sources[2]), at(kShapes + L.columns[4])));
      inner = mul(trio, at(kShapes + L.columns[2]));
    }
    if (active & 8) inner = f128_add(inner, mul(at(L.sources[3]), at(kShapes + L.columns[5])));
    total = f128_add(total, mul(inner, at(kShapes + L.columns[1])));
  }
  if (active & 16) {
    F128 selector = mul(at(kShapes + L.columns[6]), at(kShapes + L.columns[7]));
    if (L.additive) selector = f128_add(selector, at(kColumns - 1));
    total = f128_add(total, mul(at(L.sources[4]), selector));
  }
  return total;
}

template <unsigned Warps = kRcWarps>
__device__ __forceinline__ void rc_store_partials(const RcRoundArgs& a,
                                                  const F128 (&warp_sums)[kReply][Warps]) {
  __syncthreads();
  if (threadIdx.x < kReply) {
    F128 s = {0, 0};
#pragma unroll
    for (unsigned w = 0; w < Warps; ++w) s = f128_add(s, warp_sums[threadIdx.x][w]);
    store(a.state, kPartials + uint64_t(blockIdx.x) * kReply + threadIdx.x, s);
  }
}

__device__ __forceinline__ F128 rc_eval1_t(F128 a, F128 b, int t) {
  const F128 d = f128_add(a, b);
  const F128 endpoint = (t & 1) ? b : a;
  return (t & 2) ? f128_add(endpoint, rc_mul_alpha(d)) : (t == 4 ? d : endpoint);
}

__device__ __forceinline__ F128 rc_eval_bivar(const F128* base, int t0, int t1) {
  return rc_eval1_t(rc_eval1_t(base[0], base[1], t0), rc_eval1_t(base[2], base[3], t0), t1);
}

// For a cubic, the fourth finite value follows from the first three and its leading term.
__device__ __forceinline__ F128 rc_extend_cubic(F128 a, F128 b, F128 c, F128 lead) {
  const F128 d = rc_mul_alpha(lead);
  return f128_add(f128_add(a, b), f128_add(c, f128_add(d, rc_mul_alpha(d))));
}

__device__ __forceinline__ unsigned rc_grid_node(unsigned slot) {
  return slot == 1 ? 4 : (slot == 4 ? 1 : slot);
}

__device__ __forceinline__ uint32_t rc_ld_u32(const uint32_t* p) {
  uint32_t v;
  asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint64_t rc_ld_u64(const uint64_t* p) {
  uint64_t v;
  asm("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ F128 rc_ldg_f128(uint64_t base, uint64_t index) {
  const F128* p = reinterpret_cast<const F128*>(base) + index;
  uint64_t lo, hi;
  asm("ld.global.nc.v2.u64 {%0, %1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(p));
  return {lo, hi};
}

__device__ __forceinline__ F128 rc_ld_f128_cs(uint64_t base, uint64_t index) {
  const F128* p = reinterpret_cast<const F128*>(base) + index;
  uint64_t lo, hi;
  asm("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(p));
  return {lo, hi};
}

__device__ __forceinline__ void rc_st_f128(uint64_t base, uint64_t index, F128 v) {
  F128* p = reinterpret_cast<F128*>(base) + index;
  asm volatile("st.global.cs.v2.u64 [%0], {%1, %2};" :: "l"(p), "l"(v.lo), "l"(v.hi) : "memory");
}

__device__ __forceinline__ F128 rc_shfl_f128(F128 x, int src) {
  return {__shfl_sync(0xffffffffu, x.lo, src), __shfl_sync(0xffffffffu, x.hi, src)};
}

__device__ __forceinline__ RcRow rc_row_stream(const RcRoundArgs& a, uint64_t cycle) {
  const RcImage& L = a.layout;
  const uint32_t row = rc_ld_u32(reinterpret_cast<const uint32_t*>(a.index) + cycle);
  const bool resident = L.endpoints && row < L.row_count;
  const uint64_t base = rc_endpoint_row(L, row);
  const F128 meta = resident ? rc_ldg_f128(a.image, base + kBytecodeWords) : F128{0, 0};
  const bool exit = L.additive && (L.endpoints
      ? (meta.hi & 1)
      : ((rc_ld_u64(reinterpret_cast<const uint64_t*>(a.flags) + (cycle >> 6)) >>
          (cycle & 63)) & 1));
  return {row, meta.lo, exit};
}

__device__ __forceinline__ F128 rc_factor_ldg(const RcRoundArgs& a, uint32_t f, uint32_t e,
                                              F128Mul mul) {
  const uint32_t len = a.layout.factor_lens[f];
  if (e == 0u || e >= len) return {0, 0};
  return len <= kFactorCacheLen
      ? rc_ldg_f128(a.state, kFactorCache + uint64_t(f) * kFactorCacheLen + e)
      : mul(rc_ldg_f128(a.image, a.layout.factor_tables[f] + e), rc_ldg_f128(a.state, kScale + f));
}

__device__ __forceinline__ F128 rc_pair_weight_ldg(const RcRoundArgs& a, uint64_t p,
                                                   uint64_t lo_mask, F128Mul mul,
                                                   uint32_t first = 1) {
  return p == a.prefix_pairs
      ? rc_suffix_mass(__ffsll(a.pairs) - 1, __ffsll(p) - 1,
                       [&](uint32_t bit) { return rc_ldg_f128(a.r_cycle, first + bit); }, mul)
      : mul(rc_ldg_f128(a.eq, a.lo_offset + (p & lo_mask)),
            rc_ldg_f128(a.eq, a.hi_offset + (p >> a.lo_bits)));
}

__device__ __forceinline__ unsigned rc_chunk_digit_fast(uint64_t value, unsigned bits) {
  if (value == 0ull) return 1u;
  if ((value & (value - 1ull)) == 0ull) {
    return unsigned(64 - __clzll(static_cast<long long>(value))) + 1u;
  }
  unsigned digit = 0;
#pragma unroll
  for (unsigned i = 0; i < 6; ++i) {
    if (i < bits) digit |= unsigned(__popcll(value & router_selector::digit_mask(i)) & 1) << i;
  }
  return digit + 1u;
}

struct RcSheet12 {
  uint64_t w1, w2;
};

__device__ __forceinline__ RcSheet12 rc_load_sheet12(const RcRoundArgs& a, uint64_t cycle) {
  const uint64_t* base = reinterpret_cast<const uint64_t*>(a.rows) + cycle * 4ull;
  return {rc_ld_u64(base + 1), rc_ld_u64(base + 2)};
}

__device__ __forceinline__ uint64_t rc_sheet12_stored(const RcSheet12& sr, uint32_t payload) {
  const unsigned start = (payload & 0xffffu) & 255u;
  const unsigned indicators = (1u << (payload >> 16)) - 1u;
  const unsigned offset = start & 63u;
  const unsigned word = start >> 6;
  uint64_t value = (word == 1u ? sr.w1 : sr.w2) >> offset;
  if (offset + indicators > 64u && word == 1u) value |= sr.w2 << (64u - offset);
  return value & ((uint64_t(1) << indicators) - 1ull);
}

__device__ __forceinline__ uint32_t rc_sheet12_digit(const RcSheet12& sr, uint32_t rule,
                                                     uint64_t row_digits) {
  const unsigned kind = rule >> 24;
  const uint32_t payload = rule & 0xffffffu;
  if (kind == router_selector::kRowDigit) return unsigned(row_digits >> (8u * payload)) & 0xffu;
  if (kind == router_selector::kFlag) {
    const unsigned col = payload & 255u;
    return unsigned(((col >> 6) == 1u ? sr.w1 : sr.w2) >> (col & 63u)) & 1u;
  }
  if (kind != router_selector::kChunk) return 0u;
  return rc_chunk_digit_fast(rc_sheet12_stored(sr, payload), payload >> 16);
}

// s_meta layout: [0]=used_words_mask, [1]=committed_digits_mask, [2]=row_digits_mask,
// [3]=flags (bit 0: single_sheet_12, bit 1: has_crossings),
// [4]=(n_scaled << 16) | n_tables, [5]=unscaled_words_mask.
__device__ __forceinline__ void rc_init_meta_and_base(uint32_t (&s_meta)[6],
                                                      F128 (&s_digit_base)[kShapes],
                                                      const RcRoundArgs& a) {
  if (threadIdx.x == 0u) {
    const RcImage& L = a.layout;
    uint32_t used_words = 0u, comm_digits = 0u, row_digits = 0u;
    bool sheet12 = (L.endpoints != 0ull);
    for (uint32_t w = 0; w < L.words && w < kMaxWords; ++w) {
      if (L.word_terms[w] != 0u) used_words |= 1u << w;
    }
    if (sheet12) {
      for (uint32_t k = 0; k < L.digits && k < kMaxDigits; ++k) {
        const uint32_t rule = L.selectors[k];
        const unsigned kind = rule >> 24;
        const uint32_t payload = rule & 0xffffffu;
        if (kind == router_selector::kFlag) {
          if (payload < 64u || payload >= 192u) sheet12 = false;
          if (L.digit_shapes[k] != 0u && L.digit_lens[k] > 0u) comm_digits |= 1u << k;
        } else if (kind == router_selector::kChunk) {
          const unsigned start = payload & 0xffffu;
          const unsigned bits = payload >> 16;
          if (bits == 0u || bits > 6u) {
            sheet12 = false;
          } else {
            const unsigned end = start + ((1u << bits) - 1u);
            if (start < 64u || end > 192u) sheet12 = false;
          }
          if (L.digit_shapes[k] != 0u && L.digit_lens[k] > 1u) comm_digits |= 1u << k;
        } else if (kind == router_selector::kRowDigit) {
          if (L.digit_shapes[k] != 0u && L.digit_lens[k] > 0u) row_digits |= 1u << k;
        } else {
          sheet12 = false;
        }
      }
    }
    const bool has_cross = L.count_weights != 0 &&
        (a.history_fault == 0 || *reinterpret_cast<const uint32_t*>(a.history_fault) == 0);
    s_meta[0] = used_words;
    s_meta[1] = comm_digits;
    s_meta[2] = row_digits;
    s_meta[3] = (sheet12 ? 1u : 0u) | (has_cross ? 2u : 0u);
    s_meta[4] = 0u;
    s_meta[5] = 0u;
  }
  __syncthreads();
  if (threadIdx.x < uint32_t(kShapes)) {
    F128 base = {0, 0};
    if (s_meta[3] & 1u) {
      const uint32_t s = threadIdx.x;
      uint32_t dm = s_meta[1];
      while (dm != 0u) {
        const uint32_t k = uint32_t(__ffs(int(dm)) - 1);
        dm &= dm - 1u;
        if ((a.layout.digit_shapes[k] & (1u << s)) == 0u) continue;
        const unsigned kind = a.layout.selectors[k] >> 24;
        const uint32_t zero_e = (kind == router_selector::kChunk) ? 1u : 0u;
        const uint32_t len = a.layout.digit_lens[k];
        base = f128_add(base, rc_ldg_f128(a.image, a.layout.digit_tables[k] + uint64_t(s) * len + zero_e));
      }
    }
    s_digit_base[threadIdx.x] = base;
  }
}

// Precomputes per-word scaled 4 KiB SMEM nibble-mul tables (up to kWordTables = 6).
// When more than 6 words are used, slot `n_scaled` stores the unscaled nibble table.
__device__ __forceinline__ void rc_init_word_tables(
    const RcRoundArgs& a, uint32_t (&s_meta)[6], F128 (&s_wnib)[kWordTables][256],
    F128 (&s_wprim)[kWordTables], F128 (&s_wcoeff)[kWordTables][kShapes],
    uint32_t (&s_wadd_mask)[kWordTables], uint32_t (&s_wmul_mask)[kWordTables],
    uint32_t (&s_wslot_word)[kWordTables], F128Mul mul) {
  const unsigned i = threadIdx.x;
  const unsigned b = i >> 5;
  const unsigned hi = (i >> 4) & 1u;
  const unsigned nib = i & 15u;
  const F128 e = rc_ldg_f128(a.image, a.layout.bytes + b * 256u + (hi ? (nib << 4) : nib));
  if (i == 0u) {
    uint32_t wm = s_meta[0];
    const uint32_t used_cnt = uint32_t(__popc(wm));
    const uint32_t max_scaled = (used_cnt <= kWordTables) ? used_cnt : (kWordTables - 1u);
    uint32_t slot = 0u;
    while (wm != 0u && slot < max_scaled) {
      const uint32_t w = uint32_t(__ffs(int(wm)) - 1);
      wm &= wm - 1u;
      const uint32_t terms = a.layout.word_terms[w];
      F128 c_prim = {0, 0};
      bool has_one = false;
      F128 cs[kShapes] = {};
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        const uint32_t t = (terms >> (2 * s)) & 3u;
        if (t == 1u) {
          cs[s] = {1, 0};
          has_one = true;
        } else if (t == 2u) {
          cs[s] = rc_ldg_f128(a.image, a.layout.coefficients + uint64_t(s) * a.layout.words + w);
          if (cs[s].lo == 1ull && cs[s].hi == 0ull) has_one = true;
          else if (is_zero(c_prim) && !is_zero(cs[s])) c_prim = cs[s];
        }
      }
      if (has_one) c_prim = {1, 0};
      if (is_zero(c_prim)) continue;
      const bool is_one = (c_prim.lo == 1ull && c_prim.hi == 0ull);
      const F128 inv_prim = is_one ? F128{1, 0} : rc_inverse(c_prim, mul);
      uint32_t add_m = 0u, mul_m = 0u;
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (is_zero(cs[s])) continue;
        if (cs[s].lo == c_prim.lo && cs[s].hi == c_prim.hi) {
          add_m |= 1u << s;
          s_wcoeff[slot][s] = {1, 0};
        } else {
          mul_m |= 1u << s;
          s_wcoeff[slot][s] = is_one ? cs[s] : mul(cs[s], inv_prim);
        }
      }
      s_wprim[slot] = c_prim;
      s_wadd_mask[slot] = add_m;
      s_wmul_mask[slot] = mul_m;
      s_wslot_word[slot] = w;
      ++slot;
    }
    uint32_t n_tables = slot;
    if (wm != 0u) {
      s_wprim[slot] = {1, 0};
      n_tables = slot + 1u;
    }
    s_meta[4] = (slot << 16) | n_tables;
    s_meta[5] = wm;
  }
  __syncthreads();
  const uint32_t n_tables = s_meta[4] & 0xffffu;
  for (uint32_t slot = 0; slot < n_tables; ++slot) {
    const F128 p = s_wprim[slot];
    s_wnib[slot][i] = (p.lo == 1ull && p.hi == 0ull) ? e : mul(p, e);
  }
}

constexpr uint32_t kFacNzWords = 3;  // Covers factor_lens <= 96 (all RV64I factors: max 65).

__device__ __forceinline__ void rc_stage_fac_nz96(uint32_t (&s_fac_nz)[kFactors][kFacNzWords],
                                                  const RcRoundArgs& a) {
  for (uint32_t idx = threadIdx.x; idx < uint32_t(kFactors * kFacNzWords); idx += blockDim.x) {
    const uint32_t pos = idx / kFacNzWords;
    const uint32_t word = idx % kFacNzWords;
    const uint32_t f = a.layout.columns[pos];
    const uint32_t len = a.layout.factor_lens[f];
    uint32_t bits = 0u;
    if (len <= kFacNzWords * 32u) {
      const uint32_t base_e = word * 32u;
      for (uint32_t b = 0; b < 32u; ++b) {
        const uint32_t e = base_e + b;
        if (e > 0u && e < len &&
            !is_zero(rc_ldg_f128(a.state, kFactorCache + uint64_t(f) * kFactorCacheLen + e))) {
          bits |= 1u << b;
        }
      }
    }
    s_fac_nz[pos][word] = bits;
  }
}

__device__ __forceinline__ bool rc_fac_is_nz96(const RcRoundArgs& a, int pos, uint32_t e,
                                               const uint32_t (&s_fac_nz)[kFactors][kFacNzWords],
                                               F128Mul mul) {
  const uint32_t f = a.layout.columns[pos];
  const uint32_t len = a.layout.factor_lens[f];
  if (e == 0u || e >= len) return false;
  if (len <= kFacNzWords * 32u) return ((s_fac_nz[pos][e >> 5] >> (e & 31u)) & 1u) != 0u;
  return !is_zero(rc_factor_ldg(a, f, e, mul));
}

// Non-word parts of the five cycle sources (bytecode rows, sheet12 digits, crossings).
__device__ void rc_sources_nonword_sheet12(const RcRoundArgs& a, uint64_t cycle, RcRow row,
                                           const RcSheet12& sr, const uint32_t (&s_meta)[6],
                                           uint32_t mask, const F128 (&s_digit_base)[kShapes],
                                           F128 (&v)[kShapes]) {
  const RcImage& L = a.layout;
  const uint64_t img = a.image;
#pragma unroll
  for (int s = 0; s < kShapes; ++s) {
    v[s] = {0, 0};
    if ((mask & (1u << s)) && row.index < L.row_count) {
      v[s] = rc_ldg_f128(img, L.rows + uint64_t(row.index) * kShapes + s);
    }
  }
  const uint32_t flags = s_meta[3];
  if (flags & 1u) {
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      if (mask & (1u << s)) v[s] = f128_add(v[s], s_digit_base[s]);
    }
    if ((sr.w1 | sr.w2) != 0ull) {
      uint32_t dm = s_meta[1];
      while (dm != 0u) {
        const uint32_t k = uint32_t(__ffs(int(dm)) - 1);
        dm &= dm - 1u;
        const uint32_t shapes = L.digit_shapes[k] & mask;
        if (shapes == 0u) continue;
        const uint32_t rule = L.selectors[k];
        const unsigned kind = rule >> 24;
        const uint32_t payload = rule & 0xffffffu;
        const uint32_t len = L.digit_lens[k];
        uint32_t e = 0u, zero_e = 0u;
        if (kind == router_selector::kFlag) {
          const unsigned col = payload & 255u;
          if ((((col >> 6) == 1u ? sr.w1 : sr.w2) >> (col & 63u) & 1ull) == 0ull) continue;
          e = 1u;
          zero_e = 0u;
        } else {
          const uint64_t stored_val = rc_sheet12_stored(sr, payload);
          if (stored_val == 0ull) continue;
          e = rc_chunk_digit_fast(stored_val, payload >> 16);
          zero_e = 1u;
        }
        if (shapes == 1u) {
          const uint64_t base = L.digit_tables[k];
          v[0] = f128_add(v[0], rc_ldg_f128(img, base + zero_e));
          if (e < len) v[0] = f128_add(v[0], rc_ldg_f128(img, base + e));
        } else {
#pragma unroll
          for (int s = 0; s < kShapes; ++s) {
            if (shapes & (1u << s)) {
              const uint64_t base = L.digit_tables[k] + uint64_t(s) * len;
              v[s] = f128_add(v[s], rc_ldg_f128(img, base + zero_e));
              if (e < len) v[s] = f128_add(v[s], rc_ldg_f128(img, base + e));
            }
          }
        }
      }
    }
    uint32_t rdm = s_meta[2];
    while (rdm != 0u) {
      const uint32_t k = uint32_t(__ffs(int(rdm)) - 1);
      rdm &= rdm - 1u;
      const uint32_t shapes = L.digit_shapes[k] & mask;
      if (shapes == 0u) continue;
      const uint32_t len = L.digit_lens[k];
      const uint32_t e = unsigned(row.digits >> (8u * (L.selectors[k] & 0xffffffu))) & 0xffu;
      if (e >= len) continue;
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (shapes & (1u << s)) {
          v[s] = f128_add(v[s], rc_ldg_f128(img, L.digit_tables[k] + uint64_t(s) * len + e));
        }
      }
    }
  } else {
    for (uint32_t k = 0; k < L.digits && k < kMaxDigits; ++k) {
      const uint32_t len = L.digit_lens[k];
      const uint32_t shapes = L.digit_shapes[k] & mask;
      if (shapes == 0u) continue;
      const uint32_t e = rc_digit(a, cycle, k, row.digits);
      if (e >= len) continue;
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (shapes & (1u << s)) {
          v[s] = f128_add(v[s], rc_ldg_f128(img, L.digit_tables[k] + uint64_t(s) * len + e));
        }
      }
    }
  }
  if ((flags & 2u) && (mask & (1u << L.sources[0])) != 0u) {
    const uint32_t variant = L.sources[0];
    F128 delta = {0, 0};
#pragma unroll
    for (int f = 0; f < 2; ++f) {
      if (a.crossings[f] != 0 &&
          ((rc_ld_u64(reinterpret_cast<const uint64_t*>(a.crossings[f]) + (cycle >> 6)) >>
            (cycle & 63)) & 1ull) != 0) {
        delta = f128_add(delta, rc_ldg_f128(img, L.count_weights + f));
      }
    }
    if (!is_zero(delta)) {
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (variant == uint32_t(s)) v[s] = f128_add(v[s], delta);
      }
    }
  }
}

__device__ void rc_sources_regs_wnib(
    const RcRoundArgs& a, uint64_t cycle, RcRow row, const RcSheet12& sr,
    const uint32_t (&s_meta)[6], uint32_t mask, const F128 (&s_wnib)[kWordTables][256],
    const F128 (&s_wcoeff)[kWordTables][kShapes], const uint32_t (&s_wadd_mask)[kWordTables],
    const uint32_t (&s_wmul_mask)[kWordTables], const uint32_t (&s_wslot_word)[kWordTables],
    const F128 (&s_digit_base)[kShapes], F128 (&v)[kShapes], F128Mul mul) {
  rc_sources_nonword_sheet12(a, cycle, row, sr, s_meta, mask, s_digit_base, v);
  const uint32_t n_scaled = s_meta[4] >> 16;
  for (uint32_t slot = 0; slot < n_scaled; ++slot) {
    const uint32_t am = s_wadd_mask[slot] & mask;
    const uint32_t mm = s_wmul_mask[slot] & mask;
    if ((am | mm) == 0u) continue;
    const uint64_t word =
        rc_ld_u64(reinterpret_cast<const uint64_t*>(a.words[s_wslot_word[slot]]) + cycle);
    if (word == 0ull) continue;
    const F128 lifted = rc_lift_nibble(s_wnib[slot], word);
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      if (am & (1u << s)) v[s] = f128_add(v[s], lifted);
      else if (mm & (1u << s)) v[s] = f128_add(v[s], mul(s_wcoeff[slot][s], lifted));
    }
  }
  uint32_t uwm = s_meta[5];
  if (uwm != 0u) {
    uint32_t word_mask = 0u;
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      if (mask & (1u << s)) word_mask |= 3u << (2 * s);
    }
    const F128* unscaled = s_wnib[n_scaled];
    while (uwm != 0u) {
      const uint32_t w = uint32_t(__ffs(int(uwm)) - 1);
      uwm &= uwm - 1u;
      const uint32_t terms = a.layout.word_terms[w] & word_mask;
      if (terms == 0u) continue;
      const uint64_t word = rc_ld_u64(reinterpret_cast<const uint64_t*>(a.words[w]) + cycle);
      if (word == 0ull) continue;
      const F128 lifted = rc_lift_nibble(unscaled, word);
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        const uint32_t term = (terms >> (2 * s)) & 3u;
        if (term == 1u) v[s] = f128_add(v[s], lifted);
        else if (term == 2u) {
          v[s] = f128_add(
              v[s],
              mul(rc_ldg_f128(a.image, a.layout.coefficients + uint64_t(s) * a.layout.words + w),
                  lifted));
        }
      }
    }
  }
}

__device__ __forceinline__ F128 rc_eval_quad1(F128 v0, F128 v1, F128 vinf, int t) {
  if (t == 0) return v0;
  if (t == 1) return v1;
  if (t == 4) return vinf;
  const F128 q1 = f128_add(f128_add(v0, v1), vinf);
  const F128 va = f128_add(v0, rc_mul_alpha(f128_add(q1, rc_mul_alpha(vinf))));
  return t == 2 ? va : f128_add(va, f128_add(q1, vinf));
}

// Per-lane 9-point {0, 1, inf}^2 bilinear accumulator; warp reduction happens once at epilogue.
__device__ __forceinline__ void rc_accum_quad9_lane(F128& q9_p0, F128& q9_p1, F128& q9_p2,
                                                    F128 a, F128 b, F128Mul mul) {
  const unsigned q_off = threadIdx.x & 3u;
  if (!is_zero(a) && !is_zero(b)) q9_p0 = f128_add(q9_p0, mul(a, b));
  const F128 ax = f128_add(a, shuffle_xor(a, 1));
  const F128 bx = f128_add(b, shuffle_xor(b, 1));
  const F128 ay = f128_add(a, shuffle_xor(a, 2));
  const F128 by = f128_add(b, shuffle_xor(b, 2));
  const F128 axy = f128_add(ax, shuffle_xor(ax, 2));
  const F128 bxy = f128_add(bx, shuffle_xor(bx, 2));
  const F128 ma = (q_off == 0u) ? ax : ((q_off == 1u) ? axy : ay);
  const F128 mb = (q_off == 0u) ? bx : ((q_off == 1u) ? bxy : by);
  if (!is_zero(ma) && !is_zero(mb)) q9_p1 = f128_add(q9_p1, mul(ma, mb));
  if (q_off == 2u && !is_zero(ax) && !is_zero(bx)) q9_p2 = f128_add(q9_p2, mul(ax, bx));
}

// Unified lockstep evaluator across all 5 reply slots:
// slot 0 -> l, slot 1 -> l ^ h (slope), slot 2 -> l ^ a*(l^h), slot 3 -> h ^ a*(l^h), slot 4 -> h.
__device__ __forceinline__ F128 rc_eval_slot(F128 l, F128 h, unsigned slot) {
  const F128 d = f128_add(l, h);
  const F128 ad = rc_mul_alpha(d);
  const F128 base = (slot == 1u) ? d : ((slot == 0u || slot == 2u) ? l : h);
  return (slot == 2u || slot == 3u) ? f128_add(base, ad) : base;
}

// Bank A is scratch for the grid until the first bank write.
// Precomputed per-word SMEM nibble-mul tables, constant-factor degree lowering,
// a unified cross-role 2-wide cubic worklist, flattened 32-lane deg4, and kActive.hi exit latch.
__global__ void __launch_bounds__(kRcFastThreads, 2)
rc_round_r01_fused_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  __shared__ F128 s_wnib[kWordTables][256];
  __shared__ F128 s_wprim[kWordTables];
  __shared__ F128 s_wcoeff[kWordTables][kShapes];
  __shared__ uint32_t s_wadd_mask[kWordTables];
  __shared__ uint32_t s_wmul_mask[kWordTables];
  __shared__ uint32_t s_wslot_word[kWordTables];
  __shared__ F128 s_digit_base[kShapes];
  __shared__ F128 s_additive_scale;
  __shared__ uint32_t s_fac_nz[kFactors][kFacNzWords];
  __shared__ uint32_t s_meta[6];
  __shared__ F128 quartic[kRcFastWarps][25];
  __shared__ union {
    F128 col[kRcFastWarps][4][32];
    struct {
      F128 w16[kRcFastWarps][16];
      F128 w25[kRcFastWarps][25];
      F128 w9[kRcFastWarps][9];
      F128 b16[16];
      F128 b25[25];
      F128 b9[9];
    } red;
  } smem;

  rc_init_meta_and_base(s_meta, s_digit_base, a);
  rc_init_word_tables(a, s_meta, s_wnib, s_wprim, s_wcoeff, s_wadd_mask, s_wmul_mask,
                      s_wslot_word, mul);
  rc_stage_fac_nz96(s_fac_nz, a);
  if (threadIdx.x == 0u) {
    s_additive_scale = a.layout.additive ? load(a.state, kAdditive) : F128{0, 0};
  }
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  if (lane < 25u) quartic[warp][lane] = {0, 0};
  __syncthreads();

  const uint32_t active = uint32_t(load(a.state, kActive).lo);
  const uint32_t work_1 = uint32_t(a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs);
  const uint32_t total_tiles = (work_1 + 7u) >> 3;
  const uint32_t grid_warps = gridDim.x * kRcFastWarps;

  const unsigned q_off = lane & 3u, q_shift = lane & ~3u;
  const int half_warp = int(lane >> 4);
  const int pt16 = int(lane & 15u);
  const int t0_16 = ((pt16 & 3) == 3) ? 4 : (pt16 & 3);
  const int t1_16 = ((pt16 >> 2) == 3) ? 4 : (pt16 >> 2);

  F128Accumulator acc16;
  F128 q9_p0 = {0, 0}, q9_p1 = {0, 0}, q9_p2 = {0, 0};
  uint32_t cub_n = 0u;
  bool seen_exit = false;

  auto flush_cubics = [&]() {
    if (cub_n == 0u) return;
    __syncwarp();
    for (uint32_t base = 0u; base < cub_n; base += 2u) {
      const uint32_t item = base + uint32_t(half_warp);
      if (item < cub_n) {
        const uint32_t off = item * 4u;
        const F128 ae = rc_eval_bivar(smem.col[warp][0] + off, t0_16, t1_16);
        if (!is_zero(ae)) {
          const F128 be = rc_eval_bivar(smem.col[warp][1] + off, t0_16, t1_16);
          if (!is_zero(be)) {
            const F128 ce = rc_eval_bivar(smem.col[warp][2] + off, t0_16, t1_16);
            if (!is_zero(ce)) acc16.add(ae, mul(be, ce), mul.zero);
          }
        }
      }
    }
    __syncwarp();
    cub_n = 0u;
  };

  auto push_cubic = [&](bool has, F128 ca, F128 cb, F128 cc) {
    const uint32_t m = __ballot_sync(0xffffffffu, q_off == 0u && has);
    if (m == 0u) return;
    const uint32_t cnt = uint32_t(__popc(m));
    if (cub_n + cnt > 8u) flush_cubics();
    const uint32_t rank = uint32_t(__popc(m & ((1u << q_shift) - 1u)));
    if (has) {
      const uint32_t dst = (cub_n + rank) * 4u + q_off;
      smem.col[warp][0][dst] = ca;
      smem.col[warp][1][dst] = cb;
      smem.col[warp][2][dst] = cc;
    }
    cub_n += cnt;
  };

  auto flush_deg4 = [&](uint32_t& deg4_n) {
    if (deg4_n == 0u) return;
    __syncwarp();
    const uint32_t total = 25u * deg4_n;
    for (uint32_t base = 0u; base < total; base += 32u) {
      const uint32_t idx = base + lane;
      F128 prod = {0, 0};
      uint32_t pt = 0u;
      if (idx < total) {
        const uint32_t item = (idx * 5243u) >> 17;
        pt = idx - 25u * item;
        const int t1 = int((pt * 13u) >> 6);
        const int t0 = int(pt) - 5 * t1;
        const uint32_t off = item * 4u;
        const F128 ae = rc_eval_bivar(smem.col[warp][0] + off, t0, t1);
        if (!is_zero(ae)) {
          const F128 be = rc_eval_bivar(smem.col[warp][1] + off, t0, t1);
          if (!is_zero(be)) {
            const F128 ce = rc_eval_bivar(smem.col[warp][2] + off, t0, t1);
            if (!is_zero(ce)) {
              const F128 de = rc_eval_bivar(smem.col[warp][3] + off, t0, t1);
              if (!is_zero(de)) prod = mul(mul(ae, be), mul(ce, de));
            }
          }
        }
      }
      const F128 peer = rc_shfl_f128(prod, lane < 7u ? int(lane + 25u) : int(lane));
      if (lane < 7u) prod = f128_add(prod, peer);
      if (lane < 25u && idx < total) {
        quartic[warp][pt] = f128_add(quartic[warp][pt], prod);
      }
    }
    __syncwarp();
    deg4_n = 0u;
  };

  for (uint32_t tile = blockIdx.x * kRcFastWarps + warp; tile < total_tiles; tile += grid_warps) {
    const uint32_t base_q = tile << 3;
    const uint32_t q_lane = base_q + (lane >> 2);
    const bool valid = q_lane < work_1;
    const uint32_t cycle = (base_q << 2) + lane;
    const RcRow row = valid ? rc_row_stream(a, cycle) : RcRow{0, 0, false};
    if (a.layout.additive && valid && row.exit) seen_exit = true;
    const bool sheet12 = (s_meta[3] & 1u) != 0u;
    const RcSheet12 sr = (valid && sheet12) ? rc_load_sheet12(a, cycle) : RcSheet12{0, 0};

    uint32_t e_pack[kFactors / 2] = {};
    uint32_t nz = 0u;
#pragma unroll
    for (int pos = 0; pos < kFactors; ++pos) {
      const uint32_t f = a.layout.columns[pos];
      const uint32_t slot = a.layout.factor_digit[f];
      const uint32_t e = valid
          ? (sheet12 ? rc_sheet12_digit(sr, a.layout.selectors[slot], row.digits)
                     : rc_digit(a, cycle, slot, row.digits))
          : 0u;
      e_pack[pos >> 1] |= (e & 0xffffu) << (16 * (pos & 1));
      if (rc_fac_is_nz96(a, pos, e, s_fac_nz, mul)) nz |= 1u << pos;
    }
    const bool is_exit = a.layout.additive && valid && row.exit && !is_zero(s_additive_scale);
    if (is_exit) nz |= 1u << kFactors;
    uint32_t quad_nz = nz | __shfl_xor_sync(0xffffffffu, nz, 1);
    quad_nz |= __shfl_xor_sync(0xffffffffu, quad_nz, 2);

    uint32_t quad_active = valid ? active : 0u;
    if (!(quad_nz & (1u << 0))) quad_active &= ~1u;
    if (!(quad_nz & (1u << 1))) quad_active &= ~14u;
    if (!(quad_nz & (1u << 2))) quad_active &= ~6u;
    if (!(quad_nz & (1u << 3))) quad_active &= ~2u;
    if (!(quad_nz & (1u << 4))) quad_active &= ~4u;
    if (!(quad_nz & (1u << 5))) quad_active &= ~8u;
    if (!((quad_nz & (1u << 6)) && (quad_nz & (1u << 7))) && !(quad_nz & (1u << kFactors))) {
      quad_active &= ~16u;
    }
    const uint32_t tile_active = __reduce_or_sync(0xffffffffu, quad_active);
    if (tile_active == 0u) continue;

    uint32_t shapes_mask = 0u;
#pragma unroll
    for (int role = 0; role < kShapes; ++role) {
      if (quad_active & (1u << role)) shapes_mask |= 1u << a.layout.sources[role];
    }
    F128 v[kShapes] = {};
    if (valid && shapes_mask != 0u) {
      rc_sources_regs_wnib(a, cycle, row, sr, s_meta, shapes_mask, s_wnib, s_wcoeff,
                           s_wadd_mask, s_wmul_mask, s_wslot_word, s_digit_base, v, mul);
    }

    F128 w_tmp = {0, 0};
    if (lane < 8u) {
      const uint32_t q = base_q + lane;
      if (q < work_1) w_tmp = rc_pair_weight_ldg(a, q, (uint64_t(1) << a.lo_bits) - 1, mul, 2);
    }
    const F128 w_q = rc_shfl_f128(w_tmp, int(lane >> 2));

    auto e_at = [&](int pos) -> uint32_t {
      return (e_pack[pos >> 1] >> (16 * (pos & 1))) & 0xffffu;
    };
    auto fac_at = [&](int pos) -> F128 {
      return rc_factor_ldg(a, a.layout.columns[pos], e_at(pos), mul);
    };
    auto is_const = [&](int pos) -> bool {
      const uint32_t e = e_at(pos);
      const uint32_t e0 = __shfl_sync(0xffffffffu, e, int(q_shift));
      return (((__ballot_sync(0xffffffffu, e != e0)) >> q_shift) & 0xfu) == 0u;
    };

    // Role 0 (quadratic): in-register 9-point {0, 1, inf}^2.
    if (tile_active & 1u) {
      const F128 f0 = (quad_active & 1u) ? fac_at(0) : F128{0, 0};
      const F128 wf0 = is_zero(f0) ? F128{0, 0} : mul(w_q, f0);
      const F128 s0 = (quad_active & 1u) ? rc_role(v, a.layout.sources[0]) : F128{0, 0};
      rc_accum_quad9_lane(q9_p0, q9_p1, q9_p2, s0, wf0, mul);
    }

    // Role 4 (branch): additive term is always degree 2; f6*f7 lowers to deg 2 when f6_const || f7_const.
    if (tile_active & 16u) {
      const bool r4_on = (quad_active & 16u) != 0u;
      const bool f6_const = is_const(6);
      const bool f7_const = is_const(7);
      const bool r4_mul_on = r4_on && (quad_nz & (1u << 6)) && (quad_nz & (1u << 7));
      const bool quad_has_exit = r4_on && ((quad_nz & (1u << kFactors)) != 0u);
      const F128 s4 = r4_on ? rc_role(v, a.layout.sources[4]) : F128{0, 0};
      const F128 ws4 = is_zero(s4) ? F128{0, 0} : mul(w_q, s4);
      const F128 f6 = r4_mul_on ? fac_at(6) : F128{0, 0};
      const F128 f7 = r4_mul_on ? fac_at(7) : F128{0, 0};
      const bool r4_q2_mul = r4_mul_on && (f6_const || f7_const);
      const bool r4_q2 = r4_q2_mul || quad_has_exit;
      if (__any_sync(0xffffffffu, r4_q2)) {
        F128 sel = (r4_q2_mul && !is_zero(f6) && !is_zero(f7)) ? mul(f6, f7) : F128{0, 0};
        if (quad_has_exit && is_exit) sel = f128_add(sel, s_additive_scale);
        rc_accum_quad9_lane(q9_p0, q9_p1, q9_p2, r4_q2 ? ws4 : F128{0, 0}, sel, mul);
      }
      const bool r4_cub = r4_mul_on && !f6_const && !f7_const;
      push_cubic(r4_cub, ws4, f6, f7);
    }

    // Roles 3 (Memory) and 1 & 2 (Shift/Compare) share pre-scaled factor 1.
    if (tile_active & 14u) {
      const bool f1_const = is_const(1);
      const F128 f1 = (quad_active & 14u) ? fac_at(1) : F128{0, 0};
      const F128 wf1 = is_zero(f1) ? F128{0, 0} : mul(w_q, f1);

      // Role 3 (Memory): degree 2 when f1_const || f5_const, else merged cubic worklist.
      if (tile_active & 8u) {
        const bool r3_on = (quad_active & 8u) != 0u;
        const bool f5_const = is_const(5);
        const F128 f5 = r3_on ? fac_at(5) : F128{0, 0};
        const F128 s3 = r3_on ? rc_role(v, a.layout.sources[3]) : F128{0, 0};
        const bool r3_q2 = r3_on && (f1_const || f5_const);
        if (__any_sync(0xffffffffu, r3_q2)) {
          const F128 wf15 = (r3_q2 && !is_zero(wf1) && !is_zero(f5)) ? mul(wf1, f5) : F128{0, 0};
          rc_accum_quad9_lane(q9_p0, q9_p1, q9_p2, wf15, r3_q2 ? s3 : F128{0, 0}, mul);
        }
        push_cubic(r3_on && !f1_const && !f5_const, wf1, f5, s3);
      }

      // Roles 1 & 2 (Shift/Compare): lower by constant factor count (c >= 2 -> deg2, c == 1 -> deg3, c == 0 -> deg4).
      if (tile_active & 6u) {
        const bool f2_const = is_const(2);
        const bool f3_const = (tile_active & 2u) ? is_const(3) : true;
        const bool f4_const = (tile_active & 4u) ? is_const(4) : true;
        const bool r1_on = (quad_active & 2u) != 0u;
        const bool r2_on = (quad_active & 4u) != 0u;
        const F128 f2 = (r1_on || r2_on) ? fac_at(2) : F128{0, 0};
        const F128 wf12 =
            ((r1_on || r2_on) && (f1_const || f2_const) && !is_zero(wf1) && !is_zero(f2))
                ? mul(wf1, f2)
                : F128{0, 0};

        F128 r1_f3 = {0, 0}, r1_s1 = {0, 0};
        bool r1_q4 = false;
        if (tile_active & 2u) {
          r1_f3 = r1_on ? fac_at(3) : F128{0, 0};
          r1_s1 = r1_on ? rc_role(v, a.layout.sources[1]) : F128{0, 0};
          const int c1 = int(f1_const) + int(f2_const) + int(f3_const);
          const bool r1_q2 = r1_on && c1 >= 2;
          const bool r1_q3 = r1_on && c1 == 1;
          r1_q4 = r1_on && c1 == 0;
          if (__any_sync(0xffffffffu, r1_q2)) {
            const F128 w12 = (f1_const || f2_const)
                ? wf12
                : ((!is_zero(wf1) && !is_zero(f2)) ? mul(wf1, f2) : F128{0, 0});
            const F128 w123 = (r1_q2 && !is_zero(w12) && !is_zero(r1_f3)) ? mul(w12, r1_f3) : F128{0, 0};
            rc_accum_quad9_lane(q9_p0, q9_p1, q9_p2, w123, r1_q2 ? r1_s1 : F128{0, 0}, mul);
          }
          if (__any_sync(0xffffffffu, r1_q3)) {
            const F128 ca = (f1_const || f2_const) ? wf12 : wf1;
            const F128 cb = (f1_const || f2_const) ? r1_f3 : f2;
            const F128 cc = (f1_const || f2_const)
                ? r1_s1
                : ((!is_zero(r1_f3) && !is_zero(r1_s1)) ? mul(r1_f3, r1_s1) : F128{0, 0});
            push_cubic(r1_q3, ca, cb, cc);
          }
        }

        F128 r2_f4 = {0, 0}, r2_s2 = {0, 0};
        bool r2_q4 = false;
        if (tile_active & 4u) {
          r2_f4 = r2_on ? fac_at(4) : F128{0, 0};
          r2_s2 = r2_on ? rc_role(v, a.layout.sources[2]) : F128{0, 0};
          const int c2 = int(f1_const) + int(f2_const) + int(f4_const);
          const bool r2_q2 = r2_on && c2 >= 2;
          const bool r2_q3 = r2_on && c2 == 1;
          r2_q4 = r2_on && c2 == 0;
          if (__any_sync(0xffffffffu, r2_q2)) {
            const F128 w12 = (f1_const || f2_const)
                ? wf12
                : ((!is_zero(wf1) && !is_zero(f2)) ? mul(wf1, f2) : F128{0, 0});
            const F128 w124 = (r2_q2 && !is_zero(w12) && !is_zero(r2_f4)) ? mul(w12, r2_f4) : F128{0, 0};
            rc_accum_quad9_lane(q9_p0, q9_p1, q9_p2, w124, r2_q2 ? r2_s2 : F128{0, 0}, mul);
          }
          if (__any_sync(0xffffffffu, r2_q3)) {
            const F128 ca = (f1_const || f2_const) ? wf12 : wf1;
            const F128 cb = (f1_const || f2_const) ? r2_f4 : f2;
            const F128 cc = (f1_const || f2_const)
                ? r2_s2
                : ((!is_zero(r2_f4) && !is_zero(r2_s2)) ? mul(r2_f4, r2_s2) : F128{0, 0});
            push_cubic(r2_q3, ca, cb, cc);
          }
        }

        // Flattened 32-lane deg4 evaluation.
        const uint32_t m1 = __ballot_sync(0xffffffffu, q_off == 0u && r1_q4);
        const uint32_t m2 = __ballot_sync(0xffffffffu, q_off == 0u && r2_q4);
        if ((m1 | m2) != 0u) {
          flush_cubics();
          uint32_t deg4_n = 0u;
          if (m1 != 0u) {
            const uint32_t cnt1 = uint32_t(__popc(m1));
            const uint32_t rank1 = uint32_t(__popc(m1 & ((1u << q_shift) - 1u)));
            if (r1_q4) {
              const uint32_t dst = rank1 * 4u + q_off;
              smem.col[warp][0][dst] = wf1;
              smem.col[warp][1][dst] = f2;
              smem.col[warp][2][dst] = r1_f3;
              smem.col[warp][3][dst] = r1_s1;
            }
            deg4_n = cnt1;
          }
          if (m2 != 0u) {
            const uint32_t cnt2 = uint32_t(__popc(m2));
            if (deg4_n + cnt2 > 8u) flush_deg4(deg4_n);
            const uint32_t rank2 = uint32_t(__popc(m2 & ((1u << q_shift) - 1u)));
            if (r2_q4) {
              const uint32_t dst = (deg4_n + rank2) * 4u + q_off;
              smem.col[warp][0][dst] = wf1;
              smem.col[warp][1][dst] = f2;
              smem.col[warp][2][dst] = r2_f4;
              smem.col[warp][3][dst] = r2_s2;
            }
            deg4_n += cnt2;
          }
          flush_deg4(deg4_n);
        }
      }
    }
  }
  flush_cubics();

  if (a.layout.additive && __syncthreads_or(seen_exit ? 1 : 0)) {
    if (threadIdx.x == 0u) {
      atomicOr(reinterpret_cast<unsigned long long*>(
                   &reinterpret_cast<F128*>(a.state)[kActive].hi),
               1ull);
    }
  }

#pragma unroll
  for (int offset = 4; offset <= 16; offset <<= 1) {
    q9_p0 = f128_add(q9_p0, shuffle_xor(q9_p0, offset));
    q9_p1 = f128_add(q9_p1, shuffle_xor(q9_p1, offset));
    q9_p2 = f128_add(q9_p2, shuffle_xor(q9_p2, offset));
  }
  F128 v16 = acc16.reduce();
  v16 = f128_add(v16, shuffle_xor(v16, 16));
  const F128 v25 = (lane < 25u) ? quartic[warp][lane] : F128{0, 0};
  __syncthreads();
  if (lane < 16u) smem.red.w16[warp][lane] = v16;
  if (lane < 25u) smem.red.w25[warp][lane] = v25;
  if (lane == 0u) {
    smem.red.w9[warp][0] = q9_p0;
    smem.red.w9[warp][2] = q9_p1;
  } else if (lane == 1u) {
    smem.red.w9[warp][1] = q9_p0;
    smem.red.w9[warp][8] = q9_p1;
  } else if (lane == 2u) {
    smem.red.w9[warp][3] = q9_p0;
    smem.red.w9[warp][6] = q9_p1;
    smem.red.w9[warp][5] = q9_p2;
  } else if (lane == 3u) {
    smem.red.w9[warp][4] = q9_p0;
    smem.red.w9[warp][7] = q9_p1;
  }
  __syncthreads();

  const unsigned t = threadIdx.x;
  if (t < 16u) {
    F128 s = {0, 0};
#pragma unroll
    for (unsigned w = 0; w < kRcFastWarps; ++w) s = f128_add(s, smem.red.w16[w][t]);
    smem.red.b16[t] = s;
  }
  if (t < 25u) {
    F128 s = {0, 0};
#pragma unroll
    for (unsigned w = 0; w < kRcFastWarps; ++w) s = f128_add(s, smem.red.w25[w][t]);
    smem.red.b25[t] = s;
  }
  if (t < 9u) {
    F128 s = {0, 0};
#pragma unroll
    for (unsigned w = 0; w < kRcFastWarps; ++w) s = f128_add(s, smem.red.w9[w][t]);
    smem.red.b9[t] = s;
  }
  __syncthreads();

  if (t < 16u) {
    const int x = int(t & 3u), y = int(t >> 2);
    if (x < 3 && y < 3) {
      const F128 r0 = rc_eval_quad1(smem.red.b9[0], smem.red.b9[1], smem.red.b9[2], x);
      const F128 r1 = rc_eval_quad1(smem.red.b9[3], smem.red.b9[4], smem.red.b9[5], x);
      const F128 ri = rc_eval_quad1(smem.red.b9[6], smem.red.b9[7], smem.red.b9[8], x);
      smem.red.b16[t] = f128_add(smem.red.b16[t], rc_eval_quad1(r0, r1, ri, y));
    }
  }
  __syncthreads();
  if (t < 4u) {
    F128* row = smem.red.b16 + 4 * t;
    row[3] = rc_extend_cubic(row[0], row[1], row[2], row[3]);
  }
  __syncthreads();
  if (t < 4u) {
    F128* col = smem.red.b16 + t;
    col[12] = rc_extend_cubic(col[0], col[4], col[8], col[12]);
  }
  __syncthreads();
  if (t < kBivarFields) {
    const unsigned x = t % kReply, y = t / kReply;
    F128 value = smem.red.b25[t];
    if (x < 4 && y < 4) value = f128_add(value, smem.red.b16[4 * y + x]);
    smem.red.b25[t] = value;
    store(a.read, blockIdx.x * kBivarFields + t, value);
  }
  __syncthreads();
  if (t < kReply) {
    const unsigned x = rc_grid_node(t);
    const F128 val = t == 4 && !rc_need_q1<0>(a) ? F128{0, 0}
        : rc_bind(smem.red.b25[x], smem.red.b25[kReply + x], load(a.r_cycle, 1), mul);
    store(a.state, kPartials + blockIdx.x * kReply + t, val);
  }
}

// P(X) = X(X+1)(X+α)(X+α+1) is monic with constant derivative α(α+1).
// Interpolate the four finite values and add leading * P at the transcript draw.
__global__ void rc_round_r1_from_bivar_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  const unsigned gid = blockIdx.x * kRcThreads + threadIdx.x;
  if (gid >= a.blocks * kReply) return;
  const unsigned slot = gid % kReply;
  if (slot == 4 && !rc_need_q1<1>(a)) {
    store(a.state, kPartials + gid, F128{0, 0});
    return;
  }
  const uint64_t base = (gid / kReply) * kBivarFields + kReply * rc_grid_node(slot);
  const F128 x = load(a.draws[0], 0);
  const F128 b = f128_add(x, F128{1, 0});
  const F128 c = f128_add(x, F128{2, 0});
  const F128 d = f128_add(x, F128{3, 0});
  const F128 ab = mul(x, b), cd = mul(c, d);
  const F128 inv_derivative = {0xffffffffffffffc1ull, 0x7fffffffffffffffull};
  F128Accumulator sum;
  sum.add(load(a.read, base), mul(b, cd), mul.zero);
  sum.add(load(a.read, base + 1), mul(x, cd), mul.zero);
  sum.add(load(a.read, base + 2), mul(d, ab), mul.zero);
  sum.add(load(a.read, base + 3), mul(c, ab), mul.zero);
  const F128 value = f128_add(mul(inv_derivative, sum.reduce()),
                              mul(load(a.read, base + 4), mul(ab, cd)));
  store(a.state, kPartials + gid, value);
}

// Decoded round 2: per-word SMEM nibble-mul tables, F2-linear (word_k ^ word_0) quad lifting,
// 32-quad full-warp packed secondary multiplies, 10-col SMEM + 4 register-held columns,
// dead col 13 skip, and unified lockstep 4-slot evaluator.
__global__ void __launch_bounds__(kRcFastThreads, 2)
rc_round_r2_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  constexpr int kHalves = 16;
  constexpr int kPairs = 8;
  constexpr int kSmemCols = 10;  // 0..4: shapes 0..4; 5..9: factors 1..5.
  __shared__ F128 s_wnib[kWordTables][256];
  __shared__ F128 s_wprim[kWordTables];
  __shared__ F128 s_wcoeff[kWordTables][kShapes];
  __shared__ uint32_t s_wadd_mask[kWordTables];
  __shared__ uint32_t s_wmul_mask[kWordTables];
  __shared__ uint32_t s_wslot_word[kWordTables];
  __shared__ F128 s_digit_base[kShapes];
  __shared__ uint32_t s_meta[6];
  __shared__ F128 warp_buf[kRcFastWarps][kSmemCols][kHalves];
  __shared__ F128 warp_sums[kReply][kRcFastWarps];

  rc_init_meta_and_base(s_meta, s_digit_base, a);
  rc_init_word_tables(a, s_meta, s_wnib, s_wprim, s_wcoeff, s_wadd_mask, s_wmul_mask,
                      s_wslot_word, mul);
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  if (lane == 0u) warp_sums[4][warp] = {0, 0};
  __syncthreads();

  const F128 draw0 = load(a.draws[0], 0);
  const F128 draw1 = load(a.draws[1], 0);
  const F128 w1 = mul(draw0, f128_add(draw1, F128{1, 0}));
  const F128 w2 = mul(f128_add(draw0, F128{1, 0}), draw1);
  const F128 w3 = mul(draw0, draw1);
  const bool need_q1 = rc_need_q1<2>(a);
  const F128 active_f = load(a.state, kActive);
  const uint32_t active = uint32_t(active_f.lo);
  const bool has_exit = a.layout.additive && (active_f.hi != 0ull);
  const F128 additive_scale = has_exit ? load(a.state, kAdditive) : F128{0, 0};
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const uint64_t work = a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs;
  const uint64_t total_tiles = (work + kPairs - 1) >> 3;
  const uint64_t grid_warps = uint64_t(gridDim.x) * kRcFastWarps;
  const unsigned q_off = lane & 3u;
  const int quad_leader = int(lane & ~3u);
  const F128 lane_w = (q_off == 1u) ? w1 : ((q_off == 2u) ? w2 : ((q_off == 3u) ? w3 : F128{0, 0}));
  const unsigned q_eval = lane & 7u;
  const unsigned slot_eval = lane >> 3;
  const uint32_t half_lane = lane & 15u;
  const uint32_t col_off = lane >> 4;
  const uint32_t store_h = (half_lane & 3u) * 4u + (half_lane >> 2);
  const uint32_t n_scaled = s_meta[4] >> 16;
  const uint32_t unscaled_words = s_meta[5];
  const RcImage& L = a.layout;

  auto bind_quad = [&](F128 x) {
    const F128 x0 = rc_shfl_f128(x, quad_leader);
    const F128 dx = f128_add(x, x0);
    if (__all_sync(0xffffffffu, is_zero(dx))) return x0;
    F128 t = (q_off == 0u) ? x0 : (is_zero(dx) ? F128{0, 0} : mul(lane_w, dx));
    t = f128_add(t, shuffle_xor(t, 1));
    return f128_add(t, shuffle_xor(t, 2));
  };

  F128 prod_sum = {0, 0};
  for (uint64_t tile = uint64_t(blockIdx.x) * kRcFastWarps + warp; tile < total_tiles;
       tile += grid_warps) {
    const uint64_t base_p = tile << 3;
    const bool sheet12 = (s_meta[3] & 1u) != 0u;
    F128 reg_f0_f6 = {0, 0}, reg_f7_ex = {0, 0};
    for (int sub = 0; sub < 2; ++sub) {
      const uint64_t sub_base_p = base_p + uint64_t(sub * 4);
      if (sub_base_p >= work) break;
      const uint64_t p_lane = sub_base_p + (lane >> 3);
      const bool valid = p_lane < work;
      const bool write_half = (q_off == 0u) && valid;
      const uint32_t half_idx = uint32_t(sub * 8) + (lane >> 2);
      const uint64_t cycle = (sub_base_p << 3) + lane;
      const RcRow row = valid ? rc_row_stream(a, cycle) : RcRow{0, 0, false};
      const RcSheet12 sr = (valid && sheet12) ? rc_load_sheet12(a, cycle) : RcSheet12{0, 0};

#pragma unroll 1
      for (int f = 0; f < kFactors; ++f) {
        const uint32_t slot = L.factor_digit[f];
        const uint32_t e = valid
            ? (sheet12 ? rc_sheet12_digit(sr, L.selectors[slot], row.digits)
                       : rc_digit(a, cycle, slot, row.digits))
            : 0u;
        const uint32_t e0 = __shfl_sync(0xffffffffu, e, quad_leader);
        F128 bound_val;
        if (__all_sync(0xffffffffu, e == e0)) {
          bound_val = write_half ? rc_factor_ldg(a, f, e0, mul) : F128{0, 0};
        } else {
          const F128 raw = valid ? rc_factor_ldg(a, f, e, mul) : F128{0, 0};
          bound_val = bind_quad(raw);
        }
        if (f == 0) {
          const F128 g = rc_shfl_f128(bound_val, int((lane & 7u) << 2));
          if ((lane >> 3) == uint32_t(sub)) reg_f0_f6 = g;
        } else if (f <= 5) {
          if (write_half) warp_buf[warp][kShapes + f - 1][half_idx] = bound_val;
        } else if (f == 6) {
          const F128 g = rc_shfl_f128(bound_val, int((lane & 7u) << 2));
          if ((lane >> 3) == uint32_t(2 + sub)) reg_f0_f6 = g;
        } else {
          const F128 g = rc_shfl_f128(bound_val, int((lane & 7u) << 2));
          if ((lane >> 3) == uint32_t(sub)) reg_f7_ex = g;
        }
      }
      if (has_exit) {
        const bool ex = valid && row.exit;
        F128 bound_val = {0, 0};
        if (!__all_sync(0xffffffffu, !ex)) {
          bound_val = bind_quad(ex ? additive_scale : F128{0, 0});
        }
        const F128 g = rc_shfl_f128(bound_val, int((lane & 7u) << 2));
        if ((lane >> 3) == uint32_t(2 + sub)) reg_f7_ex = g;
      }

      // Bind non-word part of sources first.
      F128 v_nw[kShapes] = {};
      if (valid) rc_sources_nonword_sheet12(a, cycle, row, sr, s_meta, kAllShapes, s_digit_base, v_nw);
      F128 b_v[kShapes];
#pragma unroll
      for (int s = 0; s < kShapes; ++s) b_v[s] = bind_quad(v_nw[s]);

      // F2-linear word_k ^ word_0 lifting + 32-quad full-warp packed secondary multiplies.
      F128 batch_a = {0, 0}, batch_b = {0, 0};
      uint32_t batch_dst = 0u;
      uint32_t batch_q = 0u;
      auto flush_batch = [&]() {
        if (batch_q == 0u) return;
        const F128 prod =
            (!is_zero(batch_a) && !is_zero(batch_b)) ? mul(batch_a, batch_b) : F128{0, 0};
        for (uint32_t bq = 0u; bq < batch_q; ++bq) {
          const F128 res = rc_shfl_f128(prod, int(bq * 8u + (lane >> 2)));
          if (q_off == 0u) {
            const uint32_t ds = (batch_dst >> (bq * 8u)) & 0xffu;
#pragma unroll
            for (int ss = 0; ss < kShapes; ++ss) {
              if (ds == uint32_t(ss)) b_v[ss] = f128_add(b_v[ss], res);
            }
          }
        }
        batch_q = 0u;
        batch_dst = 0u;
      };

      for (uint32_t slot = 0u; slot < n_scaled; ++slot) {
        const uint64_t word = valid
            ? rc_ld_u64(reinterpret_cast<const uint64_t*>(a.words[s_wslot_word[slot]]) + cycle)
            : 0ull;
        if (__all_sync(0xffffffffu, word == 0ull)) continue;
        const uint64_t word0 = __shfl_sync(0xffffffffu, word, quad_leader);
        const uint64_t u = (q_off == 0u) ? word0 : (word ^ word0);
        F128 lp = (u != 0ull) ? rc_lift_nibble(s_wnib[slot], u) : F128{0, 0};
        if (q_off != 0u && !is_zero(lp)) lp = mul(lane_w, lp);
        lp = f128_add(lp, shuffle_xor(lp, 1));
        lp = f128_add(lp, shuffle_xor(lp, 2));
        const uint32_t am = s_wadd_mask[slot];
        if (q_off == 0u && am != 0u) {
#pragma unroll
          for (int s = 0; s < kShapes; ++s) {
            if (am & (1u << s)) b_v[s] = f128_add(b_v[s], lp);
          }
        }
        uint32_t mm = s_wmul_mask[slot];
        while (mm != 0u) {
          const uint32_t s = uint32_t(__ffs(int(mm)) - 1);
          mm &= mm - 1u;
          const F128 packed = rc_shfl_f128(lp, int((lane & 7u) << 2));
          if ((lane >> 3) == batch_q) {
            batch_a = packed;
            batch_b = s_wcoeff[slot][s];
          }
          batch_dst |= (s << (batch_q * 8u));
          if (++batch_q == 4u) flush_batch();
        }
      }
      if (unscaled_words != 0u) {
        uint32_t uwm = unscaled_words;
        const F128* unscaled = s_wnib[n_scaled];
        while (uwm != 0u) {
          const uint32_t w = uint32_t(__ffs(int(uwm)) - 1);
          uwm &= uwm - 1u;
          const uint64_t word =
              valid ? rc_ld_u64(reinterpret_cast<const uint64_t*>(a.words[w]) + cycle) : 0ull;
          if (__all_sync(0xffffffffu, word == 0ull)) continue;
          const uint64_t word0 = __shfl_sync(0xffffffffu, word, quad_leader);
          const uint64_t u = (q_off == 0u) ? word0 : (word ^ word0);
          F128 lp = (u != 0ull) ? rc_lift_nibble(unscaled, u) : F128{0, 0};
          if (q_off != 0u && !is_zero(lp)) lp = mul(lane_w, lp);
          lp = f128_add(lp, shuffle_xor(lp, 1));
          lp = f128_add(lp, shuffle_xor(lp, 2));
          const uint32_t terms = L.word_terms[w];
#pragma unroll
          for (int s = 0; s < kShapes; ++s) {
            const uint32_t t = (terms >> (2 * s)) & 3u;
            if (t == 1u) {
              if (q_off == 0u) b_v[s] = f128_add(b_v[s], lp);
            } else if (t == 2u) {
              const F128 packed = rc_shfl_f128(lp, int((lane & 7u) << 2));
              if ((lane >> 3) == batch_q) {
                batch_a = packed;
                batch_b = rc_ldg_f128(a.image, L.coefficients + uint64_t(s) * L.words + w);
              }
              batch_dst |= (uint32_t(s) << (batch_q * 8u));
              if (++batch_q == 4u) flush_batch();
            }
          }
        }
      }
      flush_batch();
#pragma unroll
      for (int s = 0; s < kShapes; ++s) {
        if (write_half) warp_buf[warp][s][half_idx] = b_v[s];
      }
    }
    __syncwarp();

    if (a.write != 0) {
      const bool valid_h = (base_p + (store_h >> 1)) < work;
      const uint64_t w_idx =
          valid_h ? rc_bank_index((base_p << 1) + store_h, a.write_stride) : 0;
      // 10 SMEM columns: 0..4 (shapes 0..4) and 5..9 (factors 1..5 -> cols 6..10).
#pragma unroll 1
      for (uint32_t sc = 0u; sc < uint32_t(kSmemCols); sc += 2u) {
        const uint32_t sm_col = sc + col_off;
        const uint32_t dst_col = (sm_col < uint32_t(kShapes)) ? sm_col : (sm_col + 1u);
        if (valid_h) {
          rc_st_f128(a.write, uint64_t(dst_col) * a.write_stride + w_idx,
                     warp_buf[warp][sm_col][store_h]);
        }
      }
      // 4 register-held columns: (f0=5, f6=11) and (f7=12, Exit=13).
      {
        const F128 val = rc_shfl_f128(reg_f0_f6, int(col_off * 16u + store_h));
        const uint32_t dst_col = col_off == 0u ? uint32_t(kShapes) : uint32_t(kShapes + 6);
        if (valid_h) rc_st_f128(a.write, uint64_t(dst_col) * a.write_stride + w_idx, val);
      }
      {
        const F128 val = rc_shfl_f128(reg_f7_ex, int(col_off * 16u + store_h));
        const uint32_t dst_col = col_off == 0u ? uint32_t(kShapes + 7) : uint32_t(kColumns - 1);
        if (valid_h && (col_off == 0u || has_exit)) {
          rc_st_f128(a.write, uint64_t(dst_col) * a.write_stride + w_idx, val);
        }
      }
    }

    // Convergent fetch of the 4 register-held columns for (2 * q_eval, 2 * q_eval + 1).
    const int h0 = int(2u * q_eval), h1 = h0 + 1;
    const F128 r_f0_l = rc_shfl_f128(reg_f0_f6, h0), r_f0_h = rc_shfl_f128(reg_f0_f6, h1);
    const F128 r_f6_l = rc_shfl_f128(reg_f0_f6, 16 + h0), r_f6_h = rc_shfl_f128(reg_f0_f6, 16 + h1);
    const F128 r_f7_l = rc_shfl_f128(reg_f7_ex, h0), r_f7_h = rc_shfl_f128(reg_f7_ex, h1);
    const F128 r_ex_l = has_exit ? rc_shfl_f128(reg_f7_ex, 16 + h0) : F128{0, 0};
    const F128 r_ex_h = has_exit ? rc_shfl_f128(reg_f7_ex, 16 + h1) : F128{0, 0};

    auto pair_lh = [&](uint32_t col, F128& lo, F128& hi) {
      if (col < uint32_t(kShapes)) {
        lo = warp_buf[warp][col][h0];
        hi = warp_buf[warp][col][h1];
      } else if (col == uint32_t(kShapes)) {
        lo = r_f0_l;
        hi = r_f0_h;
      } else if (col <= uint32_t(kShapes + 5)) {
        lo = warp_buf[warp][col - 1u][h0];
        hi = warp_buf[warp][col - 1u][h1];
      } else if (col == uint32_t(kShapes + 6)) {
        lo = r_f6_l;
        hi = r_f6_h;
      } else if (col == uint32_t(kShapes + 7)) {
        lo = r_f7_l;
        hi = r_f7_h;
      } else {
        lo = r_ex_l;
        hi = r_ex_h;
      }
    };
    auto present = [&](uint32_t col) -> bool {
      F128 lo, hi;
      pair_lh(col, lo, hi);
      return !is_zero(lo) || !is_zero(hi);
    };
    auto eval_node = [&](uint32_t pa, unsigned sl) -> F128 {
      const uint32_t eff = (sl == 1u) ? (pa & 6u) : pa;
      if (eff == 0u) return {0, 0};
      auto at = [&](uint32_t col) -> F128 {
        F128 lo, hi;
        pair_lh(col, lo, hi);
        return rc_eval_slot(lo, hi, sl);
      };
      F128 total = {0, 0};
      if (eff & 1u) {
        const F128 f0 = at(kShapes + L.columns[0]);
        if (!is_zero(f0)) {
          const F128 s0 = at(L.sources[0]);
          if (!is_zero(s0)) total = mul(s0, f0);
        }
      }
      if (eff & 14u) {
        const F128 f1 = at(kShapes + L.columns[1]);
        if (!is_zero(f1)) {
          F128 inner = {0, 0};
          if (eff & 6u) {
            const F128 f2 = at(kShapes + L.columns[2]);
            if (!is_zero(f2)) {
              F128 trio = {0, 0};
              if (eff & 2u) {
                const F128 f3 = at(kShapes + L.columns[3]);
                if (!is_zero(f3)) {
                  const F128 s1 = at(L.sources[1]);
                  if (!is_zero(s1)) trio = mul(s1, f3);
                }
              }
              if (eff & 4u) {
                const F128 f4 = at(kShapes + L.columns[4]);
                if (!is_zero(f4)) {
                  const F128 s2 = at(L.sources[2]);
                  if (!is_zero(s2)) trio = f128_add(trio, mul(s2, f4));
                }
              }
              if (!is_zero(trio)) inner = mul(trio, f2);
            }
          }
          if (eff & 8u) {
            const F128 f5 = at(kShapes + L.columns[5]);
            if (!is_zero(f5)) {
              const F128 s3 = at(L.sources[3]);
              if (!is_zero(s3)) inner = f128_add(inner, mul(s3, f5));
            }
          }
          if (!is_zero(inner)) total = f128_add(total, mul(inner, f1));
        }
      }
      if (eff & 16u) {
        const F128 f6 = at(kShapes + L.columns[6]);
        const F128 f7 = at(kShapes + L.columns[7]);
        F128 selector = (!is_zero(f6) && !is_zero(f7)) ? mul(f6, f7) : F128{0, 0};
        if (has_exit) selector = f128_add(selector, at(kColumns - 1));
        if (!is_zero(selector)) {
          const F128 s4 = at(L.sources[4]);
          if (!is_zero(s4)) total = f128_add(total, mul(s4, selector));
        }
      }
      return total;
    };

    const uint64_t p = base_p + q_eval;
    uint32_t pair_active = (p < work) ? active : 0u;
    if (pair_active != 0u) {
      if (!present(kShapes + L.columns[0])) pair_active &= ~1u;
      if (!present(kShapes + L.columns[1])) pair_active &= ~14u;
      if (!present(kShapes + L.columns[2])) pair_active &= ~6u;
      if (!present(kShapes + L.columns[3])) pair_active &= ~2u;
      if (!present(kShapes + L.columns[4])) pair_active &= ~4u;
      if (!present(kShapes + L.columns[5])) pair_active &= ~8u;
      if (!(present(kShapes + L.columns[6]) && present(kShapes + L.columns[7])) &&
          !(has_exit && present(kColumns - 1))) {
        pair_active &= ~16u;
      }
    }
    const F128 w_mine = (slot_eval == 0u && pair_active != 0u)
        ? rc_pair_weight_ldg(a, p, lo_mask, mul) : F128{0, 0};
    const F128 weight = rc_shfl_f128(w_mine, int(q_eval));
    if (pair_active != 0u) {
      const F128 node = eval_node(pair_active, slot_eval);
      if (!is_zero(node)) prod_sum = f128_add(prod_sum, mul(weight, node));
    }
    if (need_q1) {
      F128 q1_tile = (pair_active != 0u && slot_eval == 0u)
          ? mul(weight, eval_node(pair_active, 4u))
          : F128{0, 0};
#pragma unroll
      for (int offset = 1; offset < kPairs; offset <<= 1) {
        q1_tile = f128_add(q1_tile, shuffle_xor(q1_tile, offset));
      }
      if (lane == 0u) warp_sums[4][warp] = f128_add(warp_sums[4][warp], q1_tile);
    }
    __syncwarp();
  }

  F128 val = prod_sum;
#pragma unroll
  for (int offset = 1; offset < kPairs; offset <<= 1) val = f128_add(val, shuffle_xor(val, offset));
  if ((lane & (kPairs - 1)) == 0) warp_sums[slot_eval][warp] = val;
  rc_store_partials<kRcFastWarps>(a, warp_sums);
}

// Round 0: 1 warp loads 32 consecutive cycles (16 pairs). Even lanes hold lo
// and evaluate q(0), q(α), leading; odd lanes hold hi and evaluate q(1), q(α+1)
// via the characteristic-2 identity hi ^ α(lo ^ hi) = lo ^ (α + 1)(lo ^ hi).
template <bool sparse>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_round_r0_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_factors[kRcSmemFactors];
  __shared__ F128 s_additive_scale;
  __shared__ uint32_t s_fac_off[kFactors];
  __shared__ uint32_t s_active;
  __shared__ F128 warp_sums[kReply][kRcWarps];
  rc_stage_nibble(s_nibble, a.image, a.layout.bytes);
  rc_stage_factors(a, s_factors, s_fac_off, true);
  if (threadIdx.x == 0) {
    s_active = uint32_t(load(a.state, kActive).lo);
    s_additive_scale = a.layout.additive ? load(a.state, kAdditive) : F128{0, 0};
    if (blockIdx.x == 0 && a.layout.additive) {
      reinterpret_cast<F128*>(a.state)[kActive].hi = 1ull;
    }
  }
  __syncthreads();

  const bool need_q1 = rc_need_q1<0>(a);
  const uint32_t work = uint32_t(a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs);
  const uint32_t total_tiles = (work + 15u) >> 4;
  const uint32_t grid_warps = gridDim.x * kRcWarps;
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  const bool is_odd = (lane & 1u) != 0;

  F128 r_end = {0, 0}, r_mid = {0, 0}, r_lead = {0, 0};
  for (uint32_t tile = blockIdx.x * kRcWarps + warp; tile < total_tiles; tile += grid_warps) {
    const uint32_t base_p = tile << 4;
    const uint32_t p = base_p + (lane >> 1);
    const bool valid = p < work;
    const uint32_t cycle = (base_p << 1) + lane;
    const RcRow row = valid ? rc_row(a, cycle) : RcRow{0, 0, false};

    uint32_t e_pack[kFactors / 2] = {};
    uint32_t nz = 0;
#pragma unroll
    for (int pos = 0; pos < kFactors; ++pos) {
      const uint32_t f = a.layout.columns[pos];
      const uint32_t e = valid ? rc_digit(a, cycle, a.layout.factor_digit[f], row.digits) : 0u;
      e_pack[pos >> 1] |= (e & 0xffffu) << (16 * (pos & 1));
      if (!is_zero(rc_factor_val(a, f, e, s_factors, s_fac_off[pos], mul))) nz |= 1u << pos;
    }
    const bool has_add = a.layout.additive && valid && row.exit && !is_zero(s_additive_scale);
    if (has_add) nz |= 1u << kFactors;
    const uint32_t pair_nz = nz | __shfl_xor_sync(0xffffffffu, nz, 1);

    uint32_t pair_active = valid ? s_active : 0u;
    if (!(pair_nz & (1u << 0))) pair_active &= ~1u;
    if (!(pair_nz & (1u << 1))) pair_active &= ~14u;
    if (!(pair_nz & (1u << 2))) pair_active &= ~6u;
    if (!(pair_nz & (1u << 3))) pair_active &= ~2u;
    if (!(pair_nz & (1u << 4))) pair_active &= ~4u;
    if (!(pair_nz & (1u << 5))) pair_active &= ~8u;
    if (!((pair_nz & (1u << 6)) && (pair_nz & (1u << 7))) && !(pair_nz & (1u << kFactors))) {
      pair_active &= ~16u;
    }
    if constexpr (sparse) {
      if (__all_sync(0xffffffffu, pair_active == 0)) continue;
    }

    uint32_t shapes_mask = kAllShapes;
    if constexpr (sparse) {
      shapes_mask = 0;
#pragma unroll
      for (int role = 0; role < kShapes; ++role) {
        if (pair_active & (1u << role)) shapes_mask |= 1u << a.layout.sources[role];
      }
    }
    F128 v[kShapes] = {};
    if (valid && shapes_mask != 0) rc_sources_regs(a, cycle, row, shapes_mask, s_nibble, v, mul);

    auto fac_at = [&](int pos) {
      const uint32_t e = (e_pack[pos >> 1] >> (16 * (pos & 1))) & 0xffffu;
      return rc_factor_val(a, a.layout.columns[pos], e, s_factors, s_fac_off[pos], mul);
    };
    if (a.write != 0 && valid) {
      const uint64_t w_idx = rc_bank_index(cycle, a.write_stride);
#pragma unroll
      for (int s = 0; s < kShapes; ++s) store(a.write, uint64_t(s) * a.write_stride + w_idx, v[s]);
#pragma unroll
      for (int pos = 0; pos < kFactors; ++pos) {
        store(a.write, uint64_t(kShapes + a.layout.columns[pos]) * a.write_stride + w_idx, fac_at(pos));
      }
      if (a.layout.additive) {
        store(a.write, uint64_t(kColumns - 1) * a.write_stride + w_idx,
              has_add ? s_additive_scale : F128{0, 0});
      }
    }

    auto pair_mid = [](F128 mine) {
      return f128_add(mine, rc_mul_alpha(f128_add(mine, shuffle_xor(mine, 1))));
    };
    auto pair_eval = [](F128 mine, F128& mid, F128& slope) {
      slope = f128_add(mine, shuffle_xor(mine, 1));
      mid = f128_add(mine, rc_mul_alpha(slope));
    };

    F128 end_val = {0, 0}, mid_val = {0, 0}, lead_val = {0, 0};
    {
      const F128 s0 = rc_role(v, a.layout.sources[0]), f0 = fac_at(0);
      const F128 s0_m = pair_mid(s0), f0_m = pair_mid(f0);
      if (pair_active & 1) {
        if (!is_odd || need_q1) end_val = mul(s0, f0);
        mid_val = mul(s0_m, f0_m);
      }
    }
    {
      const F128 s4 = rc_role(v, a.layout.sources[4]), f6 = fac_at(6), f7 = fac_at(7);
      const F128 add_v = has_add ? s_additive_scale : F128{0, 0};
      if ((pair_active & 16) && (!is_odd || need_q1)) {
        end_val = f128_add(end_val, mul(s4, f128_add(mul(f6, f7), add_v)));
      }
      const F128 inner_m = f128_add(mul(pair_mid(f6), pair_mid(f7)), pair_mid(add_v));
      const F128 s4_m = pair_mid(s4);
      if (pair_active & 16) mid_val = f128_add(mid_val, mul(s4_m, inner_m));
    }
    {
      F128 trio_end = {0, 0}, trio_mid = {0, 0}, trio_d = {0, 0};
      {
        const F128 s1 = rc_role(v, a.layout.sources[1]), f3 = fac_at(3);
        F128 s1_m, s1_d, f3_m, f3_d;
        pair_eval(s1, s1_m, s1_d);
        pair_eval(f3, f3_m, f3_d);
        if (pair_active & 2) {
          if (!is_odd || need_q1) trio_end = mul(s1, f3);
          trio_mid = mul(s1_m, f3_m);
          if (!is_odd) trio_d = mul(s1_d, f3_d);
        }
      }
      {
        const F128 s2 = rc_role(v, a.layout.sources[2]), f4 = fac_at(4);
        F128 s2_m, s2_d, f4_m, f4_d;
        pair_eval(s2, s2_m, s2_d);
        pair_eval(f4, f4_m, f4_d);
        if (pair_active & 4) {
          if (!is_odd || need_q1) trio_end = f128_add(trio_end, mul(s2, f4));
          trio_mid = f128_add(trio_mid, mul(s2_m, f4_m));
          if (!is_odd) trio_d = f128_add(trio_d, mul(s2_d, f4_d));
        }
      }
      F128 inner_end = {0, 0}, inner_mid = {0, 0};
      {
        const F128 f2 = fac_at(2);
        F128 f2_m, f2_d;
        pair_eval(f2, f2_m, f2_d);
        if (pair_active & 6) {
          if (!is_odd || need_q1) inner_end = mul(trio_end, f2);
          inner_mid = mul(trio_mid, f2_m);
          if (!is_odd) lead_val = mul(f2_d, trio_d);
        }
      }
      {
        const F128 s3 = rc_role(v, a.layout.sources[3]), f5 = fac_at(5);
        const F128 s3_m = pair_mid(s3), f5_m = pair_mid(f5);
        if (pair_active & 8) {
          if (!is_odd || need_q1) inner_end = f128_add(inner_end, mul(s3, f5));
          inner_mid = f128_add(inner_mid, mul(s3_m, f5_m));
        }
      }
      {
        const F128 f1 = fac_at(1);
        F128 f1_m, f1_d;
        pair_eval(f1, f1_m, f1_d);
        if (pair_active & 14) {
          if (!is_odd || need_q1) end_val = f128_add(end_val, mul(inner_end, f1));
          mid_val = f128_add(mid_val, mul(inner_mid, f1_m));
          if (!is_odd && (pair_active & 6)) lead_val = mul(f1_d, lead_val);
        }
      }
    }

    if (pair_active != 0) {
      const F128 weight = rc_pair_weight(a, p, (uint64_t(1) << a.lo_bits) - 1, mul);
      if (!is_odd || need_q1) r_end = f128_add(r_end, mul(weight, end_val));
      r_mid = f128_add(r_mid, mul(weight, mid_val));
      if (!is_odd && !is_zero(lead_val)) r_lead = f128_add(r_lead, mul(weight, lead_val));
    }
  }

#pragma unroll
  for (int offset = 16; offset >= 2; offset >>= 1) {
    r_end = f128_add(r_end, shuffle_xor(r_end, offset));
    r_mid = f128_add(r_mid, shuffle_xor(r_mid, offset));
    r_lead = f128_add(r_lead, shuffle_xor(r_lead, offset));
  }
  if (lane == 0) {
    warp_sums[0][warp] = r_end;
    warp_sums[1][warp] = r_lead;
    warp_sums[2][warp] = r_mid;
  } else if (lane == 1) {
    warp_sums[3][warp] = r_mid;
    warp_sums[4][warp] = r_end;
  }
  rc_store_partials(a, warp_sums);
}

// Decoded rounds 1 and 3: 1 warp loads 32 consecutive cycles (`32 >> (bound + 1)`
// pairs), binds `2^bound` cycles per half via warp shuffles, writes `a.write`
// when active, and evaluates pairs x reply slots in parallel across the warp.
template <int bound, bool sparse = false>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_round_warp_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  static_assert(bound == 1 || bound == kDecoded);
  constexpr int kCyclesPerHalf = 1 << bound;
  constexpr int kHalves = 32 / kCyclesPerHalf;
  constexpr int kPairs = kHalves / 2;
  constexpr int kPairLog = 4 - bound;
  constexpr int kCycleLog = bound + 1;

  __shared__ F128 s_nibble[256];
  __shared__ F128 s_factors[kRcSmemFactors];
  __shared__ F128 weights[bound == kDecoded ? (1 << kDecoded) : 1];
  __shared__ F128 warp_buf[kRcWarps][kColumns][kHalves];
  __shared__ F128 warp_sums[kReply][kRcWarps];
  __shared__ uint32_t s_fac_off[kFactors];
  rc_stage_nibble(s_nibble, a.image, a.layout.bytes);
  rc_stage_factors(a, s_factors, s_fac_off, false);
  if constexpr (bound == kDecoded) {
    if (threadIdx.x < (1u << kDecoded)) {
      F128 w = {1, 0};
      for (uint32_t j = 0; j < kDecoded; ++j) {
        const F128 r = load(a.draws[j], 0);
        w = mul(w, ((threadIdx.x >> j) & 1) ? r : f128_add(r, F128{1, 0}));
      }
      weights[threadIdx.x] = w;
    }
  }
  __syncthreads();

  const F128 draw0 = bound < kDecoded ? load(a.draws[0], 0) : F128{0, 0};
  const bool need_q1 = rc_need_q1<bound>(a);
  const uint32_t active = uint32_t(load(a.state, kActive).lo);
  const F128 additive_scale = a.layout.additive ? load(a.state, kAdditive) : F128{0, 0};
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const uint64_t work = a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs;
  const uint64_t total_tiles = (work + kPairs - 1) >> kPairLog;
  const uint64_t grid_warps = uint64_t(gridDim.x) * kRcWarps;
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  const F128 lane_w = bound == kDecoded ? weights[lane & 7u] : F128{0, 0};
  const unsigned half_idx = lane >> bound;
  const unsigned q_lane = lane >> kCycleLog;
  const unsigned q_eval = lane & (kPairs - 1);
  const unsigned slot_eval = lane >> kPairLog;

  auto bind_half = [&](F128 x, bool write_half) {
    if constexpr (bound == 1) {
      const F128 x1 = shuffle_xor(x, 1);
      return write_half ? rc_bind(x, x1, draw0, mul) : F128{0, 0};
    } else {
      x = is_zero(x) ? x : mul(lane_w, x);
      x = f128_add(x, shuffle_xor(x, 1));
      x = f128_add(x, shuffle_xor(x, 2));
      return f128_add(x, shuffle_xor(x, 4));
    }
  };

  F128Accumulator prod;
  F128 q1_sum = {0, 0};
  for (uint64_t tile = uint64_t(blockIdx.x) * kRcWarps + warp; tile < total_tiles;
       tile += grid_warps) {
    const uint64_t base_p = tile << kPairLog;
    const uint64_t p_lane = base_p + q_lane;
    const bool valid = p_lane < work;
    const bool write_half = (lane & (kCyclesPerHalf - 1)) == 0 && valid;
    const uint64_t cycle = (base_p << kCycleLog) + lane;
    const uint64_t w_idx = (a.write != 0 && write_half)
        ? rc_bank_index((base_p << 1) + half_idx, a.write_stride)
        : 0;
    const RcRow row = valid ? rc_row(a, cycle) : RcRow{0, 0, false};

#pragma unroll 1
    for (int f = 0; f < kFactors; ++f) {
      const F128 raw = valid ? rc_factor_cached(a, cycle, row, f, s_factors, s_fac_off[f], mul) : F128{0, 0};
      const F128 bound_val = bind_half(raw, write_half);
      if (write_half) {
        warp_buf[warp][kShapes + f][half_idx] = bound_val;
        if (a.write != 0) store(a.write, uint64_t(kShapes + f) * a.write_stride + w_idx, bound_val);
      }
    }
    if (a.layout.additive) {
      const F128 bound_val = bind_half((valid && row.exit) ? additive_scale : F128{0, 0}, write_half);
      if (write_half) {
        warp_buf[warp][kColumns - 1][half_idx] = bound_val;
        if (a.write != 0) store(a.write, uint64_t(kColumns - 1) * a.write_stride + w_idx, bound_val);
      }
    }

    uint32_t shapes_mask = kAllShapes;
    if constexpr (sparse) {
      __syncwarp();
      const uint32_t pair_active =
          valid ? rc_active_roles_warp(warp_buf[warp], q_lane, a.layout, active) : 0u;
      if (__all_sync(0xffffffffu, pair_active == 0)) {
        __syncwarp();
        continue;
      }
      shapes_mask = 0;
#pragma unroll
      for (int role = 0; role < kShapes; ++role) {
        if (pair_active & (1u << role)) shapes_mask |= 1u << a.layout.sources[role];
      }
    }

    F128 v[kShapes] = {};
    if (valid && shapes_mask != 0) rc_sources_regs(a, cycle, row, shapes_mask, s_nibble, v, mul);
#pragma unroll
    for (int s = 0; s < kShapes; ++s) {
      const F128 bound_val = bind_half(v[s], write_half);
      if (write_half) {
        warp_buf[warp][s][half_idx] = bound_val;
        if (a.write != 0) store(a.write, uint64_t(s) * a.write_stride + w_idx, bound_val);
      }
    }
    __syncwarp();

    const uint64_t p = base_p + q_eval;
    const bool eval_lane = (bound == 1) ? true : (slot_eval < 4 || (slot_eval == 4 && need_q1));
    if (p < work && eval_lane) {
      const uint32_t pair_active = rc_active_roles_warp(warp_buf[warp], q_eval, a.layout, active);
      if (pair_active != 0) {
        const F128 weight = rc_pair_weight(a, p, lo_mask, mul);
        const F128 node = rc_node_slot_warp(warp_buf[warp], q_eval, a.layout, pair_active, slot_eval, mul);
        prod.add(weight, node, mul.zero);
        if constexpr (bound == 1) {
          if (need_q1 && slot_eval == 0) {
            const F128 n4 = rc_node_slot_warp(warp_buf[warp], q_eval, a.layout, pair_active, 4, mul);
            q1_sum = f128_add(q1_sum, mul(weight, n4));
          }
        }
      }
    }
    __syncwarp();
  }

  F128 val = prod.reduce();
#pragma unroll
  for (int offset = 1; offset < kPairs; offset <<= 1) val = f128_add(val, shuffle_xor(val, offset));
  if ((lane & (kPairs - 1)) == 0 && slot_eval < (bound == 1 ? 4u : uint32_t(kReply))) {
    warp_sums[slot_eval][warp] = val;
  }
  if constexpr (bound == 1) {
#pragma unroll
    for (int offset = 1; offset < kPairs; offset <<= 1) {
      q1_sum = f128_add(q1_sum, shuffle_xor(q1_sum, offset));
    }
    if (lane == 0) warp_sums[4][warp] = q1_sum;
  }
  rc_store_partials(a, warp_sums);
}

__device__ __forceinline__ F128 rc_eval_a(F128 l, F128 h) {
  return f128_add(l, rc_mul_alpha(f128_add(l, h)));
}

__device__ __forceinline__ F128 rc_eval_b(F128 l, F128 h) {
  return f128_add(h, rc_mul_alpha(f128_add(l, h)));
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_bank_round_kernel(const __grid_constant__ RcRoundArgs a, F128Mul mul) {
  __shared__ F128 s_draw0;
  __shared__ uint32_t s_active;
  __shared__ uint32_t s_has_exit;
  if (threadIdx.x == 0) {
    s_draw0 = load(a.draws[0], 0);
    const F128 af = load(a.state, kActive);
    s_active = uint32_t(af.lo);
    s_has_exit = (a.layout.additive && af.hi != 0ull) ? 1u : 0u;
  }
  __syncthreads();
  const bool need_q1 = rc_need_q1<-1>(a);
  const bool has_exit = s_has_exit != 0u;
  const uint32_t work = uint32_t(a.prefix_pairs < a.pairs ? a.prefix_pairs + 1 : a.pairs);
  const bool stream_io = work > 2048u;
  const RcImage& L = a.layout;

  F128 sums[kReply] = {};
  for (uint32_t p = blockIdx.x * kRcThreads + threadIdx.x; p < work; p += gridDim.x * kRcThreads) {
    const uint32_t e0 = 2u * p, e1 = e0 + 1u;
    const bool repeat0 = uint64_t(2u * e0) >= a.read_last;
    const bool repeat1 = uint64_t(2u * e1) >= a.read_last;
    const uint64_t first0 = repeat0 ? a.read_last : uint64_t(2u * e0);
    const uint64_t first1 = repeat1 ? a.read_last : uint64_t(2u * e1);
    const uint32_t low0 = uint32_t(rc_bank_index(first0, a.read_stride));
    const uint32_t high0 = uint32_t(rc_bank_index(first0 + 1, a.read_stride));
    const uint32_t low1 = uint32_t(rc_bank_index(first1, a.read_stride));
    const uint32_t high1 = uint32_t(rc_bank_index(first1 + 1, a.read_stride));

    auto rd = [&](uint64_t idx) -> F128 {
      return stream_io ? rc_ld_f128_cs(a.read, idx) : load(a.read, idx);
    };
    auto wr = [&](uint64_t idx, F128 v) {
      if (stream_io) rc_st_f128(a.write, idx, v);
      else store(a.write, idx, v);
    };
    auto load_pair = [&](uint32_t col, F128& lo_out, F128& hi_out) {
      const uint64_t rcol = uint64_t(col) * a.read_stride;
      const F128 draw0 = s_draw0;
      const F128 l0 = rd(rcol + low0);
      lo_out = repeat0 ? l0 : rc_bind(l0, rd(rcol + high0), draw0, mul);
      const F128 l1 = rd(rcol + low1);
      hi_out = repeat1 ? l1 : rc_bind(l1, rd(rcol + high1), draw0, mul);
      if (a.write != 0) {
        const uint64_t wcol = uint64_t(col) * a.write_stride;
        wr(wcol + rc_bank_index(e0, a.write_stride), lo_out);
        wr(wcol + rc_bank_index(e1, a.write_stride), hi_out);
      }
    };

    const F128 weight = rc_pair_weight(a, p, (uint64_t(1) << a.lo_bits) - 1, mul);
    const uint32_t active = s_active;

    {
      F128 f1_lo, f1_hi, f2_lo, f2_hi;
      load_pair(kShapes + L.columns[1], f1_lo, f1_hi);
      load_pair(kShapes + L.columns[2], f2_lo, f2_hi);
      const bool f1_on = (active & 14) && (!is_zero(f1_lo) || !is_zero(f1_hi));
      const bool f2_on = f1_on && (active & 6) && (!is_zero(f2_lo) || !is_zero(f2_hi));

      F128 t0 = {0, 0}, t1 = {0, 0}, t2 = {0, 0};
#pragma unroll
      for (int role = 1; role <= 2; ++role) {
        F128 sl, sh, fl, fh;
        load_pair(L.sources[role], sl, sh);
        load_pair(kShapes + L.columns[role + 2], fl, fh);
        if (f2_on && (active & (1u << role)) && (!is_zero(fl) || !is_zero(fh))) {
          t0 = f128_add(t0, mul(sl, fl));
          t1 = f128_add(t1, mul(sh, fh));
          t2 = f128_add(t2, mul(f128_add(sl, sh), f128_add(fl, fh)));
        }
      }
      F128 u0 = {}, u1 = {}, ua = {}, cubic = {};
      if (f2_on) {
        const F128 linear = f128_add(f128_add(t0, t1), t2);
        const F128 ta = f128_add(t0, rc_mul_alpha(f128_add(linear, rc_mul_alpha(t2))));
        u0 = mul(t0, f2_lo);
        u1 = mul(t1, f2_hi);
        ua = mul(ta, rc_eval_a(f2_lo, f2_hi));
        cubic = mul(t2, f128_add(f2_lo, f2_hi));
      }
      F128 sl, sh, fl, fh;
      load_pair(L.sources[3], sl, sh);
      load_pair(kShapes + L.columns[5], fl, fh);
      if (f1_on && (active & 8) && (!is_zero(fl) || !is_zero(fh))) {
        u0 = f128_add(u0, mul(sl, fl));
        u1 = f128_add(u1, mul(sh, fh));
        ua = f128_add(ua, mul(rc_eval_a(sl, sh), rc_eval_a(fl, fh)));
      }
      if (f1_on) {
        const F128 wf1_lo = mul(weight, f1_lo), wf1_hi = mul(weight, f1_hi);
        sums[0] = f128_add(sums[0], mul(u0, wf1_lo));
        sums[2] = f128_add(sums[2], mul(ua, rc_eval_a(wf1_lo, wf1_hi)));
        sums[3] = f128_add(sums[3], mul(rc_extend_cubic(u0, u1, ua, cubic), rc_eval_b(wf1_lo, wf1_hi)));
        if (need_q1) sums[4] = f128_add(sums[4], mul(u1, wf1_hi));
        if (f2_on) sums[1] = f128_add(sums[1], mul(cubic, f128_add(wf1_lo, wf1_hi)));
      }
    }

    // Role 0 (variant).
    {
      F128 s_lo, s_hi, f_lo, f_hi;
      load_pair(L.sources[0], s_lo, s_hi);
      load_pair(kShapes + L.columns[0], f_lo, f_hi);
      if ((active & 1) && (!is_zero(f_lo) || !is_zero(f_hi))) {
        const F128 ws_lo = mul(weight, s_lo), ws_hi = mul(weight, s_hi);
        sums[0] = f128_add(sums[0], mul(ws_lo, f_lo));
        sums[2] = f128_add(sums[2], mul(rc_eval_a(ws_lo, ws_hi), rc_eval_a(f_lo, f_hi)));
        sums[3] = f128_add(sums[3], mul(rc_eval_b(ws_lo, ws_hi), rc_eval_b(f_lo, f_hi)));
        if (need_q1) sums[4] = f128_add(sums[4], mul(ws_hi, f_hi));
      }
    }

    // Role 4 (branch).
    {
      F128 s_lo, s_hi, f6_lo, f6_hi, f7_lo, f7_hi, add_lo = {0, 0}, add_hi = {0, 0};
      load_pair(L.sources[4], s_lo, s_hi);
      load_pair(kShapes + L.columns[6], f6_lo, f6_hi);
      load_pair(kShapes + L.columns[7], f7_lo, f7_hi);
      if (has_exit) load_pair(kColumns - 1, add_lo, add_hi);
      const bool f6_nz = !is_zero(f6_lo) || !is_zero(f6_hi);
      const bool f7_nz = !is_zero(f7_lo) || !is_zero(f7_hi);
      const bool add_nz = has_exit && (!is_zero(add_lo) || !is_zero(add_hi));
      if ((active & 16) && ((f6_nz && f7_nz) || add_nz)) {
        const F128 ws_lo = mul(weight, s_lo), ws_hi = mul(weight, s_hi);
        sums[0] = f128_add(sums[0], mul(ws_lo, f128_add(mul(f6_lo, f7_lo), add_lo)));
        sums[2] = f128_add(sums[2], mul(rc_eval_a(ws_lo, ws_hi),
                                        f128_add(mul(rc_eval_a(f6_lo, f6_hi), rc_eval_a(f7_lo, f7_hi)),
                                                 rc_eval_a(add_lo, add_hi))));
        sums[3] = f128_add(sums[3], mul(rc_eval_b(ws_lo, ws_hi),
                                        f128_add(mul(rc_eval_b(f6_lo, f6_hi), rc_eval_b(f7_lo, f7_hi)),
                                                 rc_eval_b(add_lo, add_hi))));
        if (need_q1) sums[4] = f128_add(sums[4], mul(ws_hi, f128_add(mul(f6_hi, f7_hi), add_hi)));
      }
    }
  }

  rc_block_reduce<kReply>(sums);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < kReply; ++k) store(a.state, kPartials + uint64_t(blockIdx.x) * kReply + k, sums[k]);
  }
}

__global__ void rc_configure_kernel(RcConfigureArgs a, F128Mul mul) {
  const F128 one = {1, 0};
  F128 shape[kShapes];
#pragma unroll
  for (int s = 0; s < kShapes; ++s) shape[s] = load(a.coefficients[s], 0);
  F128 coefficient[kShapes];
  uint32_t active = 0;
#pragma unroll
  for (int r = 0; r < kShapes; ++r) {
    coefficient[r] = rc_role(shape, a.sources[r]);
    if (!is_zero(coefficient[r])) active |= 1u << r;
  }
  // One block per factor keeps the scaled tables independent and immutable across rounds.
  if (blockIdx.x < kFactors) {
    const int f = blockIdx.x;
    const F128 c = rc_role(coefficient, a.kind[f]);
    const bool scaled = !is_zero(c);
    if (threadIdx.x == 0) {
      store(a.state, kScale + f, scaled ? c : one);
      store(a.state, kInverse + f, scaled ? rc_inverse(c, mul) : one);
    }
    const uint32_t len = a.factor_lens[f];
    if (len <= kFactorCacheLen) {
      for (uint32_t e = threadIdx.x; e < len; e += blockDim.x) {
        const F128 value = load(a.image, a.factor_tables[f] + e);
        store(a.state, kFactorCache + f * kFactorCacheLen + e, scaled ? mul(c, value) : value);
      }
    }
    return;
  }
  if (threadIdx.x < a.log_t) {
    store(a.state, kRCycleInv + threadIdx.x, rc_inverse(load(a.r_cycle, threadIdx.x), mul));
  }
  if (threadIdx.x != 0) return;
  const F128 c = rc_role(coefficient, a.additive_role);
  const bool scaled = !is_zero(c);
  store(a.state, kAdditive, scaled ? c : one);
  store(a.state, kAdditive + 1, scaled ? rc_inverse(c, mul) : one);
  store(a.state, kActive, F128{active, 0});
  store(a.state, kScalar, one);
  F128 claim = {0, 0};
#pragma unroll
  for (int s = 0; s < kShapes; ++s) claim = f128_add(claim, mul(shape[s], load(a.claims, s)));
  store(a.state, kClaim, claim);
  for (int k = 0; k < 6; ++k) store(a.state, kMessage + k, F128{0, 0});
}

__device__ F128 rc_evaluate(uint64_t state, int at, int len, F128 x, F128Mul mul) {
  F128 value = {0, 0};
  for (int k = len - 1; k >= 0; --k) value = f128_add(mul(value, x), load(state, at + k));
  return value;
}

// Every array below is indexed by unrolled constants so that it stays in registers.
__global__ void rc_finish_kernel(RcFinishArgs a, F128Mul mul) {
  const F128 one = {1, 0};
  F128 reply[kReply] = {};
  for (uint32_t b = threadIdx.x; b < a.blocks; b += kRcThreads) {
#pragma unroll
    for (int k = 0; k < kReply; ++k) {
      reply[k] = f128_add(reply[k], load(a.state, kPartials + uint64_t(b) * kReply + k));
    }
  }
  rc_block_reduce<kReply>(reply);
  if (threadIdx.x != 0) return;
  F128 claim = load(a.state, kClaim), scalar = load(a.state, kScalar);
  if (a.round != 0) {
    const F128 r = load(a.bind, 0);
    claim = rc_evaluate(a.state, kMessage, 6, r, mul);
    scalar = mul(scalar, f128_add(f128_add(one, load(a.r_cycle, a.round - 1)), r));
  }
  // Scale q by scalar so m(t) = (t0 + t) * Q(t) avoids inverting scalar * r_cur each round.
  const F128 r_cur = load(a.r_cycle, a.round);
  const F128 t0 = f128_add(one, r_cur);
  const F128 q0 = mul(scalar, reply[0]), leading = mul(scalar, reply[1]);
  const F128 qa = mul(scalar, reply[2]), qb = mul(scalar, reply[3]);
  F128 q1;
  if (!is_zero(scalar) && !is_zero(r_cur)) {
    q1 = mul(f128_add(claim, mul(t0, q0)), load(a.state, kRCycleInv + a.round));
  } else {
    // Singular rounds still enforce endpoint sum consistency at this op.
    q1 = mul(scalar, reply[4]);
    if (!is_zero(f128_add(mul(t0, q0), claim)) && load(a.status, 0).lo == 0) {
      store(a.status, 0, F128{a.op + 1, kRoundSum});
    }
  }
  const F128 alpha = {2, 0}, alpha1 = {3, 0};
  const F128 inv_a = {a.inv_a[0], a.inv_a[1]}, inv_a1 = {a.inv_a1[0], a.inv_a1[1]};
  const F128 a4 = {a.a4[0], a.a4[1]};
  const F128 p0 = q0, p1 = f128_add(q1, leading);
  const F128 pa = f128_add(qa, mul(leading, a4));
  const F128 pb = f128_add(qb, mul(leading, f128_add(a4, one)));
  const F128 f01 = f128_add(p1, p0);
  const F128 f12 = mul(f128_add(pa, p1), inv_a1);
  const F128 f23 = f128_add(pb, pa);
  const F128 f012 = mul(f128_add(f12, f01), inv_a);
  const F128 f123 = mul(f128_add(f23, f12), inv_a);
  const F128 f0123 = mul(f128_add(f123, f012), inv_a1);
  const F128 q[5] = {p0, f128_add(f128_add(f01, f012), mul(alpha, f0123)), f128_add(f012, mul(alpha1, f0123)),
                     f0123, leading};
  const F128 m[6] = {mul(q[0], t0),
                     f128_add(mul(q[1], t0), q[0]),
                     f128_add(mul(q[2], t0), q[1]),
                     f128_add(mul(q[3], t0), q[2]),
                     f128_add(mul(q[4], t0), q[3]),
                     q[4]};
#pragma unroll
  for (int k = 0; k < 6; ++k) store(a.state, kMessage + k, m[k]);
  store(a.state, kClaim, claim);
  store(a.state, kScalar, scalar);
  store(a.out, 0, m[0]);
#pragma unroll
  for (int k = 2; k < 6; ++k) store(a.out, k - 1, m[k]);
  store(a.out, 5, m[1]);
}

// Use PC histogram compression when the dead bank fits all program rows and
// the active cycle prefix amortizes the O(row_count) reduction pass.
__host__ __device__ __forceinline__ bool rc_use_endpoint_hist(const RcEndpointArgs& a) {
  const uint64_t rows = a.layout.row_count;
  return a.hist != 0 && rows > 0 && rows <= a.hist_cap && a.prefix >= 256 && a.prefix >= 4 * rows;
}

__device__ __forceinline__ bool rc_warp_coalesce_row(uint32_t row, F128& val) {
  const unsigned active = __activemask();
  const unsigned peers = __match_any_sync(active, row);
  const unsigned leader = uint32_t(__ffs(int(peers)) - 1);
  const unsigned lane = threadIdx.x & 31u;
  if (peers != (1u << lane)) {
    uint64_t lo = val.lo, hi = val.hi;
    unsigned mask = peers & ~(1u << leader);
    while (mask != 0u) {
      const unsigned src = uint32_t(__ffs(int(mask)) - 1);
      const unsigned a_lo = __shfl_sync(peers, unsigned(val.lo), int(src));
      const unsigned b_lo = __shfl_sync(peers, unsigned(val.lo >> 32), int(src));
      const unsigned a_hi = __shfl_sync(peers, unsigned(val.hi), int(src));
      const unsigned b_hi = __shfl_sync(peers, unsigned(val.hi >> 32), int(src));
      if (lane == leader) {
        lo ^= uint64_t(a_lo) | (uint64_t(b_lo) << 32);
        hi ^= uint64_t(a_hi) | (uint64_t(b_hi) << 32);
      }
      mask &= mask - 1u;
    }
    if (lane != leader) return false;
    val = {lo, hi};
  }
  return !is_zero(val);
}

__global__ void rc_endpoint_equality(const __grid_constant__ RcEndpointArgs a, F128Mul mul) {
  const uint32_t low_bits = a.log_t / 2;
  const uint32_t high_bits = a.log_t - low_bits;
  const uint64_t low_len = uint64_t(1) << low_bits;
  const uint64_t total = low_len + (uint64_t(1) << high_bits);
  const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = tid; i < total; i += stride) {
    const bool high = i >= low_len;
    const uint64_t index = high ? i - low_len : i;
    const uint32_t start = high ? low_bits : 0;
    const uint32_t bits = high ? high_bits : low_bits;
    F128 eq = {1, 0};
    for (uint32_t bit = 0; bit < bits; ++bit) {
      const F128 r = load(a.draws[start + bit], 0);
      eq = mul(eq, ((index >> bit) & 1) ? r : f128_add(r, F128{1, 0}));
    }
    store(a.scratch, kScannedFields + i, eq);
  }
  if (rc_use_endpoint_hist(a)) {
    if (blockIdx.x == 0 && threadIdx.x < kScannedFields) {
      if (threadIdx.x >= kMaxWords || ((a.skip_word_mask >> threadIdx.x) & 1u) == 0u) {
        store(a.scratch, threadIdx.x, F128{0, 0});
      }
    }
    for (uint64_t k = tid; k < a.layout.row_count; k += stride) store(a.hist, k, F128{0, 0});
  }
}

constexpr uint32_t kEndpointWordGroup = 4;
static_assert(kMaxWords == 2 * kEndpointWordGroup);

__host__ __device__ __forceinline__ uint32_t rc_endpoint_active_word_groups(const RcEndpointArgs& a) {
  uint32_t active = 0u;
  for (uint32_t w = 0u; w < a.words_len && w < uint32_t(kMaxWords); ++w) {
    if (((a.skip_word_mask >> w) & 1u) == 0u) ++active;
  }
  return (active + kEndpointWordGroup - 1u) / kEndpointWordGroup;
}

template <bool Fetched>
__device__ void rc_endpoint_scan_group(const RcEndpointArgs& a, uint32_t group_idx,
                                       const F128* s_nibble, F128Mul mul) {
  constexpr uint32_t fields = Fetched ? (kBytecodeWords + 3) : kEndpointWordGroup;
  constexpr uint32_t products = Fetched ? kBytecodeWords : kEndpointWordGroup;
  uint32_t packed_slots = 0u;
  uint32_t slot_count = 0u;
  if constexpr (!Fetched) {
    uint32_t seen = 0u;
    const uint32_t want_start = group_idx * kEndpointWordGroup;
    for (uint32_t w = 0u; w < a.words_len && w < uint32_t(kMaxWords); ++w) {
      if (((a.skip_word_mask >> w) & 1u) != 0u) continue;
      if (seen >= want_start && slot_count < kEndpointWordGroup) {
        packed_slots |= (w << (slot_count * 8u));
        ++slot_count;
      }
      ++seen;
    }
  }
  const uint32_t low_bits = a.log_t / 2;
  const uint64_t low_len = uint64_t(1) << low_bits;
  const uint64_t partials = kScannedFields + low_len + (uint64_t(1) << (a.log_t - low_bits));
  const uint64_t active_low = a.prefix < low_len ? a.prefix : low_len;
  const uint32_t low_blocks = uint32_t((active_low + kRcFastThreads - 1) / kRcFastThreads);
  const bool history_ok =
      a.history_fault == 0 || *reinterpret_cast<const uint32_t*>(a.history_fault) == 0;
  F128 sums[fields] = {};
  if (low_blocks != 0u) {
    const uint32_t partitions = a.blocks / low_blocks;
    const uint64_t low = uint64_t(blockIdx.x % low_blocks) * kRcFastThreads + threadIdx.x;
    const uint32_t first_high = blockIdx.x / low_blocks;
    if (low < active_low && first_high < partitions) {
      F128Accumulator accum[products];
      F128 advice = {0, 0};
      F128 straddle[2] = {{0, 0}, {0, 0}};
      for (uint64_t high = first_high, cycle = low + high * low_len; cycle < a.prefix;
           high += partitions, cycle += partitions * low_len) {
        const F128 weight = rc_ldg_f128(a.scratch, kScannedFields + low_len + high);
        if constexpr (Fetched) {
          const uint32_t row = rc_ld_u32(reinterpret_cast<const uint32_t*>(a.index) + cycle);
          if (row < a.layout.row_count) {
            const uint64_t base = rc_endpoint_row(a.layout, row);
#pragma unroll
            for (uint32_t w = 0; w < kBytecodeWords; ++w) {
              const F128 val = rc_ldg_f128(a.image, base + w);
              if (!is_zero(val)) accum[w].add(weight, val, mul.zero);
            }
            if ((rc_ldg_f128(a.image, base + kBytecodeWords).hi & 2) != 0) {
              advice = f128_add(advice, weight);
            }
          }
          if (history_ok) {
#pragma unroll
            for (int f = 0; f < 2; ++f) {
              if (a.crossings[f] != 0 &&
                  ((rc_ld_u64(reinterpret_cast<const uint64_t*>(a.crossings[f]) + (cycle >> 6)) >>
                    (cycle & 63)) & 1ull) != 0) {
                straddle[f] = f128_add(straddle[f], weight);
              }
            }
          }
        } else {
#pragma unroll
          for (uint32_t i = 0; i < kEndpointWordGroup; ++i) {
            if (i < slot_count) {
              const uint32_t sw = (packed_slots >> (i * 8u)) & 0xffu;
              const uint64_t value =
                  rc_ld_u64(reinterpret_cast<const uint64_t*>(a.words[sw]) + cycle);
              if (value != 0ull) accum[i].add(weight, rc_lift_nibble(s_nibble, value), mul.zero);
            }
          }
        }
      }
      const F128 weight = rc_ldg_f128(a.scratch, kScannedFields + low);
#pragma unroll
      for (uint32_t w = 0; w < products; ++w) sums[w] = mul(weight, accum[w].reduce());
      if constexpr (Fetched) {
        sums[kBytecodeWords] = mul(weight, advice);
        sums[kBytecodeWords + 1] = mul(weight, straddle[0]);
        sums[kBytecodeWords + 2] = mul(weight, straddle[1]);
      }
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0 && a.prefix < a.cycles) {
    const F128 weight = rc_suffix_mass(a.log_t, __ffsll(a.prefix) - 1,
                                       [&](uint32_t bit) { return load(a.draws[bit], 0); }, mul);
    if constexpr (Fetched) {
      const uint32_t row = reinterpret_cast<const uint32_t*>(a.index)[a.prefix];
      if (row < a.layout.row_count) {
        const uint64_t base = rc_endpoint_row(a.layout, row);
#pragma unroll
        for (uint32_t w = 0; w < kBytecodeWords; ++w) {
          const F128 val = load(a.image, base + w);
          if (!is_zero(val)) sums[w] = f128_add(sums[w], mul(weight, val));
        }
        if ((load(a.image, base + kBytecodeWords).hi & 2) != 0) {
          sums[kBytecodeWords] = f128_add(sums[kBytecodeWords], weight);
        }
      }
      if (history_ok) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          if (a.crossings[f] != 0 &&
              ((reinterpret_cast<const uint64_t*>(a.crossings[f])[a.prefix >> 6] >> (a.prefix & 63)) &
               1ull) != 0) {
            sums[kBytecodeWords + 1 + f] = f128_add(sums[kBytecodeWords + 1 + f], weight);
          }
        }
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < kEndpointWordGroup; ++i) {
        if (i < slot_count) {
          const uint32_t sw = (packed_slots >> (i * 8u)) & 0xffu;
          const uint64_t value = reinterpret_cast<const uint64_t*>(a.words[sw])[a.prefix];
          if (value != 0ull) sums[i] = f128_add(sums[i], mul(weight, rc_lift_nibble(s_nibble, value)));
        }
      }
    }
  }
  rc_block_reduce<fields, kRcFastWarps>(sums);
  if (threadIdx.x == 0) {
    if constexpr (Fetched) {
#pragma unroll
      for (uint32_t w = 0; w < fields; ++w) {
        store(a.scratch, partials + uint64_t(blockIdx.x) * kScannedFields + kMaxWords + w, sums[w]);
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < kEndpointWordGroup; ++i) {
        if (i < slot_count) {
          const uint32_t sw = (packed_slots >> (i * 8u)) & 0xffu;
          store(a.scratch, partials + uint64_t(blockIdx.x) * kScannedFields + sw, sums[i]);
        }
      }
    }
  }
}

// High-outer 2048-entry SMEM hash table (or direct-mapped SMEM when row_count <= 2048):
// coalesced streaming `index` loads, eq_lo accumulated in SMEM with 0 muls in the inner loop,
// and a single mul(eq_hi, val) flush per occupied slot per high slice.
__device__ void rc_endpoint_scan_fetched_hist(const RcEndpointArgs& a, F128* smem, F128Mul mul) {
  const uint32_t low_bits = a.log_t / 2;
  const uint64_t low_len = uint64_t(1) << low_bits;
  const uint64_t hi_count = (a.prefix + low_len - 1) / low_len;
  const uint64_t partials = kScannedFields + low_len + (uint64_t(1) << (a.log_t - low_bits));
  const bool history_ok =
      a.history_fault == 0 || *reinterpret_cast<const uint32_t*>(a.history_fault) == 0;
  const uint32_t row_count = uint32_t(a.layout.row_count);
  const bool direct_map = row_count <= kEpHashSize;
  F128* const global_hist = reinterpret_cast<F128*>(a.hist);
  F128* const s_vals = smem;
  uint32_t* const s_keys = reinterpret_cast<uint32_t*>(smem + kEpHashSize);
  const uint32_t init_n = direct_map ? row_count : kEpHashSize;
  for (uint32_t i = threadIdx.x; i < init_n; i += kRcFastThreads) {
    s_vals[i] = {0, 0};
    if (!direct_map) s_keys[i] = 0xffffffffu;
  }
  __syncthreads();

  F128 straddle[2] = {{0, 0}, {0, 0}};
  const uint32_t* const index_ptr = reinterpret_cast<const uint32_t*>(a.index);
  for (uint64_t high = blockIdx.x; high < hi_count; high += gridDim.x) {
    const F128 eq_hi = rc_ldg_f128(a.scratch, kScannedFields + low_len + high);
    const uint64_t base_cycle = high * low_len;
    const uint64_t rem = a.prefix - base_cycle;
    const uint64_t slice_len = rem < low_len ? rem : low_len;
    F128 straddle_slice[2] = {{0, 0}, {0, 0}};
    for (uint64_t low = threadIdx.x; low < slice_len; low += kRcFastThreads) {
      const uint64_t cycle = base_cycle + low;
      const F128 eq_lo = rc_ldg_f128(a.scratch, kScannedFields + low);
      const uint32_t row = rc_ld_u32(index_ptr + cycle);
      if (row < row_count) {
        F128 val = eq_lo;
        if (rc_warp_coalesce_row(row, val)) {
          if (direct_map) {
            rc_atomic_xor_f128(&s_vals[row], val);
          } else {
            const uint32_t h = (row * 0x9e3779b1u) >> 21;
            bool placed = false;
            for (uint32_t probe = 0u; probe < 16u; ++probe) {
              const uint32_t slot = (h + probe) & kEpHashMask;
              const uint32_t cur = *static_cast<volatile uint32_t*>(&s_keys[slot]);
              if (cur == row) {
                rc_atomic_xor_f128(&s_vals[slot], val);
                placed = true;
                break;
              }
              if (cur == 0xffffffffu) {
                const uint32_t prev = atomicCAS(&s_keys[slot], 0xffffffffu, row);
                if (prev == 0xffffffffu || prev == row) {
                  rc_atomic_xor_f128(&s_vals[slot], val);
                  placed = true;
                  break;
                }
              }
            }
            if (!placed) rc_atomic_xor_f128(global_hist + row, mul(eq_hi, val));
          }
        }
      }
      if (history_ok) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          if (a.crossings[f] != 0 &&
              ((rc_ld_u64(reinterpret_cast<const uint64_t*>(a.crossings[f]) + (cycle >> 6)) >>
                (cycle & 63)) & 1ull) != 0) {
            straddle_slice[f] = f128_add(straddle_slice[f], eq_lo);
          }
        }
      }
    }
    if (history_ok) {
      if (!is_zero(straddle_slice[0])) straddle[0] = f128_add(straddle[0], mul(eq_hi, straddle_slice[0]));
      if (!is_zero(straddle_slice[1])) straddle[1] = f128_add(straddle[1], mul(eq_hi, straddle_slice[1]));
    }
    __syncthreads();
    if (direct_map) {
      for (uint32_t i = threadIdx.x; i < row_count; i += kRcFastThreads) {
        const F128 v = s_vals[i];
        if (!is_zero(v)) {
          s_vals[i] = {0, 0};
          rc_atomic_xor_f128(global_hist + i, mul(eq_hi, v));
        }
      }
    } else {
      for (uint32_t i = threadIdx.x; i < kEpHashSize; i += kRcFastThreads) {
        const uint32_t k = s_keys[i];
        if (k != 0xffffffffu) {
          const F128 v = s_vals[i];
          s_keys[i] = 0xffffffffu;
          s_vals[i] = {0, 0};
          if (!is_zero(v)) rc_atomic_xor_f128(global_hist + k, mul(eq_hi, v));
        }
      }
    }
    __syncthreads();
  }
  if (blockIdx.x == 0 && threadIdx.x == 0 && a.prefix < a.cycles) {
    const F128 weight = rc_suffix_mass(a.log_t, __ffsll(a.prefix) - 1,
                                       [&](uint32_t bit) { return load(a.draws[bit], 0); }, mul);
    const uint32_t row = index_ptr[a.prefix];
    if (row < row_count) rc_atomic_xor_f128(global_hist + row, weight);
    if (history_ok) {
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        if (a.crossings[f] != 0 &&
            ((reinterpret_cast<const uint64_t*>(a.crossings[f])[a.prefix >> 6] >> (a.prefix & 63)) &
             1ull) != 0) {
          straddle[f] = f128_add(straddle[f], weight);
        }
      }
    }
  }
  rc_block_reduce<2, kRcFastWarps>(straddle);
  if (threadIdx.x == 0) {
    store(a.scratch, partials + uint64_t(blockIdx.x) * kScannedFields + kEndpointWords + 1, straddle[0]);
    store(a.scratch, partials + uint64_t(blockIdx.x) * kScannedFields + kEndpointWords + 2, straddle[1]);
  }
}

__global__ void __launch_bounds__(kRcFastThreads, 2)
rc_endpoint_scan(const __grid_constant__ RcEndpointArgs a, F128Mul mul) {
  extern __shared__ F128 smem[];
  const uint32_t word_groups = rc_endpoint_active_word_groups(a);
  if (blockIdx.y == word_groups) {
    if (rc_use_endpoint_hist(a)) {
      rc_endpoint_scan_fetched_hist(a, smem, mul);
    } else {
      rc_endpoint_scan_group<true>(a, 0u, nullptr, mul);
    }
  } else {
    rc_stage_nibble(smem, a.image, a.layout.bytes);
    __syncthreads();
    rc_endpoint_scan_group<false>(a, blockIdx.y, smem, mul);
  }
}

__global__ void rc_endpoint_reduce(RcEndpointArgs a) {
  const uint32_t low_bits = a.log_t / 2;
  const uint64_t partials =
      kScannedFields + (uint64_t(1) << low_bits) + (uint64_t(1) << (a.log_t - low_bits));
  const uint32_t word = threadIdx.x;
  if (word >= kScannedFields) return;
  if (word < kMaxWords && ((a.skip_word_mask >> word) & 1u) != 0u) return;
  F128 sum = {0, 0};
  if (word >= kMaxWords || word < a.words_len) {
    for (uint32_t b = 0; b < a.blocks; ++b) {
      sum = f128_add(sum, load(a.scratch, partials + uint64_t(b) * kScannedFields + word));
    }
  }
  store(a.scratch, word, sum);
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_endpoint_reduce_hist(const __grid_constant__ RcEndpointArgs a, F128Mul mul) {
  const uint32_t low_bits = a.log_t / 2;
  const uint64_t partials =
      kScannedFields + (uint64_t(1) << low_bits) + (uint64_t(1) << (a.log_t - low_bits));
  if (blockIdx.x == 0) {
    const uint32_t word = threadIdx.x;
    if ((word < kMaxWords && ((a.skip_word_mask >> word) & 1u) == 0u) ||
        (word >= kEndpointWords + 1 && word < kScannedFields)) {
      F128 sum = {0, 0};
      if (word >= kMaxWords || word < a.words_len) {
        for (uint32_t b = 0; b < a.blocks; ++b) {
          sum = f128_add(sum, load(a.scratch, partials + uint64_t(b) * kScannedFields + word));
        }
      }
      store(a.scratch, word, sum);
    }
  }
  F128Accumulator accum[kBytecodeWords];
  F128 advice = {0, 0};
  for (uint64_t k = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; k < a.layout.row_count;
       k += uint64_t(gridDim.x) * kRcThreads) {
    const F128 h = load(a.hist, k);
    if (is_zero(h)) continue;
    const uint64_t base = rc_endpoint_row(a.layout, uint32_t(k));
#pragma unroll
    for (uint32_t w = 0; w < kBytecodeWords; ++w) {
      const F128 value = load(a.image, base + w);
      if (!is_zero(value)) accum[w].add(h, value, mul.zero);
    }
    if ((load(a.image, base + kBytecodeWords).hi & 2) != 0) advice = f128_add(advice, h);
  }
  F128 sums[kBytecodeWords + 1];
#pragma unroll
  for (uint32_t w = 0; w < kBytecodeWords; ++w) sums[w] = accum[w].reduce();
  sums[kBytecodeWords] = advice;
  rc_block_reduce<kBytecodeWords + 1>(sums);
  if (threadIdx.x == 0) {
    F128* const dst = reinterpret_cast<F128*>(a.scratch) + kMaxWords;
#pragma unroll
    for (uint32_t w = 0; w < kBytecodeWords + 1; ++w) rc_atomic_xor_f128(dst + w, sums[w]);
  }
}

__global__ void rc_terminal_kernel(RcTerminalArgs a, F128Mul mul) {
  const uint32_t lane = threadIdx.x;
  if (lane >= a.len) return;
  uint32_t column = a.first + lane;
  const F128 r = load(a.bind, 0);
  const uint64_t high = rc_bank_index(1, a.stride);
  if (a.endpoint) {
    const uint32_t code = a.codes[lane];
    if (code == 0xffffffffu) return;
    if (code < kScannedFields) {
      store(a.out, lane, load(a.endpoint, code));
      return;
    }
    if (code == kScannedFields) {
      const uint32_t variant = a.layout.sources[0];
      const uint64_t source = uint64_t(variant) * a.stride;
      F128 value = rc_bind(load(a.bank, source), load(a.bank, source + high), r, mul);
      value = f128_add(value, load(a.image, a.layout.endpoints));
      for (uint32_t w = 0; w < a.layout.words; ++w) {
        if (w == a.layout.inc_word) continue;
        const F128 coefficient = load(a.image, a.layout.coefficients + variant * a.layout.words + w);
        value = f128_add(value, mul(coefficient, load(a.endpoint, w)));
      }
      // Bytecode words contribute linearly, so the original lift coefficients
      // adjust their sum after reducing them at the cycle point.
      const uint64_t coefficients = a.layout.endpoints + 1 + a.layout.row_count * kEndpointRowStride;
#pragma unroll
      for (uint32_t w = 0; w < kBytecodeWords; ++w) {
        value = f128_add(value, mul(load(a.image, coefficients + w), load(a.endpoint, kMaxWords + w)));
      }
      if (a.layout.count_weights != 0) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          value = f128_add(
              value, mul(load(a.image, a.layout.count_weights + f),
                         load(a.endpoint, kEndpointWords + 1 + f)));
        }
      }
      store(a.out, lane, value);
      return;
    }
    column = code - (kScannedFields + 1) + kShapes;
  }
  if (column >= uint32_t(kColumns)) return;
  if (column == uint32_t(kColumns - 1) && load(a.state, kActive).hi == 0ull) {
    store(a.out, lane, F128{0, 0});
    return;
  }
  F128 value = rc_bind(load(a.bank, column * a.stride), load(a.bank, column * a.stride + high), r, mul);
  if (column >= uint32_t(kShapes) && column < uint32_t(kShapes + kFactors)) {
    value = mul(value, load(a.state, kInverse + column - kShapes));
  } else if (column == uint32_t(kColumns - 1)) {
    value = mul(value, load(a.state, kAdditive + 1));
  }
  store(a.out, lane, value);
}
}  // namespace bjg

using namespace bjg;

extern "C" int bjg_router_cycles_image(const RcImage* args, const F128* program, F128* image,
                                        void* stream) {
  rc_image<<<grid_for(args->row_count), kBlockThreads, 0, cudaStream_t(stream)>>>(
      *args, program, image, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_configure(const RcConfigureArgs* args, void* stream) {
  rc_configure_kernel<<<kFactors + 1, kRcThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_round(const RcRoundArgs* args, void* stream) {
  const auto st = cudaStream_t(stream);
  const auto mul = multiplier();
  if (args->decoded && args->bound < 2 && args->cycles >= 8) {
    if (!args->read || args->blocks > kMaxBlocks ||
        args->blocks * kBivarFields > args->read_stride * kColumns) return cudaErrorInvalidValue;
    if (args->bound == 0) {
      rc_round_r01_fused_kernel<<<args->blocks, kRcFastThreads, 0, st>>>(*args, mul);
    } else {
      const unsigned grid = (args->blocks * kReply + kRcThreads - 1) / kRcThreads;
      rc_round_r1_from_bivar_kernel<<<grid, kRcThreads, 0, st>>>(*args, mul);
    }
    return cudaGetLastError();
  }
  switch (args->decoded ? int(args->bound) : -1) {
    case 0:
      if (args->write) rc_round_r0_kernel<false><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      else rc_round_r0_kernel<true><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      break;
    case 1:
      if (args->write) rc_round_warp_kernel<1, false><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      else rc_round_warp_kernel<1, true><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      break;
    case 2: rc_round_r2_kernel<<<args->blocks, kRcFastThreads, 0, st>>>(*args, mul); break;
    case kDecoded: rc_round_warp_kernel<kDecoded><<<args->blocks, kRcThreads, 0, st>>>(*args, mul); break;
    default: rc_bank_round_kernel<<<args->blocks, kRcThreads, 0, st>>>(*args, mul); break;
  }
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_finish(const RcFinishArgs* args, void* stream) {
  rc_finish_kernel<<<1, kRcThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_endpoint(const RcEndpointArgs* args, void* stream) {
  const cudaStream_t st = cudaStream_t(stream);
  const auto mul = multiplier();
  const bool use_hist = rc_use_endpoint_hist(*args);
  const uint64_t entries = (uint64_t(1) << (args->log_t / 2)) + (uint64_t(1) << ((args->log_t + 1) / 2));
  const uint64_t eq_work = use_hist && args->layout.row_count > entries ? args->layout.row_count : entries;
  uint64_t eq_blocks = (eq_work + kRcThreads - 1) / kRcThreads;
  if (eq_blocks == 0) eq_blocks = 1;
  if (eq_blocks > kMaxBlocks) eq_blocks = kMaxBlocks;
  rc_endpoint_equality<<<unsigned(eq_blocks), kRcThreads, 0, st>>>(*args, mul);
  int status = cudaGetLastError();
  if (status != 0) return status;
  const uint32_t word_groups = rc_endpoint_active_word_groups(*args);
  size_t smem_bytes = 256 * sizeof(F128);
  if (use_hist) {
    const size_t hist_bytes = args->layout.row_count <= kEpHashSize
        ? size_t(args->layout.row_count) * sizeof(F128)
        : size_t(kEpHashSize) * (sizeof(F128) + sizeof(uint32_t));
    if (hist_bytes > smem_bytes) smem_bytes = hist_bytes;
  }
  rc_endpoint_scan<<<dim3(args->blocks, word_groups + 1u), kRcFastThreads, smem_bytes, st>>>(*args, mul);
  status = cudaGetLastError();
  if (status != 0) return status;
  if (use_hist) {
    uint64_t rblocks = (args->layout.row_count + kRcThreads - 1) / kRcThreads;
    if (rblocks == 0) rblocks = 1;
    if (rblocks > 512) rblocks = 512;
    rc_endpoint_reduce_hist<<<unsigned(rblocks), kRcThreads, 0, st>>>(*args, mul);
  } else {
    rc_endpoint_reduce<<<1, 32, 0, st>>>(*args);
  }
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_terminal(const RcTerminalArgs* args, void* stream) {
  rc_terminal_kernel<<<1, 32, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

#include "router_cycles/hosted.cuh"
#include "router_cycles/bridge.cuh"
