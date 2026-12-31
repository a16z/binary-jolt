#pragma once
#include <climits>
#include <cstdint>

#include "../../f128.cuh"
#include "round_recipes.cuh"

#define BJC_BP_INLINE __device__ __forceinline__

namespace bjc {
namespace bigint_ports {

// Widest port product: cycle (<= MAX_CHUNKS) + base (<= MAX_CHUNKS) + live + word/pushed.
constexpr uint32_t kMaxSumcheckFactors = bjc_recipe::bigint_max_sumcheck_factors;
constexpr uint32_t kMaxSumcheckDegree = kMaxSumcheckFactors;
constexpr uint32_t kMaxRecordBits = 26;
// Output bit count of `bjg_bigint_prefix_bit_sums`, one per bit of a `uint64_t` port word.
constexpr uint32_t kPrefixBitSumsLen = sizeof(uint64_t) * CHAR_BIT;
constexpr uint32_t kPrefixBitSumsMaxBlocks = 512;
constexpr uint32_t kPrefixBitSumsMaxBatch = 128;
constexpr uint32_t kPrefixBitSumsDeltaFlag = 1u << 31;

// Describes one `PointerBlock` in the committed bit-table (`BitsRow = [u64; 4]`).
struct BigintBlockDesc {
  uint64_t rect_row;
  uint32_t rect_col;
  uint32_t rect_log_cols;
  uint32_t first_indicator;
  uint32_t log_width;
  uint32_t first_rank;
  uint32_t rank_end;
};

// Projects one affine indicator column `constant + sum_k coeff[k] * ind[col[k]](record)` directly
// from `sources.committed` into `dest[0..records]` on device (zero host witness copies).
struct BigintProjectIndicatorArgs {
  const uint64_t* committed_words;
  const BigintBlockDesc* blocks;
  const uint32_t* read_cols;
  const F128* read_weights;
  F128* dest;
  uint64_t committed_rows;
  F128 constant;
  uint32_t block_count;
  uint32_t read_len;
  uint32_t records;
  uint32_t reserved;
};

struct BigintProductTerm {
  F128 coeff;
  uint32_t num_factors;
  uint32_t reserved;
  uint32_t factors[kMaxSumcheckFactors];
};

struct BigintSumcheckRoundArgs {
  const F128* src;
  F128* dst;
  const F128* challenge;
  const BigintProductTerm* terms;
  const F128* coefficient;
  F128* out;
  void* scratch;
  uint64_t scratch_partials;
  uint32_t num_cols;
  uint32_t src_stride;
  uint32_t dst_stride;
  uint32_t pairs;
  uint32_t num_terms;
  uint32_t degree;
};

struct BigintSumcheckOutputsArgs {
  const BigintProductTerm* certificate;
  uint64_t certificate_len;
  const F128* src;
  F128* dst;
  const F128* challenge;
  F128* out;
  uint32_t num_cols;
  uint32_t count;
};

struct BigintPayloadCopyArgs {
  const F128* src;
  F128* dst;
  uint64_t len;
};

struct BigintPrefixBitSumsJob {
  uint32_t word_offset;
  uint32_t out_offset;
};

struct BigintPrefixBitSumsArgs {
  const uint64_t* old_words;
  const uint64_t* delta_words;
  const F128* record_weights;
  uint32_t* fault;
  F128* out;
  uint32_t live;
  uint32_t old_stride;
  uint32_t delta_stride;
  uint32_t job_count;
  BigintPrefixBitSumsJob jobs[kPrefixBitSumsMaxBatch];
};

static_assert(sizeof(BigintBlockDesc) == 32, "BigintBlockDesc ABI size");
static_assert(sizeof(BigintProjectIndicatorArgs) == 80, "BigintProjectIndicatorArgs ABI size");
static_assert(sizeof(BigintProductTerm) == 128, "BigintProductTerm ABI size");
static_assert(sizeof(BigintSumcheckRoundArgs) == 88, "BigintSumcheckRoundArgs ABI size");
static_assert(sizeof(BigintSumcheckOutputsArgs) == 56, "BigintSumcheckOutputsArgs ABI size");
static_assert(sizeof(BigintPayloadCopyArgs) == 24, "BigintPayloadCopyArgs ABI size");
static_assert(sizeof(BigintPrefixBitSumsJob) == 8, "BigintPrefixBitSumsJob ABI size");
static_assert(sizeof(BigintPrefixBitSumsArgs) == 56 + kPrefixBitSumsMaxBatch * 8,
              "BigintPrefixBitSumsArgs ABI size");
static_assert(kPrefixBitSumsLen == sizeof(BigintPrefixBitSumsArgs::old_words[0]) * CHAR_BIT,
              "kPrefixBitSumsLen ABI word width");

BJC_BP_INLINE void build_bit_eq(const F128* r_bit, F128 eq_bit[64], uint64_t zero = 0) {
  eq_bit[0] = {1, 0};
  for (unsigned k = 0; k < 6; ++k) {
    const unsigned half = 1u << k;
    const F128 rk = r_bit[k];
    for (unsigned j = 0; j < half; ++j) {
      const F128 hi = f128_mul(eq_bit[j], rk, zero);
      eq_bit[j + half] = hi;
      eq_bit[j] = f128_add(eq_bit[j], hi);
    }
  }
}

BJC_BP_INLINE bool read_committed_indicator(const uint64_t* committed_words,
                                            uint64_t committed_rows,
                                            const BigintBlockDesc* blocks, uint32_t block_count,
                                            uint32_t record, uint32_t indicator, bool* bad) {
  for (uint32_t b = 0; b < block_count; ++b) {
    const BigintBlockDesc& blk = blocks[b];
    if (record >= blk.first_rank && record < blk.rank_end &&
        indicator >= blk.first_indicator &&
        uint64_t(indicator - blk.first_indicator) < (1ull << blk.log_width)) {
      const uint64_t x = (uint64_t(record - blk.first_rank) << blk.log_width) +
                         uint64_t(indicator - blk.first_indicator);
      const uint64_t mask = (uint64_t(1) << blk.rect_log_cols) - 1ull;
      const uint64_t col = uint64_t(blk.rect_col) + (x & mask);
      const uint64_t row = blk.rect_row + (x >> blk.rect_log_cols);
      if (row >= committed_rows || col >= 256) {
        *bad = true;
        return false;
      }
      return ((committed_words[row * 4ull + (col >> 6)] >> (col & 63ull)) & 1ull) != 0;
    }
  }
  // Ranks beyond the exact reserved capacity have no committed cells.
  return false;
}

BJC_BP_INLINE bool validate_header(const uint32_t* headers, uint32_t g, uint32_t ports,
                                   uint32_t words, uint32_t log_t, uint32_t address_bits,
                                   uint32_t expected_flavour, uint32_t* cycle_out,
                                   uint32_t bases_out[3]) {
  const uint32_t* h = headers + uint64_t(g) * 4;
  const uint32_t cycle = h[0] & 0x3ffffffu;
  const uint32_t flavour = h[0] >> 26;
  const uint64_t max_cycle = uint64_t(1) << log_t;
  const uint64_t max_addr = uint64_t(1) << address_bits;
  if (uint64_t(cycle) >= max_cycle || flavour != expected_flavour) return false;
  for (uint32_t p = 0; p < ports; ++p) {
    const uint32_t base = h[p + 1];
    if (uint64_t(base) + words > max_addr) return false;
    bases_out[p] = base;
  }
  *cycle_out = cycle;
  return true;
}

BJC_BP_INLINE bool common_dims_valid(uint32_t ports, uint32_t words, uint32_t record_bits,
                                     uint32_t log_t, uint32_t address_bits, uint32_t live) {
  if (ports == 0 || ports > 3 || words == 0 || words > 64) return false;
  if (log_t == 0 || log_t > 26 || address_bits == 0 || address_bits > 25) return false;
  if (record_bits > 26) return false;
  if (uint64_t(live) > (uint64_t(1) << record_bits)) return false;
  return true;
}

// Inverses of small GF(2^128) elements `0..31` mod x^128 + x^7 + x^2 + x + 1.
static __device__ __constant__ const F128 kSmallInvDev[32] = {
    {0x0000000000000000ULL, 0x0000000000000000ULL},
    {0x0000000000000001ULL, 0x0000000000000000ULL},
    {0x0000000000000043ULL, 0x8000000000000000ULL},
    {0xffffffffffffff82ULL, 0xffffffffffffffffULL},
    {0x0000000000000062ULL, 0xc000000000000000ULL},
    {0x555555555555557eULL, 0x5555555555555555ULL},
    {0xffffffffffffffc1ULL, 0x7fffffffffffffffULL},
    {0xdb6db6db6db6db5aULL, 0x6db6db6db6db6db6ULL},
    {0x0000000000000031ULL, 0x6000000000000000ULL},
    {0x4924924924924936ULL, 0x2492492492492492ULL},
    {0xaaaaaaaaaaaaaabfULL, 0x2aaaaaaaaaaaaaaaULL},
    {0x2e5cb972e5cb9766ULL, 0x972e5cb972e5cb97ULL},
    {0xffffffffffffffa3ULL, 0xbfffffffffffffffULL},
    {0x3a74e9d3a74e9d77ULL, 0x9d3a74e9d3a74e9dULL},
    {0x6db6db6db6db6dadULL, 0x36db6db6db6db6dbULL},
    {0x333333333333332aULL, 0x3333333333333333ULL},
    {0x000000000000005bULL, 0xb000000000000000ULL},
    {0xeeeeeeeeeeeeee9bULL, 0xeeeeeeeeeeeeeeeeULL},
    {0x249249249249249bULL, 0x1249249249249249ULL},
    {0x6bc4d789af135e35ULL, 0x26bc4d789af135e2ULL},
    {0x555555555555551cULL, 0x9555555555555555ULL},
    {0x451451451451451eULL, 0x1451451451451451ULL},
    {0x972e5cb972e5cbb3ULL, 0x4b972e5cb972e5cbULL},
    {0x162c58b162c58b50ULL, 0x8b162c58b162c58bULL},
    {0xffffffffffffff92ULL, 0xdfffffffffffffffULL},
    {0x91eb23d647ac8f74ULL, 0x591eb23d647ac8f5ULL},
    {0x9d3a74e9d3a74ef8ULL, 0xce9d3a74e9d3a74eULL},
    {0xc71c71c71c71c712ULL, 0x1c71c71c71c71c71ULL},
    {0xb6db6db6db6db695ULL, 0x9b6db6db6db6db6dULL},
    {0x1a3468d1a3468d5fULL, 0x8d1a3468d1a3468dULL},
    {0x9999999999999995ULL, 0x1999999999999999ULL},
    {0x4a5294a5294a52ddULL, 0x94a5294a5294a529ULL},
};

BJC_BP_INLINE F128 small_inv(uint32_t x) { return kSmallInvDev[x]; }

template <unsigned K, typename Field>
BJC_BP_INLINE Field mul_zk(Field s) {
  static_assert(K >= 1u && K <= 4u, "small power of z");
  const uint64_t top = s.hi >> (64u - K);
  const uint64_t red = top ^ (top << 1) ^ (top << 2) ^ (top << 7);
  return {(s.lo << K) ^ red, (s.hi << K) | (s.lo >> (64u - K))};
}

template <typename Field>
BJC_BP_INLINE Field mul_small(Field s, uint32_t x) {
  Field r{0, 0};
  if (x & 1u) r = f128_add(r, s);
  if (x & 2u) r = f128_add(r, mul_zk<1>(s));
  if (x & 4u) r = f128_add(r, mul_zk<2>(s));
  if (x & 8u) r = f128_add(r, mul_zk<3>(s));
  if (x & 16u) r = f128_add(r, mul_zk<4>(s));
  return r;
}

template <typename Field>
BJC_BP_INLINE Field eval_linear_small(Field v0, Field s0, Field s1, Field s2, Field s3, Field s4,
                                      uint32_t x) {
  Field r = v0;
  if (x & 1u) r = f128_add(r, s0);
  if (x & 2u) r = f128_add(r, s1);
  if (x & 4u) r = f128_add(r, s2);
  if (x & 8u) r = f128_add(r, s3);
  if (x & 16u) r = f128_add(r, s4);
  return r;
}

// Converts evaluations `vals[0..=degree]` at GF(2^128) points `0..=degree` (`degree < 32`)
// in-place into monomial coefficients `c[0..=degree]` via Newton divided differences.
template <typename Field, typename Mul>
BJC_BP_INLINE void interpolate_small_points(Field* vals, uint32_t degree, Mul mul) {
  for (uint32_t m = 1u; m <= degree; ++m) {
    for (uint32_t k = degree; k >= m; --k) {
      const F128 inv_raw = small_inv(k ^ (k - m));
      const Field inv{inv_raw.lo, inv_raw.hi};
      vals[k] = mul(f128_add(vals[k], vals[k - 1u]), inv);
    }
  }
  for (uint32_t m = degree; m >= 2u; --m) {
    const uint32_t pt = m - 1u;
    for (uint32_t k = pt; k < degree; ++k) {
      vals[k] = f128_add(vals[k], mul_small(vals[k + 1u], pt));
    }
  }
}

BJC_BP_INLINE F128 sumcheck_output_from_bank(const BigintProductTerm* certificate,
                                             uint64_t certificate_len, const F128* bank,
                                             uint32_t count, uint32_t i, uint64_t zero = 0) {
  if (i + 1 < count) return bank[i + 1];
  // J comprises the nonconstant certificate terms with the common equality removed.
  F128 sum{0, 0};
  for (uint64_t t = 0; t < certificate_len; ++t) {
    const auto& term = certificate[t];
    if (term.num_factors <= 1) continue;
    F128 product = term.coeff;
    for (uint32_t k = 1; k < term.num_factors; ++k) {
      product = f128_mul(product, bank[term.factors[k]], zero);
    }
    sum = f128_add(sum, product);
  }
  return sum;
}

}  // namespace bigint_ports
}  // namespace bjc

#undef BJC_BP_INLINE
