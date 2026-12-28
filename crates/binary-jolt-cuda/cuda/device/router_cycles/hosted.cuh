#pragma once

#include "reduce.cuh"

namespace bjg {

constexpr uint32_t kHostedEndpointBlocks = 128;
constexpr uint32_t kHostedMaxRounds = 31;
constexpr uint32_t kHostedDecoded = 5;
constexpr uint32_t kHostedLift = 1 << 8;
constexpr uint32_t kHostedEmbed = 1 << 9;
constexpr uint32_t kHostedBucketed = 1 << 10;
constexpr uint32_t kHostedBucketLog = 8;

constexpr uint32_t kCgMaxMembers = 16;
constexpr uint32_t kCgMaxSources = 64;
constexpr uint32_t kCgNoSrc = 0xffu;
constexpr uint32_t kCgNoJob = 0xffffffffu;

constexpr uint32_t kCgSrcFlagOwnerNibble = 1u << 0;
constexpr uint32_t kCgSrcFlagHasSuffix = 1u << 1;

constexpr uint32_t kCgColFlagCarryless = 1u << 0;
constexpr uint32_t kCgColFlagProjected = 1u << 1;
constexpr uint32_t kCgColFlagZeroWt = 1u << 2;

constexpr uint32_t kCgJobDesc = 0;
constexpr uint32_t kCgJobCanonicalSrc = 1;
constexpr uint32_t kCgJobWeightEp = 2;
constexpr uint32_t kCgJobConst = 3;
constexpr uint32_t kCgJobProjSparse = 4;

constexpr uint32_t kCgModeEarly = 0;
constexpr uint32_t kCgModeClaim = 1;
constexpr uint32_t kCgModeScatterEval = 2;
constexpr uint32_t kCgModeMaterialize = 3;
constexpr uint32_t kCgModeFoldSplit = 4;
constexpr uint32_t kCgModeFoldPacked = 5;

constexpr uint32_t kCgFlagHasNibble = 1u << 0;
constexpr uint32_t kCgFlagHasEarlySparse = 1u << 1;
constexpr uint32_t kCgFlagHasProjected = 1u << 2;
constexpr uint32_t kCgFlagLinearW = 1u << 3;
constexpr uint32_t kCgFlagScatterFirst = 1u << 4;
constexpr uint32_t kCgFlagWriteW = 1u << 5;
constexpr uint32_t kCgFlagStream = 1u << 6;

constexpr uint32_t kCgEpPhaseFinalizeSources = 0;
constexpr uint32_t kCgEpPhaseEndpoints = 1;

constexpr uint32_t kProjTermTile = 64;
constexpr uint32_t kCgScatterBlocks = 512;

enum class HostedProjection : uint32_t {
  Word = 1,
  Bit = 2,
  Affine = 3,
  Fetched = 4,
  Position = 5,
  OneHot = 6,
  SparseWord = 7,
  Weighted = 8,
  SourceEndpoint = 9,
  DenseWeight = 10,
  UnitWeights = 11,
  CoverageMask = 12,
  SplitEq = 13,
  Zero = 14,
  WeightEndpoint = 15,
  StraddleCode = 16,
  StraddleAddress = 17,
  ConstOne = 18,
  Projected = 20,
  ProjectedGather = 21,
};

struct RcGroupTrace {
  uint64_t words[kMaxWords];
  uint64_t index, rows, cycles, prefix, fetched, bytecode_rows;
};

struct RcGroupRound {
  RcGroupTrace trace;
  uint64_t inputs[kCgMaxMembers];
  uint64_t coefficients[kCgMaxMembers];
  uint64_t meta, work, read, read_w, write, read_stride, write_stride, out, nibble_input;
  uint64_t draws[kHostedDecoded], pairs;
  uint32_t cols_off, members_off, members, sources, cols;
  uint32_t n_word, n_index_end, n_sheet0_end, n_const1_end, const_one_slot;
  uint32_t bound, blocks, degree, mode, flags, single_member;
};

struct RcGroupEndpoint {
  RcGroupTrace trace;
  uint64_t inputs[kCgMaxMembers];
  uint64_t meta, work, cache, resident_endpoint, bank, bank_stride, nibble_input;
  uint64_t draws[kHostedMaxRounds], sources_off;
  uint32_t cols_off, ep_jobs_off, members_off, members, sources, cols, total_jobs;
  uint32_t const_one_slot, bank_slot_step, log_t, phase, skip_word_mask, has_nibble, pad;
  uint32_t word_slots[kMaxWords];
};

struct RcGroupCopy {
  uint64_t work, out;
  uint32_t count, first, offset, total_jobs, job_base, pad;
};

static_assert(sizeof(RcGroupTrace) == (kMaxWords + 6) * 8);
static_assert(sizeof(RcGroupRound) ==
              sizeof(RcGroupTrace) + (2 * kCgMaxMembers + 10 + kHostedDecoded) * 8 + 16 * 4);
static_assert(sizeof(RcGroupEndpoint) ==
              sizeof(RcGroupTrace) + (kCgMaxMembers + 8 + kHostedMaxRounds) * 8 +
                  (14 + kMaxWords) * 4);
static_assert(sizeof(RcGroupCopy) == 2 * 8 + 6 * 4);

__device__ __forceinline__ uint64_t rc_hosted_word(const RcGroupTrace& trace, uint32_t word,
                                                   uint64_t cycle) {
  return rc_ld_u64(reinterpret_cast<const uint64_t*>(trace.words[word]) + cycle);
}

__device__ __forceinline__ const uint64_t* rc_hosted_row_raw(uint64_t rows, uint64_t cycles,
                                                             uint32_t col, uint64_t cycle) {
  return reinterpret_cast<const uint64_t*>(rows) + ((col / 256) * cycles + cycle) * 4;
}

__device__ __forceinline__ uint64_t rc_hosted_bit(const RcGroupTrace& trace, uint32_t col,
                                                  uint64_t cycle) {
  return (rc_hosted_row_raw(trace.rows, trace.cycles, col, cycle)[(col % 256) / 64] >>
          (col % 64)) &
         1ull;
}

__device__ __forceinline__ uint64_t rc_hosted_stored_raw(uint64_t rows, uint64_t cycles,
                                                         uint32_t col, uint32_t width,
                                                         uint64_t cycle) {
  const uint64_t* row = rc_hosted_row_raw(rows, cycles, col, cycle);
  const uint32_t word = (col % 256) / 64, offset = col % 64;
  const uint64_t lo = row[word] >> offset;
  const uint64_t hi = offset + width > 64 ? row[word + 1] << (64 - offset) : 0;
  return (lo | hi) & ((uint64_t(1) << width) - 1);
}

__device__ __forceinline__ void rc_cg_load_sheet0(uint64_t rows, uint64_t cycle,
                                                  uint64_t (&row)[4]) {
  const uint64_t* p = reinterpret_cast<const uint64_t*>(rows) + cycle * 4ull;
  asm("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(row[0]), "=l"(row[1]) : "l"(p));
  asm("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(row[2]), "=l"(row[3]) : "l"(p + 2));
}

__device__ __forceinline__ uint64_t rc_cg_decode_sheet0_addr(const uint64_t (&row)[4],
                                                             uint64_t image, uint64_t spec_off) {
  const auto* spec = reinterpret_cast<const uint32_t*>(image + 16 * spec_off);
  auto decode_chunk = [&](uint32_t chunk) {
    const uint32_t col = chunk & 0xffffu, bits = chunk >> 16;
    const uint32_t width = (1u << bits) - 1u;
    const uint32_t word_idx = col >> 6, offset = col & 63u;
    const uint64_t lo = row[word_idx] >> offset;
    const uint64_t hi = (offset + width > 64u) ? (row[word_idx + 1] << (64u - offset)) : 0ull;
    uint64_t stored = (lo | hi) & ((uint64_t(1) << width) - 1ull);
    uint64_t value = 0;
    while (stored) {
      value ^= uint64_t(__ffsll(static_cast<long long>(stored)));
      stored &= stored - 1ull;
    }
    return value;
  };
  const uint64_t pos = decode_chunk(spec[0]);
  const uint32_t count = spec[1];
  uint64_t index = 0;
  uint32_t shift = 0;
  for (uint32_t c = 0; c < count; ++c) {
    const uint32_t chunk = spec[2 + c];
    index |= decode_chunk(chunk) << shift;
    shift += chunk >> 16;
  }
  return (index << 3) ^ (pos & 7ull);
}

__device__ __forceinline__ uint32_t rc_hosted_index(uint64_t image, F128 descriptor, uint32_t at) {
  return reinterpret_cast<const uint32_t*>(image)[4ull * uint32_t(descriptor.hi) + at];
}

template <bool Carryless>
__device__ __forceinline__ F128 rc_hosted_weight(uint64_t image, F128 descriptor, uint32_t at,
                                                 F128Mul mul) {
  if constexpr (!Carryless) return load(image, uint32_t(descriptor.hi >> 32) + at);
  const uint64_t base = descriptor.hi >> 32;
  const F128 meta = load(image, base);
  const uint32_t bits = uint32_t(meta.lo);
  const uint64_t split = uint64_t(1) << bits;
  const F128 packed = load(image, (meta.lo >> 32) + (at >> 6));
  const uint64_t half = (at & 32) ? packed.hi : packed.lo;
  const uint32_t flavour = (half >> (2 * (at & 31))) & 3;
  const F128 coefficient = load(image, base + 1 + flavour);
  if (is_zero(coefficient)) return coefficient;
  const F128 eq = mul(load(image, meta.hi + (at & (split - 1))),
                      load(image, meta.hi + split + (at >> bits)));
  return mul(coefficient, eq);
}

template <bool Weighted>
__device__ __forceinline__ uint64_t rc_hosted_cycle(uint64_t image, F128 desc, uint32_t at) {
  return Weighted ? rc_hosted_index(image, desc, at) : load(image, desc.hi + at).lo;
}

struct RcHostedRange {
  uint32_t first, end;
};

static_assert(kHostedDecoded + 1 <= kHostedBucketLog);

template <bool Weighted>
__device__ __forceinline__ RcHostedRange rc_hosted_range(uint64_t image, F128 desc,
                                                         uint64_t cycle) {
  const uint32_t count = uint32_t(desc.lo >> 32);
  uint32_t begin = 0, limit = count;
  if (desc.lo & kHostedBucketed) {
    const uint64_t offset =
        Weighted ? uint32_t(desc.hi) + (uint64_t(count) + 3) / 4 : desc.hi + count;
    const auto* buckets = reinterpret_cast<const uint32_t*>(image) + 4 * offset;
    const uint64_t bucket = cycle >> kHostedBucketLog;
    begin = buckets[bucket];
    limit = buckets[bucket + 1];
  } else if (!count || rc_hosted_cycle<Weighted>(image, desc, count - 1) < cycle) {
    return {count, count};
  }
  uint32_t end = limit;
  while (begin < end) {
    const uint32_t mid = begin + (end - begin) / 2;
    const uint64_t index = rc_hosted_cycle<Weighted>(image, desc, mid);
    if (index < cycle) begin = mid + 1;
    else end = mid;
  }
  return {begin, limit};
}

__device__ __forceinline__ bool rc_hosted_is_native_trace(HostedProjection kind) {
  switch (kind) {
    case HostedProjection::Word:
    case HostedProjection::Bit:
    case HostedProjection::Affine:
    case HostedProjection::Fetched:
    case HostedProjection::Position:
    case HostedProjection::OneHot:
    case HostedProjection::StraddleCode:
    case HostedProjection::StraddleAddress:
      return true;
    default:
      return false;
  }
}

__device__ __forceinline__ F128 rc_hosted_embed(uint64_t image, F128 descriptor, uint64_t word,
                                                const F128* s_nibble = nullptr) {
  if (descriptor.lo & kHostedEmbed) return F128{word & 1, 0};
  if (!(descriptor.lo & kHostedLift)) return F128{word, 0};
  if (word == 0) return F128{0, 0};
  if (s_nibble != nullptr) return rc_lift_nibble(s_nibble, word);
  F128 out = {0, 0};
  for (int b = 0; b < 8 && word != 0; ++b, word >>= 8) {
    out = f128_add(out, load(image, 3 + 256 * b + (word & 255)));
  }
  return out;
}

__device__ __forceinline__ F128 rc_hosted_project_slow_impl(uint64_t trace_index,
                                                            uint64_t trace_rows,
                                                            uint64_t trace_cycles, uint64_t image,
                                                            F128 descriptor, uint64_t cycle,
                                                            F128Mul mul, const F128* s_nibble) {
  const uint32_t param = uint32_t(descriptor.lo >> 32);
  uint64_t word = 0;
  switch (static_cast<HostedProjection>(descriptor.lo & 255)) {
    case HostedProjection::Position:
    case HostedProjection::OneHot: {
      uint64_t stored =
          rc_hosted_stored_raw(trace_rows, trace_cycles, param, uint32_t(descriptor.hi), cycle);
      if (static_cast<HostedProjection>(descriptor.lo & 255) == HostedProjection::OneHot) {
        word = (stored << 1) | (1 ^ (__popcll(stored) & 1));
      } else {
        while (stored) {
          word ^= uint64_t(__ffsll(static_cast<long long>(stored)));
          stored &= stored - 1;
        }
      }
      break;
    }
    case HostedProjection::SparseWord: {
      const RcHostedRange range = rc_hosted_range<false>(image, descriptor, cycle);
      if (range.first < range.end) {
        const F128 entry = load(image, descriptor.hi + range.first);
        if (entry.lo == cycle) word = entry.hi;
      }
      break;
    }
    case HostedProjection::CoverageMask: {
      const F128 packed = load(image, descriptor.hi + (cycle >> 4));
      const uint64_t half = (cycle & 8) ? packed.hi : packed.lo;
      word = (half >> (8 * (cycle & 7) + param)) & 1;
      break;
    }
    case HostedProjection::SplitEq: {
      const uint64_t split = uint64_t(1) << param;
      return mul(load(image, descriptor.hi + (cycle & (split - 1))),
                 load(image, descriptor.hi + split + (cycle >> param)));
    }
    case HostedProjection::StraddleCode: {
      const uint32_t row = rc_ld_u32(reinterpret_cast<const uint32_t*>(trace_index) + cycle);
      if (row < load(image, 2).hi) {
        word = reinterpret_cast<const uint8_t*>(image + 16 * descriptor.hi)[row];
      }
      break;
    }
    case HostedProjection::StraddleAddress: {
      const auto* spec = reinterpret_cast<const uint32_t*>(image + 16 * descriptor.hi);
      auto decode_chunk = [&](uint32_t chunk) {
        const uint32_t col = chunk & 0xffffu, bits = chunk >> 16;
        uint64_t stored =
            rc_hosted_stored_raw(trace_rows, trace_cycles, col, (1u << bits) - 1, cycle);
        uint64_t value = 0;
        while (stored) {
          value ^= uint64_t(__ffsll(static_cast<long long>(stored)));
          stored &= stored - 1;
        }
        return value;
      };
      const uint64_t pos = decode_chunk(spec[0]);
      const uint32_t count = spec[1];
      uint64_t index = 0;
      uint32_t shift = 0;
      for (uint32_t c = 0; c < count; ++c) {
        const uint32_t chunk = spec[2 + c];
        index |= decode_chunk(chunk) << shift;
        shift += chunk >> 16;
      }
      word = (index << 3) ^ (pos & 7);
      break;
    }
    default:
      return F128{0, 0};
  }
  return rc_hosted_embed(image, descriptor, word, s_nibble);
}

__device__ __noinline__ F128 rc_hosted_project_slow(const uint64_t* s_trace, uint64_t image,
                                                    F128 descriptor, uint64_t cycle, F128Mul mul,
                                                    const F128* s_nibble) {
  return rc_hosted_project_slow_impl(s_trace[0], s_trace[1], s_trace[2], image, descriptor, cycle,
                                     mul, s_nibble);
}

template <bool InlineSlow = false>
__device__ __forceinline__ F128 rc_hosted_project(const RcGroupTrace& trace, uint64_t image,
                                                  F128 descriptor, uint64_t cycle, F128Mul mul,
                                                  const F128* s_nibble = nullptr,
                                                  const uint64_t* s_trace = nullptr) {
  const uint32_t param = uint32_t(descriptor.lo >> 32);
  uint64_t word = 0;
  switch (static_cast<HostedProjection>(descriptor.lo & 255)) {
    case HostedProjection::Word:
      word = rc_hosted_word(trace, param, cycle);
      break;
    case HostedProjection::Bit:
      word = rc_hosted_bit(trace, param, cycle);
      break;
    case HostedProjection::Affine: {
      const uint32_t read = uint32_t(descriptor.hi >> 1);
      const uint64_t value = (descriptor.hi & 1)
          ? uint64_t(0) - rc_hosted_bit(trace, read, cycle)
          : rc_hosted_word(trace, read, cycle);
      word = rc_hosted_word(trace, param, cycle) ^ value;
      break;
    }
    case HostedProjection::Fetched: {
      const uint32_t row = rc_ld_u32(reinterpret_cast<const uint32_t*>(trace.index) + cycle);
      if (row < trace.bytecode_rows) {
        const F128 source = rc_ldg_f128(trace.fetched, row);
        word = param == 0 ? source.lo : (source.hi >> (param - 1)) & 1;
      }
      break;
    }
    case HostedProjection::ConstOne:
      word = 1;
      break;
    case HostedProjection::Weighted:
    case HostedProjection::SourceEndpoint:
    case HostedProjection::WeightEndpoint:
    case HostedProjection::DenseWeight:
    case HostedProjection::Projected:
    case HostedProjection::ProjectedGather:
    case HostedProjection::UnitWeights:
    case HostedProjection::Zero:
      return F128{0, 0};
    default:
      if constexpr (InlineSlow) {
        return rc_hosted_project_slow_impl(trace.index, trace.rows, trace.cycles, image, descriptor,
                                           cycle, mul, s_nibble);
      } else {
        return rc_hosted_project_slow(s_trace, image, descriptor, cycle, mul, s_nibble);
      }
  }
  return rc_hosted_embed(image, descriptor, word, s_nibble);
}

template <bool Weighted, bool Carryless = false>
__device__ __forceinline__ void rc_hosted_sparse_pair(uint64_t image, F128 desc,
                                                      RcHostedRange range, uint64_t first,
                                                      uint64_t width, const F128* equality,
                                                      F128& lo, F128& hi, F128Mul mul,
                                                      const F128* s_nibble = nullptr) {
  for (uint32_t i = range.first; i < range.end; ++i) {
    const F128 record =
        Weighted ? F128{rc_hosted_index(image, desc, i), 0} : load(image, desc.hi + i);
    const uint64_t offset = record.lo - first;
    if (offset >= 2 * width) break;
    const F128 value = Weighted ? rc_hosted_weight<Carryless>(image, desc, i, mul)
                                : rc_hosted_embed(image, desc, record.hi, s_nibble);
    if (is_zero(value)) continue;
    F128& half = offset < width ? lo : hi;
    const F128 term = width == 1 ? value : mul(equality[offset & (width - 1)], value);
    half = f128_add(half, term);
  }
}

__device__ __forceinline__ void rc_hosted_subwarp_reduce(F128& lo, F128& hi, uint32_t width) {
  if (width == 32) {
    lo = bjc::warp_reduce_xor(lo);
    hi = bjc::warp_reduce_xor(hi);
    return;
  }
  for (uint32_t off = width >> 1; off > 0; off >>= 1) {
    lo = f128_add(lo, shuffle_xor(lo, int(off)));
    hi = f128_add(hi, shuffle_xor(hi, int(off)));
  }
}

__device__ __forceinline__ F128 rc_hosted_bank_load(uint64_t bank, uint64_t stride, uint32_t slot,
                                                    uint64_t entry) {
  return load(bank, uint64_t(slot) * stride + rc_bank_index(entry, stride));
}

__device__ __forceinline__ void rc_cg_round_equality_fill(const RcGroupRound& a, uint32_t width,
                                                          F128* equality, F128Mul mul) {
  if (threadIdx.x < width) {
    F128 weight = {1, 0};
    for (uint32_t bit = 0; bit < a.bound; ++bit) {
      const F128 r = load(a.draws[bit], 0);
      weight = mul(weight, ((threadIdx.x >> bit) & 1) ? r : f128_add(r, F128{1, 0}));
    }
    equality[threadIdx.x] = weight;
  }
}

__device__ __forceinline__ void rc_hosted_accumulate(F128 (&sums)[3], F128 source_lo,
                                                     F128 source_hi, F128 weight_lo, F128 weight_hi,
                                                     F128Mul mul) {
  const F128 slope0 = f128_add(source_lo, source_hi), slope1 = f128_add(weight_lo, weight_hi);
  if (!is_zero(source_lo) && !is_zero(weight_lo)) {
    sums[0] = f128_add(sums[0], mul(source_lo, weight_lo));
  }
  if (!is_zero(source_hi) && !is_zero(weight_hi)) {
    sums[1] = f128_add(sums[1], mul(source_hi, weight_hi));
  }
  if (!is_zero(slope0) && !is_zero(slope1)) {
    sums[2] = f128_add(sums[2], mul(slope0, slope1));
  }
}

__device__ __forceinline__ F128 rc_projected_term_weight(uint64_t image, uint32_t folded_packed,
                                                         uint32_t eq_packed, F128 coeff,
                                                         uint32_t local, F128Mul mul) {
  F128 w = coeff;
  const uint32_t low_log = (folded_packed >> 26) & 31u;
  if (folded_packed >> 31) {
    const uint32_t folded_off = folded_packed & 0x03ffffffu;
    const uint32_t low_mask = (1u << low_log) - 1u;
    w = mul(w, load(image, folded_off + (local & low_mask)));
  }
  if (eq_packed >> 31) {
    const uint32_t eq_off = eq_packed & 0x03ffffffu;
    const uint32_t lo_bits = (eq_packed >> 26) & 31u;
    const uint32_t high = local >> low_log;
    const F128 eq = lo_bits == 0
        ? load(image, eq_off + high)
        : mul(load(image, eq_off + (high & ((1u << lo_bits) - 1u))),
              load(image, eq_off + (1u << lo_bits) + (high >> lo_bits)));
    w = mul(w, eq);
  }
  return w;
}

__device__ __forceinline__ void rc_projected_load_tile(uint64_t input, uint32_t terms_off,
                                                       uint32_t t0, uint32_t tile_n,
                                                       uint32_t* s_start, uint32_t* s_end,
                                                       uint32_t* s_folded, uint32_t* s_eq,
                                                       F128* s_coeff, uint32_t* s_range) {
  if (threadIdx.x < tile_n) {
    const F128 w0 = load(input, terms_off + 2 * (t0 + threadIdx.x));
    const uint32_t st = uint32_t(w0.lo);
    const uint32_t ln = uint32_t(w0.lo >> 32);
    s_start[threadIdx.x] = st;
    s_end[threadIdx.x] = st + ln;
    s_folded[threadIdx.x] = uint32_t(w0.hi);
    s_eq[threadIdx.x] = uint32_t(w0.hi >> 32);
    s_coeff[threadIdx.x] = load(input, terms_off + 2 * (t0 + threadIdx.x) + 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t lo_r = s_start[0], hi_r = s_end[0];
    for (uint32_t t = 1; t < tile_n; ++t) {
      if (s_start[t] < lo_r) lo_r = s_start[t];
      if (s_end[t] > hi_r) hi_r = s_end[t];
    }
    s_range[0] = lo_r;
    s_range[1] = hi_r;
  }
  __syncthreads();
}

__device__ __forceinline__ uint64_t rc_cg_range_mask(uint32_t begin, uint32_t end) {
  if (begin >= end) return 0ull;
  const uint32_t count = end - begin;
  const uint64_t bits = count >= 64u ? ~0ull : ((1ull << count) - 1ull);
  return bits << begin;
}

__device__ __forceinline__ F128 rc_cg_eval_source_cycle(const RcGroupRound& a, uint32_t src0,
                                                        uint32_t src1, uint64_t cycle, F128Mul mul,
                                                        const F128* s_nibble,
                                                        const uint64_t* s_trace) {
  if (src0 == kCgNoSrc) return F128{0, 0};
  if (src0 == a.const_one_slot) return F128{1, 0};
  if (src1 != kCgNoSrc) {
    const uint32_t w0 = uint32_t(load(a.meta, 2 * src0 + 1).lo >> 32);
    const uint32_t w1 = uint32_t(load(a.meta, 2 * src1 + 1).lo >> 32);
    const uint64_t x = rc_hosted_word(a.trace, w0, cycle) ^ rc_hosted_word(a.trace, w1, cycle);
    return x == 0ull ? F128{0, 0} : rc_lift_nibble(s_nibble, x);
  }
  const F128 desc = load(a.meta, 2 * src0);
  const uint64_t smeta = load(a.meta, 2 * src0 + 1).lo;
  const uint32_t owner = uint32_t(smeta & 0xffu);
  const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
  const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u && (a.flags & kCgFlagHasNibble) != 0u)
      ? s_nibble
      : nullptr;
  return rc_hosted_project(a.trace, a.inputs[owner], desc, cycle, mul, nib, s_trace);
}

__device__ __forceinline__ void rc_cg_project_source_pair_single(
    const RcGroupRound& a, uint32_t src0, uint32_t src1, uint64_t first, uint32_t width,
    const F128* equality, F128& lo, F128& hi, F128Mul mul, const F128* s_nibble,
    const uint64_t* s_trace) {
  lo = hi = F128{0, 0};
  if (src0 == kCgNoSrc) return;
  if (src0 == a.const_one_slot) {
    lo = hi = F128{1, 0};
    return;
  }
  if (src1 != kCgNoSrc) {
    const uint32_t w0 = uint32_t(load(a.meta, 2 * src0 + 1).lo >> 32);
    const uint32_t w1 = uint32_t(load(a.meta, 2 * src1 + 1).lo >> 32);
    auto lift_xor = [&](uint64_t c) {
      const uint64_t x = rc_hosted_word(a.trace, w0, c) ^ rc_hosted_word(a.trace, w1, c);
      return x == 0ull ? F128{0, 0} : rc_lift_nibble(s_nibble, x);
    };
    if (width == 1u) {
      lo = lift_xor(first);
      hi = lift_xor(first + 1);
      return;
    }
    for (uint32_t i = 0; i < width; ++i) {
      const F128 l = lift_xor(first + i);
      const F128 h = lift_xor(first + width + i);
      if (!is_zero(l)) lo = f128_add(lo, mul(equality[i], l));
      if (!is_zero(h)) hi = f128_add(hi, mul(equality[i], h));
    }
    return;
  }
  const F128 desc = load(a.meta, 2 * src0);
  const uint64_t smeta = load(a.meta, 2 * src0 + 1).lo;
  const uint32_t owner = uint32_t(smeta & 0xffu);
  const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
  const uint64_t owner_input = a.inputs[owner];
  const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u && (a.flags & kCgFlagHasNibble) != 0u)
      ? s_nibble
      : nullptr;
  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  if (kind == HostedProjection::SparseWord) {
    const RcHostedRange range = rc_hosted_range<false>(owner_input, desc, first);
    rc_hosted_sparse_pair<false>(owner_input, desc, range, first, width, equality, lo, hi, mul,
                                 nib);
    return;
  }
  if (width == 1u) {
    lo = rc_hosted_project(a.trace, owner_input, desc, first, mul, nib, s_trace);
    hi = rc_hosted_project(a.trace, owner_input, desc, first + 1, mul, nib, s_trace);
    return;
  }
  const bool embedded = (desc.lo & kHostedEmbed) != 0;
  for (uint32_t i = 0; i < width; ++i) {
    const F128 l = rc_hosted_project(a.trace, owner_input, desc, first + i, mul, nib, s_trace);
    const F128 h =
        rc_hosted_project(a.trace, owner_input, desc, first + width + i, mul, nib, s_trace);
    if (embedded) {
      if (l.lo) lo = f128_add(lo, equality[i]);
      if (h.lo) hi = f128_add(hi, equality[i]);
    } else {
      if (!is_zero(l)) lo = f128_add(lo, mul(equality[i], l));
      if (!is_zero(h)) hi = f128_add(hi, mul(equality[i], h));
    }
  }
}

__device__ __forceinline__ void rc_cg_project_source_pair_warp(
    const RcGroupRound& a, uint32_t src0, uint32_t src1, uint64_t first, uint32_t width,
    const F128* equality, F128 eq_k, bool need, F128& lo, F128& hi, F128Mul mul,
    const F128* s_nibble, const uint64_t* s_trace) {
  lo = hi = F128{0, 0};
  if (src0 == kCgNoSrc) return;
  if (src0 == a.const_one_slot) {
    if (need) lo = hi = F128{1, 0};
    return;
  }
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k = lane & (width - 1u);
  const uint32_t sub_leader = lane & ~(width - 1u);
  if (src1 != kCgNoSrc) {
    if (need) {
      const uint32_t w0 = uint32_t(load(a.meta, 2 * src0 + 1).lo >> 32);
      const uint32_t w1 = uint32_t(load(a.meta, 2 * src1 + 1).lo >> 32);
      const uint64_t xl =
          rc_hosted_word(a.trace, w0, first + k) ^ rc_hosted_word(a.trace, w1, first + k);
      const uint64_t xh = rc_hosted_word(a.trace, w0, first + width + k) ^
          rc_hosted_word(a.trace, w1, first + width + k);
      const F128 vl = xl == 0ull ? F128{0, 0} : rc_lift_nibble(s_nibble, xl);
      const F128 vh = xh == 0ull ? F128{0, 0} : rc_lift_nibble(s_nibble, xh);
      if (width == 1u) {
        lo = vl;
        hi = vh;
      } else {
        if (!is_zero(vl)) lo = mul(eq_k, vl);
        if (!is_zero(vh)) hi = mul(eq_k, vh);
      }
    }
    rc_hosted_subwarp_reduce(lo, hi, width);
    return;
  }
  const F128 desc = load(a.meta, 2 * src0);
  const uint64_t smeta = load(a.meta, 2 * src0 + 1).lo;
  const uint32_t owner = uint32_t(smeta & 0xffu);
  const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
  const uint64_t owner_input = a.inputs[owner];
  const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u && (a.flags & kCgFlagHasNibble) != 0u)
      ? s_nibble
      : nullptr;
  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  if (kind == HostedProjection::SparseWord) {
    uint32_t r_first = 0, r_end = 0;
    if (need && k == 0) {
      const RcHostedRange r = rc_hosted_range<false>(owner_input, desc, first);
      if (r.first < r.end && load(owner_input, desc.hi + r.first).lo < first + 2 * uint64_t(width)) {
        r_first = r.first;
        r_end = r.end;
      }
    }
    r_first = __shfl_sync(0xffffffffu, r_first, int(sub_leader));
    r_end = __shfl_sync(0xffffffffu, r_end, int(sub_leader));
    if (__all_sync(0xffffffffu, !need || r_first >= r_end)) return;
    if (need && r_first < r_end) {
      for (uint32_t idx = r_first + k; idx < r_end; idx += width) {
        const F128 rec = load(owner_input, desc.hi + idx);
        const uint64_t offset = rec.lo - first;
        if (offset >= 2 * uint64_t(width)) break;
        const F128 value = rc_hosted_embed(owner_input, desc, rec.hi, nib);
        if (!is_zero(value)) {
          const F128 term = width == 1u ? value : mul(equality[offset & (width - 1u)], value);
          if (offset < width) lo = f128_add(lo, term);
          else hi = f128_add(hi, term);
        }
      }
    }
    rc_hosted_subwarp_reduce(lo, hi, width);
    return;
  }
  const bool embedded = (desc.lo & kHostedEmbed) != 0;
  if (need) {
    const F128 vl = rc_hosted_project(a.trace, owner_input, desc, first + k, mul, nib, s_trace);
    const F128 vh =
        rc_hosted_project(a.trace, owner_input, desc, first + width + k, mul, nib, s_trace);
    if (width == 1u) {
      lo = vl;
      hi = vh;
    } else if (embedded) {
      if (vl.lo) lo = eq_k;
      if (vh.lo) hi = eq_k;
    } else {
      if (!is_zero(vl)) lo = mul(eq_k, vl);
      if (!is_zero(vh)) hi = mul(eq_k, vh);
    }
  }
  rc_hosted_subwarp_reduce(lo, hi, width);
}

__device__ __forceinline__ void rc_cg_projected_accum_record(
    const RcGroupRound& a, uint32_t src0, uint32_t src1, bool src_has_suffix,
    const F128* s_src_suffix, uint32_t width, uint32_t pair_log, const F128* equality, F128 eq_k,
    uint32_t k, uint32_t sub_leader, bool active, F128 w, uint32_t cycle, F128 (&sums)[3],
    F128Mul mul, const F128* nibble, const uint64_t* s_trace) {
  const bool need = __shfl_sync(0xffffffffu, active && !is_zero(w), int(sub_leader));
  if (__all_sync(0xffffffffu, !need)) return;
  cycle = __shfl_sync(0xffffffffu, cycle, int(sub_leader));
  if (src0 == a.const_one_slot) {
    if (need && k == 0) {
      const F128 eq_w = width == 1u ? w : mul(equality[cycle & (width - 1u)], w);
      const bool hi_half = ((cycle >> a.bound) & 1u) != 0;
      if (hi_half) sums[1] = f128_add(sums[1], eq_w);
      else sums[0] = f128_add(sums[0], eq_w);
    }
    return;
  }
  const uint64_t first_cycle = (uint64_t(cycle) >> pair_log) << pair_log;
  F128 sl, sh;
  if (src_has_suffix && __all_sync(0xffffffffu, !need || first_cycle >= a.trace.prefix)) {
    sl = sh = need ? *s_src_suffix : F128{0, 0};
  } else {
    rc_cg_project_source_pair_warp(a, src0, src1, first_cycle, width, equality, eq_k, need, sl, sh,
                                   mul, nibble, s_trace);
  }
  if (need && k == 0) {
    const F128 eq_w = width == 1u ? w : mul(equality[cycle & (width - 1u)], w);
    const bool hi_half = ((cycle >> a.bound) & 1u) != 0;
    const F128 slope = f128_add(sl, sh);
    if (hi_half) {
      if (!is_zero(sh)) sums[1] = f128_add(sums[1], mul(sh, eq_w));
    } else {
      if (!is_zero(sl)) sums[0] = f128_add(sums[0], mul(sl, eq_w));
    }
    if (!is_zero(slope)) sums[2] = f128_add(sums[2], mul(slope, eq_w));
  }
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_early_sparse_kernel(const __grid_constant__ RcGroupRound a, F128Mul mul) {
  __shared__ F128 equality[1 << kHostedDecoded];
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_src_suffix;
  __shared__ uint64_t s_trace[3];

  const uint32_t width = 1u << a.bound;
  const uint32_t pair_log = a.bound + 1u;
  rc_cg_round_equality_fill(a, width, equality, mul);
  const F128* nibble = nullptr;
  if (a.flags & kCgFlagHasNibble) {
    rc_stage_nibble(s_nibble, a.nibble_input, 3);
    nibble = s_nibble;
  }
  if (threadIdx.x == 0) {
    s_trace[0] = a.trace.index;
    s_trace[1] = a.trace.rows;
    s_trace[2] = a.trace.cycles;
  }
  __syncthreads();

  uint32_t col_begin = 0, col_end = a.cols;
  const bool claim_mode = a.mode == kCgModeClaim;
  if (claim_mode) {
    const F128 mmeta = load(a.meta, a.members_off + a.single_member);
    col_begin = uint32_t(mmeta.lo & 0xffffu);
    col_end = col_begin + uint32_t((mmeta.lo >> 16) & 0xffffu);
  }

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k = lane & (width - 1u);
  const uint32_t sub_leader = lane & ~(width - 1u);
  const uint32_t pairs_per_warp = 32u >> a.bound;
  const uint64_t warp_id = uint64_t(blockIdx.x) * kRcWarps + (threadIdx.x >> 5);
  const uint64_t total_warps = uint64_t(gridDim.x) * kRcWarps;
  const F128 eq_k = equality[k];
  F128 sums[3] = {};

  for (uint32_t c = col_begin; c < col_end; ++c) {
    const F128 wt_desc = load(a.meta, a.cols_off + 2 * c);
    const uint64_t cmeta = load(a.meta, a.cols_off + 2 * c + 1).lo;
    const uint32_t member = uint32_t(cmeta & 0xffu);
    const uint32_t src0 = uint32_t((cmeta >> 8) & 0xffu);
    const uint32_t src1 = uint32_t((cmeta >> 16) & 0xffu);
    const uint32_t col_flags = uint32_t((cmeta >> 24) & 0xffu);
    if ((col_flags & (kCgColFlagProjected | kCgColFlagZeroWt)) != 0u || src0 == kCgNoSrc) continue;
    const F128 beta = claim_mode ? F128{1, 0} : load(a.coefficients[member], 0);
    if (is_zero(beta)) continue;

    const uint64_t wt_input = a.inputs[member];
    const bool carryless = (col_flags & kCgColFlagCarryless) != 0u;
    const auto wt_kind = static_cast<HostedProjection>(wt_desc.lo & 255);
    const uint32_t count = uint32_t(wt_desc.lo >> 32);
    const bool sparse = wt_kind == HostedProjection::Weighted && count < a.pairs;
    const bool src_has_suffix = a.trace.prefix < a.trace.cycles && src0 != a.const_one_slot &&
        (src1 != kCgNoSrc ||
         (((load(a.meta, 2 * src0 + 1).lo >> 16) & kCgSrcFlagHasSuffix) != 0u));
    if (src_has_suffix) {
      if (threadIdx.x == 0) {
        s_src_suffix = rc_cg_eval_source_cycle(a, src0, src1, a.trace.prefix, mul, nibble, s_trace);
      }
      __syncthreads();
    }

    F128 col_sums[3] = {};
    if (sparse) {
      for (uint64_t i = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; i < count;
           i += uint64_t(gridDim.x) * kRcThreads) {
        const uint64_t pair = rc_hosted_index(wt_input, wt_desc, uint32_t(i)) >> pair_log;
        if (i != 0 && (rc_hosted_index(wt_input, wt_desc, uint32_t(i - 1)) >> pair_log) == pair) {
          continue;
        }
        const uint64_t first = pair << pair_log;
        F128 wl = {0, 0}, wh = {0, 0};
        if (carryless) {
          rc_hosted_sparse_pair<true, true>(wt_input, wt_desc, {uint32_t(i), count}, first, width,
                                            equality, wl, wh, mul);
        } else {
          rc_hosted_sparse_pair<true, false>(wt_input, wt_desc, {uint32_t(i), count}, first, width,
                                             equality, wl, wh, mul);
        }
        if (is_zero(wl) && is_zero(wh)) continue;
        if (src0 == a.const_one_slot) {
          col_sums[0] = f128_add(col_sums[0], wl);
          col_sums[1] = f128_add(col_sums[1], wh);
        } else {
          F128 sl, sh;
          if (src_has_suffix && first >= a.trace.prefix) {
            sl = sh = s_src_suffix;
          } else {
            rc_cg_project_source_pair_single(a, src0, src1, first, width, equality, sl, sh, mul,
                                             nibble, s_trace);
          }
          rc_hosted_accumulate(col_sums, sl, sh, wl, wh, mul);
        }
      }
    } else {
      for (uint64_t p_base = warp_id * pairs_per_warp; p_base < a.pairs;
           p_base += total_warps * pairs_per_warp) {
        const uint64_t p = p_base + (lane >> a.bound);
        const bool active = p < a.pairs;
        const uint64_t first = p << pair_log;
        F128 wl = {0, 0}, wh = {0, 0};
        if (wt_kind == HostedProjection::Weighted) {
          uint32_t r_first = 0, r_end = 0;
          if (active && k == 0) {
            const RcHostedRange r = rc_hosted_range<true>(wt_input, wt_desc, first);
            if (r.first < r.end &&
                uint64_t(rc_hosted_index(wt_input, wt_desc, r.first)) <
                    first + 2 * uint64_t(width)) {
              r_first = r.first;
              r_end = r.end;
            }
          }
          r_first = __shfl_sync(0xffffffffu, r_first, int(sub_leader));
          r_end = __shfl_sync(0xffffffffu, r_end, int(sub_leader));
          if (!__all_sync(0xffffffffu, !active || r_first >= r_end)) {
            if (active && r_first < r_end) {
              for (uint32_t idx = r_first + k; idx < r_end; idx += width) {
                const uint64_t cyc = rc_hosted_index(wt_input, wt_desc, idx);
                const uint64_t off = cyc - first;
                if (off >= 2 * uint64_t(width)) break;
                const F128 val = carryless ? rc_hosted_weight<true>(wt_input, wt_desc, idx, mul)
                                           : rc_hosted_weight<false>(wt_input, wt_desc, idx, mul);
                if (!is_zero(val)) {
                  const F128 term = width == 1u ? val : mul(equality[off & (width - 1u)], val);
                  if (off < width) wl = f128_add(wl, term);
                  else wh = f128_add(wh, term);
                }
              }
            }
            rc_hosted_subwarp_reduce(wl, wh, width);
          }
        } else if (wt_kind == HostedProjection::DenseWeight) {
          if (active) {
            const F128 vl = load(wt_input, wt_desc.hi + first + k);
            const F128 vh = load(wt_input, wt_desc.hi + first + width + k);
            if (width == 1u) {
              wl = vl;
              wh = vh;
            } else {
              if (!is_zero(vl)) wl = mul(eq_k, vl);
              if (!is_zero(vh)) wh = mul(eq_k, vh);
            }
          }
          rc_hosted_subwarp_reduce(wl, wh, width);
        }
        const bool empty = !active || (is_zero(wl) && is_zero(wh));
        if (__all_sync(0xffffffffu, empty)) continue;
        if (src0 == a.const_one_slot) {
          if (!empty && k == 0) {
            col_sums[0] = f128_add(col_sums[0], wl);
            col_sums[1] = f128_add(col_sums[1], wh);
          }
        } else {
          F128 sl, sh;
          if (src_has_suffix && __all_sync(0xffffffffu, empty || first >= a.trace.prefix)) {
            sl = sh = !empty ? s_src_suffix : F128{0, 0};
          } else {
            rc_cg_project_source_pair_warp(a, src0, src1, first, width, equality, eq_k, !empty, sl,
                                           sh, mul, nibble, s_trace);
          }
          if (!empty && k == 0) rc_hosted_accumulate(col_sums, sl, sh, wl, wh, mul);
        }
      }
    }
    if (claim_mode) {
      for (int t = 0; t < 3; ++t) sums[t] = f128_add(sums[t], col_sums[t]);
    } else {
      for (int t = 0; t < 3; ++t) {
        if (!is_zero(col_sums[t])) sums[t] = f128_add(sums[t], mul(beta, col_sums[t]));
      }
    }
    if (src_has_suffix) __syncthreads();
  }

  rc_block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    sums[1] = f128_add(sums[1], f128_add(sums[0], sums[2]));
    for (uint32_t t = 0; t < 3; ++t) store(a.work, 3 * blockIdx.x + t, sums[t]);
  }
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_early_projected_kernel(const __grid_constant__ RcGroupRound a, F128Mul mul) {
  __shared__ uint32_t s_start[kProjTermTile];
  __shared__ uint32_t s_end[kProjTermTile];
  __shared__ uint32_t s_folded[kProjTermTile];
  __shared__ uint32_t s_eq[kProjTermTile];
  __shared__ F128 s_coeff[kProjTermTile];
  __shared__ uint32_t s_range[2];
  __shared__ F128 equality[1 << kHostedDecoded];
  __shared__ F128 s_nibble[256];
  __shared__ uint64_t s_trace[3];
  __shared__ F128 s_src_suffix;

  const uint32_t width = 1u << a.bound;
  const uint32_t pair_log = a.bound + 1u;
  rc_cg_round_equality_fill(a, width, equality, mul);
  const F128* nibble = nullptr;
  if (a.flags & kCgFlagHasNibble) {
    rc_stage_nibble(s_nibble, a.nibble_input, 3);
    nibble = s_nibble;
  }
  if (threadIdx.x == 0) {
    s_trace[0] = a.trace.index;
    s_trace[1] = a.trace.rows;
    s_trace[2] = a.trace.cycles;
  }
  __syncthreads();

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k = lane & (width - 1u);
  const uint32_t sub_leader = lane & ~(width - 1u);
  const uint32_t recs_per_warp = 32u >> a.bound;
  const uint64_t warp_id = uint64_t(blockIdx.x) * kRcWarps + (threadIdx.x >> 5);
  const uint64_t total_warps = uint64_t(gridDim.x) * kRcWarps;
  const F128 eq_k = equality[k];
  F128 sums[3] = {};

  for (uint32_t m = 0; m < a.members; ++m) {
    const F128 mmeta = load(a.meta, a.members_off + m);
    const uint32_t mflags = uint32_t(mmeta.hi >> 48);
    if ((mflags & 2u) == 0u) continue;
    const F128 beta = load(a.coefficients[m], 0);
    if (is_zero(beta)) continue;
    const uint32_t col_start = uint32_t(mmeta.lo & 0xffffu);
    const uint32_t col_count = uint32_t((mmeta.lo >> 16) & 0xffffu);
    const uint32_t wire_fields = uint32_t(mmeta.lo >> 48);
    const uint64_t input = a.inputs[m];
    const uint64_t ep_base = load(input, 1).lo;
    F128 mem_sums[3] = {};

    for (uint32_t ep = 0; ep < wire_fields; ++ep) {
      const F128 desc = load(input, ep_base + ep);
      if ((desc.lo & 255) != uint32_t(HostedProjection::ProjectedGather)) continue;
      const uint32_t col = uint32_t(desc.hi >> 32);
      if (col == 0xffffffffu) continue;
      const uint64_t cmeta = load(a.meta, a.cols_off + 2 * (col_start + col) + 1).lo;
      const uint32_t src0 = uint32_t((cmeta >> 8) & 0xffu);
      const uint32_t src1 = uint32_t((cmeta >> 16) & 0xffu);
      if (src0 == kCgNoSrc) continue;
      const uint32_t terms_count = uint32_t((desc.lo >> 8) & 0xffffffu);
      const uint32_t cycles_off = uint32_t(desc.lo >> 32);
      const uint32_t terms_off = uint32_t(desc.hi);
      const F128 alpha = load(input, terms_off - 1);
      const auto* cycles_ptr = reinterpret_cast<const uint32_t*>(input) + 4ull * cycles_off;
      const bool src_has_suffix = a.trace.prefix < a.trace.cycles && src0 != a.const_one_slot &&
          (src1 != kCgNoSrc ||
           (((load(a.meta, 2 * src0 + 1).lo >> 16) & kCgSrcFlagHasSuffix) != 0u));
      if (src_has_suffix) {
        if (threadIdx.x == 0) {
          s_src_suffix =
              rc_cg_eval_source_cycle(a, src0, src1, a.trace.prefix, mul, nibble, s_trace);
        }
        __syncthreads();
      }
      for (uint32_t t0 = 0; t0 < terms_count; t0 += kProjTermTile) {
        const uint32_t tile_n =
            (terms_count - t0 < kProjTermTile) ? (terms_count - t0) : kProjTermTile;
        rc_projected_load_tile(input, terms_off, t0, tile_n, s_start, s_end, s_folded, s_eq,
                               s_coeff, s_range);
        const uint32_t min_start = s_range[0];
        const uint32_t max_end = s_range[1];
        for (uint64_t r_base = uint64_t(min_start) + warp_id * recs_per_warp; r_base < max_end;
             r_base += total_warps * recs_per_warp) {
          const uint64_t r = r_base + (lane >> a.bound);
          const bool active = r < max_end;
          F128 w = {0, 0};
          uint32_t cycle = 0;
          if (active && k == 0) {
            for (uint32_t t = 0; t < tile_n; ++t) {
              if (r >= s_start[t] && r < s_end[t]) {
                w = f128_add(w, rc_projected_term_weight(input, s_folded[t], s_eq[t], s_coeff[t],
                                                         uint32_t(r) - s_start[t], mul));
              }
            }
            if (!is_zero(w)) {
              w = mul(w, alpha);
              cycle = cycles_ptr[r];
            }
          }
          rc_cg_projected_accum_record(a, src0, src1, src_has_suffix, &s_src_suffix, width,
                                       pair_log, equality, eq_k, k, sub_leader, active, w, cycle,
                                       mem_sums, mul, nibble, s_trace);
        }
        __syncthreads();
      }
    }

    for (uint32_t lc = 0; lc < col_count; ++lc) {
      const uint32_t gcol = col_start + lc;
      const F128 wt_desc = load(a.meta, a.cols_off + 2 * gcol);
      if ((wt_desc.lo & 255) != uint32_t(HostedProjection::Projected)) continue;
      const uint32_t sparse_count = uint32_t(wt_desc.lo >> 32);
      if (sparse_count == 0u) continue;
      const uint64_t cmeta = load(a.meta, a.cols_off + 2 * gcol + 1).lo;
      const uint32_t src0 = uint32_t((cmeta >> 8) & 0xffu);
      const uint32_t src1 = uint32_t((cmeta >> 16) & 0xffu);
      if (src0 == kCgNoSrc) continue;
      const uint64_t sparse_base = wt_desc.hi;
      const bool src_has_suffix = a.trace.prefix < a.trace.cycles && src0 != a.const_one_slot &&
          (src1 != kCgNoSrc ||
           (((load(a.meta, 2 * src0 + 1).lo >> 16) & kCgSrcFlagHasSuffix) != 0u));
      if (src_has_suffix) {
        if (threadIdx.x == 0) {
          s_src_suffix =
              rc_cg_eval_source_cycle(a, src0, src1, a.trace.prefix, mul, nibble, s_trace);
        }
        __syncthreads();
      }
      for (uint32_t s = 0; s < sparse_count; ++s) {
        const F128 s_desc = load(input, sparse_base + s);
        const auto s_kind = static_cast<HostedProjection>(s_desc.lo & 255);
        const bool weighted = s_kind == HostedProjection::Weighted;
        if (!weighted && s_kind != HostedProjection::DenseWeight) continue;
        const uint64_t limit = weighted ? uint64_t(uint32_t(s_desc.lo >> 32)) : a.trace.cycles;
        for (uint64_t i_base = warp_id * recs_per_warp; i_base < limit;
             i_base += total_warps * recs_per_warp) {
          const uint64_t i = i_base + (lane >> a.bound);
          const bool active = i < limit;
          F128 w = {0, 0};
          uint32_t cycle = 0;
          if (active && k == 0) {
            w = weighted ? rc_hosted_weight<false>(input, s_desc, uint32_t(i), mul)
                         : load(input, s_desc.hi + i);
            if (!is_zero(w)) {
              cycle = weighted ? rc_hosted_index(input, s_desc, uint32_t(i)) : uint32_t(i);
            }
          }
          rc_cg_projected_accum_record(a, src0, src1, src_has_suffix, &s_src_suffix, width,
                                       pair_log, equality, eq_k, k, sub_leader, active, w, cycle,
                                       mem_sums, mul, nibble, s_trace);
        }
      }
      if (src_has_suffix) __syncthreads();
    }

    for (int t = 0; t < 3; ++t) {
      if (!is_zero(mem_sums[t])) sums[t] = f128_add(sums[t], mul(beta, mem_sums[t]));
    }
  }

  rc_block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    sums[1] = f128_add(sums[1], f128_add(sums[0], sums[2]));
    const bool add_existing = (a.flags & kCgFlagHasEarlySparse) != 0u;
    for (uint32_t t = 0; t < 3; ++t) {
      const F128 out = add_existing ? f128_add(load(a.work, 3 * blockIdx.x + t), sums[t]) : sums[t];
      store(a.work, 3 * blockIdx.x + t, out);
    }
  }
}

__device__ __forceinline__ void rc_cg_scatter_add(F128* base, uint32_t entry, uint64_t stride,
                                                  bool linear, F128 val) {
  const unsigned active = __activemask();
  const unsigned peers = __match_any_sync(active, entry);
  const unsigned leader = __ffs(peers) - 1;
  const unsigned lane = threadIdx.x & 31u;
  if (peers != (1u << lane)) {
    uint64_t lo = val.lo, hi = val.hi;
    unsigned mask = peers & ~(1u << leader);
    while (mask != 0u) {
      const unsigned src = __ffs(mask) - 1;
      const unsigned a_lo = __shfl_sync(peers, unsigned(val.lo), src);
      const unsigned b_lo = __shfl_sync(peers, unsigned(val.lo >> 32), src);
      const unsigned a_hi = __shfl_sync(peers, unsigned(val.hi), src);
      const unsigned b_hi = __shfl_sync(peers, unsigned(val.hi >> 32), src);
      if (lane == leader) {
        lo ^= uint64_t(a_lo) | (uint64_t(b_lo) << 32);
        hi ^= uint64_t(a_hi) | (uint64_t(b_hi) << 32);
      }
      mask &= mask - 1u;
    }
    if (lane != leader) return;
    val = {lo, hi};
  }
  if (is_zero(val)) return;
  const uint64_t off = linear ? uint64_t(entry) : rc_bank_index(uint64_t(entry), stride);
  rc_atomic_xor_f128(base + off, val);
}

__device__ __forceinline__ void rc_cg_scatter_cell(uint64_t dst_addr, uint64_t dst_stride,
                                                   bool linear, uint32_t src0, uint32_t src1,
                                                   uint32_t cycle, uint32_t bound, uint32_t width,
                                                   F128 w, const F128* equality, F128Mul mul) {
  const F128 eq_w = width == 1u ? w : mul(equality[cycle & (width - 1u)], w);
  if (is_zero(eq_w)) return;
  const uint32_t entry = cycle >> bound;
  auto* dst = reinterpret_cast<F128*>(dst_addr);
  rc_cg_scatter_add(dst + uint64_t(src0) * dst_stride, entry, dst_stride, linear, eq_w);
  if (src1 != kCgNoSrc) {
    rc_cg_scatter_add(dst + uint64_t(src1) * dst_stride, entry, dst_stride, linear, eq_w);
  }
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_scatter_w_kernel(const __grid_constant__ RcGroupRound a, F128Mul mul) {
  __shared__ uint32_t s_start[kProjTermTile];
  __shared__ uint32_t s_end[kProjTermTile];
  __shared__ uint32_t s_folded[kProjTermTile];
  __shared__ uint32_t s_eq[kProjTermTile];
  __shared__ F128 s_coeff[kProjTermTile];
  __shared__ uint32_t s_range[2];
  __shared__ F128 equality[1 << kHostedDecoded];

  const uint32_t width = 1u << a.bound;
  const bool linear = (a.flags & kCgFlagLinearW) != 0u;
  const uint64_t dst_addr = linear ? a.write : a.read;
  const uint64_t dst_stride = linear ? a.write_stride : a.read_stride;
  rc_cg_round_equality_fill(a, width, equality, mul);
  __syncthreads();

  if (a.flags & kCgFlagHasProjected) {
    for (uint32_t m = 0; m < a.members; ++m) {
      const F128 mmeta = load(a.meta, a.members_off + m);
      if (((mmeta.hi >> 48) & 2u) == 0u) continue;
      const F128 beta = load(a.coefficients[m], 0);
      if (is_zero(beta)) continue;
      const uint32_t col_start = uint32_t(mmeta.lo & 0xffffu);
      const uint32_t wire_fields = uint32_t(mmeta.lo >> 48);
      const uint64_t input = a.inputs[m];
      const uint64_t ep_base = load(input, 1).lo;
      for (uint32_t ep = 0; ep < wire_fields; ++ep) {
        const F128 desc = load(input, ep_base + ep);
        if ((desc.lo & 255) != uint32_t(HostedProjection::ProjectedGather)) continue;
        const uint32_t col = uint32_t(desc.hi >> 32);
        if (col == 0xffffffffu) continue;
        const uint64_t cmeta = load(a.meta, a.cols_off + 2 * (col_start + col) + 1).lo;
        const uint32_t src0 = uint32_t((cmeta >> 8) & 0xffu);
        const uint32_t src1 = uint32_t((cmeta >> 16) & 0xffu);
        if (src0 == kCgNoSrc) continue;
        const uint32_t terms_count = uint32_t((desc.lo >> 8) & 0xffffffu);
        const uint32_t cycles_off = uint32_t(desc.lo >> 32);
        const uint32_t terms_off = uint32_t(desc.hi);
        const F128 scale = mul(beta, load(input, terms_off - 1));
        if (is_zero(scale)) continue;
        const auto* cycles_ptr = reinterpret_cast<const uint32_t*>(input) + 4ull * cycles_off;
        for (uint32_t t0 = 0; t0 < terms_count; t0 += kProjTermTile) {
          const uint32_t tile_n =
              (terms_count - t0 < kProjTermTile) ? (terms_count - t0) : kProjTermTile;
          rc_projected_load_tile(input, terms_off, t0, tile_n, s_start, s_end, s_folded, s_eq,
                                 s_coeff, s_range);
          const uint32_t min_start = s_range[0];
          const uint32_t max_end = s_range[1];
          for (uint64_t r = uint64_t(min_start) + uint64_t(blockIdx.x) * kRcThreads + threadIdx.x;
               r < max_end; r += uint64_t(gridDim.x) * kRcThreads) {
            F128 w = {0, 0};
            for (uint32_t t = 0; t < tile_n; ++t) {
              if (r >= s_start[t] && r < s_end[t]) {
                w = f128_add(w, rc_projected_term_weight(input, s_folded[t], s_eq[t], s_coeff[t],
                                                         uint32_t(r) - s_start[t], mul));
              }
            }
            if (is_zero(w)) continue;
            rc_cg_scatter_cell(dst_addr, dst_stride, linear, src0, src1, cycles_ptr[r], a.bound,
                               width, mul(w, scale), equality, mul);
          }
          __syncthreads();
        }
      }
    }
  }

  for (uint32_t c = 0; c < a.cols; ++c) {
    const F128 wt_desc = load(a.meta, a.cols_off + 2 * c);
    const uint64_t cmeta = load(a.meta, a.cols_off + 2 * c + 1).lo;
    const uint32_t member = uint32_t(cmeta & 0xffu);
    const uint32_t src0 = uint32_t((cmeta >> 8) & 0xffu);
    const uint32_t src1 = uint32_t((cmeta >> 16) & 0xffu);
    const uint32_t col_flags = uint32_t((cmeta >> 24) & 0xffu);
    if ((col_flags & kCgColFlagZeroWt) != 0u || src0 == kCgNoSrc) continue;
    const F128 beta = load(a.coefficients[member], 0);
    if (is_zero(beta)) continue;
    const uint64_t input = a.inputs[member];

    if (col_flags & kCgColFlagProjected) {
      const uint32_t sparse_count = uint32_t(wt_desc.lo >> 32);
      const uint64_t sparse_base = wt_desc.hi;
      for (uint32_t s = 0; s < sparse_count; ++s) {
        const F128 s_desc = load(input, sparse_base + s);
        const auto s_kind = static_cast<HostedProjection>(s_desc.lo & 255);
        if (s_kind == HostedProjection::Weighted) {
          const uint32_t count = uint32_t(s_desc.lo >> 32);
          for (uint64_t i = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; i < count;
               i += uint64_t(gridDim.x) * kRcThreads) {
            const F128 w = rc_hosted_weight<false>(input, s_desc, uint32_t(i), mul);
            if (is_zero(w)) continue;
            rc_cg_scatter_cell(dst_addr, dst_stride, linear, src0, src1,
                               rc_hosted_index(input, s_desc, uint32_t(i)), a.bound, width,
                               mul(beta, w), equality, mul);
          }
        } else if (s_kind == HostedProjection::DenseWeight) {
          for (uint64_t cyc = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; cyc < a.trace.cycles;
               cyc += uint64_t(gridDim.x) * kRcThreads) {
            const F128 w = load(input, s_desc.hi + cyc);
            if (is_zero(w)) continue;
            rc_cg_scatter_cell(dst_addr, dst_stride, linear, src0, src1, uint32_t(cyc), a.bound,
                               width, mul(beta, w), equality, mul);
          }
        }
      }
    } else {
      const bool carryless = (col_flags & kCgColFlagCarryless) != 0u;
      const auto wt_kind = static_cast<HostedProjection>(wt_desc.lo & 255);
      if (wt_kind == HostedProjection::Weighted) {
        const uint32_t count = uint32_t(wt_desc.lo >> 32);
        for (uint64_t i = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * kRcThreads) {
          const F128 w = carryless ? rc_hosted_weight<true>(input, wt_desc, uint32_t(i), mul)
                                   : rc_hosted_weight<false>(input, wt_desc, uint32_t(i), mul);
          if (is_zero(w)) continue;
          rc_cg_scatter_cell(dst_addr, dst_stride, linear, src0, src1,
                             rc_hosted_index(input, wt_desc, uint32_t(i)), a.bound, width,
                             mul(beta, w), equality, mul);
        }
      } else if (wt_kind == HostedProjection::DenseWeight) {
        for (uint64_t cyc = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; cyc < a.trace.cycles;
             cyc += uint64_t(gridDim.x) * kRcThreads) {
          const F128 w = load(input, wt_desc.hi + cyc);
          if (is_zero(w)) continue;
          rc_cg_scatter_cell(dst_addr, dst_stride, linear, src0, src1, uint32_t(cyc), a.bound,
                             width, mul(beta, w), equality, mul);
        }
      }
    }
  }
}

__device__ __forceinline__ void rc_cg_stage_sources(const RcGroupRound& a, F128* s_src_desc,
                                                    uint64_t* s_src_meta, F128* s_src_suffix,
                                                    const F128* nibble, const uint64_t* s_trace,
                                                    F128Mul mul) {
  if (threadIdx.x < a.sources) {
    const uint32_t u = threadIdx.x;
    const F128 desc = load(a.meta, 2 * u);
    const uint64_t smeta = load(a.meta, 2 * u + 1).lo;
    s_src_desc[u] = desc;
    s_src_meta[u] = smeta;
    if (a.trace.prefix < a.trace.cycles && u != a.const_one_slot &&
        (((smeta >> 16) & kCgSrcFlagHasSuffix) != 0u)) {
      const uint32_t owner = uint32_t(smeta & 0xffu);
      const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
      const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
      s_src_suffix[u] =
          rc_hosted_project(a.trace, a.inputs[owner], desc, a.trace.prefix, mul, nib, s_trace);
    }
  }
}

__device__ __forceinline__ void rc_cg_reduce_r4_word(uint64_t word, uint64_t owner_input, F128 desc,
                                                     uint32_t width, uint32_t lane, F128 eq_k,
                                                     const F128* nib, F128& lo, F128& hi,
                                                     F128Mul mul) {
  const uint64_t w_lo0 = __shfl_sync(0xffffffffu, word, 0);
  const uint64_t w_hi0 = __shfl_sync(0xffffffffu, word, int(width));
  const bool same_lo = __ballot_sync(0xffffffffu, lane < width && word != w_lo0) == 0u;
  const bool same_hi =
      __ballot_sync(0xffffffffu, lane >= width && lane < 2u * width && word != w_hi0) == 0u;
  if (same_lo && same_hi) {
    if (lane == 0u) {
      lo = w_lo0 != 0ull ? rc_hosted_embed(owner_input, desc, w_lo0, nib) : F128{0, 0};
      hi = (w_hi0 == w_lo0)
          ? lo
          : (w_hi0 != 0ull ? rc_hosted_embed(owner_input, desc, w_hi0, nib) : F128{0, 0});
    }
    return;
  }
  const bool active = lane < 2u * width;
  const bool embedded = (desc.lo & kHostedEmbed) != 0;
  F128 val = {0, 0};
  if (active && word != 0ull) {
    if (embedded) {
      if (word & 1ull) val = (width == 1u) ? F128{1, 0} : eq_k;
    } else {
      const F128 e = rc_hosted_embed(owner_input, desc, word, nib);
      if (!is_zero(e)) val = (width == 1u) ? e : mul(eq_k, e);
    }
  }
  for (uint32_t off = width >> 1; off > 0; off >>= 1) {
    val = f128_add(val, shuffle_xor(val, int(off)));
  }
  lo = rc_shfl_f128(val, 0);
  hi = rc_shfl_f128(val, int(width));
}

__device__ __noinline__ void rc_cg_eval_r4_generic(const RcGroupRound& a, uint64_t owner_input,
                                                   F128 desc, uint64_t first, uint32_t width,
                                                   const F128* equality, F128 eq_k, const F128* nib,
                                                   const uint64_t* s_trace, F128& lo, F128& hi,
                                                   F128Mul mul) {
  const uint32_t lane = threadIdx.x & 31u;
  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  if (kind == HostedProjection::SparseWord) {
    uint32_t r_first = 0, r_end = 0;
    if (lane == 0u) {
      const RcHostedRange r = rc_hosted_range<false>(owner_input, desc, first);
      if (r.first < r.end && load(owner_input, desc.hi + r.first).lo < first + 2 * uint64_t(width)) {
        r_first = r.first;
        r_end = r.end;
      }
    }
    r_first = __shfl_sync(0xffffffffu, r_first, 0);
    r_end = __shfl_sync(0xffffffffu, r_end, 0);
    lo = hi = F128{0, 0};
    if (r_first >= r_end) return;
    for (uint32_t idx = r_first + lane; idx < r_end; idx += 32u) {
      const F128 rec = load(owner_input, desc.hi + idx);
      const uint64_t off = rec.lo - first;
      if (off >= 2 * uint64_t(width)) break;
      const F128 v = rc_hosted_embed(owner_input, desc, rec.hi, nib);
      if (!is_zero(v)) {
        const F128 term = width == 1u ? v : mul(equality[off & (width - 1u)], v);
        if (off < width) lo = f128_add(lo, term);
        else hi = f128_add(hi, term);
      }
    }
    lo = bjc::warp_reduce_xor(lo);
    hi = bjc::warp_reduce_xor(hi);
    return;
  }
  const bool active = lane < 2u * width;
  const bool embedded = (desc.lo & kHostedEmbed) != 0;
  F128 val = {0, 0};
  if (active) {
    const F128 v = rc_hosted_project(a.trace, owner_input, desc, first + lane, mul, nib, s_trace);
    if (width == 1u) {
      val = v;
    } else if (embedded) {
      if (v.lo) val = eq_k;
    } else if (!is_zero(v)) {
      val = mul(eq_k, v);
    }
  }
  for (uint32_t off = width >> 1; off > 0; off >>= 1) {
    val = f128_add(val, shuffle_xor(val, int(off)));
  }
  lo = rc_shfl_f128(val, 0);
  hi = rc_shfl_f128(val, int(width));
}

// Evaluates round `first - 1` (bound <= 4, width <= 16) from linear `W` in `a.read`.
// Each warp owns one pair and reads each trace table once for the sources active in that pair.
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_eval_r4_kernel(const __grid_constant__ RcGroupRound a, F128Mul mul) {
  __shared__ F128 equality[1 << kHostedDecoded];
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_src_desc[kCgMaxSources];
  __shared__ uint64_t s_src_meta[kCgMaxSources];
  __shared__ F128 s_src_suffix[kCgMaxSources];
  __shared__ F128 s_w[kRcWarps][2][kCgMaxSources];
  __shared__ uint64_t s_trace[3];

  const uint32_t width = 1u << a.bound;
  const uint32_t pair_log = a.bound + 1u;
  rc_cg_round_equality_fill(a, width, equality, mul);
  const F128* nibble = nullptr;
  if (a.flags & kCgFlagHasNibble) {
    rc_stage_nibble(s_nibble, a.nibble_input, 3);
    nibble = s_nibble;
  }
  if (threadIdx.x == 0) {
    s_trace[0] = a.trace.index;
    s_trace[1] = a.trace.rows;
    s_trace[2] = a.trace.cycles;
  }
  __syncthreads();
  rc_cg_stage_sources(a, s_src_desc, s_src_meta, s_src_suffix, nibble, s_trace, mul);
  __syncthreads();

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint64_t warp_id = uint64_t(blockIdx.x) * kRcWarps + warp;
  const uint64_t total_warps = uint64_t(gridDim.x) * kRcWarps;
  const bool active_lane = lane < 2u * width;
  const F128 eq_k = equality[lane & (width - 1u)];
  const uint64_t word_mask = rc_cg_range_mask(0u, a.n_word);
  const uint64_t index_mask_all = rc_cg_range_mask(a.n_word, a.n_index_end);
  const uint64_t sheet0_mask_all = rc_cg_range_mask(a.n_index_end, a.n_sheet0_end);
  const uint64_t gen_mask_all = rc_cg_range_mask(a.n_const1_end, a.sources);

  F128 sums[3] = {};
  for (uint64_t p = warp_id; p < a.pairs; p += total_warps) {
    uint32_t nz_lo = 0u, nz_hi = 0u;
    if (lane < a.sources) {
      const uint64_t base = uint64_t(lane) * a.read_stride + 2 * p;
      const F128 wl = load(a.read, base);
      const F128 wh = load(a.read, base + 1);
      s_w[warp][0][lane] = wl;
      s_w[warp][1][lane] = wh;
      nz_lo = __ballot_sync(0xffffffffu, !is_zero(wl) || !is_zero(wh));
    } else {
      nz_lo = __ballot_sync(0xffffffffu, false);
    }
    if (a.sources > 32u) {
      const uint32_t u = lane + 32u;
      if (u < a.sources) {
        const uint64_t base = uint64_t(u) * a.read_stride + 2 * p;
        const F128 wl = load(a.read, base);
        const F128 wh = load(a.read, base + 1);
        s_w[warp][0][u] = wl;
        s_w[warp][1][u] = wh;
        nz_hi = __ballot_sync(0xffffffffu, !is_zero(wl) || !is_zero(wh));
      } else {
        nz_hi = __ballot_sync(0xffffffffu, false);
      }
    }
    const uint64_t nz_mask = uint64_t(nz_lo) | (uint64_t(nz_hi) << 32);
    if (nz_mask == 0ull) continue;
    __syncwarp();

    const uint64_t first = p << pair_log;
    const bool in_suffix = first >= a.trace.prefix;

    if (a.const_one_slot < a.sources && ((nz_mask >> a.const_one_slot) & 1ull)) {
      if (lane == 0u) {
        sums[0] = f128_add(sums[0], s_w[warp][0][a.const_one_slot]);
        sums[1] = f128_add(sums[1], s_w[warp][1][a.const_one_slot]);
      }
    }

    uint64_t wm = nz_mask & word_mask;
    while (wm != 0ull) {
      const uint32_t u = uint32_t(__ffsll(static_cast<long long>(wm)) - 1);
      wm &= wm - 1ull;
      if (in_suffix) {
        if (lane == 0u) {
          const F128 s = s_src_suffix[u];
          rc_hosted_accumulate(sums, s, s, s_w[warp][0][u], s_w[warp][1][u], mul);
        }
        continue;
      }
      const F128 desc = s_src_desc[u];
      const uint64_t smeta = s_src_meta[u];
      const uint32_t owner = uint32_t(smeta & 0xffu);
      const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
      const uint32_t widx = uint32_t(smeta >> 32);
      const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
      const uint64_t word = active_lane ? rc_hosted_word(a.trace, widx, first + lane) : 0ull;
      F128 lo, hi;
      rc_cg_reduce_r4_word(word, a.inputs[owner], desc, width, lane, eq_k, nib, lo, hi, mul);
      if (lane == 0u) rc_hosted_accumulate(sums, lo, hi, s_w[warp][0][u], s_w[warp][1][u], mul);
    }

    uint64_t im = nz_mask & index_mask_all;
    if (im != 0ull) {
      if (in_suffix) {
        if (lane == 0u) {
          while (im != 0ull) {
            const uint32_t u = uint32_t(__ffsll(static_cast<long long>(im)) - 1);
            im &= im - 1ull;
            const F128 s = s_src_suffix[u];
            rc_hosted_accumulate(sums, s, s, s_w[warp][0][u], s_w[warp][1][u], mul);
          }
        }
      } else {
        const uint32_t row = active_lane
            ? rc_ld_u32(reinterpret_cast<const uint32_t*>(a.trace.index) + first + lane)
            : 0xffffffffu;
        bool need_fetched = false;
        uint64_t chk = im;
        while (chk != 0ull) {
          const uint32_t u = uint32_t(__ffsll(static_cast<long long>(chk)) - 1);
          chk &= chk - 1ull;
          if (uint32_t(s_src_meta[u] >> 32) != 0xffffffffu) {
            need_fetched = true;
            break;
          }
        }
        const F128 fetched = (need_fetched && active_lane && row < a.trace.bytecode_rows)
            ? rc_ldg_f128(a.trace.fetched, row)
            : F128{0, 0};
        while (im != 0ull) {
          const uint32_t u = uint32_t(__ffsll(static_cast<long long>(im)) - 1);
          im &= im - 1ull;
          const F128 desc = s_src_desc[u];
          const uint64_t smeta = s_src_meta[u];
          const uint32_t owner = uint32_t(smeta & 0xffu);
          const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
          const uint32_t aux = uint32_t(smeta >> 32);
          const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
          uint64_t word = 0ull;
          if (active_lane) {
            if (aux != 0xffffffffu) {
              word = aux == 0u ? fetched.lo : ((fetched.hi >> (aux - 1u)) & 1ull);
            } else if (row < load(a.inputs[owner], 2).hi) {
              word = reinterpret_cast<const uint8_t*>(a.inputs[owner] + 16 * desc.hi)[row];
            }
          }
          F128 lo, hi;
          rc_cg_reduce_r4_word(word, a.inputs[owner], desc, width, lane, eq_k, nib, lo, hi, mul);
          if (lane == 0u) rc_hosted_accumulate(sums, lo, hi, s_w[warp][0][u], s_w[warp][1][u], mul);
        }
      }
    }

    uint64_t sm = nz_mask & sheet0_mask_all;
    if (sm != 0ull) {
      if (in_suffix) {
        if (lane == 0u) {
          while (sm != 0ull) {
            const uint32_t u = uint32_t(__ffsll(static_cast<long long>(sm)) - 1);
            sm &= sm - 1ull;
            const F128 s = s_src_suffix[u];
            rc_hosted_accumulate(sums, s, s, s_w[warp][0][u], s_w[warp][1][u], mul);
          }
        }
      } else {
        uint64_t rrow[4] = {0, 0, 0, 0};
        if (active_lane) rc_cg_load_sheet0(a.trace.rows, first + lane, rrow);
        while (sm != 0ull) {
          const uint32_t u = uint32_t(__ffsll(static_cast<long long>(sm)) - 1);
          sm &= sm - 1ull;
          const F128 desc = s_src_desc[u];
          const uint64_t smeta = s_src_meta[u];
          const uint32_t owner = uint32_t(smeta & 0xffu);
          const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
          const uint32_t aux = uint32_t(smeta >> 32);
          const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
          uint64_t word = 0ull;
          if (active_lane) {
            word = (aux != 0xffffffffu)
                ? ((rrow[aux >> 6] >> (aux & 63u)) & 1ull)
                : rc_cg_decode_sheet0_addr(rrow, a.inputs[owner], desc.hi);
          }
          F128 lo, hi;
          rc_cg_reduce_r4_word(word, a.inputs[owner], desc, width, lane, eq_k, nib, lo, hi, mul);
          if (lane == 0u) rc_hosted_accumulate(sums, lo, hi, s_w[warp][0][u], s_w[warp][1][u], mul);
        }
      }
    }

    uint64_t gm = nz_mask & gen_mask_all;
    while (gm != 0ull) {
      const uint32_t u = uint32_t(__ffsll(static_cast<long long>(gm)) - 1);
      gm &= gm - 1ull;
      const uint64_t smeta = s_src_meta[u];
      const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
      if (in_suffix && (sflags & kCgSrcFlagHasSuffix) != 0u) {
        if (lane == 0u) {
          const F128 s = s_src_suffix[u];
          rc_hosted_accumulate(sums, s, s, s_w[warp][0][u], s_w[warp][1][u], mul);
        }
        continue;
      }
      const uint32_t owner = uint32_t(smeta & 0xffu);
      const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
      F128 lo, hi;
      rc_cg_eval_r4_generic(a, a.inputs[owner], s_src_desc[u], first, width, equality, eq_k, nib,
                            s_trace, lo, hi, mul);
      if (lane == 0u) rc_hosted_accumulate(sums, lo, hi, s_w[warp][0][u], s_w[warp][1][u], mul);
    }
  }

  rc_block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    sums[1] = f128_add(sums[1], f128_add(sums[0], sums[2]));
    for (uint32_t t = 0; t < 3; ++t) store(a.work, 3 * blockIdx.x + t, sums[t]);
  }
}

// Binds linear `W_{first-1}` (`a.read_w`, stride `2 * a.write_stride`) with `r_{bound-1}`
// into swizzled `W_{first}` (`a.read`, stride `a.write_stride`) with coalesced 128-entry tiles.
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_bind_w4_to_w5_kernel(const __grid_constant__ RcGroupRound a, F128Mul mul) {
  __shared__ F128 s_in[256];
  __shared__ F128 s_tile[128];
  const uint32_t u = blockIdx.y;
  const uint64_t n = a.write_stride;
  const uint64_t src_base = uint64_t(u) * (2ull * n);
  const uint64_t dst_base = uint64_t(u) * n;
  const F128 r = load(a.draws[a.bound - 1], 0);
  const uint32_t tid = threadIdx.x;
  if (n < 128ull) {
    if (blockIdx.x == 0u && tid < n) {
      const F128 lo = load(a.read_w, src_base + 2ull * tid);
      const F128 hi = load(a.read_w, src_base + 2ull * tid + 1ull);
      store(a.read, dst_base + rc_bank_index(tid, n), rc_bind(lo, hi, r, mul));
    }
    return;
  }
  const uint64_t tiles = n >> 7;
  for (uint64_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    const uint64_t base = t << 7;
    s_in[tid] = rc_ld_f128_cs(a.read_w, src_base + 2ull * base + tid);
    s_in[128u + tid] = rc_ld_f128_cs(a.read_w, src_base + 2ull * base + 128ull + tid);
    __syncthreads();
    const F128 v = rc_bind(s_in[2u * tid], s_in[2u * tid + 1u], r, mul);
    s_tile[((tid & 3u) << 5) | (tid >> 2)] = v;
    __syncthreads();
    rc_st_f128(a.read, dst_base + base + tid, s_tile[tid]);
    __syncthreads();
  }
}

constexpr uint32_t kCgMatTilePairs = 16;
constexpr uint32_t kCgMatBatch = 4;

__device__ __forceinline__ F128 rc_cg_reduce_mat_word(uint64_t word, uint64_t owner_input,
                                                      F128 desc, uint32_t width, uint32_t lane,
                                                      F128 eq_k, const F128* nib, F128Mul mul) {
  const bool in_w = lane < width;
  const uint64_t w0 = __shfl_sync(0xffffffffu, word, 0);
  if (__ballot_sync(0xffffffffu, in_w && word != w0) == 0u) {
    return (lane == 0u && w0 != 0ull) ? rc_hosted_embed(owner_input, desc, w0, nib) : F128{0, 0};
  }
  const bool embedded = (desc.lo & kHostedEmbed) != 0;
  F128 val = {0, 0};
  if (in_w && word != 0ull) {
    if (embedded) {
      if (word & 1ull) val = width == 1u ? F128{1, 0} : eq_k;
    } else {
      const F128 e = rc_hosted_embed(owner_input, desc, word, nib);
      if (!is_zero(e)) val = width == 1u ? e : mul(eq_k, e);
    }
  }
  for (uint32_t off = width >> 1; off > 0; off >>= 1) {
    val = f128_add(val, shuffle_xor(val, int(off)));
  }
  return val;
}

__device__ __noinline__ void rc_cg_mat_generic_tile(const RcGroupRound& a, uint64_t owner_input,
                                                    F128 desc, bool has_suffix, F128 suffix_val,
                                                    uint64_t base_e, uint32_t tile_entries,
                                                    uint32_t width, const F128* equality, F128 eq_k,
                                                    const F128* nib, const uint64_t* s_trace,
                                                    F128* dst_tile, F128Mul mul) {
  const uint32_t lane = threadIdx.x & 31u;
  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  if (kind == HostedProjection::SparseWord) {
    if (lane < tile_entries) {
      const uint64_t first = (base_e + lane) << a.bound;
      const RcHostedRange r = rc_hosted_range<false>(owner_input, desc, first);
      F128 acc = {0, 0};
      for (uint32_t i = r.first; i < r.end; ++i) {
        const F128 rec = load(owner_input, desc.hi + i);
        const uint64_t off = rec.lo - first;
        if (off >= width) break;
        const F128 v = rc_hosted_embed(owner_input, desc, rec.hi, nib);
        if (!is_zero(v)) acc = f128_add(acc, width == 1u ? v : mul(equality[off], v));
      }
      dst_tile[lane] = acc;
    }
    return;
  }
  const bool in_w = lane < width;
  const bool embedded = (desc.lo & kHostedEmbed) != 0;
  for (uint32_t e = 0; e < tile_entries; ++e) {
    const uint64_t first = (base_e + e) << a.bound;
    if (has_suffix && first >= a.trace.prefix) {
      if (lane == 0u) dst_tile[e] = suffix_val;
      continue;
    }
    F128 val = {0, 0};
    if (in_w) {
      const F128 v = rc_hosted_project(a.trace, owner_input, desc, first + lane, mul, nib, s_trace);
      if (width == 1u) {
        val = v;
      } else if (embedded) {
        if (v.lo) val = eq_k;
      } else if (!is_zero(v)) {
        val = mul(eq_k, v);
      }
    }
    for (uint32_t off = width >> 1; off > 0; off >>= 1) {
      val = f128_add(val, shuffle_xor(val, int(off)));
    }
    if (lane == 0u) dst_tile[e] = val;
  }
}

// Materializes canonical sources `S_{first}` into `A0` (`a.write`) in coalesced 4x128B stripe
// bursts, reads swizzled `W_{first}` (`a.read`), and accumulates the group round message.
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_materialize_r5_kernel(const __grid_constant__ RcGroupRound a, F128Mul mul) {
  __shared__ F128 equality[1 << kHostedDecoded];
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_src_desc[kCgMaxSources];
  __shared__ uint64_t s_src_meta[kCgMaxSources];
  __shared__ F128 s_src_suffix[kCgMaxSources];
  __shared__ F128 s_tile[kRcWarps][kCgMatBatch][32];
  __shared__ F128 s_w_tile[kRcWarps][32];
  __shared__ uint64_t s_trace[3];

  const uint32_t width = 1u << a.bound;
  rc_cg_round_equality_fill(a, width, equality, mul);
  const F128* nibble = nullptr;
  if (a.flags & kCgFlagHasNibble) {
    rc_stage_nibble(s_nibble, a.nibble_input, 3);
    nibble = s_nibble;
  }
  if (threadIdx.x == 0) {
    s_trace[0] = a.trace.index;
    s_trace[1] = a.trace.rows;
    s_trace[2] = a.trace.cycles;
  }
  __syncthreads();
  rc_cg_stage_sources(a, s_src_desc, s_src_meta, s_src_suffix, nibble, s_trace, mul);
  __syncthreads();

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint64_t warp_id = uint64_t(blockIdx.x) * kRcWarps + warp;
  const uint64_t total_warps = uint64_t(gridDim.x) * kRcWarps;
  const bool in_w = lane < width;
  const F128 eq_k = in_w ? equality[lane] : F128{0, 0};
  // Stripe-coalesced permutation: 4 stripes of 8 contiguous F128s = 4 x 128B bursts.
  const uint32_t stripe_idx = ((lane & 7u) << 2) | (lane >> 3);

  F128 sums[3] = {};
  for (uint64_t base_p = warp_id * kCgMatTilePairs; base_p < a.pairs;
       base_p += total_warps * kCgMatTilePairs) {
    const uint64_t base_e = base_p << 1;
    const uint32_t tile_pairs =
        uint32_t((a.pairs - base_p < kCgMatTilePairs) ? (a.pairs - base_p) : kCgMatTilePairs);
    const uint32_t tile_entries = tile_pairs << 1;
    const bool valid_stripe = stripe_idx < tile_entries;
    const uint64_t bidx = valid_stripe ? rc_bank_index(base_e + stripe_idx, a.write_stride) : 0ull;

    auto flush_and_accum = [&](uint32_t u, uint32_t bi) {
      __syncwarp();
      if (valid_stripe) {
        rc_st_f128(a.write, uint64_t(u) * a.write_stride + bidx, s_tile[warp][bi][stripe_idx]);
        s_w_tile[warp][stripe_idx] = rc_ld_f128_cs(a.read, uint64_t(u) * a.read_stride + bidx);
      }
      __syncwarp();
      if (lane < tile_pairs) {
        const F128 wl = s_w_tile[warp][2u * lane];
        const F128 wh = s_w_tile[warp][2u * lane + 1u];
        if (!is_zero(wl) || !is_zero(wh)) {
          rc_hosted_accumulate(sums, s_tile[warp][bi][2u * lane], s_tile[warp][bi][2u * lane + 1u],
                               wl, wh, mul);
        }
      }
      __syncwarp();
    };

    // Group 0: Word sources (one per pass over trace word).
    for (uint32_t u = 0; u < a.n_word; ++u) {
      const F128 desc = s_src_desc[u];
      const uint64_t smeta = s_src_meta[u];
      const uint32_t owner = uint32_t(smeta & 0xffu);
      const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
      const uint32_t widx = uint32_t(smeta >> 32);
      const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
      for (uint32_t e = 0; e < tile_entries; ++e) {
        const uint64_t first = (base_e + e) << a.bound;
        if (first >= a.trace.prefix) {
          if (lane == 0u) s_tile[warp][0][e] = s_src_suffix[u];
          continue;
        }
        const uint64_t word = in_w ? rc_hosted_word(a.trace, widx, first + lane) : 0ull;
        const F128 val =
            rc_cg_reduce_mat_word(word, a.inputs[owner], desc, width, lane, eq_k, nib, mul);
        if (lane == 0u) s_tile[warp][0][e] = val;
      }
      flush_and_accum(u, 0);
    }

    // Group 1: Index + Fetched / StraddleCode (batched <= 4 per index load).
    for (uint32_t u0 = a.n_word; u0 < a.n_index_end; u0 += kCgMatBatch) {
      const uint32_t bn =
          (a.n_index_end - u0 < kCgMatBatch) ? (a.n_index_end - u0) : kCgMatBatch;
      bool need_fetched = false;
      for (uint32_t bi = 0; bi < bn; ++bi) {
        if (uint32_t(s_src_meta[u0 + bi] >> 32) != 0xffffffffu) need_fetched = true;
      }
      for (uint32_t e = 0; e < tile_entries; ++e) {
        const uint64_t first = (base_e + e) << a.bound;
        if (first >= a.trace.prefix) {
          if (lane == 0u) {
            for (uint32_t bi = 0; bi < bn; ++bi) s_tile[warp][bi][e] = s_src_suffix[u0 + bi];
          }
          continue;
        }
        const uint32_t row = in_w
            ? rc_ld_u32(reinterpret_cast<const uint32_t*>(a.trace.index) + first + lane)
            : 0xffffffffu;
        const F128 fetched = (need_fetched && in_w && row < a.trace.bytecode_rows)
            ? rc_ldg_f128(a.trace.fetched, row)
            : F128{0, 0};
        for (uint32_t bi = 0; bi < bn; ++bi) {
          const uint32_t u = u0 + bi;
          const F128 desc = s_src_desc[u];
          const uint64_t smeta = s_src_meta[u];
          const uint32_t owner = uint32_t(smeta & 0xffu);
          const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
          const uint32_t aux = uint32_t(smeta >> 32);
          const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
          uint64_t word = 0ull;
          if (in_w) {
            if (aux != 0xffffffffu) {
              word = aux == 0u ? fetched.lo : ((fetched.hi >> (aux - 1u)) & 1ull);
            } else if (row < load(a.inputs[owner], 2).hi) {
              word = reinterpret_cast<const uint8_t*>(a.inputs[owner] + 16 * desc.hi)[row];
            }
          }
          const F128 val =
              rc_cg_reduce_mat_word(word, a.inputs[owner], desc, width, lane, eq_k, nib, mul);
          if (lane == 0u) s_tile[warp][bi][e] = val;
        }
      }
      for (uint32_t bi = 0; bi < bn; ++bi) flush_and_accum(u0 + bi, bi);
    }

    // Group 2: Sheet-0 Bits + StraddleAddress (batched <= 4 per 32-byte row load).
    for (uint32_t u0 = a.n_index_end; u0 < a.n_sheet0_end; u0 += kCgMatBatch) {
      const uint32_t bn =
          (a.n_sheet0_end - u0 < kCgMatBatch) ? (a.n_sheet0_end - u0) : kCgMatBatch;
      for (uint32_t e = 0; e < tile_entries; ++e) {
        const uint64_t first = (base_e + e) << a.bound;
        if (first >= a.trace.prefix) {
          if (lane == 0u) {
            for (uint32_t bi = 0; bi < bn; ++bi) s_tile[warp][bi][e] = s_src_suffix[u0 + bi];
          }
          continue;
        }
        uint64_t rrow[4] = {0, 0, 0, 0};
        if (in_w) rc_cg_load_sheet0(a.trace.rows, first + lane, rrow);
        for (uint32_t bi = 0; bi < bn; ++bi) {
          const uint32_t u = u0 + bi;
          const F128 desc = s_src_desc[u];
          const uint64_t smeta = s_src_meta[u];
          const uint32_t owner = uint32_t(smeta & 0xffu);
          const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
          const uint32_t aux = uint32_t(smeta >> 32);
          const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
          uint64_t word = 0ull;
          if (in_w) {
            word = (aux != 0xffffffffu)
                ? ((rrow[aux >> 6] >> (aux & 63u)) & 1ull)
                : rc_cg_decode_sheet0_addr(rrow, a.inputs[owner], desc.hi);
          }
          const F128 val =
              rc_cg_reduce_mat_word(word, a.inputs[owner], desc, width, lane, eq_k, nib, mul);
          if (lane == 0u) s_tile[warp][bi][e] = val;
        }
      }
      for (uint32_t bi = 0; bi < bn; ++bi) flush_and_accum(u0 + bi, bi);
    }

    // Group 3: ConstOne (no trace reads, no S write, zero accumulate multiplies).
    if (a.const_one_slot < a.sources) {
      if (valid_stripe) {
        s_w_tile[warp][stripe_idx] =
            rc_ld_f128_cs(a.read, uint64_t(a.const_one_slot) * a.read_stride + bidx);
      }
      __syncwarp();
      if (lane < tile_pairs) {
        sums[0] = f128_add(sums[0], s_w_tile[warp][2u * lane]);
        sums[1] = f128_add(sums[1], s_w_tile[warp][2u * lane + 1u]);
      }
      __syncwarp();
    }

    // Group 4: Generic sources.
    for (uint32_t u = a.n_const1_end; u < a.sources; ++u) {
      const uint64_t smeta = s_src_meta[u];
      const uint32_t owner = uint32_t(smeta & 0xffu);
      const uint32_t sflags = uint32_t((smeta >> 16) & 0xffu);
      const F128* nib = ((sflags & kCgSrcFlagOwnerNibble) == 0u) ? nibble : nullptr;
      rc_cg_mat_generic_tile(a, a.inputs[owner], s_src_desc[u], (sflags & kCgSrcFlagHasSuffix) != 0,
                             s_src_suffix[u], base_e, tile_entries, width, equality, eq_k, nib,
                             s_trace, s_tile[warp][0], mul);
      flush_and_accum(u, 0);
    }
  }

  rc_block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    sums[1] = f128_add(sums[1], f128_add(sums[0], sums[2]));
    for (uint32_t t = 0; t < 3; ++t) store(a.work, 3 * blockIdx.x + t, sums[t]);
  }
}

template <bool FromSplit, bool Stream>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_fold_kernel(const __grid_constant__ RcGroupRound a, F128Mul mul) {
  auto ld = [](uint64_t base, uint64_t idx) {
    if constexpr (Stream) return rc_ld_f128_cs(base, idx);
    else return load(base, idx);
  };
  auto st = [](uint64_t base, uint64_t idx, F128 v) {
    if constexpr (Stream) rc_st_f128(base, idx, v);
    else store(base, idx, v);
  };
  const F128 r = load(a.draws[0], 0);
  const bool write_w = (a.flags & kCgFlagWriteW) != 0u;
  const uint64_t w_bank = FromSplit ? a.read_w : a.read;
  F128 sums[3] = {};

  for (uint64_t p = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; p < a.pairs;
       p += uint64_t(gridDim.x) * kRcThreads) {
    const uint64_t r0 = rc_bank_index(4ull * p, a.read_stride);
    const uint64_t r1 = rc_bank_index(4ull * p + 1ull, a.read_stride);
    const uint64_t r2 = rc_bank_index(4ull * p + 2ull, a.read_stride);
    const uint64_t r3 = rc_bank_index(4ull * p + 3ull, a.read_stride);
    const uint64_t w0 = rc_bank_index(2ull * p, a.write_stride);
    const uint64_t w1 = rc_bank_index(2ull * p + 1ull, a.write_stride);

    for (uint32_t u = 0; u < a.sources; ++u) {
      const uint64_t w_rbase = uint64_t(FromSplit ? u : (2u * u + 1u)) * a.read_stride;
      const F128 wl = rc_bind(ld(w_bank, w_rbase + r0), ld(w_bank, w_rbase + r1), r, mul);
      const F128 wh = rc_bind(ld(w_bank, w_rbase + r2), ld(w_bank, w_rbase + r3), r, mul);
      if (write_w) {
        const uint64_t w_wbase = uint64_t(2u * u + 1u) * a.write_stride;
        st(a.write, w_wbase + w0, wl);
        st(a.write, w_wbase + w1, wh);
      }
      if (u == a.const_one_slot) {
        sums[0] = f128_add(sums[0], wl);
        sums[1] = f128_add(sums[1], wh);
        continue;
      }
      const uint64_t s_rbase = uint64_t(FromSplit ? u : (2u * u)) * a.read_stride;
      const F128 sl = rc_bind(ld(a.read, s_rbase + r0), ld(a.read, s_rbase + r1), r, mul);
      const F128 sh = rc_bind(ld(a.read, s_rbase + r2), ld(a.read, s_rbase + r3), r, mul);
      const uint64_t s_wbase = uint64_t(2u * u) * a.write_stride;
      st(a.write, s_wbase + w0, sl);
      st(a.write, s_wbase + w1, sh);
      if (!is_zero(wl) || !is_zero(wh)) rc_hosted_accumulate(sums, sl, sh, wl, wh, mul);
    }
  }

  rc_block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    sums[1] = f128_add(sums[1], f128_add(sums[0], sums[2]));
    if (a.blocks == 1u) {
      store(a.out, 0, f128_add(load(a.out, 0), sums[0]));
      store(a.out, a.degree, f128_add(load(a.out, a.degree), sums[1]));
      store(a.out, 1, f128_add(load(a.out, 1), sums[2]));
    } else {
      for (uint32_t t = 0; t < 3; ++t) store(a.work, 3 * blockIdx.x + t, sums[t]);
    }
  }
}

__global__ void rc_cg_combine_kernel(const __grid_constant__ RcGroupRound a,
                                     uint32_t combine_blocks) {
  const uint32_t term = threadIdx.x;
  F128 sums[3] = {};
  for (uint32_t block = term; block < combine_blocks; block += kRcThreads) {
    for (uint32_t t = 0; t < 3; ++t) sums[t] = f128_add(sums[t], load(a.work, 3 * block + t));
  }
  rc_block_reduce<3>(sums);
  if (term == 0) {
    for (uint32_t t = 0; t < 3; ++t) store(a.work, t, sums[t]);
    if (a.out != 0) {
      store(a.out, 0, f128_add(load(a.out, 0), sums[0]));
      store(a.out, a.degree, f128_add(load(a.out, a.degree), sums[1]));
      store(a.out, 1, f128_add(load(a.out, 1), sums[2]));
    }
  }
}

// Phase 0: binds canonical source endpoints `S(r_3)` into `work[sources_off..]` and fills
// skipped native word slots in `resident_endpoint[0..kMaxWords)`.
__global__ void rc_cg_finalize_sources_kernel(const __grid_constant__ RcGroupEndpoint a,
                                              F128Mul mul) {
  const uint32_t u = threadIdx.x;
  if (u < a.sources) {
    F128 val;
    if (u == a.const_one_slot) {
      val = F128{1, 0};
    } else {
      const uint32_t slot = u * a.bank_slot_step;
      const F128 lo = rc_hosted_bank_load(a.bank, a.bank_stride, slot, 0);
      const F128 hi = rc_hosted_bank_load(a.bank, a.bank_stride, slot, 1);
      val = rc_bind(lo, hi, load(a.draws[a.log_t - 1], 0), mul);
    }
    store(a.work, a.sources_off + u, val);
  }
  __syncthreads();
  if (u < kMaxWords && ((a.skip_word_mask >> u) & 1u) != 0u) {
    const uint32_t wslot = a.word_slots[u];
    store(a.resident_endpoint, u, load(a.work, a.sources_off + wslot));
  }
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_endpoint_kernel(const __grid_constant__ RcGroupEndpoint a, F128Mul mul) {
  __shared__ F128 s_nibble[256];
  const uint32_t job = blockIdx.y;
  const F128 desc = load(a.meta, a.ep_jobs_off + 2 * job);
  const uint64_t jmeta = load(a.meta, a.ep_jobs_off + 2 * job + 1).lo;
  const uint32_t member = uint32_t(jmeta & 0xffu);
  const uint32_t job_kind = uint32_t((jmeta >> 8) & 0xffu);
  const uint32_t src0 = uint32_t((jmeta >> 16) & 0xffu);
  const uint32_t src1 = uint32_t((jmeta >> 24) & 0xffu);
  const uint32_t aux = uint32_t(jmeta >> 32);

  if (job_kind == kCgJobCanonicalSrc) {
    if (threadIdx.x == 0) {
      F128 val = {0, 0};
      if (blockIdx.x == 0) {
        if (src0 != kCgNoSrc) val = load(a.work, a.sources_off + src0);
        if (src1 != kCgNoSrc) val = f128_add(val, load(a.work, a.sources_off + src1));
      }
      store(a.work, kHostedEndpointBlocks * job + blockIdx.x, val);
    }
    return;
  }
  if (job_kind == kCgJobWeightEp) {
    if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * job + blockIdx.x, F128{0, 0});
    return;
  }
  if (job_kind == kCgJobConst) {
    if (threadIdx.x == 0) {
      F128 val = {0, 0};
      if (blockIdx.x == 0 && (desc.lo & 255) == uint32_t(HostedProjection::ConstOne)) {
        val = rc_hosted_embed(a.inputs[member], desc, 1);
      }
      store(a.work, kHostedEndpointBlocks * job + blockIdx.x, val);
    }
    return;
  }

  const uint64_t input = a.inputs[member];
  const uint64_t eq_table = a.resident_endpoint + uint64_t(kScannedFields) * sizeof(F128);
  const uint32_t lo = a.log_t / 2;
  const uint64_t split = uint64_t(1) << lo;
  F128 sum = {0, 0};

  if (job_kind == kCgJobProjSparse) {
    const uint32_t sparse_count = uint32_t(desc.lo >> 32);
    const uint64_t sparse_base = desc.hi;
    for (uint32_t s = 0; s < sparse_count; ++s) {
      const F128 s_desc = load(input, sparse_base + s);
      const auto s_kind = static_cast<HostedProjection>(s_desc.lo & 255);
      if (s_kind == HostedProjection::Weighted) {
        const uint64_t limit = uint32_t(s_desc.lo >> 32);
        for (uint64_t i = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; i < limit;
             i += uint64_t(gridDim.x) * kRcThreads) {
          const F128 x = rc_hosted_weight<false>(input, s_desc, uint32_t(i), mul);
          if (is_zero(x)) continue;
          const uint64_t cyc = rc_hosted_index(input, s_desc, uint32_t(i));
          const F128 eq_c =
              mul(load(eq_table, cyc & (split - 1)), load(eq_table, split + (cyc >> lo)));
          sum = f128_add(sum, mul(x, eq_c));
        }
      } else if (s_kind == HostedProjection::DenseWeight) {
        const uint64_t hi_count = (a.trace.cycles + split - 1) >> lo;
        for (uint64_t hi = blockIdx.x; hi < hi_count; hi += gridDim.x) {
          const uint64_t base = hi << lo;
          const uint64_t j_end = (a.trace.cycles - base) < split ? (a.trace.cycles - base) : split;
          F128 slice_sum = {0, 0};
          for (uint64_t j = threadIdx.x; j < j_end; j += kRcThreads) {
            const F128 x = load(input, s_desc.hi + base + j);
            if (!is_zero(x)) slice_sum = f128_add(slice_sum, mul(x, load(eq_table, j)));
          }
          if (!is_zero(slice_sum)) {
            sum = f128_add(sum, mul(slice_sum, load(eq_table, split + hi)));
          }
        }
      }
    }
    F128 sums[1] = {sum};
    rc_block_reduce<1>(sums);
    if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * job + blockIdx.x, sums[0]);
    return;
  }

  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  const uint32_t param = uint32_t(desc.lo >> 32);
  const bool carryless = aux != 0u;
  if (kind == HostedProjection::ProjectedGather) {
    const uint32_t terms_count = uint32_t((desc.lo >> 8) & 0xffffffu);
    const uint32_t terms_off = uint32_t(desc.hi);
    const auto* cycles_ptr = reinterpret_cast<const uint32_t*>(input) + 4ull * param;
    for (uint32_t t = 0; t < terms_count; ++t) {
      const F128 w0 = load(input, terms_off + 2 * t);
      const F128 coeff = load(input, terms_off + 2 * t + 1);
      const uint32_t start = uint32_t(w0.lo);
      const uint32_t len = uint32_t(w0.lo >> 32);
      const uint32_t folded_packed = uint32_t(w0.hi);
      const uint32_t eq_packed = uint32_t(w0.hi >> 32);
      for (uint64_t local = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; local < len;
           local += uint64_t(gridDim.x) * kRcThreads) {
        const F128 w =
            rc_projected_term_weight(input, folded_packed, eq_packed, coeff, uint32_t(local), mul);
        if (is_zero(w)) continue;
        const uint64_t cycle = cycles_ptr[start + local];
        const F128 eq_c =
            mul(load(eq_table, cycle & (split - 1)), load(eq_table, split + (cycle >> lo)));
        sum = f128_add(sum, mul(w, eq_c));
      }
    }
    F128 sums[1] = {sum};
    rc_block_reduce<1>(sums);
    if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * job + blockIdx.x, sums[0]);
    return;
  }

  const bool mask = kind == HostedProjection::CoverageMask;
  const bool indexed = kind == HostedProjection::Weighted || kind == HostedProjection::UnitWeights;
  const bool unit = kind == HostedProjection::UnitWeights || mask;
  const bool sparse = kind == HostedProjection::SparseWord;
  const bool direct_weight = unit || (desc.lo & kHostedEmbed) != 0;

  if (indexed || sparse) {
    const uint64_t limit = param;
    if (uint64_t(blockIdx.x) * kRcThreads >= limit) {
      if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * job + blockIdx.x, F128{0, 0});
      return;
    }
    const F128* nibble = nullptr;
    if (sparse && (desc.lo & kHostedLift) != 0 && load(input, 0).lo >= 3 + 2048) {
      rc_stage_nibble(s_nibble, input, 3);
      __syncthreads();
      nibble = s_nibble;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; i < limit;
         i += uint64_t(gridDim.x) * kRcThreads) {
      const F128 record = sparse ? load(input, desc.hi + i) : F128{0, 0};
      const uint64_t cycle = indexed ? rc_hosted_index(input, desc, uint32_t(i)) : record.lo;
      const F128 x = unit
          ? F128{1, 0}
          : (indexed ? (carryless ? rc_hosted_weight<true>(input, desc, uint32_t(i), mul)
                                  : rc_hosted_weight<false>(input, desc, uint32_t(i), mul))
                     : rc_hosted_embed(input, desc, record.hi, nibble));
      if (is_zero(x)) continue;
      const F128 weight =
          mul(load(eq_table, cycle & (split - 1)), load(eq_table, split + (cycle >> lo)));
      sum = f128_add(sum, direct_weight ? weight : mul(x, weight));
    }
  } else {
    const bool compress_suffix =
        a.trace.prefix < a.trace.cycles && rc_hosted_is_native_trace(kind);
    const uint64_t limit = compress_suffix ? a.trace.prefix : a.trace.cycles;
    const uint64_t hi_count = (limit + split - 1) >> lo;
    if (blockIdx.x >= hi_count) {
      if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * job + blockIdx.x, F128{0, 0});
      return;
    }
    const F128* nibble = nullptr;
    if ((desc.lo & kHostedLift) != 0 && load(input, 0).lo >= 3 + 2048) {
      rc_stage_nibble(s_nibble, input, 3);
      __syncthreads();
      nibble = s_nibble;
    }
    for (uint64_t hi = blockIdx.x; hi < hi_count; hi += gridDim.x) {
      const uint64_t base = hi << lo;
      const uint64_t j_end = (limit - base) < split ? (limit - base) : split;
      F128 slice_sum = {0, 0};
      for (uint64_t j = threadIdx.x; j < j_end; j += kRcThreads) {
        const uint64_t cycle = base + j;
        const F128 x = kind == HostedProjection::DenseWeight
            ? load(input, desc.hi + cycle)
            : rc_hosted_project<true>(a.trace, input, desc, cycle, mul, nibble);
        if (is_zero(x)) continue;
        const F128 eq_lo = load(eq_table, j);
        slice_sum = f128_add(slice_sum, direct_weight ? eq_lo : mul(x, eq_lo));
      }
      if (!is_zero(slice_sum)) {
        sum = f128_add(sum, mul(slice_sum, load(eq_table, split + hi)));
      }
    }
    if (compress_suffix && blockIdx.x == 0 && threadIdx.x == 0) {
      const F128 tail = rc_hosted_project<true>(a.trace, input, desc, a.trace.prefix, mul, nibble);
      if (!is_zero(tail)) {
        const uint32_t low_bits = uint32_t(__ffsll(static_cast<long long>(a.trace.prefix)) - 1);
        const F128 mass = rc_suffix_mass(
            a.log_t, low_bits, [&](uint32_t bit) { return load(a.draws[bit], 0); }, mul);
        sum = f128_add(sum, direct_weight ? mass : mul(tail, mass));
      }
    }
  }
  F128 sums[1] = {sum};
  rc_block_reduce<1>(sums);
  if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * job + blockIdx.x, sums[0]);
}

__global__ void rc_cg_endpoint_finish_kernel(const __grid_constant__ RcGroupEndpoint a) {
  const uint32_t job = blockIdx.x;
  F128 sums[1] = {};
  for (uint32_t b = threadIdx.x; b < kHostedEndpointBlocks; b += kRcThreads) {
    sums[0] = f128_add(sums[0], load(a.work, kHostedEndpointBlocks * job + b));
  }
  rc_block_reduce<1>(sums);
  if (threadIdx.x == 0) store(a.work, uint64_t(kHostedEndpointBlocks) * a.total_jobs + job, sums[0]);
}

// One thread per member copies cached coverages, resolves `WeightEndpoint`s, and computes
// each member's individual terminal claim `sum_c S_c(r_3) * W_c(r_3)` into `cache[m]`.
__global__ void rc_cg_finalize_claims_kernel(const __grid_constant__ RcGroupEndpoint a,
                                             F128Mul mul) {
  const uint32_t m = threadIdx.x;
  if (m >= a.members) return;
  const uint64_t res_base = uint64_t(kHostedEndpointBlocks) * a.total_jobs;
  const F128 mmeta = load(a.meta, a.members_off + m);
  const uint32_t col_start = uint32_t(mmeta.lo & 0xffffu);
  const uint32_t col_count = uint32_t((mmeta.lo >> 16) & 0xffffu);
  const uint32_t wire_job_base = uint32_t((mmeta.lo >> 32) & 0xffffu);
  const uint32_t wire_fields = uint32_t(mmeta.lo >> 48);
  const uint32_t cache_job_base = uint32_t(mmeta.hi & 0xffffu);
  const uint32_t cached_count = uint32_t((mmeta.hi >> 16) & 0xffffu);
  const uint32_t cache_out_off = uint32_t((mmeta.hi >> 32) & 0xffffu);
  const uint64_t input = a.inputs[m];

  for (uint32_t k = 0; k < cached_count; ++k) {
    store(a.cache, a.members + cache_out_off + k, load(a.work, res_base + cache_job_base + k));
  }

  F128 claim = {0, 0};
  for (uint32_t lc = 0; lc < col_count; ++lc) {
    const uint32_t gcol = col_start + lc;
    const F128 cmeta = load(a.meta, a.cols_off + 2 * gcol + 1);
    const uint32_t src0 = uint32_t((cmeta.lo >> 8) & 0xffu);
    const uint32_t src1 = uint32_t((cmeta.lo >> 16) & 0xffu);
    const uint32_t col_flags = uint32_t((cmeta.lo >> 24) & 0xffu);
    const uint32_t col_wt_job = uint32_t(cmeta.hi);

    F128 w_val = (col_wt_job != kCgNoJob) ? load(a.work, res_base + col_wt_job) : F128{0, 0};
    if (col_flags & kCgColFlagProjected) {
      for (uint32_t ep = 0; ep < wire_fields; ++ep) {
        const uint32_t j = wire_job_base + ep;
        const F128 ep_desc = load(a.meta, a.ep_jobs_off + 2 * j);
        if ((ep_desc.lo & 255) == uint32_t(HostedProjection::ProjectedGather) &&
            uint32_t(ep_desc.hi >> 32) == lc) {
          const uint32_t terms_off = uint32_t(ep_desc.hi);
          const F128 alpha = load(input, terms_off - 1);
          const F128 ev = load(a.work, res_base + j);
          if (!is_zero(alpha) && !is_zero(ev)) w_val = f128_add(w_val, mul(alpha, ev));
        }
      }
    }
    for (uint32_t ep = 0; ep < wire_fields; ++ep) {
      const uint32_t j = wire_job_base + ep;
      const uint64_t jm = load(a.meta, a.ep_jobs_off + 2 * j + 1).lo;
      if (((jm >> 8) & 0xffu) == kCgJobWeightEp && uint32_t(jm >> 32) == gcol) {
        const F128 wdesc = load(a.meta, a.ep_jobs_off + 2 * j);
        store(a.work, res_base + j, mul(w_val, load(input, wdesc.hi)));
      }
    }
    if (!is_zero(w_val) && src0 != kCgNoSrc) {
      F128 s_val = load(a.work, a.sources_off + src0);
      if (src1 != kCgNoSrc) s_val = f128_add(s_val, load(a.work, a.sources_off + src1));
      if (!is_zero(s_val)) claim = f128_add(claim, mul(s_val, w_val));
    }
  }
  store(a.cache, m, claim);
}

__global__ void rc_cg_copy_kernel(RcGroupCopy a) {
  const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane < a.count) {
    store(a.out, a.offset + lane,
          load(a.work, uint64_t(kHostedEndpointBlocks) * a.total_jobs + a.job_base + a.first + lane));
  }
}

}  // namespace bjg

extern "C" int bjg_router_cycles_group_round(const bjg::RcGroupRound* args, void* stream) {
  using namespace bjg;
  const auto st = cudaStream_t(stream);
  const auto mul = multiplier();
  if (args->mode == kCgModeClaim) {
    rc_cg_early_sparse_kernel<<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    rc_cg_combine_kernel<<<1, kRcThreads, 0, st>>>(*args, args->blocks);
    return cudaGetLastError();
  }
  if (args->mode == kCgModeEarly) {
    const bool has_sparse = (args->flags & kCgFlagHasEarlySparse) != 0u;
    const bool has_proj = (args->flags & kCgFlagHasProjected) != 0u;
    if (!has_sparse && !has_proj) return cudaSuccess;
    const uint32_t proj_blocks = args->blocks < kCgScatterBlocks ? args->blocks : kCgScatterBlocks;
    if (has_sparse) {
      rc_cg_early_sparse_kernel<<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
      const auto err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
    if (has_proj) {
      rc_cg_early_projected_kernel<<<proj_blocks, kRcThreads, 0, st>>>(*args, mul);
      const auto err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
    rc_cg_combine_kernel<<<1, kRcThreads, 0, st>>>(*args, has_sparse ? args->blocks : proj_blocks);
    return cudaGetLastError();
  }
  if (args->sources == 0u) return cudaSuccess;
  if (args->mode == kCgModeScatterEval) {
    const size_t zero_bytes = size_t(args->sources) * size_t(args->write_stride) * sizeof(F128);
    const auto zerr = cudaMemsetAsync(reinterpret_cast<void*>(args->write), 0, zero_bytes, st);
    if (zerr != cudaSuccess) return zerr;
    rc_cg_scatter_w_kernel<<<kCgScatterBlocks, kRcThreads, 0, st>>>(*args, mul);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    const uint64_t needed = (args->pairs + kRcWarps - 1) / kRcWarps;
    const uint32_t eval_blocks =
        needed < args->blocks ? uint32_t(needed > 0 ? needed : 1) : args->blocks;
    rc_cg_eval_r4_kernel<<<eval_blocks, kRcThreads, 0, st>>>(*args, mul);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    rc_cg_combine_kernel<<<1, kRcThreads, 0, st>>>(*args, eval_blocks);
    return cudaGetLastError();
  }
  if (args->mode == kCgModeMaterialize) {
    if (args->flags & kCgFlagScatterFirst) {
      const size_t zero_bytes = size_t(args->sources) * size_t(args->read_stride) * sizeof(F128);
      const auto zerr = cudaMemsetAsync(reinterpret_cast<void*>(args->read), 0, zero_bytes, st);
      if (zerr != cudaSuccess) return zerr;
      rc_cg_scatter_w_kernel<<<kCgScatterBlocks, kRcThreads, 0, st>>>(*args, mul);
    } else {
      const uint64_t tiles = (args->write_stride + 127ull) >> 7;
      const uint32_t per_src_cap = 4096u / args->sources;
      const uint32_t cap = per_src_cap > 0u ? per_src_cap : 1u;
      const uint32_t bx = tiles < cap ? uint32_t(tiles > 0 ? tiles : 1) : cap;
      rc_cg_bind_w4_to_w5_kernel<<<dim3(bx, args->sources), kRcThreads, 0, st>>>(*args, mul);
    }
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    constexpr uint64_t kPairsPerBlock = uint64_t(kRcWarps) * kCgMatTilePairs;
    const uint64_t needed = (args->pairs + kPairsPerBlock - 1) / kPairsPerBlock;
    const uint32_t mat_blocks =
        needed < args->blocks ? uint32_t(needed > 0 ? needed : 1) : args->blocks;
    rc_cg_materialize_r5_kernel<<<mat_blocks, kRcThreads, 0, st>>>(*args, mul);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    rc_cg_combine_kernel<<<1, kRcThreads, 0, st>>>(*args, mat_blocks);
    return cudaGetLastError();
  }
  const bool from_split = args->mode == kCgModeFoldSplit;
  const bool stream_io = (args->flags & kCgFlagStream) != 0u;
  if (from_split) {
    if (stream_io) {
      rc_cg_fold_kernel<true, true><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
    } else {
      rc_cg_fold_kernel<true, false><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
    }
  } else if (stream_io) {
    rc_cg_fold_kernel<false, true><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
  } else {
    rc_cg_fold_kernel<false, false><<<args->blocks, kRcThreads, 0, st>>>(*args, mul);
  }
  const auto err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  if (args->blocks > 1u) {
    rc_cg_combine_kernel<<<1, kRcThreads, 0, st>>>(*args, args->blocks);
  }
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_group_endpoints(const bjg::RcGroupEndpoint* args, void* stream) {
  using namespace bjg;
  const auto st = cudaStream_t(stream);
  const auto mul = multiplier();
  if (args->phase == kCgEpPhaseFinalizeSources) {
    rc_cg_finalize_sources_kernel<<<1, 64, 0, st>>>(*args, mul);
    return cudaGetLastError();
  }
  if (args->total_jobs > 0u) {
    rc_cg_endpoint_kernel<<<dim3(kHostedEndpointBlocks, args->total_jobs), kRcThreads, 0, st>>>(
        *args, mul);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    rc_cg_endpoint_finish_kernel<<<args->total_jobs, kRcThreads, 0, st>>>(*args);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  rc_cg_finalize_claims_kernel<<<1, kRcThreads, 0, st>>>(*args, mul);
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_group_copy(const bjg::RcGroupCopy* args, void* stream) {
  using namespace bjg;
  rc_cg_copy_kernel<<<(args->count + kRcThreads - 1) / kRcThreads, kRcThreads, 0,
                      cudaStream_t(stream)>>>(*args);
  return cudaGetLastError();
}
