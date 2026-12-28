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
constexpr uint32_t kProjTermTile = 64;
constexpr uint32_t kMaxFusedGathers = 8;
constexpr uint32_t kCgMaxSlots = 64;
constexpr uint32_t kCgMaxS0Bits = 8;
constexpr uint32_t kCgMaxSaddrSpec = 16;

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

enum class HostedRelation : uint32_t {
  Link = 0,
  Straddle = 1,
  PortLink = 2,
  Carryless = 3,
  Projected = 4,
};

struct RcHostedTrace {
  uint64_t words[kMaxWords];
  uint64_t index, rows, cycles, prefix, fetched;
  uint64_t image, image_bytes, image_endpoints, row_count;
};

struct RcHostedRound {
  RcHostedTrace trace;
  uint64_t input, work, out, coefficient;
  uint64_t draws[kHostedDecoded], pairs;
  uint32_t columns, bound, blocks, degree;
  HostedRelation relation;
  uint32_t skip_projected;
};

struct RcHostedEndpoint {
  RcHostedTrace trace;
  uint64_t input, work, cache, equality, final_sources, col_map, ep_canon;
  uint64_t draws[kHostedMaxRounds];
  uint32_t log_t, wire_fields, cached, columns;
  HostedRelation relation;
  uint32_t pad;
};

struct RcHostedCopy {
  uint64_t work, out;
  uint32_t count, first, offset, total;
};

struct RcCgScatterArgs {
  uint64_t input;
  uint64_t w_bank;
  uint64_t col_map;
  uint64_t coefficient;
  uint64_t draws[kHostedDecoded];
  uint64_t stride;
  uint64_t cycles;
  uint32_t columns;
  uint32_t bound;
  uint32_t relation;
  uint32_t mode;
};

struct RcCgBindArgs {
  uint64_t src;
  uint64_t dst;
  uint64_t slot_map;
  uint64_t challenge;
  uint64_t src_stride;
  uint64_t dst_stride;
  uint32_t num_slots;
  uint32_t extra_count;
  uint32_t mode;
  uint32_t pad;
};

struct RcCgRoundArgs {
  RcHostedTrace trace;
  uint64_t slots_meta;
  uint64_t slot_filter;
  uint64_t read_s;
  uint64_t read_w;
  uint64_t write_s;
  uint64_t write_w;
  uint64_t partials;
  uint64_t out;
  uint64_t draws[kHostedDecoded];
  uint64_t read_stride;
  uint64_t write_stride;
  uint64_t pairs;
  uint32_t num_slots;
  uint32_t bound;
  uint32_t blocks;
  uint32_t degree;
  uint32_t mode;
  uint32_t pad;
};

struct RcCgFinalizeArgs {
  uint64_t slots_meta;
  uint64_t s_bank;
  uint64_t final_sources;
  uint64_t endpoint;
  uint64_t last_draw;
  uint32_t num_slots;
  uint32_t write_words_mask;
};

static_assert(sizeof(RcHostedTrace) == (kMaxWords + 9) * 8);
static_assert(sizeof(RcHostedRound) == sizeof(RcHostedTrace) + (5 + kHostedDecoded) * 8 + 6 * 4);
static_assert(sizeof(RcHostedEndpoint) ==
              sizeof(RcHostedTrace) + (7 + kHostedMaxRounds) * 8 + 6 * 4);
static_assert(sizeof(RcHostedCopy) == 2 * 8 + 4 * 4);
static_assert(sizeof(RcCgScatterArgs) == (6 + kHostedDecoded) * 8 + 4 * 4);
static_assert(sizeof(RcCgBindArgs) == 6 * 8 + 4 * 4);
static_assert(sizeof(RcCgRoundArgs) == sizeof(RcHostedTrace) + (11 + kHostedDecoded) * 8 + 6 * 4);
static_assert(sizeof(RcCgFinalizeArgs) == 5 * 8 + 2 * 4);

__device__ __forceinline__ ulonglong2 rc_hosted_ld_u64x2_cs(const uint64_t* p) {
  uint64_t a, b;
  asm("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p));
  return {a, b};
}

__device__ __forceinline__ uint64_t rc_hosted_ld_u64_cs(const uint64_t* p) {
  uint64_t v;
  asm("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t rc_hosted_ld_u32_cs(const uint32_t* p) {
  uint32_t v;
  asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ F128 rc_hosted_ld_f128_nc(uint64_t base, uint64_t index) {
  const auto* p = reinterpret_cast<const F128*>(base) + index;
  uint64_t lo, hi;
  asm("ld.global.nc.v2.u64 {%0, %1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(p));
  return {lo, hi};
}

__device__ __forceinline__ uint64_t rc_hosted_clamp(const RcHostedTrace& trace, uint64_t cycle) {
  return cycle < trace.prefix ? cycle : trace.prefix;
}

__device__ __forceinline__ uint64_t rc_hosted_word(const RcHostedTrace& trace, uint32_t word,
                                                   uint64_t cycle) {
  return reinterpret_cast<const uint64_t*>(trace.words[word])[rc_hosted_clamp(trace, cycle)];
}

__device__ __forceinline__ const uint64_t* rc_hosted_row_raw(uint64_t rows, uint64_t cycles,
                                                             uint32_t col, uint64_t cycle) {
  return reinterpret_cast<const uint64_t*>(rows) + ((col / 256) * cycles + cycle) * 4;
}

__device__ __forceinline__ uint64_t rc_hosted_bit(const RcHostedTrace& trace, uint32_t col,
                                                  uint64_t cycle) {
  const uint64_t c = rc_hosted_clamp(trace, cycle);
  return (rc_hosted_row_raw(trace.rows, trace.cycles, col, c)[(col % 256) / 64] >> (col % 64)) & 1;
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

__device__ __forceinline__ uint64_t rc_hosted_stored_s0(uint64_t r0, uint64_t r1, uint64_t r2,
                                                        uint64_t r3, uint32_t col, uint32_t width) {
  const uint32_t wi = col >> 6;
  const uint32_t off = col & 63u;
  const uint64_t w0 = (wi == 0u) ? r0 : ((wi == 1u) ? r1 : ((wi == 2u) ? r2 : r3));
  const uint64_t lo = w0 >> off;
  uint64_t hi = 0ull;
  if (off + width > 64u) {
    const uint32_t wi1 = wi + 1u;
    const uint64_t w1 = (wi1 == 1u) ? r1 : ((wi1 == 2u) ? r2 : r3);
    hi = w1 << (64u - off);
  }
  return (lo | hi) & ((uint64_t(1) << width) - 1ull);
}

__device__ __forceinline__ uint64_t rc_hosted_decode_pos_bits(uint64_t stored) {
  uint64_t value = 0ull;
  while (stored) {
    value ^= uint64_t(__ffsll(stored));
    stored &= stored - 1ull;
  }
  return value;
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
__device__ __forceinline__ RcHostedRange rc_hosted_range(uint64_t image, F128 desc, uint64_t cycle) {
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

__device__ __forceinline__ const F128* rc_hosted_stage_nibble(const RcHostedTrace& trace,
                                                              uint64_t input, F128* s_nibble) {
  if (trace.image != 0) {
    rc_stage_nibble(s_nibble, trace.image, trace.image_bytes);
    return s_nibble;
  }
  if (input != 0 && load(input, 0).lo >= 3 + 2048) {
    rc_stage_nibble(s_nibble, input, 3);
    return s_nibble;
  }
  return nullptr;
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

__device__ __forceinline__ F128 rc_hosted_project(const RcHostedTrace& trace, uint64_t owner_input,
                                                  uint64_t owner_fetched, F128 descriptor,
                                                  uint64_t raw_cycle, F128Mul mul,
                                                  const F128* s_nibble = nullptr) {
  const uint32_t param = uint32_t(descriptor.lo >> 32);
  const auto kind = static_cast<HostedProjection>(descriptor.lo & 255);
  uint64_t word = 0;
  switch (kind) {
    case HostedProjection::Word:
      word = rc_hosted_word(trace, param, raw_cycle);
      break;
    case HostedProjection::Bit:
      word = rc_hosted_bit(trace, param, raw_cycle);
      break;
    case HostedProjection::Affine: {
      const uint32_t read = uint32_t(descriptor.hi >> 1);
      const uint64_t value = (descriptor.hi & 1)
          ? uint64_t(0) - rc_hosted_bit(trace, read, raw_cycle)
          : rc_hosted_word(trace, read, raw_cycle);
      word = rc_hosted_word(trace, param, raw_cycle) ^ value;
      break;
    }
    case HostedProjection::Fetched: {
      const uint64_t c = rc_hosted_clamp(trace, raw_cycle);
      const uint32_t row = reinterpret_cast<const uint32_t*>(trace.index)[c];
      const uint64_t row_count =
          trace.image != 0 ? trace.row_count : (owner_input != 0 ? load(owner_input, 2).hi : 0ull);
      if (row < row_count) {
        if (trace.image != 0 && param == 0 && (descriptor.lo & kHostedLift) != 0) {
          const uint64_t ep = trace.image_endpoints + 1ull + uint64_t(row) * kEndpointRowStride;
          return rc_hosted_ld_f128_nc(trace.image, ep);
        }
        if (trace.image != 0 && param == 2) {
          const uint64_t ep = trace.image_endpoints + 1ull + uint64_t(row) * kEndpointRowStride;
          word = (rc_hosted_ld_f128_nc(trace.image, ep + 4).hi >> 1) & 1ull;
        } else {
          const uint64_t fetched_ptr = owner_fetched != 0 ? owner_fetched : trace.fetched;
          const F128 source = load(fetched_ptr, row);
          word = param == 0 ? source.lo : (source.hi >> (param - 1)) & 1ull;
        }
      }
      break;
    }
    case HostedProjection::Position:
    case HostedProjection::OneHot: {
      const uint64_t c = rc_hosted_clamp(trace, raw_cycle);
      const uint64_t stored =
          rc_hosted_stored_raw(trace.rows, trace.cycles, param, uint32_t(descriptor.hi), c);
      word = (kind == HostedProjection::OneHot)
          ? ((stored << 1) | (1ull ^ (uint64_t(__popcll(stored)) & 1ull)))
          : rc_hosted_decode_pos_bits(stored);
      break;
    }
    case HostedProjection::SparseWord: {
      const RcHostedRange range = rc_hosted_range<false>(owner_input, descriptor, raw_cycle);
      if (range.first < range.end) {
        const F128 entry = load(owner_input, descriptor.hi + range.first);
        if (entry.lo == raw_cycle) word = entry.hi;
      }
      break;
    }
    case HostedProjection::CoverageMask: {
      const F128 packed = load(owner_input, descriptor.hi + (raw_cycle >> 4));
      const uint64_t half = (raw_cycle & 8) ? packed.hi : packed.lo;
      word = (half >> (8 * (raw_cycle & 7) + param)) & 1;
      break;
    }
    case HostedProjection::SplitEq: {
      const uint64_t split = uint64_t(1) << param;
      return mul(load(owner_input, descriptor.hi + (raw_cycle & (split - 1))),
                 load(owner_input, descriptor.hi + split + (raw_cycle >> param)));
    }
    case HostedProjection::StraddleCode: {
      const uint64_t c = rc_hosted_clamp(trace, raw_cycle);
      const uint32_t row = reinterpret_cast<const uint32_t*>(trace.index)[c];
      const uint64_t row_count =
          trace.image != 0 ? trace.row_count : load(owner_input, 2).hi;
      if (row < row_count) {
        word = reinterpret_cast<const uint8_t*>(owner_input + 16 * descriptor.hi)[row];
      }
      break;
    }
    case HostedProjection::StraddleAddress: {
      const uint64_t c = rc_hosted_clamp(trace, raw_cycle);
      const auto* spec = reinterpret_cast<const uint32_t*>(owner_input + 16 * descriptor.hi);
      auto decode_chunk = [&](uint32_t chunk) {
        const uint32_t col = chunk & 0xffffu, bits = chunk >> 16;
        const uint64_t stored =
            rc_hosted_stored_raw(trace.rows, trace.cycles, col, (1u << bits) - 1, c);
        return rc_hosted_decode_pos_bits(stored);
      };
      const uint64_t pos = decode_chunk(spec[0]);
      const uint32_t count = spec[1];
      uint64_t index = 0;
      uint32_t shift = 0;
      for (uint32_t i = 0; i < count; ++i) {
        const uint32_t chunk = spec[2 + i];
        index |= decode_chunk(chunk) << shift;
        shift += chunk >> 16;
      }
      word = (index << 3) ^ (pos & 7);
      break;
    }
    case HostedProjection::ConstOne:
      word = 1;
      break;
    default:
      return F128{0, 0};
  }
  return rc_hosted_embed(owner_input, descriptor, word, s_nibble);
}

template <bool Weighted, bool Carryless = false>
__device__ __forceinline__ void rc_hosted_sparse_pair(
    uint64_t image, F128 desc, RcHostedRange range, uint64_t first, uint64_t width,
    const F128* equality, F128& lo, F128& hi, F128Mul mul, const F128* s_nibble = nullptr) {
  for (uint32_t i = range.first; i < range.end; ++i) {
    const F128 record =
        Weighted ? F128{rc_hosted_index(image, desc, i), 0} : load(image, desc.hi + i);
    const uint64_t offset = record.lo - first;
    if (offset >= 2 * width) break;
    const F128 value = Weighted ? rc_hosted_weight<Carryless>(image, desc, i, mul)
                                : rc_hosted_embed(image, desc, record.hi, s_nibble);
    F128& half = offset < width ? lo : hi;
    const F128 term = width == 1 ? value : mul(equality[offset & (width - 1)], value);
    half = f128_add(half, term);
  }
}

template <bool Carryless>
__device__ __forceinline__ void rc_hosted_project_pair(
    const RcHostedTrace& trace, uint64_t owner_input, uint64_t owner_fetched, F128 desc,
    uint64_t first, uint64_t width, const F128* equality, F128& lo, F128& hi, F128Mul mul,
    const F128* s_nibble) {
  lo = hi = F128{0, 0};
  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  if (kind == HostedProjection::Zero) return;
  if (kind == HostedProjection::ConstOne) {
    lo = hi = rc_hosted_embed(owner_input, desc, 1, s_nibble);
    return;
  }
  if (kind == HostedProjection::Weighted) {
    const RcHostedRange range = rc_hosted_range<true>(owner_input, desc, first);
    rc_hosted_sparse_pair<true, Carryless>(owner_input, desc, range, first, width, equality, lo, hi,
                                           mul);
    return;
  }
  if (kind == HostedProjection::SparseWord) {
    const RcHostedRange range = rc_hosted_range<false>(owner_input, desc, first);
    rc_hosted_sparse_pair<false>(owner_input, desc, range, first, width, equality, lo, hi, mul,
                                 s_nibble);
    return;
  }
  auto cell = [&](uint64_t cycle) {
    if (kind == HostedProjection::DenseWeight) return load(owner_input, desc.hi + cycle);
    return rc_hosted_project(trace, owner_input, owner_fetched, desc, cycle, mul, s_nibble);
  };
  if (width == 1) {
    lo = cell(first);
    hi = cell(first + 1);
    return;
  }
  const bool embedded = (desc.lo & kHostedEmbed) != 0;
  for (uint64_t i = 0; i < width; ++i) {
    const F128 low = cell(first + i), high = cell(first + width + i);
    if (embedded) {
      if (low.lo) lo = f128_add(lo, equality[i]);
      if (high.lo) hi = f128_add(hi, equality[i]);
    } else {
      if (!is_zero(low)) lo = f128_add(lo, mul(equality[i], low));
      if (!is_zero(high)) hi = f128_add(hi, mul(equality[i], high));
    }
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

template <bool Carryless>
__device__ __forceinline__ void rc_hosted_project_pair_warp(
    const RcHostedTrace& trace, uint64_t owner_input, uint64_t owner_fetched, F128 desc,
    uint64_t first, uint32_t width, const F128* equality, F128 eq_k, bool need, F128& lo, F128& hi,
    F128Mul mul, const F128* s_nibble) {
  lo = hi = F128{0, 0};
  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  if (kind == HostedProjection::Zero) return;
  if (kind == HostedProjection::ConstOne) {
    if (need) lo = hi = rc_hosted_embed(owner_input, desc, 1, s_nibble);
    return;
  }
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k = lane & (width - 1u);
  const uint32_t sub_leader = lane & ~(width - 1u);
  if (kind == HostedProjection::Weighted || kind == HostedProjection::SparseWord) {
    const bool weighted = kind == HostedProjection::Weighted;
    uint32_t r_first = 0, r_end = 0;
    if (need && k == 0) {
      const RcHostedRange r = weighted ? rc_hosted_range<true>(owner_input, desc, first)
                                       : rc_hosted_range<false>(owner_input, desc, first);
      if (r.first < r.end) {
        const uint64_t cyc = weighted ? uint64_t(rc_hosted_index(owner_input, desc, r.first))
                                      : load(owner_input, desc.hi + r.first).lo;
        if (cyc < first + 2 * uint64_t(width)) {
          r_first = r.first;
          r_end = r.end;
        }
      }
    }
    r_first = __shfl_sync(0xffffffffu, r_first, int(sub_leader));
    r_end = __shfl_sync(0xffffffffu, r_end, int(sub_leader));
    if (__all_sync(0xffffffffu, !need || r_first >= r_end)) return;
    if (need && r_first < r_end) {
      for (uint32_t idx = r_first + k; idx < r_end; idx += width) {
        const F128 record = weighted ? F128{rc_hosted_index(owner_input, desc, idx), 0}
                                     : load(owner_input, desc.hi + idx);
        const uint64_t offset = record.lo - first;
        if (offset >= 2 * uint64_t(width)) break;
        const F128 value = weighted ? rc_hosted_weight<Carryless>(owner_input, desc, idx, mul)
                                    : rc_hosted_embed(owner_input, desc, record.hi, s_nibble);
        if (!is_zero(value)) {
          const F128 term = width == 1 ? value : mul(equality[offset & (width - 1u)], value);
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
    auto cell = [&](uint64_t cycle) {
      if (kind == HostedProjection::DenseWeight) return load(owner_input, desc.hi + cycle);
      return rc_hosted_project(trace, owner_input, owner_fetched, desc, cycle, mul, s_nibble);
    };
    const F128 v_lo = cell(first + k);
    const F128 v_hi = cell(first + width + k);
    if (width == 1) {
      lo = v_lo;
      hi = v_hi;
    } else if (embedded) {
      if (v_lo.lo) lo = eq_k;
      if (v_hi.lo) hi = eq_k;
    } else {
      if (!is_zero(v_lo)) lo = mul(eq_k, v_lo);
      if (!is_zero(v_hi)) hi = mul(eq_k, v_hi);
    }
  }
  rc_hosted_subwarp_reduce(lo, hi, width);
}

__device__ __forceinline__ void rc_hosted_equality_fill(const uint64_t* draws, uint32_t bound,
                                                        uint32_t width, F128* equality,
                                                        F128Mul mul) {
  if (threadIdx.x < width) {
    F128 weight = {1, 0};
    for (uint32_t bit = 0; bit < bound; ++bit) {
      const F128 r = load(draws[bit], 0);
      weight = mul(weight, ((threadIdx.x >> bit) & 1) ? r : f128_add(r, F128{1, 0}));
    }
    equality[threadIdx.x] = weight;
  }
}

__device__ __forceinline__ void rc_hosted_accumulate(F128 (&sums)[3], F128 source_lo,
                                                     F128 source_hi, F128 weight_lo,
                                                     F128 weight_hi, F128Mul mul) {
  const F128 slope0 = f128_add(source_lo, source_hi);
  const F128 slope1 = f128_add(weight_lo, weight_hi);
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

__device__ __forceinline__ void rc_hosted_store_block_partials(uint64_t dst, F128 (&sums)[3],
                                                               bool add_existing = false) {
  rc_block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    sums[1] = f128_add(sums[1], f128_add(sums[0], sums[2]));
    for (uint32_t t = 0; t < 3; ++t) {
      const F128 val = add_existing ? f128_add(load(dst, 3 * blockIdx.x + t), sums[t]) : sums[t];
      store(dst, 3 * blockIdx.x + t, val);
    }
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

// ---------------------------------------------------------------------------
// 1. Decoded Rounds 0..3 (Sparse/Factored Support + Fused 32/32 M Projected)
// ---------------------------------------------------------------------------

template <bool Carryless>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_hosted_support_round(const __grid_constant__ RcHostedRound a, F128Mul mul) {
  __shared__ F128 equality[1 << kHostedDecoded];
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_src_suffix;
  const uint32_t width = 1u << a.bound;
  const uint32_t column = blockIdx.x % a.columns;
  const uint32_t blocks = (a.blocks - 1 - column) / a.columns + 1;
  const uint64_t descriptors = load(a.input, 0).lo;
  const F128 source = load(a.input, descriptors + 2 * column);
  const F128 weight = load(a.input, descriptors + 2 * column + 1);
  const auto wt_kind = static_cast<HostedProjection>(weight.lo & 255);
  if (wt_kind == HostedProjection::Projected || wt_kind == HostedProjection::Zero) {
    if (threadIdx.x == 0) {
      for (uint32_t t = 0; t < 3; ++t) store(a.work, 3 * blockIdx.x + t, F128{0, 0});
    }
    return;
  }
  const uint32_t count = uint32_t(weight.lo >> 32);
  const bool sparse = wt_kind == HostedProjection::Weighted && count < a.pairs;
  const uint64_t col_block = blockIdx.x / a.columns;
  const uint32_t pairs_per_warp = 32u >> a.bound;
  if (sparse ? (col_block * kRcThreads >= count)
             : (col_block * kRcWarps * pairs_per_warp >= a.pairs)) {
    if (threadIdx.x == 0) {
      for (uint32_t t = 0; t < 3; ++t) store(a.work, 3 * blockIdx.x + t, F128{0, 0});
    }
    return;
  }
  rc_hosted_equality_fill(a.draws, a.bound, width, equality, mul);
  const F128* nibble = nullptr;
  if ((source.lo & kHostedLift) != 0) {
    nibble = rc_hosted_stage_nibble(a.trace, a.input, s_nibble);
  }
  __syncthreads();
  const auto src_kind = static_cast<HostedProjection>(source.lo & 255);
  const bool src_has_suffix =
      a.trace.prefix < a.trace.cycles && rc_hosted_is_native_trace(src_kind);
  if (src_has_suffix) {
    if (threadIdx.x == 0) {
      s_src_suffix =
          rc_hosted_project(a.trace, a.input, a.trace.fetched, source, a.trace.prefix, mul, nibble);
    }
    __syncthreads();
  }
  const uint32_t pair_log = a.bound + 1;
  F128 sums[3] = {};
  if (sparse) {
    for (uint64_t i = col_block * kRcThreads + threadIdx.x; i < count;
         i += uint64_t(blocks) * kRcThreads) {
      const uint64_t pair = rc_hosted_index(a.input, weight, uint32_t(i)) >> pair_log;
      if (i != 0 && (rc_hosted_index(a.input, weight, uint32_t(i - 1)) >> pair_log) == pair) {
        continue;
      }
      const uint64_t first = pair << pair_log;
      F128 weight_lo = {0, 0}, weight_hi = {0, 0};
      rc_hosted_sparse_pair<true, Carryless>(a.input, weight, {uint32_t(i), count}, first, width,
                                             equality, weight_lo, weight_hi, mul);
      if (is_zero(weight_lo) && is_zero(weight_hi)) continue;
      F128 source_lo, source_hi;
      if (src_has_suffix && first >= a.trace.prefix) {
        source_lo = source_hi = s_src_suffix;
      } else {
        rc_hosted_project_pair<Carryless>(a.trace, a.input, a.trace.fetched, source, first, width,
                                          equality, source_lo, source_hi, mul, nibble);
      }
      rc_hosted_accumulate(sums, source_lo, source_hi, weight_lo, weight_hi, mul);
    }
    rc_hosted_store_block_partials(a.work, sums, false);
    return;
  }
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k = lane & (width - 1u);
  const uint64_t warp_id = col_block * kRcWarps + (threadIdx.x >> 5);
  const uint64_t total_warps = uint64_t(blocks) * kRcWarps;
  const F128 eq_k = equality[k];
  for (uint64_t p_base = warp_id * pairs_per_warp; p_base < a.pairs;
       p_base += total_warps * pairs_per_warp) {
    const uint64_t p = p_base + (lane >> a.bound);
    const bool active = p < a.pairs;
    const uint64_t first = p << pair_log;
    F128 weight_lo = {}, weight_hi = {};
    rc_hosted_project_pair_warp<Carryless>(a.trace, a.input, a.trace.fetched, weight, first, width,
                                           equality, eq_k, active, weight_lo, weight_hi, mul,
                                           nullptr);
    const bool empty = !active || (is_zero(weight_lo) && is_zero(weight_hi));
    if (__all_sync(0xffffffffu, empty)) continue;
    F128 source_lo, source_hi;
    if (src_has_suffix && __all_sync(0xffffffffu, empty || first >= a.trace.prefix)) {
      source_lo = source_hi = !empty ? s_src_suffix : F128{0, 0};
    } else {
      rc_hosted_project_pair_warp<Carryless>(a.trace, a.input, a.trace.fetched, source, first,
                                             width, equality, eq_k, !empty, source_lo, source_hi,
                                             mul, nibble);
    }
    if (!empty && k == 0) {
      rc_hosted_accumulate(sums, source_lo, source_hi, weight_lo, weight_hi, mul);
    }
  }
  rc_hosted_store_block_partials(a.work, sums, false);
}

// Fuses consecutive `ProjectedGather`s sharing `cycles_off` at 32/32 warp utilization
// for weight evaluation and coalesced 1x `rows` sheet-0 trace loads for rounds 0..3.
__global__ void __launch_bounds__(kRcThreads, 4)
rc_hosted_projected_fused_kernel(const __grid_constant__ RcHostedRound a, F128Mul mul) {
  __shared__ F128 equality[16];
  __shared__ F128 s_nibble[256];
  __shared__ uint32_t s_start[kProjTermTile];
  __shared__ uint32_t s_end[kProjTermTile];
  __shared__ uint32_t s_folded[kProjTermTile];
  __shared__ uint32_t s_eq[kProjTermTile];
  __shared__ F128 s_coeff[kProjTermTile];
  __shared__ F128 s_g_src[kMaxFusedGathers];
  __shared__ F128 s_g_alpha[kMaxFusedGathers];
  __shared__ F128 s_g_suffix[kMaxFusedGathers];
  __shared__ uint32_t s_g_terms_off[kMaxFusedGathers];
  __shared__ uint32_t s_g_terms_cnt[kMaxFusedGathers];
  __shared__ uint32_t s_g_t0[kMaxFusedGathers];
  __shared__ uint32_t s_g_flags[kMaxFusedGathers];  // bit 0: has_suffix, bit 1: s0_bit
  __shared__ uint32_t s_meta[5];                     // G, total_terms, min_start, max_end, any_s0
  __shared__ uint32_t s_cyc[kRcWarps][32];
  __shared__ F128 s_w[kRcWarps][kMaxFusedGathers][32];

  const uint32_t bound = a.bound;
  const uint32_t width = 1u << bound;
  const uint32_t pair_log = bound + 1u;
  const uint64_t descriptors = load(a.input, 0).lo;
  const uint64_t ep_base = load(a.input, 1).lo;
  const uint32_t wire_fields = uint32_t(load(a.input, 2).lo);

  rc_hosted_equality_fill(a.draws, bound, width, equality, mul);
  const F128* nibble = rc_hosted_stage_nibble(a.trace, a.input, s_nibble);
  __syncthreads();

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t k = lane & (width - 1u);
  const uint32_t sub_id = lane >> bound;
  const uint32_t recs_per_pass = 32u >> bound;
  const uint64_t warp_id = uint64_t(blockIdx.x) * kRcWarps + warp;
  const uint64_t total_warps = uint64_t(gridDim.x) * kRcWarps;
  const F128 eq_k = equality[k];
  F128 sums[3] = {};

  uint32_t ep = 0;
  while (ep < wire_fields) {
    const F128 desc0 = load(a.input, ep_base + ep);
    if ((desc0.lo & 255) != uint32_t(HostedProjection::ProjectedGather) ||
        uint32_t(desc0.hi >> 32) == 0xffffffffu || ((desc0.lo >> 8) & 0xffffffu) == 0u) {
      ++ep;
      continue;
    }
    const uint32_t group_cycles_off = uint32_t(desc0.lo >> 32);
    uint32_t g_end = ep;
    uint32_t g_count = 0;
    while (g_end < wire_fields && g_count < kMaxFusedGathers) {
      const F128 d = load(a.input, ep_base + g_end);
      if ((d.lo & 255) != uint32_t(HostedProjection::ProjectedGather)) break;
      if (uint32_t(d.lo >> 32) != group_cycles_off) break;
      if (uint32_t(d.hi >> 32) != 0xffffffffu && ((d.lo >> 8) & 0xffffffu) != 0u) {
        ++g_count;
      }
      ++g_end;
    }

    if (threadIdx.x == 0) {
      uint32_t g = 0;
      uint32_t total_terms = 0;
      uint32_t min_start = 0xffffffffu;
      uint32_t max_end = 0u;
      uint32_t any_s0 = 0u;
      for (uint32_t e = ep; e < g_end; ++e) {
        const F128 d = load(a.input, ep_base + e);
        const uint32_t col = uint32_t(d.hi >> 32);
        const uint32_t tc = uint32_t((d.lo >> 8) & 0xffffffu);
        if (col == 0xffffffffu || tc == 0u) continue;
        const uint32_t toff = uint32_t(d.hi);
        const F128 src_desc = load(a.input, descriptors + 2 * col);
        const auto skind = static_cast<HostedProjection>(src_desc.lo & 255);
        const bool has_suf = a.trace.prefix < a.trace.cycles && rc_hosted_is_native_trace(skind);
        const bool is_s0_bit = skind == HostedProjection::Bit &&
                               uint32_t(src_desc.lo >> 32) < 256u &&
                               (src_desc.lo & kHostedLift) == 0u;
        s_g_src[g] = src_desc;
        s_g_alpha[g] = load(a.input, toff - 1);
        s_g_terms_off[g] = toff;
        s_g_terms_cnt[g] = tc;
        s_g_t0[g] = total_terms;
        s_g_flags[g] = (has_suf ? 1u : 0u) | (is_s0_bit ? 2u : 0u);
        if (has_suf) {
          s_g_suffix[g] = rc_hosted_project(a.trace, a.input, a.trace.fetched, src_desc,
                                            a.trace.prefix, mul, nibble);
        }
        if (is_s0_bit) any_s0 = 1u;
        for (uint32_t t = 0; t < tc; ++t) {
          const F128 w0 = load(a.input, toff + 2 * t);
          const uint32_t st = uint32_t(w0.lo);
          const uint32_t en = st + uint32_t(w0.lo >> 32);
          if (st < min_start) min_start = st;
          if (en > max_end) max_end = en;
        }
        total_terms += tc;
        ++g;
      }
      s_meta[0] = g;
      s_meta[1] = total_terms;
      s_meta[2] = min_start;
      s_meta[3] = max_end;
      s_meta[4] = any_s0;
    }
    __syncthreads();

    const uint32_t G = s_meta[0];
    const uint32_t total_terms = s_meta[1];
    const uint32_t min_start = s_meta[2];
    const uint32_t max_end = s_meta[3];
    const bool any_s0 = s_meta[4] != 0u;
    const bool cached_terms = total_terms <= kProjTermTile;
    if (cached_terms) {
      for (uint32_t g = 0; g < G; ++g) {
        const uint32_t tc = s_g_terms_cnt[g];
        const uint32_t toff = s_g_terms_off[g];
        const uint32_t base_t = s_g_t0[g];
        if (threadIdx.x < tc) {
          const F128 w0 = load(a.input, toff + 2 * threadIdx.x);
          const uint32_t st = uint32_t(w0.lo);
          s_start[base_t + threadIdx.x] = st;
          s_end[base_t + threadIdx.x] = st + uint32_t(w0.lo >> 32);
          s_folded[base_t + threadIdx.x] = uint32_t(w0.hi);
          s_eq[base_t + threadIdx.x] = uint32_t(w0.hi >> 32);
          s_coeff[base_t + threadIdx.x] = load(a.input, toff + 2 * threadIdx.x + 1);
        }
      }
      __syncthreads();
    }

    const auto* cycles_ptr = reinterpret_cast<const uint32_t*>(a.input) + 4ull * group_cycles_off;
    for (uint64_t r_base = uint64_t(min_start) + warp_id * 32ull; r_base < max_end;
         r_base += total_warps * 32ull) {
      const uint64_t r = r_base + lane;
      const bool active = r < max_end;
      const uint32_t cycle = active ? cycles_ptr[r] : 0u;
      s_cyc[warp][lane] = cycle;
      const F128 eq_r = width == 1u ? F128{1, 0} : equality[cycle & (width - 1u)];
      bool any_nz = false;
      for (uint32_t g = 0; g < G; ++g) {
        F128 w = {0, 0};
        if (active) {
          if (cached_terms) {
            const uint32_t t0 = s_g_t0[g];
            const uint32_t t1 = t0 + s_g_terms_cnt[g];
            for (uint32_t t = t0; t < t1; ++t) {
              if (r >= s_start[t] && r < s_end[t]) {
                w = f128_add(w, rc_projected_term_weight(a.input, s_folded[t], s_eq[t], s_coeff[t],
                                                         uint32_t(r) - s_start[t], mul));
              }
            }
          } else {
            const uint32_t toff = s_g_terms_off[g];
            const uint32_t tc = s_g_terms_cnt[g];
            for (uint32_t t = 0; t < tc; ++t) {
              const F128 w0 = load(a.input, toff + 2 * t);
              const uint32_t st = uint32_t(w0.lo);
              const uint32_t ln = uint32_t(w0.lo >> 32);
              if (r >= st && r < st + ln) {
                const F128 cf = load(a.input, toff + 2 * t + 1);
                w = f128_add(w, rc_projected_term_weight(a.input, uint32_t(w0.hi),
                                                         uint32_t(w0.hi >> 32), cf,
                                                         uint32_t(r) - st, mul));
              }
            }
          }
          if (!is_zero(w)) {
            w = mul(w, s_g_alpha[g]);
            if (width > 1u) w = mul(w, eq_r);
            any_nz = true;
          }
        }
        s_w[warp][g][lane] = w;
      }
      const unsigned nz_mask = __ballot_sync(0xffffffffu, active && any_nz);
      if (nz_mask == 0u) continue;
      __syncwarp();

      for (uint32_t pass = 0; pass < width; ++pass) {
        const uint32_t slot = pass * recs_per_pass + sub_id;
        const bool slot_need = ((nz_mask >> slot) & 1u) != 0u;
        if (__all_sync(0xffffffffu, !slot_need)) continue;
        const uint32_t cyc = s_cyc[warp][slot];
        const uint64_t first_cycle = (uint64_t(cyc) >> pair_log) << pair_log;
        const bool hi_half = ((cyc >> bound) & 1u) != 0u;

        if (any_s0) {
          bool s0_need = false;
          if (slot_need) {
            for (uint32_t g = 0; g < G; ++g) {
              if ((s_g_flags[g] & 2u) != 0u && !is_zero(s_w[warp][g][slot])) {
                s0_need = true;
                break;
              }
            }
          }
          if (__any_sync(0xffffffffu, s0_need)) {
            uint64_t r0_lo = 0, r1_lo = 0, r2_lo = 0, r3_lo = 0;
            uint64_t r0_hi = 0, r1_hi = 0, r2_hi = 0, r3_hi = 0;
            if (s0_need) {
              const uint64_t c_lo = rc_hosted_clamp(a.trace, first_cycle + k);
              const uint64_t c_hi = rc_hosted_clamp(a.trace, first_cycle + width + k);
              const uint64_t* plo = reinterpret_cast<const uint64_t*>(a.trace.rows) + c_lo * 4ull;
              const uint64_t* phi = reinterpret_cast<const uint64_t*>(a.trace.rows) + c_hi * 4ull;
              const ulonglong2 q01 = rc_hosted_ld_u64x2_cs(plo);
              const ulonglong2 q23 = rc_hosted_ld_u64x2_cs(plo + 2);
              r0_lo = q01.x; r1_lo = q01.y; r2_lo = q23.x; r3_lo = q23.y;
              const ulonglong2 h01 = rc_hosted_ld_u64x2_cs(phi);
              const ulonglong2 h23 = rc_hosted_ld_u64x2_cs(phi + 2);
              r0_hi = h01.x; r1_hi = h01.y; r2_hi = h23.x; r3_hi = h23.y;
            }
            for (uint32_t g = 0; g < G; ++g) {
              if ((s_g_flags[g] & 2u) == 0u) continue;
              const F128 ew = s_w[warp][g][slot];
              const bool g_need = slot_need && !is_zero(ew);
              if (__all_sync(0xffffffffu, !g_need)) continue;
              F128 sl = {0, 0}, sh = {0, 0};
              if (g_need) {
                const uint32_t col = uint32_t(s_g_src[g].lo >> 32);
                const uint32_t wi = col >> 6;
                const uint32_t bi = col & 63u;
                const uint64_t w_lo = (wi == 0u) ? r0_lo : ((wi == 1u) ? r1_lo : ((wi == 2u) ? r2_lo : r3_lo));
                const uint64_t w_hi = (wi == 0u) ? r0_hi : ((wi == 1u) ? r1_hi : ((wi == 2u) ? r2_hi : r3_hi));
                if ((w_lo >> bi) & 1ull) sl = eq_k;
                if ((w_hi >> bi) & 1ull) sh = eq_k;
              }
              rc_hosted_subwarp_reduce(sl, sh, width);
              if (g_need && k == 0u) {
                const F128 slope = f128_add(sl, sh);
                if (hi_half) sums[1] = f128_add(sums[1], mul(sh, ew));
                else sums[0] = f128_add(sums[0], mul(sl, ew));
                sums[2] = f128_add(sums[2], mul(slope, ew));
              }
            }
          }
        }

        for (uint32_t g = 0; g < G; ++g) {
          if ((s_g_flags[g] & 2u) != 0u) continue;
          const F128 ew = s_w[warp][g][slot];
          const bool g_need = slot_need && !is_zero(ew);
          if (__all_sync(0xffffffffu, !g_need)) continue;
          F128 sl = {0, 0}, sh = {0, 0};
          const bool has_suf = (s_g_flags[g] & 1u) != 0u;
          if (has_suf && __all_sync(0xffffffffu, !g_need || first_cycle >= a.trace.prefix)) {
            sl = sh = g_need ? s_g_suffix[g] : F128{0, 0};
          } else {
            rc_hosted_project_pair_warp<false>(a.trace, a.input, a.trace.fetched, s_g_src[g],
                                               first_cycle, width, equality, eq_k, g_need, sl, sh,
                                               mul, nibble);
          }
          if (g_need && k == 0u) {
            const F128 slope = f128_add(sl, sh);
            if (hi_half) sums[1] = f128_add(sums[1], mul(sh, ew));
            else sums[0] = f128_add(sums[0], mul(sl, ew));
            sums[2] = f128_add(sums[2], mul(slope, ew));
          }
        }
      }
    }
    __syncthreads();
    ep = g_end;
  }

  rc_hosted_store_block_partials(a.work, sums, true);
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_hosted_projected_sparse_kernel(const __grid_constant__ RcHostedRound a, F128Mul mul) {
  const uint64_t descriptors = load(a.input, 0).lo;
  bool any = false;
  for (uint32_t col = 0; col < a.columns; ++col) {
    const F128 wt_desc = load(a.input, descriptors + 2 * col + 1);
    if ((wt_desc.lo & 255) == uint32_t(HostedProjection::Projected) && (wt_desc.lo >> 32) != 0) {
      any = true;
      break;
    }
  }
  if (!any) return;

  __shared__ F128 equality[16];
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_src_suffix;

  const uint32_t bound = a.bound;
  const uint32_t width = 1u << bound;
  const uint32_t pair_log = bound + 1u;
  rc_hosted_equality_fill(a.draws, bound, width, equality, mul);
  const F128* nibble = rc_hosted_stage_nibble(a.trace, a.input, s_nibble);
  __syncthreads();

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k = lane & (width - 1u);
  const uint32_t sub_leader = lane & ~(width - 1u);
  const uint32_t recs_per_warp = 32u >> bound;
  const uint64_t warp_id = uint64_t(blockIdx.x) * kRcWarps + (threadIdx.x >> 5);
  const uint64_t total_warps = uint64_t(gridDim.x) * kRcWarps;
  const F128 eq_k = equality[k];
  F128 sums[3] = {};

  for (uint32_t col = 0; col < a.columns; ++col) {
    const F128 wt_desc = load(a.input, descriptors + 2 * col + 1);
    if ((wt_desc.lo & 255) != uint32_t(HostedProjection::Projected)) continue;
    const uint32_t sparse_count = uint32_t(wt_desc.lo >> 32);
    if (sparse_count == 0) continue;
    const uint64_t sparse_base = wt_desc.hi;
    const F128 src_desc = load(a.input, descriptors + 2 * col);
    const auto src_kind = static_cast<HostedProjection>(src_desc.lo & 255);
    const bool src_has_suffix =
        a.trace.prefix < a.trace.cycles && rc_hosted_is_native_trace(src_kind);
    if (src_has_suffix) {
      if (threadIdx.x == 0) {
        s_src_suffix = rc_hosted_project(a.trace, a.input, a.trace.fetched, src_desc,
                                         a.trace.prefix, mul, nibble);
      }
      __syncthreads();
    }
    for (uint32_t s = 0; s < sparse_count; ++s) {
      const F128 s_desc = load(a.input, sparse_base + s);
      const auto s_kind = static_cast<HostedProjection>(s_desc.lo & 255);
      const bool weighted = s_kind == HostedProjection::Weighted;
      if (!weighted && s_kind != HostedProjection::DenseWeight) continue;
      const uint64_t limit = weighted ? uint64_t(uint32_t(s_desc.lo >> 32)) : a.trace.cycles;
      for (uint64_t i_base = warp_id * recs_per_warp; i_base < limit;
           i_base += total_warps * recs_per_warp) {
        const uint64_t i = i_base + (lane >> bound);
        const bool active = i < limit;
        F128 w = {0, 0};
        uint32_t cycle = 0;
        if (active && k == 0) {
          w = weighted ? rc_hosted_weight<false>(a.input, s_desc, uint32_t(i), mul)
                       : load(a.input, s_desc.hi + i);
          if (!is_zero(w)) {
            cycle = weighted ? rc_hosted_index(a.input, s_desc, uint32_t(i)) : uint32_t(i);
          }
        }
        const bool need = __shfl_sync(0xffffffffu, active && !is_zero(w), int(sub_leader));
        if (__all_sync(0xffffffffu, !need)) continue;
        cycle = __shfl_sync(0xffffffffu, cycle, int(sub_leader));
        const uint64_t first_cycle = (uint64_t(cycle) >> pair_log) << pair_log;
        F128 sl, sh;
        if (src_has_suffix && __all_sync(0xffffffffu, !need || first_cycle >= a.trace.prefix)) {
          sl = sh = need ? s_src_suffix : F128{0, 0};
        } else {
          rc_hosted_project_pair_warp<false>(a.trace, a.input, a.trace.fetched, src_desc,
                                             first_cycle, width, equality, eq_k, need, sl, sh, mul,
                                             nibble);
        }
        if (need && k == 0) {
          const F128 eq_w = width == 1 ? w : mul(equality[cycle & (width - 1u)], w);
          const bool hi_half = ((cycle >> bound) & 1u) != 0;
          const F128 slope = f128_add(sl, sh);
          if (hi_half) sums[1] = f128_add(sums[1], mul(sh, eq_w));
          else sums[0] = f128_add(sums[0], mul(sl, eq_w));
          sums[2] = f128_add(sums[2], mul(slope, eq_w));
        }
      }
    }
    if (src_has_suffix) __syncthreads();
  }

  rc_hosted_store_block_partials(a.work, sums, true);
}

__global__ void rc_hosted_combine_kernel(RcHostedRound a, F128Mul mul) {
  const uint32_t term = threadIdx.x;
  F128 sums[3] = {};
  for (uint32_t block = term; block < a.blocks; block += kRcThreads) {
    for (uint32_t t = 0; t < 3; ++t) sums[t] = f128_add(sums[t], load(a.work, 3 * block + t));
  }
  rc_block_reduce<3>(sums);
  if (term == 0) {
    for (uint32_t t = 0; t < 3; ++t) store(a.work, t, sums[t]);
    const F128 coefficient = load(a.coefficient, 0);
    store(a.out, 0, f128_add(load(a.out, 0), mul(coefficient, sums[0])));
    store(a.out, a.degree, f128_add(load(a.out, a.degree), mul(coefficient, sums[1])));
    store(a.out, 1, f128_add(load(a.out, 1), mul(coefficient, sums[2])));
  }
}

// ---------------------------------------------------------------------------
// 2. Unified CycleGroup: Scatter (R3 heavy-M & R4), Bind, R3/R4 Eval,
//    Spill-Free R5 Materialize, Coalesced R6..R25 Fold, Pre-Terminal Finalize
// ---------------------------------------------------------------------------

__device__ __forceinline__ void rc_cg_scatter_cell(uint64_t w_bank, uint64_t stride, uint32_t dst,
                                                   uint32_t cycle, F128 w, const F128* equality,
                                                   uint32_t bound, uint32_t width, F128Mul mul) {
  const F128 eq_w = width == 1u ? w : mul(equality[cycle & (width - 1u)], w);
  if (is_zero(eq_w)) return;
  const uint64_t entry = uint64_t(cycle) >> bound;
  rc_atomic_xor_f128(reinterpret_cast<F128*>(w_bank) + uint64_t(dst) * stride + entry, eq_w);
}

template <bool Carryless>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_scatter_kernel(const __grid_constant__ RcCgScatterArgs a, F128Mul mul) {
  __shared__ F128 equality[1 << kHostedDecoded];
  __shared__ uint32_t s_start[kProjTermTile];
  __shared__ uint32_t s_end[kProjTermTile];
  __shared__ uint32_t s_folded[kProjTermTile];
  __shared__ uint32_t s_eq[kProjTermTile];
  __shared__ F128 s_coeff[kProjTermTile];
  __shared__ F128 s_g_scale[kMaxFusedGathers];
  __shared__ uint32_t s_g_dst[kMaxFusedGathers];
  __shared__ uint32_t s_g_terms_off[kMaxFusedGathers];
  __shared__ uint32_t s_g_terms_cnt[kMaxFusedGathers];
  __shared__ uint32_t s_g_t0[kMaxFusedGathers];
  __shared__ uint32_t s_meta[4];  // G, total_terms, min_start, max_end

  const uint32_t width = 1u << a.bound;
  rc_hosted_equality_fill(a.draws, a.bound, width, equality, mul);
  __syncthreads();

  const F128 beta = load(a.coefficient, 0);
  if (is_zero(beta)) return;

  const auto* col_map = reinterpret_cast<const uint32_t*>(a.col_map);
  const uint64_t descriptors = load(a.input, 0).lo;
  const uint64_t ep_base = load(a.input, 1).lo;
  const uint32_t wire_fields = uint32_t(load(a.input, 2).lo);
  const uint64_t tid = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x;
  const uint64_t gstride = uint64_t(gridDim.x) * kRcThreads;

  // ProjectedGather scatter (mode 0 = all, mode 1 = Projected only; skipped in mode 2).
  if (a.mode != 2u && a.relation == uint32_t(HostedRelation::Projected)) {
    uint32_t ep = 0;
    while (ep < wire_fields) {
      const F128 desc0 = load(a.input, ep_base + ep);
      if ((desc0.lo & 255) != uint32_t(HostedProjection::ProjectedGather) ||
          uint32_t(desc0.hi >> 32) == 0xffffffffu || ((desc0.lo >> 8) & 0xffffffu) == 0u) {
        ++ep;
        continue;
      }
      const uint32_t group_cycles_off = uint32_t(desc0.lo >> 32);
      uint32_t g_end = ep;
      uint32_t g_count = 0;
      while (g_end < wire_fields && g_count < kMaxFusedGathers) {
        const F128 d = load(a.input, ep_base + g_end);
        if ((d.lo & 255) != uint32_t(HostedProjection::ProjectedGather)) break;
        if (uint32_t(d.lo >> 32) != group_cycles_off) break;
        const uint32_t col = uint32_t(d.hi >> 32);
        if (col != 0xffffffffu && ((d.lo >> 8) & 0xffffffu) != 0u && col_map[col] != 0xffffffffu) {
          ++g_count;
        }
        ++g_end;
      }
      if (g_count == 0u) {
        ep = g_end;
        continue;
      }
      if (threadIdx.x == 0) {
        uint32_t g = 0, total_terms = 0, min_start = 0xffffffffu, max_end = 0u;
        for (uint32_t e = ep; e < g_end; ++e) {
          const F128 d = load(a.input, ep_base + e);
          const uint32_t col = uint32_t(d.hi >> 32);
          const uint32_t tc = uint32_t((d.lo >> 8) & 0xffffffu);
          if (col == 0xffffffffu || tc == 0u) continue;
          const uint32_t dst = col_map[col];
          if (dst == 0xffffffffu) continue;
          const uint32_t toff = uint32_t(d.hi);
          s_g_scale[g] = mul(beta, load(a.input, toff - 1));
          s_g_dst[g] = dst;
          s_g_terms_off[g] = toff;
          s_g_terms_cnt[g] = tc;
          s_g_t0[g] = total_terms;
          for (uint32_t t = 0; t < tc; ++t) {
            const F128 w0 = load(a.input, toff + 2 * t);
            const uint32_t st = uint32_t(w0.lo);
            const uint32_t en = st + uint32_t(w0.lo >> 32);
            if (st < min_start) min_start = st;
            if (en > max_end) max_end = en;
          }
          total_terms += tc;
          ++g;
        }
        s_meta[0] = g;
        s_meta[1] = total_terms;
        s_meta[2] = min_start;
        s_meta[3] = max_end;
      }
      __syncthreads();

      const uint32_t G = s_meta[0];
      const uint32_t total_terms = s_meta[1];
      const uint32_t min_start = s_meta[2];
      const uint32_t max_end = s_meta[3];
      const bool cached_terms = total_terms <= kProjTermTile;
      if (cached_terms) {
        for (uint32_t g = 0; g < G; ++g) {
          const uint32_t tc = s_g_terms_cnt[g];
          const uint32_t toff = s_g_terms_off[g];
          const uint32_t base_t = s_g_t0[g];
          if (threadIdx.x < tc) {
            const F128 w0 = load(a.input, toff + 2 * threadIdx.x);
            const uint32_t st = uint32_t(w0.lo);
            s_start[base_t + threadIdx.x] = st;
            s_end[base_t + threadIdx.x] = st + uint32_t(w0.lo >> 32);
            s_folded[base_t + threadIdx.x] = uint32_t(w0.hi);
            s_eq[base_t + threadIdx.x] = uint32_t(w0.hi >> 32);
            s_coeff[base_t + threadIdx.x] = load(a.input, toff + 2 * threadIdx.x + 1);
          }
        }
        __syncthreads();
      }

      const auto* cycles_ptr = reinterpret_cast<const uint32_t*>(a.input) + 4ull * group_cycles_off;
      for (uint64_t r = uint64_t(min_start) + tid; r < max_end; r += gstride) {
        const uint32_t cycle = cycles_ptr[r];
        const F128 eq_r = width == 1u ? F128{1, 0} : equality[cycle & (width - 1u)];
        const uint64_t entry = uint64_t(cycle) >> a.bound;
        for (uint32_t g = 0; g < G; ++g) {
          F128 w = {0, 0};
          if (cached_terms) {
            const uint32_t t0 = s_g_t0[g];
            const uint32_t t1 = t0 + s_g_terms_cnt[g];
            for (uint32_t t = t0; t < t1; ++t) {
              if (r >= s_start[t] && r < s_end[t]) {
                w = f128_add(w, rc_projected_term_weight(a.input, s_folded[t], s_eq[t], s_coeff[t],
                                                         uint32_t(r) - s_start[t], mul));
              }
            }
          } else {
            const uint32_t toff = s_g_terms_off[g];
            const uint32_t tc = s_g_terms_cnt[g];
            for (uint32_t t = 0; t < tc; ++t) {
              const F128 w0 = load(a.input, toff + 2 * t);
              const uint32_t st = uint32_t(w0.lo);
              const uint32_t ln = uint32_t(w0.lo >> 32);
              if (r >= st && r < st + ln) {
                const F128 cf = load(a.input, toff + 2 * t + 1);
                w = f128_add(w, rc_projected_term_weight(a.input, uint32_t(w0.hi),
                                                         uint32_t(w0.hi >> 32), cf,
                                                         uint32_t(r) - st, mul));
              }
            }
          }
          if (is_zero(w)) continue;
          const F128 val = mul(mul(w, s_g_scale[g]), eq_r);
          if (!is_zero(val)) {
            rc_atomic_xor_f128(
                reinterpret_cast<F128*>(a.w_bank) + uint64_t(s_g_dst[g]) * a.stride + entry, val);
          }
        }
      }
      __syncthreads();
      ep = g_end;
    }
  }

  for (uint32_t col = 0; col < a.columns; ++col) {
    const uint32_t dst = col_map[col];
    if (dst == 0xffffffffu) continue;
    const F128 wt_desc = load(a.input, descriptors + 2 * col + 1);
    const auto wt_kind = static_cast<HostedProjection>(wt_desc.lo & 255);
    if (wt_kind == HostedProjection::Zero) continue;
    if (wt_kind == HostedProjection::Projected) {
      if (a.mode == 2u) continue;
      const uint32_t sparse_count = uint32_t(wt_desc.lo >> 32);
      const uint64_t sparse_base = wt_desc.hi;
      for (uint32_t s = 0; s < sparse_count; ++s) {
        const F128 s_desc = load(a.input, sparse_base + s);
        const auto s_kind = static_cast<HostedProjection>(s_desc.lo & 255);
        if (s_kind == HostedProjection::Weighted) {
          const uint32_t count = uint32_t(s_desc.lo >> 32);
          for (uint64_t i = tid; i < count; i += gstride) {
            const F128 w = rc_hosted_weight<false>(a.input, s_desc, uint32_t(i), mul);
            if (!is_zero(w)) {
              rc_cg_scatter_cell(a.w_bank, a.stride, dst,
                                 rc_hosted_index(a.input, s_desc, uint32_t(i)), mul(w, beta),
                                 equality, a.bound, width, mul);
            }
          }
        } else if (s_kind == HostedProjection::DenseWeight) {
          for (uint64_t c = tid; c < a.cycles; c += gstride) {
            const F128 w = load(a.input, s_desc.hi + c);
            if (!is_zero(w)) {
              rc_cg_scatter_cell(a.w_bank, a.stride, dst, uint32_t(c), mul(w, beta), equality,
                                 a.bound, width, mul);
            }
          }
        }
      }
      continue;
    }
    if (a.mode == 1u) continue;
    if (wt_kind == HostedProjection::Weighted) {
      const uint32_t count = uint32_t(wt_desc.lo >> 32);
      for (uint64_t i = tid; i < count; i += gstride) {
        const F128 w = rc_hosted_weight<Carryless>(a.input, wt_desc, uint32_t(i), mul);
        if (!is_zero(w)) {
          rc_cg_scatter_cell(a.w_bank, a.stride, dst,
                             rc_hosted_index(a.input, wt_desc, uint32_t(i)), mul(w, beta), equality,
                             a.bound, width, mul);
        }
      }
    } else if (wt_kind == HostedProjection::DenseWeight) {
      for (uint64_t c = tid; c < a.cycles; c += gstride) {
        const F128 w = load(a.input, wt_desc.hi + c);
        if (!is_zero(w)) {
          rc_cg_scatter_cell(a.w_bank, a.stride, dst, uint32_t(c), mul(w, beta), equality, a.bound,
                             width, mul);
        }
      }
    } else if (wt_kind == HostedProjection::UnitWeights) {
      const uint32_t count = uint32_t(wt_desc.lo >> 32);
      for (uint64_t i = tid; i < count; i += gstride) {
        rc_cg_scatter_cell(a.w_bank, a.stride, dst, rc_hosted_index(a.input, wt_desc, uint32_t(i)),
                           beta, equality, a.bound, width, mul);
      }
    } else if (wt_kind == HostedProjection::ConstOne) {
      const F128 val = mul(rc_hosted_embed(a.input, wt_desc, 1), beta);
      for (uint64_t e = tid; e < a.stride; e += gstride) {
        rc_atomic_xor_f128(reinterpret_cast<F128*>(a.w_bank) + uint64_t(dst) * a.stride + e, val);
      }
    } else if (wt_kind == HostedProjection::CoverageMask || wt_kind == HostedProjection::SplitEq) {
      const uint32_t param = uint32_t(wt_desc.lo >> 32);
      for (uint64_t c = tid; c < a.cycles; c += gstride) {
        F128 w = {0, 0};
        if (wt_kind == HostedProjection::CoverageMask) {
          const F128 packed = load(a.input, wt_desc.hi + (c >> 4));
          const uint64_t half = (c & 8) ? packed.hi : packed.lo;
          if ((half >> (8 * (c & 7) + param)) & 1) w = beta;
        } else {
          const uint64_t split = uint64_t(1) << param;
          w = mul(beta, mul(load(a.input, wt_desc.hi + (c & (split - 1))),
                            load(a.input, wt_desc.hi + split + (c >> param))));
        }
        if (!is_zero(w)) {
          rc_cg_scatter_cell(a.w_bank, a.stride, dst, uint32_t(c), w, equality, a.bound, width,
                             mul);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_bind_kernel(const __grid_constant__ RcCgBindArgs a, F128Mul mul) {
  const uint64_t tid = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x;
  const uint64_t gstride = uint64_t(gridDim.x) * kRcThreads;
  if (a.mode == 1u) {
    const auto* smap = reinterpret_cast<const uint32_t*>(a.slot_map);
    for (uint32_t u = 0; u < a.num_slots; ++u) {
      int found = -1;
      for (uint32_t k = 0; k < a.extra_count; ++k) {
        if (smap[k] == u) {
          found = int(k);
          break;
        }
      }
      const uint64_t dst_base = uint64_t(u) * a.dst_stride;
      if (found >= 0) {
        const uint64_t src_base = uint64_t(found) * a.src_stride;
        for (uint64_t j = tid; j < a.dst_stride; j += gstride) {
          rc_st_f128(a.dst, dst_base + j, rc_ld_f128_cs(a.src, src_base + j));
        }
      } else {
        for (uint64_t j = tid; j < a.dst_stride; j += gstride) {
          rc_st_f128(a.dst, dst_base + j, F128{0, 0});
        }
      }
    }
    return;
  }
  const F128 r = load(a.challenge, 0);
  const bool swizzle = a.mode == 2u;
  for (uint32_t u = 0; u < a.num_slots; ++u) {
    const uint64_t src_base = uint64_t(u) * a.src_stride;
    const uint64_t dst_base = uint64_t(u) * a.dst_stride;
    for (uint64_t j = tid; j < a.dst_stride; j += gstride) {
      const F128 w0 = rc_ld_f128_cs(a.src, src_base + 2 * j);
      const F128 w1 = rc_ld_f128_cs(a.src, src_base + 2 * j + 1);
      const F128 v = (w0.lo == w1.lo && w0.hi == w1.hi) ? w0 : rc_bind(w0, w1, r, mul);
      const uint64_t dst_idx = swizzle ? rc_bank_index(j, a.dst_stride) : j;
      rc_st_f128(a.dst, dst_base + dst_idx, v);
    }
  }
}

// Unified R3 (Bound=3, heavy M) and R4 (Bound=4, all hosted + Bigint) evaluator.
// Skips zero-weight pairs and reads `rows` sheet 0 and `index` at most once per active pair.
template <uint32_t Bound>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_eval_w_kernel(const __grid_constant__ RcCgRoundArgs a, F128Mul mul) {
  constexpr uint32_t kWidth = 1u << Bound;
  constexpr uint32_t kPairLog = Bound + 1u;
  constexpr uint32_t kPairsPerWarp = 32u >> Bound;

  __shared__ F128 equality[kWidth];
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_desc[kCgMaxSlots];
  __shared__ uint64_t s_owner_in[kCgMaxSlots];
  __shared__ uint64_t s_owner_fe[kCgMaxSlots];
  __shared__ F128 s_suffix[kCgMaxSlots];
  __shared__ uint32_t s_slot_class[kCgMaxSlots];  // 0=other, 1=s0_bit, 2=s0_saddr, 3=idx_fetched/scode, 4=word
  __shared__ uint32_t s_saddr_spec[kCgMaxSaddrSpec];
  __shared__ uint32_t s_flags[3];  // any_s0, any_idx, saddr_slot

  rc_hosted_equality_fill(a.draws, Bound, kWidth, equality, mul);
  const F128* nibble = rc_hosted_stage_nibble(a.trace, 0, s_nibble);
  if (nibble == nullptr) {
    for (uint32_t u = 0; u < a.num_slots && nibble == nullptr; ++u) {
      const uint64_t own_in = load(a.slots_meta, 2 * u + 1).lo;
      if (own_in != 0ull) nibble = rc_hosted_stage_nibble(a.trace, own_in, s_nibble);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    uint32_t any_s0 = 0u, any_idx = 0u, saddr_slot = 0xffffffffu;
    const auto* filter =
        a.slot_filter != 0 ? reinterpret_cast<const uint32_t*>(a.slot_filter) : nullptr;
    for (uint32_t s = 0; s < a.num_slots; ++s) {
      const uint32_t u = filter ? filter[s] : s;
      const F128 desc = load(a.slots_meta, 2 * u);
      const F128 owner = load(a.slots_meta, 2 * u + 1);
      s_desc[s] = desc;
      s_owner_in[s] = owner.lo;
      s_owner_fe[s] = owner.hi;
      const auto kind = static_cast<HostedProjection>(desc.lo & 255);
      if (a.trace.prefix < a.trace.cycles && rc_hosted_is_native_trace(kind)) {
        s_suffix[s] = rc_hosted_project(a.trace, owner.lo, owner.hi, desc, a.trace.prefix, mul, nibble);
      } else {
        s_suffix[s] = {0, 0};
      }
      uint32_t cls = 0u;
      if (kind == HostedProjection::Bit && uint32_t(desc.lo >> 32) < 256u &&
          (desc.lo & kHostedLift) == 0u) {
        cls = 1u;
        any_s0 = 1u;
      } else if (kind == HostedProjection::StraddleAddress && saddr_slot == 0xffffffffu) {
        const auto* sp = reinterpret_cast<const uint32_t*>(owner.lo + 16 * desc.hi);
        const uint32_t cnt = sp[1];
        bool ok = cnt <= (kCgMaxSaddrSpec - 2u);
        if (ok) {
          const uint32_t c0 = sp[0];
          if ((c0 & 0xffffu) + ((1u << (c0 >> 16)) - 1u) > 256u) ok = false;
          for (uint32_t i = 0; i < cnt && ok; ++i) {
            const uint32_t ci = sp[2 + i];
            if ((ci & 0xffffu) + ((1u << (ci >> 16)) - 1u) > 256u) ok = false;
          }
        }
        if (ok) {
          s_saddr_spec[0] = sp[0];
          s_saddr_spec[1] = cnt;
          for (uint32_t i = 0; i < cnt; ++i) s_saddr_spec[2 + i] = sp[2 + i];
          cls = 2u;
          any_s0 = 1u;
          saddr_slot = s;
        }
      } else if (kind == HostedProjection::Fetched || kind == HostedProjection::StraddleCode) {
        cls = 3u;
        any_idx = 1u;
      } else if (kind == HostedProjection::Word) {
        cls = 4u;
      }
      s_slot_class[s] = cls;
    }
    s_flags[0] = any_s0;
    s_flags[1] = any_idx;
    s_flags[2] = saddr_slot;
  }
  __syncthreads();

  const bool any_s0 = s_flags[0] != 0u;
  const bool any_idx = s_flags[1] != 0u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k = lane & (kWidth - 1u);
  const uint32_t sub_id = lane >> Bound;
  const uint32_t sub_leader = lane & ~(kWidth - 1u);
  const uint64_t warp_id = uint64_t(blockIdx.x) * kRcWarps + (threadIdx.x >> 5);
  const uint64_t total_warps = uint64_t(gridDim.x) * kRcWarps;
  const F128 eq_k = equality[k];
  F128 sums[3] = {};

  for (uint64_t p_base = warp_id * kPairsPerWarp; p_base < a.pairs;
       p_base += total_warps * kPairsPerWarp) {
    const uint64_t p = p_base + sub_id;
    const bool active = p < a.pairs;
    const uint64_t first = p << kPairLog;

    uint64_t active_mask = 0ull;
    uint32_t s0_need_any = 0u;
    uint32_t idx_need_any = 0u;
    uint32_t other_need_any = 0u;
    if (active && k == 0u) {
      for (uint32_t s = 0; s < a.num_slots; ++s) {
        const uint64_t wbase = uint64_t(s) * a.read_stride + 2 * p;
        const F128 wl = load(a.read_w, wbase);
        const F128 wh = load(a.read_w, wbase + 1);
        if (!is_zero(wl) || !is_zero(wh)) {
          active_mask |= (1ull << s);
          const uint32_t cls = s_slot_class[s];
          if (cls == 1u || cls == 2u) s0_need_any = 1u;
          else if (cls == 3u) idx_need_any = 1u;
          else other_need_any = 1u;
        }
      }
    }
    const uint32_t m_lo = __shfl_sync(0xffffffffu, uint32_t(active_mask), int(sub_leader));
    const uint32_t m_hi = __shfl_sync(0xffffffffu, uint32_t(active_mask >> 32), int(sub_leader));
    active_mask = uint64_t(m_lo) | (uint64_t(m_hi) << 32);
    s0_need_any = __shfl_sync(0xffffffffu, s0_need_any, int(sub_leader));
    idx_need_any = __shfl_sync(0xffffffffu, idx_need_any, int(sub_leader));
    other_need_any = __shfl_sync(0xffffffffu, other_need_any, int(sub_leader));
    if (__all_sync(0xffffffffu, active_mask == 0ull)) continue;

    // Sheet-0 fused pass (rows read once into scalar registers r0..r3).
    if (any_s0 && __any_sync(0xffffffffu, s0_need_any != 0u)) {
      uint64_t r0_lo = 0, r1_lo = 0, r2_lo = 0, r3_lo = 0;
      uint64_t r0_hi = 0, r1_hi = 0, r2_hi = 0, r3_hi = 0;
      const bool in_prefix = first < a.trace.prefix;
      if (s0_need_any != 0u && in_prefix) {
        const uint64_t c_lo = rc_hosted_clamp(a.trace, first + k);
        const uint64_t c_hi = rc_hosted_clamp(a.trace, first + kWidth + k);
        const uint64_t* plo = reinterpret_cast<const uint64_t*>(a.trace.rows) + c_lo * 4ull;
        const uint64_t* phi = reinterpret_cast<const uint64_t*>(a.trace.rows) + c_hi * 4ull;
        const ulonglong2 q01 = rc_hosted_ld_u64x2_cs(plo);
        const ulonglong2 q23 = rc_hosted_ld_u64x2_cs(plo + 2);
        r0_lo = q01.x; r1_lo = q01.y; r2_lo = q23.x; r3_lo = q23.y;
        const ulonglong2 h01 = rc_hosted_ld_u64x2_cs(phi);
        const ulonglong2 h23 = rc_hosted_ld_u64x2_cs(phi + 2);
        r0_hi = h01.x; r1_hi = h01.y; r2_hi = h23.x; r3_hi = h23.y;
      }
      for (uint32_t s = 0; s < a.num_slots; ++s) {
        const uint32_t cls = s_slot_class[s];
        if (cls != 1u && cls != 2u) continue;
        const bool need = ((active_mask >> s) & 1ull) != 0ull;
        if (__all_sync(0xffffffffu, !need)) continue;
        F128 sl = {0, 0}, sh = {0, 0};
        if (need) {
          if (!in_prefix) {
            if (k == 0u) sl = sh = s_suffix[s];
          } else if (cls == 1u) {
            const uint32_t col = uint32_t(s_desc[s].lo >> 32);
            const uint32_t wi = col >> 6;
            const uint32_t bi = col & 63u;
            const uint64_t w_lo = (wi == 0u) ? r0_lo : ((wi == 1u) ? r1_lo : ((wi == 2u) ? r2_lo : r3_lo));
            const uint64_t w_hi = (wi == 0u) ? r0_hi : ((wi == 1u) ? r1_hi : ((wi == 2u) ? r2_hi : r3_hi));
            if ((w_lo >> bi) & 1ull) sl = eq_k;
            if ((w_hi >> bi) & 1ull) sh = eq_k;
          } else {
            auto eval_saddr = [&](uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3) {
              const uint32_t p0 = s_saddr_spec[0];
              const uint64_t pos = rc_hosted_decode_pos_bits(
                  rc_hosted_stored_s0(r0, r1, r2, r3, p0 & 0xffffu, (1u << (p0 >> 16)) - 1u));
              const uint32_t cnt = s_saddr_spec[1];
              uint64_t idx = 0ull;
              uint32_t shf = 0u;
              for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t ci = s_saddr_spec[2 + i];
                idx |= rc_hosted_decode_pos_bits(
                           rc_hosted_stored_s0(r0, r1, r2, r3, ci & 0xffffu, (1u << (ci >> 16)) - 1u))
                       << shf;
                shf += ci >> 16;
              }
              return (idx << 3) ^ (pos & 7ull);
            };
            const uint64_t wlo = eval_saddr(r0_lo, r1_lo, r2_lo, r3_lo);
            const uint64_t whi = eval_saddr(r0_hi, r1_hi, r2_hi, r3_hi);
            if (wlo != 0ull) sl = mul(eq_k, rc_hosted_embed(s_owner_in[s], s_desc[s], wlo, nibble));
            if (whi != 0ull) sh = mul(eq_k, rc_hosted_embed(s_owner_in[s], s_desc[s], whi, nibble));
          }
        }
        rc_hosted_subwarp_reduce(sl, sh, kWidth);
        if (need && k == 0u) {
          const uint64_t wbase = uint64_t(s) * a.read_stride + 2 * p;
          rc_hosted_accumulate(sums, sl, sh, load(a.read_w, wbase), load(a.read_w, wbase + 1), mul);
        }
      }
    }

    // Index-based fused pass (Fetched + StraddleCode: index read once per active pair).
    if (any_idx && __any_sync(0xffffffffu, idx_need_any != 0u)) {
      uint32_t row_lo = 0u, row_hi = 0u;
      const bool in_prefix = first < a.trace.prefix;
      if (idx_need_any != 0u && in_prefix) {
        const auto* iptr = reinterpret_cast<const uint32_t*>(a.trace.index);
        row_lo = rc_hosted_ld_u32_cs(iptr + rc_hosted_clamp(a.trace, first + k));
        row_hi = rc_hosted_ld_u32_cs(iptr + rc_hosted_clamp(a.trace, first + kWidth + k));
      }
      for (uint32_t s = 0; s < a.num_slots; ++s) {
        if (s_slot_class[s] != 3u) continue;
        const bool need = ((active_mask >> s) & 1ull) != 0ull;
        if (__all_sync(0xffffffffu, !need)) continue;
        F128 sl = {0, 0}, sh = {0, 0};
        if (need) {
          if (!in_prefix) {
            if (k == 0u) sl = sh = s_suffix[s];
          } else {
            const F128 desc = s_desc[s];
            const auto kind = static_cast<HostedProjection>(desc.lo & 255);
            const uint32_t param = uint32_t(desc.lo >> 32);
            const uint64_t rcnt = a.trace.image != 0 ? a.trace.row_count : load(s_owner_in[s], 2).hi;
            auto eval_row = [&](uint32_t row) -> F128 {
              if (row >= rcnt) return F128{0, 0};
              if (kind == HostedProjection::StraddleCode) {
                const uint64_t w =
                    reinterpret_cast<const uint8_t*>(s_owner_in[s] + 16 * desc.hi)[row];
                return rc_hosted_embed(s_owner_in[s], desc, w, nibble);
              }
              if (a.trace.image != 0 && param == 0 && (desc.lo & kHostedLift) != 0) {
                return rc_hosted_ld_f128_nc(
                    a.trace.image, a.trace.image_endpoints + 1ull + uint64_t(row) * kEndpointRowStride);
              }
              if (a.trace.image != 0 && param == 2) {
                const uint64_t ep =
                    a.trace.image_endpoints + 1ull + uint64_t(row) * kEndpointRowStride;
                return ((rc_hosted_ld_f128_nc(a.trace.image, ep + 4).hi >> 1) & 1ull)
                    ? F128{1, 0}
                    : F128{0, 0};
              }
              const uint64_t fptr = s_owner_fe[s] != 0 ? s_owner_fe[s] : a.trace.fetched;
              const F128 src = load(fptr, row);
              const uint64_t w = param == 0 ? src.lo : ((src.hi >> (param - 1)) & 1ull);
              return rc_hosted_embed(s_owner_in[s], desc, w, nibble);
            };
            const bool emb = (desc.lo & kHostedEmbed) != 0;
            const F128 vl = eval_row(row_lo);
            const F128 vh = eval_row(row_hi);
            if (emb) {
              if (vl.lo) sl = eq_k;
              if (vh.lo) sh = eq_k;
            } else {
              if (!is_zero(vl)) sl = mul(eq_k, vl);
              if (!is_zero(vh)) sh = mul(eq_k, vh);
            }
          }
        }
        rc_hosted_subwarp_reduce(sl, sh, kWidth);
        if (need && k == 0u) {
          const uint64_t wbase = uint64_t(s) * a.read_stride + 2 * p;
          rc_hosted_accumulate(sums, sl, sh, load(a.read_w, wbase), load(a.read_w, wbase + 1), mul);
        }
      }
    }

    // Word + general slots.
    if (__any_sync(0xffffffffu, other_need_any != 0u)) {
      for (uint32_t s = 0; s < a.num_slots; ++s) {
        const uint32_t cls = s_slot_class[s];
        if (cls == 1u || cls == 2u || cls == 3u) continue;
        const bool need = ((active_mask >> s) & 1ull) != 0ull;
        if (__all_sync(0xffffffffu, !need)) continue;
        const F128 desc = s_desc[s];
        const auto kind = static_cast<HostedProjection>(desc.lo & 255);
        const bool has_suf = a.trace.prefix < a.trace.cycles && rc_hosted_is_native_trace(kind);
        F128 sl = {0, 0}, sh = {0, 0};
        if (has_suf && __all_sync(0xffffffffu, !need || first >= a.trace.prefix)) {
          sl = sh = need ? s_suffix[s] : F128{0, 0};
        } else if (cls == 4u) {
          const uint32_t word_idx = uint32_t(desc.lo >> 32);
          const auto* wptr = reinterpret_cast<const uint64_t*>(a.trace.words[word_idx]);
          const uint64_t wlo = need ? rc_hosted_ld_u64_cs(wptr + rc_hosted_clamp(a.trace, first + k)) : 0ull;
          const uint64_t whi = need ? rc_hosted_ld_u64_cs(wptr + rc_hosted_clamp(a.trace, first + kWidth + k)) : 0ull;
          const uint64_t ref_lo = __shfl_sync(0xffffffffu, wlo, int(sub_leader));
          const uint64_t ref_hi = __shfl_sync(0xffffffffu, whi, int(sub_leader));
          const unsigned diff_lo = __ballot_sync(0xffffffffu, need && wlo != ref_lo);
          const unsigned diff_hi = __ballot_sync(0xffffffffu, need && whi != ref_hi);
          const unsigned sub_mask = (1u << kWidth) - 1u;
          const bool const_lo = ((diff_lo >> sub_leader) & sub_mask) == 0u;
          const bool const_hi = ((diff_hi >> sub_leader) & sub_mask) == 0u;
          if (need) {
            if (const_lo) {
              if (k == 0u && ref_lo != 0ull) sl = rc_hosted_embed(s_owner_in[s], desc, ref_lo, nibble);
            } else if (wlo != 0ull) {
              const F128 v = rc_hosted_embed(s_owner_in[s], desc, wlo, nibble);
              if (!is_zero(v)) sl = (desc.lo & kHostedEmbed) ? eq_k : mul(eq_k, v);
            }
            if (const_hi) {
              if (k == 0u && ref_hi != 0ull) sh = rc_hosted_embed(s_owner_in[s], desc, ref_hi, nibble);
            } else if (whi != 0ull) {
              const F128 v = rc_hosted_embed(s_owner_in[s], desc, whi, nibble);
              if (!is_zero(v)) sh = (desc.lo & kHostedEmbed) ? eq_k : mul(eq_k, v);
            }
          }
          rc_hosted_subwarp_reduce(sl, sh, kWidth);
        } else {
          rc_hosted_project_pair_warp<false>(a.trace, s_owner_in[s], s_owner_fe[s], desc, first,
                                             kWidth, equality, eq_k, need, sl, sh, mul, nibble);
        }
        if (need && k == 0u) {
          const uint64_t wbase = uint64_t(s) * a.read_stride + 2 * p;
          rc_hosted_accumulate(sums, sl, sh, load(a.read_w, wbase), load(a.read_w, wbase + 1), mul);
        }
      }
    }
  }

  rc_hosted_store_block_partials(a.partials, sums, false);
}

// Unified spill-free R5 materialize kernel for all hosted + Bigint canonical sources.
// Holds `rows` sheet-0 in 4 explicit scalar registers `r0..r3` (zero local arrays, zero spills),
// reads `index` once and `rows` sheet-0 once across all canonical slots, and writes swizzled `S_5`.
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_materialize_r5_kernel(const __grid_constant__ RcCgRoundArgs a, F128Mul mul) {
  __shared__ F128 s_eq[32];
  __shared__ F128 s_nibble[256];
  __shared__ F128 s_desc[kCgMaxSlots];
  __shared__ uint64_t s_owner_in[kCgMaxSlots];
  __shared__ uint64_t s_owner_fe[kCgMaxSlots];
  __shared__ F128 s_suffix[kCgMaxSlots];
  __shared__ uint16_t s_p1_slots[kCgMaxSlots];
  __shared__ uint16_t s_p3_bit_slots[kCgMaxS0Bits];
  __shared__ uint16_t s_p3_bit_cols[kCgMaxS0Bits];
  __shared__ uint16_t s_p4_slots[kCgMaxSlots];
  __shared__ uint32_t s_saddr_spec[kCgMaxSaddrSpec];
  // Counts & pass-2/3 special slots:
  // [0]=n_p1, [1]=n_p3_bits, [2]=n_p4, [3]=slot_imm, [4]=slot_adv, [5]=slot_branch,
  // [6]=slot_scode, [7]=slot_saddr, [8]=has_suffix_mask_any
  __shared__ uint32_t s_info[9];
  __shared__ F128 s_s0_out[kRcWarps][kCgMaxS0Bits][32];

  rc_hosted_equality_fill(a.draws, kHostedDecoded, 32u, s_eq, mul);
  const F128* nibble = rc_hosted_stage_nibble(a.trace, 0, s_nibble);
  if (nibble == nullptr) {
    for (uint32_t u = 0; u < a.num_slots && nibble == nullptr; ++u) {
      const uint64_t own_in = load(a.slots_meta, 2 * u + 1).lo;
      if (own_in != 0ull) nibble = rc_hosted_stage_nibble(a.trace, own_in, s_nibble);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    uint32_t n_p1 = 0u, n_p3_bits = 0u, n_p4 = 0u;
    uint32_t slot_imm = 0xffffffffu, slot_adv = 0xffffffffu, slot_branch = 0xffffffffu;
    uint32_t slot_scode = 0xffffffffu, slot_saddr = 0xffffffffu;
    for (uint32_t u = 0; u < a.num_slots; ++u) {
      const F128 desc = load(a.slots_meta, 2 * u);
      const F128 owner = load(a.slots_meta, 2 * u + 1);
      s_desc[u] = desc;
      s_owner_in[u] = owner.lo;
      s_owner_fe[u] = owner.hi;
      const auto kind = static_cast<HostedProjection>(desc.lo & 255);
      if (a.trace.prefix < a.trace.cycles && rc_hosted_is_native_trace(kind)) {
        s_suffix[u] =
            rc_hosted_project(a.trace, owner.lo, owner.hi, desc, a.trace.prefix, mul, nibble);
      } else if (kind == HostedProjection::ConstOne) {
        s_suffix[u] = rc_hosted_embed(owner.lo, desc, 1, nibble);
      } else {
        s_suffix[u] = {0, 0};
      }
      if (kind == HostedProjection::Word || kind == HostedProjection::ConstOne) {
        s_p1_slots[n_p1++] = uint16_t(u);
      } else if (kind == HostedProjection::Fetched && uint32_t(desc.lo >> 32) == 0u &&
                 (desc.lo & kHostedLift) != 0u && slot_imm == 0xffffffffu) {
        slot_imm = u;
      } else if (kind == HostedProjection::Fetched && uint32_t(desc.lo >> 32) == 2u &&
                 (desc.lo & kHostedEmbed) != 0u && slot_adv == 0xffffffffu) {
        slot_adv = u;
      } else if (kind == HostedProjection::Fetched && uint32_t(desc.lo >> 32) == 1u &&
                 (desc.lo & kHostedEmbed) != 0u && slot_branch == 0xffffffffu) {
        slot_branch = u;
      } else if (kind == HostedProjection::StraddleCode && slot_scode == 0xffffffffu) {
        slot_scode = u;
      } else if (kind == HostedProjection::Bit && uint32_t(desc.lo >> 32) < 256u &&
                 (desc.lo & kHostedLift) == 0u && n_p3_bits < kCgMaxS0Bits) {
        s_p3_bit_slots[n_p3_bits] = uint16_t(u);
        s_p3_bit_cols[n_p3_bits] = uint16_t(desc.lo >> 32);
        ++n_p3_bits;
      } else if (kind == HostedProjection::StraddleAddress && slot_saddr == 0xffffffffu) {
        const auto* sp = reinterpret_cast<const uint32_t*>(owner.lo + 16 * desc.hi);
        const uint32_t cnt = sp[1];
        bool ok = cnt <= (kCgMaxSaddrSpec - 2u);
        if (ok) {
          const uint32_t c0 = sp[0];
          if ((c0 & 0xffffu) + ((1u << (c0 >> 16)) - 1u) > 256u) ok = false;
          for (uint32_t i = 0; i < cnt && ok; ++i) {
            const uint32_t ci = sp[2 + i];
            if ((ci & 0xffffu) + ((1u << (ci >> 16)) - 1u) > 256u) ok = false;
          }
        }
        if (ok) {
          s_saddr_spec[0] = sp[0];
          s_saddr_spec[1] = cnt;
          for (uint32_t i = 0; i < cnt; ++i) s_saddr_spec[2 + i] = sp[2 + i];
          slot_saddr = u;
        } else {
          s_p4_slots[n_p4++] = uint16_t(u);
        }
      } else {
        s_p4_slots[n_p4++] = uint16_t(u);
      }
    }
    s_info[0] = n_p1;
    s_info[1] = n_p3_bits;
    s_info[2] = n_p4;
    s_info[3] = slot_imm;
    s_info[4] = slot_adv;
    s_info[5] = slot_branch;
    s_info[6] = slot_scode;
    s_info[7] = slot_saddr;
  }
  __syncthreads();

  const uint32_t n_p1 = s_info[0];
  const uint32_t n_p3_bits = s_info[1];
  const uint32_t n_p4 = s_info[2];
  const uint32_t slot_imm = s_info[3];
  const uint32_t slot_adv = s_info[4];
  const uint32_t slot_branch = s_info[5];
  const uint32_t slot_scode = s_info[6];
  const uint32_t slot_saddr = s_info[7];

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const F128 eq_k = s_eq[lane];
  const uint64_t total_tiles = (a.write_stride + 31ull) >> 5;
  const uint64_t warps_per_grid = uint64_t(gridDim.x) * kRcWarps;

  F128 sums[3] = {};
  for (uint64_t tile = uint64_t(blockIdx.x) * kRcWarps + warp; tile < total_tiles;
       tile += warps_per_grid) {
    const uint64_t base_half = tile << 5;
    const uint64_t base_cycle = base_half << kHostedDecoded;
    const uint64_t h_lane = base_half + lane;
    const bool valid_out = h_lane < a.write_stride;
    const uint64_t swz_idx = valid_out ? rc_bank_index(h_lane, a.write_stride) : 0ull;

    auto flush_slot = [&](uint32_t u, F128 s_out) {
      if (valid_out) {
        rc_st_f128(a.write_s, uint64_t(u) * a.write_stride + swz_idx, s_out);
      }
      const F128 w_mine =
          valid_out ? rc_ld_f128_cs(a.read_w, uint64_t(u) * a.read_stride + swz_idx)
                    : F128{0, 0};
      if (__any_sync(0xffffffffu, !is_zero(w_mine))) {
        const F128 s_other = shuffle_xor(s_out, 1);
        const F128 w_other = shuffle_xor(w_mine, 1);
        if ((lane & 1u) == 0u) {
          rc_hosted_accumulate(sums, s_out, s_other, w_mine, w_other, mul);
        }
      }
    };

    if (base_cycle >= a.trace.prefix) {
      for (uint32_t u = 0; u < a.num_slots; ++u) {
        const auto kind = static_cast<HostedProjection>(s_desc[u].lo & 255);
        if (rc_hosted_is_native_trace(kind) || kind == HostedProjection::ConstOne) {
          flush_slot(u, s_suffix[u]);
        } else {
          // Non-native slot (SparseWord): evaluate directly per half.
          F128 s_out = {0, 0};
          if (valid_out) {
            const uint64_t h_first = h_lane << kHostedDecoded;
            const auto range = rc_hosted_range<false>(s_owner_in[u], s_desc[u], h_first);
            for (uint32_t i = range.first; i < range.end; ++i) {
              const F128 rec = load(s_owner_in[u], s_desc[u].hi + i);
              const uint64_t off = rec.lo - h_first;
              if (off >= 32ull) break;
              const F128 v = rc_hosted_embed(s_owner_in[u], s_desc[u], rec.hi, nibble);
              if (!is_zero(v)) s_out = f128_add(s_out, mul(s_eq[off], v));
            }
          }
          flush_slot(u, s_out);
        }
      }
      continue;
    }

    const bool full_prefix =
        (base_cycle + 1024ull <= a.trace.prefix) && (base_half + 32ull <= a.write_stride);

    // Pass 1: Word and ConstOne slots (coalesced 32-cycle loads + constant-half fast path).
    for (uint32_t pi = 0; pi < n_p1; ++pi) {
      const uint32_t u = s_p1_slots[pi];
      const F128 desc = s_desc[u];
      const auto kind = static_cast<HostedProjection>(desc.lo & 255);
      if (kind == HostedProjection::ConstOne) {
        flush_slot(u, s_suffix[u]);
        continue;
      }
      const uint32_t word_idx = uint32_t(desc.lo >> 32);
      const auto* wptr = reinterpret_cast<const uint64_t*>(a.trace.words[word_idx]);
      const uint64_t own_in = s_owner_in[u];
      F128 s_out = {0, 0};
#pragma unroll 1
      for (uint32_t j = 0; j < 32u; ++j) {
        if (!full_prefix && base_half + j >= a.write_stride) break;
        const uint64_t c_raw = ((base_half + j) << kHostedDecoded) + lane;
        const uint64_t c = full_prefix ? c_raw : rc_hosted_clamp(a.trace, c_raw);
        const uint64_t val = rc_hosted_ld_u64_cs(wptr + c);
        const uint64_t val0 = __shfl_sync(0xffffffffu, val, 0);
        F128 v = {0, 0};
        if (__all_sync(0xffffffffu, val == val0)) {
          if (lane == j && val0 != 0ull) v = rc_hosted_embed(own_in, desc, val0, nibble);
        } else {
          if (val != 0ull) {
            const F128 e = rc_hosted_embed(own_in, desc, val, nibble);
            if (!is_zero(e)) v = (desc.lo & kHostedEmbed) ? eq_k : mul(eq_k, e);
          }
          v = bjc::warp_reduce_xor(v);
        }
        if (lane == j) s_out = v;
      }
      flush_slot(u, s_out);
    }

    // Pass 2: Fetched (Imm, Advice, Branch) + StraddleCode (single pass over trace.index).
    if (slot_imm != 0xffffffffu || slot_adv != 0xffffffffu || slot_branch != 0xffffffffu ||
        slot_scode != 0xffffffffu) {
      const auto* iptr = reinterpret_cast<const uint32_t*>(a.trace.index);
      const uint32_t rc_slot = slot_scode != 0xffffffffu
          ? slot_scode
          : (slot_imm != 0xffffffffu ? slot_imm
                                     : (slot_adv != 0xffffffffu ? slot_adv : slot_branch));
      const uint64_t row_count =
          a.trace.image != 0 ? a.trace.row_count : load(s_owner_in[rc_slot], 2).hi;
      const uint64_t imm_fe =
          slot_imm != 0xffffffffu
              ? (s_owner_fe[slot_imm] != 0 ? s_owner_fe[slot_imm] : a.trace.fetched)
              : 0ull;
      const uint64_t adv_fe =
          slot_adv != 0xffffffffu
              ? (s_owner_fe[slot_adv] != 0 ? s_owner_fe[slot_adv] : a.trace.fetched)
              : 0ull;
      const uint64_t br_fe =
          slot_branch != 0xffffffffu
              ? (s_owner_fe[slot_branch] != 0 ? s_owner_fe[slot_branch] : a.trace.fetched)
              : 0ull;
      const uint8_t* scode_tbl =
          slot_scode != 0xffffffffu
              ? reinterpret_cast<const uint8_t*>(s_owner_in[slot_scode] + 16 * s_desc[slot_scode].hi)
              : nullptr;
      const F128 scode_desc = slot_scode != 0xffffffffu ? s_desc[slot_scode] : F128{0, 0};
      const uint64_t scode_in = slot_scode != 0xffffffffu ? s_owner_in[slot_scode] : 0ull;

      F128 out_imm = {0, 0}, out_adv = {0, 0}, out_br = {0, 0}, out_sc = {0, 0};
#pragma unroll 1
      for (uint32_t j = 0; j < 32u; ++j) {
        if (!full_prefix && base_half + j >= a.write_stride) break;
        const uint64_t c_raw = ((base_half + j) << kHostedDecoded) + lane;
        const uint64_t c = full_prefix ? c_raw : rc_hosted_clamp(a.trace, c_raw);
        const uint32_t row = rc_hosted_ld_u32_cs(iptr + c);
        const bool row_ok = uint64_t(row) < row_count;
        const uint64_t ep_off =
            a.trace.image_endpoints + 1ull + uint64_t(row) * kEndpointRowStride;

        if (slot_imm != 0xffffffffu) {
          F128 v = {0, 0};
          if (row_ok) {
            if (a.trace.image != 0) {
              v = rc_hosted_ld_f128_nc(a.trace.image, ep_off);
            } else {
              const uint64_t raw_imm = load(imm_fe, row).lo;
              if (raw_imm != 0ull) v = rc_lift_nibble(nibble, raw_imm);
            }
          }
          const F128 v0 = {__shfl_sync(0xffffffffu, v.lo, 0), __shfl_sync(0xffffffffu, v.hi, 0)};
          if (__all_sync(0xffffffffu, v.lo == v0.lo && v.hi == v0.hi)) {
            if (lane == j) out_imm = v0;
          } else {
            F128 t = is_zero(v) ? F128{0, 0} : mul(eq_k, v);
            t = bjc::warp_reduce_xor(t);
            if (lane == j) out_imm = t;
          }
        }
        if (slot_adv != 0xffffffffu) {
          bool adv = false;
          if (row_ok) {
            adv = a.trace.image != 0
                ? ((rc_hosted_ld_f128_nc(a.trace.image, ep_off + 4).hi & 2ull) != 0ull)
                : (((load(adv_fe, row).hi >> 1) & 1ull) != 0ull);
          }
          if (__any_sync(0xffffffffu, adv)) {
            const F128 t = bjc::warp_reduce_xor(adv ? eq_k : F128{0, 0});
            if (lane == j) out_adv = t;
          }
        }
        if (slot_branch != 0xffffffffu) {
          const bool br = row_ok && ((load(br_fe, row).hi & 1ull) != 0ull);
          if (__any_sync(0xffffffffu, br)) {
            const F128 t = bjc::warp_reduce_xor(br ? eq_k : F128{0, 0});
            if (lane == j) out_br = t;
          }
        }
        if (slot_scode != 0xffffffffu) {
          const uint32_t code = row_ok ? uint32_t(scode_tbl[row]) : 0u;
          const uint32_t code0 = __shfl_sync(0xffffffffu, code, 0);
          if (__all_sync(0xffffffffu, code == code0)) {
            if (lane == j && code0 != 0u) {
              out_sc = rc_hosted_embed(scode_in, scode_desc, code0, nibble);
            }
          } else {
            F128 t = {0, 0};
            if (code != 0u) {
              const F128 e = rc_hosted_embed(scode_in, scode_desc, code, nibble);
              if (!is_zero(e)) t = (scode_desc.lo & kHostedEmbed) ? eq_k : mul(eq_k, e);
            }
            t = bjc::warp_reduce_xor(t);
            if (lane == j) out_sc = t;
          }
        }
      }
      if (slot_imm != 0xffffffffu) flush_slot(slot_imm, out_imm);
      if (slot_adv != 0xffffffffu) flush_slot(slot_adv, out_adv);
      if (slot_branch != 0xffffffffu) flush_slot(slot_branch, out_br);
      if (slot_scode != 0xffffffffu) flush_slot(slot_scode, out_sc);
    }

    // Pass 3: Sheet-0 Bits + StraddleAddress (single pass over rows sheet 0 in scalar r0..r3).
    if (n_p3_bits > 0u || slot_saddr != 0xffffffffu) {
      const F128 saddr_desc = slot_saddr != 0xffffffffu ? s_desc[slot_saddr] : F128{0, 0};
      const uint64_t saddr_in = slot_saddr != 0xffffffffu ? s_owner_in[slot_saddr] : 0ull;
      F128 out_saddr = {0, 0};
#pragma unroll 1
      for (uint32_t j = 0; j < 32u; ++j) {
        if (!full_prefix && base_half + j >= a.write_stride) {
          if (lane == 0u) {
            for (uint32_t b = 0; b < n_p3_bits; ++b) s_s0_out[warp][b][j] = {0, 0};
          }
          continue;
        }
        const uint64_t c_raw = ((base_half + j) << kHostedDecoded) + lane;
        const uint64_t c = full_prefix ? c_raw : rc_hosted_clamp(a.trace, c_raw);
        const uint64_t* rptr = reinterpret_cast<const uint64_t*>(a.trace.rows) + c * 4ull;
        const ulonglong2 q01 = rc_hosted_ld_u64x2_cs(rptr);
        const ulonglong2 q23 = rc_hosted_ld_u64x2_cs(rptr + 2);
        const uint64_t r0 = q01.x, r1 = q01.y, r2 = q23.x, r3 = q23.y;

        for (uint32_t b = 0; b < n_p3_bits; ++b) {
          const uint32_t col = s_p3_bit_cols[b];
          const uint32_t wi = col >> 6;
          const uint64_t w = (wi == 0u) ? r0 : ((wi == 1u) ? r1 : ((wi == 2u) ? r2 : r3));
          const bool bit = ((w >> (col & 63u)) & 1ull) != 0ull;
          F128 acc = {0, 0};
          if (__any_sync(0xffffffffu, bit)) {
            acc = bjc::warp_reduce_xor(bit ? eq_k : F128{0, 0});
          }
          if (lane == 0u) s_s0_out[warp][b][j] = acc;
        }

        if (slot_saddr != 0xffffffffu) {
          const uint32_t p0 = s_saddr_spec[0];
          const uint64_t pos = rc_hosted_decode_pos_bits(
              rc_hosted_stored_s0(r0, r1, r2, r3, p0 & 0xffffu, (1u << (p0 >> 16)) - 1u));
          const uint32_t cnt = s_saddr_spec[1];
          uint64_t idx = 0ull;
          uint32_t shf = 0u;
          for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t ci = s_saddr_spec[2 + i];
            idx |= rc_hosted_decode_pos_bits(
                       rc_hosted_stored_s0(r0, r1, r2, r3, ci & 0xffffu, (1u << (ci >> 16)) - 1u))
                   << shf;
            shf += ci >> 16;
          }
          const uint64_t word = (idx << 3) ^ (pos & 7ull);
          const uint64_t word0 = __shfl_sync(0xffffffffu, word, 0);
          F128 v = {0, 0};
          if (__all_sync(0xffffffffu, word == word0)) {
            if (lane == j && word0 != 0ull) {
              v = rc_hosted_embed(saddr_in, saddr_desc, word0, nibble);
            }
          } else {
            if (word != 0ull) {
              const F128 e = rc_hosted_embed(saddr_in, saddr_desc, word, nibble);
              if (!is_zero(e)) v = mul(eq_k, e);
            }
            v = bjc::warp_reduce_xor(v);
          }
          if (lane == j) out_saddr = v;
        }
      }
      __syncwarp();
      for (uint32_t b = 0; b < n_p3_bits; ++b) {
        flush_slot(s_p3_bit_slots[b], s_s0_out[warp][b][lane]);
      }
      if (slot_saddr != 0xffffffffu) flush_slot(slot_saddr, out_saddr);
    }

    // Pass 4: Remaining general canonical slots (Affine, Position, OneHot, SparseWord, etc.).
    for (uint32_t pi = 0; pi < n_p4; ++pi) {
      const uint32_t u = s_p4_slots[pi];
      const F128 desc = s_desc[u];
      const uint64_t own_in = s_owner_in[u];
      const uint64_t own_fe = s_owner_fe[u];
      const auto kind = static_cast<HostedProjection>(desc.lo & 255);
      F128 s_out = {0, 0};
      if (kind == HostedProjection::SparseWord) {
        if (valid_out) {
          const uint64_t h_first = h_lane << kHostedDecoded;
          const auto range = rc_hosted_range<false>(own_in, desc, h_first);
          for (uint32_t i = range.first; i < range.end; ++i) {
            const F128 rec = load(own_in, desc.hi + i);
            const uint64_t off = rec.lo - h_first;
            if (off >= 32ull) break;
            const F128 v = rc_hosted_embed(own_in, desc, rec.hi, nibble);
            if (!is_zero(v)) s_out = f128_add(s_out, mul(s_eq[off], v));
          }
        }
      } else {
        const bool emb = (desc.lo & kHostedEmbed) != 0;
#pragma unroll 1
        for (uint32_t j = 0; j < 32u; ++j) {
          if (!full_prefix && base_half + j >= a.write_stride) break;
          const uint64_t c = ((base_half + j) << kHostedDecoded) + lane;
          const F128 e = rc_hosted_project(a.trace, own_in, own_fe, desc, c, mul, nibble);
          F128 v = {0, 0};
          if (emb) {
            if (e.lo) v = eq_k;
          } else if (!is_zero(e)) {
            v = mul(eq_k, e);
          }
          v = bjc::warp_reduce_xor(v);
          if (lane == j) s_out = v;
        }
      }
      flush_slot(u, s_out);
    }
  }

  rc_hosted_store_block_partials(a.partials, sums, false);
}

// Small-trace (`log_t <= 5`, `pairs == 1`, `write_stride == 2`) first-round materializer.
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_materialize_first_kernel(const __grid_constant__ RcCgRoundArgs a, F128Mul mul) {
  __shared__ F128 equality[1 << kHostedDecoded];
  __shared__ F128 s_nibble[256];
  const uint32_t width = 1u << a.bound;
  rc_hosted_equality_fill(a.draws, a.bound, width, equality, mul);
  const F128* nibble = rc_hosted_stage_nibble(a.trace, 0, s_nibble);
  if (nibble == nullptr) {
    for (uint32_t u = 0; u < a.num_slots && nibble == nullptr; ++u) {
      const uint64_t own_in = load(a.slots_meta, 2 * u + 1).lo;
      if (own_in != 0ull) nibble = rc_hosted_stage_nibble(a.trace, own_in, s_nibble);
    }
  }
  __syncthreads();

  F128 sums[3] = {};
  for (uint32_t u = threadIdx.x; u < a.num_slots; u += kRcThreads) {
    const F128 desc = load(a.slots_meta, 2 * u);
    const F128 owner = load(a.slots_meta, 2 * u + 1);
    F128 sl = {0, 0}, sh = {0, 0};
    rc_hosted_project_pair<false>(a.trace, owner.lo, owner.hi, desc, 0, width, equality, sl, sh,
                                  mul, nibble);
    store(a.write_s, uint64_t(u) * 2ull + 0ull, sl);
    store(a.write_s, uint64_t(u) * 2ull + 1ull, sh);
    const F128 wl = load(a.read_w, uint64_t(u) * 2ull + 0ull);
    const F128 wh = load(a.read_w, uint64_t(u) * 2ull + 1ull);
    if (!is_zero(wl) || !is_zero(wh)) rc_hosted_accumulate(sums, sl, sh, wl, wh, mul);
  }
  rc_hosted_store_block_partials(a.partials, sums, false);
}

// Unified coalesced R6..R25 bank fold with zero-weight skip and final-round W-write skip.
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_fold_kernel(const __grid_constant__ RcCgRoundArgs a, F128Mul mul) {
  const F128 r = load(a.draws[0], 0);
  const bool stream_io = a.pairs >= 1024ull;
  const bool write_w = a.write_w != 0ull;
  auto rd = [&](uint64_t base, uint64_t idx) -> F128 {
    return stream_io ? rc_ld_f128_cs(base, idx) : load(base, idx);
  };
  auto wr = [&](uint64_t base, uint64_t idx, F128 v) {
    if (stream_io) rc_st_f128(base, idx, v);
    else store(base, idx, v);
  };

  F128 sums[3] = {};
  for (uint64_t p = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; p < a.pairs;
       p += uint64_t(gridDim.x) * kRcThreads) {
    const uint64_t i0 = rc_bank_index(4 * p + 0, a.read_stride);
    const uint64_t i1 = rc_bank_index(4 * p + 1, a.read_stride);
    const uint64_t i2 = rc_bank_index(4 * p + 2, a.read_stride);
    const uint64_t i3 = rc_bank_index(4 * p + 3, a.read_stride);
    const uint64_t o0 = rc_bank_index(2 * p + 0, a.write_stride);
    const uint64_t o1 = rc_bank_index(2 * p + 1, a.write_stride);

    for (uint32_t u = 0; u < a.num_slots; ++u) {
      const uint64_t rbase = uint64_t(u) * a.read_stride;
      const uint64_t wbase = uint64_t(u) * a.write_stride;

      const F128 w00 = rd(a.read_w, rbase + i0);
      const F128 w01 = rd(a.read_w, rbase + i1);
      const F128 w10 = rd(a.read_w, rbase + i2);
      const F128 w11 = rd(a.read_w, rbase + i3);
      const bool w_zero = ((w00.lo | w00.hi | w01.lo | w01.hi |
                            w10.lo | w10.hi | w11.lo | w11.hi) == 0ull);
      F128 w0 = {0, 0}, w1 = {0, 0};
      if (!w_zero) {
        w0 = (w00.lo == w01.lo && w00.hi == w01.hi) ? w00 : rc_bind(w00, w01, r, mul);
        w1 = (w10.lo == w11.lo && w10.hi == w11.hi) ? w10 : rc_bind(w10, w11, r, mul);
      }
      if (write_w) {
        wr(a.write_w, wbase + o0, w0);
        wr(a.write_w, wbase + o1, w1);
      }

      const F128 s00 = rd(a.read_s, rbase + i0);
      const F128 s01 = rd(a.read_s, rbase + i1);
      const F128 s10 = rd(a.read_s, rbase + i2);
      const F128 s11 = rd(a.read_s, rbase + i3);
      const F128 s0 = (s00.lo == s01.lo && s00.hi == s01.hi) ? s00 : rc_bind(s00, s01, r, mul);
      const F128 s1 = (s10.lo == s11.lo && s10.hi == s11.hi) ? s10 : rc_bind(s10, s11, r, mul);
      wr(a.write_s, wbase + o0, s0);
      wr(a.write_s, wbase + o1, s1);

      if (!w_zero && (!is_zero(w0) || !is_zero(w1))) {
        rc_hosted_accumulate(sums, s0, s1, w0, w1, mul);
      }
    }
  }

  rc_hosted_store_block_partials(a.partials, sums, false);
}

__global__ void rc_cg_finish_kernel(RcCgRoundArgs a) {
  F128 sums[3] = {};
  for (uint32_t b = threadIdx.x; b < a.blocks; b += kRcThreads) {
    for (uint32_t t = 0; t < 3; ++t) sums[t] = f128_add(sums[t], load(a.partials, 3 * b + t));
  }
  rc_block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    store(a.out, 0, f128_add(load(a.out, 0), sums[0]));
    store(a.out, a.degree, f128_add(load(a.out, a.degree), sums[1]));
    store(a.out, 1, f128_add(load(a.out, 1), sums[2]));
  }
}

__global__ void rc_cg_finalize_sources_kernel(RcCgFinalizeArgs a, F128Mul mul) {
  const uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= a.num_slots) return;
  const F128 r = load(a.last_draw, 0);
  const F128 s0 = load(a.s_bank, 2ull * u);
  const F128 s1 = load(a.s_bank, 2ull * u + 1ull);
  const F128 val = rc_bind(s0, s1, r, mul);
  store(a.final_sources, u, val);
  if (a.endpoint != 0ull && a.write_words_mask != 0u) {
    const F128 desc = load(a.slots_meta, 2ull * u);
    if ((desc.lo & 255) == uint32_t(HostedProjection::Word) && (desc.lo & kHostedLift) != 0u) {
      const uint32_t w = uint32_t(desc.lo >> 32);
      if (w < uint32_t(kMaxWords) && ((a.write_words_mask >> w) & 1u) != 0u) {
        store(a.endpoint, w, val);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Hosted Endpoints (Reusing Native Split eq(r_3) + CycleGroup final_sources)
//    and Per-Member Exact Unweighted Final Claim
// ---------------------------------------------------------------------------

template <bool Carryless>
__device__ __forceinline__ F128 rc_hosted_eval_weight_eq(
    const RcHostedEndpoint& a, F128 desc, uint32_t lo, uint64_t split, F128Mul mul) {
  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  const uint32_t param = uint32_t(desc.lo >> 32);
  F128 sum = {0, 0};
  if (kind == HostedProjection::Zero) return sum;
  if (kind == HostedProjection::ConstOne) {
    if (blockIdx.x == 0 && threadIdx.x == 0) sum = rc_hosted_embed(a.input, desc, 1);
    return sum;
  }
  const bool indexed = kind == HostedProjection::Weighted || kind == HostedProjection::UnitWeights;
  const bool unit = kind == HostedProjection::UnitWeights || kind == HostedProjection::CoverageMask;
  if (indexed) {
    const uint64_t limit = param;
    for (uint64_t i = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; i < limit;
         i += uint64_t(gridDim.x) * kRcThreads) {
      const uint64_t cycle = rc_hosted_index(a.input, desc, uint32_t(i));
      const F128 x = unit ? F128{1, 0} : rc_hosted_weight<Carryless>(a.input, desc, uint32_t(i), mul);
      if (is_zero(x)) continue;
      const F128 eq =
          mul(load(a.equality, cycle & (split - 1)), load(a.equality, split + (cycle >> lo)));
      sum = f128_add(sum, unit ? eq : mul(x, eq));
    }
    return sum;
  }
  const uint64_t limit = a.trace.cycles;
  const uint64_t hi_count = (limit + split - 1) >> lo;
  for (uint64_t hi = blockIdx.x; hi < hi_count; hi += gridDim.x) {
    const uint64_t base = hi << lo;
    const uint64_t j_end = (limit - base) < split ? (limit - base) : split;
    F128 slice_sum = {0, 0};
    for (uint64_t j = threadIdx.x; j < j_end; j += kRcThreads) {
      const uint64_t cycle = base + j;
      const F128 x = kind == HostedProjection::DenseWeight
          ? load(a.input, desc.hi + cycle)
          : rc_hosted_project(a.trace, a.input, a.trace.fetched, desc, cycle, mul, nullptr);
      if (is_zero(x)) continue;
      const F128 eq_lo = load(a.equality, j);
      slice_sum = f128_add(slice_sum, unit ? eq_lo : mul(x, eq_lo));
    }
    if (!is_zero(slice_sum)) sum = f128_add(sum, mul(slice_sum, load(a.equality, split + hi)));
  }
  return sum;
}

template <bool Carryless>
__global__ void __launch_bounds__(kRcThreads)
rc_hosted_endpoint_kernel(const __grid_constant__ RcHostedEndpoint a, F128Mul mul) {
  __shared__ F128 s_nibble[256];
  const uint32_t endpoint = blockIdx.y;
  const uint32_t canon = reinterpret_cast<const uint32_t*>(a.ep_canon)[endpoint];
  if (canon != 0xffffffffu) {
    if (threadIdx.x == 0) {
      const F128 val = blockIdx.x == 0 ? load(a.final_sources, canon) : F128{0, 0};
      store(a.work, kHostedEndpointBlocks * endpoint + blockIdx.x, val);
    }
    return;
  }
  const F128 desc = load(a.input, load(a.input, 1).lo + endpoint);
  const auto kind = static_cast<HostedProjection>(desc.lo & 255);
  const uint32_t param = uint32_t(desc.lo >> 32);
  if (kind == HostedProjection::ConstOne || kind == HostedProjection::Zero ||
      kind == HostedProjection::SourceEndpoint) {
    if (threadIdx.x == 0) {
      const F128 val = (blockIdx.x == 0 && kind == HostedProjection::ConstOne)
          ? rc_hosted_embed(a.input, desc, 1)
          : F128{0, 0};
      store(a.work, kHostedEndpointBlocks * endpoint + blockIdx.x, val);
    }
    return;
  }
  const uint32_t lo = a.log_t / 2;
  const uint64_t split = uint64_t(1) << lo;
  if (kind == HostedProjection::WeightEndpoint) {
    const uint64_t descriptors = load(a.input, 0).lo;
    const F128 wt_desc = load(a.input, descriptors + param);
    F128 sum = rc_hosted_eval_weight_eq<Carryless>(a, wt_desc, lo, split, mul);
    if (!is_zero(sum)) sum = mul(sum, load(a.input, desc.hi));
    F128 sums[1] = {sum};
    rc_block_reduce<1>(sums);
    if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * endpoint + blockIdx.x, sums[0]);
    return;
  }
  F128 sum = {0, 0};
  if constexpr (!Carryless) {
    if (kind == HostedProjection::ProjectedGather) {
      const uint32_t terms_count = uint32_t((desc.lo >> 8) & 0xffffffu);
      const uint32_t terms_off = uint32_t(desc.hi);
      const auto* cycles_ptr = reinterpret_cast<const uint32_t*>(a.input) + 4ull * param;
      for (uint32_t t = 0; t < terms_count; ++t) {
        const F128 w0 = load(a.input, terms_off + 2 * t);
        const F128 coeff = load(a.input, terms_off + 2 * t + 1);
        const uint32_t start = uint32_t(w0.lo);
        const uint32_t len = uint32_t(w0.lo >> 32);
        const uint32_t folded_packed = uint32_t(w0.hi);
        const uint32_t eq_packed = uint32_t(w0.hi >> 32);
        for (uint64_t local = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; local < len;
             local += uint64_t(gridDim.x) * kRcThreads) {
          const F128 w = rc_projected_term_weight(a.input, folded_packed, eq_packed, coeff,
                                                  uint32_t(local), mul);
          if (is_zero(w)) continue;
          const uint64_t cycle = cycles_ptr[start + local];
          const F128 eq_c =
              mul(load(a.equality, cycle & (split - 1)), load(a.equality, split + (cycle >> lo)));
          sum = f128_add(sum, mul(w, eq_c));
        }
      }
      F128 sums[1] = {sum};
      rc_block_reduce<1>(sums);
      if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * endpoint + blockIdx.x, sums[0]);
      return;
    }
  }
  const bool mask = kind == HostedProjection::CoverageMask;
  const bool indexed = kind == HostedProjection::Weighted || kind == HostedProjection::UnitWeights;
  const bool unit = kind == HostedProjection::UnitWeights || mask;
  const bool sparse = kind == HostedProjection::SparseWord;
  const bool direct_weight = unit || (desc.lo & kHostedEmbed) != 0;
  if (indexed || sparse) {
    const uint64_t limit = param;
    if (uint64_t(blockIdx.x) * kRcThreads >= limit) {
      if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * endpoint + blockIdx.x, F128{0, 0});
      return;
    }
    const F128* nibble = nullptr;
    if (sparse && (desc.lo & kHostedLift) != 0) {
      nibble = rc_hosted_stage_nibble(a.trace, a.input, s_nibble);
      __syncthreads();
    }
    for (uint64_t i = uint64_t(blockIdx.x) * kRcThreads + threadIdx.x; i < limit;
         i += uint64_t(gridDim.x) * kRcThreads) {
      const F128 record = sparse ? load(a.input, desc.hi + i) : F128{0, 0};
      const uint64_t cycle = indexed ? rc_hosted_index(a.input, desc, uint32_t(i)) : record.lo;
      const F128 x = unit ? F128{1, 0}
          : (indexed ? rc_hosted_weight<Carryless>(a.input, desc, uint32_t(i), mul)
                     : rc_hosted_embed(a.input, desc, record.hi, nibble));
      if (is_zero(x)) continue;
      const F128 weight =
          mul(load(a.equality, cycle & (split - 1)), load(a.equality, split + (cycle >> lo)));
      sum = f128_add(sum, direct_weight ? weight : mul(x, weight));
    }
  } else {
    const bool compress_suffix =
        a.trace.prefix < a.trace.cycles && rc_hosted_is_native_trace(kind);
    const uint64_t limit = compress_suffix ? a.trace.prefix : a.trace.cycles;
    const uint64_t hi_count = (limit + split - 1) >> lo;
    if (blockIdx.x >= hi_count) {
      if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * endpoint + blockIdx.x, F128{0, 0});
      return;
    }
    const F128* nibble = nullptr;
    if ((desc.lo & kHostedLift) != 0) {
      nibble = rc_hosted_stage_nibble(a.trace, a.input, s_nibble);
      __syncthreads();
    }
    for (uint64_t hi = blockIdx.x; hi < hi_count; hi += gridDim.x) {
      const uint64_t base = hi << lo;
      const uint64_t j_end = (limit - base) < split ? (limit - base) : split;
      F128 slice_sum = {0, 0};
      for (uint64_t j = threadIdx.x; j < j_end; j += kRcThreads) {
        const uint64_t cycle = base + j;
        const F128 x = kind == HostedProjection::DenseWeight
            ? load(a.input, desc.hi + cycle)
            : rc_hosted_project(a.trace, a.input, a.trace.fetched, desc, cycle, mul, nibble);
        if (is_zero(x)) continue;
        const F128 eq_lo = load(a.equality, j);
        slice_sum = f128_add(slice_sum, direct_weight ? eq_lo : mul(x, eq_lo));
      }
      if (!is_zero(slice_sum)) {
        sum = f128_add(sum, mul(slice_sum, load(a.equality, split + hi)));
      }
    }
    if (compress_suffix && blockIdx.x == 0 && threadIdx.x == 0) {
      const F128 tail =
          rc_hosted_project(a.trace, a.input, a.trace.fetched, desc, a.trace.prefix, mul, nibble);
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
  if (threadIdx.x == 0) store(a.work, kHostedEndpointBlocks * endpoint + blockIdx.x, sums[0]);
}

__global__ void rc_hosted_endpoint_finish_kernel(RcHostedEndpoint a) {
  const uint32_t endpoint = blockIdx.x;
  F128 sums[1] = {};
  for (uint32_t b = threadIdx.x; b < kHostedEndpointBlocks; b += kRcThreads) {
    sums[0] = f128_add(sums[0], load(a.work, kHostedEndpointBlocks * endpoint + b));
  }
  rc_block_reduce<1>(sums);
  if (threadIdx.x != 0) return;
  if (endpoint < a.wire_fields) {
    store(a.work, kHostedEndpointBlocks * (a.wire_fields + a.cached) + endpoint, sums[0]);
  } else {
    store(a.cache, endpoint - a.wire_fields + 1, sums[0]);
  }
}

template <bool Carryless>
__global__ void __launch_bounds__(kRcThreads, 4)
rc_cg_member_final_claim_kernel(const __grid_constant__ RcHostedEndpoint a, F128Mul mul) {
  const uint32_t lo = a.log_t / 2;
  const uint64_t split = uint64_t(1) << lo;
  const auto* col_map = reinterpret_cast<const uint32_t*>(a.col_map);
  const uint64_t descriptors = load(a.input, 0).lo;
  const uint64_t ep_base = load(a.input, 1).lo;
  const uint32_t total_fields = a.wire_fields + a.cached;
  F128 claim = {0, 0};

  if (a.relation == HostedRelation::Projected && blockIdx.x == 0 && threadIdx.x == 0) {
    for (uint32_t ep = 0; ep < a.wire_fields; ++ep) {
      const F128 desc = load(a.input, ep_base + ep);
      if ((desc.lo & 255) != uint32_t(HostedProjection::ProjectedGather)) continue;
      const uint32_t col = uint32_t(desc.hi >> 32);
      if (col == 0xffffffffu) continue;
      const uint32_t canon = col_map[col];
      if (canon == 0xffffffffu) continue;
      const uint32_t terms_off = uint32_t(desc.hi);
      const F128 alpha = load(a.input, terms_off - 1);
      const F128 e_ep = load(a.work, kHostedEndpointBlocks * total_fields + ep);
      const F128 s_col = load(a.final_sources, canon);
      if (!is_zero(alpha) && !is_zero(e_ep) && !is_zero(s_col)) {
        claim = f128_add(claim, mul(mul(alpha, e_ep), s_col));
      }
    }
  }

  for (uint32_t col = 0; col < a.columns; ++col) {
    const uint32_t canon = col_map[col];
    if (canon == 0xffffffffu) continue;
    const F128 s_col = load(a.final_sources, canon);
    if (is_zero(s_col)) continue;
    const F128 wt_desc = load(a.input, descriptors + 2 * col + 1);
    const auto wt_kind = static_cast<HostedProjection>(wt_desc.lo & 255);
    if (wt_kind == HostedProjection::Zero) continue;
    F128 w_sum = {0, 0};
    if (wt_kind == HostedProjection::Projected) {
      const uint32_t sparse_count = uint32_t(wt_desc.lo >> 32);
      const uint64_t sparse_base = wt_desc.hi;
      for (uint32_t s = 0; s < sparse_count; ++s) {
        const F128 s_desc = load(a.input, sparse_base + s);
        w_sum = f128_add(w_sum, rc_hosted_eval_weight_eq<false>(a, s_desc, lo, split, mul));
      }
    } else {
      w_sum = rc_hosted_eval_weight_eq<Carryless>(a, wt_desc, lo, split, mul);
    }
    if (!is_zero(w_sum)) claim = f128_add(claim, mul(s_col, w_sum));
  }

  F128 sums[1] = {claim};
  rc_block_reduce<1>(sums);
  if (threadIdx.x == 0) store(a.work, blockIdx.x, sums[0]);
}

__global__ void rc_cg_member_claim_finish_kernel(RcHostedEndpoint a) {
  F128 sums[1] = {};
  for (uint32_t b = threadIdx.x; b < kHostedEndpointBlocks; b += kRcThreads) {
    sums[0] = f128_add(sums[0], load(a.work, b));
  }
  rc_block_reduce<1>(sums);
  if (threadIdx.x == 0) store(a.cache, 0, sums[0]);
}

__global__ void rc_hosted_copy_kernel(RcHostedCopy a) {
  const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane < a.count) {
    store(a.out, a.offset + lane, load(a.work, kHostedEndpointBlocks * a.total + a.first + lane));
  }
}

static inline bool rc_hosted_uses_factored_weights(HostedRelation relation) {
  return relation == HostedRelation::Straddle || relation == HostedRelation::PortLink ||
         relation == HostedRelation::Carryless;
}

}  // namespace bjg

extern "C" int bjg_router_cycles_hosted_round(const bjg::RcHostedRound* args, void* stream) {
  using namespace bjg;
  const auto cuda_stream = cudaStream_t(stream);
  const auto mul = multiplier();
  if (args->columns == 0) return cudaSuccess;
  if (rc_hosted_uses_factored_weights(args->relation)) {
    rc_hosted_support_round<true><<<args->blocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
  } else {
    rc_hosted_support_round<false><<<args->blocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
  }
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  if (args->relation == HostedRelation::Projected && args->skip_projected == 0u) {
    const uint32_t proj_blocks = args->blocks < 512u ? args->blocks : 512u;
    rc_hosted_projected_fused_kernel<<<proj_blocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    rc_hosted_projected_sparse_kernel<<<proj_blocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  rc_hosted_combine_kernel<<<1, kRcThreads, 0, cuda_stream>>>(*args, mul);
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_cg_scatter(const bjg::RcCgScatterArgs* args, void* stream) {
  using namespace bjg;
  const auto cuda_stream = cudaStream_t(stream);
  const auto mul = multiplier();
  if (args->columns == 0) return cudaSuccess;
  constexpr uint32_t kScatterBlocks = 512;
  const auto rel = static_cast<HostedRelation>(args->relation);
  if (rc_hosted_uses_factored_weights(rel)) {
    rc_cg_scatter_kernel<true><<<kScatterBlocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
  } else {
    rc_cg_scatter_kernel<false><<<kScatterBlocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
  }
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_cg_bind(const bjg::RcCgBindArgs* args, void* stream) {
  using namespace bjg;
  const auto cuda_stream = cudaStream_t(stream);
  if (args->num_slots == 0 || args->dst_stride == 0) return cudaSuccess;
  if (args->mode == 3u) {
    return int(cudaMemsetAsync(reinterpret_cast<void*>(args->dst), 0,
                               size_t(args->num_slots) * size_t(args->dst_stride) * sizeof(F128),
                               cuda_stream));
  }
  const auto mul = multiplier();
  uint64_t blocks = (args->dst_stride + kRcThreads - 1) / kRcThreads;
  if (blocks == 0) blocks = 1;
  if (blocks > 4096) blocks = 4096;
  rc_cg_bind_kernel<<<unsigned(blocks), kRcThreads, 0, cuda_stream>>>(*args, mul);
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_cg_round(const bjg::RcCgRoundArgs* args, void* stream) {
  using namespace bjg;
  const auto cuda_stream = cudaStream_t(stream);
  const auto mul = multiplier();
  if (args->num_slots == 0 || args->blocks == 0) return cudaSuccess;
  if (args->mode == 0u) {
    rc_cg_eval_w_kernel<3><<<args->blocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
  } else if (args->mode == 1u) {
    rc_cg_eval_w_kernel<4><<<args->blocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
  } else if (args->mode == 2u) {
    rc_cg_materialize_r5_kernel<<<args->blocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
  } else if (args->mode == 3u) {
    rc_cg_materialize_first_kernel<<<1, kRcThreads, 0, cuda_stream>>>(*args, mul);
  } else {
    rc_cg_fold_kernel<<<args->blocks, kRcThreads, 0, cuda_stream>>>(*args, mul);
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  rc_cg_finish_kernel<<<1, kRcThreads, 0, cuda_stream>>>(*args);
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_cg_finalize(const bjg::RcCgFinalizeArgs* args, void* stream) {
  using namespace bjg;
  if (args->num_slots == 0) return cudaSuccess;
  const auto cuda_stream = cudaStream_t(stream);
  const auto mul = multiplier();
  const unsigned threads = (args->num_slots + 31u) & ~31u;
  rc_cg_finalize_sources_kernel<<<1, threads, 0, cuda_stream>>>(*args, mul);
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_hosted_endpoints(const bjg::RcHostedEndpoint* args, void* stream) {
  using namespace bjg;
  const auto cuda_stream = cudaStream_t(stream);
  const auto mul = multiplier();
  const uint32_t fields = args->wire_fields + args->cached;
  if (fields != 0) {
    const dim3 grid(kHostedEndpointBlocks, fields);
    if (rc_hosted_uses_factored_weights(args->relation)) {
      rc_hosted_endpoint_kernel<true><<<grid, kRcThreads, 0, cuda_stream>>>(*args, mul);
    } else {
      rc_hosted_endpoint_kernel<false><<<grid, kRcThreads, 0, cuda_stream>>>(*args, mul);
    }
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    rc_hosted_endpoint_finish_kernel<<<fields, kRcThreads, 0, cuda_stream>>>(*args);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  if (rc_hosted_uses_factored_weights(args->relation)) {
    rc_cg_member_final_claim_kernel<true><<<kHostedEndpointBlocks, kRcThreads, 0, cuda_stream>>>(
        *args, mul);
  } else {
    rc_cg_member_final_claim_kernel<false><<<kHostedEndpointBlocks, kRcThreads, 0, cuda_stream>>>(
        *args, mul);
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  rc_cg_member_claim_finish_kernel<<<1, kRcThreads, 0, cuda_stream>>>(*args);
  return cudaGetLastError();
}

extern "C" int bjg_router_cycles_hosted_copy(const bjg::RcHostedCopy* args, void* stream) {
  using namespace bjg;
  rc_hosted_copy_kernel<<<(args->count + kRcThreads - 1) / kRcThreads, kRcThreads, 0,
                          cudaStream_t(stream)>>>(*args);
  return cudaGetLastError();
}
