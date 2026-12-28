// Device ABI and numerical core for the compact port kernels:
// `port_dict_fold`, `port_family_round`, `port_materialize_fold2`, `port_pingpong_bind`,
// `port_sender_endpoint`, and `port_pushed_prebank`.

#pragma once
#include <cstdint>

#include "../../f128.cuh"
#include "../../keccak_gkr/records/ranked.cuh"
#include "../ram/prefix.cuh"
#include "port_limits.cuh"

#define BJC_CP_INLINE __host__ __device__ __forceinline__
#define BJC_CP_NOINLINE __host__ __device__ __noinline__
#define BJC_CP_UNROLL1 _Pragma("unroll 1")

namespace bjc {
namespace compact_ports {

constexpr uint32_t kCompactMaxLaneBits = 5;
constexpr uint32_t kCompactMaxLanes = 32;
constexpr uint32_t kCompactMaxRecordBits = 26;
constexpr uint32_t kCompactMaxPorts = 3;
constexpr uint32_t kCompactMaxChunks = 12;
constexpr uint32_t kCompactNone = 0xffffffffu;

constexpr uint32_t kCompactActiveColsMask = 0x1ffu;
constexpr uint32_t kCompactVaryColsShift = 9u;
constexpr uint32_t kCompactLaneDepColsShift = 18u;
constexpr uint32_t kCompactFlagSkipSampleOne = 1u << 31;

BJC_CP_INLINE bool compact_skip_sample_one(uint32_t max_active_cols) {
  return (max_active_cols & kCompactFlagSkipSampleOne) != 0u;
}

BJC_CP_INLINE uint32_t compact_eval_width(uint32_t width, bool skip_one) {
  return (skip_one && width >= 2u) ? (width - 1u) : width;
}

BJC_CP_INLINE uint32_t compact_eval_x(uint32_t sample, bool skip_one) {
  return (skip_one && sample != 0u) ? (sample + 1u) : sample;
}

BJC_CP_INLINE uint32_t compact_slot_limit(uint32_t slots) {
  if (slots == 0u || slots > kCompactMaxSlots) return kCompactMaxSlots;
  return slots < kCompactHotSlots ? kCompactHotSlots : slots;
}

constexpr uint32_t kStateEqLaneOffset = 0;
constexpr uint32_t kStateChallengesOffset = 32;
constexpr uint32_t kStateTileBOffset = 37;
constexpr uint32_t kStateTileMetaOffset = 38;
constexpr uint32_t kStateSplitEqOffset = 39;

enum PortHeaderKind : uint32_t {
  kHeaderCall4 = 0,
  kHeaderKey64 = 1,
};

enum CompactFactorClass : uint32_t {
  kFactorConstOne = 0,
  kFactorConstLane = 1,
  kFactorSplitEq = 2,
  kFactorTile = 3,
  kFactorPushed = 4,
  kFactorDictPtr = 5,
  kFactorMultiPtr = 6,
  kFactorFlag = 7,
  kFactorWord = 8,
  kFactorRankWeight = 9,
};

enum CompactWordKind : uint32_t {
  kWordIncrement = 0,
  kWordDelta = 1,
};

enum CompactOpcode : uint32_t {
  kOpLoadCol = 0,
  kOpLoadConst = 1,
  kOpAdd = 2,
  kOpMul = 3,
  kOpAddCol = 4,
  kOpMulCol = 5,
  kOpMulConst = 6,
  kOpFmaConst = 7,
  kOpGroupFlagsPrefix = 8,
  kOpLoadOne = 9,
  kOpSkipIfColZero = 10,
};

struct PortSourceDesc {
  const void* headers_or_keys;
  const uint64_t* words;
  const F128* prefix;
  uint64_t prefix_fields;
  uint32_t header_kind;
  uint32_t live;
  uint32_t capacity;
  uint32_t lane_bits;
  uint32_t record_bits;
  uint32_t log_t;
  uint32_t address_bits;
  uint32_t ports;
  uint32_t flavour_base;
  uint32_t flavour_count;
  uint32_t prefix_slot;
  uint32_t word_stride;
  uint32_t word_offset;
  uint32_t word_count;
  uint16_t port_words[3];
  uint16_t reserved;
};

struct CompactColDesc {
  uint32_t kind;
  uint32_t lane_window;
  uint32_t bank_col;
  uint32_t data_offset;
  uint32_t aux1;
  uint32_t aux2;
  uint32_t aux3;
  uint32_t reserved;
};

struct CompactMultiChunk {
  uint32_t shift_mask;
  uint32_t dict_offset;
};

struct CompactFoldJob {
  uint32_t state_offset;
  uint32_t radix;
  uint32_t lane_start;
  uint32_t lane_end;
};

struct CompactSplitEqDesc {
  uint32_t u_point_offset;
  uint32_t reserved;
};

struct CompactOp {
  uint32_t word0;
  uint32_t word1;
};

struct CompactMemberProg {
  uint32_t ops_at;
  uint32_t num_ops;
  uint32_t result_slot;
  uint32_t width;
};

struct CompactEndpointField {
  uint32_t col_idx;
  uint32_t const_offset;
};

struct CompactDictFoldArgs {
  const F128* pub_tables;
  const uint32_t* meta;
  F128* fold_state;
  const F128* challenge;
  uint32_t* fault;
  uint32_t round;
  uint32_t lane_bits;
  uint32_t record_bits;
  uint32_t fold_jobs_at;
  uint32_t fold_job_count;
  uint32_t split_eq_at;
  uint32_t split_eq_count;
  uint32_t has_tile;
};

struct CompactFamilyRoundArgs {
  PortSourceDesc source;
  const F128* pub_tables;
  const uint32_t* meta;
  const F128* fold_state;
  const F128* active_bank;
  const F128* record_c0;
  F128* partials;
  uint32_t* fault;
  uint64_t pairs;
  uint64_t bank_witness_stride;
  uint64_t bank_pushed_base;
  uint64_t bank_pushed_stride;
  uint32_t round;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t members_at;
  uint32_t num_members;
  uint32_t max_width;
  uint32_t blocks;
  uint32_t word_lut_offset;
  uint32_t max_slots;
  uint32_t max_active_cols;
};

struct CompactMaterializeFold2Args {
  PortSourceDesc source;
  const F128* pub_tables;
  const uint32_t* meta;
  F128* fold_state;
  F128* dst_bank;
  const F128* c0;
  const F128* c1;
  const F128* src_pushed_bank;
  uint32_t* fault;
  uint64_t dst_witness_stride;
  uint64_t dst_pushed_base;
  uint64_t dst_pushed_stride;
  uint64_t src_pushed_stride;
  uint32_t fold_steps;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t witness_cols_at;
  uint32_t num_witness_cols;
  uint32_t pushed_cols_at;
  uint32_t num_pushed_cols;
  uint32_t split_eq_at;
  uint32_t split_eq_count;
  uint32_t has_tile;
  uint32_t word_lut_offset;
  uint32_t src_pushed_steps;
};

struct CompactPushedPrebankArgs {
  PortSourceDesc source;
  const uint32_t* meta;
  const F128* fold_state;
  const F128* src_bank;
  F128* dst_bank;
  const F128* challenge;
  uint32_t* fault;
  uint64_t src_stride;
  uint64_t dst_stride;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t pushed_cols_at;
  uint32_t num_pushed_cols;
  uint32_t round;
  uint32_t is_fold;
};

struct CompactPingPongBindArgs {
  const F128* pub_tables;
  const uint32_t* meta;
  F128* fold_state;
  const F128* src_bank;
  F128* dst_bank;
  const F128* challenge;
  uint32_t* fault;
  uint64_t src_witness_stride;
  uint64_t dst_witness_stride;
  uint64_t src_pushed_base;
  uint64_t src_pushed_stride;
  uint64_t dst_pushed_base;
  uint64_t dst_pushed_stride;
  uint32_t record_round;
  uint32_t record_bits;
  uint32_t live;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t witness_cols_at;
  uint32_t num_witness_cols;
  uint32_t num_pushed_cols;
  uint32_t split_eq_at;
  uint32_t split_eq_count;
  uint32_t has_tile;
  uint32_t reserved;
};

struct CompactSenderEndpointArgs {
  const F128* pub_tables;
  const uint32_t* meta;
  const F128* fold_state;
  const F128* final_bank;
  F128* out;
  uint32_t* fault;
  uint64_t bank_witness_stride;
  uint64_t bank_pushed_base;
  uint64_t bank_pushed_stride;
  uint32_t lane_bits;
  uint32_t live;
  uint32_t cols_at;
  uint32_t num_cols;
  uint32_t fields_at;
  uint32_t num_fields;
};

static_assert(sizeof(PortSourceDesc) == 96, "PortSourceDesc ABI size");
static_assert(sizeof(CompactColDesc) == 32, "CompactColDesc ABI size");
static_assert(sizeof(CompactMultiChunk) == 8, "CompactMultiChunk ABI size");
static_assert(sizeof(CompactFoldJob) == 16, "CompactFoldJob ABI size");
static_assert(sizeof(CompactSplitEqDesc) == 8, "CompactSplitEqDesc ABI size");
static_assert(sizeof(CompactOp) == 8, "CompactOp ABI size");
static_assert(sizeof(CompactMemberProg) == 16, "CompactMemberProg ABI size");
static_assert(sizeof(CompactEndpointField) == 8, "CompactEndpointField ABI size");
static_assert(sizeof(CompactDictFoldArgs) == 72, "CompactDictFoldArgs ABI size");
static_assert(sizeof(CompactFamilyRoundArgs) == 224, "CompactFamilyRoundArgs ABI size");
static_assert(sizeof(CompactMaterializeFold2Args) == 240, "CompactMaterializeFold2Args ABI size");
static_assert(sizeof(CompactPushedPrebankArgs) == 184, "CompactPushedPrebankArgs ABI size");
static_assert(sizeof(CompactPingPongBindArgs) == 152, "CompactPingPongBindArgs ABI size");
static_assert(sizeof(CompactSenderEndpointArgs) == 96, "CompactSenderEndpointArgs ABI size");

struct DecodedRecord {
  uint32_t cycle;
  uint32_t local_flavour;
  uint32_t bases[3];
};

BJC_CP_INLINE uint32_t cp_ldg32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

BJC_CP_INLINE uint64_t cp_ldg64(const uint64_t* p) {
#if defined(__CUDA_ARCH__)
  return uint64_t(__ldg(reinterpret_cast<const unsigned long long*>(p)));
#else
  return *p;
#endif
}

BJC_CP_INLINE F128 cp_ldg_f128(const F128* p) {
#if defined(__CUDA_ARCH__)
  return {uint64_t(__ldg(reinterpret_cast<const unsigned long long*>(&p->lo))),
          uint64_t(__ldg(reinterpret_cast<const unsigned long long*>(&p->hi)))};
#else
  return *p;
#endif
}

BJC_CP_INLINE CompactColDesc load_col_desc(const uint32_t* meta, uint32_t cols_at,
                                           uint32_t col_idx) {
  const uint32_t* w = meta + cols_at + uint64_t(col_idx) * 8ull;
  return {cp_ldg32(w),     cp_ldg32(w + 1), cp_ldg32(w + 2), cp_ldg32(w + 3),
          cp_ldg32(w + 4), cp_ldg32(w + 5), cp_ldg32(w + 6), cp_ldg32(w + 7)};
}

BJC_CP_INLINE CompactMemberProg load_member_prog(const uint32_t* meta, uint32_t members_at,
                                                 uint32_t mi) {
  const uint32_t* w = meta + members_at + uint64_t(mi) * 4ull;
  return {cp_ldg32(w), cp_ldg32(w + 1), cp_ldg32(w + 2), cp_ldg32(w + 3)};
}

// Active witness row count ceil(live / 2^bound_record_rounds) (0 when live == 0).
BJC_CP_INLINE uint64_t active_live_rows(uint32_t live, uint32_t bound_record_rounds) {
  if (live == 0u) return 0ull;
  return (uint64_t(live) + (1ull << bound_record_rounds) - 1ull) >> bound_record_rounds;
}

// Full pushed domain row count 2^(record_bits - bound_record_rounds).
BJC_CP_INLINE uint64_t pushed_domain_rows(uint32_t record_bits, uint32_t bound_record_rounds) {
  return 1ull << (record_bits - bound_record_rounds);
}

// Bank A materialization requires fold_steps == min(record_bits, 2).
BJC_CP_INLINE bool materialize_fold_steps_valid(uint32_t record_bits, uint32_t fold_steps) {
  if (record_bits > kCompactMaxRecordBits) return false;
  const uint32_t expected = (record_bits < 2u) ? record_bits : 2u;
  return fold_steps == expected;
}

BJC_CP_INLINE bool bank_strides_fit(uint32_t num_witness_cols, uint64_t witness_rows,
                                    uint64_t witness_stride, uint32_t num_pushed_cols,
                                    uint64_t pushed_rows, uint64_t pushed_stride) {
  if (num_witness_cols != 0u && witness_rows > witness_stride) return false;
  if (num_pushed_cols != 0u && pushed_rows > pushed_stride) return false;
  return true;
}

BJC_CP_INLINE bool bind_strides_fit(const CompactPingPongBindArgs& a, uint64_t src_live,
                                    uint64_t dst_live, uint64_t dst_pushed) {
  return bank_strides_fit(a.num_witness_cols, src_live, a.src_witness_stride,
                          a.num_pushed_cols, 2ull * dst_pushed, a.src_pushed_stride) &&
         bank_strides_fit(a.num_witness_cols, dst_live, a.dst_witness_stride,
                          a.num_pushed_cols, dst_pushed, a.dst_pushed_stride);
}

BJC_CP_INLINE F128 fold_pair(F128 lo, F128 hi, F128 c, uint64_t zero = 0) {
  return f128_add(lo, f128_mul(c, f128_add(lo, hi), zero));
}

// Evaluates lo + F128{eval_x, 0} * d mod (x^128 + x^7 + x^2 + x + 1) for eval_x < MaxEvalX <= 32
// via parallel shifts and one 4-bit reduction (no clmad, no serial mul_x chain).
template <uint32_t MaxEvalX>
BJC_CP_INLINE F128 interp_delta_small(F128 lo, F128 d, uint32_t eval_x) {
  static_assert(MaxEvalX <= 32u);
  const uint64_t m0 = -uint64_t(eval_x & 1u);
  uint64_t p_lo = lo.lo ^ (d.lo & m0);
  uint64_t p_hi = lo.hi ^ (d.hi & m0);
  uint64_t ov = 0ull;
  if constexpr (MaxEvalX > 2u) {
    const uint64_t m1 = -uint64_t((eval_x >> 1) & 1u);
    p_lo ^= (d.lo << 1) & m1;
    p_hi ^= ((d.hi << 1) | (d.lo >> 63)) & m1;
    ov ^= (d.hi >> 63) & m1;
  }
  if constexpr (MaxEvalX > 4u) {
    const uint64_t m2 = -uint64_t((eval_x >> 2) & 1u);
    p_lo ^= (d.lo << 2) & m2;
    p_hi ^= ((d.hi << 2) | (d.lo >> 62)) & m2;
    ov ^= (d.hi >> 62) & m2;
  }
  if constexpr (MaxEvalX > 8u) {
    const uint64_t m3 = -uint64_t((eval_x >> 3) & 1u);
    p_lo ^= (d.lo << 3) & m3;
    p_hi ^= ((d.hi << 3) | (d.lo >> 61)) & m3;
    ov ^= (d.hi >> 61) & m3;
  }
  if constexpr (MaxEvalX > 16u) {
    const uint64_t m4 = -uint64_t((eval_x >> 4) & 1u);
    p_lo ^= (d.lo << 4) & m4;
    p_hi ^= ((d.hi << 4) | (d.lo >> 60)) & m4;
    ov ^= (d.hi >> 60) & m4;
  }
  if constexpr (MaxEvalX > 2u) {
    p_lo ^= ov ^ (ov << 1) ^ (ov << 2) ^ (ov << 7);
  }
  return {p_lo, p_hi};
}

BJC_CP_INLINE F128 interp_small_sample(F128 lo, F128 hi, uint32_t sample) {
  return interp_delta_small<32u>(lo, f128_add(lo, hi), sample);
}

static_assert(kCompactWordNibbles == 16u && kCompactNibblePatterns == 16u &&
              kCompactWordNibbles * kCompactNibblePatterns == kCompactWordLutFields);

BJC_CP_INLINE F128 lift_word_nibble(const F128* lut, uint64_t word) {
  F128 acc{0, 0};
  const uint32_t lo32 = static_cast<uint32_t>(word);
  if (lo32 != 0u) {
    acc = lut[lo32 & 15u];
    acc = f128_add(acc, lut[16u + ((lo32 >> 4) & 15u)]);
    acc = f128_add(acc, lut[32u + ((lo32 >> 8) & 15u)]);
    acc = f128_add(acc, lut[48u + ((lo32 >> 12) & 15u)]);
    acc = f128_add(acc, lut[64u + ((lo32 >> 16) & 15u)]);
    acc = f128_add(acc, lut[80u + ((lo32 >> 20) & 15u)]);
    acc = f128_add(acc, lut[96u + ((lo32 >> 24) & 15u)]);
    acc = f128_add(acc, lut[112u + (lo32 >> 28)]);
  }
  const uint32_t hi32 = static_cast<uint32_t>(word >> 32);
  if (hi32 != 0u) {
    acc = f128_add(acc, lut[128u + (hi32 & 15u)]);
    acc = f128_add(acc, lut[144u + ((hi32 >> 4) & 15u)]);
    acc = f128_add(acc, lut[160u + ((hi32 >> 8) & 15u)]);
    acc = f128_add(acc, lut[176u + ((hi32 >> 12) & 15u)]);
    acc = f128_add(acc, lut[192u + ((hi32 >> 16) & 15u)]);
    acc = f128_add(acc, lut[208u + ((hi32 >> 20) & 15u)]);
    acc = f128_add(acc, lut[224u + ((hi32 >> 24) & 15u)]);
    acc = f128_add(acc, lut[240u + (hi32 >> 28)]);
  }
  return acc;
}

BJC_CP_INLINE bool source_dims_valid(const PortSourceDesc& s) {
  if (s.header_kind > kHeaderKey64) return false;
  if (s.lane_bits > kCompactMaxLaneBits || s.record_bits > kCompactMaxRecordBits) return false;
  if (s.log_t == 0u || s.log_t > 26u || s.address_bits == 0u || s.address_bits > 25u) return false;
  if (s.ports == 0u || s.ports > kCompactMaxPorts) return false;
  if (s.flavour_count == 0u) return false;
  if (s.live > s.capacity) return false;
  if (uint64_t(s.live) > (1ull << s.record_bits)) return false;
  if (s.live != 0u && s.headers_or_keys == nullptr) return false;
  if (s.header_kind == kHeaderKey64 && s.ports != 1u) return false;
  return true;
}

BJC_CP_INLINE bool decode_record(const PortSourceDesc& s, uint32_t g, DecodedRecord* out) {
  const uint64_t max_cycle = 1ull << s.log_t;
  const uint64_t max_addr = 1ull << s.address_bits;
  uint32_t cycle = 0u;
  uint32_t raw_flavour = 0u;
  out->bases[0] = 0u;
  out->bases[1] = 0u;
  out->bases[2] = 0u;
  if (s.header_kind == kHeaderCall4) {
    const uint32_t* h = static_cast<const uint32_t*>(s.headers_or_keys) + uint64_t(g) * 4ull;
    cycle = ranked::cycle(h[0]);
    raw_flavour = ranked::flavour(h[0]);
    if (s.ports >= 1u) {
      const uint32_t base = h[1u];
      if (uint64_t(base) + uint64_t(s.port_words[0]) > max_addr) return false;
      out->bases[0] = base;
    }
    if (s.ports >= 2u) {
      const uint32_t base = h[2u];
      if (uint64_t(base) + uint64_t(s.port_words[1]) > max_addr) return false;
      out->bases[1] = base;
    }
    if (s.ports >= 3u) {
      const uint32_t base = h[3u];
      if (uint64_t(base) + uint64_t(s.port_words[2]) > max_addr) return false;
      out->bases[2] = base;
    }
  } else {
    const uint64_t key = static_cast<const uint64_t*>(s.headers_or_keys)[g];
    cycle = static_cast<uint32_t>(key & 0xffffffffull);
    const uint32_t base0 = static_cast<uint32_t>((key >> 32) & 0x1ffffffull);
    raw_flavour = static_cast<uint32_t>(key >> 57);
    if (uint64_t(base0) + uint64_t(s.port_words[0]) > max_addr) return false;
    out->bases[0] = base0;
  }
  if (uint64_t(cycle) >= max_cycle) return false;
  if (raw_flavour < s.flavour_base) return false;
  const uint32_t local = raw_flavour - s.flavour_base;
  if (local >= s.flavour_count) return false;
  out->cycle = cycle;
  out->local_flavour = local;
  return true;
}

BJC_CP_INLINE uint32_t record_pointer(const DecodedRecord& rec, uint32_t ptr_kind, uint32_t ports,
                                      bool* bad) {
  if (ptr_kind == 0u) return rec.cycle;
  const uint32_t port = ptr_kind - 1u;
  if (port >= ports) {
    *bad = true;
    return 0u;
  }
  return port == 0u ? rec.bases[0] : (port == 1u ? rec.bases[1] : rec.bases[2]);
}

struct CpMul {
  uint64_t zero;
  BJC_CP_INLINE F128 operator()(F128 a, F128 b) const { return f128_mul(a, b, zero); }
};
struct CpAdd {
  BJC_CP_INLINE F128 operator()(F128 a, F128 b) const { return f128_add(a, b); }
};
struct CpReject {
  bool* bad;
  BJC_CP_INLINE void operator()() const { *bad = true; }
};

BJC_CP_INLINE F128 eval_pushed_raw(const PortSourceDesc& s, uint32_t port, bool is_output,
                                   uint32_t lane, uint32_t record, bool* bad, uint64_t zero = 0) {
  return port_weight_core(CpMul{zero}, CpAdd{}, CpReject{bad}, s.prefix, s.prefix_slot, port, lane,
                          record, is_output, s.prefix_fields, s.record_bits);
}

BJC_CP_INLINE F128 eq_lane_weight(const F128* fold_state, uint32_t lane_start, uint32_t bound_bits,
                                  uint32_t total_bound_lanes, uint32_t idx, uint64_t zero = 0) {
  if (bound_bits == 0u) return {1, 0};
  if (lane_start == 0u && bound_bits == total_bound_lanes) {
    return cp_ldg_f128(fold_state + kStateEqLaneOffset + idx);
  }
  F128 acc{1, 0};
  BJC_CP_UNROLL1
  for (uint32_t k = 0u; k < bound_bits; ++k) {
    const F128 ck = cp_ldg_f128(fold_state + kStateChallengesOffset + lane_start + k);
    const uint64_t bit = (idx >> k) & 1ull;
    acc = f128_mul(acc, f128_add(ck, F128{1ull ^ bit, 0}), zero);
  }
  return acc;
}

BJC_CP_INLINE F128 eval_pushed_slice(const PortSourceDesc& s, const F128* fold_state, uint32_t port,
                                     bool is_output, uint32_t ls, uint32_t bound_bits,
                                     uint32_t total_bound_lanes, uint32_t hi_shifted, uint32_t g,
                                     bool* bad, uint64_t zero = 0) {
  if (bound_bits == 0u) {
    return eval_pushed_raw(s, port, is_output, hi_shifted << ls, g, bad, zero);
  }
  const uint32_t bound_cnt = 1u << bound_bits;
  const bool direct_eq = (ls == 0u && bound_bits == total_bound_lanes);
  F128Accumulator acc{};
  BJC_CP_UNROLL1
  for (uint32_t p = 0u; p < bound_cnt; ++p) {
    const F128 v = eval_pushed_raw(s, port, is_output, (p | hi_shifted) << ls, g, bad, zero);
    if ((v.lo | v.hi) != 0ull) {
      const F128 w = direct_eq
                         ? cp_ldg_f128(fold_state + kStateEqLaneOffset + p)
                         : eq_lane_weight(fold_state, ls, bound_bits, total_bound_lanes, p, zero);
      acc.add(w, v, zero);
    }
  }
  return acc.reduce();
}

BJC_CP_INLINE F128 eval_word_slice(const PortSourceDesc& s, const CompactColDesc& col,
                                   const F128* fold_state, const F128* word_lut, uint32_t ls,
                                   uint32_t bound_bits, uint32_t total_bound_lanes,
                                   uint32_t hi_shifted, uint32_t g, bool* bad, uint64_t zero = 0) {
  const uint32_t base_lane = hi_shifted << ls;
  if (base_lane >= col.aux1) return {0, 0};
  const uint32_t bound_cnt = 1u << bound_bits;
  const uint32_t max_p = ((col.aux1 - 1u - base_lane) >> ls) + 1u;
  const uint32_t p_limit = (max_p < bound_cnt) ? max_p : bound_cnt;
  const uint32_t kind = (col.lane_window >> 16) & 0xffu;
  const uint32_t first = col.lane_window >> 24;
  const uint64_t max_idx =
      uint64_t(first) + uint64_t(base_lane) + (uint64_t(p_limit - 1u) << ls);
  if ((kind != kWordIncrement && kind != kWordDelta) ||
      (kind == kWordDelta && (s.header_kind != kHeaderKey64 || col.aux1 != 2u)) ||
      s.words == nullptr || max_idx >= uint64_t(s.word_count) ||
      s.word_offset >= s.word_stride || max_idx >= uint64_t(s.word_stride - s.word_offset)) {
    *bad = true;
    return {0, 0};
  }
  const uint64_t* row =
      s.words + uint64_t(g) * s.word_stride + s.word_offset + first + base_lane;
  if (bound_bits == 0u) {
    const uint64_t w = cp_ldg64(row);
    return (w == 0ull) ? F128{0, 0} : lift_word_nibble(word_lut, w);
  }
  const bool direct_eq = (ls == 0u && bound_bits == total_bound_lanes);
  F128Accumulator acc{};
  BJC_CP_UNROLL1
  for (uint32_t p = 0u; p < p_limit; ++p) {
    const uint64_t w = cp_ldg64(row + (uint64_t(p) << ls));
    if (w == 0ull) continue;
    const F128 lifted = lift_word_nibble(word_lut, w);
    const F128 eq_w = direct_eq
                          ? cp_ldg_f128(fold_state + kStateEqLaneOffset + p)
                          : eq_lane_weight(fold_state, ls, bound_bits, total_bound_lanes, p, zero);
    acc.add(eq_w, lifted, zero);
  }
  return acc.reduce();
}

BJC_CP_INLINE void tile_advance(F128* fold_state, F128 challenge, uint64_t zero = 0) {
  const uint64_t L = fold_state[kStateTileMetaOffset].lo;
  if (L == 0ull) {
    fold_state[kStateTileBOffset] = {0, 0};
    return;
  }
  const F128 b = fold_state[kStateTileBOffset];
  if ((L & 1ull) != 0ull) {
    fold_state[kStateTileMetaOffset].lo = (L + 1ull) >> 1;
    fold_state[kStateTileBOffset] = f128_mul(b, f128_add(F128{1, 0}, challenge), zero);
  } else {
    fold_state[kStateTileMetaOffset].lo = L >> 1;
    fold_state[kStateTileBOffset] =
        f128_add(F128{1, 0}, f128_mul(challenge, f128_add(F128{1, 0}, b), zero));
  }
}

BJC_CP_INLINE F128 tile_eval(const F128* fold_state, uint64_t row) {
  const uint64_t L = fold_state[kStateTileMetaOffset].lo;
  if (L == 0ull || row >= L) return {0, 0};
  if (row + 1ull < L) return {1, 0};
  return fold_state[kStateTileBOffset];
}

BJC_CP_INLINE void split_eq_advance(const F128* pub_tables, const uint32_t* meta, F128* fold_state,
                                    uint32_t split_eq_at, uint32_t split_eq_count,
                                    uint32_t record_round, F128 challenge, uint64_t zero = 0) {
  const F128 one_plus_c = f128_add(F128{1, 0}, challenge);
  for (uint32_t id = 0u; id < split_eq_count; ++id) {
    const uint32_t u_off = meta[split_eq_at + 2u * id];
    const F128 uk = pub_tables[u_off + record_round];
    const F128 factor = f128_add(one_plus_c, uk);
    fold_state[kStateSplitEqOffset + id] =
        f128_mul(fold_state[kStateSplitEqOffset + id], factor, zero);
  }
}

BJC_CP_INLINE void eq_lane_advance(F128* fold_state, uint32_t round, F128 challenge,
                                   uint64_t zero = 0) {
  fold_state[kStateChallengesOffset + round] = challenge;
  const uint32_t half = 1u << round;
  for (uint32_t j = 0u; j < half; ++j) {
    const F128 lo = fold_state[kStateEqLaneOffset + j];
    const F128 hi = f128_mul(lo, challenge, zero);
    fold_state[kStateEqLaneOffset + j + half] = hi;
    fold_state[kStateEqLaneOffset + j] = f128_add(lo, hi);
  }
}

BJC_CP_INLINE void fold_lane_digit(F128* fold_state, const CompactFoldJob& job, uint32_t digit,
                                   uint32_t round, F128 challenge, uint64_t zero = 0) {
  const uint32_t w_lo = job.lane_end - job.lane_start;
  const uint32_t init_stride = 1u << w_lo;
  const uint32_t new_stride = 1u << (job.lane_end - round - 1u);
  F128* base = fold_state + job.state_offset + uint64_t(digit) * init_stride;
  for (uint32_t l = 0u; l < new_stride; ++l) {
    base[l] = fold_pair(base[2u * l], base[2u * l + 1u], challenge, zero);
  }
}

BJC_CP_INLINE F128 witness_tail(const CompactColDesc& col, const F128* pub_tables,
                                const uint32_t* meta, const F128* fold_state) {
  if (col.kind == kFactorDictPtr) {
    const uint32_t ls = col.lane_window & 0xffu;
    const uint32_t le = (col.lane_window >> 8) & 0xffu;
    return (le > ls) ? fold_state[col.data_offset] : pub_tables[col.data_offset];
  }
  if (col.kind == kFactorMultiPtr) {
    const uint32_t ls = col.lane_window & 0xffu;
    const uint32_t le = (col.lane_window >> 8) & 0xffu;
    if (le == ls && col.aux1 != kCompactNone) {
      return pub_tables[col.aux1];
    }
    const uint32_t num_chunks = (col.lane_window >> 24) & 0xffu;
    F128 acc{0, 0};
BJC_CP_UNROLL1
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t sm = meta[col.data_offset + 2u * c];
      const uint32_t off = meta[col.data_offset + 2u * c + 1u];
      const bool in_state = ((sm >> 16) & 0xffu) != 0u;
      acc = f128_add(acc, in_state ? fold_state[off] : pub_tables[off]);
    }
    return acc;
  }
  return {0, 0};
}

BJC_CP_NOINLINE F128 eval_pushed_bound_unbanked(const PortSourceDesc* s, const F128* fold_state,
                                                uint32_t lane_window, uint32_t g, bool* bad,
                                                uint64_t zero) {
  const uint32_t ls = lane_window & 0xffu;
  const uint32_t le = (lane_window >> 8) & 0xffu;
  const uint32_t port = (lane_window >> 16) & 0xffu;
  const bool is_output = ((lane_window >> 24) & 0xffu) != 0u;
  return eval_pushed_slice(*s, fold_state, port, is_output, ls, le - ls, s->lane_bits, 0u, g, bad,
                           zero);
}

BJC_CP_NOINLINE F128 eval_rank_window_slow(const uint32_t* meta, const F128* tables,
                                           uint32_t data_offset, uint32_t count, uint32_t g,
                                           bool* bad, uint64_t zero) {
  if (count == 0u) return {0, 0};
  if (tables == nullptr) {
    *bad = true;
    return {0, 0};
  }
  uint32_t lo = 0u, hi = count;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2u;
    const uint32_t* w = meta + data_offset + 4ull * mid;
    if (g < w[0]) {
      hi = mid;
    } else if (g >= w[1]) {
      lo = mid + 1u;
    } else {
      if (w[3] > kCompactMaxRecordBits) {
        *bad = true;
        return {0, 0};
      }
      const uint32_t local = g - w[0];
      const F128* point = tables + w[2];
      F128 value = point[0];
BJC_CP_UNROLL1
      for (uint32_t bit = 0u; bit < w[3]; ++bit) {
        const F128 digit{1u ^ ((local >> bit) & 1u), 0};
        value = f128_mul(value, f128_add(point[1u + bit], digit), zero);
      }
      return value;
    }
  }
  return {0, 0};
}

// RankWindow = [start, end, coefficient offset, point length]. Restrict before
// folding: the MLE of the restricted equality is not the product of two MLEs.
// When `col.aux2 != 0`, `JointTile` uses precomputed split-eq tables (`lo` at `data_offset`,
// `hi` at `aux1`, `half = col.aux2 >> 1`, `live = col.aux3`).
BJC_CP_INLINE F128 rank_weight(const CompactColDesc& col, const uint32_t* meta,
                               const F128* tables, uint32_t g, bool* bad, uint64_t zero) {
  if (col.aux2 != 0u) {
    if (tables == nullptr) {
      *bad = true;
      return {0, 0};
    }
    const uint32_t half = col.aux2 >> 1;
    if (half > kCompactMaxRecordBits) {
      *bad = true;
      return {0, 0};
    }
    if (g >= col.aux3) return {0, 0};
    const uint64_t lo_idx = (half == 0u) ? 0ull : (uint64_t(g) & ((1ull << half) - 1ull));
    const uint64_t hi_idx = uint64_t(g) >> half;
    return f128_mul(cp_ldg_f128(tables + col.data_offset + lo_idx),
                    cp_ldg_f128(tables + col.aux1 + hi_idx), zero);
  }
  return eval_rank_window_slow(meta, tables, col.data_offset, col.aux1, g, bad, zero);
}

// Evaluates a lane-table (`ConstLane` / `DictPtr` / `MultiPtr` chunk) at a lane round `r < nu`.
// Returns true iff the value varies in x_r (both lo_out and hi_out populated);
// returns false iff constant in x_r (only lo_out populated).
BJC_CP_INLINE bool eval_lane_table_pair(const F128* table_base, uint32_t ls, uint32_t le,
                                        uint32_t round, uint32_t lane_hi, F128* lo_out,
                                        F128* hi_out) {
  if (round >= le) {
    *lo_out = table_base[0];
    return false;
  }
  if (round < ls) {
    const uint32_t w_lo = le - ls;
    const uint32_t idx = (lane_hi >> (ls - round - 1u)) & ((1u << w_lo) - 1u);
    *lo_out = table_base[idx];
    return false;
  }
  const uint32_t rem = le - round - 1u;
  const uint32_t base_idx = (lane_hi & ((1u << rem) - 1u)) << 1;
  *lo_out = table_base[base_idx];
  *hi_out = table_base[base_idx | 1u];
  return true;
}

// Evaluates a witness or pushed column at record `g` after all `lane_bits` lane variables are
// bound (used on record rounds k = 0, 1 and in `port_materialize_fold2`).
// Callers must have already validated/decoded `cached_rec` for every live non-pushed record `g`.
template <bool AllowPushed = true>
BJC_CP_INLINE F128 eval_bound_record_col(const PortSourceDesc& s, const CompactColDesc& col,
                                         const F128* pub_tables, const uint32_t* meta,
                                         const F128* fold_state, const F128* word_lut, uint32_t g,
                                         const DecodedRecord* cached_rec, bool* bad,
                                         uint64_t zero = 0) {
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  const uint32_t w_lo = le - ls;
  if constexpr (AllowPushed) {
    if (col.kind == kFactorPushed) {
      return eval_pushed_bound_unbanked(&s, fold_state, col.lane_window, g, bad, zero);
    }
  }
  if (g >= s.live) {
    return witness_tail(col, pub_tables, meta, fold_state);
  }
  if (col.kind == kFactorRankWeight) {
    return rank_weight(col, meta, pub_tables, g, bad, zero);
  }
  if (col.kind == kFactorWord) {
    if (word_lut == nullptr) {
      *bad = true;
      return {0, 0};
    }
    return eval_word_slice(s, col, fold_state, word_lut, ls, w_lo, s.lane_bits, 0u, g, bad, zero);
  }
  if (cached_rec == nullptr) {
    *bad = true;
    return {0, 0};
  }
  if (col.kind == kFactorDictPtr) {
    const uint32_t ptr_kind = (col.lane_window >> 16) & 0xffu;
    const uint32_t shift = (col.lane_window >> 24) & 0xffu;
    const uint32_t ptr = record_pointer(*cached_rec, ptr_kind, s.ports, bad);
    const uint32_t digit = (ptr >> shift) & col.aux1;
    const uint32_t stride = 1u << w_lo;
    return (w_lo > 0u) ? fold_state[col.data_offset + uint64_t(digit) * stride]
                       : cp_ldg_f128(pub_tables + col.data_offset + digit);
  }
  if (col.kind == kFactorMultiPtr) {
    const uint32_t ptr_kind = (col.lane_window >> 16) & 0xffu;
    const uint32_t num_chunks = (col.lane_window >> 24) & 0xffu;
    const uint32_t ptr = record_pointer(*cached_rec, ptr_kind, s.ports, bad);
    const uint32_t stride = 1u << w_lo;
    F128 acc{0, 0};
BJC_CP_UNROLL1
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t sm = cp_ldg32(meta + col.data_offset + 2u * c);
      const uint32_t off = cp_ldg32(meta + col.data_offset + 2u * c + 1u);
      const uint32_t shift = sm & 0xffu;
      const uint32_t mask = (sm >> 8) & 0xffu;
      const bool in_state = ((sm >> 16) & 0xffu) != 0u;
      const uint32_t digit = (ptr >> shift) & mask;
      const F128 v = in_state ? fold_state[off + uint64_t(digit) * stride]
                              : cp_ldg_f128(pub_tables + off + digit);
      acc = f128_add(acc, v);
    }
    return acc;
  }
  if (col.kind == kFactorFlag) {
    const uint32_t flag_idx = (col.lane_window >> 16) & 0xffffu;
    return cached_rec->local_flavour == flag_idx ? F128{1, 0} : F128{0, 0};
  }
  *bad = true;
  return {0, 0};
}

template <bool RecordConstOnly = false>
BJC_CP_INLINE bool eval_pushed_lane_unbanked(const CompactFamilyRoundArgs& a,
                                             const CompactColDesc& col, uint64_t pair, bool* bad,
                                             F128* lo_out, F128* hi_out, uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t r = a.round;
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  const uint32_t w_lo = le - ls;
  const uint32_t lane_rem = s.lane_bits - 1u - r;
  const uint32_t lane_hi = static_cast<uint32_t>(pair & ((1ull << lane_rem) - 1ull));
  const uint32_t g = static_cast<uint32_t>(pair >> lane_rem);
  const uint32_t port = (col.lane_window >> 16) & 0xffu;
  const bool is_output = ((col.lane_window >> 24) & 0xffu) != 0u;
  (void)lane_hi;
  (void)hi_out;
  if constexpr (!RecordConstOnly) {
    if (r < ls) {
      const uint32_t idx = (lane_hi >> (ls - r - 1u)) & ((1u << w_lo) - 1u);
      *lo_out = eval_pushed_raw(s, port, is_output, idx << ls, g, bad, zero);
      return false;
    }
  }
  if (RecordConstOnly || r >= le) {
    *lo_out = eval_pushed_slice(s, a.fold_state, port, is_output, ls, w_lo, r, 0u, g, bad, zero);
    return false;
  }
  if constexpr (!RecordConstOnly) {
    const uint32_t bound_bits = r - ls;
    const uint32_t rem = le - r - 1u;
    const uint32_t hi_bits_local = lane_hi & ((1u << rem) - 1u);
    const uint32_t hi0 = (hi_bits_local << 1) << bound_bits;
    const uint32_t hi1 = ((hi_bits_local << 1) | 1u) << bound_bits;
    *lo_out =
        eval_pushed_slice(s, a.fold_state, port, is_output, ls, bound_bits, r, hi0, g, bad, zero);
    *hi_out =
        eval_pushed_slice(s, a.fold_state, port, is_output, ls, bound_bits, r, hi1, g, bad, zero);
    return true;
  }
  return false;
}

// Evaluates `(lo, hi)` endpoints of `col` on a lane round (`a.round < a.source.lane_bits`).
// When `RecordConstOnly` is true, the caller guarantees `col_is_lane_record_const(a, col)`.
template <bool RecordConstOnly = false, bool AllowUnbankedPushed = true>
BJC_CP_INLINE bool eval_col_endpoints_lane(const CompactFamilyRoundArgs& a,
                                           const CompactColDesc& col, const F128* word_lut,
                                           uint64_t pair, const DecodedRecord* pair_recs,
                                           bool* bad, F128* lo_out, F128* hi_out,
                                           uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t r = a.round;
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  const uint32_t w_lo = le - ls;

  if (col.kind == kFactorConstOne) {
    *lo_out = {1, 0};
    return false;
  }

  const uint32_t lane_rem = s.lane_bits - 1u - r;
  const uint32_t lane_hi = static_cast<uint32_t>(pair & ((1ull << lane_rem) - 1ull));
  const uint32_t g = static_cast<uint32_t>(pair >> lane_rem);
  (void)lane_hi;
  (void)hi_out;

  if (col.kind == kFactorConstLane) {
    if constexpr (RecordConstOnly) {
      *lo_out = a.fold_state[col.data_offset];
      return false;
    } else {
      return eval_lane_table_pair(a.fold_state + col.data_offset, ls, le, r, lane_hi, lo_out,
                                  hi_out);
    }
  }

  if (col.kind == kFactorSplitEq) {
    const uint32_t half = (col.lane_window >> 24) & 0xffu;
    const F128* lo_pyr = a.pub_tables + col.aux1;
    const F128* hi_pyr = a.pub_tables + col.aux2;
    const uint32_t mask_col_idx = col.aux3;
    const uint64_t lo_idx = (half == 0u) ? 0ull : (uint64_t(g) & ((1ull << half) - 1ull));
    const uint64_t hi_idx = uint64_t(g) >> half;
    const F128 rec_val = f128_mul(cp_ldg_f128(lo_pyr + lo_idx), cp_ldg_f128(hi_pyr + hi_idx), zero);
    if (mask_col_idx == kCompactNone) {
      *lo_out = rec_val;
      return false;
    }
    if (mask_col_idx >= a.num_cols) {
      *bad = true;
      *lo_out = {0, 0};
      return false;
    }
    const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, mask_col_idx);
    if constexpr (RecordConstOnly) {
      *lo_out = f128_mul(rec_val, a.fold_state[mcol.data_offset], zero);
      return false;
    } else {
      const uint32_t mls = mcol.lane_window & 0xffu;
      const uint32_t mle = (mcol.lane_window >> 8) & 0xffu;
      F128 mlo{0, 0}, mhi{0, 0};
      const bool varies =
          eval_lane_table_pair(a.fold_state + mcol.data_offset, mls, mle, r, lane_hi, &mlo, &mhi);
      *lo_out = f128_mul(rec_val, mlo, zero);
      if (!varies) return false;
      *hi_out = f128_mul(rec_val, mhi, zero);
      return true;
    }
  }

  if (col.kind == kFactorTile) {
    *lo_out = tile_eval(a.fold_state, g);
    return false;
  }

  if (col.kind == kFactorPushed) {
    if constexpr (!RecordConstOnly) {
      if (a.active_bank != nullptr && a.bank_pushed_stride != 0ull) {
        if (pair >= a.bank_pushed_stride / 2ull) {
          *bad = true;
          *lo_out = {0, 0};
          return false;
        }
        const uint64_t off = a.bank_pushed_base + uint64_t(col.bank_col) * a.bank_pushed_stride;
        *lo_out = cp_ldg_f128(a.active_bank + off + 2ull * pair);
        *hi_out = cp_ldg_f128(a.active_bank + off + 2ull * pair + 1ull);
        return true;
      }
    }
    if constexpr (AllowUnbankedPushed) {
      return eval_pushed_lane_unbanked<RecordConstOnly>(a, col, pair, bad, lo_out, hi_out, zero);
    }
    return false;
  }

  if (col.kind == kFactorRankWeight) {
    *lo_out = (g < s.live) ? rank_weight(col, a.meta, a.pub_tables, g, bad, zero) : F128{0, 0};
    return false;
  }

  if (col.kind == kFactorDictPtr) {
    const uint32_t stride = 1u << w_lo;
    uint32_t digit = 0u;
    if (g < s.live) {
      const uint32_t ptr_kind = (col.lane_window >> 16) & 0xffu;
      const uint32_t shift = (col.lane_window >> 24) & 0xffu;
      const uint32_t ptr = record_pointer(pair_recs[0], ptr_kind, s.ports, bad);
      digit = (ptr >> shift) & col.aux1;
    }
    if (w_lo == 0u) {
      *lo_out = cp_ldg_f128(a.pub_tables + col.data_offset + digit);
      return false;
    }
    const F128* base = a.fold_state + col.data_offset + uint64_t(digit) * stride;
    if constexpr (RecordConstOnly) {
      *lo_out = base[0];
      return false;
    } else {
      return eval_lane_table_pair(base, ls, le, r, lane_hi, lo_out, hi_out);
    }
  }

  if (col.kind == kFactorMultiPtr) {
    const uint32_t ptr_kind = (col.lane_window >> 16) & 0xffu;
    const uint32_t num_chunks = (col.lane_window >> 24) & 0xffu;
    const uint32_t ptr = (g < s.live) ? record_pointer(pair_recs[0], ptr_kind, s.ports, bad) : 0u;
    const uint32_t stride = 1u << w_lo;
    F128 acc0{0, 0}, acc1{0, 0};
    bool varies = false;
BJC_CP_UNROLL1
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t sm = cp_ldg32(a.meta + col.data_offset + 2u * c);
      const uint32_t off = cp_ldg32(a.meta + col.data_offset + 2u * c + 1u);
      const uint32_t shift = sm & 0xffu;
      const uint32_t mask = (sm >> 8) & 0xffu;
      const bool in_state = ((sm >> 16) & 0xffu) != 0u;
      const uint32_t digit = (ptr >> shift) & mask;
      if (w_lo == 0u) {
        acc0 = f128_add(
            acc0, in_state ? a.fold_state[off + digit] : cp_ldg_f128(a.pub_tables + off + digit));
      } else if constexpr (RecordConstOnly) {
        const F128* base =
            (in_state ? a.fold_state : a.pub_tables) + off + uint64_t(digit) * stride;
        acc0 = f128_add(acc0, base[0]);
      } else {
        const F128* base =
            (in_state ? a.fold_state : a.pub_tables) + off + uint64_t(digit) * stride;
        F128 clo{0, 0}, chi{0, 0};
        varies = eval_lane_table_pair(base, ls, le, r, lane_hi, &clo, &chi);
        acc0 = f128_add(acc0, clo);
        if (varies) acc1 = f128_add(acc1, chi);
      }
    }
    *lo_out = acc0;
    if constexpr (RecordConstOnly) {
      return false;
    } else {
      if (!varies) return false;
      *hi_out = acc1;
      return true;
    }
  }

  if (col.kind == kFactorFlag) {
    if (g >= s.live) {
      *lo_out = {0, 0};
      return false;
    }
    const uint32_t flag_idx = (col.lane_window >> 16) & 0xffffu;
    *lo_out = pair_recs[0].local_flavour == flag_idx ? F128{1, 0} : F128{0, 0};
    return false;
  }

  if (col.kind == kFactorWord) {
    if (g >= s.live) {
      *lo_out = {0, 0};
      return false;
    }
    if (word_lut == nullptr) {
      *bad = true;
      *lo_out = {0, 0};
      return false;
    }
    if (w_lo == 0u) {
      *lo_out = eval_word_slice(s, col, a.fold_state, word_lut, 0u, 0u, r, 0u, g, bad, zero);
      return false;
    }
    if constexpr (!RecordConstOnly) {
      if (r < ls) {
        const uint32_t idx = (lane_hi >> (ls - r - 1u)) & ((1u << w_lo) - 1u);
        *lo_out = eval_word_slice(s, col, a.fold_state, word_lut, ls, 0u, r, idx, g, bad, zero);
        return false;
      }
    }
    if (RecordConstOnly || r >= le) {
      *lo_out = eval_word_slice(s, col, a.fold_state, word_lut, ls, w_lo, r, 0u, g, bad, zero);
      return false;
    }
    if constexpr (!RecordConstOnly) {
      const uint32_t bound_bits = r - ls;
      const uint32_t rem = le - r - 1u;
      const uint32_t hi_bits_local = lane_hi & ((1u << rem) - 1u);
      const uint32_t hi0 = (hi_bits_local << 1) << bound_bits;
      const uint32_t hi1 = ((hi_bits_local << 1) | 1u) << bound_bits;
      *lo_out =
          eval_word_slice(s, col, a.fold_state, word_lut, ls, bound_bits, r, hi0, g, bad, zero);
      *hi_out =
          eval_word_slice(s, col, a.fold_state, word_lut, ls, bound_bits, r, hi1, g, bad, zero);
      return true;
    }
    return false;
  }

  *bad = true;
  *lo_out = {0, 0};
  return false;
}

// Evaluates `(lo, hi)` endpoints of `col` on a record round (`a.round >= a.source.lane_bits`).
// `BankedOnly` omits the `k < 2` unbanked path; `UnbankedOnly` omits the `k >= 2` banked witness
// path (still reading prebanked pushed columns when `a.active_bank != nullptr`).
template <bool BankedOnly = false, bool UnbankedOnly = false>
BJC_CP_INLINE bool eval_col_endpoints_record(const CompactFamilyRoundArgs& a,
                                             const CompactColDesc& col, const F128* word_lut,
                                             uint64_t pair, const DecodedRecord* pair_recs,
                                             bool* bad, F128* lo_out, F128* hi_out,
                                             uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t k = a.round - s.lane_bits;

  if (col.kind == kFactorConstOne) {
    *lo_out = {1, 0};
    return false;
  }

  if (col.kind == kFactorConstLane) {
    *lo_out = a.fold_state[col.data_offset];
    return false;
  }

  if (col.kind == kFactorSplitEq) {
    const uint32_t split_id = (col.lane_window >> 16) & 0xffu;
    const uint32_t half = (col.lane_window >> 24) & 0xffu;
    const uint32_t hi_bits = s.record_bits - half;
    const F128* lo_pyr = a.pub_tables + col.aux1;
    const F128* hi_pyr = a.pub_tables + col.aux2;
    const uint32_t mask_col_idx = col.aux3;
    F128 common = a.fold_state[kStateSplitEqOffset + split_id];
    if (mask_col_idx != kCompactNone) {
      if (mask_col_idx >= a.num_cols) {
        *bad = true;
        *lo_out = {0, 0};
        return false;
      }
      const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, mask_col_idx);
      common = f128_mul(common, a.fold_state[mcol.data_offset], zero);
    }
    F128 scale, a0, a1;
    if (k < half) {
      const uint32_t lo_rem = half - k;
      const uint32_t lo_level_off = (1u << (half + 1u)) - (1u << (lo_rem + 1u));
      const uint32_t lo_pair_bits = lo_rem - 1u;
      const uint64_t lo_pair_mask = (1ull << lo_pair_bits) - 1ull;
      const uint64_t lo_pair = pair & lo_pair_mask;
      const uint64_t hi_idx = pair >> lo_pair_bits;
      scale = f128_mul(common, cp_ldg_f128(hi_pyr + hi_idx), zero);
      a0 = cp_ldg_f128(lo_pyr + lo_level_off + 2ull * lo_pair);
      a1 = cp_ldg_f128(lo_pyr + lo_level_off + 2ull * lo_pair + 1ull);
    } else {
      const uint32_t j = k - half;
      const uint32_t hi_rem = hi_bits - j;
      const uint32_t hi_level_off = (1u << (hi_bits + 1u)) - (1u << (hi_rem + 1u));
      scale = common;
      a0 = cp_ldg_f128(hi_pyr + hi_level_off + 2ull * pair);
      a1 = cp_ldg_f128(hi_pyr + hi_level_off + 2ull * pair + 1ull);
    }
    *lo_out = f128_mul(scale, a0, zero);
    *hi_out = f128_mul(scale, a1, zero);
    return true;
  }

  if (col.kind == kFactorTile) {
    *lo_out = tile_eval(a.fold_state, 2ull * pair);
    *hi_out = tile_eval(a.fold_state, 2ull * pair + 1ull);
    return true;
  }

  if (col.kind == kFactorPushed &&
      (BankedOnly || k >= 2u || (a.active_bank != nullptr && a.bank_pushed_stride != 0ull))) {
    if (a.active_bank == nullptr || pair >= a.bank_pushed_stride / 2ull) {
      *bad = true;
      *lo_out = {0, 0};
      return false;
    }
    const uint64_t off = a.bank_pushed_base + uint64_t(col.bank_col) * a.bank_pushed_stride;
    *lo_out = cp_ldg_f128(a.active_bank + off + 2ull * pair);
    *hi_out = cp_ldg_f128(a.active_bank + off + 2ull * pair + 1ull);
    return true;
  }

  if constexpr (!UnbankedOnly) {
    if (BankedOnly || k >= 2u) {
      const uint64_t active_live = active_live_rows(s.live, k);
      const uint64_t row0 = 2ull * pair;
      const uint64_t row1 = row0 + 1ull;
      if (row0 >= active_live) {
        *lo_out = witness_tail(col, a.pub_tables, a.meta, a.fold_state);
        return false;
      }
      if (a.active_bank == nullptr) {
        *bad = true;
        *lo_out = {0, 0};
        return false;
      }
      const uint64_t col_base = uint64_t(col.bank_col) * a.bank_witness_stride;
      *lo_out = cp_ldg_f128(a.active_bank + col_base + row0);
      *hi_out = (row1 < active_live) ? cp_ldg_f128(a.active_bank + col_base + row1)
                                     : witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      return true;
    }
  }

  if constexpr (!BankedOnly) {
    const uint32_t base = static_cast<uint32_t>(pair << (k + 1u));
    if (col.kind != kFactorPushed && base >= s.live) {
      *lo_out = witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      return false;
    }
    const uint32_t count = (k == 0u) ? 2u : 4u;
    F128 lo{0, 0}, hi{0, 0};
BJC_CP_UNROLL1
    for (uint32_t t = 0u; t < count; ++t) {
      const DecodedRecord* rec_t = (pair_recs != nullptr) ? (pair_recs + t) : nullptr;
      const F128 v = eval_bound_record_col<true>(s, col, a.pub_tables, a.meta, a.fold_state,
                                                 word_lut, base + t, rec_t, bad, zero);
      if (k == 0u || (t & 1u) == 0u) {
        if (t == 0u) lo = v;
        else hi = v;
      } else {
        F128& dst = (t == 1u) ? lo : hi;
        dst = fold_pair(dst, v, *a.record_c0, zero);
      }
    }
    *lo_out = lo;
    *hi_out = hi;
    return true;
  } else {
    (void)word_lut;
    (void)pair_recs;
    return false;
  }
}

// A lane pair needs one record slot. The first two record rounds need two and four
// slots respectively. Banked rounds never touch pair_recs_out.
template <bool RecordOnly = false>
BJC_CP_INLINE bool validate_pair_records(const CompactFamilyRoundArgs& a, uint64_t pair,
                                         DecodedRecord* pair_recs_out) {
  const PortSourceDesc& s = a.source;
  if (s.live == 0u) return true;
  if constexpr (!RecordOnly) {
    if (a.round < s.lane_bits) {
      const uint32_t lane_rem = s.lane_bits - 1u - a.round;
      const uint32_t g = static_cast<uint32_t>(pair >> lane_rem);
      return (g >= s.live) || decode_record(s, g, &pair_recs_out[0]);
    }
  }
  const uint32_t k = a.round - s.lane_bits;
  if (k > 1u) return true;
  const uint32_t count = (k == 0u) ? 2u : 4u;
  const uint32_t base = static_cast<uint32_t>(pair << (k + 1u));
BJC_CP_UNROLL1
  for (uint32_t t = 0u; t < count; ++t) {
    if (base + t < s.live && !decode_record(s, base + t, &pair_recs_out[t])) return false;
  }
  return true;
}

// First pair index whose covered records are all padding (>= source.live).
BJC_CP_INLINE uint64_t live_pair_limit(const PortSourceDesc& s, uint32_t round) {
  if (s.live == 0u) return 0ull;
  if (round < s.lane_bits) {
    return uint64_t(s.live) << (s.lane_bits - 1u - round);
  }
  return active_live_rows(s.live, round - s.lane_bits + 1u);
}

BJC_CP_INLINE bool col_is_dead_zero(const CompactFamilyRoundArgs& a, const CompactColDesc& col) {
  if (col.kind == kFactorTile) {
    const uint32_t k = a.round < a.source.lane_bits ? 0u : a.round - a.source.lane_bits;
    return a.fold_state[kStateTileMetaOffset].lo <= active_live_rows(a.source.live, k);
  }
  // Rank windows are restricted before folding. Pushed values and digit-zero
  // dictionaries can still contribute outside the live witness prefix.
  return col.kind == kFactorFlag || col.kind == kFactorWord || col.kind == kFactorRankWeight;
}

BJC_CP_INLINE bool col_may_vary_lane(const CompactFamilyRoundArgs& a, const CompactColDesc& col) {
  const uint32_t r = a.round;
  if (r >= a.source.lane_bits) return true;
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  switch (col.kind) {
    case kFactorConstOne:
    case kFactorTile:
    case kFactorFlag:
    case kFactorRankWeight:
      return false;
    case kFactorSplitEq: {
      if (col.aux3 == kCompactNone || col.aux3 >= a.num_cols) return false;
      const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, col.aux3);
      const uint32_t mls = mcol.lane_window & 0xffu;
      const uint32_t mle = (mcol.lane_window >> 8) & 0xffu;
      return r >= mls && r < mle;
    }
    default:
      return r >= ls && r < le;
  }
}

// True iff `col` depends only on record index `g` (independent of both `lane_hi` and `x_r`)
// on a lane round `a.round < a.source.lane_bits`.
BJC_CP_INLINE bool col_is_lane_record_const(const CompactFamilyRoundArgs& a,
                                            const CompactColDesc& col) {
  const uint32_t r = a.round;
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  switch (col.kind) {
    case kFactorConstOne:
    case kFactorTile:
    case kFactorFlag:
    case kFactorRankWeight:
      return true;
    case kFactorSplitEq: {
      if (col.aux3 == kCompactNone || col.aux3 >= a.num_cols) return true;
      const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, col.aux3);
      const uint32_t mls = mcol.lane_window & 0xffu;
      const uint32_t mle = (mcol.lane_window >> 8) & 0xffu;
      return (mle <= mls) || (r >= mle);
    }
    case kFactorPushed:
      if (a.active_bank != nullptr && a.bank_pushed_stride != 0ull) return false;
      return (le <= ls) || (r >= le);
    default:
      return (le <= ls) || (r >= le);
  }
}

// Exact sum_{pair = live_limit}^{2^n - 1} eq(v[0..n-1], pair) in O(n) multiplications.
BJC_CP_INLINE F128 eq_tail_sum(const F128* v, uint32_t n, uint64_t live_limit, uint64_t zero = 0) {
  if (live_limit == 0ull) return {1, 0};
  if (n >= 64u || live_limit >= (1ull << n)) return {0, 0};
  F128 acc{0, 0};
  F128 prefix{1, 0};
  for (uint32_t step = n; step > 0u; --step) {
    const uint32_t b = step - 1u;
    const F128 vb = v[b];
    if (((live_limit >> b) & 1ull) == 0ull) {
      acc = f128_add(acc, f128_mul(prefix, vb, zero));
      prefix = f128_mul(prefix, f128_add(F128{1, 0}, vb), zero);
    } else {
      prefix = f128_mul(prefix, vb, zero);
    }
  }
  return f128_add(acc, prefix);
}

BJC_CP_INLINE bool eval_split_eq_dead_tail(const CompactFamilyRoundArgs& a,
                                           const CompactColDesc& col, uint64_t live_limit,
                                           F128* lo_sum, F128* hi_sum, uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  if (col.kind != kFactorSplitEq || col.data_offset == 0u || a.pub_tables == nullptr ||
      a.round < s.lane_bits || a.round >= s.lane_bits + s.record_bits) {
    return false;
  }
  const uint32_t split_id = (col.lane_window >> 16) & 0xffu;
  const uint32_t mask_col_idx = col.aux3;
  F128 common = a.fold_state[kStateSplitEqOffset + split_id];
  if (mask_col_idx != kCompactNone) {
    if (mask_col_idx >= a.num_cols) return false;
    const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, mask_col_idx);
    common = f128_mul(common, a.fold_state[mcol.data_offset], zero);
  }
  const uint32_t k = a.round - s.lane_bits;
  const uint32_t n_rem = s.record_bits - 1u - k;
  const F128* u = a.pub_tables + (col.data_offset - 1u);
  const F128 tail = eq_tail_sum(u + k + 1u, n_rem, live_limit, zero);
  const F128 base = f128_mul(common, tail, zero);
  const F128 uk = u[k];
  *lo_sum = f128_mul(base, f128_add(F128{1, 0}, uk), zero);
  *hi_sum = f128_mul(base, uk, zero);
  return true;
}

BJC_CP_INLINE F128 eval_col_dead_const(const CompactFamilyRoundArgs& a, const CompactColDesc& col,
                                       bool* bad) {
  switch (col.kind) {
    case kFactorConstOne:
      return {1, 0};
    case kFactorConstLane:
      return a.fold_state[col.data_offset];
    case kFactorDictPtr:
    case kFactorMultiPtr:
      return witness_tail(col, a.pub_tables, a.meta, a.fold_state);
    case kFactorFlag:
    case kFactorWord:
    case kFactorRankWeight:
      return {0, 0};
    case kFactorTile:
      if (col_is_dead_zero(a, col)) return {0, 0};
      *bad = true;
      return {0, 0};
    default:
      *bad = true;
      return {0, 0};
  }
}

struct DeadColSampler {
  uint32_t eq_col;

  BJC_CP_INLINE F128 eval(const CompactFamilyRoundArgs& a, uint32_t col_idx, const F128*,
                          uint64_t, uint32_t, const DecodedRecord*, bool* bad,
                          uint64_t) const {
    if (col_idx >= a.num_cols) {
      *bad = true;
      return {0, 0};
    }
    if (col_idx == eq_col) return {1, 0};
    const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
    return eval_col_dead_const(a, col, bad);
  }
};

// Executes one member's post-order bytecode program at `(pair, sample)`.
// `SlotFile` provides `F128 get(uint32_t idx)` and `void set(uint32_t idx, F128 v)`.
template <typename SlotFile, typename ColSampler>
BJC_CP_INLINE F128 eval_member_program_with(const CompactFamilyRoundArgs& a,
                                            const CompactMemberProg& prog, const F128* word_lut,
                                            uint64_t pair, uint32_t sample,
                                            const DecodedRecord* pair_recs, SlotFile& slots,
                                            const ColSampler& col_sampler, bool* bad,
                                            uint64_t zero = 0) {
  if (prog.num_ops == 0u) return {0, 0};
  const uint32_t slot_limit = compact_slot_limit(a.max_slots);
  if (prog.result_slot >= slot_limit) {
    *bad = true;
    return {0, 0};
  }
  BJC_CP_UNROLL1
  for (uint32_t pc = 0u; pc < prog.num_ops; ++pc) {
    const uint32_t w0 = cp_ldg32(a.meta + prog.ops_at + 2u * pc);
    const uint32_t imm = cp_ldg32(a.meta + prog.ops_at + 2u * pc + 1u);
    const uint32_t op = w0 & 0xffu;
    const uint32_t dst = (w0 >> 8) & 0xffu;
    const uint32_t src_a = (w0 >> 16) & 0xffu;
    const uint32_t src_b = (w0 >> 24) & 0xffu;
    if (op == kOpSkipIfColZero) {
      const uint32_t skip = w0 >> 16;
      if (skip == 0u || skip >= prog.num_ops - pc) {
        *bad = true;
        return {0, 0};
      }
    } else if (dst >= slot_limit) {
      *bad = true;
      return {0, 0};
    }
    if (op == kOpSkipIfColZero || op == kOpLoadCol || op == kOpAddCol || op == kOpMulCol) {
      if ((op == kOpAddCol || op == kOpMulCol) && src_a >= slot_limit) {
        *bad = true;
        return {0, 0};
      }
      const F128 col_val =
          col_sampler.eval(a, imm, word_lut, pair, sample, pair_recs, bad, zero);
      if (*bad) return {0, 0};
      if (op == kOpSkipIfColZero) {
        if ((col_val.lo | col_val.hi) == 0ull) pc += (w0 >> 16);
        continue;
      }
      F128 cur;
      if (op == kOpLoadCol) {
        cur = col_val;
      } else if (op == kOpAddCol) {
        cur = f128_add(slots.get(src_a), col_val);
      } else {
        const F128 lhs = slots.get(src_a);
        cur = ((lhs.lo | lhs.hi) == 0ull || (col_val.lo | col_val.hi) == 0ull)
                  ? F128{0, 0}
                  : f128_mul(lhs, col_val, zero);
      }
      slots.set(dst, cur);
      continue;
    }
    F128 res{0, 0};
    if (op == kOpLoadConst) {
      res = cp_ldg_f128(a.pub_tables + imm);
    } else if (op == kOpLoadOne) {
      res = F128{1, 0};
    } else if (op == kOpAdd || op == kOpMul || op == kOpMulConst || op == kOpFmaConst) {
      if (src_a >= slot_limit || ((op == kOpAdd || op == kOpMul) && src_b >= slot_limit)) {
        *bad = true;
        return {0, 0};
      }
      const F128 lhs = slots.get(src_a);
      if (op == kOpFmaConst && (lhs.lo | lhs.hi) == 0ull) continue;
      if (op == kOpAdd) {
        res = f128_add(lhs, slots.get(src_b));
      } else if ((lhs.lo | lhs.hi) != 0ull) {
        const F128 rhs = (op == kOpMul) ? slots.get(src_b) : cp_ldg_f128(a.pub_tables + imm);
        if ((rhs.lo | rhs.hi) != 0ull) {
          res = f128_mul(lhs, rhs, zero);
        }
        if (op == kOpFmaConst) {
          res = f128_add(slots.get(dst), res);
        }
      }
    } else if (op == kOpGroupFlagsPrefix) {
      const uint32_t count = src_b;
      if (count < 2u || count > kCompactMaxGroupFlags) {
        *bad = true;
        return {0, 0};
      }
      const uint32_t eq_col = cp_ldg32(a.meta + imm);
      const uint32_t coeffs_off = cp_ldg32(a.meta + imm + 1u);
      F128 prefix_sum{0, 0};
      const uint32_t total_steps = count + (eq_col != kCompactNone ? 1u : 0u);
      BJC_CP_UNROLL1
      for (uint32_t i = 0u; i < total_steps; ++i) {
        const uint32_t cidx = (i < count) ? cp_ldg32(a.meta + imm + 2u + i) : eq_col;
        const F128 fi =
            col_sampler.eval(a, cidx, word_lut, pair, sample, pair_recs, bad, zero);
        if (*bad) return {0, 0};
        if (i == 0u) {
          prefix_sum = fi;
        } else if (i < count) {
          if ((fi.lo | fi.hi) != 0ull) {
            if ((prefix_sum.lo | prefix_sum.hi) != 0ull) {
              const F128 prod = f128_mul(fi, prefix_sum, zero);
              res = f128_add(res, f128_mul(cp_ldg_f128(a.pub_tables + coeffs_off + i - 1u), prod,
                                           zero));
            }
            prefix_sum = f128_add(prefix_sum, fi);
          }
        } else {
          res = f128_mul(fi, res, zero);
        }
      }
    } else {
      *bad = true;
      return {0, 0};
    }
    if (*bad) return {0, 0};
    slots.set(dst, res);
  }
  return slots.get(prog.result_slot);
}

// Fast-path bytecode interpreter when prologue verified the program, every active column fits
// in the warp shared cache, and no column evaluation faulted (`!warp_has_bad`).
template <typename SlotFile, typename FastColSampler>
BJC_CP_INLINE F128 eval_member_program_cached(const uint32_t* meta, const F128* pub_tables,
                                              const CompactMemberProg& prog, uint32_t sample,
                                              SlotFile& slots, const FastColSampler& col_sampler,
                                              uint64_t zero, const uint32_t* words) {
  if (prog.num_ops == 0u) return {0, 0};
  // A staged instruction may live in shared memory. Group payloads stay in meta.
  BJC_CP_UNROLL1
  for (uint32_t pc = 0u; pc < prog.num_ops; ++pc) {
    const uint32_t w0 = words[2u * pc];
    const uint32_t imm = words[2u * pc + 1u];
    const uint32_t op = w0 & 0xffu;
    if (op == kOpSkipIfColZero) {
      const F128 col_val = col_sampler.eval(imm, sample);
      if ((col_val.lo | col_val.hi) == 0ull) {
        pc += (w0 >> 16);
      }
      continue;
    }
    uint32_t dst = (w0 >> 8) & 0xffu;
    const uint32_t src_a = (w0 >> 16) & 0xffu;
    const uint32_t src_b = (w0 >> 24) & 0xffu;
    bool accum = false;
    F128 res{0, 0};
    if (op == kOpLoadCol || op == kOpAddCol || op == kOpMulCol) {
      const F128 lhs = (op == kOpLoadCol) ? F128{0, 0} : slots.get(src_a);
      if (op != kOpMulCol || (lhs.lo | lhs.hi) != 0ull) {
        const F128 col_val = col_sampler.eval(imm, sample);
        if (op == kOpLoadCol) {
          res = col_val;
        } else if (op == kOpAddCol) {
          res = f128_add(lhs, col_val);
        } else if ((col_val.lo | col_val.hi) != 0ull) {
          res = f128_mul(lhs, col_val, zero);
        }
      }
      while (pc + 1u < prog.num_ops) {
        const uint32_t nw0 = words[2u * (pc + 1u)];
        const uint32_t nop = nw0 & 0xffu;
        const uint32_t ndst = (nw0 >> 8) & 0xffu;
        const uint32_t nsrc_a = (nw0 >> 16) & 0xffu;
        if (nop != kOpMulCol && nop != kOpAddCol) break;
        if (ndst != dst || nsrc_a != dst) break;
        ++pc;
        if (nop == kOpAddCol || (res.lo | res.hi) != 0ull) {
          const F128 nval = col_sampler.eval(words[2u * pc + 1u], sample);
          if (nop == kOpAddCol) {
            res = f128_add(res, nval);
          } else {
            res = ((nval.lo | nval.hi) == 0ull) ? F128{0, 0} : f128_mul(res, nval, zero);
          }
        }
      }
      if (pc + 1u < prog.num_ops) {
        const uint32_t nw0 = words[2u * (pc + 1u)];
        const uint32_t nop = nw0 & 0xffu;
        const uint32_t ndst = (nw0 >> 8) & 0xffu;
        const uint32_t nsrc_a = (nw0 >> 16) & 0xffu;
        if (nop == kOpMulConst && ndst == dst && nsrc_a == dst) {
          ++pc;
          if ((res.lo | res.hi) != 0ull) {
            const F128 c = cp_ldg_f128(pub_tables + words[2u * pc + 1u]);
            res = ((c.lo | c.hi) == 0ull) ? F128{0, 0} : f128_mul(res, c, zero);
          }
        }
      }
      if (pc + 1u < prog.num_ops) {
        const uint32_t nw0 = words[2u * (pc + 1u)];
        const uint32_t nop = nw0 & 0xffu;
        const uint32_t ndst = (nw0 >> 8) & 0xffu;
        const uint32_t nsrc_a = (nw0 >> 16) & 0xffu;
        const uint32_t nsrc_b = (nw0 >> 24) & 0xffu;
        const uint32_t nimm = words[2u * (pc + 1u) + 1u];
        const bool fuse_fma = (nop == kOpFmaConst && nsrc_a == dst && ndst != dst && nsrc_b != 0u);
        const bool fuse_add =
            (nop == kOpAdd && ndst != dst && nimm != 0u &&
             ((ndst == nsrc_a && nsrc_b == dst) || (ndst == nsrc_b && nsrc_a == dst)));
        if (fuse_fma || fuse_add) {
          ++pc;
          if ((res.lo | res.hi) == 0ull) continue;
          if (fuse_fma) {
            const F128 c = cp_ldg_f128(pub_tables + nimm);
            if ((c.lo | c.hi) == 0ull) continue;
            res = f128_mul(res, c, zero);
          }
          dst = ndst;
          accum = true;
        }
      }
    } else if (op == kOpLoadConst) {
      res = cp_ldg_f128(pub_tables + imm);
    } else if (op == kOpLoadOne) {
      res = {1, 0};
    } else if (op == kOpAdd || op == kOpMul || op == kOpMulConst || op == kOpFmaConst) {
      const F128 lhs = slots.get(src_a);
      if (op == kOpAdd) {
        res = f128_add(lhs, slots.get(src_b));
      } else {
        if ((lhs.lo | lhs.hi) == 0ull) {
          if (op == kOpFmaConst) continue;
        } else {
          const F128 rhs = (op == kOpMul) ? slots.get(src_b) : cp_ldg_f128(pub_tables + imm);
          if ((rhs.lo | rhs.hi) == 0ull) {
            if (op == kOpFmaConst) continue;
          } else {
            res = f128_mul(lhs, rhs, zero);
          }
        }
        accum = (op == kOpFmaConst);
      }
    } else if (op == kOpGroupFlagsPrefix) {
      const uint32_t count = src_b;
      const uint32_t eq_col = cp_ldg32(meta + imm);
      const uint32_t coeffs_off = cp_ldg32(meta + imm + 1u);
      F128 prefix_sum{0, 0};
      const uint32_t total_steps = count + (eq_col != kCompactNone ? 1u : 0u);
      BJC_CP_UNROLL1
      for (uint32_t i = 0u; i < total_steps; ++i) {
        const uint32_t cidx = (i < count) ? cp_ldg32(meta + imm + 2u + i) : eq_col;
        const F128 fi = col_sampler.eval(cidx, sample);
        if (i == 0u) {
          prefix_sum = fi;
        } else if (i < count) {
          if ((fi.lo | fi.hi) != 0ull) {
            if ((prefix_sum.lo | prefix_sum.hi) != 0ull) {
              const F128 prod = f128_mul(fi, prefix_sum, zero);
              res = f128_add(res, f128_mul(cp_ldg_f128(pub_tables + coeffs_off + i - 1u), prod,
                                           zero));
            }
            prefix_sum = f128_add(prefix_sum, fi);
          }
        } else {
          res = f128_mul(fi, res, zero);
        }
      }
    } else {
      continue;
    }
    if (accum) {
      slots.add_to(dst, res);
    } else {
      slots.set(dst, res);
    }
  }
  return slots.get(prog.result_slot);
}

BJC_CP_INLINE bool valid_bank_column(const CompactColDesc& col, uint32_t index, bool pushed) {
  return col.bank_col == index && (col.kind == kFactorPushed) == pushed &&
         (pushed || (col.kind >= kFactorDictPtr && col.kind <= kFactorRankWeight));
}

BJC_CP_INLINE bool materialize_src_pushed_valid(const CompactMaterializeFold2Args& a,
                                                uint64_t pushed_rows) {
  if (a.src_pushed_bank == nullptr || a.num_pushed_cols == 0u) return true;
  return a.src_pushed_bank != a.dst_bank &&
         (a.src_pushed_steps == 1u || a.src_pushed_steps == 2u) &&
         a.src_pushed_steps <= a.fold_steps &&
         a.src_pushed_stride >= (pushed_rows << a.src_pushed_steps);
}

BJC_CP_INLINE F128 eval_materialize_pushed_from_bank(const CompactMaterializeFold2Args& a,
                                                     const CompactColDesc& col, uint64_t j,
                                                     F128 w00, F128 w10, F128 w01, F128 w11,
                                                     F128 c0, F128 c1, uint64_t zero = 0) {
  const uint64_t sbase = uint64_t(col.bank_col) * a.src_pushed_stride;
  if (a.src_pushed_steps == 1u) {
    const F128 ch = (a.fold_steps == 1u) ? c0 : c1;
    return fold_pair(a.src_pushed_bank[sbase + 2ull * j],
                     a.src_pushed_bank[sbase + 2ull * j + 1ull], ch, zero);
  }
  const uint64_t o = sbase + 4ull * j;
  F128Accumulator acc{};
  acc.add(w00, cp_ldg_f128(a.src_pushed_bank + o), zero);
  acc.add(w10, cp_ldg_f128(a.src_pushed_bank + o + 1ull), zero);
  acc.add(w01, cp_ldg_f128(a.src_pushed_bank + o + 2ull), zero);
  acc.add(w11, cp_ldg_f128(a.src_pushed_bank + o + 3ull), zero);
  return acc.reduce();
}

BJC_CP_INLINE bool pushed_prebank_valid(const CompactPushedPrebankArgs& a, uint64_t* dst_rows_out) {
  const PortSourceDesc& s = a.source;
  if (!source_dims_valid(s) || a.meta == nullptr || a.is_fold > 1u) return false;
  if (a.num_pushed_cols == 0u) {
    *dst_rows_out = 0ull;
    return true;
  }
  if (a.dst_bank == nullptr) return false;
  if (a.is_fold == 0u) {
    if (a.round > s.lane_bits || a.fold_state == nullptr || s.prefix == nullptr ||
        s.prefix_slot >= s.prefix_fields) {
      return false;
    }
    const uint64_t dst_rows = 1ull << (s.lane_bits + s.record_bits - a.round);
    if (a.dst_stride < dst_rows) return false;
    *dst_rows_out = dst_rows;
    return true;
  }
  if (a.round >= s.lane_bits + s.record_bits || a.src_bank == nullptr ||
      a.src_bank == a.dst_bank || a.challenge == nullptr) {
    return false;
  }
  const uint64_t dst_rows = 1ull << (s.lane_bits + s.record_bits - 1u - a.round);
  if (a.src_stride < 2ull * dst_rows || a.dst_stride < dst_rows) return false;
  *dst_rows_out = dst_rows;
  return true;
}

BJC_CP_INLINE F128 eval_pushed_prebank_init(const CompactPushedPrebankArgs& a,
                                            const CompactColDesc& col, const F128* eq_lane,
                                            uint64_t j, bool* bad, uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t port = (col.lane_window >> 16) & 0xffu;
  const bool is_output = ((col.lane_window >> 24) & 0xffu) != 0u;
  const uint32_t rem_lane = s.lane_bits - a.round;
  const uint32_t lane_hi = static_cast<uint32_t>(j & ((1ull << rem_lane) - 1ull));
  const uint32_t g = static_cast<uint32_t>(j >> rem_lane);
  if (a.round == 0u) {
    return eval_pushed_raw(s, port, is_output, lane_hi, g, bad, zero);
  }
  const uint32_t bound_cnt = 1u << a.round;
  F128Accumulator acc{};
  BJC_CP_UNROLL1
  for (uint32_t q = 0u; q < bound_cnt; ++q) {
    const uint32_t lane = q | (lane_hi << a.round);
    const F128 v = eval_pushed_raw(s, port, is_output, lane, g, bad, zero);
    if ((v.lo | v.hi) != 0ull) {
      acc.add(eq_lane[q], v, zero);
    }
  }
  return acc.reduce();
}

// Evaluates one column row in `port_materialize_fold2` (`fold_steps` in {0, 1, 2}),
// reusing pre-decoded records when `cached_recs != nullptr`.
template <bool PushedOnly = false>
BJC_CP_INLINE F128 eval_materialize_row_cached(const CompactMaterializeFold2Args& a,
                                               const CompactColDesc& col, const F128* word_lut,
                                               uint64_t j, const DecodedRecord* cached_recs,
                                               F128 w00, F128 w10, F128 w01, F128 w11, F128 c0,
                                               bool* bad, uint64_t zero = 0) {
  const PortSourceDesc& s = a.source;
  const uint32_t count = 1u << a.fold_steps;
  const uint32_t base = static_cast<uint32_t>(j << a.fold_steps);
  const auto eval_one = [&](uint32_t t) -> F128 {
    if constexpr (PushedOnly) {
      const uint32_t ls = col.lane_window & 0xffu;
      const uint32_t le = (col.lane_window >> 8) & 0xffu;
      const uint32_t port = (col.lane_window >> 16) & 0xffu;
      const bool is_output = ((col.lane_window >> 24) & 0xffu) != 0u;
      return eval_pushed_slice(s, a.fold_state, port, is_output, ls, le - ls, s.lane_bits, 0u,
                               base + t, bad, zero);
    } else {
      const DecodedRecord* rec_t =
          (cached_recs != nullptr && base + t < s.live) ? &cached_recs[t] : nullptr;
      return eval_bound_record_col<false>(s, col, a.pub_tables, a.meta, a.fold_state, word_lut,
                                          base + t, rec_t, bad, zero);
    }
  };
  if (a.fold_steps == 2u) {
    F128Accumulator acc{};
    BJC_CP_UNROLL1
    for (uint32_t t = 0u; t < 4u; ++t) {
      const F128 v = eval_one(t);
      if ((v.lo | v.hi) != 0ull) {
        const F128 w = (t == 0u) ? w00 : (t == 1u ? w10 : (t == 2u ? w01 : w11));
        acc.add(w, v, zero);
      }
    }
    return acc.reduce();
  }
  F128 acc{0, 0};
  F128 v0{0, 0};
BJC_CP_UNROLL1
  for (uint32_t t = 0u; t < count; ++t) {
    const F128 v = eval_one(t);
    if (a.fold_steps == 0u) {
      acc = v;
    } else if (t == 0u) {
      v0 = v;
    } else {
      acc = fold_pair(v0, v, c0, zero);
    }
  }
  return acc;
}

// Evaluates one sender endpoint field at `(l*, g*)` in `port_sender_endpoint`.
BJC_CP_INLINE F128 eval_sender_field(const CompactSenderEndpointArgs& a, uint32_t field_idx,
                                     bool* bad, uint64_t zero = 0) {
  const uint32_t col_idx = a.meta[a.fields_at + 2u * field_idx];
  const uint32_t const_off = a.meta[a.fields_at + 2u * field_idx + 1u];
  if (col_idx >= a.num_cols) {
    *bad = true;
    return {0, 0};
  }
  const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
  F128 val{0, 0};
  switch (col.kind) {
    case kFactorConstOne:
      val = {1, 0};
      break;
    case kFactorConstLane:
      val = a.fold_state[col.data_offset];
      break;
    case kFactorSplitEq: {
      const uint32_t split_id = (col.lane_window >> 16) & 0xffu;
      val = a.fold_state[kStateSplitEqOffset + split_id];
      if (col.aux3 != kCompactNone) {
        if (col.aux3 >= a.num_cols) {
          *bad = true;
          return {0, 0};
        }
        const CompactColDesc mcol = load_col_desc(a.meta, a.cols_at, col.aux3);
        val = f128_mul(val, a.fold_state[mcol.data_offset], zero);
      }
      break;
    }
    case kFactorTile:
      val = (a.live == 0u) ? F128{0, 0} : a.fold_state[kStateTileBOffset];
      break;
    case kFactorPushed:
      if (a.final_bank == nullptr) {
        *bad = true;
        return {0, 0};
      }
      val = a.final_bank[a.bank_pushed_base + uint64_t(col.bank_col) * a.bank_pushed_stride];
      break;
    case kFactorRankWeight:
    case kFactorDictPtr:
    case kFactorMultiPtr:
    case kFactorFlag:
    case kFactorWord:
      if (a.live == 0u) {
        val = witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      } else {
        if (a.final_bank == nullptr) {
          *bad = true;
          return {0, 0};
        }
        val = a.final_bank[uint64_t(col.bank_col) * a.bank_witness_stride];
      }
      break;
    default:
      *bad = true;
      return {0, 0};
  }
  if (const_off != kCompactNone) {
    if (a.pub_tables == nullptr) {
      *bad = true;
      return {0, 0};
    }
    const uint32_t lanes = 1u << a.lane_bits;
    for (uint32_t l = 0u; l < lanes; ++l) {
      val = f128_add(val, f128_mul(a.fold_state[kStateEqLaneOffset + l],
                                   a.pub_tables[const_off + l], zero));
    }
  }
  return val;
}

}  // namespace compact_ports
}  // namespace bjc

#undef BJC_CP_INLINE
#undef BJC_CP_UNROLL1
