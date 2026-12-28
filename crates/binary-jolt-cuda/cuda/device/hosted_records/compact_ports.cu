// CUDA device kernels and launchers for the compact port kernels.

#include "../launch.cuh"
#include "compact_ports.cuh"

namespace bjg {
namespace compact_ports {

using namespace bjc::compact_ports;

constexpr unsigned kWarpSize = 32;
static_assert(kCompactPortStride == kWarpSize);
constexpr uint32_t kCachedCols = 128;
constexpr uint32_t kLaneCachedCols = 112;
constexpr uint32_t kLaneVaryCols = 24;
constexpr uint32_t kRemapWords = kCompactRemapCols / kWarpSize;
constexpr uint32_t kGateWords = kCompactRemapCols / sizeof(uint32_t);
constexpr uint8_t kUncachedSlot = 0xffu;
constexpr uint8_t kUnusedFlavour = 0xfeu;
constexpr uint8_t kUncondFlavour = 0xffu;
constexpr uint8_t kMaxSkipFlavours = 64u;
constexpr uint8_t kDeadZero = 0u;
constexpr uint8_t kDeadConst = 1u;
constexpr uint8_t kDeadLin = 2u;
constexpr uint8_t kDeadOther = 3u;
constexpr uint8_t kInvalidColumn = 4u;
constexpr uint32_t kRegAcc = 2u;
constexpr uint32_t kRoundStaticBytes = 1088u;
constexpr uint32_t kSmemPoolBytes = 96u * 1024u;
constexpr uint32_t kStage4BlockDynSmem = 24u * 1024u - kRoundStaticBytes;
constexpr uint32_t kStage3BlockDynSmem = 32u * 1024u - kRoundStaticBytes;
constexpr uint32_t kMaxRoundDynSmem = 48u * 1024u - kRoundStaticBytes;
// Raw cached columns are below kCompactRemapCols; private staged ops carry direct cache offsets.
constexpr uint32_t kDirectColumn = 1u << 31;
constexpr uint32_t kRecordConstant = 1u << 30;

static_assert(kCompactHotSlots == 8 && kCompactMaxSlots == 24 && kCompactMaxSlots <= 32u);
static_assert(kCachedCols == 128 && kLaneCachedCols == 112 && kLaneVaryCols == 24);
static_assert(kCompactRemapCols == 256 && kRemapWords == 8 && kGateWords == 64);
static_assert(kCompactRemapCols <= kCompactActiveColsMask);
static_assert(kCachedCols < kUncachedSlot && kLaneVaryCols * 8u < kUncachedSlot);
static_assert(kRegAcc <= kCompactLaneMembers);
static_assert((kDirectColumn & 0x00ffffffu) == 0u && (kRecordConstant & 0x00ffffffu) == 0u &&
              kDirectColumn != kRecordConstant);
static_assert(sizeof(bjg::F128) == 16 && alignof(bjg::F128) == 16);
static_assert(sizeof(DecodedRecord) == 20 && alignof(DecodedRecord) == 4);

// Lane tiles share record-constant columns. Record tiles pack multiple pairs per
// warp when the evaluated width fits; all tiles keep the first kRegAcc member
// accumulators and hot slots in registers and overflow members/cold slots in SMEM.
template <bool IsLane, unsigned SubWidth, unsigned Warps, unsigned MaxMembers, bool HasCold>
struct RoundTile {
  static constexpr bool is_lane = IsLane;
  static constexpr unsigned samples = SubWidth;
  static constexpr unsigned acc_samples = SubWidth;
  static constexpr unsigned pairs = kWarpSize / SubWidth;
  static constexpr unsigned lane_pair_bits = 3u;
  static constexpr unsigned warps = Warps;
  static constexpr unsigned threads = warps * kWarpSize;
  static constexpr unsigned records = IsLane ? 1u : 4u;
  static constexpr unsigned max_members = MaxMembers;
  static constexpr uint32_t max_cached_cols = IsLane ? kLaneCachedCols : kCachedCols;
  static constexpr uint32_t smem_limit = (Warps == 4u) ? kStage3BlockDynSmem : kMaxRoundDynSmem;
  static constexpr uint32_t stage_ops = kCompactStageOps;
  static constexpr bool has_cold = HasCold;
  static constexpr unsigned min_blocks_per_sm = 512u / threads;
  static constexpr uint32_t max_eval_x = (SubWidth == 32u) ? 32u : (SubWidth + 1u);

  static_assert(Warps == 1u || Warps == 2u || Warps == 4u);
  static_assert(SubWidth == 4u || SubWidth == 8u || SubWidth == 16u || SubWidth == 32u);
  static_assert(samples * pairs == kWarpSize);
  static_assert(!IsLane || (SubWidth == kCompactLaneSamples && pairs == (1u << lane_pair_bits)));
  static_assert(max_members <= kCompactMaxFusedMembers);

  __host__ __device__ static bool fits(const CompactFamilyRoundArgs& a) {
    const bool skip_one = compact_skip_sample_one(a.max_active_cols);
    const uint32_t eval_max = compact_eval_width(a.max_width, skip_one);
    return (!IsLane || a.round < a.source.lane_bits) && eval_max <= samples &&
           a.num_members <= max_members &&
           (HasCold || (a.max_slots != 0u && a.max_slots <= kCompactHotSlots));
  }
};

template <unsigned Warps, bool HasCold>
using LaneTile = RoundTile<true, kCompactLaneSamples, Warps, kCompactLaneMembers, HasCold>;
using LaneTileHot4W = LaneTile<4, false>;
using LaneTileHot2W = LaneTile<2, false>;
using LaneTileCold4W = LaneTile<4, true>;
using LaneTileCold2W = LaneTile<2, true>;
using LaneTileCold1W = LaneTile<1, true>;
using RecTile4Hot4W = RoundTile<false, 4, 4, kCompactMaxFusedMembers, false>;
using RecTile4Hot = RoundTile<false, 4, 2, kCompactMaxFusedMembers, false>;
using RecTile4Cold = RoundTile<false, 4, 2, kCompactMaxFusedMembers, true>;
using RecTile8Hot4W = RoundTile<false, 8, 4, kCompactMaxFusedMembers, false>;
using RecTile8Hot = RoundTile<false, 8, 2, kCompactMaxFusedMembers, false>;
using RecTile8Cold = RoundTile<false, 8, 2, kCompactMaxFusedMembers, true>;
using RecTile16Hot4W = RoundTile<false, 16, 4, kCompactMaxFusedMembers, false>;
using RecTile16Hot = RoundTile<false, 16, 2, kCompactMaxFusedMembers, false>;
using RecTile16Cold4W = RoundTile<false, 16, 4, kCompactMaxFusedMembers, true>;
using RecTile16Cold = RoundTile<false, 16, 2, kCompactMaxFusedMembers, true>;
using RecTile32Hot4W = RoundTile<false, 32, 4, kCompactMaxFusedMembers, false>;
using RecTile32Cold4W = RoundTile<false, 32, 4, kCompactMaxFusedMembers, true>;
using RecTile32Hot = RoundTile<false, 32, 2, kCompactMaxFusedMembers, false>;
using RecTile32Cold = RoundTile<false, 32, 2, kCompactMaxFusedMembers, true>;

// The second cache holds the third stripe across both interpreter passes.
template <typename Owner>
struct Rec32TriplesTile : Owner {
  static constexpr unsigned pairs = 2u;
  static constexpr unsigned half = kWarpSize / 3u;
  static constexpr unsigned primary = 2u * half;
  static constexpr unsigned acc_samples = primary;
  static constexpr uint32_t smem_limit = kMaxRoundDynSmem;
  static_assert(RecTile16Cold::samples < primary && primary + half <= kWarpSize);
  static_assert(Owner::samples == kWarpSize);

  __host__ __device__ static bool fits(const CompactFamilyRoundArgs& a) {
    const bool skip_one = compact_skip_sample_one(a.max_active_cols);
    const uint32_t width = compact_eval_width(a.max_width, skip_one);
    return a.round >= a.source.lane_bits && a.pairs >= kCompactStagePairs &&
           width > RecTile16Cold::samples && width <= primary && Owner::fits(a);
  }

  // Lanes 20..29 supply samples 0..9 on the first pass and 10..19 on the second.
  __device__ static bjc::F128 fold(bjc::F128 val, unsigned lane, unsigned first) {
    const unsigned src = (primary + lane - first) & (kWarpSize - 1u);
    const bjc::F128 extra{__shfl_sync(0xffffffffu, val.lo, src),
                          __shfl_sync(0xffffffffu, val.hi, src)};
    return lane - first < half ? bjc::f128_add(val, extra) : val;
  }
};

using Rec32TriplesHot = Rec32TriplesTile<RecTile32Hot4W>;
using Rec32Triples = Rec32TriplesTile<RecTile32Cold4W>;

struct RoundProgram {
  CompactMemberProg prog;
  const uint32_t* words;
};

struct RegAcc {
  bjc::F128 v0{0, 0}, v1{0, 0};

  __device__ __forceinline__ void add(uint32_t mi, bjc::F128 v) {
    if (mi == 0u) v0 = bjc::f128_add(v0, v);
    else v1 = bjc::f128_add(v1, v);
  }

  __device__ __forceinline__ bjc::F128 get(uint32_t mi) const {
    return (mi == 0u) ? v0 : v1;
  }
};

struct RoundSmemLayout {
  uint32_t cached_cols;
  uint32_t vary_cols;
  uint32_t lane_dep_cols;
  uint32_t lane_shift;
  uint32_t recs_per_tile;
  uint32_t lo_entries_per_warp;
  uint32_t cold_slots;
  uint32_t word_lut_off;
  uint32_t cold_off;
  uint32_t acc_off;
  uint32_t lo_off;
  uint32_t hi_off;
  uint32_t recs_off;
  uint32_t program_off;
  uint32_t total_bytes;
};

template <typename Tile>
__host__ __device__ __forceinline__ RoundSmemLayout
compute_round_smem_layout(const CompactFamilyRoundArgs& a) {
  const bool banked_round = !Tile::is_lane && (a.round >= a.source.lane_bits + 2u);
  const bool has_word_lut =
      !banked_round && (a.word_lut_offset != kCompactNone && a.pub_tables != nullptr);
  const uint32_t max_active = a.max_active_cols & kCompactActiveColsMask;
  const uint32_t max_vary_enc = (a.max_active_cols >> kCompactVaryColsShift) & kCompactActiveColsMask;
  const uint32_t max_lane_dep_enc =
      (a.max_active_cols >> kCompactLaneDepColsShift) & kCompactActiveColsMask;
  const uint32_t active = (max_active != 0u && max_active < a.num_cols) ? max_active : a.num_cols;
  const uint32_t cc = (active < Tile::max_cached_cols) ? active : Tile::max_cached_cols;
  uint32_t vc = Tile::is_lane ? ((cc < kLaneVaryCols) ? cc : kLaneVaryCols) : cc;
  uint32_t ld = Tile::is_lane ? cc : 0u;
  uint32_t lane_shift = 0u;
  uint32_t recs_per_tile = Tile::pairs;
  uint32_t lo_entries_per_warp = cc * Tile::pairs;
  if constexpr (Tile::is_lane) {
    if (max_vary_enc != 0u && (max_vary_enc - 1u) < vc) {
      vc = max_vary_enc - 1u;
    }
    if (max_lane_dep_enc != 0u && (max_lane_dep_enc - 1u) < ld) {
      ld = max_lane_dep_enc - 1u;
    }
    const uint32_t lane_rem =
        (a.round < a.source.lane_bits) ? (a.source.lane_bits - 1u - a.round) : 0u;
    lane_shift = (lane_rem < Tile::lane_pair_bits) ? lane_rem : Tile::lane_pair_bits;
    recs_per_tile = Tile::pairs >> lane_shift;
    lo_entries_per_warp = cc * recs_per_tile + ld * (Tile::pairs - recs_per_tile);
  }
  const uint32_t cold = Tile::has_cold ? compact_slot_limit(a.max_slots) - kCompactHotSlots : 0u;
  const uint32_t overflow_members = (a.num_members > kRegAcc) ? (a.num_members - kRegAcc) : 0u;
  uint32_t off = 0u;
  const uint32_t word_lut_off = off;
  if (has_word_lut) {
    off += kCompactWordLutFields * uint32_t(sizeof(bjc::F128));
  }
  const uint32_t cold_off = off;
  off += cold * Tile::threads * uint32_t(sizeof(bjg::F128));
  const uint32_t acc_off = off;
  off += Tile::warps * overflow_members * Tile::acc_samples * uint32_t(sizeof(bjg::F128));
  const uint32_t lo_off = off;
  off += Tile::warps * lo_entries_per_warp * uint32_t(sizeof(bjg::F128));
  const uint32_t hi_off = off;
  off += Tile::warps * vc * Tile::pairs * uint32_t(sizeof(bjg::F128));
  const uint32_t recs_off = off;
  if (!banked_round) {
    const uint32_t rec_slots = Tile::is_lane ? recs_per_tile : Tile::pairs;
    off += Tile::warps * rec_slots * Tile::records * uint32_t(sizeof(DecodedRecord));
  }
  // Reserve scratch after `lo_off` for both prologue scan (>= 512 B) and epilogue reg reduction.
  const uint32_t epilogue_bytes = Tile::warps * Tile::acc_samples * uint32_t(sizeof(bjg::F128));
  const uint32_t scratch_min = (epilogue_bytes > 512u) ? epilogue_bytes : 512u;
  if (off - lo_off < scratch_min) {
    off = lo_off + scratch_min;
  }
  const uint32_t program_off = (off + 15u) & ~15u;
  uint32_t total_bytes = program_off;
  if (Tile::warps > 1u && a.pairs >= kCompactStagePairs && program_off < Tile::smem_limit) {
    const uint32_t headers = sizeof(RoundProgram) * a.num_members;
    const uint32_t request = headers + sizeof(CompactOp) * Tile::stage_ops;
    // Cap optional program staging at the tile's 16W (full) or 12W (3/4) SMEM occupancy tier.
    constexpr uint32_t kFullOccCap = kSmemPoolBytes / Tile::min_blocks_per_sm - kRoundStaticBytes;
    constexpr uint32_t kThreeQtrCap =
        kSmemPoolBytes / ((Tile::min_blocks_per_sm * 3u) / 4u) - kRoundStaticBytes;
    uint32_t stage_cap = Tile::smem_limit;
    if (program_off <= kFullOccCap) {
      stage_cap = kFullOccCap;
    } else if (program_off <= kThreeQtrCap) {
      stage_cap = kThreeQtrCap;
    } else if (program_off <= kStage4BlockDynSmem) {
      stage_cap = kStage4BlockDynSmem;
    }
    if (stage_cap > Tile::smem_limit) stage_cap = Tile::smem_limit;
    const uint32_t room = stage_cap - program_off;
    if (room >= headers) total_bytes += (request < room) ? request : room;
  }
  return {cc, vc, ld, lane_shift, recs_per_tile, lo_entries_per_warp, cold, word_lut_off, cold_off,
          acc_off, lo_off, hi_off, recs_off, program_off, total_bytes};
}

__device__ __forceinline__ RoundProgram global_program(const CompactFamilyRoundArgs& a,
                                                       uint32_t mi) {
  const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, mi);
  return {prog, prog.num_ops ? a.meta + prog.ops_at : a.meta};
}

// Warp zero scans the columns concurrently. Only complete programs are staged.
template <typename Tile>
__device__ __forceinline__ void stage_programs(const CompactFamilyRoundArgs& a,
                                              RoundProgram* programs, uint32_t bytes) {
  if constexpr (Tile::warps > 1u) {
    const unsigned worker = threadIdx.x - kWarpSize;
    uint32_t* out = reinterpret_cast<uint32_t*>(programs + a.num_members);
    uint32_t remaining = (bytes - a.num_members * sizeof(RoundProgram)) / sizeof(CompactOp);
    for (uint32_t mi = 0; mi < a.num_members; ++mi) {
      RoundProgram p = global_program(a, mi);
      if (p.prog.num_ops <= remaining) {
        const uint32_t n = 2u * p.prog.num_ops;
        for (uint32_t i = worker; i < n; i += Tile::threads - kWarpSize) {
          out[i] = cp_ldg32(p.words + i);
        }
        p.words = out;
        out += n;
        remaining -= p.prog.num_ops;
      }
      if (worker == 0u) programs[mi] = p;
    }
  }
}

struct RoundLayoutPacked {
  uint16_t cold_off;
  uint16_t acc_off;
  uint16_t lo_off;
  uint16_t hi_off;
  uint16_t recs_off;
  uint16_t program_off;
  uint16_t program_bytes;
  uint16_t lo_entries_per_warp;
  uint8_t cached_cols;
  uint8_t vary_cols;
  uint8_t lane_dep_cols;
  uint8_t lane_shift;
  uint8_t recs_per_tile;
  uint8_t cold_slots;
  uint8_t flags;
};

constexpr uint8_t kLayoutWordLut = 1u << 0;
constexpr uint8_t kLayoutBanked = 1u << 1;
constexpr uint8_t kLayoutSkipOne = 1u << 2;
constexpr uint8_t kLayoutAllDeadClamped = 1u << 3;
constexpr uint8_t kLayoutAllColsCached = 1u << 4;
constexpr uint8_t kLayoutIsRecordRound = 1u << 5;
constexpr uint8_t kLayoutStrided = 1u << 6;

__device__ __forceinline__ uint8_t* dyn_smem_ptr() {
  extern __shared__ bjg::F128 dyn_smem_align[];
  return reinterpret_cast<uint8_t*>(dyn_smem_align);
}

template <typename Tile>
__device__ __forceinline__ uint32_t lane_operand(uint32_t idx, const uint8_t* hi_slot,
                                                 uint32_t rc, uint32_t recs) {
  if (idx < rc) return kDirectColumn | kRecordConstant | (idx * recs);
  const uint32_t base = rc * recs + (idx - rc) * Tile::pairs;
  const uint8_t h = hi_slot[idx];
  const uint32_t hi_off = (h == kUncachedSlot) ? kUncachedSlot : (uint32_t(h) * Tile::pairs);
  return kDirectColumn | (hi_off << 16) | base;
}

__device__ __forceinline__ bool device_faulted(uint32_t* fault) {
  return fault != nullptr && atomicAdd(fault, 0u) != 0u;
}

// Another block can latch a fault between lane reads. Exit together before barriers or shuffles.
__device__ __forceinline__ bool block_faulted(uint32_t* fault) {
  return __syncthreads_or(threadIdx.x == 0u && device_faulted(fault)) != 0;
}

__device__ __forceinline__ void device_latch(uint32_t* fault) {
  if (fault != nullptr) atomicOr(fault, 1u);
}

// 1. `port_dict_fold`: binds one lane round (eq_lane + foldable ConstLane/DictPtr/MultiPtr jobs),
//    binds one record round (Tile + SplitEq prefix), or when `round == kCompactNone` expands
//    SplitEq suffix pyramids in place inside `pub_tables` (`fold_state`).
__global__ void __launch_bounds__(kBlockThreads)
    port_dict_fold_kernel(CompactDictFoldArgs a, uint64_t zero) {
  if (device_faulted(a.fault)) return;
  if (a.round == kCompactNone) {
    if (a.fold_state == nullptr || a.meta == nullptr) {
      if (global_thread() == 0) device_latch(a.fault);
      return;
    }
    if (blockIdx.x >= a.fold_job_count) return;
    const uint32_t* w = a.meta + a.fold_jobs_at + uint64_t(blockIdx.x) * 4ull;
    const uint32_t u_off = w[0];
    const uint32_t dst_off = w[1];
    const uint32_t n = w[2];
    const uint32_t flags = w[3];
    if (n > 16u || flags != 1u) {
      if (threadIdx.x == 0u) device_latch(a.fault);
      return;
    }
    const unsigned tid = threadIdx.x;
    const uint32_t base_off = (1u << (n + 1u)) - 2u;
    if (tid == 0u) a.fold_state[dst_off + base_off] = {1, 0};
    __syncthreads();
    for (uint32_t step = 0u; step < n; ++step) {
      const uint32_t k = n - 1u - step;
      const bjc::F128 uk = a.fold_state[u_off + k];
      const uint32_t parent_len = 1u << step;
      const uint32_t parent_off = (1u << (n + 1u)) - (1u << (step + 1u));
      const uint32_t level_off = (1u << (n + 1u)) - (1u << (step + 2u));
      for (uint32_t i = tid; i < parent_len; i += blockDim.x) {
        const bjc::F128 p = a.fold_state[dst_off + parent_off + i];
        const bjc::F128 hi = bjc::f128_mul(p, uk, zero);
        a.fold_state[dst_off + level_off + 2u * i] = bjc::f128_add(p, hi);
        a.fold_state[dst_off + level_off + 2u * i + 1u] = hi;
      }
      __syncthreads();
    }
    return;
  }
  if (a.lane_bits > kCompactMaxLaneBits || a.record_bits > kCompactMaxRecordBits ||
      a.round >= a.lane_bits + a.record_bits || a.fold_state == nullptr ||
      a.challenge == nullptr ||
      (a.round < a.lane_bits && a.fold_job_count != 0u && a.meta == nullptr) ||
      (a.round >= a.lane_bits && a.split_eq_count != 0u &&
       (a.meta == nullptr || a.pub_tables == nullptr))) {
    if (global_thread() == 0) device_latch(a.fault);
    return;
  }
  const bjc::F128 challenge = *a.challenge;
  if (a.round < a.lane_bits) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      eq_lane_advance(a.fold_state, a.round, challenge, zero);
      a.fold_state[kStateTileMetaOffset].hi += 1ull;
    }
    const uint64_t total_slots = uint64_t(a.fold_job_count) * kCompactMaxChunkRadix;
    for (uint64_t work = global_thread(); work < total_slots; work += grid_stride()) {
      const uint32_t j = static_cast<uint32_t>(work / kCompactMaxChunkRadix);
      const uint32_t digit = static_cast<uint32_t>(work % kCompactMaxChunkRadix);
      const uint32_t* w = a.meta + a.fold_jobs_at + uint64_t(j) * 4ull;
      const CompactFoldJob job{w[0], w[1], w[2], w[3]};
      if (job.radix > kCompactMaxChunkRadix || job.lane_start > job.lane_end ||
          job.lane_end > a.lane_bits) {
        device_latch(a.fault);
        break;
      }
      if (digit < job.radix && a.round >= job.lane_start && a.round < job.lane_end) {
        fold_lane_digit(a.fold_state, job, digit, a.round, challenge, zero);
      }
    }
  } else {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      const uint32_t k = a.round - a.lane_bits;
      if (a.has_tile != 0u) {
        tile_advance(a.fold_state, challenge, zero);
      }
      if (a.split_eq_count != 0u) {
        split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count, k,
                         challenge, zero);
      }
      a.fold_state[kStateTileMetaOffset].hi += 1ull;
    }
  }
}

template <bool IsLane>
struct ActiveColumns {
  static constexpr uint32_t kListLen = IsLane ? kLaneCachedCols : kCachedCols;
  // `masks` is read only during prologue scan before `list` is populated at the end of `scan`.
  union {
    struct {
      uint32_t bits[kRemapWords];
      uint32_t dead_bits[kRemapWords];
    } masks;
    uint8_t list[kListLen];
  };
  uint32_t gate_words[kGateWords];
  uint8_t col_slot[kCompactRemapCols];
  uint8_t hi_slot[IsLane ? kLaneCachedCols : 1u];
  uint8_t count;
  uint8_t dead_count;
  uint8_t rec_const_count;
  uint8_t dead_rec_const;
  uint8_t dead_lane_dep;
  unsigned uncached_any;

  __device__ __forceinline__ uint8_t gate_flavour(uint32_t col) const {
    return static_cast<uint8_t>((gate_words[col >> 2] >> ((col & 3u) * 8u)) & 0xffu);
  }

  __device__ __forceinline__ void merge_flavour(uint32_t col, uint8_t flavour) {
    uint32_t* word = &gate_words[col >> 2];
    const unsigned shift = (col & 3u) * 8u;
    const uint32_t mask = 0xffu << shift;
    uint32_t old = atomicAdd(word, 0u);
    for (;;) {
      const uint8_t cur = static_cast<uint8_t>((old >> shift) & 0xffu);
      const uint8_t next = (cur == kUnusedFlavour) ? flavour
                         : (cur == flavour)        ? cur
                                                   : kUncondFlavour;
      if (next == cur) return;
      const uint32_t desired = (old & ~mask) | (uint32_t(next) << shift);
      const uint32_t prev = atomicCAS(word, old, desired);
      if (prev == old) return;
      old = prev;
    }
  }

  __device__ __noinline__ void scan(const CompactFamilyRoundArgs* args, uint32_t max_cache,
                                    uint32_t max_vary, uint32_t max_lane_dep, uint32_t lo_off) {
    const auto& a = *args;
    uint8_t* scratch = dyn_smem_ptr() + lo_off;
    constexpr unsigned kNumKinds = kFactorRankWeight + 1u;
    constexpr unsigned kNumBuckets = IsLane ? 4u : 2u;
    constexpr unsigned kNumBins = kNumBuckets * kNumKinds;
    for (uint32_t c = 0u; c < kCompactRemapCols; ++c) col_slot[c] = kUncachedSlot;
    if constexpr (IsLane) {
      for (uint32_t i = 0u; i < kLaneCachedCols; ++i) hi_slot[i] = kUncachedSlot;
    }
    uint8_t* sel_col = scratch;
    uint8_t* sel_bin = scratch + kCachedCols;
    uint8_t* sel_hi = scratch + 2u * kCachedCols;
    uint8_t* bin_count = scratch + 2u * kCachedCols + kLaneCachedCols;
    uint8_t* bin_off = bin_count + kNumBins;
    for (unsigned b = 0u; b < kNumBins; ++b) bin_count[b] = 0u;
    uint32_t n = 0u;
    uint32_t vary_n = 0u;
    uint32_t ld_n = 0u;
    (void)max_vary;
    (void)max_lane_dep;
    (void)sel_hi;
    (void)vary_n;
    (void)ld_n;

    auto try_select = [&](uint32_t col, const CompactColDesc& desc, bool is_dead) {
      if (n >= max_cache || desc.kind > kFactorRankWeight) return;
      unsigned bucket = 0u;
      if constexpr (IsLane) {
        const bool rc = col_is_lane_record_const(a, desc);
        if (!rc && ld_n >= max_lane_dep) return;
        const bool varies = !rc && col_may_vary_lane(a, desc);
        if (varies && vary_n >= max_vary) return;
        bucket = (rc ? 0u : 2u) + (is_dead ? 0u : 1u);
        sel_hi[n] = varies ? static_cast<uint8_t>(vary_n++) : kUncachedSlot;
        if (!rc) ++ld_n;
      } else {
        bucket = is_dead ? 0u : 1u;
      }
      const unsigned bin = bucket * kNumKinds + desc.kind;
      sel_col[n] = static_cast<uint8_t>(col);
      sel_bin[n] = static_cast<uint8_t>(bin);
      ++bin_count[bin];
      col_slot[col] = 0u;
      ++n;
    };

    for (uint32_t w = 0u; w < kRemapWords && n < max_cache; ++w) {
      for (uint32_t mask = masks.dead_bits[w]; mask != 0u && n < max_cache; mask &= mask - 1u) {
        const uint32_t col = (w << 5) + static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
        try_select(col, load_col_desc(a.meta, a.cols_at, col), true);
      }
    }
    for (unsigned pass = 0u; pass < 2u && n < max_cache; ++pass) {
      for (uint32_t w = 0u; w < kRemapWords && n < max_cache; ++w) {
        for (uint32_t mask = masks.bits[w] & ~masks.dead_bits[w]; mask != 0u && n < max_cache;
             mask &= mask - 1u) {
          const uint32_t col = (w << 5) + static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
          if (col_slot[col] != kUncachedSlot) continue;
          const CompactColDesc desc = load_col_desc(a.meta, a.cols_at, col);
          if (pass == 0u) {
            const bool priority = (desc.kind == kFactorPushed || desc.kind == kFactorWord ||
                                   desc.kind == kFactorSplitEq || desc.kind == kFactorMultiPtr ||
                                   desc.kind == kFactorFlag || desc.kind == kFactorRankWeight);
            if (!priority) continue;
          }
          try_select(col, desc, false);
        }
      }
    }

    uint32_t total_touched = 0u;
    for (uint32_t w = 0u; w < kRemapWords; ++w) {
      total_touched += static_cast<uint32_t>(__popc(masks.bits[w] | masks.dead_bits[w]));
    }
    if (n < total_touched) {
      uncached_any = 1u;
    }

    // Group cached columns by (bucket, kind) in O(n) to avoid warp divergence during fill.
    uint32_t total = 0u;
    for (unsigned b = 0u; b < kNumBins; ++b) {
      bin_off[b] = static_cast<uint8_t>(total);
      total += bin_count[b];
    }
    dead_count = 0u;
    rec_const_count = 0u;
    dead_rec_const = 0u;
    dead_lane_dep = 0u;
    if constexpr (IsLane) {
      dead_rec_const = static_cast<uint8_t>(bin_off[1u * kNumKinds]);
      rec_const_count = static_cast<uint8_t>(bin_off[2u * kNumKinds]);
      dead_lane_dep = static_cast<uint8_t>(bin_off[3u * kNumKinds] - rec_const_count);
    } else {
      dead_count = static_cast<uint8_t>(bin_off[1u * kNumKinds]);
    }
    for (uint32_t i = 0u; i < n; ++i) {
      const uint8_t out = bin_off[sel_bin[i]]++;
      const uint8_t c = sel_col[i];
      col_slot[c] = out;
      list[out] = c;
      if constexpr (IsLane) {
        hi_slot[out] = sel_hi[i];
      }
    }
    count = static_cast<uint8_t>(total);
  }
};

template <typename Tile>
__device__ __forceinline__ void bind_staged_columns(RoundProgram* programs, uint32_t members,
                                                    const ActiveColumns<Tile::is_lane>& cols,
                                                    uint32_t recs) {
  static_assert(Tile::pairs * kCompactRemapCols <= 0x10000u);
  auto* out = reinterpret_cast<uint32_t*>(programs + members);
  for (uint32_t mi = 0u; mi < members; ++mi) {
    const RoundProgram p = programs[mi];
    if (p.words != out) continue;
    for (uint32_t pc = threadIdx.x; pc < p.prog.num_ops; pc += Tile::threads) {
      const uint32_t op = out[2u * pc] & 0xffu;
      if (op == kOpLoadCol || op == kOpAddCol || op == kOpMulCol || op == kOpSkipIfColZero) {
        uint32_t& imm = out[2u * pc + 1u];
        const uint32_t idx = cols.col_slot[imm];
        if constexpr (Tile::is_lane) {
          imm = lane_operand<Tile>(idx, cols.hi_slot, cols.rec_const_count, recs);
        } else {
          imm = kDirectColumn | (idx * Tile::pairs);
        }
      }
    }
    out += 2u * p.prog.num_ops;
  }
}

template <bool IsLane>
struct DeadTailFields {
  uint64_t live_limit;
  uint32_t dead_eq_col[kCompactMaxFusedMembers];
  unsigned dead_const_mask;
  unsigned dead_lin_mask;
};

template <>
struct DeadTailFields<true> {};

static_assert(kCompactMaxBlocks <= 65536u && kCompactMaxLaneBits <= 5u);

template <bool IsLane>
struct RoundStaticStorage : DeadTailFields<IsLane> {
  static constexpr bool is_lane = IsLane;
  CompactFamilyRoundArgs args;
  uint64_t zero;
  uint64_t effective_pairs;
  struct {
    uint64_t bound;
    uint32_t step0;
    uint32_t step1;
    uint32_t extra0;
    uint32_t extra1;
  } loop;
  uint64_t warp_base[4];
  ActiveColumns<IsLane> columns;
  unsigned dead_zero_mask;
  unsigned status_bad;
  uint8_t warp_state[4];
  RoundLayoutPacked layout;
};
static_assert(sizeof(RoundStaticStorage<true>) <= kRoundStaticBytes);
static_assert(sizeof(RoundStaticStorage<false>) <= kRoundStaticBytes);

__device__ __forceinline__ uint8_t get_slot_kind(uint64_t kinds, uint32_t slot) {
  return static_cast<uint8_t>((kinds >> (2u * slot)) & 3u);
}

__device__ __forceinline__ uint64_t set_slot_kind(uint64_t kinds, uint32_t slot, uint8_t k) {
  const uint64_t shift = 2u * slot;
  return (kinds & ~(3ull << shift)) | (uint64_t(k) << shift);
}

__device__ __forceinline__ uint8_t dead_add_kind(uint8_t a, uint8_t b) {
  if (a == kDeadZero) return b;
  if (b == kDeadZero) return a;
  if (a == b && a != kDeadOther) return a;
  return kDeadOther;
}

__device__ __forceinline__ uint8_t dead_mul_kind(uint8_t a, uint8_t b) {
  if (a == kDeadZero || b == kDeadZero) return kDeadZero;
  if (a == kDeadConst) return b;
  if (b == kDeadConst) return a;
  return kDeadOther;
}

__device__ __forceinline__ uint8_t dead_merge_kind(uint8_t a, uint8_t b) {
  if (a == b) return a;
  if (a == kDeadZero) return b;
  if (b == kDeadZero) return a;
  return kDeadOther;
}

__device__ __forceinline__ uint8_t column_kind(const CompactFamilyRoundArgs& a,
                                                const CompactColDesc& desc) {
  if (desc.kind > kFactorRankWeight) return kInvalidColumn;
  if (desc.kind == kFactorSplitEq && desc.aux3 != kCompactNone && desc.aux3 >= a.num_cols) {
    return kInvalidColumn;
  }
  if (desc.kind == kFactorPushed) {
    if (a.round >= a.source.lane_bits + 2u) {
      if (a.active_bank == nullptr) return kInvalidColumn;
    } else if (a.source.prefix == nullptr || a.source.prefix_slot >= a.source.prefix_fields) {
      return kInvalidColumn;
    }
  }
  if (col_is_dead_zero(a, desc)) return kDeadZero;
  if (desc.kind == kFactorConstOne || desc.kind == kFactorConstLane) return kDeadConst;
  if (desc.kind == kFactorDictPtr) {
    const uint32_t ls = desc.lane_window & 0xffu;
    const uint32_t le = (desc.lane_window >> 8) & 0xffu;
    if (le > ls || a.pub_tables != nullptr) return kDeadConst;
  }
  if (desc.kind == kFactorMultiPtr && a.pub_tables != nullptr) return kDeadConst;
  if (desc.kind == kFactorSplitEq && desc.data_offset != 0u && a.pub_tables != nullptr) {
    return kDeadLin;
  }
  return kDeadOther;
}

__device__ __forceinline__ uint8_t flag_flavour(const CompactColDesc& desc) {
  const uint32_t flavour = desc.lane_window >> 16;
  return desc.kind == kFactorFlag && flavour < kMaxSkipFlavours
             ? static_cast<uint8_t>(flavour)
             : kUncondFlavour;
}

template <bool IsLane>
__device__ __forceinline__ uint8_t touch_member_col(const CompactFamilyRoundArgs& a,
                                                    RoundStaticStorage<IsLane>& shared,
                                                    uint32_t* local_bits, uint32_t remap_cols,
                                                    uint32_t col_idx, uint8_t flavour,
                                                    bool full_record_domain, bool active_on_dead,
                                                    uint32_t* member_eq_col, bool* dead_eval_safe,
                                                    bool* prog_err) {
  if (col_idx >= a.num_cols) {
    *prog_err = true;
    return kDeadOther;
  }
  if (col_idx < remap_cols) {
    local_bits[col_idx >> 5] |= 1u << (col_idx & 31u);
    if (a.round < a.source.lane_bits + 2u) {
      shared.columns.merge_flavour(col_idx, flavour);
    }
  } else {
    atomicOr(&shared.columns.uncached_any, 1u);
  }
  const uint8_t kind = column_kind(a, load_col_desc(a.meta, a.cols_at, col_idx));
  if (kind == kInvalidColumn) {
    *prog_err = true;
    return kDeadOther;
  }
  if (kind == kDeadZero) return kDeadZero;
  if (full_record_domain) {
    if (kind == kDeadConst) return kDeadConst;
    if (kind == kDeadLin) {
      if (*member_eq_col == kCompactNone) *member_eq_col = col_idx;
      if (*member_eq_col == col_idx) return kDeadLin;
    }
  }
  if (active_on_dead) *dead_eval_safe = false;
  return kDeadOther;
}

template <bool IsLane>
__device__ __noinline__ void scan_member_programs(RoundStaticStorage<IsLane>* storage,
                                                  uint32_t max_slots, uint32_t remap_cols,
                                                  bool full_record_domain) {
  auto& shared = *storage;
  const auto& a = shared.args;
  const unsigned tid = threadIdx.x;
  const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, tid);
  bool prog_err = (prog.width == 0u || prog.width > a.max_width ||
                   (prog.num_ops != 0u && prog.result_slot >= max_slots));
  uint32_t* local_bits =
      reinterpret_cast<uint32_t*>(dyn_smem_ptr() + shared.layout.lo_off) + tid * kRemapWords;
  for (uint32_t w = 0u; w < kRemapWords; ++w) local_bits[w] = 0u;
  uint64_t slot_kinds = ~0ull;
  uint32_t member_eq_col = kCompactNone;
  bool dead_eval_safe = full_record_domain;
  // All gates for a group jump to the same join. For other control flow
  // retain the full member on padding, even if the fall-through path is zero.
  uint32_t join = 0u;
  uint64_t entry_kinds = ~0ull;
  bool skip_body = false;
  bool any_body_op = false;
  bool group_gate_ok = true;
  bool common_joins = true;
  uint8_t active_flavour = kUncondFlavour;

  for (uint32_t pc = 0u; pc < prog.num_ops && !prog_err; ++pc) {
    if (pc == join) {
      active_flavour = kUncondFlavour;
      skip_body = false;
      any_body_op = false;
      group_gate_ok = true;
    }
    const uint32_t w0 = a.meta[prog.ops_at + 2u * pc];
    const uint32_t imm = a.meta[prog.ops_at + 2u * pc + 1u];
    const uint32_t op = w0 & 0xffu;
    if (op == kOpSkipIfColZero) {
      const uint32_t skip = w0 >> 16;
      if (skip == 0u || skip >= prog.num_ops - pc) {
        prog_err = true;
        break;
      }
      const uint8_t gate_kind =
          touch_member_col(a, shared, local_bits, remap_cols, imm, active_flavour,
                           full_record_domain, !skip_body, &member_eq_col, &dead_eval_safe,
                           &prog_err);
      if (prog_err) break;
      const uint32_t target = pc + 1u + skip;
      if (pc >= join) {
        entry_kinds = slot_kinds;
        any_body_op = false;
        group_gate_ok = true;
        active_flavour = flag_flavour(load_col_desc(a.meta, a.cols_at, imm));
        join = target;
      } else if (target != join) {
        common_joins = false;
        group_gate_ok = false;
        dead_eval_safe = false;
        active_flavour = kUncondFlavour;
        if (target > join) join = target;
      }
      if (gate_kind == kDeadZero) {
        skip_body = true;
      } else if (gate_kind != kDeadConst) {
        group_gate_ok = false;
        if (!skip_body) dead_eval_safe = false;
      }
    } else {
      const uint32_t dst = (w0 >> 8) & 0xffu;
      const uint32_t src_a = (w0 >> 16) & 0xffu;
      const uint32_t src_b = (w0 >> 24) & 0xffu;
      if (dst >= max_slots) {
        prog_err = true;
        break;
      }
      uint8_t dst_kind = kDeadOther;
      switch (op) {
        case kOpLoadCol:
          dst_kind = touch_member_col(a, shared, local_bits, remap_cols, imm, active_flavour,
                                      full_record_domain, !skip_body, &member_eq_col,
                                      &dead_eval_safe, &prog_err);
          break;
        case kOpAddCol:
        case kOpMulCol: {
          if (src_a >= max_slots) {
            prog_err = true;
            break;
          }
          const uint8_t col_kind =
              touch_member_col(a, shared, local_bits, remap_cols, imm, active_flavour,
                               full_record_domain, !skip_body, &member_eq_col, &dead_eval_safe,
                               &prog_err);
          const uint8_t a_kind = get_slot_kind(slot_kinds, src_a);
          dst_kind = (op == kOpAddCol) ? dead_add_kind(a_kind, col_kind)
                                       : dead_mul_kind(a_kind, col_kind);
          break;
        }
        case kOpLoadConst:
        case kOpLoadOne:
          dst_kind = full_record_domain ? kDeadConst : kDeadOther;
          break;
        case kOpAdd:
        case kOpMul: {
          if (src_a >= max_slots || src_b >= max_slots) {
            prog_err = true;
            break;
          }
          const uint8_t a_kind = get_slot_kind(slot_kinds, src_a);
          const uint8_t b_kind = get_slot_kind(slot_kinds, src_b);
          dst_kind = (op == kOpAdd)
                         ? ((src_a == src_b) ? kDeadZero : dead_add_kind(a_kind, b_kind))
                         : dead_mul_kind(a_kind, b_kind);
          break;
        }
        case kOpMulConst:
          if (src_a >= max_slots) {
            prog_err = true;
            break;
          }
          dst_kind = get_slot_kind(slot_kinds, src_a);
          break;
        case kOpFmaConst:
          if (src_a >= max_slots) {
            prog_err = true;
            break;
          }
          dst_kind =
              dead_add_kind(get_slot_kind(slot_kinds, dst), get_slot_kind(slot_kinds, src_a));
          break;
        case kOpGroupFlagsPrefix: {
          const uint32_t count = src_b;
          if (count < 2u || count > kCompactMaxGroupFlags) {
            prog_err = true;
            break;
          }
          const uint32_t eq_col = a.meta[imm];
          bool eq_zero = false;
          if (eq_col != kCompactNone) {
            eq_zero = touch_member_col(a, shared, local_bits, remap_cols, eq_col, active_flavour,
                                       full_record_domain, !skip_body, &member_eq_col,
                                       &dead_eval_safe, &prog_err) == kDeadZero;
          }
          bool all_flags_zero = true;
          for (uint32_t i = 0u; i < count && !prog_err; ++i) {
            if (touch_member_col(a, shared, local_bits, remap_cols, a.meta[imm + 2u + i],
                                 active_flavour, full_record_domain, !skip_body, &member_eq_col,
                                 &dead_eval_safe, &prog_err) != kDeadZero) {
              all_flags_zero = false;
            }
          }
          dst_kind = (all_flags_zero || eq_zero) ? kDeadZero : kDeadOther;
          break;
        }
        default:
          prog_err = true;
          break;
      }
      if (!prog_err && !skip_body) {
        any_body_op = true;
        slot_kinds = set_slot_kind(slot_kinds, dst, dst_kind);
      }
    }
    if (pc + 1u == join) {
      if (skip_body && !any_body_op) {
        slot_kinds = entry_kinds;
      } else {
        uint64_t merged = 0ull;
        for (uint32_t sk = 0u; sk < max_slots; ++sk) {
          const uint8_t ek = get_slot_kind(entry_kinds, sk);
          const uint8_t ck = get_slot_kind(slot_kinds, sk);
          const uint8_t mk = group_gate_ok
                                 ? dead_merge_kind(ek, ck)
                                 : ((ek == kDeadZero && ck == kDeadZero) ? kDeadZero : kDeadOther);
          merged |= uint64_t(mk) << (2u * sk);
        }
        slot_kinds = merged;
      }
    }
  }
  if (prog_err) {
    atomicOr(&shared.status_bad, 1u);
    return;
  }
  const uint8_t raw_kind =
      (prog.num_ops == 0u)
          ? kDeadZero
          : (common_joins ? get_slot_kind(slot_kinds, prog.result_slot) : kDeadOther);
  const uint8_t res_kind =
      (raw_kind == kDeadZero) ? kDeadZero : (dead_eval_safe ? raw_kind : kDeadOther);
  const bool member_dead_zero = (res_kind == kDeadZero);
  if (member_dead_zero) {
    atomicOr(&shared.dead_zero_mask, 1u << tid);
  } else if constexpr (!IsLane) {
    if (res_kind == kDeadConst) {
      shared.dead_eq_col[tid] = member_eq_col;
      atomicOr(&shared.dead_const_mask, 1u << tid);
    } else if (res_kind == kDeadLin && member_eq_col != kCompactNone) {
      shared.dead_eq_col[tid] = member_eq_col;
      atomicOr(&shared.dead_lin_mask, 1u << tid);
    }
  }
  for (uint32_t w = 0u; w < kRemapWords; ++w) {
    if (local_bits[w] != 0u) {
      atomicOr(&shared.columns.masks.bits[w], local_bits[w]);
      if (!member_dead_zero) {
        atomicOr(&shared.columns.masks.dead_bits[w], local_bits[w]);
      }
    }
  }
}

__device__ __forceinline__ void zero_partials(const CompactFamilyRoundArgs& a) {
  if (threadIdx.x >= kCompactPortStride || a.partials == nullptr || blockIdx.x >= a.blocks) return;
  for (uint32_t mi = 0; mi < a.num_members && mi < kCompactMaxFusedMembers; ++mi) {
    a.partials[(uint64_t(mi) * a.blocks + blockIdx.x) * kCompactPortStride + threadIdx.x] = {0, 0};
  }
}

static_assert(kMaxRoundDynSmem / sizeof(bjg::F128) < 0xffffu);

template <typename Tile, bool IsLane = Tile::is_lane>
struct FastColSampler {
  const RoundStaticStorage<false>* shared;
  uint32_t lo_base;
  uint32_t hi_base;

  __device__ __forceinline__ bjc::F128 eval(uint32_t col_idx, uint32_t eval_x) const {
    extern __shared__ bjg::F128 dyn_smem_align[];
    const uint32_t base = (col_idx & kDirectColumn)
                              ? (col_idx & 0xffffu)
                              : uint32_t(shared->columns.col_slot[col_idx]) * Tile::pairs;
    const bjg::F128 lo_v = dyn_smem_align[lo_base + base];
    const bjc::F128 lo_f{lo_v.lo, lo_v.hi};
    if (eval_x == 0u) return lo_f;
    const bjg::F128 d_v = dyn_smem_align[hi_base + base];
    if ((d_v.lo | d_v.hi) == 0ull) return lo_f;
    return interp_delta_small<Tile::max_eval_x>(lo_f, {d_v.lo, d_v.hi}, eval_x);
  }
};

template <typename Tile>
struct FastColSampler<Tile, true> {
  const RoundStaticStorage<true>* shared;
  uint32_t lo_rc_base;
  uint32_t lo_slot_base;
  uint32_t hi_slot_base;

  __device__ __forceinline__ bjc::F128 eval(uint32_t col_idx, uint32_t eval_x) const {
    extern __shared__ bjg::F128 dyn_smem_align[];
    const uint32_t operand =
        (col_idx & kDirectColumn)
            ? col_idx
            : lane_operand<Tile>(shared->columns.col_slot[col_idx], shared->columns.hi_slot,
                                 shared->columns.rec_const_count, shared->layout.recs_per_tile);
    const bool is_rc = (operand & kRecordConstant) != 0u;
    const bjg::F128 lo_v = dyn_smem_align[(is_rc ? lo_rc_base : lo_slot_base) + (operand & 0xffffu)];
    const bjc::F128 lo_f{lo_v.lo, lo_v.hi};
    if (is_rc || eval_x == 0u) return lo_f;
    const uint8_t h_off = static_cast<uint8_t>(operand >> 16);
    if (h_off == kUncachedSlot) return lo_f;
    const bjg::F128 d_v = dyn_smem_align[hi_slot_base + h_off];
    if ((d_v.lo | d_v.hi) == 0ull) return lo_f;
    return interp_delta_small<Tile::max_eval_x>(lo_f, {d_v.lo, d_v.hi}, eval_x);
  }
};

template <typename Tile>
struct DeviceSlotFile {
  bjc::F128 r0{0, 0}, r1{0, 0}, r2{0, 0}, r3{0, 0}, r4{0, 0}, r5{0, 0}, r6{0, 0}, r7{0, 0};
  const RoundStaticStorage<Tile::is_lane>* shared;

  __device__ __forceinline__ explicit DeviceSlotFile(
      const RoundStaticStorage<Tile::is_lane>* storage)
      : shared(storage) {}

  __device__ __forceinline__ bjc::F128 get(uint32_t idx) const {
    switch (idx) {
      case 0: return r0; case 1: return r1; case 2: return r2; case 3: return r3;
      case 4: return r4; case 5: return r5; case 6: return r6; case 7: return r7;
      default:
        if constexpr (Tile::has_cold) {
          const bjg::F128 v = reinterpret_cast<const bjg::F128*>(
              dyn_smem_ptr() +
              shared->layout.cold_off)[(idx - kCompactHotSlots) * Tile::threads + threadIdx.x];
          return {v.lo, v.hi};
        }
        return {0, 0};
    }
  }

  __device__ __forceinline__ void set(uint32_t idx, bjc::F128 v) {
    switch (idx) {
      case 0: r0 = v; break; case 1: r1 = v; break; case 2: r2 = v; break; case 3: r3 = v; break;
      case 4: r4 = v; break; case 5: r5 = v; break; case 6: r6 = v; break; case 7: r7 = v; break;
      default:
        if constexpr (Tile::has_cold) {
          reinterpret_cast<bjg::F128*>(
              dyn_smem_ptr() +
              shared->layout.cold_off)[(idx - kCompactHotSlots) * Tile::threads + threadIdx.x] = {
              v.lo, v.hi};
        }
        break;
    }
  }

  __device__ __forceinline__ void add_to(uint32_t idx, bjc::F128 v) {
    if (idx == 0u) {
      r0 = bjc::f128_add(r0, v);
      return;
    }
    switch (idx) {
      case 1: r1 = bjc::f128_add(r1, v); break; case 2: r2 = bjc::f128_add(r2, v); break;
      case 3: r3 = bjc::f128_add(r3, v); break; case 4: r4 = bjc::f128_add(r4, v); break;
      case 5: r5 = bjc::f128_add(r5, v); break; case 6: r6 = bjc::f128_add(r6, v); break;
      case 7: r7 = bjc::f128_add(r7, v); break;
      default:
        if constexpr (Tile::has_cold) {
          bjg::F128* slot = reinterpret_cast<bjg::F128*>(dyn_smem_ptr() + shared->layout.cold_off) +
                            (idx - kCompactHotSlots) * Tile::threads + threadIdx.x;
          const bjg::F128 prev = *slot;
          *slot = {prev.lo ^ v.lo, prev.hi ^ v.hi};
        }
        break;
    }
  }
};

template <typename Tile, typename Sampler>
__device__ __forceinline__ bjc::F128 run_cached_program(const RoundStaticStorage<Tile::is_lane>* shared,
                                                        const RoundProgram& program,
                                                        uint32_t eval_x,
                                                        const Sampler& col_sampler) {
  DeviceSlotFile<Tile> slots(shared);
  return eval_member_program_cached(shared->args.meta, shared->args.pub_tables, program.prog,
                                    eval_x, slots, col_sampler, shared->zero, program.words);
}

// Cold-path warp-striped slot file: holds all 24 slots across lanes 0..23 in one F128 per thread.
struct WarpSlotFile {
  bjc::F128 reg{0, 0};

  __device__ __forceinline__ bjc::F128 get(uint32_t idx) const {
    return {__shfl_sync(0xffffffffu, reg.lo, idx), __shfl_sync(0xffffffffu, reg.hi, idx)};
  }

  __device__ __forceinline__ void set(uint32_t idx, bjc::F128 v) {
    if ((threadIdx.x & 31u) == idx) reg = v;
  }
};

struct ColdColResult {
  bjc::F128 val;
  uint32_t bad;
};

template <bool IsRecord>
__device__ __noinline__ ColdColResult eval_col_sample_cold(const CompactFamilyRoundArgs* a,
                                                           uint32_t col_idx,
                                                           uint32_t rec_off_and_lut, uint64_t pair,
                                                           uint32_t eval_x, uint64_t zero) {
  if (col_idx >= a->num_cols) return {{0, 0}, 1u};
  uint8_t* dyn = dyn_smem_ptr();
  const bjc::F128* lut =
      (rec_off_and_lut & 1u) ? reinterpret_cast<const bjc::F128*>(dyn) : nullptr;
  const DecodedRecord* recs = reinterpret_cast<const DecodedRecord*>(dyn + (rec_off_and_lut & ~1u));
  const CompactColDesc col = load_col_desc(a->meta, a->cols_at, col_idx);
  bjc::F128 lo{0, 0}, hi{0, 0};
  bool b = false;
  bool varies;
  if constexpr (IsRecord) {
    varies = eval_col_endpoints_record<false>(*a, col, lut, pair, recs, &b, &lo, &hi, zero);
  } else {
    varies = eval_col_endpoints_lane(*a, col, lut, pair, recs, &b, &lo, &hi, zero);
  }
  if (b) return {{0, 0}, 1u};
  return {varies ? interp_small_sample(lo, hi, eval_x) : lo, 0u};
}

template <bool IsRecord>
struct WarpFallbackSampler {
  uint32_t rec_off_and_lut;

  __device__ __forceinline__ bjc::F128 eval(const CompactFamilyRoundArgs& a, uint32_t col_idx,
                                            const bjc::F128* /*lut*/, uint64_t pair,
                                            uint32_t eval_x, const DecodedRecord* /*pair_recs*/,
                                            bool* bad, uint64_t zero) const {
    ColdColResult r{{0, 0}, 0u};
    if ((threadIdx.x & 31u) == 0u) {
      r = eval_col_sample_cold<IsRecord>(&a, col_idx, rec_off_and_lut, pair, eval_x, zero);
    }
    if (__shfl_sync(0xffffffffu, r.bad, 0) != 0u) {
      *bad = true;
      return {0, 0};
    }
    return {__shfl_sync(0xffffffffu, r.val.lo, 0), __shfl_sync(0xffffffffu, r.val.hi, 0)};
  }
};

__device__ __forceinline__ bool pair_has_flavour(const CompactFamilyRoundArgs& a, uint64_t pair,
                                                 bool dead, const DecodedRecord* recs, uint8_t gf) {
  if (dead) return false;
  const PortSourceDesc& s = a.source;
  if (a.round < s.lane_bits) {
    const uint32_t g = static_cast<uint32_t>(pair >> (s.lane_bits - 1u - a.round));
    return g < s.live &&
           (recs[0].local_flavour >= kMaxSkipFlavours || recs[0].local_flavour == gf);
  }
  const uint32_t k = a.round - s.lane_bits;
  if (k > 1u) return true;
  const uint32_t count = (k == 0u) ? 2u : 4u;
  const uint32_t base = static_cast<uint32_t>(pair << (k + 1u));
  for (uint32_t t = 0u; t < count; ++t) {
    if (base + t < s.live &&
        (recs[t].local_flavour >= kMaxSkipFlavours || recs[t].local_flavour == gf)) {
      return true;
    }
  }
  return false;
}

// Returns 0 (ok), 1 (col_bad -> fallback), 2 (rec_bad -> abort), or 3 (done).
template <typename Tile>
__device__ __forceinline__ uint32_t fill_lane_rc_tile(RoundStaticStorage<true>* shared) {
  extern __shared__ bjg::F128 dyn_smem_align[];
  const auto& a = shared->args;
  const auto& L = shared->layout;
  const unsigned s = threadIdx.x % kWarpSize;
  const unsigned warp = threadIdx.x / kWarpSize;
  const uint64_t g_base = shared->warp_base[warp];
  if (g_base >= shared->loop.bound) return 3u;
  const uint32_t recs_per_tile = L.recs_per_tile;
  bool rec_bad = false;
  if (s < recs_per_tile) {
    const uint64_t g_dec = g_base + uint64_t(s) * uint64_t(shared->loop.step1);
    if (g_dec < shared->loop.bound && g_dec < a.source.live) {
      DecodedRecord* dst = reinterpret_cast<DecodedRecord*>(dyn_smem_ptr() + L.recs_off) +
                           uint32_t(warp) * recs_per_tile + s;
      rec_bad = !decode_record(a.source, static_cast<uint32_t>(g_dec), dst);
    }
  }
  if (__any_sync(0xffffffffu, rec_bad)) return 2u;
  __syncwarp();
  const uint32_t shift_rec_slots = Tile::lane_pair_bits - L.lane_shift;
  const unsigned r_slot = s & (recs_per_tile - 1u);
  const unsigned r_lane = s >> shift_rec_slots;
  const unsigned r_stride = kWarpSize >> shift_rec_slots;
  const uint64_t g_r = g_base + uint64_t(r_slot) * uint64_t(shared->loop.step1);
  const uint32_t fill_rc =
      (g_r >= shared->loop.bound)
          ? 0u
          : ((g_r >= a.source.live) ? uint32_t(shared->columns.dead_rec_const)
                                    : uint32_t(shared->columns.rec_const_count));
  const uint32_t g_r32 = static_cast<uint32_t>(g_r);
  const DecodedRecord* rec_p = reinterpret_cast<const DecodedRecord*>(dyn_smem_ptr() + L.recs_off) +
                               uint32_t(warp) * recs_per_tile + r_slot;
  const bjc::F128* lut =
      (L.flags & kLayoutWordLut) ? reinterpret_cast<const bjc::F128*>(dyn_smem_ptr()) : nullptr;
  const uint32_t lo_warp_base = (L.lo_off >> 4) + uint32_t(warp) * L.lo_entries_per_warp + r_slot;
  bool rc_col_bad = false;
#pragma unroll 1
  for (uint32_t idx = r_lane; idx < fill_rc; idx += r_stride) {
    const uint32_t c = shared->columns.list[idx];
    const uint8_t gf = shared->columns.gate_flavour(c);
    if (gf < kMaxSkipFlavours) {
      if (g_r32 >= a.source.live) continue;
      const uint32_t lf = rec_p->local_flavour;
      if (lf < kMaxSkipFlavours && lf != gf) continue;
    }
    const CompactColDesc col = load_col_desc(a.meta, a.cols_at, c);
    bool col_bad = false;
    const uint64_t pair_r = uint64_t(g_r32) << shared->loop.extra0;
    const uint32_t lo_idx = lo_warp_base + idx * recs_per_tile;
    bjc::F128 lo{0, 0}, hi{0, 0};
    (void)eval_col_endpoints_lane<true, true>(a, col, lut, pair_r, rec_p, &col_bad, &lo, &hi,
                                              shared->zero);
    dyn_smem_align[lo_idx] = {lo.lo, lo.hi};
    if (col_bad) rc_col_bad = true;
  }
  const bool any_rc_bad = __any_sync(0xffffffffu, rc_col_bad) != 0;
  if (s == 0u) shared->warp_state[warp] = 0u;
  return any_rc_bad ? 1u : 0u;
}

// Returns 0 (cached ok), 1 (col_bad -> fallback), or 2 (sub loop done).
template <typename Tile>
__device__ __forceinline__ uint32_t fill_lane_sub_tile(RoundStaticStorage<true>* shared) {
  extern __shared__ bjg::F128 dyn_smem_align[];
  const auto& a = shared->args;
  const auto& L = shared->layout;
  constexpr unsigned pass_pairs = Tile::pairs;
  constexpr unsigned samples_per_pass = kWarpSize / pass_pairs;
  const unsigned s = threadIdx.x % kWarpSize;
  const unsigned warp = threadIdx.x / kWarpSize;
  const uint32_t sub = shared->warp_state[warp] & 0x1fu;
  if (sub >= shared->loop.extra1) {
    __syncwarp();
    if (s == 0u) {
      shared->warp_base[warp] += shared->loop.step0;
    }
    __syncwarp();
    return 2u;
  }
  const uint64_t g_base = shared->warp_base[warp];
  const unsigned l_slot = s % pass_pairs;
  const unsigned l_sample = s / pass_pairs;
  const unsigned rec_slot = l_slot >> L.lane_shift;
  const uint64_t g_slot = g_base + uint64_t(rec_slot) * uint64_t(shared->loop.step1);
  const bool dead_slot = g_slot >= a.source.live;
  const unsigned lh_in_tile = l_slot & ((1u << L.lane_shift) - 1u);
  const uint64_t pair = (g_slot << shared->loop.extra0) | (uint64_t(sub) * Tile::pairs + lh_in_tile);
  const uint32_t rec_const_cols = shared->columns.rec_const_count;
  const uint32_t fill_lane_end =
      ((g_slot < shared->loop.bound) && (pair < shared->effective_pairs))
          ? (dead_slot ? (rec_const_cols + shared->columns.dead_lane_dep)
                       : uint32_t(shared->columns.count))
          : 0u;
  const DecodedRecord* rec_p = reinterpret_cast<const DecodedRecord*>(dyn_smem_ptr() + L.recs_off) +
                               uint32_t(warp) * L.recs_per_tile + rec_slot;
  const bjc::F128* lut =
      (L.flags & kLayoutWordLut) ? reinterpret_cast<const bjc::F128*>(dyn_smem_ptr()) : nullptr;
  const uint32_t lo_ld_base =
      (L.lo_off >> 4) + uint32_t(warp) * L.lo_entries_per_warp + rec_const_cols * L.recs_per_tile +
      l_slot;
  const uint32_t hi_warp_base =
      (L.hi_off >> 4) + uint32_t(warp) * uint32_t(L.vary_cols) * Tile::pairs + l_slot;
  bool sub_col_bad = false;
#pragma unroll 1
  for (uint32_t idx = rec_const_cols + l_sample; idx < fill_lane_end; idx += samples_per_pass) {
    const uint32_t c = shared->columns.list[idx];
    const uint8_t gf = shared->columns.gate_flavour(c);
    if (gf < kMaxSkipFlavours) {
      if (dead_slot) continue;
      const uint32_t lf = rec_p->local_flavour;
      if (lf < kMaxSkipFlavours && lf != gf) continue;
    }
    const CompactColDesc col = load_col_desc(a.meta, a.cols_at, c);
    bool col_bad = false;
    const uint32_t lo_idx = lo_ld_base + (idx - rec_const_cols) * Tile::pairs;
    const uint8_t h = shared->columns.hi_slot[idx];
    bjc::F128 lo{0, 0}, hi{0, 0};
    const bool varies = eval_col_endpoints_lane<false, true>(a, col, lut, pair, rec_p, &col_bad,
                                                             &lo, &hi, shared->zero);
    dyn_smem_align[lo_idx] = {lo.lo, lo.hi};
    if (h != kUncachedSlot) {
      const bjc::F128 d_val = varies ? bjc::f128_add(lo, hi) : bjc::F128{0, 0};
      dyn_smem_align[hi_warp_base + uint32_t(h) * Tile::pairs] = {d_val.lo, d_val.hi};
    }
    if (col_bad) sub_col_bad = true;
  }
  return (__any_sync(0xffffffffu, sub_col_bad) != 0) ? 1u : 0u;
}

// Banked record tile fill (`a.round >= a.source.lane_bits + 2`, `all_cached`).
// Returns 0 (ok), 1 (col_bad -> fallback), or 3 (done).
template <typename Tile>
__device__ __forceinline__ uint32_t fill_banked_record_tile(RoundStaticStorage<false>* shared) {
  extern __shared__ bjg::F128 dyn_smem_align[];
  const auto& a = shared->args;
  const auto& L = shared->layout;
  constexpr unsigned output_pairs = kWarpSize / Tile::samples;
  constexpr bool triples = Tile::pairs > output_pairs;
  const unsigned s = threadIdx.x % kWarpSize;
  const unsigned w = threadIdx.x / kWarpSize;
  const uint64_t tile_base = shared->warp_base[w];
  if (tile_base >= shared->loop.bound) return 3u;
  const unsigned pass = triples ? (shared->warp_state[w] & 1u) : 0u;
  const bool fill_both = triples && pass == 0u;
  const unsigned fill_slot = fill_both ? (s & 1u) : (s % output_pairs);
  const unsigned fill_lane = fill_both ? (s >> 1u) : (s / output_pairs);
  const unsigned fill_step = fill_both ? kWarpSize / 2u : Tile::samples;
  const uint64_t fill_pair =
      tile_base + uint64_t(fill_slot) *
                      (triples ? 2ull * uint64_t(shared->loop.step0) : uint64_t(shared->loop.step1));
  const bool filling = fill_pair < shared->loop.bound;
  const bool fill_dead = fill_pair >= shared->live_limit;
  const uint32_t fill_cols =
      !filling ? 0u
               : (fill_dead ? uint32_t(shared->columns.dead_count)
                            : uint32_t(shared->columns.count));
  const uint32_t lo_slot_base = (L.lo_off >> 4) + w * L.lo_entries_per_warp + fill_slot;
  const uint32_t hi_slot_base =
      (L.hi_off >> 4) + w * uint32_t(L.vary_cols) * Tile::pairs + fill_slot;
  bool fill_col_bad = false;
#pragma unroll 1
  for (uint32_t idx = fill_lane; idx < fill_cols; idx += fill_step) {
    const uint32_t c = shared->columns.list[idx];
    const CompactColDesc col = load_col_desc(a.meta, a.cols_at, c);
    bjc::F128 lo{0, 0}, hi{0, 0};
    bool col_bad = false;
    const bool varies = eval_col_endpoints_record<true>(
        a, col, nullptr, fill_pair, nullptr, &col_bad, &lo, &hi, shared->zero);
    const uint32_t off = idx * Tile::pairs;
    dyn_smem_align[lo_slot_base + off] = {lo.lo, lo.hi};
    dyn_smem_align[hi_slot_base + off] =
        varies ? bjg::F128{lo.lo ^ hi.lo, lo.hi ^ hi.hi} : bjg::F128{0, 0};
    if (col_bad) fill_col_bad = true;
  }
  return (__any_sync(0xffffffffu, fill_col_bad) != 0) ? 1u : 0u;
}

// Unbanked record tile fill (`a.round in {nu, nu + 1}`, `all_cached`).
// Returns 0 (ok), 1 (col_bad -> fallback), 2 (rec_bad -> abort), or 3 (done).
template <typename Tile>
__device__ __forceinline__ uint32_t fill_unbanked_record_tile(RoundStaticStorage<false>* shared) {
  extern __shared__ bjg::F128 dyn_smem_align[];
  const auto& a = shared->args;
  const auto& L = shared->layout;
  constexpr unsigned output_pairs = kWarpSize / Tile::samples;
  constexpr bool triples = Tile::pairs > output_pairs;
  const unsigned s = threadIdx.x % kWarpSize;
  const unsigned w = threadIdx.x / kWarpSize;
  const uint64_t tile_base = shared->warp_base[w];
  if (tile_base >= shared->loop.bound) return 3u;
  const unsigned pass = triples ? (shared->warp_state[w] & 1u) : 0u;
  const bool fill_both = triples && pass == 0u;
  const unsigned fill_slot = fill_both ? (s & 1u) : (s % output_pairs);
  const unsigned fill_lane = fill_both ? (s >> 1u) : (s / output_pairs);
  const unsigned fill_step = fill_both ? kWarpSize / 2u : Tile::samples;
  const uint64_t fill_pair =
      tile_base + uint64_t(fill_slot) *
                      (triples ? 2ull * uint64_t(shared->loop.step0) : uint64_t(shared->loop.step1));
  const bool filling = fill_pair < shared->loop.bound;
  const bool fill_dead = fill_pair >= shared->live_limit;
  const uint32_t fill_rec_off =
      uint32_t(L.recs_off) +
      (w * Tile::pairs + fill_slot) * Tile::records * uint32_t(sizeof(DecodedRecord));
  bool rec_bad = false;
  if (filling && !fill_dead && fill_lane == 0u) {
    rec_bad = !validate_pair_records<true>(
        a, fill_pair, reinterpret_cast<DecodedRecord*>(dyn_smem_ptr() + fill_rec_off));
  }
  if (__any_sync(0xffffffffu, rec_bad)) return 2u;
  __syncwarp();
  const uint32_t fill_cols =
      !filling ? 0u
               : (fill_dead ? uint32_t(shared->columns.dead_count)
                            : uint32_t(shared->columns.count));
  const uint32_t lo_slot_base = (L.lo_off >> 4) + w * L.lo_entries_per_warp + fill_slot;
  const uint32_t hi_slot_base =
      (L.hi_off >> 4) + w * uint32_t(L.vary_cols) * Tile::pairs + fill_slot;
  const bjc::F128* lut =
      (L.flags & kLayoutWordLut) ? reinterpret_cast<const bjc::F128*>(dyn_smem_ptr()) : nullptr;
  const DecodedRecord* fill_recs =
      reinterpret_cast<const DecodedRecord*>(dyn_smem_ptr() + fill_rec_off);
  bool fill_col_bad = false;
#pragma unroll 1
  for (uint32_t idx = fill_lane; idx < fill_cols; idx += fill_step) {
    const uint32_t c = shared->columns.list[idx];
    const uint8_t gf = shared->columns.gate_flavour(c);
    if (gf < kMaxSkipFlavours && !pair_has_flavour(a, fill_pair, fill_dead, fill_recs, gf)) {
      continue;
    }
    const CompactColDesc col = load_col_desc(a.meta, a.cols_at, c);
    bjc::F128 lo{0, 0}, hi{0, 0};
    bool col_bad = false;
    const bool varies = eval_col_endpoints_record<false, true, false>(
        a, col, lut, fill_pair, fill_recs, &col_bad, &lo, &hi, shared->zero);
    const uint32_t off = idx * Tile::pairs;
    dyn_smem_align[lo_slot_base + off] = {lo.lo, lo.hi};
    dyn_smem_align[hi_slot_base + off] =
        varies ? bjg::F128{lo.lo ^ hi.lo, lo.hi ^ hi.hi} : bjg::F128{0, 0};
    if (col_bad) fill_col_bad = true;
  }
  return (__any_sync(0xffffffffu, fill_col_bad) != 0) ? 1u : 0u;
}

template <typename Tile>
__device__ __noinline__ void add_dead_tail_contributions(RoundStaticStorage<false>* shared) {
  constexpr unsigned output_pairs = kWarpSize / Tile::samples;
  const unsigned s = threadIdx.x % kWarpSize;
  if (blockIdx.x != 0u || (threadIdx.x / kWarpSize) != 0u || (s % output_pairs) != 0u ||
      ((shared->layout.flags & kLayoutAllDeadClamped) == 0u) ||
      shared->live_limit >= shared->args.pairs ||
      (shared->dead_const_mask | shared->dead_lin_mask) == 0u) {
    return;
  }
  const unsigned sample = s / output_pairs;
  const auto& a = shared->args;
  const auto& L = shared->layout;
  const bool skip_one = (L.flags & kLayoutSkipOne) != 0u;
  const uint32_t eval_x = compact_eval_x(sample, skip_one);
  const uint64_t zero = shared->zero;
  uint8_t* dyn_smem = dyn_smem_ptr();
  const bjc::F128* lut =
      (L.flags & kLayoutWordLut) ? reinterpret_cast<const bjc::F128*>(dyn_smem) : nullptr;
  const uint32_t dead_const_mask = shared->dead_const_mask;
  const uint32_t dead_lin_mask = shared->dead_lin_mask;
  const uint64_t live_limit = shared->live_limit;
  const uint64_t dead_pairs = a.pairs - live_limit;
  DeviceSlotFile<Tile> slots(shared);
  bool bad = false;
  for (uint32_t mi = 0u; mi < a.num_members && !bad; ++mi) {
    const bool is_lin = ((dead_lin_mask >> mi) & 1u) != 0u;
    const bool is_const = ((dead_const_mask >> mi) & 1u) != 0u;
    if (!is_lin && !(is_const && ((dead_pairs & 1ull) != 0ull))) continue;
    const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, mi);
    if (sample >= compact_eval_width(prog.width, skip_one)) continue;
    const uint32_t eq_col = shared->dead_eq_col[mi];
    const DeadColSampler dead_sampler{eq_col};
    const bjc::F128 c_mi = eval_member_program_with(a, prog, lut, 0ull, eval_x, nullptr, slots,
                                                    dead_sampler, &bad, zero);
    if (bad) break;
    bjc::F128 contrib = c_mi;
    if (is_lin) {
      const CompactColDesc eq_desc = load_col_desc(a.meta, a.cols_at, eq_col);
      bjc::F128 s_lo{0, 0}, s_hi{0, 0};
      if (!eval_split_eq_dead_tail(a, eq_desc, live_limit, &s_lo, &s_hi, zero)) {
        bad = true;
        break;
      }
      const bjc::F128 d_s = bjc::f128_add(s_lo, s_hi);
      contrib = bjc::f128_mul(c_mi, interp_delta_small<Tile::max_eval_x>(s_lo, d_s, eval_x), zero);
    }
    const uint64_t row = uint64_t(mi) * a.blocks * kCompactPortStride;
    a.partials[row + sample] = bjc::f128_add(a.partials[row + sample], contrib);
  }
  if (bad) atomicOr(&shared->status_bad, 1u);
}

template <unsigned OutputPairs>
__device__ __forceinline__ bjc::F128 reduce_output_pairs(bjc::F128 total) {
  static_assert(OutputPairs == 1u || OutputPairs == 2u || OutputPairs == 4u || OutputPairs == 8u);
  if constexpr (OutputPairs >= 2u) total = bjc::f128_add(total, bjc::shuffle_xor(total, 1));
  if constexpr (OutputPairs >= 4u) total = bjc::f128_add(total, bjc::shuffle_xor(total, 2));
  if constexpr (OutputPairs >= 8u) total = bjc::f128_add(total, bjc::shuffle_xor(total, 4));
  return total;
}

template <typename Tile>
__device__ __forceinline__ void accumulate_overflow_sample(const CompactFamilyRoundArgs& a,
                                                           uint16_t acc_off, uint32_t mi,
                                                           unsigned samp, bjc::F128 val) {
  if ((val.lo | val.hi) != 0ull) {
    const uint32_t overflow = a.num_members - kRegAcc;
    bjg::F128* acc_smem = reinterpret_cast<bjg::F128*>(dyn_smem_ptr() + acc_off);
    const uint32_t idx =
        ((threadIdx.x / kWarpSize) * overflow + (mi - kRegAcc)) * Tile::acc_samples + samp;
    const bjg::F128 prev = acc_smem[idx];
    acc_smem[idx] = {prev.lo ^ val.lo, prev.hi ^ val.hi};
  }
}

template <typename Tile>
__device__ __forceinline__ FastColSampler<Tile> make_fast_sampler(
    const RoundStaticStorage<Tile::is_lane>* shared, unsigned eval_slot) {
  const auto& L = shared->layout;
  const unsigned w = threadIdx.x / kWarpSize;
  const uint32_t lo_b = (L.lo_off >> 4) + w * L.lo_entries_per_warp;
  const uint32_t hi_b = (L.hi_off >> 4) + w * uint32_t(L.vary_cols) * Tile::pairs;
  if constexpr (Tile::is_lane) {
    return FastColSampler<Tile>{shared, lo_b + (eval_slot >> L.lane_shift), lo_b + eval_slot,
                                hi_b + eval_slot};
  } else {
    return FastColSampler<Tile>{shared, lo_b + eval_slot, hi_b + eval_slot};
  }
}

template <bool IsLane>
__device__ __forceinline__ RoundProgram load_fast_program(const RoundStaticStorage<IsLane>* shared,
                                                          uint32_t mi) {
  if (shared->layout.program_bytes != 0u) {
    return reinterpret_cast<const RoundProgram*>(dyn_smem_ptr() + shared->layout.program_off)[mi];
  }
  return global_program(shared->args, mi);
}

struct TileLaneState {
  uint64_t pair;
  bool active;
  bool dead;
};

template <typename Tile>
__device__ __forceinline__ TileLaneState tile_lane_state(
    const RoundStaticStorage<Tile::is_lane>* shared, unsigned l_s, unsigned eval_slot) {
  const unsigned w = threadIdx.x / kWarpSize;
  const uint64_t base_id = shared->warp_base[w];
  if constexpr (Tile::is_lane) {
    const uint32_t sub = shared->warp_state[w] & 0x1fu;
    const unsigned rec_slot = eval_slot >> shared->layout.lane_shift;
    const uint64_t g_slot = base_id + uint64_t(rec_slot) * uint64_t(shared->loop.step1);
    const unsigned lh_in_tile = eval_slot & ((1u << shared->layout.lane_shift) - 1u);
    const uint64_t pair =
        (g_slot << shared->loop.extra0) | (uint64_t(sub) * Tile::pairs + lh_in_tile);
    return {pair, (g_slot < shared->loop.bound) && (pair < shared->effective_pairs),
            g_slot >= shared->args.source.live};
  } else if constexpr (Tile::pairs > (kWarpSize / Tile::samples)) {
    const uint32_t pass = shared->warp_state[w] & 1u;
    const uint64_t pair =
        base_id + uint64_t(eval_slot) * uint64_t(2u - pass) * uint64_t(shared->loop.step0);
    return {pair, (pair < shared->loop.bound) && (l_s < Tile::primary + Tile::half),
            pair >= shared->live_limit};
  } else {
    const uint64_t pair = base_id + uint64_t(eval_slot) * uint64_t(shared->loop.step1);
    return {pair, pair < shared->loop.bound, pair >= shared->live_limit};
  }
}

template <typename Tile>
__device__ __forceinline__ void advance_warp(RoundStaticStorage<Tile::is_lane>* shared) {
  __syncwarp();
  if ((threadIdx.x % kWarpSize) == 0u) {
    const unsigned w = threadIdx.x / kWarpSize;
    if constexpr (Tile::is_lane) {
      shared->warp_state[w] += 1u;
    } else {
      constexpr bool triples = Tile::pairs > (kWarpSize / Tile::samples);
      const unsigned pass = triples ? (shared->warp_state[w] & 1u) : 0u;
      shared->warp_base[w] += uint64_t(shared->loop.step0) * (1u + pass);
      if constexpr (triples) shared->warp_state[w] ^= 1u;
    }
  }
}

template <typename Tile>
__device__ __forceinline__ void eval_tile_cached(RoundStaticStorage<Tile::is_lane>* shared,
                                                 RegAcc& reg_acc) {
  constexpr unsigned output_pairs = kWarpSize / Tile::samples;
  constexpr bool triples = !Tile::is_lane && Tile::pairs > output_pairs;
  const unsigned l_s = threadIdx.x % kWarpSize;
  const unsigned eval_slot =
      triples ? unsigned(l_s >= Rec32Triples::primary) : (l_s % output_pairs);
  const TileLaneState st = tile_lane_state<Tile>(shared, l_s, eval_slot);
  const auto col_sampler = make_fast_sampler<Tile>(shared, eval_slot);
  const unsigned l_sample = l_s / output_pairs;
  const bool skip_one = (shared->layout.flags & kLayoutSkipOne) != 0u;
  for (uint32_t mi = 0u; mi < shared->args.num_members; ++mi) {
    const bool live = st.active && !(st.dead && (((shared->dead_zero_mask >> mi) & 1u) != 0u));
    if (!__any_sync(0xffffffffu, live)) continue;
    const RoundProgram program = load_fast_program(shared, mi);
    const uint32_t width = compact_eval_width(program.prog.width, skip_one);
    if constexpr (triples) {
      const unsigned tri_first = (shared->warp_state[threadIdx.x / kWarpSize] & 1u) * Tile::half;
      const unsigned tri_x = eval_slot ? tri_first + l_s - Tile::primary : l_s;
      bjc::F128 val{0, 0};
      if (live && tri_x < width) {
        val = run_cached_program<Tile>(shared, program, compact_eval_x(tri_x, skip_one),
                                       col_sampler);
      }
      val = Tile::fold(val, l_s, (shared->warp_state[threadIdx.x / kWarpSize] & 1u) * Tile::half);
      if (l_s < Tile::primary) {
        if (mi < kRegAcc) {
          reg_acc.add(mi, val);
        } else {
          accumulate_overflow_sample<Tile>(shared->args, shared->layout.acc_off, mi, l_s, val);
        }
      }
    } else {
      bjc::F128 val{0, 0};
      if (live && l_sample < width) {
        val = run_cached_program<Tile>(shared, program, compact_eval_x(l_sample, skip_one),
                                       col_sampler);
      }
      if constexpr (Tile::max_members <= kRegAcc) {
        reg_acc.add(mi, val);
      } else if (mi < kRegAcc) {
        reg_acc.add(mi, val);
      } else {
        val = reduce_output_pairs<output_pairs>(val);
        if (eval_slot == 0u) {
          accumulate_overflow_sample<Tile>(shared->args, shared->layout.acc_off, mi, l_sample, val);
        }
      }
    }
  }
  advance_warp<Tile>(shared);
}

template <typename Tile>
__device__ __forceinline__ void reduce_block_partials(
    const RoundStaticStorage<Tile::is_lane>* shared, const RegAcc& reg_acc) {
  const auto& ae = shared->args;
  constexpr unsigned output_pairs = kWarpSize / Tile::samples;
  const unsigned warp = threadIdx.x / kWarpSize;
  const unsigned ls = threadIdx.x % kWarpSize;
  const unsigned eval_slot = ls % output_pairs;
  const unsigned l_sample = ls / output_pairs;
  const bool skip_one = (shared->layout.flags & kLayoutSkipOne) != 0u;
  bjg::F128* reduce_smem =
      reinterpret_cast<bjg::F128*>(dyn_smem_ptr() + shared->layout.lo_off);
  const uint32_t reg_members = (ae.num_members < kRegAcc) ? ae.num_members : kRegAcc;
  for (uint32_t mi = 0u; mi < reg_members; ++mi) {
    const bjc::F128 val = reduce_output_pairs<output_pairs>(reg_acc.get(mi));
    if (eval_slot == 0u && l_sample < Tile::acc_samples) {
      reduce_smem[warp * Tile::acc_samples + l_sample] = {val.lo, val.hi};
    }
    __syncthreads();
    if (warp == 0u) {
      const CompactMemberProg prog = load_member_prog(ae.meta, ae.members_at, mi);
      const uint32_t eval_w = compact_eval_width(prog.width, skip_one);
      const uint64_t row = (uint64_t(mi) * ae.blocks + blockIdx.x) * kCompactPortStride;
      bjc::F128 total{0, 0};
      if (ls < eval_w && ls < Tile::acc_samples) {
#pragma unroll
        for (unsigned w = 0u; w < Tile::warps; ++w) {
          const bjg::F128 v = reduce_smem[w * Tile::acc_samples + ls];
          total = bjc::f128_add(total, {v.lo, v.hi});
        }
      }
      ae.partials[row + ls] = total;
    }
    if (mi + 1u < reg_members) __syncthreads();
  }
  if constexpr (Tile::max_members > kRegAcc) {
    if (warp == 0u && ae.num_members > kRegAcc) {
      const uint32_t overflow = ae.num_members - kRegAcc;
      const bjg::F128* acc_smem =
          reinterpret_cast<const bjg::F128*>(dyn_smem_ptr() + shared->layout.acc_off);
      for (uint32_t mi = kRegAcc; mi < ae.num_members; ++mi) {
        const CompactMemberProg prog = load_member_prog(ae.meta, ae.members_at, mi);
        const uint32_t eval_w = compact_eval_width(prog.width, skip_one);
        const uint64_t row = (uint64_t(mi) * ae.blocks + blockIdx.x) * kCompactPortStride;
        bjc::F128 total{0, 0};
        if (ls < eval_w && ls < Tile::acc_samples) {
#pragma unroll
          for (unsigned w = 0u; w < Tile::warps; ++w) {
            const bjg::F128 v =
                acc_smem[(w * overflow + (mi - kRegAcc)) * Tile::acc_samples + ls];
            total = bjc::f128_add(total, {v.lo, v.hi});
          }
        }
        ae.partials[row + ls] = total;
      }
    }
  }
}

template <typename Tile>
__device__ __noinline__ bool run_lane_loop(RoundStaticStorage<true>* shared) {
  RegAcc reg_acc{};
  bool bad = false;
  bool fell_back = false;
  for (;;) {
    const uint32_t rc_st = fill_lane_rc_tile<Tile>(shared);
    if (rc_st != 0u) {
      if (rc_st == 1u) fell_back = true;
      else if (rc_st == 2u) bad = true;
      break;
    }
    __syncwarp();
    for (;;) {
      const uint32_t sub_st = fill_lane_sub_tile<Tile>(shared);
      if (sub_st != 0u) {
        if (sub_st == 1u) fell_back = true;
        break;
      }
      __syncwarp();
      eval_tile_cached<Tile>(shared, reg_acc);
      __syncwarp();
    }
    if (fell_back) break;
  }
  if (bad) atomicOr(&shared->status_bad, 1u);
  __syncthreads();
  if (shared->status_bad == 0u) reduce_block_partials<Tile>(shared, reg_acc);
  return fell_back;
}

template <typename Tile>
__device__ __noinline__ bool run_banked_loop(RoundStaticStorage<false>* shared) {
  RegAcc reg_acc{};
  bool fell_back = false;
  for (;;) {
    const uint32_t st = fill_banked_record_tile<Tile>(shared);
    if (st != 0u) {
      if (st == 1u) fell_back = true;
      break;
    }
    __syncwarp();
    eval_tile_cached<Tile>(shared, reg_acc);
    __syncwarp();
  }
  __syncthreads();
  if (shared->status_bad == 0u) reduce_block_partials<Tile>(shared, reg_acc);
  return fell_back;
}

template <typename Tile>
__device__ __noinline__ bool run_unbanked_record_loop(RoundStaticStorage<false>* shared) {
  RegAcc reg_acc{};
  bool bad = false;
  bool fell_back = false;
  for (;;) {
    const uint32_t st = fill_unbanked_record_tile<Tile>(shared);
    if (st != 0u) {
      if (st == 1u) fell_back = true;
      else if (st == 2u) bad = true;
      break;
    }
    __syncwarp();
    eval_tile_cached<Tile>(shared, reg_acc);
    __syncwarp();
  }
  if (bad) atomicOr(&shared->status_bad, 1u);
  __syncthreads();
  if (shared->status_bad == 0u) reduce_block_partials<Tile>(shared, reg_acc);
  return fell_back;
}

template <typename Tile, bool IsRecord>
__device__ __noinline__ bool eval_tile_fallback(RoundStaticStorage<Tile::is_lane>* shared) {
  constexpr unsigned output_pairs = kWarpSize / Tile::samples;
  constexpr bool triples = !Tile::is_lane && Tile::pairs > output_pairs;
  const unsigned l_s = threadIdx.x % kWarpSize;
  const unsigned w = threadIdx.x / kWarpSize;
  const unsigned eval_slot =
      triples ? unsigned(l_s >= Rec32Triples::primary) : (l_s % output_pairs);
  const TileLaneState st = tile_lane_state<Tile>(shared, l_s, eval_slot);
  const uint32_t active_mask = __ballot_sync(0xffffffffu, st.active);
  const uint32_t dead_mask = __ballot_sync(0xffffffffu, st.dead);
  const bool banked = (shared->layout.flags & kLayoutBanked) != 0u;
  const bool skip_one = (shared->layout.flags & kLayoutSkipOne) != 0u;
  const auto& a = shared->args;
  bool bad = false;

  for (uint32_t mi = 0u; mi < a.num_members && !bad; ++mi) {
    const bool dead_zero = ((shared->dead_zero_mask >> mi) & 1u) != 0u;
    const uint32_t live_mask = active_mask & ~(dead_zero ? dead_mask : 0u);
    if (live_mask == 0u) continue;
    const CompactMemberProg prog = load_member_prog(a.meta, a.members_at, mi);
    const uint32_t width = compact_eval_width(prog.width, skip_one);
    unsigned first = 0u;
    unsigned lane_sample = l_s / output_pairs;
    if constexpr (triples) {
      first = (shared->warp_state[w] & 1u) * Tile::half;
      lane_sample = eval_slot ? (first + l_s - Tile::primary) : l_s;
    }
    uint32_t mask = live_mask & __ballot_sync(0xffffffffu, lane_sample < width);
    const uint64_t row = (uint64_t(mi) * a.blocks + blockIdx.x) * kCompactPortStride;
    while (mask != 0u && !bad) {
      const unsigned src = static_cast<unsigned>(__ffs(static_cast<int>(mask)) - 1);
      mask &= mask - 1u;
      const unsigned src_slot =
          triples ? unsigned(src >= Rec32Triples::primary) : (src % output_pairs);
      uint32_t ssample = src / output_pairs;
      if constexpr (triples) {
        ssample = src_slot ? (first + src - Tile::primary) : src;
      }
      const uint64_t spair = tile_lane_state<Tile>(shared, src, src_slot).pair;
      uint32_t srec_off = 0u;
      if (!banked) {
        const unsigned rec_slot =
            Tile::is_lane ? (src_slot >> shared->layout.lane_shift) : src_slot;
        srec_off = uint32_t(shared->layout.recs_off) +
                   (w * shared->layout.recs_per_tile + rec_slot) *
                       Tile::records * uint32_t(sizeof(DecodedRecord));
      }
      const uint32_t sx = compact_eval_x(ssample, skip_one);
      WarpSlotFile slots{};
      const WarpFallbackSampler<IsRecord> sampler{
          srec_off | uint32_t((shared->layout.flags & kLayoutWordLut) != 0u)};
      const bjc::F128 v = eval_member_program_with<WarpSlotFile, WarpFallbackSampler<IsRecord>>(
          a, prog, nullptr, spair, sx, nullptr, slots, sampler, &bad, shared->zero);
      if (bad) break;
      if (l_s == 0u) {
        a.partials[row + ssample] = bjc::f128_add(a.partials[row + ssample], v);
      }
    }
  }
  advance_warp<Tile>(shared);
  return !bad;
}

template <typename Tile>
__device__ __noinline__ void run_fallback_tail(RoundStaticStorage<Tile::is_lane>* shared) {
  const auto& a = shared->args;
  const auto& L = shared->layout;
  const unsigned s = threadIdx.x % kWarpSize;
  const unsigned w = threadIdx.x / kWarpSize;
  for (unsigned active_w = 0u; active_w < Tile::warps; ++active_w) {
    if (w == active_w && shared->status_bad == 0u) {
      if constexpr (Tile::is_lane) {
        while (shared->warp_base[w] < shared->loop.bound) {
          const uint64_t g_base = shared->warp_base[w];
          const uint32_t recs_per_tile = L.recs_per_tile;
          bool rec_bad = false;
          if (s < recs_per_tile) {
            const uint64_t g_dec = g_base + uint64_t(s) * uint64_t(shared->loop.step1);
            if (g_dec < shared->loop.bound && g_dec < a.source.live) {
              DecodedRecord* dst = reinterpret_cast<DecodedRecord*>(dyn_smem_ptr() + L.recs_off) +
                                   uint32_t(w) * recs_per_tile + s;
              rec_bad = !decode_record(a.source, static_cast<uint32_t>(g_dec), dst);
            }
          }
          if (__any_sync(0xffffffffu, rec_bad)) {
            atomicOr(&shared->status_bad, 1u);
            break;
          }
          __syncwarp();
          bool ok = true;
          while ((shared->warp_state[w] & 0x1fu) < shared->loop.extra1) {
            if (!eval_tile_fallback<Tile, false>(shared)) {
              atomicOr(&shared->status_bad, 1u);
              ok = false;
              break;
            }
            __syncwarp();
          }
          if (!ok) break;
          if (s == 0u) {
            shared->warp_base[w] += shared->loop.step0;
            shared->warp_state[w] = 0u;
          }
          __syncwarp();
        }
      } else {
        constexpr unsigned output_pairs = kWarpSize / Tile::samples;
        constexpr bool triples = Tile::pairs > output_pairs;
        const bool banked = (L.flags & kLayoutBanked) != 0u;
        const bool is_rec_round = triples || ((L.flags & kLayoutIsRecordRound) != 0u);
        while (shared->warp_base[w] < shared->loop.bound) {
          if (!banked) {
            const unsigned pass = triples ? (shared->warp_state[w] & 1u) : 0u;
            const unsigned slots = triples ? 2u : output_pairs;
            bool rec_bad = false;
            if (s < slots) {
              const uint64_t p =
                  shared->warp_base[w] +
                  uint64_t(s) * (triples ? uint64_t(2u - pass) * uint64_t(shared->loop.step0)
                                         : uint64_t(shared->loop.step1));
              if (p < shared->loop.bound && p < shared->live_limit) {
                DecodedRecord* dst =
                    reinterpret_cast<DecodedRecord*>(dyn_smem_ptr() + L.recs_off) +
                    (w * L.recs_per_tile + s) * Tile::records;
                rec_bad = !validate_pair_records<false>(a, p, dst);
              }
            }
            if (__any_sync(0xffffffffu, rec_bad)) {
              atomicOr(&shared->status_bad, 1u);
              break;
            }
            __syncwarp();
          }
          const bool ok = is_rec_round ? eval_tile_fallback<Tile, true>(shared)
                                       : eval_tile_fallback<Tile, false>(shared);
          if (!ok) {
            atomicOr(&shared->status_bad, 1u);
            break;
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
  }
}

template <typename Tile>
__device__ __noinline__ bool init_round_block(RoundStaticStorage<Tile::is_lane>* storage) {
  auto& shared = *storage;
  const auto& a = shared.args;
  const unsigned tid = threadIdx.x;
  const unsigned s = tid % kWarpSize;
  const unsigned warp = tid / kWarpSize;
  constexpr unsigned output_pairs = kWarpSize / Tile::samples;

  if (tid < kRemapWords) {
    shared.columns.masks.bits[tid] = 0u;
    shared.columns.masks.dead_bits[tid] = 0u;
  }
  for (unsigned i = tid; i < kGateWords; i += Tile::threads) {
    shared.columns.gate_words[i] = uint32_t(kUnusedFlavour) * 0x01010101u;
  }
  if constexpr (!Tile::is_lane) {
    if (tid < kCompactMaxFusedMembers) {
      shared.dead_eq_col[tid] = kCompactNone;
    }
  }
  if (tid == 0u) {
    shared.dead_zero_mask = 0u;
    if constexpr (!Tile::is_lane) {
      shared.dead_const_mask = 0u;
      shared.dead_lin_mask = 0u;
    }
    shared.status_bad = 0u;
    shared.columns.uncached_any = 0u;
    if (device_faulted(a.fault)) {
      shared.status_bad = 1u;
    } else if (!source_dims_valid(a.source) || a.meta == nullptr || a.fold_state == nullptr ||
               a.partials == nullptr || a.num_members == 0u || a.max_width == 0u ||
               a.max_slots > kCompactMaxSlots || !Tile::fits(a) || a.blocks == 0u ||
               a.blocks > kCompactMaxBlocks ||
               a.round >= a.source.lane_bits + a.source.record_bits ||
               (a.round == a.source.lane_bits + 1u && a.record_c0 == nullptr)) {
      device_latch(a.fault);
      shared.status_bad = 1u;
    } else {
      const RoundSmemLayout layout = compute_round_smem_layout<Tile>(a);
      const bool banked_round = !Tile::is_lane && (a.round >= a.source.lane_bits + 2u);
      const bool has_word_lut =
          !banked_round && (a.word_lut_offset != kCompactNone && a.pub_tables != nullptr);
      const bool skip_one = compact_skip_sample_one(a.max_active_cols);
      const bool is_rec_round = a.round >= a.source.lane_bits;
      shared.layout.cold_off = static_cast<uint16_t>(layout.cold_off);
      shared.layout.acc_off = static_cast<uint16_t>(layout.acc_off);
      shared.layout.lo_off = static_cast<uint16_t>(layout.lo_off);
      shared.layout.hi_off = static_cast<uint16_t>(layout.hi_off);
      shared.layout.recs_off = static_cast<uint16_t>(layout.recs_off);
      shared.layout.program_off = static_cast<uint16_t>(layout.program_off);
      shared.layout.program_bytes = static_cast<uint16_t>(layout.total_bytes - layout.program_off);
      shared.layout.lo_entries_per_warp = static_cast<uint16_t>(layout.lo_entries_per_warp);
      shared.layout.cached_cols = static_cast<uint8_t>(layout.cached_cols);
      shared.layout.vary_cols = static_cast<uint8_t>(layout.vary_cols);
      shared.layout.lane_dep_cols = static_cast<uint8_t>(layout.lane_dep_cols);
      shared.layout.lane_shift = static_cast<uint8_t>(layout.lane_shift);
      shared.layout.recs_per_tile = static_cast<uint8_t>(layout.recs_per_tile);
      shared.layout.cold_slots = static_cast<uint8_t>(layout.cold_slots);
      shared.layout.flags = (has_word_lut ? kLayoutWordLut : 0u) |
                            (banked_round ? kLayoutBanked : 0u) |
                            (skip_one ? kLayoutSkipOne : 0u) |
                            (is_rec_round ? kLayoutIsRecordRound : 0u);
    }
  }
  __syncthreads();

  if (__syncthreads_or(shared.status_bad != 0u || a.pairs == 0ull) != 0) {
    zero_partials(a);
    return false;
  }

  if constexpr (Tile::max_members > kRegAcc) {
    if (a.num_members > kRegAcc) {
      const uint32_t overflow = a.num_members - kRegAcc;
      bjg::F128* warp_acc = reinterpret_cast<bjg::F128*>(dyn_smem_ptr() + shared.layout.acc_off) +
                            warp * overflow * Tile::acc_samples;
      const uint32_t warp_acc_len = overflow * Tile::acc_samples;
      for (uint32_t i = s; i < warp_acc_len; i += kWarpSize) {
        warp_acc[i] = {0, 0};
      }
    }
  }
  if constexpr (Tile::has_cold) {
    bjg::F128* cold = reinterpret_cast<bjg::F128*>(dyn_smem_ptr() + shared.layout.cold_off);
    for (uint32_t c = 0u; c < shared.layout.cold_slots; ++c) {
      cold[c * Tile::threads + tid] = {0, 0};
    }
  }
  if ((shared.layout.flags & kLayoutWordLut) != 0u) {
    bjc::F128* word_lut = reinterpret_cast<bjc::F128*>(dyn_smem_ptr());
    for (unsigned idx = tid; idx < kCompactWordLutFields; idx += Tile::threads) {
      word_lut[idx] = cp_ldg_f128(a.pub_tables + a.word_lut_offset + idx);
    }
  }
  if (tid < a.num_members) {
    const uint32_t max_slots = compact_slot_limit(a.max_slots);
    const uint32_t remap_cols = (a.num_cols < kCompactRemapCols) ? a.num_cols : kCompactRemapCols;
    const bool full_record_domain =
        (a.round >= a.source.lane_bits) &&
        (a.pairs == (1ull << (a.source.record_bits - 1u - (a.round - a.source.lane_bits))));
    scan_member_programs(&shared, max_slots, remap_cols, full_record_domain);
  }
  __syncthreads();
  if (shared.status_bad != 0u) {
    if (tid == 0u) device_latch(a.fault);
    zero_partials(a);
    return false;
  }
  if (warp != 0u && shared.layout.program_bytes != 0u) {
    stage_programs<Tile>(
        a, reinterpret_cast<RoundProgram*>(dyn_smem_ptr() + shared.layout.program_off),
        shared.layout.program_bytes);
  }
  if (tid == 0u) {
    shared.columns.scan(&shared.args, shared.layout.cached_cols, shared.layout.vary_cols,
                        shared.layout.lane_dep_cols, shared.layout.lo_off);
  }
  __syncthreads();

  if (shared.layout.program_bytes != 0u && shared.columns.uncached_any == 0u) {
    bind_staged_columns<Tile>(
        reinterpret_cast<RoundProgram*>(dyn_smem_ptr() + shared.layout.program_off), a.num_members,
        shared.columns, shared.layout.recs_per_tile);
  }
  if (tid == 0u) {
    const uint32_t all_members_mask = (1u << a.num_members) - 1u;
    const uint64_t live_limit = live_pair_limit(a.source, a.round);
    uint32_t dead_mask = shared.dead_zero_mask;
    if constexpr (!Tile::is_lane) {
      dead_mask |= shared.dead_const_mask | shared.dead_lin_mask;
    }
    const bool all_dead_clamped = (dead_mask == all_members_mask);
    const uint64_t effective_pairs =
        (all_dead_clamped && live_limit < a.pairs) ? live_limit : a.pairs;
    if constexpr (!Tile::is_lane) {
      shared.live_limit = live_limit;
    }
    shared.effective_pairs = effective_pairs;
    uint8_t flags = shared.layout.flags;
    if (all_dead_clamped) flags |= kLayoutAllDeadClamped;
    if (shared.columns.uncached_any == 0u) flags |= kLayoutAllColsCached;
    if constexpr (Tile::is_lane) {
      const uint32_t lane_rem = a.source.lane_bits - 1u - a.round;
      const bool strided = (lane_rem == 0u && effective_pairs <= 64ull);
      if (strided) flags |= kLayoutStrided;
      const uint32_t total_warps = uint32_t(gridDim.x) * Tile::warps;
      shared.loop.bound = (effective_pairs + (1ull << lane_rem) - 1ull) >> lane_rem;
      shared.loop.step0 = total_warps * shared.layout.recs_per_tile;
      shared.loop.step1 = strided ? total_warps : 1u;
      shared.loop.extra0 = lane_rem;
      shared.loop.extra1 = 1u << (lane_rem - shared.layout.lane_shift);
    } else {
      const bool strided = effective_pairs <= 64ull;
      if (strided) flags |= kLayoutStrided;
      const uint32_t total_warps = uint32_t(gridDim.x) * Tile::warps;
      const uint32_t pair_step = strided ? total_warps : 1u;
      shared.loop.bound = effective_pairs;
      shared.loop.step0 = strided ? (pair_step * output_pairs) : (total_warps * output_pairs);
      shared.loop.step1 = pair_step;
      shared.loop.extra0 = strided ? 1u : 0u;
      shared.loop.extra1 = 0u;
    }
    shared.layout.flags = flags;
  }
  __syncthreads();
  if (s == 0u) {
    const uint64_t warp_id = uint64_t(blockIdx.x) * Tile::warps + warp;
    if constexpr (Tile::is_lane) {
      shared.warp_base[warp] = ((shared.layout.flags & kLayoutStrided) != 0u)
                                   ? warp_id
                                   : (warp_id * shared.layout.recs_per_tile);
    } else {
      shared.warp_base[warp] =
          (shared.loop.extra0 != 0u) ? warp_id : (warp_id * output_pairs);
    }
    shared.warp_state[warp] = 0u;
  }
  __syncthreads();
  return true;
}

template <typename Tile>
__global__ void __launch_bounds__(Tile::threads, Tile::min_blocks_per_sm)
    port_family_round_kernel(CompactFamilyRoundArgs a, uint64_t zero) {
  __shared__ RoundStaticStorage<Tile::is_lane> shared;
  if (threadIdx.x == 0u) {
    shared.args = a;
    shared.zero = zero;
  }
  __syncthreads();
  if (!init_round_block<Tile>(&shared)) return;

  const uint8_t flags = shared.layout.flags;
  const bool all_cached = (flags & kLayoutAllColsCached) != 0u;
  bool fell_back = false;
  if constexpr (Tile::is_lane) {
    if (all_cached) {
      fell_back = run_lane_loop<Tile>(&shared);
    } else {
      zero_partials(a);
      fell_back = true;
    }
  } else {
    const bool banked = (flags & kLayoutBanked) != 0u;
    const bool is_rec_round =
        (Tile::pairs > (kWarpSize / Tile::samples)) || ((flags & kLayoutIsRecordRound) != 0u);
    if (all_cached && banked) {
      fell_back = run_banked_loop<Tile>(&shared);
    } else if (all_cached && is_rec_round) {
      fell_back = run_unbanked_record_loop<Tile>(&shared);
    } else {
      zero_partials(a);
      fell_back = true;
    }
  }

  if (__syncthreads_or(fell_back) != 0 && shared.status_bad == 0u) {
    run_fallback_tail<Tile>(&shared);
  }
  __syncthreads();
  if constexpr (!Tile::is_lane) {
    if (shared.status_bad == 0u) {
      add_dead_tail_contributions<Tile>(&shared);
    }
    __syncthreads();
  }
  if (shared.status_bad != 0u) {
    if (threadIdx.x == 0u) device_latch(a.fault);
    zero_partials(a);
  }
}

constexpr uint32_t kMatColChunk = 16u;

// 3. `port_materialize_fold2`: materializes Bank A (witness rows [0, active_live_rows) and full
//    pushed rows [0, 2^{m - fold_steps})) for fold_steps == min(m, 2), and advances Tile & SplitEq.
__global__ void __launch_bounds__(kBlockThreads)
    port_materialize_fold2_kernel(CompactMaterializeFold2Args a, uint64_t zero) {
  static_assert(kBlockThreads == kCompactWordLutFields);
  __shared__ bjc::F128 word_lut[kCompactWordLutFields];
  __shared__ CompactColDesc s_cols[kMatColChunk];
  __shared__ unsigned init_bad;

  if (threadIdx.x == 0) {
    init_bad = 0u;
    if (device_faulted(a.fault)) {
      init_bad = 1u;
    } else if (!source_dims_valid(a.source) ||
               !materialize_fold_steps_valid(a.source.record_bits, a.fold_steps) ||
               a.meta == nullptr || a.fold_state == nullptr ||
               ((a.num_witness_cols != 0u || a.num_pushed_cols != 0u) && a.dst_bank == nullptr) ||
               (a.fold_steps >= 1u && a.c0 == nullptr) ||
               (a.fold_steps == 2u && a.c1 == nullptr) ||
               (a.fold_steps != 0u && a.split_eq_count != 0u && a.pub_tables == nullptr) ||
               !bank_strides_fit(a.num_witness_cols,
                                 active_live_rows(a.source.live, a.fold_steps),
                                 a.dst_witness_stride, a.num_pushed_cols,
                                 pushed_domain_rows(a.source.record_bits, a.fold_steps),
                                 a.dst_pushed_stride) ||
               !materialize_src_pushed_valid(
                   a, pushed_domain_rows(a.source.record_bits, a.fold_steps))) {
      device_latch(a.fault);
      init_bad = 1u;
    }
  }
  __syncthreads();
  if (init_bad != 0u) return;

  const bool has_word_lut = (a.word_lut_offset != kCompactNone && a.pub_tables != nullptr);
  if (has_word_lut) {
    word_lut[threadIdx.x] = a.pub_tables[a.word_lut_offset + threadIdx.x];
    __syncthreads();
  }

  const bjc::F128* lut = has_word_lut ? word_lut : nullptr;
  const bjc::F128 c0 = (a.fold_steps >= 1u) ? *a.c0 : bjc::F128{0, 0};
  const bjc::F128 c1 = (a.fold_steps == 2u) ? *a.c1 : bjc::F128{0, 0};
  const bjc::F128 one_c0 = bjc::f128_add(bjc::F128{1, 0}, c0);
  const bjc::F128 one_c1 = bjc::f128_add(bjc::F128{1, 0}, c1);
  const bjc::F128 w00 = bjc::f128_mul(one_c0, one_c1, zero);
  const bjc::F128 w10 = bjc::f128_mul(c0, one_c1, zero);
  const bjc::F128 w01 = bjc::f128_mul(one_c0, c1, zero);
  const bjc::F128 w11 = bjc::f128_mul(c0, c1, zero);

  bool any_bad = false;
  const uint64_t j_tid = global_thread();
  const uint64_t j_stride = grid_stride();
  const uint64_t witness_rows = active_live_rows(a.source.live, a.fold_steps);

  if (a.num_witness_cols != 0u && witness_rows != 0ull) {
    // Decode each row's 1..4 records once and reuse them across `kMatColChunk` cached columns.
    const uint32_t c_start = blockIdx.y * kMatColChunk;
    const uint32_t c_end = (c_start + kMatColChunk < a.num_witness_cols) ? (c_start + kMatColChunk)
                                                                         : a.num_witness_cols;
    const uint32_t c_len = c_end - c_start;
    if (threadIdx.x < c_len) {
      const uint32_t c = c_start + threadIdx.x;
      const uint32_t col_idx = cp_ldg32(a.meta + a.witness_cols_at + c);
      const CompactColDesc col =
          (col_idx < a.num_cols) ? load_col_desc(a.meta, a.cols_at, col_idx) : CompactColDesc{};
      if (col_idx >= a.num_cols || !valid_bank_column(col, c, false)) {
        atomicOr(&init_bad, 1u);
      } else {
        s_cols[threadIdx.x] = col;
      }
    }
    __syncthreads();
    if (init_bad != 0u) {
      if (threadIdx.x == 0u) device_latch(a.fault);
      return;
    }
    const uint32_t rec_count = 1u << a.fold_steps;
    for (uint64_t j = j_tid; j < witness_rows && !any_bad; j += j_stride) {
      DecodedRecord recs[4]{};
      const uint32_t base = static_cast<uint32_t>(j << a.fold_steps);
      for (uint32_t t = 0u; t < rec_count; ++t) {
        if (base + t < a.source.live && !decode_record(a.source, base + t, &recs[t])) {
          any_bad = true;
          break;
        }
      }
      for (uint32_t ci = 0u; ci < c_len && !any_bad; ++ci) {
        const CompactColDesc col = s_cols[ci];
        bool bad = false;
        const bjc::F128 val = eval_materialize_row_cached<false>(
            a, col, lut, j, recs, w00, w10, w01, w11, c0, &bad, zero);
        if (bad) {
          any_bad = true;
          break;
        }
        a.dst_bank[uint64_t(col.bank_col) * a.dst_witness_stride + j] = val;
      }
    }
  } else if (blockIdx.y == 0u) {
    // Validate every live record even when num_witness_cols == 0 (e.g. m == 0, nu == 0).
    for (uint64_t g = j_tid; g < a.source.live; g += j_stride) {
      DecodedRecord tmp{};
      if (!decode_record(a.source, static_cast<uint32_t>(g), &tmp)) {
        any_bad = true;
        break;
      }
    }
  }

  // Pushed columns: always full domain 2^{m - fold_steps}, independent of live.
  if (blockIdx.y == 0u) {
    const uint64_t pushed_rows = pushed_domain_rows(a.source.record_bits, a.fold_steps);
    for (uint32_t p = 0u; p < a.num_pushed_cols && !any_bad; ++p) {
      const uint32_t col_idx = a.meta[a.pushed_cols_at + p];
      if (col_idx >= a.num_cols) {
        any_bad = true;
        break;
      }
      const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
      if (!valid_bank_column(col, p, true)) {
        any_bad = true;
        break;
      }
      const uint64_t dst_base = a.dst_pushed_base + uint64_t(col.bank_col) * a.dst_pushed_stride;
      for (uint64_t j = j_tid; j < pushed_rows && !any_bad; j += j_stride) {
        bool bad = false;
        const bjc::F128 val =
            (a.src_pushed_bank != nullptr)
                ? eval_materialize_pushed_from_bank(a, col, j, w00, w10, w01, w11, c0, c1, zero)
                : eval_materialize_row_cached<true>(a, col, lut, j, nullptr, w00, w10, w01, w11, c0,
                                                    &bad, zero);
        if (bad) {
          any_bad = true;
          break;
        }
        a.dst_bank[dst_base + j] = val;
      }
    }
  }

  if (any_bad) device_latch(a.fault);

  // Advance Tile & SplitEq for the newly bound record variable:
  // fold_steps == 1 binds k = 0 with c0; fold_steps == 2 binds k = 1 with c1.
  if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && a.fold_steps != 0u && !any_bad) {
    const uint32_t k = a.fold_steps - 1u;
    const bjc::F128 bound_c = (a.fold_steps == 1u) ? c0 : c1;
    if (a.has_tile != 0u) {
      tile_advance(a.fold_state, bound_c, zero);
    }
    if (a.split_eq_count != 0u) {
      split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count, k,
                       bound_c, zero);
    }
    a.fold_state[kStateTileMetaOffset].hi += 1ull;
  }
}

// 4. `port_pingpong_bind`: folds active Bank -> inactive Bank for record_round k >= 2
//    and advances Tile & SplitEq. Witness columns skip bank access when live == 0.
__device__ __forceinline__ bjc::F128 load_f128_opt(const bjc::F128* p, bool a16) {
  if (!a16) return *p;
  const ulonglong2 q = __ldg(reinterpret_cast<const ulonglong2*>(p));
  return {q.x, q.y};
}
__device__ __forceinline__ void store_f128_opt(bjc::F128* p, bjc::F128 v, bool a16) {
  if (a16) *reinterpret_cast<ulonglong2*>(p) = {v.lo, v.hi}; else *p = v;
}
__device__ __forceinline__ void fold_vec_warp_step(
    const ulonglong2* s, ulonglong2* d, uint64_t jw, bjc::F128 r, uint64_t zero) {
  const unsigned lane = threadIdx.x & 31u;
  const bool odd = (lane & 1u) != 0u;
  const ulonglong2 q0 = __ldg(s + 2ull * jw + lane), q1 = __ldg(s + 2ull * jw + 32ull + lane);
  const bjc::F128 f0{q0.x, q0.y}, f1{q1.x, q1.y};
  const bjc::F128 peer = bjc::shuffle_xor(odd ? f0 : f1, 1);
  const bjc::F128 out = fold_pair(odd ? peer : f0, odd ? f1 : peer, r, zero);
  d[jw + ((lane & 1u) << 4) + (lane >> 1)] = {out.lo, out.hi};
}
__device__ __forceinline__ void fold_col_vec(
    const bjc::F128* sc, bjc::F128* dc, uint64_t full_warps, uint64_t dst_rows, uint64_t src_limit,
    const CompactPingPongBindArgs* a, const CompactColDesc* col, bool a16, bjc::F128 r,
    uint64_t zero) {
  const unsigned lane = threadIdx.x & 31u;
  const uint64_t j_stride = grid_stride();
  uint64_t jw = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u);
  if (a16) {
    const auto* sv = reinterpret_cast<const ulonglong2*>(sc);
    auto* dv = reinterpret_cast<ulonglong2*>(dc);
    for (; jw < full_warps; jw += j_stride) fold_vec_warp_step(sv, dv, jw, r, zero);
  }
  for (; jw < dst_rows; jw += j_stride) {
    const uint64_t j = jw + lane;
    if (j < dst_rows) {
      const bjc::F128 v0 = load_f128_opt(sc + 2ull * j, a16);
      const bjc::F128 v1 = (col == nullptr || 2ull * j + 1ull < src_limit)
                               ? load_f128_opt(sc + 2ull * j + 1ull, a16)
                               : witness_tail(*col, a->pub_tables, a->meta, a->fold_state);
      store_f128_opt(dc + j, fold_pair(v0, v1, r, zero), a16);
    }
  }
}

template <bool FlatSmall>
__global__ void __launch_bounds__(kBlockThreads)
    port_pingpong_bind_kernel(CompactPingPongBindArgs a, uint64_t zero) {
  if (block_faulted(a.fault)) return;
  if (a.record_bits < 3u || a.record_bits > kCompactMaxRecordBits || a.record_round < 2u ||
      a.record_round >= a.record_bits || uint64_t(a.live) > (1ull << a.record_bits) ||
      a.meta == nullptr || a.fold_state == nullptr || a.challenge == nullptr ||
      (a.split_eq_count != 0u && a.pub_tables == nullptr) ||
      (((a.num_witness_cols != 0u && a.live != 0u) || a.num_pushed_cols != 0u) &&
       (a.src_bank == nullptr || a.dst_bank == nullptr))) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) device_latch(a.fault);
    return;
  }

  const uint64_t src_live = active_live_rows(a.live, a.record_round);
  const uint64_t dst_live = active_live_rows(a.live, a.record_round + 1u);
  const uint64_t dst_pushed = pushed_domain_rows(a.record_bits, a.record_round + 1u);
  if (!bind_strides_fit(a, src_live, dst_live, dst_pushed)) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) device_latch(a.fault);
    return;
  }

  const bjc::F128 r = *a.challenge;
  const bool a16 =
      ((reinterpret_cast<uintptr_t>(a.src_bank) | reinterpret_cast<uintptr_t>(a.dst_bank)) &
       15u) == 0u;
  bool any_bad = false;

  if constexpr (FlatSmall) {
    const uint64_t j_tid = global_thread(), j_stride = grid_stride();
    const uint64_t witness_total = uint64_t(a.num_witness_cols) * dst_live;
    for (uint64_t work = j_tid; work < witness_total; work += j_stride) {
      const uint32_t c = static_cast<uint32_t>(work / dst_live);
      const uint64_t j = work % dst_live;
      const uint32_t col_idx = a.meta[a.witness_cols_at + c];
      if (col_idx >= a.num_cols) { any_bad = true; break; }
      const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
      if (!valid_bank_column(col, c, false)) { any_bad = true; break; }
      const bjc::F128* sc = a.src_bank + uint64_t(col.bank_col) * a.src_witness_stride;
      const bjc::F128 v0 = load_f128_opt(sc + 2ull * j, a16);
      const bjc::F128 v1 = (2ull * j + 1ull < src_live)
                               ? load_f128_opt(sc + 2ull * j + 1ull, a16)
                               : witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      store_f128_opt(a.dst_bank + uint64_t(col.bank_col) * a.dst_witness_stride + j,
                     fold_pair(v0, v1, r, zero), a16);
    }
    const uint64_t pushed_total = uint64_t(a.num_pushed_cols) * dst_pushed;
    for (uint64_t work = j_tid; work < pushed_total && !any_bad; work += j_stride) {
      const uint32_t p = static_cast<uint32_t>(work / dst_pushed);
      const uint64_t j = work % dst_pushed;
      const bjc::F128* sc = a.src_bank + a.src_pushed_base + uint64_t(p) * a.src_pushed_stride;
      store_f128_opt(a.dst_bank + a.dst_pushed_base + uint64_t(p) * a.dst_pushed_stride + j,
                     fold_pair(load_f128_opt(sc + 2ull * j, a16),
                               load_f128_opt(sc + 2ull * j + 1ull, a16), r, zero), a16);
    }
    if (blockIdx.x == 0u) any_bad = (__syncthreads_or(any_bad) != 0);
  } else {
    __shared__ CompactColDesc s_col;
    __shared__ unsigned s_bad;
    if (dst_live != 0ull) {
      const uint64_t full_warps = (src_live / 2ull) & ~31ull;
      for (uint32_t c = blockIdx.y; c < a.num_witness_cols; c += gridDim.y) {
        if (threadIdx.x == 0u) {
          s_bad = 0u;
          const uint32_t col_idx = a.meta[a.witness_cols_at + c];
          const CompactColDesc col = (col_idx < a.num_cols)
                                         ? load_col_desc(a.meta, a.cols_at, col_idx)
                                         : CompactColDesc{};
          if (col_idx >= a.num_cols || !valid_bank_column(col, c, false)) {
            s_bad = 1u;
          } else {
            s_col = col;
          }
        }
        __syncthreads();
        if (s_bad != 0u) { any_bad = true; break; }
        const CompactColDesc col = s_col;
        fold_col_vec(a.src_bank + uint64_t(col.bank_col) * a.src_witness_stride,
                     a.dst_bank + uint64_t(col.bank_col) * a.dst_witness_stride, full_warps,
                     dst_live, src_live, &a, &col, a16, r, zero);
        if (c + gridDim.y < a.num_witness_cols) __syncthreads();
      }
    }
    const uint64_t pushed_full = dst_pushed & ~31ull;
    for (uint32_t p = blockIdx.y; p < a.num_pushed_cols && !any_bad; p += gridDim.y) {
      fold_col_vec(a.src_bank + a.src_pushed_base + uint64_t(p) * a.src_pushed_stride,
                   a.dst_bank + a.dst_pushed_base + uint64_t(p) * a.dst_pushed_stride, pushed_full,
                   dst_pushed, 0ull, &a, nullptr, a16, r, zero);
    }
  }

  if (any_bad) device_latch(a.fault);

  if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && !any_bad) {
    if (a.has_tile != 0u) {
      tile_advance(a.fold_state, r, zero);
    }
    if (a.split_eq_count != 0u) {
      split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count,
                       a.record_round, r, zero);
    }
    a.fold_state[kStateTileMetaOffset].hi += 1ull;
  }
}

// 5. `port_sender_endpoint`: evaluates sender wire fields at (l*, g*), folding lane affine
//    constants and substituting witness tails when live == 0 without reading final_bank.
__global__ void __launch_bounds__(kBlockThreads)
    port_sender_endpoint_kernel(CompactSenderEndpointArgs a, uint64_t zero) {
  __shared__ unsigned bad_flag;
  if (threadIdx.x == 0) {
    bad_flag = 0u;
    if (device_faulted(a.fault)) {
      bad_flag = 1u;
    } else if (a.lane_bits > kCompactMaxLaneBits || a.meta == nullptr || a.fold_state == nullptr ||
               a.out == nullptr) {
      device_latch(a.fault);
      bad_flag = 1u;
    }
  }
  __syncthreads();
  if (bad_flag != 0u) {
    if (a.out != nullptr) {
      for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
        a.out[i] = {0, 0};
      }
    }
    return;
  }

  // Finish every warp's initialization check before reusing bad_flag for field errors.
  __syncthreads();
  bool local_bad = false;
  for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
    a.out[i] = eval_sender_field(a, i, &local_bad, zero);
  }
  if (local_bad) atomicOr(&bad_flag, 1u);
  __syncthreads();
  if (bad_flag != 0u) {
    if (threadIdx.x == 0) device_latch(a.fault);
    for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
      a.out[i] = {0, 0};
    }
  }
}

// Each (column, row) owns one destination. The stream orders reads from the opposite bank.
__global__ void __launch_bounds__(kBlockThreads)
    port_pushed_prebank_kernel(CompactPushedPrebankArgs a, uint64_t zero) {
  if (block_faulted(a.fault)) return;
  uint64_t dst_rows = 0ull;
  if (!pushed_prebank_valid(a, &dst_rows)) {
    if (global_thread() == 0) device_latch(a.fault);
    return;
  }
  const uint64_t total = uint64_t(a.num_pushed_cols) * dst_rows;
  if (total == 0ull) return;

  bool any_bad = false;
  if (a.is_fold != 0u) {
    const bjc::F128 r = *a.challenge;
    const uint32_t shift = a.source.lane_bits + a.source.record_bits - 1u - a.round;
    const uint64_t mask = dst_rows - 1ull;
    const bool a16 =
        ((reinterpret_cast<uintptr_t>(a.src_bank) | reinterpret_cast<uintptr_t>(a.dst_bank)) &
         15u) == 0u;
    if (a16 && dst_rows >= 32ull) {
      for (uint64_t w = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u); w < total;
           w += grid_stride()) {
        const uint32_t p = static_cast<uint32_t>(w >> shift);
        fold_vec_warp_step(
            reinterpret_cast<const ulonglong2*>(a.src_bank + uint64_t(p) * a.src_stride),
            reinterpret_cast<ulonglong2*>(a.dst_bank + uint64_t(p) * a.dst_stride), w & mask, r,
            zero);
      }
      return;
    }
    for (uint64_t work = global_thread(); work < total; work += grid_stride()) {
      const uint32_t p = static_cast<uint32_t>(work >> shift);
      const uint64_t j = work & mask;
      const bjc::F128* sc = a.src_bank + uint64_t(p) * a.src_stride;
      store_f128_opt(a.dst_bank + uint64_t(p) * a.dst_stride + j,
                     fold_pair(load_f128_opt(sc + 2ull * j, a16),
                               load_f128_opt(sc + 2ull * j + 1ull, a16), r, zero), a16);
    }
    return;
  }

  __shared__ bjc::F128 s_eq[kCompactMaxLanes];
  if (a.round > 0u) {
    if (threadIdx.x < (1u << a.round)) {
      s_eq[threadIdx.x] = cp_ldg_f128(a.fold_state + kStateEqLaneOffset + threadIdx.x);
    }
    __syncthreads();
  }
  const bool a16 = (reinterpret_cast<uintptr_t>(a.dst_bank) & 15u) == 0u;
  for (uint32_t p = 0u; p < a.num_pushed_cols && !any_bad; ++p) {
    const uint32_t col_idx = cp_ldg32(a.meta + a.pushed_cols_at + p);
    if (col_idx >= a.num_cols) {
      any_bad = true;
      break;
    }
    const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
    const uint32_t ls = col.lane_window & 0xffu;
    const uint32_t le = (col.lane_window >> 8) & 0xffu;
    if (!valid_bank_column(col, p, true) || ls != 0u || le != a.source.lane_bits) {
      any_bad = true;
      break;
    }
    bjc::F128* dst_col = a.dst_bank + uint64_t(p) * a.dst_stride;
    for (uint64_t j = global_thread(); j < dst_rows && !any_bad; j += grid_stride()) {
      bool bad = false;
      const bjc::F128 val = eval_pushed_prebank_init(a, col, s_eq, j, &bad, zero);
      if (bad) {
        any_bad = true;
        break;
      }
      store_f128_opt(dst_col + j, val, a16);
    }
  }
  if (any_bad) device_latch(a.fault);
}

}  // namespace compact_ports
}  // namespace bjg

extern "C" int bjg_compact_port_dict_fold(const bjc::compact_ports::CompactDictFoldArgs* args,
                                          void* stream) {
  if (args == nullptr || args->fold_state == nullptr ||
      (args->round != bjc::compact_ports::kCompactNone && args->challenge == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  unsigned blocks = 1u;
  if (args->round == bjc::compact_ports::kCompactNone) {
    if (args->fold_job_count == 0u) return int(cudaSuccess);
    blocks = args->fold_job_count;
  } else {
    const uint64_t work = (args->round < args->lane_bits)
                              ? uint64_t(args->fold_job_count) *
                                    bjc::compact_ports::kCompactMaxChunkRadix
                              : 1ull;
    blocks = bjg::grid_for(work);
  }
  bjg::compact_ports::port_dict_fold_kernel<<<blocks, bjg::kBlockThreads, 0,
                                              static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

template <typename Tile>
static bool try_launch_round(const bjc::compact_ports::CompactFamilyRoundArgs& args,
                             cudaStream_t queue) {
  using namespace bjg::compact_ports;
  if (!Tile::fits(args)) return false;
  const uint32_t smem = compute_round_smem_layout<Tile>(args).total_bytes;
  if (smem > Tile::smem_limit) return false;
  port_family_round_kernel<Tile><<<args.blocks, Tile::threads, smem, queue>>>(args, 0ull);
  return true;
}

extern "C" int bjg_compact_port_family_round(const bjc::compact_ports::CompactFamilyRoundArgs* args,
                                             void* stream) {
  if (args == nullptr || args->blocks == 0u ||
      args->blocks > bjc::compact_ports::kCompactMaxBlocks || args->num_members == 0u ||
      args->num_members > bjc::compact_ports::kCompactMaxFusedMembers || args->max_width == 0u ||
      args->max_width > bjc::compact_ports::kCompactPortStride || args->partials == nullptr ||
      args->meta == nullptr || args->fold_state == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  using namespace bjg::compact_ports;
  const auto queue = static_cast<cudaStream_t>(stream);
  if (try_launch_round<LaneTileHot4W>(*args, queue) ||
      try_launch_round<LaneTileHot2W>(*args, queue) ||
      try_launch_round<LaneTileCold4W>(*args, queue) ||
      try_launch_round<LaneTileCold2W>(*args, queue) ||
      try_launch_round<LaneTileCold1W>(*args, queue) ||
      try_launch_round<RecTile4Hot4W>(*args, queue) ||
      try_launch_round<RecTile4Hot>(*args, queue) ||
      try_launch_round<RecTile4Cold>(*args, queue) ||
      try_launch_round<RecTile8Hot4W>(*args, queue) ||
      try_launch_round<RecTile8Hot>(*args, queue) ||
      try_launch_round<RecTile8Cold>(*args, queue) ||
      try_launch_round<RecTile16Hot4W>(*args, queue) ||
      try_launch_round<RecTile16Hot>(*args, queue) ||
      try_launch_round<RecTile16Cold4W>(*args, queue) ||
      try_launch_round<RecTile16Cold>(*args, queue) ||
      try_launch_round<Rec32TriplesHot>(*args, queue) ||
      try_launch_round<RecTile32Hot4W>(*args, queue) ||
      try_launch_round<Rec32Triples>(*args, queue) ||
      try_launch_round<RecTile32Cold4W>(*args, queue) ||
      try_launch_round<RecTile32Hot>(*args, queue) ||
      try_launch_round<RecTile32Cold>(*args, queue)) {
    return int(cudaGetLastError());
  }
  return int(cudaErrorInvalidConfiguration);
}

extern "C" int bjg_compact_port_materialize_fold2(
    const bjc::compact_ports::CompactMaterializeFold2Args* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      !bjc::compact_ports::materialize_fold_steps_valid(args->source.record_bits,
                                                        args->fold_steps)) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t witness_rows =
      bjc::compact_ports::active_live_rows(args->source.live, args->fold_steps);
  const uint64_t pushed_rows =
      bjc::compact_ports::pushed_domain_rows(args->source.record_bits, args->fold_steps);
  uint64_t row_work = (args->num_witness_cols == 0u) ? uint64_t(args->source.live) : witness_rows;
  if (args->num_pushed_cols != 0u && pushed_rows > row_work) row_work = pushed_rows;
  const unsigned blocks_x = bjg::grid_for(row_work);
  const unsigned blocks_y =
      (args->num_witness_cols != 0u && witness_rows != 0ull)
          ? (args->num_witness_cols + bjg::compact_ports::kMatColChunk - 1u) /
                bjg::compact_ports::kMatColChunk
          : 1u;
  const dim3 grid(blocks_x, blocks_y);
  bjg::compact_ports::port_materialize_fold2_kernel<<<grid, bjg::kBlockThreads, 0,
                                                      static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                           0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_pingpong_bind(
    const bjc::compact_ports::CompactPingPongBindArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      args->challenge == nullptr || args->record_bits < 3u ||
      args->record_bits > bjc::compact_ports::kCompactMaxRecordBits || args->record_round < 2u ||
      args->record_round >= args->record_bits) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t dst_live =
      bjc::compact_ports::active_live_rows(args->live, args->record_round + 1u);
  const uint64_t dst_pushed =
      bjc::compact_ports::pushed_domain_rows(args->record_bits, args->record_round + 1u);
  const uint64_t witness_rows = (args->num_witness_cols != 0u) ? dst_live : 0ull;
  const uint64_t pushed_rows = (args->num_pushed_cols != 0u) ? dst_pushed : 0ull;
  const uint64_t row_work = (witness_rows > pushed_rows) ? witness_rows : pushed_rows;
  const auto queue = static_cast<cudaStream_t>(stream);
  if (row_work < bjg::kBlockThreads) {
    const uint64_t wt = uint64_t(args->num_witness_cols) * dst_live;
    const uint64_t pt = uint64_t(args->num_pushed_cols) * dst_pushed;
    bjg::compact_ports::port_pingpong_bind_kernel<true>
        <<<bjg::grid_for(wt > pt ? wt : pt), bjg::kBlockThreads, 0, queue>>>(*args, 0ull);
    return int(cudaGetLastError());
  }
  const uint32_t active_w = (dst_live != 0ull) ? args->num_witness_cols : 0u;
  const uint32_t max_cols =
      (active_w > args->num_pushed_cols) ? active_w : args->num_pushed_cols;
  const unsigned blocks_y = (max_cols != 0u) ? ((max_cols < 256u) ? max_cols : 256u) : 1u;
  constexpr uint64_t kVecRows = uint64_t(bjg::kBlockThreads) * 4ull;
  const uint64_t bx = (row_work + kVecRows - 1ull) / kVecRows;
  const unsigned blocks_x = (blocks_y >= 32u)
      ? unsigned(bx < bjg::kMaxBlocks ? (bx == 0ull ? 1ull : bx) : bjg::kMaxBlocks)
      : bjg::grid_for(row_work);
  const dim3 grid(blocks_x, blocks_y);
  bjg::compact_ports::port_pingpong_bind_kernel<false>
      <<<grid, bjg::kBlockThreads, 0, queue>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_sender_endpoint(
    const bjc::compact_ports::CompactSenderEndpointArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      args->out == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  if (args->num_fields == 0u && args->lane_bits <= bjc::compact_ports::kCompactMaxLaneBits) {
    return int(cudaSuccess);
  }
  bjg::compact_ports::port_sender_endpoint_kernel<<<1, bjg::kBlockThreads, 0,
                                                    static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                         0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_pushed_prebank(
    const bjc::compact_ports::CompactPushedPrebankArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  uint64_t dst_rows = 0ull;
  if (!bjc::compact_ports::pushed_prebank_valid(*args, &dst_rows)) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t work = uint64_t(args->num_pushed_cols) * dst_rows;
  if (work == 0ull) return int(cudaSuccess);
  const unsigned blocks = bjg::grid_for(work);
  bjg::compact_ports::port_pushed_prebank_kernel<<<blocks, bjg::kBlockThreads, 0,
                                                   static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                        0ull);
  return int(cudaGetLastError());
}
