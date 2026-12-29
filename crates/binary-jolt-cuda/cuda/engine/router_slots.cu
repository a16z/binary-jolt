// Engine `router.slots` kernels:
// - `router_fold_init`: expands split `eq(r_1)` and scatters route weights from `output_weights`.
// - `router_fold<1|4>`: persistent-wave cycle fold over 4 L2-resident shards with streaming
//   `__ldcs` reads, cached sheet rows, branchless `BitSums::accumulate`, and a lock-free
//   per-warp 4-way SMEM write-back cache (`WarpFoldCache`, total static SMEM <= 48 KiB).
// - `router_fold<0>`: bytecode-static sources and the AP exit pass from per-row weight buckets.
// - `router_fold_merge`: combines shards and restores the high-half bit-32 anchor.
// - `router_gather_round`: prefix gather round feeding `bje::RoundSink` (`kSinkDirectPoly`).
// - `router_gather_exit`: prefix gather final claims and weighted exit shares.
// Short rounds and terminals use `bje_round_multi_plain_quad` and `bje_multi_plain_quad_terminal`
// in `cuda/engine/round.cu`.

#include <type_traits>

#include "../device/router_slots/selector.cuh"
#include "common.cuh"

namespace {

using bje::F128;

constexpr unsigned kColumns = 32;
constexpr unsigned kDigitsPerWord = 8;
constexpr unsigned kSources = 16;
constexpr unsigned kFactors = 3;
constexpr unsigned kPasses = 6;
constexpr unsigned kShapes = 5;
constexpr unsigned kTraceWords = 8;
constexpr unsigned kRowStride = 6;
constexpr unsigned kFoldWarps = 8;
constexpr unsigned kFoldThreads = kFoldWarps * 32;
constexpr unsigned kFoldBlocks = 2048;
constexpr unsigned kMaxShards = 4;
constexpr unsigned kRoundThreads = 256;
constexpr unsigned kNone = 0xffffffffu;
constexpr uint16_t kNone16 = 0xffffu;
constexpr unsigned FULL = 0xffffffffu;

// Source kinds in the top byte, as in `schedule/router_slots/program.rs`.
constexpr unsigned kTrace = 0, kBytecode = 1, kBits = 2, kCommittedBits = 4, kNextPc = 5;

inline unsigned grid_for(uint64_t work) {
  uint64_t blocks = (work + kRoundThreads - 1) / kRoundThreads;
  if (blocks == 0) blocks = 1;
  return unsigned(blocks < bje::kMaxBlocks ? blocks : bje::kMaxBlocks);
}

__device__ __forceinline__ uint64_t global_thread() {
  return uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ uint64_t grid_stride() { return uint64_t(gridDim.x) * blockDim.x; }

}  // namespace

// `Pass` in `schedule/router_slots/program.rs`.
struct RouterPass {
  uint32_t sources[kSources];
  uint32_t factors[kFactors];
  uint32_t source_count;
  uint32_t factor_count;
  uint32_t exit;
  uint32_t exit_selector;
  uint32_t src_offset;
  uint32_t sel_offset;
  uint32_t selectors;
  uint32_t static_sources;
  uint32_t dynamic_sources;
};

// `FoldArgs` in `schedule/router_slots/program.rs`.
struct RouterFoldArgs {
  const uint64_t* words[kTraceWords];
  const uint32_t* index;
  const uint64_t* rows;
  const uint64_t* program;
  F128* eq;
  F128* fold;
  F128* weight;
  const F128* output_weights;
  F128* partials;
  const uint64_t* crossings[2];
  const uint32_t* history_fault;
  uint64_t cycles;
  uint64_t bytecode_rows;
  uint64_t fold_fields;
  uint64_t luts;
  uint64_t indices;
  uint64_t routes;
  uint64_t r_1[32][2];
  uint32_t log_t;
  uint32_t lo_bits;
  uint32_t blocks;
  uint32_t column_count;
  uint32_t pass_count;
  uint32_t shards;
  uint32_t route_runs;
  uint32_t warp_only;
  uint32_t crossings_bound;
  uint32_t crossing_src[2];
  uint32_t pad;
  uint32_t columns[kColumns];
  RouterPass passes[kPasses];
};

static_assert(sizeof(RouterPass) == 112);
static_assert(sizeof(RouterFoldArgs) ==
              19 * 8 + 70 * 8 + 12 * 4 + kColumns * 4 + kPasses * 112);

namespace {

template <unsigned Groups>
struct PackedDigits {
  uint64_t row;
  uint64_t words[Groups == 0 ? 1 : Groups];

  __device__ __forceinline__ unsigned at(unsigned column) const {
    uint64_t word = row;
    if constexpr (Groups == 1) {
      if (column >= kDigitsPerWord) word = words[0];
    } else if constexpr (Groups == 4) {
      if (column >= kDigitsPerWord) {
        const unsigned group = column / kDigitsPerWord - 1;
        word = group < 2 ? (group == 0 ? words[0] : words[1])
                         : (group == 2 ? words[2] : words[3]);
      }
    }
    return unsigned(word >> (8 * (column % kDigitsPerWord))) & 0xffu;
  }
};

__device__ __forceinline__ void load_sheet_row_cs(const uint64_t* rows, uint64_t cycles,
                                                  unsigned sheet, uint64_t cycle,
                                                  uint64_t (&dst)[4]) {
  const uint64_t* ptr = rows + (uint64_t(sheet) * cycles + cycle) * 4;
  const ulonglong2 a = __ldcs(reinterpret_cast<const ulonglong2*>(ptr));
  const ulonglong2 b = __ldcs(reinterpret_cast<const ulonglong2*>(ptr + 2));
  dst[0] = a.x;
  dst[1] = a.y;
  dst[2] = b.x;
  dst[3] = b.y;
}

template <unsigned Groups>
__device__ __forceinline__ void pack_digits_all(const RouterFoldArgs& a, const uint32_t* columns,
                                                uint64_t cycle, PackedDigits<Groups>& digits) {
  unsigned cached_sheet = kNone;
  uint64_t sheet_words[4] = {0, 0, 0, 0};
#pragma unroll
  for (unsigned group = 0; group < Groups; ++group) {
    const unsigned first = group * kDigitsPerWord;
    uint64_t packed = 0;
    for (unsigned c = first; c < first + kDigitsPerWord && c < a.column_count; ++c) {
      const uint32_t rule = columns[c];
      const unsigned kind = rule >> 24;
      const uint32_t payload = rule & 0xffffffu;
      unsigned digit = 0;
      if (kind == bjg::router_selector::kFlag) {
        const unsigned sheet = payload / bjg::router_selector::kSheetColumns;
        if (sheet != cached_sheet) {
          load_sheet_row_cs(a.rows, a.cycles, sheet, cycle, sheet_words);
          cached_sheet = sheet;
        }
        const unsigned col = payload % bjg::router_selector::kSheetColumns;
        digit = unsigned(sheet_words[col >> 6] >> (col & 63u)) & 1u;
      } else if (kind == bjg::router_selector::kChunk) {
        const unsigned y = payload & 0xffffu;
        const unsigned sheet = y / bjg::router_selector::kSheetColumns;
        if (sheet != cached_sheet) {
          load_sheet_row_cs(a.rows, a.cycles, sheet, cycle, sheet_words);
          cached_sheet = sheet;
        }
        const uint64_t value = bjg::router_selector::stored(sheet_words, payload);
        const unsigned bits = payload >> 16;
#pragma unroll
        for (unsigned bit = 0; bit < 6; ++bit) {
          if (bit < bits) {
            digit |= unsigned(__popcll(value & bjg::router_selector::digit_mask(bit)) & 1) << bit;
          }
        }
        digit += 1u;
      }
      packed |= uint64_t(digit) << (8u * (c - first));
    }
    digits.words[group] = packed;
  }
}

template <bool Statics, unsigned Groups>
__device__ __forceinline__ uint64_t source_word(const RouterFoldArgs& a, uint32_t source,
                                                uint64_t cycle, const uint64_t* row,
                                                const PackedDigits<Groups>& digits) {
  const unsigned kind = source >> 24;
  const uint32_t payload = source & 0xffffffu;
  if (kind == kNextPc) {
    const uint64_t predicted = row != nullptr ? __ldg(&row[payload >> 8]) : 0;
    if constexpr (Statics) return predicted;
    return __ldcs(&a.words[payload & 0xffu][cycle]) ^ predicted;
  }
  if constexpr (!Statics) {
    if (kind == kTrace) return __ldcs(&a.words[payload][cycle]);
    if (kind == kCommittedBits) {
      const uint64_t* word = a.program + a.luts + payload;
      const unsigned y = unsigned(__ldg(&word[0])) * 64u;
      const uint64_t* sheet = bjg::router_selector::sheet_row(a.rows, a.cycles, y, cycle);
      return (__ldcs(&sheet[(y % 256u) / 64u]) & __ldg(&word[1])) | __ldg(&word[2]);
    }
  }
  if (kind == kBytecode) return row != nullptr ? __ldg(&row[payload]) : 0;
  if (kind != kBits) return 0;
  const uint64_t* luts = a.program + a.luts;
  const uint64_t* word = luts + payload;
  uint64_t value = __ldg(&word[0]);
  const unsigned tables = unsigned(__ldg(&word[1]));
  for (unsigned t = 0; t < tables; ++t) {
    const uint64_t entry = __ldg(&word[2 + t]);
    value |= __ldg(&luts[payload + (entry >> 8) + digits.at(unsigned(entry & 0xffu))]);
  }
  return value;
}

template <unsigned Groups>
__device__ __forceinline__ unsigned selector(const RouterPass& pass, uint64_t flags,
                                             const PackedDigits<Groups>& digits) {
  if (pass.exit != 0) return (flags & 1) != 0 ? pass.exit_selector : kNone;
  unsigned value = 0;
  for (unsigned f = 0; f < pass.factor_count; ++f) {
    const uint32_t factor = pass.factors[f];
    const unsigned digit = digits.at(factor & 0xffu);
    if (digit == 0) return kNone;
    value |= (digit - 1) << (factor >> 8);
  }
  return value;
}

__device__ __forceinline__ F128 reduce_peers(uint32_t peers, F128 weight) {
  const uint32_t a = __reduce_xor_sync(peers, uint32_t(weight.lo));
  const uint32_t b = __reduce_xor_sync(peers, uint32_t(weight.lo >> 32));
  const uint32_t c = __reduce_xor_sync(peers, uint32_t(weight.hi));
  const uint32_t d = __reduce_xor_sync(peers, uint32_t(weight.hi >> 32));
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

__device__ __forceinline__ void scatter(F128* fold, uint32_t at, F128 value) {
  if ((value.lo | value.hi) == 0) return;
  atomicXor(reinterpret_cast<unsigned long long*>(&fold[at].lo), value.lo);
  atomicXor(reinterpret_cast<unsigned long long*>(&fold[at].hi), value.hi);
}

// Per-warp lock-free 4-way SMEM write-back cache for 64-field fold lines (32 KiB total).
// Only accumulates local XOR deltas and flushes on eviction or kernel exit.
struct WarpFoldCache {
  static constexpr unsigned kWays = 4;
  F128 lines[kFoldWarps][kWays][64];
};

struct NoFoldCache {};

struct WarpCacheCtrl {
  uint32_t tags[WarpFoldCache::kWays];
  unsigned next_evict;

  __device__ __forceinline__ void init() {
#pragma unroll
    for (unsigned w = 0; w < WarpFoldCache::kWays; ++w) tags[w] = kNone;
    next_evict = 0;
  }

  __device__ __forceinline__ void add_line(WarpFoldCache& smem, unsigned warp, F128* fold,
                                           uint32_t line_id, unsigned lane, F128 lo, F128 hi) {
    if (!__any_sync(FULL, (lo.lo | lo.hi | hi.lo | hi.hi) != 0)) return;
    unsigned way = WarpFoldCache::kWays;
#pragma unroll
    for (unsigned w = 0; w < WarpFoldCache::kWays; ++w) {
      if (tags[w] == line_id) way = w;
    }
    if (way == WarpFoldCache::kWays) {
#pragma unroll
      for (unsigned w = 0; w < WarpFoldCache::kWays; ++w) {
        if (tags[w] == kNone && way == WarpFoldCache::kWays) way = w;
      }
      if (way == WarpFoldCache::kWays) {
        way = next_evict;
        next_evict = (next_evict + 1) & (WarpFoldCache::kWays - 1);
        const uint32_t old_base = tags[way] << 6;
        scatter(fold, old_base + lane, smem.lines[warp][way][lane]);
        scatter(fold, old_base + 32 + lane, smem.lines[warp][way][32 + lane]);
      }
      tags[way] = line_id;
      smem.lines[warp][way][lane] = lo;
      smem.lines[warp][way][32 + lane] = hi;
    } else {
      if (way == next_evict) next_evict = (next_evict + 1) & (WarpFoldCache::kWays - 1);
      smem.lines[warp][way][lane] = bje::f128_add(smem.lines[warp][way][lane], lo);
      smem.lines[warp][way][32 + lane] = bje::f128_add(smem.lines[warp][way][32 + lane], hi);
    }
  }

  __device__ __forceinline__ void flush(WarpFoldCache& smem, unsigned warp, F128* fold,
                                        unsigned lane) {
#pragma unroll
    for (unsigned w = 0; w < WarpFoldCache::kWays; ++w) {
      if (tags[w] != kNone) {
        const uint32_t base = tags[w] << 6;
        scatter(fold, base + lane, smem.lines[warp][w][lane]);
        scatter(fold, base + 32 + lane, smem.lines[warp][w][32 + lane]);
        tags[w] = kNone;
      }
    }
  }
};

struct NoCacheCtrl {
  __device__ __forceinline__ void init() {}

  __device__ __forceinline__ void add_line(NoFoldCache&, unsigned, F128* fold, uint32_t line_id,
                                           unsigned lane, F128 lo, F128 hi) {
    const uint32_t base = line_id << 6;
    scatter(fold, base + lane, lo);
    scatter(fold, base + 32 + lane, hi);
  }

  __device__ __forceinline__ void flush(NoFoldCache&, unsigned, F128*, unsigned) {}
};

// Exchange one cycle-index bit with the corresponding source-bit index.
template <unsigned delta, uint32_t mask>
__device__ __forceinline__ uint32_t transpose_step(uint32_t word, unsigned lane) {
  const uint32_t peer = __shfl_xor_sync(FULL, word, delta);
  return (lane & delta) == 0 ? (word & mask) | ((peer & mask) << delta)
                             : (word & ~mask) | ((peer >> delta) & mask);
}

__device__ __forceinline__ uint32_t transpose(uint32_t word, unsigned lane) {
  word = transpose_step<1, 0x55555555u>(word, lane);
  word = transpose_step<2, 0x33333333u>(word, lane);
  word = transpose_step<4, 0x0f0f0f0fu>(word, lane);
  word = transpose_step<8, 0x00ff00ffu>(word, lane);
  return transpose_step<16, 0x0000ffffu>(word, lane);
}

struct BitMasks {
  uint32_t low, high;
};

__device__ __forceinline__ BitMasks encode(uint64_t word, unsigned lane) {
  const uint32_t high = uint32_t(word >> 32);
  const uint32_t anchor = high & 1;
  const uint32_t residual = high ^ (0u - anchor);
  const uint32_t anchors = __ballot_sync(FULL, anchor != 0);
  const uint32_t upper = __any_sync(FULL, residual != 0) ? transpose(residual, lane) : 0;
  return {transpose(uint32_t(word), lane), lane == 0 ? anchors : upper};
}

struct BitSums {
  F128 low, high;

  __device__ __forceinline__ void accumulate(uint32_t group, BitMasks bits,
                                             const F128 (&weights)[32]) {
    for (uint32_t rest = bits.low & group; rest != 0; rest &= rest - 1) {
      low = bje::f128_add(low, weights[__ffs(rest) - 1]);
    }
    for (uint32_t rest = bits.high & group; rest != 0; rest &= rest - 1) {
      high = bje::f128_add(high, weights[__ffs(rest) - 1]);
    }
  }
};

// One node per distinct selector in a warp. Its leader's thread index encodes
// both the tile containing the weights and a unique slot for the link.
struct Segments {
  static constexpr unsigned kKeys = 512;
  static constexpr unsigned kBatch = 3;
  unsigned head[kKeys];
  uint32_t peers[kFoldThreads];
  uint16_t next[kFoldThreads];
  uint16_t keys[kFoldThreads];
  unsigned count;
  unsigned offsets[kBatch];
  uint32_t active[kBatch][kFoldWarps];
  BitMasks bits[kBatch][kFoldThreads];

  template <unsigned Groups>
  __device__ __forceinline__ void fold_pass(
      const RouterFoldArgs& a, const RouterPass& pass, const uint32_t* indices, F128* fold,
      uint64_t cycle, const uint64_t* row, const PackedDigits<Groups>& digits, unsigned h,
      const F128 (&weights)[kFoldWarps][32], WarpFoldCache& cache, WarpCacheCtrl& cache_ctrl) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (unsigned k = tid; k < pass.selectors; k += kFoldThreads) head[k] = kNone;
    if (tid == 0) count = 0;
    if (!__syncthreads_or(h != kNone)) return;
    const uint32_t same = __match_any_sync(FULL, h);
    if (h != kNone && lane == unsigned(__ffs(same) - 1)) {
      peers[tid] = same;
      const unsigned prev = atomicExch(&head[h], tid);
      next[tid] = prev == kNone ? kNone16 : uint16_t(prev);
      if (prev == kNone) keys[atomicAdd(&count, 1u)] = uint16_t(h);
    }

    unsigned remaining = pass.dynamic_sources;
    while (remaining != 0) {
      unsigned n = 0;
      for (; n < kBatch && remaining != 0; ++n, remaining &= remaining - 1) {
        const unsigned s = __ffs(remaining) - 1;
        if (tid == 0) offsets[n] = __ldg(&indices[pass.src_offset + s]);
        const uint64_t word =
            h == kNone ? 0 : source_word<false>(a, pass.sources[s], cycle, row, digits);
        const uint32_t nonzero = __ballot_sync(FULL, word != 0);
        if (lane == 0) active[n][warp] = nonzero;
        if (nonzero != 0) bits[n][tid] = encode(word, lane);
      }
      __syncthreads();
      uint32_t slot_mask = 0;
      for (unsigned sl = 0; sl < n; ++sl) {
        if (__any_sync(FULL, lane < kFoldWarps && active[sl][lane] != 0)) slot_mask |= 1u << sl;
      }
      if (slot_mask != 0) {
        const unsigned total_tasks = count * n;
        for (unsigned task = 0; task < total_tasks; ++task) {
          static_assert(kBatch <= 3, "extend the constant divisors for larger source batches");
          const unsigned segment = n == 3 ? task / 3 : (n == 2 ? task / 2 : task);
          const unsigned slot = task - segment * n;
          if (((slot_mask >> slot) & 1u) == 0) continue;
          const unsigned key = keys[segment];
          const unsigned at = offsets[slot] + __ldg(&indices[pass.sel_offset + key]);
          const unsigned line_id = at >> 6;
          if ((((line_id * 0x9e3779b1u) >> 29) & 7u) != warp) continue;
          BitSums sums{};
          for (unsigned node = head[key]; node != kNone;) {
            const unsigned tile = node >> 5;
            const uint32_t group = peers[node] & active[slot][tile];
            if (group != 0) {
              sums.accumulate(group, bits[slot][tile * 32 + lane], weights[tile]);
            }
            const unsigned nxt = next[node];
            node = nxt == kNone16 ? kNone : nxt;
          }
          cache_ctrl.add_line(cache, warp, fold, line_id, lane, sums.low, sums.high);
        }
      }
      __syncthreads();
    }
  }
};

struct NoSegments {};

__device__ __forceinline__ F128* row_weights(const RouterFoldArgs& a) {
  return a.partials + a.fold_fields * a.shards;
}

template <unsigned Groups, bool Aggregate>
__device__ __forceinline__ void fold_tiles(const RouterFoldArgs& a) {
  constexpr bool Statics = Groups == 0;
  __shared__ RouterPass passes[kPasses];
  __shared__ uint32_t columns[kColumns];
  __shared__ F128 weights[kFoldWarps][32];
  __shared__ std::conditional_t<Aggregate, Segments, NoSegments> segments;
  __shared__ std::conditional_t<Aggregate, WarpFoldCache, NoFoldCache> cache;
  std::conditional_t<Aggregate, WarpCacheCtrl, NoCacheCtrl> cache_ctrl;
  cache_ctrl.init();
  for (unsigned i = threadIdx.x; i < kPasses; i += blockDim.x) passes[i] = a.passes[i];
  for (unsigned i = threadIdx.x; i < kColumns; i += blockDim.x) columns[i] = a.columns[i];
  __syncthreads();
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  const unsigned shard = blockIdx.x & (a.shards - 1);
  F128* fold = a.partials + shard * a.fold_fields;
  const uint32_t* indices = reinterpret_cast<const uint32_t*>(a.program + a.indices);
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const F128* hi = a.eq + (uint64_t(1) << a.lo_bits);
  const uint64_t stride = uint64_t(gridDim.x) * kFoldThreads;
  const uint64_t buckets = a.bytecode_rows + 1;
  const uint64_t items = Statics ? buckets : a.cycles;
  bool has_statics = false;
  for (unsigned p = 0; p < a.pass_count; ++p) has_statics |= passes[p].static_sources != 0;

  for (uint64_t base = uint64_t(blockIdx.x) * kFoldThreads; base < items; base += stride) {
    const uint64_t i = base + threadIdx.x;
    F128 weight{0, 0};
    uint64_t index = a.bytecode_rows;
    if (i < items) {
      if constexpr (Statics) {
        index = i;
        for (unsigned s = 0; s < a.shards; ++s) {
          weight = bje::f128_add(weight, row_weights(a)[s * buckets + index]);
        }
      } else {
        const uint64_t fetched = __ldcs(&a.index[i]);
        index = fetched < a.bytecode_rows ? fetched : a.bytecode_rows;
        weight = bje::f128_mul(bje::load_nc(&a.eq[i & lo_mask]), bje::load_nc(&hi[i >> a.lo_bits]));
      }
    }
    const uint32_t live = __ballot_sync(FULL, (weight.lo | weight.hi) != 0);
    bool segmented = false;
    if constexpr (!Aggregate) {
      if (live == 0) continue;
    } else {
      const unsigned first = __shfl_sync(FULL, unsigned(index), 0);
      segmented = __syncthreads_or(unsigned(index) != first);
    }
    weights[warp][lane] = weight;
    __syncwarp();

    if constexpr (!Statics) {
      if (has_statics) {
        const uint32_t peers = __match_any_sync(FULL, unsigned(index)) & live;
        if ((live >> lane) & 1) {
          const F128 contribution =
              (peers & (peers - 1)) == 0 ? weight : reduce_peers(peers, weight);
          if (lane == unsigned(__ffs(peers) - 1)) {
            scatter(row_weights(a) + shard * buckets, unsigned(index), contribution);
          }
        }
      }
    }
    const uint64_t* row = index < a.bytecode_rows ? a.program + index * kRowStride : nullptr;
    const uint64_t row_digits = row != nullptr ? __ldg(&row[4]) : 0;
    const uint64_t flags = Statics && row != nullptr ? __ldg(&row[5]) : 0;
    const bool valid = (live >> lane) & 1;
    PackedDigits<Groups> digits{row_digits, {}};
    if constexpr (!Statics) {
      if (valid) pack_digits_all<Groups>(a, columns, i, digits);
    }

    for (unsigned p = 0; p < a.pass_count; ++p) {
      const RouterPass& pass = passes[p];
      unsigned sources = Statics ? pass.static_sources : pass.dynamic_sources;
      const bool add_crossings = !Statics && p == 0 && a.crossings_bound != 0;
      if (sources == 0 && !add_crossings) continue;
      const unsigned h = valid ? selector(pass, flags, digits) : kNone;
      if constexpr (!Statics) {
        if (add_crossings && (a.history_fault == nullptr || *a.history_fault == 0)) {
          const unsigned sel = h != kNone ? __ldg(&indices[pass.sel_offset + h]) : kNone;
          const uint32_t same = __match_any_sync(FULL, sel);
          for (unsigned f = 0; f < 2; ++f) {
            if (a.crossings[f] == nullptr) continue;
            const bool set =
                sel != kNone && ((__ldcs(&a.crossings[f][i >> 6]) >> (i & 63)) & 1ull) != 0;
            uint32_t left = __ballot_sync(FULL, set);
            while (left != 0) {
              const unsigned leader = __ffs(left) - 1;
              const uint32_t group = __shfl_sync(FULL, same, leader) & left;
              const unsigned at = a.crossing_src[f] + __shfl_sync(FULL, sel, leader);
              left &= ~group;
              if ((group >> lane) & 1) {
                const F128 total =
                    (group & (group - 1)) == 0 ? weight : reduce_peers(group, weight);
                if (lane == leader) scatter(fold, at, total);
              }
            }
          }
        }
      }
      if (sources == 0) continue;
      if constexpr (Aggregate) {
        if (segmented && pass.selectors <= Segments::kKeys) {
          segments.fold_pass(a, pass, indices, fold, i, row, digits, h, weights, cache, cache_ctrl);
          continue;
        }
      }
      const unsigned sel = h != kNone ? __ldg(&indices[pass.sel_offset + h]) : kNone;
      const uint32_t present = __ballot_sync(FULL, sel != kNone);
      if (present == 0) continue;
      const uint32_t same = __match_any_sync(FULL, sel);
      for (; sources != 0; sources &= sources - 1) {
        const unsigned s = __ffs(sources) - 1;
        const uint64_t word =
            sel != kNone ? source_word<Statics>(a, pass.sources[s], i, row, digits) : 0;
        uint32_t left = __ballot_sync(FULL, word != 0);
        if (left == 0) continue;
        const uint32_t src = __ldg(&indices[pass.src_offset + s]);
        if constexpr (!Statics) {
          const uint64_t first_word = __shfl_sync(FULL, word, 0);
          if (__all_sync(FULL, same == FULL && word == first_word)) {
            const F128 total = reduce_peers(FULL, weight);
            const uint32_t high = uint32_t(word >> 32);
            const uint32_t encoded = high ^ ((0u - (high & 1)) & ~1u);
            const F128 lo = ((word >> lane) & 1) ? total : F128{0, 0};
            const F128 hi_val = ((encoded >> lane) & 1) ? total : F128{0, 0};
            cache_ctrl.add_line(cache, warp, fold, (src + sel) >> 6, lane, lo, hi_val);
            continue;
          }
        }
        const BitMasks bits = encode(word, lane);
        while (left != 0) {
          const unsigned leader = __ffs(left) - 1;
          const uint32_t group = __shfl_sync(FULL, same, leader) & left;
          const unsigned at = src + __shfl_sync(FULL, sel, leader);
          left &= ~group;
          BitSums sums{};
          sums.accumulate(group, bits, weights[warp]);
          cache_ctrl.add_line(cache, warp, fold, at >> 6, lane, sums.low, sums.high);
        }
      }
    }
    __syncwarp();
  }
  cache_ctrl.flush(cache, warp, fold, lane);
}

__global__ void __launch_bounds__(kRoundThreads)
    router_fold_init(const __grid_constant__ RouterFoldArgs a) {
  const uint64_t tid = global_thread();
  const uint64_t stride = grid_stride();
  const uint32_t lo_len = 1u << a.lo_bits;
  const uint32_t hi_bits = a.log_t - a.lo_bits;
  const uint32_t eq_len = lo_len + (1u << hi_bits);
  for (uint64_t i = tid; i < eq_len; i += stride) {
    const bool is_hi = i >= lo_len;
    const uint32_t x = uint32_t(is_hi ? i - lo_len : i);
    const uint32_t base = is_hi ? a.lo_bits : 0;
    const uint32_t bits = is_hi ? hi_bits : a.lo_bits;
    F128 v{1, 0};
    if (bits > 0) {
      const F128 r0{a.r_1[base][0], a.r_1[base][1]};
      v = (x & 1u) != 0 ? r0 : F128{r0.lo ^ 1ull, r0.hi};
      for (unsigned k = 1; k < bits; ++k) {
        const F128 r{a.r_1[base + k][0], a.r_1[base + k][1]};
        const F128 f = ((x >> k) & 1u) != 0 ? r : F128{r.lo ^ 1ull, r.hi};
        v = bje::f128_mul(v, f);
      }
    }
    a.eq[i] = v;
  }
  for (uint64_t r = tid; r < a.route_runs; r += stride) {
    const uint64_t run = __ldg(&a.program[a.routes + r]);
    const uint32_t at = uint32_t(run);
    const uint32_t col = uint32_t((run >> 32) & 0xffffffu);
    const unsigned len = unsigned(run >> 56);
    for (unsigned k = 0; k < len; ++k) {
      scatter(a.weight, at + k, bje::load_nc(&a.output_weights[col + k]));
    }
  }
}

template <unsigned Groups>
__global__ void __launch_bounds__(kFoldThreads, 2)
    router_fold(const __grid_constant__ RouterFoldArgs a) {
  fold_tiles<Groups, Groups != 0>(a);
}

template <unsigned Groups>
__global__ void __launch_bounds__(kFoldThreads, 4)
    router_fold_warp(const __grid_constant__ RouterFoldArgs a) {
  fold_tiles<Groups, false>(a);
}

__global__ void router_fold_merge(const __grid_constant__ RouterFoldArgs a) {
  for (uint64_t i = global_thread(); i < a.fold_fields; i += grid_stride()) {
    F128 value{0, 0};
    for (unsigned s = 0; s < a.shards; ++s) {
      value = bje::f128_add(value, a.partials[s * a.fold_fields + i]);
    }
    // Bit slots are contiguous. Each high-half warp restores bits 33-63
    // from their residuals and the bit-32 value in lane 0.
    if ((i & 32) != 0) {
      const F128 anchor{__shfl_sync(FULL, value.lo, 0), __shfl_sync(FULL, value.hi, 0)};
      if ((i & 31) != 0) value = bje::f128_add(value, anchor);
    }
    a.fold[i] = value;
  }
}

// Each thread owns its pair, binds into its low half, accumulates the pair-weighted
// degree-2 monomials `[c_0, c_1, c_2]`, and feeds `bje::RoundSink` (`kSinkDirectPoly`).
__global__ void __launch_bounds__(kRoundThreads)
    router_gather_round(const __grid_constant__ bje::RouterSlotsGatherRoundArgs a) {
  const unsigned remaining = a.width >> a.round;
  const F128 r = (a.round != 0 && a.sink.prev_challenge_slot != bje::kAbsent)
                     ? a.sink.data[a.sink.prev_challenge_slot]
                     : F128{0, 0};
  const F128* ranges = a.pairs - uint64_t(a.members) * (1 + a.shares);
  F128 terms[3] = {{0, 0}, {0, 0}, {0, 0}};
  for (uint64_t j = threadIdx.x; j < a.count; j += blockDim.x) {
    F128* pair = a.pairs + j * (2 + 2 * a.width);
    const uint64_t member = pair[1].lo;
    if (pair[1].hi != 0 || member >= a.members) continue;
    const F128 member_range = ranges[member * (1 + a.shares)];
    if (j < member_range.lo || j >= member_range.hi) continue;
    F128* left = pair + 2;
    F128* right = left + a.width;
    F128 message[3] = {{0, 0}, {0, 0}, {0, 0}};
    for (unsigned i = 0; i < remaining; i += 2) {
      if (a.round != 0) {
        left[i] = bje::bind_linear(left[2 * i], left[2 * i + 1], r);
        left[i + 1] = bje::bind_linear(left[2 * i + 2], left[2 * i + 3], r);
        right[i] = bje::bind_linear(right[2 * i], right[2 * i + 1], r);
        right[i + 1] = bje::bind_linear(right[2 * i + 2], right[2 * i + 3], r);
      }
      const F128 p0 = bje::f128_mul(left[i], right[i]);
      const F128 p2 =
          bje::f128_mul(bje::f128_add(left[i], left[i + 1]), bje::f128_add(right[i], right[i + 1]));
      const F128 p1 =
          bje::f128_add(bje::f128_add(p0, p2), bje::f128_mul(left[i + 1], right[i + 1]));
      message[0] = bje::f128_add(message[0], p0);
      message[1] = bje::f128_add(message[1], p1);
      message[2] = bje::f128_add(message[2], p2);
    }
    const F128 coefficient = pair[0];
#pragma unroll
    for (unsigned i = 0; i < 3; ++i) terms[i] = bje::f128_add(terms[i], bje::f128_mul(coefficient, message[i]));
  }
  bje::block_reduce<3>(terms);
  bje::finish_round_sink<3>(a.sink, terms);
}

__device__ __forceinline__ F128 gather_value(const bje::RouterSlotsGatherExitArgs& a,
                                             unsigned member, F128 range, F128 r) {
  if (range.lo > range.hi || range.hi > a.pairs_count) return {0, 0};
  F128 sum = {0, 0};
  for (uint64_t j = range.lo; j < range.hi; ++j) {
    const F128* pair = a.pairs + j * (2 + 2 * a.width);
    if (pair[1].hi != 0 || pair[1].lo != member) continue;
    const F128* left = pair + 2;
    const F128* right = left + a.width;
    sum = bje::f128_add(sum, bje::f128_mul(pair[0], bje::f128_mul(bje::bind_linear(left[0], left[1], r),
                                                                  bje::bind_linear(right[0], right[1], r))));
  }
  return sum;
}

__global__ void __launch_bounds__(kRoundThreads)
    router_gather_exit(const __grid_constant__ bje::RouterSlotsGatherExitArgs a) {
  const F128 r = *a.challenge;
  const F128 alpha = *a.alpha;
  for (unsigned m = threadIdx.x; m < a.members; m += blockDim.x) {
    a.receipt[m] = gather_value(a, m, a.ranges[m * (1 + a.shares)], r);
  }
  for (unsigned s = threadIdx.x; s < a.shares; s += blockDim.x) {
    F128 sum = {0, 0};
    for (unsigned m = 0; m < a.members; ++m) {
      sum = bje::f128_add(sum, gather_value(a, m, a.ranges[m * (1 + a.shares) + 1 + s], r));
    }
    a.out_shares[s] = bje::f128_mul(alpha, sum);
  }
}

}  // namespace

template <unsigned Groups>
static void launch_cycle_fold(const RouterFoldArgs& args, cudaStream_t stream) {
  if (args.warp_only) {
    router_fold_warp<Groups><<<args.blocks, kFoldThreads, 0, stream>>>(args);
  } else {
    router_fold<Groups><<<args.blocks, kFoldThreads, 0, stream>>>(args);
  }
}

// Zeroes partials and weight, expands `eq` and route weights, then runs the
// cycle fold, statics fold, and shard merge in one stream sequence.
extern "C" int bje_router_slots_fold(const void* raw_args, void* stream) {
  const auto* args = static_cast<const RouterFoldArgs*>(raw_args);
  const cudaStream_t s = cudaStream_t(stream);
  if (args == nullptr || args->blocks == 0 || args->blocks > kFoldBlocks ||
      args->column_count > kColumns || args->pass_count > kPasses || args->log_t >= 32 ||
      args->lo_bits > args->log_t || args->shards == 0 || args->shards > kMaxShards ||
      (args->shards & (args->shards - 1)) != 0 || args->cycles != (uint64_t(1) << args->log_t) ||
      args->weight == nullptr || args->output_weights == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t partial_fields = (args->fold_fields + args->bytecode_rows + 1) * args->shards;
  if (cudaError_t e = cudaMemsetAsync(args->partials, 0, partial_fields * sizeof(F128), s);
      e != cudaSuccess) {
    return int(e);
  }
  if (cudaError_t e = cudaMemsetAsync(args->weight, 0, args->fold_fields * sizeof(F128), s);
      e != cudaSuccess) {
    return int(e);
  }
  const uint32_t hi_len = 1u << (args->log_t - args->lo_bits);
  const uint32_t eq_len = (1u << args->lo_bits) + hi_len;
  const uint32_t init_work = eq_len > args->route_runs ? eq_len : args->route_runs;
  router_fold_init<<<grid_for(init_work > 0 ? init_work : 1u), kRoundThreads, 0, s>>>(*args);
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);

  if (args->column_count <= kDigitsPerWord) {
    launch_cycle_fold<1>(*args, s);
  } else {
    launch_cycle_fold<4>(*args, s);
  }
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);

  bool has_statics = false;
  for (unsigned p = 0; p < args->pass_count; ++p) {
    has_statics |= args->passes[p].static_sources != 0;
  }
  if (has_statics) {
    router_fold<0><<<grid_for(args->bytecode_rows + 1), kFoldThreads, 0, s>>>(*args);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  router_fold_merge<<<grid_for(args->fold_fields), kFoldThreads, 0, s>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_router_slots_gather_round(const bje::RouterSlotsGatherRoundArgs* args,
                                             void* stream) {
  if (args == nullptr || args->sink.state == nullptr || args->width == 0 ||
      (args->width & (args->width - 1)) != 0 || args->round >= 31 ||
      (1u << args->round) >= args->width ||
      (args->round != 0 && args->sink.prev_challenge_slot == bje::kAbsent) ||
      args->sink.joint_degree == 0 || args->sink.joint_degree >= bje::kWireSlots) {
    return int(cudaErrorInvalidValue);
  }
  router_gather_round<<<1, kRoundThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_router_slots_gather_exit(const bje::RouterSlotsGatherExitArgs* args,
                                            void* stream) {
  if (args == nullptr || args->receipt == nullptr || args->challenge == nullptr ||
      args->alpha == nullptr || (args->shares > 0 && args->out_shares == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  router_gather_exit<<<1, kRoundThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}
