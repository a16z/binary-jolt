// Engine `router.slots` kernels:
// - `router_fold_init`: expands split `eq(r_1)` and scatters route weights from `output_weights`.
// - `router_fold_row_words<NumWords, FirstPass, CommittedOnly>`: warp-owned register-bucketed
//   fold (up to 64 selectors x 64 bits) for batched row-selected `kTrace`/`kNextPc` and
//   `kCommittedBits` words, with zero SMEM atomics and one CTA-exit flush.
// - `router_fold<1|4>` / `router_fold_warp<1|4>`: cycle fold for remaining dynamic sources
//   with row-digit pre-filtering, lazy single-word sheet loads, and O(count) segment resets.
// - `router_fold<0>`: bytecode-static sources and the AP exit pass from per-row weight buckets.
// - `router_fold_merge`: combines fold shards and restores the high-half bit-32 anchor.
// - `router_gather_round`: multi-block prefix gather round feeding `bje::RoundSink`.
// - `router_gather_exit`: parallelized prefix gather final claims and weighted exit shares.
// Short rounds and terminals use `bje_round_multi_plain_quad` and `bje_multi_plain_quad_terminal`
// in `cuda/engine/round.cu`.

#include <type_traits>

#include "../device/router_slots/selector.cuh"
#include "common.cuh"

namespace {

using bje::F128;

constexpr unsigned kColumns = 32;
constexpr unsigned kDigitsPerWord = 8;
constexpr unsigned kRowDigits = 8;
constexpr unsigned kSources = 16;
constexpr unsigned kFactors = 3;
constexpr unsigned kPasses = 6;
constexpr unsigned kTraceWords = 8;
constexpr unsigned kRowStride = 6;
constexpr unsigned kFoldWarps = 8;
constexpr unsigned kFoldThreads = kFoldWarps * 32;
constexpr unsigned kWordWarps = 16;
constexpr unsigned kWordThreads = kWordWarps * 32;
constexpr unsigned kWordMaxSelectors = 64;
constexpr unsigned kFoldBlocks = 2048;
constexpr unsigned kMaxFoldShards = 4;
constexpr unsigned kMaxRowShards = 4;
constexpr unsigned kRoundThreads = 256;
constexpr unsigned kNone = 0xffffffffu;
constexpr uint16_t kNone16 = 0xffffu;
constexpr unsigned FULL = 0xffffffffu;

// Mode flags in `RouterFoldArgs::warp_only`.
constexpr uint32_t kModeWarpOnly = 1u << 0;
constexpr uint32_t kModeSkipRowWeights = 1u << 1;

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
  uint32_t row_shards;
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

__device__ __forceinline__ uint64_t load_sheet_word_cached(const uint64_t* rows, uint64_t cycles,
                                                           unsigned sheet, unsigned word_idx,
                                                           uint64_t cycle, unsigned& cached_key,
                                                           uint64_t& cached_word) {
  const unsigned key = (sheet << 2) | word_idx;
  if (key != cached_key) {
    const uint64_t* ptr = rows + (uint64_t(sheet) * cycles + cycle) * 4u;
    cached_word = __ldcs(&ptr[word_idx]);
    cached_key = key;
  }
  return cached_word;
}

template <unsigned Groups>
__device__ __forceinline__ void pack_digits_lazy(const RouterFoldArgs& a, const uint32_t* columns,
                                                 uint64_t cycle, PackedDigits<Groups>& digits) {
  unsigned cached_key = kNone;
  uint64_t cached_word = 0ull;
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
        const unsigned col = payload % bjg::router_selector::kSheetColumns;
        const uint64_t raw =
            load_sheet_word_cached(a.rows, a.cycles, sheet, col >> 6, cycle, cached_key,
                                   cached_word);
        digit = unsigned(raw >> (col & 63u)) & 1u;
      } else if (kind == bjg::router_selector::kChunk) {
        const unsigned y = payload & 0xffffu;
        const unsigned sheet = y / bjg::router_selector::kSheetColumns;
        const unsigned start = y % bjg::router_selector::kSheetColumns;
        const unsigned word_idx = start >> 6;
        const unsigned offset = start & 63u;
        const unsigned bits = payload >> 16;
        const unsigned indicators = (1u << bits) - 1u;
        uint64_t value =
            load_sheet_word_cached(a.rows, a.cycles, sheet, word_idx, cycle, cached_key,
                                   cached_word) >>
            offset;
        if (offset + indicators > 64u && word_idx + 1u < 4u) {
          value |= load_sheet_word_cached(a.rows, a.cycles, sheet, word_idx + 1u, cycle,
                                          cached_key, cached_word)
                   << (64u - offset);
        }
        value &= (uint64_t(1) << indicators) - 1ull;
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

__device__ __forceinline__ bool needs_committed_digits(const RouterFoldArgs& a,
                                                       const RouterPass (&passes)[kPasses],
                                                       uint64_t row_digits) {
  if (a.column_count == 0u) return false;
  for (unsigned p = 0; p < a.pass_count; ++p) {
    const RouterPass& pass = passes[p];
    const bool active = pass.dynamic_sources != 0u || (p == 0u && a.crossings_bound != 0u);
    if (!active || pass.exit != 0u) continue;
    bool ok = true;
    for (unsigned f = 0; f < pass.factor_count; ++f) {
      const unsigned col = pass.factors[f] & 0xffu;
      if (col < kRowDigits && ((row_digits >> (8u * col)) & 0xffull) == 0ull) {
        ok = false;
        break;
      }
    }
    if (ok) return true;
  }
  return false;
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
    return __ldg(&a.words[payload & 0xffu][cycle]) ^ predicted;
  }
  if constexpr (!Statics) {
    if (kind == kTrace) return __ldg(&a.words[payload][cycle]);
    if (kind == kCommittedBits) {
      const uint64_t* word = a.program + a.luts + payload;
      const unsigned w_idx = unsigned(__ldg(&word[0]));
      const unsigned y = w_idx * 64u;
      const uint64_t* sheet = bjg::router_selector::sheet_row(a.rows, a.cycles, y, cycle);
      const uint64_t raw = __ldcs(&sheet[(y % 256u) / 64u]);
      return (raw & __ldg(&word[1])) | __ldg(&word[2]);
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

__device__ __forceinline__ unsigned selector_row(const RouterPass& pass, uint64_t row_digits) {
  unsigned value = 0;
  for (unsigned f = 0; f < pass.factor_count; ++f) {
    const uint32_t factor = pass.factors[f];
    const unsigned digit = unsigned(row_digits >> (8u * (factor & 0xffu))) & 0xffu;
    if (digit == 0u) return kNone;
    value |= (digit - 1u) << (factor >> 8);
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
  if (__all_sync(FULL, (word & ~1ull) == 0ull)) {
    const uint32_t bit0 = __ballot_sync(FULL, word != 0ull);
    return {lane == 0u ? bit0 : 0u, 0u};
  }
  const uint32_t high = uint32_t(word >> 32);
  const uint32_t anchor = high & 1;
  const uint32_t residual = high ^ (0u - anchor);
  const uint32_t anchors = __ballot_sync(FULL, anchor != 0);
  const uint32_t upper = __any_sync(FULL, residual != 0) ? transpose(residual, lane) : 0;
  return {transpose(uint32_t(word), lane), lane == 0 ? anchors : upper};
}

struct BitSums {
  F128 low, high;

  // Uniform loop over `group` (identical across all 32 lanes) with broadcast SMEM loads
  // and branchless masked XOR to avoid warp divergence.
  __device__ __forceinline__ void accumulate(uint32_t group, BitMasks bits,
                                             const F128 (&weights)[32]) {
    const uint32_t lo = bits.low & group, hi = bits.high & group;
    if (__all_sync(FULL, hi == 0)) {
      for (uint32_t rest = group; rest != 0; rest &= rest - 1) {
        const unsigned i = __ffs(rest) - 1;
        const F128 w = weights[i];
        const uint64_t ml = 0ull - uint64_t((lo >> i) & 1u);
        low.lo ^= w.lo & ml;
        low.hi ^= w.hi & ml;
      }
    } else {
      for (uint32_t rest = group; rest != 0; rest &= rest - 1) {
        const unsigned i = __ffs(rest) - 1;
        const F128 w = weights[i];
        const uint64_t ml = 0ull - uint64_t((lo >> i) & 1u);
        const uint64_t mh = 0ull - uint64_t((hi >> i) & 1u);
        low.lo ^= w.lo & ml;
        low.hi ^= w.hi & ml;
        high.lo ^= w.lo & mh;
        high.hi ^= w.hi & mh;
      }
    }
  }

  __device__ __forceinline__ void emit(F128* fold, uint32_t at) const {
    scatter(fold, at, low);
    scatter(fold, at + 32, high);
  }
};

// One node per distinct selector in a warp. Its leader's thread index encodes
// both the tile containing the weights and a unique slot for the link.
// `head` stays all `kNone` and `count == 0` between calls via O(count) reset.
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

  __device__ __forceinline__ void init() {
    for (unsigned k = threadIdx.x; k < kKeys; k += kFoldThreads) head[k] = kNone;
    if (threadIdx.x == 0u) count = 0u;
  }

  template <unsigned Groups>
  __device__ __forceinline__ void fold_pass(
      const RouterFoldArgs& a, const RouterPass& pass, const uint32_t* indices, F128* fold,
      uint64_t cycle, const uint64_t* row, const PackedDigits<Groups>& digits, unsigned h,
      const F128 (&weights)[kFoldWarps][32], bool single_accum, F128& single_lo, F128& single_hi) {
    if (!__syncthreads_or(h != kNone)) return;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t same = __match_any_sync(FULL, h);
    if (h != kNone && lane == unsigned(__ffs(same) - 1)) {
      peers[tid] = same;
      const unsigned prev = atomicExch(&head[h], tid);
      next[tid] = prev == kNone ? kNone16 : uint16_t(prev);
      if (prev == kNone) keys[atomicAdd(&count, 1u)] = uint16_t(h);
    }

    unsigned n_keys = 0u;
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
      n_keys = count;
      uint32_t slot_mask = 0;
      for (unsigned sl = 0; sl < n; ++sl) {
        if (__any_sync(FULL, lane < kFoldWarps && active[sl][lane] != 0)) slot_mask |= 1u << sl;
      }
      if (slot_mask != 0) {
        const unsigned total_tasks = n_keys * n;
        for (unsigned task = warp; task < total_tasks; task += kFoldWarps) {
          static_assert(kBatch <= 3, "extend the constant divisors for larger source batches");
          const unsigned segment = n == 3 ? task / 3 : (n == 2 ? task / 2 : task);
          const unsigned slot = task - segment * n;
          if (((slot_mask >> slot) & 1u) == 0) continue;
          const unsigned key = keys[segment];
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
          if (single_accum) {
            single_lo = bje::f128_add(single_lo, sums.low);
            single_hi = bje::f128_add(single_hi, sums.high);
          } else {
            const unsigned at = offsets[slot] + __ldg(&indices[pass.sel_offset + key]);
            sums.emit(fold, at + lane);
          }
        }
      }
      __syncthreads();
    }
    for (unsigned k = tid; k < n_keys; k += kFoldThreads) head[keys[k]] = kNone;
    if (tid == 0u) count = 0u;
    __syncthreads();
  }
};

struct NoSegments {};

struct WordBatch {
  uint32_t pass_idx;
  uint32_t src_idx[3];
  uint32_t first_flags;
};

__device__ __forceinline__ F128* row_weights(const RouterFoldArgs& a) {
  return a.partials + a.fold_fields * a.shards;
}

// Warp-owned register-bucketed fold for up to 3 row-selected source words per launch
// (`pass.selectors <= 64`). Phase 1 fills conflict-free per-warp selector bitmasks
// `s_bucket[warp][sel]` with zero atomics; Phase 2 assigns each warp up to 4 exclusive
// selectors (`warp + sub * 16`) and accumulates all 64 bits directly in registers,
// flushing once at CTA exit in bit-32 residual form for `router_fold_merge`.
template <unsigned NumWords, bool FirstPass, bool CommittedOnly>
__global__ void __launch_bounds__(kWordThreads, 1)
    router_fold_row_words(const __grid_constant__ RouterFoldArgs a, const WordBatch batch) {
  __shared__ uint32_t s_bucket[kWordWarps][kWordMaxSelectors];
  __shared__ F128 s_weight[kWordThreads];
  __shared__ uint64_t s_words[NumWords][kWordThreads];
  __shared__ const uint64_t* s_trace_ptr[NumWords];
  __shared__ uint32_t s_meta[NumWords];
  __shared__ uint64_t s_cb_mask[NumWords];
  __shared__ uint64_t s_cb_const[NumWords];

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned warp = tid >> 5;
  const RouterPass& pass = a.passes[batch.pass_idx];
  const unsigned n_sel = pass.selectors;

  if (tid < NumWords) {
    const uint32_t source = pass.sources[batch.src_idx[tid]];
    const uint32_t payload = source & 0xffffffu;
    if constexpr (CommittedOnly) {
      const uint64_t* desc = a.program + a.luts + payload;
      s_meta[tid] = uint32_t(__ldg(&desc[0]));
      s_cb_mask[tid] = __ldg(&desc[1]);
      s_cb_const[tid] = __ldg(&desc[2]);
    } else {
      const bool is_next_pc = (source >> 24) == kNextPc;
      s_trace_ptr[tid] = a.words[is_next_pc ? (payload & 0xffu) : payload];
      s_meta[tid] = is_next_pc ? ((1u << 31) | (payload >> 8)) : 0u;
    }
  }
  __syncthreads();

  bool same_sheet = false;
  unsigned common_sheet = 0u;
  if constexpr (CommittedOnly) {
    common_sheet = s_meta[0] >> 2;
    same_sheet = (NumWords > 1u);
#pragma unroll
    for (unsigned k = 1u; k < NumWords; ++k) {
      if ((s_meta[k] >> 2) != common_sheet) same_sheet = false;
    }
  }

  const unsigned shard = blockIdx.x & (a.shards - 1u);
  const unsigned row_shard = (blockIdx.x + warp) & (a.row_shards - 1u);
  F128* fold = a.partials + shard * a.fold_fields;
  const uint32_t* indices = reinterpret_cast<const uint32_t*>(a.program + a.indices);
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1ull;
  const F128* hi = a.eq + (uint64_t(1) << a.lo_bits);
  const uint64_t stride = uint64_t(gridDim.x) * kWordThreads;
  const uint64_t buckets = a.bytecode_rows + 1ull;
  const bool do_statics = FirstPass && ((batch.first_flags & 1u) != 0u);
  const bool do_crossings =
      FirstPass && ((batch.first_flags & 2u) != 0u) &&
      (a.history_fault == nullptr || *a.history_fault == 0u);

  F128 acc_lo[NumWords][4];
  F128 acc_hi[NumWords][4];
#pragma unroll
  for (unsigned k = 0; k < NumWords; ++k) {
#pragma unroll
    for (unsigned sub = 0; sub < 4u; ++sub) {
      acc_lo[k][sub] = F128{0ull, 0ull};
      acc_hi[k][sub] = F128{0ull, 0ull};
    }
  }

  for (uint64_t base = uint64_t(blockIdx.x) * kWordThreads; base < a.cycles; base += stride) {
    s_bucket[warp][lane] = 0u;
    s_bucket[warp][lane + 32u] = 0u;
    __syncwarp();

    const uint64_t i = base + tid;
    F128 weight{0ull, 0ull};
    uint64_t index = a.bytecode_rows;
    if (i < a.cycles) {
      const uint64_t fetched = __ldcs(&a.index[i]);
      index = fetched < a.bytecode_rows ? fetched : a.bytecode_rows;
      weight = bje::f128_mul(bje::load_nc(&a.eq[i & lo_mask]), bje::load_nc(&hi[i >> a.lo_bits]));
    }
    const uint32_t live = __ballot_sync(FULL, (weight.lo | weight.hi) != 0ull);
    unsigned key = kNone;
    if (live != 0u) {
      const bool valid = ((live >> lane) & 1u) != 0u;
      if constexpr (FirstPass) {
        if (do_statics) {
          const uint32_t peers = __match_any_sync(FULL, unsigned(index)) & live;
          if (valid) {
            const F128 contribution =
                (peers & (peers - 1u)) == 0u ? weight : reduce_peers(peers, weight);
            if (lane == unsigned(__ffs(peers) - 1)) {
              scatter(row_weights(a) + row_shard * buckets, unsigned(index), contribution);
            }
          }
        }
      }

      const uint64_t* row = index < a.bytecode_rows ? a.program + index * kRowStride : nullptr;
      const uint64_t row_digits = row != nullptr ? __ldg(&row[4]) : 0ull;
      const unsigned h = valid ? selector_row(pass, row_digits) : kNone;

      if constexpr (FirstPass) {
        if (do_crossings) {
          const unsigned sel = h != kNone ? __ldg(&indices[pass.sel_offset + h]) : kNone;
          const uint32_t same_sel = __match_any_sync(FULL, sel);
          for (unsigned f = 0; f < 2; ++f) {
            if (a.crossings[f] == nullptr) continue;
            const bool set =
                sel != kNone && ((__ldcs(&a.crossings[f][i >> 6]) >> (i & 63u)) & 1ull) != 0ull;
            uint32_t cleft = __ballot_sync(FULL, set);
            while (cleft != 0u) {
              const unsigned leader = __ffs(cleft) - 1;
              const uint32_t group = __shfl_sync(FULL, same_sel, leader) & cleft;
              const unsigned at = a.crossing_src[f] + __shfl_sync(FULL, sel, leader);
              cleft &= ~group;
              if ((group >> lane) & 1u) {
                const F128 total =
                    (group & (group - 1u)) == 0u ? weight : reduce_peers(group, weight);
                if (lane == leader) scatter(fold, at, total);
              }
            }
          }
        }
      }

      if (h != kNone) {
        uint64_t any_nz = 0ull;
        if constexpr (CommittedOnly) {
          if (same_sheet) {
            const uint64_t* ptr = a.rows + (uint64_t(common_sheet) * a.cycles + i) * 4u;
            const ulonglong2 lo_pair = __ldcs(reinterpret_cast<const ulonglong2*>(ptr));
#pragma unroll
            for (unsigned k = 0; k < NumWords; ++k) {
              const unsigned lane_w = s_meta[k] & 3u;
              if (lane_w < 2u) {
                const uint64_t w =
                    ((lane_w == 0u ? lo_pair.x : lo_pair.y) & s_cb_mask[k]) | s_cb_const[k];
                s_words[k][tid] = w;
                any_nz |= w;
              }
            }
            const ulonglong2 hi_pair = __ldcs(reinterpret_cast<const ulonglong2*>(ptr + 2));
#pragma unroll
            for (unsigned k = 0; k < NumWords; ++k) {
              const unsigned lane_w = s_meta[k] & 3u;
              if (lane_w >= 2u) {
                const uint64_t w =
                    ((lane_w == 2u ? hi_pair.x : hi_pair.y) & s_cb_mask[k]) | s_cb_const[k];
                s_words[k][tid] = w;
                any_nz |= w;
              }
            }
          } else {
#pragma unroll
            for (unsigned k = 0; k < NumWords; ++k) {
              const unsigned w_idx = s_meta[k];
              const uint64_t* ptr = a.rows + (uint64_t(w_idx >> 2) * a.cycles + i) * 4u;
              const uint64_t w = (__ldcs(&ptr[w_idx & 3u]) & s_cb_mask[k]) | s_cb_const[k];
              s_words[k][tid] = w;
              any_nz |= w;
            }
          }
        } else {
#pragma unroll
          for (unsigned k = 0; k < NumWords; ++k) {
            uint64_t w = __ldcs(&s_trace_ptr[k][i]);
            const uint32_t meta = s_meta[k];
            if ((meta & (1u << 31)) != 0u) {
              w ^= (row != nullptr ? __ldg(&row[meta & 0x7fffffffu]) : 0ull);
            }
            s_words[k][tid] = w;
            any_nz |= w;
          }
        }
        if (any_nz != 0ull) {
          key = h;
          s_weight[tid] = weight;
        }
      }

      const uint32_t peers = __match_any_sync(FULL, key);
      if (key != kNone && lane == unsigned(__ffs(peers) - 1)) {
        s_bucket[warp][key] = peers;
      }
    }

    if (!__syncthreads_or(key != kNone)) continue;

#pragma unroll
    for (unsigned sub = 0; sub < 4u; ++sub) {
      const unsigned sel_h = warp + sub * kWordWarps;
      if (sel_h < n_sel) {
        for (unsigned src_w = 0; src_w < kWordWarps; ++src_w) {
          uint32_t mask = s_bucket[src_w][sel_h];
          while (mask != 0u) {
            const unsigned l = unsigned(__ffs(mask) - 1);
            mask &= mask - 1u;
            const unsigned idx = src_w * 32u + l;
            const F128 wt = s_weight[idx];
#pragma unroll
            for (unsigned k = 0; k < NumWords; ++k) {
              const uint64_t wv = s_words[k][idx];
              if (wv != 0ull) {
                const uint32_t wv_lo = uint32_t(wv);
                const uint32_t wv_hi = uint32_t(wv >> 32);
                if (wv_lo != 0u) {
                  const uint64_t ml = 0ull - uint64_t((wv_lo >> lane) & 1u);
                  acc_lo[k][sub].lo ^= wt.lo & ml;
                  acc_lo[k][sub].hi ^= wt.hi & ml;
                }
                if (wv_hi != 0u) {
                  const uint64_t mh = 0ull - uint64_t((wv_hi >> lane) & 1u);
                  acc_hi[k][sub].lo ^= wt.lo & mh;
                  acc_hi[k][sub].hi ^= wt.hi & mh;
                }
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (unsigned k = 0; k < NumWords; ++k) {
    const uint32_t src_off = __ldg(&indices[pass.src_offset + batch.src_idx[k]]);
#pragma unroll
    for (unsigned sub = 0; sub < 4u; ++sub) {
      const unsigned sel_h = warp + sub * kWordWarps;
      if (sel_h < n_sel) {
        const uint32_t at = src_off + __ldg(&indices[pass.sel_offset + sel_h]);
        scatter(fold, at + lane, acc_lo[k][sub]);
        const F128 hi_v = acc_hi[k][sub];
        const F128 anchor{__shfl_sync(FULL, hi_v.lo, 0), __shfl_sync(FULL, hi_v.hi, 0)};
        const F128 enc_hi = (lane == 0u) ? hi_v : bje::f128_add(hi_v, anchor);
        scatter(fold, at + 32u + lane, enc_hi);
      }
    }
  }
}

template <unsigned Groups, bool Aggregate>
__device__ __forceinline__ void fold_tiles(const RouterFoldArgs& a) {
  constexpr bool Statics = Groups == 0;
  __shared__ RouterPass passes[kPasses];
  __shared__ uint32_t columns[kColumns];
  __shared__ F128 weights[kFoldWarps][32];
  __shared__ std::conditional_t<Aggregate, Segments, NoSegments> segments;
  for (unsigned i = threadIdx.x; i < kPasses; i += blockDim.x) passes[i] = a.passes[i];
  for (unsigned i = threadIdx.x; i < kColumns; i += blockDim.x) columns[i] = a.columns[i];
  if constexpr (Aggregate) segments.init();
  __syncthreads();
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  const unsigned shard = (blockIdx.x + warp) & (a.shards - 1u);
  const unsigned row_shard = (blockIdx.x + warp) & (a.row_shards - 1u);
  F128* fold = a.partials + shard * a.fold_fields;
  const uint32_t* indices = reinterpret_cast<const uint32_t*>(a.program + a.indices);
  const uint64_t lo_mask = (uint64_t(1) << a.lo_bits) - 1;
  const F128* hi = a.eq + (uint64_t(1) << a.lo_bits);
  const uint64_t stride = uint64_t(gridDim.x) * kFoldThreads;
  const uint64_t buckets = a.bytecode_rows + 1;
  const uint64_t items = Statics ? buckets : a.cycles;
  bool has_statics = false;
  unsigned single_pass = kNone;
  for (unsigned p = 0; p < a.pass_count; ++p) {
    has_statics |= passes[p].static_sources != 0;
    if constexpr (Aggregate && !Statics) {
      if (single_pass == kNone && passes[p].exit == 0u && passes[p].selectors == 1u &&
          passes[p].dynamic_sources != 0u && __popc(passes[p].dynamic_sources) <= 2) {
        single_pass = p;
      }
    }
  }
  const bool emit_row_weights =
      !Statics && has_statics && ((a.warp_only & kModeSkipRowWeights) == 0u);
  F128 single_lo{0ull, 0ull};
  F128 single_hi{0ull, 0ull};

  for (uint64_t base = uint64_t(blockIdx.x) * kFoldThreads; base < items; base += stride) {
    const uint64_t i = base + threadIdx.x;
    F128 weight{0, 0};
    uint64_t index = a.bytecode_rows;
    if (i < items) {
      if constexpr (Statics) {
        index = i;
        for (unsigned s = 0; s < a.row_shards; ++s) {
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
      if (emit_row_weights) {
        const uint32_t peers = __match_any_sync(FULL, unsigned(index)) & live;
        if ((live >> lane) & 1) {
          const F128 contribution =
              (peers & (peers - 1)) == 0 ? weight : reduce_peers(peers, weight);
          if (lane == unsigned(__ffs(peers) - 1)) {
            scatter(row_weights(a) + row_shard * buckets, unsigned(index), contribution);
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
      if (valid && needs_committed_digits(a, passes, row_digits)) {
        pack_digits_lazy<Groups>(a, columns, i, digits);
      }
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
          segments.fold_pass(a, pass, indices, fold, i, row, digits, h, weights, p == single_pass,
                             single_lo, single_hi);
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
            if ((word >> lane) & 1) scatter(fold, src + sel + lane, total);
            if ((encoded >> lane) & 1) scatter(fold, src + sel + lane + 32, total);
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
          sums.emit(fold, at + lane);
        }
      }
    }
    __syncwarp();
  }

  if constexpr (Aggregate && !Statics) {
    if (single_pass != kNone) {
      const RouterPass& pass = passes[single_pass];
      unsigned rem = pass.dynamic_sources;
      unsigned slot = 0u;
      while (rem != 0u) {
        const unsigned s = unsigned(__ffs(rem) - 1);
        rem &= rem - 1u;
        if (warp == slot) {
          const unsigned at =
              __ldg(&indices[pass.src_offset + s]) + __ldg(&indices[pass.sel_offset]);
          scatter(fold, at + lane, single_lo);
          scatter(fold, at + 32u + lane, single_hi);
        }
        ++slot;
      }
    }
  }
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
__global__ void __launch_bounds__(kFoldThreads, Groups == 4 ? 2 : 4)
    router_fold(const __grid_constant__ RouterFoldArgs a) {
  fold_tiles<Groups, Groups != 0>(a);
}

template <unsigned Groups>
__global__ void __launch_bounds__(kFoldThreads, Groups == 4 ? 2 : 4)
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

// Multi-block prefix gather round: each thread owns its pairs, binds into the low half,
// accumulates `[c_0, c_1, c_2]`, and finishes via `bje::grid_xor_cta<3>` + `bje::RoundSink`.
__global__ void __launch_bounds__(kRoundThreads)
    router_gather_round(const __grid_constant__ bje::RouterSlotsGatherRoundArgs a) {
  const unsigned remaining = a.width >> a.round;
  const F128 r = (a.round != 0 && a.sink.prev_challenge_slot != bje::kAbsent)
                     ? a.sink.data[a.sink.prev_challenge_slot]
                     : F128{0, 0};
  const F128* ranges = a.pairs - uint64_t(a.members) * (1 + a.shares);
  F128 terms[3] = {{0, 0}, {0, 0}, {0, 0}};
  for (uint64_t j = global_thread(); j < a.count; j += grid_stride()) {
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
    for (unsigned i = 0; i < 3; ++i) {
      terms[i] = bje::f128_add(terms[i], bje::f128_mul(coefficient, message[i]));
    }
  }
  if (bje::grid_xor_cta<3>(terms, a.sink.partials, &a.sink.state->arrival_counter)) {
    bje::finish_round_sink<3>(a.sink, terms);
  }
}

__device__ __forceinline__ F128 gather_pair(const bje::RouterSlotsGatherExitArgs& a,
                                            unsigned member, uint64_t j, F128 r) {
  const F128* pair = a.pairs + j * (2 + 2 * a.width);
  if (pair[1].hi != 0 || pair[1].lo != member) return {0, 0};
  const F128* left = pair + 2;
  const F128* right = left + a.width;
  return bje::f128_mul(pair[0], bje::f128_mul(bje::bind_linear(left[0], left[1], r),
                                              bje::bind_linear(right[0], right[1], r)));
}

// One CTA per member receipt or exit share, parallelizing the pair scan across all 256 threads.
__global__ void __launch_bounds__(kRoundThreads)
    router_gather_exit(const __grid_constant__ bje::RouterSlotsGatherExitArgs a) {
  const F128 r = *a.challenge;
  const F128 alpha = *a.alpha;
  F128 acc[1] = {{0, 0}};
  if (blockIdx.x < a.members) {
    const unsigned m = blockIdx.x;
    const F128 range = a.ranges[m * (1 + a.shares)];
    if (range.lo <= range.hi && range.hi <= a.pairs_count) {
      for (uint64_t j = range.lo + threadIdx.x; j < range.hi; j += blockDim.x) {
        acc[0] = bje::f128_add(acc[0], gather_pair(a, m, j, r));
      }
    }
    bje::block_reduce<1>(acc);
    if (threadIdx.x == 0) a.receipt[m] = acc[0];
  } else {
    const unsigned s = blockIdx.x - a.members;
    for (unsigned m = 0; m < a.members; ++m) {
      const F128 range = a.ranges[m * (1 + a.shares) + 1 + s];
      if (range.lo <= range.hi && range.hi <= a.pairs_count) {
        for (uint64_t j = range.lo + threadIdx.x; j < range.hi; j += blockDim.x) {
          acc[0] = bje::f128_add(acc[0], gather_pair(a, m, j, r));
        }
      }
    }
    bje::block_reduce<1>(acc);
    if (threadIdx.x == 0) a.out_shares[s] = bje::f128_mul(alpha, acc[0]);
  }
}

static bool is_row_word_pass(const RouterPass& pass) {
  if (pass.exit != 0 || pass.selectors == 0 || pass.selectors > kWordMaxSelectors) return false;
  for (unsigned f = 0; f < pass.factor_count; ++f) {
    if ((pass.factors[f] & 0xffu) >= kRowDigits) return false;
  }
  return true;
}

template <bool CommittedOnly>
static cudaError_t launch_row_words(const RouterFoldArgs& args, const WordBatch& batch,
                                    unsigned count, unsigned blocks, cudaStream_t stream) {
  const bool first = batch.first_flags != 0u;
  if (count == 3u) {
    if (first) {
      router_fold_row_words<3, true, CommittedOnly><<<blocks, kWordThreads, 0, stream>>>(args, batch);
    } else {
      router_fold_row_words<3, false, CommittedOnly><<<blocks, kWordThreads, 0, stream>>>(args, batch);
    }
  } else if (count == 2u) {
    if (first) {
      router_fold_row_words<2, true, CommittedOnly><<<blocks, kWordThreads, 0, stream>>>(args, batch);
    } else {
      router_fold_row_words<2, false, CommittedOnly><<<blocks, kWordThreads, 0, stream>>>(args, batch);
    }
  } else {
    if (first) {
      router_fold_row_words<1, true, CommittedOnly><<<blocks, kWordThreads, 0, stream>>>(args, batch);
    } else {
      router_fold_row_words<1, false, CommittedOnly><<<blocks, kWordThreads, 0, stream>>>(args, batch);
    }
  }
  return cudaGetLastError();
}

}  // namespace

template <unsigned Groups>
static void launch_cycle_fold(const RouterFoldArgs& args, cudaStream_t stream) {
  if ((args.warp_only & kModeWarpOnly) != 0u) {
    router_fold_warp<Groups><<<args.blocks, kFoldThreads, 0, stream>>>(args);
  } else {
    router_fold<Groups><<<args.blocks, kFoldThreads, 0, stream>>>(args);
  }
}

// Zeroes partials and weight, expands `eq` and route weights, then runs the
// batched row-word register-bucketed folds, residual cycle fold, statics fold, and shard merge.
extern "C" int bje_router_slots_fold(const void* raw_args, void* stream) {
  const auto* args = static_cast<const RouterFoldArgs*>(raw_args);
  const cudaStream_t s = cudaStream_t(stream);
  if (args == nullptr || args->blocks == 0 || args->blocks > kFoldBlocks ||
      args->column_count > kColumns || args->pass_count > kPasses || args->log_t >= 32 ||
      args->lo_bits > args->log_t || args->shards == 0 || args->shards > kMaxFoldShards ||
      (args->shards & (args->shards - 1)) != 0 || args->row_shards == 0 ||
      args->row_shards > kMaxRowShards || (args->row_shards & (args->row_shards - 1)) != 0 ||
      args->cycles != (uint64_t(1) << args->log_t) || args->weight == nullptr ||
      args->output_weights == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t partial_fields =
      args->fold_fields * args->shards + (args->bytecode_rows + 1) * args->row_shards;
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

  bool has_statics = false;
  for (unsigned p = 0; p < args->pass_count; ++p) {
    has_statics |= args->passes[p].static_sources != 0;
  }

  RouterFoldArgs rest_args = *args;
  bool done_statics = false;
  bool done_crossings = false;
  if ((args->warp_only & kModeWarpOnly) == 0u) {
    const uint64_t max_word_blocks = (args->cycles + kWordThreads - 1) / kWordThreads;
    unsigned target_word_blocks = (args->blocks + 3u) / 4u;
    if (target_word_blocks < 2u) target_word_blocks = 2u;
    const unsigned word_blocks = unsigned(
        max_word_blocks < target_word_blocks ? max_word_blocks : target_word_blocks);
    for (unsigned p = 0; p < args->pass_count; ++p) {
      const RouterPass& pass = args->passes[p];
      if (!is_row_word_pass(pass)) continue;
      uint32_t trace_srcs[kSources];
      uint32_t cb_srcs[kSources];
      unsigned n_trace = 0u;
      unsigned n_cb = 0u;
      unsigned dyn = pass.dynamic_sources;
      while (dyn != 0u) {
        const unsigned src_i = unsigned(__builtin_ctz(dyn));
        dyn &= dyn - 1u;
        const unsigned kind = pass.sources[src_i] >> 24;
        if (kind == kTrace || kind == kNextPc) {
          trace_srcs[n_trace++] = src_i;
        } else if (kind == kCommittedBits) {
          cb_srcs[n_cb++] = src_i;
        }
      }
      auto run_group = [&](const uint32_t* srcs, unsigned total, bool committed) -> cudaError_t {
        for (unsigned off = 0; off < total;) {
          const unsigned n = (total - off >= 3u) ? 3u : (total - off);
          const bool need_statics = has_statics && !done_statics;
          const bool need_crossings = p == 0u && args->crossings_bound != 0u && !done_crossings;
          WordBatch batch{};
          batch.pass_idx = p;
          batch.first_flags = (need_statics ? 1u : 0u) | (need_crossings ? 2u : 0u);
          for (unsigned k = 0; k < n; ++k) batch.src_idx[k] = srcs[off + k];
          const cudaError_t e = committed
                                    ? launch_row_words<true>(*args, batch, n, word_blocks, s)
                                    : launch_row_words<false>(*args, batch, n, word_blocks, s);
          if (e != cudaSuccess) return e;
          for (unsigned k = 0; k < n; ++k) {
            rest_args.passes[p].dynamic_sources &= ~(1u << srcs[off + k]);
          }
          if (need_statics) done_statics = true;
          if (need_crossings) done_crossings = true;
          off += n;
        }
        return cudaSuccess;
      };
      if (cudaError_t e = run_group(trace_srcs, n_trace, false); e != cudaSuccess) return int(e);
      if (cudaError_t e = run_group(cb_srcs, n_cb, true); e != cudaSuccess) return int(e);
    }
  }

  if (done_statics) rest_args.warp_only |= kModeSkipRowWeights;
  if (done_crossings) rest_args.crossings_bound = 0u;

  bool has_rest = rest_args.crossings_bound != 0u || (has_statics && !done_statics);
  for (unsigned p = 0; p < rest_args.pass_count; ++p) {
    has_rest |= rest_args.passes[p].dynamic_sources != 0u;
  }
  if (has_rest) {
    if (rest_args.column_count <= kDigitsPerWord) {
      launch_cycle_fold<1>(rest_args, s);
    } else {
      launch_cycle_fold<4>(rest_args, s);
    }
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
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
      args->sink.joint_degree == 0 || args->sink.joint_degree >= bje::kWireSlots ||
      args->sink.blocks == 0 || args->sink.blocks > bje::kMaxBlocks) {
    return int(cudaErrorInvalidValue);
  }
  router_gather_round<<<args->sink.blocks, kRoundThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_router_slots_gather_exit(const bje::RouterSlotsGatherExitArgs* args,
                                            void* stream) {
  if (args == nullptr || args->receipt == nullptr || args->challenge == nullptr ||
      args->alpha == nullptr || (args->shares > 0 && args->out_shares == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  const unsigned total = args->members + args->shares;
  if (total == 0) return int(cudaSuccess);
  router_gather_exit<<<total, kRoundThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}
