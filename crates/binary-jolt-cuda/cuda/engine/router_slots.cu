// The outer point determines the cycle fold. The short-lane draws determine
// the route weights later, after the family prefix has been prepared.
#include "../device/router_slots/selector.cuh"
#include "common.cuh"

namespace {

using bje::F128;

constexpr unsigned kColumns = 32;
constexpr unsigned kDigitsPerWord = 8;
constexpr unsigned kSources = 16;
constexpr unsigned kFactors = 3;
constexpr unsigned kPasses = 6;
constexpr unsigned kTraceWords = 8;
constexpr unsigned kRowStride = 6;
constexpr unsigned kFoldWarps = 8;
constexpr unsigned kFoldThreads = kFoldWarps * 32;
constexpr unsigned kKeys = 512;
constexpr unsigned kBatch = 5;
constexpr unsigned kFoldBlocks = 2048;
constexpr unsigned kMaxFoldShards = 4;
constexpr unsigned kMaxRowShards = 4;
constexpr unsigned kRoundThreads = 256;
constexpr unsigned kNone = 0xffffffffu;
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
  F128* partials;
  const uint64_t* crossings[2];
  const uint32_t* history_fault;
  uint64_t cycles;
  uint64_t bytecode_rows;
  uint64_t fold_fields;
  uint64_t luts;
  uint64_t indices;
  uint64_t r_1[32][2];
  uint32_t log_t;
  uint32_t lo_bits;
  uint32_t blocks;
  uint32_t column_count;
  uint32_t pass_count;
  uint32_t shards;
  uint32_t crossings_bound;
  uint32_t crossing_src[2];
  uint32_t row_shards;
  uint32_t columns[kColumns];
  RouterPass passes[kPasses];
};

static_assert(sizeof(RouterPass) == 112);
static_assert(sizeof(RouterFoldArgs) ==
              17 * 8 + 69 * 8 + 10 * 4 + kColumns * 4 + kPasses * 112);

namespace {

template <unsigned Groups>
struct PackedDigits {
  uint64_t row;
  uint64_t words[Groups == 0 ? 1 : Groups];
  unsigned sheet_key = kNone;
  uint64_t sheet_word = 0;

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
  unsigned& cached_key = digits.sheet_key;
  uint64_t& cached_word = digits.sheet_word;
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
      const uint64_t raw =
          digits.sheet_key == w_idx ? digits.sheet_word : __ldcs(&sheet[(y % 256u) / 64u]);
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

__device__ __forceinline__ F128* row_weights(const RouterFoldArgs& a) {
  return a.partials + a.fold_fields * a.shards;
}

// Each warp writes one shard. Match the final field index, since different
// selectors and bit positions can be active at the same instruction.
__device__ __forceinline__ void scatter_key(F128* fold, unsigned at, F128 weight, unsigned active) {
  const unsigned peers = __match_any_sync(active, at);
  const F128 sum = (peers & (peers - 1)) ? reduce_peers(peers, weight) : weight;
  if ((threadIdx.x & 31u) == unsigned(__ffs(peers) - 1)) scatter(fold, at, sum);
}

__device__ __forceinline__ void scatter_bits(F128* fold, unsigned at, uint64_t bits, F128 w) {
  for (; bits; bits &= bits - 1) {
    scatter_key(fold, at + __ffsll(bits) - 1, w, __activemask());
  }
}

// A tile stores one mask per nonempty (selector, warp). The directory only
// needs the leader lane and a bitmap of participating warps. A consumer warp
// owns a single (selector, source) and emits at most two fields per lane.
struct Tile {
  F128 weights[kFoldThreads];
  uint64_t words[kBatch][kFoldThreads];
  uint32_t active[kBatch][kFoldWarps];
  unsigned owners[kKeys];
  uint8_t leader[kFoldWarps][kKeys];
  uint32_t peers[kFoldThreads];
  unsigned keys[kFoldThreads];
  unsigned count;
  unsigned offsets[kBatch];

  __device__ __forceinline__ void accumulate(F128* fold, const uint32_t* selectors,
                                             unsigned key, unsigned slot) const {
    const unsigned lane = threadIdx.x & 31u;
    F128 low{}, high{};
    for (unsigned src = owners[key]; src; src &= src - 1) {
      const unsigned w = __ffs(src) - 1;
      const unsigned base = 32u * w;
      unsigned mask = peers[base + leader[w][key]] & active[slot][w];
      while (mask) {
        const unsigned t = base + __ffs(mask) - 1;
        mask &= mask - 1;
        const uint64_t x = words[slot][t];
        const F128 weight = weights[t];
        const uint64_t ml = 0ull - ((uint32_t(x) >> lane) & 1u);
        const uint64_t mh = 0ull - ((uint32_t(x >> 32) >> lane) & 1u);
        low.lo ^= weight.lo & ml;
        low.hi ^= weight.hi & ml;
        high.lo ^= weight.lo & mh;
        high.hi ^= weight.hi & mh;
      }
    }
    const unsigned at = offsets[slot] + __ldg(&selectors[key]) + lane;
    scatter(fold, at, low);
    scatter(fold, at + 32, high);
  }

  template <unsigned Groups>
  __device__ __forceinline__ void apply(const RouterFoldArgs& a, const RouterPass& pass,
                                        unsigned h, const uint64_t* row, uint64_t i,
                                        const PackedDigits<Groups>& digits, F128* fold) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const auto* index = reinterpret_cast<const uint32_t*>(a.program + a.indices);
    const auto* selectors = index + pass.sel_offset;
    unsigned dense = pass.dynamic_sources;
    // Indicator words and constants have few set bits. They never need a
    // 64-lane reduction or a sign-bit residual.
    for (unsigned left = dense; left; left &= left - 1) {
      const unsigned s = __ffs(left) - 1;
      const unsigned kind = pass.sources[s] >> 24;
      if (kind == kCommittedBits || kind == kBits) {
        dense &= ~(1u << s);
        if (h != kNone) {
          const uint64_t x = source_word<false>(a, pass.sources[s], i, row, digits);
          if (x) {
            const unsigned at = __ldg(&index[pass.src_offset + s]) + __ldg(&selectors[h]);
            scatter_bits(fold, at, x, weights[tid]);
          }
        }
      }
    }
    if (!dense || !__syncthreads_or(h != kNone)) return;

    // The widest production selectors (Shift and Compare) use nine bits.
    for (unsigned first = 0; first < pass.selectors; first += kKeys) {
      const unsigned key = h - first;
      const unsigned width = min(kKeys, pass.selectors - first);
      if (tid == 0) count = 0;
      for (unsigned k = tid; k < width; k += kFoldThreads) owners[k] = 0;
      __syncthreads();
      const uint32_t same = __match_any_sync(FULL, key);
      if (key < width && lane == unsigned(__ffs(same) - 1)) {
        peers[tid] = same;
        leader[warp][key] = uint8_t(lane);
        if (!atomicOr(&owners[key], 1u << warp)) keys[atomicAdd(&count, 1u)] = key;
      }
      unsigned remaining = dense;
      while (remaining) {
        unsigned n = 0;
        for (; n < kBatch && remaining; ++n, remaining &= remaining - 1) {
          const unsigned s = __ffs(remaining) - 1;
          if (tid == 0) offsets[n] = __ldg(&index[pass.src_offset + s]);
          const uint64_t x = key < width ? source_word<false>(a, pass.sources[s], i, row, digits) : 0;
          words[n][tid] = x;
          const uint32_t mask = __ballot_sync(FULL, x != 0);
          if (lane == 0) active[n][warp] = mask;
        }
        __syncthreads();
        for (unsigned job = warp; job < count * n; job += kFoldWarps) {
          const unsigned group = job / n;
          accumulate(fold, selectors + first, keys[group], job - group * n);
        }
        __syncthreads();
      }
    }
  }
};

template <unsigned Groups>
__global__ void __launch_bounds__(kFoldThreads, 2)
    router_fold_cycles(const __grid_constant__ RouterFoldArgs a) {
  __shared__ Tile tile;
  __shared__ RouterPass passes[kPasses];
  __shared__ uint32_t columns[kColumns];
  const unsigned tid = threadIdx.x, warp = tid >> 5;
  if (tid < a.pass_count) passes[tid] = a.passes[tid];
  if (tid < a.column_count) columns[tid] = a.columns[tid];
  __syncthreads();
  const unsigned shard = (blockIdx.x + warp) & (a.shards - 1u);
  const unsigned row_shard = (blockIdx.x + warp) & (a.row_shards - 1u);
  F128* fold = a.partials + shard * a.fold_fields;
  F128* by_row = row_weights(a) + row_shard * (a.bytecode_rows + 1);
  const auto* indices = reinterpret_cast<const uint32_t*>(a.program + a.indices);
  const unsigned lo = 1u << a.lo_bits;
  const bool crossings = a.crossings_bound && (!a.history_fault || !*a.history_fault);
  for (uint64_t base = uint64_t(blockIdx.x) * kFoldThreads; base < a.cycles; base += grid_stride()) {
    const uint64_t i = base + tid;
    const bool live = i < a.cycles;
    const unsigned fetched = live ? __ldcs(&a.index[i]) : kNone;
    const unsigned index = fetched < a.bytecode_rows ? fetched : unsigned(a.bytecode_rows);
    const auto* row = index < a.bytecode_rows ? a.program + uint64_t(index) * kRowStride : nullptr;
    const F128 weight = live ? bje::f128_mul(bje::load_nc(a.eq + (i & (lo - 1))),
                                             bje::load_nc(a.eq + lo + (i >> a.lo_bits))) : F128{};
    scatter_key(by_row, index, weight, FULL);
    tile.weights[tid] = weight;
    PackedDigits<Groups> digits{row ? __ldg(&row[4]) : 0, {}};
    if (live) pack_digits_lazy(a, columns, i, digits);
    for (unsigned p = 0; p < a.pass_count; ++p) {
      const RouterPass& pass = passes[p];
      if (!pass.dynamic_sources && !(p == 0 && crossings)) continue;
      const unsigned h = live ? selector(pass, 0, digits) : kNone;
      if (p == 0 && crossings && h != kNone) {
#pragma unroll
        for (unsigned f = 0; f < 2; ++f) {
          if (a.crossings[f] && ((__ldcs(&a.crossings[f][i >> 6]) >> (i & 63)) & 1ull)) {
            const unsigned at = a.crossing_src[f] + __ldg(&indices[pass.sel_offset + h]);
            scatter_key(fold, at, weight, __activemask());
          }
        }
      }
      tile.apply(a, pass, h, row, i, digits, fold);
    }
    __syncthreads();
  }
}

__global__ void router_fold_rows(const __grid_constant__ RouterFoldArgs a) {
  const auto* index = reinterpret_cast<const uint32_t*>(a.program + a.indices);
  const unsigned shard = blockIdx.x & (a.shards - 1u);
  F128* fold = a.partials + shard * a.fold_fields;
  for (uint64_t i = global_thread(); i <= a.bytecode_rows; i += grid_stride()) {
    F128 weight{};
    for (unsigned s = 0; s < a.row_shards; ++s) {
      weight = bje::f128_add(weight, row_weights(a)[s * (a.bytecode_rows + 1) + i]);
    }
    if (!(weight.lo | weight.hi)) continue;
    const auto* row = i < a.bytecode_rows ? a.program + i * kRowStride : nullptr;
    const PackedDigits<0> digits{row ? __ldg(&row[4]) : 0, {}};
    for (unsigned p = 0; p < a.pass_count; ++p) {
      const RouterPass& pass = a.passes[p];
      if (!pass.static_sources) continue;
      const unsigned h = selector(pass, row ? __ldg(&row[5]) : 0, digits);
      if (h == kNone) continue;
      for (unsigned left = pass.static_sources; left; left &= left - 1) {
        const unsigned s = __ffs(left) - 1;
        const unsigned at = __ldg(&index[pass.src_offset + s]) + __ldg(&index[pass.sel_offset + h]);
        scatter_bits(fold, at, source_word<true>(a, pass.sources[s], i, row, digits), weight);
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
}

__global__ void router_route_weights(const uint64_t* runs, uint32_t count, F128* weight,
                                     const F128* output) {
  for (uint64_t r = global_thread(); r < count; r += grid_stride()) {
    const uint64_t run = __ldg(&runs[r]);
    const uint32_t at = uint32_t(run);
    const uint32_t col = uint32_t((run >> 32) & 0xffffffu);
    for (unsigned k = 0; k < unsigned(run >> 56); ++k) {
      scatter(weight, at + k, bje::load_nc(&output[col + k]));
    }
  }
}

__global__ void router_fold_merge(const __grid_constant__ RouterFoldArgs a) {
  for (uint64_t i = global_thread(); i < a.fold_fields; i += grid_stride()) {
    F128 value{0, 0};
    for (unsigned s = 0; s < a.shards; ++s) {
      value = bje::f128_add(value, a.partials[s * a.fold_fields + i]);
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

}  // namespace

extern "C" int bje_router_slots_weights(const void* program, void* weight,
                                        const void* output_weights, uint64_t routes,
                                        uint32_t route_runs, uint64_t fold_fields, void* stream) {
  auto* dst = static_cast<F128*>(weight);
  const auto s = cudaStream_t(stream);
  if (!program || !dst || !output_weights) return int(cudaErrorInvalidValue);
  const cudaError_t e = cudaMemsetAsync(dst, 0, fold_fields * sizeof(F128), s);
  if (e != cudaSuccess) return int(e);
  router_route_weights<<<grid_for(route_runs), kRoundThreads, 0, s>>>(
      static_cast<const uint64_t*>(program) + routes, route_runs, dst,
      static_cast<const F128*>(output_weights));
  return int(cudaGetLastError());
}

extern "C" int bje_router_slots_fold(const void* raw_args, void* stream) {
  const auto* args = static_cast<const RouterFoldArgs*>(raw_args);
  const cudaStream_t s = cudaStream_t(stream);
  if (args == nullptr || args->blocks == 0 || args->blocks > kFoldBlocks ||
      args->column_count > kColumns || args->pass_count > kPasses || args->log_t >= 32 ||
      args->lo_bits > args->log_t || args->shards == 0 || args->shards > kMaxFoldShards ||
      (args->shards & (args->shards - 1)) != 0 || args->row_shards == 0 ||
      args->row_shards > kMaxRowShards || (args->row_shards & (args->row_shards - 1)) != 0 ||
      args->cycles != (uint64_t(1) << args->log_t)) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t partial_fields =
      args->fold_fields * args->shards + (args->bytecode_rows + 1) * args->row_shards;
  if (cudaError_t e = cudaMemsetAsync(args->partials, 0, partial_fields * sizeof(F128), s);
      e != cudaSuccess) {
    return int(e);
  }
  const unsigned eq_len = (1u << args->lo_bits) + (1u << (args->log_t - args->lo_bits));
  router_fold_init<<<grid_for(eq_len), kRoundThreads, 0, s>>>(*args);
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  if (args->column_count <= kDigitsPerWord) {
    router_fold_cycles<1><<<args->blocks, kFoldThreads, 0, s>>>(*args);
  } else {
    router_fold_cycles<4><<<args->blocks, kFoldThreads, 0, s>>>(*args);
  }
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  router_fold_rows<<<grid_for(args->bytecode_rows + 1), kFoldThreads, 0, s>>>(*args);
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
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
