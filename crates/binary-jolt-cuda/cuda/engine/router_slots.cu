// Engine `router.slots` kernels: `router_fold_init` expands `eq` and scatters
// route weights, `router_fold<1|4>` folds all five router shapes in one pass
// using `eq_hi`-factored 8K-cycle tiles and SMEM write-combining caches,
// `router_fold<0>` adds bytecode-static sources from the single row-weight
// table, `router_fold_merge` combines the L2-resident shards, and the short
// round, prefix gather, exit, and terminal kernels emit degree-2 triples and
// outputs fed through `bje_schedule_ops`.

#include <type_traits>

#include "../device/router_slots/selector.cuh"
#include "common.cuh"

namespace {

using bje::F128;
using bjg::router_selector::Sheet0;

constexpr unsigned kColumns = 32;
constexpr unsigned kDigitsPerWord = 8;
constexpr unsigned kSources = 16;
constexpr unsigned kFactors = 3;
constexpr unsigned kPasses = 6;
constexpr unsigned kShapes = 5;
constexpr unsigned kTraceWords = 8;
constexpr unsigned kFoldWarps = 16;
constexpr unsigned kFoldThreads = kFoldWarps * 32;
constexpr unsigned kFoldKeys = 512;
constexpr unsigned kFoldBatch = 4;
constexpr unsigned kFoldWays = 7;
constexpr unsigned kRwSlots = 512;
constexpr unsigned kMaxShards = 4;
constexpr unsigned kMaxFoldBlocks = 65535;
constexpr unsigned kRoundThreads = 256;
constexpr unsigned kShapeBlocks = 256;
constexpr unsigned kMaxBlocks = kShapes * kShapeBlocks;
constexpr unsigned kStateFields = 5;
constexpr unsigned kNone = 0xffffffffu;
constexpr uint16_t kNextNone = 0xffffu;
constexpr unsigned FULL = 0xffffffffu;

// Column rules and source kinds in the top byte, as in `program.rs`.
constexpr unsigned kTrace = 0, kBytecode = 1, kBits = 2, kCommittedBits = 4, kNextPc = 5;
// Round modes, as in `engine/router_slots.rs`.
constexpr unsigned kBind = 1, kActive = 2, kTotal = 4;

// Kernel-argument zero masks each multiplicand so ptxas cannot fold clmad to 1.
struct F128Mul {
  uint64_t zero;

  __device__ __forceinline__ F128 operator()(F128 a, F128 b) const {
    return bjc::f128_mul(a, b, zero);
  }
};

inline F128Mul multiplier() { return F128Mul{0}; }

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
  unsigned* counter;
  const uint64_t* crossings[2];
  const uint32_t* history_fault;
  uint64_t cycles;
  uint64_t bytecode_rows;
  uint64_t fold_fields;
  uint64_t cold;
  uint64_t exit_bits;
  uint64_t luts;
  uint64_t indices;
  uint64_t routes;
  uint64_t r_1[32][2];
  uint32_t log_t;
  uint32_t lo_bits;
  uint32_t column_count;
  uint32_t pass_count;
  uint32_t shards;
  uint32_t route_runs;
  uint32_t sheet0_mask;
  uint32_t crossings_bound;
  uint32_t crossing_src[2];
  uint32_t cache_word[4];
  uint32_t columns[kColumns];
  RouterPass passes[kPasses];
};

// `RouterSlotsShapeRound` and `RouterSlotsRoundArgs` in `engine/ffi.rs`.
struct RouterSlotsShapeRound {
  const F128* fold_in;
  const F128* weight_in;
  F128* fold_out;
  F128* weight_out;
  uint64_t items;
  uint32_t first_block;
  uint32_t blocks;
  uint32_t mode;
  uint32_t pad;
};

struct RouterSlotsRoundArgs {
  RouterSlotsShapeRound shapes[kShapes];
  F128* shape_state;
  F128* partials;
  F128* out_sums;
  unsigned* counter;
  const F128* prev_challenge;
  uint32_t blocks;
  uint32_t first;
};

// `RouterSlotsTerminalArgs` in `engine/ffi.rs`.
struct RouterSlotsTerminalArgs {
  const F128* folds[kShapes];
  const F128* challenge;
  F128* out;
  uint32_t len;
  uint32_t bind;
};

// `RouterSlotsGatherRoundArgs` in `engine/ffi.rs`.
struct RouterSlotsGatherRoundArgs {
  F128* pairs;
  F128* out_sums;
  const F128* prev_challenge;
  uint32_t count;
  uint32_t width;
  uint32_t round;
  uint32_t members;
  uint32_t shares;
  uint32_t pad;
};

// `RouterSlotsGatherExitArgs` in `engine/ffi.rs`.
struct RouterSlotsGatherExitArgs {
  const F128* pairs;
  const F128* ranges;
  F128* receipt;
  F128* out_shares;
  const F128* challenge;
  const F128* alpha;
  uint32_t members;
  uint32_t width;
  uint32_t shares;
  uint32_t pairs_count;
};

static_assert(sizeof(RouterPass) == 112);
static_assert(sizeof(RouterFoldArgs) ==
              28 * 8 + 64 * 8 + 14 * 4 + kColumns * 4 + kPasses * 112);
static_assert(sizeof(RouterSlotsShapeRound) == 56);
static_assert(sizeof(RouterSlotsRoundArgs) == kShapes * 56 + 5 * 8 + 2 * 4);
static_assert(sizeof(RouterSlotsTerminalArgs) == (kShapes + 2) * 8 + 2 * 4);
static_assert(sizeof(RouterSlotsGatherRoundArgs) == 3 * 8 + 6 * 4);
static_assert(sizeof(RouterSlotsGatherExitArgs) == 6 * 8 + 4 * 4);

namespace {

struct CachedWords {
  uint64_t w0, w1, w2, w3;
};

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

__device__ __forceinline__ uint64_t pack_digits(const RouterFoldArgs& a, uint64_t cycle,
                                                unsigned first, Sheet0 s0) {
  uint64_t packed = 0;
  for (unsigned c = first; c < first + kDigitsPerWord && c < a.column_count; ++c) {
    const uint64_t digit =
        bjg::router_selector::column_digit_s0(a.rows, a.cycles, a.columns[c], cycle, 0, s0);
    packed |= digit << (8 * (c - first));
  }
  return packed;
}

__device__ __forceinline__ uint64_t bytecode_word_at(const RouterFoldArgs& a, uint64_t index,
                                                     uint64_t hot_pc0, unsigned k) {
  if (index >= a.bytecode_rows) return 0;
  return k == 0 ? hot_pc0 : a.program[a.cold + index * 3 + (k - 1)];
}

__device__ __forceinline__ uint64_t trace_word(const RouterFoldArgs& a, unsigned w, uint64_t cycle,
                                               CachedWords cw) {
  if (w == a.cache_word[0]) return cw.w0;
  if (w == a.cache_word[1]) return cw.w1;
  if (w == a.cache_word[2]) return cw.w2;
  if (w == a.cache_word[3]) return cw.w3;
  return a.words[w][cycle];
}

template <bool Statics, unsigned Groups>
__device__ __forceinline__ uint64_t source_word(const RouterFoldArgs& a, uint32_t source,
                                                uint64_t cycle, uint64_t index, uint64_t hot_pc0,
                                                Sheet0 s0, CachedWords cw,
                                                const PackedDigits<Groups>& digits) {
  const unsigned kind = source >> 24;
  const uint32_t payload = source & 0xffffffu;
  if (kind == kNextPc) {
    const uint64_t predicted = bytecode_word_at(a, index, hot_pc0, payload >> 8);
    if constexpr (Statics) return predicted;
    return trace_word(a, payload & 0xffu, cycle, cw) ^ predicted;
  }
  if constexpr (!Statics) {
    if (kind == kTrace) return trace_word(a, payload, cycle, cw);
    if (kind == kCommittedBits) {
      const uint64_t* word = a.program + a.luts + payload;
      const unsigned widx = unsigned(word[0]);
      const uint64_t raw = widx < 4
                               ? s0.word(widx)
                               : bjg::router_selector::sheet_row(a.rows, a.cycles, widx * 64,
                                                                 cycle)[widx & 3u];
      return (raw & word[1]) | word[2];
    }
  }
  if (kind == kBytecode) return bytecode_word_at(a, index, hot_pc0, payload);
  if (kind != kBits) return 0;
  const uint64_t* luts = a.program + a.luts;
  const uint64_t* word = luts + payload;
  uint64_t value = word[0];
  const unsigned tables = unsigned(word[1]);
  for (unsigned t = 0; t < tables; ++t) {
    const uint64_t entry = word[2 + t];
    value |= luts[payload + (entry >> 8) + digits.at(unsigned(entry & 0xffu))];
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
                                             const F128 (&weights)[32], F128 wsum) {
    const uint32_t lo = bits.low & group, hi = bits.high & group;
    if (group == FULL && __all_sync(FULL, (lo == 0 || lo == FULL) && (hi == 0 || hi == FULL))) {
      if (lo != 0) low = bjc::f128_add(low, wsum);
      if (hi != 0) high = bjc::f128_add(high, wsum);
      return;
    }
    if (__all_sync(FULL, hi == 0)) {
      for (uint32_t rest = group; rest != 0; rest &= rest - 1) {
        const unsigned i = __ffs(rest) - 1;
        if ((lo >> i) & 1) low = bjc::f128_add(low, weights[i]);
      }
    } else {
      for (uint32_t rest = group; rest != 0; rest &= rest - 1) {
        const unsigned i = __ffs(rest) - 1;
        const F128 w = weights[i];
        if ((lo >> i) & 1) low = bjc::f128_add(low, w);
        if ((hi >> i) & 1) high = bjc::f128_add(high, w);
      }
    }
  }
};

// Dynamic shared memory for `router_fold<1|4>` (96.5 KiB <= 99 KiB on sm_89/sm_120).
struct CycleSmem {
  F128 rw_val[kRwSlots];
  F128 weights[kFoldWarps][32];
  F128 warp_sum[kFoldWarps];
  uint64_t fold_lo[kFoldWarps][kFoldWays][32];
  uint64_t fold_hi[kFoldWarps][kFoldWays][32];
  BitMasks bits[kFoldBatch][kFoldThreads];
  uint32_t rw_key[kRwSlots];
  unsigned head[kFoldKeys];
  uint32_t peers[kFoldThreads];
  uint32_t active[kFoldBatch][kFoldWarps];
  uint32_t offsets[kFoldBatch];
  unsigned count;
  uint16_t next[kFoldThreads];
  uint16_t keys[kFoldKeys];
};
static_assert(sizeof(CycleSmem) <= 99 * 1024);

__device__ __forceinline__ unsigned owner_warp(uint32_t at) {
  return ((at >> 6) * 2654435761u) >> 28;
}

// Per-warp 7-way hit-or-bypass SMEM cache for 32-field fold half-lines.
// Tags live in lane `0..kFoldWays-1` registers; sparse halves (<= 2 lanes) bypass on miss.
struct WarpFoldCache {
  CycleSmem& s;
  unsigned warp;
  unsigned lane;
  uint32_t my_tag;

  __device__ __forceinline__ void add_half(uint32_t half_at, F128 val, F128* fold_shard,
                                           F128 tile_hi, F128Mul mul) {
    const uint32_t nz = __ballot_sync(FULL, (val.lo | val.hi) != 0);
    if (nz == 0) return;
    const uint32_t hit = __ballot_sync(FULL, my_tag == half_at);
    if (hit != 0) {
      const unsigned w = __ffs(hit) - 1;
      if ((nz >> lane) & 1u) {
        s.fold_lo[warp][w][lane] ^= val.lo;
        s.fold_hi[warp][w][lane] ^= val.hi;
      }
      return;
    }
    if (__popc(nz) > 2) {
      const uint32_t free_mask = __ballot_sync(FULL, lane < kFoldWays && my_tag == kNone);
      if (free_mask != 0) {
        const unsigned w = __ffs(free_mask) - 1;
        if (lane == w) my_tag = half_at;
        s.fold_lo[warp][w][lane] = val.lo;
        s.fold_hi[warp][w][lane] = val.hi;
        return;
      }
    }
    if ((nz >> lane) & 1u) scatter(fold_shard, half_at + lane, mul(val, tile_hi));
  }

  __device__ __forceinline__ void flush(F128* fold_shard, F128 tile_hi, F128Mul mul) {
    const uint32_t occ = __ballot_sync(FULL, lane < kFoldWays && my_tag != kNone);
    for (uint32_t m = occ; m != 0; m &= m - 1) {
      const unsigned w = __ffs(m) - 1;
      const uint32_t tag = __shfl_sync(FULL, my_tag, w);
      const F128 v{s.fold_lo[warp][w][lane], s.fold_hi[warp][w][lane]};
      if ((v.lo | v.hi) != 0) scatter(fold_shard, tag + lane, mul(v, tile_hi));
    }
    my_tag = kNone;
  }
};

__device__ __forceinline__ F128* row_weights(const RouterFoldArgs& a) {
  return a.partials + a.fold_fields * a.shards;
}

template <unsigned Groups>
__device__ __forceinline__ void fold_pass_segments(
    CycleSmem& s, WarpFoldCache& cache, const RouterFoldArgs& a, const RouterPass& pass,
    const uint32_t* indices, F128* fold_shard, F128 tile_hi, F128Mul mul, uint64_t cycle,
    uint64_t index, uint64_t hot_pc0, Sheet0 s0, CachedWords cw,
    const PackedDigits<Groups>& digits, unsigned h) {
  const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  for (unsigned k = tid; k < pass.selectors; k += kFoldThreads) s.head[k] = kNone;
  if (tid == 0) s.count = 0;
  if (!__syncthreads_or(h != kNone)) return;
  const uint32_t same = __match_any_sync(FULL, h);
  if (h != kNone && lane == unsigned(__ffs(same) - 1)) {
    s.peers[tid] = same;
    const unsigned prev = atomicExch(&s.head[h], tid);
    s.next[tid] = prev == kNone ? kNextNone : uint16_t(prev);
    if (prev == kNone) s.keys[atomicAdd(&s.count, 1u)] = uint16_t(h);
  }
  unsigned remaining = pass.dynamic_sources;
  while (remaining != 0) {
    unsigned n = 0;
    for (; n < kFoldBatch && remaining != 0; ++n, remaining &= remaining - 1) {
      const unsigned s_idx = __ffs(remaining) - 1;
      if (tid == 0) s.offsets[n] = indices[pass.src_offset + s_idx];
      const uint64_t word = h == kNone ? 0
                                       : source_word<false>(a, pass.sources[s_idx], cycle, index,
                                                            hot_pc0, s0, cw, digits);
      const uint32_t nonzero = __ballot_sync(FULL, word != 0);
      if (lane == 0) s.active[n][warp] = nonzero;
      if (nonzero != 0) s.bits[n][tid] = encode(word, lane);
    }
    __syncthreads();
    const unsigned num_keys = s.count;
    for (unsigned seg = 0; seg < num_keys; ++seg) {
      const unsigned key = s.keys[seg];
      const uint32_t sel = indices[pass.sel_offset + key];
      const unsigned first_node = s.head[key];
      for (unsigned slot = 0; slot < n; ++slot) {
        const uint32_t at = s.offsets[slot] + sel;
        if (owner_warp(at) != warp) continue;
        BitSums sums{};
        for (unsigned node = first_node; node != kNone;) {
          const unsigned tile = node >> 5;
          const uint32_t group = s.peers[node] & s.active[slot][tile];
          if (group != 0) {
            sums.accumulate(group, s.bits[slot][(tile << 5) + lane], s.weights[tile],
                            s.warp_sum[tile]);
          }
          const uint16_t nxt = s.next[node];
          node = nxt == kNextNone ? kNone : unsigned(nxt);
        }
        cache.add_half(at, sums.low, fold_shard, tile_hi, mul);
        cache.add_half(at + 32, sums.high, fold_shard, tile_hi, mul);
      }
    }
    __syncthreads();
  }
}

template <unsigned Groups>
__device__ __forceinline__ void fold_cycles(const RouterFoldArgs& a, F128Mul mul) {
  extern __shared__ F128 smem_raw[];
  CycleSmem& s = *reinterpret_cast<CycleSmem*>(smem_raw);
  const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const unsigned shard = blockIdx.x & (a.shards - 1);
  F128* fold_shard = a.partials + shard * a.fold_fields;
  F128* rw_table = row_weights(a);
  const uint32_t* indices = reinterpret_cast<const uint32_t*>(a.program + a.indices);
  const uint32_t lo_len = 1u << a.lo_bits;
  const uint32_t hi_len = 1u << (a.log_t - a.lo_bits);
  bool has_statics = false;
  for (unsigned p = 0; p < a.pass_count; ++p) has_statics |= a.passes[p].static_sources != 0;
  if (has_statics) {
    s.rw_key[tid] = kNone;
    s.rw_val[tid] = {0, 0};
    __syncthreads();
  }
  WarpFoldCache cache{s, warp, lane, kNone};
  for (uint32_t tile = blockIdx.x; tile < hi_len; tile += gridDim.x) {
    const F128 tile_hi = a.eq[lo_len + tile];
    if ((tile_hi.lo | tile_hi.hi) == 0) continue;
    const uint64_t tile_base = uint64_t(tile) << a.lo_bits;
    for (uint32_t off = 0; off < lo_len; off += kFoldThreads) {
      const bool in_tile = (off + tid) < lo_len;
      const uint64_t i = tile_base + off + tid;
      const F128 lo_w = in_tile ? a.eq[off + tid] : F128{0, 0};
      const uint32_t live = __ballot_sync(FULL, (lo_w.lo | lo_w.hi) != 0);
      if (!__syncthreads_or(live != 0)) continue;
      const bool valid = ((live >> lane) & 1u) != 0;
      uint64_t index = a.bytecode_rows;
      if (valid) {
        const uint32_t fetched = a.index[i];
        index = fetched < a.bytecode_rows ? fetched : a.bytecode_rows;
      }
      s.weights[warp][lane] = lo_w;
      const F128 wsum = reduce_peers(FULL, lo_w);
      if (lane == 0) s.warp_sum[warp] = wsum;
      const unsigned first = __shfl_sync(FULL, unsigned(index), 0);
      const bool segmented = __syncthreads_or(unsigned(index) != first);

      if (has_statics) {
        const uint32_t peers = __match_any_sync(FULL, unsigned(index)) & live;
        if (valid) {
          const F128 contrib = (peers & (peers - 1)) == 0 ? lo_w : reduce_peers(peers, lo_w);
          if (lane == unsigned(__ffs(peers) - 1)) {
            const uint32_t key = unsigned(index);
            const unsigned slot = (key * 2654435761u) >> 23;
            cuda::atomic_ref<uint32_t, cuda::thread_scope_block> slot_key(s.rw_key[slot]);
            uint32_t cur = slot_key.load(cuda::memory_order_relaxed);
            if (cur == kNone) {
              const uint32_t prev = atomicCAS(&s.rw_key[slot], kNone, key);
              cur = prev == kNone ? key : prev;
            }
            if (cur == key) {
              scatter(s.rw_val, slot, contrib);
            } else {
              scatter(rw_table, key, mul(contrib, tile_hi));
            }
          }
        }
      }

      uint64_t hot_pc0 = 0, row_digits = 0;
      if (valid && index < a.bytecode_rows) {
        const ulonglong2 h = reinterpret_cast<const ulonglong2*>(a.program)[index];
        hot_pc0 = h.x;
        row_digits = h.y;
      }
      Sheet0 s0{0, 0, 0, 0};
      if (valid && a.sheet0_mask != 0) {
        const uint64_t* base = a.rows + i * 4;
        if (a.sheet0_mask & 1u) s0.w0 = base[0];
        if (a.sheet0_mask & 2u) s0.w1 = base[1];
        if (a.sheet0_mask & 4u) s0.w2 = base[2];
        if (a.sheet0_mask & 8u) s0.w3 = base[3];
      }
      CachedWords cw{0, 0, 0, 0};
      if (valid) {
        if (a.cache_word[0] < kTraceWords) cw.w0 = a.words[a.cache_word[0]][i];
        if (a.cache_word[1] < kTraceWords) cw.w1 = a.words[a.cache_word[1]][i];
        if (a.cache_word[2] < kTraceWords) cw.w2 = a.words[a.cache_word[2]][i];
        if (a.cache_word[3] < kTraceWords) cw.w3 = a.words[a.cache_word[3]][i];
      }
      PackedDigits<Groups> digits{row_digits, {}};
      if (valid) {
#pragma unroll
        for (unsigned g = 0; g < Groups; ++g) {
          digits.words[g] = pack_digits(a, i, g * kDigitsPerWord, s0);
        }
      }

      for (unsigned p = 0; p < a.pass_count; ++p) {
        const RouterPass& pass = a.passes[p];
        unsigned sources = pass.dynamic_sources;
        const bool add_crossings = p == 0 && a.crossings_bound != 0;
        if (sources == 0 && !add_crossings) continue;
        const unsigned h = valid ? selector(pass, 0, digits) : kNone;
        if (add_crossings && (a.history_fault == nullptr || *a.history_fault == 0)) {
          const unsigned sel = h != kNone ? indices[pass.sel_offset + h] : kNone;
          const uint32_t same = __match_any_sync(FULL, sel);
          for (unsigned f = 0; f < 2; ++f) {
            if (a.crossings[f] == nullptr) continue;
            const bool set =
                sel != kNone && ((a.crossings[f][i >> 6] >> (i & 63)) & 1ull) != 0;
            uint32_t left = __ballot_sync(FULL, set);
            while (left != 0) {
              const unsigned leader = __ffs(left) - 1;
              const uint32_t group = __shfl_sync(FULL, same, leader) & left;
              const unsigned at = a.crossing_src[f] + __shfl_sync(FULL, sel, leader);
              left &= ~group;
              if ((group >> lane) & 1u) {
                const F128 total = (group & (group - 1)) == 0 ? lo_w : reduce_peers(group, lo_w);
                if (lane == leader) scatter(fold_shard, at, mul(total, tile_hi));
              }
            }
          }
        }
        if (sources == 0) continue;
        if (segmented && pass.selectors <= kFoldKeys) {
          fold_pass_segments(s, cache, a, pass, indices, fold_shard, tile_hi, mul, i, index,
                             hot_pc0, s0, cw, digits, h);
          continue;
        }
        const unsigned sel = h != kNone ? indices[pass.sel_offset + h] : kNone;
        if (__ballot_sync(FULL, sel != kNone) == 0) continue;
        const uint32_t same = __match_any_sync(FULL, sel);
        for (; sources != 0; sources &= sources - 1) {
          const unsigned s_idx = __ffs(sources) - 1;
          const uint64_t word =
              sel != kNone ? source_word<false>(a, pass.sources[s_idx], i, index, hot_pc0, s0, cw,
                                                digits)
                           : 0;
          uint32_t left = __ballot_sync(FULL, word != 0);
          if (left == 0) continue;
          const uint32_t src = indices[pass.src_offset + s_idx];
          const uint64_t first_word = __shfl_sync(FULL, word, 0);
          if (__all_sync(FULL, same == FULL && word == first_word)) {
            const F128 total = s.warp_sum[warp];
            const uint32_t high = uint32_t(word >> 32);
            const uint32_t encoded = high ^ ((0u - (high & 1u)) & ~1u);
            const uint32_t at = src + sel;
            cache.add_half(at, ((word >> lane) & 1ull) ? total : F128{0, 0}, fold_shard, tile_hi,
                           mul);
            cache.add_half(at + 32, ((encoded >> lane) & 1u) ? total : F128{0, 0}, fold_shard,
                           tile_hi, mul);
            continue;
          }
          const BitMasks bits = encode(word, lane);
          while (left != 0) {
            const unsigned leader = __ffs(left) - 1;
            const uint32_t group = __shfl_sync(FULL, same, leader) & left;
            const uint32_t at = src + __shfl_sync(FULL, sel, leader);
            left &= ~group;
            BitSums sums{};
            sums.accumulate(group, bits, s.weights[warp], s.warp_sum[warp]);
            cache.add_half(at, sums.low, fold_shard, tile_hi, mul);
            cache.add_half(at + 32, sums.high, fold_shard, tile_hi, mul);
          }
        }
      }
    }
    __syncthreads();
    if (has_statics) {
      const uint32_t key = s.rw_key[tid];
      if (key != kNone) {
        const F128 val = s.rw_val[tid];
        s.rw_key[tid] = kNone;
        s.rw_val[tid] = {0, 0};
        if ((val.lo | val.hi) != 0) scatter(rw_table, key, mul(val, tile_hi));
      }
    }
    cache.flush(fold_shard, tile_hi, mul);
    if (tile + gridDim.x < hi_len) __syncthreads();
  }
}

__device__ __forceinline__ void fold_statics(const RouterFoldArgs& a) {
  constexpr unsigned kStaticsWarps = kRoundThreads / 32;
  __shared__ F128 weights[kStaticsWarps][32];
  __shared__ F128 warp_sum[kStaticsWarps];
  const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  const unsigned shard = blockIdx.x & (a.shards - 1);
  F128* fold_shard = a.partials + shard * a.fold_fields;
  const F128* rw_table = row_weights(a);
  const uint32_t* indices = reinterpret_cast<const uint32_t*>(a.program + a.indices);
  const uint64_t items = a.bytecode_rows + 1;
  const uint64_t stride = uint64_t(gridDim.x) * kRoundThreads;
  const Sheet0 empty_s0{0, 0, 0, 0};
  const CachedWords empty_cw{0, 0, 0, 0};
  for (uint64_t base = uint64_t(blockIdx.x) * kRoundThreads; base < items; base += stride) {
    const uint64_t index = base + threadIdx.x;
    const F128 weight = index < items ? rw_table[index] : F128{0, 0};
    const uint32_t live = __ballot_sync(FULL, (weight.lo | weight.hi) != 0);
    if (live == 0) continue;
    weights[warp][lane] = weight;
    const F128 wsum = reduce_peers(FULL, weight);
    if (lane == 0) warp_sum[warp] = wsum;
    __syncwarp();
    const bool in_table = index < a.bytecode_rows;
    uint64_t hot_pc0 = 0, row_digits = 0;
    if (in_table) {
      const ulonglong2 h = reinterpret_cast<const ulonglong2*>(a.program)[index];
      hot_pc0 = h.x;
      row_digits = h.y;
    }
    const uint64_t flags =
        in_table ? ((a.program[a.exit_bits + (index >> 6)] >> (index & 63)) & 1ull) : 0ull;
    const bool valid = ((live >> lane) & 1u) != 0;
    const PackedDigits<0> digits{row_digits, {}};
    for (unsigned p = 0; p < a.pass_count; ++p) {
      const RouterPass& pass = a.passes[p];
      unsigned sources = pass.static_sources;
      if (sources == 0) continue;
      const unsigned h = valid ? selector(pass, flags, digits) : kNone;
      const unsigned sel = h != kNone ? indices[pass.sel_offset + h] : kNone;
      if (__ballot_sync(FULL, sel != kNone) == 0) continue;
      const uint32_t same = __match_any_sync(FULL, sel);
      for (; sources != 0; sources &= sources - 1) {
        const unsigned s_idx = __ffs(sources) - 1;
        const uint64_t word =
            sel != kNone ? source_word<true>(a, pass.sources[s_idx], 0, index, hot_pc0, empty_s0,
                                             empty_cw, digits)
                         : 0;
        uint32_t left = __ballot_sync(FULL, word != 0);
        if (left == 0) continue;
        const uint32_t src = indices[pass.src_offset + s_idx];
        const BitMasks bits = encode(word, lane);
        while (left != 0) {
          const unsigned leader = __ffs(left) - 1;
          const uint32_t group = __shfl_sync(FULL, same, leader) & left;
          const uint32_t at = src + __shfl_sync(FULL, sel, leader);
          left &= ~group;
          BitSums sums{};
          sums.accumulate(group, bits, weights[warp], warp_sum[warp]);
          scatter(fold_shard, at + lane, sums.low);
          scatter(fold_shard, at + 32 + lane, sums.high);
        }
      }
    }
    __syncwarp();
  }
}

__global__ void __launch_bounds__(kRoundThreads)
    router_fold_init(const __grid_constant__ RouterFoldArgs a, F128Mul mul) {
  const uint64_t tid = global_thread();
  const uint64_t stride = grid_stride();
  if (tid == 0 && a.counter != nullptr) *a.counter = 0;
  const uint32_t lo_len = 1u << a.lo_bits;
  const uint32_t hi_bits = a.log_t - a.lo_bits;
  const uint32_t total_eq = lo_len + (1u << hi_bits);
  for (uint64_t i = tid; i < total_eq; i += stride) {
    const bool is_hi = i >= lo_len;
    const uint32_t x = uint32_t(is_hi ? i - lo_len : i);
    const uint32_t base = is_hi ? a.lo_bits : 0;
    const uint32_t bits = is_hi ? hi_bits : a.lo_bits;
    F128 v{1, 0};
    for (unsigned k = 0; k < bits; ++k) {
      const F128 r{a.r_1[base + k][0], a.r_1[base + k][1]};
      const F128 f = ((x >> k) & 1u) != 0 ? r : F128{r.lo ^ 1ull, r.hi};
      v = mul(v, f);
    }
    a.eq[i] = v;
  }
  for (uint64_t r = tid; r < a.route_runs; r += stride) {
    const uint64_t run = a.program[a.routes + r];
    const uint32_t at = uint32_t(run);
    const uint32_t col = uint32_t((run >> 32) & 0xffffffu);
    const unsigned len = unsigned(run >> 56);
    for (unsigned k = 0; k < len; ++k) {
      scatter(a.weight, at + k, a.output_weights[col + k]);
    }
  }
}

template <unsigned Groups>
__global__ void __launch_bounds__(Groups == 0 ? kRoundThreads : kFoldThreads, 1)
    router_fold(const __grid_constant__ RouterFoldArgs a, F128Mul mul) {
  if constexpr (Groups == 0) {
    fold_statics(a);
  } else {
    fold_cycles<Groups>(a, mul);
  }
}

__global__ void router_fold_merge(const __grid_constant__ RouterFoldArgs a) {
  for (uint64_t i = global_thread(); i < a.fold_fields; i += grid_stride()) {
    F128 value{0, 0};
    for (unsigned s = 0; s < a.shards; ++s) {
      value = bjc::f128_add(value, a.partials[s * a.fold_fields + i]);
    }
    // Bit slots are contiguous. Each high-half warp restores bits 33-63
    // from their residuals and the bit-32 value in lane 0.
    if ((i & 32) != 0) {
      const F128 anchor{__shfl_sync(FULL, value.lo, 0), __shfl_sync(FULL, value.hi, 0)};
      if ((i & 31) != 0) value = bjc::f128_add(value, anchor);
    }
    a.fold[i] = value;
  }
}

__device__ __forceinline__ F128 bind_pair(const F128Mul& mul, F128 low, F128 high, F128 r) {
  return bjc::f128_add(low, mul(r, bjc::f128_add(high, low)));
}

__device__ __forceinline__ F128 add(F128 a, F128 b) { return bjc::f128_add(a, b); }

// One native round over all five shapes: block `b` works for the shape whose
// block range holds it, and the last CTA writes the unscaled degree-2 triple
// `[even, cross, diag]` to `a.out_sums` for `bje_schedule_ops` (`SINK_DEG2_DIRECT`).
__global__ void __launch_bounds__(kRoundThreads)
    router_round(const __grid_constant__ RouterSlotsRoundArgs a, F128Mul mul) {
  __shared__ bool last;
  __shared__ F128 totals[kShapes][3];
  __shared__ unsigned sh_first[kShapes];
  __shared__ unsigned sh_blocks[kShapes];
  __shared__ unsigned sh_mode[kShapes];
  RouterSlotsShapeRound sh{};
  bool has_shape = false;
#pragma unroll
  for (unsigned s = 0; s < kShapes; ++s) {
    if (blockIdx.x >= a.shapes[s].first_block &&
        blockIdx.x < a.shapes[s].first_block + a.shapes[s].blocks) {
      sh = a.shapes[s];
      has_shape = true;
    }
  }
  const F128 r = (a.first == 0 && a.prev_challenge != nullptr) ? *a.prev_challenge : F128{0, 0};
  F128 v[3] = {{0, 0}, {0, 0}, {0, 0}};
  if (has_shape) {
    const uint64_t stride = uint64_t(sh.blocks) * kRoundThreads;
    for (uint64_t i = uint64_t(blockIdx.x - sh.first_block) * kRoundThreads + threadIdx.x;
         i < sh.items; i += stride) {
      const F128* f = sh.fold_in;
      const F128* w = sh.weight_in;
      if ((sh.mode & kBind) != 0 && (sh.mode & kActive) != 0) {
        const F128 f0 = bind_pair(mul, f[4 * i], f[4 * i + 1], r);
        const F128 f1 = bind_pair(mul, f[4 * i + 2], f[4 * i + 3], r);
        const F128 w0 = bind_pair(mul, w[4 * i], w[4 * i + 1], r);
        const F128 w1 = bind_pair(mul, w[4 * i + 2], w[4 * i + 3], r);
        sh.fold_out[2 * i] = f0;
        sh.fold_out[2 * i + 1] = f1;
        sh.weight_out[2 * i] = w0;
        sh.weight_out[2 * i + 1] = w1;
        v[0] = add(v[0], mul(f0, w0));
        v[1] = add(v[1], mul(add(f0, f1), add(w0, w1)));
      } else if ((sh.mode & kBind) != 0) {
        sh.fold_out[i] = bind_pair(mul, f[2 * i], f[2 * i + 1], r);
        sh.weight_out[i] = bind_pair(mul, w[2 * i], w[2 * i + 1], r);
      } else {
        const F128 f0 = f[2 * i], f1 = f[2 * i + 1], w0 = w[2 * i], w1 = w[2 * i + 1];
        const F128 low = mul(f0, w0);
        if ((sh.mode & kActive) != 0) {
          v[0] = add(v[0], low);
          v[1] = add(v[1], mul(add(f0, f1), add(w0, w1)));
        }
        if ((sh.mode & kTotal) != 0) v[2] = add(v[2], add(low, mul(f1, w1)));
      }
    }
  }
  bje::block_reduce<3>(v);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < 3; ++k) a.partials[blockIdx.x * 3 + k] = v[k];
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(*a.counter);
    last = count.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
    if (last) {
#pragma unroll
      for (unsigned s = 0; s < kShapes; ++s) {
        sh_first[s] = a.shapes[s].first_block;
        sh_blocks[s] = a.shapes[s].blocks;
        sh_mode[s] = a.shapes[s].mode;
      }
    }
  }
  __syncthreads();
  if (!last) return;
  if (threadIdx.x < kShapes * 3) {
    const unsigned s = threadIdx.x / 3, k = threadIdx.x % 3;
    const unsigned first_b = sh_first[s];
    const unsigned end_b = first_b + sh_blocks[s];
    F128 sum = {0, 0};
    for (unsigned b = first_b; b < end_b; ++b) {
      const ulonglong2 p = __ldcg(reinterpret_cast<const ulonglong2*>(&a.partials[b * 3 + k]));
      sum = add(sum, F128{p.x, p.y});
    }
    totals[s][k] = sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const F128 one = {1, 0};
    F128 message[3] = {{0, 0}, {0, 0}, {0, 0}};
    for (unsigned s = 0; s < kShapes; ++s) {
      const unsigned mode = sh_mode[s];
      F128* state = a.shape_state + s * kStateFields;
      F128 sum = totals[s][2], scalar = one;
      if (a.first == 0) {
        scalar = state[1];
        if ((mode & kBind) != 0) {
          sum = add(state[2], mul(r, add(state[3], mul(r, state[4]))));
        } else {
          sum = state[0];
          scalar = mul(scalar, add(one, r));
        }
      }
      F128 poly[3];
      if ((mode & kActive) != 0) {
        poly[0] = totals[s][0];
        poly[1] = add(sum, totals[s][1]);
        poly[2] = totals[s][1];
#pragma unroll
        for (int k = 0; k < 3; ++k) state[2 + k] = poly[k];
      } else {
        poly[0] = sum;
        poly[1] = sum;
        poly[2] = F128{0, 0};
      }
      state[0] = sum;
      state[1] = scalar;
#pragma unroll
      for (int k = 0; k < 3; ++k) message[k] = add(message[k], mul(scalar, poly[k]));
    }
    // `kSinkDeg2Direct` maps `[even, cross, diag] -> [even, cross, diag ^ cross]`.
    a.out_sums[0] = message[0];
    a.out_sums[1] = message[1];
    a.out_sums[2] = add(message[1], message[2]);
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(*a.counter);
    count.store(0, cuda::memory_order_relaxed);
  }
}

// Each output binds the shape's last slot when occupied and writes `a.out[t]`.
__global__ void router_terminal(const __grid_constant__ RouterSlotsTerminalArgs a, F128Mul mul) {
  const unsigned t = threadIdx.x;
  if (t >= a.len) return;
  const F128* fold = a.folds[t];
  const F128 r = *a.challenge;
  a.out[t] = ((a.bind >> t) & 1u) ? bind_pair(mul, fold[0], fold[1], r) : fold[0];
}

// Each thread owns its pair, binds into its low half, accumulates the pair-weighted
// degree-2 message (without `alpha`), and writes `[even, cross, diag]` to `a.out_sums`
// for `bje_schedule_ops` (`SINK_DEG2_DIRECT`).
__global__ void __launch_bounds__(kRoundThreads)
    router_gather_round(const __grid_constant__ RouterSlotsGatherRoundArgs a, F128Mul mul) {
  const unsigned remaining = a.width >> a.round;
  const F128 r = (a.round != 0 && a.prev_challenge != nullptr) ? *a.prev_challenge : F128{0, 0};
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
        left[i] = bind_pair(mul, left[2 * i], left[2 * i + 1], r);
        left[i + 1] = bind_pair(mul, left[2 * i + 2], left[2 * i + 3], r);
        right[i] = bind_pair(mul, right[2 * i], right[2 * i + 1], r);
        right[i + 1] = bind_pair(mul, right[2 * i + 2], right[2 * i + 3], r);
      }
      const F128 p0 = mul(left[i], right[i]);
      const F128 p2 = mul(add(left[i], left[i + 1]), add(right[i], right[i + 1]));
      const F128 p1 = add(add(p0, p2), mul(left[i + 1], right[i + 1]));
      message[0] = add(message[0], p0);
      message[1] = add(message[1], p1);
      message[2] = add(message[2], p2);
    }
    const F128 coefficient = pair[0];
#pragma unroll
    for (unsigned i = 0; i < 3; ++i) terms[i] = add(terms[i], mul(coefficient, message[i]));
  }
  bje::block_reduce<3>(terms);
  if (threadIdx.x == 0) {
    a.out_sums[0] = terms[0];
    a.out_sums[1] = terms[1];
    a.out_sums[2] = add(terms[1], terms[2]);
  }
}

__device__ __forceinline__ F128 gather_value(const RouterSlotsGatherExitArgs& a, unsigned member,
                                             F128 range, F128 r, const F128Mul& mul) {
  if (range.lo > range.hi || range.hi > a.pairs_count) return {0, 0};
  F128 sum = {0, 0};
  for (uint64_t j = range.lo; j < range.hi; ++j) {
    const F128* pair = a.pairs + j * (2 + 2 * a.width);
    if (pair[1].hi != 0 || pair[1].lo != member) continue;
    const F128* left = pair + 2;
    const F128* right = left + a.width;
    sum = add(sum, mul(pair[0], mul(bind_pair(mul, left[0], left[1], r),
                                    bind_pair(mul, right[0], right[1], r))));
  }
  return sum;
}

__global__ void __launch_bounds__(kRoundThreads)
    router_gather_exit(const __grid_constant__ RouterSlotsGatherExitArgs a, F128Mul mul) {
  const F128 r = *a.challenge;
  const F128 alpha = *a.alpha;
  for (unsigned m = threadIdx.x; m < a.members; m += blockDim.x) {
    a.receipt[m] = gather_value(a, m, a.ranges[m * (1 + a.shares)], r, mul);
  }
  for (unsigned s = threadIdx.x; s < a.shares; s += blockDim.x) {
    F128 sum = {0, 0};
    for (unsigned m = 0; m < a.members; ++m) {
      sum = add(sum, gather_value(a, m, a.ranges[m * (1 + a.shares) + 1 + s], r, mul));
    }
    a.out_shares[s] = mul(alpha, sum);
  }
}

}  // namespace

template <typename Kernel>
static cudaError_t set_dynamic_smem(Kernel kernel, size_t bytes) {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const cudaError_t enter = cudaThreadExchangeStreamCaptureMode(&mode);
  if (enter != cudaSuccess) return enter;
  const cudaError_t attr =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes));
  const cudaError_t leave = cudaThreadExchangeStreamCaptureMode(&mode);
  return attr != cudaSuccess ? attr : leave;
}

// Zeroes partials and weight, expands `eq` and route weights, then runs the
// cycle fold, statics fold, and shard merge in one stream sequence.
extern "C" int bje_router_slots_fold(const RouterFoldArgs* args, void* stream) {
  const cudaStream_t s = cudaStream_t(stream);
  if (args == nullptr || args->column_count > kColumns || args->pass_count > kPasses ||
      args->log_t >= 32 || args->lo_bits > args->log_t || args->shards == 0 ||
      args->shards > kMaxShards || (args->shards & (args->shards - 1)) != 0 ||
      args->cycles != (uint64_t(1) << args->log_t) || args->weight == nullptr ||
      args->output_weights == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t partial_fields = args->fold_fields * args->shards + args->bytecode_rows + 1;
  if (cudaError_t e = cudaMemsetAsync(args->partials, 0, partial_fields * sizeof(F128), s);
      e != cudaSuccess) {
    return int(e);
  }
  if (cudaError_t e = cudaMemsetAsync(args->weight, 0, args->fold_fields * sizeof(F128), s);
      e != cudaSuccess) {
    return int(e);
  }
  const F128Mul mul = multiplier();
  const uint32_t hi_len = 1u << (args->log_t - args->lo_bits);
  const uint32_t eq_len = (1u << args->lo_bits) + hi_len;
  const uint32_t init_work = eq_len > args->route_runs ? eq_len : args->route_runs;
  router_fold_init<<<grid_for(init_work > 0 ? init_work : 1u), kRoundThreads, 0, s>>>(*args, mul);
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);

  const unsigned fold_blocks = hi_len < kMaxFoldBlocks ? hi_len : kMaxFoldBlocks;
  const size_t smem = sizeof(CycleSmem);
  if (args->column_count <= kDigitsPerWord) {
    if (cudaError_t e = set_dynamic_smem(router_fold<1>, smem); e != cudaSuccess) return int(e);
    router_fold<1><<<fold_blocks, kFoldThreads, smem, s>>>(*args, mul);
  } else {
    if (cudaError_t e = set_dynamic_smem(router_fold<4>, smem); e != cudaSuccess) return int(e);
    router_fold<4><<<fold_blocks, kFoldThreads, smem, s>>>(*args, mul);
  }
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);

  bool has_statics = false;
  for (unsigned p = 0; p < args->pass_count; ++p) {
    has_statics |= args->passes[p].static_sources != 0;
  }
  if (has_statics) {
    router_fold<0><<<grid_for(args->bytecode_rows + 1), kRoundThreads, 0, s>>>(*args, mul);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  router_fold_merge<<<grid_for(args->fold_fields), kRoundThreads, 0, s>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_router_slots_round(const RouterSlotsRoundArgs* args, void* stream) {
  if (args == nullptr || args->blocks == 0 || args->blocks > kMaxBlocks ||
      args->shape_state == nullptr || args->partials == nullptr || args->out_sums == nullptr ||
      args->counter == nullptr || (args->first == 0 && args->prev_challenge == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  router_round<<<args->blocks, kRoundThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bje_router_slots_terminal(const RouterSlotsTerminalArgs* args, void* stream) {
  if (args == nullptr || args->len == 0 || args->len > kShapes || args->challenge == nullptr ||
      args->out == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  router_terminal<<<1, 32, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bje_router_slots_gather_round(const RouterSlotsGatherRoundArgs* args, void* stream) {
  if (args == nullptr || args->out_sums == nullptr || args->width == 0 ||
      (args->width & (args->width - 1)) != 0 || args->round >= 31 ||
      (1u << args->round) >= args->width || (args->round != 0 && args->prev_challenge == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  router_gather_round<<<1, kRoundThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}

extern "C" int bje_router_slots_gather_exit(const RouterSlotsGatherExitArgs* args, void* stream) {
  if (args == nullptr || args->receipt == nullptr || args->challenge == nullptr ||
      args->alpha == nullptr || (args->shares > 0 && args->out_shares == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  router_gather_exit<<<1, kRoundThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return int(cudaGetLastError());
}
