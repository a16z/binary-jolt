#pragma once

#include "history.cuh"

#include "types.cuh"

namespace bjc::exec {

constexpr unsigned kM = 13;
constexpr unsigned kClasses = kM + 37;
constexpr unsigned kThreads = 256;
constexpr unsigned kWarps = kThreads / 32;
static_assert(kThreads % 32 == 0 && kWarps > 0);

struct Rule {
  unsigned first, end, offset;
  unsigned row, column, log_columns, log_width;
  unsigned field, shift, mask, lo, hi, local;
};
static_assert(sizeof(Rule) == 52);

struct RankTile {
  unsigned first, end, ordinal, begin_rule, end_rule;
};
static_assert(sizeof(RankTile) == 20);

struct Placement {
  const RankTile* tiles;
  unsigned* integer_cycles;
  History history;
  const DeviceMOp* mul;
  const DeviceStraddle* crossings;
  const Rule* rules;
  unsigned* prefix;
  unsigned* fault;
  uint64_t* rows;
  unsigned long long* masks[2];
  unsigned cycles, store_class;
  unsigned m, s, height, rule_count;
  unsigned start[kClasses + 1];
  unsigned limit[kClasses];
  unsigned kind[96];
  uint64_t m_mask[kM];
  unsigned* crossing_cycles[2];
  unsigned rank_count[2];
  uint64_t* crossing_words[2];
  unsigned* crossing_calls[2];
  unsigned expected[kClasses - kM];
};
static_assert(sizeof(Placement) == 1248);

__device__ unsigned record_class(const Placement& p, unsigned i) {
  if (i < p.m) {
    unsigned op = p.mul[i].opcode;
    return op < kM ? op : kClasses;
  }
  if (i - p.m >= p.s) return kClasses;
  const auto& s = p.crossings[i - p.m];
  return s.kind_code < 12 && s.offset < 8 ? p.kind[8 * s.kind_code + s.offset] : kClasses;
}

__global__ void class_counts(const __grid_constant__ Placement p) {
  __shared__ unsigned counts[kClasses];
  unsigned j = threadIdx.x;
  if (j < kClasses) counts[j] = 0;
  __syncthreads();
  unsigned i = blockIdx.x * kThreads + j;
  unsigned c = record_class(p, i);
  if (c < kClasses) atomicAdd(counts + c, 1u);
  else if (i < p.m + p.s) atomicExch(p.fault, 1u);
  __syncthreads();
  if (j < kClasses) p.prefix[j * gridDim.x + blockIdx.x] = counts[j];
}

// Each class has an independent, cycle-ordered tile scan. Reservations
// may leave neutral crossing records. M placements carry exact live counts.
__global__ void class_prefix(const __grid_constant__ Placement p, unsigned tiles) {
  unsigned c = blockIdx.x;
  unsigned* row = p.prefix + c * tiles;
  unsigned base = 0;
  unsigned lane = threadIdx.x;
  for (unsigned start = 0; start < tiles; start += 32) {
    unsigned i = start + lane;
    unsigned n = i < tiles ? row[i] : 0;
    unsigned x = n;
    for (unsigned d = 1; d < 32; d *= 2) {
      unsigned other = __shfl_up_sync(0xffffffffu, x, d);
      if (lane >= d) x += other;
    }
    if (i < tiles) row[i] = base + x - n;
    base += __shfl_sync(0xffffffffu, x, 31);
  }
  if (lane == 0 && c >= kM && c < p.store_class) atomicAdd(p.fault + 1, base);
  const unsigned expected = c < kM ? p.limit[c] : p.expected[c - kM];
  if (lane == 0 && (base > p.limit[c] || base != expected))
    atomicExch(p.fault, 2u);
}

template <typename P>
__device__ void put(const P& p, const Rule& r, uint64_t cell, uint64_t bits) {
  while (bits) {
    unsigned cols = 1u << r.log_columns;
    unsigned local = cell & (cols - 1);
    unsigned col = r.column + local;
    uint64_t row = r.row + (cell >> r.log_columns);
    unsigned n = min(64 - (col & 63), cols - local);
    if (row >= p.height || col >= 256) {
      atomicExch(p.fault, 3u);
      return;
    }
    uint64_t part = bits & (~0ull >> (64 - n));
    if (part) atomicOr(reinterpret_cast<unsigned long long*>(p.rows + 4 * row + col / 64),
                       static_cast<unsigned long long>(part << (col & 63)));
    if (n == 64) break;
    bits >>= n;
    cell += n;
  }
}

__global__ void __launch_bounds__(kThreads) place_records(const __grid_constant__ Placement p) {
  __shared__ unsigned counts[kWarps][kClasses];
  unsigned j = threadIdx.x;
  unsigned i = blockIdx.x * kThreads + j;
  unsigned warp = j / 32, lane = j % 32;
  for (unsigned k = lane; k < kClasses; k += 32) counts[warp][k] = 0;
  __syncthreads();
  unsigned c = record_class(p, i);
  // Class prefixes also give the number of loads before this block.
  // In the mixed M/crossing block the ballot excludes the entire M prefix.
  // Slot zero holds the block base. Slot w+1 contributes warp w to later
  // warps only. Keep the scan bounded so wide loads stay within this array.
  __shared__ unsigned loads[kWarps];
  unsigned load_mask = __ballot_sync(0xffffffffu, c >= kM && c < p.store_class);
  if (!lane && warp + 1 < kWarps) loads[warp + 1] = __popc(load_mask);
  if (!warp && (blockIdx.x + 1) * kThreads > p.m) {
    unsigned n = 0;
    for (unsigned k = kM + lane; k < p.store_class; k += 32)
      n += p.prefix[k * gridDim.x + blockIdx.x];
    for (unsigned d = 16; d; d >>= 1) n += __shfl_down_sync(0xffffffffu, n, d);
    if (!lane) loads[0] = n;
  }
  unsigned peers = __match_any_sync(0xffffffffu, c);
  unsigned intra = __popc(peers & ((1u << lane) - 1u));
  if (c < kClasses && !intra) counts[warp][c] = __popc(peers);
  __syncthreads();
  if (c >= kClasses) return;
  unsigned rank = p.prefix[c * gridDim.x + blockIdx.x] + intra;
#pragma unroll
  for (unsigned k = 0; k + 1 < kWarps; ++k)
    if (k < warp) rank += counts[k][c];
  unsigned lo = p.start[c], hi = p.start[c + 1];
  while (lo < hi) {
    unsigned mid = (lo + hi) / 2;
    if (rank >= p.tiles[mid].end) lo = mid + 1;
    else hi = mid;
  }
  if (rank >= p.limit[c] || lo == p.start[c + 1]) {
    atomicExch(p.fault, 4u);
    return;
  }
  const auto& tile = p.tiles[lo];
  if (rank < tile.first || tile.end_rule > p.rule_count) {
    atomicExch(p.fault, 4u);
    return;
  }
  if (i >= p.m) {
    const auto& s = p.crossings[i - p.m];
    const unsigned slot = c >= p.store_class;
    const unsigned pointer = tile.ordinal + (rank - tile.first);
    auto* mask = p.masks[slot];
    unsigned prior_loads = __popc(load_mask & ((1u << lane) - 1u));
#pragma unroll
    for (unsigned k = 0; k < kWarps; ++k)
      if (k <= warp) prior_loads += loads[k];
    const unsigned ordinal = slot ? (i - p.m) - prior_loads : prior_loads;
    if (!mask || s.cycle >= p.cycles || !p.crossing_cycles[slot] ||
        (i > p.m && p.crossings[i - p.m - 1].cycle >= s.cycle) ||
        !p.crossing_words[slot] || !p.crossing_calls[slot] ||
        pointer >= p.rank_count[slot] || ordinal >= p.rank_count[slot]) {
      atomicExch(p.fault, 6u);
      return;
    }
    // The gather skips UINT32_MAX reservations. The factored link reads
    // only the live prefix, ordered by cycle with ranks in a second plane.
    p.crossing_cycles[slot][pointer] = s.cycle;
    p.crossing_calls[slot][ordinal] = s.cycle;
    p.crossing_calls[slot][((p.rank_count[slot] + 3u) & ~3u) + ordinal] = pointer;
    const uint64_t stride = p.rank_count[slot];
    auto* words = p.crossing_words[slot] + pointer;
    words[0] = slot ? s.rd_pre : s.rd_pre ^ s.inc;
    words[stride] = s.pre[0];
    words[2 * stride] = s.pre[1];
    if (slot) {
      words[3 * stride] = s.delta[0];
      words[4 * stride] = s.delta[1];
    }
    p.history.crossing(i - p.m, p.fault);
    atomicOr(mask + (s.cycle >> 6), 1ull << (s.cycle & 63));
  } else {
    const unsigned pointer = tile.ordinal + (rank - tile.first);
    if (pointer >= p.m || p.mul[i].cycle >= p.cycles ||
        (i && p.mul[i - 1].cycle >= p.mul[i].cycle) ||
        (p.mul[i].advice & ~p.m_mask[c])) {
      atomicExch(p.fault, 7u);
      return;
    }
    p.integer_cycles[pointer] = p.mul[i].cycle;
  }
  bool found = false;
  for (unsigned k = tile.begin_rule; k < tile.end_rule; ++k) {
    const Rule& r = p.rules[k];
    if (rank < r.first || rank >= r.end) continue;
    found = true;
    uint64_t cell = uint64_t(rank - r.first + r.offset) << r.log_width;
    if (r.field == 0 || r.field == 1) {
      uint64_t val = r.field == 1 ? p.crossings[i - p.m].ram_index :
                     (i < p.m ? p.mul[i].cycle : p.crossings[i - p.m].cycle);
      unsigned digit = (val >> r.shift) & r.mask;
      if (digit >= r.lo && digit < r.hi)
        put(p, r, cell + r.local + digit - r.lo, 1);
    } else if (r.field == 2) {
      const auto& s = p.crossings[i - p.m];
      put(p, r, cell, s.delta[0]);
      put(p, r, cell + 64, s.delta[1]);
    } else {
      uint64_t advice = p.mul[i].advice;
      unsigned width = 1u << r.log_width;
      if (r.field == 4) {
        uint64_t interleaved = 0;
        for (unsigned bit = 0; bit < width / 2; ++bit) {
          interleaved |= ((advice >> bit) & 1ull) << (2 * bit);
          interleaved |= ((advice >> (bit + width / 2)) & 1ull) << (2 * bit + 1);
        }
        advice = interleaved;
      }
      put(p, r, cell, (advice >> r.shift) & (~0ull >> (64 - width)));
    }
  }
  if (!found) atomicExch(p.fault, 5u);
}

}  // namespace bjc::exec

extern "C" int bjg_exec_place(const bjc::exec::Placement* p, cudaStream_t stream) {
  using namespace bjc::exec;
  if (!p || !p->rules || !p->fault || !p->prefix || !p->rows || !p->height ||
      !p->tiles || (p->m && (!p->mul || !p->integer_cycles)) || (p->s && !p->crossings) ||
      !p->rule_count || uint64_t(p->m) + p->s > (1ull << 28) || !(p->m + p->s))
    return int(cudaErrorInvalidValue);
  unsigned tiles = (p->m + p->s + kThreads - 1) / kThreads;
  class_counts<<<tiles, kThreads, 0, stream>>>(*p);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
  class_prefix<<<kClasses, 32, 0, stream>>>(*p, tiles);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return int(err);
  place_records<<<tiles, kThreads, 0, stream>>>(*p);
  return int(cudaGetLastError());
}

namespace bjc::exec {

struct Binary {
  const uint64_t* records;
  const Rule* rules;
  uint64_t* rows;
  unsigned* fault;
  unsigned height, rule_count, first, count;
};
static_assert(sizeof(Binary) == 48);

__global__ void place_binary(const __grid_constant__ Binary p) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.count) return;
  unsigned rank = p.first + i;
  uint64_t word = p.records[2ull * i], cycle = p.records[2ull * i + 1];
  for (unsigned k = 0; k < p.rule_count; ++k) {
    const Rule& r = p.rules[k];
    if (rank < r.first || rank >= r.end) continue;
    uint64_t cell = (uint64_t(rank - r.first + r.offset) << r.log_width) + r.local;
    if (r.field == 0) {
      unsigned digit = (cycle >> r.shift) & r.mask;
      if (digit >= r.lo && digit < r.hi) put(p, r, cell + digit - r.lo, 1);
    } else {
      put(p, r, cell, (word >> r.shift) & (~0ull >> (64 - r.hi)));
    }
  }
}

}  // namespace bjc::exec

extern "C" int bjg_exec_binary(const bjc::exec::Binary* p, cudaStream_t stream) {
  if (!p || !p->records || !p->rules || !p->rows || !p->fault || !p->count ||
      !p->height || !p->rule_count) return int(cudaErrorInvalidValue);
  bjc::exec::place_binary<<<(p->count - 1) / 256 + 1, 256, 0, stream>>>(*p);
  return int(cudaGetLastError());
}
