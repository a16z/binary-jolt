// Device-side prefix bit-sum gather for `router.slots` over native trace columns.

#include <cstdint>
#include <cuda_runtime.h>
#include "../f128.cuh"
#include "router_slots/selector.cuh"

namespace {

constexpr unsigned kThreads = 256u;
constexpr unsigned kWarps = kThreads / 32u;
constexpr unsigned kMaxBlocks = 256u;

constexpr uint32_t kKindWord = 0u;
constexpr uint32_t kKindBit = 1u;
constexpr uint32_t kKindAffineWordXor = 2u;
constexpr uint32_t kKindAffineWordXorBit = 3u;
constexpr uint32_t kKindPosition = 4u;
constexpr uint32_t kKindFetched = 5u;
constexpr uint32_t kKindRank = 6u;

struct GatherPrefixBitSumsArgs {
  const uint32_t* record_cycles;
  const bjc::F128* record_weights;
  const uint64_t* words_a;
  const uint64_t* words_b;
  const uint32_t* index;
  const uint64_t* bits;
  const uint64_t* program;
  bjc::F128* out;
  uint32_t* fault;
  uint32_t count;
  uint32_t cycles;
  uint32_t sheets;
  uint32_t bytecode_len;
  uint32_t kind;
  uint32_t is_scalar;
  uint32_t param0;
  uint32_t param1;
  uint32_t param2;
  uint32_t stride, offset, low_log, split, scalar_offset;
};

static_assert(sizeof(GatherPrefixBitSumsArgs) == 128);
static_assert(sizeof(unsigned long long) == sizeof(uint64_t));

__device__ __forceinline__ void atomic_xor_f128(bjc::F128* dst, bjc::F128 v) {
  if (v.lo != 0ull) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo),
              static_cast<unsigned long long>(v.lo));
  }
  if (v.hi != 0ull) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi),
              static_cast<unsigned long long>(v.hi));
  }
}

__device__ __forceinline__ uint64_t read_bit(const uint64_t* bits, uint32_t cycles, uint32_t sheets,
                                             uint32_t col, uint32_t c) {
  const uint32_t sheet = col >> 8;
  if (sheet >= sheets) return 0ull;
  const uint32_t within = col & 255u;
  const uint32_t w = within >> 6;
  const uint32_t b = within & 63u;
  const uint64_t row_idx = static_cast<uint64_t>(sheet) * cycles + c;
  return (bits[row_idx * 4ull + w] >> b) & 1ull;
}

__device__ __forceinline__ uint64_t load_source(const GatherPrefixBitSumsArgs& a, uint32_t c) {
  switch (a.kind) {
    case kKindWord:
      return a.words_a[c];
    case kKindBit:
      return read_bit(a.bits, a.cycles, a.sheets, a.param0, c);
    case kKindAffineWordXor:
      return a.words_a[c] ^ a.words_b[c];
    case kKindAffineWordXorBit: {
      const uint64_t bit = read_bit(a.bits, a.cycles, a.sheets, a.param0, c);
      return a.words_a[c] ^ (0ull - bit);
    }
    case kKindPosition: {
      const uint32_t start = a.param0;
      const uint32_t bits_len = a.param1;
      const uint32_t one_hot = a.param2;
      const uint32_t sheet = start >> 8;
      uint64_t stored = 0ull;
      if (sheet < a.sheets && bits_len > 0u && bits_len <= 6u) {
        const uint32_t local = start & 255u;
        const uint32_t w = local >> 6;
        const uint32_t off = local & 63u;
        const uint32_t indicators = (1u << bits_len) - 1u;
        const uint64_t row_idx = static_cast<uint64_t>(sheet) * a.cycles + c;
        const uint64_t* row = a.bits + row_idx * 4ull;
        const uint64_t low = row[w] >> off;
        const uint64_t high =
            (off + indicators > 64u && w + 1u < 4u) ? (row[w + 1u] << (64u - off)) : 0ull;
        const uint64_t mask = (indicators == 64u) ? ~0ull : ((1ull << indicators) - 1ull);
        stored = (low | high) & mask;
      }
      if (one_hot != 0u) {
        return (stored << 1) | (1ull ^ (static_cast<uint64_t>(__popcll(stored)) & 1ull));
      }
      uint64_t digit = 0ull;
      while (stored != 0ull) {
        digit ^= static_cast<uint64_t>(__ffsll(static_cast<long long>(stored)));
        stored &= stored - 1ull;
      }
      return digit;
    }
    default:
      return 0ull;
  }
}

__device__ __forceinline__ bjc::F128 weight(const GatherPrefixBitSumsArgs& a, unsigned i) {
  const unsigned rel = a.offset + i;
  const unsigned h = rel >> a.low_log;
  const unsigned size = 1u << a.split;
  const auto* f = a.record_weights;
  auto w = bjc::f128_mul(f[h & (size - 1)], f[size + (h >> a.split)]);
  if (a.low_log) w = bjc::f128_mul(w, f[a.scalar_offset + (rel & ((1u << a.low_log) - 1))]);
  return w;
}

__device__ __forceinline__ uint64_t fetch_word(const GatherPrefixBitSumsArgs& a, uint32_t c) {
  const uint32_t idx = a.index[c];
  if (idx < a.bytecode_len) {
    const uint64_t* row = a.program + uint64_t(idx) * bjg::router_selector::kHotWords;
    const uint64_t flags = bjg::router_selector::row_flags(a.program, a.bytecode_len, idx);
    if ((flags & 2) != 0) return a.param0 == 0 ? row[0] : (flags >> a.param0) & 1;
  }
  atomicOr(a.fault, 1u);
  return 0;
}

__global__ void __launch_bounds__(kThreads)
    bjg_gather_prefix_bit_sums_kernel(const __grid_constant__ GatherPrefixBitSumsArgs a) {
  __shared__ bjc::F128 warp_w[kWarps][32];
  __shared__ unsigned long long smem_lo[64];
  __shared__ unsigned long long smem_hi[64];

  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5;
  const unsigned lane = tid & 31u;
  if (tid < 64u) {
    smem_lo[tid] = 0ull;
    smem_hi[tid] = 0ull;
  }
  __syncthreads();

  const uint64_t step = uint64_t(gridDim.x) * uint64_t(blockDim.x);

  if (a.is_scalar != 0u) {
    bjc::F128 acc{0, 0};
    for (uint64_t g = uint64_t(blockIdx.x) * blockDim.x + tid; g < a.count; g += step) {
      const uint32_t c = a.record_cycles[g * a.stride];
      if (c >= a.cycles) {
        atomicOr(a.fault, 1u);
        continue;
      }
      uint64_t val = 0ull;
      if (a.kind == kKindFetched) {
        val = fetch_word(a, c);
      }
      const bjc::F128 w = weight(a, g);
      if ((w.lo | w.hi) == 0ull) continue;
      if (a.kind != kKindFetched) val = load_source(a, c);
      if ((val & 1ull) != 0ull) acc = bjc::f128_add(acc, w);
    }
    for (unsigned off = 16u; off > 0u; off >>= 1) {
      acc.lo ^= __shfl_xor_sync(0xffffffffu, acc.lo, off);
      acc.hi ^= __shfl_xor_sync(0xffffffffu, acc.hi, off);
    }
    if (lane == 0u) {
      if (acc.lo != 0ull) atomicXor(&smem_lo[0], static_cast<unsigned long long>(acc.lo));
      if (acc.hi != 0ull) atomicXor(&smem_hi[0], static_cast<unsigned long long>(acc.hi));
    }
    __syncthreads();
    if (tid < 64u) {
      const bjc::F128 total{static_cast<uint64_t>(smem_lo[0]), static_cast<uint64_t>(smem_hi[0])};
      atomic_xor_f128(&a.out[tid], total);
    }
    return;
  }

  bjc::F128 acc_lo{0, 0};
  bjc::F128 acc_hi{0, 0};
  for (uint64_t g_base = uint64_t(blockIdx.x) * blockDim.x + uint64_t(warp) * 32ull;
       g_base < a.count; g_base += step) {
    const uint64_t g = g_base + lane;
    uint64_t word = 0ull;
    bjc::F128 w{0, 0};
    if (g < a.count && a.kind == kKindRank) {
      word = a.words_a[uint64_t(blockIdx.y) * a.stride + g];
      if (word) w = weight(a, g);
    } else if (g < a.count) {
      const uint32_t c = a.record_cycles[g * a.stride];
      if (c >= a.cycles) {
        atomicOr(a.fault, 1u);
      } else if (a.kind == kKindFetched) {
        word = fetch_word(a, c);
        w = weight(a, g);
      } else {
        w = weight(a, g);
        if ((w.lo | w.hi) != 0ull) word = load_source(a, c);
      }
    }
    const uint32_t active = __ballot_sync(0xffffffffu, word != 0ull);
    if (active == 0u) continue;
    warp_w[warp][lane] = w;
    __syncwarp();
    const uint32_t wlo = static_cast<uint32_t>(word);
    const uint32_t whi = static_cast<uint32_t>(word >> 32);
    if (!__any_sync(0xffffffffu, whi != 0u)) {
      for (uint32_t m = active; m != 0u; m &= m - 1u) {
        const unsigned j = static_cast<unsigned>(__ffs(m) - 1);
        const uint32_t b0 = __shfl_sync(0xffffffffu, wlo, j);
        if ((b0 >> lane) & 1u) acc_lo = bjc::f128_add(acc_lo, warp_w[warp][j]);
      }
    } else {
      for (uint32_t m = active; m != 0u; m &= m - 1u) {
        const unsigned j = static_cast<unsigned>(__ffs(m) - 1);
        const uint32_t b0 = __shfl_sync(0xffffffffu, wlo, j);
        const uint32_t b1 = __shfl_sync(0xffffffffu, whi, j);
        const bjc::F128 wj = warp_w[warp][j];
        if ((b0 >> lane) & 1u) acc_lo = bjc::f128_add(acc_lo, wj);
        if ((b1 >> lane) & 1u) acc_hi = bjc::f128_add(acc_hi, wj);
      }
    }
    __syncwarp();
  }
  if (acc_lo.lo != 0ull) atomicXor(&smem_lo[lane], static_cast<unsigned long long>(acc_lo.lo));
  if (acc_lo.hi != 0ull) atomicXor(&smem_hi[lane], static_cast<unsigned long long>(acc_lo.hi));
  if (acc_hi.lo != 0ull) atomicXor(&smem_lo[lane + 32u], static_cast<unsigned long long>(acc_hi.lo));
  if (acc_hi.hi != 0ull) atomicXor(&smem_hi[lane + 32u], static_cast<unsigned long long>(acc_hi.hi));
  __syncthreads();
  if (tid < 64u) {
    const bjc::F128 sum{static_cast<uint64_t>(smem_lo[tid]), static_cast<uint64_t>(smem_hi[tid])};
    atomic_xor_f128(&a.out[64u * blockIdx.y + tid], sum);
  }
}

}  // namespace

extern "C" int bjg_gather_prefix_bit_sums(const GatherPrefixBitSumsArgs* args,
                                          cudaStream_t stream) {
  if (args == nullptr || args->record_weights == nullptr || args->out == nullptr ||
      (args->kind != kKindRank && (!args->record_cycles || !args->fault || !args->cycles)) ||
      !args->stride || args->low_log > 12 || args->split > 14 ||
      args->kind > kKindRank || args->is_scalar > 1u) {
    return int(cudaErrorInvalidValue);
  }
  if (args->kind == kKindRank &&
      (!args->words_a || args->is_scalar || args->low_log || args->offset ||
       (args->param0 != 3 && args->param0 != 5) || args->count > args->stride))
    return int(cudaErrorInvalidValue);
  if (args->count == 0u) return int(cudaSuccess);
  if ((args->kind == kKindWord || args->kind == kKindAffineWordXor ||
       args->kind == kKindAffineWordXorBit) &&
      args->words_a == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  if (args->kind == kKindAffineWordXor && args->words_b == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  if ((args->kind == kKindBit || args->kind == kKindAffineWordXorBit ||
       args->kind == kKindPosition) &&
      args->bits == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  if ((args->kind == kKindBit || args->kind == kKindAffineWordXorBit) &&
      (args->param0 >> 8) >= args->sheets) {
    return int(cudaErrorInvalidValue);
  }
  if (args->kind == kKindPosition &&
      ((args->param0 >> 8) >= args->sheets || args->param1 == 0u || args->param1 > 6u)) {
    return int(cudaErrorInvalidValue);
  }
  if (args->kind == kKindFetched &&
      (args->index == nullptr || args->program == nullptr ||
       (args->param0 != 0 && args->param0 != 2 && args->param0 != 3) ||
       args->bytecode_len == 0u)) {
    return int(cudaErrorInvalidValue);
  }
  unsigned blocks = (args->count + kThreads - 1u) / kThreads;
  if (blocks > kMaxBlocks) blocks = kMaxBlocks;
  const dim3 grid(blocks, args->kind == kKindRank ? args->param0 : 1u);
  bjg_gather_prefix_bit_sums_kernel<<<grid, kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
