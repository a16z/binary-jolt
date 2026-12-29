// Native source gather for device-resident prefix sumchecks (`router.slots`).

#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr unsigned kThreads = 256u;

constexpr uint32_t kKindWord = 0u;
constexpr uint32_t kKindBit = 1u;
constexpr uint32_t kKindAffineWordXor = 2u;
constexpr uint32_t kKindAffineWordXorBit = 3u;
constexpr uint32_t kKindPosition = 4u;
constexpr uint32_t kKindIndex = 5u;

struct GatherSourceArgs {
  const uint32_t* record_cycles;
  const uint64_t* words_a;
  const uint64_t* words_b;
  const uint32_t* index;
  const uint64_t* bits;
  uint64_t* out;
  uint32_t count;
  uint32_t cycles;
  uint32_t sheets;
  uint32_t kind;
  uint32_t param0;
  uint32_t param1;
  uint32_t param2;
  uint32_t pad;
};

static_assert(sizeof(GatherSourceArgs) == 80);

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

__global__ void __launch_bounds__(kThreads)
    bjg_gather_native_source_kernel(const __grid_constant__ GatherSourceArgs a) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= a.count) return;
  const uint32_t c = a.record_cycles[i];
  if (c >= a.cycles) {
    a.out[i] = 0ull;
    return;
  }

  uint64_t val = 0ull;
  switch (a.kind) {
    case kKindWord:
      val = a.words_a[c];
      break;
    case kKindBit:
      val = read_bit(a.bits, a.cycles, a.sheets, a.param0, c);
      break;
    case kKindAffineWordXor:
      val = a.words_a[c] ^ a.words_b[c];
      break;
    case kKindAffineWordXorBit: {
      const uint64_t bit = read_bit(a.bits, a.cycles, a.sheets, a.param0, c);
      val = a.words_a[c] ^ (0ull - bit);
      break;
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
        val = (stored << 1) | (1ull ^ (static_cast<uint64_t>(__popcll(stored)) & 1ull));
      } else {
        uint64_t digit = 0ull;
        while (stored != 0ull) {
          digit ^= static_cast<uint64_t>(__ffsll(static_cast<long long>(stored)));
          stored &= stored - 1ull;
        }
        val = digit;
      }
      break;
    }
    case kKindIndex:
      val = static_cast<uint64_t>(a.index[c]);
      break;
    default:
      break;
  }
  a.out[i] = val;
}

}  // namespace

extern "C" int bjg_gather_native_source(const GatherSourceArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->record_cycles == nullptr || args->out == nullptr ||
      args->cycles == 0u || args->kind > kKindIndex) {
    return int(cudaErrorInvalidValue);
  }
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
  if (args->kind == kKindIndex && args->index == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  const unsigned blocks = (args->count + kThreads - 1u) / kThreads;
  bjg_gather_native_source_kernel<<<blocks, kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
