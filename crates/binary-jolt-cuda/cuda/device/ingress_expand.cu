// Growth-sheet zeroing and family-rectangle overlays on committed WHIR rows.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr unsigned kThreads = 256;
constexpr uint64_t kMaxFillBlocks = 65535;

}  // namespace

struct IngressFillArgs {
  uint64_t* dst;
  uint64_t count;
  uint64_t row[4];
};
static_assert(sizeof(IngressFillArgs) == 48);

struct IngressOverlayArgs {
  uint64_t* dst;
  const uint64_t* src;
  uint64_t count;
  uint32_t column;
  uint32_t width;
};
static_assert(sizeof(IngressOverlayArgs) == 32);

namespace {

__global__ void __launch_bounds__(kThreads)
    binary_jolt_ingress_fill_row(const __grid_constant__ IngressFillArgs a) {
  const uint64_t first = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t idx = first; idx < a.count; idx += stride) {
    uint64_t* out = a.dst + idx * 4;
    out[0] = a.row[0];
    out[1] = a.row[1];
    out[2] = a.row[2];
    out[3] = a.row[3];
  }
}

__global__ void __launch_bounds__(kThreads)
    binary_jolt_ingress_overlay_rect(const __grid_constant__ IngressOverlayArgs a) {
  const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= a.count) return;
  uint64_t* out = a.dst + idx * 4;
  if (a.width <= 64u) {
    const unsigned word = a.column >> 6;
    const unsigned bit_off = a.column & 63u;
    const unsigned rows_per_word = 64u / a.width;
    const uint64_t packed = a.src[idx / rows_per_word];
    const unsigned slot = unsigned(idx % rows_per_word);
    const uint64_t mask = a.width == 64u ? ~0ULL : ((1ULL << a.width) - 1ULL);
    const uint64_t bits = (packed >> (slot * a.width)) & mask;
    if (bits != 0) out[word] |= bits << bit_off;
  } else if (a.width == 128u) {
    const unsigned word = a.column >> 6;
    const uint64_t v0 = a.src[idx * 2];
    const uint64_t v1 = a.src[idx * 2 + 1];
    if (v0 != 0) out[word] |= v0;
    if (v1 != 0) out[word + 1] |= v1;
  } else {
    const uint64_t v0 = a.src[idx * 4];
    const uint64_t v1 = a.src[idx * 4 + 1];
    const uint64_t v2 = a.src[idx * 4 + 2];
    const uint64_t v3 = a.src[idx * 4 + 3];
    if (v0 != 0) out[0] |= v0;
    if (v1 != 0) out[1] |= v1;
    if (v2 != 0) out[2] |= v2;
    if (v3 != 0) out[3] |= v3;
  }
}

}  // namespace

extern "C" int bjg_ingress_fill_row(const IngressFillArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->count == 0 || args->dst == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t needed = (args->count + kThreads - 1) / kThreads;
  const unsigned blocks = unsigned(needed < kMaxFillBlocks ? needed : kMaxFillBlocks);
  binary_jolt_ingress_fill_row<<<blocks, kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_ingress_overlay_rect(const IngressOverlayArgs* args, cudaStream_t stream) {
  if (args == nullptr || args->count == 0 || args->dst == nullptr || args->src == nullptr ||
      args->width == 0 || args->width > 256u || (args->width & (args->width - 1u)) != 0 ||
      args->column >= 256u || (args->column & (args->width - 1u)) != 0) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t blocks = (args->count + kThreads - 1) / kThreads;
  if (blocks == 0 || blocks > 0x7fffffffULL) return int(cudaErrorInvalidValue);
  binary_jolt_ingress_overlay_rect<<<unsigned(blocks), kThreads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
