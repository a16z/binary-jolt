// Growth-sheet zeroing on committed WHIR rows.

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
