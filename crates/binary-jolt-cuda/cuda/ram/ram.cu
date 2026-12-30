// RAM address control tables kernel.
#include "f128.cuh"
#include "../device/launch.cuh"
#include <cstdint>
#include <cuda_runtime.h>
namespace bjg {
#include "../device/ram/history.cuh"
}  // namespace bjg
#include "scan.cuh"
namespace bjg {

__global__ void ram_address_controls_kernel(const __grid_constant__ RamAddressControlArgs args,
                                            F128Mul mul) {
  address_controls(args, mul);
}

static_assert(sizeof(RamAddressControlArgs) == (32 + 8) * 8 + 8 * 4);

extern "C" int bjg_ram_address_controls(const RamAddressControlArgs* args, void* stream) {
  if (args->round >= args->address_bits || args->address_bits > 31 ||
      !args->partials || !args->shards || args->shards > 32 || args->pack_bits < 1 ||
      args->pack_bits > 4 || args->pack_bits > args->address_bits - args->round ||
      args->recent > args->round || args->ranges_count > 5)
    return int(cudaErrorInvalidValue);
  for (unsigned bit = 0; bit < args->round; ++bit)
    if (!args->draws[bit]) return int(cudaErrorInvalidValue);
  const uint64_t bound = ram_split_size(args->round);
  const uint64_t suffix = args->q && args->ranges_count
      ? ram_split_size(args->address_bits - args->round - args->pack_bits) : 0;
  const uint64_t work = bound > suffix ? bound : suffix;
  ram_address_controls_kernel<<<grid_for(work), kBlockThreads, 0, cudaStream_t(stream)>>>(
      *args, multiplier());
  return cudaGetLastError();
}

}  // namespace bjg
