// Included in namespace bjg. Limit every barrier grid to its resident CTAs.
template<class Kernel, class... Args>
static int resident_ram_sized(cudaStream_t stream, Kernel kernel, unsigned requested, size_t bytes, Args... args) {
  int device, supported, sms, active;
  if (auto err = cudaGetDevice(&device); err != cudaSuccess) return err;
  if (auto err = cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device);
      err != cudaSuccess) return err;
  if (!supported) return cudaErrorNotSupported;
  if (auto err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
      err != cudaSuccess) return err;
  if (bytes)
    if (auto err = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes));
        err != cudaSuccess) return err;
  if (auto err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, kBlockThreads, bytes);
      err != cudaSuccess) return err;
  if (!requested || sms <= 0 || active <= 0) return cudaErrorInvalidConfiguration;
  const unsigned limit = unsigned(sms * active);
  void* params[] = {static_cast<void*>(&args)...};
  return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
      requested < limit ? requested : limit, kBlockThreads, params, bytes, stream);
}

template<class Kernel, class... Args>
static int resident_ram(cudaStream_t stream, Kernel kernel, unsigned requested, Args... args) {
  return resident_ram_sized(stream,kernel,requested,0,args...);
}

__device__ uint32_t block_exclusive_u32(uint32_t value, uint32_t& total) {
  __shared__ uint32_t warp_totals[kWarps];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t inclusive = value;
#pragma unroll
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    const uint32_t below = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) inclusive += below;
  }
  if (lane == 31) warp_totals[warp] = inclusive;
  __syncthreads();
  uint32_t before = 0;
  total = 0;
#pragma unroll
  for (unsigned w = 0; w < kWarps; ++w) {
    if (w < warp) before += warp_totals[w];
    total += warp_totals[w];
  }
  __syncthreads();
  return before + inclusive - value;
}
