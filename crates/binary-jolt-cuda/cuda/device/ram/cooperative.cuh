// Included in namespace bjg. Limit every barrier grid to its resident CTAs.
struct ResidentOccupancyEntry {
  const void* kernel;
  int device;
  unsigned limit;
};

static int resident_ram_limit(const void* kernel, unsigned* out_limit) {
  int device = 0;
  if (auto err = cudaGetDevice(&device); err != cudaSuccess) return err;

  static std::mutex cache_mu;
  static constexpr unsigned kCacheSlots = 64;
  static ResidentOccupancyEntry cache[kCacheSlots]{};
  static unsigned cache_len = 0;

  {
    std::lock_guard<std::mutex> lock(cache_mu);
    for (unsigned i = 0; i < cache_len; ++i) {
      if (cache[i].device == device && cache[i].kernel == kernel) {
        *out_limit = cache[i].limit;
        return cudaSuccess;
      }
    }
  }

  int supported = 0, sms = 0, active = 0;
  if (auto err = cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device);
      err != cudaSuccess) return err;
  if (!supported) return cudaErrorNotSupported;
  if (auto err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
      err != cudaSuccess) return err;
  if (auto err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, kBlockThreads, 0);
      err != cudaSuccess) return err;
  if (sms <= 0 || active <= 0) return cudaErrorInvalidConfiguration;

  const unsigned limit = unsigned(sms * active);
  {
    std::lock_guard<std::mutex> lock(cache_mu);
    bool found = false;
    for (unsigned i = 0; i < cache_len; ++i) {
      if (cache[i].device == device && cache[i].kernel == kernel) {
        found = true;
        break;
      }
    }
    if (!found && cache_len < kCacheSlots) {
      cache[cache_len++] = {kernel, device, limit};
    }
  }
  *out_limit = limit;
  return cudaSuccess;
}

template<class Kernel, class... Args>
static int resident_ram(cudaStream_t stream, Kernel kernel, unsigned requested, Args... args) {
  if (!requested) return cudaErrorInvalidConfiguration;
  const void* fn = reinterpret_cast<const void*>(kernel);
  unsigned limit = 0;
  if (auto err = resident_ram_limit(fn, &limit); err != cudaSuccess) return err;
  void* params[] = {static_cast<void*>(&args)...};
  return cudaLaunchCooperativeKernel(fn, requested < limit ? requested : limit, kBlockThreads, params,
                                     0, stream);
}
