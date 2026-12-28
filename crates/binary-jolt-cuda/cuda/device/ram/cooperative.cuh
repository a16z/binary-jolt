// Included in namespace bjg. Limit every barrier grid to its resident CTAs.
struct ResidentOccupancyEntry {
  const void* kernel;
  size_t bytes;
  int device;
  unsigned limit;
};

struct ResidentSharedCapEntry {
  const void* kernel;
  int device;
  size_t max_bytes;
};

static int resident_ram_limit(const void* kernel, size_t bytes, unsigned* out_limit) {
  int device = 0;
  if (auto err = cudaGetDevice(&device); err != cudaSuccess) return err;

  static std::mutex cache_mu;
  static constexpr unsigned kCacheSlots = 64;
  static ResidentOccupancyEntry cache[kCacheSlots]{};
  static unsigned cache_len = 0;
  static ResidentSharedCapEntry shared_caps[kCacheSlots]{};
  static unsigned shared_caps_len = 0;

  {
    std::lock_guard<std::mutex> lock(cache_mu);
    for (unsigned i = 0; i < cache_len; ++i) {
      if (cache[i].device == device && cache[i].kernel == kernel && cache[i].bytes == bytes) {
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

  bool need_set_attr = bytes != 0;
  if (need_set_attr) {
    std::lock_guard<std::mutex> lock(cache_mu);
    for (unsigned i = 0; i < shared_caps_len; ++i) {
      if (shared_caps[i].device == device && shared_caps[i].kernel == kernel) {
        if (bytes <= shared_caps[i].max_bytes) need_set_attr = false;
        break;
      }
    }
  }
  if (need_set_attr) {
    if (auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(bytes));
        err != cudaSuccess) return err;
  }
  if (auto err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, kBlockThreads, bytes);
      err != cudaSuccess) return err;
  if (sms <= 0 || active <= 0) return cudaErrorInvalidConfiguration;

  const unsigned limit = unsigned(sms * active);
  {
    std::lock_guard<std::mutex> lock(cache_mu);
    if (bytes) {
      bool updated = false;
      for (unsigned i = 0; i < shared_caps_len; ++i) {
        if (shared_caps[i].device == device && shared_caps[i].kernel == kernel) {
          if (bytes > shared_caps[i].max_bytes) shared_caps[i].max_bytes = bytes;
          updated = true;
          break;
        }
      }
      if (!updated && shared_caps_len < kCacheSlots) {
        shared_caps[shared_caps_len++] = {kernel, device, bytes};
      }
    }
    bool found = false;
    for (unsigned i = 0; i < cache_len; ++i) {
      if (cache[i].device == device && cache[i].kernel == kernel && cache[i].bytes == bytes) {
        found = true;
        break;
      }
    }
    if (!found && cache_len < kCacheSlots) {
      cache[cache_len++] = {kernel, bytes, device, limit};
    }
  }
  *out_limit = limit;
  return cudaSuccess;
}

template<class Kernel, class... Args>
static int resident_ram_sized(cudaStream_t stream, Kernel kernel, unsigned requested, size_t bytes, Args... args) {
  if (!requested) return cudaErrorInvalidConfiguration;
  const void* fn = reinterpret_cast<const void*>(kernel);
  unsigned limit = 0;
  if (auto err = resident_ram_limit(fn, bytes, &limit); err != cudaSuccess) return err;
  void* params[] = {static_cast<void*>(&args)...};
  return cudaLaunchCooperativeKernel(fn, requested < limit ? requested : limit, kBlockThreads, params,
                                     bytes, stream);
}

template<class Kernel, class... Args>
static int resident_ram(cudaStream_t stream, Kernel kernel, unsigned requested, Args... args) {
  return resident_ram_sized(stream, kernel, requested, 0, args...);
}
