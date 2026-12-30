// The static runtime resolves the driver's virtual memory API on the GPU host.
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

template <typename F>
F entry(const char* name) {
  void* fn = nullptr;
  const auto status = cudaGetDriverEntryPointByVersion(name, &fn, 10020, 0);
  return status == cudaSuccess ? reinterpret_cast<F>(fn) : nullptr;
}

struct Memory {
  decltype(&cuMemGetAllocationGranularity) granularity =
      entry<decltype(granularity)>("cuMemGetAllocationGranularity");
  decltype(&cuMemAddressReserve) reserve = entry<decltype(reserve)>("cuMemAddressReserve");
  decltype(&cuMemAddressFree) free = entry<decltype(free)>("cuMemAddressFree");
  decltype(&cuMemCreate) create = entry<decltype(create)>("cuMemCreate");
  decltype(&cuMemRelease) release = entry<decltype(release)>("cuMemRelease");
  decltype(&cuMemMap) map = entry<decltype(map)>("cuMemMap");
  decltype(&cuMemSetAccess) access = entry<decltype(access)>("cuMemSetAccess");
  decltype(&cuMemUnmap) unmap = entry<decltype(unmap)>("cuMemUnmap");
};

const Memory& memory() {
  static const Memory api;
  return api;
}

CUmemAllocationProp properties(int ordinal) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = ordinal;
  return prop;
}

}  // namespace

extern "C" int binary_jolt_arena_reserve(int ordinal, size_t bytes, void** base, size_t* page) {
  const auto& api = memory();
  if (!api.granularity || !api.reserve || !api.free || !api.create || !api.release ||
      !api.map || !api.access || !api.unmap) return CUDA_ERROR_NOT_SUPPORTED;

  const auto prop = properties(ordinal);
  auto status = api.granularity(page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  if (status != CUDA_SUCCESS) return status;
  if (!*page || bytes % *page) return CUDA_ERROR_INVALID_VALUE;
  CUdeviceptr address = 0;
  status = api.reserve(&address, bytes, 0, 0, 0);
  if (status == CUDA_SUCCESS) *base = reinterpret_cast<void*>(address);
  return status;
}

extern "C" int binary_jolt_arena_map(int ordinal, void* start, size_t bytes) {
  const auto& api = memory();
  const auto prop = properties(ordinal);
  CUmemGenericAllocationHandle handle;
  auto status = api.create(&handle, bytes, &prop, 0);
  if (status != CUDA_SUCCESS) return status;
  const auto address = reinterpret_cast<CUdeviceptr>(start);
  status = api.map(address, bytes, 0, handle, 0);
  // Each successful mapping owns a reference until its matching unmap.
  const auto released = api.release(handle);
  if (status != CUDA_SUCCESS) return status;
  CUmemAccessDesc access{};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  status = released == CUDA_SUCCESS ? api.access(address, bytes, &access, 1) : released;
  if (status != CUDA_SUCCESS) {
    const auto cleanup = api.unmap(address, bytes);
    if (cleanup != CUDA_SUCCESS) return cleanup;
  }
  return status;
}

extern "C" int binary_jolt_arena_unmap(void* start, size_t bytes) {
  return memory().unmap(reinterpret_cast<CUdeviceptr>(start), bytes);
}

extern "C" int binary_jolt_arena_free(void* base, size_t bytes) {
  return memory().free(reinterpret_cast<CUdeviceptr>(base), bytes);
}
