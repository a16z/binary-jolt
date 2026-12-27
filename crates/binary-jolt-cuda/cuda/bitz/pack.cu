#include <cstdint>
#include <cstring>

#ifdef DEVICE_TRACE_HOST_ONLY
#define DEVICE_TRACE_FN
#else
#include <cuda_runtime.h>
#define DEVICE_TRACE_FN __device__ __forceinline__
#endif

#define BITZ_M_FN DEVICE_TRACE_FN
#include "device_trace_m_generated.cuh"

using U = uint64_t;

#include "bitz/pack/records.cuh"
#include "bitz/pack/x_ingress.cuh"
