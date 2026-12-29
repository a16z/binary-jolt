// Only the rental example calls this entry, after downloading its parity data.
#pragma once

namespace {

template <Probe P>
__global__ void __launch_bounds__(kExecThreads, (P == Probe::Quad ? 4 : 6))
    replay_probe(const __grid_constant__ ExecArgs a, const uint32_t* order, uint32_t first) {
  const uint32_t i = first + blockIdx.x * kExecThreads + threadIdx.x;
  execute_thread<true, P>(a, order ? order[i] : i);
}

template <Probe P>
int probe_launch(const ExecArgs& args, cudaStream_t stream, const uint32_t* order,
                 unsigned extra, unsigned parts, int* info) {
  if (info) {
    cudaFuncAttributes attr{};
    cudaError_t e = cudaFuncGetAttributes(&attr, replay_probe<P>);
    if (e != cudaSuccess) return int(e);
    info[0] = attr.numRegs;
    info[1] = static_cast<int>(attr.sharedSizeBytes + extra);
    info[2] = static_cast<int>(attr.localSizeBytes);
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(info + 3, replay_probe<P>,
                                                      kExecThreads, extra);
    if (e != cudaSuccess) return int(e);
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(info + 4, bjg_exec_segments_kernel<true>,
                                                      kExecThreads, 0);
    if (e != cudaSuccess) return int(e);
  }
  const unsigned count = args.segment_count / parts;
  for (unsigned i = 0; i < parts; ++i) {
    replay_probe<P><<<count / kExecThreads, kExecThreads, extra, stream>>>(args, order, i * count);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return int(e);
  }
  // Preserve the cost of the same fixup launch even for noncanonical stores.
  const unsigned blocks = (args.segment_count + kAuxThreads) / kAuxThreads;
  bjg_exec_fixup_delayed_kernel<<<blocks, kAuxThreads, 0, stream>>>(args);
  return int(cudaGetLastError());
}

}  // namespace

extern "C" int bjg_example_probe(const ExecArgs* args, cudaStream_t stream, uint32_t id,
                                  const uint32_t* order, int* info) {
  if (args->segment_count != 65536 || args->admitted_rows != (1u << 26) || !args->zicclsm) {
    return int(cudaErrorInvalidValue);
  }
  switch (id) {
    case 0: return probe_launch<Probe::Normal>(*args, stream, order, 0, 1, info);
    case 1: return probe_launch<Probe::Replay>(*args, stream, order, 0, 1, info);
    case 2: return probe_launch<Probe::Encode>(*args, stream, order, 0, 1, info);
    case 3: return probe_launch<Probe::Scratch>(*args, stream, order, 0, 1, info);
    case 4: return probe_launch<Probe::Warp>(*args, stream, order, 0, 1, info);
    case 5: return probe_launch<Probe::Rotate>(*args, stream, order, 0, 1, info);
    case 6: return probe_launch<Probe::NoBits>(*args, stream, order, 0, 1, info);
    case 7: return probe_launch<Probe::DummyBits>(*args, stream, order, 0, 1, info);
    case 8: return probe_launch<Probe::Vector>(*args, stream, order, 0, 1, info);
    case 9: return probe_launch<Probe::Normal>(*args, stream, order, 12288, 1, info);
    case 10: return probe_launch<Probe::Normal>(*args, stream, order, 24576, 1, info);
    case 11: return probe_launch<Probe::Normal>(*args, stream, order, 0, 2, info);
    case 12: return probe_launch<Probe::Normal>(*args, stream, order, 0, 4, info);
    case 13: return probe_launch<Probe::Normal>(*args, stream, order, 0, 8, info);
    case 14: {
      ExecArgs copy = *args;
      copy.digits_lo = nullptr;
      copy.digits_hi = nullptr;
      return probe_launch<Probe::Normal>(copy, stream, order, 0, 1, info);
    }
    case 15: return probe_launch<Probe::Quad>(*args, stream, order, 0, 1, info);
    case 16: return probe_launch<Probe::Quad>(*args, stream, order, 12288, 1, info);
    case 17: return probe_launch<Probe::Quad>(*args, stream, order, 0, 4, info);
    default: return int(cudaErrorInvalidValue);
  }
}
