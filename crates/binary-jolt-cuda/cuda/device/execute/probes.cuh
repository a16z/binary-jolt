// Only the rental example calls this entry, after downloading its parity data.
#pragma once

namespace {

template <Probe P>
int probe_launch(const ExecArgs& args, cudaStream_t stream, unsigned limit, int* info) {
  if (info) {
    cudaFuncAttributes attr{};
    cudaError_t e = cudaFuncGetAttributes(&attr, bjg_exec_segments_kernel<P>);
    if (e != cudaSuccess) return int(e);
    info[0] = attr.numRegs;
    info[1] = static_cast<int>(attr.sharedSizeBytes);
    info[2] = static_cast<int>(attr.localSizeBytes);
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        info + 3, bjg_exec_segments_kernel<P>, threads<P>, 0);
    if (e != cudaSuccess) return int(e);
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        info + 4, bjg_exec_segments_kernel<Probe::Normal>, kExecThreads, 0);
    if (e != cudaSuccess) return int(e);
  }
  return launch_batches<P>(args, stream, limit);
}

}  // namespace

extern "C" int bjg_example_probe(const ExecArgs* args, cudaStream_t stream, uint32_t id,
                                  const uint32_t*, int* info) {
  if (args->segment_count != 65536 || args->admitted_rows != (1u << 26) || !args->zicclsm) {
    return int(cudaErrorInvalidValue);
  }
  ExecArgs a = *args;
  a.digits_lo = a.digits_hi = nullptr;
  switch (id) {
    case 0: return probe_launch<Probe::Normal>(a, stream, 1024, info);
    case 1: return probe_launch<Probe::Normal>(a, stream, 512, info);
    case 2: return probe_launch<Probe::Normal>(a, stream, 472, info);
    case 3: return probe_launch<Probe::Normal>(a, stream, 420, info);
    case 4: return probe_launch<Probe::Normal>(a, stream, 384, info);
    case 5: return probe_launch<Probe::Normal>(a, stream, 360, info);
    case 6: return probe_launch<Probe::Normal>(a, stream, 342, info);
    case 7: return probe_launch<Probe::Normal>(a, stream, 320, info);
    case 8: return probe_launch<Probe::Normal>(a, stream, 288, info);
    case 9: return probe_launch<Probe::Normal>(a, stream, 256, info);
    case 10: return probe_launch<Probe::Warp>(a, stream, 2048, info);
    case 11: return probe_launch<Probe::Warp>(a, stream, 1024, info);
    case 12: return probe_launch<Probe::Warp>(a, stream, 944, info);
    case 13: return probe_launch<Probe::Warp>(a, stream, 840, info);
    case 14: return probe_launch<Probe::Warp>(a, stream, 768, info);
    case 15: return probe_launch<Probe::Warp>(a, stream, 720, info);
    case 16: return probe_launch<Probe::Warp>(a, stream, 683, info);
    case 17: return probe_launch<Probe::Warp>(a, stream, 640, info);
    case 18: return probe_launch<Probe::Warp>(a, stream, 576, info);
    case 19: return probe_launch<Probe::Warp>(a, stream, 512, info);
    case 20: return probe_launch<Probe::Wide>(a, stream, 256, info);
    case 21: return probe_launch<Probe::Wide>(a, stream, 171, info);
    case 22: return probe_launch<Probe::Wide>(a, stream, 128, info);
    case 23: return probe_launch<Probe::Sheet>(a, stream, 512, info);
    case 24: return probe_launch<Probe::Sheet>(a, stream, 342, info);
    case 25: return probe_launch<Probe::Sheet>(a, stream, 256, info);
    case 26: return probe_launch<Probe::Early>(a, stream, 512, info);
    case 27: return probe_launch<Probe::Early>(a, stream, 342, info);
    case 28: return probe_launch<Probe::Early>(a, stream, 256, info);
    case 29: return probe_launch<Probe::Both>(a, stream, 512, info);
    case 30: return probe_launch<Probe::Both>(a, stream, 342, info);
    case 31: return probe_launch<Probe::Both>(a, stream, 256, info);
    case 32: return probe_launch<Probe::WarpEarly>(a, stream, 1024, info);
    case 33: return probe_launch<Probe::WarpEarly>(a, stream, 683, info);
    case 34: return probe_launch<Probe::WarpEarly>(a, stream, 512, info);
    case 35: return probe_launch<Probe::WarpBoth>(a, stream, 1024, info);
    case 36: return probe_launch<Probe::WarpBoth>(a, stream, 683, info);
    case 37: return probe_launch<Probe::WarpBoth>(a, stream, 512, info);
    case 38: return probe_launch<Probe::NoDigits>(a, stream, 342, info);
    default: return int(cudaErrorInvalidValue);
  }
}
