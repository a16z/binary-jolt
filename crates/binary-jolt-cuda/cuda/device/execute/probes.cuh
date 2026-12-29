// Only the rental example calls this entry, after downloading its parity data.
#pragma once

namespace {

template <Probe P>
int probe_launch(const ExecArgs& args, cudaStream_t stream, unsigned grids, int* info) {
  if (info) {
    cudaFuncAttributes attr{};
    cudaError_t e = cudaFuncGetAttributes(&attr, bjg_exec_segments_kernel<P>);
    if (e != cudaSuccess) return int(e);
    info[0] = attr.numRegs;
    info[1] = static_cast<int>(attr.sharedSizeBytes);
    info[2] = static_cast<int>(attr.localSizeBytes);
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        info + 3, bjg_exec_segments_kernel<P>, kExecThreads, 0);
    if (e != cudaSuccess) return int(e);
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        info + 4, bjg_exec_segments_kernel<Probe::Normal>, kExecThreads, 0);
    if (e != cudaSuccess) return int(e);
  }
  return launch_batches<P>(args, stream, (1024u + grids - 1u) / grids);
}

}  // namespace

extern "C" int bjg_example_probe(const ExecArgs* args, cudaStream_t stream, uint32_t id,
                                  const uint32_t*, int* info) {
  if (args->segment_count != 65536 || args->admitted_rows != (1u << 26) || !args->zicclsm) {
    return int(cudaErrorInvalidValue);
  }
  constexpr unsigned grids[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16};
  if (id < 11) return probe_launch<Probe::Normal>(*args, stream, grids[id], info);
  ExecArgs a = *args;
  if (id == 11) a.digits_lo = a.digits_hi = nullptr;
  if (id == 12 || id == 13) a.selector_counts = nullptr;
  switch (id) {
    case 11:
    case 13: return probe_launch<Probe::Normal>(a, stream, 4, info);
    case 12:
    case 14: return probe_launch<Probe::NoSparse>(a, stream, 4, info);
    case 15: return probe_launch<Probe::Streaming>(a, stream, 4, info);
    case 16: return probe_launch<Probe::PackedIndex>(a, stream, 4, info);
    case 17: return probe_launch<Probe::PackedStreaming>(a, stream, 4, info);
    case 18: return probe_launch<Probe::Compact>(a, stream, 4, info);
    case 19: return probe_launch<Probe::CompactPacked>(a, stream, 4, info);
    case 20: return probe_launch<Probe::CompactPacked>(a, stream, 6, info);
    case 21: return probe_launch<Probe::CompactPacked>(a, stream, 8, info);
    case 22: return probe_launch<Probe::PackedIndex>(a, stream, 6, info);
    case 23: return probe_launch<Probe::PackedIndex>(a, stream, 8, info);
    default: return int(cudaErrorInvalidValue);
  }
}
