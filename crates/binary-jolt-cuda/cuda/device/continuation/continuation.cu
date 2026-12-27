#include "../launch.cuh"
#include "validate_pack.cuh"

namespace bjc_continuation {

__global__ void pack_advice_kernel(AdvicePackArgs a) {
  if (a.framed_bytes == nullptr || a.packed_rows == nullptr || a.byte_length == 0 ||
      a.padded_words < (1ull << kMinSnapshotExponent) ||
      (a.padded_words & (a.padded_words - 1)) != 0 ||
      ((a.byte_length + 7) / 8) > a.padded_words) {
    if (blockIdx.x == 0 && threadIdx.x == 0) latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  for (uint64_t i = bjg::global_thread(); i < a.padded_words; i += bjg::grid_stride()) {
    a.packed_rows[i] = pack_advice_word(a.framed_bytes, a.byte_length, i);
  }
}

}  // namespace bjc_continuation

extern "C" int bjg_c2_pack_advice(const bjc_continuation::AdvicePackArgs* args, void* stream) {
  if (args == nullptr) return cudaErrorInvalidValue;
  const bjc_continuation::AdvicePackArgs a = *args;
  const unsigned blocks = bjg::grid_for(a.padded_words == 0 ? 1 : a.padded_words);
  bjc_continuation::pack_advice_kernel<<<blocks, bjg::kBlockThreads, 0, cudaStream_t(stream)>>>(a);
  return cudaGetLastError();
}
