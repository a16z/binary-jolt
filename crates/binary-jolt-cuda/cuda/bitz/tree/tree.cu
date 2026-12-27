#include "tree.cuh"
#include "preload.cuh"
#include "reduce.cuh"

using namespace bjc_tree;

#include "folded_batch.cuh"

__global__ void forest_apply_selector_dev_kernel(bjc_tree::ForestWriter* w, unsigned* fault,
                                                 const bjc_tree::F128* selector) {
  if (*fault) return;
  const auto status = w->apply_shared_selector(selector[0], selector[1]);
  if (status) bjc_records::latch(fault, status);
}

extern "C" {
int binary_jolt_preload_bitz_tree() {
  return int(cudaSuccess);
}

int binary_jolt_bitz_forest_round_dev(cudaStream_t stream, void* workspace,
                                      unsigned* fault, const bjc_tree::BatchPlan* plan,
                                      uint64_t index, unsigned max_blocks, unsigned count,
                                      const void* rho_dev) {
  using namespace bjc_tree;
  if (!workspace || !fault || !plan || uint64_t(workspace) % alignof(ForestWriter) ||
      uint64_t(fault) % alignof(unsigned)) return int(cudaErrorInvalidValue);
  return launch_forest_round(stream, static_cast<ForestWriter*>(workspace), fault, *plan,
                             index, max_blocks, F128{}, count, static_cast<const F128*>(rho_dev));
}

int binary_jolt_bitz_forest_apply_selector_dev(cudaStream_t stream, void* workspace,
                                               unsigned* fault, const void* selector_dev) {
  using namespace bjc_tree;
  if (!workspace || !fault || !selector_dev || uint64_t(workspace) % alignof(ForestWriter) ||
      uint64_t(fault) % alignof(unsigned)) return int(cudaErrorInvalidValue);
  forest_apply_selector_dev_kernel<<<1, 1, 0, stream>>>(
      static_cast<ForestWriter*>(workspace), fault, static_cast<const F128*>(selector_dev));
  return int(cudaGetLastError());
}
}
