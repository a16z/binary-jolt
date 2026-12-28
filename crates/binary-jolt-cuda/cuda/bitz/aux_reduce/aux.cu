#include "aux.cuh"
#include "reduce.cuh"

using namespace bjc_aux;

__global__ void binary_jolt_aux_project(Args a) {
  const U tasks = a.projection.rows / ByteBits * a.tiles;
  for (U task = blockIdx.x; task < tasks; task += gridDim.x) {
    F128 sums[ByteBits]{};
    project_byte(a, task, threadIdx.x, Threads, sums);
    bjc::block_reduce(sums, fields(a.p[5]) + ByteBits * task);
    __syncthreads();
  }
}

template <Op OpCode>
__global__ void binary_jolt_aux_write(Args a) {
  for (U i = U(blockIdx.x) * Threads + threadIdx.x; i < a.count; i += U(gridDim.x) * Threads) {
    if constexpr (OpCode == Assemble) assemble(a, i);
    if constexpr (OpCode == Partials) fields(a.p[6])[i] = projected(a, i);
    if constexpr (OpCode == CompactWeights) compact_weight(a, i);
    if constexpr (OpCode == Expand) expand(a, i);
  }
}

template <bool Bind>
__global__ void binary_jolt_aux_round(Args a) {
  F128 sums[2]{};
  const FoldLayout layout(a);
  for (U i = U(blockIdx.x) * Threads + threadIdx.x; i < a.count; i += a.tiles * Threads) {
    if constexpr (Bind) {
      const auto fold = fold_pairs(a, layout, i);
      if (!a.depth) {
        const unsigned mask = a.count >= WarpLanes ? ~0u : (1u << a.count) - 1;
        __syncwarp(mask);
      }
      store_fold(a, layout.target, i, fold);
      evaluate(fold.low, fold.high, sums);
    } else {
      const auto* row = entries(a.p[4]) + 2 * i;
      evaluate(row[0], row[1], sums);
    }
  }
  auto* destination = a.tiles == 1 ? fields(a.p[6]) : fields(a.p[5]) + 2 * blockIdx.x;
  bjc::block_reduce(sums, destination);
}

__global__ void binary_jolt_aux_reduce(Args a) {
  F128 sums[2]{};
  sum_tiles(a, threadIdx.x, Threads, sums);
  bjc::block_reduce(sums, fields(a.p[6]));
}

extern "C" int binary_jolt_launch_bitz_aux_reduce(cudaStream_t stream, const Args* request) {
  const auto a = *request;
  if (!valid_challenge_source(a)) return int(cudaErrorInvalidValue);
  const auto blocks = [](U items) { return unsigned(items < 4096 ? items : 4096); };
  const unsigned writes = blocks((a.count + Threads - 1) / Threads);
  switch (a.operation) {
    case Project:
      if (!is_power_of_two(a.projection.low)) return int(cudaErrorInvalidValue);
      binary_jolt_aux_project<<<blocks(a.projection.rows / ByteBits * a.tiles), Threads, 0, stream>>>(a);
      break;
    case Assemble: binary_jolt_aux_write<Assemble><<<writes, Threads, 0, stream>>>(a); break;
    case Partials: binary_jolt_aux_write<Partials><<<writes, Threads, 0, stream>>>(a); break;
    case CompactWeights: binary_jolt_aux_write<CompactWeights><<<writes, Threads, 0, stream>>>(a); break;
    case Expand: binary_jolt_aux_write<Expand><<<writes, Threads, 0, stream>>>(a); break;
    case Round: binary_jolt_aux_round<false><<<unsigned(a.tiles), Threads, 0, stream>>>(a); break;
    case BindRound: binary_jolt_aux_round<true><<<unsigned(a.tiles), Threads, 0, stream>>>(a); break;
    case Reduce: binary_jolt_aux_reduce<<<1, Threads, 0, stream>>>(a); break;
  }
  return int(cudaGetLastError());
}

__global__ void binary_jolt_aux_lift(const __grid_constant__ LiftArgs a) {
  __shared__ F128 weights[ByteBits];
  if (threadIdx.x < ByteBits) weights[threadIdx.x] = equality(a.point, 7, blockIdx.x * ByteBits + threadIdx.x);
  __syncthreads();
  F128 subset{};
  for (U i = 0; i < ByteBits; ++i)
    if ((threadIdx.x >> i) & 1) subset = f128_add(subset, weights[i]);
  fields(a.output)[blockIdx.x * 256 + threadIdx.x] = subset;
}

extern "C" int binary_jolt_launch_bitz_aux_lift(cudaStream_t stream, const LiftArgs* args) {
  binary_jolt_aux_lift<<<SymbolBytes, 256, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

__global__ void binary_jolt_aux_weights(const __grid_constant__ WeightArgs a) {
  produce_weights(a, U(blockIdx.x) * Threads + threadIdx.x, U(gridDim.x) * Threads);
}

extern "C" int binary_jolt_launch_bitz_aux_weights(cudaStream_t stream, const WeightArgs* args) {
  if (args->width ? !is_power_of_two(args->width) : args->prefix != 0)
    return int(cudaErrorInvalidValue);
  const U eq = (U(1) << args->low_log) + (U(1) << args->high_log);
  const U rows = args->width << args->prefix;
  const U blocks = ((eq > rows ? eq : rows) + Threads - 1) / Threads;
  binary_jolt_aux_weights<<<unsigned(blocks < 4096 ? blocks : 4096), Threads, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
