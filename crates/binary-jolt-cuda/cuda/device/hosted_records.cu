// The standalone hosted record rounds of `src/device/schedule/hosted_records.rs`.
//
// `meta` is the lowered image's `u32` metadata (`hosted_records/lower.rs`): leaf
// levels (`HostedLevel`), each round's column views (`HostedView`), the product
// terms with their factor lists, each round's fold jobs (`HostedJob`), the
// endpoint columns or the indicator bank. All levels of a leaf use the same
// constant tail from the input table.
//
// Every challenge is a device read of the schedule's draw, so a round never
// waits on the host. A round message is `[c0, c2, ..., cd, c1]` of the batching
// coefficient times the member's round polynomial, with zeros past its width.

#include <type_traits>
#include "record_round.cuh"
#include "port_limits.cuh"
#include "ram/wire.cuh"

namespace bjg {
namespace hosted {

static __device__ unsigned g_hosted_round_counter = 0u;

constexpr uint32_t kNone = 0xffffffffu;
constexpr unsigned kMaxFactors = 4;
constexpr unsigned kMaxWidth = 16;
constexpr unsigned kMaxRounds = 32;
constexpr unsigned kGroup = 8;
constexpr unsigned kLevelWords = 4;
constexpr unsigned kViewWords = 4 + 2 * kMaxFactors;
constexpr unsigned kCachedCols = 64;
constexpr unsigned kBatchMaxJobs = 64;
static_assert(kMaxRounds == 32 && kMaxFactors == 4 && kViewWords == 12);
static_assert(kMaxWidth == 16 && kLevelWords == 4 && kGroup == 8);
// CUDA's `gridDim.y` limit. The fold and indicator kernels stride their grid
// rows over the jobs or groups, so a launch caps its rows here.
constexpr uint32_t kMaxGridRows = 65535;

inline unsigned grid_rows(uint32_t work) {
  return work == 0 ? 1u : (work < kMaxGridRows ? work : kMaxGridRows);
}

// The argument structs mirror `src/device/schedule/hosted_records.rs`.
#include "../keccak_gkr/records/ranked.cuh"

struct LinkArgs {
  const uint32_t* headers;
  const F128* packet;
  F128* inputs;
  uint32_t* fault;
  uint32_t live, rounds, columns, cycle_bits, dead_cycle;
};
static_assert(sizeof(LinkArgs) == 56);

// Row live is the one-field period. An empty partition has no header lease.
__global__ void keccak_columns_kernel(LinkArgs a, F128Mul mul) {
  const uint32_t domain = 1u << a.rounds;
  const uint32_t col = blockIdx.y;
  const uint32_t stride = gridDim.x * blockDim.x;
  const uint32_t start = blockIdx.x * blockDim.x + threadIdx.x;
  if (col == 0u) {
    for (uint32_t g = start; g <= domain; g += stride) {
      F128 weight{1, 0};
      for (uint32_t j = 0; j < a.rounds; ++j) {
        const F128 bit = a.packet[j];
        weight = mul(weight, F128{bit.lo ^ (1u ^ ((g >> j) & 1u)), bit.hi});
      }
      a.inputs[g] = g == domain ? F128{0, 0} : weight;
    }
    return;
  }
  const F128 desc = a.packet[a.rounds + col - 1u];
  const uint32_t flag = uint32_t(desc.lo);
  F128* out = a.inputs + domain + 1u + (col - 1u) * (a.live + 1u);
  for (uint32_t g = start; g <= a.live; g += stride) {
    const uint32_t header = g < a.live ? a.headers[4ull * g] : 0u;
    const uint32_t cycle = g < a.live ? ranked::cycle(header) : a.dead_cycle;
    const uint32_t flavour = ranked::flavour(header);
    if (flavour >= 2u || uint64_t(cycle) >= (1ull << a.cycle_bits)) {
      atomicOr(a.fault, 1u);
      out[g] = {0, 0};
    } else if (flag) {
      out[g] = {uint64_t(g < a.live && flag == flavour + 1u), 0};
    } else {
      uint32_t at = uint32_t(desc.lo >> 32);
      F128 value = a.packet[at++];
      while (at < desc.hi) {
        const uint64_t chunk = a.packet[at++].lo;
        const uint32_t mask = uint32_t(chunk >> 32);
        value = f128_add(value, a.packet[at + ((cycle >> uint32_t(chunk)) & mask)]);
        at += mask + 1u;
      }
      out[g] = value;
    }
  }
}

struct HostedFoldArgs {
  const F128* inputs;
  const uint32_t* meta;
  F128* levels;
  const F128* challenge;
  uint32_t jobs_at, jobs, widest, level_at;
};

struct HostedRoundArgs {
  const F128* inputs;
  const uint32_t* meta;
  F128* levels;
  F128* partials;
  const F128* coefficient;
  F128* out;
  const F128* challenge;
  uint64_t pairs;
  uint32_t level_at, view_at, terms_at, terms;
  uint32_t width, degree, blocks, num_cols;
  uint32_t fold_jobs_at, fold_jobs, fold_widest, reserved;
};

struct HostedEndpointArgs {
  const F128* inputs;
  const uint32_t* meta;
  F128* levels;
  F128* out;
  const F128* challenge;
  uint32_t level_at, view_at, columns_at, len;
  uint32_t fold_jobs_at, fold_jobs;
};

struct HostedIndicatorArgs {
  const uint32_t* meta;
  F128* partials;
  const F128* point[kMaxRounds];
  uint64_t records;
  uint32_t bank_at, words, count, rounds, blocks, groups;
};

struct HostedCollectArgs {
  const F128* partials;
  F128* out;
  uint32_t blocks, first, len, reserved;
};

struct BatchPrepJob {
  const F128* coefficient;
  F128* base;
  F128* weight;
  uint64_t claim[2];
  uint32_t kind;
  uint32_t prev_degree;
};

struct BatchPrepArgs {
  const F128* previous;
  uint32_t count;
  uint32_t reserved;
  BatchPrepJob jobs[kBatchMaxJobs];
};

struct BatchAddArgs {
  F128* out;
  const F128* sources[kBatchMaxJobs];
  uint8_t source_degrees[kBatchMaxJobs];
  uint32_t degree;
  uint32_t count;
  uint32_t overwrite;
  uint32_t reserved;
};

static_assert(sizeof(HostedFoldArgs) == 48);
static_assert(sizeof(HostedRoundArgs) == 112);
static_assert(sizeof(HostedEndpointArgs) == 64);
static_assert(sizeof(HostedIndicatorArgs) == 35 * 8 + 24);
static_assert(sizeof(HostedCollectArgs) == 32);
static_assert(sizeof(BatchPrepJob) == 48);
static_assert(sizeof(BatchPrepArgs) == 16 + kBatchMaxJobs * 48);
static_assert(sizeof(BatchAddArgs) == 8 + kBatchMaxJobs * 8 + kBatchMaxJobs + 16);

// The tables a level read needs.
struct Image {
  const F128* inputs;
  const uint32_t* meta;
  const F128* levels;
  uint32_t level_at;
};

// Each level holds the store, prefix offset, prefix length and input tail offset.
__device__ __forceinline__ F128 level_at(const Image& image, uint32_t level, uint64_t row) {
  const uint32_t* w = image.meta + image.level_at + kLevelWords * level;
  const F128* base = w[0] == 0 ? image.inputs : image.levels;
  return row < w[2] ? base[w[1] + row] : image.inputs[w[3]];
}

// The column-local index of pair coordinate `x`: the bits at the view's
// varying positions, contiguous (`shift | count << 16`) or gathered.
__device__ __forceinline__ uint64_t gather(const uint32_t* view, uint64_t x) {
  if (view[2] != kNone) {
    const uint32_t shift = view[2] & 0xffff, count = view[2] >> 16;
    return (x >> shift) & ((uint64_t(1) << count) - 1);
  }
  uint64_t mask = uint64_t(view[0]) | uint64_t(view[1]) << 32, local = 0;
  for (unsigned k = 0; mask != 0; ++k, mask &= mask - 1) local |= ((x >> (__ffsll(mask) - 1)) & 1) << k;
  return local;
}

// The column of `view` at pair coordinate `x`: the product of its tensor factors,
// each `[level, low | bits << 16]` reading its own bits of the local index.
__device__ __forceinline__ F128 column_at(const Image& image, const uint32_t* view, uint64_t x,
                                          F128Mul mul) {
  const uint64_t local = gather(view, x);
  F128 value{1, 0};
  for (uint32_t k = 0; k < view[3] && k < kMaxFactors; ++k) {
    const uint32_t shape = view[5 + 2 * k];
    const uint64_t row = (local >> (shape & 0xffff)) & ((uint64_t(1) << (shape >> 16)) - 1);
    const F128 factor = level_at(image, view[4 + 2 * k], row);
    value = k == 0 ? factor : mul(value, factor);
  }
  return value;
}

__device__ __forceinline__ F128 fold_pair(F128 low, F128 high, F128 r, F128Mul mul) {
  return f128_add(low, mul(r, f128_add(low, high)));
}

__device__ __forceinline__ void fold_job(const Image& image, F128* levels, const uint32_t* job,
                                         uint64_t start, uint64_t stride, F128 r, F128Mul mul) {
  const uint32_t* dst = image.meta + image.level_at + kLevelWords * job[1];
  for (uint64_t i = start; i < dst[2]; i += stride) {
    levels[dst[1] + i] =
        fold_pair(level_at(image, job[0], 2 * i), level_at(image, job[0], 2 * i + 1), r, mul);
  }
}

__global__ void fold_kernel(HostedFoldArgs a, F128Mul mul) {
  const Image image{a.inputs, a.meta, a.levels, a.level_at};
  for (uint32_t j = blockIdx.y; j < a.jobs; j += gridDim.y) {
    fold_job(image, a.levels, a.meta + a.jobs_at + 2ull * j, global_thread(), grid_stride(),
             *a.challenge, mul);
  }
}

__device__ __forceinline__ void run_fold_jobs_block(const F128* inputs, const uint32_t* meta,
                                                    F128* levels, const F128* challenge,
                                                    uint32_t level_offset, uint32_t jobs_at,
                                                    uint32_t jobs, F128Mul mul) {
  const Image image{inputs, meta, levels, level_offset};
  for (uint32_t j = 0u; j < jobs; ++j) {
    fold_job(image, levels, meta + jobs_at + 2ull * j, threadIdx.x, blockDim.x, *challenge, mul);
  }
}

// One warp owns a pair. Independent terms share the same column lines,
// with a group of W lanes evaluating one term at all its samples.
template <unsigned W>
__global__ void __launch_bounds__(kBlockThreads, 2) round_kernel(HostedRoundArgs a, F128Mul mul) {
  __shared__ RecordLine lines[kWarps][kCachedCols];
  if (a.fold_jobs != 0u) {
    run_fold_jobs_block(a.inputs, a.meta, a.levels, a.challenge, a.level_at, a.fold_jobs_at,
                        a.fold_jobs, mul);
    __syncthreads();
  }

  const Image image{a.inputs, a.meta, a.levels, a.level_at};
  const uint32_t* views = a.meta + a.view_at;
  const uint32_t cached = a.num_cols < kCachedCols ? a.num_cols : kCachedCols;
  const unsigned tid = threadIdx.x;

  const unsigned lane = tid & 31u, warp = tid >> 5;
  const unsigned x = lane % W;
  F128 value{0, 0};
  for (uint64_t i = global_thread() / 32; i < a.pairs; i += grid_stride() / 32) {
    const auto line = [&](unsigned c) {
      const uint32_t* view = views + kViewWords * c;
      const F128 lo = column_at(image, view, 2 * i, mul);
      const F128 slope = (view[0] & 1u) == 0u
                             ? F128{0, 0}
                             : f128_add(lo, column_at(image, view, 2 * i + 1, mul));
      return RecordLine{lo, slope};
    };
    for (unsigned c = lane; c < cached; c += 32) lines[warp][c] = line(c);
    __syncwarp();

    if (x < a.width) {
      for (unsigned t = lane / W; t < a.terms; t += 32 / W) {
        const uint32_t* term = a.meta + a.terms_at + 4 * t;
        F128 product = a.inputs[term[0]];
        for (unsigned f = 0; f < term[2] && (product.lo | product.hi) != 0; ++f) {
          const unsigned c = a.meta[term[1] + f];
          const RecordLine factor = c < kCachedCols ? lines[warp][c] : line(c);
          product = mul(product, factor.at(x));
        }
        value = f128_add(value, product);
      }
    }
    __syncwarp();
  }

  if (!record_grid_sum<W>(value, a.width, Scratch{a.partials, &g_hosted_round_counter})) return;
  const F128 coeff = bjc::bigint_ports::interpolate_lane(value, tid, a.width, mul);
  for (uint32_t k = tid; k <= a.degree; k += 32u) {
    const unsigned dst = k == 0 ? 0 : (k == 1 ? a.degree : k - 1);
    a.out[dst] = k < a.width ? mul(coeff, *a.coefficient) : F128{0, 0};
  }
}

// Optionally folds the final round's 1-element jobs, then writes endpoint columns at row 0.
__global__ void __launch_bounds__(kBlockThreads, 2)
    endpoint_kernel(HostedEndpointArgs a, F128Mul mul) {
  if (a.fold_jobs != 0u) {
    run_fold_jobs_block(a.inputs, a.meta, a.levels, a.challenge, a.level_at, a.fold_jobs_at,
                        a.fold_jobs, mul);
    __syncthreads();
  }
  const Image image{a.inputs, a.meta, a.levels, a.level_at};
  for (uint32_t i = threadIdx.x; i < a.len; i += blockDim.x) {
    const uint32_t* view = a.meta + a.view_at + kViewWords * a.meta[a.columns_at + i];
    a.out[i] = column_at(image, view, 0, mul);
  }
}

__global__ void __launch_bounds__(64, 2)
    batch_prep_round_kernel(const __grid_constant__ BatchPrepArgs a, F128Mul mul) {
  const uint32_t t = threadIdx.x;
  if (t >= a.count) return;
  const BatchPrepJob& job = a.jobs[t];
  if (job.kind <= 1u) {
    F128 weight = *job.coefficient;
    if (a.previous != nullptr) weight = wire::pad(mul, weight, *a.previous);
    *job.weight = weight;
    if (job.kind == 0u) {
      const F128 idle = mul(weight, F128{job.claim[0], job.claim[1]});
      job.base[0] = idle;
      job.base[1] = idle;
    }
  } else {
    const F128 bound = wire::bind(mul, job.base, job.prev_degree, *a.previous);
    job.base[0] = bound;
    job.base[1] = bound;
  }
}

__global__ void __launch_bounds__(kBlockThreads, 2)
    batch_add_round_kernel(const __grid_constant__ BatchAddArgs a) {
  const uint32_t k = threadIdx.x;
  if (k > a.degree) return;
  F128 acc = a.overwrite != 0u ? F128{0, 0} : a.out[k];
  for (uint32_t m = 0u; m < a.count; ++m) {
    const uint32_t sd = a.source_degrees[m];
    if (k == a.degree) {
      acc = f128_add(acc, a.sources[m][sd]);
    } else if (k < sd) {
      acc = f128_add(acc, a.sources[m][k]);
    }
  }
  a.out[k] = acc;
}

// Each group sums `eq(point, r)` over the records whose bank bits set each of
// its eight indicators, one partial per block and indicator. Grid rows stride
// over the groups; the loop is uniform per block, so every thread reaches each
// group's block reduction.
__global__ void __launch_bounds__(kBlockThreads) indicator_kernel(HostedIndicatorArgs a, F128Mul mul) {
  __shared__ F128 point[kMaxRounds];
#pragma unroll
  for (unsigned k = 0; k < kMaxRounds; ++k)
    if (threadIdx.x == k && k < a.rounds) point[k] = *a.point[k];
  __syncthreads();
  const uint64_t* bank = reinterpret_cast<const uint64_t*>(a.meta + a.bank_at);
  for (uint32_t group = blockIdx.y; group < a.groups; group += gridDim.y) {
    F128 acc[kGroup];
#pragma unroll
    for (unsigned k = 0; k < kGroup; ++k) acc[k] = {0, 0};
    for (uint64_t r = global_thread(); r < a.records; r += grid_stride()) {
      const uint64_t word = bank[r * a.words + group / kGroup];
      const unsigned bits = unsigned(word >> (kGroup * (group % kGroup))) & 0xff;
      if (bits == 0) continue;
      F128 weight{1, 0};
      for (uint32_t k = 0; k < a.rounds; ++k) {
        const F128 x = point[k];
        weight = mul(weight, (r >> k) & 1 ? x : F128{x.lo ^ 1, x.hi});
      }
#pragma unroll
      for (unsigned k = 0; k < kGroup; ++k)
        if ((bits >> k) & 1 && uint64_t(group) * kGroup + k < a.count) acc[k] = f128_add(acc[k], weight);
    }
    block_reduce<kGroup>(acc);
    if (threadIdx.x == 0) {
#pragma unroll
      for (unsigned k = 0; k < kGroup; ++k)
        a.partials[(uint64_t(group) * a.blocks + blockIdx.x) * kGroup + k] = acc[k];
    }
  }
}

// One block: indicator `first + i` sums its group's block partials into `out[i]`.
__global__ void collect_kernel(HostedCollectArgs a) {
  for (uint32_t i = threadIdx.x; i < a.len; i += blockDim.x) {
    const uint64_t c = uint64_t(a.first) + i, group = c / kGroup;
    F128 s{0, 0};
    for (uint32_t b = 0; b < a.blocks; ++b)
      s = f128_add(s, a.partials[(uint64_t(group) * a.blocks + b) * kGroup + c % kGroup]);
    a.out[i] = s;
  }
}

// Checked stride-32 port reply reduction (256 threads/block, paired with
// `cuda/device/hosted_records/compact_ports.cu`). The 16-wide generic path above is unchanged.
constexpr unsigned kPortStride = bjc::compact_ports::kCompactPortStride;
constexpr unsigned kPortLanes = kBlockThreads / kPortStride;

static_assert(kBlockThreads == 256);
static_assert(kPortLanes == 8);

struct HostedPortReplyArgs {
  const F128* partials;
  const F128* coefficient;
  F128* out;
  F128* claim_poly;
  const F128* prev_challenge;
  uint32_t blocks, width, degree, prev_width;
};

static_assert(sizeof(HostedPortReplyArgs) == 56);

struct PortReplies {
  HostedPortReplyArgs jobs[bjc::compact_ports::kCompactMaxFusedMembers];
};

__global__ void __launch_bounds__(kBlockThreads, 2)
    port_reply_kernel(const __grid_constant__ PortReplies batch, F128Mul mul) {
  const auto& a = batch.jobs[blockIdx.x];
  __shared__ F128 sums[kPortLanes][kPortStride];
  __shared__ F128 claim;
  const unsigned k = threadIdx.x % kPortStride;
  const unsigned lane = threadIdx.x / kPortStride;
  const bool skip = a.width >= 2;
  F128 s{0, 0};
  if (k < a.width - unsigned(skip)) {
    for (uint32_t b = lane; b < a.blocks; b += kPortLanes)
      s = f128_add(s, a.partials[uint64_t(b) * kPortStride + k]);
  }
  sums[lane][k] = s;
  if (skip && threadIdx.x == 0) {
    F128 value = a.claim_poly[0];
    if (a.prev_challenge != nullptr) {
      const F128 r = *a.prev_challenge;
      value = a.claim_poly[a.prev_width - 1];
      for (uint32_t idx = a.prev_width - 1; idx > 0; --idx)
        value = f128_add(mul(value, r), a.claim_poly[idx - 1]);
    }
    claim = value;
  }
  __syncthreads();
  if (lane != 0) return;
  const unsigned sample = skip && k > 0 ? k - 1 : k;
  F128 value{0, 0};
#pragma unroll
  for (unsigned l = 0; l < kPortLanes; ++l) value = f128_add(value, sums[l][sample]);
  if (skip && k == 1) value = f128_add(claim, value);
  const F128 coeff = bjc::bigint_ports::interpolate_lane(value, k, a.width, mul);
  if (k <= a.degree) {
    const F128 unscaled = k < a.width ? coeff : F128{0, 0};
    // A constant round also sets the claim for its successor.
    a.claim_poly[k] = unscaled;
    // Wire order is [c0, c2..cd, c1].
    const unsigned dst = k == 0 ? 0 : (k == 1 ? a.degree : k - 1);
    a.out[dst] = mul(unscaled, *a.coefficient);
  }
}

}  // namespace hosted
}  // namespace bjg

using namespace bjg;
using namespace bjg::hosted;

extern "C" int bjg_hosted_keccak_columns(const LinkArgs* a, void* stream) {
  if (!a || !a->packet || !a->inputs || !a->fault || (a->live && !a->headers) ||
      a->rounds > 30u || a->live > (1u << a->rounds) || a->cycle_bits > 32u ||
      !a->columns || a->columns >= kMaxGridRows) return cudaErrorInvalidValue;
  const dim3 grid(grid_for((1u << a->rounds) + 1u), a->columns + 1u);
  keccak_columns_kernel<<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_fold(const HostedFoldArgs* a, void* stream) {
  const dim3 grid(grid_for(a->widest), grid_rows(a->jobs));
  fold_kernel<<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_round(const HostedRoundArgs* a, void* stream) {
  if (a == nullptr || a->width == 0u || a->width > kMaxWidth || a->blocks == 0u ||
      a->out == nullptr || a->coefficient == nullptr ||
      (a->fold_jobs != 0u && (a->blocks != 1u || a->challenge == nullptr))) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = cudaStream_t(stream);
  if (a->width <= 4) {
    round_kernel<4><<<a->blocks, kBlockThreads, 0, s>>>(*a, multiplier());
  } else if (a->width <= 8) {
    round_kernel<8><<<a->blocks, kBlockThreads, 0, s>>>(*a, multiplier());
  } else {
    round_kernel<16><<<a->blocks, kBlockThreads, 0, s>>>(*a, multiplier());
  }
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_endpoint(const HostedEndpointArgs* a, void* stream) {
  if (a == nullptr || (a->fold_jobs != 0u && a->challenge == nullptr)) {
    return cudaErrorInvalidValue;
  }
  endpoint_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_batch_prep_round(const BatchPrepArgs* a, void* stream) {
  if (a == nullptr || a->count > kBatchMaxJobs) return cudaErrorInvalidValue;
  if (a->count == 0u) return cudaSuccess;
  batch_prep_round_kernel<<<1, 64, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_batch_add_round(const BatchAddArgs* a, void* stream) {
  if (a == nullptr || a->count > kBatchMaxJobs || a->degree >= kBlockThreads || a->out == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (a->count == 0u) return cudaSuccess;
  batch_add_round_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_indicators(const HostedIndicatorArgs* a, void* stream) {
  const dim3 grid(a->blocks, grid_rows(a->groups));
  indicator_kernel<<<grid, kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_hosted_records_collect(const HostedCollectArgs* a, void* stream) {
  collect_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int bjg_hosted_ports_reply(const HostedPortReplyArgs* jobs, unsigned count, void* stream) {
  if (!jobs || count == 0 || count > bjc::compact_ports::kCompactMaxFusedMembers)
    return cudaErrorInvalidValue;
  PortReplies batch{};
  for (unsigned i = 0; i < count; ++i) {
    const auto& a = jobs[i];
    if (!a.width || a.width > kPortStride || a.degree >= kPortStride ||
        a.width > a.degree + 1 || !a.blocks || !a.partials || !a.coefficient || !a.out ||
        !a.claim_poly || a.prev_width > kPortStride ||
        (a.prev_challenge != nullptr) != (a.prev_width != 0))
      return cudaErrorInvalidValue;
    batch.jobs[i] = a;
  }
  port_reply_kernel<<<count, kBlockThreads, 0, cudaStream_t(stream)>>>(batch, multiplier());
  return cudaGetLastError();
}
