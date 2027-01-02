// CUDA device kernels for resident Xbigint bridge, committed indicators, and Bytecode sumcheck.

#include "record_round.cuh"

namespace bjg {
namespace bigint_ports {

using ArgsProjInd = bjc::bigint_ports::BigintProjectIndicatorArgs;
using ArgsRound = bjc::bigint_ports::BigintSumcheckRoundArgs;
using ArgsOutputs = bjc::bigint_ports::BigintSumcheckOutputsArgs;

__device__ __forceinline__ F128 to_aligned(bjc::F128 v) { return F128{v.lo, v.hi}; }
__device__ __forceinline__ bjc::F128 to_wire(F128 v) { return bjc::F128{v.lo, v.hi}; }

static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit atomicXor limb");
static_assert(bjg::kBlockThreads >= bjc::bigint_ports::kPrefixBitSumsLen,
              "prefix_bit_sums block must cover all output word bits");

__device__ __forceinline__ void atomic_xor_f128(bjc::F128* dst, bjc::F128 v) {
  if (v.lo != 0ull) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo),
              static_cast<unsigned long long>(v.lo));
  }
  if (v.hi != 0ull) {
    atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi),
              static_cast<unsigned long long>(v.hi));
  }
}

__device__ __forceinline__ bool device_faulted(uint32_t* fault) {
  return fault != nullptr && atomicAdd(fault, 0u) != 0u;
}

__device__ __forceinline__ void device_latch(uint32_t* fault) {
  if (fault != nullptr) atomicOr(fault, 1u);
}

__global__ void project_indicator_kernel(ArgsProjInd a, uint64_t zero) {
  const uint32_t col = blockIdx.y;
  if (col >= a.read_len + 3u) return;
  const uint32_t* meta = a.read_cols;
  const uint32_t lo_bits = meta[0];
  if (lo_bits > 15u) return;
  const uint32_t eq_lo_len = 1u << lo_bits;
  const uint32_t lo_mask = eq_lo_len - 1u;
  const uint32_t live = a.reserved;
  const bjc::F128* f128_base = a.read_weights;
  bjc::F128* dst = a.dest + uint64_t(col) * a.records;
  if (col == 0u) {
    const bjc::F128* eq_hi = f128_base + eq_lo_len;
    for (uint64_t r = global_thread(); r < a.records; r += grid_stride()) {
      dst[r] = bjc::f128_mul(f128_base[r & lo_mask], eq_hi[r >> lo_bits], zero);
    }
  } else if (col <= a.read_len) {
    const uint32_t idx = col - 1u;
    const uint32_t off = meta[3u + 2u * idx];
    const uint32_t len = meta[4u + 2u * idx];
    const bjc::F128 c0 = f128_base[meta[1] + idx];
    const uint32_t* ids = meta + 3u + 2u * a.read_len + off;
    const bjc::F128* ws = f128_base + meta[2] + off;
    for (uint64_t r = global_thread(); r < a.records; r += grid_stride()) {
      bool bad = false;
      bjc::F128 acc = c0;
      for (uint32_t k = 0; k < len && !bad; ++k) {
        if (bjc::bigint_ports::read_committed_indicator(a.committed_words, a.committed_rows,
                                                        a.blocks, a.block_count,
                                                        static_cast<uint32_t>(r), ids[k], &bad)) {
          acc = bjc::f128_add(acc, ws[k]);
        }
      }
      dst[r] = bad ? bjc::F128{0, 0} : acc;
    }
  } else if (col == a.read_len + 1u) {
    for (uint64_t r = global_thread(); r < a.records; r += grid_stride()) {
      dst[r] = (r < live) ? bjc::F128{1, 0} : bjc::F128{0, 0};
    }
  } else {
    const bjc::F128* w_lo = f128_base + eq_lo_len + (a.records >> lo_bits);
    const bjc::F128* w_hi = w_lo + eq_lo_len;
    for (uint64_t r = global_thread(); r < a.records; r += grid_stride()) {
      dst[r] = (r < live)
                   ? bjc::f128_add(a.constant,
                                   bjc::f128_mul(w_lo[r & lo_mask], w_hi[r >> lo_bits], zero))
                   : bjc::F128{0, 0};
    }
  }
}

// The first degree + 1 lanes hold the digit product. The next four
// carry the cubic equality certificate through the same grid reduction.
__global__ void __launch_bounds__(kBlockThreads, 2) sumcheck_round_kernel(ArgsRound a,
                                                                         uint64_t zero) {
  static_assert(bjc::bigint_ports::kMaxSumcheckDegree + 5 <= 32);
  __shared__ RecordLine lines[kWarps][32];
  const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const unsigned width = a.degree + 1u;
  const unsigned x = (lane - width) & 3u;
  const F128Mul mul{zero};
  const bool bind = a.challenge != nullptr;
  const F128 challenge = bind ? to_aligned(*a.challenge) : F128{0, 0};
  F128 value{0, 0};
  for (uint64_t j = global_thread() / 32; j < a.pairs; j += grid_stride() / 32) {
    for (unsigned c = lane; c < a.num_cols; c += 32) {
      const auto* src = a.src + uint64_t(c) * a.src_stride + (bind ? 4 : 2) * j;
      F128 lo = to_aligned(src[0]), hi = to_aligned(src[1]);
      if (bind) {
        const F128 even = to_aligned(src[2]), odd = to_aligned(src[3]);
        lo = f128_add(lo, mul(f128_add(lo, hi), challenge));
        hi = f128_add(even, mul(f128_add(even, odd), challenge));
        auto* dst = a.dst + uint64_t(c) * a.dst_stride + 2 * j;
        dst[0] = to_wire(lo);
        dst[1] = to_wire(hi);
      }
      if (c < 32) lines[warp][c] = {lo, f128_add(lo, hi)};
    }
    __syncwarp();
    const auto sample = [&](unsigned c, unsigned point) {
      if (c < 32) return lines[warp][c].at(point);
      const auto* bank = bind ? a.dst : a.src;
      const auto* v = bank + uint64_t(c) * (bind ? a.dst_stride : a.src_stride) + 2 * j;
      const F128 lo = to_aligned(v[0]);
      return RecordLine{lo, f128_add(lo, to_aligned(v[1]))}.at(point);
    };

    // Four adjacent lanes evaluate a certificate term without its common
    // equality factor. The whole warp visits each remaining term together.
    F128 q{0, 0};
    for (unsigned base = 0; base < a.num_terms; base += 8) {
      const unsigned t = base + lane / 4;
      const bool live = t < a.num_terms;
      const auto& term = a.terms[live ? t : base];
      const unsigned n = term.num_factors;
      const bool cubic = n >= 1 && n <= 3 && term.factors[0] == 0;
      unsigned wide = __ballot_sync(0xffffffffu, live && !cubic &&
                                                    n <= bjc::bigint_ports::kMaxSumcheckFactors);
      if (live && cubic) {
        F128 p = to_aligned(term.coeff);
        for (unsigned f = 1; f < n; ++f) p = mul(p, sample(term.factors[f], x));
        q = f128_add(q, p);
      }
      for (wide &= 0x11111111u; wide != 0; wide &= wide - 1) {
        const auto& product = a.terms[base + (__ffs(wide) - 1) / 4];
        if (lane < width) {
          F128 p = to_aligned(product.coeff);
          for (unsigned f = 0; f < product.num_factors && (p.lo | p.hi) != 0; ++f)
            p = mul(p, sample(product.factors[f], lane));
          value = f128_add(value, p);
        }
      }
    }
#pragma unroll
    for (unsigned d = 16; d >= 4; d >>= 1) q = f128_add(q, shuffle_xor(q, d));
    if (lane >= width && lane < width + 4) value = f128_add(value, mul(q, sample(0, x)));
    __syncwarp();
  }

  if (!record_grid_sum<32>(value, width + 4, scratch_at(a.scratch, a.scratch_partials))) return;
  const F128 evaluation = tid < width ? value : F128{0, 0};
  const F128 certificate{__shfl_down_sync(0xffffffffu, value.lo, width),
                         __shfl_down_sync(0xffffffffu, value.hi, width)};
  F128 coeff = bjc::bigint_ports::interpolate_lane(evaluation, tid, a.degree + 1u, mul);
  const F128 extra = bjc::bigint_ports::interpolate_lane(certificate, tid, 4u, mul);
  if (tid < 4u) coeff = f128_add(coeff, extra);
  if (tid <= a.degree) {
    const unsigned dst = tid == 0 ? 0 : (tid == 1 ? a.degree : tid - 1);
    a.out[dst] = to_wire(mul(coeff, to_aligned(*a.coefficient)));
  }
}

__global__ void __launch_bounds__(kBlockThreads, 2)
    sumcheck_outputs_kernel(ArgsOutputs a, uint64_t zero) {
  const bjc::F128* bank = a.src;
  if (a.challenge != nullptr) {
    const bjc::F128 ch = *a.challenge;
    for (uint32_t c = threadIdx.x; c < a.num_cols; c += blockDim.x) {
      const bjc::F128 v0 = a.src[2ull * c];
      const bjc::F128 v1 = a.src[2ull * c + 1ull];
      a.dst[c] = bjc::f128_add(v0, bjc::f128_mul(bjc::f128_add(v0, v1), ch, zero));
    }
    __syncthreads();
    bank = a.dst;
  }
  for (uint32_t i = threadIdx.x; i < a.count; i += blockDim.x) {
    a.out[i] = bjc::bigint_ports::sumcheck_output_from_bank(a.certificate, a.certificate_len, bank,
                                                            a.count, i, zero);
  }
}

__global__ void payload_copy_kernel(bjc::bigint_ports::BigintPayloadCopyArgs a) {
  for (uint64_t idx = global_thread(); idx < a.len; idx += grid_stride()) {
    a.dst[idx] = a.src[idx];
  }
}

using ArgsPrefixBitSums = bjc::bigint_ports::BigintPrefixBitSumsArgs;

__global__ void prefix_bit_sums_kernel(const __grid_constant__ ArgsPrefixBitSums a) {
  const uint32_t job_idx = blockIdx.y;
  if (job_idx >= a.job_count) return;
  const bjc::bigint_ports::BigintPrefixBitSumsJob job = a.jobs[job_idx];
  const bool is_delta = (job.word_offset & bjc::bigint_ports::kPrefixBitSumsDeltaFlag) != 0u;
  const uint32_t offset = job.word_offset & ~bjc::bigint_ports::kPrefixBitSumsDeltaFlag;
  const uint64_t* words = is_delta ? a.delta_words : a.old_words;
  const uint32_t stride = is_delta ? a.delta_stride : a.old_stride;

  __shared__ unsigned long long smem_lo[bjc::bigint_ports::kPrefixBitSumsLen];
  __shared__ unsigned long long smem_hi[bjc::bigint_ports::kPrefixBitSumsLen];
  __shared__ bjc::F128 warp_w[bjg::kWarps][32];
  __shared__ unsigned block_bad;

  if (threadIdx.x == 0) {
    block_bad = 0u;
    if (device_faulted(a.fault)) {
      block_bad = 1u;
    } else if (a.live != 0u && (!words || !a.record_weights || offset >= stride)) {
      device_latch(a.fault);
      block_bad = 1u;
    }
  }
  if (threadIdx.x < bjc::bigint_ports::kPrefixBitSumsLen) {
    smem_lo[threadIdx.x] = 0ull;
    smem_hi[threadIdx.x] = 0ull;
  }
  __syncthreads();
  if (block_bad != 0u) return;

  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  bjc::F128 acc_lo{0, 0};
  bjc::F128 acc_hi{0, 0};
  const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t g_base = uint64_t(blockIdx.x) * blockDim.x + uint64_t(warp) * 32ull;
       g_base < a.live; g_base += step) {
    const uint64_t g = g_base + lane;
    uint64_t word = 0ull;
    bjc::F128 w{0, 0};
    if (g < a.live) {
      w = a.record_weights[g];
      if ((w.lo | w.hi) != 0ull) word = words[g * stride + offset];
    }
    const uint32_t active = __ballot_sync(0xffffffffu, word != 0ull);
    if (active == 0u) continue;
    warp_w[warp][lane] = w;
    __syncwarp();
    const uint32_t wlo = uint32_t(word);
    const uint32_t whi = uint32_t(word >> 32);
    if (!__any_sync(0xffffffffu, whi != 0u)) {
      for (uint32_t m = active; m != 0u; m &= m - 1u) {
        const unsigned j = unsigned(__ffs(m) - 1);
        const uint32_t b0 = __shfl_sync(0xffffffffu, wlo, j);
        if ((b0 >> lane) & 1u) acc_lo = bjc::f128_add(acc_lo, warp_w[warp][j]);
      }
    } else {
      for (uint32_t m = active; m != 0u; m &= m - 1u) {
        const unsigned j = unsigned(__ffs(m) - 1);
        const uint32_t b0 = __shfl_sync(0xffffffffu, wlo, j);
        const uint32_t b1 = __shfl_sync(0xffffffffu, whi, j);
        const bjc::F128 wj = warp_w[warp][j];
        if ((b0 >> lane) & 1u) acc_lo = bjc::f128_add(acc_lo, wj);
        if ((b1 >> lane) & 1u) acc_hi = bjc::f128_add(acc_hi, wj);
      }
    }
    __syncwarp();
  }
  if (acc_lo.lo != 0ull) atomicXor(&smem_lo[lane], static_cast<unsigned long long>(acc_lo.lo));
  if (acc_lo.hi != 0ull) atomicXor(&smem_hi[lane], static_cast<unsigned long long>(acc_lo.hi));
  if (acc_hi.lo != 0ull) atomicXor(&smem_lo[lane + 32u], static_cast<unsigned long long>(acc_hi.lo));
  if (acc_hi.hi != 0ull) atomicXor(&smem_hi[lane + 32u], static_cast<unsigned long long>(acc_hi.hi));
  __syncthreads();
  if (threadIdx.x < bjc::bigint_ports::kPrefixBitSumsLen) {
    const bjc::F128 sum{static_cast<uint64_t>(smem_lo[threadIdx.x]),
                        static_cast<uint64_t>(smem_hi[threadIdx.x])};
    bjc::F128* dst = a.out + job.out_offset;
    if (gridDim.x == 1u) {
      dst[threadIdx.x] = sum;
    } else {
      atomic_xor_f128(&dst[threadIdx.x], sum);
    }
  }
}

}  // namespace bigint_ports
}  // namespace bjg

extern "C" int bjg_bigint_project_indicator(
    const bjc::bigint_ports::BigintProjectIndicatorArgs* args, void* stream) {
  if (!args || !args->dest || !args->read_cols || !args->read_weights) {
    return int(cudaErrorInvalidValue);
  }
  if (args->records == 0) return int(cudaSuccess);
  const uint32_t num_cols = args->read_len + 3u;
  if (num_cols < 3u || num_cols > 65535u) return int(cudaErrorInvalidValue);
  const dim3 grid(bjg::grid_for(args->records), num_cols, 1u);
  bjg::bigint_ports::project_indicator_kernel<<<grid, bjg::kBlockThreads, 0,
                                                static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_sumcheck_round(const bjc::bigint_ports::BigintSumcheckRoundArgs* args,
                                         void* stream) {
  if (!args || !args->src || !args->coefficient || !args->out || !args->scratch) {
    return int(cudaErrorInvalidValue);
  }
  if (args->challenge != nullptr && !args->dst) return int(cudaErrorInvalidValue);
  if (args->degree == 0 || args->degree > bjc::bigint_ports::kMaxSumcheckDegree ||
      args->num_cols == 0u) {
    return int(cudaErrorInvalidValue);
  }
  if (args->num_terms != 0u && !args->terms) return int(cudaErrorInvalidValue);
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (args->pairs == 0u || (args->num_terms == 0u && args->challenge == nullptr)) {
    return int(cudaMemsetAsync(args->out, 0, size_t(args->degree + 1u) * sizeof(bjc::F128), s));
  }
  const unsigned slots = args->degree + 5u;
  if (args->scratch_partials < slots) return int(cudaErrorInvalidValue);
  const unsigned blocks = bjg::reduction_grid(32ull * args->pairs, args->scratch_partials, slots);
  bjg::bigint_ports::sumcheck_round_kernel<<<blocks, bjg::kBlockThreads, 0, s>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_sumcheck_outputs(const bjc::bigint_ports::BigintSumcheckOutputsArgs* args,
                                           void* stream) {
  if (!args || !args->src || !args->out || !args->certificate) return int(cudaErrorInvalidValue);
  if (args->challenge != nullptr && !args->dst) return int(cudaErrorInvalidValue);
  if (args->count == 0) return int(cudaSuccess);
  bjg::bigint_ports::sumcheck_outputs_kernel<<<1, bjg::kBlockThreads, 0,
                                               static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_scatter_payload(const bjc::bigint_ports::BigintPayloadCopyArgs* args,
                                          void* stream) {
  if (!args || !args->src || !args->dst) return int(cudaErrorInvalidValue);
  if (args->len == 0) return int(cudaSuccess);
  bjg::bigint_ports::payload_copy_kernel<<<bjg::grid_for(args->len), bjg::kBlockThreads, 0,
                                           static_cast<cudaStream_t>(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bjg_bigint_prefix_bit_sums(const bjc::bigint_ports::BigintPrefixBitSumsArgs* args,
                                          void* stream) {
  if (!args || !args->out) return int(cudaErrorInvalidValue);
  if (args->job_count > bjc::bigint_ports::kPrefixBitSumsMaxBatch) {
    return int(cudaErrorInvalidValue);
  }
  if (args->job_count == 0u || args->live == 0u) return int(cudaSuccess);
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  uint32_t blocks = bjg::grid_for(args->live);
  if (blocks > bjc::bigint_ports::kPrefixBitSumsMaxBlocks) {
    blocks = bjc::bigint_ports::kPrefixBitSumsMaxBlocks;
  }
  const dim3 grid(blocks, args->job_count, 1u);
  bjg::bigint_ports::prefix_bit_sums_kernel<<<grid, bjg::kBlockThreads, 0, s>>>(*args);
  return int(cudaGetLastError());
}
