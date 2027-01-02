// The standalone `reduce.cycles` native producer: the batched round polynomial
// of `bytecode_read_cycle`, `ram_ra_product`, `bits_reduction` and
// `chunk_mirror`, and the 256 committed columns at the batch point `r_6`.
// `src/device/schedule/reduce_natives.rs` builds the arguments and the constant
// table.
//
// Each pair reads every factor as the linear form `v0 + X (v0 + v1)` and
// multiplies the forms straight into coefficients:
//   bits:     E3 A3 + E5 A5
//   bytecode: Wb prod_{bytecode c} C_c
//   RAM:      Wr prod_{RAM c} C_c
//   mirror:   E3 sum_c mu_c C_c F_c
// with the batching coefficients folded into A3, A5, Wb, Wr and mu at round 0.
// Bits projects both linear forms and the packed address sequences at R0.
// R0 and R3 group identical address sequences. R5 gathers the compact
// endpoints in original order while binding the preceding challenge.

#include "ram/wire.cuh"

namespace bjg {
namespace natives {

constexpr unsigned kMembers = 4;
constexpr unsigned kMaxRounds = 32;
constexpr unsigned kMirrorChunks = 26;
constexpr int kMaxDegree = 13;
constexpr int kCoefficients = kMaxDegree + 1;
// Three low sums stay in registers so even a wide round fits in 48 KiB.
constexpr int kLow = 3;
constexpr unsigned kChunkTable = 64;
constexpr unsigned kNibbles = 64;
constexpr unsigned kNibbleTable = kNibbles * 16;
constexpr unsigned kLeading = 2;
constexpr unsigned kDecodedRounds = 4;
constexpr unsigned kAnalyticRounds = 12;
constexpr unsigned kColumnsPerSheet = 256;
// Scratch offsets in fields, as in `reduce_natives.rs`.
constexpr uint64_t kCounter = kMaxBlocks * kCoefficients;
constexpr uint64_t kScaled = kCounter + 1;
constexpr uint64_t kScaledMu = 0;
constexpr uint64_t kScaledFolds = kMirrorChunks;
constexpr uint64_t kScaledRam = kScaledFolds + 5;
constexpr uint64_t kScaledNibbles = kScaledRam + 2;
constexpr uint64_t kScaledFields = kScaledNibbles + 2 * kNibbleTable;
constexpr uint64_t kDecode = kScaled + kScaledFields;
constexpr unsigned kMaxChunkDecodeFields = 2 * (kColumnsPerSheet + kMirrorChunks);
constexpr unsigned kMaxDecodeSlots = 1u << (kDecodedRounds - 1);
constexpr uint64_t kChunkDecode = kDecode;
constexpr uint64_t kSource = kChunkDecode + uint64_t(kMaxDecodeSlots) * kMaxChunkDecodeFields;
constexpr uint64_t kColumns = kSource + 14;
constexpr uint64_t kPoint = kColumns + kColumnsPerSheet;

static_assert(kBlockThreads == kColumnsPerSheet, "one column per thread in the column reduction");

// `Offsets` in `reduce_natives.rs`.
struct Offsets {
  uint32_t eq[3];
  uint32_t mu, folds, ram;
  uint32_t nibbles[2];
  uint32_t chunks;
};

// `NativesArgs` in `reduce_natives.rs`; the field order and types must match it.
struct Args {
  const uint64_t* rows;
  const F128* consts;
  F128* scratch;
  F128* src;
  F128* dst;
  F128* out;
  const F128* betas[kMembers];
  const F128* draws[kMaxRounds];
  uint64_t pairs, src_stride, dst_stride;
  uint32_t log_t, round, degree, blocks, decoded, write, first, len;
  uint32_t bytecode, ram, chunks, certified, lo_bits;
  Offsets offsets;
  uint16_t starts[kMirrorChunks];
  uint8_t widths[kMirrorChunks];
  uint8_t pad[2];
};
static_assert(sizeof(Offsets) == 36, "Offsets layout");
static_assert(sizeof(Args) == 528, "NativesArgs layout");

__device__ __forceinline__ F128 zero() { return F128{0, 0}; }

__device__ __forceinline__ bool nonzero(F128 v) { return (v.lo | v.hi) != 0; }

__device__ __forceinline__ F128 one_plus(F128 x) { return F128{x.lo ^ 1, x.hi}; }

__device__ __forceinline__ F128 eq_factor(F128 coordinate, uint64_t bit) {
  return bit ? coordinate : one_plus(coordinate);
}

__device__ __forceinline__ bool certified(const Args& a, unsigned c) {
  return (a.certified & (1u << c)) != 0;
}

__device__ __forceinline__ unsigned mirror_index(const Args& a, unsigned c) {
  return __popc(a.certified & ((1u << c) - 1));
}

__device__ __forceinline__ unsigned chunk_tables(const Args& a) {
  return a.chunks + __popc(a.certified);
}

#include "reduce/reduce_natives_equality.cuh"

struct Source {
  uint32_t nibble_words[2];
  uint16_t nibble_mask[2][16];
  uint16_t chunk[kMirrorChunks + 1];
};
static_assert(sizeof(Source) <= (kColumns - kSource) * sizeof(F128), "source metadata");

__device__ __forceinline__ const Source& source(const Args& a) {
  return *reinterpret_cast<const Source*>(a.scratch + kSource);
}

__device__ void setup_source(const Args& a) {
  auto& s = *reinterpret_cast<Source*>(a.scratch + kSource);
  for (unsigned leg = 0; leg < 2; ++leg) {
    unsigned words = 0;
    const F128* table = a.consts + a.offsets.nibbles[leg];
    for (unsigned word = 0; word < 16; ++word) {
      unsigned mask = 0;
      for (unsigned nibble = 0; nibble < 4; ++nibble) {
        const F128* weights = table + (4 * word + nibble) * 16;
        for (unsigned bit = 0; bit < 4; ++bit)
          if (nonzero(weights[1u << bit])) mask |= 1u << (4 * nibble + bit);
      }
      s.nibble_mask[leg][word] = mask;
      if (mask != 0) words |= 1u << word;
    }
    s.nibble_words[leg] = words;
  }
  unsigned offset = 0;
  for (unsigned c = 0; c < a.chunks; ++c) {
    s.chunk[c] = offset;
    offset += (certified(a, c) ? 2u : 1u) << a.widths[c];
  }
  s.chunk[a.chunks] = offset;
}

__global__ void equality_kernel(Args a, F128Mul mul) {
  prepare_equality(a, mul);
}

// The prefix weights sum to one. Put the affine constant in slot zero
// only, including in the entry for the all-zero digit.
__device__ void decode_tables(const Args& a, F128Mul mul) {
  const Source& s = source(a);
  const unsigned stride = s.chunk[a.chunks];
  for (unsigned i = global_thread(); i < (stride << a.round); i += grid_stride()) {
    const unsigned slot = i / stride, entry = i % stride;
    unsigned c = 0;
    while (entry >= s.chunk[c + 1]) ++c;
    const unsigned digits = 1u << a.widths[c], offset = entry - s.chunk[c];
    const unsigned digit = offset & (digits - 1);
    const bool flip = offset >= digits;
    const unsigned m = mirror_index(a, c);
    const unsigned table = flip ? a.chunks + m : c;
    const F128* values = a.consts + a.offsets.chunks + table * kChunkTable;
    F128 v = zero();
    if (digit) {
      v = values[digit];
      for (unsigned k = 0; k < a.round; ++k)
        v = mul(v, eq_factor(*a.draws[k], (slot >> k) & 1));
    }
    if (!slot) v = f128_add(v, values[0]);
    if (flip) v = mul(v, a.scratch[kScaled + kScaledMu + m]);
    a.scratch[kChunkDecode + i] = v;
  }
}

__global__ void decode_kernel(Args a, F128Mul mul) {
  decode_tables(a, mul);
  if (uint64_t(blockIdx.x) * kBlockThreads < equality_entries(a)) prepare_equality(a, mul);
}

__global__ void setup_kernel(Args a, F128Mul mul) {
  F128* scaled = a.scratch + kScaled;
  const F128 bytecode = *a.betas[0], ram = *a.betas[1], bits = *a.betas[2], mirror = *a.betas[3];
  for (uint64_t i = threadIdx.x; i < kScaledFields; i += blockDim.x) {
    F128 v = zero();
    if (i < kScaledFolds) {
      if (i < unsigned(__popc(a.certified))) v = mul(mirror, a.consts[a.offsets.mu + i]);
    } else if (i < kScaledRam) {
      v = mul(bytecode, a.consts[a.offsets.folds + (i - kScaledFolds)]);
    } else if (i < kScaledNibbles) {
      v = mul(ram, a.consts[a.offsets.ram + (i - kScaledRam)]);
    } else {
      const uint64_t k = i - kScaledNibbles;
      v = mul(bits, a.consts[a.offsets.nibbles[k / kNibbleTable] + k % kNibbleTable]);
    }
    scaled[i] = v;
  }
  if (threadIdx.x == 0) {
    a.scratch[kCounter] = zero();
    setup_source(a);
  }
  __syncthreads();
  decode_tables(a, mul);
}

// Four consecutive fields of a later fold use separate 32-pair stripes.
__device__ __forceinline__ uint64_t bank_index(uint64_t entry, uint64_t stride) {
  const uint64_t tile = stride < 128 ? stride : 128;
  const uint64_t mask = tile - 1;
  return tile < 4 ? entry : (entry & ~mask) + (entry & 3) * (tile / 4) + ((entry & mask) >> 2);
}

__device__ __forceinline__ void put_pair(const Args& a, unsigned f, uint64_t i, F128 v0, F128 v1) {
  if (a.write) {
    F128* dst = a.dst + f * a.dst_stride;
    dst[bank_index(2 * i, a.dst_stride)] = v0;
    dst[bank_index(2 * i + 1, a.dst_stride)] = v1;
  }
}

__device__ __forceinline__ F128 bind_pair(F128 x, F128 y, F128 r, F128Mul mul) {
  const F128 d = f128_add(x, y);
  return nonzero(d) ? f128_add(x, mul(r, d)) : x;
}

__device__ __forceinline__ void fold_four(const F128* src, uint64_t stride, uint64_t i, F128 r,
                                          F128Mul mul, F128& v0, F128& v1) {
  const uint64_t base = 4 * i;
  v0 = bind_pair(src[bank_index(base, stride)], src[bank_index(base + 1, stride)], r, mul);
  v1 = bind_pair(src[bank_index(base + 2, stride)], src[bank_index(base + 3, stride)], r, mul);
}

__device__ __forceinline__ void fold_pair(const Args& a, unsigned f, uint64_t i, F128 r,
                                          F128Mul mul, F128& v0, F128& v1) {
  fold_four(a.src + f * a.src_stride, a.src_stride, i, r, mul, v0, v1);
}

__device__ __forceinline__ void read_equality(const Args& a, unsigned f, uint64_t i, F128 r,
                                              F128Mul mul, F128& v0, F128& v1) {
  const unsigned slot = kLeading + chunk_tables(a) + f / 2 + (f == 5);
  if (a.round >= kAnalyticRounds) {
    fold_pair(a, slot, i, r, mul, v0, v1);
    put_pair(a, slot, i, v0, v1);
    return;
  }
  equality_pair(a, f, i, mul, v0, v1);
  if (a.round + 1 == kAnalyticRounds) put_pair(a, slot, i, v0, v1);
}

#include "reduce/native_coefficients.cuh"

// Accumulate the evaluations at 0, 1 and infinity.
__device__ __forceinline__ void add_quadratic(F128 (&acc)[3], F128 a0, F128 a1, F128 b0, F128 b1,
                                              F128Mul mul) {
  acc[0] = f128_add(acc[0], mul(a0, b0));
  acc[1] = f128_add(acc[1], mul(a1, b1));
  acc[2] = f128_add(acc[2], mul(f128_add(a0, a1), f128_add(b0, b1)));
}

// q0, q1 and q2 are the quadratic's evaluations at 0, 1 and infinity.
__device__ __forceinline__ void cubic(F128 q0, F128 q1, F128 q2, F128 a0, F128 a1,
                                      F128Mul mul, F128 (&out)[4]) {
  const F128 d = f128_add(a0, a1);
  const F128 at_one = mul(a1, q1);
  out[0] = mul(a0, q0);
  out[3] = mul(d, q2);
  out[2] = f128_add(mul(a0, q2), mul(d, f128_add(q0, f128_add(q1, q2))));
  out[1] = f128_add(f128_add(out[0], at_one), f128_add(out[2], out[3]));
}

#include "reduce/digit_products.cuh"
#include "reduce/groups.cuh"
#include "reduce/ram_pairs.cuh"
#include "reduce/decoded_projection.cuh"
#include "reduce/round.cuh"
#include "reduce/reduce_natives_columns.cuh"

// The split equality table of `r_6`, the 4-bit low subset-XOR table for tiled
// columns, and cleared column sums.
__global__ void point_kernel(Args a, F128Mul mul) {
  const unsigned lo_bits = a.lo_bits, hi_bits = a.log_t - a.lo_bits;
  const uint64_t lo_len = uint64_t(1) << lo_bits, hi_len = uint64_t(1) << hi_bits;
  F128* lo = a.scratch + kPoint;
  F128* hi = lo + lo_len;
  F128* lo4 = equality_scratch(a);
  const bool tiled = tiled_columns(a);
  const unsigned lane = threadIdx.x & 31u;
  const unsigned group_base = lane & ~3u;
  const unsigned q = lane & 3u;
  for (uint64_t x = global_thread(); x < hi_len; x += grid_stride()) {
    if (x < lo_len) {
      F128 acc = {1, 0};
      for (unsigned k = 0; k < lo_bits; ++k) {
        const F128 f = eq_factor(*a.draws[k], (x >> k) & 1);
        acc = k == 0 ? f : mul(acc, f);
      }
      lo[x] = acc;
      if (tiled) {
        const F128 e0 = shfl_f128(acc, int(group_base));
        const F128 e1 = shfl_f128(acc, int(group_base + 1));
        const F128 e2 = shfl_f128(acc, int(group_base + 2));
        const F128 e3 = shfl_f128(acc, int(group_base + 3));
        const F128 base_q = f128_add((q & 1u) ? e0 : zero(), (q & 2u) ? e1 : zero());
        F128* dst = lo4 + (x & ~uint64_t(3)) * 4;
        dst[q] = base_q;
        dst[q + 4] = f128_add(base_q, e2);
        dst[q + 8] = f128_add(base_q, e3);
        dst[q + 12] = f128_add(base_q, f128_add(e2, e3));
      }
    }
    F128 acc = {1, 0};
    for (unsigned k = 0; k < hi_bits; ++k) {
      const F128 f = eq_factor(*a.draws[lo_bits + k], (x >> k) & 1);
      acc = k == 0 ? f : mul(acc, f);
    }
    hi[x] = acc;
  }
  if (global_thread() < kColumnsPerSheet) a.scratch[kColumns + global_thread()] = zero();
}

__global__ void copy_kernel(Args a) {
  for (uint64_t k = threadIdx.x; k < a.len; k += blockDim.x)
    a.out[k] = a.scratch[kColumns + a.first + k];
}

__global__ void add_round_kernel(F128* out, const F128* source, unsigned degree,
                                 unsigned source_degree) {
  const unsigned k = threadIdx.x;
  if (k <= source_degree) wire::accumulate(out, degree, source, source_degree, k);
}

struct ScaleRound {
  const F128* coefficient;
  const F128* challenge;
  F128* weight;
  F128* out;
  uint64_t claim[2];
};

__global__ void scale_round_kernel(ScaleRound a, F128Mul mul) {
  F128 weight = *a.coefficient;
  if (a.challenge) weight = wire::pad(mul, weight, *a.challenge);
  *a.weight = weight;
  if (a.out) {
    const F128 idle = mul(weight, F128{a.claim[0], a.claim[1]});
    a.out[0] = idle;
    a.out[1] = idle;
  }
}

}  // namespace natives
}  // namespace bjg

using namespace bjg;
using natives::Args;

extern "C" int bjg_natives_setup(const Args* args, void* stream) {
  natives::setup_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_decode(const Args* args, void* stream) {
  const uint64_t decode = uint64_t(natives::kMaxChunkDecodeFields) << args->round;
  const uint64_t equality = natives::equality_entries(*args);
  natives::decode_kernel<<<grid_for(decode > equality ? decode : equality), kBlockThreads, 0,
                            cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_equality(const Args* args, void* stream) {
  natives::equality_kernel<<<grid_for(natives::equality_entries(*args)), kBlockThreads, 0,
                              cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_group(const Args* args, void* stream) {
  natives::group_kernel<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args,
                                                                                multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_ram_pairs(const Args* args, void* stream) {
  const cudaStream_t s = cudaStream_t(stream);
  if (args->round == 0)
    natives::ram_pairs_kernel<2><<<args->blocks, kBlockThreads, 0, s>>>(*args);
  else
    natives::ram_pairs_kernel<4><<<args->blocks, kBlockThreads, 0, s>>>(*args);
  return cudaGetLastError();
}

template <int N>
int launch_native_round(const Args& a, cudaStream_t stream) {
  using natives::RoundKind;
  using natives::round_kernel;
  const dim3 blocks = a.blocks;
  if (a.decoded)
    round_kernel<RoundKind::Decode, N><<<blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  else if (a.round == 4 && a.lo_bits >= 5)
    round_kernel<RoundKind::Compact, N><<<blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  else if (a.round == 5 && a.lo_bits >= 5)
    round_kernel<RoundKind::Gather, N><<<blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  else
    round_kernel<RoundKind::Dense, N><<<blocks, kBlockThreads, 0, stream>>>(a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_bits(const Args* args, void* stream) {
  const cudaStream_t s = cudaStream_t(stream);
  if (args->round == 0)
    natives::bits_kernel<0><<<args->blocks, kBlockThreads, 0, s>>>(*args, multiplier());
  else if (args->round == 1)
    natives::bits_kernel<1><<<args->blocks, kBlockThreads, 0, s>>>(*args, multiplier());
  else if (args->round == 2)
    natives::bits_kernel<2><<<args->blocks, kBlockThreads, 0, s>>>(*args, multiplier());
  else if (args->round == 4)
    natives::bits_kernel<4><<<args->blocks, kBlockThreads, 0, s>>>(*args, multiplier());
  else
    natives::bits_kernel<3><<<args->blocks, kBlockThreads, 0, s>>>(*args, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_round(const Args* args, void* stream) {
  if (args->degree <= 9) return launch_native_round<10>(*args, cudaStream_t(stream));
  if (args->degree <= 13) return launch_native_round<14>(*args, cudaStream_t(stream));
  return cudaErrorInvalidValue;
}

extern "C" int bjg_natives_point(const Args* args, void* stream) {
  natives::point_kernel<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args,
                                                                                    multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_natives_columns(const Args* args, void* stream) {
  if (!natives::tiled_columns(*args)) {
    natives::columns_small_kernel<<<args->blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(
        *args, multiplier());
  } else {
    const unsigned blocks = natives::columns_blocks(*args);
    natives::columns_kernel<<<blocks, kBlockThreads, 0, cudaStream_t(stream)>>>(*args, multiplier());
  }
  return cudaGetLastError();
}

extern "C" int bjg_natives_copy(const Args* args, void* stream) {
  natives::copy_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return cudaGetLastError();
}

extern "C" int bjg_reduce_add_round(F128* out, const F128* source, uint32_t degree,
                                    uint32_t source_degree, void* stream) {
  natives::add_round_kernel<<<1, kBlockThreads, 0, cudaStream_t(stream)>>>(
      out, source, degree, source_degree);
  return cudaGetLastError();
}

extern "C" int bjg_reduce_scale_round(const natives::ScaleRound* args, void* stream) {
  natives::scale_round_kernel<<<1, 1, 0, cudaStream_t(stream)>>>(*args, multiplier());
  return cudaGetLastError();
}
