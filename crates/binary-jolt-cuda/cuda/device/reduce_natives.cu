// The standalone `reduce.cycles` native producer: the batched round polynomial
// of `bytecode_read_cycle`, `ram_ra_product`, `bits_reduction` and
// `chunk_mirror`, and the 256 committed columns at the batch point `r_6`.
// `src/device/schedule/reduce_natives.rs` builds the arguments and the constant
// table.
//
// Each pair evaluates its factors cooperatively across P contiguous warp lanes
// at finite field points x_k = poly(k) (P = 10 for degree <= 9, P = 14 for
// 10 <= degree <= 13) and interpolates once per round:
//   bits:     E3 A3 + E5 A5
//   bytecode: Wb prod_{bytecode c} C_c
//   RAM:      Wr prod_{RAM c} C_c
//   mirror:   E3 sum_c mu_c C_c F_c
// with the batching coefficients folded into A3, A5, Wb, Wr and mu at round 0.
// Rounds 0..4 decode from committed rows and the projected digit planes in bank
// B while ping-ponging Bits across banks A and B; later rounds fold one bank
// into the other.

#include "ram/wire.cuh"

namespace bjg {
namespace natives {

constexpr unsigned kMembers = 4;
constexpr unsigned kMaxRounds = 32;
constexpr unsigned kMirrorChunks = 26;
constexpr int kMaxDegree = 13;
constexpr int kCoefficients = kMaxDegree + 1;
constexpr unsigned kChunkTable = 64;
constexpr unsigned kNibbles = 64;
constexpr unsigned kNibbleTable = kNibbles * 16;
constexpr unsigned kLeading = 2;
constexpr unsigned kDecodedRounds = 5;
constexpr unsigned kAnalyticRounds = 12;
constexpr unsigned kColumnsPerSheet = 256;
constexpr unsigned kMaxSmemNibbleWords = 20;
constexpr unsigned kProjectedDegree = 9;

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
constexpr uint64_t kNibbleDecode = kChunkDecode + uint64_t(kMaxDecodeSlots) * kMaxChunkDecodeFields;
constexpr uint64_t kNibbleLegFields = uint64_t(kMaxDecodeSlots) * kNibbleTable;
constexpr unsigned kDecodeFields = 2 * kNibbleTable + kMaxChunkDecodeFields;
constexpr uint64_t kSource = kNibbleDecode + 2 * kNibbleLegFields;
constexpr uint64_t kMirrorEndpoints = kSource + 15;
constexpr uint64_t kColumns = kMirrorEndpoints + kMirrorChunks + 1;
constexpr uint64_t kPoint = kColumns + kColumnsPerSheet;
static_assert(kSource == kDecode + uint64_t(kMaxDecodeSlots) * kDecodeFields,
              "compact decode regions match decode scratch");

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
  const F128* src;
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
  F128 zero_prod[2];
  uint32_t nibble_words[2];
  uint16_t nibble_mask[2][16];
  uint16_t chunk[kMirrorChunks + 1];
  // Offsets in groups of four fields, the smallest possible pair table.
  uint16_t pairs4[kMirrorChunks + 1];
  uint16_t adjacent[kProjectedDegree - 1];
};
static_assert(sizeof(Source) <= (kMirrorEndpoints - kSource) * sizeof(F128), "source metadata");

__device__ __forceinline__ const Source& source(const Args& a) {
  return *reinterpret_cast<const Source*>(a.scratch + kSource);
}

__device__ void setup_source(const Args& a, F128Mul mul) {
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
  unsigned chunk_entries = 0, pairs = 0;
  for (unsigned c = 0; c < a.chunks; ++c) {
    const unsigned digits = 1u << a.widths[c];
    s.chunk[c] = chunk_entries;
    s.pairs4[c] = pairs / 4;
    if (certified(a, c)) pairs += digits * digits;
    chunk_entries += certified(a, c) ? 2 * digits : digits;
  }
  s.chunk[a.chunks] = chunk_entries;
  s.pairs4[a.chunks] = pairs / 4;
  const F128* tables = a.consts + a.offsets.chunks;
  F128 zp0{1, 0}, zp1{1, 0};
  for (unsigned c = 0; c < a.bytecode; ++c) zp0 = mul(zp0, tables[c * kChunkTable]);
  for (unsigned c = a.bytecode; c < a.bytecode + a.ram; ++c)
    zp1 = mul(zp1, tables[c * kChunkTable]);
  s.zero_prod[0] = zp0;
  s.zero_prod[1] = zp1;
}

__device__ __forceinline__ F128 nibble_sum_word(const F128* table, unsigned bits) {
  F128 v = zero();
  while (bits != 0) {
    const unsigned shift = (unsigned(__ffs(bits)) - 1) & ~3u;
    const ulonglong2 e = __ldg(
        reinterpret_cast<const ulonglong2*>(table + 4 * shift + ((bits >> shift) & 15)));
    v.lo ^= e.x;
    v.hi ^= e.y;
    bits &= ~(15u << shift);
  }
  return v;
}

__device__ __forceinline__ const F128* chunk_decode(const Args& a, unsigned slot) {
  return a.scratch + kChunkDecode + uint64_t(slot) * source(a).chunk[a.chunks];
}

__device__ __forceinline__ unsigned nibble_leg_stride(const Source& s, unsigned leg) {
  return unsigned(__popc(s.nibble_words[leg])) * 64u;
}

__device__ __forceinline__ const F128* nibble_decode(const Args& a, unsigned leg, unsigned slot) {
  const Source& s = source(a);
  return a.scratch + kNibbleDecode + leg * kNibbleLegFields +
         uint64_t(slot) * nibble_leg_stride(s, leg);
}

__host__ __device__ inline uint64_t bank_a_fields(const Args& a, unsigned mirrors) {
  const uint64_t by_factors = uint64_t(kLeading + a.chunks + mirrors + 4) * a.dst_stride;
  const uint64_t floor = a.log_t >= 3 ? (uint64_t(3) << (a.log_t - 1)) : 0;
  return by_factors > floor ? by_factors : floor;
}

__host__ __device__ inline uint64_t bank_b_fields(const Args& a, unsigned mirrors) {
  const uint64_t cycles = uint64_t(1) << a.log_t;
  const uint64_t b_col = (cycles >> kDecodedRounds) > 2 ? (cycles >> kDecodedRounds) : 2;
  const uint64_t by_factors = uint64_t(kLeading + a.chunks + mirrors + 4) * b_col;
  const uint64_t floor = uint64_t(2) << a.log_t;
  return by_factors > floor ? by_factors : floor;
}

// Reserve the tail T fields of Bank A for R1 Bits so BoundPair never collides with it.
__host__ __device__ inline uint64_t mirror_capacity(const Args& a, unsigned mirrors) {
  const uint64_t total = bank_a_fields(a, mirrors);
  const uint64_t r1_bits = uint64_t(1) << a.log_t;
  return total > r1_bits ? total - r1_bits : 0;
}

__device__ __forceinline__ uint64_t mirror_capacity(const Args& a) {
  return mirror_capacity(a, __popc(a.certified));
}

#include "reduce/mirror_pairs.cuh"

// Only slot zero of each nibble leg is live. For adjacent digit counts x,y,
// xy <= kChunkTable * (x + y) / 2 and sum(digits) <= columns + chunks.
constexpr uint64_t kAdjacent = kNibbleDecode + kNibbleTable;
static_assert(kChunkTable * (kColumnsPerSheet + kMirrorChunks) / 2 <=
              kNibbleLegFields - kNibbleTable);

__device__ void prepare_adjacent_digits(const Args& a, F128Mul mul) {
  auto& s = *reinterpret_cast<Source*>(a.scratch + kSource);
  const F128* direct = chunk_decode(a, 1);
  unsigned offset = 0;
  for (unsigned side = 0; side < 2; ++side) {
    const unsigned begin = side ? a.bytecode : 0;
    const unsigned end = side ? a.bytecode + a.ram : a.bytecode;
    for (unsigned c = begin; c + 1 < end; c += 2) {
      if (global_thread() == 0) s.adjacent[c / 2] = offset;
      const unsigned bits = a.widths[c + 1], entries = 1u << (a.widths[c] + bits);
      const F128* left = direct + s.chunk[c];
      const F128* right = direct + s.chunk[c + 1];
      for (unsigned j = global_thread(); j < entries; j += grid_stride())
        a.scratch[kAdjacent + offset + j] = mul(left[j >> bits], right[j & ((1u << bits) - 1)]);
      offset += entries;
    }
  }
}

__global__ void equality_kernel(Args a, F128Mul mul) {
  prepare_equality(a, mul);
  if (a.round == 0) {
    prepare_mirror_pairs<false>(a, mul);
    if (a.degree <= kProjectedDegree && has_mirror_pairs<false>(a)) prepare_adjacent_digits(a, mul);
  }
}

template <bool Initial>
__device__ void decode_tables(const Args& a, F128Mul mul) {
  const unsigned span = 1u << a.round;
  const Source& s = source(a);
  const unsigned chunk_entries = s.chunk[a.chunks];
  const unsigned nibble_entries0 = Initial ? nibble_leg_stride(s, 0) : 0u;
  const unsigned nibble_entries1 = Initial ? nibble_leg_stride(s, 1) : 0u;
  const unsigned entries = chunk_entries + nibble_entries0 + nibble_entries1;
  const F128* scaled = a.scratch + kScaled;
  if (Initial && global_thread() == 0) {
    // For a one-hot digit d, eq(x,d) eq(1+x,d) equals its value at d=0.
    F128 sum = zero();
    for (unsigned c = 0; c < a.chunks; ++c) {
      if (!certified(a, c)) continue;
      const unsigned m = mirror_index(a, c);
      const F128* tables = a.consts + a.offsets.chunks;
      const F128 v = mul(tables[c * kChunkTable], tables[(a.chunks + m) * kChunkTable]);
      const F128 endpoint = mul(v, scaled[kScaledMu + m]);
      a.scratch[kMirrorEndpoints + c] = endpoint;
      sum = f128_add(sum, endpoint);
    }
    a.scratch[kMirrorEndpoints + kMirrorChunks] = sum;
  }
  for (unsigned i = unsigned(global_thread()); i < span * entries; i += unsigned(grid_stride())) {
    const unsigned slot = i / entries, entry = i % entries;
    // Slot zero keeps the unweighted table for the anchor row.
    if (!Initial && slot == 0) continue;
    F128 w = {1, 0};
    for (unsigned k = 0; k < a.round; ++k)
      w = mul(w, eq_factor(*a.draws[k], (slot >> k) & 1));
    if (entry < chunk_entries) {
      unsigned c = 0;
      while (entry >= s.chunk[c + 1]) ++c;
      const unsigned digits = 1u << a.widths[c], index = entry - s.chunk[c];
      const bool flip = index >= digits;
      const unsigned m = mirror_index(a, c);
      const unsigned table = flip ? a.chunks + m : c;
      F128 v = a.consts[a.offsets.chunks + table * kChunkTable + (index & (digits - 1))];
      if (flip) v = mul(v, scaled[kScaledMu + m]);
      a.scratch[kChunkDecode + uint64_t(slot) * chunk_entries + entry] = Initial ? v : mul(w, v);
      if constexpr (Initial) {
        // Slot one is free until the first draw. Cache the direct digit values there.
        if (!flip && a.degree > 4) {
          const F128 base = a.consts[a.offsets.chunks + table * kChunkTable];
          a.scratch[kChunkDecode + chunk_entries + entry] = index ? f128_add(base, v) : base;
        }
      }
    } else if constexpr (Initial) {
      const unsigned nib = entry - chunk_entries;
      const unsigned leg = nib >= nibble_entries0 ? 1u : 0u;
      const unsigned leg_entry = leg ? (nib - nibble_entries0) : nib;
      const unsigned leg_stride = leg ? nibble_entries1 : nibble_entries0;
      const unsigned live_idx = leg_entry >> 6;
      const unsigned within = leg_entry & 63u;
      unsigned mask = s.nibble_words[leg];
      for (unsigned k = 0; k < live_idx; ++k) mask &= mask - 1;
      const unsigned word = unsigned(__ffs(mask)) - 1;
      const F128 v = scaled[kScaledNibbles + leg * kNibbleTable + 64u * word + within];
      a.scratch[kNibbleDecode + leg * kNibbleLegFields + uint64_t(slot) * leg_stride + leg_entry] =
          v;
    }
  }
}

__global__ void decode_kernel(Args a, F128Mul mul) {
  // The lookup tables and equality factors occupy disjoint scratch regions.
  decode_tables<false>(a, mul);
  if (a.round == 1) prepare_mirror_pairs<true>(a, mul);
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
    setup_source(a, mul);
  }
  __syncthreads();
  decode_tables<true>(a, mul);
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

#include "reduce/decoded_projection.cuh"
#include "reduce/decoded_product.cuh"

__device__ __forceinline__ void fold_pair(const Args& a, unsigned f, uint64_t i, F128 r,
                                          F128Mul mul, F128& v0, F128& v1) {
  const F128* src = a.src + f * a.src_stride;
  const uint64_t base = 4 * i;
  v0 = src[bank_index(base, a.src_stride)];
  v1 = src[bank_index(base + 2, a.src_stride)];
  const F128 d0 = f128_add(v0, src[bank_index(base + 1, a.src_stride)]);
  const F128 d1 = f128_add(v1, src[bank_index(base + 3, a.src_stride)]);
  if (nonzero(d0)) v0 = f128_add(v0, mul(r, d0));
  if (nonzero(d1)) v1 = f128_add(v1, mul(r, d1));
}

// L1 Bits fallback when combined live words exceed 20 (unused on mask-63).
template <bool XorSecond>
__device__ __forceinline__ void bits_l1_pair_lane(const Args& a, unsigned leg, const uint16_t* row0,
                                                  const uint16_t* row1, unsigned pt,
                                                  unsigned stride_p, F128& b0, F128& b1) {
  const Source& s = source(a);
  const F128* base_tbl = nibble_decode(a, leg, 0);
  unsigned live_idx = 0;
  for (unsigned words = s.nibble_words[leg]; words != 0; words &= words - 1, ++live_idx) {
    if (live_idx % stride_p != pt) continue;
    const unsigned w = unsigned(__ffs(words)) - 1u;
    const unsigned m = s.nibble_mask[leg][w];
    const F128* tbl = base_tbl + live_idx * 64u;
    const unsigned bits0 = row0[w] & m;
    const unsigned bits1 = (XorSecond ? (row0[w] ^ row1[w]) : row1[w]) & m;
    if (bits0) b0 = f128_add(b0, nibble_sum_word(tbl, bits0));
    if (bits1) b1 = f128_add(b1, nibble_sum_word(tbl, bits1));
  }
}

template <int P>
__device__ __forceinline__ void smem_bits_word_pair(const F128* tbl, unsigned bits0, unsigned bits1,
                                                    F128& v0, F128& v1) {
  while (bits0) {
    const unsigned bit = unsigned(__ffs(bits0)) - 1u;
    v0 = f128_add(v0, tbl[bit]);
    bits0 &= bits0 - 1u;
  }
  while (bits1) {
    const unsigned bit = unsigned(__ffs(bits1)) - 1u;
    v1 = f128_add(v1, tbl[bit]);
    bits1 &= bits1 - 1u;
  }
}

template <int P>
__device__ __forceinline__ void warp_add_aux_vec(F128 v, unsigned lane, F128 (&smem_aux)[11]) {
  const unsigned s1 = (lane < 10u) ? (lane + unsigned(P)) : 0u;
  F128 sum = f128_add(v, shfl_lane(v, int(s1)));
  if constexpr (P == 10) {
    const unsigned s2 = (lane < 10u) ? (lane + 20u) : 0u;
    sum = f128_add(sum, shfl_lane(v, int(s2)));
  }
  if (lane < 10u) smem_aux[lane] = f128_add(smem_aux[lane], sum);
}

template <int P>
__device__ __forceinline__ void warp_add_aux_scalar(F128 v, unsigned src_pt, unsigned dst_slot,
                                                    unsigned lane, F128 (&smem_aux)[11]) {
  F128 sum = f128_add(shfl_lane(v, int(src_pt)), shfl_lane(v, int(unsigned(P) + src_pt)));
  if constexpr (P == 10) sum = f128_add(sum, shfl_lane(v, int(2u * unsigned(P) + src_pt)));
  if (lane == dst_slot) smem_aux[dst_slot] = f128_add(smem_aux[dst_slot], sum);
}

// Accumulates q3*A3 and q5*A5 from lanes pt=4..7 (`bits_v`) into `smem_aux[0,1,3,4]`.
template <int P>
__device__ __forceinline__ void accum_bits_aux(F128 bits_v, bool live, const Args& a, unsigned low,
                                               unsigned lane, unsigned p_base, unsigned pt,
                                               F128 (&smem_aux)[11], F128Mul mul) {
  const unsigned src_e = (pt < 2u) ? 4u : 6u;
  const unsigned src_o = (pt < 2u) ? 5u : 7u;
  const F128 be = shfl_lane(bits_v, int(p_base + src_e));
  const F128 bo = shfl_lane(bits_v, int(p_base + src_o));
  F128 term = zero();
  if (live && (pt <= 1u || pt == 3u || pt == 4u)) {
    const F128 bc = (pt == 1u || pt == 4u) ? f128_add(be, bo) : be;
    if (nonzero(bc)) {
      const F128 qf = (pt < 2u) ? equality_low(a)[low].q3 : equality_low(a)[low].q5;
      term = mul(qf, bc);
    }
  }
  warp_add_aux_vec<P>(term, lane, smem_aux);
}

// Reduces one mirror coefficient (which: 0=m0, 1=m1, 2=m2) across the pair, scales by q3,
// and folds directly into `smem_aux[0..2]` across the warp.
template <int P>
__device__ __forceinline__ void warp_add_mirror(F128 lane_val, unsigned which, bool side_active,
                                                const Args& a, unsigned low, unsigned lane,
                                                unsigned p_base, unsigned pt, F128 (&smem_aux)[11],
                                                F128Mul mul) {
  F128 sum = pair_xor_reduce<P>(lane_val, p_base, pt);
  if (side_active && pt == 0u && nonzero(sum)) {
    sum = mul(sum, equality_low(a)[low].q3);
  } else {
    sum = zero();
  }
  F128 total = f128_add(shfl_lane(sum, 0), shfl_lane(sum, P));
  if constexpr (P == 10) total = f128_add(total, shfl_lane(sum, 20));
  if (which == 0u) {
    if (lane <= 1u) smem_aux[lane] = f128_add(smem_aux[lane], total);
  } else if (which == 1u) {
    if (lane == 1u) smem_aux[1] = f128_add(smem_aux[1], total);
  } else {
    if (lane == 1u || lane == 2u) smem_aux[lane] = f128_add(smem_aux[lane], total);
  }
}

// Accumulates all-zero pair's EqualityLow contributions into `smem_aux[5..10]` (0 F128 muls).
template <int P>
__device__ __forceinline__ void accum_zero_pair_aux(const Args& a, bool is_zero, unsigned low,
                                                    unsigned lane, unsigned p_base, unsigned pt,
                                                    F128 (&smem_aux)[11]) {
  F128 eq = zero();
  if (is_zero && pt < 5u) eq = reinterpret_cast<const F128*>(equality_low(a) + low)[pt];
  const unsigned src_a = (pt == 5u || pt == 9u) ? 1u : (pt == 6u ? 2u : 3u);
  const F128 va = shfl_lane(eq, int(p_base + src_a));
  const F128 bc3_1 = shfl_lane(eq, int(p_base + 4u));
  F128 delta = zero();
  if (is_zero && pt >= 5u && pt <= 9u) delta = (pt == 8u) ? f128_add(va, bc3_1) : va;
  warp_add_aux_vec<P>(delta, lane, smem_aux);
  const F128 q5_z = (is_zero && pt == 2u) ? eq : zero();
  warp_add_aux_scalar<P>(q5_z, 2u, 10u, lane, smem_aux);
}

// Flushes the warp's 11 tile-factored `smem_aux` accumulators into pair 0's `sa` once per slice.
template <int P, unsigned ActiveLanes>
__device__ __forceinline__ void flush_tile_aux(const TileEq& tile, const F128 (&zero_prod)[2],
                                               unsigned lane, const F128 (&smem_aux)[11],
                                               SmemAcc<ActiveLanes>& sa, F128Mul mul) {
  __syncwarp();
  if (lane < unsigned(P)) {
    smem_acc_add_prod(sa, lane, eval_quad(lane, smem_aux[0], smem_aux[1], smem_aux[2]),
                      eval_line(lane, tile.e3_hi_c0, tile.e3_hi), mul);
    smem_acc_add_prod(sa, lane, eval_line(lane, smem_aux[3], smem_aux[4]),
                      eval_line(lane, tile.e5_hi_c2, tile.e5_hi), mul);
    const F128 s5 = smem_aux[5], s6 = smem_aux[6];
    if (nonzero(s5) || nonzero(s6)) {
      const F128 rw = f128_add(mul(s5, eval_line(lane, tile.wr4_0, tile.wr4_d)),
                               mul(s6, eval_line(lane, tile.wr5_0, tile.wr5_d)));
      smem_acc_add_prod(sa, lane, rw, zero_prod[1], mul);
    }
    const F128 s7 = smem_aux[7], s8 = smem_aux[8], s9 = smem_aux[9], s10 = smem_aux[10];
    if (nonzero(s7) || nonzero(s8) || nonzero(s9) || nonzero(s10)) {
      F128 bw = mul(eval_line(lane, s7, s8), tile.eq3_hi);
      bw = f128_add(bw, mul(s9, eval_line(lane, tile.wb4_0, tile.wb4_d)));
      bw = f128_add(bw, mul(s10, eval_line(lane, tile.wb5_0, tile.wb5_d)));
      smem_acc_add_prod(sa, lane, bw, zero_prod[0], mul);
    }
  }
  __syncwarp();
}

// Per-mode tight shared memory layout keeping all P=10 modes <= 24.5 KiB (4 blocks/SM).
template <int Mode, int P>
struct RoundShared {
  static constexpr unsigned kPairs = P == 10 ? 3u : 2u;
  static constexpr unsigned kActive = unsigned(P) * kPairs;
  F128 block_evals[kWarps][P];
  SmemAcc<kActive> acc[kWarps];
  TileEq tile_eq[kWarps];
  F128 aux[kWarps][11];
  F128 weights[kWarps][kPairs][4];
  bool last;
};

template <int P>
struct RoundShared<0, P> {
  static constexpr unsigned kPairs = P == 10 ? 3u : 2u;
  static constexpr unsigned kActive = unsigned(P) * kPairs;
  F128 block_evals[kWarps][P];
  SmemAcc<kActive> acc[kWarps];
  TileEq tile_eq[kWarps];
  F128 aux[kWarps][11];
  F128 weights[kWarps][kPairs][4];
  ulonglong2 row_buf[kWarps][4 * kPairs];
  F128 bits_buf[kMaxSmemNibbleWords][16];
  uint8_t word_id[2][16];
  uint16_t word_mask[2][16];
  bool last;
};

template <int P>
struct RoundShared<1, P> {
  static constexpr unsigned kPairs = P == 10 ? 3u : 2u;
  static constexpr unsigned kActive = unsigned(P) * kPairs;
  union WarpBuf {
    ulonglong2 rows[8 * kPairs];
    F128 weights[kPairs][4];
  };
  F128 block_evals[kWarps][P];
  SmemAcc<kActive> acc[kWarps];
  TileEq tile_eq[kWarps];
  F128 aux[kWarps][11];
  WarpBuf buf[kWarps];
  F128 bits_buf[kMaxSmemNibbleWords][16];
  uint8_t word_id[2][16];
  uint16_t word_mask[2][16];
  bool last;
};

template <int P>
struct RoundShared<-2, P> {
  static constexpr unsigned kPairs = P == 10 ? 3u : 2u;
  static constexpr unsigned kActive = unsigned(P) * kPairs;
  F128 block_evals[kWarps][P];
  SmemAcc<kActive> acc[kWarps];
  F128 w_folded[kWarps][kPairs][12];
  F128 mir[kWarps][kPairs][3];
  bool last;
};

// Decodes one chunk in R1 (BoundPair fast path) or R2..R4 (projected_endpoint), with
// fallback on kMultiple or small-log_t layouts.
template <int Mode>
__device__ __forceinline__ void decode_chunk_r14(const Args& a, unsigned c, uint64_t i, F128Mul mul,
                                                 F128& c0, F128& c1, F128& f0, F128& f1, F128& m0,
                                                 F128& m1, bool& can0, bool& can1,
                                                 bool& need_slope) {
  static_assert(Mode >= 1 && Mode <= 4);
  const bool flip = certified(a, c);
  if constexpr (Mode == 1) {
    if (bound_pair_values(a, c, i, c0, c1, f0, m0, m1, need_slope)) {
      can0 = true;
      can1 = true;
      f1 = zero();
      return;
    }
    can0 = chunk_endpoint_slow<1>(a, c, 4 * i, c0, f0);
    can1 = chunk_endpoint_slow<1>(a, c, 4 * i + 2, c1, f1);
    if (flip && !can0) m0 = f128_add(m0, f128_add(mul(c0, f0), a.scratch[kMirrorEndpoints + c]));
    if (flip && !can1) m1 = f128_add(m1, f128_add(mul(c1, f1), a.scratch[kMirrorEndpoints + c]));
    need_slope = flip && nonzero(f128_add(c0, c1)) && nonzero(f128_add(f0, f1));
    if (need_slope) f0 = f128_add(f0, f1);
  } else {
    constexpr unsigned span = 1u << Mode;
    const uint64_t first = i * (2 * span);
    can0 = projected_endpoint<Mode>(a, c, first, c0, f0);
    can1 = projected_endpoint<Mode>(a, c, first + span, c1, f1);
    if constexpr (Mode == 4) {
      put_pair(a, kLeading + c, i, c0, c1);
      if (flip) put_pair(a, kLeading + a.chunks + mirror_index(a, c), i, f0, f1);
    }
    need_slope = flip && nonzero(f128_add(c0, c1)) && nonzero(f128_add(f0, f1));
  }
}

template <int Mode, int P>
__global__ void __launch_bounds__(kBlockThreads, (P == 10 ? 4 : 2))
round_kernel(const __grid_constant__ Args a, F128Mul mul) {
  static_assert(P == 10 || P == 14);
  constexpr unsigned kPairsPerWarp = P == 10 ? 3u : 2u;
  constexpr unsigned kActiveLanes = unsigned(P) * kPairsPerWarp;
  constexpr bool kAnalytic = Mode >= -1;
  constexpr bool kDecodeRows = (Mode == 0 || Mode == 1);

  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  const bool active = lane < kActiveLanes;
  const unsigned pair_id = active ? (lane / unsigned(P)) : 0u;
  const unsigned pt = active ? (lane - pair_id * unsigned(P)) : 0u;
  const unsigned p_base = pair_id * unsigned(P);

  __shared__ RoundShared<Mode, P> sh;

  unsigned live0 = 0, live1 = 0;
  bool use_smem_bits = false;
  if constexpr (kDecodeRows) {
    const Source& s = source(a);
    live0 = unsigned(__popc(s.nibble_words[0]));
    live1 = unsigned(__popc(s.nibble_words[1]));
    use_smem_bits = (live0 + live1) <= kMaxSmemNibbleWords;
    if (use_smem_bits) {
      const F128* const tbl0 = nibble_decode(a, 0, 0);
      const F128* const tbl1 = nibble_decode(a, 1, 0);
      const unsigned total_bits = (live0 + live1) * 16u;
      for (unsigned idx = threadIdx.x; idx < total_bits; idx += kBlockThreads) {
        const unsigned slot = idx >> 4;
        const unsigned bit = idx & 15u;
        const unsigned nib = bit >> 2;
        const unsigned in_nib = 1u << (bit & 3u);
        const F128* src = slot < live0 ? (tbl0 + slot * 64u) : (tbl1 + (slot - live0) * 64u);
        sh.bits_buf[slot][bit] = src[16u * nib + in_nib];
      }
      if (threadIdx.x < 2u) {
        const unsigned leg = threadIdx.x;
        unsigned k = 0;
        for (unsigned words = s.nibble_words[leg]; words != 0; words &= words - 1u, ++k) {
          const unsigned w = unsigned(__ffs(words)) - 1u;
          sh.word_id[leg][k] = uint8_t(w);
          sh.word_mask[leg][k] = s.nibble_mask[leg][w];
        }
      }
      __syncthreads();
    }
  }

  if (lane < unsigned(P)) sh.block_evals[warp][lane] = zero();

  if constexpr (kAnalytic) {
    const unsigned low_bits = equality_low_bits(a);
    const unsigned tile_shift = low_bits >= 5u ? 3u : 0u;
    const unsigned slice_width = 1u << (low_bits - tile_shift);
    const uint64_t total_slices = (a.pairs >> low_bits) << tile_shift;

    for (uint64_t slice = uint64_t(blockIdx.x) * kWarps + warp; slice < total_slices;
         slice += uint64_t(gridDim.x) * kWarps) {
      const uint64_t high = slice >> tile_shift;
      const uint64_t slice_base = high << low_bits;
      const unsigned low_begin = unsigned(slice & ((1u << tile_shift) - 1u)) * slice_width;
      const unsigned low_end = low_begin + slice_width;
      load_tile_eq(a, equality_header(a), high, lane, sh.tile_eq[warp], mul);
      const TileEq& tile = sh.tile_eq[warp];
      if (lane < 11u) sh.aux[warp][lane] = zero();
      smem_acc_zero(sh.acc[warp], lane);
      __syncwarp();

      for (unsigned low_base = low_begin; low_base < low_end; low_base += kPairsPerWarp) {
        const unsigned low = low_base + pair_id;
        const bool valid = active && (low < low_end);
        const uint64_t pair0 = slice_base + low_base;
        const uint64_t i = pair0 + pair_id;
        const unsigned n_valid =
            (low_end - low_base < kPairsPerWarp) ? (low_end - low_base) : kPairsPerWarp;

        // Phase 0: Coalesced row load (R0/R1), Bits fold (R2/R3), and all-zero short-circuit.
        bool is_zero = false;
        F128 bits_v = zero();
        if constexpr (Mode == 0) {
          ulonglong2 rv = {0, 0};
          if (lane < 4u * n_valid) {
            rv = reinterpret_cast<const ulonglong2*>(a.rows)[4 * pair0 + lane];
            sh.row_buf[warp][lane] = rv;
          }
          const unsigned nz =
              __ballot_sync(0xffffffffu, (lane < 4u * n_valid) && ((rv.x | rv.y) != 0ULL));
          __syncwarp();
          const bool pair_nz = ((nz >> (4u * pair_id)) & 0xfu) != 0u;
          is_zero = valid && !pair_nz && (low != 0u);
          if (is_zero && a.log_t > 1) {
            for (unsigned c = pt; c < a.chunks; c += unsigned(P))
              reinterpret_cast<uint16_t*>(digit_plane(a, c))[i] = 0u;
          }
        } else if constexpr (Mode == 1) {
          ulonglong2 rv = {0, 0};
          if (lane < 8u * n_valid) {
            rv = reinterpret_cast<const ulonglong2*>(a.rows)[8 * pair0 + lane];
            sh.buf[warp].rows[lane] = rv;
          }
          const unsigned nz =
              __ballot_sync(0xffffffffu, (lane < 8u * n_valid) && ((rv.x | rv.y) != 0ULL));
          __syncwarp();
          const bool pair_nz = ((nz >> (8u * pair_id)) & 0xffu) != 0u;
          is_zero = valid && !pair_nz && (low != 0u);
          if (is_zero && a.log_t > 2 && pt < 4u) {
            const uint64_t half = uint64_t(1) << (a.log_t - 1);
            bits_r1_buf(a, pt >> 1)[bank_index(2 * i + (pt & 1u), half)] = zero();
          }
        } else if constexpr (Mode == 2 || Mode == 3) {
          bool lane_nz = false;
          if (valid && pt >= 4u && pt < 8u) {
            const unsigned leg = (pt - 4u) >> 1;
            const unsigned side_b = (pt - 4u) & 1u;
            const F128* src_b = (Mode == 2) ? bits_r1_buf(a, leg) : bits_r2_buf(a, leg);
            const uint64_t stride_b = uint64_t(1) << (a.log_t - (Mode - 1));
            const uint64_t base4 = 4 * i + 2 * side_b;
            const F128 ev = src_b[bank_index(base4, stride_b)];
            const F128 od = src_b[bank_index(base4 + 1, stride_b)];
            lane_nz = nonzero(ev) || nonzero(od);
            if (lane_nz) {
              const F128 df = f128_add(ev, od);
              bits_v = nonzero(df) ? f128_add(ev, mul(*a.draws[Mode - 1], df)) : ev;
            }
            if constexpr (Mode == 2) {
              if (a.log_t > 3) {
                const uint64_t dst_s = uint64_t(1) << (a.log_t - 2);
                bits_r2_buf(a, leg)[bank_index(2 * i + side_b, dst_s)] = bits_v;
              }
            } else {
              if (a.log_t > 4) {
                const uint64_t dst_s = uint64_t(1) << (a.log_t - 3);
                bits_r3_buf(a, leg)[bank_index(2 * i + side_b, dst_s)] = bits_v;
              }
            }
          }
          if (valid) {
            for (unsigned c = pt; c < a.chunks && !lane_nz; c += unsigned(P)) {
              if (!chunk_pair_all_zero<Mode>(a, c, i)) lane_nz = true;
            }
          }
          is_zero = valid && (pair_mask<P>(lane_nz, p_base) == 0u) && (low != 0u);
        }

        if constexpr (Mode >= 0 && Mode <= 3) {
          if (__any_sync(0xffffffffu, is_zero)) {
            accum_zero_pair_aux<P>(a, is_zero, low, lane, p_base, pt, sh.aux[warp]);
            if (!__any_sync(0xffffffffu, valid && !is_zero)) continue;
          }
        }

        const bool live = valid && !is_zero;

        // Phase 1B (before 1A so Mode 1 finishes reading sh.buf.rows before writing sh.buf.weights).
        if constexpr (Mode == 0) {
          const uint16_t* r16 = reinterpret_cast<const uint16_t*>(&sh.row_buf[warp][4 * pair_id]);
#pragma unroll 1
          for (unsigned leg = 0; leg < 2u; ++leg) {
            F128 b0 = zero(), b1 = zero();
            if (live) {
              if (use_smem_bits) {
                const unsigned n_live = leg ? live1 : live0;
                const unsigned off = leg ? live0 : 0u;
                for (unsigned idx = pt; idx < n_live; idx += unsigned(P)) {
                  const unsigned w = sh.word_id[leg][idx];
                  const unsigned m = sh.word_mask[leg][idx];
                  smem_bits_word_pair<P>(sh.bits_buf[off + idx], r16[w] & m, r16[16 + w] & m, b0,
                                         b1);
                }
              } else {
                bits_l1_pair_lane<false>(a, leg, r16, r16 + 16, pt, unsigned(P), b0, b1);
              }
            }
            b0 = pair_xor_reduce<P>(b0, p_base, pt);
            b1 = pair_xor_reduce<P>(b1, p_base, pt);
            if (live && pt == 4u + 2u * leg) bits_v = b0;
            if (live && pt == 5u + 2u * leg) bits_v = b1;
          }
        } else if constexpr (Mode == 1) {
          const uint16_t* r16 = reinterpret_cast<const uint16_t*>(&sh.buf[warp].rows[8 * pair_id]);
#pragma unroll 1
          for (unsigned leg = 0; leg < 2u; ++leg) {
#pragma unroll 1
            for (unsigned side_b = 0; side_b < 2u; ++side_b) {
              F128 a0 = zero(), d0 = zero();
              const uint16_t* base_r = r16 + 32u * side_b;
              if (live) {
                if (use_smem_bits) {
                  const unsigned n_live = leg ? live1 : live0;
                  const unsigned off = leg ? live0 : 0u;
                  for (unsigned idx = pt; idx < n_live; idx += unsigned(P)) {
                    const unsigned w = sh.word_id[leg][idx];
                    const unsigned m = sh.word_mask[leg][idx];
                    smem_bits_word_pair<P>(sh.bits_buf[off + idx], base_r[w] & m,
                                           (base_r[w] ^ base_r[16 + w]) & m, a0, d0);
                  }
                } else {
                  bits_l1_pair_lane<true>(a, leg, base_r, base_r + 16, pt, unsigned(P), a0, d0);
                }
              }
              a0 = pair_xor_reduce<P>(a0, p_base, pt);
              d0 = pair_xor_reduce<P>(d0, p_base, pt);
              if (live && pt == 4u + 2u * leg + side_b) {
                bits_v = nonzero(d0) ? f128_add(a0, mul(*a.draws[0], d0)) : a0;
                if (a.log_t > 2) {
                  const uint64_t half = uint64_t(1) << (a.log_t - 1);
                  bits_r1_buf(a, leg)[bank_index(2 * i + side_b, half)] = bits_v;
                }
              }
            }
          }
          __syncwarp();
        } else if constexpr (Mode == 4 || Mode == -1) {
          if (live && pt >= 4u && pt < 8u) {
            const unsigned leg = (pt - 4u) >> 1;
            const unsigned side_b = (pt - 4u) & 1u;
            const F128* src_b = (Mode == 4) ? bits_r3_buf(a, leg) : (a.src + leg * a.src_stride);
            const uint64_t stride_b =
                (Mode == 4) ? (uint64_t(1) << (a.log_t - 3)) : a.src_stride;
            const uint64_t base4 = 4 * i + 2 * side_b;
            const F128 ev = src_b[bank_index(base4, stride_b)];
            const F128 od = src_b[bank_index(base4 + 1, stride_b)];
            const F128 df = f128_add(ev, od);
            const F128 r_p = (Mode == 4) ? *a.draws[3] : *a.draws[a.round - 1];
            bits_v = nonzero(df) ? f128_add(ev, mul(r_p, df)) : ev;
            if (a.write) {
              a.dst[leg * a.dst_stride + bank_index(2 * i + side_b, a.dst_stride)] = bits_v;
            }
          }
        }
        accum_bits_aux<P>(bits_v, live, a, low, lane, p_base, pt, sh.aux[warp], mul);

        // Phase 1A: Load EqualityLow (5 lanes), compute Wb/Wr (10 lanes), save into weights[0..3].
        F128* pair_w = nullptr;
        if constexpr (Mode == 1) {
          pair_w = sh.buf[warp].weights[pair_id];
        } else {
          pair_w = sh.weights[warp][pair_id];
        }
        {
          F128 eq_lo = zero();
          if (live && pt < 5u) eq_lo = reinterpret_cast<const F128*>(equality_low(a) + low)[pt];
          const unsigned el_idx =
              (pt <= 1u) ? 3u : ((pt <= 3u || pt == 6u || pt == 7u) ? 1u : 2u);
          F128 el = shfl_lane(eq_lo, int(p_base + el_idx));
          const F128 bc3_1 = shfl_lane(eq_lo, int(p_base + 4u));
          if (pt == 1u) el = f128_add(el, bc3_1);
          F128 eq_prod = zero();
          if (live && pt < 10u) {
            F128 er = zero();
            if (pt <= 1u) er = tile.eq3_hi;
            else if (pt == 2u) er = tile.wb4_0;
            else if (pt == 3u) er = tile.wb4_d;
            else if (pt == 4u) er = tile.wb5_0;
            else if (pt == 5u) er = tile.wb5_d;
            else if (pt == 6u) er = tile.wr4_0;
            else if (pt == 7u) er = tile.wr4_d;
            else if (pt == 8u) er = tile.wr5_0;
            else er = tile.wr5_d;
            eq_prod = mul(el, er);
          }
          const unsigned sa = (pt < 2u) ? pt : (pt < 4u ? pt + 4u : 0u);
          const unsigned sb = (pt < 2u) ? (pt + 2u) : (pt < 4u ? pt + 6u : 0u);
          const unsigned sc = (pt < 2u) ? (pt + 4u) : 0u;
          const F128 va = shfl_lane(eq_prod, int(p_base + sa));
          const F128 vb = shfl_lane(eq_prod, int(p_base + sb));
          const F128 vc = shfl_lane(eq_prod, int(p_base + sc));
          if (live && pt < 4u) {
            F128 w = f128_add(va, vb);
            if (pt < 2u) {
              w = f128_add(w, vc);
              if (low == 0u) w = f128_add(w, tile.bc_carry);
            }
            pair_w[pt] = w;
          }
        }
        __syncwarp();

        // Round 11 -> 12 handoff: materialize unmodified E3, E5, Wb, Wr before Phase 2 mutates pair_w.
        if constexpr (Mode == -1) {
          if (a.round + 1 == kAnalyticRounds && live && pt < 4u) {
            const unsigned base_slot = kLeading + chunk_tables(a);
            F128 v0 = zero(), v1 = zero();
            if (pt == 0u) {
              const F128 q3 = equality_low(a)[low].q3;
              v0 = mul(q3, tile.e3_hi_c0);
              v1 = f128_add(v0, mul(q3, tile.e3_hi));
            } else if (pt == 1u) {
              const F128 q5 = equality_low(a)[low].q5;
              v0 = mul(q5, tile.e5_hi_c2);
              v1 = f128_add(v0, mul(q5, tile.e5_hi));
            } else if (pt == 2u) {
              v0 = pair_w[0];
              v1 = f128_add(v0, pair_w[1]);
            } else {
              v0 = pair_w[2];
              v1 = f128_add(v0, pair_w[3]);
            }
            put_pair(a, base_slot + pt, i, v0, v1);
          }
        }

        // Phase 2: Unified loop over Side 0 (Bytecode + Pos) and Side 1 (RAM).
#pragma unroll 1
        for (unsigned side = 0; side < 2u; ++side) {
          bool side_active = live;
          const unsigned raw_n = side ? a.ram : a.bytecode;
          const unsigned c_base = side ? a.bytecode : 0u;
          const unsigned n_pos = a.chunks - (a.bytecode + a.ram);
          const bool use_adj = (Mode == 0 && P == 10) && has_mirror_pairs<false>(a);
          const unsigned n_factors = use_adj ? ((raw_n + 1u) >> 1) : raw_n;
          F128 my_a = zero(), my_b = zero(), my_c = zero();

          if constexpr (Mode == 0) {
            const uint16_t* r16 = reinterpret_cast<const uint16_t*>(&sh.row_buf[warp][4 * pair_id]);
            InitialDigits l{0}, r{0};
            bool paired = false, has_chunk = false, is_pos = false;
            unsigned c = 0;
            bool lane_nz = false;
            if (live) {
              if (pt < n_factors) {
                c = use_adj ? (c_base + 2u * pt) : (c_base + pt);
                l = initial_digits_smem(a, c, i, r16, r16 + 16);
                paired = use_adj && (c + 1u < c_base + raw_n);
                if (paired) r = initial_digits_smem(a, c + 1u, i, r16, r16 + 16);
                lane_nz = ((l.xy | r.xy) != 0u);
                has_chunk = true;
              } else if (side == 0u && pt < n_factors + n_pos) {
                c = a.bytecode + a.ram + (pt - n_factors);
                l = initial_digits_smem(a, c, i, r16, r16 + 16);
                has_chunk = true;
                is_pos = true;
              }
            }
            if (side == 1u) {
              side_active = live && (pair_mask<P>(lane_nz, p_base) != 0u);
              if (__any_sync(0xffffffffu, live && !side_active)) {
                F128 nv = zero();
                if (live && !side_active && pt == 5u) nv = equality_low(a)[low].q4;
                if (live && !side_active && pt == 6u) nv = equality_low(a)[low].q5;
                warp_add_aux_vec<P>(nv, lane, sh.aux[warp]);
              }
              if (!__any_sync(0xffffffffu, side_active)) continue;
            }
            F128 lm0 = zero(), lm1 = zero(), lm2 = zero();
            if (side_active && has_chunk) {
              if (is_pos) {
                F128 x0 = zero(), x1 = zero();
                initial_values_fast(a, c, l, r16, mul, lm0, lm1, lm2, x0, x1);
              } else {
                initial_quad_from_digits(a, c, paired, l, r, r16, mul, lm0, lm1, lm2, my_a, my_b,
                                         my_c);
              }
            }
            if (__any_sync(0xffffffffu, nonzero(lm0)))
              warp_add_mirror<P>(lm0, 0u, side_active, a, low, lane, p_base, pt, sh.aux[warp], mul);
            if (__any_sync(0xffffffffu, nonzero(lm1)))
              warp_add_mirror<P>(lm1, 1u, side_active, a, low, lane, p_base, pt, sh.aux[warp], mul);
            if (__any_sync(0xffffffffu, nonzero(lm2)))
              warp_add_mirror<P>(lm2, 2u, side_active, a, low, lane, p_base, pt, sh.aux[warp], mul);
          } else if constexpr (Mode >= 1) {
            if (side == 1u) {
              bool lane_nz = false;
              if (live && pt < raw_n) lane_nz = !chunk_pair_all_zero<Mode>(a, c_base + pt, i);
              side_active = live && (pair_mask<P>(lane_nz, p_base) != 0u);
              if (__any_sync(0xffffffffu, live && !side_active)) {
                F128 nv = zero();
                if (live && !side_active && pt == 5u) nv = equality_low(a)[low].q4;
                if (live && !side_active && pt == 6u) nv = equality_low(a)[low].q5;
                warp_add_aux_vec<P>(nv, lane, sh.aux[warp]);
                if constexpr (Mode == 4) {
                  if (live && !side_active && a.write && pt < raw_n) {
                    const unsigned c = c_base + pt;
                    const unsigned digits = 1u << a.widths[c];
                    const F128* table = chunk_decode(a, 0) + source(a).chunk[c];
                    put_pair(a, kLeading + c, i, table[0], table[0]);
                    if (certified(a, c)) {
                      put_pair(a, kLeading + a.chunks + mirror_index(a, c), i, table[digits],
                               table[digits]);
                    }
                  }
                }
              }
              if (!__any_sync(0xffffffffu, side_active)) continue;
            }
            const unsigned n_tot = side ? raw_n : (raw_n + n_pos);
            F128 f0 = zero(), f1 = zero();
            F128 lm0 = zero(), lm1 = zero();
            bool can0 = true, can1 = true, need_slope = false;
            unsigned c = 0;
            if (side_active && pt < n_tot) {
              c = (pt < raw_n) ? (c_base + pt) : (a.bytecode + a.ram + (pt - raw_n));
              F128 c1 = zero();
              decode_chunk_r14<Mode>(a, c, i, mul, my_a, c1, f0, f1, lm0, lm1, can0, can1,
                                     need_slope);
              my_b = f128_add(my_a, c1);
            }
            if constexpr (Mode == 1) {
              if (__any_sync(0xffffffffu, nonzero(lm0)))
                warp_add_mirror<P>(lm0, 0u, side_active, a, low, lane, p_base, pt, sh.aux[warp],
                                   mul);
              if (__any_sync(0xffffffffu, nonzero(lm1)))
                warp_add_mirror<P>(lm1, 1u, side_active, a, low, lane, p_base, pt, sh.aux[warp],
                                   mul);
              if (__any_sync(0xffffffffu, side_active && pt < n_tot && need_slope)) {
                const F128 lm2 = (side_active && pt < n_tot && need_slope) ? mul(my_b, f0) : zero();
                warp_add_mirror<P>(lm2, 2u, side_active, a, low, lane, p_base, pt, sh.aux[warp],
                                   mul);
              }
            } else {
              const bool flip = side_active && pt < n_tot && certified(a, c);
              if (__any_sync(0xffffffffu, flip && !can0)) {
                const F128 t0 =
                    (flip && !can0) ? f128_add(mul(my_a, f0), a.scratch[kMirrorEndpoints + c])
                                    : zero();
                warp_add_mirror<P>(t0, 0u, side_active, a, low, lane, p_base, pt, sh.aux[warp],
                                   mul);
              }
              if (flip) f0 = f128_add(f0, f1);
              if (__any_sync(0xffffffffu, flip && !can1)) {
                const F128 t1 = (flip && !can1)
                                    ? f128_add(mul(f128_add(my_a, my_b), f1),
                                               a.scratch[kMirrorEndpoints + c])
                                    : zero();
                warp_add_mirror<P>(t1, 1u, side_active, a, low, lane, p_base, pt, sh.aux[warp],
                                   mul);
              }
              if (__any_sync(0xffffffffu, side_active && pt < n_tot && need_slope)) {
                const F128 t2 = (side_active && pt < n_tot && need_slope) ? mul(my_b, f0) : zero();
                warp_add_mirror<P>(t2, 2u, side_active, a, low, lane, p_base, pt, sh.aux[warp],
                                   mul);
              }
            }
          } else {
            // Mode == -1: analytic folded rounds 5..11.
            const unsigned n_tot = side ? raw_n : (raw_n + n_pos);
            F128 f0 = zero(), f1 = zero();
            bool flip = false;
            if (side_active && pt < n_tot) {
              const F128 r_p = *a.draws[a.round - 1];
              const unsigned c = (pt < raw_n) ? (c_base + pt) : (a.bytecode + a.ram + (pt - raw_n));
              {
                F128 c1 = zero();
                fold_pair(a, kLeading + c, i, r_p, mul, my_a, c1);
                put_pair(a, kLeading + c, i, my_a, c1);
                my_b = f128_add(my_a, c1);
              }
              flip = certified(a, c);
              if (flip) {
                const unsigned fslot = kLeading + a.chunks + mirror_index(a, c);
                fold_pair(a, fslot, i, r_p, mul, f0, f1);
                put_pair(a, fslot, i, f0, f1);
              }
            }
            warp_add_mirror<P>(flip ? mul(my_a, f0) : zero(), 0u, side_active, a, low, lane, p_base,
                               pt, sh.aux[warp], mul);
            if (flip) f0 = f128_add(f0, f1);
            warp_add_mirror<P>(flip ? mul(f128_add(my_a, my_b), f1) : zero(), 1u, side_active, a,
                               low, lane, p_base, pt, sh.aux[warp], mul);
            warp_add_mirror<P>((flip && nonzero(my_b) && nonzero(f0)) ? mul(my_b, f0) : zero(), 2u,
                               side_active, a, low, lane, p_base, pt, sh.aux[warp], mul);
          }

          constexpr bool kQuad = (Mode == 0 && P == 10);
          const bool varies =
              side_active && pt < n_factors && (nonzero(my_b) || (kQuad && nonzero(my_c)));
          unsigned var_mask = pair_mask<P>(varies, p_base);
          unsigned const_mask =
              pair_mask<P>(side_active && pt < n_factors && !varies, p_base);
          cap_const_mask(const_mask, var_mask, 6u);
          accumulate_side<P, kQuad>(side_active, lane, p_base, pt, const_mask, var_mask, my_a, my_b,
                                    my_c, pair_w + 2u * side, sh.acc[warp], mul);
        }
        __syncwarp();
      }

      flush_tile_aux<P>(tile, source(a).zero_prod, lane, sh.aux[warp], sh.acc[warp], mul);
      F128 sv = active ? smem_acc_reduce(sh.acc[warp], lane) : zero();
      {
        const unsigned src1 = (lane < unsigned(P)) ? (lane + unsigned(P)) : 0u;
        const F128 p1 = shfl_lane(sv, int(src1));
        if (lane < unsigned(P)) sv = f128_add(sv, p1);
        if constexpr (P == 10) {
          const unsigned src2 = (lane < unsigned(P)) ? (lane + 20u) : 0u;
          const F128 p2 = shfl_lane(sv, int(src2));
          if (lane < unsigned(P)) sv = f128_add(sv, p2);
        }
      }
      if (lane < unsigned(P)) sh.block_evals[warp][lane] = f128_add(sh.block_evals[warp][lane], sv);
    }
  } else {
    // Mode == -2: Fully folded rounds (a.round >= kAnalyticRounds).
    const uint64_t total_warps = (a.pairs + kPairsPerWarp - 1) / kPairsPerWarp;
    smem_acc_zero(sh.acc[warp], lane);
    __syncwarp();

    for (uint64_t w_idx = uint64_t(blockIdx.x) * kWarps + warp; w_idx < total_warps;
         w_idx += uint64_t(gridDim.x) * kWarps) {
      const uint64_t i = w_idx * kPairsPerWarp + pair_id;
      const bool live = active && (i < a.pairs);

      // Fold E3, E5, Wb, Wr (lanes 0..3) and Bits A3, A5 (lanes 4..5) into sh.w_folded.
      if (live && pt < 6u) {
        const F128 r_p = *a.draws[a.round - 1];
        const unsigned eq_base = kLeading + chunk_tables(a);
        const unsigned slot = (pt < 4u) ? (eq_base + pt) : (pt - 4u);
        F128 v0 = zero(), v1 = zero();
        fold_pair(a, slot, i, r_p, mul, v0, v1);
        put_pair(a, slot, i, v0, v1);
        sh.w_folded[warp][pair_id][2u * pt] = v0;
        sh.w_folded[warp][pair_id][2u * pt + 1u] = f128_add(v0, v1);
      }
      if (live && pt < 3u) sh.mir[warp][pair_id][pt] = zero();
      __syncwarp();

#pragma unroll 1
      for (unsigned side = 0; side < 2u; ++side) {
        const unsigned raw_n = side ? a.ram : a.bytecode;
        const unsigned c_base = side ? a.bytecode : 0u;
        const unsigned n_pos = a.chunks - (a.bytecode + a.ram);
        const unsigned n_tot = side ? raw_n : (raw_n + n_pos);
        F128 my_a = zero(), my_b = zero(), f0 = zero(), f1 = zero();
        bool flip = false;
        if (live && pt < n_tot) {
          const F128 r_p = *a.draws[a.round - 1];
          const unsigned c = (pt < raw_n) ? (c_base + pt) : (a.bytecode + a.ram + (pt - raw_n));
          {
            F128 c1 = zero();
            fold_pair(a, kLeading + c, i, r_p, mul, my_a, c1);
            put_pair(a, kLeading + c, i, my_a, c1);
            my_b = f128_add(my_a, c1);
          }
          flip = certified(a, c);
          if (flip) {
            const unsigned fslot = kLeading + a.chunks + mirror_index(a, c);
            fold_pair(a, fslot, i, r_p, mul, f0, f1);
            put_pair(a, fslot, i, f0, f1);
          }
        }
        {
          const F128 t0 = pair_xor_reduce<P>(flip ? mul(my_a, f0) : zero(), p_base, pt);
          if (live && pt == 0u) sh.mir[warp][pair_id][0] = f128_add(sh.mir[warp][pair_id][0], t0);
        }
        if (flip) f0 = f128_add(f0, f1);
        {
          const F128 t1 =
              pair_xor_reduce<P>(flip ? mul(f128_add(my_a, my_b), f1) : zero(), p_base, pt);
          if (live && pt == 1u) sh.mir[warp][pair_id][1] = f128_add(sh.mir[warp][pair_id][1], t1);
        }
        {
          const F128 t2 = pair_xor_reduce<P>(
              (flip && nonzero(my_b) && nonzero(f0)) ? mul(my_b, f0) : zero(), p_base, pt);
          if (live && pt == 2u) sh.mir[warp][pair_id][2] = f128_add(sh.mir[warp][pair_id][2], t2);
        }

        const bool varies = live && pt < raw_n && nonzero(my_b);
        unsigned var_mask = pair_mask<P>(varies, p_base);
        unsigned const_mask = pair_mask<P>(live && pt < raw_n && !varies, p_base);
        cap_const_mask(const_mask, var_mask, 6u);
        accumulate_side<P, false>(live, lane, p_base, pt, const_mask, var_mask, my_a, my_b, zero(),
                                  &sh.w_folded[warp][pair_id][4u + 2u * side], sh.acc[warp], mul);
      }
      // E3*(A3+mirror) + E5*A5 directly into sh.acc (0 shuffles!).
      __syncwarp();
      if (live) {
        {
          const F128 m0 = sh.mir[warp][pair_id][0];
          const F128 m1 = sh.mir[warp][pair_id][1];
          const F128 m2 = sh.mir[warp][pair_id][2];
          const F128 p0 = f128_add(sh.w_folded[warp][pair_id][8], m0);
          const F128 p1 =
              f128_add(sh.w_folded[warp][pair_id][9], f128_add(f128_add(m0, m1), m2));
          smem_acc_add_prod(
              sh.acc[warp], lane, eval_quad(pt, p0, p1, m2),
              eval_line(pt, sh.w_folded[warp][pair_id][0], sh.w_folded[warp][pair_id][1]), mul);
        }
        smem_acc_add_prod(
            sh.acc[warp], lane,
            eval_line(pt, sh.w_folded[warp][pair_id][10], sh.w_folded[warp][pair_id][11]),
            eval_line(pt, sh.w_folded[warp][pair_id][2], sh.w_folded[warp][pair_id][3]), mul);
      }
      __syncwarp();
    }
    F128 sv = active ? smem_acc_reduce(sh.acc[warp], lane) : zero();
    {
      const unsigned src1 = (lane < unsigned(P)) ? (lane + unsigned(P)) : 0u;
      const F128 p1 = shfl_lane(sv, int(src1));
      if (lane < unsigned(P)) sv = f128_add(sv, p1);
      if constexpr (P == 10) {
        const unsigned src2 = (lane < unsigned(P)) ? (lane + 20u) : 0u;
        const F128 p2 = shfl_lane(sv, int(src2));
        if (lane < unsigned(P)) sv = f128_add(sv, p2);
      }
    }
    if (lane < unsigned(P)) sh.block_evals[warp][lane] = sv;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    for (unsigned k = 0; k < unsigned(P); ++k) {
      F128 sum = sh.block_evals[0][k];
#pragma unroll
      for (unsigned w = 1; w < kWarps; ++w) sum = f128_add(sum, sh.block_evals[w][k]);
      a.scratch[blockIdx.x * unsigned(P) + k] = sum;
    }
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(
        *reinterpret_cast<unsigned*>(a.scratch + kCounter));
    sh.last = counter.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
  }
  __syncthreads();
  if (!sh.last) return;

  F128* const final_evals = reinterpret_cast<F128*>(&sh.acc[0]);
#pragma unroll 1
  for (unsigned k = 0; k < unsigned(P); ++k) {
    F128 total = zero();
    for (unsigned b = threadIdx.x; b < gridDim.x; b += kBlockThreads) {
      const ulonglong2 partial =
          __ldcg(reinterpret_cast<const ulonglong2*>(&a.scratch[b * unsigned(P) + k]));
      total = f128_add(total, F128{partial.x, partial.y});
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      total = f128_add(total, bjc::shuffle_xor(total, offset));
    if (lane == 0) sh.block_evals[warp][0] = total;
    __syncthreads();
    if (threadIdx.x == 0) {
      F128 sum = sh.block_evals[0][0];
#pragma unroll
      for (unsigned w = 1; w < kWarps; ++w) sum = f128_add(sum, sh.block_evals[w][0]);
      final_evals[k] = sum;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    newton_interpolate<P>(final_evals, mul);
    if constexpr (Mode >= 0) {
      const EqualityHeader& hdr = *equality_header(a);
      const F128 c_e3 = mul(a.scratch[kMirrorEndpoints + kMirrorChunks], hdr.e3);
      final_evals[0] = f128_add(final_evals[0], mul(c_e3, one_plus(hdr.c0)));
      final_evals[1] = f128_add(final_evals[1], c_e3);
    }
    for (unsigned k = 0; k <= a.degree; ++k) a.out[wire::slot(k, a.degree)] = final_evals[k];
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(
        *reinterpret_cast<unsigned*>(a.scratch + kCounter));
    counter.store(0, cuda::memory_order_relaxed);
  }
}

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

template <int P>
int launch_native_round(const Args& a, cudaStream_t stream) {
  constexpr unsigned kPairsPerWarp = P == 10 ? 3u : 2u;
  uint64_t warps;
  if (a.round < natives::kAnalyticRounds) {
    const unsigned low_bits = natives::equality_low_bits(a);
    const unsigned width = 1u << low_bits;
    const unsigned tile_shift = width >= 32u ? 3u : 0u;
    warps = (a.pairs >> low_bits) << tile_shift;
  } else {
    warps = (a.pairs + kPairsPerWarp - 1) / kPairsPerWarp;
  }
  uint64_t blocks = (warps + kWarps - 1) / kWarps;
  if (blocks == 0) blocks = 1;
  if (blocks > kMaxBlocks) blocks = kMaxBlocks;
  const unsigned grid = unsigned(blocks);

  if (!a.decoded) {
    if (a.round >= natives::kAnalyticRounds)
      natives::round_kernel<-2, P><<<grid, kBlockThreads, 0, stream>>>(a, multiplier());
    else
      natives::round_kernel<-1, P><<<grid, kBlockThreads, 0, stream>>>(a, multiplier());
  } else if (a.round == 0) {
    natives::round_kernel<0, P><<<grid, kBlockThreads, 0, stream>>>(a, multiplier());
  } else if (a.round == 1) {
    natives::round_kernel<1, P><<<grid, kBlockThreads, 0, stream>>>(a, multiplier());
  } else if (a.round == 2) {
    natives::round_kernel<2, P><<<grid, kBlockThreads, 0, stream>>>(a, multiplier());
  } else if (a.round == 3) {
    natives::round_kernel<3, P><<<grid, kBlockThreads, 0, stream>>>(a, multiplier());
  } else if (a.round == 4) {
    natives::round_kernel<4, P><<<grid, kBlockThreads, 0, stream>>>(a, multiplier());
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int bjg_natives_round(const Args* args, void* stream) {
  if (args->degree <= natives::kProjectedDegree)
    return launch_native_round<10>(*args, cudaStream_t(stream));
  if (args->degree <= natives::kMaxDegree)
    return launch_native_round<14>(*args, cudaStream_t(stream));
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

extern "C" int bjg_natives_add_round(F128* out, const F128* source, unsigned degree,
                                     unsigned source_degree, void* stream) {
  natives::add_round_kernel<<<1, source_degree + 1, 0, cudaStream_t(stream)>>>(out, source, degree,
                                                                               source_degree);
  return cudaGetLastError();
}

extern "C" int bjg_natives_scale_round(const F128* coefficient, const F128* challenge, F128* weight,
                                       F128* out, uint64_t claim_lo, uint64_t claim_hi,
                                       void* stream) {
  natives::ScaleRound args{coefficient, challenge, weight, out, {claim_lo, claim_hi}};
  natives::scale_round_kernel<<<1, 1, 0, cudaStream_t(stream)>>>(args, multiplier());
  return cudaGetLastError();
}
