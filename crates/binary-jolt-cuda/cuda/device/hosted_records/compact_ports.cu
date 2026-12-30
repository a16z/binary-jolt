// CUDA device kernels and launchers for the compact port kernels.

#include "../launch.cuh"
#include "compact_ports.cuh"

namespace bjg {
namespace compact_ports {

using namespace bjc::compact_ports;

constexpr unsigned kWarpSize = 32;
static_assert(kCompactPortStride == kWarpSize);
__device__ __forceinline__ bool device_faulted(uint32_t* fault) {
  return fault != nullptr && atomicAdd(fault, 0u) != 0u;
}

// Another block can latch a fault between lane reads. Exit together before barriers or shuffles.
__device__ __forceinline__ bool block_faulted(uint32_t* fault) {
  return __syncthreads_or(threadIdx.x == 0u && device_faulted(fault)) != 0;
}

__device__ __forceinline__ void device_latch(uint32_t* fault) {
  if (fault != nullptr) atomicOr(fault, 1u);
}

// 1. `port_dict_fold`: binds one lane round (eq_lane + foldable ConstLane/DictPtr/MultiPtr jobs),
//    binds one record round (Tile + SplitEq prefix), or when `round == kCompactNone` expands
//    SplitEq suffix pyramids in place inside `pub_tables` (`fold_state`).
__global__ void __launch_bounds__(kBlockThreads)
    port_dict_fold_kernel(CompactDictFoldArgs a, uint64_t zero) {
  if (device_faulted(a.fault)) return;
  if (a.round == kCompactNone) {
    if (a.fold_state == nullptr || a.meta == nullptr) {
      if (global_thread() == 0) device_latch(a.fault);
      return;
    }
    if (blockIdx.x >= a.fold_job_count) return;
    const uint32_t* w = a.meta + a.fold_jobs_at + uint64_t(blockIdx.x) * 4ull;
    const uint32_t u_off = w[0];
    const uint32_t dst_off = w[1];
    const uint32_t n = w[2];
    const uint32_t flags = w[3];
    if (n > 16u || flags != 1u) {
      if (threadIdx.x == 0u) device_latch(a.fault);
      return;
    }
    const unsigned tid = threadIdx.x;
    const uint32_t base_off = (1u << (n + 1u)) - 2u;
    if (tid == 0u) a.fold_state[dst_off + base_off] = {1, 0};
    __syncthreads();
    for (uint32_t step = 0u; step < n; ++step) {
      const uint32_t k = n - 1u - step;
      const bjc::F128 uk = a.fold_state[u_off + k];
      const uint32_t parent_len = 1u << step;
      const uint32_t parent_off = (1u << (n + 1u)) - (1u << (step + 1u));
      const uint32_t level_off = (1u << (n + 1u)) - (1u << (step + 2u));
      for (uint32_t i = tid; i < parent_len; i += blockDim.x) {
        const bjc::F128 p = a.fold_state[dst_off + parent_off + i];
        const bjc::F128 hi = bjc::f128_mul(p, uk, zero);
        a.fold_state[dst_off + level_off + 2u * i] = bjc::f128_add(p, hi);
        a.fold_state[dst_off + level_off + 2u * i + 1u] = hi;
      }
      __syncthreads();
    }
    return;
  }
  if (a.lane_bits > kCompactMaxLaneBits || a.record_bits > kCompactMaxRecordBits ||
      a.round >= a.lane_bits + a.record_bits || a.fold_state == nullptr ||
      a.challenge == nullptr ||
      (a.round < a.lane_bits && a.fold_job_count != 0u && a.meta == nullptr) ||
      (a.round >= a.lane_bits && a.split_eq_count != 0u &&
       (a.meta == nullptr || a.pub_tables == nullptr))) {
    if (global_thread() == 0) device_latch(a.fault);
    return;
  }
  const bjc::F128 challenge = *a.challenge;
  if (a.round < a.lane_bits) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      eq_lane_advance(a.fold_state, a.round, challenge, zero);
      a.fold_state[kStateTileMetaOffset].hi += 1ull;
    }
    const uint64_t total_slots = uint64_t(a.fold_job_count) * kCompactMaxChunkRadix;
    for (uint64_t work = global_thread(); work < total_slots; work += grid_stride()) {
      const uint32_t j = static_cast<uint32_t>(work / kCompactMaxChunkRadix);
      const uint32_t digit = static_cast<uint32_t>(work % kCompactMaxChunkRadix);
      const uint32_t* w = a.meta + a.fold_jobs_at + uint64_t(j) * 4ull;
      const CompactFoldJob job{w[0], w[1], w[2], w[3]};
      if (job.radix > kCompactMaxChunkRadix || job.lane_start > job.lane_end ||
          job.lane_end > a.lane_bits) {
        device_latch(a.fault);
        break;
      }
      if (digit < job.radix && a.round >= job.lane_start && a.round < job.lane_end) {
        fold_lane_digit(a.fold_state, job, digit, a.round, challenge, zero);
      }
    }
  } else {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      const uint32_t k = a.round - a.lane_bits;
      if (a.has_tile != 0u) {
        tile_advance(a.fold_state, challenge, zero);
      }
      if (a.split_eq_count != 0u) {
        split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count, k,
                         challenge, zero);
      }
      a.fold_state[kStateTileMetaOffset].hi += 1ull;
    }
  }
}

// Each block owns a single member. A column line is shared by all its samples.
// Input, sample and partial indices are independent of the other members' degrees.
constexpr unsigned kPanelBytes = 16384;
constexpr unsigned kMaxBlockBytes = 48 * 1024;
constexpr unsigned kPairRecords = 4;

// The first n binary polynomials are an interpolation set over F2[t].
// Extending it by t_n scales each old basis value by (x+t_n)/(t_i+t_n).
// All quotients through 32 points are exact and fit in 27 bits. Verify
// divisibility at compile time rather than doing field inversions at runtime.
__host__ __device__ constexpr unsigned weight_base(unsigned n) {
  return n * (n - 1) * (97 - 2 * n) / 6;
}

struct KnotWeights {
  uint32_t data[weight_base(32)]{};
  bool valid = true;

  constexpr KnotWeights() {
    for (unsigned x = 1; x < 32; ++x) {
      uint32_t row[32]{};
      for (unsigned n = 1; n <= x; ++n) {
        unsigned last = 1;
        for (unsigned i = 0; i + 1 < n; ++i) {
          unsigned factor = x ^ (n - 1);
          uint32_t dividend = 0;
          for (unsigned b = 0; factor; ++b, factor >>= 1)
            if (factor & 1) dividend ^= row[i] << b;
          const unsigned divisor = i ^ (n - 1);
          unsigned q = 0;
          for (unsigned b = 0; b < 32 && dividend; ++b) {
            const unsigned bit = 1u << b;
            if ((dividend & bit) == 0) continue;
            unsigned low = divisor & -divisor;
            if (bit < low) valid = false;
            const unsigned digit = bit / low;
            q ^= digit;
            dividend ^= divisor * digit;
          }
          if (dividend || q >= (1u << 27)) valid = false;
          row[i] = q;
          last ^= q;
        }
        row[n - 1] = last;
        for (unsigned i = 0; i < n; ++i)
          data[weight_base(n) + n * (x - n) + i] = row[i];
      }
    }
  }
};

static_assert(KnotWeights{}.valid);
__device__ const KnotWeights knot_weights{};

struct PanelSlots {
  bjc::F128* base;
  unsigned stride;
  unsigned width;
  unsigned sample;
  unsigned x;

  __device__ __forceinline__ bjc::F128 read(unsigned slot, unsigned d, unsigned point) const {
    const auto* row = base + slot * blockDim.x;
    if (!d) return row[0];
    if (d + 1 >= width) return row[sample * stride];
    if (point <= d) return row[point * stride];
    if (d == 1) return interp_small_sample(row[0], row[stride], point);

    const unsigned n = d + 1;
    const auto* coefficients = knot_weights.data + weight_base(n) + n * (point - n);
    uint64_t lo = 0, hi = 0, top = 0;
    for (unsigned j = 0; j < n; ++j) {
      const auto v = row[j * stride];
      const uint64_t c = coefficients[j];
      lo = bjc::clmad_lo(v.lo, c, lo);
      hi = bjc::clmad_hi(v.lo, c, hi);
      hi = bjc::clmad_lo(v.hi, c, hi);
      top = bjc::clmad_hi(v.hi, c, top);
    }
    return {lo ^ top ^ (top << 1) ^ (top << 2) ^ (top << 7), hi};
  }

  __device__ __forceinline__ void set(unsigned slot, bjc::F128 v) {
    base[slot * blockDim.x + sample * stride] = v;
  }
};

template <unsigned Samples>
struct PanelLines {
  const bjc::F128* data;
  unsigned pairs;

  __device__ __forceinline__ bjc::F128 eval(unsigned col, unsigned x) const {
    const bjc::F128* p = data + 2 * col * pairs;
    return interp_delta_small<Samples>(p[0], p[pairs], x);
  }
};

__device__ __forceinline__ bool check_member(const CompactFamilyRoundArgs& a,
                                              const CompactMemberProg& prog, unsigned slots) {
  bool bad = prog.width == 0u || prog.width > a.max_width || prog.columns > a.num_cols ||
             (prog.num_ops && prog.result_slot >= slots);
  for (unsigned pc = threadIdx.x; pc < prog.num_ops; pc += blockDim.x) {
    const uint32_t* inst = a.meta + prog.ops_at + 2u * pc;
    const unsigned w = inst[0], op = w & 255u, arg = inst[1];
    const unsigned dst = (w >> 8) & 255u, lhs = (w >> 16) & 255u, rhs = w >> 24;
    bad |= op > kOpLoadOne || dst >= slots;
    if (op == kOpAdd || op == kOpMul) bad |= rhs >= slots;
    if (op >= kOpAdd && op <= kOpFmaConst) bad |= lhs >= slots;
    if (op == kOpLoadCol || op == kOpMulCol || op == kOpAddCol) bad |= arg >= prog.columns;
    if (op == kOpGroupFlagsPrefix) {
      if (rhs < 2u || rhs > kCompactMaxGroupFlags) return false;
      const unsigned eq = a.meta[arg];
      bad |= eq != kCompactNone && eq >= prog.columns;
      for (unsigned i = 0; i < rhs; ++i) bad |= a.meta[arg + 2 + i] >= prog.columns;
    }
  }
  return !bad;
}

enum class Phase { Lane, Initial, Folded };

template <Phase phase>
__device__ __noinline__ bool load_panel(const CompactFamilyRoundArgs& a,
                                         const CompactMemberProg& prog, uint64_t start,
                                         uint64_t end, unsigned step, unsigned pairs,
                                         DecodedRecord* records, bjc::F128* lines, uint64_t zero) {
  const bjc::F128* lut = a.word_lut_offset == kCompactNone ? nullptr : a.pub_tables + a.word_lut_offset;
  bool bad = false;
  const unsigned tid = threadIdx.x;
  if constexpr (phase != Phase::Folded) {
    if (tid < pairs && start + tid * step < end)
      bad = !validate_pair_records<phase != Phase::Lane>(a, start + tid * step,
                                                         records + kPairRecords * tid);
    if (__syncthreads_or(bad)) return false;
  }
  for (unsigned work = tid; work < prog.columns * pairs; work += blockDim.x) {
    const unsigned i = work / pairs;
    const unsigned j = work - i * pairs;
    const uint64_t pair = start + j * step;
    if (pair >= end) continue;
    const unsigned id = cp_ldg32(a.meta + prog.columns_at + i);
    if (id >= a.num_cols) {
      bad = true;
      continue;
    }
    const auto col = load_col_desc(a.meta, a.cols_at, id);
    if (col.kind > kFactorRankWeight) {
      bad = true;
      continue;
    }
    const auto* row = records + j * kPairRecords;
    bjc::F128 lo{}, hi{};
    bool varying;
    const unsigned lane_rem = phase == Phase::Lane ? a.source.lane_bits - 1 - a.round : 0;
    const bool suffix = prog.tail == kAffine && end < a.pairs && pair + (1u << lane_rem) >= end;
    if constexpr (phase == Phase::Lane) {
      varying = eval_col_endpoints_lane(a, col, lut, pair, row, &bad, &lo, &hi, suffix, zero);
    } else {
      varying = eval_col_endpoints_record<phase == Phase::Folded>(
          a, col, lut, pair, row, &bad, &lo, &hi, suffix, zero);
    }
    lines[2 * i * pairs + j] = lo;
    lines[(2 * i + 1) * pairs + j] = varying ? bjc::f128_add(lo, hi) : bjc::F128{};
  }
  return !bad;
}

template <unsigned Samples>
__device__ __noinline__ bjc::F128 contract_panel(const CompactFamilyRoundArgs& a,
                                                 const CompactMemberProg& prog,
                                                 PanelSlots slots, PanelLines<Samples> lines,
                                                 uint32_t mask, uint64_t zero) {
  for (unsigned i = 0; i < (a.max_slots ? a.max_slots : kCompactMaxSlots); ++i)
    slots.set(i, bjc::F128{});
  __syncwarp(mask);
  unsigned result_degree = 0;
  const auto* code = a.meta + prog.ops_at;
  for (unsigned pc = 0; pc < prog.num_ops; ++pc) {
    const unsigned ranks = cp_ldg32(a.meta + prog.knots_at + pc);
    const unsigned degree = ranks >> 10;
    const unsigned w = cp_ldg32(code + 2 * pc);
    const unsigned dst = (w >> 8) & 255;
    if (dst == prog.result_slot) result_degree = degree;
    bjc::F128 value{};
    const bool active = slots.sample <= degree;
    if (active) {
      const unsigned x = degree + 1 >= slots.width ? slots.x : slots.sample;
      const unsigned op = w & 255;
      const unsigned lhs = (w >> 16) & 255, rhs = w >> 24;
      const unsigned arg = cp_ldg32(code + 2 * pc + 1);
      if (op == kOpLoadCol) {
        value = lines.eval(arg, x);
      } else if (op == kOpLoadConst) {
        value = cp_ldg_f128(a.pub_tables + arg);
      } else if (op == kOpLoadOne) {
        value = {1, 0};
      } else if (op == kOpGroupFlagsPrefix) {
        const auto* payload = a.meta + arg;
        bjc::F128 prefix = lines.eval(payload[2], x);
        for (unsigned i = 1; i < rhs; ++i) {
          const auto flag = lines.eval(payload[2 + i], x);
          const auto term = bjc::f128_mul(flag, prefix, zero);
          const auto coeff = cp_ldg_f128(a.pub_tables + payload[1] + i - 1);
          value = bjc::f128_add(value, bjc::f128_mul(coeff, term, zero));
          prefix = bjc::f128_add(prefix, flag);
        }
        if (payload[0] != kCompactNone)
          value = bjc::f128_mul(value, lines.eval(payload[0], x), zero);
      } else {
        const auto left = slots.read(lhs, ranks & 31, x);
        const unsigned rd = (ranks >> 5) & 31;
        bjc::F128 right;
        if (op == kOpAdd || op == kOpMul)
          right = slots.read(rhs, rd, x);
        else if (op == kOpAddCol || op == kOpMulCol)
          right = lines.eval(arg, x);
        else
          right = cp_ldg_f128(a.pub_tables + arg);
        if (op == kOpAdd || op == kOpAddCol)
          value = bjc::f128_add(left, right);
        else
          value = bjc::f128_mul(left, right, zero);
        if (op == kOpFmaConst) value = bjc::f128_add(value, slots.read(dst, rd, x));
      }
    }
    // An in-place result must not overwrite another knot's input.
    __syncwarp(mask);
    if (active) slots.set(dst, value);
    __syncwarp(mask);
  }
  return slots.read(prog.result_slot, result_degree, slots.x);
}

template <Phase phase, unsigned Samples>
__global__ void __launch_bounds__(96, 2)
    port_family_round_kernel(const __grid_constant__ CompactFamilyRoundArgs a,
                             unsigned bytes, uint64_t zero) {
  extern __shared__ __align__(16) bjc::F128 storage[];
  const unsigned tid = threadIdx.x;
  const unsigned member = blockIdx.y;
  const auto prog = load_member_prog(a.meta, a.members_at, member);
  const unsigned slots = a.max_slots ? a.max_slots : kCompactMaxSlots;
  const bool skip = compact_skip_sample_one(a.max_active_cols);
  const unsigned width = compact_eval_width(prog.width, skip);
  const unsigned slot_fields = blockDim.x * slots;
  const unsigned stride = 2u * sizeof(bjc::F128) * prog.columns + kPairRecords * sizeof(DecodedRecord);
  const unsigned capacity = (bytes - slot_fields * sizeof(bjc::F128)) / stride;
  const unsigned warps = min(capacity, blockDim.x / kWarpSize);
  const unsigned per_warp = min(capacity / max(1u, warps), kWarpSize / max(1u, width));
  const unsigned pairs = warps * per_warp;
  bool bad = !pairs || !source_dims_valid(a.source) || !check_member(a, prog, slots) ||
             (tid == 0 && device_faulted(a.fault));
  bad = __syncthreads_or(bad) != 0;
  bjc::F128 sum{};
  if (!bad) {
    bjc::F128* lines = storage + slot_fields;
    auto* records = reinterpret_cast<DecodedRecord*>(lines + 2 * pairs * prog.columns);
    const unsigned lane = tid % kWarpSize;
    const unsigned warp = tid / kWarpSize;
    const unsigned sample = lane / per_warp;
    const unsigned local = lane - sample * per_warp;
    const unsigned pair = warp * per_warp + local;
    PanelSlots panel{storage + warp * kWarpSize + local, per_warp, width, sample,
                     compact_eval_x(sample, skip && prog.width >= 2)};
    uint64_t end = live_pair_limit(a.source, a.round);
    if (prog.tail == kNonlinear) {
      end = a.pairs;
    } else if (end < a.pairs && prog.tail != kZero) {
      // Preserve every unbound lane. An odd number of records admits one
      // affine evaluation at the summed equalities, including its constant.
      const unsigned rem = phase == Phase::Lane ? a.source.lane_bits - 1 - a.round : 0;
      const uint64_t odd = ((a.pairs - end) >> rem) & 1;
      end += (prog.tail == kConstant ? odd : 2 - odd) << rem;
    }
    const bool stripe = a.pairs <= 64u;
    const unsigned step = stripe ? gridDim.x : 1u;
    const uint64_t first = stripe ? blockIdx.x : blockIdx.x * pairs;
    for (uint64_t start = first; start < end; start += pairs * gridDim.x) {
      const bool ok = load_panel<phase>(a, prog, start, end, step, pairs, records, lines, zero);
      if (__syncthreads_or(!ok)) {
        bad = true;
        break;
      }
      const bool active = warp < warps && sample < width && start + pair * step < end;
      const unsigned mask = __ballot_sync(0xffffffffu, active);
      if (active) {
        const auto value = contract_panel<Samples>(a, prog, panel, PanelLines<Samples>{lines + pair, pairs},
                                                   mask, zero);
        sum = bjc::f128_add(sum, value);
      }
      __syncthreads();
    }
  }
  storage[tid] = sum;
  __syncthreads();
  if (bad && tid == 0) device_latch(a.fault);
  if (tid < kCompactPortStride) {
    bjc::F128 total{};
    if (!bad && tid < width) {
      for (unsigned w = 0; w < warps; ++w)
        for (unsigned j = 0; j < per_warp; ++j)
          total = bjc::f128_add(total, storage[w * kWarpSize + tid * per_warp + j]);
    }
    a.partials[(uint64_t(member) * a.blocks + blockIdx.x) * kCompactPortStride + tid] = total;
  }
}

constexpr uint32_t kMatColChunk = 16u;

// 3. `port_materialize_fold2`: materializes Bank A (witness rows [0, active_live_rows) and full
//    pushed rows [0, 2^{m - fold_steps})) for fold_steps == min(m, 2), and advances Tile & SplitEq.
__global__ void __launch_bounds__(kBlockThreads)
    port_materialize_fold2_kernel(CompactMaterializeFold2Args a, uint64_t zero) {
  static_assert(kBlockThreads == kCompactWordLutFields);
  __shared__ bjc::F128 word_lut[kCompactWordLutFields];
  __shared__ CompactColDesc s_cols[kMatColChunk];
  __shared__ unsigned init_bad;

  if (threadIdx.x == 0) {
    init_bad = 0u;
    if (device_faulted(a.fault)) {
      init_bad = 1u;
    } else if (!source_dims_valid(a.source) ||
               !materialize_fold_steps_valid(a.source.record_bits, a.fold_steps) ||
               a.meta == nullptr || a.fold_state == nullptr ||
               ((a.num_witness_cols != 0u || a.num_pushed_cols != 0u) && a.dst_bank == nullptr) ||
               (a.fold_steps >= 1u && a.c0 == nullptr) ||
               (a.fold_steps == 2u && a.c1 == nullptr) ||
               (a.fold_steps != 0u && a.split_eq_count != 0u && a.pub_tables == nullptr) ||
               !bank_strides_fit(a.num_witness_cols,
                                 active_live_rows(a.source.live, a.fold_steps),
                                 a.dst_witness_stride, a.num_pushed_cols,
                                 pushed_domain_rows(a.source.record_bits, a.fold_steps),
                                 a.dst_pushed_stride) ||
               !materialize_src_pushed_valid(
                   a, pushed_domain_rows(a.source.record_bits, a.fold_steps))) {
      device_latch(a.fault);
      init_bad = 1u;
    }
  }
  __syncthreads();
  if (init_bad != 0u) return;

  const bool has_word_lut = (a.word_lut_offset != kCompactNone && a.pub_tables != nullptr);
  if (has_word_lut) {
    word_lut[threadIdx.x] = a.pub_tables[a.word_lut_offset + threadIdx.x];
    __syncthreads();
  }

  const bjc::F128* lut = has_word_lut ? word_lut : nullptr;
  const bjc::F128 c0 = (a.fold_steps >= 1u) ? *a.c0 : bjc::F128{0, 0};
  const bjc::F128 c1 = (a.fold_steps == 2u) ? *a.c1 : bjc::F128{0, 0};
  const bjc::F128 one_c0 = bjc::f128_add(bjc::F128{1, 0}, c0);
  const bjc::F128 one_c1 = bjc::f128_add(bjc::F128{1, 0}, c1);
  const bjc::F128 w00 = bjc::f128_mul(one_c0, one_c1, zero);
  const bjc::F128 w10 = bjc::f128_mul(c0, one_c1, zero);
  const bjc::F128 w01 = bjc::f128_mul(one_c0, c1, zero);
  const bjc::F128 w11 = bjc::f128_mul(c0, c1, zero);

  bool any_bad = false;
  const uint64_t j_tid = global_thread();
  const uint64_t j_stride = grid_stride();
  const uint64_t witness_rows = active_live_rows(a.source.live, a.fold_steps);

  if (a.num_witness_cols != 0u && witness_rows != 0ull) {
    // Decode each row's 1..4 records once and reuse them across `kMatColChunk` cached columns.
    const uint32_t c_start = blockIdx.y * kMatColChunk;
    const uint32_t c_end = (c_start + kMatColChunk < a.num_witness_cols) ? (c_start + kMatColChunk)
                                                                         : a.num_witness_cols;
    const uint32_t c_len = c_end - c_start;
    if (threadIdx.x < c_len) {
      const uint32_t c = c_start + threadIdx.x;
      const uint32_t col_idx = cp_ldg32(a.meta + a.witness_cols_at + c);
      const CompactColDesc col =
          (col_idx < a.num_cols) ? load_col_desc(a.meta, a.cols_at, col_idx) : CompactColDesc{};
      if (col_idx >= a.num_cols || !valid_bank_column(col, c, false)) {
        atomicOr(&init_bad, 1u);
      } else {
        s_cols[threadIdx.x] = col;
      }
    }
    __syncthreads();
    if (init_bad != 0u) {
      if (threadIdx.x == 0u) device_latch(a.fault);
      return;
    }
    const uint32_t rec_count = 1u << a.fold_steps;
    for (uint64_t j = j_tid; j < witness_rows && !any_bad; j += j_stride) {
      DecodedRecord recs[4]{};
      const uint32_t base = static_cast<uint32_t>(j << a.fold_steps);
      for (uint32_t t = 0u; t < rec_count; ++t) {
        if (base + t < a.source.live && !decode_record(a.source, base + t, &recs[t])) {
          any_bad = true;
          break;
        }
      }
      for (uint32_t ci = 0u; ci < c_len && !any_bad; ++ci) {
        const CompactColDesc col = s_cols[ci];
        bool bad = false;
        const bjc::F128 val = eval_materialize_row_cached<false>(
            a, col, lut, j, recs, w00, w10, w01, w11, c0, &bad, zero);
        if (bad) {
          any_bad = true;
          break;
        }
        a.dst_bank[uint64_t(col.bank_col) * a.dst_witness_stride + j] = val;
      }
    }
  } else if (blockIdx.y == 0u) {
    // Validate every live record even when num_witness_cols == 0 (e.g. m == 0, nu == 0).
    for (uint64_t g = j_tid; g < a.source.live; g += j_stride) {
      DecodedRecord tmp{};
      if (!decode_record(a.source, static_cast<uint32_t>(g), &tmp)) {
        any_bad = true;
        break;
      }
    }
  }

  // Pushed columns: always full domain 2^{m - fold_steps}, independent of live.
  if (blockIdx.y == 0u) {
    const uint64_t pushed_rows = pushed_domain_rows(a.source.record_bits, a.fold_steps);
    for (uint32_t p = 0u; p < a.num_pushed_cols && !any_bad; ++p) {
      const uint32_t col_idx = a.meta[a.pushed_cols_at + p];
      if (col_idx >= a.num_cols) {
        any_bad = true;
        break;
      }
      const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
      if (!valid_bank_column(col, p, true)) {
        any_bad = true;
        break;
      }
      const uint64_t dst_base = a.dst_pushed_base + uint64_t(col.bank_col) * a.dst_pushed_stride;
      for (uint64_t j = j_tid; j < pushed_rows && !any_bad; j += j_stride) {
        bool bad = false;
        const bjc::F128 val =
            (a.src_pushed_bank != nullptr)
                ? eval_materialize_pushed_from_bank(a, col, j, w00, w10, w01, w11, c0, c1, zero)
                : eval_materialize_row_cached<true>(a, col, lut, j, nullptr, w00, w10, w01, w11, c0,
                                                    &bad, zero);
        if (bad) {
          any_bad = true;
          break;
        }
        a.dst_bank[dst_base + j] = val;
      }
    }
  }

  if (any_bad) device_latch(a.fault);

  // Advance Tile & SplitEq for the newly bound record variable:
  // fold_steps == 1 binds k = 0 with c0; fold_steps == 2 binds k = 1 with c1.
  if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && a.fold_steps != 0u && !any_bad) {
    const uint32_t k = a.fold_steps - 1u;
    const bjc::F128 bound_c = (a.fold_steps == 1u) ? c0 : c1;
    if (a.has_tile != 0u) {
      tile_advance(a.fold_state, bound_c, zero);
    }
    if (a.split_eq_count != 0u) {
      split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count, k,
                       bound_c, zero);
    }
    a.fold_state[kStateTileMetaOffset].hi += 1ull;
  }
}

// 4. `port_pingpong_bind`: folds active Bank -> inactive Bank for record_round k >= 2
//    and advances Tile & SplitEq. Witness columns skip bank access when live == 0.
__device__ __forceinline__ bjc::F128 load_f128_opt(const bjc::F128* p, bool a16) {
  if (!a16) return *p;
  const ulonglong2 q = __ldg(reinterpret_cast<const ulonglong2*>(p));
  return {q.x, q.y};
}
__device__ __forceinline__ void store_f128_opt(bjc::F128* p, bjc::F128 v, bool a16) {
  if (a16) *reinterpret_cast<ulonglong2*>(p) = {v.lo, v.hi}; else *p = v;
}
__device__ __forceinline__ void fold_vec_warp_step(
    const ulonglong2* s, ulonglong2* d, uint64_t jw, bjc::F128 r, uint64_t zero) {
  const unsigned lane = threadIdx.x & 31u;
  const bool odd = (lane & 1u) != 0u;
  const ulonglong2 q0 = __ldg(s + 2ull * jw + lane), q1 = __ldg(s + 2ull * jw + 32ull + lane);
  const bjc::F128 f0{q0.x, q0.y}, f1{q1.x, q1.y};
  const bjc::F128 peer = bjc::shuffle_xor(odd ? f0 : f1, 1);
  const bjc::F128 out = fold_pair(odd ? peer : f0, odd ? f1 : peer, r, zero);
  d[jw + ((lane & 1u) << 4) + (lane >> 1)] = {out.lo, out.hi};
}
__device__ __forceinline__ void fold_col_vec(
    const bjc::F128* sc, bjc::F128* dc, uint64_t full_warps, uint64_t dst_rows, uint64_t src_limit,
    const CompactPingPongBindArgs* a, const CompactColDesc* col, bool a16, bjc::F128 r,
    uint64_t zero) {
  const unsigned lane = threadIdx.x & 31u;
  const uint64_t j_stride = grid_stride();
  uint64_t jw = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u);
  if (a16) {
    const auto* sv = reinterpret_cast<const ulonglong2*>(sc);
    auto* dv = reinterpret_cast<ulonglong2*>(dc);
    for (; jw < full_warps; jw += j_stride) fold_vec_warp_step(sv, dv, jw, r, zero);
  }
  for (; jw < dst_rows; jw += j_stride) {
    const uint64_t j = jw + lane;
    if (j < dst_rows) {
      const bjc::F128 v0 = load_f128_opt(sc + 2ull * j, a16);
      const bjc::F128 v1 = (col == nullptr || 2ull * j + 1ull < src_limit)
                               ? load_f128_opt(sc + 2ull * j + 1ull, a16)
                               : witness_tail(*col, a->pub_tables, a->meta, a->fold_state);
      store_f128_opt(dc + j, fold_pair(v0, v1, r, zero), a16);
    }
  }
}

template <bool FlatSmall>
__global__ void __launch_bounds__(kBlockThreads)
    port_pingpong_bind_kernel(CompactPingPongBindArgs a, uint64_t zero) {
  if (block_faulted(a.fault)) return;
  if (a.record_bits < 3u || a.record_bits > kCompactMaxRecordBits || a.record_round < 2u ||
      a.record_round >= a.record_bits || uint64_t(a.live) > (1ull << a.record_bits) ||
      a.meta == nullptr || a.fold_state == nullptr || a.challenge == nullptr ||
      (a.split_eq_count != 0u && a.pub_tables == nullptr) ||
      (((a.num_witness_cols != 0u && a.live != 0u) || a.num_pushed_cols != 0u) &&
       (a.src_bank == nullptr || a.dst_bank == nullptr))) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) device_latch(a.fault);
    return;
  }

  const uint64_t src_live = active_live_rows(a.live, a.record_round);
  const uint64_t dst_live = active_live_rows(a.live, a.record_round + 1u);
  const uint64_t dst_pushed = pushed_domain_rows(a.record_bits, a.record_round + 1u);
  if (!bind_strides_fit(a, src_live, dst_live, dst_pushed)) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) device_latch(a.fault);
    return;
  }

  const bjc::F128 r = *a.challenge;
  const bool a16 =
      ((reinterpret_cast<uintptr_t>(a.src_bank) | reinterpret_cast<uintptr_t>(a.dst_bank)) &
       15u) == 0u;
  bool any_bad = false;

  if constexpr (FlatSmall) {
    const uint64_t j_tid = global_thread(), j_stride = grid_stride();
    const uint64_t witness_total = uint64_t(a.num_witness_cols) * dst_live;
    for (uint64_t work = j_tid; work < witness_total; work += j_stride) {
      const uint32_t c = static_cast<uint32_t>(work / dst_live);
      const uint64_t j = work % dst_live;
      const uint32_t col_idx = a.meta[a.witness_cols_at + c];
      if (col_idx >= a.num_cols) { any_bad = true; break; }
      const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
      if (!valid_bank_column(col, c, false)) { any_bad = true; break; }
      const bjc::F128* sc = a.src_bank + uint64_t(col.bank_col) * a.src_witness_stride;
      const bjc::F128 v0 = load_f128_opt(sc + 2ull * j, a16);
      const bjc::F128 v1 = (2ull * j + 1ull < src_live)
                               ? load_f128_opt(sc + 2ull * j + 1ull, a16)
                               : witness_tail(col, a.pub_tables, a.meta, a.fold_state);
      store_f128_opt(a.dst_bank + uint64_t(col.bank_col) * a.dst_witness_stride + j,
                     fold_pair(v0, v1, r, zero), a16);
    }
    const uint64_t pushed_total = uint64_t(a.num_pushed_cols) * dst_pushed;
    for (uint64_t work = j_tid; work < pushed_total && !any_bad; work += j_stride) {
      const uint32_t p = static_cast<uint32_t>(work / dst_pushed);
      const uint64_t j = work % dst_pushed;
      const bjc::F128* sc = a.src_bank + a.src_pushed_base + uint64_t(p) * a.src_pushed_stride;
      store_f128_opt(a.dst_bank + a.dst_pushed_base + uint64_t(p) * a.dst_pushed_stride + j,
                     fold_pair(load_f128_opt(sc + 2ull * j, a16),
                               load_f128_opt(sc + 2ull * j + 1ull, a16), r, zero), a16);
    }
    if (blockIdx.x == 0u) any_bad = (__syncthreads_or(any_bad) != 0);
  } else {
    __shared__ CompactColDesc s_col;
    __shared__ unsigned s_bad;
    if (dst_live != 0ull) {
      const uint64_t full_warps = (src_live / 2ull) & ~31ull;
      for (uint32_t c = blockIdx.y; c < a.num_witness_cols; c += gridDim.y) {
        if (threadIdx.x == 0u) {
          s_bad = 0u;
          const uint32_t col_idx = a.meta[a.witness_cols_at + c];
          const CompactColDesc col = (col_idx < a.num_cols)
                                         ? load_col_desc(a.meta, a.cols_at, col_idx)
                                         : CompactColDesc{};
          if (col_idx >= a.num_cols || !valid_bank_column(col, c, false)) {
            s_bad = 1u;
          } else {
            s_col = col;
          }
        }
        __syncthreads();
        if (s_bad != 0u) { any_bad = true; break; }
        const CompactColDesc col = s_col;
        fold_col_vec(a.src_bank + uint64_t(col.bank_col) * a.src_witness_stride,
                     a.dst_bank + uint64_t(col.bank_col) * a.dst_witness_stride, full_warps,
                     dst_live, src_live, &a, &col, a16, r, zero);
        if (c + gridDim.y < a.num_witness_cols) __syncthreads();
      }
    }
    const uint64_t pushed_full = dst_pushed & ~31ull;
    for (uint32_t p = blockIdx.y; p < a.num_pushed_cols && !any_bad; p += gridDim.y) {
      fold_col_vec(a.src_bank + a.src_pushed_base + uint64_t(p) * a.src_pushed_stride,
                   a.dst_bank + a.dst_pushed_base + uint64_t(p) * a.dst_pushed_stride, pushed_full,
                   dst_pushed, 0ull, &a, nullptr, a16, r, zero);
    }
  }

  if (any_bad) device_latch(a.fault);

  if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && !any_bad) {
    if (a.has_tile != 0u) {
      tile_advance(a.fold_state, r, zero);
    }
    if (a.split_eq_count != 0u) {
      split_eq_advance(a.pub_tables, a.meta, a.fold_state, a.split_eq_at, a.split_eq_count,
                       a.record_round, r, zero);
    }
    a.fold_state[kStateTileMetaOffset].hi += 1ull;
  }
}

// 5. `port_sender_endpoint`: evaluates sender wire fields at (l*, g*), folding lane affine
//    constants and substituting witness tails when live == 0 without reading final_bank.
__global__ void __launch_bounds__(kBlockThreads)
    port_sender_endpoint_kernel(CompactSenderEndpointArgs a, uint64_t zero) {
  __shared__ unsigned bad_flag;
  if (threadIdx.x == 0) {
    bad_flag = 0u;
    if (device_faulted(a.fault)) {
      bad_flag = 1u;
    } else if (a.lane_bits > kCompactMaxLaneBits || a.meta == nullptr || a.fold_state == nullptr ||
               a.out == nullptr) {
      device_latch(a.fault);
      bad_flag = 1u;
    }
  }
  __syncthreads();
  if (bad_flag != 0u) {
    if (a.out != nullptr) {
      for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
        a.out[i] = {0, 0};
      }
    }
    return;
  }

  // Finish every warp's initialization check before reusing bad_flag for field errors.
  __syncthreads();
  bool local_bad = false;
  for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
    a.out[i] = eval_sender_field(a, i, &local_bad, zero);
  }
  if (local_bad) atomicOr(&bad_flag, 1u);
  __syncthreads();
  if (bad_flag != 0u) {
    if (threadIdx.x == 0) device_latch(a.fault);
    for (uint32_t i = threadIdx.x; i < a.num_fields; i += blockDim.x) {
      a.out[i] = {0, 0};
    }
  }
}

__global__ void port_prefix_windows_kernel(PortSourceDesc s, uint32_t* fault, uint64_t zero) {
  if (block_faulted(fault)) return;
  bool bad = false;
  port_weight_core(CpMul{zero}, CpAdd{}, CpReject{&bad}, s.prefix, s.prefix_slot, blockIdx.y,
                   blockIdx.x, 0u, false, s.prefix_fields, s.record_bits,
                   PrefixWindows<true>{s.windows, s.window_fields, threadIdx.x, zero});
  if (bad) device_latch(fault);
}

// Each (column, row) owns one destination. The stream orders reads from the opposite bank.
__global__ void __launch_bounds__(kBlockThreads)
    port_pushed_prebank_kernel(CompactPushedPrebankArgs a, uint64_t zero) {
  if (block_faulted(a.fault)) return;
  uint64_t dst_rows = 0ull;
  if (!pushed_prebank_valid(a, &dst_rows)) {
    if (global_thread() == 0) device_latch(a.fault);
    return;
  }
  const uint64_t total = uint64_t(a.num_pushed_cols) * dst_rows;
  if (total == 0ull) return;

  bool any_bad = false;
  if (a.operation == CompactPushedPrebankArgs::Op::Fold) {
    const bjc::F128 r = *a.challenge;
    const uint32_t shift = a.source.lane_bits + a.source.record_bits - 1u - a.round;
    const uint64_t mask = dst_rows - 1ull;
    const bool a16 =
        ((reinterpret_cast<uintptr_t>(a.src_bank) | reinterpret_cast<uintptr_t>(a.dst_bank)) &
         15u) == 0u;
    if (a16 && dst_rows >= 32ull) {
      for (uint64_t w = uint64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u); w < total;
           w += grid_stride()) {
        const uint32_t p = static_cast<uint32_t>(w >> shift);
        fold_vec_warp_step(
            reinterpret_cast<const ulonglong2*>(a.src_bank + uint64_t(p) * a.src_stride),
            reinterpret_cast<ulonglong2*>(a.dst_bank + uint64_t(p) * a.dst_stride), w & mask, r,
            zero);
      }
      return;
    }
    for (uint64_t work = global_thread(); work < total; work += grid_stride()) {
      const uint32_t p = static_cast<uint32_t>(work >> shift);
      const uint64_t j = work & mask;
      const bjc::F128* sc = a.src_bank + uint64_t(p) * a.src_stride;
      store_f128_opt(a.dst_bank + uint64_t(p) * a.dst_stride + j,
                     fold_pair(load_f128_opt(sc + 2ull * j, a16),
                               load_f128_opt(sc + 2ull * j + 1ull, a16), r, zero), a16);
    }
    return;
  }

  const uint32_t p = blockIdx.y;
  const uint32_t col_idx = cp_ldg32(a.meta + a.pushed_cols_at + p);
  if (col_idx >= a.num_cols) {
    device_latch(a.fault);
    return;
  }
  const CompactColDesc col = load_col_desc(a.meta, a.cols_at, col_idx);
  const uint32_t ls = col.lane_window & 0xffu;
  const uint32_t le = (col.lane_window >> 8) & 0xffu;
  if (!valid_bank_column(col, p, true) || ls != 0u || le != a.source.lane_bits) {
    device_latch(a.fault);
    return;
  }
  const uint32_t port = (col.lane_window >> 16) & 0xffu;
  const bool is_output = (col.lane_window >> 24) != 0u;
  for (uint64_t j = global_thread(); j < dst_rows; j += grid_stride()) {
    const bjc::F128 val = eval_pushed_prebank_init(a, port, is_output, j, &any_bad, zero);
    if (any_bad) break;
    a.dst_bank[uint64_t(p) * a.dst_stride + j] = val;
  }
  if (any_bad) device_latch(a.fault);
}

}  // namespace compact_ports
}  // namespace bjg

extern "C" int bjg_compact_port_dict_fold(const bjc::compact_ports::CompactDictFoldArgs* args,
                                          void* stream) {
  if (args == nullptr || args->fold_state == nullptr ||
      (args->round != bjc::compact_ports::kCompactNone && args->challenge == nullptr)) {
    return int(cudaErrorInvalidValue);
  }
  unsigned blocks = 1u;
  if (args->round == bjc::compact_ports::kCompactNone) {
    if (args->fold_job_count == 0u) return int(cudaSuccess);
    blocks = args->fold_job_count;
  } else {
    const uint64_t work = (args->round < args->lane_bits)
                              ? uint64_t(args->fold_job_count) *
                                    bjc::compact_ports::kCompactMaxChunkRadix
                              : 1ull;
    blocks = bjg::grid_for(work);
  }
  bjg::compact_ports::port_dict_fold_kernel<<<blocks, bjg::kBlockThreads, 0,
                                              static_cast<cudaStream_t>(stream)>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_family_round(const bjc::compact_ports::CompactFamilyRoundArgs* args,
                                             void* stream) {
  if (args == nullptr || args->blocks == 0u ||
      args->blocks > bjc::compact_ports::kCompactMaxBlocks || args->num_members == 0u ||
      args->num_members > bjc::compact_ports::kCompactMaxFusedMembers || args->max_width == 0u ||
      args->max_width > bjc::compact_ports::kCompactPortStride || args->partials == nullptr ||
      args->meta == nullptr || args->fold_state == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  using namespace bjg::compact_ports;
  const auto queue = static_cast<cudaStream_t>(stream);
  const auto& a = *args;
  const unsigned lane = a.source.lane_bits;
  if (a.round >= lane + a.source.record_bits ||
      (a.round == lane + 1u && !a.record_c0) || a.max_slots > kCompactMaxSlots)
    return int(cudaErrorInvalidValue);
  const unsigned slots = a.max_slots ? a.max_slots : kCompactMaxSlots;
  const unsigned columns = a.max_active_cols & ~kCompactFlagSkipSampleOne;
  const unsigned stride = 2 * sizeof(bjg::F128) * columns + kPairRecords * sizeof(DecodedRecord);
  const unsigned threads = a.max_width <= 4 ? 32u : (slots <= 8 ? 96u : 64u);
  const unsigned fixed = threads * slots * sizeof(bjg::F128);
  const unsigned panel = stride > kPanelBytes ? stride : kPanelBytes;
  const unsigned bytes = fixed + panel;
  if (bytes > kMaxBlockBytes) return int(cudaErrorInvalidConfiguration);
  const dim3 grid(a.blocks, a.num_members);
  if (a.round < lane) {
    if (a.max_width <= 4)
      port_family_round_kernel<Phase::Lane, 4><<<grid, threads, bytes, queue>>>(a, bytes, 0ull);
    else
      port_family_round_kernel<Phase::Lane, 32><<<grid, threads, bytes, queue>>>(a, bytes, 0ull);
  } else if (a.round < lane + 2u) {
    port_family_round_kernel<Phase::Initial, 32><<<grid, threads, bytes, queue>>>(a, bytes, 0ull);
  } else {
    port_family_round_kernel<Phase::Folded, 32><<<grid, threads, bytes, queue>>>(a, bytes, 0ull);
  }
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_materialize_fold2(
    const bjc::compact_ports::CompactMaterializeFold2Args* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      !bjc::compact_ports::materialize_fold_steps_valid(args->source.record_bits,
                                                        args->fold_steps)) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t witness_rows =
      bjc::compact_ports::active_live_rows(args->source.live, args->fold_steps);
  const uint64_t pushed_rows =
      bjc::compact_ports::pushed_domain_rows(args->source.record_bits, args->fold_steps);
  uint64_t row_work = (args->num_witness_cols == 0u) ? uint64_t(args->source.live) : witness_rows;
  if (args->num_pushed_cols != 0u && pushed_rows > row_work) row_work = pushed_rows;
  const unsigned blocks_x = bjg::grid_for(row_work);
  const unsigned blocks_y =
      (args->num_witness_cols != 0u && witness_rows != 0ull)
          ? (args->num_witness_cols + bjg::compact_ports::kMatColChunk - 1u) /
                bjg::compact_ports::kMatColChunk
          : 1u;
  const dim3 grid(blocks_x, blocks_y);
  bjg::compact_ports::port_materialize_fold2_kernel<<<grid, bjg::kBlockThreads, 0,
                                                      static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                           0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_pingpong_bind(
    const bjc::compact_ports::CompactPingPongBindArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      args->challenge == nullptr || args->record_bits < 3u ||
      args->record_bits > bjc::compact_ports::kCompactMaxRecordBits || args->record_round < 2u ||
      args->record_round >= args->record_bits) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t dst_live =
      bjc::compact_ports::active_live_rows(args->live, args->record_round + 1u);
  const uint64_t dst_pushed =
      bjc::compact_ports::pushed_domain_rows(args->record_bits, args->record_round + 1u);
  const uint64_t witness_rows = (args->num_witness_cols != 0u) ? dst_live : 0ull;
  const uint64_t pushed_rows = (args->num_pushed_cols != 0u) ? dst_pushed : 0ull;
  const uint64_t row_work = (witness_rows > pushed_rows) ? witness_rows : pushed_rows;
  const auto queue = static_cast<cudaStream_t>(stream);
  if (row_work < bjg::kBlockThreads) {
    const uint64_t wt = uint64_t(args->num_witness_cols) * dst_live;
    const uint64_t pt = uint64_t(args->num_pushed_cols) * dst_pushed;
    bjg::compact_ports::port_pingpong_bind_kernel<true>
        <<<bjg::grid_for(wt > pt ? wt : pt), bjg::kBlockThreads, 0, queue>>>(*args, 0ull);
    return int(cudaGetLastError());
  }
  const uint32_t active_w = (dst_live != 0ull) ? args->num_witness_cols : 0u;
  const uint32_t max_cols =
      (active_w > args->num_pushed_cols) ? active_w : args->num_pushed_cols;
  const unsigned blocks_y = (max_cols != 0u) ? ((max_cols < 256u) ? max_cols : 256u) : 1u;
  constexpr uint64_t kVecRows = uint64_t(bjg::kBlockThreads) * 4ull;
  const uint64_t bx = (row_work + kVecRows - 1ull) / kVecRows;
  const unsigned blocks_x = (blocks_y >= 32u)
      ? unsigned(bx < bjg::kMaxBlocks ? (bx == 0ull ? 1ull : bx) : bjg::kMaxBlocks)
      : bjg::grid_for(row_work);
  const dim3 grid(blocks_x, blocks_y);
  bjg::compact_ports::port_pingpong_bind_kernel<false>
      <<<grid, bjg::kBlockThreads, 0, queue>>>(*args, 0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_sender_endpoint(
    const bjc::compact_ports::CompactSenderEndpointArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr || args->fold_state == nullptr ||
      args->out == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  if (args->num_fields == 0u && args->lane_bits <= bjc::compact_ports::kCompactMaxLaneBits) {
    return int(cudaSuccess);
  }
  bjg::compact_ports::port_sender_endpoint_kernel<<<1, bjg::kBlockThreads, 0,
                                                    static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                         0ull);
  return int(cudaGetLastError());
}

extern "C" int bjg_compact_port_pushed_prebank(
    const bjc::compact_ports::CompactPushedPrebankArgs* args, void* stream) {
  if (args == nullptr || args->meta == nullptr) {
    return int(cudaErrorInvalidValue);
  }
  using Op = bjc::compact_ports::CompactPushedPrebankArgs::Op;
  if (args->operation == Op::Windows) {
    const auto& s = args->source;
    if (!bjc::compact_ports::source_dims_valid(s) || !s.windows || !s.prefix)
      return int(cudaErrorInvalidValue);
    const dim3 grid(1u << s.lane_bits, s.ports);
    bjg::compact_ports::port_prefix_windows_kernel<<<grid, 256, 0,
        static_cast<cudaStream_t>(stream)>>>(s, args->fault, 0ull);
    return int(cudaGetLastError());
  }
  uint64_t dst_rows = 0ull;
  if (!bjc::compact_ports::pushed_prebank_valid(*args, &dst_rows)) {
    return int(cudaErrorInvalidValue);
  }
  const uint64_t work = uint64_t(args->num_pushed_cols) * dst_rows;
  if (work == 0ull) return int(cudaSuccess);
  const dim3 grid = args->operation == Op::Fold ? dim3(bjg::grid_for(work))
                                 : dim3(bjg::grid_for(dst_rows), args->num_pushed_cols);
  bjg::compact_ports::port_pushed_prebank_kernel<<<grid, bjg::kBlockThreads, 0,
                                                   static_cast<cudaStream_t>(stream)>>>(*args,
                                                                                        0ull);
  return int(cudaGetLastError());
}
