// Generic fused bind-and-evaluate round kernel, universal single-CTA tail
// kernel, and schedule op / cached-round / cooperative-grind driver.
#include "common.cuh"
#include "../whir/grind.cuh"
#include <cooperative_groups.h>

namespace bje {

enum SummandKind : uint32_t {
  kSummandSpartanOuter = 0,
  kSummandPairQuad = 1,
  kSummandPairedReg = 2,
};

enum FusedFlags : uint32_t {
  kFusedWriteOut = 1u << 0,
  kFusedZeroHigh = 1u << 1,
};

struct FusedRoundArgs {
  const F128* from[4];
  F128* to[4];
  const F128* eq;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint64_t pairs;
  uint32_t lo_bits;
  uint32_t summand;
  uint32_t challenge_slot;
  uint32_t flags;
  RoundSink sink;
};
static_assert(sizeof(FusedRoundArgs) == 200);

struct DirectF128Acc {
  F128 v{0, 0};
  __device__ __forceinline__ void add(F128 w, F128 x) { v = f128_add(v, f128_mul(w, x)); }
  __device__ __forceinline__ F128 reduce() const { return v; }
};

template <bool DEFERRED>
struct RoundAccSelect {
  using Type = F128Accumulator;
};

template <>
struct RoundAccSelect<false> {
  using Type = DirectF128Acc;
};

template <uint32_t SUMMAND, bool AT_ONE, bool ZERO_HIGH>
__global__ void __launch_bounds__(kBlockThreads, 2)
    bje_round_fused_kernel(FusedRoundArgs args) {
  constexpr unsigned kCols = (SUMMAND == kSummandSpartanOuter) ? 3u
                             : (SUMMAND == kSummandPairQuad)   ? 2u
                                                               : 4u;
  constexpr int kAccs = (SUMMAND == kSummandPairedReg) ? 4 : (AT_ONE ? 3 : 2);
  using Acc = typename RoundAccSelect<SUMMAND != kSummandPairedReg>::Type;
  const FieldOps ops{};
  const bool do_bind = args.challenge_slot != kAbsent;
  const F128 r = do_bind ? load_nc(args.sink.data + args.challenge_slot) : F128{0, 0};
  const bool write_out = (args.flags & kFusedWriteOut) != 0u;
  Acc acc[kAccs];

  auto accumulate_pair = [&](F128 w, const F128 (&z)[kCols], const F128 (&o)[kCols]) {
    if constexpr (SUMMAND == kSummandSpartanOuter) {
      const F128 a_p[2] = {z[0], o[0]};
      const F128 b_p[2] = {z[1], o[1]};
      const F128 c_p[2] = {z[2], o[2]};
      if constexpr (AT_ONE) {
        F128 m[3];
        bje_recipe::spartan_outer_moments_at_one(ops, a_p, b_p, c_p, m);
        acc[0].add(w, m[0]);
        acc[1].add(w, m[1]);
        acc[2].add(w, m[2]);
      } else {
        F128 m[2];
        bje_recipe::spartan_outer_moments(ops, a_p, b_p, c_p, m);
        acc[0].add(w, m[0]);
        acc[1].add(w, m[1]);
      }
    } else if constexpr (SUMMAND == kSummandPairQuad) {
      const F128 x_p[2] = {z[0], o[0]};
      const F128 y_p[2] = {z[1], o[1]};
      if constexpr (AT_ONE) {
        F128 m[3];
        bje_recipe::pair_quad_moments_at_one(ops, x_p, y_p, m);
        acc[0].add(w, m[0]);
        acc[1].add(w, m[1]);
        acc[2].add(w, m[2]);
      } else {
        F128 m[2];
        bje_recipe::pair_quad_moments(ops, x_p, y_p, m);
        acc[0].add(w, m[0]);
        acc[1].add(w, m[1]);
      }
    } else {
      const F128 lo_p[2] = {z[0], o[0]};
      const F128 v_p[2] = {z[1], o[1]};
      const F128 p_p[2] = {z[2], o[2]};
      const F128 hi_p[2] = {z[3], o[3]};
      F128 c[4];
      bje_recipe::paired_reg_cubic_monomials(ops, lo_p, v_p, p_p, hi_p, c);
      acc[0].add(w, c[0]);
      acc[1].add(w, c[1]);
      acc[2].add(w, c[2]);
      acc[3].add(w, c[3]);
    }
  };

  if constexpr (ZERO_HIGH) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
      F128 z[kCols];
#pragma unroll
      for (unsigned k = 0; k < kCols; ++k) {
        const F128 v0 = load_nc(args.from[k]);
        const F128 v1 = load_nc(args.from[k] + 1);
        z[k] = do_bind ? bind_linear(v0, v1, r) : v0;
        if (write_out) {
          args.to[k][0] = z[k];
          args.to[k][1] = {0, 0};
        }
      }
      const F128 w = split_weight(args.eq, args.lo_offset, args.hi_offset, args.lo_bits, 0);
      if constexpr (SUMMAND == kSummandSpartanOuter) {
        const F128 ab = f128_mul(z[0], z[1]);
        acc[0].add(w, f128_add(ab, z[2]));
        acc[1].add(w, ab);
      } else if constexpr (SUMMAND == kSummandPairQuad) {
        const F128 xy = f128_mul(z[0], z[1]);
        acc[0].add(w, xy);
        acc[1].add(w, xy);
      } else {
        const F128 hi_p = f128_mul(z[3], z[2]);
        const F128 lo_v = f128_mul(z[0], z[1]);
        const F128 hp_v = f128_mul(hi_p, z[1]);
        const F128 c02 = f128_add(lo_v, hp_v);
        acc[0].add(w, c02);
        acc[1].add(w, hp_v);
        acc[2].add(w, c02);
        acc[3].add(w, hp_v);
      }
    }
  } else if (do_bind && args.pairs >= 32u && (args.pairs & 31u) == 0u) {
    // Coalesced 32-lane warp bind: reads 64 contiguous fields per half, writes 32 contiguous fields.
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1u) ? 16u : 0u) + (lane >> 1);
    for (uint64_t pair_base = warp_id * 32u; pair_base < args.pairs;
         pair_base += total_warps * 32u) {
      const uint64_t elem_base = 4u * pair_base;
      const uint64_t out_base = 2u * pair_base;
      F128 z[kCols], o[kCols];
#pragma unroll
      for (unsigned k = 0; k < kCols; ++k) {
        const F128 b0 = bind_half_32(args.from[k], elem_base, r, lane);
        const F128 b1 = bind_half_32(args.from[k], elem_base + 64u, r, lane);
        if (write_out) {
          args.to[k][out_base + lane] = b0;
          args.to[k][out_base + 32u + lane] = b1;
        }
        pair_32(b0, b1, lane, z[k], o[k]);
      }
      const F128 w = split_weight(args.eq, args.lo_offset, args.hi_offset, args.lo_bits,
                                  pair_base + pair_offset);
      accumulate_pair(w, z, o);
    }
  } else {
    const uint64_t gtid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = gtid; i < args.pairs; i += stride) {
      F128 z[kCols], o[kCols];
#pragma unroll
      for (unsigned k = 0; k < kCols; ++k) {
        if (do_bind) {
          const F128* src = args.from[k] + 4u * i;
          z[k] = bind_linear(load_nc(src), load_nc(src + 1), r);
          o[k] = bind_linear(load_nc(src + 2), load_nc(src + 3), r);
        } else {
          const F128* src = args.from[k] + 2u * i;
          z[k] = load_nc(src);
          o[k] = load_nc(src + 1);
        }
        if (write_out) {
          args.to[k][2u * i] = z[k];
          args.to[k][2u * i + 1u] = o[k];
        }
      }
      const F128 w = split_weight(args.eq, args.lo_offset, args.hi_offset, args.lo_bits, i);
      accumulate_pair(w, z, o);
    }
  }

  F128 sums[kAccs];
#pragma unroll
  for (int k = 0; k < kAccs; ++k) sums[k] = acc[k].reduce();
  if (grid_xor_cta<kAccs>(sums, args.sink.partials, &args.sink.state->arrival_counter)) {
    finish_round_sink<kAccs>(args.sink, sums);
  }
}

// Universal single-CTA tail kernel: finishes all remaining small rounds
// (`pairs <= kTailPairs`, `<= 12` rounds) for 1..3 members simultaneously,
// including padding, inline sponge advancement, terminal binds, and Finish.
constexpr uint32_t kMaxTailRounds = 12;

enum TailMemberFlags : uint32_t {
  kTailPresent = 1u << 0,
  kTailStartsGruen = 1u << 1,
};

struct TailMember {
  F128* bank_a[4];
  F128* bank_b[4];
  const F128* tau;
  const F128* eq;
  const F128* terminal_extra;
  uint64_t lo_offsets[kMaxTailRounds];
  uint64_t hi_offsets[kMaxTailRounds];
  uint32_t lo_bits[kMaxTailRounds];
  uint32_t pairs;
  uint32_t cols;
  uint32_t summand;
  uint32_t active_in_a;
  uint32_t first_local_round;
  uint32_t active_log_t;
  uint32_t terminal_out_slot;
  uint32_t terminal_lanes;
  uint32_t terminal_first_col;
  uint32_t needs_entry_bind;
  uint32_t flags;
  uint32_t terminal_challenge_slot;
};
static_assert(sizeof(TailMember) == 376);

struct TailArgs {
  const Command* ops;
  F128* data;
  BatchState* state;
  TailMember members[kMaxMembers];
  uint32_t round_op_begin[kMaxTailRounds];
  uint32_t round_op_end[kMaxTailRounds];
  uint32_t round_joint_degree[kMaxTailRounds];
  uint32_t round_prev_challenge[kMaxTailRounds];
  uint32_t start_batch_round;
  uint32_t num_tail_rounds;
  uint32_t final_challenge_slot;
  uint32_t post_op_begin;
  uint32_t post_op_end;
  uint32_t reserved;
};
static_assert(sizeof(TailArgs) == 1368);

__global__ void __launch_bounds__(kBlockThreads, 1) bje_tail_run_kernel(TailArgs args) {
  BatchState& st = *args.state;
  const FieldOps ops{};
  if (!st.sponge_initialized) {
    init_sponge_from_data(st.sponge, args.data);
    if (threadIdx.x == 0u) st.sponge_initialized = 1u;
    __syncthreads();
  }
  if (__syncthreads_or(threadIdx.x == 0u && args.data[0].lo != 0)) return;

  __shared__ uint32_t active_a[kMaxMembers];
  __shared__ uint32_t cur_pairs[kMaxMembers];
  __shared__ uint32_t need_bind[kMaxMembers];
  __shared__ uint32_t local_step[kMaxMembers];
  if (threadIdx.x < kMaxMembers) {
    const uint32_t m = threadIdx.x;
    active_a[m] = args.members[m].active_in_a;
    cur_pairs[m] = args.members[m].pairs;
    need_bind[m] = args.members[m].needs_entry_bind;
    local_step[m] = 0u;
  }
  __syncthreads();

  for (uint32_t step = 0u; step < args.num_tail_rounds; ++step) {
    const uint32_t batch_round = args.start_batch_round + step;
    const uint32_t joint_deg = args.round_joint_degree[step];
    const uint32_t prev_slot = args.round_prev_challenge[step];
    const F128 r_prev = prev_slot != kAbsent ? args.data[prev_slot] : F128{0, 0};

    if (threadIdx.x == 0u) {
#pragma unroll
      for (int k = 0; k < 8; ++k) st.wire[k] = {0, 0};
    }
    __syncthreads();

    for (uint32_t mi = 0u; mi < st.member_count; ++mi) {
      const TailMember& tm = args.members[mi];
      MemberState& ms = st.members[mi];
      if ((tm.flags & kTailPresent) == 0u) continue;
      if (batch_round < ms.offset || batch_round >= ms.end) continue;

      const uint32_t local_round = batch_round - ms.offset;
      const uint32_t g_idx = local_round - ms.gruen_start;
      const bool first_g = (local_round == ms.gruen_start) && ((tm.flags & kTailStartsGruen) != 0u);
      const bool zero_high = g_idx >= tm.active_log_t;
      const uint32_t w_idx = local_step[mi];
      const uint64_t lo_off = tm.lo_offsets[w_idx];
      const uint64_t hi_off = tm.hi_offsets[w_idx];
      const uint32_t lb = tm.lo_bits[w_idx];
      const uint32_t pairs = zero_high ? 1u : cur_pairs[mi];
      const F128 tau_j = tm.tau[g_idx];
      const bool need_at_one = ((tau_j.lo | tau_j.hi) == 0) ||
                               (first_g && local_round == 0u && ((ms.flags & 2u) == 0u));

      F128* const* src = active_a[mi] ? tm.bank_a : tm.bank_b;
      F128* const* dst = active_a[mi] ? tm.bank_b : tm.bank_a;
      const bool do_bind = need_bind[mi] != 0u;

      F128Accumulator acc[4];
      if (zero_high) {
        if (threadIdx.x == 0u) {
          F128 z[4] = {};
          for (uint32_t k = 0; k < tm.cols; ++k) {
            const F128 v0 = src[k][0];
            const F128 v1 = src[k][1];
            z[k] = do_bind ? bind_linear(v0, v1, r_prev) : v0;
            dst[k][0] = z[k];
            dst[k][1] = {0, 0};
          }
          const F128 w = split_weight(tm.eq, lo_off, hi_off, lb, 0);
          if (tm.summand == kSummandSpartanOuter) {
            const F128 ab = f128_mul(z[0], z[1]);
            acc[0].add(w, f128_add(ab, z[2]));
            acc[1].add(w, ab);
          } else if (tm.summand == kSummandPairQuad) {
            const F128 xy = f128_mul(z[0], z[1]);
            acc[0].add(w, xy);
            acc[1].add(w, xy);
          } else {
            const F128 hi_p = f128_mul(z[3], z[2]);
            const F128 lo_v = f128_mul(z[0], z[1]);
            const F128 hp_v = f128_mul(hi_p, z[1]);
            const F128 c02 = f128_add(lo_v, hp_v);
            acc[0].add(w, c02);
            acc[1].add(w, hp_v);
            acc[2].add(w, c02);
            acc[3].add(w, hp_v);
          }
        }
      } else {
        for (uint32_t i = threadIdx.x; i < pairs; i += kBlockThreads) {
          F128 z[4] = {}, o[4] = {};
          for (uint32_t k = 0; k < tm.cols; ++k) {
            if (do_bind) {
              const F128* s = src[k] + 4u * i;
              z[k] = bind_linear(s[0], s[1], r_prev);
              o[k] = bind_linear(s[2], s[3], r_prev);
              dst[k][2u * i] = z[k];
              dst[k][2u * i + 1u] = o[k];
            } else {
              const F128* s = src[k] + 2u * i;
              z[k] = s[0];
              o[k] = s[1];
            }
          }
          const F128 w = split_weight(tm.eq, lo_off, hi_off, lb, i);
          if (tm.summand == kSummandSpartanOuter) {
            const F128 a_p[2] = {z[0], o[0]}, b_p[2] = {z[1], o[1]}, c_p[2] = {z[2], o[2]};
            if (need_at_one) {
              F128 m[3];
              bje_recipe::spartan_outer_moments_at_one(ops, a_p, b_p, c_p, m);
              acc[0].add(w, m[0]);
              acc[1].add(w, m[1]);
              acc[2].add(w, m[2]);
            } else {
              F128 m[2];
              bje_recipe::spartan_outer_moments(ops, a_p, b_p, c_p, m);
              acc[0].add(w, m[0]);
              acc[1].add(w, m[1]);
            }
          } else if (tm.summand == kSummandPairQuad) {
            const F128 x_p[2] = {z[0], o[0]}, y_p[2] = {z[1], o[1]};
            if (need_at_one) {
              F128 m[3];
              bje_recipe::pair_quad_moments_at_one(ops, x_p, y_p, m);
              acc[0].add(w, m[0]);
              acc[1].add(w, m[1]);
              acc[2].add(w, m[2]);
            } else {
              F128 m[2];
              bje_recipe::pair_quad_moments(ops, x_p, y_p, m);
              acc[0].add(w, m[0]);
              acc[1].add(w, m[1]);
            }
          } else {
            const F128 lo_p[2] = {z[0], o[0]}, v_p[2] = {z[1], o[1]},
                       p_p[2] = {z[2], o[2]}, hi_p[2] = {z[3], o[3]};
            F128 c[4];
            bje_recipe::paired_reg_cubic_monomials(ops, lo_p, v_p, p_p, hi_p, c);
            for (int q = 0; q < 4; ++q) acc[q].add(w, c[q]);
          }
        }
      }

      F128 sums[4] = {acc[0].reduce(), acc[1].reduce(), acc[2].reduce(), acc[3].reduce()};
      block_reduce<4>(sums);

      if (threadIdx.x == 0u) {
        update_active_weight(ms, args.data, batch_round, r_prev);
        F128 s = {1, 0};
        if (!first_g) {
          const F128 eq_prev = f128_add(F128{1, 0}, f128_add(tm.tau[g_idx - 1u], r_prev));
          s = f128_mul(ms.scalar, eq_prev);
          ms.claim = eval_poly_horner(ms.prev_poly, ms.prev_degree, r_prev);
        } else if (local_round > 0u) {
          ms.claim = eval_poly_horner(ms.prev_poly, ms.prev_degree, r_prev);
        } else if ((ms.flags & 2u) != 0u) {
          ms.claim = ms.initial_claim;
        }
        ms.scalar = s;
        F128 poly[5] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}};
        unsigned deg = (tm.summand == kSummandPairedReg) ? 4u : 3u;
        if ((s.lo | s.hi) != 0) {
          if (tm.summand == kSummandPairedReg) {
            if (first_g) {
              const F128 l0 = {tau_j.lo ^ 1u, tau_j.hi};
              poly[0] = f128_mul(l0, sums[0]);
              poly[1] = f128_add(f128_mul(l0, sums[1]), sums[0]);
              poly[2] = f128_add(f128_mul(l0, sums[2]), sums[1]);
              poly[3] = f128_add(f128_mul(l0, sums[3]), sums[2]);
              poly[4] = sums[3];
            } else {
              bje_recipe::gruen_quartic_unscaled(ops, sums, &s, &tau_j, poly);
            }
          } else {
            F128 moments[3] = {sums[0], sums[1], sums[2]};
            if (!need_at_one) {
              const F128 l0 = first_g ? F128{tau_j.lo ^ 1u, tau_j.hi}
                                      : f128_mul(s, F128{tau_j.lo ^ 1u, tau_j.hi});
              const F128 l1 = first_g ? tau_j : f128_mul(s, tau_j);
              const F128 inv_l1 = f128_inv(l1);
              bje_recipe::gruen_recover_q1(ops, &ms.claim, &l0, &moments[0], &inv_l1, &moments[2]);
            }
            if (first_g) {
              const F128 l0 = {tau_j.lo ^ 1u, tau_j.hi};
              const F128 b = f128_add(f128_add(moments[0], moments[2]), moments[1]);
              poly[0] = f128_mul(l0, moments[0]);
              poly[1] = f128_add(f128_mul(l0, b), moments[0]);
              poly[2] = f128_add(f128_mul(l0, moments[1]), b);
              poly[3] = moments[1];
            } else {
              bje_recipe::gruen_cubic_unscaled(ops, moments, &s, &tau_j, poly);
            }
          }
        }
#pragma unroll
        for (int k = 0; k < 5; ++k) ms.prev_poly[k] = poly[k];
        ms.prev_degree = deg;
        wire_add_monomials(st.wire, joint_deg, ms.prev_poly, deg, ms.weight);
        if (do_bind || zero_high) active_a[mi] ^= 1u;
        need_bind[mi] = 1u;
        cur_pairs[mi] = (pairs > 1u) ? (pairs >> 1) : 1u;
        local_step[mi] += 1u;
      }
      __syncthreads();
    }

    if (threadIdx.x == 0u) {
      apply_inactive_padding(st, args.data, batch_round, joint_deg, r_prev);
      st.batch_round = batch_round + 1u;
    }
    __syncthreads();

    for (uint32_t i = args.round_op_begin[step]; i < args.round_op_end[step]; ++i) {
      if (__syncthreads_or(threadIdx.x == 0u && args.data[0].lo != 0)) return;
      execute_op(args.ops[i], i, args.data, st.sponge, st.wire, joint_deg);
    }
  }

  if (threadIdx.x == 0u) {
    for (uint32_t mi = 0u; mi < st.member_count; ++mi) {
      const TailMember& tm = args.members[mi];
      if ((tm.flags & kTailPresent) == 0u || tm.terminal_lanes == 0u ||
          tm.terminal_out_slot == kAbsent) {
        continue;
      }
      const uint32_t c_slot = tm.terminal_challenge_slot != kAbsent
                                  ? tm.terminal_challenge_slot
                                  : args.final_challenge_slot;
      if (c_slot == kAbsent) continue;
      const F128 r_final = args.data[c_slot];
      F128* const* src = active_a[mi] ? tm.bank_a : tm.bank_b;
      for (uint32_t lane = 0u; lane < tm.terminal_lanes; ++lane) {
        const uint32_t col = tm.terminal_first_col + lane;
        F128 val = bind_linear(src[col][0], src[col][1], r_final);
        if (lane + 1u == tm.terminal_lanes && tm.terminal_extra != nullptr) {
          val = f128_add(val, *tm.terminal_extra);
        }
        args.data[tm.terminal_out_slot + lane] = val;
      }
    }
  }
  __syncthreads();

  for (uint32_t i = args.post_op_begin; i < args.post_op_end; ++i) {
    if (__syncthreads_or(threadIdx.x == 0u && args.data[0].lo != 0)) return;
    execute_op(args.ops[i], i, args.data, st.sponge, st.wire, 0u);
  }
}

// Schedule op helper: runs prefix/postfix ops, cached 2-bit address rounds,
// and single-CTA terminal binds when tail is external.
struct ScheduleOpsArgs {
  const Command* ops;
  F128* data;
  BatchState* state;
  RoundSink cached_sink;
  uint32_t op_begin;
  uint32_t op_end;
  uint32_t native_width;
  uint32_t has_cached_sink;
};
static_assert(sizeof(ScheduleOpsArgs) == 128);

__global__ void __launch_bounds__(kBlockThreads, 1)
    bje_schedule_ops_kernel(ScheduleOpsArgs args) {
  BatchState& st = *args.state;
  if (!st.sponge_initialized) {
    init_sponge_from_data(st.sponge, args.data);
    if (threadIdx.x == 0u) st.sponge_initialized = 1u;
    __syncthreads();
  }
  if (__syncthreads_or(threadIdx.x == 0u && args.data[0].lo != 0)) return;
  if (args.has_cached_sink != 0u) {
    const F128 zero_sums[1] = {{0, 0}};
    finish_round_sink<1>(args.cached_sink, zero_sums);
    return;
  }
  for (uint32_t i = args.op_begin; i < args.op_end; ++i) {
    if (__syncthreads_or(threadIdx.x == 0u && args.data[0].lo != 0)) return;
    execute_op(args.ops[i], i, args.data, st.sponge, st.wire, args.native_width);
  }
}

// Cooperative PoW grind support when a schedule carries a positive `Op::Grind`.
struct GrindMinimum {
  unsigned long long nonce;
  unsigned found_max;
};

__host__ __device__ constexpr uint64_t grind_chunk(uint32_t bits) {
  return uint64_t(1) << (bits < 17u ? bits : 17u);
}

struct EngineGrindSearch {
  cooperative_groups::grid_group grid;
  GrindMinimum* minima;
  uint64_t rank, limit, chunk;
  uint64_t base = 0, nonce = UINT64_MAX;
  unsigned slot = 0;
  bool found = false;

  __device__ __forceinline__ bjc::GrindBatch claim() const {
    const uint64_t remaining = limit - base;
    return {base, remaining < chunk ? remaining + 1u : chunk, rank, chunk};
  }

  template <unsigned>
  __device__ __forceinline__ void trace_state(uint64_t, const uint64_t (&)[25]) const {}

  __device__ __forceinline__ void hit(uint64_t candidate) {
    auto& best = minima[slot];
    atomicMin(&best.nonce, static_cast<unsigned long long>(candidate));
    if (candidate == UINT64_MAX) best.found_max = 1u;
  }

  __device__ __forceinline__ bool finish_batch() {
    grid.sync();
    const auto& best = minima[slot];
    nonce = __ldcg(&best.nonce);
    found = nonce != UINT64_MAX || __ldcg(&best.found_max) != 0u;
    if (found || limit - base < chunk) return true;
    base += chunk;
    slot ^= 1u;
    return false;
  }
};

constexpr unsigned kGrindThreads = 128;
constexpr unsigned kGrindBlocksPerSm = 2;

__global__ __launch_bounds__(kGrindThreads, kGrindBlocksPerSm)
void bje_grind_kernel(const Command* ops, uint32_t begin, uint32_t index, F128* data,
                      BatchState* state, uint32_t native_width, void* scratch) {
  if (blockIdx.x == 0u) {
    if (!state->sponge_initialized) {
      init_sponge_from_data(state->sponge, data);
      if (threadIdx.x == 0u) state->sponge_initialized = 1u;
      __syncthreads();
    }
    for (uint32_t i = begin; i < index; ++i) {
      if (__syncthreads_or(threadIdx.x == 0u && data[0].lo != 0)) break;
      execute_op(ops[i], i, data, state->sponge, state->wire, native_width);
    }
  }
  auto grid = cooperative_groups::this_grid();
  grid.sync();
  if (data[0].lo != 0) return;

  const Command& op = ops[index];
  auto* minima = static_cast<GrindMinimum*>(scratch);
  const uint64_t rank = grid.thread_rank();
  const unsigned pos = (state->sponge.absorb_pos % kSpongeRate) / 8u;
  const uint64_t target = grind_chunk(op.a);
  const uint64_t chunk = target < grid.size() ? target : grid.size();
  const uint64_t mask = op.a >= 64u ? ~uint64_t(0) : (uint64_t(1) << op.a) - 1u;
  __shared__ uint64_t seed[25];
  if (threadIdx.x < 25u) seed[threadIdx.x] = state->sponge.lanes[threadIdx.x];
  if (rank < 2u) minima[rank] = {UINT64_MAX, 0u};
  grid.sync();

  EngineGrindSearch search{grid, minima, rank, op.limit, chunk};
  bjc::grind_nonces(search, seed, pos, mask);
  if (search.found && rank < 32u) {
    const unsigned lane = unsigned(rank);
    const uint64_t word = lane == pos ? search.nonce : load_lane(state->sponge, lane);
    const uint64_t output = bjg::permute_sponge(word, lane);
    if (lane < 25u) state->sponge.lanes[lane] = output;
    if (lane == 0u) {
      state->sponge.absorb_pos = 0u;
      state->sponge.squeeze_pos = 8u;
    }
  }
  if (rank == 0u) {
    if (search.found) data[op.out] = {search.nonce, 1u};
    else data[0] = {uint64_t(index) + 1ull, 1ull};
  }
}

}  // namespace bje

extern "C" int bje_round_fused(const bje::FusedRoundArgs* args, void* stream) {
  if (!args || !args->sink.state || args->sink.blocks == 0u) return int(cudaErrorInvalidValue);
  const auto s = cudaStream_t(stream);
  const unsigned blocks = args->sink.blocks;
  const bool at_one = (args->sink.flags & bje::kSinkAtOne) != 0u;
  const bool zero_hi = (args->flags & bje::kFusedZeroHigh) != 0u;
  if (args->summand == bje::kSummandSpartanOuter) {
    if (zero_hi) {
      if (at_one) bje::bje_round_fused_kernel<0, true, true><<<1, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_round_fused_kernel<0, false, true><<<1, bje::kBlockThreads, 0, s>>>(*args);
    } else if (at_one) {
      bje::bje_round_fused_kernel<0, true, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    } else {
      bje::bje_round_fused_kernel<0, false, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    }
  } else if (args->summand == bje::kSummandPairQuad) {
    if (zero_hi) {
      if (at_one) bje::bje_round_fused_kernel<1, true, true><<<1, bje::kBlockThreads, 0, s>>>(*args);
      else bje::bje_round_fused_kernel<1, false, true><<<1, bje::kBlockThreads, 0, s>>>(*args);
    } else if (at_one) {
      bje::bje_round_fused_kernel<1, true, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    } else {
      bje::bje_round_fused_kernel<1, false, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    }
  } else if (args->summand == bje::kSummandPairedReg) {
    if (zero_hi) {
      bje::bje_round_fused_kernel<2, true, true><<<1, bje::kBlockThreads, 0, s>>>(*args);
    } else {
      bje::bje_round_fused_kernel<2, true, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
    }
  } else {
    return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

extern "C" int bje_tail_run(const bje::TailArgs* args, void* stream) {
  if (!args || !args->state || args->num_tail_rounds > bje::kMaxTailRounds) {
    return int(cudaErrorInvalidValue);
  }
  bje::bje_tail_run_kernel<<<1, bje::kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_schedule_ops(const bje::ScheduleOpsArgs* args, void* stream) {
  if (!args || !args->state) return int(cudaErrorInvalidValue);
  bje::bje_schedule_ops_kernel<<<1, bje::kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_schedule_grind(const bje::Command* ops, uint32_t begin, uint32_t index,
                                  bje::F128* data, bje::BatchState* state, uint32_t native_width,
                                  void* scratch, uint32_t sms, uint32_t bits, void* stream) {
  void* args[] = {&ops, &begin, &index, &data, &state, &native_width, &scratch};
  const unsigned work =
      unsigned((bje::grind_chunk(bits) + bje::kGrindThreads - 1u) / bje::kGrindThreads);
  const uint64_t resident = uint64_t(sms) * bje::kGrindBlocksPerSm;
  const unsigned blocks = work < resident ? work : unsigned(resident);
  return int(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(bje::bje_grind_kernel),
                                         blocks, bje::kGrindThreads, args, 0,
                                         cudaStream_t(stream)));
}
