// Generic fused bind-and-evaluate round kernel, universal single-CTA tail
// kernel, and schedule op / direct-sink / cooperative-grind driver.
#include "common.cuh"
#include "../whir/grind.cuh"
#include <cooperative_groups.h>

namespace bje {

enum SummandKind : uint32_t {
  kSummandSpartanOuter = 0,
  kSummandPairQuad = 1,
  kSummandPlainQuad = 2,
};

enum FusedFlags : uint32_t {
  kFusedWriteOut = 1u << 0,
  kFusedZeroHigh = 1u << 1,
};

enum MultiShapeMode : uint32_t {
  kMultiShapeBind = 1u << 0,
  kMultiShapeActive = 1u << 1,
  kMultiShapeTotal = 1u << 2,
};

constexpr uint32_t kMultiShapeStateFields = 5u;

template <uint32_t SUMMAND, bool AT_ONE, bool ZERO_HIGH>
__global__ void __launch_bounds__(kBlockThreads, 2)
    bje_round_fused_kernel(FusedRoundArgs args) {
  constexpr unsigned kCols = (SUMMAND == kSummandSpartanOuter) ? 3u : 2u;
  constexpr int kAccs = (SUMMAND == kSummandPlainQuad) ? 3 : (AT_ONE ? 3 : 2);
  const FieldOps ops{};
  const bool do_bind = args.challenge_slot != kAbsent;
  const F128 r = do_bind ? load_nc(args.sink.data + args.challenge_slot) : F128{0, 0};
  const bool write_out = (args.flags & kFusedWriteOut) != 0u;
  F128Accumulator acc[kAccs];
  F128 plain_acc[3] = {{0, 0}, {0, 0}, {0, 0}};
  if constexpr (SUMMAND == kSummandPlainQuad) {
    (void)acc;
  } else {
    (void)plain_acc;
  }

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
      (void)w;
      const F128 x_p[2] = {z[0], o[0]};
      const F128 y_p[2] = {z[1], o[1]};
      F128 m[3];
      bje_recipe::pair_quad_moments_at_one(ops, x_p, y_p, m);
      plain_acc[0] = f128_add(plain_acc[0], m[0]);
      plain_acc[1] = f128_add(plain_acc[1], m[1]);
      plain_acc[2] = f128_add(plain_acc[2], m[2]);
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
      const F128 w = SUMMAND == kSummandPlainQuad
                         ? F128{0, 0}
                         : split_weight(args.eq, args.lo_offset, args.hi_offset, args.lo_bits,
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
      const F128 w = SUMMAND == kSummandPlainQuad
                         ? F128{0, 0}
                         : split_weight(args.eq, args.lo_offset, args.hi_offset, args.lo_bits, i);
      accumulate_pair(w, z, o);
    }
  }

  F128 sums[kAccs];
  if constexpr (SUMMAND == kSummandPlainQuad) {
    sums[0] = plain_acc[0];
    sums[1] = plain_acc[1];
    sums[2] = plain_acc[2];
  } else {
#pragma unroll
    for (int k = 0; k < kAccs; ++k) sums[k] = acc[k].reduce();
  }
  if (grid_xor_cta<kAccs>(sums, args.sink.partials, &args.sink.state->arrival_counter)) {
    if constexpr (SUMMAND == kSummandPlainQuad) {
      // Convert `[q0, lead, q1]` to `kSinkDeg2Direct`'s `[even, cross, diag]`.
      const F128 even = sums[0];
      const F128 lead = sums[1];
      const F128 odd = sums[2];
      const F128 diag = f128_add(even, odd);
      sums[0] = even;
      sums[1] = f128_add(diag, lead);
      sums[2] = diag;
    }
    finish_round_sink<kAccs>(args.sink, sums);
  }
}

// Batched multi-shape masked `PlainQuad` round feeding `RoundSink` directly.
// Each shape `s < a.shape_count` owns a disjoint CTA slice `[first_block, first_block + blocks)`
// and advances its own `[sum, scalar, p0, p1, p2]` state in `a.shape_state + 5 * s`.
__global__ void __launch_bounds__(kBlockThreads)
    bje_round_multi_plain_quad_kernel(const __grid_constant__ MultiPlainQuadArgs a) {
  __shared__ bool last;
  __shared__ F128 totals[kMaxMultiShapes][3];
  __shared__ unsigned sh_first[kMaxMultiShapes];
  __shared__ unsigned sh_blocks[kMaxMultiShapes];
  __shared__ unsigned sh_mode[kMaxMultiShapes];
  MultiPlainQuadShape sh{};
  bool has_shape = false;
  for (unsigned s = 0u; s < a.shape_count; ++s) {
    if (blockIdx.x >= a.shapes[s].first_block &&
        blockIdx.x < a.shapes[s].first_block + a.shapes[s].blocks) {
      sh = a.shapes[s];
      has_shape = true;
    }
  }
  const F128 r = (a.first == 0u && a.sink.prev_challenge_slot != kAbsent)
                     ? a.sink.data[a.sink.prev_challenge_slot]
                     : F128{0, 0};
  F128 v[3] = {{0, 0}, {0, 0}, {0, 0}};
  if (has_shape) {
    const uint64_t stride = uint64_t(sh.blocks) * kBlockThreads;
    for (uint64_t i = uint64_t(blockIdx.x - sh.first_block) * kBlockThreads + threadIdx.x;
         i < sh.items; i += stride) {
      const F128* f = sh.fold_in;
      const F128* w = sh.weight_in;
      if ((sh.mode & kMultiShapeBind) != 0u && (sh.mode & kMultiShapeActive) != 0u) {
        const F128 f0 = bind_linear(load_nc(f + 4u * i), load_nc(f + 4u * i + 1u), r);
        const F128 f1 = bind_linear(load_nc(f + 4u * i + 2u), load_nc(f + 4u * i + 3u), r);
        const F128 w0 = bind_linear(load_nc(w + 4u * i), load_nc(w + 4u * i + 1u), r);
        const F128 w1 = bind_linear(load_nc(w + 4u * i + 2u), load_nc(w + 4u * i + 3u), r);
        sh.fold_out[2u * i] = f0;
        sh.fold_out[2u * i + 1u] = f1;
        sh.weight_out[2u * i] = w0;
        sh.weight_out[2u * i + 1u] = w1;
        v[0] = f128_add(v[0], f128_mul(f0, w0));
        v[1] = f128_add(v[1], f128_mul(f128_add(f0, f1), f128_add(w0, w1)));
      } else if ((sh.mode & kMultiShapeBind) != 0u) {
        sh.fold_out[i] = bind_linear(load_nc(f + 2u * i), load_nc(f + 2u * i + 1u), r);
        sh.weight_out[i] = bind_linear(load_nc(w + 2u * i), load_nc(w + 2u * i + 1u), r);
      } else {
        const F128 f0 = load_nc(f + 2u * i);
        const F128 f1 = load_nc(f + 2u * i + 1u);
        const F128 w0 = load_nc(w + 2u * i);
        const F128 w1 = load_nc(w + 2u * i + 1u);
        const F128 low = f128_mul(f0, w0);
        if ((sh.mode & kMultiShapeActive) != 0u) {
          v[0] = f128_add(v[0], low);
          v[1] = f128_add(v[1], f128_mul(f128_add(f0, f1), f128_add(w0, w1)));
        }
        if ((sh.mode & kMultiShapeTotal) != 0u) {
          v[2] = f128_add(v[2], f128_add(low, f128_mul(f1, w1)));
        }
      }
    }
  }
  block_reduce<3>(v);
  if (threadIdx.x == 0u) {
#pragma unroll
    for (int k = 0; k < 3; ++k) a.sink.partials[uint64_t(blockIdx.x) * 3u + k] = v[k];
    if (gridDim.x == 1u) {
      last = true;
    } else {
      cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrive(a.sink.state->arrival_counter);
      last = arrive.fetch_add(1u, cuda::memory_order_acq_rel) == gridDim.x - 1u;
    }
    if (last) {
      for (unsigned s = 0u; s < a.shape_count; ++s) {
        sh_first[s] = a.shapes[s].first_block;
        sh_blocks[s] = a.shapes[s].blocks;
        sh_mode[s] = a.shapes[s].mode;
      }
    }
  }
  __syncthreads();
  if (!last) return;
  if (threadIdx.x < a.shape_count * 3u) {
    const unsigned s = threadIdx.x / 3u;
    const unsigned k = threadIdx.x % 3u;
    const unsigned first_b = sh_first[s];
    const unsigned end_b = first_b + sh_blocks[s];
    F128 sum = {0, 0};
    for (unsigned b = first_b; b < end_b; ++b) {
      const ulonglong2 p =
          __ldcg(reinterpret_cast<const ulonglong2*>(&a.sink.partials[uint64_t(b) * 3u + k]));
      sum = f128_add(sum, F128{uint64_t(p.x), uint64_t(p.y)});
    }
    totals[s][k] = sum;
  }
  __syncthreads();
  F128 message[3] = {{0, 0}, {0, 0}, {0, 0}};
  if (threadIdx.x == 0u) {
    const F128 one = {1, 0};
    const F128 one_plus_r = {r.lo ^ 1u, r.hi};
    for (unsigned s = 0u; s < a.shape_count; ++s) {
      const unsigned mode = sh_mode[s];
      F128* state = a.shape_state + s * kMultiShapeStateFields;
      F128 sum = totals[s][2];
      F128 scalar = one;
      if (a.first == 0u) {
        scalar = state[1];
        if ((mode & kMultiShapeBind) != 0u) {
          sum = f128_add(state[2], f128_mul(r, f128_add(state[3], f128_mul(r, state[4]))));
        } else {
          sum = state[0];
          scalar = (scalar.lo == 1ull && scalar.hi == 0ull) ? one_plus_r
                                                            : f128_mul(scalar, one_plus_r);
        }
      }
      F128 poly[3];
      if ((mode & kMultiShapeActive) != 0u) {
        poly[0] = totals[s][0];
        poly[1] = f128_add(sum, totals[s][1]);
        poly[2] = totals[s][1];
#pragma unroll
        for (int k = 0; k < 3; ++k) state[2 + k] = poly[k];
      } else {
        poly[0] = sum;
        poly[1] = sum;
        poly[2] = {0, 0};
      }
      state[0] = sum;
      state[1] = scalar;
      if (scalar.lo == 1ull && scalar.hi == 0ull) {
#pragma unroll
        for (int k = 0; k < 3; ++k) message[k] = f128_add(message[k], poly[k]);
      } else {
#pragma unroll
        for (int k = 0; k < 3; ++k) message[k] = f128_add(message[k], f128_mul(scalar, poly[k]));
      }
    }
    if (gridDim.x > 1u) {
      cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrive(a.sink.state->arrival_counter);
      arrive.store(0u, cuda::memory_order_relaxed);
    }
  }
  finish_round_sink<3>(a.sink, message);
}

// Binds each shape's final pair when occupied (`bind_mask`) and writes `data[out_slot + s]`.
__global__ void __launch_bounds__(32)
    bje_multi_plain_quad_terminal_kernel(const __grid_constant__ MultiPlainQuadTerminalArgs args) {
  const unsigned t = threadIdx.x;
  if (t >= args.shape_count) return;
  const F128* fold = args.folds[t];
  const F128 r = args.data[args.challenge_slot];
  args.data[args.out_slot + t] =
      ((args.bind_mask >> t) & 1u) ? bind_linear(fold[0], fold[1], r) : fold[0];
}

// Universal single-CTA tail kernel: finishes all remaining small rounds
// (`pairs <= kTailPairs`, `<= 12` rounds) for an arbitrary number of banked
// members simultaneously, including padding, inline sponge advancement,
// terminal binds, and Finish.
enum TailMemberFlags : uint32_t {
  kTailPresent = 1u << 0,
  kTailStartsGruen = 1u << 1,
};

__global__ void __launch_bounds__(kBlockThreads, 1) bje_tail_run_kernel(TailArgs args) {
  BatchState& st = *args.state;
  const FieldOps ops{};
  if (!st.sponge_initialized) {
    init_sponge_from_data(st.sponge, args.data);
    if (threadIdx.x == 0u) st.sponge_initialized = 1u;
    __syncthreads();
  }
  if (__syncthreads_or(threadIdx.x == 0u && args.data[0].lo != 0)) return;

  for (uint32_t step = 0u; step < args.num_tail_rounds; ++step) {
    const uint32_t batch_round = args.start_batch_round + step;
    const uint32_t joint_deg = args.round_joint_degree[step];
    const uint32_t prev_slot = args.round_prev_challenge[step];
    const F128 r_prev = prev_slot != kAbsent ? args.data[prev_slot] : F128{0, 0};

    if (threadIdx.x < kWireSlots) st.wire[threadIdx.x] = {0, 0};
    __syncthreads();

    for (uint32_t mi = 0u; mi < st.member_count; ++mi) {
      TailMember& tm = args.members[mi];
      MemberState& ms = st.members[mi];
      if ((tm.flags & kTailPresent) == 0u || (ms.flags & kMemberRetired) != 0u) continue;
      if (batch_round < ms.offset || batch_round >= ms.end) continue;

      const uint32_t local_round = batch_round - ms.offset;
      const bool is_plain = tm.summand == kSummandPlainQuad;
      const uint32_t g_idx = is_plain ? 0u : (local_round - ms.gruen_start);
      const bool first_g =
          !is_plain && (local_round == ms.gruen_start) && ((tm.flags & kTailStartsGruen) != 0u);
      const bool zero_high = !is_plain && (g_idx >= tm.active_log_t);
      const uint32_t w_idx = tm.local_step;
      const uint64_t lo_off = is_plain ? 0ull : tm.lo_offsets[w_idx];
      const uint64_t hi_off = is_plain ? 0ull : tm.hi_offsets[w_idx];
      const uint32_t lb = is_plain ? 0u : tm.lo_bits[w_idx];
      const uint32_t pairs = zero_high ? 1u : tm.pairs;
      const F128 tau_j = is_plain ? F128{0, 0} : tm.tau[g_idx];
      const bool need_at_one = !is_plain && (((tau_j.lo | tau_j.hi) == 0) ||
                                             (first_g && local_round == 0u &&
                                              ((ms.flags & kMemberClaimKnown) == 0u)));

      F128* const* src = tm.active_in_a ? tm.bank_a : tm.bank_b;
      F128* const* dst = tm.active_in_a ? tm.bank_b : tm.bank_a;
      const bool do_bind = tm.needs_entry_bind != 0u;

      F128Accumulator acc[3];
      F128 plain_acc[3] = {{0, 0}, {0, 0}, {0, 0}};
      if (zero_high) {
        if (threadIdx.x == 0u) {
          F128 z[3] = {};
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
          } else {
            const F128 xy = f128_mul(z[0], z[1]);
            acc[0].add(w, xy);
            acc[1].add(w, xy);
          }
        }
      } else {
        for (uint32_t i = threadIdx.x; i < pairs; i += kBlockThreads) {
          F128 z[3] = {}, o[3] = {};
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
          if (is_plain) {
            const F128 x_p[2] = {z[0], o[0]}, y_p[2] = {z[1], o[1]};
            F128 m[3];
            bje_recipe::pair_quad_moments_at_one(ops, x_p, y_p, m);
            plain_acc[0] = f128_add(plain_acc[0], m[0]);
            plain_acc[1] = f128_add(plain_acc[1], m[1]);
            plain_acc[2] = f128_add(plain_acc[2], m[2]);
          } else {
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
            } else {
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
            }
          }
        }
      }

      F128 sums[3] = {
          is_plain ? plain_acc[0] : acc[0].reduce(),
          is_plain ? plain_acc[1] : acc[1].reduce(),
          is_plain ? plain_acc[2] : acc[2].reduce(),
      };
      block_reduce<3>(sums);

      if (threadIdx.x == 0u) {
        update_active_weight(ms, args.data, batch_round, r_prev);
        F128 poly[4] = {};
        unsigned deg = is_plain ? 2u : 3u;
        if (is_plain) {
          const F128 even = sums[0];
          const F128 lead = sums[1];
          const F128 odd = sums[2];
          poly[0] = even;
          poly[1] = f128_add(f128_add(even, odd), lead);
          poly[2] = lead;
        } else {
          F128 s = {1, 0};
          if (!first_g) {
            const F128 eq_prev = f128_add(F128{1, 0}, f128_add(tm.tau[g_idx - 1u], r_prev));
            s = f128_mul(ms.scalar, eq_prev);
            ms.claim = eval_poly_horner(ms.prev_poly, ms.prev_degree, r_prev);
          } else if (local_round > 0u) {
            ms.claim = eval_poly_horner(ms.prev_poly, ms.prev_degree, r_prev);
          } else if ((ms.flags & kMemberClaimKnown) != 0u) {
            ms.claim = ms.initial_claim;
          }
          ms.scalar = s;
          if ((s.lo | s.hi) != 0) {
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
        for (unsigned k = 0; k <= deg; ++k) ms.prev_poly[k] = poly[k];
        ms.prev_degree = deg;
        ms.flags &= ~kMemberPreweighted;
        wire_add_monomials(st.wire, joint_deg, ms.prev_poly, deg, ms.weight);
        if (do_bind || zero_high) tm.active_in_a ^= 1u;
        tm.needs_entry_bind = 1u;
        tm.pairs = (pairs > 1u) ? (pairs >> 1) : 1u;
        tm.local_step += 1u;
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
      execute_op(args.ops[i], i, args.data, st, joint_deg);
    }
  }

  if (threadIdx.x == 0u) {
    for (uint32_t mi = 0u; mi < st.member_count; ++mi) {
      const TailMember& tm = args.members[mi];
      if ((tm.flags & kTailPresent) == 0u || tm.terminal_lanes == 0u ||
          tm.terminal_out_slot == kAbsent) {
        continue;
      }
      const uint32_t c_slot = tm.terminal_challenge_slot;
      if (c_slot == kAbsent) continue;
      const F128 r_final = args.data[c_slot];
      F128* const* src = tm.active_in_a ? tm.bank_a : tm.bank_b;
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
    execute_op(args.ops[i], i, args.data, st, 0u);
  }
}

// Schedule op helper actions: prefix/exit/postfix ops, direct polynomial sink,
// device-side member claim evaluation, receipt output copy, and chunk-transcript
// sponge chaining / fault latching / single-readback receipt packing.
enum ScheduleOpsAction : uint32_t {
  kActionOps = 0,
  kActionDirectSink = 1,
  kActionWriteClaim = 2,
  kActionCopyOutput = 3,
  kActionChunkLoad = 4,
  kActionChunkStore = 5,
  kActionCheckU128Bound = 6,
  kActionChunkFinalize = 7,
};

constexpr uint32_t kChunkFaultSchedule = 1u << 0;
constexpr uint32_t kChunkStoreWriteTrailer = 1u << 31;
// A prior chunk fault stops this batch without adding a new schedule failure.
constexpr uint64_t kInheritedChunkFault = 4ull;

__global__ void __launch_bounds__(kBlockThreads, 1)
    bje_schedule_ops_kernel(ScheduleOpsArgs args) {
  if (args.action == kActionCheckU128Bound) {
    if (threadIdx.x == 0u) {
      const F128 v = *args.src;
      if (v.hi != 0ull || v.lo > args.limit) {
        atomicOr(&args.chunk->fault, args.aux);
      }
    }
    return;
  }
  if (args.action == kActionChunkFinalize) {
    if (threadIdx.x == 0u) {
      args.dst[args.op_begin] = {uint64_t(args.chunk->fault), 0ull};
    }
    return;
  }
  if (args.action == kActionChunkLoad) {
    BatchState& st = *args.state;
    ChunkState& ch = *args.chunk;
    if (args.aux != 0u && ch.active != 0u) {
      if (threadIdx.x < 25u) st.sponge.lanes[threadIdx.x] = ch.sponge.lanes[threadIdx.x];
      if (threadIdx.x == 0u) {
        st.sponge.absorb_pos = ch.sponge.absorb_pos;
        st.sponge.squeeze_pos = ch.sponge.squeeze_pos;
      }
    } else {
      init_sponge_from_data(st.sponge, args.data);
      if (threadIdx.x == 0u) ch.active = 1u;
    }
    if (threadIdx.x == 0u) {
      st.sponge_initialized = 1u;
      if (ch.fault != 0u && args.data[0].lo == 0ull) args.data[0] = {1ull, kInheritedChunkFault};
    }
    return;
  }
  if (args.action == kActionChunkStore) {
    BatchState& st = *args.state;
    ChunkState& ch = *args.chunk;
    const uint32_t cursor = args.native_width;
    const uint32_t data_len = args.op_begin;
    const uint32_t extra_len = args.op_end;
    if (!st.sponge_initialized) {
      init_sponge_from_data(st.sponge, args.data);
      if (threadIdx.x == 0u) st.sponge_initialized = 1u;
      __syncthreads();
    }
    for (uint32_t i = threadIdx.x; i < data_len; i += kBlockThreads) {
      args.dst[cursor + i] = args.data[i];
    }
    for (uint32_t i = threadIdx.x; i < extra_len; i += kBlockThreads) {
      args.dst[cursor + data_len + i] = args.src[i];
    }
    if (threadIdx.x < 25u) ch.sponge.lanes[threadIdx.x] = st.sponge.lanes[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0u) {
      ch.sponge.absorb_pos = st.sponge.absorb_pos;
      ch.sponge.squeeze_pos = st.sponge.squeeze_pos;
      ch.active = 1u;
      ch.cursor = cursor + data_len + extra_len;
      if (args.data[0].lo != 0ull && args.data[0].hi != kInheritedChunkFault) {
        ch.fault |= kChunkFaultSchedule;
      }
      if ((args.aux & kChunkStoreWriteTrailer) != 0u) {
        args.dst[cursor + data_len + extra_len] = {uint64_t(ch.fault), 0ull};
      }
    }
    return;
  }
  BatchState& st = *args.state;
  if (!st.sponge_initialized) {
    init_sponge_from_data(st.sponge, args.data);
    if (threadIdx.x == 0u) st.sponge_initialized = 1u;
    __syncthreads();
  }
  if (__syncthreads_or(threadIdx.x == 0u && args.data[0].lo != 0)) return;
  if (args.action == kActionDirectSink) {
    __shared__ RoundSink s_sink;
    __shared__ F128 s_vals[kMaxDegree + 1];
    if (threadIdx.x == 0u) {
      s_sink = args.direct_sink;
      const uint32_t count = args.native_width <= (kMaxDegree + 1u) ? args.native_width
                                                                    : (kMaxDegree + 1u);
      for (uint32_t k = 0u; k < count; ++k) s_vals[k] = args.src[k];
    }
    __syncthreads();
    finish_round_sink_impl(&s_sink, s_vals, int(args.native_width));
    return;
  }
  if (args.action == kActionWriteClaim) {
    if (threadIdx.x == 0u) {
      if (st.batch_round != args.aux + 1u) {
        args.data[0] = {1ull, 2ull};
      } else {
        const MemberState& m = st.members[args.op_begin];
        const F128 r = args.data[args.op_end];
        args.data[args.native_width] = member_claim_at(m, args.aux, r);
      }
    }
    return;
  }
  if (args.action == kActionCopyOutput) {
    for (uint32_t i = threadIdx.x; i < args.op_end; i += kBlockThreads) {
      args.data[args.op_begin + i] = args.src[i];
    }
    return;
  }
  for (uint32_t i = args.op_begin; i < args.op_end; ++i) {
    if (__syncthreads_or(threadIdx.x == 0u && args.data[0].lo != 0)) return;
    execute_op(args.ops[i], i, args.data, st, args.native_width);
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

__global__ void __launch_bounds__(kGrindThreads, kGrindBlocksPerSm)
    bje_grind_kernel(const Command* ops, uint32_t index, F128* data, BatchState* state,
                     void* scratch) {
  if (blockIdx.x == 0u && !state->sponge_initialized) {
    init_sponge_from_data(state->sponge, data);
    if (threadIdx.x == 0u) state->sponge_initialized = 1u;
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
  if (!args || !args->sink.state || args->sink.blocks == 0u ||
      args->sink.blocks > bje::kMaxBlocks || args->sink.joint_degree == 0u ||
      args->sink.joint_degree >= bje::kWireSlots) {
    return int(cudaErrorInvalidValue);
  }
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
  } else if (args->summand == bje::kSummandPlainQuad) {
    if (zero_hi) return int(cudaErrorInvalidValue);
    bje::bje_round_fused_kernel<2, false, false><<<blocks, bje::kBlockThreads, 0, s>>>(*args);
  } else {
    return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

extern "C" int bje_round_multi_plain_quad(const bje::MultiPlainQuadArgs* args, void* stream) {
  if (!args || !args->sink.state || !args->shape_state || args->shape_count == 0u ||
      args->shape_count > bje::kMaxMultiShapes || args->blocks == 0u ||
      args->blocks > bje::kMaxBlocks || args->sink.joint_degree == 0u ||
      args->sink.joint_degree >= bje::kWireSlots) {
    return int(cudaErrorInvalidValue);
  }
  bje::bje_round_multi_plain_quad_kernel<<<args->blocks, bje::kBlockThreads, 0,
                                           cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_multi_plain_quad_terminal(const bje::MultiPlainQuadTerminalArgs* args,
                                             void* stream) {
  if (!args || !args->data || args->shape_count == 0u || args->shape_count > bje::kMaxMultiShapes) {
    return int(cudaErrorInvalidValue);
  }
  bje::bje_multi_plain_quad_terminal_kernel<<<1, 32, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_tail_run(const bje::TailArgs* args, void* stream) {
  if (!args || !args->state || !args->members || args->num_tail_rounds > bje::kMaxTailRounds) {
    return int(cudaErrorInvalidValue);
  }
  for (uint32_t step = 0u; step < args->num_tail_rounds; ++step) {
    if (args->round_joint_degree[step] == 0u || args->round_joint_degree[step] >= bje::kWireSlots) {
      return int(cudaErrorInvalidValue);
    }
  }
  bje::bje_tail_run_kernel<<<1, bje::kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_schedule_ops(const bje::ScheduleOpsArgs* args, void* stream) {
  if (!args) return int(cudaErrorInvalidValue);
  switch (args->action) {
    case bje::kActionCheckU128Bound:
      if (!args->src || !args->chunk) return int(cudaErrorInvalidValue);
      break;
    case bje::kActionChunkFinalize:
      if (!args->dst || !args->chunk) return int(cudaErrorInvalidValue);
      break;
    case bje::kActionChunkLoad:
      if (!args->state || !args->data || !args->chunk) return int(cudaErrorInvalidValue);
      break;
    case bje::kActionChunkStore:
      if (!args->state || !args->data || !args->dst || !args->chunk ||
          (args->op_end != 0u && !args->src)) {
        return int(cudaErrorInvalidValue);
      }
      break;
    default:
      if (!args->state || !args->data) return int(cudaErrorInvalidValue);
      break;
  }
  bje::bje_schedule_ops_kernel<<<1, bje::kBlockThreads, 0, cudaStream_t(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int bje_schedule_grind(const bje::Command* ops, uint32_t index, bje::F128* data,
                                  bje::BatchState* state, void* scratch, uint32_t sms,
                                  uint32_t bits, void* stream) {
  void* args[] = {&ops, &index, &data, &state, &scratch};
  const unsigned work =
      unsigned((bje::grind_chunk(bits) + bje::kGrindThreads - 1u) / bje::kGrindThreads);
  const uint64_t resident = uint64_t(sms) * bje::kGrindBlocksPerSm;
  const unsigned blocks = work < resident ? work : unsigned(resident);
  return int(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(bje::bje_grind_kernel),
                                         blocks, bje::kGrindThreads, args, 0,
                                         cudaStream_t(stream)));
}
