#pragma once

// Cooperative warp point-parallel evaluation over finite points x_k = poly(k) in GF(2^128)
// modulo z^128 + z^7 + z^2 + z + 1 (P = 10 for degree <= 9, P = 14 for 10 <= degree <= 13).

__device__ __forceinline__ F128 shfl_lane(F128 v, int src_lane) {
  const uint32_t a = __shfl_sync(0xffffffffu, uint32_t(v.lo), src_lane);
  const uint32_t b = __shfl_sync(0xffffffffu, uint32_t(v.lo >> 32), src_lane);
  const uint32_t c = __shfl_sync(0xffffffffu, uint32_t(v.hi), src_lane);
  const uint32_t d = __shfl_sync(0xffffffffu, uint32_t(v.hi >> 32), src_lane);
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}

// Bank-conflict-free warp-local Karatsuba product-sum storage (6 x uint64_t per lane).
template <unsigned ActiveLanes>
struct alignas(16) SmemAcc {
  uint32_t limbs[12][ActiveLanes];
};

template <unsigned ActiveLanes>
__device__ __forceinline__ void smem_acc_zero(SmemAcc<ActiveLanes>& sa, unsigned lane) {
  if (lane < ActiveLanes) {
#pragma unroll
    for (unsigned j = 0; j < 12u; ++j) sa.limbs[j][lane] = 0u;
  }
}

template <unsigned ActiveLanes>
__device__ __forceinline__ uint64_t smem_acc_load(const SmemAcc<ActiveLanes>& sa, unsigned idx,
                                                  unsigned lane) {
  return uint64_t(sa.limbs[2u * idx][lane]) | (uint64_t(sa.limbs[2u * idx + 1u][lane]) << 32);
}

template <unsigned ActiveLanes>
__device__ __forceinline__ void smem_acc_store(SmemAcc<ActiveLanes>& sa, unsigned idx,
                                               unsigned lane, uint64_t v) {
  sa.limbs[2u * idx][lane] = uint32_t(v);
  sa.limbs[2u * idx + 1u][lane] = uint32_t(v >> 32);
}

// Adds an unreduced Karatsuba product a * b into SmemAcc one limb at a time (2 live acc regs).
template <unsigned ActiveLanes>
__device__ __forceinline__ void smem_acc_add_prod(SmemAcc<ActiveLanes>& sa, unsigned lane, F128 a,
                                                  F128 b, F128Mul mul) {
  const uint64_t z = mul.zero;
  const uint64_t a_cross = a.lo ^ a.hi ^ z;
  const uint64_t b_cross = b.lo ^ b.hi ^ z;
  a.lo ^= z;
  a.hi ^= z;
  b.lo ^= z;
  b.hi ^= z;
  smem_acc_store(sa, 0u, lane, bjc::clmad_lo(a.lo, b.lo, smem_acc_load(sa, 0u, lane)));
  smem_acc_store(sa, 1u, lane, bjc::clmad_hi(a.lo, b.lo, smem_acc_load(sa, 1u, lane)));
  smem_acc_store(sa, 2u, lane, bjc::clmad_lo(a.hi, b.hi, smem_acc_load(sa, 2u, lane)));
  smem_acc_store(sa, 3u, lane, bjc::clmad_hi(a.hi, b.hi, smem_acc_load(sa, 3u, lane)));
  smem_acc_store(sa, 4u, lane, bjc::clmad_lo(a_cross, b_cross, smem_acc_load(sa, 4u, lane)));
  smem_acc_store(sa, 5u, lane, bjc::clmad_hi(a_cross, b_cross, smem_acc_load(sa, 5u, lane)));
}

// Adds an already-reduced F128 directly into SmemAcc without clmad.
template <unsigned ActiveLanes>
__device__ __forceinline__ void smem_acc_add_reduced(SmemAcc<ActiveLanes>& sa, unsigned lane,
                                                     F128 v) {
  smem_acc_store(sa, 0u, lane, smem_acc_load(sa, 0u, lane) ^ v.lo);
  smem_acc_store(sa, 4u, lane, smem_acc_load(sa, 4u, lane) ^ v.lo ^ v.hi);
}

template <unsigned ActiveLanes>
__device__ __forceinline__ F128 smem_acc_reduce(const SmemAcc<ActiveLanes>& sa, unsigned lane) {
  F128Accumulator acc;
  acc.l0 = smem_acc_load(sa, 0u, lane);
  acc.h0 = smem_acc_load(sa, 1u, lane);
  acc.l2 = smem_acc_load(sa, 2u, lane);
  acc.h2 = smem_acc_load(sa, 3u, lane);
  acc.lm = smem_acc_load(sa, 4u, lane);
  acc.hm = smem_acc_load(sa, 5u, lane);
  return acc.reduce();
}

__device__ __forceinline__ F128 mul_z(F128 v) {
  const uint64_t red = (v.hi >> 63) ? 0x87ULL : 0ULL;
  return {(v.lo << 1) ^ red, (v.hi << 1) | (v.lo >> 63)};
}

__device__ __forceinline__ F128 mask_f128(bool cond, F128 v) { return cond ? v : zero(); }

// Multiplies by poly(pt) for pt in 0..15 in GF(2^128) using Horner form (4 regs, 3 shifts).
__device__ __forceinline__ F128 mul_pt(unsigned pt, F128 v) {
  F128 r = mul_z(mask_f128((pt & 8u) != 0u, v));
  r = mul_z(f128_add(r, mask_f128((pt & 4u) != 0u, v)));
  r = mul_z(f128_add(r, mask_f128((pt & 2u) != 0u, v)));
  return f128_add(r, mask_f128((pt & 1u) != 0u, v));
}

__device__ __forceinline__ F128 eval_line(unsigned pt, F128 a, F128 b) {
  return f128_add(a, mul_pt(pt, b));
}

__device__ __forceinline__ F128 eval_quad(unsigned pt, F128 a, F128 b, F128 c) {
  return f128_add(a, mul_pt(pt, f128_add(b, mul_pt(pt, c))));
}

// Inverses of poly(d) for d in 0..15 in GF(2^128) / (z^128 + z^7 + z^2 + z + 1).
__constant__ F128 kInvSmall[16] = {
    {0x0000000000000000ULL, 0x0000000000000000ULL},
    {0x0000000000000001ULL, 0x0000000000000000ULL},
    {0x0000000000000043ULL, 0x8000000000000000ULL},
    {0xffffffffffffff82ULL, 0xffffffffffffffffULL},
    {0x0000000000000062ULL, 0xc000000000000000ULL},
    {0x555555555555557eULL, 0x5555555555555555ULL},
    {0xffffffffffffffc1ULL, 0x7fffffffffffffffULL},
    {0xdb6db6db6db6db5aULL, 0x6db6db6db6db6db6ULL},
    {0x0000000000000031ULL, 0x6000000000000000ULL},
    {0x4924924924924936ULL, 0x2492492492492492ULL},
    {0xaaaaaaaaaaaaaabfULL, 0x2aaaaaaaaaaaaaaaULL},
    {0x2e5cb972e5cb9766ULL, 0x972e5cb972e5cb97ULL},
    {0xffffffffffffffa3ULL, 0xbfffffffffffffffULL},
    {0x3a74e9d3a74e9d77ULL, 0x9d3a74e9d3a74e9dULL},
    {0x6db6db6db6db6dadULL, 0x36db6db6db6db6dbULL},
    {0x333333333333332aULL, 0x3333333333333333ULL},
};

// Converts evaluations v[k] = f(poly(k)) for k in 0..P-1 into monomial coefficients in place.
template <int P>
__device__ __forceinline__ void newton_interpolate(F128* v, F128Mul mul) {
  for (unsigned j = 1; j < unsigned(P); ++j) {
    for (unsigned i = unsigned(P - 1); i >= j; --i) {
      const unsigned d = i ^ (i - j);
      const F128 diff = f128_add(v[i], v[i - 1]);
      v[i] = (d == 1u) ? diff : mul(diff, kInvSmall[d]);
    }
  }
  // x_0 = 0, so the k = 0 pass is a no-op.
  for (int k = P - 2; k >= 1; --k) {
    for (int i = k; i < P - 1; ++i) {
      v[i] = f128_add(v[i], mul_pt(unsigned(k), v[i + 1]));
    }
  }
}

template <int P>
__device__ __forceinline__ unsigned pair_mask(bool pred, unsigned p_base) {
  return (__ballot_sync(0xffffffffu, pred) >> p_base) & ((1u << P) - 1u);
}

// XOR-reduces `v` across the P lanes of a pair [p_base .. p_base + P - 1] and broadcasts
// the result to every lane in the pair. Inactive lanes pass p_base = 0, pt = 0.
template <int P>
__device__ __forceinline__ F128 pair_xor_reduce(F128 v, unsigned p_base, unsigned pt) {
  static_assert(P == 10 || P == 14);
  F128 t = shfl_lane(v, int(p_base + (pt ^ 1u)));
  v = f128_add(v, t);
  constexpr unsigned bound2 = P == 10 ? 8u : 12u;
  const unsigned s2 = (pt < bound2) ? (pt ^ 2u) : pt;
  t = shfl_lane(v, int(p_base + s2));
  if (pt < bound2) v = f128_add(v, t);
  const unsigned s4 = (pt < 8u) ? (pt ^ 4u) : pt;
  t = shfl_lane(v, int(p_base + s4));
  if (pt < 8u) v = f128_add(v, t);
  const F128 head = shfl_lane(v, int(p_base));
  const F128 mid = shfl_lane(v, int(p_base + 8u));
  F128 out = f128_add(head, mid);
  if constexpr (P == 14) {
    out = f128_add(out, shfl_lane(v, int(p_base + 12u)));
  }
  return out;
}

__device__ __forceinline__ unsigned nth_set_bit(unsigned mask, unsigned n) {
  for (unsigned k = 0; k < n; ++k) mask &= mask - 1u;
  return mask ? (unsigned(__ffs(mask)) - 1u) : 0u;
}

// Keeps at most `cap` lowest set bits of `const_mask` for the scalar constant tree;
// any excess constant chunks stay in `var_mask` to be multiplied in the point loop.
__device__ __forceinline__ void cap_const_mask(unsigned& const_mask, unsigned& var_mask,
                                               unsigned cap) {
  unsigned kept = 0u, rem = const_mask;
  for (unsigned j = 0; j < cap && rem != 0u; ++j) {
    const unsigned lsb = rem & (0u - rem);
    kept |= lsb;
    rem ^= lsb;
  }
  var_mask |= rem;
  const_mask = kept;
}

// Multiplies constant chunks in `const_mask` (up to 6 bits, held in lane `my_a`) into
// the linear weight `smem_w[0..1]` in place using 3 cooperative lanes, then multiplies
// the remaining varying chunks (`var_mask`, linear or quadratic) at each lane's point
// x_pt and accumulates into `sa`.
template <int P, bool Quad, unsigned ActiveLanes>
__device__ __forceinline__ void accumulate_side(bool side_active, unsigned lane, unsigned p_base,
                                                unsigned pt, unsigned const_mask,
                                                unsigned var_mask, F128 my_a, F128 my_b, F128 my_c,
                                                F128* smem_w, SmemAcc<ActiveLanes>& sa,
                                                F128Mul mul) {
  const unsigned cm = side_active ? const_mask : 0u;
  const unsigned k = unsigned(__popc(cm));
  if (__any_sync(0xffffffffu, k >= 1u)) {
    const unsigned m = pt < 3u ? pt : 0u;
    F128 p_val = shfl_lane(my_a, int(p_base + nth_set_bit(cm, 2u * m)));
    if (__any_sync(0xffffffffu, k >= 2u)) {
      const F128 rhs = shfl_lane(my_a, int(p_base + nth_set_bit(cm, 2u * m + 1u)));
      if (pt < 3u && 2u * m + 1u < k) p_val = mul(p_val, rhs);
    }
    F128 q0 = shfl_lane(p_val, int(p_base + 0u));
    F128 w_lane = (pt == 0u) ? smem_w[0] : smem_w[1];
    // L2: lane 0 -> p0*p1 (k >= 3), lanes 1..2 -> p2 * {w0, wd} (k >= 5).
    if (__any_sync(0xffffffffu, k >= 3u)) {
      const F128 pa = shfl_lane(p_val, int(p_base + (pt == 0u ? 0u : 2u)));
      const F128 pb = shfl_lane(p_val, int(p_base + 1u));
      F128 l2 = zero();
      if (pt < 3u) {
        const bool do_mul = (pt == 0u) ? (k >= 3u) : (k >= 5u);
        const F128 op_b = (pt == 0u) ? pb : smem_w[pt - 1u];
        l2 = do_mul ? mul(pa, op_b) : (pt == 0u ? pa : op_b);
      }
      q0 = shfl_lane(l2, int(p_base + 0u));
      w_lane = shfl_lane(l2, int(p_base + (pt == 0u ? 1u : 2u)));
    }
    // L3: lanes 0..1 -> q0 * {w0, wd} (k >= 1).
    if (side_active && pt < 2u && k >= 1u) {
      smem_w[pt] = mul(q0, w_lane);
    }
    __syncwarp();
  }

  unsigned rem = side_active ? var_mask : 0u;
  F128 prod = zero();
  bool has_prod = false;
  while (__any_sync(0xffffffffu, rem != 0u)) {
    const unsigned idx = rem ? (unsigned(__ffs(rem)) - 1u) : 0u;
    F128 val = zero();
    if constexpr (Quad) {
      val = mul_pt(pt, shfl_lane(my_c, int(p_base + idx)));
    }
    val = mul_pt(pt, f128_add(shfl_lane(my_b, int(p_base + idx)), val));
    val = f128_add(shfl_lane(my_a, int(p_base + idx)), val);
    if (rem != 0u) {
      prod = has_prod ? mul(prod, val) : val;
      has_prod = true;
    }
    rem &= rem - 1u;
  }
  if (side_active) {
    const F128 w = eval_line(pt, smem_w[0], smem_w[1]);
    if (has_prod) {
      smem_acc_add_prod(sa, lane, prod, w, mul);
    } else {
      smem_acc_add_reduced(sa, lane, w);
    }
  }
}

// Evaluates one chunk or an adjacent chunk pair in R0 from packed InitialDigits,
// using kAdjacent on canonical pairs or falling back to initial_values_fast otherwise.
__device__ __forceinline__ void initial_quad_from_digits(const Args& a, unsigned c, bool paired,
                                                         InitialDigits l, InitialDigits r,
                                                         const uint16_t* r16, F128Mul mul,
                                                         F128& m0, F128& m1, F128& m2, F128& qa,
                                                         F128& qb, F128& qc) {
  if (paired && l.canonical() && r.canonical() && has_mirror_pairs<false>(a)) {
    l.add_slope(a, c, m2);
    r.add_slope(a, c + 1, m2);
    const F128* table = a.scratch + kAdjacent + source(a).adjacent[c / 2];
    const unsigned x = l.x() << a.widths[c + 1], y = l.y() << a.widths[c + 1];
    const unsigned rx = r.x(), ry = r.y();
    const F128 first = table[x + rx];
    if (x == y && rx == ry) {
      qa = first;
      qb = zero();
      qc = zero();
      return;
    }
    const F128 delta = f128_add(first, table[y + ry]);
    if (x == y || rx == ry) {
      qa = first;
      qb = delta;
      qc = zero();
      return;
    }
    const F128 linear = f128_add(table[x + ry], table[y + rx]);
    qa = first;
    qb = linear;
    qc = f128_add(delta, linear);
    return;
  }
  F128 x0 = zero(), x1 = zero();
  initial_values_fast(a, c, l, r16, mul, m0, m1, m2, x0, x1);
  if (!paired) {
    qa = x0;
    qb = f128_add(x0, x1);
    qc = zero();
    return;
  }
  F128 y0 = zero(), y1 = zero();
  initial_values_fast(a, c + 1, r, r16, mul, m0, m1, m2, y0, y1);
  qa = mul(x0, y0);
  qb = mul(x1, y1);
  x0 = f128_add(x0, x1);
  y0 = f128_add(y0, y1);
  qc = mul(x0, y0);
  qb = f128_add(qb, f128_add(qa, qc));
}
