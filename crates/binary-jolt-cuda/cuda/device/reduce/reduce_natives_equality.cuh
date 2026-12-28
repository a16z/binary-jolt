#pragma once

struct EqualityHeader {
  F128 previous;
  F128 entry;
  F128 bound_eq3;
  F128 r3_r;
  F128 r5_r;
  F128 bc4[2];
  F128 bc5[2];
  F128 ram4[2];
  F128 ram5[2];
};
static_assert(sizeof(EqualityHeader) == 13 * sizeof(F128));

struct EqualityLow {
  F128 q3, q4, q5, bc3_0, bc3_d;
};
static_assert(sizeof(EqualityLow) == 5 * sizeof(F128));

struct TileEq {
  F128 q3_hi, q4_hi, q5_hi;
  F128 bc4[2], bc5[2];
  F128 ram4[2], ram5[2];
  F128 shifted;
};

__device__ __forceinline__ unsigned equality_low_bits(const Args& a) {
  return a.round + 1 < a.lo_bits ? a.lo_bits - (a.round + 1) : 0;
}

__host__ __device__ inline uint64_t equality_entries(const Args& a) {
  const unsigned next = a.round + 1;
  return next <= a.lo_bits ? uint64_t(1) << (a.lo_bits - next)
                           : uint64_t(3) << (a.log_t - next);
}

__device__ __forceinline__ F128* equality_scratch(const Args& a) {
  return a.scratch + kPoint + (1u << a.lo_bits) + (1u << (a.log_t - a.lo_bits));
}

__device__ __forceinline__ EqualityHeader* equality_header(const Args& a) {
  return reinterpret_cast<EqualityHeader*>(equality_scratch(a));
}

__device__ __forceinline__ EqualityLow* equality_low(const Args& a) {
  return reinterpret_cast<EqualityLow*>(equality_scratch(a) + 13);
}

__device__ __forceinline__ F128* equality_high(const Args& a) {
  return equality_scratch(a) + 13 + 5 * (1u << (a.lo_bits == 0 ? 0 : a.lo_bits - 1));
}

__device__ __forceinline__ F128 equality_tail(const F128* point, unsigned start, unsigned end,
                                               unsigned index, F128Mul mul) {
  F128 weight{1, 0};
  if (start < end) {
    weight = eq_factor(point[start], index & 1);
    for (unsigned k = start + 1; k < end; ++k)
      weight = mul(weight, eq_factor(point[k], (index >> (k - start)) & 1));
  }
  return weight;
}

__device__ __forceinline__ void equality_scale(F128 (&out)[2], F128 coefficient,
                                                F128 coordinate, F128Mul mul) {
  out[1] = mul(coefficient, coordinate);
  out[0] = f128_add(coefficient, out[1]);
}

// The predecessor term has an ordinary component for nonzero bound digits and a carry for
// digit zero. For bound challenges r and equality point q, J sums eq(r,j) eq(q,j-1) over j>0;
// K = eq(r,0) eq(q,max). Adding the next low coordinate maps J to J(1+q+r)+Kr(1+q).
__device__ __forceinline__ void prepare_equality(const Args& a, F128Mul mul) {
  const unsigned bound = a.round, low_bits = equality_low_bits(a);
  const unsigned width = 1u << low_bits;
  const F128* const points = a.consts + a.offsets.chunks + chunk_tables(a) * kChunkTable;
  const F128* const scaled = a.scratch + kScaled;
  __shared__ F128 bound_eqs[3];
  __shared__ F128 bc3_coeff[2];
  __shared__ F128 previous[2];
  if (threadIdx.x < 3) {
    const unsigned q = threadIdx.x;
    const F128* const point = points + q * a.log_t;
    F128 bound_eq{1, 0};
    F128 nonzero_sum = zero(), carry{1, 0}, entry{1, 0};
    for (unsigned k = 0; k < bound; ++k) {
      const F128 r = *a.draws[k], coordinate = point[k];
      const F128 factor = one_plus(f128_add(coordinate, r));
      bound_eq = mul(bound_eq, factor);
      if (q == 0) {
        nonzero_sum = f128_add(mul(nonzero_sum, factor), mul(carry, mul(r, one_plus(coordinate))));
        carry = mul(carry, mul(one_plus(r), coordinate));
        entry = mul(entry, one_plus(r));
      }
    }
    bound_eqs[q] = bound_eq;
    const F128 coordinate = point[bound];
    if (q == 0) {
      const F128 bytecode = mul(scaled[kScaledFolds], bound_eq);
      const F128 shift = scaled[kScaledFolds + 4];
      equality_scale(bc3_coeff, f128_add(bytecode, mul(shift, nonzero_sum)), coordinate, mul);
      equality_scale(previous, mul(shift, carry), coordinate, mul);
      if (blockIdx.x == 0) {
        auto* const hdr = equality_header(a);
        hdr->previous =
            mul(previous[1], equality_tail(point, bound + 1, bound + 1 + low_bits, width - 1, mul));
        hdr->entry = mul(entry, scaled[kScaledFolds + 3]);
        hdr->bound_eq3 = bound_eq;
        hdr->r3_r = coordinate;
      }
    } else if (q == 1) {
      if (blockIdx.x == 0) {
        auto* const hdr = equality_header(a);
        const F128 c0 = one_plus(coordinate);
        const F128 bc4 = scaled[kScaledFolds + 1];
        hdr->bc4[0] = mul(bc4, c0);
        hdr->bc4[1] = bc4;
        const F128 ram4 = scaled[kScaledRam];
        hdr->ram4[0] = mul(ram4, c0);
        hdr->ram4[1] = ram4;
      }
    } else {
      if (blockIdx.x == 0) {
        auto* const hdr = equality_header(a);
        const F128 c0 = one_plus(coordinate);
        hdr->r5_r = coordinate;
        const F128 bc5 = scaled[kScaledFolds + 2];
        hdr->bc5[0] = mul(bc5, c0);
        hdr->bc5[1] = bc5;
        const F128 ram5 = scaled[kScaledRam + 1];
        hdr->ram5[0] = mul(ram5, c0);
        hdr->ram5[1] = ram5;
      }
    }
  }
  __syncthreads();
  const F128 bc3_odd = f128_add(bc3_coeff[1], previous[0]);
  for (unsigned i = global_thread(); i < width; i += grid_stride()) {
    const unsigned start = bound + 1, end = start + low_bits;
    const F128 q3_raw = equality_tail(points, start, end, i, mul);
    const F128 q4_raw = equality_tail(points + a.log_t, start, end, i, mul);
    const F128 q5_raw = equality_tail(points + 2 * a.log_t, start, end, i, mul);
    EqualityLow& out = equality_low(a)[i];
    out.q3 = mul(q3_raw, bound_eqs[0]);
    out.q4 = mul(q4_raw, bound_eqs[1]);
    out.q5 = mul(q5_raw, bound_eqs[2]);
    // The predecessor of the odd endpoint stays in this low tile. The even endpoint at i=0
    // crosses from the preceding high tile and is added when reading the pair.
    F128 b0 = mul(q3_raw, bc3_coeff[0]);
    const F128 b1 = mul(q3_raw, bc3_odd);
    if (i != 0) {
      const F128 q3_previous = equality_tail(points, start, end, i - 1, mul);
      b0 = f128_add(b0, mul(q3_previous, previous[1]));
    }
    out.bc3_0 = b0;
    out.bc3_d = f128_add(b0, b1);
  }
  if (bound >= a.lo_bits) {
    const unsigned high_width = 1u << (a.log_t - bound - 1);
    for (unsigned i = global_thread(); i < 3 * high_width; i += grid_stride()) {
      const unsigned q = i / high_width;
      equality_high(a)[i] =
          equality_tail(points + q * a.log_t, bound + 1, a.log_t, i % high_width, mul);
    }
  }
}

__device__ __forceinline__ F128 equality_high_at(const Args& a, unsigned q, uint64_t index) {
  if (a.round < a.lo_bits) return a.consts[a.offsets.eq[q] + (1u << a.lo_bits) + index];
  return equality_high(a)[(q << (a.log_t - a.round - 1)) + index];
}

__device__ __forceinline__ void load_tile_eq(const Args& a, uint64_t high, F128Mul mul,
                                             TileEq& teq) {
  const EqualityHeader& hdr = *equality_header(a);
  const F128 q3_hi = equality_high_at(a, 0, high);
  const F128 q4_hi = equality_high_at(a, 1, high);
  const F128 q5_hi = equality_high_at(a, 2, high);
  teq.q3_hi = q3_hi;
  teq.q4_hi = q4_hi;
  teq.q5_hi = q5_hi;
  teq.bc4[0] = mul(hdr.bc4[0], q4_hi);
  teq.bc4[1] = mul(hdr.bc4[1], q4_hi);
  teq.bc5[0] = mul(hdr.bc5[0], q5_hi);
  teq.bc5[1] = mul(hdr.bc5[1], q5_hi);
  teq.ram4[0] = mul(hdr.ram4[0], q4_hi);
  teq.ram4[1] = mul(hdr.ram4[1], q4_hi);
  teq.ram5[0] = mul(hdr.ram5[0], q5_hi);
  teq.ram5[1] = mul(hdr.ram5[1], q5_hi);
  teq.shifted = high == 0 ? hdr.entry : mul(hdr.previous, equality_high_at(a, 0, high - 1));
}

__device__ __forceinline__ void tile_wb(const TileEq& teq, const EqualityLow& eq, unsigned low,
                                        F128Mul mul, F128& w0, F128& wd) {
  F128Accumulator a0, ad;
  a0.add(eq.q4, teq.bc4[0], mul.zero);
  a0.add(eq.q5, teq.bc5[0], mul.zero);
  a0.add(eq.bc3_0, teq.q3_hi, mul.zero);
  ad.add(eq.q4, teq.bc4[1], mul.zero);
  ad.add(eq.q5, teq.bc5[1], mul.zero);
  ad.add(eq.bc3_d, teq.q3_hi, mul.zero);
  w0 = a0.reduce();
  wd = ad.reduce();
  if (low == 0) {
    w0 = f128_add(w0, teq.shifted);
    wd = f128_add(wd, teq.shifted);
  }
}

__device__ __forceinline__ void tile_wr(const TileEq& teq, const EqualityLow& eq, F128Mul mul,
                                        F128& w0, F128& wd) {
  F128Accumulator a0, ad;
  a0.add(eq.q4, teq.ram4[0], mul.zero);
  a0.add(eq.q5, teq.ram5[0], mul.zero);
  ad.add(eq.q4, teq.ram4[1], mul.zero);
  ad.add(eq.q5, teq.ram5[1], mul.zero);
  w0 = a0.reduce();
  wd = ad.reduce();
}

__device__ __forceinline__ void equality_pair(const Args& a, unsigned f, uint64_t i, F128Mul mul,
                                               F128& v0, F128& v1) {
  const unsigned bits = equality_low_bits(a);
  const unsigned low = i & ((1u << bits) - 1);
  const uint64_t high = i >> bits;
  const EqualityHeader& hdr = *equality_header(a);
  const EqualityLow& eq = equality_low(a)[low];
  if (f == 0 || f == 2) {
    const unsigned q = f == 0 ? 0 : 2;
    const F128 s = mul(f == 0 ? eq.q3 : eq.q5, equality_high_at(a, q, high));
    v1 = mul(s, f == 0 ? hdr.r3_r : hdr.r5_r);
    v0 = f128_add(s, v1);
  } else {
    const F128 s4 = mul(eq.q4, equality_high_at(a, 1, high));
    const F128 s5 = mul(eq.q5, equality_high_at(a, 2, high));
    const F128* const c4 = f == 4 ? hdr.bc4 : hdr.ram4;
    const F128* const c5 = f == 4 ? hdr.bc5 : hdr.ram5;
    const F128 q3 = f == 4 ? equality_high_at(a, 0, high) : zero();
    F128Accumulator a0;
    a0.add(s4, c4[0], mul.zero);
    a0.add(s5, c5[0], mul.zero);
    if (f == 4) a0.add(eq.bc3_0, q3, mul.zero);
    v0 = a0.reduce();
    F128Accumulator ad;
    ad.add(s4, c4[1], mul.zero);
    ad.add(s5, c5[1], mul.zero);
    if (f == 4) ad.add(eq.bc3_d, q3, mul.zero);
    const F128 vd = ad.reduce();
    v1 = f128_add(v0, vd);
    if (f == 4 && low == 0) {
      const F128 shifted =
          high == 0 ? hdr.entry : mul(hdr.previous, equality_high_at(a, 0, high - 1));
      v0 = f128_add(v0, shifted);
    }
  }
}
