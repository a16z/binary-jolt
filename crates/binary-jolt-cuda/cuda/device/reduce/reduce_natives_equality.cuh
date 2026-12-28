#pragma once

struct EqualityLow {
  F128 q3, q4, q5, bc3_0, bc3_1;
};
static_assert(sizeof(EqualityLow) == 5 * sizeof(F128));

struct EqualityHeader {
  F128 previous, entry;
  F128 e3, e5;
  F128 wb4, wb5, wr4, wr5;
  F128 c0, c1, c2;
};
static_assert(sizeof(EqualityHeader) == 11 * sizeof(F128));

struct TileEq {
  F128 e3_hi, e3_hi_c0;
  F128 e5_hi, e5_hi_c2;
  F128 eq3_hi, bc_carry;
  F128 wb4_0, wb4_d, wb5_0, wb5_d;
  F128 wr4_0, wr4_d, wr5_0, wr5_d;
};

__host__ __device__ inline unsigned equality_low_bits(const Args& a) {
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
  return reinterpret_cast<EqualityLow*>(equality_scratch(a) + 11);
}

__device__ __forceinline__ F128* equality_high(const Args& a) {
  return equality_scratch(a) + 11 + 5 * (1u << (a.lo_bits == 0 ? 0 : a.lo_bits - 1));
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

__device__ __forceinline__ void equality_scale(F128 (&out)[2], F128 coefficient, F128 coordinate,
                                               F128Mul mul) {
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
  __shared__ F128 bc3_0_c, bc3_1_c, prev_1_c;
  if (threadIdx.x < 3) {
    const unsigned q = threadIdx.x;
    const F128* const point = points + q * a.log_t;
    F128 bound_eq{1, 0};
    F128 nonzero = zero(), carry{1, 0}, entry{1, 0};
    for (unsigned k = 0; k < bound; ++k) {
      const F128 r = *a.draws[k], coordinate = point[k];
      const F128 factor = one_plus(f128_add(coordinate, r));
      bound_eq = mul(bound_eq, factor);
      if (q == 0) {
        nonzero = f128_add(mul(nonzero, factor), mul(carry, mul(r, one_plus(coordinate))));
        carry = mul(carry, mul(one_plus(r), coordinate));
        entry = mul(entry, one_plus(r));
      }
    }
    const F128 coordinate = point[bound];
    const F128 bytecode = mul(scaled[kScaledFolds + q], bound_eq);
    auto* const hdr = equality_header(a);
    if (q == 0) {
      const F128 shift = scaled[kScaledFolds + 4];
      F128 bc3[2], prev[2];
      equality_scale(bc3, f128_add(bytecode, mul(shift, nonzero)), coordinate, mul);
      equality_scale(prev, mul(shift, carry), coordinate, mul);
      bc3_0_c = bc3[0];
      bc3_1_c = f128_add(bc3[1], prev[0]);
      prev_1_c = prev[1];
      if (blockIdx.x == 0) {
        hdr->previous =
            mul(prev[1], equality_tail(point, bound + 1, bound + 1 + low_bits, width - 1, mul));
        hdr->entry = mul(entry, scaled[kScaledFolds + 3]);
        hdr->e3 = bound_eq;
        hdr->c0 = coordinate;
      }
    } else if (q == 1) {
      if (blockIdx.x == 0) {
        hdr->wb4 = bytecode;
        hdr->wr4 = mul(scaled[kScaledRam], bound_eq);
        hdr->c1 = coordinate;
      }
    } else {
      if (blockIdx.x == 0) {
        hdr->e5 = bound_eq;
        hdr->wb5 = bytecode;
        hdr->wr5 = mul(scaled[kScaledRam + 1], bound_eq);
        hdr->c2 = coordinate;
      }
    }
  }
  __syncthreads();
  for (unsigned i = global_thread(); i < width; i += grid_stride()) {
    const unsigned start = bound + 1, end = start + low_bits;
    const F128 q3 = equality_tail(points, start, end, i, mul);
    const F128 q4 = equality_tail(points + a.log_t, start, end, i, mul);
    const F128 q5 = equality_tail(points + 2 * a.log_t, start, end, i, mul);
    F128 bc3_0 = mul(q3, bc3_0_c);
    // The predecessor of low == 0 uses the preceding high tile, carried by TileEq::bc_carry.
    if (i != 0) {
      const F128 q3_prev = equality_tail(points, start, end, i - 1, mul);
      bc3_0 = f128_add(bc3_0, mul(q3_prev, prev_1_c));
    }
    equality_low(a)[i] = {q3, q4, q5, bc3_0, mul(q3, bc3_1_c)};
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

// Warp-cooperative fill of `TileEq` for one `high` index using lanes 0..7.
__device__ __forceinline__ void load_tile_eq(const Args& a, const EqualityHeader* hdr,
                                             uint64_t high, unsigned lane, TileEq& tile,
                                             F128Mul mul) {
  if (lane < 8u) {
    F128 lhs = zero(), rhs = zero(), c_one = zero();
    if (lane == 0u) {
      lhs = hdr->e3;
      rhs = equality_high_at(a, 0, high);
      c_one = one_plus(hdr->c0);
    } else if (lane == 1u) {
      lhs = hdr->e5;
      rhs = equality_high_at(a, 2, high);
      c_one = one_plus(hdr->c2);
    } else if (lane == 2u) {
      lhs = hdr->wb4;
      rhs = equality_high_at(a, 1, high);
      c_one = one_plus(hdr->c1);
    } else if (lane == 3u) {
      lhs = hdr->wb5;
      rhs = equality_high_at(a, 2, high);
      c_one = one_plus(hdr->c2);
    } else if (lane == 4u) {
      lhs = hdr->wr4;
      rhs = equality_high_at(a, 1, high);
      c_one = one_plus(hdr->c1);
    } else if (lane == 5u) {
      lhs = hdr->wr5;
      rhs = equality_high_at(a, 2, high);
      c_one = one_plus(hdr->c2);
    } else if (lane == 6u) {
      lhs = hdr->previous;
      rhs = high == 0 ? zero() : equality_high_at(a, 0, high - 1);
    } else {
      tile.eq3_hi = equality_high_at(a, 0, high);
    }
    if (lane < 7u) {
      const F128 val = (lane == 6u && high == 0) ? hdr->entry : mul(lhs, rhs);
      const F128 val0 = lane < 6u ? mul(val, c_one) : zero();
      if (lane == 0u) {
        tile.e3_hi = val;
        tile.e3_hi_c0 = val0;
      } else if (lane == 1u) {
        tile.e5_hi = val;
        tile.e5_hi_c2 = val0;
      } else if (lane == 2u) {
        tile.wb4_d = val;
        tile.wb4_0 = val0;
      } else if (lane == 3u) {
        tile.wb5_d = val;
        tile.wb5_0 = val0;
      } else if (lane == 4u) {
        tile.wr4_d = val;
        tile.wr4_0 = val0;
      } else if (lane == 5u) {
        tile.wr5_d = val;
        tile.wr5_0 = val0;
      } else {
        tile.bc_carry = val;
      }
    }
  }
  __syncwarp();
}
