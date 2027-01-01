#pragma once

// The product of two digit lines, from its values at 0, 1 and infinity.
struct Quadratic {
  F128 c[3];
};

__device__ __forceinline__ Quadratic quadratic(F128 x, F128 y, F128 u, F128 v, F128Mul mul) {
  const F128 lo = mul(x, u), hi = mul(f128_add(x, y), f128_add(u, v));
  return {{lo, f128_add(mul(y, v), f128_add(lo, hi)), hi}};
}

// Descending order permits in-place multiplication. The indices are static
// so nvcc can keep both halves in registers.
template <int Degree>
__device__ __forceinline__ void extend(F128* p, const Quadratic& q, F128Mul mul) {
#pragma unroll
  for (int j = Degree + 2; j >= 0; --j) {
    F128Accumulator sum;
#pragma unroll
    for (int k = 0; k <= 2; ++k)
      if (j >= k && j - k <= Degree) sum.add(p[j - k], q.c[k], mul.zero);
    p[j] = sum.reduce();
  }
}

// Each side has at most N-2 digits and one linear equality weight.
// Keep two degree-4 (or degree-6) halves, then apply the weight to one.
template <int N>
struct Address {
  static constexpr int Half = (N - 2) / 2;
  static_assert(Half == 4 || Half == 6);
  static constexpr int Rows = N + (N == 14 ? Half + 2 : 0);
  F128 left[Half + 1], right[Half + 2];

  __device__ __forceinline__ void append(F128* p, int offset, const Quadratic& q, F128Mul mul) {
    if (offset == 0) {
#pragma unroll
      for (int j = 0; j < 3; ++j) p[j] = q.c[j];
    } else if (offset == 2) {
      extend<2>(p, q, mul);
    } else if constexpr (Half == 6) {
      extend<4>(p, q, mul);
    }
  }

  __device__ __forceinline__ void finish(F128 x, F128 y, F128 acc[][kBlockThreads],
                                         F128Mul mul) {
    const F128 delta = f128_add(x, y);
#pragma unroll
    for (int j = Half + 1; j >= 0; --j) {
      F128Accumulator sum;
      if (j <= Half) sum.add(right[j], x, mul.zero);
      if (j > 0) sum.add(right[j - 1], delta, mul.zero);
      if constexpr (N == 14)
        acc[N + j][threadIdx.x] = sum.reduce();
      else
        right[j] = sum.reduce();
    }
    // The 14-coefficient case cannot hold all the product diagonals in
    // registers. Walk the weighted half in shared memory one row at a time.
    constexpr int unroll = N == 14 ? 1 : N;
#pragma unroll unroll
    for (int j = N - 1; j >= 0; --j) {
      F128Accumulator sum;
#pragma unroll
      for (int k = 0; k <= Half; ++k) {
        if (j < k || j - k > Half + 1) continue;
        if constexpr (N == 14)
          sum.add(left[k], acc[N + j - k][threadIdx.x], mul.zero);
        else
          sum.add(left[k], right[j - k], mul.zero);
      }
      acc[j][threadIdx.x] = f128_add(acc[j][threadIdx.x], sum.reduce());
    }
  }
};
