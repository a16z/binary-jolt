#pragma once

template <int Round>
__device__ __forceinline__ void digit_pair(const Args& a, const Dictionary& dict, unsigned side,
                                            unsigned c, unsigned shift, uint64_t i, F128 r,
                                            F128Mul mul, F128 (&mirror)[3], F128& x, F128& y) {
  const unsigned f = kLeading + c;
  const unsigned flip = kLeading + a.chunks + mirror_index(a, c);
  F128 u, v;
  if constexpr (Round < 0) {
    fold_pair(a, f, i, r, mul, x, y);
    if (certified(a, c)) fold_pair(a, flip, i, r, mul, u, v);
  } else {
    const uint64_t first = (2 * i) << Round;
    endpoint<Round>(a, dict, side, c, shift, first, x, u);
    endpoint<Round>(a, dict, side, c, shift, first + (1u << Round), y, v);
  }
  put_pair(a, f, i, x, y);
  if (certified(a, c)) {
    put_pair(a, flip, i, u, v);
    add_quadratic(mirror, x, y, u, v, mul);
  }
}

template <int Round, int N>
__global__ void __launch_bounds__(kBlockThreads)
round_kernel(const __grid_constant__ Args a, F128Mul mul) {
  const Dictionary dict(a);
  F128 r{};
  if constexpr (Round < 0) r = *a.draws[a.round - 1];
  constexpr bool decoded = Round >= 0;
  constexpr bool separate = decoded && Round < 3;
  const bool grouped = separate && a.round < group_bits(a);
  const unsigned low = equality_low_bits(a);
  F128 acc[kLow] = {};
  __shared__ F128 high[N - kLow][kBlockThreads];
#pragma unroll
  for (int k = kLow; k < N; ++k) high[k - kLow][threadIdx.x] = zero();

  // Group lengths stay on device. Each side has its own equivalence
  // classes, including its own contribution to the mirror polynomial.
#pragma unroll 1
  for (unsigned pass = 0; pass < (separate ? 3u : 1u); ++pass) {
    const uint64_t pairs = grouped ? uint64_t(dict.count[pass]) << low : a.pairs;
    for (uint64_t t = global_thread(); t < pairs; t += grid_stride()) {
      uint64_t i = t;
      const F128* weights = nullptr;
      if (grouped) {
        const unsigned g = dict.ids[uint64_t(pass) * dict.groups + (t >> low)];
        i = (uint64_t(g) << low) | (t & ((1u << low) - 1));
        weights = dict.at(pass, g);
      }
      F128 mirror[3] = {};
#pragma unroll 1
      for (unsigned side = pass; side < (separate ? pass + 1 : 3u); ++side) {
        const unsigned begin = side == 0 ? 0 : side == 1 ? a.bytecode : a.bytecode + a.ram;
        const unsigned end = side == 0 ? a.bytecode : side == 1 ? a.bytecode + a.ram : a.chunks;
        Address<N> address;
        if (side < 2) {
          F128 x, y;
          if constexpr (decoded)
            equality_pair(a, 4 + side, i, mul, x, y, weights);
          else
            read_equality<Round>(a, 4 + side, i, r, mul, x, y);
          address.start(x, y);
        }
        unsigned shift = 0;
#pragma unroll 1
        for (unsigned c = begin; c < end; ++c) {
          F128 x, y;
          digit_pair<Round>(a, dict, side, c, shift, i, r, mul, mirror, x, y);
          if (side < 2) address.push(x, y, mul);
          shift += a.widths[c];
        }
        if (side < 2) address.finish(acc, high, mul);
      }

      F128 e0, e1;
      if constexpr (decoded) {
        equality_pair(a, 0, i, mul, e0, e1, weights);
      } else {
        read_equality<Round>(a, 0, i, r, mul, e0, e1);
        F128 x, y;
        fold_pair(a, 0, i, r, mul, x, y);
        put_pair(a, 0, i, x, y);
        mirror[0] = f128_add(mirror[0], x);
        mirror[1] = f128_add(mirror[1], y);
      }
      F128 coeff[4];
      cubic(mirror[0], mirror[1], mirror[2], e0, e1, mul, coeff);
#pragma unroll
      for (int k = 0; k < kLow; ++k) acc[k] = f128_add(acc[k], coeff[k]);
      if constexpr (!decoded) {
        read_equality<Round>(a, 2, i, r, mul, e0, e1);
        F128 x, y;
        fold_pair(a, 1, i, r, mul, x, y);
        put_pair(a, 1, i, x, y);
        F128 bits[3] = {};
        add_quadratic(bits, e0, e1, x, y, mul);
        acc[0] = f128_add(acc[0], bits[0]);
        acc[1] = f128_add(acc[1], f128_add(bits[0], f128_add(bits[1], bits[2])));
        acc[2] = f128_add(acc[2], bits[2]);
      }
    }
  }
  F128 sums[N];
#pragma unroll
  for (int k = 0; k < kLow; ++k) sums[k] = acc[k];
#pragma unroll
  for (int k = kLow; k < N; ++k) sums[k] = high[k - kLow][threadIdx.x];
  if (grid_xor<N>(sums, scratch_at(a.scratch, kCounter))) {
    if constexpr (decoded) {
#pragma unroll
      for (int k = 0; k < 3; ++k) sums[k] = f128_add(sums[k], a.scratch[kColumns + 34 + k]);
    }
    wire::stage(a.out, sums, a.degree);
  }
}
