#pragma once

enum class RoundKind { Decode, Compact, Gather, Dense };

// R4 stores the two endpoints together so each indirect read at R5
// needs just one 32-byte sector. Bits always stays in cycle order.
template <RoundKind Kind>
__device__ __forceinline__ void store_digit(const Args& a, unsigned f, uint64_t t, F128 x, F128 y) {
  if constexpr (Kind == RoundKind::Compact) {
    F128* dst = a.dst + f * a.dst_stride + 2 * t;
    dst[0] = x;
    dst[1] = y;
  } else {
    put_pair(a, f, t, x, y);
  }
}

template <RoundKind Kind>
__device__ __forceinline__ void fold_digit(const Args& a, unsigned f, uint64_t t, uint2 ranks,
                                            F128 r, F128Mul mul, F128& x, F128& y) {
  if constexpr (Kind == RoundKind::Gather) {
    const F128* src = a.src + f * a.src_stride;
    x = bind_pair(src[2 * ranks.x], src[2 * ranks.x + 1], r, mul);
    y = bind_pair(src[2 * ranks.y], src[2 * ranks.y + 1], r, mul);
  } else {
    fold_pair(a, f, t, r, mul, x, y);
  }
}

template <RoundKind Kind>
__device__ __forceinline__ void digit_pair(const Args& a, const Dictionary& dict, unsigned side,
                                            unsigned c, unsigned shift, uint64_t i, uint64_t t,
                                            uint2 ranks, F128 r, F128Mul mul, F128 (&mirror)[3],
                                            F128& x, F128& y) {
  const unsigned f = kLeading + c;
  const unsigned flip = kLeading + a.chunks + mirror_index(a, c);
  F128 u, v;
  if constexpr (Kind != RoundKind::Decode) {
    fold_digit<Kind>(a, f, t, ranks, r, mul, x, y);
    if (certified(a, c)) fold_digit<Kind>(a, flip, t, ranks, r, mul, u, v);
  } else {
    const unsigned width = 1u << a.round;
    const uint64_t first = (2 * i) << a.round;
    endpoint(a, dict, side, c, shift, first, width, x, u);
    endpoint(a, dict, side, c, shift, first + width, width, y, v);
  }
  store_digit<Kind>(a, f, t, x, y);
  if (certified(a, c)) {
    store_digit<Kind>(a, flip, t, u, v);
    add_quadratic(mirror, x, y, u, v, mul);
  }
}

template <RoundKind Kind, int N>
__global__ void __launch_bounds__(kBlockThreads, 1)
round_kernel(const __grid_constant__ Args a, F128Mul mul) {
  const Dictionary dict(a);
  F128 r{};
  if constexpr (Kind != RoundKind::Decode) r = *a.draws[a.round - 1];
  constexpr bool separate = Kind == RoundKind::Decode || Kind == RoundKind::Compact;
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
    const bool regroup = grouped && pass == 1 && a.round < 2 && a.lo_bits >= 3;
    const uint64_t pairs = regroup ? dict.count[3]
                          : grouped ? uint64_t(dict.count[pass]) << low : a.pairs;
    for (uint64_t t = global_thread(); t < pairs; t += grid_stride()) {
      uint64_t i = t;
      const F128* weights = nullptr;
      if (regroup) {
        weights = RamPairs(a, dict).lookup(dict, t, low, i);
      } else if (grouped) {
        const unsigned g = dict.ids[uint64_t(pass) * dict.groups + (t >> low)];
        i = (uint64_t(g) << low) | (t & ((1u << low) - 1));
        weights = dict.at(pass, g);
      }
      F128 mirror[3] = {};
#pragma unroll 1
      for (unsigned side = pass; side < (separate ? pass + 1 : 3u); ++side) {
        const unsigned begin = side == 0 ? 0 : side == 1 ? a.bytecode : a.bytecode + a.ram;
        const unsigned end = side == 0 ? a.bytecode : side == 1 ? a.bytecode + a.ram : a.chunks;
        uint2 ranks{};
        if constexpr (Kind == RoundKind::Gather)
          ranks = {dict.rank(side, 2 * t), dict.rank(side, 2 * t + 1)};
        unsigned shift = 0;
        if (side == 2) {
#pragma unroll 1
          for (unsigned c = begin; c < end; ++c) {
            F128 x, y;
            digit_pair<Kind>(a, dict, side, c, shift, i, t, ranks, r, mul, mirror, x, y);
            shift += a.widths[c];
          }
          continue;
        }
        bool canonical = false;
        unsigned code0 = 0, code1 = 0;
        if constexpr (Kind == RoundKind::Decode) {
          if (a.round == 0 && table_bits(a)) {
            canonical = !((dict.escapes[2 * i] | dict.escapes[2 * i + 1]) & (1u << side));
            const unsigned* codes = dict.codes + (uint64_t(side) << a.log_t) + 2 * i;
            code0 = codes[0];
            code1 = codes[1];
          }
        }
        Address<N> address;
#pragma unroll (Kind == RoundKind::Decode ? (N - 2) / 2 : 1)
        for (int k = 0; k < N - 2; k += 2) {
          const unsigned c = begin + k;
          Quadratic q{{{1, 0}, {}, {}}};
          if (c < end) {
            const unsigned width = a.widths[c] + (c + 1 < end ? a.widths[c + 1] : 0);
            if (canonical && width <= table_bits(a)) {
              const unsigned mask = (1u << width) - 1;
              const unsigned key = ((code0 >> shift) & mask) | (((code1 >> shift) & mask) << width);
              const DigitProduct& rec = digit_table(a, 6 * side + k / 2)[key];
              q = rec.address;
#pragma unroll
              for (int j = 0; j < 3; ++j) mirror[j] = f128_add(mirror[j], rec.mirror[j]);
            } else {
              F128 x, y, u{1, 0}, v{1, 0};
              digit_pair<Kind>(a, dict, side, c, shift, i, t, ranks, r, mul, mirror, x, y);
              if (c + 1 < end)
                digit_pair<Kind>(a, dict, side, c + 1, shift + a.widths[c], i, t, ranks, r, mul,
                                 mirror, u, v);
              q = quadratic(x, y, u, v, mul);
            }
            shift += width;
          }
          if (k < address.Half)
            address.append(address.left, k, q, mul);
          else
            address.append(address.right, k - address.Half, q, mul);
        }
        F128 x, y;
        if constexpr (separate)
          equality_pair(a, 4 + side, i, mul, x, y, weights);
        else
          read_equality(a, 4 + side, i, r, mul, x, y);
        address.finish(x, y, acc, high, mul);
      }
      F128 e0, e1;
      if constexpr (separate) {
        equality_pair(a, 0, i, mul, e0, e1, weights);
      } else {
        read_equality(a, 0, i, r, mul, e0, e1);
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
      high[0][threadIdx.x] = f128_add(high[0][threadIdx.x], coeff[3]);
      if constexpr (!separate) {
        read_equality(a, 2, i, r, mul, e0, e1);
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
    if constexpr (separate) {
#pragma unroll
      for (int k = 0; k < 3; ++k) sums[k] = f128_add(sums[k], a.scratch[kColumns + 34 + k]);
    }
    wire::stage(a.out, sums, a.degree);
  }
}
