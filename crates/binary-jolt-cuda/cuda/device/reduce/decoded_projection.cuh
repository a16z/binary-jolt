#pragma once

// For a noncanonical digit the linear extension includes every set
// indicator, even if their XOR happens to equal a canonical evaluation.
__device__ __forceinline__ void endpoint(const Args& a, const Dictionary& dict, unsigned side,
                                          unsigned c, unsigned shift, uint64_t first, unsigned width,
                                          F128& direct, F128& flipped) {
  const unsigned digits = 1u << a.widths[c];
  const unsigned stride = source(a).chunk[a.chunks];
  const F128* table = a.scratch + kChunkDecode + source(a).chunk[c];
  const unsigned* codes = dict.codes + (uint64_t(side) << a.log_t);
  const bool flip = certified(a, c);
  direct = flipped = zero();
#pragma unroll 1
  for (unsigned j = 0; j < width; ++j, table += stride) {
    const uint64_t row = first + j;
    if (dict.escapes[row] & (1u << side)) {
      uint64_t mask = indicators(a, c, row);
      // Each set indicator includes the constant. Even parity cancels
      // it, so include the zero entry once more in that case.
      if (!(__popcll(mask) & 1)) {
        direct = f128_add(direct, table[0]);
        if (flip) flipped = f128_add(flipped, table[digits]);
      }
      while (mask) {
        const unsigned d = __ffsll(static_cast<long long>(mask));
        direct = f128_add(direct, table[d]);
        if (flip) flipped = f128_add(flipped, table[digits + d]);
        mask &= mask - 1;
      }
    } else {
      const unsigned d = (codes[row] >> shift) & (digits - 1);
      direct = f128_add(direct, table[d]);
      if (flip) flipped = f128_add(flipped, table[digits + d]);
    }
  }
}

__device__ __forceinline__ F128 linear_form(const Args& a, unsigned leg, uint64_t row) {
  const auto* base = reinterpret_cast<const uint16_t*>(a.rows + 4 * row);
  const Source& s = source(a);
  const F128* table = a.scratch + kScaled + kScaledNibbles + leg * kNibbleTable;
  F128 value{};
#pragma unroll 1
  for (unsigned words = s.nibble_words[leg]; words; words &= words - 1) {
    const unsigned word = unsigned(__ffs(words)) - 1;
    const unsigned x = base[word] & s.nibble_mask[leg][word];
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
      const unsigned nibble = (x >> (4 * k)) & 15;
      if (nibble) value = f128_add(value, table[64 * word + 16 * k + nibble]);
    }
  }
  return value;
}

// A stores the full legs at [0,2T), half legs at [2T,3T), then quarter
// legs at [T/2,T). R3 writes the first two final bank columns at [0,T/4).
template <int Round>
__global__ void bits_kernel(const __grid_constant__ Args a, F128Mul mul) {
  const Dictionary dict(a);
  if (Round == 0 || (Round == 3 && dict.owners)) dict.clear();
  if constexpr (Round < 2) {
    if (a.lo_bits >= 3) RamPairs(a, dict).clear(dict);
  }
  const uint64_t n = uint64_t(1) << a.log_t;
  // A grid step changes only the high equality index. Factor the common
  // low coordinates out of both endpoints before forming the quadratic.
  const unsigned low = equality_low_bits(a);
  const unsigned middle = Round < group_bits(a) ? a.lo_bits - group_bits(a) : 0;
  F128Accumulator weighted[2][2];
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    if constexpr (Round == 0) {
      pack_row(a, dict, 2 * i);
      pack_row(a, dict, 2 * i + 1);
    }
#pragma unroll
    for (unsigned leg = 0; leg < 2; ++leg) {
      F128 x, y;
      if constexpr (Round == 0) {
        x = linear_form(a, leg, 2 * i);
        y = linear_form(a, leg, 2 * i + 1);
      } else if constexpr (Round == 4) {
        fold_pair(a, leg, i, *a.draws[3], mul, x, y);
      } else {
        const uint64_t offset = Round == 1 ? 0 : Round == 2 ? 2 * n : n / 2;
        const uint64_t stride = n >> (Round - 1);
        fold_four(a.dst + offset + leg * stride, stride, i, *a.draws[Round - 1], mul, x, y);
      }
      const uint64_t offset = Round == 1 ? 2 * n : Round == 2 ? n / 2 : 0;
      const uint64_t stride = n >> Round;
      F128* dst = a.dst + offset + leg * stride;
      dst[bank_index(2 * i, stride)] = x;
      dst[bank_index(2 * i + 1, stride)] = y;
      const F128 upper = equality_high_at(a, 2 * leg, i >> (low + middle));
      weighted[leg][0].add(upper, x, mul.zero);
      weighted[leg][1].add(upper, y, mul.zero);
    }
  }
  F128 sums[3] = {};
  if (global_thread() < a.pairs) {
    const EqualityLow& eq = equality_low(a)[global_thread() & ((1u << low) - 1)];
#pragma unroll
    for (unsigned leg = 0; leg < 2; ++leg) {
      const F128* lower = leg ? eq.bits5 : eq.bits3;
      F128 x = weighted[leg][0].reduce(), y = weighted[leg][1].reduce();
      if (middle) {
        const unsigned index = (global_thread() >> low) & ((1u << middle) - 1);
        const F128 weight = a.scratch[kPoint + ((2 * leg) << middle) + index];
        x = mul(weight, x);
        y = mul(weight, y);
      }
      add_quadratic(sums, lower[0], lower[1], x, y, mul);
    }
  }
  if (grid_xor<3>(sums, scratch_at(a.scratch, kCounter))) {
    F128* out = a.scratch + kColumns + 34;
    out[0] = sums[0];
    out[1] = f128_add(sums[0], f128_add(sums[1], sums[2]));
    out[2] = sums[2];
  }
}
