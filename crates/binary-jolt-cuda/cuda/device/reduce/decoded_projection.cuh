#pragma once

__device__ __forceinline__ void chunk_delta(const F128* table, unsigned digits, uint64_t set,
                                            bool flip, F128& v, F128& flipped) {
  while (set != 0) {
    const unsigned digit = __ffsll(static_cast<long long>(set));
    v = f128_add(v, table[digit]);
    if (flip) flipped = f128_add(flipped, table[digits + digit]);
    set &= set - 1;
  }
}

__device__ __forceinline__ void chunk_anchor(const F128* table, unsigned digits, uint64_t anchor,
                                             bool flip, F128& v, F128& flipped) {
  v = table[0];
  if (flip) flipped = table[digits];
  chunk_delta(table, digits, anchor, flip, v, flipped);
}

__device__ __forceinline__ uint64_t stored_bits_row(const uint16_t* row, unsigned word,
                                                    unsigned offset, unsigned indicators,
                                                    uint64_t mask) {
  uint64_t bits = uint64_t(row[word]) >> offset;
#pragma unroll 1
  for (unsigned k = 16 - offset, j = 1; k < indicators; k += 16, ++j)
    bits |= uint64_t(row[word + j]) << k;
  return bits & mask;
}

template <int Decoded>
__device__ __forceinline__ bool chunk_endpoint_slow(const Args& a, unsigned c, uint64_t first,
                                                    F128& v, F128& flipped) {
  const Source& s = source(a);
  const unsigned stride = s.chunk[a.chunks];
  const unsigned digits = 1u << a.widths[c];
  const unsigned indicators = digits - 1;
  const unsigned start = a.starts[c], offset = start & 15u, word = start >> 4;
  const uint64_t mask = (uint64_t(1) << indicators) - 1;
  const F128* table = chunk_decode(a, 0) + s.chunk[c];
  const uint16_t* row0 = reinterpret_cast<const uint16_t*>(a.rows + 4 * first);
  const uint64_t anchor = stored_bits_row(row0, word, offset, indicators, mask);
  const bool flip = certified(a, c);
  chunk_anchor(table, digits, anchor, flip, v, flipped);
  uint64_t changes = 0;
#pragma unroll 1
  for (unsigned b = 1; b < (1u << Decoded); ++b) {
    table += stride;
    const uint64_t changed =
        anchor ^ stored_bits_row(row0 + b * 16u, word, offset, indicators, mask);
    changes |= changed;
    chunk_delta(table, digits, changed, flip, v, flipped);
  }
  return (changes | (anchor & (anchor - 1))) == 0;
}

// Bank B holds up to 26 projected digit planes from byte 0 (<= 26 B/cyc), leaving the
// top >= 6 B/cyc disjoint for the 4 B/cyc R3 Bits buffer.
__device__ __forceinline__ uint8_t* digit_plane(const Args& a, unsigned c) {
  auto* base = reinterpret_cast<uint8_t*>(const_cast<F128*>(a.src));
  return base + (uint64_t(c) << a.log_t);
}

constexpr unsigned kMultiple = 0x80;

__device__ __forceinline__ unsigned encode_digit(uint64_t mask) {
  return (mask & (mask - 1)) ? kMultiple : unsigned(__ffsll(static_cast<long long>(mask)));
}

struct InitialDigits {
  uint16_t xy;

  __device__ __forceinline__ unsigned x() const { return xy & 255u; }
  __device__ __forceinline__ unsigned y() const { return xy >> 8; }
  __device__ __forceinline__ bool canonical() const { return (xy & (kMultiple * 0x0101u)) == 0u; }

  __device__ __forceinline__ void add_slope(const Args& a, unsigned c, F128& slope) const {
    const unsigned dx = x(), dy = y();
    if (certified(a, c) && dx != dy) {
      const unsigned index = 4u * source(a).pairs4[c] + (dx << a.widths[c]) + dy;
      slope = f128_add(slope, a.dst[index]);
    }
  }
};

__device__ __forceinline__ InitialDigits initial_digits_smem(const Args& a, unsigned c, uint64_t i,
                                                             const uint16_t* row0,
                                                             const uint16_t* row1) {
  const unsigned digits = 1u << a.widths[c];
  const unsigned word = a.starts[c] >> 4, offset = a.starts[c] & 15u;
  const uint64_t mask = (uint64_t(1) << (digits - 1)) - 1;
  const unsigned x = encode_digit(stored_bits_row(row0, word, offset, digits - 1, mask));
  const unsigned y = encode_digit(stored_bits_row(row1, word, offset, digits - 1, mask));
  const uint16_t xy = uint16_t(x | (y << 8));
  if (a.log_t > 1) {
    reinterpret_cast<uint16_t*>(digit_plane(a, c))[i] = xy;
  }
  return {xy};
}

__device__ __forceinline__ void initial_values_slow(const Args& a, unsigned c, InitialDigits d,
                                                    const uint16_t* r16, F128Mul mul, F128& m0,
                                                    F128& m1, F128& m2, F128& c0, F128& c1) {
  const unsigned digits = 1u << a.widths[c];
  const unsigned word = a.starts[c] >> 4, offset = a.starts[c] & 15u;
  const uint64_t mask = (uint64_t(1) << (digits - 1)) - 1;
  const bool flip = certified(a, c);
  F128 f0 = zero(), f1 = zero();
  const F128* table = chunk_decode(a, 0) + source(a).chunk[c];
  chunk_anchor(table, digits, stored_bits_row(r16, word, offset, digits - 1, mask), flip, c0, f0);
  if (flip && d.x() == kMultiple) {
    m0 = f128_add(m0, f128_add(mul(c0, f0), a.scratch[kMirrorEndpoints + c]));
  }
  chunk_anchor(table, digits, stored_bits_row(r16 + 16, word, offset, digits - 1, mask), flip, c1,
               f1);
  if (!flip) return;
  if (d.y() == kMultiple) {
    m1 = f128_add(m1, f128_add(mul(c1, f1), a.scratch[kMirrorEndpoints + c]));
  }
  const F128 dc = f128_add(c0, c1), df = f128_add(f0, f1);
  if (nonzero(dc) && nonzero(df)) m2 = f128_add(m2, mul(dc, df));
}

__device__ __forceinline__ void initial_values_fast(const Args& a, unsigned c, InitialDigits d,
                                                    const uint16_t* r16, F128Mul mul, F128& m0,
                                                    F128& m1, F128& m2, F128& c0, F128& c1) {
  if (d.canonical() && has_mirror_pairs<false>(a)) {
    const F128* direct = chunk_decode(a, 1) + source(a).chunk[c];
    c0 = direct[d.x()];
    c1 = direct[d.y()];
    d.add_slope(a, c, m2);
    return;
  }
  initial_values_slow(a, c, d, r16, mul, m0, m1, m2, c0, c1);
}

// Loads a pair of R1 endpoints from BoundPair when canonical; returns false on kMultiple or
// small-log_t fallback so the caller runs chunk_endpoint_slow<1>.
__device__ __forceinline__ bool bound_pair_values(const Args& a, unsigned c, uint64_t i,
                                                  F128& c0, F128& c1, F128& df, F128& m0, F128& m1,
                                                  bool& need_slope) {
  if (!certified(a, c) || !has_mirror_pairs<true>(a)) return false;
  const uint32_t packed = reinterpret_cast<const uint32_t*>(digit_plane(a, c))[i];
  if (packed & (kMultiple * 0x01010101u)) return false;
  const unsigned bits = a.widths[c];
  const unsigned x = ((packed & 255u) << bits) | ((packed >> 8) & 255u);
  const unsigned y = (((packed >> 16) & 255u) << bits) | (packed >> 24);
  const auto* table = reinterpret_cast<const BoundPair*>(a.dst) + 4u * source(a).pairs4[c];
  c0 = table[x].direct;
  c1 = table[y].direct;
  m0 = f128_add(m0, table[x].correction);
  m1 = f128_add(m1, table[y].correction);
  if (x != y) {
    df = f128_add(table[x].flipped, table[y].flipped);
    need_slope = true;
  } else {
    df = zero();
    need_slope = false;
  }
  return true;
}

template <int Decoded>
__device__ __forceinline__ bool projected_endpoint(const Args& a, unsigned c, uint64_t first,
                                                   F128& v, F128& flipped) {
  static_assert(Decoded == 2 || Decoded == 3 || Decoded == 4);
  const uint8_t* p = digit_plane(a, c) + first;
  const unsigned digits = 1u << a.widths[c];
  const bool flip = certified(a, c);
  const Source& s = source(a);
  const F128* table = chunk_decode(a, 0) + s.chunk[c];
  const unsigned stride = s.chunk[a.chunks];

  if constexpr (Decoded == 4) {
    const ulonglong2 packed = *reinterpret_cast<const ulonglong2*>(p);
    constexpr uint64_t ones = 0x0101010101010101ULL;
    if ((packed.x | packed.y) == 0ULL) {
      v = table[0];
      if (flip) flipped = table[digits];
      return true;
    }
    if ((packed.x | packed.y) & (ones * kMultiple))
      return chunk_endpoint_slow<4>(a, c, first, v, flipped);
    const unsigned anchor = unsigned(packed.x & 255u);
    v = table[0];
    if (flip) flipped = table[digits];
    if (anchor) {
      v = f128_add(v, table[anchor]);
      if (flip) flipped = f128_add(flipped, table[digits + anchor]);
    }
    const uint64_t rep = ones * anchor;
    bool canonical = true;
#pragma unroll 1
    for (unsigned half = 0; half < 2u; ++half) {
      const uint64_t word = half ? packed.y : packed.x;
      uint64_t ch = word ^ rep;
      if (ch != 0ULL) canonical = false;
      while (ch) {
        const unsigned sub = unsigned(__ffsll(static_cast<long long>(ch)) - 1) >> 3;
        const unsigned digit = unsigned((word >> (8u * sub)) & 255u);
        const F128* weighted = table + (8u * half + sub) * stride;
        v = f128_add(v, digit_delta(weighted, anchor, digit));
        if (flip) flipped = f128_add(flipped, digit_delta(weighted + digits, anchor, digit));
        ch &= ~(uint64_t(255) << (8u * sub));
      }
    }
    return canonical;
  } else {
    constexpr unsigned span = 1u << Decoded;
    constexpr uint64_t ones = 0x0101010101010101ULL >> (64 - 8 * span);
    uint64_t packed = 0;
    if constexpr (span == 4) packed = *reinterpret_cast<const uint32_t*>(p);
    if constexpr (span == 8) packed = *reinterpret_cast<const uint64_t*>(p);
    if (packed == 0ULL) {
      v = table[0];
      if (flip) flipped = table[digits];
      return true;
    }
    if (packed & (ones * kMultiple)) return chunk_endpoint_slow<Decoded>(a, c, first, v, flipped);
    const unsigned anchor = unsigned(packed & 255u);
    v = table[0];
    if (flip) flipped = table[digits];
    if (anchor) {
      v = f128_add(v, table[anchor]);
      if (flip) flipped = f128_add(flipped, table[digits + anchor]);
    }
    uint64_t changes = packed ^ (ones * anchor);
    const bool canonical = changes == 0ULL;
    while (changes) {
      const unsigned slot = unsigned(__ffsll(static_cast<long long>(changes)) - 1) >> 3;
      const unsigned digit = unsigned((packed >> (8u * slot)) & 255u);
      const F128* weighted = table + slot * stride;
      v = f128_add(v, digit_delta(weighted, anchor, digit));
      if (flip) flipped = f128_add(flipped, digit_delta(weighted + digits, anchor, digit));
      changes &= ~(uint64_t(255) << (8u * slot));
    }
    return canonical;
  }
}

template <int Decoded>
__device__ __forceinline__ bool chunk_pair_all_zero(const Args& a, unsigned c, uint64_t i) {
  static_assert(Decoded >= 1 && Decoded <= 4);
  const uint8_t* plane = digit_plane(a, c);
  if constexpr (Decoded == 1) {
    return reinterpret_cast<const uint32_t*>(plane)[i] == 0u;
  } else if constexpr (Decoded == 2) {
    return reinterpret_cast<const uint64_t*>(plane)[i] == 0ULL;
  } else if constexpr (Decoded == 3) {
    const ulonglong2 v = reinterpret_cast<const ulonglong2*>(plane)[i];
    return (v.x | v.y) == 0ULL;
  } else {
    const ulonglong2* p = reinterpret_cast<const ulonglong2*>(plane) + 2 * i;
    return (p[0].x | p[0].y | p[1].x | p[1].y) == 0ULL;
  }
}

// Ping-pong Bits buffers across rounds 1..4:
//   R1 writes T fields (2 x T/2) to Bank A tail.
//   R2 reads Bank A tail, writes T/2 fields (2 x T/4) to Bank A head.
//   R3 reads Bank A head, writes T/4 fields (2 x T/8) to Bank B tail.
//   R4 reads Bank B tail, writes Bank A via put_pair.
__device__ __forceinline__ F128* bits_r1_buf(const Args& a, unsigned leg) {
  const uint64_t total = bank_a_fields(a, __popc(a.certified));
  const uint64_t cycles = uint64_t(1) << a.log_t;
  return a.dst + (total - cycles) + leg * (cycles >> 1);
}

__device__ __forceinline__ F128* bits_r2_buf(const Args& a, unsigned leg) {
  const uint64_t quarter = uint64_t(1) << (a.log_t - 2);
  return a.dst + leg * quarter;
}

__device__ __forceinline__ F128* bits_r3_buf(const Args& a, unsigned leg) {
  const uint64_t total = bank_b_fields(a, __popc(a.certified));
  const uint64_t quarter = uint64_t(1) << (a.log_t - 2);
  return const_cast<F128*>(a.src) + (total - quarter) + leg * (quarter >> 1);
}
