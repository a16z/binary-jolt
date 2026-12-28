#pragma once

__device__ __forceinline__ void chunk_delta(const F128* table, unsigned digits, uint64_t set, bool flip,
                                             F128& v, F128& flipped) {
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

template <int Decoded, int SourceRound>
__device__ __forceinline__ bool chunk_endpoint(const Args& a, unsigned c, uint64_t first,
                                               F128& v, F128& flipped) {
  const Source& s = source(a);
  const unsigned stride = s.chunk[a.chunks];
  const unsigned digits = 1u << a.widths[c];
  const unsigned indicators = digits - 1;
  const unsigned start = a.starts[c], offset = start & 15u, word = start >> 4;
  const uint64_t mask = (uint64_t(1) << indicators) - 1;
  const F128* table = chunk_decode(a, 0) + s.chunk[c];
  unsigned cycle_stride;
  const uint16_t* row0 = source_row_base<SourceRound>(a, first, cycle_stride);
  const uint64_t anchor = stored_bits<SourceRound>(a, word, offset, indicators, mask, row0);
  const bool flip = certified(a, c);
  chunk_anchor(table, digits, anchor, flip, v, flipped);
  uint64_t changes = 0;
  // The equality weights sum to one. Only the indicator changes from the
  // first row need weighted contributions.
#pragma unroll 1
  for (unsigned b = 1; b < (1u << Decoded); ++b) {
    table += stride;
    const uint64_t changed =
        anchor ^ stored_bits<SourceRound>(a, word, offset, indicators, mask, row0 + b * cycle_stride);
    changes |= changed;
    chunk_delta(table, digits, changed, flip, v, flipped);
  }
  return (changes | (anchor & (anchor - 1))) == 0;
}

// Bank B has at least 32 bytes per cycle. In degree-9 decoding the top 4 bytes
// per cycle hold the two R3 Bits legs (1/8 cycle each), leaving 28 bytes per
// cycle from byte 0 for digit planes (all <= 26 chunks fit).
__host__ __device__ inline unsigned projected_digits(unsigned chunks, unsigned mirrors) {
  (void)mirrors;
  constexpr unsigned available = 2 * sizeof(F128) - 4u;
  return chunks < available ? chunks : available;
}

__device__ __forceinline__ uint8_t* digit_plane(const Args& a, unsigned c) {
  if (c >= projected_digits(a.chunks, __popc(a.certified))) return nullptr;
  auto* base = reinterpret_cast<uint8_t*>(const_cast<F128*>(a.src));
  return base + (uint64_t(c) << a.log_t);
}

constexpr unsigned kMultiple = 0x80;

__device__ __forceinline__ unsigned encode_digit(uint64_t mask) {
  return (mask & (mask - 1)) ? kMultiple : unsigned(__ffsll(static_cast<long long>(mask)));
}

struct RowPair {
  uint64_t w0[4], w1[4];
};

__device__ __forceinline__ RowPair load_row_pair(const Args& a, uint64_t i) {
  const ulonglong2* p = reinterpret_cast<const ulonglong2*>(a.rows + 8 * i);
  const ulonglong2 a0 = p[0], a1 = p[1], b0 = p[2], b1 = p[3];
  return {{a0.x, a0.y, a1.x, a1.y}, {b0.x, b0.y, b1.x, b1.y}};
}

__device__ __forceinline__ unsigned reg_u16(const uint64_t (&w)[4], unsigned word) {
  const uint64_t qw =
      (word < 8u) ? ((word < 4u) ? w[0] : w[1]) : ((word < 12u) ? w[2] : w[3]);
  return unsigned(qw >> (16u * (word & 3u))) & 0xffffu;
}

__device__ __forceinline__ uint64_t stored_bits_reg(const uint64_t (&w)[4], unsigned start,
                                                    unsigned indicators, uint64_t mask) {
  const unsigned word = start >> 6, offset = start & 63u;
  uint64_t lo = w[3], hi = 0;
  if (word == 0) {
    lo = w[0];
    hi = w[1];
  } else if (word == 1) {
    lo = w[1];
    hi = w[2];
  } else if (word == 2) {
    lo = w[2];
    hi = w[3];
  }
  uint64_t bits = lo >> offset;
  if (offset + indicators > 64u) bits |= hi << (64u - offset);
  return bits & mask;
}

__device__ __forceinline__ void nibble_pair0_reg(const Args& a, unsigned leg, const RowPair& rp,
                                                 const F128 (*smem_bits)[16],
                                                 unsigned smem_leg_off, bool use_smem_bits,
                                                 F128& v0, F128& v1) {
  const Source& s = source(a);
  v0 = zero();
  v1 = zero();
#if BJC_NATIVES_NIBBLE_DECODE_VARIANT == 0
  if (use_smem_bits) {
    const unsigned lane_mask = __activemask();
    unsigned live_idx = 0;
#pragma unroll 1
    for (unsigned words = s.nibble_words[leg]; words != 0; words &= words - 1, ++live_idx) {
      const unsigned word = unsigned(__ffs(words)) - 1, mask = s.nibble_mask[leg][word];
      accumulate_bits_smem(smem_bits[smem_leg_off + live_idx], lane_mask,
                           reg_u16(rp.w0, word) & mask, reg_u16(rp.w1, word) & mask, v0, v1);
    }
    return;
  }
#else
  (void)smem_bits;
  (void)smem_leg_off;
  (void)use_smem_bits;
#endif
  const F128* base_table = nibble_decode(a, leg, 0);
#pragma unroll 1
  for (unsigned words = s.nibble_words[leg]; words != 0; words &= words - 1, base_table += 64u) {
    const unsigned word = unsigned(__ffs(words)) - 1, mask = s.nibble_mask[leg][word];
    v0 = f128_add(v0, nibble_sum_word(base_table, reg_u16(rp.w0, word) & mask));
    v1 = f128_add(v1, nibble_sum_word(base_table, reg_u16(rp.w1, word) & mask));
  }
}

struct InitialDigits {
  uint64_t m0, m1;
  unsigned x, y;

  __device__ __forceinline__ bool canonical() const { return x != kMultiple && y != kMultiple; }

  __device__ __forceinline__ void add_slope(const Args& a, unsigned c, F128& slope) const {
    if (certified(a, c) && x != y) {
      const unsigned index = 4u * source(a).pairs4[c] + (x << a.widths[c]) + y;
      slope = f128_add(slope, a.dst[index]);
    }
  }
};

template <bool Projected>
__device__ __forceinline__ InitialDigits initial_digits(const Args& a, unsigned c, uint64_t i) {
  const unsigned digits = 1u << a.widths[c];
  const unsigned word = a.starts[c] >> 4, offset = a.starts[c] & 15u;
  const uint64_t mask = (uint64_t(1) << (digits - 1)) - 1;
  const auto* row = reinterpret_cast<const uint16_t*>(a.rows + 8 * i);
  const uint64_t m0 = stored_bits<0>(a, word, offset, digits - 1, mask, row);
  const uint64_t m1 = stored_bits<0>(a, word, offset, digits - 1, mask, row + 16);
  const unsigned x = encode_digit(m0), y = encode_digit(m1);
  if constexpr (Projected) {
    uint8_t* plane = digit_plane(a, c);
    if (plane) reinterpret_cast<uint16_t*>(plane)[i] = x | (y << 8);
  }
  return {m0, m1, x, y};
}

template <bool Projected>
__device__ __forceinline__ InitialDigits initial_digits_reg(const Args& a, unsigned c, uint64_t i,
                                                            const RowPair& rp) {
  const unsigned digits = 1u << a.widths[c];
  const unsigned indicators = digits - 1;
  const unsigned start = a.starts[c];
  const uint64_t mask = (uint64_t(1) << indicators) - 1;
  const uint64_t m0 = stored_bits_reg(rp.w0, start, indicators, mask);
  const uint64_t m1 = stored_bits_reg(rp.w1, start, indicators, mask);
  const unsigned x = encode_digit(m0), y = encode_digit(m1);
  if constexpr (Projected) {
    uint8_t* plane = digit_plane(a, c);
    if (plane) reinterpret_cast<uint16_t*>(plane)[i] = x | (y << 8);
  }
  return {m0, m1, x, y};
}

__device__ __forceinline__ void initial_values(const Args& a, unsigned c, InitialDigits d,
                                               F128Mul mul, F128 (&mirror)[3], F128& c0, F128& c1) {
  const unsigned start = source(a).chunk[c];
  if (d.canonical() && has_mirror_pairs<false>(a)) {
    const F128* direct = chunk_decode(a, 1) + start;
    c0 = direct[d.x];
    c1 = direct[d.y];
    d.add_slope(a, c, mirror[2]);
    return;
  }
  const unsigned digits = 1u << a.widths[c];
  const bool flip = certified(a, c);
  F128 f0 = zero(), f1 = zero();
  const F128* table = chunk_decode(a, 0) + start;
  chunk_anchor(table, digits, d.m0, flip, c0, f0);
  chunk_anchor(table, digits, d.m1, flip, c1, f1);
  if (!flip) return;
  if (d.x == kMultiple)
    mirror[0] = f128_add(mirror[0], f128_add(mul(c0, f0), a.scratch[kMirrorEndpoints + c]));
  if (d.y == kMultiple)
    mirror[1] = f128_add(mirror[1], f128_add(mul(c1, f1), a.scratch[kMirrorEndpoints + c]));
  if (d.m0 != d.m1)
    mirror[2] = f128_add(mirror[2], mul(f128_add(c0, c1), f128_add(f0, f1)));
}

__device__ __forceinline__ bool bound_pair(const Args& a, unsigned c, uint64_t i, F128Mul mul,
                                          F128 (&mirror)[3], F128& c0, F128& c1) {
  const uint8_t* plane = digit_plane(a, c);
  if (!plane || !certified(a, c) || !has_mirror_pairs<true>(a)) return false;
  const uint32_t packed = reinterpret_cast<const uint32_t*>(plane)[i];
  if (packed & (kMultiple * 0x01010101u)) return false;
  const unsigned bits = a.widths[c];
  const unsigned x = ((packed & 255) << bits) | ((packed >> 8) & 255);
  const unsigned y = (((packed >> 16) & 255) << bits) | (packed >> 24);
  const auto* table = reinterpret_cast<const BoundPair*>(a.dst) + 4u * source(a).pairs4[c];
  c0 = table[x].direct;
  c1 = table[y].direct;
  mirror[0] = f128_add(mirror[0], table[x].correction);
  mirror[1] = f128_add(mirror[1], table[y].correction);
  if (x != y) {
    const F128 df = f128_add(table[x].flipped, table[y].flipped);
    mirror[2] = f128_add(mirror[2], mul(f128_add(c0, c1), df));
  }
  return true;
}

template <int Decoded>
__device__ __forceinline__ bool projected_endpoint(const Args& a, unsigned c, uint64_t first,
                                                    F128& v, F128& flipped) {
  static_assert(Decoded >= 1 && Decoded <= 4);
  constexpr unsigned span = 1u << Decoded;
  const uint8_t* plane = digit_plane(a, c);
  uint64_t p0 = 0, p1 = 0;
  if (plane) {
    const uint8_t* p = plane + first;
    if constexpr (span == 2) p0 = *reinterpret_cast<const uint16_t*>(p);
    if constexpr (span == 4) p0 = *reinterpret_cast<const uint32_t*>(p);
    if constexpr (span == 8) p0 = *reinterpret_cast<const uint64_t*>(p);
    if constexpr (span == 16) {
      const ulonglong2 raw = *reinterpret_cast<const ulonglong2*>(p);
      p0 = raw.x;
      p1 = raw.y;
    }
  }
  constexpr uint64_t ones0 =
      span >= 8 ? 0x0101010101010101ULL : (0x0101010101010101ULL >> (64 - 8 * span));
  const uint64_t multi =
      span == 16 ? ((p0 | p1) & (ones0 * kMultiple)) : (p0 & (ones0 * kMultiple));
  if (!plane || multi != 0)
    return chunk_endpoint<Decoded, 0>(a, c, first, v, flipped);

  const unsigned anchor = p0 & 255u;
  const unsigned digits = 1u << a.widths[c];
  const unsigned stride = source(a).chunk[a.chunks];
  const bool flip = certified(a, c);
  const F128* table = chunk_decode(a, 0) + source(a).chunk[c];
  v = table[0];
  if (flip) flipped = table[digits];
  if (anchor) {
    v = f128_add(v, table[anchor]);
    if (flip) flipped = f128_add(flipped, table[digits + anchor]);
  }
  uint64_t ch0 = p0 ^ (ones0 * anchor);
  uint64_t ch1 = span == 16 ? (p1 ^ (ones0 * anchor)) : 0ULL;
  const bool canonical = (ch0 | ch1) == 0;
  while (ch0) {
    const unsigned slot = (__ffsll(static_cast<long long>(ch0)) - 1) >> 3;
    const unsigned digit = (p0 >> (8 * slot)) & 255u;
    const F128* weighted = table + slot * stride;
    v = f128_add(v, digit_delta(weighted, anchor, digit));
    if (flip) flipped = f128_add(flipped, digit_delta(weighted + digits, anchor, digit));
    ch0 &= ~(uint64_t(255) << (8 * slot));
  }
  if constexpr (span == 16) {
    while (ch1) {
      const unsigned s = (__ffsll(static_cast<long long>(ch1)) - 1) >> 3;
      const unsigned digit = (p1 >> (8 * s)) & 255u;
      const F128* weighted = table + (8u + s) * stride;
      v = f128_add(v, digit_delta(weighted, anchor, digit));
      if (flip) flipped = f128_add(flipped, digit_delta(weighted + digits, anchor, digit));
      ch1 &= ~(uint64_t(255) << (8 * s));
    }
  }
  return canonical;
}

template <int Decoded, bool Projected>
__device__ __forceinline__ void bits_pair(const Args& a, unsigned leg, uint64_t i, F128 r,
                                          const F128* eq_w, const F128 (*bits)[16],
                                          unsigned offset, bool use_bits, F128Mul mul,
                                          F128& v0, F128& v1) {
  if constexpr (!Projected) {
    nibble_pair<Decoded, Decoded, true>(a, leg, i, r, eq_w, bits, offset, use_bits, mul, v0, v1);
  } else if constexpr (Decoded == 0) {
    nibble_pair<0, 0, false>(a, leg, i, r, eq_w, bits, offset, use_bits, mul, v0, v1);
  } else if constexpr (Decoded == 1) {
    // Bank B holds digit planes, so R1 decodes Bits directly from raw rows and
    // stages R1 Bits in Bank A's tail when R2 will read them.
    nibble_pair<1, 0, false>(a, leg, i, r, eq_w, bits, offset, use_bits, mul, v0, v1);
    if (a.log_t > 2) {
      const uint64_t half = uint64_t(1) << (a.log_t - 1);
      F128* dst = a.dst + mirror_capacity(a) + leg * half;
      dst[bank_index(2 * i, half)] = v0;
      dst[bank_index(2 * i + 1, half)] = v1;
    }
  } else if constexpr (Decoded == 2) {
    const uint64_t half = uint64_t(1) << (a.log_t - 1);
    const F128* src = a.dst + mirror_capacity(a) + leg * half;
    fold_four(src, half, i, *a.draws[1], mul, v0, v1);
    if (a.log_t > 3) {
      const uint64_t quarter = half >> 1;
      F128* dst = a.dst + leg * quarter;
      dst[bank_index(2 * i, quarter)] = v0;
      dst[bank_index(2 * i + 1, quarter)] = v1;
    }
  } else if constexpr (Decoded == 3) {
    const uint64_t quarter = uint64_t(1) << (a.log_t - 2);
    const F128* src = a.dst + leg * quarter;
    fold_four(src, quarter, i, *a.draws[2], mul, v0, v1);
    if (a.log_t > 4) {
      const uint64_t eighth = quarter >> 1;
      F128* dst = const_cast<F128*>(a.src) + ((uint64_t(2) << a.log_t) - 2 * eighth) +
                  leg * eighth;
      dst[bank_index(2 * i, eighth)] = v0;
      dst[bank_index(2 * i + 1, eighth)] = v1;
    }
  } else {
    static_assert(Decoded == 4);
    const uint64_t eighth = uint64_t(1) << (a.log_t - 3);
    const F128* src = a.src + ((uint64_t(2) << a.log_t) - 2 * eighth) + leg * eighth;
    fold_four(src, eighth, i, *a.draws[3], mul, v0, v1);
    put_pair(a, leg, i, v0, v1);
  }
}
