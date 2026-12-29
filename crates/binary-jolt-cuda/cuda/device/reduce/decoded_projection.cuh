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

// Bank B holds at least 32 bytes per cycle during decoding. The first 16 bytes
// per cycle hold the two half-length Bits legs after binding r0; the remainder
// holds one-byte projected chunk digits.
__host__ __device__ inline unsigned projected_digits(unsigned chunks, unsigned mirrors,
                                                     unsigned decoded) {
  const unsigned factors = kLeading + chunks + mirrors + 4;
  const unsigned bank_bytes = (factors << 4) >> decoded;
  const unsigned bytes = bank_bytes > 32 ? bank_bytes : 32;
  const unsigned available = bytes - sizeof(F128);
  return chunks < available ? chunks : available;
}

__device__ __forceinline__ uint8_t* digit_plane(const Args& a, unsigned c) {
  if (c >= projected_digits(a.chunks, __popc(a.certified), a.decoded)) return nullptr;
  auto* base = reinterpret_cast<uint8_t*>(const_cast<F128*>(a.src));
  return base + ((sizeof(F128) + c) << a.log_t);
}

constexpr unsigned kMultiple = 0x80;

__device__ __forceinline__ unsigned encode_digit(uint64_t mask) {
  return (mask & (mask - 1)) ? kMultiple : unsigned(__ffsll(static_cast<long long>(mask)));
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
  F128 f0, f1;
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
  static_assert(Decoded == 2 || Decoded == 3 || Decoded == 4);
  constexpr unsigned span = 1u << Decoded;
  constexpr uint64_t ones_lo = span == 4 ? 0x01010101ULL : 0x0101010101010101ULL;
  constexpr uint64_t ones_hi = span == 16 ? 0x0101010101010101ULL : 0ULL;
  const uint8_t* plane = digit_plane(a, c);
  uint64_t lo = 0, hi = 0;
  if (plane) {
    const uint8_t* p = plane + first;
    if constexpr (span == 4) lo = *reinterpret_cast<const uint32_t*>(p);
    if constexpr (span == 8) lo = *reinterpret_cast<const uint64_t*>(p);
    if constexpr (span == 16) {
      const ulonglong2 q = *reinterpret_cast<const ulonglong2*>(p);
      lo = q.x;
      hi = q.y;
    }
  }
  if (!plane || ((lo & (ones_lo * kMultiple)) | (hi & (ones_hi * kMultiple))) != 0)
    return chunk_endpoint<Decoded, 0>(a, c, first, v, flipped);

  const unsigned anchor = lo & 255u;
  const unsigned digits = 1u << a.widths[c];
  const bool flip = certified(a, c);
  const unsigned stride = source(a).chunk[a.chunks];
  const F128* table = chunk_decode(a, 0) + source(a).chunk[c];
  v = table[0];
  if (flip) flipped = table[digits];
  if (anchor) {
    v = f128_add(v, table[anchor]);
    if (flip) flipped = f128_add(flipped, table[digits + anchor]);
  }
  uint64_t changes_lo = lo ^ (ones_lo * anchor);
  uint64_t changes_hi = span == 16 ? (hi ^ (ones_hi * anchor)) : 0ULL;
  const bool canonical = (changes_lo | changes_hi) == 0;
  while (changes_lo) {
    const unsigned slot = (__ffsll(static_cast<long long>(changes_lo)) - 1) >> 3;
    const unsigned digit = (lo >> (8 * slot)) & 255u;
    const F128* weighted = table + slot * stride;
    v = f128_add(v, digit_delta(weighted, anchor, digit));
    if (flip) flipped = f128_add(flipped, digit_delta(weighted + digits, anchor, digit));
    changes_lo &= ~(uint64_t(255) << (8 * slot));
  }
  if constexpr (span == 16) {
    while (changes_hi) {
      const unsigned slot = (__ffsll(static_cast<long long>(changes_hi)) - 1) >> 3;
      const unsigned digit = (hi >> (8 * slot)) & 255u;
      const F128* weighted = table + (8u + slot) * stride;
      v = f128_add(v, digit_delta(weighted, anchor, digit));
      if (flip) flipped = f128_add(flipped, digit_delta(weighted + digits, anchor, digit));
      changes_hi &= ~(uint64_t(255) << (8 * slot));
    }
  }
  return canonical;
}

template <int Decoded, bool Projected>
__device__ __forceinline__ void bits_pair(const Args& a, unsigned leg, uint64_t i, F128 r,
                                          const F128* eq_w, F128Mul mul, F128& v0, F128& v1) {
  if constexpr (!Projected) {
    nibble_pair<Decoded, Decoded>(a, leg, i, r, eq_w, mul, v0, v1);
  } else if constexpr (Decoded == 0) {
    nibble_pair<0, 0>(a, leg, i, r, eq_w, mul, v0, v1);
  } else if constexpr (Decoded == 1) {
    // Decode from committed rows after r0 and stage folded_1 into Bank B[0..cycles),
    // leaving Bank A free of the 2*cycles Bits legs at round 0.
    nibble_pair<1, 0>(a, leg, i, r, eq_w, mul, v0, v1);
    const uint64_t half = uint64_t(1) << (a.log_t - 1);
    F128* folded = const_cast<F128*>(a.src) + leg * half;
    folded[bank_index(2 * i, half)] = v0;
    folded[bank_index(2 * i + 1, half)] = v1;
  } else if constexpr (Decoded == 2) {
    // BoundPair in Bank A is dead after round 1; stage folded_2 in Bank A[0..cycles/2).
    const uint64_t half = uint64_t(1) << (a.log_t - 1);
    const uint64_t quarter = half >> 1;
    const F128* src = a.src + leg * half;
    fold_four(src, half, i, *a.draws[1], mul, v0, v1);
    F128* dst = a.dst + leg * quarter;
    dst[bank_index(2 * i, quarter)] = v0;
    dst[bank_index(2 * i + 1, quarter)] = v1;
  } else if constexpr (Decoded == 3) {
    // folded_1 in Bank B[0..cycles) is dead after round 2; stage folded_3 in Bank B[0..cycles/4).
    const uint64_t quarter = uint64_t(1) << (a.log_t - 2);
    const uint64_t eighth = quarter >> 1;
    const F128* src = a.dst + leg * quarter;
    fold_four(src, quarter, i, *a.draws[2], mul, v0, v1);
    F128* dst = const_cast<F128*>(a.src) + leg * eighth;
    dst[bank_index(2 * i, eighth)] = v0;
    dst[bank_index(2 * i + 1, eighth)] = v1;
  } else {
    static_assert(Decoded == 4);
    const uint64_t eighth = uint64_t(1) << (a.log_t - 3);
    const F128* src = a.src + leg * eighth;
    fold_four(src, eighth, i, *a.draws[3], mul, v0, v1);
    put_pair(a, leg, i, v0, v1);
  }
}
