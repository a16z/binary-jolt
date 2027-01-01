#pragma once

// R0 uses A[0,2T) for Bits. Its next fold first writes A[2T,3T) in R1.
// In between, cache the joint contribution of two adjacent address digits
// for every pair of canonical codes. Each side has at most six such tables.
struct DigitProduct {
  Quadratic address;
  F128 mirror[3];
};
static_assert(sizeof(DigitProduct) == 6 * sizeof(F128));

__device__ __forceinline__ unsigned table_bits(const Args& a) {
  // 12 tables of 6 fields per entry fit in T fields if 2b + 7 <= log_t.
  return a.log_t < 7 ? 0 : min(7u, (a.log_t - 7) / 2);
}

__device__ __forceinline__ DigitProduct* digit_table(const Args& a, unsigned slot) {
  auto* base = reinterpret_cast<DigitProduct*>(a.dst + (uint64_t(2) << a.log_t));
  return base + (slot << (2 * table_bits(a)));
}

__device__ __forceinline__ F128 decoded_value(const F128* table, unsigned d) {
  return d ? f128_add(table[0], table[d]) : table[0];
}

__device__ void prepare_digit_products(const Args& a, F128Mul mul) {
  const unsigned bits = table_bits(a);
  if (!bits) return;
  const unsigned entries = 1u << (2 * bits);
  for (unsigned i = global_thread(); i < 12 * entries; i += grid_stride()) {
    const unsigned slot = i >> (2 * bits);
    const unsigned first = (slot < 6 ? 0 : a.bytecode) + 2 * (slot % 6);
    const unsigned end = slot < 6 ? a.bytecode : a.bytecode + a.ram;
    if (first >= end) continue;
    const unsigned width = a.widths[first] + (first + 1 < end ? a.widths[first + 1] : 0);
    const unsigned key = i & (entries - 1);
    if (width > bits || key >= (1u << (2 * width))) continue;
    F128 x[2] = {{1, 0}, {1, 0}}, y[2] = {{1, 0}, {1, 0}};
    DigitProduct rec{};
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
      const unsigned c = first + j;
      if (c >= end) continue;
      const unsigned n = 1u << a.widths[c], shift = j ? a.widths[first] : 0;
      const unsigned d = (key >> shift) & (n - 1), e = (key >> (shift + width)) & (n - 1);
      const F128* tab = a.scratch + kChunkDecode + source(a).chunk[c];
      x[j] = decoded_value(tab, d);
      y[j] = decoded_value(tab, e);
      if (certified(a, c))
        add_quadratic(rec.mirror, x[j], y[j], decoded_value(tab + n, d),
                      decoded_value(tab + n, e), mul);
    }
    rec.address = quadratic(x[0], y[0], x[1], y[1], mul);
    digit_table(a, slot)[key] = rec;
  }
}
