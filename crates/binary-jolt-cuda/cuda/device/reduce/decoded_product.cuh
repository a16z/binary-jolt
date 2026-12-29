#pragma once

struct Line {
  F128 a, b;
};

struct Quadratic {
  F128 a, b, c;
};

__device__ __forceinline__ F128 cross_term(F128 a, F128 b, F128 c, F128 d, F128 ac, F128 bd,
                                           F128Mul mul) {
  return f128_add(mul(f128_add(a, b), f128_add(c, d)), f128_add(ac, bd));
}

__device__ __forceinline__ Quadratic product(Line x, Line y, F128Mul mul) {
  const F128 a = mul(x.a, y.a), c = mul(x.b, y.b);
  return {a, cross_term(x.a, x.b, y.a, y.b, a, c, mul), c};
}

__device__ __forceinline__ Quadratic initial_product(const Args& a, unsigned c, uint64_t i,
                                                      bool paired, F128Mul mul, F128 (&mirror)[3]) {
  const InitialDigits l = initial_digits<true>(a, c, i);
  InitialDigits r{};
  if (paired) {
    r = initial_digits<true>(a, c + 1, i);
    if (l.canonical() && r.canonical() && has_mirror_pairs<false>(a)) {
      l.add_slope(a, c, mirror[2]);
      r.add_slope(a, c + 1, mirror[2]);
      const F128* table = a.scratch + kAdjacent + source(a).adjacent[c / 2];
      const unsigned x = l.x << a.widths[c + 1], y = l.y << a.widths[c + 1];
      const F128 first = table[x + r.x];
      if (x == y && r.x == r.y) return {first, zero(), zero()};
      const F128 delta = f128_add(first, table[y + r.y]);
      if (x == y || r.x == r.y) return {first, delta, zero()};
      // In characteristic two the linear coefficient is the sum of the off-diagonal corners.
      const F128 linear = f128_add(table[x + r.y], table[y + r.x]);
      return {first, linear, f128_add(delta, linear)};
    }
  }
  F128 x0, x1;
  initial_values(a, c, l, mul, mirror, x0, x1);
  const Line left{x0, f128_add(x0, x1)};
  if (!paired) return {left.a, left.b, zero()};
  F128 y0, y1;
  initial_values(a, c + 1, r, mul, mirror, y0, y1);
  return product(left, Line{y0, f128_add(y0, y1)}, mul);
}
