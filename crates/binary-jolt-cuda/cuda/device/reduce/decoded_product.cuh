#pragma once

struct Line {
  F128 a, b;
};

struct Quadratic {
  F128 a, b, c;
};

struct Quartic {
  F128 a, b, c, d, e;
};

// Multiply x by z^K in GF(2)[z] / (z^128 + z^7 + z^2 + z + 1), for 1 <= K <= 56.
template <unsigned K>
__device__ __forceinline__ F128 mul_zk(F128 x) {
  static_assert(K >= 1 && K <= 56);
  const uint64_t ov = x.hi >> (64u - K);
  const uint64_t nhi = (x.hi << K) | (x.lo >> (64u - K));
  const uint64_t nlo = (x.lo << K) ^ ov ^ (ov << 1) ^ (ov << 2) ^ (ov << 7);
  return {nlo, nhi};
}

// Multiply by z(z + 1) = z^2 + z.
__device__ __forceinline__ F128 mul_zz1(F128 x) { return f128_add(mul_zk<2>(x), mul_zk<1>(x)); }

// Multiply by S = (z(z + 1))^2 = z^4 + z^2.
__device__ __forceinline__ F128 mul_S(F128 x) { return f128_add(mul_zk<4>(x), mul_zk<2>(x)); }

__device__ __forceinline__ F128 cross_term(F128 a, F128 b, F128 c, F128 d, F128 ac, F128 bd,
                                           F128Mul mul) {
  return f128_add(mul(f128_add(a, b), f128_add(c, d)), f128_add(ac, bd));
}

__device__ __forceinline__ Quadratic product(Line x, Line y, F128Mul mul) {
  const F128 a = mul(x.a, y.a), c = mul(x.b, y.b);
  return {a, cross_term(x.a, x.b, y.a, y.b, a, c, mul), c};
}

// 4-mul cubic: returns z(z + 1) * Q(X) * L(X), evaluated at {0, 1, z, inf}.
__device__ __forceinline__ Quartic product4(Quadratic q, Line l, F128Mul mul) {
  const F128 v0 = mul(q.a, l.a);
  const F128 vinf = mul(q.c, l.b);
  const F128 v1 = mul(f128_add(f128_add(q.a, q.b), q.c), f128_add(l.a, l.b));
  const F128 qz = f128_add(f128_add(q.a, mul_zk<1>(q.b)), mul_zk<2>(q.c));
  const F128 lz = f128_add(l.a, mul_zk<1>(l.b));
  const F128 vz = mul(qz, lz);
  const F128 s = f128_add(f128_add(v0, v1), vinf);
  const F128 p = f128_add(f128_add(vz, v0), mul_zk<3>(vinf));
  const F128 c2 = f128_add(p, mul_zk<1>(s));
  const F128 c1 = f128_add(mul_zz1(s), c2);
  return {mul_zz1(v0), c1, c2, mul_zz1(vinf), zero()};
}

// 5-mul quartic: returns z(z + 1) * Q0(X) * Q1(X), evaluated at {0, 1, z, z + 1, inf}.
__device__ __forceinline__ Quartic product5(Quadratic q0, Quadratic q1, F128Mul mul) {
  const F128 v0 = mul(q0.a, q1.a);
  const F128 vinf = mul(q0.c, q1.c);
  const F128 q0_1 = f128_add(f128_add(q0.a, q0.b), q0.c);
  const F128 q1_1 = f128_add(f128_add(q1.a, q1.b), q1.c);
  const F128 v1 = mul(q0_1, q1_1);
  const F128 q0_z = f128_add(f128_add(q0.a, mul_zk<1>(q0.b)), mul_zk<2>(q0.c));
  const F128 q1_z = f128_add(f128_add(q1.a, mul_zk<1>(q1.b)), mul_zk<2>(q1.c));
  const F128 vz = mul(q0_z, q1_z);
  const F128 vz1 =
      mul(f128_add(f128_add(q0_z, q0_1), q0.a), f128_add(f128_add(q1_z, q1_1), q1.a));
  const F128 s = f128_add(f128_add(v0, v1), vinf);
  const F128 vinf_z4 = mul_zk<4>(vinf);
  const F128 p = f128_add(f128_add(vz, v0), vinf_z4);
  const F128 q = f128_add(f128_add(f128_add(vz1, v0), vinf_z4), vinf);
  const F128 r3 = f128_add(f128_add(p, q), s);
  const F128 r2 = f128_add(f128_add(p, mul_zk<1>(s)), f128_add(mul_zk<1>(r3), r3));
  const F128 r1 = f128_add(f128_add(mul_zz1(s), r2), r3);
  return {mul_zz1(v0), r1, r2, r3, mul_zz1(vinf)};
}

// 10-point evaluation basis: 9 finite points {0, 1, z, z+1, z^2, z^2+1, z^2+z, z^2+z+1, z^3}
// plus the leading X^9 coefficient, all scaled by S = z^4 + z^2.
__device__ __constant__ F128 kEvalSInv = {0x555555555555551cULL, 0x9555555555555555ULL};
__device__ __constant__ F128 kEvalPow9[9] = {
    {0x0ULL, 0x0ULL},       {0x1ULL, 0x0ULL},     {0x200ULL, 0x0ULL},
    {0x303ULL, 0x0ULL},     {0x40000ULL, 0x0ULL}, {0x50005ULL, 0x0ULL},
    {0x60600ULL, 0x0ULL},   {0x70707ULL, 0x0ULL}, {0x8000000ULL, 0x0ULL},
};
__device__ __constant__ F128 kEvalInv[9][9] = {
    {{0x555555555555551cULL, 0x9555555555555555ULL},
     {0x0ULL, 0x0ULL},
     {0x0ULL, 0x0ULL},
     {0x0ULL, 0x0ULL},
     {0x0ULL, 0x0ULL},
     {0x0ULL, 0x0ULL},
     {0x0ULL, 0x0ULL},
     {0x0ULL, 0x0ULL},
     {0x0ULL, 0x0ULL}},
    {{0x60d60d60d60d60bbULL, 0xde0d60d60d60d60dULL},
     {0x7a17a17a17a17a1cULL, 0x17a17a17a17a17a1ULL},
     {0x777777777777770eULL, 0xf777777777777777ULL},
     {0x0eb7c520eb7c5226ULL, 0x520eb7c520eb7c52ULL},
     {0x6666666666666607ULL, 0xc666666666666666ULL},
     {0xf8c2b65f8c2b65cbULL, 0x65f8c2b65f8c2b65ULL},
     {0x5e85e85e85e85e87ULL, 0x05e85e85e85e85e8ULL},
     {0x18ae7518ae7518faULL, 0xae7518ae7518ae75ULL},
     {0xbb8e53329c777a3eULL, 0x64d638885f2aac17ULL}},
    {{0xf94f94f94f94f918ULL, 0xa994f94f94f94f94ULL},
     {0x176e89176e891779ULL, 0x2e89176e89176e89ULL},
     {0x7bcd167bcd167be2ULL, 0x5d167bcd167bcd16ULL},
     {0xd462b9d462b9d473ULL, 0x22b9d462b9d462b9ULL},
     {0x09bf6409bf6409aaULL, 0x2b6409bf6409bf64ULL},
     {0x71c71c71c71c7187ULL, 0x871c71c71c71c71cULL},
     {0xfe6019fe6019fe3bULL, 0xb019fe6019fe6019ULL},
     {0x05b36805b36805c8ULL, 0xf36805b36805b368ULL},
     {0xc225bbc225bbc22eULL, 0x17bbc225bbc225bbULL}},
    {{0x393939393939397cULL, 0x8d39393939393939ULL},
     {0x9f29f29f29f29f47ULL, 0xd9f29f29f29f29f2ULL},
     {0x5835835835835857ULL, 0xc183583583583583ULL},
     {0xfe2548fe2548fe6cULL, 0x9548fe2548fe2548ULL},
     {0x29f29f29f29f29d0ULL, 0x469f29f29f29f29fULL},
     {0x8fe2548fe2548febULL, 0x12548fe2548fe254ULL},
     {0x48fe2548fe2548fbULL, 0x0a2548fe2548fe25ULL},
     {0xeeeeeeeeeeeeeec0ULL, 0x5eeeeeeeeeeeeeeeULL},
     {0x0ULL, 0x0ULL}},
    {{0x272727272727276cULL, 0x91a7272727272727ULL},
     {0x855e33855e338559ULL, 0x0e33855e33855e33ULL},
     {0x1caa711caa711ca6ULL, 0x18711caa711caa71ULL},
     {0x6adc076adc076aebULL, 0x6c076adc076adc07ULL},
     {0xbe08d3be08d3be63ULL, 0xd3d3be08d3be08d3ULL},
     {0xde68b3de68b3de16ULL, 0xf8b3de68b3de68b3ULL},
     {0x2548fe2548fe2553ULL, 0x36fe2548fe2548feULL},
     {0xab54ab54ab54ab3bULL, 0xdb54ab54ab54ab54ULL},
     {0x3a7357c58ca83a65ULL, 0x2d283a7357c58ca8ULL}},
    {{0x0ULL, 0x0ULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0x98432e98432e986bULL, 0x532e98432e98432eULL},
     {0x3e53e53e53e53e50ULL, 0x07e53e53e53e53e5ULL},
     {0x610cba610cba612bULL, 0x4cba610cba610cbaULL},
     {0xc71c71c71c71c710ULL, 0x1871c71c71c71c71ULL},
     {0xf94f94f94f94f940ULL, 0x1f94f94f94f94f94ULL},
     {0x5f5f5f5f5f5f5f7bULL, 0x4b5f5f5f5f5f5f5fULL},
     {0x0ULL, 0x0ULL}},
    {{0x0ULL, 0x0ULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0x4c21974c21974c76ULL, 0xa9974c21974c2197ULL},
     {0xea315cea315cea4dULL, 0xfd5cea315cea315cULL},
     {0x98432e98432e986bULL, 0x532e98432e98432eULL},
     {0x3e53e53e53e53e50ULL, 0x07e53e53e53e53e5ULL},
     {0xd462b9d462b9d41dULL, 0xfab9d462b9d462b9ULL},
     {0x7272727272727226ULL, 0xae72727272727272ULL},
     {0x0ULL, 0x0ULL}},
    {{0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0xa610cba610cba63bULL, 0x54cba610cba610cbULL},
     {0x0ULL, 0x0ULL}},
    {{0x74c21974c2197494ULL, 0xaa9974c21974c219ULL},
     {0x844b77844b77845cULL, 0x2f77844b77844b77ULL},
     {0x3a57e13a57e13a3bULL, 0xdde13a57e13a57e1ULL},
     {0x3c5e411202f860f4ULL, 0x278a852ca4d995d6ULL},
     {0xa77c11a77c11a765ULL, 0x3311a77c11a77c11ULL},
     {0x87d012209e8f1acaULL, 0x435cbda4fbf339c1ULL},
     {0x466ecc466ecc4672ULL, 0x38cc466ecc466eccULL},
     {0xd39abe2c6541d3afULL, 0x6941d39abe2c6541ULL},
     {0x43d8bf3535648275ULL, 0x5e45c0deb32d0504ULL}},
};

__device__ __forceinline__ void interpolate10(F128* ev, F128* y, F128Mul mul) {
  const F128 top = ev[9];
  y[0] = ev[0];
  y[1] = f128_add(ev[1], top);
#pragma unroll 1
  for (int k = 2; k < 9; ++k) y[k] = f128_add(ev[k], mul(top, kEvalPow9[k]));
  ev[0] = mul(kEvalSInv, y[0]);
#pragma unroll 1
  for (int j = 1; j < 9; ++j) {
    F128 sum = zero();
#pragma unroll 1
    for (int k = 0; k < 9; ++k) {
      const F128 w = kEvalInv[j][k];
      if (nonzero(w)) sum = f128_add(sum, mul(w, y[k]));
    }
    ev[j] = sum;
  }
  ev[9] = mul(kEvalSInv, top);
}

// Multiply v by the degree-<=3 polynomial in z whose bits are k (0 <= k <= 8).
__device__ __forceinline__ F128 mul_poly4(F128 v, unsigned k) {
  F128 out = (k & 1u) ? v : zero();
  if (k & 2u) out = f128_add(out, mul_zk<1>(v));
  if (k & 4u) out = f128_add(out, mul_zk<2>(v));
  if (k & 8u) out = f128_add(out, mul_zk<3>(v));
  return out;
}

__device__ __forceinline__ F128 eval_quartic_at(Quartic p, unsigned k) {
  if (k == 0) return p.a;
  if (k == 1) return f128_add(f128_add(p.a, p.b), f128_add(p.c, f128_add(p.d, p.e)));
  F128 r = f128_add(mul_poly4(p.e, k), p.d);
  r = f128_add(mul_poly4(r, k), p.c);
  r = f128_add(mul_poly4(r, k), p.b);
  return f128_add(mul_poly4(r, k), p.a);
}

__device__ __forceinline__ void add_eval(unsigned k, F128 v, F128 (&eval_lo)[kLow],
                                         F128 (&eval_hi)[10 - kLow][kBlockThreads]) {
  if (k == 0)
    eval_lo[0] = f128_add(eval_lo[0], v);
  else if (k == 1)
    eval_lo[1] = f128_add(eval_lo[1], v);
  else if (k == 2)
    eval_lo[2] = f128_add(eval_lo[2], v);
  else if (k == 3)
    eval_lo[3] = f128_add(eval_lo[3], v);
  else
    eval_hi[k - kLow][threadIdx.x] = f128_add(eval_hi[k - kLow][threadIdx.x], v);
}

// Evaluate quartic p at all 9 finite points into eval_lo[0..3] and eval_hi[0..4].
__device__ __forceinline__ void accum_poly9(Quartic p, F128 (&eval_lo)[kLow],
                                            F128 (&eval_hi)[10 - kLow][kBlockThreads]) {
#pragma unroll 1
  for (unsigned k = 0; k < 9; ++k) {
    add_eval(k, eval_quartic_at(p, k), eval_lo, eval_hi);
  }
}

// Stream b(x) (times a(x) when has_first, times w(x) when has_lin) across the
// 9 finite points plus X^9 when has_lin.
__device__ __forceinline__ void accum_quartic_eval(
    bool has_first, Quartic a, Quartic b, bool has_lin, Line w, F128Mul mul,
    F128 (&eval_lo)[kLow], F128 (&eval_hi)[10 - kLow][kBlockThreads]) {
#pragma unroll 1
  for (unsigned k = 0; k < 9; ++k) {
    F128 v = eval_quartic_at(b, k);
    if (has_first) v = mul(v, eval_quartic_at(a, k));
    if (has_lin) v = mul(v, f128_add(mul_poly4(w.b, k), w.a));
    add_eval(k, v, eval_lo, eval_hi);
  }
  if (has_lin) {
    eval_hi[5][threadIdx.x] = f128_add(eval_hi[5][threadIdx.x], mul(mul(a.e, b.e), w.b));
  }
}

__device__ __forceinline__ Quadratic initial_product_reg(const Args& a, unsigned c, uint64_t i,
                                                         const RowPair& rp, bool paired,
                                                         F128Mul mul, F128 (&mirror)[3]) {
  const InitialDigits l = initial_digits_reg<true>(a, c, i, rp);
  InitialDigits r{};
  if (paired) {
    r = initial_digits_reg<true>(a, c + 1, i, rp);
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

// The low two bits of degree identify a pending line and quadratic.
// Four varying chunks complete a z(z+1)-scaled quartic via product5.
// Constant chunks fold into scale; a zero chunk short-circuits the side.
struct ChunkProduct {
  unsigned degree = 0;
  F128 scale{1, 0};
  Quartic first{};
  Quadratic pair{};
  Line line{};

  __device__ __forceinline__ void push(Quadratic q, F128Mul mul) {
    if (!nonzero(scale)) return;
    if (!nonzero(q.c)) {
      if (!nonzero(q.b)) {
        if (!nonzero(q.a)) {
          scale = zero();
        } else if (nonzero(one_plus(q.a))) {
          scale = nonzero(one_plus(scale)) ? mul(scale, q.a) : q.a;
        }
        return;
      }
      if (!(degree & 1)) {
        ++degree;
        line = {q.a, q.b};
        return;
      }
      q = product(line, Line{q.a, q.b}, mul);
      --degree;
    }
    // An incoming quadratic can complete the first quartic with a line still pending.
    degree += 2;
    if (degree & 2) {
      pair = q;
    } else {
      const Quartic v = product5(pair, q, mul);
      if (degree < 8) {
        first = v;
      } else {
        pair = {v.a, v.b, v.c};
        line = {v.d, v.e};
      }
    }
  }

  __device__ __forceinline__ void push(F128 x, F128 y, F128Mul mul) {
    push(Quadratic{x, f128_add(x, y), zero()}, mul);
  }

  __device__ __forceinline__ void finish_eval(Line w, F128Mul mul, F128 (&eval_lo)[kLow],
                                              F128 (&eval_hi)[10 - kLow][kBlockThreads]) const {
    if (!nonzero(scale) || (!nonzero(w.a) && !nonzero(w.b))) return;
    if (nonzero(one_plus(scale))) {
      w = {mul(w.a, scale), mul(w.b, scale)};
    }
    Quartic b{};
    const bool has_lin = degree >= 8;
    const unsigned rem = degree & 3;
    if (has_lin) {
      b = {pair.a, pair.b, pair.c, line.a, line.b};
    } else if (rem == 0) {
      b = {mul_zz1(w.a), mul_zz1(w.b), zero(), zero(), zero()};
    } else if (rem == 1) {
      const Quadratic qw = product(w, line, mul);
      b = {mul_zz1(qw.a), mul_zz1(qw.b), mul_zz1(qw.c), zero(), zero()};
    } else if (rem == 2) {
      b = product4(pair, w, mul);
    } else {
      const Quadratic qw = product(w, line, mul);
      b = product5(pair, qw, mul);
    }
    if (degree < 4) {
      b = {mul_zz1(b.a), mul_zz1(b.b), mul_zz1(b.c), mul_zz1(b.d), mul_zz1(b.e)};
    }
    accum_quartic_eval(degree >= 4, first, b, has_lin, w, mul, eval_lo, eval_hi);
  }
};
