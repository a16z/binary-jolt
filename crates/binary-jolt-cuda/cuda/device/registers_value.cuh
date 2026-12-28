// The register value evaluation of `memory.value`, included by `registers.cu`:
// `sum_j (c_val lt(j, y) + c_final) Rd(j) (1 + S(j)) U(j)` with `Rd(j) = eq(a_reg, rd_j)`,
// `S` the store flag and `U = inc`, over cycle rounds of degree four.
//
// During round `c` the low cycle bits are bound to `rho`, and `lt(rho, X, i, y) = A_i +
// B_i l(X)` with `l(X) = l0 + l1 X` from the running `L = lt(rho, y[..c])`. Pair `i`'s
// `(A_i, B_i)` composes the affine steps of the bits above `c` from the host's split table:
// `(A_hi + B_hi A_lo, B_hi B_lo)`. A round sums `G_A = sum (c_val A_i + c_final) F_i` and
// `G_B = sum B_i F_i`, each cubic in `X` with `F_i = Rd (1 + S) U`; the message is
// `G_A + c_val l G_B`.

#pragma once

namespace bjg {

constexpr uint32_t kValueDecoded = 3;

struct ValueDecodeArgs {
  const uint32_t* operands;
  const uint64_t* inc;
  const F128* inc_map;
  const F128* constants;
  const F128* lt;
  F128* partials;
  F128* out[3];
  const F128* bound[2];
  uint64_t pairs;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t cycle;
  uint32_t bits;
  uint32_t blocks;
};

struct ValueRoundArgs {
  const F128* from[3];
  F128* to[3];
  const F128* constants;
  const F128* lt;
  F128* partials;
  const F128* challenge;
  uint64_t pairs;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t blocks;
};

struct ValueMessageArgs {
  const F128* partials;
  const F128* coefficient;
  const F128* constants;
  const F128* point;
  F128* less;
  F128* out;
  const F128* bound;
  uint64_t blocks;
  uint32_t coordinate;
  uint32_t reset;
};

struct ValueTerminalArgs {
  const F128* tables[3];
  F128* out;
  const F128* challenge;
  uint32_t first;
  uint32_t len;
};

static_assert(sizeof(ValueDecodeArgs) == 128, "ValueDecodeArgs layout");
static_assert(sizeof(ValueRoundArgs) == 112, "ValueRoundArgs layout");
static_assert(sizeof(ValueMessageArgs) == 72, "ValueMessageArgs layout");
static_assert(sizeof(ValueTerminalArgs) == 48, "ValueTerminalArgs layout");

// Adds pair `i`'s cubic `F_i` to `G_A` (`sums[0..4]`) and `G_B` (`sums[4..8]`)
// using the 8-product cubic identity over GF(2^128): `mixed = at1 ^ flat ^ steep`
// and `p2 = (at1 * high[2]) ^ p0 ^ p3 ^ p1`.
__device__ __forceinline__ void value_pair(const F128 (&low)[3], const F128 (&high)[3],
                                           F128 c_val, F128 c_final, const F128* lt,
                                           uint64_t lo_offset, uint64_t hi_offset,
                                           uint32_t lo_bits, uint64_t i,
                                           F128Accumulator (&sums)[8], F128Mul mul) {
  const uint64_t lo = lo_offset + 2 * (i & ((uint64_t(1) << lo_bits) - 1));
  const uint64_t hi = hi_offset + 2 * (i >> lo_bits);
  const F128 a = f128_add(lt[hi], mul(lt[hi + 1], lt[lo]));
  const F128 b = mul(lt[hi + 1], lt[lo + 1]);
  const F128 wa = f128_add(mul(c_val, a), c_final);
  const F128 st0 = f128_add(one(), low[1]), st1 = f128_add(one(), high[1]);
  const F128 rd_slope = f128_add(low[0], high[0]);
  const F128 st_slope = f128_add(low[1], high[1]);
  const F128 u_slope = f128_add(low[2], high[2]);
  const F128 flat = mul(low[0], st0);
  const F128 steep = mul(rd_slope, st_slope);
  const F128 at1 = mul(high[0], st1);
  const F128 mixed = f128_add(f128_add(at1, flat), steep);
  const F128 p0 = mul(flat, low[2]);
  const F128 p3 = mul(steep, u_slope);
  const F128 v1 = mul(at1, high[2]);
  const F128 p1 = f128_add(mul(mixed, low[2]), mul(flat, u_slope));
  const F128 p2 = f128_add(f128_add(f128_add(v1, p0), p3), p1);
  const F128 p[4] = {p0, p1, p2, p3};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    sums[k].add(wa, p[k], mul.zero);
    sums[4 + k].add(b, p[k], mul.zero);
  }
}

// Round 0 specialization: `1 + S` is boolean `(w0, w1)`, so `Rd * U` takes at most 3 muls
// (2 when `rd0 == rd1`) and multiplying by `w0(1+X) + w1 X` is pure XOR/shift.
template <uint32_t BITS>
__device__ __forceinline__ void value_pair_cycle0(uint32_t packed0, uint32_t packed1, F128 u0,
                                                  F128 u1, const F128* weights, F128 c_val,
                                                  F128 c_final, const F128* lt, uint64_t lo_offset,
                                                  uint64_t hi_offset, uint32_t lo_bits, uint64_t i,
                                                  F128Accumulator (&sums)[8], F128Mul mul) {
  const bool w0 = writes(packed0), w1 = writes(packed1);
  if (!w0 && !w1) return;
  const uint32_t rd0 = reg<BITS>(packed0, 2), rd1 = reg<BITS>(packed1, 2);
  const F128 r0 = weights[rd0];
  const F128 q0 = mul(r0, u0);
  F128 q1, q2;
  if (rd0 == rd1) {
    q1 = mul(r0, f128_add(u0, u1));
    q2 = {0, 0};
  } else {
    const F128 r1 = weights[rd1];
    q2 = mul(f128_add(r0, r1), f128_add(u0, u1));
    q1 = f128_add(f128_add(mul(r1, u1), q0), q2);
  }
  const uint64_t lo = lo_offset + 2 * (i & ((uint64_t(1) << lo_bits) - 1));
  const uint64_t hi = hi_offset + 2 * (i >> lo_bits);
  const F128 a = f128_add(lt[hi], mul(lt[hi + 1], lt[lo]));
  const F128 b = mul(lt[hi + 1], lt[lo + 1]);
  const F128 wa = f128_add(mul(c_val, a), c_final);
  if (w0 && w1) {
    sums[0].add(wa, q0, mul.zero);
    sums[4].add(b, q0, mul.zero);
    sums[1].add(wa, q1, mul.zero);
    sums[5].add(b, q1, mul.zero);
    if (rd0 != rd1) {
      sums[2].add(wa, q2, mul.zero);
      sums[6].add(b, q2, mul.zero);
    }
  } else if (w0) {
    const F128 p1 = f128_add(q0, q1), p2 = f128_add(q1, q2);
    sums[0].add(wa, q0, mul.zero);
    sums[4].add(b, q0, mul.zero);
    sums[1].add(wa, p1, mul.zero);
    sums[5].add(b, p1, mul.zero);
    sums[2].add(wa, p2, mul.zero);
    sums[6].add(b, p2, mul.zero);
    if (rd0 != rd1) {
      sums[3].add(wa, q2, mul.zero);
      sums[7].add(b, q2, mul.zero);
    }
  } else {
    sums[1].add(wa, q0, mul.zero);
    sums[5].add(b, q0, mul.zero);
    sums[2].add(wa, q1, mul.zero);
    sums[6].add(b, q1, mul.zero);
    if (rd0 != rd1) {
      sums[3].add(wa, q2, mul.zero);
      sums[7].add(b, q2, mul.zero);
    }
  }
}

// Evaluates pair `i`'s cubic `F_i` and accumulates `p_k`, `a_lo * p_k`, `b_lo * p_k`
// so `(a_hi, b_hi)` are applied once per `hi`-group.
template <bool Gp3Shared = false, typename Ga, typename Gb>
__device__ __forceinline__ void value_pair_hoisted(const F128 (&low)[3], const F128 (&high)[3],
                                                   const F128* lt_lo, F128 (&gp)[4],
                                                   F128* gp3_smem, Ga& ga, Gb& gb, uint32_t t,
                                                   F128Mul mul) {
  const F128 flat = mul(low[0], f128_add(one(), low[1]));
  const F128 steep = mul(f128_add(low[0], high[0]), f128_add(low[1], high[1]));
  const F128 at1 = mul(high[0], f128_add(one(), high[1]));
  const F128 mixed = f128_add(f128_add(at1, flat), steep);
  const F128 u_slope = f128_add(low[2], high[2]);
  const F128 p0 = mul(flat, low[2]);
  const F128 p3 = mul(steep, u_slope);
  const F128 v1 = mul(at1, high[2]);
  const F128 p1 = f128_add(mul(mixed, low[2]), mul(flat, u_slope));
  const F128 p2 = f128_add(f128_add(f128_add(v1, p0), p3), p1);
  const F128 p[4] = {p0, p1, p2, p3};
  const F128 a_lo = lt_lo[0];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if constexpr (Gp3Shared) {
      if (k < 3) gp[k] = f128_add(gp[k], p[k]);
      else gp3_smem[t] = f128_add(gp3_smem[t], p[k]);
    } else {
      gp[k] = f128_add(gp[k], p[k]);
    }
    ga.add(k, t, mul(a_lo, p[k]));
  }
  const F128 b_lo = lt_lo[1];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    gb.add(k, t, mul(b_lo, p[k]));
  }
}

// Round 0 specialization with `hi`-group hoisting and zero-`inc` skip.
template <uint32_t BITS, typename Ga, typename Gb>
__device__ __forceinline__ void value_pair_cycle0_hoisted(
    uint32_t packed0, uint32_t packed1, F128 u0, F128 u1, const F128* weights, const F128* lt_lo,
    F128 (&gp)[4], Ga& ga, Gb& gb, uint32_t t, F128Mul mul) {
  const bool w0 = writes(packed0), w1 = writes(packed1);
  if ((!w0 && !w1) || ((u0.lo | u0.hi | u1.lo | u1.hi) == 0)) return;
  const uint32_t rd0 = reg<BITS>(packed0, 2), rd1 = reg<BITS>(packed1, 2);
  const F128 r0 = weights[rd0];
  const F128 q0 = (u0.lo | u0.hi) ? mul(r0, u0) : F128{0, 0};
  F128 q1, q2;
  if (rd0 == rd1) {
    q1 = mul(r0, f128_add(u0, u1));
    q2 = {0, 0};
  } else {
    const F128 r1 = weights[rd1];
    const F128 q1_raw = (u1.lo | u1.hi) ? mul(r1, u1) : F128{0, 0};
    q2 = mul(f128_add(r0, r1), f128_add(u0, u1));
    q1 = f128_add(f128_add(q1_raw, q0), q2);
  }
  const F128 a_lo = lt_lo[0], b_lo = lt_lo[1];
  auto acc = [&](int k, F128 pk) {
    gp[k] = f128_add(gp[k], pk);
    ga.add(k, t, mul(a_lo, pk));
    gb.add(k, t, mul(b_lo, pk));
  };
  if (w0 && w1) {
    acc(0, q0);
    acc(1, q1);
    if (rd0 != rd1) acc(2, q2);
  } else if (w0) {
    acc(0, q0);
    acc(1, f128_add(q0, q1));
    acc(2, f128_add(q1, q2));
    if (rd0 != rd1) acc(3, q2);
  } else {
    acc(1, q0);
    acc(2, q1);
    if (rd0 != rd1) acc(3, q2);
  }
}

template <bool Shared>
struct ValueSlotStorage {
  uint32_t unused;
  __device__ __forceinline__ F128* ptr() { return nullptr; }
};

template <>
struct ValueSlotStorage<true> {
  F128 data[kBlockThreads];
  __device__ __forceinline__ F128* ptr() { return data; }
};

template <bool Shared>
struct ValueBoundStorage {
  uint32_t unused;
};

template <>
struct ValueBoundStorage<true> {
  volatile uint64_t words[4];
};

template <bool Shared>
struct ValueVecStorage {
  uint32_t unused;
};

template <>
struct ValueVecStorage<true> {
  F128 data[4][kBlockThreads];
};

template <bool Shared>
struct ValueVecAcc {
  F128 v[4];
  __device__ __forceinline__ ValueVecAcc(ValueVecStorage<false>&, uint32_t) : v{} {}
  __device__ __forceinline__ void add(int k, uint32_t, F128 x) { v[k] = f128_add(v[k], x); }
  __device__ __forceinline__ F128 load(int k, uint32_t) const { return v[k]; }
};

template <>
struct ValueVecAcc<true> {
  ValueVecStorage<true>& storage;
  __device__ __forceinline__ ValueVecAcc(ValueVecStorage<true>& s, uint32_t t) : storage(s) {
#pragma unroll
    for (int k = 0; k < 4; ++k) storage.data[k][t] = {0, 0};
  }
  __device__ __forceinline__ void add(int k, uint32_t t, F128 x) {
    storage.data[k][t] = f128_add(storage.data[k][t], x);
  }
  __device__ __forceinline__ F128 load(int k, uint32_t t) const { return storage.data[k][t]; }
};

__device__ __forceinline__ void write_value_partials(F128Accumulator (&sums)[8],
                                                     F128* partials) {
  F128 values[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) values[k] = sums[k].reduce();
  write_partials<8>(values, partials);
}

template <uint32_t BITS>
__device__ __forceinline__ F128 bind_rd_pair(uint32_t packed0, uint32_t packed1,
                                             const F128* weights, F128 r, F128Mul mul) {
  const uint32_t rd0 = reg<BITS>(packed0, 2), rd1 = reg<BITS>(packed1, 2);
  const F128 w0 = weights[rd0];
  return rd0 == rd1 ? w0 : bind(w0, weights[rd1], r, mul);
}

// `[Rd, S, U]` of cycle `j`.
template <uint32_t BITS>
__device__ __forceinline__ void value_cycle(const ValueDecodeArgs& a, const F128* weights,
                                            const F128 (&inc_lut)[16][16], uint64_t j,
                                            F128 (&v)[3]) {
  const uint32_t packed = a.operands[j];
  v[0] = weights[reg<BITS>(packed, 2)];
  v[1] = {uint64_t(!writes(packed)), 0};
  v[2] = lift_nibble_lut(inc_lut, a.inc[j]);
}

// Entry `e` of level `a.cycle`: its `2^cycle` cycles bound low first by `r0`, then `r1`.
template <uint32_t BITS>
__device__ __forceinline__ void value_entry(const ValueDecodeArgs& a, const F128* weights,
                                            const F128 (&inc_lut)[16][16], uint64_t e, F128 r0,
                                            F128 r1, F128 (&v)[3], F128Mul mul) {
  const uint64_t first = e << a.cycle;
  if (a.cycle == 0) {
    value_cycle<BITS>(a, weights, inc_lut, first, v);
    return;
  }
  const uint32_t p0 = a.operands[first], p1 = a.operands[first + 1];
  v[0] = bind_rd_pair<BITS>(p0, p1, weights, r0, mul);
  v[1] = bind_store_pair(!writes(p0), !writes(p1), r0);
  v[2] = bind_u64_pair(a.inc[first], a.inc[first + 1], r0, inc_lut, mul);
  if (a.cycle == 1) return;
  const uint32_t p2 = a.operands[first + 2], p3 = a.operands[first + 3];
  const F128 hi0 = bind_rd_pair<BITS>(p2, p3, weights, r0, mul);
  const F128 hi1 = bind_store_pair(!writes(p2), !writes(p3), r0);
  const F128 hi2 = bind_u64_pair(a.inc[first + 2], a.inc[first + 3], r0, inc_lut, mul);
  v[0] = bind_if_diff(v[0], hi0, r1, mul);
  v[1] = bind_if_diff(v[1], hi1, r1, mul);
  v[2] = bind_if_diff(v[2], hi2, r1, mul);
}

// Specialized decoded round (`CYCLE = 0, 1, 2`) with `hi`-group hoisting of
// `(lt[hi], lt[hi + 1])` across aligned 32-pair slices (`<= 128` regs, 2 blocks/SM).
template <uint32_t BITS, uint32_t CYCLE>
__global__ void __launch_bounds__(kBlockThreads, 2)
    value_decode(ValueDecodeArgs a, F128Mul mul) {
  static_assert(CYCLE <= 2, "value_decode supports cycle 0, 1, or 2");
  __shared__ F128 weights[File<BITS>::REGISTERS];
  __shared__ F128 warp_totals[kWarps][8];
  __shared__ F128 warp_hi[kWarps][3];
  __shared__ F128 inc_lut[16][16];
  __shared__ ValueVecStorage<CYCLE >= 1> ga_storage;
  __shared__ ValueVecStorage<true> gb_storage;
  __shared__ ValueSlotStorage<CYCLE == 2> slot_storage;
  __shared__ ValueSlotStorage<CYCLE == 2> gp3_storage;
  __shared__ ValueBoundStorage<CYCLE == 2> bound_storage;
  const uint32_t t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (t < File<BITS>::REGISTERS) weights[t] = a.constants[2 + t];
  if (lane < 8u) warp_totals[warp][lane] = {0, 0};
  if constexpr (CYCLE == 2) {
    if (t == 0) {
      const F128 b0 = *a.bound[0];
      const F128 b1 = *a.bound[1];
      bound_storage.words[0] = b0.lo;
      bound_storage.words[1] = b0.hi;
      bound_storage.words[2] = b1.lo;
      bound_storage.words[3] = b1.hi;
    }
  }
  build_nibble_lut_map(a.inc_map, inc_lut);
  __syncthreads();
  const F128 r0 = CYCLE == 1 ? *a.bound[0] : F128{0, 0};
  const uint32_t lo_len = uint32_t(1) << a.lo_bits;
  const uint32_t lo_mask = lo_len - 1u;
  const uint32_t warp_id = (blockIdx.x * blockDim.x + t) >> 5;
  const uint32_t total_warps = (gridDim.x * blockDim.x) >> 5;
  const uint32_t total_tiles = uint32_t(a.pairs >> 5);
  const uint32_t tiles_per_hi = lo_len >> 5;
  const uint32_t chunk_tiles = uint64_t(total_tiles) < uint64_t(total_warps) * tiles_per_hi
                                   ? (total_tiles / total_warps)
                                   : tiles_per_hi;
  const uint32_t num_chunks = total_tiles / chunk_tiles;
  for (uint32_t chunk = warp_id; chunk < num_chunks; chunk += total_warps) {
    const uint32_t first_tile = chunk * chunk_tiles;
    F128 gp[4] = {};
    if constexpr (CYCLE == 2) gp3_storage.data[t] = {0, 0};
    ValueVecAcc<CYCLE >= 1> ga(ga_storage, t);
    ValueVecAcc<true> gb(gb_storage, t);
    for (uint32_t step = 0; step < chunk_tiles; ++step) {
      const uint64_t pair_base = uint64_t(first_tile + step) << 5;
      if constexpr (CYCLE == 0) {
        const uint64_t elem_base = 2 * pair_base;
        uint32_t p0, p1;
        pair_32_u32(a.operands[elem_base + lane], a.operands[elem_base + 32 + lane], lane, p0, p1);
        uint64_t w0, w1;
        pair_32_u64(a.inc[elem_base + lane], a.inc[elem_base + 32 + lane], lane, w0, w1);
        if ((writes(p0) || writes(p1)) && (w0 | w1) != 0) {
          const F128 u0 = w0 ? lift_nibble_lut(inc_lut, w0) : F128{0, 0};
          const F128 u1 = w1 ? lift_nibble_lut(inc_lut, w1) : F128{0, 0};
          const uint32_t lo_idx =
              (uint32_t(pair_base) + ((lane & 1u) ? 16u : 0u) + (lane >> 1)) & lo_mask;
          value_pair_cycle0_hoisted<BITS>(p0, p1, u0, u1, weights,
                                          a.lt + a.lo_offset + 2ull * lo_idx, gp, ga, gb, t, mul);
        }
      } else if constexpr (CYCLE == 1) {
        const uint64_t out_base = 2 * pair_base;
        const uint64_t elem_base = 4 * pair_base;
        F128 low[3], high[3];
        pair_32(bind_half_32_raw(a.inc, elem_base, r0, lane, inc_lut, mul),
                bind_half_32_raw(a.inc, elem_base + 64, r0, lane, inc_lut, mul), lane, low[2],
                high[2]);
        const auto* op_pairs = reinterpret_cast<const uint2*>(a.operands);
        const uint2 op0 = op_pairs[out_base + lane];
        const uint2 op1 = op_pairs[out_base + 32 + lane];
        pair_32(bind_rd_pair<BITS>(op0.x, op0.y, weights, r0, mul),
                bind_rd_pair<BITS>(op1.x, op1.y, weights, r0, mul), lane, low[0], high[0]);
        pair_32(bind_store_pair(!writes(op0.x), !writes(op0.y), r0),
                bind_store_pair(!writes(op1.x), !writes(op1.y), r0), lane, low[1], high[1]);
        const uint32_t lo_idx =
            (uint32_t(pair_base) + ((lane & 1u) ? 16u : 0u) + (lane >> 1)) & lo_mask;
        value_pair_hoisted<false>(low, high, a.lt + a.lo_offset + 2ull * lo_idx, gp, nullptr, ga,
                                  gb, t, mul);
      } else {
        const uint64_t out_base = 2 * pair_base;
        const uint64_t elem_base = 8 * pair_base;
        const F128 b0 = {bound_storage.words[0], bound_storage.words[1]};
        const F128 b1 = {bound_storage.words[2], bound_storage.words[3]};
        F128 low[3], high[3];
        {
          const F128 u0 = bind_quarter_32_raw(a.inc, elem_base, b0, b1, lane, inc_lut, mul);
          if (a.out[0] != nullptr) a.out[2][out_base + lane] = u0;
          slot_storage.data[t] = u0;
        }
        const F128 u1 = bind_quarter_32_raw(a.inc, elem_base + 128, b0, b1, lane, inc_lut, mul);
        if (a.out[0] != nullptr) a.out[2][out_base + 32 + lane] = u1;
        pair_32(slot_storage.data[t], u1, lane, low[2], high[2]);
        const auto* op_quads = reinterpret_cast<const uint4*>(a.operands);
        uint32_t sbits;
        {
          const uint4 q0 = op_quads[out_base + lane];
          sbits = (!writes(q0.x)) | ((!writes(q0.y)) << 1) | ((!writes(q0.z)) << 2) |
                  ((!writes(q0.w)) << 3);
          const F128 rd0 = bind_if_diff(bind_rd_pair<BITS>(q0.x, q0.y, weights, b0, mul),
                                        bind_rd_pair<BITS>(q0.z, q0.w, weights, b0, mul), b1, mul);
          if (a.out[0] != nullptr) a.out[0][out_base + lane] = rd0;
          slot_storage.data[t] = rd0;
        }
        {
          const uint4 q1 = op_quads[out_base + 32 + lane];
          sbits |= ((!writes(q1.x)) << 4) | ((!writes(q1.y)) << 5) | ((!writes(q1.z)) << 6) |
                   ((!writes(q1.w)) << 7);
          const F128 rd1 = bind_if_diff(bind_rd_pair<BITS>(q1.x, q1.y, weights, b0, mul),
                                        bind_rd_pair<BITS>(q1.z, q1.w, weights, b0, mul), b1, mul);
          if (a.out[0] != nullptr) a.out[0][out_base + 32 + lane] = rd1;
          pair_32(slot_storage.data[t], rd1, lane, low[0], high[0]);
        }
        const F128 s0 =
            bind_if_diff(bind_store_pair((sbits & 1u) != 0, (sbits & 2u) != 0, b0),
                         bind_store_pair((sbits & 4u) != 0, (sbits & 8u) != 0, b0), b1, mul);
        const F128 s1 =
            bind_if_diff(bind_store_pair((sbits & 16u) != 0, (sbits & 32u) != 0, b0),
                         bind_store_pair((sbits & 64u) != 0, (sbits & 128u) != 0, b0), b1, mul);
        if (a.out[0] != nullptr) {
          a.out[1][out_base + lane] = s0;
          a.out[1][out_base + 32 + lane] = s1;
        }
        pair_32(s0, s1, lane, low[1], high[1]);
        const uint32_t lo_idx =
            (uint32_t(pair_base) + ((lane & 1u) ? 16u : 0u) + (lane >> 1)) & lo_mask;
        value_pair_hoisted<true>(low, high, a.lt + a.lo_offset + 2ull * lo_idx, gp,
                                 gp3_storage.ptr(), ga, gb, t, mul);
      }
    }
    if (lane == 0) {
      const F128 c_val = a.constants[0], c_final = a.constants[1];
      const uint64_t hi_idx = (uint64_t(first_tile) << 5) >> a.lo_bits;
      const F128 a_hi = a.lt[a.hi_offset + 2 * hi_idx];
      const F128 b_hi = a.lt[a.hi_offset + 2 * hi_idx + 1];
      warp_hi[warp][0] = f128_add(mul(c_val, a_hi), c_final);
      warp_hi[warp][1] = mul(c_val, b_hi);
      warp_hi[warp][2] = b_hi;
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      F128 gp_val = gp[k];
      if constexpr (CYCLE == 2) {
        if (k == 3) gp_val = gp3_storage.data[t];
      }
      const F128 sp = warp_sum(gp_val);
      const F128 sa = warp_sum(ga.load(k, t));
      const F128 sb = warp_sum(gb.load(k, t));
      if (lane == 0) {
        warp_totals[warp][k] =
            f128_add(warp_totals[warp][k],
                     f128_add(mul(warp_hi[warp][0], sp), mul(warp_hi[warp][1], sa)));
        warp_totals[warp][4 + k] =
            f128_add(warp_totals[warp][4 + k], mul(warp_hi[warp][2], sb));
      }
    }
  }
  __syncthreads();
  if (t < 8u) {
    F128 total = {0, 0};
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) total = f128_add(total, warp_totals[w][t]);
    a.partials[8ull * blockIdx.x + t] = total;
  }
}

// Small-shape fallback for unaligned `lo_bits < 5` or `out != nullptr` at `cycle < 2`.
template <uint32_t BITS>
__global__ void value_decode_fallback(ValueDecodeArgs a, F128Mul mul) {
  __shared__ F128 weights[File<BITS>::REGISTERS];
  __shared__ F128 inc_lut[16][16];
  if (threadIdx.x < File<BITS>::REGISTERS) weights[threadIdx.x] = a.constants[2 + threadIdx.x];
  build_nibble_lut_map(a.inc_map, inc_lut);
  __syncthreads();
  const F128 c_val = a.constants[0], c_final = a.constants[1];
  const F128 r0 = a.cycle > 0 ? *a.bound[0] : F128{0, 0};
  const F128 r1 = a.cycle > 1 ? *a.bound[1] : F128{0, 0};
  F128Accumulator sums[8];
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    if (a.cycle == 0 && a.out[0] == nullptr) {
      value_pair_cycle0<BITS>(a.operands[2 * i], a.operands[2 * i + 1],
                              lift_nibble_lut(inc_lut, a.inc[2 * i]),
                              lift_nibble_lut(inc_lut, a.inc[2 * i + 1]), weights, c_val, c_final,
                              a.lt, a.lo_offset, a.hi_offset, a.lo_bits, i, sums, mul);
      continue;
    }
    F128 low[3], high[3];
    value_entry<BITS>(a, weights, inc_lut, 2 * i, r0, r1, low, mul);
    value_entry<BITS>(a, weights, inc_lut, 2 * i + 1, r0, r1, high, mul);
    if (a.out[0] != nullptr) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        a.out[k][2 * i] = low[k];
        a.out[k][2 * i + 1] = high[k];
      }
    }
    value_pair(low, high, c_val, c_final, a.lt, a.lo_offset, a.hi_offset, a.lo_bits, i, sums, mul);
  }
  write_value_partials(sums, a.partials);
}

// A fused round: binds the previous level's quads into the other bank, then sums.
__global__ void value_round(ValueRoundArgs a, F128Mul mul) {
  const F128 r = *a.challenge;
  const F128 c_val = a.constants[0], c_final = a.constants[1];
  F128Accumulator sums[8];
  if (a.pairs >= 32 && (a.pairs & 31) == 0) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1) ? 16u : 0u) + (lane >> 1);
    for (uint64_t pair_base = warp_id * 32; pair_base < a.pairs;
         pair_base += total_warps * 32) {
      const uint64_t elem_base = 4 * pair_base;
      const uint64_t out_base = 2 * pair_base;
      F128 low[3], high[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const F128 b0 = bind_half_32(a.from[k], elem_base, r, lane, mul);
        const F128 b1 = bind_half_32(a.from[k], elem_base + 64, r, lane, mul);
        a.to[k][out_base + lane] = b0;
        a.to[k][out_base + 32 + lane] = b1;
        pair_32(b0, b1, lane, low[k], high[k]);
      }
      value_pair(low, high, c_val, c_final, a.lt, a.lo_offset, a.hi_offset, a.lo_bits,
                 pair_base + pair_offset, sums, mul);
    }
    write_value_partials(sums, a.partials);
    return;
  }
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    F128 low[3], high[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const F128* from = a.from[k] + 4 * i;
      low[k] = bind(from[0], from[1], r, mul);
      high[k] = bind(from[2], from[3], r, mul);
      a.to[k][2 * i] = low[k];
      a.to[k][2 * i + 1] = high[k];
    }
    value_pair(low, high, c_val, c_final, a.lt, a.lo_offset, a.hi_offset, a.lo_bits, i, sums, mul);
  }
  write_value_partials(sums, a.partials);
}

// `[s0, s2, s3, s4, s1]` of `coefficient (G_A + c_val l G_B)`. The running `L` first
// takes the previous round's bit: `L = (1 + rho) y + (1 + rho + y) L`.
__global__ void value_message(ValueMessageArgs a, F128Mul mul) {
  F128 v[8];
  sum_partials<8>(a.partials, a.blocks, v);
  if (threadIdx.x != 0) return;
  F128 less = {0, 0};
  if (!a.reset) {
    const F128 y = a.point[a.coordinate - 1], r = *a.bound;
    const F128 below = mul(f128_add(one(), r), y);
    less = f128_add(below, mul(f128_add(f128_add(one(), r), y), *a.less));
  }
  *a.less = less;
  const F128 y = a.point[a.coordinate];
  const F128 l1 = f128_add(y, less), l0 = f128_add(l1, mul(y, less));
  const F128 c0 = mul(a.constants[0], l0), c1 = mul(a.constants[0], l1);
  const F128 s[5] = {
      f128_add(v[0], mul(c0, v[4])),
      f128_add(v[1], f128_add(mul(c0, v[5]), mul(c1, v[4]))),
      f128_add(v[2], f128_add(mul(c0, v[6]), mul(c1, v[5]))),
      f128_add(v[3], f128_add(mul(c0, v[7]), mul(c1, v[6]))),
      mul(c1, v[7]),
  };
  const F128 c = *a.coefficient;
  a.out[0] = mul(c, s[0]);
  a.out[1] = mul(c, s[2]);
  a.out[2] = mul(c, s[3]);
  a.out[3] = mul(c, s[4]);
  a.out[4] = mul(c, s[1]);
}

// Outputs `first..first + len` of `[rd_wa, store, inc]`: the last bank's pairs bound.
__global__ void value_terminal(ValueTerminalArgs a, F128Mul mul) {
  const uint32_t k = threadIdx.x;
  if (k < a.len && a.first + k < 3) {
    const F128* table = a.tables[a.first + k];
    a.out[k] = bind(table[0], table[1], *a.challenge, mul);
  }
}

constexpr uint32_t kPairedValueDecoded = 4;
constexpr uint32_t kPairedValueOpenings = 5;

struct PairedValueDecodeArgs {
  const uint32_t* operands;
  const uint64_t* inc;
  const F128* directory;
  const uint64_t* inc_hi;
  const F128* inc_map;
  const F128* constants;
  const F128* lt;
  F128* partials;
  F128* out[5];
  const F128* bound[3];
  uint64_t pairs;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t cycle;
  uint32_t bits;
  uint32_t blocks;
  uint32_t live_gf;
  uint32_t reserved;
};

struct PairedValueRoundArgs {
  const F128* from[5];
  F128* to[5];
  const F128* constants;
  const F128* lt;
  F128* partials;
  const F128* challenge;
  uint64_t pairs;
  uint64_t lo_offset;
  uint64_t hi_offset;
  uint32_t lo_bits;
  uint32_t blocks;
};

struct PairedValueTerminalArgs {
  const F128* tables[5];
  F128* packet;
  F128* out;
  const F128* challenge;
  uint32_t first;
  uint32_t len;
};

static_assert(sizeof(PairedValueDecodeArgs) == 176, "PairedValueDecodeArgs layout");
static_assert(sizeof(PairedValueRoundArgs) == 144, "PairedValueRoundArgs layout");
static_assert(sizeof(PairedValueTerminalArgs) == 72, "PairedValueTerminalArgs layout");

// Adds pair `i`'s cubic `Rd (1 + S) Inc + Rd_r IncHi` to `G_A` (`sums[0..4]`) and `G_B`,
// using the 8-product cubic identity and 3-product Karatsuba quadratic (skipped when `IncHi == 0`).
__device__ __forceinline__ void paired_value_pair(const F128 (&low)[5], const F128 (&high)[5],
                                                  F128 c_val, F128 c_final, const F128* lt,
                                                  uint64_t lo_offset, uint64_t hi_offset,
                                                  uint32_t lo_bits, uint64_t i,
                                                  F128Accumulator (&sums)[8], F128Mul mul) {
  const uint64_t lo = lo_offset + 2 * (i & ((uint64_t(1) << lo_bits) - 1));
  const uint64_t hi = hi_offset + 2 * (i >> lo_bits);
  const F128 a = f128_add(lt[hi], mul(lt[hi + 1], lt[lo]));
  const F128 b = mul(lt[hi + 1], lt[lo + 1]);
  const F128 wa = f128_add(mul(c_val, a), c_final);
  const F128 st0 = f128_add(one(), low[1]), st1 = f128_add(one(), high[1]);
  const F128 rd_slope = f128_add(low[0], high[0]);
  const F128 st_slope = f128_add(low[1], high[1]);
  const F128 u_slope = f128_add(low[2], high[2]);
  const F128 flat = mul(low[0], st0);
  const F128 steep = mul(rd_slope, st_slope);
  const F128 at1 = mul(high[0], st1);
  const F128 mixed = f128_add(f128_add(at1, flat), steep);
  F128 p0 = mul(flat, low[2]);
  const F128 p3 = mul(steep, u_slope);
  const F128 v1 = mul(at1, high[2]);
  F128 p1 = f128_add(mul(mixed, low[2]), mul(flat, u_slope));
  F128 p2 = f128_add(f128_add(f128_add(v1, p0), p3), p1);
  if ((low[4].lo | low[4].hi | high[4].lo | high[4].hi) != 0) {
    const F128 q0 = mul(low[3], low[4]);
    const F128 q2 = mul(f128_add(low[3], high[3]), f128_add(low[4], high[4]));
    const F128 q1 = f128_add(f128_add(mul(high[3], high[4]), q0), q2);
    p0 = f128_add(p0, q0);
    p1 = f128_add(p1, q1);
    p2 = f128_add(p2, q2);
  }
  const F128 p[4] = {p0, p1, p2, p3};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    sums[k].add(wa, p[k], mul.zero);
    sums[4 + k].add(b, p[k], mul.zero);
  }
}

template <uint32_t BITS>
__device__ __forceinline__ void paired_value_cycle(const PairedValueDecodeArgs& a,
                                                   const F128* weights,
                                                   const F128 (&inc_lut)[16][16], uint64_t j,
                                                   F128 (&v)[5]) {
  const uint32_t packed = a.operands[j];
  const uint32_t rd = reg<BITS>(packed, 2);
  v[0] = weights[rd];
  v[1] = {uint64_t(!writes(packed)), 0};
  v[2] = lift_nibble_lut(inc_lut, a.inc[j]);
  v[3] = weights[rd ^ 1u];
  v[4] = is_pair(packed) ? load_inc_hi(a.directory, a.inc_hi, inc_lut, j, a.live_gf) : F128{0, 0};
}

template <uint32_t BITS>
__device__ __forceinline__ void paired_value_pair2(const PairedValueDecodeArgs& a,
                                                   const F128* weights,
                                                   const F128 (&inc_lut)[16][16], uint64_t first,
                                                   F128 r0, F128 (&v)[5], F128Mul mul) {
  const uint32_t p0 = a.operands[first], p1 = a.operands[first + 1];
  const uint32_t rd0 = reg<BITS>(p0, 2), rd1 = reg<BITS>(p1, 2);
  v[0] = rd0 == rd1 ? weights[rd0] : bind(weights[rd0], weights[rd1], r0, mul);
  v[1] = bind_store_pair(!writes(p0), !writes(p1), r0);
  v[2] = bind_u64_pair(a.inc[first], a.inc[first + 1], r0, inc_lut, mul);
  v[3] = rd0 == rd1 ? weights[rd0 ^ 1u] : bind(weights[rd0 ^ 1u], weights[rd1 ^ 1u], r0, mul);
  const F128 h0 =
      is_pair(p0) ? load_inc_hi(a.directory, a.inc_hi, inc_lut, first, a.live_gf) : F128{0, 0};
  const F128 h1 = is_pair(p1) ? load_inc_hi(a.directory, a.inc_hi, inc_lut, first + 1, a.live_gf)
                              : F128{0, 0};
  v[4] = bind_if_diff(h0, h1, r0, mul);
}

template <uint32_t BITS>
__device__ __forceinline__ void paired_value_quad(const PairedValueDecodeArgs& a,
                                                  const F128* weights,
                                                  const F128 (&inc_lut)[16][16], uint64_t first,
                                                  F128 r0, F128 r1, F128 (&v)[5], F128Mul mul) {
  F128 x[5], y[5];
  paired_value_pair2<BITS>(a, weights, inc_lut, first, r0, x, mul);
  paired_value_pair2<BITS>(a, weights, inc_lut, first + 2, r0, y, mul);
#pragma unroll
  for (int k = 0; k < 5; ++k) v[k] = bind_if_diff(x[k], y[k], r1, mul);
}

template <uint32_t BITS>
__device__ __forceinline__ void paired_value_entry(const PairedValueDecodeArgs& a,
                                                   const F128* weights,
                                                   const F128 (&inc_lut)[16][16], uint64_t e,
                                                   F128 r0, F128 r1, F128 r2, F128 (&v)[5],
                                                   F128Mul mul) {
  const uint64_t first = e << a.cycle;
  if (a.cycle == 0) {
    paired_value_cycle<BITS>(a, weights, inc_lut, first, v);
  } else if (a.cycle == 1) {
    paired_value_pair2<BITS>(a, weights, inc_lut, first, r0, v, mul);
  } else if (a.cycle == 2) {
    paired_value_quad<BITS>(a, weights, inc_lut, first, r0, r1, v, mul);
  } else {
    F128 x[5], y[5];
    paired_value_quad<BITS>(a, weights, inc_lut, first, r0, r1, x, mul);
    paired_value_quad<BITS>(a, weights, inc_lut, first + 4, r0, r1, y, mul);
#pragma unroll
    for (int k = 0; k < 5; ++k) v[k] = bind_if_diff(x[k], y[k], r2, mul);
  }
}

template <uint32_t BITS>
__global__ void paired_value_decode(PairedValueDecodeArgs a, F128Mul mul) {
  __shared__ F128 weights[File<BITS>::REGISTERS];
  __shared__ F128 inc_lut[16][16];
  if (threadIdx.x < File<BITS>::REGISTERS) weights[threadIdx.x] = a.constants[2 + threadIdx.x];
  build_nibble_lut_map(a.inc_map, inc_lut);
  __syncthreads();
  const F128 c_val = a.constants[0], c_final = a.constants[1];
  const F128 r0 = a.cycle > 0 ? *a.bound[0] : F128{0, 0};
  const F128 r1 = a.cycle > 1 ? *a.bound[1] : F128{0, 0};
  const F128 r2 = a.cycle > 2 ? *a.bound[2] : F128{0, 0};
  F128Accumulator sums[8];
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    F128 low[5], high[5];
    paired_value_entry<BITS>(a, weights, inc_lut, 2 * i, r0, r1, r2, low, mul);
    paired_value_entry<BITS>(a, weights, inc_lut, 2 * i + 1, r0, r1, r2, high, mul);
    if (a.out[0] != nullptr) {
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        a.out[k][2 * i] = low[k];
        a.out[k][2 * i + 1] = high[k];
      }
    }
    paired_value_pair(low, high, c_val, c_final, a.lt, a.lo_offset, a.hi_offset, a.lo_bits, i,
                      sums, mul);
  }
  write_value_partials(sums, a.partials);
}

__global__ void paired_value_round(PairedValueRoundArgs a, F128Mul mul) {
  const F128 r = *a.challenge;
  const F128 c_val = a.constants[0], c_final = a.constants[1];
  F128Accumulator sums[8];
  if (a.pairs >= 32 && (a.pairs & 31) == 0) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1) ? 16u : 0u) + (lane >> 1);
    for (uint64_t pair_base = warp_id * 32; pair_base < a.pairs;
         pair_base += total_warps * 32) {
      const uint64_t elem_base = 4 * pair_base;
      const uint64_t out_base = 2 * pair_base;
      F128 low[5], high[5];
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const F128 b0 = bind_half_32(a.from[k], elem_base, r, lane, mul);
        const F128 b1 = bind_half_32(a.from[k], elem_base + 64, r, lane, mul);
        a.to[k][out_base + lane] = b0;
        a.to[k][out_base + 32 + lane] = b1;
        pair_32(b0, b1, lane, low[k], high[k]);
      }
      paired_value_pair(low, high, c_val, c_final, a.lt, a.lo_offset, a.hi_offset, a.lo_bits,
                        pair_base + pair_offset, sums, mul);
    }
    write_value_partials(sums, a.partials);
    return;
  }
  for (uint64_t i = global_thread(); i < a.pairs; i += grid_stride()) {
    F128 low[5], high[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const F128* from = a.from[k] + 4 * i;
      low[k] = bind(from[0], from[1], r, mul);
      high[k] = bind(from[2], from[3], r, mul);
      a.to[k][2 * i] = low[k];
      a.to[k][2 * i + 1] = high[k];
    }
    paired_value_pair(low, high, c_val, c_final, a.lt, a.lo_offset, a.hi_offset, a.lo_bits, i,
                      sums, mul);
  }
  write_value_partials(sums, a.partials);
}

// Outputs `first..first + len` of `[rd_wa, store, inc, rd_reflected, inc_hi]`.
// When `first == 0`, binds all five columns once into `packet` before copying `0..len`.
__global__ void paired_value_terminal(PairedValueTerminalArgs a, F128Mul mul) {
  const uint32_t k = threadIdx.x;
  if (a.first == 0) {
    if (k < kPairedValueOpenings) {
      const F128* table = a.tables[k];
      const F128 value = bind(table[0], table[1], *a.challenge, mul);
      a.packet[k] = value;
      if (k < a.len) a.out[k] = value;
    }
  } else if (k < a.len && a.first + k < kPairedValueOpenings) {
    a.out[k] = a.packet[a.first + k];
  }
}

}  // namespace bjg
