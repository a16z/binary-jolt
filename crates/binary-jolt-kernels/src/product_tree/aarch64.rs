use super::{Endpoint, ONE, ZERO};
use jolt_field::F128;
use std::arch::aarch64::{
    uint64x2_t, vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vmull_high_p64, vmull_p64,
    vreinterpretq_p128_u64, vreinterpretq_p64_u64, vreinterpretq_u64_p128, vshlq_n_u64,
    vshrq_n_u64, vzip1q_u64, vzip2q_u64,
};

type V = uint64x2_t;

const MODULUS128: u64 = 0x87;

#[inline(always)]
fn pack(a: F128) -> V {
    // SAFETY: module cfg guarantees NEON and AES (PMULL).
    unsafe { vreinterpretq_u64_p128(a.to_raw()) }
}

#[inline(always)]
fn unpack(v: V) -> F128 {
    // SAFETY: module cfg guarantees NEON and AES (PMULL).
    unsafe { F128::from_raw(vreinterpretq_p128_u64(v)) }
}

#[inline(always)]
fn zero_v() -> V {
    // SAFETY: NEON is baseline on AArch64.
    unsafe { vdupq_n_u64(0) }
}

#[inline(always)]
fn xor2(a: V, b: V) -> V {
    // SAFETY: NEON is baseline on AArch64.
    unsafe { veorq_u64(a, b) }
}

#[inline(always)]
fn xor3(a: V, b: V, c: V) -> V {
    #[cfg(target_feature = "sha3")]
    // SAFETY: `target_feature = "sha3"` enables `veor3q_u64`.
    unsafe {
        std::arch::aarch64::veor3q_u64(a, b, c)
    }
    #[cfg(not(target_feature = "sha3"))]
    {
        xor2(xor2(a, b), c)
    }
}

#[inline(always)]
fn double_v(v: V) -> V {
    pack(crate::simd::double(unpack(v)))
}

#[inline(always)]
fn mul_x2_v(v: V) -> V {
    // SAFETY: module cfg guarantees NEON and AES (PMULL).
    unsafe {
        let top2 = vshrq_n_u64::<62>(v);
        let shl2 = vshlq_n_u64::<2>(v);
        let carry_hi = vextq_u64::<1>(zero_v(), top2);
        let mod_v = vdupq_n_u64(MODULUS128);
        let red_lo = vreinterpretq_u64_p128(vmull_high_p64(
            vreinterpretq_p64_u64(top2),
            vreinterpretq_p64_u64(mod_v),
        ));
        xor3(shl2, carry_hi, red_lo)
    }
}

/// Precomputed `F128` scalar hoisted across a dense or sparse bind round.
#[derive(Clone, Copy)]
pub(super) struct Scalar {
    lo: V,
    hi: V,
}

impl Scalar {
    #[inline(always)]
    pub(super) fn new(r: F128) -> Self {
        let (lo, hi) = ScalarPair::prepare(r);
        Self { lo, hi }
    }

    #[inline(always)]
    fn mul(self, rhs: V) -> V {
        // SAFETY: module cfg guarantees NEON and AES (PMULL).
        unsafe {
            let r_lo = vgetq_lane_u64::<0>(rhs);
            let p0 = vreinterpretq_u64_p128(vmull_p64(r_lo, vgetq_lane_u64::<0>(self.lo)));
            let p1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(rhs),
                vreinterpretq_p64_u64(self.lo),
            ));
            let p2 = vreinterpretq_u64_p128(vmull_p64(r_lo, vgetq_lane_u64::<0>(self.hi)));
            let p3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(rhs),
                vreinterpretq_p64_u64(self.hi),
            ));
            let low = veorq_u64(p0, p1);
            let mid = veorq_u64(p2, p3);
            xor3(low, low_to_high(mid), tail(mid))
        }
    }

    #[inline(always)]
    fn mul_add(self, addend: V, rhs: V) -> V {
        // SAFETY: module cfg guarantees NEON and AES (PMULL).
        unsafe {
            let r_lo = vgetq_lane_u64::<0>(rhs);
            let p0 = vreinterpretq_u64_p128(vmull_p64(r_lo, vgetq_lane_u64::<0>(self.lo)));
            let p1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(rhs),
                vreinterpretq_p64_u64(self.lo),
            ));
            let p2 = vreinterpretq_u64_p128(vmull_p64(r_lo, vgetq_lane_u64::<0>(self.hi)));
            let p3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(rhs),
                vreinterpretq_p64_u64(self.hi),
            ));
            let low = xor3(addend, p0, p1);
            let mid = veorq_u64(p2, p3);
            xor3(low, low_to_high(mid), tail(mid))
        }
    }

    #[inline(always)]
    pub(super) fn bind_row<const A: usize>(self, low: [F128; A], high: [F128; A]) -> [F128; A] {
        std::array::from_fn(|i| {
            let l = pack(low[i]);
            unpack(self.mul_add(l, xor2(l, pack(high[i]))))
        })
    }
}

#[inline(always)]
fn quadratic_from_evals(p00: V, p11: V, p2: V, endpoint: Endpoint) -> [F128; 4] {
    let p1 = xor3(p00, p11, p2);
    let delta = xor2(p00, p11);
    let at = match endpoint {
        Endpoint::Zero => p00,
        Endpoint::One => p11,
    };
    let two = xor3(p00, double_v(p1), mul_x2_v(p2));
    [
        unpack(at),
        unpack(p2),
        unpack(two),
        unpack(xor2(two, delta)),
    ]
}

#[inline(always)]
pub(super) fn quadratic_nodes([a, b, c]: [F128; 3], endpoint: Endpoint) -> [F128; 4] {
    let av = pack(a);
    let bv = pack(b);
    let cv = pack(c);
    let delta = xor2(bv, cv);
    let at = match endpoint {
        Endpoint::Zero => av,
        Endpoint::One => xor2(av, delta),
    };
    let two = xor3(av, double_v(bv), mul_x2_v(cv));
    [unpack(at), c, unpack(two), unpack(xor2(two, delta))]
}

#[inline(always)]
pub(super) fn pair_evals_endpoints(
    low: [F128; 2],
    high: [F128; 2],
    endpoint: Endpoint,
) -> [F128; 4] {
    let p00 = pack(low[0] * low[1]);
    let p11 = pack(high[0] * high[1]);
    let p2 = pack((low[0] + high[0]) * (low[1] + high[1]));
    quadratic_from_evals(p00, p11, p2, endpoint)
}

/// Factors `weight` into `(low[0], high[0])` so the caller can accumulate
/// `w_left[i] * right[i]` directly into `Sums` without an intermediate `mul_four`.
#[inline(always)]
pub(super) fn weighted_pair_evals_endpoints(
    weight: F128,
    low: [F128; 4],
    high: [F128; 4],
    endpoint: Endpoint,
) -> [[F128; 4]; 2] {
    let ws = Scalar::new(weight);
    let wl0 = unpack(ws.mul(pack(low[0])));
    let wh0 = unpack(ws.mul(pack(high[0])));
    let w_left = pair_evals_endpoints([wl0, low[1]], [wh0, high[1]], endpoint);
    let right = pair_evals_endpoints([low[2], low[3]], [high[2], high[3]], endpoint);
    [w_left, right]
}

#[inline(always)]
fn evals_from_lut_basis(p00: V, p11: V, middle: V, endpoint: Endpoint) -> [F128; 4] {
    let p2 = xor3(p00, middle, p11);
    let delta = xor2(p00, p11);
    let at = match endpoint {
        Endpoint::Zero => p00,
        Endpoint::One => p11,
    };
    let two = xor3(p00, double_v(middle), mul_x2_v(p2));
    [
        unpack(at),
        unpack(p2),
        unpack(two),
        unpack(xor2(two, delta)),
    ]
}

#[inline(always)]
fn lut_pair_nodes(
    lut: &[F128; 256],
    bits: usize,
    a: usize,
    b: usize,
    endpoint: Endpoint,
) -> [F128; 4] {
    let mask = (1 << bits) - 1;
    let low = (a & mask) << bits;
    let high = a & (mask << bits);
    let p00 = pack(lut[low | (b & mask)]);
    let p11 = pack(lut[high | (b >> bits)]);
    let middle = xor2(pack(lut[low | (b >> bits)]), pack(lut[high | (b & mask)]));
    evals_from_lut_basis(p00, p11, middle, endpoint)
}

/// Factors `weight` into the 3-element left LUT basis `(p00, p11, middle)`
/// so the caller accumulates `w_left[i] * right[i]` directly into `Sums`.
#[inline(always)]
pub(super) fn weighted_lut_nodes(
    weight: F128,
    left: &[F128; 256],
    right: &[F128; 256],
    bits: usize,
    [a, b, c, d]: [usize; 4],
    endpoint: Endpoint,
) -> [[F128; 4]; 2] {
    let mask = (1 << bits) - 1;
    let lo = (a & mask) << bits;
    let hi = a & (mask << bits);
    let p00 = pack(left[lo | (b & mask)]);
    let p11 = pack(left[hi | (b >> bits)]);
    let middle = xor2(pack(left[lo | (b >> bits)]), pack(left[hi | (b & mask)]));
    let ws = Scalar::new(weight);
    let w_left = evals_from_lut_basis(ws.mul(p00), ws.mul(p11), ws.mul(middle), endpoint);
    let right = lut_pair_nodes(right, bits, c, d, endpoint);
    [w_left, right]
}

#[inline(always)]
fn tail(v: V) -> V {
    // SAFETY: module cfg guarantees NEON and AES (PMULL).
    unsafe {
        let mod_v = vdupq_n_u64(MODULUS128);
        vreinterpretq_u64_p128(vmull_high_p64(
            vreinterpretq_p64_u64(v),
            vreinterpretq_p64_u64(mod_v),
        ))
    }
}

#[inline(always)]
fn low_to_high(v: V) -> V {
    // SAFETY: NEON is baseline on AArch64.
    unsafe { vextq_u64::<1>(zero_v(), v) }
}

#[derive(Clone, Copy)]
struct ScalarPair {
    lo0: V,
    hi0: V,
    lo1: V,
    hi1: V,
}

impl ScalarPair {
    #[inline(always)]
    fn new(c0: F128, c1: F128) -> Self {
        let (lo0, hi0) = Self::prepare(c0);
        let (lo1, hi1) = Self::prepare(c1);
        Self { lo0, hi0, lo1, hi1 }
    }

    #[inline(always)]
    fn prepare(r: F128) -> (V, V) {
        // SAFETY: module cfg guarantees NEON and AES (PMULL).
        unsafe {
            let t = pack(r);
            let u = veorq_u64(low_to_high(t), tail(t));
            (vzip1q_u64(t, u), vzip2q_u64(t, u))
        }
    }

    /// Computes `addend + c0 * x0 + c1 * x1` with one shared `tail` reduction.
    #[inline(always)]
    fn mul_add2(self, addend: V, x0: V, x1: V) -> V {
        // SAFETY: module cfg guarantees NEON and AES (PMULL).
        unsafe {
            let x0_lo = vgetq_lane_u64::<0>(x0);
            let p0 = vreinterpretq_u64_p128(vmull_p64(x0_lo, vgetq_lane_u64::<0>(self.lo0)));
            let p1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(x0),
                vreinterpretq_p64_u64(self.lo0),
            ));
            let p2 = vreinterpretq_u64_p128(vmull_p64(x0_lo, vgetq_lane_u64::<0>(self.hi0)));
            let p3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(x0),
                vreinterpretq_p64_u64(self.hi0),
            ));

            let x1_lo = vgetq_lane_u64::<0>(x1);
            let q0 = vreinterpretq_u64_p128(vmull_p64(x1_lo, vgetq_lane_u64::<0>(self.lo1)));
            let q1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(x1),
                vreinterpretq_p64_u64(self.lo1),
            ));
            let q2 = vreinterpretq_u64_p128(vmull_p64(x1_lo, vgetq_lane_u64::<0>(self.hi1)));
            let q3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(x1),
                vreinterpretq_p64_u64(self.hi1),
            ));

            let low = xor3(xor3(addend, p0, p1), q0, q1);
            let mid = xor3(veorq_u64(p2, p3), q2, q3);
            xor3(low, low_to_high(mid), tail(mid))
        }
    }
}

#[derive(Clone, Copy)]
enum EvalKind {
    Endpoint(Endpoint),
    Leading,
    Two,
    Three,
}

#[inline(always)]
fn nibble_sums(s: &[F128; 16]) -> (V, V, V, V, V) {
    let s0 = pack(s[0]);
    let s1 = pack(s[1]);
    let s2 = pack(s[2]);
    let s3 = pack(s[3]);
    let s4 = pack(s[4]);
    let s5 = pack(s[5]);
    let s6 = pack(s[6]);
    let s7 = pack(s[7]);
    let s8 = pack(s[8]);
    let s9 = pack(s[9]);
    let s10 = pack(s[10]);
    let s11 = pack(s[11]);
    let s12 = pack(s[12]);
    let s13 = pack(s[13]);
    let s14 = pack(s[14]);
    let s15 = pack(s[15]);

    let t0 = xor2(s0, s8);
    let t1 = xor2(s1, s9);
    let t2 = xor2(s2, s10);
    let t3 = xor2(s3, s11);
    let t4 = xor2(s4, s12);
    let t5 = xor2(s5, s13);
    let t6 = xor2(s6, s14);
    let t7 = xor2(s7, s15);
    let m3 = xor3(xor3(s8, s9, s10), xor3(s11, s12, s13), xor2(s14, s15));

    let u0 = xor2(t0, t4);
    let u1 = xor2(t1, t5);
    let u2 = xor2(t2, t6);
    let u3 = xor2(t3, t7);
    let m2 = xor2(xor2(t4, t5), xor2(t6, t7));

    let m_all = xor2(xor2(u0, u1), xor2(u2, u3));
    let m1 = xor2(u2, u3);
    let m0 = xor2(u1, u3);
    (m_all, m0, m1, m2, m3)
}

#[inline(always)]
fn nibble_sums_v(s: &[V; 16]) -> (V, V, V, V, V) {
    let t0 = xor2(s[0], s[8]);
    let t1 = xor2(s[1], s[9]);
    let t2 = xor2(s[2], s[10]);
    let t3 = xor2(s[3], s[11]);
    let t4 = xor2(s[4], s[12]);
    let t5 = xor2(s[5], s[13]);
    let t6 = xor2(s[6], s[14]);
    let t7 = xor2(s[7], s[15]);
    let m3 = xor3(
        xor3(s[8], s[9], s[10]),
        xor3(s[11], s[12], s[13]),
        xor2(s[14], s[15]),
    );

    let u0 = xor2(t0, t4);
    let u1 = xor2(t1, t5);
    let u2 = xor2(t2, t6);
    let u3 = xor2(t3, t7);
    let m2 = xor2(xor2(t4, t5), xor2(t6, t7));

    let m_all = xor2(xor2(u0, u1), xor2(u2, u3));
    let m1 = xor2(u2, u3);
    let m0 = xor2(u1, u3);
    (m_all, m0, m1, m2, m3)
}

#[inline(always)]
fn contract_nibble(sums: (V, V, V, V, V), sc: ScalarPair, kind: EvalKind) -> V {
    let (m_all, m0, m1, m2, m3) = sums;
    match kind {
        EvalKind::Endpoint(Endpoint::Zero) => sc.mul_add2(m_all, m0, m1),
        EvalKind::Endpoint(Endpoint::One) => sc.mul_add2(m_all, m2, m3),
        EvalKind::Leading => sc.mul_add2(zero_v(), xor2(m0, m2), xor2(m1, m3)),
        EvalKind::Two => sc.mul_add2(
            m_all,
            xor2(m0, double_v(xor2(m0, m2))),
            xor2(m1, double_v(xor2(m1, m3))),
        ),
        EvalKind::Three => sc.mul_add2(
            m_all,
            xor2(m2, double_v(xor2(m0, m2))),
            xor2(m3, double_v(xor2(m1, m3))),
        ),
    }
}

/// Contracts the 65,536-entry joint pattern table of round 1 over leaf
/// children at arity four by factoring each row's affine 4-bit evaluation.
///
/// Key layout matches `PatternRounds::visit_bytes::<2>`:
/// `key = (b << 12) | (a << 8) | (d << 4) | c` for rows `(0, 1, 2, 3)`.
pub(super) fn contract_half_joint(
    joint: &[F128],
    tables: &[F128],
    endpoint: Endpoint,
) -> [F128; 4] {
    debug_assert_eq!(joint.len(), 1 << 16);
    debug_assert_eq!(tables.len(), 16);
    debug_assert_eq!(tables[0], ONE);
    debug_assert_eq!(tables[4], ONE);
    debug_assert_eq!(tables[8], ONE);
    debug_assert_eq!(tables[12], ONE);

    let sc0 = ScalarPair::new(tables[1] + ONE, tables[2] + ONE);
    let sc1 = ScalarPair::new(tables[5] + ONE, tables[6] + ONE);
    let sc2 = ScalarPair::new(tables[9] + ONE, tables[10] + ONE);
    let sc3 = ScalarPair::new(tables[13] + ONE, tables[14] + ONE);

    let zero = zero_v();
    let mut lo_evals = [[ZERO; 256]; 4];
    let ep_one = matches!(endpoint, Endpoint::One);

    for (lo, lo_block) in joint.as_chunks::<256>().0.iter().enumerate() {
        let mut t_ep = [zero; 16];
        let mut t_inf = [zero; 16];
        let mut t_2 = [zero; 16];
        let mut t_3 = [zero; 16];
        for (d, slice) in lo_block.as_chunks::<16>().0.iter().enumerate() {
            let (m_all, m0, m1, m2, m3) = nibble_sums(slice);
            let v0 = sc2.mul_add2(m_all, m0, m1);
            let v_inf = sc2.mul_add2(zero, xor2(m0, m2), xor2(m1, m3));
            let v2 = xor2(v0, double_v(v_inf));
            t_ep[d] = if ep_one { xor2(v0, v_inf) } else { v0 };
            t_inf[d] = v_inf;
            t_2[d] = v2;
            t_3[d] = xor2(v2, v_inf);
        }
        lo_evals[0][lo] = unpack(contract_nibble(
            nibble_sums_v(&t_ep),
            sc3,
            EvalKind::Endpoint(endpoint),
        ));
        lo_evals[1][lo] = unpack(contract_nibble(
            nibble_sums_v(&t_inf),
            sc3,
            EvalKind::Leading,
        ));
        lo_evals[2][lo] = unpack(contract_nibble(nibble_sums_v(&t_2), sc3, EvalKind::Two));
        lo_evals[3][lo] = unpack(contract_nibble(nibble_sums_v(&t_3), sc3, EvalKind::Three));
    }

    let kinds = [
        EvalKind::Endpoint(endpoint),
        EvalKind::Leading,
        EvalKind::Two,
        EvalKind::Three,
    ];
    let mut out = [ZERO; 4];
    for (e, &kind) in kinds.iter().enumerate() {
        let mut b_evals = [zero; 16];
        for (b, slice) in lo_evals[e].as_chunks::<16>().0.iter().enumerate() {
            b_evals[b] = contract_nibble(nibble_sums(slice), sc0, kind);
        }
        out[e] = unpack(contract_nibble(nibble_sums_v(&b_evals), sc1, kind));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::product_tree::{mul_four, pair_evals};

    // keep: (c) Factored nibble contraction of round-1 joint buckets matches direct pair_evals sum.
    #[test]
    fn contract_half_joint_matches_pair_evals_reference() {
        let mut seed = 0x517c_c1b7_2722_0a95_9e37_79b9_7f4a_7c15_u128;
        let mut next = || {
            seed ^= seed << 23;
            seed ^= seed >> 17;
            seed ^= seed << 26;
            F128::from_raw(seed)
        };
        let rho = next();
        let bases = [next(), next(), next(), next()];
        let mut tables = [ZERO; 16];
        for (h, &base) in bases.iter().enumerate() {
            tables[4 * h] = ONE;
            tables[4 * h + 1] = base + rho * (base + ONE);
            tables[4 * h + 2] = ONE + rho * (base + ONE);
            tables[4 * h + 3] = base;
        }
        let mut joint = vec![ZERO; 1 << 16];
        for i in 0usize..2048 {
            let key = (next().to_raw() as usize) & 0xffff;
            joint[key] += if i.is_multiple_of(4) { ZERO } else { next() };
        }
        for endpoint in [Endpoint::Zero, Endpoint::One] {
            let half = |t: &[F128], pattern: usize| {
                let (first, second) = t.split_at(4);
                let values = [first[pattern & 3], second[(pattern >> 4) & 3]];
                let slopes = [
                    values[0] + first[(pattern >> 2) & 3],
                    values[1] + second[pattern >> 6],
                ];
                pair_evals(values, slopes, endpoint)
            };
            let (low, high) = tables.split_at(8);
            let mut expected = [ZERO; 4];
            for (key, &weight) in joint.iter().enumerate() {
                if weight == ZERO {
                    continue;
                }
                let prod = mul_four(half(low, key >> 8), half(high, key & 0xff));
                for e in 0..4 {
                    expected[e] += prod[e] * weight;
                }
            }
            assert_eq!(contract_half_joint(&joint, &tables, endpoint), expected);
        }
    }

    // keep: (c) NEON quadratic_nodes, weighted pair/LUT kernels and hoisted Scalar match portable formulas.
    #[test]
    fn neon_evals_and_hoisted_scalar_match_portable() {
        let mut seed = 0x243f_6a88_85a3_08d3_1319_8a2e_0370_7344_u128;
        let mut next = || {
            seed ^= seed << 23;
            seed ^= seed >> 17;
            seed ^= seed << 26;
            F128::from_raw(seed)
        };
        let r = next();
        let scalar = Scalar::new(r);
        for _ in 0..64 {
            let weight = next();
            let low: [F128; 4] = std::array::from_fn(|_| next());
            let high: [F128; 4] = std::array::from_fn(|_| next());
            let expected_bind: [F128; 4] = std::array::from_fn(|i| low[i] + r * (low[i] + high[i]));
            assert_eq!(scalar.bind_row(low, high), expected_bind);

            let [a, b, c] = [low[0], low[1], low[2]];
            for ep in [Endpoint::Zero, Endpoint::One] {
                let delta = b + c;
                let at = match ep {
                    Endpoint::Zero => a,
                    Endpoint::One => a + delta,
                };
                let two = a + (b + c.mul_x()).mul_x();
                assert_eq!(quadratic_nodes([a, b, c], ep), [at, c, two, two + delta]);

                let slopes: [F128; 4] = std::array::from_fn(|i| low[i] + high[i]);
                let left = pair_evals([low[0], low[1]], [slopes[0], slopes[1]], ep);
                let right = pair_evals([low[2], low[3]], [slopes[2], slopes[3]], ep);
                let expected = mul_four(left, right).map(|v| weight * v);
                let [wl, wr] = weighted_pair_evals_endpoints(weight, low, high, ep);
                assert_eq!(mul_four(wl, wr), expected);
            }
        }
        let mut lut_l = [ZERO; 256];
        let mut lut_r = [ZERO; 256];
        for i in 0..256 {
            lut_l[i] = next();
            lut_r[i] = next();
        }
        for ep in [Endpoint::Zero, Endpoint::One] {
            for [a, b, c, d] in [
                [0, 0, 0, 0],
                [0x3a, 0xf1, 0x84, 0x0c],
                [0xff, 0xaa, 0x55, 0x77],
            ] {
                let weight = next();
                let ref_pair = |lut: &[F128; 256], x: usize, y: usize| {
                    let lo = (x & 15) << 4;
                    let hi = x & 0xf0;
                    let p00 = lut[lo | (y & 15)];
                    let p11 = lut[hi | (y >> 4)];
                    let mid = lut[lo | (y >> 4)] + lut[hi | (y & 15)];
                    let p2 = p00 + mid + p11;
                    let delta = mid + p2;
                    let at = match ep {
                        Endpoint::Zero => p00,
                        Endpoint::One => p00 + delta,
                    };
                    let two = p00 + (mid + p2.mul_x()).mul_x();
                    [at, p2, two, two + delta]
                };
                let expected =
                    mul_four(ref_pair(&lut_l, a, b), ref_pair(&lut_r, c, d)).map(|v| weight * v);
                let [wl, wr] = weighted_lut_nodes(weight, &lut_l, &lut_r, 4, [a, b, c, d], ep);
                assert_eq!(mul_four(wl, wr), expected);
            }
        }
    }
}
