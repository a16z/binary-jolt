use super::{Endpoint, ONE, ZERO};
use jolt_field::F128;
use std::arch::aarch64::{
    uint64x2_t, vandq_u64, vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vmull_high_p64,
    vmull_p64, vreinterpretq_p128_u64, vreinterpretq_p64_u64, vreinterpretq_s64_u64,
    vreinterpretq_u64_p128, vreinterpretq_u64_s64, vshlq_n_u64, vshrq_n_s64, vzip1q_u64,
    vzip2q_u64,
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
    // SAFETY: module cfg guarantees NEON and AES.
    unsafe {
        let mask = vreinterpretq_u64_p128((1u128 << 64) | u128::from(MODULUS128));
        let signs = vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(v)));
        let carries = vandq_u64(vextq_u64::<1>(signs, signs), mask);
        veorq_u64(vshlq_n_u64::<1>(v), carries)
    }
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
    k_lo0: V,
    k_hi0: V,
    k0_0: u64,
    k1_0: u64,
    k_lo1: V,
    k_hi1: V,
    k0_1: u64,
    k1_1: u64,
}

impl ScalarPair {
    #[inline(always)]
    fn new(c0: F128, c1: F128) -> Self {
        let (k_lo0, k_hi0, k0_0, k1_0) = Self::prepare(c0);
        let (k_lo1, k_hi1, k0_1, k1_1) = Self::prepare(c1);
        Self {
            k_lo0,
            k_hi0,
            k0_0,
            k1_0,
            k_lo1,
            k_hi1,
            k0_1,
            k1_1,
        }
    }

    #[inline(always)]
    fn prepare(r: F128) -> (V, V, u64, u64) {
        // SAFETY: module cfg guarantees NEON and AES (PMULL).
        unsafe {
            let t = pack(r);
            let u = veorq_u64(low_to_high(t), tail(t));
            let k_lo = vzip1q_u64(t, u);
            let k_hi = vzip2q_u64(t, u);
            (
                k_lo,
                k_hi,
                vgetq_lane_u64::<0>(k_lo),
                vgetq_lane_u64::<0>(k_hi),
            )
        }
    }

    /// Computes `addend + c0 * x0 + c1 * x1` with one shared `tail` reduction.
    #[inline(always)]
    fn mul_add2(self, addend: V, x0: V, x1: V) -> V {
        // SAFETY: module cfg guarantees NEON and AES (PMULL).
        unsafe {
            let x0_lo = vgetq_lane_u64::<0>(x0);
            let p0 = vreinterpretq_u64_p128(vmull_p64(x0_lo, self.k0_0));
            let p1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(x0),
                vreinterpretq_p64_u64(self.k_lo0),
            ));
            let p2 = vreinterpretq_u64_p128(vmull_p64(x0_lo, self.k1_0));
            let p3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(x0),
                vreinterpretq_p64_u64(self.k_hi0),
            ));

            let x1_lo = vgetq_lane_u64::<0>(x1);
            let q0 = vreinterpretq_u64_p128(vmull_p64(x1_lo, self.k0_1));
            let q1 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(x1),
                vreinterpretq_p64_u64(self.k_lo1),
            ));
            let q2 = vreinterpretq_u64_p128(vmull_p64(x1_lo, self.k1_1));
            let q3 = vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(x1),
                vreinterpretq_p64_u64(self.k_hi1),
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
    let m3 = xor3(
        xor3(s8, s9, s10),
        xor3(s11, s12, s13),
        xor2(s14, s15),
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
}
