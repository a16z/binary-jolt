//! Level geometries `(k, c, d)` of an opening.

use binary_jolt_verifier::whir::params::MAX_DOMAIN_VARIABLES;

/// One level's lanes `k`, message variables `c` and domain variables `d`.
pub type Shape = (u32, u32, u32);

/// The cap on the level-0 width `k_0` that the clear initial leaf sets. Private rows keep
/// it until the private leaf format, which supports `k_0 <= 8`, lands.
pub(crate) const LEAF_WIDTH_MAX: u32 = 5;

/// `k_0`: the largest `k <= min(LEAF_WIDTH_MAX, mu - 2)` with `2^(mu-k) + k < 2^(mu-k+r0)` (a Johnson
/// fold round needs `K + k < n`).
fn level0_lanes(mu: u32, r0: u32) -> u32 {
    let mut k = mu.saturating_sub(2).min(LEAF_WIDTH_MAX);
    while k > 0 && (1_u64 << (mu - k)) + u64::from(k) >= 1_u64 << (mu - k + r0) {
        k -= 1;
    }
    k
}

/// Level 0's `(k, c, d)`.
pub fn level0_layout(mu: u32, r0: u32) -> Shape {
    let k0 = level0_lanes(mu, r0);
    (k0, mu - k0, mu - k0 + r0)
}

/// The narrowest level-0 width of a clear trace-set row. Narrower roots save few bytes, and
/// their deeper tree and larger level-1 message cost more prove time.
pub(crate) const TRACE_LEVEL0_MIN_WIDTH: u32 = 4;

/// The level-0 shapes a clear row of a trace set may take: every width from
/// `min(TRACE_LEVEL0_MIN_WIDTH, k_wide)` to the widest `k_wide` of [`level0_layout`] whose domain
/// fits [`MAX_DOMAIN_VARIABLES`]. A narrower root keeps the widest root's Johnson bound `K + k < n`.
pub(crate) fn trace_level0_roots(mu: u32, r0: u32) -> impl Iterator<Item = Shape> {
    let (wide, ..) = level0_layout(mu, r0);
    (wide.min(TRACE_LEVEL0_MIN_WIDTH)..=wide)
        .map(move |k| (k, mu - k, mu - k + r0))
        .filter(|&(.., d)| d as usize <= MAX_DOMAIN_VARIABLES)
}

/// Successors satisfying the shrinking domain and codeword hypotheses.
pub(crate) fn successors(
    (k, c, d): Shape,
    reset_rate: Option<u32>,
    step: u32,
) -> impl Iterator<Item = Shape> {
    let lanes = if c <= 2 { 0 } else { (c - 2).min(8) };
    (2..=lanes).filter_map(move |kn| {
        let cn = c - kn;
        let dn = match reset_rate {
            Some(r1) => cn + r1,
            None => d.checked_sub(step)?,
        };
        (dn > cn && dn < d && dn + kn < d + k && (1_u64 << cn) + u64::from(kn) < 1_u64 << dn)
            .then_some((kn, cn, dn))
    })
}
