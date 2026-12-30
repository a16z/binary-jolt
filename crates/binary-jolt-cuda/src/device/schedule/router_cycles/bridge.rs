//! Capacity checks for resident router slots prefixes.

use std::ops::Range;

use thiserror::Error;

/// Checked prefix bounds across the catalogue.
pub const PREFIX_CATALOGUE_PAIRS_BOUND: usize = 36_699;
pub const PREFIX_PARTIAL_VECTORS_BOUND: usize = 49_152;
pub const PARTIAL_CONTRIBUTION_BATCH: usize = 2048;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum BridgeError {
    #[error("prefix plan exceeds catalogue bound: {pairs} pairs (max {PREFIX_CATALOGUE_PAIRS_BOUND}), {partials} partials (max {PREFIX_PARTIAL_VECTORS_BOUND})")]
    PrefixCapacity { pairs: usize, partials: usize },
    #[error("invalid bridge buffer: {0}")]
    InvalidBuffer(&'static str),
}

/// Owner-set prefix pricing helpers.
pub struct PrefixOwnerPlan;

impl PrefixOwnerPlan {
    /// Nonshared rectangle layout rows per original word: `min(n, 2^u)` where
    /// `u = min(height_log, max(0, row_exp - width_log))`.
    pub fn nonshared_rectangle_rows(
        live_records: usize,
        row_exp: usize,
        width_log: usize,
        height_log: usize,
    ) -> usize {
        let u = height_log.min(row_exp.saturating_sub(width_log));
        if u >= usize::BITS as usize {
            live_records
        } else {
            live_records.min(1_usize << u)
        }
    }

    /// Shared dyadic layout rows per original word: `b * [n >= b] + (n mod b)`
    /// where `b = 2^max(0, row_exp - shared_width)`.
    pub fn shared_dyadic_rows(live_records: usize, row_exp: usize, shared_width: usize) -> usize {
        let shift = row_exp.saturating_sub(shared_width);
        if shift >= usize::BITS as usize {
            return live_records;
        }
        let b = 1_usize << shift;
        let full = if live_records >= b { b } else { 0 };
        full + (live_records % b)
    }

    /// Simultaneous partial vectors required for `weighted_visits` across `pairs`
    /// slots, bounded by `floor(Vw / 2048) + pairs`.
    pub fn partial_vectors(weighted_visits: usize, pairs: usize) -> usize {
        (weighted_visits / PARTIAL_CONTRIBUTION_BATCH).saturating_add(pairs)
    }

    /// Verifies that `(pairs, partials)` stays within the catalogue bounds.
    pub fn check_capacity(pairs: usize, weighted_visits: usize) -> Result<usize, BridgeError> {
        let partials = Self::partial_vectors(weighted_visits, pairs);
        if pairs > PREFIX_CATALOGUE_PAIRS_BOUND || partials > PREFIX_PARTIAL_VECTORS_BOUND {
            return Err(BridgeError::PrefixCapacity { pairs, partials });
        }
        Ok(partials)
    }
}

/// Interface-first seam for device-resident prefix providers (K2 / X3 / I3).
pub trait ResidentPrefixProvider {
    /// Number of gather pairs this provider contributes to `router.slots`.
    fn pair_count(&self) -> usize;
    /// Disjoint exit share ranges into the provider's pair table.
    fn exit_share_ranges(&self) -> &[Range<usize>];
    /// Total simultaneous partial vectors priced for this provider.
    fn priced_partials(&self) -> usize;
}

/// Validated resident prefix member implementing [`ResidentPrefixProvider`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentPrefixMember {
    pairs: usize,
    exit_shares: Vec<Range<usize>>,
    priced_partials: usize,
}

impl ResidentPrefixMember {
    /// Checks share bounds and catalogue capacity before admitting a prefix member.
    pub fn new(
        pairs: usize,
        exit_shares: Vec<Range<usize>>,
        weighted_visits: usize,
    ) -> Result<Self, BridgeError> {
        for range in &exit_shares {
            if range.start > range.end || range.end > pairs {
                return Err(BridgeError::InvalidBuffer(
                    "resident prefix exit share out of range",
                ));
            }
        }
        let priced_partials = PrefixOwnerPlan::check_capacity(pairs, weighted_visits)?;
        Ok(Self {
            pairs,
            exit_shares,
            priced_partials,
        })
    }
}

impl ResidentPrefixProvider for ResidentPrefixMember {
    fn pair_count(&self) -> usize {
        self.pairs
    }

    fn exit_share_ranges(&self) -> &[Range<usize>] {
        &self.exit_shares
    }

    fn priced_partials(&self) -> usize {
        self.priced_partials
    }
}
