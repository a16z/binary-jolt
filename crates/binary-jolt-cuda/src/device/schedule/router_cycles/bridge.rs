use std::ops::Range;

/// Pair counts and exit-share ranges for a resident prefix gather.
pub trait ResidentPrefixProvider {
    /// Number of gather pairs this provider contributes to `router.slots`.
    fn pair_count(&self) -> usize;
    /// Disjoint exit share ranges into the provider's pair table.
    fn exit_share_ranges(&self) -> &[Range<usize>];
}
