use std::ops::Range;

use binary_jolt_prover::stages::hosted::device::BridgeGatherSpec;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::slots::GATHER_DEGREES;
use jolt_field::F128;

use super::super::router_cycles::bridge::ResidentPrefixProvider;
use super::ScheduleError;
use crate::device::DeviceTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefixPlan {
    pub(crate) members: usize,
    pub(crate) rounds: usize,
    pub(crate) shares: usize,
}

impl PrefixPlan {
    #[cfg(feature = "cuda")]
    pub(crate) fn width(self) -> usize {
        1 << self.rounds
    }

    pub(crate) fn pair_stride(self) -> usize {
        2 + 2 * (1 << self.rounds)
    }

    pub(crate) fn ranges(self) -> usize {
        self.members * (1 + self.shares)
    }

    pub(crate) fn fields(self, pairs: usize) -> Result<usize, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if self.rounds >= usize::BITS as usize - 1 {
            return Err(refuse());
        }
        let ranges = self
            .shares
            .checked_add(1)
            .and_then(|width| self.members.checked_mul(width))
            .ok_or_else(refuse)?;
        pairs
            .checked_mul(self.pair_stride())
            .and_then(|fields| fields.checked_add(ranges))
            .ok_or_else(refuse)
    }
}

pub(crate) fn validate_gather(
    gather: &BridgeGatherSpec<'_>,
    rounds: usize,
) -> Result<(), ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    let width = 1usize
        .checked_shl(u32::try_from(rounds).map_err(|_| refuse())?)
        .filter(|_| rounds > 0)
        .ok_or_else(refuse)?;
    let pairs = gather.pairs.len();
    if gather.coefficients.len() != pairs
        || gather.outputs.iter().any(|slot| slot / 2 >= pairs)
        || gather
            .exit_shares
            .iter()
            .any(|range| range.start > range.end || range.end > pairs)
        || gather
            .pairs
            .iter()
            .flatten()
            .any(|table| table.len() != width)
    {
        return Err(refuse());
    }
    Ok(())
}

/// Device-resident prefix gather tables bound to a declared `router.slots` prefix layout.
#[derive(Debug)]
pub struct ResidentPrefixTables {
    fields: DeviceTable<F128>,
    pairs: u32,
    members: usize,
    shares: usize,
}

impl ResidentPrefixTables {
    pub(crate) fn gather_fields(
        members: usize,
        shares: usize,
        pairs: usize,
    ) -> Result<usize, ScheduleError> {
        PrefixPlan {
            members,
            shares,
            rounds: GATHER_DEGREES.len(),
        }
        .fields(pairs)
    }

    pub fn new(
        fields: DeviceTable<F128>,
        pairs: u32,
        members: usize,
        shares: usize,
        rounds: usize,
    ) -> Result<Self, ScheduleError> {
        let plan = PrefixPlan {
            members,
            rounds,
            shares,
        };
        let expected = plan.fields(pairs as usize)?;
        if members == 0 || rounds == 0 || fields.len() != expected {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(Self {
            fields,
            pairs,
            members,
            shares,
        })
    }

    pub fn members(&self) -> usize {
        self.members
    }

    pub fn shares(&self) -> usize {
        self.shares
    }

    pub fn pairs(&self) -> u32 {
        self.pairs
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn fields_table(&self) -> &DeviceTable<F128> {
        &self.fields
    }

    pub fn fields_len(&self) -> usize {
        self.fields.len()
    }
}

/// Validated member pair counts and disjoint exit-share ranges for a pre-built
/// device-resident prefix buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentGatherPlan {
    member_pairs: Vec<usize>,
    exit_shares: Vec<Vec<Range<usize>>>,
    total_pairs: usize,
    shares: usize,
}

impl ResidentGatherPlan {
    /// Validates per-member pair counts and share ranges before binding any
    /// device-resident gather table.
    pub fn new(
        member_pairs: Vec<usize>,
        exit_shares: Vec<Vec<Range<usize>>>,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if member_pairs.is_empty() || member_pairs.len() != exit_shares.len() {
            return Err(refuse());
        }
        let mut total_pairs = 0_usize;
        let mut shares = 0_usize;
        for (&count, member_shares) in member_pairs.iter().zip(&exit_shares) {
            total_pairs = total_pairs.checked_add(count).ok_or_else(refuse)?;
            shares = shares.max(member_shares.len());
            for range in member_shares {
                if range.start > range.end || range.end > count {
                    return Err(refuse());
                }
            }
        }
        Ok(Self {
            member_pairs,
            exit_shares,
            total_pairs,
            shares,
        })
    }

    /// Builds a validated resident gather plan from ordered prefix providers.
    pub fn from_providers(
        providers: &[&dyn ResidentPrefixProvider],
    ) -> Result<Self, ScheduleError> {
        let member_pairs = providers.iter().map(|p| p.pair_count()).collect();
        let exit_shares = providers
            .iter()
            .map(|p| p.exit_share_ranges().to_vec())
            .collect();
        Self::new(member_pairs, exit_shares)
    }

    pub fn total_pairs(&self) -> usize {
        self.total_pairs
    }

    pub fn member_count(&self) -> usize {
        self.member_pairs.len()
    }

    pub fn shares(&self) -> usize {
        self.shares
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn member_pairs(&self) -> &[usize] {
        &self.member_pairs
    }

    /// Encodes the validated range header (`plan.ranges()` fields) for staging
    /// at the front of the resident gather buffer.
    #[cfg(feature = "cuda")]
    pub(crate) fn encoded_ranges(&self, plan: PrefixPlan) -> Result<Vec<F128>, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if self.member_pairs.len() != plan.members || self.shares != plan.shares {
            return Err(refuse());
        }
        let encoded =
            |start: usize, end: usize| F128::from_raw((start as u128) | ((end as u128) << 64));
        let mut header = Vec::with_capacity(plan.ranges());
        let mut first = 0_usize;
        for (&count, member_shares) in self.member_pairs.iter().zip(&self.exit_shares) {
            let end = first.checked_add(count).ok_or_else(refuse)?;
            header.push(encoded(first, end));
            for share in 0..plan.shares {
                let range = member_shares
                    .get(share)
                    .map_or(first..first, |r| (first + r.start)..(first + r.end));
                header.push(encoded(range.start, range.end));
            }
            first = end;
        }
        Ok(header)
    }
}

/// Validates every encoded range and every pair's member ID in a gather buffer
/// before any device kernel indexes member ranges, receipts or pairs.
pub fn validate_resident_gather_fields(
    fields: &[F128],
    members: usize,
    rounds: usize,
    shares: usize,
    pairs: usize,
) -> Result<(), ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    if members == 0 || rounds == 0 || rounds >= usize::BITS as usize {
        return Err(refuse());
    }
    let plan = PrefixPlan {
        members,
        rounds,
        shares,
    };
    let expected = plan.fields(pairs)?;
    let ranges = plan.ranges();
    let stride = plan.pair_stride();
    if fields.len() < expected {
        return Err(refuse());
    }
    let mut expected_first = 0_u64;
    for member in 0..members {
        let base = member * (1 + shares);
        let total = fields[base].to_raw();
        let (m_start, m_end) = (total as u64, (total >> 64) as u64);
        if m_start != expected_first || m_start > m_end || m_end > pairs as u64 {
            return Err(refuse());
        }
        expected_first = m_end;
        for share in 1..=shares {
            let raw = fields[base + share].to_raw();
            let (s_start, s_end) = (raw as u64, (raw >> 64) as u64);
            if s_start > s_end || s_start < m_start || s_end > m_end {
                return Err(refuse());
            }
        }
        for pair in m_start as usize..m_end as usize {
            let raw = fields[ranges + pair * stride + 1].to_raw();
            let (member_id, hi) = (raw as u64, (raw >> 64) as u64);
            if hi != 0 || member_id != member as u64 {
                return Err(refuse());
            }
        }
    }
    if expected_first != pairs as u64 {
        return Err(refuse());
    }
    Ok(())
}
