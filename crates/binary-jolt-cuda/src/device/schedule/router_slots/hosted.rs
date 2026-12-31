use std::ffi::c_void;

use binary_jolt_prover::stages::hosted::device::{BridgeGatherSpec, DevicePrefixGatherSpec};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::slots::GATHER_DEGREES;
use jolt_field::{One, Zero, F128};

use super::super::outer::Slots;
use super::device_gather::{
    launch_device_gathers, plan_device_gather, DeviceGatherContext, PlannedDeviceGather,
};
use super::{ScheduleError, TableId, DEGREE, ROUTER_SLOTS};
use crate::device::{DeviceTable, ProofContext, Shape};

use super::super::bigint::MixedSlotMember;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrefixPlan {
    pub(super) members: usize,
    pub(super) rounds: usize,
    pub(super) shares: usize,
}

impl PrefixPlan {
    fn width(self) -> usize {
        1 << self.rounds
    }

    fn pair_stride(self) -> usize {
        2 + 2 * self.width()
    }

    fn ranges(self) -> usize {
        self.members * (1 + self.shares)
    }

    fn fields(self, pairs: usize) -> Result<usize, ScheduleError> {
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
}

#[derive(Debug)]
pub(super) struct GatherLayout {
    fields: TableId<F128>,
    receipt: TableId<F128>,
    pairs: u32,
    bytes: u64,
}

impl GatherLayout {
    pub(super) fn declare(
        shape: &mut Shape,
        plan: PrefixPlan,
        pairs: usize,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let fields = plan.fields(pairs)?;
        let pairs = u32::try_from(pairs).map_err(|_| refuse())?;
        let receipt_fields = DEGREE + 1 + plan.members;
        let bytes = fields
            .checked_add(receipt_fields)
            .and_then(|len| len.checked_mul(size_of::<F128>()))
            .ok_or_else(refuse)? as u64;
        Ok(Self {
            fields: shape.table::<F128>(fields, ROUTER_SLOTS..=ROUTER_SLOTS)?,
            receipt: shape.table::<F128>(receipt_fields, ROUTER_SLOTS..=ROUTER_SLOTS)?,
            pairs,
            bytes,
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Stages a prefix batch containing device-native gathers (and optional host
    /// gathers) directly into `self.fields`, accumulating device pair right-halves
    /// on the GPU with zero per-record host download.
    pub(super) fn stage_device_prefix(
        &self,
        ctx: &ProofContext,
        plan: PrefixPlan,
        members: &[MixedSlotMember<'_>],
        gather_ctx: Option<&DeviceGatherContext<'_>>,
    ) -> Result<ResidentPrefixTables, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if members.len() != plan.members {
            return Err(refuse());
        }
        let width = plan.width();
        let mut all_pairs: Vec<(usize, F128, [F128; 64], [F128; 64])> = Vec::new();
        let mut member_ranges: Vec<(usize, usize)> = Vec::with_capacity(members.len());
        let mut member_shares: Vec<Vec<(usize, usize)>> = Vec::with_capacity(members.len());
        let mut device_plans: Vec<(usize, &DevicePrefixGatherSpec<'_>, PlannedDeviceGather<'_>)> =
            Vec::new();
        let mut max_shares = 0_usize;
        for (member_idx, member) in members.iter().enumerate() {
            let start = all_pairs.len();
            match member {
                MixedSlotMember::ResidentBigint { .. } => return Err(refuse()),
                MixedSlotMember::HostGather(gather) => {
                    validate_gather(gather, plan.rounds)?;
                    if !gather.outputs.is_empty() || gather.exit_shares.len() > plan.shares {
                        return Err(refuse());
                    }
                    max_shares = max_shares.max(gather.exit_shares.len());
                    for (pair, &coeff) in gather.pairs.iter().zip(gather.coefficients) {
                        let left: [F128; 64] =
                            pair[0].as_slice().try_into().map_err(|_| refuse())?;
                        let right: [F128; 64] =
                            pair[1].as_slice().try_into().map_err(|_| refuse())?;
                        all_pairs.push((member_idx, coeff, left, right));
                    }
                    let end = all_pairs.len();
                    let shares = gather
                        .exit_shares
                        .iter()
                        .map(|r| (start + r.start, start + r.end))
                        .collect();
                    member_ranges.push((start, end));
                    member_shares.push(shares);
                }
                MixedSlotMember::DeviceGather(spec) => {
                    let planned = plan_device_gather(spec)?;
                    for &left in &planned.pairs {
                        all_pairs.push((member_idx, F128::one(), left, [F128::zero(); 64]));
                    }
                    let end = all_pairs.len();
                    member_ranges.push((start, end));
                    member_shares.push(Vec::new());
                    device_plans.push((start, spec, planned));
                }
            }
        }
        if max_shares != plan.shares || all_pairs.len() > self.pairs as usize {
            return Err(ScheduleError::Unsupported {
                op_index: 0,
                op: "device prefix gathers outside the declared prefix capacity",
            });
        }
        if width != 64 {
            return Err(refuse());
        }
        let total_fields = plan.fields(all_pairs.len())?;
        let pairs_u32 = u32::try_from(all_pairs.len()).map_err(|_| refuse())?;
        let encoded_range = |s: usize, e: usize| F128::from_raw((s as u128) | ((e as u128) << 64));
        let mut fields = Vec::with_capacity(total_fields);
        for (m, &(start, end)) in member_ranges.iter().enumerate() {
            fields.push(encoded_range(start, end));
            for share in 0..plan.shares {
                let (s, e) = member_shares[m]
                    .get(share)
                    .copied()
                    .unwrap_or((start, start));
                fields.push(encoded_range(s, e));
            }
        }
        for &(member_idx, coeff, left, right) in &all_pairs {
            fields.push(coeff);
            fields.push(F128::from_raw(member_idx as u128));
            fields.extend_from_slice(&left);
            fields.extend_from_slice(&right);
        }
        let fields_dev = ctx.reserve(self.fields, total_fields)?;
        ctx.write_host(&fields_dev, &fields)?;
        if !device_plans.is_empty() {
            launch_device_gathers(
                ctx,
                gather_ctx.ok_or_else(refuse)?,
                &fields_dev,
                plan.ranges(),
                plan.pair_stride(),
                &device_plans,
            )?;
        }
        ResidentPrefixTables::new(
            fields_dev,
            pairs_u32,
            plan.members,
            plan.shares,
            plan.rounds,
        )
    }

    pub(super) fn prepare_resident(
        &self,
        ctx: &ProofContext,
        plan: PrefixPlan,
        resident: &ResidentPrefixTables,
    ) -> Result<GatherTables, ScheduleError> {
        let expected = plan.fields(resident.pairs as usize)?;
        if !resident.fields.ctx.same_context(ctx)
            || resident.members != plan.members
            || resident.shares != plan.shares
            || resident.pairs > self.pairs
            || resident.fields.len() != expected
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(GatherTables {
            fields: resident.fields.clone(),
            receipt: ctx.reserve(self.receipt, DEGREE + 1 + plan.members)?,
            pairs: resident.pairs,
            plan,
        })
    }
}

pub(super) struct GatherTables {
    pub(super) fields: DeviceTable<F128>,
    pub(super) receipt: DeviceTable<F128>,
    pairs: u32,
    plan: PrefixPlan,
}

impl GatherTables {
    pub(super) fn output(&self) -> Result<Vec<F128>, ScheduleError> {
        let fields = self.receipt.to_host()?;
        Ok(fields.into_iter().skip(DEGREE + 1).collect())
    }

    pub(super) fn round<'a>(
        &'a self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        round: usize,
        challenge: *const c_void,
        coefficient: *const c_void,
    ) -> Result<GatherRound, Failure> {
        Ok(GatherRound {
            pairs: step
                .input(&self.fields)?
                .wrapping_byte_add(self.plan.ranges() * size_of::<F128>()),
            receipt: step.input(&self.receipt)?,
            coefficient,
            challenge,
            out: step.destination().0.cast_const(),
            count: self.pairs,
            width: self.plan.width() as u32,
            round: round as u32,
            last: u32::from(round + 1 == self.plan.rounds),
            members: self.plan.members as u32,
            shares: self.plan.shares as u32,
        })
    }

    pub(super) fn exit<'a>(
        &'a self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        first: usize,
        len: usize,
        bind: usize,
        coefficient: *const c_void,
    ) -> Result<GatherExit, Failure> {
        let ranges = step.input(&self.fields)?;
        Ok(GatherExit {
            pairs: ranges.wrapping_byte_add(self.plan.ranges() * size_of::<F128>()),
            ranges,
            receipt: step.input(&self.receipt)?,
            coefficient,
            challenge: step.draw(bind)?,
            out: step.destination().0.cast_const(),
            members: self.plan.members as u32,
            width: self.plan.width() as u32,
            shares: self.plan.shares as u32,
            first: first as u32,
            len: len as u32,
            pairs_count: self.pairs,
        })
    }
}

#[repr(C)]
pub(super) struct GatherRound {
    pairs: *const c_void,
    receipt: *const c_void,
    coefficient: *const c_void,
    challenge: *const c_void,
    out: *const c_void,
    count: u32,
    width: u32,
    round: u32,
    last: u32,
    members: u32,
    shares: u32,
}

#[repr(C)]
pub(super) struct GatherExit {
    pairs: *const c_void,
    ranges: *const c_void,
    receipt: *const c_void,
    coefficient: *const c_void,
    challenge: *const c_void,
    out: *const c_void,
    members: u32,
    width: u32,
    shares: u32,
    first: u32,
    len: u32,
    pairs_count: u32,
}

const _: () = assert!(size_of::<GatherRound>() == 5 * 8 + 6 * 4);
const _: () = assert!(size_of::<GatherExit>() == 6 * 8 + 6 * 4);
