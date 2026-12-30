//! Check the hosted round evaluations against the openings before publication.

use super::*;
use binary_jolt_prover::stages::hosted::device::{LinkOutput, LinkSource, RankedLink};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::reads::ReadPlan;
use binary_jolt_verifier::points::{eq_index, lift};

pub(super) fn terminal<D: DigitWord>(
    kernels: &CpuKernels<'_, D>,
    layout: &Layout,
    native: &RouterCycleValues,
    member: &dyn HostedProver,
    terminal: &DeviceMemberTerminal,
    cells: &mut Option<[F128; 2]>,
) -> Result<(), ScheduleError> {
    let _span = tracing::info_span!("cuda.router_cycles.hosted_check").entered();
    let wire = terminal.output_claims.as_slice();
    let expected = match member.device_spec() {
        Some(HostedDeviceSpec::AttachedLink(spec)) => {
            let links = kernels
                .session()
                .device_cycle_links()
                .ok_or_else(shape_error)?;
            link(
                links.ranked(spec.group_key).ok_or_else(shape_error)?,
                wire,
                cells,
            )?
        }
        Some(
            HostedDeviceSpec::NativeCycles(spec)
            | HostedDeviceSpec::JoinedResidentBigintCycle(spec, _, _),
        ) => gather(kernels, layout, native, spec, wire)?,
        _ => return Err(shape_error()),
    };
    if expected != terminal.final_claim {
        return Err(shape_error());
    }
    Ok(())
}

fn link(
    group: &RankedLink,
    wire: &[F128],
    cells: &mut Option<[F128; 2]>,
) -> Result<F128, ScheduleError> {
    if group.outputs.len() != wire.len() {
        return Err(shape_error());
    }
    // Only the first straddle member sends the two shared cells.
    if group.straddle.is_some() && cells.is_none() {
        let &[code, address, _] = wire else {
            return Err(shape_error());
        };
        *cells = Some([code, address]);
    }
    let outputs = group.outputs.iter().copied().zip(wire.iter().copied());
    let mut sum = F128::zero();
    for term in &group.terms {
        let weight = outputs
            .clone()
            .find_map(|(slot, value)| match slot {
                LinkOutput::Weight(i) if i == term.weight => Some(value),
                _ => None,
            })
            .ok_or_else(shape_error)?;
        let value = match term.source {
            None => F128::one(),
            Some(LinkSource::Code) => cells.ok_or_else(shape_error)?[0],
            Some(LinkSource::Address) => cells.ok_or_else(shape_error)?[1],
            Some(source) => outputs
                .clone()
                .find_map(|(slot, value)| match slot {
                    LinkOutput::Source(id) if id == source => Some(value),
                    _ => None,
                })
                .ok_or_else(shape_error)?,
        };
        sum += term.coefficient * weight * value;
    }
    Ok(sum)
}

fn gather<D: DigitWord>(
    kernels: &CpuKernels<'_, D>,
    layout: &Layout,
    native: &RouterCycleValues,
    spec: NativeCyclesSpec<'_>,
    mut wire: &[F128],
) -> Result<F128, ScheduleError> {
    let terms = kernels
        .session()
        .device_cycle_terms()
        .ok_or_else(shape_error)?;
    let projections = kernels.session().device_cycle_projections();
    let groups = std::iter::once(&spec.first).chain(spec.joined.iter().map(|(_, g)| g));
    let ends = spec
        .joined
        .iter()
        .map(|(end, _)| *end)
        .chain([terms.read_order.len()]);
    let mut start = 0;
    let mut sum = F128::zero();
    for (i, (group, end)) in groups.zip(ends).enumerate() {
        let count = group.pushed_reads.len() + group.straddles.len();
        let weights = wire.split_off(..count).ok_or_else(shape_error)?;
        let len = end.checked_sub(start).ok_or_else(shape_error)?;
        let reads = wire.split_off(..len).ok_or_else(shape_error)?;
        let high = wire
            .split_off(..group.scalar_slots.len())
            .ok_or_else(shape_error)?;
        let _coverage = wire
            .split_off(..group.coverage.len())
            .ok_or_else(shape_error)?;
        start = end;

        // The wire carries unscaled weights, even for sources merged into one device column.
        if let Some(reg) = projections
            .as_ref()
            .and_then(|(regs, _)| regs.get(i))
            .copied()
            .flatten()
        {
            let plan = ReadPlan::new(reg.gathers.iter().map(|g| g.source), layout)
                .map_err(|_| shape_error())?;
            if plan.len() != reads.len() || reg.gathers.len() != count || reg.alphas.len() != count
            {
                return Err(shape_error());
            }
            for (j, ((g, alpha), weight)) in
                reg.gathers.iter().zip(reg.alphas).zip(weights).enumerate()
            {
                let columns = plan.of(j, reads).map_err(|_| shape_error())?;
                sum += *weight * *alpha * source(g.source, native, columns, terms.r_bit, high)?;
            }
        } else {
            if count != group.straddles.len() || !reads.is_empty() || !high.is_empty() {
                return Err(shape_error());
            }
            for (projection, weight) in group.straddles.iter().zip(weights) {
                sum += *weight
                    * projection.alpha
                    * source(projection.gather.source, native, &[], terms.r_bit, &[])?;
            }
        }
    }
    if !wire.is_empty() {
        return Err(shape_error());
    }
    Ok(sum)
}

fn source(
    id: SourceId,
    native: &RouterCycleValues,
    reads: &[F128],
    r_bit: &[F128],
    high: &[F128],
) -> Result<F128, ScheduleError> {
    let read = || reads.first().copied().ok_or_else(shape_error);
    Ok(match id {
        SourceId::Rs1Value => native.rs1_value,
        SourceId::Rs2Value => native.rs2_value,
        SourceId::RdPreValue => native.rd_pre_value,
        SourceId::Rs1Hi | SourceId::Rs2Hi | SourceId::RdPreHi => id
            .reflected(high.try_into().map_err(|_| shape_error())?)
            .ok_or_else(shape_error)?,
        SourceId::Branch => native.branch,
        SourceId::Advice => native.advice.ok_or_else(shape_error)?,
        SourceId::Imm => native.imm,
        SourceId::RamPre => native.ram_read_value,
        SourceId::RdOut => {
            native.rd_pre_value
                + reads
                    .first()
                    .copied()
                    .or(native.inc)
                    .ok_or_else(shape_error)?
        }
        SourceId::RamPost => native.ram_read_value + read()?,
        SourceId::ShouldBranch => native.should_branch,
        SourceId::JalrLowBit | SourceId::KeysDiffer => read()?,
        SourceId::Position(_) | SourceId::PositionOneHot(_) => {
            let one_hot = matches!(id, SourceId::PositionOneHot(_));
            let zero = if one_hot {
                eq_index(r_bit, 0).map_err(|_| shape_error())?
            } else {
                F128::zero()
            };
            let mut sum = zero;
            for (i, &indicator) in reads.iter().enumerate() {
                let weight = if one_hot {
                    eq_index(r_bit, i + 1)
                } else {
                    lift((i + 1) as u64, r_bit)
                };
                sum += indicator * (weight.map_err(|_| shape_error())? + zero);
            }
            sum
        }
        SourceId::GlobalTag | SourceId::BigintLane => return Err(shape_error()),
    })
}
