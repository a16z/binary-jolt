//! Check the hosted round evaluations against the openings before publication.

use super::*;
use binary_jolt_prover::stages::hosted::device::{LinkOutput, LinkSource, RankedLink};
use binary_jolt_verifier::bitz::bridge::reads::ReadPlan;
use binary_jolt_verifier::claims::router_cycle::ports::{link_pairs, PortRegister};
use binary_jolt_verifier::ClearDomain;

#[derive(Default)]
pub(super) struct LinkCells {
    straddle: Option<[F128; 2]>,
    increment: Option<F128>,
}

pub(super) fn terminal<D: DigitWord>(
    kernels: &CpuKernels<'_, D>,
    layout: &Layout,
    native: &RouterCycleValues,
    member: &dyn HostedProver,
    terminal: &DeviceMemberTerminal,
    cells: &mut LinkCells,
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
                native,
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
    native: &RouterCycleValues,
    cells: &mut LinkCells,
) -> Result<F128, ScheduleError> {
    if group.outputs.len() != wire.len() {
        return Err(shape_error());
    }
    // Only the first straddle member sends the two shared cells.
    let weights = if group.straddle.is_some() {
        let (weight, shared) = wire.split_last().ok_or_else(shape_error)?;
        match (cells.straddle, shared) {
            (None, &[code, address]) => cells.straddle = Some([code, address]),
            (Some(_), []) => {}
            _ => return Err(shape_error()),
        }
        std::slice::from_ref(weight)
    } else {
        // Only the first flag sends Inc when there is no native owner.
        if native.inc.is_none() && cells.increment.is_none() {
            let slot = group
                .outputs
                .iter()
                .position(|output| matches!(output, LinkOutput::Source(LinkSource::Inc)))
                .ok_or_else(shape_error)?;
            cells.increment = wire.get(slot).copied();
        }
        wire.get(..group.flavours).ok_or_else(shape_error)?
    };
    let read = |source| match source {
        LinkSource::Code => cells.straddle.map(|[code, _]| code),
        LinkSource::Address => cells.straddle.map(|[_, address]| address),
        LinkSource::Inc => native.inc.or(cells.increment),
        LinkSource::Register(PortRegister::Rs1) => Some(native.rs1_value),
        LinkSource::Register(PortRegister::Rs2) => Some(native.rs2_value),
        LinkSource::Register(PortRegister::RdPre) => Some(native.rd_pre_value),
        LinkSource::Advice => native.advice,
        LinkSource::Imm => Some(native.imm),
    };
    let pairs = link_pairs(&ClearDomain, &group.terms, weights, read).map_err(|_| shape_error())?;
    Ok(pairs
        .into_iter()
        .map(|(weight, value)| weight * value)
        .sum())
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
            let reflected = match high {
                [] => None,
                _ => Some(high.try_into().map_err(|_| shape_error())?),
            };
            for (j, ((g, alpha), weight)) in
                reg.gathers.iter().zip(reg.alphas).zip(weights).enumerate()
            {
                let columns = plan.of(j, reads).map_err(|_| shape_error())?;
                let value = g
                    .source
                    .native_value(&ClearDomain, native, columns, terms.r_bit, reflected)
                    .map_err(|_| shape_error())?;
                sum += *weight * *alpha * value;
            }
        } else {
            if count != group.straddles.len() || !reads.is_empty() || !high.is_empty() {
                return Err(shape_error());
            }
            for (projection, weight) in group.straddles.iter().zip(weights) {
                let value = projection
                    .gather
                    .source
                    .native_value(&ClearDomain, native, &[], terms.r_bit, None)
                    .map_err(|_| shape_error())?;
                sum += *weight * projection.alpha * value;
            }
        }
    }
    if !wire.is_empty() {
        return Err(shape_error());
    }
    Ok(sum)
}
