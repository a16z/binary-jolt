//! Hosted port members share one endpoint per family.

use super::super::builder::MemberPlan;
use super::super::check::MemberEnds;
use super::super::endpoint::{DeferredEnd, EndpointField, EndpointPlan};
use super::super::family::{PortError, PortFamily, PortPoints};
use super::super::members::{missing, MemberValues};
use super::super::reads::PortTables;
use super::draws::FamilyDraws;
use super::geometry::{FamilyPlan, PortFamilies, PortGeometry};
use super::links::{link_coefficient, FamilyLink, FamilyLinks};
use super::members::{
    member_point, member_target, reads_pushed, validate_values, FamilyBound,
};
use crate::bitz::bridge::ports::PortView;
use crate::domain::{StageDomain, Sum};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::stages::hosted::{member_refs, HostedMember};
use crate::stages::memory::bytecode::verify::Sender;
use crate::stages::link::record::RecordRelation;
use crate::stages::memory::read::ports::RamPortFields;
#[cfg(any(test, feature = "test-utils"))]
use crate::{
    proof::StandalonePortProof,
    stages::{engine::verify_clear, hosted::HostSchedule},
};
use jolt_field::{Zero, F128};
#[cfg(any(test, feature = "test-utils"))]
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
use std::cell::{OnceCell, RefCell};
use std::ops::Range;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

/// A family's sent fields at its endpoint `(ℓ*, g*)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortEndpoint {
    pub fields: Vec<EndpointField>,
    /// The sent value of each field, its linear part.
    pub values: Vec<F128>,
    /// `g*`, the record suffix of the batch point.
    pub record: Vec<F128>,
}

pub(super) struct FamilyEnd<'a> {
    family: &'a PortFamily,
    points: &'a PortPoints,
    values: &'a OnceCell<Vec<F128>>,
    groups: &'a Arc<EndpointPlan>,
    tables: Rc<RefCell<PortTables>>,
    endpoint: OnceCell<CompiledEnd>,
    record_equalities: OnceCell<Vec<OnceCell<F128>>>,
    link: Option<FamilyLink<'a>>,
    keep_functionals: bool,
}

struct CompiledEnd {
    fields: Vec<EndpointField>,
    deferred: Option<DeferredEnd>,
    record: Vec<F128>,
    values: Vec<F128>,
    coefficients: Vec<F128>,
    lane_prefixes: Vec<F128>,
}

impl FamilyEnd<'_> {
    /// The family's sent fields, empty until they arrive.
    fn values(&self) -> &[F128] {
        self.values.get().map_or(&[], Vec::as_slice)
    }

    fn at(&self, check: &FamilyCheck<'_>, point: &[F128]) -> Result<&CompiledEnd, PortError> {
        let (lane, record) =
            point
                .split_at_checked(check.member.slots)
                .ok_or(PortError::Geometry(
                    "a member endpoint shorter than its lanes",
                ))?;
        if let Some(endpoint) = self.endpoint.get() {
            return if endpoint.record.as_slice() == record {
                Ok(endpoint)
            } else {
                Err(PortError::Geometry(
                    "a family's members end at one record point",
                ))
            };
        }
        if check.member.slots != self.family.lane_bits() {
            return Err(PortError::Geometry(
                "a family's first member spans its lanes",
            ));
        }
        let plan = check.plan;
        let draws = check.input.draws;
        let reads = plan.reads.bind(
            self.family,
            self.points,
            lane,
            Some(&draws.mirror),
            (&mut self.tables.borrow_mut(), point.len()),
        )?;
        let bound = check.input.bound;
        let mut bindings = MemberValues::new(&reads).with_draws(draws);
        bindings.virtual_fold = bound.virtual_view.map_or(F128::zero(), |view| view.fold);
        let mut coefficients = Vec::with_capacity(
            plan.members
                .iter()
                .chain(&plan.link_members)
                .map(MemberPlan::compact_term_count)
                .sum(),
        );
        for recipe in plan
            .members
            .iter()
            .flat_map(MemberPlan::compact_coefficients)
        {
            coefficients.push(bindings.coefficient(recipe)?);
        }
        if let Some(link) = self.link {
            let lift = reads.lift.as_ref().ok_or_else(missing)?;
            for member in &plan.link_members {
                for recipe in member.compact_coefficients() {
                    let value = if member.relation == RecordRelation::LinkAddr {
                        link_coefficient(recipe, link.link, lift)?
                    } else {
                        bindings.coefficient(recipe)?
                    };
                    coefficients.push(value);
                }
            }
        }
        let mut lane_prefixes = Vec::with_capacity(reads.lanes.len() + 1);
        lane_prefixes.push(F128::zero());
        let mut mass = F128::zero();
        for &weight in reads.lanes.iter() {
            mass += weight;
            lane_prefixes.push(mass);
        }
        let (fields, deferred, values) = if self.keep_functionals {
            let fields = self
                .family
                .endpoint_with_groups(&reads, Some(self.groups.as_ref()))?;
            if fields.len() != self.values().len() {
                return Err(PortError::Geometry("one sent value per endpoint field"));
            }
            let values = fields
                .iter()
                .zip(self.values())
                .flat_map(|(field, &value)| {
                    field
                        .functionals
                        .iter()
                        .map(move |&(_, constant)| value + constant)
                })
                .collect();
            (fields, None, values)
        } else {
            let (deferred, values) =
                self.family
                    .endpoint_values_for_verifier(reads, self.groups, self.values())?;
            (Vec::new(), Some(deferred), values)
        };
        Ok(self.endpoint.get_or_init(|| CompiledEnd {
            fields,
            deferred,
            record: record.to_vec(),
            values,
            coefficients,
            lane_prefixes,
        }))
    }
}

pub(super) struct FamilyCheck<'a> {
    member: &'a MemberPlan,
    degrees: &'a [usize],
    plan: &'a FamilyPlan,
    coefficients: Range<usize>,
    record_equality: usize,
    target: F128,
    point: &'a [F128],
    end: &'a FamilyEnd<'a>,
    sends: bool,
    input: &'a FamilyInput<'a>,
}

impl HostedMember for FamilyCheck<'_> {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.target
    }

    fn output_claims(&self) -> &[F128] {
        if self.sends {
            self.end.values()
        } else {
            &[]
        }
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        let endpoint = self.end.at(self, point)?;
        let ends = MemberEnds {
            slots: self.member.slots,
            selector: &self.end.family.selector,
            trace: self.end.family.lowering.straddle_family().and_then(|kind| {
                let points = self.end.points;
                Some((
                    points.straddle.as_ref()?.trace_weight(kind)?,
                    points.r_bit.as_slice(),
                ))
            }),
            member: self.point,
            point,
        };
        let mut openings = self.member.openings.iter();
        let read = |_| {
            let index = openings.next().copied().flatten();
            index
                .and_then(|index| endpoint.values.get(index.get() - 1).copied())
                .ok_or(PortError::Geometry(
                    "an opened read outside the sent fields",
                ))
        };
        let view = self.input.bound.virtual_view;
        let pushed = |port: usize, direction: PortView, x: &[F128]| {
            view.map_or(Err(missing()), |v| v.pushed.evaluate(port, direction, x))
        };
        let equality = self
            .end
            .record_equalities
            .get()
            .and_then(|entries| entries.get(self.record_equality))
            .ok_or_else(missing)?;
        let lane_prefixes = (self.member.slots == self.end.family.lane_bits())
            .then_some(endpoint.lane_prefixes.as_slice());
        let values = ends.column_values(
            &self.member.columns,
            read,
            &pushed,
            (equality, lane_prefixes),
        )?;
        let coefficients = endpoint
            .coefficients
            .get(self.coefficients.clone())
            .ok_or_else(missing)?;
        Ok(self
            .member
            .evaluate_compact(&values, coefficients)
            .map_err(PortError::from)?)
    }
}

/// One family's draws and bound values, beside its admitted geometry.
pub struct FamilyInput<'a> {
    pub draws: &'a FamilyDraws,
    pub bound: FamilyBound<'a>,
}

pub(super) fn family_ends<'a>(
    geometries: &'a [PortGeometry],
    points: &'a PortPoints,
    fields: &'a [OnceCell<Vec<F128>>],
    groups: &'a [Arc<EndpointPlan>],
    keep_functionals: bool,
) -> Vec<FamilyEnd<'a>> {
    let tables = Rc::new(RefCell::new(PortTables::default()));
    geometries
        .iter()
        .zip(fields)
        .zip(groups)
        .map(|((geometry, values), groups)| FamilyEnd {
            family: &geometry.family,
            points,
            values,
            groups,
            tables: Rc::clone(&tables),
            endpoint: OnceCell::new(),
            record_equalities: OnceCell::new(),
            link: None,
            keep_functionals,
        })
        .collect()
}

fn link_target(member: &MemberPlan, link: FamilyLink<'_>) -> Result<F128, PortError> {
    if member.relation == RecordRelation::LinkAddr {
        Ok(link.target)
    } else {
        link.weight.ok_or_else(missing)
    }
}

#[cfg(test)]
pub(super) fn family_checks<'a>(
    families: &'a [FamilyInput<'a>],
    fields: RamPortFields,
    ends: &'a [FamilyEnd<'a>],
    plans: &'a [Arc<FamilyPlan>],
) -> Result<Vec<FamilyCheck<'a>>, VerifierError> {
    family_checks_with_degrees(families, fields, ends, plans, None)
}

fn family_checks_with_degrees<'a>(
    families: &'a [FamilyInput<'a>],
    fields: RamPortFields,
    ends: &'a [FamilyEnd<'a>],
    plans: &'a [Arc<FamilyPlan>],
    member_degrees: Option<&'a [Arc<[usize]>]>,
) -> Result<Vec<FamilyCheck<'a>>, VerifierError> {
    if families.len() != ends.len() || plans.len() != ends.len() {
        return Err(PortError::Geometry("one input and online plan per family").into());
    }
    let mut degrees_iter = member_degrees.into_iter().flatten();
    let mut checks = Vec::with_capacity(
        plans
            .iter()
            .map(|plan| plan.members.len() + plan.link_members.len())
            .sum(),
    );
    for ((input, end), plan) in families.iter().zip(ends).zip(plans) {
        let FamilyInput { draws, bound } = input;
        let family = end.family;
        validate_values(family, draws, fields)?;
        if draws.mu.is_some() != plan.protected {
            return Err(PortError::Geometry("μ and μ′ follow protection and the residual").into());
        }
        if !plan
            .members
            .iter()
            .map(|member| member.relation)
            .eq(family.member_relations())
        {
            return Err(PortError::Geometry("one planned member per replayed member").into());
        }
        if bound.virtual_view.is_none()
            && plan
                .members
                .iter()
                .any(|member| reads_pushed(&member.columns))
        {
            return Err(missing().into());
        }
        let straddle = || {
            family
                .lowering
                .straddle_family()
                .and_then(|kind| end.points.straddle.as_ref()?.link(kind))
                .map(|draw| draw.u.as_slice())
                .ok_or_else(missing)
        };
        let mut offset = 0;
        let mut record_points: Vec<&[F128]> = Vec::new();
        let mut push =
            |member: &'a MemberPlan, target, point: &'a [F128], sends| -> Result<(), PortError> {
                let degrees = match member_degrees {
                    Some(_) => degrees_iter.next().ok_or_else(missing)?.as_ref(),
                    None => &member.degrees,
                };
                let record_equality = record_points
                    .iter()
                    .position(|&known| ptr::eq(known, point))
                    .unwrap_or_else(|| {
                        let index = record_points.len();
                        record_points.push(point);
                        index
                    });
                let next = offset + member.compact_term_count();
                checks.push(FamilyCheck {
                    member,
                    degrees,
                    plan,
                    coefficients: offset..next,
                    record_equality,
                    target,
                    point,
                    end,
                    sends,
                    input,
                });
                offset = next;
                Ok(())
            };
        for (index, member) in plan.members.iter().enumerate() {
            push(
                member,
                member_target(member.relation, draws, bound)?,
                member_point(member.relation, draws, straddle)?,
                index == 0,
            )?;
        }
        match (&plan.link, end.link) {
            (None, None) => {}
            (Some(shape), Some(link)) => {
                family.check_link_point(&link.link.record)?;
                if shape.weights != link.weight.is_some()
                    || !shape.terms.iter().copied().eq(link
                        .link
                        .terms
                        .iter()
                        .map(|term| (term.port, term.selector)))
                {
                    return Err(PortError::Geometry(
                        "the admitted port links disagree with their families",
                    )
                    .into());
                }
                for member in &plan.link_members {
                    let target = link_target(member, link)?;
                    push(member, target, &link.link.record, false)?;
                }
            }
            _ => {
                return Err(PortError::Geometry(
                    "the admitted port links disagree with their families",
                )
                .into());
            }
        }
        let _ = end
            .record_equalities
            .get_or_init(|| record_points.into_iter().map(|_| OnceCell::new()).collect());
    }
    Ok(checks)
}

/// Appends the port checks in their admitted member and field order.
pub(super) fn with_port_members<R>(
    ports: &PortFamilies,
    families: &[FamilyInput<'_>],
    links: &FamilyLinks<'_>,
    points: &PortPoints,
    fields: RamPortFields,
    (sent, keep_functionals): (&[OnceCell<Vec<F128>>], bool),
    run: impl FnOnce(&[Held<'_>]) -> Result<R, BinaryJoltVerifierError>,
) -> Result<(R, Vec<PortEndpoint>), BinaryJoltVerifierError> {
    let geometries = ports.families();
    let groups = ports.endpoint_plans();
    let plans = ports.plans();
    if fields != ports.fields()
        || [
            families.len(),
            links.len(),
            sent.len(),
            groups.len(),
            plans.len(),
        ] != [geometries.len(); 5]
    {
        let error = PortError::Geometry("one input, link and field list per family");
        return Err(VerifierError::from(error).into());
    }
    if groups
        .iter()
        .any(|group| group.linked() != points.r_3.is_some())
    {
        let error = PortError::Geometry("the admitted port links disagree with their families");
        return Err(VerifierError::from(error).into());
    }
    let mut ends = family_ends(geometries, points, sent, groups, keep_functionals);
    for (end, link) in ends.iter_mut().zip(links) {
        end.link = *link;
    }
    let checks = family_checks_with_degrees(
        families,
        fields,
        &ends,
        plans,
        Some(&ports.schedule().members),
    )?;
    let mut rest = &checks[..];
    let mut held = Vec::with_capacity(plans.len());
    for ((plan, sent), &width) in plans.iter().zip(sent).zip(&ports.schedule().fields) {
        let count = plan.members.len() + plan.link_members.len();
        let (checks, tail) = rest.split_at_checked(count).ok_or_else(missing)?;
        held.push(Held {
            checks,
            sent,
            width,
        });
        rest = tail;
    }
    let result = run(&held)?;
    let endpoints = ends
        .into_iter()
        .map(|end| {
            let values = end.values().to_vec();
            let endpoint = end.endpoint.into_inner().ok_or_else(missing)?;
            let fields = match endpoint.deferred {
                Some(deferred) => vec![EndpointField::deferred(deferred)],
                None => endpoint.fields,
            };
            Ok(PortEndpoint {
                fields,
                values,
                record: endpoint.record,
            })
        })
        .collect::<Result<_, PortError>>()
        .map_err(VerifierError::from)?;
    Ok((result, endpoints))
}

/// One port family's checks in member order and the cell its sent fields
/// fill. A structured proof fills the cell first, and the batch compares.
pub struct Held<'a> {
    checks: &'a [FamilyCheck<'a>],
    sent: &'a OnceCell<Vec<F128>>,
    width: usize,
}

impl Held<'_> {
    pub fn checks(&self) -> impl Iterator<Item = &dyn HostedMember> {
        member_refs(self.checks)
    }
}

impl<D: StageDomain<Value = F128>> Sender<D> for Held<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn degrees(&self) -> Vec<&[usize]> {
        self.checks().map(HostedMember::degrees).collect()
    }
    fn input(&self, member: usize, _: &mut D) -> Result<F128, BinaryJoltVerifierError> {
        let check = self.checks.get(member).ok_or(ProofDecodeError::ProofShape)?;
        Ok(check.input_claim())
    }
    fn terminal(
        &self,
        member: usize,
        span: &[F128],
        point: &[F128],
        _: &mut D,
    ) -> Result<Sum<F128>, BinaryJoltVerifierError> {
        let check = self.checks.get(member).ok_or(ProofDecodeError::ProofShape)?;
        if self.sent.get_or_init(|| span.to_vec()) != span {
            return Err(ProofDecodeError::ProofShape.into());
        }
        Ok(Sum::new(check.expected_final_claim(point)?))
    }
}

/// Sent fields that a structured proof holds from the start.
pub(super) fn cells(fields: &[Vec<F128>]) -> Vec<OnceCell<Vec<F128>>> {
    fields.iter().cloned().map(OnceCell::from).collect()
}

/// Verifies a standalone port batch in a component fixture.
#[cfg(any(test, feature = "test-utils"))]
pub fn verify_linked_batch<T: FieldTranscript<F128>>(
    ports: &PortFamilies,
    families: &[FamilyInput<'_>],
    links: &FamilyLinks<'_>,
    points: &PortPoints,
    fields: RamPortFields,
    proof: &StandalonePortProof,
    transcript: &mut T,
) -> Result<Vec<PortEndpoint>, BinaryJoltVerifierError> {
    let (_, endpoints) = with_port_members(
        ports,
        families,
        links,
        points,
        fields,
        (&cells(&proof.body.fields), true),
        |held| {
            let members: Vec<_> = held.iter().flat_map(Held::checks).collect();
            let degrees: Vec<_> = members.iter().map(|member| member.degrees()).collect();
            let rounds = HostSchedule::standalone(&degrees)?.into_schedule();
            verify_clear("reduce.ports", &members, &rounds, &proof.rounds, transcript)
        },
    )?;
    Ok(endpoints)
}
