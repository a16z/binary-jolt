//! Prepares port members for Bytecode from the RAM batch outputs.

use super::super::family::{PortError, PortPoints};
use super::super::members::missing;
use super::super::PushedWeight;
use super::carrier::{cells, with_port_members, FamilyInput, Held, PortEndpoint};
use super::draws::draw_parameters;
use super::late::{late_links, LateInputs, LateLink};
use super::members::{FamilyBound, VirtualView};
use crate::bitz::bridge::ports::{PortPrefix, PortView, PortWeights};
use crate::commitment::BitsCommitmentScheme;
use crate::domain::clear_ref;
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::{StreamPhases, VectorChallenges};
use crate::proof::stream::ProofChannel;
use crate::proof::PortBatchProof;
use crate::stages::memory::read::ports::RamPortFields;
use crate::stages::memory::read::verify::Output as ReadOutput;
use crate::stages::memory::value::verify::Output as ValueOutput;
use crate::stages::router::cycles::Output as RouterOutput;
use crate::statement::CheckedInputs;
use binary_jolt_arith::straddle::Family;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use std::cell::OnceCell;

/// What batch `reduce.ports` reads from the RAM batches: the RAM port
/// fields, the opening points and each occupied family's bound values, in
/// key order, with each Xbigint class's virtual view and increment residual.
pub struct PortBatchInputs<'a> {
    pub fields: RamPortFields,
    pub points: PortPoints,
    pub bounds: Vec<FamilyBound<'a>>,
}

impl<'a> PortBatchInputs<'a> {
    /// Rejects a protection choice of `memory.read` that differs from the
    /// admitted families'.
    pub fn new<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        (read, value): (&'a ReadOutput, &'a ValueOutput),
        prefix: Option<&'a PortPrefix<'_>>,
        (r_bit, router): (&[F128], Option<&RouterOutput>),
    ) -> Result<Self, BinaryJoltVerifierError> {
        let ports = checked.port_families();
        let read_claims = &read.claims.ram_read_checking;
        let protected = !read_claims.port_wa.is_empty();
        if protected != ports.protected() {
            return Err(BinaryJoltVerifierError::ProofShape(
                ProofDecodeError::ProofShape,
            ));
        }
        let mut points = PortPoints {
            a_ram: read.a_ram().map_err(PortError::from)?.to_vec(),
            r_bit: r_bit.to_vec(),
            r_4: read.r_4().map_err(PortError::from)?.to_vec(),
            r_5: value.r_5().to_vec(),
            r_3: None,
            straddle: router.and_then(|output| {
                output
                    .straddle
                    .as_ref()
                    .map(|(draws, _)| draws.points(output.r_3().to_vec()))
            }),
        };
        let plan = checked.port_plan();
        let mut accessors = read_claims.port_ra.iter().copied();
        let mut writers = value.claims.ram_val_evaluation.port_wa.iter().copied();
        let mut protections = read_claims.port_wa.iter().copied();
        let bounds = plan
            .families()
            .iter()
            .map(|family| {
                let mut bound = FamilyBound {
                    link: family
                        .lowering
                        .straddle_family()
                        .and_then(|family| router?.straddle.as_ref()?.1.bound(family)),
                    ..FamilyBound::default()
                };
                if family.writes {
                    bound.written = writers.next();
                    bound.protected = protections.next();
                }
                if family.reads_virtually() {
                    bound.access = accessors.next();
                    let weights = prefix
                        .and_then(|prefix| prefix.weights(family.id))
                        .ok_or_else(missing)?;
                    if let Some(kind) = family.lowering.straddle_family() {
                        let slot = usize::from(kind == Family::StraddleStore);
                        let (omega, target) = weights.trace.as_ref().ok_or_else(missing)?;
                        bound.link.as_mut().ok_or_else(missing)?.weights += *target;
                        *points
                            .straddle
                            .as_mut()
                            .and_then(|p| p.trace.get_mut(slot))
                            .ok_or_else(missing)? = Some(omega.clone());
                    }
                    let memory = read.ports.memory.as_ref().ok_or_else(missing)?;
                    bound.virtual_view = Some(VirtualView {
                        fold: memory.fold,
                        pushed: weights,
                    });
                    bound.residual = family
                        .lowering
                        .increment_residual()
                        .then_some(weights.delta);
                }
                Ok(bound)
            })
            .collect::<Result<_, PortError>>()?;
        Ok(Self {
            fields: checked.port_plan().fields(protected),
            points,
            bounds,
        })
    }
}

/// Prepares the port members in the Bytecode prologue and retrieves their exits after the host.
#[expect(
    clippy::too_many_arguments,
    reason = "the host supplies earlier outputs and the active transcript"
)]
pub fn prepare_ports<S: BitsCommitmentScheme, T: FieldTranscript<F128>, R>(
    checked: &CheckedInputs<'_, S>,
    (read, value): (&ReadOutput, &ValueOutput),
    prefix: Option<&PortPrefix<'_>>,
    (r_bit, late, router): (&[F128], LateInputs<'_>, Option<&RouterOutput>),
    proof: Option<&PortBatchProof>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
    run: impl FnOnce(&mut T, &[Held<'_>]) -> Result<R, BinaryJoltVerifierError>,
) -> Result<(R, Option<Vec<PortEndpoint>>), BinaryJoltVerifierError> {
    let ports = checked.port_families();
    let proof = match (ports.is_empty(), proof) {
        (true, None) => return Ok((run(transcript, &[])?, None)),
        (false, Some(proof)) => proof,
        (true, Some(_)) | (false, None) => {
            return Err(BinaryJoltVerifierError::ProofShape(
                ProofDecodeError::ProofShape,
            ));
        }
    };
    let PortBatchInputs {
        fields,
        mut points,
        bounds,
    } = PortBatchInputs::new(checked, (read, value), prefix, (r_bit, router))?;
    points.r_3 = late.class_point(checked.port_links());
    let late = late_links(ports, checked.port_links(), late)?;
    let families = ports.families();
    let draws = draw_parameters(
        families.iter().map(|g| &g.family),
        fields,
        transcript,
        vectors,
    )?;
    let inputs: Vec<_> = (draws.iter().zip(bounds))
        .map(|(draws, bound)| FamilyInput { draws, bound })
        .collect();
    let links: Vec<_> = late
        .iter()
        .map(|link| link.as_ref().map(LateLink::family))
        .collect();
    let (result, endpoints) = with_port_members(
        ports,
        &inputs,
        &links,
        &points,
        fields,
        (&cells(&proof.fields), false),
        |members| run(transcript, members),
    )?;
    Ok((result, Some(endpoints)))
}

/// Draws the port parameters in the Bytecode prologue, then runs batch
/// `memory.bytecode` with the family checks, whose endpoint fields follow all
/// other members' outputs, once per occupied family.
pub(crate) fn prepare_ports_stream<
    'wire,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128>,
    V: 'static,
    R,
>(
    checked: &CheckedInputs<'_, S>,
    (read, value): (&ReadOutput<V>, &ValueOutput<V>),
    prefix: Option<&PortPrefix<'_>>,
    (r_bit, late, router): (&[F128], LateInputs<'_, V>, Option<&RouterOutput<V>>),
    channel: &mut ProofChannel<'wire, T>,
    phases: &mut StreamPhases,
    run: impl FnOnce(&mut ProofChannel<'wire, T>, &[Held<'_>]) -> Result<R, BinaryJoltVerifierError>,
) -> Result<(R, Option<Vec<PortEndpoint>>), BinaryJoltVerifierError> {
    let ports = checked.port_families();
    if ports.is_empty() {
        return Ok((run(channel, &[])?, None));
    }
    const PORTS: &str = "port reductions";
    let memory = (clear_ref(read, PORTS)?, clear_ref(value, PORTS)?);
    let router = router.map(|router| clear_ref(router, PORTS)).transpose()?;
    let late = LateInputs {
        values: clear_ref(late.values, PORTS)?,
        draws: late.draws,
        r_3: late.r_3,
        keccak_addresses: late.keccak_addresses,
    };
    let PortBatchInputs {
        fields,
        mut points,
        bounds,
    } = PortBatchInputs::new(checked, memory, prefix, (r_bit, router))?;
    points.r_3 = late.class_point(checked.port_links());
    let late = late_links(ports, checked.port_links(), late)?;
    let draws = phases.with(
        &mut channel.stream,
        &mut channel.transcript,
        |transcript, vectors| {
            draw_parameters(
                ports.families().iter().map(|geometry| &geometry.family),
                fields,
                transcript,
                vectors,
            )
        },
    )?;
    let inputs: Vec<_> = draws
        .iter()
        .zip(bounds)
        .map(|(draws, bound)| FamilyInput { draws, bound })
        .collect();
    let links: Vec<_> = late
        .iter()
        .map(|link| link.as_ref().map(LateLink::family))
        .collect();
    let sent: Vec<_> = ports.families().iter().map(|_| OnceCell::new()).collect();
    let (result, endpoints) = with_port_members(
        ports,
        &inputs,
        &links,
        &points,
        fields,
        (&sent, false),
        |held| run(channel, held),
    )?;
    Ok((result, Some(endpoints)))
}

impl PushedWeight for PortWeights<'_> {
    fn evaluate(&self, port: usize, view: PortView, point: &[F128]) -> Result<F128, PortError> {
        self.evaluate_pushed(port, view, point)
    }
}
