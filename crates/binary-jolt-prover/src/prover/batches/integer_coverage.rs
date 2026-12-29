use super::*;
use crate::bitz::bridge::committed::G2Run;
use crate::bitz::bridge::sources::{ColumnValues, SourceColumn};
use binary_jolt_arith::bytecode::Mode;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_verifier::grinding::VectorChallenges;

impl ProofExecution {
    pub(super) fn register_integer_coverage<T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        family: Option<&FamilyInput<'_>>,
        integer_run: Option<&IntegerRun>,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Option<G2Run>, BinaryJoltProverError> {
        self.coverage()
            .map(|slot| {
                let placement = checked.families().integer_placement().ok_or(
                    BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape),
                )?;
                let host_records = || {
                    slot.records.as_ref().ok_or_else(|| {
                        ProverError::from(KernelError::InvariantViolation {
                            reason: "host integer proof has no host records",
                        })
                    })
                };
                let witness = integer_bridge_witness(slot, family);
                if placement.pointer().is_none() {
                    return G2Run::register(
                        host_records()?,
                        placement,
                        Vec::new(),
                        None,
                        (transcript, vectors),
                    );
                }
                let endpoints = integer_run
                    .map(|run| {
                        Ok::<_, BinaryJoltProverError>(run.host_normalized()?.native.as_slice())
                    })
                    .transpose()?;
                let mut sources = vec![SourceId::Advice, SourceId::Imm];
                for endpoint in endpoints.into_iter().flatten() {
                    if !sources.contains(&endpoint.claim.source) {
                        sources.push(endpoint.claim.source);
                    }
                }
                let read_plan = endpoints
                    .map(|_| {
                        checked
                            .prepared_integer()
                            .map(|prepared| prepared.read_plan())
                    })
                    .transpose()?;
                let reads = read_plan.map_or(&[][..], |plan| plan.reads());
                let (columns, prefix_columns) = if let Some(witness) = witness {
                    (
                        NativeColumns::new(witness, checked.log_T(), &sources, reads)?,
                        None,
                    )
                } else {
                    let fam = family
                        .filter(|input| input.witness.is_device_only())
                        .ok_or_else(|| {
                            ProverError::from(KernelError::InvariantViolation {
                                reason: "integer class columns have no trace witness",
                            })
                        })?;
                    let columns =
                        NativeColumns::device(checked.layout(), checked.log_T(), &sources, reads)?;
                    let total_cycles = 1_usize << checked.log_T();
                    let m_ops = fam.witness.device_m_ops().unwrap_or(&[]);
                    let mut advice_entries = Vec::with_capacity(m_ops.len());
                    let mut imm_entries = Vec::with_capacity(m_ops.len());
                    for op in m_ops {
                        let cycle = op.cycle as usize;
                        let opcode = *MOpcode::ALL
                            .get(usize::from(op.opcode))
                            .ok_or(BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape))?;
                        advice_entries.push((cycle, 1_u64));
                        let code = u64::from(Mode::Mul(opcode).code());
                        if code != 0 {
                            imm_entries.push((cycle, code));
                        }
                    }
                    advice_entries.sort_unstable_by_key(|&(cycle, _)| cycle);
                    imm_entries.sort_unstable_by_key(|&(cycle, _)| cycle);
                    let advice_col = ColumnValues::sparse(total_cycles, advice_entries);
                    let imm_col = ColumnValues::sparse(total_cycles, imm_entries);
                    let prefix: Vec<_> = columns
                        .sources
                        .iter()
                        .map(|column| match column.source {
                            SourceId::Advice => SourceColumn {
                                source: SourceId::Advice,
                                values: advice_col.clone(),
                            },
                            SourceId::Imm => SourceColumn {
                                source: SourceId::Imm,
                                values: imm_col.clone(),
                            },
                            _ => column.clone(),
                        })
                        .collect();
                    (columns, Some(prefix))
                };
                let arithmetic =
                    endpoints
                        .zip(read_plan)
                        .map(|(endpoints, read_plan)| ArithmeticSources {
                            endpoints,
                            reads: columns.reads,
                            read_plan,
                        });
                G2Run::register_with_prefix(
                    host_records()?,
                    placement,
                    prefix_columns,
                    columns.sources,
                    arithmetic,
                    (transcript, vectors),
                )
            })
            .transpose()
    }
}
