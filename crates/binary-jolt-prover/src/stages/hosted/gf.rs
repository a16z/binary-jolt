//! Binary multiplication's degree-three product member, folded in record order.

use super::{HostedOutcome, HostedProver};
use crate::bitz::bridge::native::NativeColumns;
use crate::bitz::bridge::sources::ColumnValues;
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::family::{DeviceBinaryOp, FamilyWitness};
use crate::plane::BinaryJoltWitness;
use crate::stages::link::binary::{gf::class_ranks, BinaryRecordTable};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::family::dyadic_tiles::DyadicTiledTable;
use binary_jolt_arith::FamilyKind;
use binary_jolt_kernels::round::eq::{bind_eq, eq_round, split_eq};
use binary_jolt_kernels::round::{bind_pair, quadratic};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::gather::SourceIndex;
use binary_jolt_verifier::bitz::bridge::gf::{roles, sources};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::hosted::gf::{degrees, rounds, ProductEndpoint};
use binary_jolt_verifier::stages::link::binary::{gf::pack_h, shapes};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::verifier::OuterMember;
use jolt_field::{Zero, F128};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rayon::prelude::*;
use std::array;

type Row = [F128; 4];

pub(crate) struct Forms {
    rows: Vec<Row>,
    kind: FamilyKind,
    pub(crate) rounds: usize,
}

pub(crate) struct TakeForms;

enum Word<'a> {
    Trace(&'a ColumnValues, u32),
    High(usize),
}

fn device_rows(
    ops: &[DeviceBinaryOp],
    tiles: &DyadicTiledTable<RecordType>,
    table: &BinaryRecordTable,
    gf: bool,
    trace_len: usize,
) -> Result<(Vec<Row>, Vec<usize>), BinaryJoltProverError> {
    let classes = if gf {
        [0, 1, 2].map(RecordType::GfMultiply)
    } else {
        [0, 1, 2].map(RecordType::CarrylessMultiply)
    };
    let [x, y, z] = classes.map(|class| roles(class).map_err(BinaryJoltVerifierError::from));
    let terms = [x?, y?, z?];
    let live = tiles.live() as usize;
    let permutation = || {
        let mut ranks = class_ranks(tiles, classes);
        // Reuse the output cycle vector for the permutation. Every live rank
        // must be assigned exactly once before parallel readers can use it.
        let mut cycles = vec![0; live];
        for (index, op) in ops.iter().enumerate() {
            if op.kind != u8::from(gf) {
                continue;
            }
            let rank = ranks
                .get_mut(usize::from(op.flavour))
                .and_then(Iterator::next)
                .ok_or_else(shape)?;
            cycles[rank] = index;
        }
        if ranks.iter_mut().any(|r| r.next().is_some()) {
            return Err(shape());
        }
        Ok::<_, BinaryJoltProverError>(cycles)
    };
    // First-touch the form pages on the pool while one worker builds the permutation.
    let (cycles, mut rows) = rayon::join(permutation, || {
        rayon::iter::repeat_n(Row::default(), live)
            .with_min_len(4096)
            .collect::<Vec<_>>()
    });
    let mut cycles = cycles?;
    cycles
        .par_iter_mut()
        .zip(rows.par_iter_mut())
        .enumerate()
        .with_min_len(4096)
        .try_for_each(|(rank, (index, row))| {
            let op = &ops[*index];
            let class = usize::from(op.flavour);
            *index = op.cycle as usize;
            if *index >= trace_len {
                return Err(shape());
            }
            let [a, b, p] = terms[class].map(|terms| {
                let mut value = 0_u128;
                for &(source, shift) in terms {
                    let word = match source {
                        SourceId::Rs1Value => op.rs1,
                        SourceId::Rs2Value => op.rs2,
                        SourceId::RdPreValue => op.rd_pre,
                        SourceId::RdOut => op.rd_pre ^ op.inc,
                        SourceId::Rs1Hi => op.rs1_hi,
                        SourceId::Rs2Hi => op.rs2_hi,
                        SourceId::RdPreHi => op.rd_hi_pre,
                        _ => return Err(shape()),
                    };
                    value ^= u128::from(word) << shift;
                }
                Ok(F128::from_raw(value))
            });
            let word = table.word(rank).map_err(BinaryJoltVerifierError::from)?;
            let h = if gf {
                F128::from_raw(u128::from(word) << 64)
            } else {
                pack_h(classes[class], word).map_err(BinaryJoltVerifierError::from)?
            };
            *row = [a?, b?, p?, h];
            Ok(())
        })?;
    Ok((rows, cycles))
}

pub(crate) fn prepare(
    checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
    witness: Option<&BinaryJoltWitness>,
    family: Option<&FamilyWitness>,
) -> Result<Vec<(Forms, FamilyKind, NativeColumns)>, BinaryJoltProverError> {
    let records = checked.records().map_err(BinaryJoltVerifierError::from)?;
    let mut products = rounds(records).peekable();
    let Some(&(first, _)) = products.peek() else {
        return Ok(Vec::new());
    };
    let _span = tracing::info_span!("rv64i.gf.forms").entered();
    let fam = family.ok_or_else(shape)?;
    let tables = fam.binary_tables();
    let shapes = shapes(checked.families()).map_err(BinaryJoltVerifierError::from)?;
    let catalogue = sources(first);
    if witness.is_none() && !fam.is_device_only() {
        return Err(shape());
    }
    let shared = match witness {
        Some(witness) => NativeColumns::new(witness, checked.log_T(), catalogue, &[Read::Inc])?,
        None => NativeColumns::device_with_reflected(
            checked.layout(),
            checked.log_T(),
            catalogue,
            &[Read::Inc],
            fam.device_precompile_cycles(),
        )?,
    };
    let slots =
        SourceIndex::new(catalogue.iter().copied()).map_err(BinaryJoltVerifierError::from)?;
    let column = |source| {
        let index = slots.slot(source).map_err(BinaryJoltVerifierError::from)?;
        shared
            .sources
            .get(index)
            .filter(|c| c.source == source)
            .ok_or_else(shape)
    };
    let mut result = Vec::new();
    for (index, (kind, rounds)) in products.enumerate() {
        let geometry = shapes
            .get(index)
            .filter(|g| g.kind() == kind.code() && g.rounds() == rounds)
            .ok_or_else(shape)?;
        let table = tables.get(index).ok_or_else(shape)?;
        let tiles = records.class_tiles(kind).map_err(|_| shape())?;
        let word = |rank| table.word(rank).map_err(BinaryJoltVerifierError::from);
        let (mut rows, cycles) = if witness.is_none() {
            device_rows(
                fam.device_binary_ops().ok_or_else(shape)?,
                &tiles,
                table,
                geometry.is_gf(),
                1usize << checked.log_T(),
            )?
        } else {
            let pairs = if geometry.is_gf() {
                Some(
                    column(SourceId::Rs1Hi)?
                        .values
                        .reflected()
                        .ok_or_else(shape)?
                        .0,
                )
            } else {
                None
            };
            let mut rows = Vec::with_capacity(tiles.live() as usize);
            let mut cycles = Vec::with_capacity(tiles.live() as usize);
            for tile in tiles.tiles() {
                let roles = roles(tile.class_id).map_err(BinaryJoltVerifierError::from)?;
                let [a, b, p] = roles.map(|terms| {
                    terms
                        .iter()
                        .map(|&(source, shift)| {
                            if let Some(index) = source.reflected([0, 1, 2]) {
                                Ok(Word::High(index))
                            } else {
                                column(source).map(|c| Word::Trace(&c.values, shift))
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()
                });
                let roles = [a?, b?, p?];
                for rank in
                    tile.global_start as usize..tile.global_start as usize + (1 << tile.log_size)
                {
                    let cycle = table
                        .cycle(rank, geometry)
                        .map_err(BinaryJoltVerifierError::from)?;
                    if cycle >= 1usize << checked.log_T() {
                        return Err(shape());
                    }
                    cycles.push(cycle);
                    let reflected = pairs.map_or([0; 3], |p| p.row(cycle));
                    let pack = |terms: &[Word<'_>]| -> Result<F128, BinaryJoltProverError> {
                        let mut sum = 0_u128;
                        for word in terms {
                            sum ^= match word {
                                Word::Trace(column, shift) => {
                                    let value = column
                                        .word(cycle)
                                        .map_err(BinaryJoltVerifierError::from)?;
                                    u128::from(value) << shift
                                }
                                Word::High(index) => u128::from(reflected[*index]) << 64,
                            };
                        }
                        Ok(F128::from_raw(sum))
                    };
                    let [a, b, p] = [pack(&roles[0])?, pack(&roles[1])?, pack(&roles[2])?];
                    let h = if geometry.is_gf() {
                        F128::from_raw(u128::from(word(rank)?) << 64)
                    } else {
                        pack_h(tile.class_id, word(rank)?).map_err(BinaryJoltVerifierError::from)?
                    };
                    rows.push([a, b, p, h]);
                }
            }
            (rows, cycles)
        };
        // Only Xgf128 writes an increment even outside the live tiles.
        if geometry.is_gf() {
            for rank in rows.len()..records.family_capacity(kind) as usize {
                let high = word(rank)?;
                if high != 0 {
                    rows.resize(rank, Row::default());
                    rows.push([
                        F128::zero(),
                        F128::zero(),
                        F128::zero(),
                        F128::from_raw(u128::from(high) << 64),
                    ]);
                }
            }
        }
        let native = NativeColumns {
            sources: sources(kind)
                .iter()
                .map(|&id| column(id).cloned())
                .collect::<Result<_, _>>()?,
            reads: shared.reads.clone(),
            record_cycles: cycles,
        };
        result.push((Forms { rows, kind, rounds }, kind, native));
    }
    Ok(result)
}

pub(crate) fn endpoint(
    native: Vec<(FamilyKind, NativeColumns)>,
    outcomes: Vec<HostedOutcome>,
) -> Result<Vec<(ProductEndpoint, NativeColumns)>, BinaryJoltProverError> {
    if native.len() != outcomes.len() {
        return Err(shape());
    }
    native
        .into_iter()
        .zip(outcomes)
        .map(|((family, columns), result)| {
            Ok((
                ProductEndpoint {
                    family,
                    point: result.point,
                    values: result.output_claims.try_into().map_err(|_| shape())?,
                },
                columns,
            ))
        })
        .collect()
}

struct Product {
    rows: Vec<Row>,
    tau: Vec<F128>,
    equality: Option<GruenSplitEqPolynomial<F128>>,
    degrees: Vec<usize>,
}

impl Forms {
    /// The product member these forms become, as the statement lists it.
    pub(crate) fn outer_member(&self) -> OuterMember {
        OuterMember::Product(self.kind, degrees(self.rounds))
    }

    pub(crate) fn member(
        self,
        tau: &[F128],
    ) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
        if tau.len() != self.rounds {
            return Err(shape());
        }
        product(self.rows, tau)
    }
}

fn product(rows: Vec<Row>, tau: &[F128]) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
    let equality = if tau.is_empty() {
        None
    } else {
        Some(split_eq(tau, None).map_err(|_| shape())?)
    };
    Ok(Box::new(Product {
        rows,
        tau: tau.to_vec(),
        equality,
        degrees: degrees(tau.len()),
    }))
}

impl Product {
    fn bind(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        let equality = self
            .equality
            .as_mut()
            .ok_or_else(|| SumcheckError::backend(shape()))?;
        bind_eq(equality, challenge)?;
        let count = self.rows.len().div_ceil(2);
        for i in 0..count {
            let low = self.rows[2 * i];
            let high = self.rows.get(2 * i + 1).copied().unwrap_or_default();
            self.rows[i] = array::from_fn(|j| bind_pair(low[j], high[j], challenge));
        }
        self.rows.truncate(count);
        Ok(())
    }
}

impl ProveRounds<F128> for Product {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        let equality = self
            .equality
            .as_ref()
            .ok_or_else(|| SumcheckError::backend(shape()))?;
        let active = eq_round(equality)?;
        let coefficients = equality.par_fold_out_in_prefix(
            self.rows.len().div_ceil(2),
            || [F128::zero(); 3],
            |sum, pair, _, weight| {
                let [a, b, p, h] = self.rows[2 * pair];
                let [u, v, q, k] = self.rows.get(2 * pair + 1).copied().unwrap_or_default();
                let [constant, linear, quad] = quadratic([a, a + u], [b, b + v]);
                sum[0] += weight * (constant + p + h);
                sum[1] += weight * (linear + p + q + h + k);
                sum[2] += weight * quad;
            },
            |_, weight, sum| sum.map(|c| weight * c),
            |left, right| array::from_fn(|i| left[i] + right[i]),
        );
        Ok(active.gruen_mul(&coefficients))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.bind(bind)
    }
}

pub struct OuterProduct<'a> {
    pub rows: &'a [[F128; 4]],
    pub tau: &'a [F128],
}

impl OuterProduct<'_> {
    #[cfg(feature = "test-utils")]
    pub fn fixture_member(&self) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
        product(self.rows.to_vec(), self.tau)
    }
}

impl HostedProver for Product {
    fn outer_product(&self) -> Option<OuterProduct<'_>> {
        Some(OuterProduct {
            rows: &self.rows,
            tau: &self.tau,
        })
    }

    #[cfg(any(test, feature = "test-utils"))]
    fn cpu_kind(&self) -> Option<&'static str> {
        Some("GfProduct")
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        F128::zero()
    }

    fn absorbs_input(&self) -> bool {
        false
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self.rows.first().copied().unwrap_or_default().to_vec())
    }
}

// keep: (b) a CPU label cannot exempt a non-outer member from descriptor validation
#[cfg(test)]
#[test]
fn cpu_label_does_not_hide_missing_device_spec() {
    use super::device::testing::{inspect_hosted_members, observe};
    let product = Product {
        rows: vec![],
        tau: vec![],
        equality: None,
        degrees: vec![],
    };
    let ((), observed) = inspect_hosted_members(|| observe(false, [&product as &dyn HostedProver]));
    assert_eq!(observed.cpu, [("GfProduct", false)]);
    assert_eq!(observed.missing, 1);
    assert!(observed.specs.contains("missing"));
}
