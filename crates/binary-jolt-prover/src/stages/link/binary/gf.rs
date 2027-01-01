//! Binary records in public tile order, shared by the product and gather.

use super::{
    error, invalid, BinaryRecordGroup, BinaryRecordShape, BinaryRecordTable, RecordPrepareError,
};
use crate::bitz::bridge::sources::projection::cycle::Weights;
use crate::stages::hosted::device::{BinaryRecordSpec, HostedDeviceSpec};
use crate::stages::hosted::HostedProver;
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::family::dyadic_tiles::DyadicTiledTable;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::link::{FusedRecordKernel, ProductTerm, RecordColumn};
use binary_jolt_verifier::stages::link::binary::gf::RecordReduction;
use binary_jolt_verifier::stages::link::binary::BinaryRead;
use binary_jolt_verifier::stages::memory::bytecode::verify::{Family, Member as Hosted};
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};
use jolt_verifier::VerifierError;
use rayon::prelude::*;

trait Record {
    fn ty(class: u8) -> RecordType;
    fn fields(&self) -> (Option<usize>, u64, u64);
}

impl Record for GfRecord {
    fn ty(class: u8) -> RecordType {
        RecordType::GfMultiply(class)
    }
    fn fields(&self) -> (Option<usize>, u64, u64) {
        (self.class(), self.cycle, self.high_increment())
    }
}

impl Record for CarrylessRecord {
    fn ty(class: u8) -> RecordType {
        RecordType::CarrylessMultiply(class)
    }
    fn fields(&self) -> (Option<usize>, u64, u64) {
        (self.class(), self.cycle, self.h())
    }
}

// Records and product rows consume each class in the same cycle order.
pub(crate) fn class_ranks(
    tiles: &DyadicTiledTable<RecordType>,
    classes: [RecordType; 3],
) -> [impl Iterator<Item = usize> + '_; 3] {
    classes.map(|class| {
        tiles
            .tiles()
            .iter()
            .filter(move |tile| tile.class_id == class)
            .flat_map(|tile| tile.global_start..tile.global_start + (1 << tile.log_size))
            .map(|rank| rank as usize)
    })
}

impl BinaryRecordTable {
    pub fn gf(records: &[GfRecord], shape: &BinaryRecordShape) -> Result<Self, RecordPrepareError> {
        Self::counted(records, shape)
    }

    pub fn carryless(
        records: &[CarrylessRecord],
        shape: &BinaryRecordShape,
    ) -> Result<Self, RecordPrepareError> {
        Self::counted(records, shape)
    }

    pub(crate) fn gf_tiled(
        records: &[GfRecord],
        shape: &BinaryRecordShape,
        tiles: &DyadicTiledTable<RecordType>,
    ) -> Result<Self, RecordPrepareError> {
        Self::tiled(records, shape, tiles)
    }

    pub(crate) fn carryless_tiled(
        records: &[CarrylessRecord],
        shape: &BinaryRecordShape,
        tiles: &DyadicTiledTable<RecordType>,
    ) -> Result<Self, RecordPrepareError> {
        Self::tiled(records, shape, tiles)
    }

    fn counted<R: Record>(
        records: &[R],
        shape: &BinaryRecordShape,
    ) -> Result<Self, RecordPrepareError> {
        let mut counts = [0u32; RecordType::BINARY_CLASSES];
        for record in records {
            let class = record
                .fields()
                .0
                .ok_or_else(|| error("invalid binary class"))?;
            counts[class] = counts[class]
                .checked_add(1)
                .ok_or_else(|| error("binary count overflow"))?;
        }
        let order = [0, 1, 2].map(R::ty);
        let tiles = DyadicTiledTable::from_counts(&order, &counts).map_err(error)?;
        Self::tiled(records, shape, &tiles)
    }

    fn tiled<R: Record>(
        records: &[R],
        shape: &BinaryRecordShape,
        tiles: &DyadicTiledTable<RecordType>,
    ) -> Result<Self, RecordPrepareError> {
        let rows = 1usize << shape.records();
        if R::ty(0).family().code() != shape.kind()
            || records.len() > rows
            || records.len() as u64 != tiles.live()
        {
            return Err(error("binary records disagree with live tiles"));
        }
        let mut high = BinaryRecordGroup::new(64, rows)?;
        let mut pointers = BinaryRecordGroup::new(shape.pointer().aux_columns(), rows)?;
        let mut ranks = class_ranks(tiles, [0, 1, 2].map(R::ty));
        for record in records {
            let (class, cycle, word) = record.fields();
            let rank = class
                .and_then(|class| ranks[class].next())
                .ok_or_else(|| error("binary call outside its public class"))?;
            high.bits[rank] = word;
            for column in shape
                .pointer()
                .encoded_columns(usize::try_from(cycle).map_err(error)?)
                .map_err(error)?
            {
                pointers.set(rank, column, true)?;
            }
        }
        for column in shape.pointer().encoded_columns(0).map_err(error)? {
            for rank in records.len()..rows {
                pointers.set(rank, column, true)?;
            }
        }
        Ok(Self {
            groups: vec![high, pointers],
        })
    }

    pub fn inc_hi(&self, rank: usize) -> Result<u64, VerifierError> {
        self.word(rank)
    }

    pub fn word(&self, rank: usize) -> Result<u64, VerifierError> {
        self.groups
            .first()
            .filter(|group| group.width == 64)
            .and_then(|group| group.bits.get(rank))
            .copied()
            .ok_or_else(|| invalid("binary word outside table"))
    }

    pub fn cycle(&self, rank: usize, shape: &BinaryRecordShape) -> Result<usize, VerifierError> {
        let pointer = shape.pointer();
        let group = self
            .groups
            .get(1)
            .filter(|g| rank < g.rows && g.width == pointer.aux_columns())
            .ok_or_else(|| invalid("binary pointer outside table"))?;
        let mut cycle = 0;
        for chunk in pointer.chunks() {
            let columns = chunk.columns.clone();
            let digit = if columns.len() <= 64 {
                let value = group.packed_word(rank, columns.start, columns.len())
                    & (u64::MAX >> (64 - columns.len()));
                if value == 0 && pointer.is_affine() {
                    0
                } else if value.is_power_of_two() {
                    value.trailing_zeros() as usize + pointer.first_digit()
                } else {
                    return Err(invalid("invalid binary pointer digit"));
                }
            } else {
                let mut value = None;
                for (index, column) in columns.enumerate() {
                    if group.bit(rank, column)?
                        && value.replace(index + pointer.first_digit()).is_some()
                    {
                        return Err(invalid("invalid binary pointer digit"));
                    }
                }
                value
                    .or_else(|| pointer.is_affine().then_some(0))
                    .ok_or_else(|| invalid("missing binary pointer digit"))?
            };
            cycle |= digit << chunk.bits.start;
        }
        Ok(cycle)
    }
}

struct Member {
    kernel: FusedRecordKernel,
    input: F128,
    reduction: RecordReduction,
}

impl ProveRounds<F128> for Member {
    fn num_rounds(&self) -> usize {
        self.reduction.degrees().len()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let polynomial = self.kernel.prove_round(bind, round, previous_claim)?;
        super::scoped_round(&polynomial, self.reduction.degrees()[round])
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.kernel.finish_rounds(bind)
    }
}

impl HostedProver for Member {
    fn bytecode_member(&self) -> Option<Hosted> {
        let kind = self.reduction.shape().kind();
        Some(Hosted {
            family: Family::Binary { kind },
            relation: None,
            degrees: self.degrees().to_vec(),
        })
    }
    fn serial_group(&self) -> Option<&RoundGroupKey> {
        Some(self.kernel.serial_group())
    }
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::BinaryRecord(BinaryRecordSpec {
            kernel: &self.kernel,
            first_output: RecordReduction::PUBLIC,
            reduction: &self.reduction,
        }))
    }
    fn absorbs_input(&self) -> bool {
        false
    }
    fn degrees(&self) -> &[usize] {
        self.reduction.degrees()
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self
            .kernel
            .endpoint()
            .map_err(SumcheckError::backend)?
            .into_iter()
            .skip(RecordReduction::PUBLIC)
            .collect())
    }
}

// Only an exact suffix of encoded zero pointers can be implicit. In full
// mode these rows have one set bit per digit, even outside the live tiles.
pub(super) fn pointer_end(group: &BinaryRecordGroup, live: usize, zero: &[usize]) -> usize {
    let mut pattern = vec![0u64; group.width.div_ceil(64)];
    for &column in zero {
        pattern[column / 64] |= 1 << (column % 64);
    }
    (live..group.rows)
        .into_par_iter()
        .with_min_len(4096)
        .find_last(|&rank| {
            pattern.iter().enumerate().any(|(word, &expected)| {
                let start = word * 64;
                let len = 64.min(group.width - start);
                group.packed_word(rank, start, len) & (u64::MAX >> (64 - len)) != expected
            })
        })
        .map_or(live, |last| last + 1)
}

pub(super) fn pointer_column(
    group: &BinaryRecordGroup,
    read: &BinaryRead,
    end: usize,
    zero: &[usize],
) -> Result<RecordColumn, VerifierError> {
    let tail = zero.iter().fold(read.constant, |v, &i| v + read.weights[i]);
    // Most reads touch only one packed word. Keep every selected bit,
    // including multiple indicators in a malformed digit.
    let masks = read
        .weights
        .chunks(64)
        .enumerate()
        .filter_map(|(word, weights)| {
            let mut mask = 0u64;
            for (bit, weight) in weights.iter().enumerate() {
                if !weight.is_zero() {
                    mask |= 1 << bit;
                }
            }
            (mask != 0).then_some((word * 64, mask))
        })
        .collect::<Vec<_>>();
    let values = (0..end)
        .into_par_iter()
        .with_min_len(4096)
        .map(|rank| {
            let mut value = read.constant;
            for &(start, mask) in &masks {
                let mut bits = group.packed_word(rank, start, 64.min(group.width - start)) & mask;
                while bits != 0 {
                    value += read.weights[start + bits.trailing_zeros() as usize];
                    bits &= bits - 1;
                }
            }
            value
        })
        .collect();
    RecordColumn::from_prefix(values, group.rows, tail).map_err(|e| invalid(e.to_string()))
}

pub fn member(
    reduction: &RecordReduction,
    table: &BinaryRecordTable,
) -> Result<Box<dyn HostedProver>, VerifierError> {
    let shape = reduction.shape();
    table.check(shape).map_err(|e| invalid(e.to_string()))?;
    let rows = 1usize << shape.records();
    let live = reduction.live();
    let preparing = tracing::info_span!(
        "rv64i.gf.record_columns",
        live,
        rows,
        reads = reduction.read_count(),
        pointer_bits = shape.pointer().aux_columns(),
        terms = reduction.terms().len(),
    )
    .entered();
    let prefix = |values, tail| {
        RecordColumn::from_prefix(values, rows, tail).map_err(|e| invalid(e.to_string()))
    };
    let zero_columns = shape
        .pointer()
        .encoded_columns(0)
        .map_err(|e| invalid(e.to_string()))?
        .collect::<Vec<_>>();
    let [high, pointers] = table.groups.as_slice() else {
        return Err(invalid("binary record groups"));
    };
    let public = || {
        let (omega, r_bit, coverage) = reduction.weights();
        let mut weights = vec![F128::zero(); live];
        Weights::new(&[omega], shape.records(), r_bit)?.fill(0, &mut weights)?;
        weights
            .par_iter_mut()
            .with_min_len(4096)
            .for_each(|weight| *weight += coverage);
        Ok::<_, VerifierError>(vec![
            prefix(Vec::new(), F128::zero())?,
            if live == rows {
                prefix(Vec::new(), F128::one())?
            } else {
                prefix(
                    rayon::iter::repeat_n(F128::one(), live)
                        .with_min_len(4096)
                        .collect(),
                    F128::zero(),
                )?
            },
            prefix(weights, F128::zero())?,
        ])
    };
    let committed = || {
        let end = pointer_end(pointers, live, &zero_columns);
        let high_end = (live..high.bits.len())
            .into_par_iter()
            .with_min_len(4096)
            .find_last(|&rank| high.bits[rank] != 0)
            .map_or(live, |last| last + 1);
        reduction
            .reads()
            .par_iter()
            .map(|read| {
                if read.group == 1 {
                    return pointer_column(pointers, read, end, &zero_columns);
                }
                let weights = read
                    .weights
                    .as_slice()
                    .try_into()
                    .map_err(|_| invalid("binary high word weights"))?;
                let map = BitLinearMap::new(weights);
                let values = high.bits[..high_end]
                    .par_iter()
                    .with_min_len(4096)
                    .map(|&word| read.constant + map.evaluate(word))
                    .collect();
                prefix(values, read.constant)
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let (columns, reads) = rayon::join(public, committed);
    let mut columns = columns?;
    columns.extend(reads?);
    drop(preparing);
    let _initial = tracing::info_span!("rv64i.gf.initial_sum").entered();
    let terms = reduction
        .terms()
        .iter()
        .map(|term| ProductTerm {
            coefficient: term.coefficient,
            factors: term.factors.clone(),
        })
        .collect();
    let mut kernels = FusedRecordKernel::with_eq(
        shape.records(),
        columns,
        vec![terms],
        reduction.tau(),
        F128::one(),
    )
    .map_err(|e| invalid(e.to_string()))?;
    let kernel = kernels
        .pop()
        .ok_or_else(|| invalid("missing binary record kernel"))?;
    let input = kernel.initial_sum().map_err(|e| invalid(e.to_string()))?;
    Ok(Box::new(Member {
        kernel,
        input,
        reduction: reduction.clone(),
    }))
}
