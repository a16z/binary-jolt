//! Stream each occupied tile into one pair of word-bit factors per source.
use super::cycles::{CycleRegistration, NativeCycles};
use super::error;
use super::members::BridgeMember;
use super::native::NativeColumns;
use super::sources::projection::cycle::{gather_runs, tile_equalities, tile_weights};
use super::sources::projection::{accumulate_nibble_word, collapse_nibble_word, PrefixEq};
use super::sources::{GatherTables, PushedRead};
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::family::FamilyWitness;
use crate::optimized::routers::attached::{CycleCompletion, RegisterCycleTerms};
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::stages::hosted::HostedProver;
use crate::stages::link::ports::{straddle::StraddleRead, PortRecord};
use crate::state::{
    BinaryProofState, GatherSource, HostMembers, MemberGroup, TakeGatherPiece, TakeHostedOutcomes,
};
use binary_jolt_kernels::router::cycle::{CycleSupport, SparseCycleColumn};
use binary_jolt_transcript::event::Sends;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::bitz::bridge::straddle::{
    straddle_value_event, Bound, Registration, Straddles, ValuePoint,
};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, WORD_BITS};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::memory::read::ports::{RamMemoryRead, RamMemoryWord};
use binary_jolt_verifier::stages::router::cycles::GatherReads;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::{Zero, F128};
use jolt_kernels::KernelContext;
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;
use jolt_transcript::ClearDomain;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

type ResultOf<T> = Result<T, BinaryJoltProverError>;
type TileSums = [Vec<Vec<F128>>; 3];

// Padding keeps consecutive bucket banks off a 4 KiB stride.
#[derive(Clone, Copy)]
struct Bank {
    positions: [[F128; 16]; 16],
    _pad: F128,
}

/// One pass over the live prefix. All three sources share the tile's record
/// equality. Retain their bit sums for the slot rounds, before drawing lambdas.
fn fold_tiles(
    point: &ValuePoint,
    reads: &[StraddleRead],
    records: &[PortRecord],
    resident: bool,
) -> ResultOf<(Vec<F128>, TileSums)> {
    const CHUNK: usize = 2048;
    let mut values = vec![F128::default(); 3 + point.slot];
    let mut sums = [Vec::new(), Vec::new(), Vec::new()];
    let delta = (point.slot == 1)
        .then(|| equality_table(&point.theta))
        .transpose()
        .map_err(|_| shape())?;
    let banks = 3 + delta.as_ref().map_or(0, |d| d.len() / 64);
    let empty = || {
        vec![
            Bank {
                positions: [[F128::zero(); 16]; 16],
                _pad: F128::zero(),
            };
            banks
        ]
    };
    let mut next = 0;
    for (tile, tensor) in point.terms[0].table_tensors().iter().enumerate() {
        if tensor.start() != next {
            return Err(shape());
        }
        let (len, weight) = tile_weights(tensor.point()).map_err(error)?;
        let fold_range = |mut acc: Vec<Bank>, range: Range<usize>| {
            for rank in range {
                let weight = weight(rank);
                let read = reads.get(next + rank).ok_or_else(shape)?;
                accumulate_nibble_word(&mut acc[0].positions, read.source, weight);
                accumulate_nibble_word(&mut acc[1].positions, read.old[0], weight);
                accumulate_nibble_word(&mut acc[2].positions, read.old[1], weight);
                if let Some(delta) = &delta {
                    let record = records.get(next + rank).ok_or_else(shape)?;
                    let [(_, lanes)] = record.words.as_slice() else {
                        return Err(shape());
                    };
                    if lanes.len() * 64 > delta.len() {
                        return Err(shape());
                    }
                    for (lane, &word) in lanes.iter().enumerate() {
                        accumulate_nibble_word(&mut acc[3 + lane].positions, word, weight);
                    }
                }
            }
            Ok::<_, BinaryJoltProverError>(acc)
        };
        let buckets = if resident && len > CHUNK {
            (0..len.div_ceil(CHUNK))
                .into_par_iter()
                .try_fold(empty, |acc, i| {
                    fold_range(acc, i * CHUNK..len.min((i + 1) * CHUNK))
                })
                .try_reduce(empty, |mut left, right| {
                    for (dst, src) in left.iter_mut().zip(right) {
                        for (a, b) in dst
                            .positions
                            .iter_mut()
                            .flatten()
                            .zip(src.positions.into_iter().flatten())
                        {
                            *a += b;
                        }
                    }
                    Ok(left)
                })?
        } else {
            fold_range(empty(), 0..len)?
        };
        if let Some(delta) = &delta {
            let mut delta_sum = F128::zero();
            for (lane, bank) in buckets[3..].iter().enumerate() {
                let collapsed = collapse_nibble_word(&bank.positions);
                delta_sum += delta[lane * 64..(lane + 1) * 64]
                    .iter()
                    .zip(&collapsed)
                    .map(|(&a, &b)| a * b)
                    .sum::<F128>();
            }
            values[3] += tensor.coefficient * delta_sum;
        }
        next += len;
        for (k, bank) in buckets[..3].iter().enumerate() {
            let column = collapse_nibble_word(&bank.positions).to_vec();
            let map = &point.terms[k].table_tensors()[tile];
            values[k] += map.coefficient
                * map
                    .table()
                    .iter()
                    .zip(&column)
                    .map(|(&a, &b)| a * b)
                    .sum::<F128>();
            sums[k].push(column);
        }
    }
    if next != reads.len() || next != records.len() {
        return Err(shape());
    }
    Ok((values, sums))
}

fn tables(omega: &Omega, sums: Vec<Vec<F128>>) -> ResultOf<GatherTables> {
    if omega.term_count() != sums.len() {
        return Err(shape());
    }
    Ok(omega
        .table_tensors()
        .iter()
        .zip(sums)
        .map(|(tensor, bits)| {
            [
                tensor
                    .table()
                    .iter()
                    .map(|&w| w * tensor.coefficient)
                    .collect(),
                bits,
            ]
        })
        .collect())
}

/// The trace and both RAM lanes have one word tensor per public tile.
/// Fold each bit row once and stream ranks directly into the caller's output.
fn project<const N: usize>(
    maps: [&Omega; N],
    m: usize,
    r_bit: &[F128],
    live: usize,
    mut write: impl FnMut(usize, [F128; N]) -> ResultOf<()>,
) -> ResultOf<()> {
    let first = maps.first().ok_or_else(shape)?;
    if r_bit.len() != WORD_BITS
        || maps
            .iter()
            .any(|map| map.term_count() != first.term_count())
    {
        return Err(shape());
    }
    let bits = equality_table(r_bit).map_err(|_| shape())?;
    let mut rank = 0;
    for (i, tensor) in first.table_tensors().iter().enumerate() {
        let terms = maps.map(|map| &map.table_tensors()[i]);
        if terms.iter().any(|t| {
            t.start() != rank
                || t.point() != tensor.point()
                || t.low_log() != 0
                || t.table().len() != bits.len()
                || !t.fits(m)
        }) {
            return Err(shape());
        }
        let scales = terms.map(|t| {
            t.coefficient
                * t.table()
                    .iter()
                    .zip(&bits)
                    .map(|(&a, &b)| a * b)
                    .sum::<F128>()
        });
        for weight in tile_equalities(tensor.point()).map_err(error)? {
            if rank >= live {
                return Err(shape());
            }
            write(rank, scales.map(|scale| scale * weight))?;
            rank += 1;
        }
    }
    if rank != live {
        return Err(shape());
    }
    Ok(())
}

fn project_memory(
    registration: &Registration,
    reads: &[StraddleRead],
    r_bit: &[F128],
    alpha: F128,
    words: &mut [RamMemoryWord<F128>],
) -> ResultOf<()> {
    let (pairs, tail) = words.as_chunks_mut::<2>();
    let mut lanes = registration.ram.port_weights();
    let (Some((provider, 0, low)), Some((other, 1, high)), None) =
        (lanes.next(), lanes.next(), lanes.next())
    else {
        return Err(shape());
    };
    if provider != other
        || provider != registration.geometry.provider
        || pairs.len() != reads.len()
        || !tail.is_empty()
    {
        return Err(shape());
    }
    let family = provider.family();
    project(
        [low, high],
        registration.geometry.records,
        r_bit,
        reads.len(),
        |rank, [low, high]| {
            let ordinal = reads[rank].ordinal;
            *pairs.get_mut(ordinal).ok_or_else(shape)? = [
                ((family, ordinal, 0, 0), alpha * low),
                ((family, ordinal, 0, 1), alpha * high),
            ];
            Ok(())
        },
    )
}

#[derive(Default)]
pub(crate) struct Run {
    pub registrations: Straddles,
    pub alpha: F128,
    target: Option<F128>,
    pub bound: Bound,
    pub ram_residual: F128,
}

impl Run {
    #[expect(
        clippy::too_many_arguments,
        reason = "the straddle values go to the wire through the proof's sink"
    )]
    pub fn queue<S: BitsCommitmentScheme, T: PreparedTranscript, B: ?Sized, D: DigitWord>(
        checked: &CheckedInputs<'_, S>,
        resident: bool,
        family: Option<&FamilyWitness>,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut Output,
        sends: &mut impl Sends<F128>,
    ) -> ResultOf<Self> {
        let _span = tracing::info_span!("bitz.bridge.straddle_prefix").entered();
        let mut run = Self::default();
        let mut members: Vec<Box<dyn HostedProver>> = Vec::new();
        for geometry in checked
            .port_families()
            .families()
            .iter()
            .filter(|g| g.family.lowering.straddle_family().is_some())
        {
            let point = ValuePoint::draw(
                geometry,
                checked.records().map_err(BinaryJoltVerifierError::from)?,
                transcript,
                &mut vectors
                    .writing(|nonce| wire.append("straddle.value", "nonce", &nonce.to_le_bytes())),
            )?;
            let family = family.ok_or_else(shape)?;
            let (values, [trace, low, high]) = fold_tiles(
                &point,
                &family.straddle_reads[point.slot],
                &family.straddles[point.slot],
                resident,
            )?;
            let sent = sends.send(&straddle_value_event(point.slot).1, &values);
            wire.fields("straddle.value", &sent);
            let mut vectors = vectors
                .writing(|nonce| wire.append("straddle.gather", "nonce", &nonce.to_le_bytes()));
            let registration = point.register(
                &mut ClearDomain,
                geometry,
                &values,
                &sent,
                (transcript, &mut vectors),
            )?;
            let trace = tables(&registration.trace.omega, trace)?;
            members.push(Box::new(
                BridgeMember::gather(trace, registration.trace.source, registration.trace.value)
                    .map_err(error)?,
            ));
            let mut ram = Vec::new();
            {
                let mut lanes = registration.ram.port_weights();
                for (lane, sums) in [low, high].into_iter().enumerate() {
                    let (_, _, omega) = lanes
                        .next()
                        .filter(|(_, offset, _)| *offset == lane)
                        .ok_or_else(shape)?;
                    ram.extend(tables(omega, sums)?);
                }
            }
            let share = 0..ram.len();
            members.push(Box::new(
                BridgeMember::gather(ram, registration.ram.source, registration.ram.value)
                    .map_err(error)?
                    .with_shares(vec![share]),
            ));
            run.registrations.0.push(registration);
        }
        kernels.apply_state(HostMembers {
            group: MemberGroup::StraddlePrefix,
            members,
        });
        Ok(run)
    }

    pub fn cycles<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        family: Option<&FamilyWitness>,
        log_t: usize,
        slot_point: &[F128],
    ) -> ResultOf<Option<CycleRegistration>> {
        if self.registrations.0.is_empty() {
            return Ok(None);
        }
        let _span = tracing::info_span!("bitz.bridge.straddle_cycles").entered();
        let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::StraddlePrefix));
        let family = family.ok_or_else(shape)?;
        let witness = family.straddle_witness.as_deref().ok_or_else(shape)?;
        let r_bit = slot_point.get(..6).ok_or_else(shape)?;
        let first = outcomes.first().ok_or_else(shape)?;
        self.alpha = first.coefficient;
        if outcomes.len() != 2 * self.registrations.0.len()
            || outcomes
                .iter()
                .any(|o| o.point != r_bit || o.coefficient != self.alpha)
        {
            return Err(shape());
        }
        self.target = Some(*first.exit_fields.first().ok_or_else(shape)?);
        let r_bit_eq = equality_table(r_bit).map_err(|_| shape())?;
        let sources: Vec<_> = self
            .registrations
            .0
            .iter()
            .map(|r| r.trace.source)
            .collect();
        let plan = self.registrations.plan();
        let native = NativeColumns::new(witness, log_t, &sources, plan.reads())?;
        let trace = 1usize << log_t;
        let alpha = self.alpha;
        let built = self
            .registrations
            .0
            .par_iter()
            .zip(outcomes.as_chunks::<2>().0.par_iter())
            .map(|(registration, [source, ram])| {
                let records = &family.straddles[registration.slot];
                let reads = &family.straddle_reads[registration.slot];
                let live = reads.len();
                if records.len() != live {
                    return Err(shape());
                }
                let mut rank = 0;
                let mut tile_ranges = Vec::with_capacity(registration.trace.omega.term_count());
                let mut tile_meta = Vec::with_capacity(registration.trace.omega.term_count());
                let mut max_point: &[F128] = &[];
                for tensor in registration.trace.omega.table_tensors() {
                    if tensor.start() != rank
                        || tensor.low_log() != 0
                        || tensor.table().len() != 1 << WORD_BITS
                        || !tensor.fits(registration.geometry.records)
                    {
                        return Err(shape());
                    }
                    let bits = tensor.point().len();
                    let end = u32::try_from(bits)
                        .ok()
                        .and_then(|b| 1usize.checked_shl(b))
                        .and_then(|len| rank.checked_add(len))
                        .filter(|&end| end <= live)
                        .ok_or_else(shape)?;
                    if bits > max_point.len() {
                        max_point = tensor.point();
                    }
                    let scale = tensor.coefficient
                        * tensor
                            .table()
                            .iter()
                            .zip(&r_bit_eq)
                            .map(|(&a, &b)| a * b)
                            .sum::<F128>();
                    tile_ranges.push(rank..end);
                    tile_meta.push((bits, scale));
                    rank = end;
                }
                if rank != live
                    || registration
                        .trace
                        .omega
                        .table_tensors()
                        .iter()
                        .any(|t| !max_point.starts_with(t.point()))
                {
                    return Err(shape());
                }
                let (cycles, unscaled) = if live == 0 {
                    (Vec::new(), Vec::new())
                } else {
                    const CHUNK: usize = 4096;
                    let prefix_eq = PrefixEq::new(max_point).map_err(error)?;
                    let mut cycles = vec![0usize; live];
                    let mut unscaled = vec![F128::zero(); live];
                    cycles
                        .par_chunks_mut(CHUNK)
                        .zip(unscaled.par_chunks_mut(CHUNK))
                        .enumerate()
                        .try_for_each(|(chunk, (cyc_out, w_out))| {
                            let start = chunk * CHUNK;
                            let end = start + cyc_out.len();
                            let mut tile = tile_ranges.partition_point(|r| r.end <= start);
                            let mut pos = start;
                            while pos < end {
                                let range = &tile_ranges[tile];
                                let seg_end = end.min(range.end);
                                let (bits, scale) = tile_meta[tile];
                                prefix_eq.prefix(bits).try_for_each(
                                    pos - range.start..seg_end - range.start,
                                    scale,
                                    |local, weight| {
                                        let rank = range.start + local;
                                        let cycle = records[rank].cycle;
                                        if cycle >= trace || reads[rank].ordinal >= live {
                                            return Err(shape());
                                        }
                                        cyc_out[rank - start] = cycle;
                                        w_out[rank - start] = weight;
                                        Ok(())
                                    },
                                )?;
                                pos = seg_end;
                                tile += 1;
                            }
                            Ok::<_, BinaryJoltProverError>(())
                        })?;
                    (cycles, unscaled)
                };
                let support = if alpha.is_zero() || live == 0 {
                    CycleSupport::default()
                } else {
                    gather_runs(&cycles, &tile_ranges, |rank, sums| {
                        sums[0] += alpha * unscaled[rank];
                    })
                    .map_err(error)?
                };
                let weight = SparseCycleColumn::from_support(log_t, support)
                    .map_err(SumcheckError::backend)
                    .map_err(ProverError::from)?;
                let pushed = PushedRead::from_checked(Arc::new(cycles), unscaled);
                Ok((source.residual(), ram.residual(), weight, pushed))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut weights = Vec::with_capacity(built.len());
        let mut pushed = Vec::with_capacity(built.len());
        let mut residual = F128::default();
        for (src_res, ram_res, weight, read) in built {
            residual += src_res;
            self.ram_residual += ram_res;
            weights.push(weight);
            pushed.push(read);
        }
        let completion = Arc::new(CycleCompletion::default());
        let terms = RegisterCycleTerms {
            columns: native.sources,
            weights,
            reads: native.reads,
            completion: Arc::clone(&completion),
            r_bit: r_bit.to_vec(),
            projection: None,
            extra_weights: None,
        };
        Ok(Some(CycleRegistration::new(
            terms,
            NativeCycles::new(completion, log_t, residual, pushed, None, Vec::new()),
            GatherReads::scalar(&self.registrations),
        )))
    }

    pub fn append_memory(
        &self,
        family: Option<&FamilyWitness>,
        slot_point: &[F128],
        memory: &mut Option<RamMemoryRead<F128>>,
        include_words: bool,
    ) -> ResultOf<()> {
        if self.registrations.0.is_empty() {
            return Ok(());
        }
        let target = self.target.ok_or_else(shape)?;
        let family = family.ok_or_else(shape)?;
        let r_bit = slot_point.get(..WORD_BITS).ok_or_else(shape)?;
        let memory = memory.get_or_insert_with(|| RamMemoryRead {
            target,
            ..Default::default()
        });
        if !include_words {
            return Ok(());
        }
        let words = &mut memory.words;
        let start = words.len();
        let count = family
            .straddle_reads
            .iter()
            .map(|reads| 2 * reads.len())
            .sum::<usize>();
        words.resize(start + count, RamMemoryWord::default());
        let mut remaining = &mut words[start..];
        for registration in &self.registrations.0 {
            let reads = &family.straddle_reads[registration.slot];
            let (destination, rest) = remaining
                .split_at_mut_checked(2 * reads.len())
                .ok_or_else(shape)?;
            remaining = rest;
            project_memory(registration, reads, r_bit, self.alpha, destination)?;
        }
        if !remaining.is_empty() {
            return Err(shape());
        }
        Ok(())
    }

    pub fn finish<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        transcript: &mut impl PreparedTranscript,
    ) -> ResultOf<()> {
        if !self.registrations.0.is_empty() {
            let piece = kernels.apply_state(TakeGatherPiece(GatherSource::Scalar));
            let (_, fields) = piece.ok_or_else(shape)?;
            self.bound = self.registrations.bind(&ClearDomain, &fields, transcript)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::bridge::sources::{prefix_weights, projection::cycle::TILE_SCRATCH};
    use crate::stages::link::ports::straddle_record;
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_verifier::bitz::bridge::claims::{SourceGather, SourceId};
    use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortGeometry, PortProvider};
    use binary_jolt_verifier::bitz::bridge::weights::OmegaTensor;
    use binary_jolt_verifier::points::eq_index;
    use std::error::Error;

    fn element(i: usize) -> F128 {
        F128::from_raw(19 + i as u128 * 0x1234_5679)
    }

    fn check_tiles(slot: usize, m: usize, logs: &[usize]) -> Result<(), Box<dyn Error>> {
        let kind = Family::ALL[slot];
        let records: Vec<_> = (0..m).map(element).collect();
        let theta: Vec<_> = (0..6 + slot).map(|i| element(40 + i)).collect();
        let delta = equality_table(&theta)?;
        let live = logs.iter().map(|log| 1usize << log).sum::<usize>();
        let mut maps = [Vec::new(), Vec::new(), Vec::new()];
        let mut reads = Vec::new();
        let mut rows = Vec::new();
        let mut expected = vec![F128::default(); 3 + slot];
        for (class, &log) in logs.iter().enumerate() {
            let start = reads.len();
            let high = eq_index(&records[log..], start >> log)?;
            for (i, map) in maps.iter_mut().enumerate() {
                let bits = std::array::from_fn(|b| element(100 + 20 * class + 6 * i + b));
                map.push(
                    OmegaTensor::word_window(start, records[..log].to_vec(), &bits)?.scaled(high),
                );
            }
            for rank in start..start + (1 << log) {
                let ordinal = live - rank - 1;
                let old = [1 << (rank % 64), 1 << ((rank + 23) % 64)];
                let source = 1 << ((rank + 43) % 64);
                let row = straddle_record(kind, class, ordinal, 0, old, source);
                let weight = eq_index(&records, rank)?;
                for (i, word) in [source, old[0], old[1]].into_iter().enumerate() {
                    expected[i] += weight * maps[i][class].table()[word.trailing_zeros() as usize];
                }
                for (_, lanes) in &row.words {
                    for (lane, &word) in lanes.iter().enumerate() {
                        for bit in 0..64 {
                            if word >> bit & 1 != 0 {
                                expected[3] += weight * delta[64 * lane + bit];
                            }
                        }
                    }
                }
                reads.push(StraddleRead {
                    ordinal,
                    old,
                    source,
                });
                rows.push(row);
            }
        }
        let [trace, low, high] = maps;
        let point = ValuePoint {
            slot,
            records,
            theta,
            terms: [
                Omega::tensors(trace)?,
                Omega::tensors(low)?,
                Omega::tensors(high)?,
            ],
        };
        let largest = logs[0];
        let scratch = (1 << (largest / 2)) + (1 << largest.div_ceil(2));
        TILE_SCRATCH.set(0);
        let reference = fold_tiles(&point, &reads, &rows, false)?;
        assert_eq!(reference.0, expected);
        assert_eq!(fold_tiles(&point, &reads, &rows, true)?, reference);
        assert_eq!(TILE_SCRATCH.get(), scratch);

        let provider = [PortProvider::StraddleLoad, PortProvider::StraddleStore][slot];
        let mut ram = OffsetGather::new(SourceId::RamPre);
        let [trace, low, high] = point.terms;
        ram.add_port_weight(provider, 0, element(82), &low)?;
        ram.add_port_weight(provider, 1, element(83), &high)?;
        let registration = Registration {
            slot,
            trace: SourceGather {
                source: [SourceId::RdOut, SourceId::RdPreValue][slot],
                value: expected[0],
                omega: trace,
            },
            ram,
            committed: Vec::new(),
            geometry: PortGeometry {
                provider,
                ports: 1,
                words: 2,
                lane_bits: 1,
                records: m,
            },
        };
        let alpha = element(84);
        let r_bit = [element(85); WORD_BITS];
        let mut words = vec![RamMemoryWord::default(); 2 * live];
        TILE_SCRATCH.set(0);
        project_memory(&registration, &reads, &r_bit, alpha, &mut words)?;
        assert_eq!(TILE_SCRATCH.get(), scratch);
        for (_, lane, omega) in registration.ram.port_weights() {
            let reference = prefix_weights(omega, m, &r_bit, live)?;
            for (read, weight) in reads.iter().zip(reference) {
                let id = (provider.family(), read.ordinal, 0, lane);
                assert_eq!(words[2 * read.ordinal + lane], (id, alpha * weight));
            }
        }
        Ok(())
    }

    // keep: (b) tile scratch scales with the largest live window, even at sparse capacity.
    #[test]
    fn straddle_stream_matches_dense_weights_with_bounded_scratch() -> Result<(), Box<dyn Error>> {
        for slot in 0..2 {
            check_tiles(slot, 11, &[11])?;
            check_tiles(slot, 14, &[13, 5])?;
            check_tiles(slot, 24, &[5])?;
            check_tiles(slot, 10, &[8, 7, 5, 0])?;
        }
        Ok(())
    }
}
