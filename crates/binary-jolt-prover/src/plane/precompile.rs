//! Family row positions retained by the authoritative witness replay.

use super::{
    BinaryJoltWitness, BinaryWitnessView, CommittedBits, InitialRam, NativePrefix, WitnessBits,
    WitnessTrace,
};
#[cfg(all(test, feature = "test-utils"))]
use super::{DigitWord, Witness};
use crate::error::{PrecompileReplayError, PrecompileStream};
use crate::family::DeviceSidecars;
use binary_jolt_arith::{BytecodeRow, MemoryCall, MemoryFamily, Mode, Variant};
use binary_jolt_isa::{GfPairWords, PortCall};
use binary_jolt_verifier::points::WordLift;
use jolt_field::F128;
use jolt_kernels::KernelError;
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ReplayCounts {
    advice: usize,
    gf: usize,
    carryless: usize,
    keccak_calls: usize,
    keccak_lanes: usize,
    bigint_calls: usize,
    bigint_lanes: usize,
}

/// The device flag links read Fetched::Advice from the native trace.
/// Only a host reader needs the ordered union of the three replay streams.
#[derive(Clone, Debug)]
enum Advice {
    Host(Vec<usize>),
    Resident,
    Device(Arc<DeviceSidecars>, OnceLock<Vec<usize>>),
}

impl Default for Advice {
    fn default() -> Self {
        Self::Host(Vec::new())
    }
}

impl PartialEq for Advice {
    fn eq(&self, other: &Self) -> bool {
        self.positions() == other.positions()
    }
}

impl Eq for Advice {}

impl Advice {
    fn positions(&self) -> &[usize] {
        match self {
            Self::Host(rows) => rows,
            Self::Resident => &[],
            Self::Device(input, cache) => cache.get_or_init(|| {
                let mut rows: Vec<_> = input
                    .m_ops
                    .retained()
                    .into_iter()
                    .flatten()
                    .map(|op| op.cycle as usize)
                    .chain(input.binary_ops.iter().map(|op| op.cycle as usize))
                    .chain(input.port_calls.iter().map(|call| call.cycle as usize))
                    .collect();
                rows.sort_unstable();
                rows
            }),
        }
    }

    fn extend(&mut self, cycles: impl IntoIterator<Item = usize>) {
        match self {
            Self::Host(rows) => rows.extend(cycles),
            Self::Resident => {}
            Self::Device(..) => {
                let mut rows = self.positions().to_vec();
                rows.extend(cycles);
                *self = Self::Host(rows);
            }
        }
    }
}

fn ordered<T: Sync>(
    rows: &[T],
    cycle: impl Fn(&T) -> u32 + Sync,
) -> Result<(), PrecompileReplayError> {
    if let Some([prev, next]) = rows
        .par_windows(2)
        .find_first(|w| cycle(&w[0]) >= cycle(&w[1]))
    {
        return Err(PrecompileReplayError::Order {
            stream: PrecompileStream::Advice,
            previous: cycle(prev) as usize,
            cycle: cycle(next) as usize,
        });
    }
    Ok(())
}

/// Each chunk walks only the other stream's overlapping range.
fn disjoint<T: Sync, U: Sync>(
    left: &[T],
    right: &[U],
    a: impl Fn(&T) -> u32 + Sync,
    b: impl Fn(&U) -> u32 + Sync,
) -> Result<(), PrecompileReplayError> {
    if right.is_empty() {
        return Ok(());
    }
    let collision = left.par_chunks(4096).find_map_first(|chunk| {
        let mut at = right.partition_point(|r| b(r) < a(&chunk[0]));
        for item in chunk {
            let cycle = a(item);
            while b(right.get(at)?) < cycle {
                at += 1;
            }
            if b(&right[at]) == cycle {
                return Some(cycle as usize);
            }
        }
        None
    });
    if let Some(cycle) = collision {
        return Err(PrecompileReplayError::Order {
            stream: PrecompileStream::Advice,
            previous: cycle,
            cycle,
        });
    }
    Ok(())
}

/// Ordered positions from replay, including empty families.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrecompileCycles {
    /// Every cycle that fetched an `ADVICE` row, the support of `Advice`.
    advice: Advice,
    gf: Vec<(usize, u8)>,
    gf_pairs: Vec<GfPairWords>,
    carryless: Vec<(usize, u8)>,
    keccak_calls: Vec<usize>,
    keccak_lanes: Vec<(usize, u16)>,
    bigint_calls: Vec<usize>,
    bigint_lanes: Vec<(usize, u16)>,
    // Count fetched rows during replay independently of the lengths of the lists.
    counts: ReplayCounts,
}

impl PrecompileCycles {
    pub(crate) fn from_device_sidecars(
        cycles: usize,
        sidecars: &Arc<DeviceSidecars>,
    ) -> Result<Self, PrecompileReplayError> {
        let mut out = Self::default();
        let (m, binary, ports) = (
            sidecars.m_ops.retained().unwrap_or_default(),
            &sidecars.binary_ops,
            &sidecars.port_calls,
        );
        let resident = sidecars.m_ops.resident_counts();
        let advice = resident
            .into_iter()
            .flatten()
            .copied()
            .chain(sidecars.resident_bigint_counts.map(u64::from))
            .try_fold(m.len() + binary.len() + ports.len(), |n, count| {
                n.checked_add(usize::try_from(count).ok()?)
            })
            .filter(|&n| n <= cycles)
            .ok_or(PrecompileReplayError::Row {
                stream: PrecompileStream::Advice,
                cycle: cycles,
            })?;
        ordered(m, |op| op.cycle)?;
        ordered(binary, |op| op.cycle)?;
        ordered(ports, |call| call.cycle)?;
        if let Some(op) = m.last().filter(|op| op.cycle as usize >= cycles) {
            return Err(PrecompileReplayError::Row {
                stream: PrecompileStream::Advice,
                cycle: op.cycle as usize,
            });
        }
        for op in &sidecars.binary_ops {
            let cycle = op.cycle as usize;
            if cycle >= cycles || op.flavour > 2 {
                return Err(PrecompileReplayError::Row {
                    stream: if op.kind == 1 {
                        PrecompileStream::Gf
                    } else {
                        PrecompileStream::Carryless
                    },
                    cycle,
                });
            }
            match op.kind {
                0 => out.carryless.push((cycle, op.flavour)),
                1 => {
                    out.gf.push((cycle, op.flavour));
                    out.gf_pairs.push(GfPairWords {
                        cycle: u64::from(op.cycle),
                        rs1_hi: op.rs1_hi,
                        rs2_hi: op.rs2_hi,
                        rd_hi_pre: op.rd_hi_pre,
                        rd_hi_post: op.rd_hi_post,
                    });
                }
                _ => {
                    return Err(PrecompileReplayError::Row {
                        stream: PrecompileStream::Gf,
                        cycle,
                    });
                }
            }
        }
        for call in &sidecars.port_calls {
            let cycle = call.cycle as usize;
            let decoded = PortCall::from_advice_code(u32::from(call.advice_code)).ok_or(
                PrecompileReplayError::Row {
                    stream: PrecompileStream::KeccakCall,
                    cycle,
                },
            )?;
            if cycle >= cycles {
                return Err(PrecompileReplayError::Row {
                    stream: PrecompileStream::Advice,
                    cycle,
                });
            }
            match decoded {
                PortCall::Keccak(_) => out.keccak_calls.push(cycle),
                PortCall::Bigint(_) => out.bigint_calls.push(cycle),
            }
        }
        disjoint(ports, m, |call| call.cycle, |op| op.cycle)?;
        disjoint(binary, m, |op| op.cycle, |op| op.cycle)?;
        disjoint(binary, ports, |op| op.cycle, |call| call.cycle)?;
        out.counts = ReplayCounts {
            advice,
            gf: out.gf.len(),
            carryless: out.carryless.len(),
            keccak_calls: out.keccak_calls.len(),
            keccak_lanes: 0,
            bigint_calls: out.bigint_calls.len(),
            bigint_lanes: 0,
        };
        out.advice =
            if resident.is_some() || sidecars.resident_bigint_counts.iter().any(|&n| n != 0) {
                Advice::Resident
            } else {
                Advice::Device(Arc::clone(sidecars), OnceLock::new())
            };
        Ok(out)
    }

    pub(crate) fn record(&mut self, cycle: usize, row: &BytecodeRow) {
        if row.variant == Some(Variant::ADVICE) {
            self.counts.advice += 1;
            self.advice.extend([cycle]);
        }
        match row.mode {
            Some(Mode::Gf(flavour)) => {
                self.counts.gf += 1;
                self.gf.push((cycle, flavour));
            }
            Some(Mode::Cl(flavour)) => {
                self.counts.carryless += 1;
                self.carryless.push((cycle, flavour));
            }
            Some(Mode::Mul(_)) | None => {}
        }
        match row.call {
            Some(MemoryCall::Keccak(_)) => {
                self.counts.keccak_calls += 1;
                self.keccak_calls.push(cycle);
            }
            Some(MemoryCall::Bigint(_)) => {
                self.counts.bigint_calls += 1;
                self.bigint_calls.push(cycle);
            }
            None => {}
        }
        if let Some(tag) = row.tag {
            match MemoryFamily::from_kind(tag.family) {
                Some(MemoryFamily::Keccak) => {
                    self.counts.keccak_lanes += 1;
                    self.keccak_lanes.push((cycle, tag.tag));
                }
                Some(MemoryFamily::Bigint) => {
                    self.counts.bigint_lanes += 1;
                    self.bigint_lanes.push((cycle, tag.tag));
                }
                None => {}
            }
        }
    }

    pub(crate) fn with_capacity_for<'a>(chunks: impl Iterator<Item = &'a Self>) -> Self {
        let mut counts = ReplayCounts::default();
        let mut gf_pairs = 0;
        for chunk in chunks {
            counts.advice += chunk.advice().len();
            counts.gf += chunk.gf.len();
            gf_pairs += chunk.gf_pairs.len();
            counts.carryless += chunk.carryless.len();
            counts.keccak_calls += chunk.keccak_calls.len();
            counts.keccak_lanes += chunk.keccak_lanes.len();
            counts.bigint_calls += chunk.bigint_calls.len();
            counts.bigint_lanes += chunk.bigint_lanes.len();
        }
        Self {
            advice: Advice::Host(Vec::with_capacity(counts.advice)),
            gf: Vec::with_capacity(counts.gf),
            gf_pairs: Vec::with_capacity(gf_pairs),
            carryless: Vec::with_capacity(counts.carryless),
            keccak_calls: Vec::with_capacity(counts.keccak_calls),
            keccak_lanes: Vec::with_capacity(counts.keccak_lanes),
            bigint_calls: Vec::with_capacity(counts.bigint_calls),
            bigint_lanes: Vec::with_capacity(counts.bigint_lanes),
            counts: ReplayCounts::default(),
        }
    }

    pub(crate) fn append(&mut self, other: Self) {
        self.counts.advice += other.counts.advice;
        self.counts.gf += other.counts.gf;
        self.counts.carryless += other.counts.carryless;
        self.counts.keccak_calls += other.counts.keccak_calls;
        self.counts.keccak_lanes += other.counts.keccak_lanes;
        self.counts.bigint_calls += other.counts.bigint_calls;
        self.counts.bigint_lanes += other.counts.bigint_lanes;
        self.advice.extend(other.advice().iter().copied());
        self.gf.extend(other.gf);
        self.gf_pairs.extend(other.gf_pairs);
        self.carryless.extend(other.carryless);
        self.keccak_calls.extend(other.keccak_calls);
        self.keccak_lanes.extend(other.keccak_lanes);
        self.bigint_calls.extend(other.bigint_calls);
        self.bigint_lanes.extend(other.bigint_lanes);
    }

    pub(crate) fn advice(&self) -> &[usize] {
        self.advice.positions()
    }

    pub(crate) fn gf(&self) -> &[(usize, u8)] {
        &self.gf
    }

    pub(crate) fn record_gf_words(&mut self, words: GfPairWords) {
        self.gf_pairs.push(words);
    }

    pub(crate) fn gf_pairs(&self) -> &[GfPairWords] {
        &self.gf_pairs
    }

    pub(crate) fn carryless(&self) -> &[(usize, u8)] {
        &self.carryless
    }

    pub(crate) fn keccak_calls(&self) -> &[usize] {
        &self.keccak_calls
    }

    pub(crate) fn keccak_lanes(&self) -> &[(usize, u16)] {
        &self.keccak_lanes
    }

    pub(crate) fn bigint_calls(&self) -> &[usize] {
        &self.bigint_calls
    }

    pub(crate) fn bigint_lanes(&self) -> &[(usize, u16)] {
        &self.bigint_lanes
    }

    /// The shared bytecode tag column has one entry for each memory lane.
    pub(crate) fn tagged_lanes(&self) -> impl Iterator<Item = (MemoryFamily, usize, u16)> + '_ {
        let mut keccak = self.keccak_lanes.iter().copied().peekable();
        let mut bigint = self.bigint_lanes.iter().copied().peekable();
        std::iter::from_fn(move || {
            let (family, lane) = match (keccak.peek(), bigint.peek()) {
                (Some(first), Some(second)) if first.0 < second.0 => {
                    (MemoryFamily::Keccak, keccak.next())
                }
                (_, Some(_)) => (MemoryFamily::Bigint, bigint.next()),
                (_, None) => (MemoryFamily::Keccak, keccak.next()),
            };
            lane.map(|(cycle, tag)| (family, cycle, tag))
        })
    }

    pub(crate) fn check_coverage(&self) -> Result<(), PrecompileReplayError> {
        for (stream, expected, found) in [
            (
                PrecompileStream::Advice,
                self.counts.advice,
                self.advice().len(),
            ),
            (PrecompileStream::Gf, self.counts.gf, self.gf.len()),
            (
                PrecompileStream::Carryless,
                self.counts.carryless,
                self.carryless.len(),
            ),
            (
                PrecompileStream::KeccakCall,
                self.counts.keccak_calls,
                self.keccak_calls.len(),
            ),
            (
                PrecompileStream::KeccakLane,
                self.counts.keccak_lanes,
                self.keccak_lanes.len(),
            ),
            (
                PrecompileStream::BigintCall,
                self.counts.bigint_calls,
                self.bigint_calls.len(),
            ),
            (
                PrecompileStream::BigintLane,
                self.counts.bigint_lanes,
                self.bigint_lanes.len(),
            ),
        ] {
            if found != expected {
                return Err(PrecompileReplayError::Coverage {
                    stream,
                    expected,
                    found,
                });
            }
        }
        Ok(())
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn edit_positions(
        &mut self,
        edit: impl FnOnce(
            &mut Vec<(usize, u8)>,
            &mut Vec<(usize, u8)>,
            &mut Vec<usize>,
            &mut Vec<(usize, u16)>,
        ),
    ) {
        edit(
            &mut self.gf,
            &mut self.carryless,
            &mut self.keccak_calls,
            &mut self.keccak_lanes,
        );
    }
}

#[cfg(all(test, feature = "test-utils"))]
impl<D: DigitWord> Witness<D> {
    pub(crate) fn copy_precompile_positions_from(&mut self, source: &Witness<impl DigitWord>) {
        self.precompile_cycles.clone_from(&source.precompile_cycles);
    }
}

impl<'a> BinaryWitnessView<'a> {
    /// Ordered (cycle, flavour) pairs for a device router's carryless link.
    pub fn carryless_calls(self) -> Option<&'a [(usize, u8)]> {
        self.precompile_cycles().map(PrecompileCycles::carryless)
    }

    /// Ordered (cycle, flavour) pairs for a device router's GF multiply link.
    pub fn gf_calls(self) -> Option<&'a [(usize, u8)]> {
        self.precompile_cycles().map(PrecompileCycles::gf)
    }

    /// Ordered high-register pair words for a device router's GF multiply link.
    pub fn gf_pairs(self) -> Option<&'a [GfPairWords]> {
        self.precompile_cycles().map(PrecompileCycles::gf_pairs)
    }

    pub(crate) fn high_increments(
        self,
        r_bit: &[F128],
    ) -> Result<Vec<(usize, F128)>, KernelError<F128>> {
        let pairs = self
            .precompile_cycles()
            .ok_or(KernelError::InvariantViolation {
                reason: "occupied Xgf128 requires captured high words",
            })?
            .gf_pairs();
        let lift = WordLift::new(r_bit).map_err(KernelError::backend)?;
        Ok(pairs
            .iter()
            .map(|pair| (pair.cycle as usize, lift.evaluate(pair.high_increment())))
            .collect())
    }

    /// Family positions recorded during witness replay. Device traces carry
    /// their own record source and low-level column fixtures may omit it.
    pub(crate) fn precompile_cycles(self) -> Option<&'a PrecompileCycles> {
        self.precompile_cycles
    }
}

impl BinaryJoltWitness {
    /// The width-independent view that kernel preparers borrow.
    pub(crate) fn view(&self) -> BinaryWitnessView<'_> {
        let (precompile_cycles, replay_constant_tail) = match &self.trace {
            WitnessTrace::Narrow(witness) => (
                witness.precompile_cycles.as_deref(),
                witness.replay_constant_tail,
            ),
            WitnessTrace::Wide(witness) => (
                witness.precompile_cycles.as_deref(),
                witness.replay_constant_tail,
            ),
        };
        let cycles = self.cycle_count();
        let native_rows = cycles << self.layout.log_sheets();
        let bits = match &self.bits {
            CommittedBits::FamilyFromCanonical(backing) if backing.len() > native_rows => {
                WitnessBits::NativePrefix(NativePrefix {
                    backing,
                    rows: &backing[..native_rows],
                })
            }
            CommittedBits::Canonical(_)
            | CommittedBits::FamilyFromCanonical(_)
            | CommittedBits::Supplied(_) => WitnessBits::Host(&self.bits),
        };
        let config = self.layout.configuration();
        BinaryWitnessView {
            binary_witness: (config.xgf128() || config.zbc()).then_some(self),
            #[cfg(test)]
            fetch_counts: self.id.fetch_counts(),
            layout: &self.layout,
            bytecode: self.bytecode.bytecode(),
            bits,
            canonical_rows: self.bits.has_replayed_words(),
            has_family_columns: self.bits.has_family_columns(),
            cycle_count: cycles,
            replay_constant_tail,
            variant_cycles: Some(&self.variant_cycles),
            precompile_cycles,
            #[cfg(feature = "test-utils")]
            precompile_records: self.precompile_records.as_ref(),
            initial_ram: InitialRam::Shared(&self.initial_ram),
            ram_ports: &self.ram_ports,
            initial_registers: &self.initial_registers,
            final_ram: &self.final_ram,
            final_pc: self.final_pc,
            device_port_calls: None,
            device_exec_id: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PrecompileCycles;
    use binary_jolt_arith::{BytecodeRow, KeccakCall, MemoryCall, Mode, Variant};

    // keep: (b) a port call row, an ADVICE row without a mode, is in the Advice support (rf-e2-pr22a review d8a F3)
    #[test]
    fn advice_support_is_every_fetched_advice_row() {
        let advice = |mode, call| BytecodeRow {
            variant: Some(Variant::ADVICE),
            mode,
            call,
            ..BytecodeRow::default()
        };
        let mut cycles = PrecompileCycles::default();
        cycles.record(3, &advice(Some(Mode::Gf(0)), None));
        cycles.record(4, &BytecodeRow::default());
        cycles.record(
            7,
            &advice(None, Some(MemoryCall::Keccak(KeccakCall::KeccakF))),
        );
        assert_eq!(cycles.advice(), [3, 7]);
    }
}
