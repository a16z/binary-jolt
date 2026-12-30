#[cfg(test)]
use super::identity::FetchCounts;
use super::{BinaryJoltWitness, PrecompileCycles, SharedWords, WitnessBits, WitnessId};
use crate::continuation::capacity::CapacityPolicy;
use crate::error::BinaryJoltProverError;
use crate::family::{DevicePortCall, DeviceRecords, DeviceSidecars, DeviceStraddle};
use crate::key::StaticBytecode;
use binary_jolt_arith::keccak::KeccakPartition;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{BitsRow, Bytecode, Layout, TraceExponent, Variant, WORD_BYTES};
use binary_jolt_isa::{PortCall, PortCycle};
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortError, RamPortId, RamPortWord};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::{BytecodeView, TraceShape};
use binary_jolt_kernels::source::TraceDecodePlan;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::statement::LOG_T_MAX;
use common::jolt_device::MemoryLayout;
use jolt_field::F128;
use jolt_kernels::KernelError;
use jolt_utils::par_concat;
use rayon::prelude::*;
use std::{iter::Chain, slice::Iter, sync::Arc};

/// Borrowed initial memory; device trace shares the immutable image and checked input
/// words instead of cloning them into a per-proof sparse mirror.
#[derive(Clone, Copy)]
pub enum InitialRam<'a> {
    /// A host witness's words, which a proof state binds by identity.
    Shared(&'a SharedWords),
    Host(&'a [(u64, u64)]),
    Split {
        input: &'a [(u64, u64)],
        image: &'a [(u64, u64)],
    },
}
type InitialRamIter<'a> = Chain<Iter<'a, (u64, u64)>, Iter<'a, (u64, u64)>>;

impl<'a> InitialRam<'a> {
    pub fn len(self) -> usize {
        let [a, b] = self.parts();
        a.len() + b.len()
    }
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
    pub(crate) fn parts(self) -> [&'a [(u64, u64)]; 2] {
        match self {
            Self::Shared(words) => [words, &[]],
            Self::Host(words) => [words, &[]],
            Self::Split { input, image } => [input, image],
        }
    }
    pub fn iter(self) -> InitialRamIter<'a> {
        let [a, b] = self.parts();
        a.iter().chain(b.iter())
    }
    pub(crate) fn host(self) -> Result<&'a [(u64, u64)], KernelError<F128>> {
        match self {
            Self::Shared(words) => Ok(words),
            Self::Host(words) => Ok(words),
            Self::Split { .. } => Err(KernelError::InvariantViolation {
                reason: "device initial memory requested a host sparse mirror",
            }),
        }
    }
    pub(crate) fn shared(self) -> Result<&'a SharedWords, KernelError<F128>> {
        match self {
            Self::Shared(words) => Ok(words),
            Self::Host(_) | Self::Split { .. } => Err(KernelError::InvariantViolation {
                reason: "scoped RAM requires a host witness's initial memory",
            }),
        }
    }
}
impl<'a> IntoIterator for InitialRam<'a> {
    type Item = &'a (u64, u64);
    type IntoIter = InitialRamIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// One-use execution identity binding a planned chunk, its device executor
/// output, its [`DeviceChunkWitness`], and the backend's pending arena claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceExecId {
    pub plan_token: u64,
    pub cut: u32,
    pub program: [u8; 32],
    pub arena_generation: u64,
}

/// The width-independent part of a witness that kernel preparers borrow.
#[derive(Clone, Copy)]
pub struct BinaryWitnessView<'a> {
    pub(crate) binary_witness: Option<&'a BinaryJoltWitness>,
    #[cfg(test)]
    pub(crate) fetch_counts: &'a FetchCounts,
    pub(crate) layout: &'a Layout,
    pub(crate) bytecode: &'a Arc<Bytecode>,
    pub(crate) bits: WitnessBits<'a>,
    pub(crate) canonical_rows: bool,
    pub(crate) has_family_columns: bool,
    pub(crate) cycle_count: usize,
    pub(crate) replay_constant_tail: Option<usize>,
    pub(crate) variant_cycles: Option<&'a [u64; Variant::SELECTOR_ROWS]>,
    pub(crate) precompile_cycles: Option<&'a PrecompileCycles>,
    #[cfg(feature = "test-utils")]
    pub(crate) precompile_records: Option<&'a Arc<ExecutionRecords>>,
    pub(crate) initial_ram: InitialRam<'a>,
    pub(crate) ram_ports: &'a RamPortEvents,
    pub(crate) initial_registers: &'a [u64],
    pub(crate) final_ram: &'a Arc<Vec<u64>>,
    pub(crate) final_pc: u64,
    pub(crate) device_straddles: Option<&'a [DeviceStraddle]>,
    pub(crate) device_port_calls: Option<&'a DeviceRecords>,
    pub(crate) device_exec_id: Option<&'a DeviceExecId>,
}
impl<'a> BinaryWitnessView<'a> {
    pub(crate) fn host_bits(self) -> Result<&'a [BitsRow], BinaryJoltProverError> {
        self.bits
            .host_rows()
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))
    }
    /// Number of execution cycles, independent of the committed table height.
    pub fn cycle_count(self) -> usize {
        self.cycle_count
    }

    /// The checked port events used to replay this witness.
    pub fn ram_port_events(self) -> &'a RamPortEvents {
        self.ram_ports
    }

    /// Committed-column and address geometry.
    pub fn layout(self) -> &'a Layout {
        self.layout
    }

    /// Public fetched table shared with preprocessing.
    pub fn bytecode(self) -> &'a Arc<Bytecode> {
        self.bytecode
    }

    /// Native sheet-major committed rows, excluding family growth sheets.
    pub fn bits(self) -> Result<&'a [BitsRow], KernelError<F128>> {
        self.bits.host_rows()
    }

    /// Increasing nonzero initial RAM words; all omitted words start at zero.
    pub fn initial_ram(self) -> InitialRam<'a> {
        self.initial_ram
    }

    /// Dense RAM after the final XOR update, with exactly `2^log_K_ram` words.
    pub fn final_ram(self) -> &'a [u64] {
        self.final_ram
    }

    /// Successor after the final cycle; it names a valid bytecode row.
    pub fn final_pc(self) -> u64 {
        self.final_pc
    }

    /// Compact straddle sidecars when this view comes from a [`DeviceChunkWitness`].
    pub fn device_straddles(self) -> Option<&'a [DeviceStraddle]> {
        self.device_straddles
    }

    /// Decoded port calls when this view comes from a [`DeviceChunkWitness`].
    pub fn device_port_calls(self) -> Option<&'a [PortCycle]> {
        self.device_port_calls.map(DeviceRecords::decoded)
    }

    /// Call identities without materializing per-port word vectors.
    pub fn device_call_headers(self) -> Option<&'a [DevicePortCall]> {
        self.device_port_calls
            .map(|r| r.sidecars.port_calls.as_slice())
    }

    /// One-use execution identity when this view comes from a device-executed chunk.
    pub fn device_exec_id(self) -> Option<DeviceExecId> {
        self.device_exec_id.copied()
    }
}

/// Metadata and compact executor sidecars for constructing a [`DeviceChunkWitness`].
pub struct DeviceChunkInputs {
    pub layout: Layout,
    pub bytecode: StaticBytecode,
    pub cycles: usize,
    pub constant_tail: Option<usize>,
    pub initial_ram: SharedWords,
    pub initial_registers: Vec<u64>,
    pub final_registers: Vec<u64>,
    pub final_ram: Arc<Vec<u64>>,
    pub final_pc: u64,
    pub capacity_policy: CapacityPolicy,
    pub post_words: Vec<u64>,
    pub io: MemoryLayout,
    pub sidecars: DeviceSidecars,
    pub exec_id: Option<DeviceExecId>,
}

/// Device-resident chunk witness carrying only metadata and compact sidecars
/// (no dense host `BitsRow` slab and no host `TraceView`).
#[derive(Clone)]
pub struct DeviceChunkWitness {
    pub(crate) id: WitnessId,
    pub(crate) exec_id: Option<DeviceExecId>,
    pub(crate) layout: Layout,
    pub(crate) trace_layout: Arc<TraceLayout>,
    pub(crate) bytecode: StaticBytecode,
    pub(crate) bytecode_view: Arc<BytecodeView>,
    pub(crate) decode_plan: TraceDecodePlan,
    pub(crate) is_wide: bool,
    pub(crate) cycles: usize,
    pub(crate) committed_rows: usize,
    pub(crate) constant_tail: Option<usize>,
    pub(crate) variant_cycles: [u64; Variant::SELECTOR_ROWS],
    pub(crate) precompile_cycles: Arc<PrecompileCycles>,
    pub(crate) initial_ram: SharedWords,
    pub(crate) ram_ports: RamPortEvents,
    pub(crate) records: Arc<DeviceRecords>,
    pub(crate) initial_registers: Vec<u64>,
    pub(crate) final_registers: Vec<u64>,
    pub(crate) final_ram: Arc<Vec<u64>>,
    pub(crate) final_pc: u64,
}

#[derive(Clone, Copy, Default)]
struct PortFamilyOffsets {
    keccak: [usize; 2],
    bigint: [usize; BIGINT_CLASSES],
    straddles: [usize; 2],
}

impl PortFamilyOffsets {
    fn checked_add_assign(&mut self, other: &Self) -> Result<(), RamPortError> {
        for (dst, &src) in self.keccak.iter_mut().zip(&other.keccak) {
            *dst = dst.checked_add(src).ok_or(RamPortError::Capacity)?;
        }
        for (dst, &src) in self.bigint.iter_mut().zip(&other.bigint) {
            *dst = dst.checked_add(src).ok_or(RamPortError::Capacity)?;
        }
        for (dst, &src) in self.straddles.iter_mut().zip(&other.straddles) {
            *dst = dst.checked_add(src).ok_or(RamPortError::Capacity)?;
        }
        Ok(())
    }

    fn next_call(&mut self, call: PortCall) -> Result<usize, RamPortError> {
        let slot = match call {
            PortCall::Keccak(flavour) => &mut self.keccak[KeccakPartition::of(flavour).index()],
            PortCall::Bigint(class) => &mut self.bigint[usize::from(class.index())],
        };
        let record = *slot;
        *slot = record.checked_add(1).ok_or(RamPortError::Capacity)?;
        Ok(record)
    }

    fn next_straddle(&mut self, is_store: bool) -> Result<usize, RamPortError> {
        let slot = &mut self.straddles[usize::from(is_store)];
        let record = *slot;
        *slot = record.checked_add(1).ok_or(RamPortError::Capacity)?;
        Ok(record)
    }
}

#[derive(Clone, Copy)]
enum Change<'a> {
    Delta(&'a [u64]),
    Post(&'a [u64]),
}

impl<'a> Change<'a> {
    fn words(&self) -> &'a [u64] {
        match self {
            Self::Delta(words) | Self::Post(words) => words,
        }
    }
}

struct PortRun<'a> {
    first: usize,
    id: RamPortId,
    address: usize,
    old: &'a [u64],
    delta: Option<Change<'a>>,
}

impl PortRun<'_> {
    fn word(&self, index: usize) -> RamPortWord {
        let lane = index - self.first;
        let old = Some(self.old[lane]);
        let access = match &self.delta {
            Some(change) => RamPortAccess::Write {
                old,
                delta: match change {
                    Change::Delta(d) => d[lane],
                    Change::Post(p) => self.old[lane] ^ p[lane],
                },
            },
            None => RamPortAccess::Read { old },
        };
        RamPortWord {
            id: RamPortId { lane, ..self.id },
            address: self.address + lane,
            access,
        }
    }
}

#[tracing::instrument(skip_all, name = "cuda.admission.ram_events", fields(calls=records.calls.len(), crossings=straddles.len()))]
pub(crate) fn build_device_ram_ports<'a>(
    cycles: usize,
    ram_words: usize,
    io: &MemoryLayout,
    records: &'a DeviceRecords,
    straddles: &'a [DeviceStraddle],
) -> Result<RamPortEvents, BinaryJoltProverError> {
    let port_calls = &records.calls;
    const PARTITION_CHUNK: usize = 4_096;
    if port_calls.is_empty() && straddles.is_empty() {
        return Ok(RamPortEvents::EMPTY);
    }
    if let Some(bad) = port_calls
        .par_windows(2)
        .find_first(|w| w[0].cycle >= w[1].cycle)
    {
        return Err(RamPortError::Cycle {
            cycle: bad[1].cycle,
            cycles,
        }
        .into());
    }
    if let Some(last) = port_calls.last().filter(|call| call.cycle >= cycles) {
        return Err(RamPortError::Cycle {
            cycle: last.cycle,
            cycles,
        }
        .into());
    }
    if let Some(bad) = straddles
        .par_windows(2)
        .find_first(|w| w[0].cycle >= w[1].cycle)
    {
        return Err(RamPortError::Cycle {
            cycle: bad[1].cycle as usize,
            cycles,
        }
        .into());
    }
    if let Some(last) = straddles
        .last()
        .filter(|entry| entry.cycle as usize >= cycles)
    {
        return Err(RamPortError::Cycle {
            cycle: last.cycle as usize,
            cycles,
        }
        .into());
    }

    // Partition on strictly increasing split cycles so no cycle crosses a partition.
    let total = port_calls.len() + straddles.len();
    let ranges = if total <= PARTITION_CHUNK {
        vec![(0..port_calls.len(), 0..straddles.len())]
    } else {
        let mut ranges = Vec::with_capacity(total.div_ceil(PARTITION_CHUNK));
        let (mut c0, mut s0) = (0_usize, 0_usize);
        if port_calls.len() >= straddles.len() {
            while c0 < port_calls.len() {
                let c1 = (c0 + PARTITION_CHUNK).min(port_calls.len());
                let s1 = if c1 == port_calls.len() {
                    straddles.len()
                } else {
                    let split = port_calls[c1].cycle;
                    s0 + straddles[s0..].partition_point(|st| (st.cycle as usize) < split)
                };
                ranges.push((c0..c1, s0..s1));
                c0 = c1;
                s0 = s1;
            }
        } else {
            while s0 < straddles.len() {
                let s1 = (s0 + PARTITION_CHUNK).min(straddles.len());
                let c1 = if s1 == straddles.len() {
                    port_calls.len()
                } else {
                    let split = straddles[s1].cycle as usize;
                    c0 + port_calls[c0..].partition_point(|call| call.cycle < split)
                };
                ranges.push((c0..c1, s0..s1));
                c0 = c1;
                s0 = s1;
            }
        }
        ranges
    };

    let part_counts = ranges
        .par_iter()
        .map(
            |(c_range, s_range)| -> Result<(PortFamilyOffsets, usize), BinaryJoltProverError> {
                let mut offsets = PortFamilyOffsets::default();
                let mut word_count = 0_usize;
                for call in &port_calls[c_range.clone()] {
                    let _ = offsets.next_call(call.call)?;
                    word_count = word_count
                        .checked_add(usize::from(records.sidecars.port_calls[call.index].pre_len))
                        .ok_or(RamPortError::Capacity)?;
                }
                for entry in &straddles[s_range.clone()] {
                    let is_store = match entry.kind_code {
                        1..=8 => false,
                        9..=11 => true,
                        _ => return Err(RamPortError::Shape.into()),
                    };
                    if !is_store && entry.delta != [0, 0] {
                        return Err(RamPortError::Shape.into());
                    }
                    let _ = offsets.next_straddle(is_store)?;
                    word_count = word_count.checked_add(2).ok_or(RamPortError::Capacity)?;
                }
                Ok((offsets, word_count))
            },
        )
        .collect::<Result<Vec<_>, _>>()?;

    let mut bases = Vec::with_capacity(part_counts.len());
    let mut running = PortFamilyOffsets::default();
    let mut word_count = 0usize;
    for (counts, words) in &part_counts {
        bases.push((running, word_count));
        running.checked_add_assign(counts)?;
        word_count = word_count
            .checked_add(*words)
            .ok_or(RamPortError::Capacity)?;
    }
    if word_count > u32::MAX as usize {
        return Err(RamPortError::Capacity.into());
    }
    let parts = ranges
        .into_par_iter()
        .zip(bases)
        .map(
            |((c_range, s_range), (mut ordinals, mut first))| -> Result<_, BinaryJoltProverError> {
                let mut starts = Vec::with_capacity(c_range.len() + s_range.len());
                let mut runs = Vec::with_capacity(3 * c_range.len() + s_range.len());
                let mut calls = port_calls[c_range].iter().peekable();
                let mut crossings = straddles[s_range].iter().peekable();
                let mut writers = Vec::new();
                let mut push = |cycle,
                                family,
                                record,
                                port,
                                address: usize,
                                old: &'a [u64],
                                delta: Option<Change<'a>>| {
                    let end = address
                        .checked_add(old.len())
                        .ok_or(RamPortError::Capacity)?;
                    if old.is_empty()
                        || delta.as_ref().is_some_and(|d| d.words().len() != old.len())
                    {
                        return Err(RamPortError::Shape);
                    }
                    if starts.last().is_none_or(|&(previous, _)| previous != cycle) {
                        starts.push((cycle, first));
                        writers.clear();
                    }
                    if delta.is_some() {
                        for &(lo, hi) in &writers {
                            if address < hi && lo < end {
                                return Err(RamPortError::Writers {
                                    cycle,
                                    address: address.max(lo),
                                });
                            }
                        }
                        writers.push((address, end));
                    }
                    runs.push(PortRun {
                        first,
                        id: RamPortId {
                            family,
                            record,
                            port,
                            lane: 0,
                        },
                        address,
                        old,
                        delta,
                    });
                    first += old.len();
                    Ok(())
                };
                while calls.peek().is_some() || crossings.peek().is_some() {
                    if let Some(entry) = crossings
                        .next_if(|s| calls.peek().is_none_or(|c| c.cycle >= s.cycle as usize))
                    {
                        let store = entry.kind_code > 8;
                        let family = if store {
                            Family::StraddleStore
                        } else {
                            Family::StraddleLoad
                        };
                        let address =
                            usize::try_from(entry.ram_index).map_err(|_| RamPortError::Capacity)?;
                        push(
                            entry.cycle as usize,
                            family.ram_port_id(),
                            ordinals.next_straddle(store)?,
                            0,
                            address,
                            &entry.pre,
                            store.then_some(Change::Delta(&entry.delta)),
                        )?;
                    } else if let Some(call) = calls.next() {
                        let family = RamPortPlan::family(call.call);
                        let record = ordinals.next_call(call.call)?;
                        for (port, (address, old, post)) in records.ports(call).enumerate() {
                            let last = old
                                .len()
                                .checked_sub(1)
                                .and_then(|lane| u64::try_from(lane).ok())
                                .and_then(|lane| lane.checked_mul(WORD_BYTES))
                                .and_then(|offset| address.checked_add(offset));
                            if !address.is_multiple_of(WORD_BYTES) || last.is_none() {
                                return Err(RamPortError::Shape.into());
                            }
                            let address = usize::try_from(io.remapped_word_address(address)?)
                                .map_err(|_| RamPortError::Capacity)?;
                            push(
                                call.cycle,
                                family,
                                record,
                                port,
                                address,
                                old,
                                post.map(Change::Post),
                            )?;
                        }
                    }
                }
                Ok((starts, runs))
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    let (starts, runs): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
    let (starts, words) = rayon::join(
        || par_concat(&starts),
        || {
            // Each worker finds its starting run once. Indexed collection writes
            // the final word array directly, with no partition-sized word copies.
            (0..word_count)
                .into_par_iter()
                .with_min_len(4096)
                .map_init(
                    || None,
                    |cursor, index| {
                        let (partition, run) = cursor.get_or_insert_with(|| {
                            let p = runs.partition_point(|part| part[0].first <= index) - 1;
                            (p, runs[p].partition_point(|span| span.first <= index) - 1)
                        });
                        if index >= runs[*partition][*run].first + runs[*partition][*run].old.len()
                        {
                            *run += 1;
                            if *run == runs[*partition].len() {
                                *partition += 1;
                                *run = 0;
                            }
                        }
                        runs[*partition][*run].word(index)
                    },
                )
                .collect()
        },
    );
    Ok(RamPortEvents::from_expansion(
        cycles, ram_words, starts, words,
    )?)
}

impl DeviceChunkWitness {
    /// Builds a device-only chunk witness from metadata and compact executor sidecars.
    pub fn from_device_sidecars(inputs: DeviceChunkInputs) -> Result<Self, BinaryJoltProverError> {
        let cycles = inputs.cycles;
        if !cycles.is_power_of_two() || cycles > 1_usize << LOG_T_MAX {
            return Err(BinaryJoltProverError::RowCount {
                expected: cycles.next_power_of_two(),
                bits: cycles,
                words: cycles,
            });
        }
        let committed_rows = cycles
            .checked_shl(inputs.layout.log_sheets() as u32)
            .ok_or(BinaryJoltProverError::RowCount {
                expected: cycles,
                bits: 0,
                words: cycles,
            })?;
        let regs = inputs.layout.configuration().register_count();
        if inputs.initial_registers.len() != regs
            || inputs.initial_registers.first() != Some(&0)
            || inputs.final_registers.len() != regs
        {
            return Err(BinaryJoltProverError::InitialRegisters);
        }
        if inputs.sidecars.selector_counts.counts.iter().sum::<u64>() != cycles as u64 {
            return Err(BinaryJoltProverError::RowCount {
                expected: cycles,
                bits: inputs.sidecars.selector_counts.counts.iter().sum::<u64>() as usize,
                words: cycles,
            });
        }
        let trace_layout = Arc::new(TraceLayout::new(&inputs.layout));
        let bytecode_view = match inputs.bytecode.view() {
            Some(view) => Arc::clone(view),
            None => Arc::new(BytecodeView::host(inputs.bytecode.bytecode())?),
        };
        let narrow = trace_layout.fields().packed::<u64>().is_ok();
        let decode_plan = if narrow {
            TraceShape::<u64>::new(
                Arc::clone(&trace_layout),
                cycles,
                inputs.bytecode.bytecode().rows().len(),
            )
            .map_err(|_| BinaryJoltProverError::OutputLayoutMismatch)?
            .decode_plan()
        } else {
            let _ = trace_layout
                .fields()
                .packed::<u128>()
                .map_err(BinaryJoltKernelError::from)?;
            TraceShape::<u128>::new(
                Arc::clone(&trace_layout),
                cycles,
                inputs.bytecode.bytecode().rows().len(),
            )
            .map_err(|_| BinaryJoltProverError::OutputLayoutMismatch)?
            .decode_plan()
        };
        let ram_words = BinaryJoltWitness::ram_words(&inputs.layout)?;
        let records = Arc::new(
            tracing::info_span!("cuda.admission.port_calls")
                .in_scope(|| DeviceRecords::new(inputs.sidecars, inputs.post_words, cycles))?,
        );
        let (ram_ports, precompile_cycles) = rayon::join(
            || {
                build_device_ram_ports(
                    cycles,
                    ram_words,
                    &inputs.io,
                    &records,
                    &records.sidecars.straddles,
                )
            },
            || PrecompileCycles::from_device_sidecars(cycles, &records.sidecars),
        );
        let precompile_cycles = Arc::new(precompile_cycles?);
        Ok(Self {
            id: WitnessId::new(inputs.capacity_policy),
            exec_id: inputs.exec_id,
            layout: inputs.layout,
            trace_layout,
            bytecode: inputs.bytecode,
            bytecode_view,
            decode_plan,
            is_wide: !narrow,
            cycles,
            committed_rows,
            constant_tail: inputs.constant_tail,
            variant_cycles: records.sidecars.selector_counts.counts,
            precompile_cycles,
            initial_ram: inputs.initial_ram,
            ram_ports: ram_ports?,
            records,
            initial_registers: inputs.initial_registers,
            final_registers: inputs.final_registers,
            final_ram: inputs.final_ram,
            final_pc: inputs.final_pc,
        })
    }

    pub fn view(&self) -> BinaryWitnessView<'_> {
        BinaryWitnessView {
            binary_witness: None,
            #[cfg(test)]
            fetch_counts: self.id.fetch_counts(),
            layout: &self.layout,
            bytecode: self.bytecode.bytecode(),
            bits: WitnessBits::DeviceOnly {
                rows: self.committed_rows,
            },
            canonical_rows: true,
            has_family_columns: false,
            cycle_count: self.cycles,
            replay_constant_tail: self.constant_tail,
            variant_cycles: Some(&self.variant_cycles),
            precompile_cycles: Some(&self.precompile_cycles),
            #[cfg(feature = "test-utils")]
            precompile_records: None,
            initial_ram: InitialRam::Shared(&self.initial_ram),
            ram_ports: &self.ram_ports,
            initial_registers: &self.initial_registers,
            final_ram: &self.final_ram,
            final_pc: self.final_pc,
            device_straddles: Some(&self.records.sidecars.straddles),
            device_port_calls: Some(&self.records),
            device_exec_id: self.exec_id.as_ref(),
        }
    }

    pub fn exec_id(&self) -> Option<DeviceExecId> {
        self.exec_id
    }

    pub fn trace_exponent(&self) -> Result<TraceExponent, BinaryJoltVerifierError> {
        let log_t = self
            .cycles
            .checked_ilog2()
            .ok_or(BinaryJoltVerifierError::TraceExponentZero)?;
        Ok(TraceExponent::try_from(u64::from(log_t))?)
    }

    pub fn with_capacity_policy(mut self, policy: CapacityPolicy) -> Self {
        self.id = WitnessId::new(policy);
        self
    }

    pub(crate) fn capacity_policy(&self) -> &CapacityPolicy {
        self.id.policy()
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn bytecode(&self) -> &Arc<Bytecode> {
        self.bytecode.bytecode()
    }

    pub fn cycle_count(&self) -> usize {
        self.cycles
    }

    pub fn committed_rows(&self) -> usize {
        self.committed_rows
    }

    pub fn ram_ports(&self) -> &RamPortEvents {
        &self.ram_ports
    }

    pub fn variant_cycles(&self) -> &[u64; Variant::SELECTOR_ROWS] {
        &self.variant_cycles
    }

    pub fn initial_ram(&self) -> &[(u64, u64)] {
        &self.initial_ram
    }

    pub fn final_ram(&self) -> &[u64] {
        &self.final_ram
    }

    pub fn initial_registers(&self) -> &[u64] {
        &self.initial_registers
    }

    pub fn final_registers(&self) -> &[u64] {
        &self.final_registers
    }

    pub fn final_pc(&self) -> u64 {
        self.final_pc
    }

    /// Yields the validated call types in local cycle order.
    pub fn port_kinds(&self) -> impl Iterator<Item = PortCall> + '_ {
        self.records.calls.iter().map(|entry| entry.call)
    }

    pub fn port_calls(&self) -> &[PortCycle] {
        self.records.decoded()
    }

    pub fn sidecars(&self) -> &DeviceSidecars {
        &self.records.sidecars
    }

    pub fn constant_tail(&self) -> Option<usize> {
        self.constant_tail
    }
}
