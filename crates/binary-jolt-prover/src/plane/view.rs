#[cfg(test)]
use super::identity::FetchCounts;
use super::{BinaryJoltWitness, PrecompileCycles, SharedWords, WitnessBits, WitnessId};
use crate::continuation::capacity::CapacityPolicy;
use crate::error::BinaryJoltProverError;
use crate::family::{DeviceCrossings, DeviceRecords, DeviceSidecars};
use crate::key::StaticBytecode;
use binary_jolt_arith::keccak::KeccakPartition;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{BitsRow, Bytecode, Layout, TraceExponent, Variant, WORD_BYTES};
use binary_jolt_isa::{PortCall, PortCycle};
use binary_jolt_kernels::memory::ports::{
    RamPortError, RamPortId, RamPortRun, RamPortSource, RunValues,
};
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
use rayon::prelude::*;
use std::{
    iter::Chain,
    slice::Iter,
    sync::{Arc, OnceLock},
};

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

    /// Decoded port calls when this view comes from a [`DeviceChunkWitness`].
    pub fn device_port_calls(self) -> Option<&'a [PortCycle]> {
        self.device_port_calls.map(DeviceRecords::decoded)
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

#[derive(Debug)]
struct DevicePorts {
    records: Arc<DeviceRecords>,
    addresses: Vec<[u32; 3]>,
    shared_cycles: bool,
    call_ranks: OnceLock<Vec<u32>>,
    crossing_ranks: OnceLock<Vec<u32>>,
}

impl RamPortSource for DevicePorts {
    fn group(&self, cycle: usize) -> [Option<RamPortRun<'_>>; 4] {
        let mut runs = [None; 4];
        let calls = &self.records.calls;
        if let Ok(i) = calls.binary_search_by_key(&cycle, |call| call.cycle) {
            let ranks = self.call_ranks.get_or_init(|| {
                let mut hashes = [0u32; 2];
                let mut integers = [0u32; BIGINT_CLASSES];
                calls
                    .iter()
                    .map(|entry| {
                        let next = match entry.call {
                            PortCall::Keccak(k) => &mut hashes[KeccakPartition::of(k).index()],
                            PortCall::Bigint(x) => &mut integers[usize::from(x.index())],
                        };
                        let rank = *next;
                        *next += 1;
                        rank
                    })
                    .collect()
            });
            let call = &calls[i];
            let family = RamPortPlan::family(call.call);
            for (port, (_, pre, post)) in self.records.ports(call).enumerate() {
                runs[port + 1] = Some(RamPortRun {
                    id: RamPortId {
                        family,
                        record: ranks[i] as usize,
                        port,
                        lane: 0,
                    },
                    address: self.addresses[i][port] as usize,
                    values: RunValues::Call { pre, post },
                });
            }
            if !self.shared_cycles {
                return runs;
            }
        }
        let crossings = self.records.sidecars.straddles.host_rows();
        if let Ok(i) = crossings.binary_search_by_key(&cycle, |s| s.cycle as usize) {
            let ranks = self.crossing_ranks.get_or_init(|| {
                let mut counts = [0u32; 2];
                crossings
                    .iter()
                    .map(|s| {
                        let next = &mut counts[usize::from(s.kind_code > 8)];
                        let rank = *next;
                        *next += 1;
                        rank
                    })
                    .collect()
            });
            let s = &crossings[i];
            let store = s.kind_code > 8;
            let family = if store {
                Family::StraddleStore
            } else {
                Family::StraddleLoad
            };
            runs[0] = Some(RamPortRun {
                id: RamPortId {
                    family: family.ram_port_id(),
                    record: ranks[i] as usize,
                    port: 0,
                    lane: 0,
                },
                address: s.ram_index as usize,
                values: RunValues::Crossing {
                    old: s.pre,
                    delta: store.then_some(s.delta),
                },
            });
        }
        runs
    }

    fn visit(&self, emit: &mut dyn FnMut(usize, usize)) {
        let mut crossings = self
            .records
            .sidecars
            .straddles
            .host_rows()
            .iter()
            .peekable();
        for call in &self.records.sidecars.port_calls {
            while let Some(s) = crossings.next_if(|s| s.cycle < call.cycle) {
                emit(s.cycle as usize, 2);
            }
            let same = crossings.next_if(|s| s.cycle == call.cycle).is_some();
            emit(
                call.cycle as usize,
                usize::from(call.pre_len) + 2 * usize::from(same),
            );
        }
        for s in crossings {
            emit(s.cycle as usize, 2);
        }
    }
}

fn checked_range(
    address: usize,
    len: usize,
    ram_words: usize,
) -> Result<(usize, usize), RamPortError> {
    let end = address.checked_add(len).ok_or(RamPortError::Capacity)?;
    if len == 0 {
        return Err(RamPortError::Shape);
    }
    if end > ram_words {
        return Err(RamPortError::Address {
            address: end - 1,
            words: ram_words,
        });
    }
    if end - 1 > u32::MAX as usize {
        return Err(RamPortError::Capacity);
    }
    Ok((address, end))
}

#[tracing::instrument(skip_all, name = "cuda.admission.ram_events", fields(calls=records.calls.len(), crossings=records.sidecars.straddles.host_rows().len()))]
pub(crate) fn build_device_ram_ports(
    cycles: usize,
    ram_words: usize,
    io: &MemoryLayout,
    records: &Arc<DeviceRecords>,
) -> Result<RamPortEvents, BinaryJoltProverError> {
    let calls = &records.calls;
    let crossings = records.sidecars.straddles.host_rows();
    crossings.par_iter().enumerate().try_for_each(|(i, s)| {
        let cycle = s.cycle as usize;
        if cycle >= cycles || (i > 0 && crossings[i - 1].cycle >= s.cycle) {
            return Err(RamPortError::Cycle { cycle, cycles });
        }
        if !matches!(s.kind_code, 1..=11) || (s.kind_code <= 8 && s.delta != [0, 0]) {
            return Err(RamPortError::Shape);
        }
        let _ = checked_range(
            usize::try_from(s.ram_index).map_err(|_| RamPortError::Capacity)?,
            2,
            ram_words,
        )?;
        Ok(())
    })?;
    const CHUNK: usize = 4096;
    let mut addresses = vec![[0u32; 3]; calls.len()];
    let (overlap, words) = calls
        .par_chunks(CHUNK)
        .zip(addresses.par_chunks_mut(CHUNK))
        .map(|(chunk, bases)| -> Result<_, BinaryJoltProverError> {
            let start = crossings.partition_point(|s| (s.cycle as usize) < chunk[0].cycle);
            let mut remaining = crossings[start..].iter().peekable();
            let mut overlap = 0usize;
            let mut words = 0usize;
            let mut writers = Vec::with_capacity(4);
            for (call, bases) in chunk.iter().zip(bases) {
                writers.clear();
                while remaining
                    .next_if(|s| (s.cycle as usize) < call.cycle)
                    .is_some()
                {}
                if let Some(s) = remaining.next_if(|s| s.cycle as usize == call.cycle) {
                    overlap += 1;
                    if s.kind_code > 8 {
                        let address = s.ram_index as usize;
                        writers.push((address, address + 2));
                    }
                }
                let header = &records.sidecars.port_calls[call.index];
                words += usize::from(header.pre_len);
                for (port, abi) in call.call.ports().enumerate() {
                    let first = header.first_addr[port];
                    let last = abi
                        .words
                        .checked_sub(1)
                        .and_then(|lane| u64::try_from(lane).ok())
                        .and_then(|lane| lane.checked_mul(WORD_BYTES))
                        .and_then(|offset| first.checked_add(offset));
                    if !first.is_multiple_of(WORD_BYTES) || last.is_none() {
                        return Err(RamPortError::Shape.into());
                    }
                    let base = usize::try_from(io.remapped_word_address(first)?)
                        .map_err(|_| RamPortError::Capacity)?;
                    let (lo, hi) = checked_range(base, abi.words, ram_words)?;
                    bases[port] = lo as u32;
                    if abi.access.writes() {
                        for &(start, end) in &writers {
                            if lo < end && start < hi {
                                return Err(RamPortError::Writers {
                                    cycle: call.cycle,
                                    address: lo.max(start),
                                }
                                .into());
                            }
                        }
                        writers.push((lo, hi));
                    }
                }
            }
            Ok((overlap, words))
        })
        .try_reduce(|| (0, 0), |(a, b), (c, d)| Ok((a + c, b + d)))?;
    Ok(RamPortEvents::from_source(
        cycles,
        ram_words,
        calls.len() + crossings.len() - overlap,
        words + 2 * crossings.len(),
        DevicePorts {
            records: Arc::clone(records),
            addresses,
            shared_cycles: overlap != 0,
            call_ranks: OnceLock::new(),
            crossing_ranks: OnceLock::new(),
        },
    )?)
}

impl DeviceChunkWitness {
    /// Builds a device-only chunk witness from metadata and compact executor sidecars.
    pub fn from_device_sidecars(inputs: DeviceChunkInputs) -> Result<Self, BinaryJoltProverError> {
        let cycles = inputs.cycles;
        if inputs
            .sidecars
            .resident_bigint_counts
            .iter()
            .any(|&n| n != 0)
            && (inputs.exec_id.is_none() || !inputs.layout.configuration().xbigint())
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        if inputs.sidecars.straddles.resident()
            && (inputs.exec_id.is_none()
                || (!inputs.layout.configuration().zicclsm()
                    && matches!(&inputs.sidecars.straddles, DeviceCrossings::Resident(counts) if counts.iter().any(|&n| n != 0))))
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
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
            || build_device_ram_ports(cycles, ram_words, &inputs.io, &records),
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

    /// Yields host-visible calls in local cycle order, including every Keccak call.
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
