#[cfg(test)]
use super::identity::FetchCounts;
use super::{BinaryJoltWitness, PrecompileCycles, SharedWords, WitnessBits, WitnessId};
use crate::continuation::capacity::CapacityPolicy;
use crate::continuation::port_events::port_word_events;
use crate::error::BinaryJoltProverError;
use crate::family::{decode_port_calls, DeviceSidecars, DeviceStraddle};
use crate::key::StaticBytecode;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{BitsRow, Bytecode, Layout, TraceExponent, Variant, WORD_BYTES};
use binary_jolt_isa::PortCycle;
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortError, RamPortId, RamPortWord};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::{BytecodeView, TraceShape};
use binary_jolt_kernels::source::TraceDecodePlan;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::statement::LOG_T_MAX;
use common::jolt_device::MemoryLayout;
use jolt_field::F128;
use jolt_kernels::KernelError;
use std::collections::BTreeMap;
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
    pub(crate) device_port_calls: Option<&'a [PortCycle]>,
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
        self.device_port_calls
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
    pub(crate) port_calls: Arc<[PortCycle]>,
    pub(crate) initial_registers: Vec<u64>,
    pub(crate) final_registers: Vec<u64>,
    pub(crate) final_ram: Arc<Vec<u64>>,
    pub(crate) final_pc: u64,
    pub(crate) sidecars: DeviceSidecars,
}

fn build_device_ram_ports(
    cycles: usize,
    ram_words: usize,
    io: &MemoryLayout,
    port_calls: &[PortCycle],
    straddles: &[DeviceStraddle],
) -> Result<RamPortEvents, BinaryJoltProverError> {
    if port_calls.is_empty() && straddles.is_empty() {
        return Ok(RamPortEvents::EMPTY);
    }
    let mut ordinals = BTreeMap::<usize, usize>::new();
    let mut events = Vec::new();
    let (mut ci, mut si) = (0_usize, 0_usize);
    while ci < port_calls.len() || si < straddles.len() {
        let take_straddle = match (port_calls.get(ci), straddles.get(si)) {
            (Some(call), Some(straddle)) => call.cycle >= straddle.cycle as usize,
            (None, Some(_)) => true,
            _ => false,
        };
        if take_straddle {
            let entry = &straddles[si];
            si += 1;
            let cycle = entry.cycle as usize;
            let (is_store, family) = match entry.kind_code {
                1..=8 => (false, Family::StraddleLoad.ram_port_id()),
                9..=11 => (true, Family::StraddleStore.ram_port_id()),
                _ => return Err(RamPortError::Shape.into()),
            };
            if !is_store && entry.delta != [0, 0] {
                return Err(RamPortError::Shape.into());
            }
            let base = usize::try_from(entry.ram_index).map_err(|_| RamPortError::Capacity)?;
            let _ = base.checked_add(2).ok_or(RamPortError::Capacity)?;
            let slot = ordinals.entry(family).or_default();
            let record = *slot;
            *slot = record.checked_add(1).ok_or(RamPortError::Capacity)?;
            for lane in 0..2 {
                let access = if is_store {
                    RamPortAccess::Write {
                        old: Some(entry.pre[lane]),
                        delta: entry.delta[lane],
                    }
                } else {
                    RamPortAccess::Read {
                        old: Some(entry.pre[lane]),
                    }
                };
                events.push((
                    cycle,
                    RamPortWord {
                        id: RamPortId {
                            family,
                            record,
                            port: 0,
                            lane,
                        },
                        address: base + lane,
                        access,
                    },
                ));
            }
        } else {
            let call = &port_calls[ci];
            ci += 1;
            let family = RamPortPlan::family(call.call);
            let slot = ordinals.entry(family).or_default();
            let record = *slot;
            *slot = record.checked_add(1).ok_or(RamPortError::Capacity)?;
            for (port, words) in call.ports.iter().enumerate() {
                let last = words
                    .pre_words
                    .len()
                    .checked_sub(1)
                    .and_then(|lane| u64::try_from(lane).ok())
                    .and_then(|lane| lane.checked_mul(WORD_BYTES))
                    .and_then(|offset| words.first_address.checked_add(offset));
                if !words.first_address.is_multiple_of(WORD_BYTES) || last.is_none() {
                    return Err(RamPortError::Shape.into());
                }
                let base = io.remapped_word_address(words.first_address)?;
                let base = usize::try_from(base).map_err(|_| RamPortError::Capacity)?;
                let _ = base
                    .checked_add(words.pre_words.len())
                    .ok_or(RamPortError::Capacity)?;
                events.extend(
                    port_word_events(family, record, port, base, words).map(|w| (call.cycle, w)),
                );
            }
        }
    }
    Ok(RamPortEvents::new(cycles, ram_words, events)?)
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
        let port_calls = decode_port_calls(
            &inputs.sidecars.port_calls,
            &inputs.sidecars.port_pre_words,
            &inputs.post_words,
            cycles,
        )?;
        let ram_words = BinaryJoltWitness::ram_words(&inputs.layout)?;
        let ram_ports = build_device_ram_ports(
            cycles,
            ram_words,
            &inputs.io,
            &port_calls,
            &inputs.sidecars.straddles,
        )?;
        let precompile_cycles = Arc::new(PrecompileCycles::from_device_sidecars(
            cycles,
            &inputs.sidecars,
        )?);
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
            variant_cycles: inputs.sidecars.selector_counts.counts,
            precompile_cycles,
            initial_ram: inputs.initial_ram,
            ram_ports,
            port_calls: port_calls.into(),
            initial_registers: inputs.initial_registers,
            final_registers: inputs.final_registers,
            final_ram: inputs.final_ram,
            final_pc: inputs.final_pc,
            sidecars: inputs.sidecars,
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
            device_straddles: Some(&self.sidecars.straddles),
            device_port_calls: Some(&self.port_calls),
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

    pub fn port_calls(&self) -> &[PortCycle] {
        &self.port_calls
    }

    pub fn sidecars(&self) -> &DeviceSidecars {
        &self.sidecars
    }

    pub fn constant_tail(&self) -> Option<usize> {
        self.constant_tail
    }
}
