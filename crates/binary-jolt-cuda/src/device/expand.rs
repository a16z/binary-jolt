//! Device trace expansion tables on the proof arena: the six trace words of
//! every cycle (eight with Zicclsm's delayed words) and its bytecode index,
//! populated by `cuda/device/execute.cu` and kept resident through
//! `REDUCE_CYCLES`.

mod stream;
pub(crate) use stream::{HostScratch, RamDigest, ReadPortScratch, StreamInputs};
#[cfg(test)]
mod tests;

#[cfg(test)]
use std::error::Error;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use binary_jolt_arith::bytecode::{variant_code, BytecodeRow};
use binary_jolt_arith::{FamilyKind, Layout};
use binary_jolt_kernels::source::trace::exit_code;
use binary_jolt_prover::plane::TraceWords;
#[cfg(test)]
use binary_jolt_prover::plane::{CycleReader, DigitWord};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::{HashSuite, SuiteHasher};
use rayon::prelude::*;

use crate::backend::ResidentOuterLayout;
use crate::device::budget::{EXPAND, REDUCE_CYCLES};
#[cfg(test)]
use crate::device::context::ProofContext;
#[cfg(test)]
use crate::device::error::{GpuError, OpError};
use crate::device::execute::{exec_scratch_words, ExecHistory};
use crate::device::plan::{PlanError, TableId};
use crate::device::schedule::ram::RamTrace;
use crate::device::schedule::router_slots::CrossingInput;
use crate::device::table::DeviceTable;
use crate::device::whir::{RowsClaim, WhirWorkspace};
use crate::device::Shape;

/// Base trace words per cycle without Zicclsm's two delayed words.
pub(crate) const BASE_WORDS: usize = 6;
/// Maximum trace words per cycle (`TraceLayout::TRACE_WORDS`).
pub(crate) const MAX_WORDS: usize = 8;

/// Constant padding suffix carried past a power-of-two prefix boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConstantSuffix {
    pub start: usize,
    pub index: u32,
    pub words: [u64; MAX_WORDS],
}

#[cfg(test)]
impl ConstantSuffix {
    pub(crate) fn of_tail<D: DigitWord>(
        reader: &CycleReader<'_, D>,
        cycles: usize,
        tail: usize,
    ) -> Option<Self> {
        let start = (tail + 2).max(4).next_power_of_two();
        (start < cycles).then_some(())?;
        let mut words = [[0; MAX_WORDS]];
        reader.trace_words_into(start, &mut words).ok()?;
        Some(Self {
            start,
            index: u32::try_from(reader.bytecode_index(start)?).ok()?,
            words: words[0],
        })
    }

    pub(crate) fn of_reader<D: DigitWord>(
        reader: &CycleReader<'_, D>,
        cycles: usize,
    ) -> Option<Self> {
        Self::of_tail(reader, cycles, reader.constant_tail()?)
    }
}

// The expansion's word order is the trace's `TraceLayout` numbering.
const _: () = assert!(size_of::<TraceWords>() == MAX_WORDS * size_of::<u64>());

/// Shape capacity for device trace expansion tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpandCapacity {
    /// Whether the trace has Zicclsm's two delayed words, so eight words
    /// rather than six.
    pub zicclsm: bool,
    /// Rows of the program's bytecode table.
    pub bytecode_rows: usize,
    /// Reserved legacy field retained for API stability.
    pub tape: usize,
    /// Reserved legacy field retained for API stability.
    pub patches: usize,
}

impl ExpandCapacity {
    /// Default capacity for a `2^log_t`-cycle trace.
    pub fn for_trace(log_t: u32, zicclsm: bool, bytecode_rows: usize) -> Self {
        let cycles = 1_usize.checked_shl(log_t).unwrap_or(0);
        Self {
            zicclsm,
            bytecode_rows,
            tape: cycles / 4,
            patches: (cycles >> 12).max(64),
        }
    }

    /// Descriptor-only capacity for one cut.
    pub fn for_descriptor(families: &FamilyDescriptor, bytecode_rows: usize) -> Self {
        let log_t = u32::try_from(families.log_T()).unwrap_or(u32::MAX);
        let cycles = 1_usize.checked_shl(log_t).unwrap_or(0);
        let gf_records = families
            .binary()
            .iter()
            .filter(|family| family.kind == FamilyKind::GfMultiply.code())
            .fold(0_usize, |sum, family| {
                sum.saturating_add(1_usize.checked_shl(family.n).unwrap_or(usize::MAX))
            });
        Self {
            zicclsm: families.layout().configuration().zicclsm(),
            bytecode_rows,
            tape: cycles.saturating_add(1),
            patches: gf_records.saturating_add(1),
        }
    }

    /// Descriptor-only capacity covering every cut in a continuation stream.
    pub fn for_stream_descriptors(
        log_t: u32,
        zicclsm: bool,
        bytecode_rows: usize,
        cuts: &[&FamilyDescriptor],
    ) -> Self {
        let cycles = 1_usize.checked_shl(log_t).unwrap_or(0);
        let base = Self {
            zicclsm,
            bytecode_rows,
            tape: cycles.saturating_add(1),
            patches: 1,
        };
        cuts.iter().fold(base, |acc, cut| {
            acc.covering(Self::for_descriptor(cut, bytecode_rows))
        })
    }

    #[cfg(test)]
    pub(crate) fn for_continuation_fixture(
        log_t: u32,
        zicclsm: bool,
        bytecode_rows: usize,
    ) -> Self {
        Self::for_stream_descriptors(log_t, zicclsm, bytecode_rows, &[])
    }

    /// The trace words per cycle.
    pub fn words(self) -> usize {
        if self.zicclsm {
            MAX_WORDS
        } else {
            BASE_WORDS
        }
    }

    /// This capacity with fields raised to cover `used`.
    #[must_use]
    pub fn covering(self, used: Self) -> Self {
        Self {
            tape: self.tape.max(used.tape),
            patches: self.patches.max(used.patches),
            ..self
        }
    }

    /// Whether `used` fits this capacity.
    pub fn holds(self, used: Self) -> bool {
        self.zicclsm == used.zicclsm
            && self.bytecode_rows >= used.bytecode_rows
            && self.tape >= used.tape
            && self.patches >= used.patches
    }
}

/// The expansion's tables in a [`Shape`]'s plan. `exec_program` and
/// `exec_scratch` are live only during `EXPAND`, while `words` and `index`
/// stay resident through `REDUCE_CYCLES`.
#[derive(Clone, Debug)]
pub(crate) struct ExpandLayout {
    #[cfg(test)]
    capacity: ExpandCapacity,
    cycles: usize,
    exec_program: TableId<u64>,
    exec_scratch: TableId<u64>,
    exec_scratch_words: usize,
    words: Vec<TableId<u64>>,
    index: TableId<u32>,
    outer: Arc<ResidentOuterLayout>,
    #[cfg(any(test, feature = "test-utils"))]
    bytes: u64,
    upload_bytes: usize,
}

impl ExpandLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_t: u32,
        capacity: ExpandCapacity,
    ) -> Result<Self, PlanError> {
        let cycles = 1_usize.checked_shl(log_t).ok_or(PlanError::Overflow)?;
        let exec_prog_len = capacity
            .bytecode_rows
            .checked_mul(2)
            .ok_or(PlanError::Overflow)?
            .max(1);
        let upload_bytes = exec_prog_len
            .checked_mul(size_of::<u64>())
            .ok_or(PlanError::Overflow)?;
        let exec_program = shape.table::<u64>(exec_prog_len, EXPAND..=EXPAND)?;
        let exec_scratch_words = exec_scratch_words(cycles).ok_or(PlanError::Overflow)?;
        let exec_scratch = shape.table::<u64>(exec_scratch_words, EXPAND..=EXPAND)?;
        let resident = EXPAND..=REDUCE_CYCLES;
        let words = (0..capacity.words())
            .map(|_| shape.table::<u64>(cycles, resident.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let index = shape.table::<u32>(cycles, resident)?;
        let outer = ResidentOuterLayout::declare(shape, capacity.bytecode_rows)?;
        let elements = exec_prog_len
            .checked_add(exec_scratch_words)
            .and_then(|n| n.checked_add(capacity.words().checked_mul(cycles)?))
            .ok_or(PlanError::Overflow)?;
        let _bytes = (elements as u64)
            .checked_mul(size_of::<u64>() as u64)
            .and_then(|bytes| bytes.checked_add(cycles as u64 * size_of::<u32>() as u64))
            .and_then(|bytes| bytes.checked_add(outer.bytes()))
            .ok_or(PlanError::Overflow)?;
        Ok(Self {
            #[cfg(test)]
            capacity,
            cycles,
            exec_program,
            exec_scratch,
            exec_scratch_words,
            words,
            index,
            outer: Arc::new(outer),
            #[cfg(any(test, feature = "test-utils"))]
            bytes: _bytes,
            upload_bytes,
        })
    }

    pub(crate) fn exec_program(&self) -> TableId<u64> {
        self.exec_program
    }

    pub(crate) fn exec_scratch(&self) -> TableId<u64> {
        self.exec_scratch
    }

    pub(crate) fn exec_scratch_words(&self) -> usize {
        self.exec_scratch_words
    }

    pub(crate) fn words_ids(&self) -> &[TableId<u64>] {
        &self.words
    }

    pub(crate) fn index_id(&self) -> TableId<u32> {
        self.index
    }

    pub(crate) fn cycles(&self) -> usize {
        self.cycles
    }

    /// The bytes of every expansion table.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn upload_bytes(&self) -> usize {
        self.upload_bytes
    }

    pub(crate) fn outer(&self) -> &ResidentOuterLayout {
        &self.outer
    }

    /// The bytes of the words and index, which stay resident.
    #[cfg(test)]
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.cycles as u64 * (self.capacity.words() * size_of::<u64>() + size_of::<u32>()) as u64
    }
}

#[derive(Debug, Default)]
pub(crate) struct RankMaps {
    pub(crate) integer: Option<DeviceTable<u32>>,
    pub(crate) crossings: [Option<DeviceTable<u32>>; 2],
    pub(crate) crossing_calls: [Option<DeviceTable<u32>>; 2],
    pub(crate) crossing_words: [Option<DeviceTable<u64>>; 2],
}

/// The expanded trace, resident in the arena until an opening or a later proof
/// may reuse its memory.
///
/// Folded WHIR kernels may write that memory, so no handle to these tables
/// leaves the session: the type is not `Clone` and only
/// [`CudaSession::with_expanded_trace`](crate::CudaSession::with_expanded_trace)
/// lends it, under the lock that every folded opening of the session's context
/// takes before it releases them.
#[derive(Debug)]
pub struct ExpandedTrace {
    /// The trace words in `TraceLayout` order, one entry per cycle.
    words: Vec<DeviceTable<u64>>,
    /// The bytecode index of each cycle.
    index: DeviceTable<u32>,
    ram_trace: Option<RamTrace>,
    /// The committed rows and bytecode table the expansion read.
    rows: Option<TraceRows>,
    proof: Option<ProofScope>,
    pub(crate) rank_maps: Mutex<RankMaps>,
    pub(crate) exec_history: Mutex<Option<ExecHistory>>,
    pub(crate) crossing_input: Mutex<Option<CrossingInput>>,
    constant_suffix: Option<ConstantSuffix>,
}

/// What an [`ExpandedTrace`] was expanded from: the staged committed rows,
/// whose first `native` rows are the trace's sheet-major rows, and the
/// bytecode table its index points into.
#[derive(Debug)]
pub(crate) struct TraceRows {
    pub(crate) stream: Option<Arc<StreamInputs>>,
    pub(crate) native: usize,
    pub(crate) origin: TraceOrigin,
    pub(crate) claim: RowsClaim,
}

/// Bytecode rows that one task of [`TraceOrigin::new`] hashes.
const ORIGIN_CHUNK: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TraceOrigin {
    pub(crate) layout: Layout,
    pub(crate) bytecode: [u8; 32],
}

impl TraceOrigin {
    /// Binds the layout and every bytecode value that expansion or the router reads.
    pub(crate) fn new(layout: &Layout, rows: &[BytecodeRow]) -> Self {
        let digests: Vec<[u8; 32]> = rows
            .par_chunks(ORIGIN_CHUNK)
            .map(|rows| {
                let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
                for row in rows {
                    let words = bytecode_words(row).map(u64::to_le_bytes);
                    hash.update(words.as_flattened());
                    hash.update([
                        row.rs1,
                        row.rs2,
                        row.rd,
                        variant_code(row.variant),
                        exit_code(row),
                    ]);
                }
                hash.finalize()
            })
            .collect();
        let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
        hash.update(digests.as_flattened());
        Self {
            layout: layout.clone(),
            bytecode: hash.finalize(),
        }
    }
}

/// The four static words in `TraceLayout` order.
pub(crate) fn bytecode_words(row: &BytecodeRow) -> [u64; 4] {
    [row.imm, row.fall_through_pc, row.pc_plus_imm, row.pc]
}

impl ExpandedTrace {
    /// Builds an [`ExpandedTrace`] directly from device segment execution outputs.
    pub(crate) fn from_device_exec(
        words: Vec<DeviceTable<u64>>,
        index: DeviceTable<u32>,
        ram_trace: Option<RamTrace>,
        rows: TraceRows,
        constant_suffix: Option<ConstantSuffix>,
    ) -> Self {
        Self {
            words: words.into_iter().map(DeviceTable::into_read_only).collect(),
            index: index.into_read_only(),
            ram_trace,
            rows: Some(rows),
            proof: None,
            rank_maps: Mutex::default(),
            exec_history: Mutex::default(),
            crossing_input: Mutex::default(),
            constant_suffix,
        }
    }

    /// Associates a session's expansion with the proof that produced it.
    pub(crate) fn bind_proof(mut self, proof: ProofScope) -> Self {
        self.proof = Some(proof);
        self
    }

    pub(crate) fn belongs_to_proof(&self, proof: ProofScope) -> bool {
        self.proof == Some(proof)
    }

    /// The trace words, for a reader under the session's lock.
    pub(crate) fn words(&self) -> &[DeviceTable<u64>] {
        &self.words
    }

    /// The bytecode index, for a reader under the session's lock.
    pub(crate) fn index(&self) -> &DeviceTable<u32> {
        &self.index
    }

    /// The rows and bytecode table the expansion read.
    pub(crate) fn rows(&self) -> Option<&TraceRows> {
        self.rows.as_ref()
    }

    pub(crate) fn constant_suffix(&self) -> Option<usize> {
        self.constant_suffix.map(|suffix| suffix.start)
    }

    pub(crate) fn repeated_inputs(&self) -> Option<ConstantSuffix> {
        self.constant_suffix
    }

    /// Whether this trace is the last holder of the workspace's rows claim.
    pub(crate) fn can_release_rows(&self, workspace: &Arc<WhirWorkspace>) -> bool {
        self.rows
            .as_ref()
            .is_some_and(|rows| rows.claim.is_last_share(workspace))
    }

    /// The shared RAM batch input, when the shape declared a native RAM batch.
    pub(crate) fn ram_trace(&self) -> Option<&RamTrace> {
        self.ram_trace.as_ref()
    }
}

#[cfg(test)]
impl ExpandedTrace {
    /// A trace over tables a device test uploaded itself.
    pub(crate) fn from_tables(words: Vec<DeviceTable<u64>>, index: DeviceTable<u32>) -> Self {
        Self {
            words,
            index,
            ram_trace: None,
            rows: None,
            proof: None,
            rank_maps: Mutex::default(),
            exec_history: Mutex::default(),
            crossing_input: Mutex::default(),
            constant_suffix: None,
        }
    }

    /// Uploads host trace words and bytecode index into `layout`'s tables for
    /// isolated stage unit tests that do not run the segment executor.
    pub(crate) fn from_host_slices(
        ctx: &ProofContext,
        layout: &ExpandLayout,
        host_words: &[Vec<u64>],
        host_index: &[u32],
        rows: TraceRows,
        constant_suffix: Option<ConstantSuffix>,
    ) -> Result<Self, GpuError> {
        if host_words.len() != layout.words.len() || host_index.len() != layout.cycles {
            return Err(OpError::Address.into());
        }
        let words = layout
            .words
            .iter()
            .zip(host_words)
            .map(|(&id, data)| {
                DeviceTable::from_host(ctx, id, data).map(DeviceTable::into_read_only)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let index = DeviceTable::from_host(ctx, layout.index, host_index)?.into_read_only();
        Ok(Self {
            words,
            index,
            ram_trace: None,
            rows: Some(rows),
            proof: None,
            rank_maps: Mutex::default(),
            exec_history: Mutex::default(),
            crossing_input: Mutex::default(),
            constant_suffix,
        })
    }

    /// Isolated memory tests need the same RAM trace as the segment executor.
    pub(crate) fn from_host_reader<D: DigitWord>(
        ctx: &ProofContext,
        shape: &Shape,
        reader: &CycleReader<'_, D>,
        rows: TraceRows,
    ) -> Result<Self, Box<dyn Error>> {
        let layout = shape.expand_layout().ok_or(OpError::Address)?;
        let cycles = layout.cycles;
        let word_count = layout.words.len();
        let mut host_words = vec![vec![0_u64; cycles]; word_count];
        let mut host_index = Vec::with_capacity(cycles);
        let mut addresses = Vec::with_capacity(cycles);
        let mut stores = Vec::with_capacity(cycles);
        let mut row_buf = [[0_u64; MAX_WORDS]];
        for cycle in 0..cycles {
            reader
                .trace_words_into(cycle, &mut row_buf)
                .map_err(|_| OpError::Address)?;
            for (col, &val) in host_words.iter_mut().zip(&row_buf[0][..word_count]) {
                col[cycle] = val;
            }
            let idx = reader.bytecode_index(cycle).ok_or(OpError::Address)?;
            host_index.push(u32::try_from(idx)?);
            let fetch = reader.port_fetch(cycle)?;
            addresses.push(fetch.ram_index);
            stores.push(fetch.variant.is_store());
        }
        let ram_trace = RamTrace::upload(
            ctx,
            shape.memory_trace().ok_or(OpError::Address)?,
            &addresses,
            &stores,
            rows.origin.layout.log_K_ram(),
            shape.log_t() as usize,
        )?;
        let mut expanded = Self::from_host_slices(
            ctx,
            layout,
            &host_words,
            &host_index,
            rows,
            ConstantSuffix::of_reader(reader, cycles),
        )?;
        expanded.ram_trace = Some(ram_trace);
        Ok(expanded)
    }
}
