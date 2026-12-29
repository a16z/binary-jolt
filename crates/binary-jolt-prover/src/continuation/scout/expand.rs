use std::sync::Arc;

use binary_jolt_arith::{records::ExecutionRecords, BitsRow, Layout, Variant};
use binary_jolt_isa::PortCycle;
use binary_jolt_kernels::{
    memory::{ports::RamPortWord, RamPortEvents},
    source::{
        layout::{PackedFields, TraceLayout},
        trace::HostTraceColumns,
    },
    BinaryJoltKernelError,
};
use binary_jolt_pcs::par_concat_into;
use binary_jolt_tracer::segment::{ColumnBuffers, Fragment, SegmentData};
use common::jolt_device::MemoryLayout;
use rayon::ThreadPool;
use tracing::info_span;

use super::{PlannedChunk, PlannedFragment};
use crate::{
    continuation::{
        budget::RecordOffsets,
        padding_fact,
        port_events::{append_call_words, append_straddle_words},
        ChunkingError, PrecomputedExpandInput,
    },
    error::BinaryJoltProverError,
    key::StaticBytecode,
    plane::{BinaryJoltWitness, CommittedBits, PrecompileCycles, Witness, WitnessTrace},
};

mod emit;
mod records;
mod table;
use emit::{finalize_expand_input, PaddingEmitInfo, TaskExpandEmitter};
pub(in crate::continuation) use emit::{
    ExpandInputScratch, MAX_RECYCLE_EXPAND_CHECKPOINTS, MAX_RECYCLE_EXPAND_EXPLICIT,
    MAX_RECYCLE_EXPAND_PATCHES, MAX_RECYCLE_EXPAND_TAPE,
};
pub(super) use records::recycle_slab;
use records::{
    check_and_rebase_fragment, merge_execution_records_reusing, preallocate_task_records,
    IntegerBuffers, SpareExpansion,
};
pub(super) use table::ExpandTableCache;
use table::{ExpandCacheSlot, ExpandPortEvent, ExpandTable};

const SEGMENTS_PER_TASK: usize = 64;
type ExpandedChunk<D> = (
    Witness<D>,
    Arc<[BitsRow]>,
    Records,
    Option<ExecutionRecords>,
    u64,
    Option<Arc<PrecomputedExpandInput>>,
);

pub(super) struct Expansion<'a> {
    pub(super) spare: Option<ColumnBuffers<u64>>,
    pub(super) port_starts: Vec<(usize, usize)>,
    pub(super) port_words: Vec<RamPortWord>,
    pub(super) precompile_records: Option<ExecutionRecords>,
    pub(super) expand_scratch: ExpandInputScratch,
    pub(super) record_precompiles: bool,
    pub(super) layout: Layout,
    pub(super) bytecode: StaticBytecode,
    pub(super) io: &'a MemoryLayout,
    pub(super) cycles: usize,
    pub(super) initial_ram: Vec<(u64, u64)>,
    pub(super) initial_registers: Vec<u64>,
    pub(super) final_ram: Option<Arc<Vec<u64>>>,
    pub(super) final_ram_words: usize,
}

pub(super) struct FusedWitness {
    pub(super) witness: BinaryJoltWitness,
    pub(super) expand_input: Option<Arc<PrecomputedExpandInput>>,
}

pub(super) struct CommittedRow<D> {
    pub(super) words: [u64; TraceLayout::TRACE_WORDS],
    pub(super) digit: D,
    pub(super) bits: [BitsRow; 2],
    emit: PaddingEmitInfo,
}

struct Records {
    selectors: [u64; Variant::SELECTOR_ROWS],
    positions: PrecompileCycles,
    calls: Vec<PortCycle>,
    starts: Vec<(usize, usize)>,
    words: Vec<RamPortWord>,
    precompiles: Option<ExecutionRecords>,
}

impl Default for Records {
    fn default() -> Self {
        Self {
            selectors: [0; Variant::SELECTOR_ROWS],
            positions: PrecompileCycles::default(),
            calls: Vec::new(),
            starts: Vec::new(),
            words: Vec::new(),
            precompiles: None,
        }
    }
}

impl Records {
    fn append(
        &mut self,
        mut other: Self,
        word_start: usize,
    ) -> (Vec<RamPortWord>, Option<ExecutionRecords>) {
        for (sum, count) in self.selectors.iter_mut().zip(other.selectors) {
            *sum += count;
        }
        self.positions.append(other.positions);
        self.calls.append(&mut other.calls);
        self.starts.extend(
            other
                .starts
                .into_iter()
                .map(|(cycle, start)| (cycle, word_start + start)),
        );
        (other.words, other.precompiles)
    }
}

impl PlannedFragment {
    fn fragment<'a>(&'a self, bulk: &'a SegmentData) -> Result<Fragment<'a>, ChunkingError> {
        let data = self.data.as_deref().unwrap_or(bulk);
        if let Some([left, right]) = self.split.as_deref() {
            let local = |n: u64| {
                n.checked_sub(data.tape_origin)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or(ChunkingError::Dimension)
            };
            let tape = local(left.checkpoint.tape_cursor)?..local(right.checkpoint.tape_cursor)?;
            return Ok(Fragment {
                entry: left.checkpoint,
                exit: right.checkpoint,
                tape: data.tape.get(tape).ok_or(ChunkingError::Dimension)?,
                ports: data
                    .ports
                    .get(self.ports.start as usize..self.ports.end as usize)
                    .ok_or(ChunkingError::Dimension)?,
                post_words: &data.post_words,
            });
        }
        Ok(Fragment::from_checkpoints(
            self.entry,
            self.exit,
            self.ports.clone(),
            data,
        )?)
    }
}

impl PlannedChunk {
    pub(super) fn expand(
        self,
        request: Expansion<'_>,
        pool: Option<&ThreadPool>,
    ) -> Result<FusedWitness, ChunkingError> {
        let _witness = info_span!("continuation.witness").entered();
        let _span = info_span!("trace.expand", chunk = self.index()).entered();
        if let Some(pool) = pool {
            pool.install(|| self.expand_witness(request))
        } else {
            self.expand_witness(request)
        }
    }

    fn expand_witness(mut self, request: Expansion<'_>) -> Result<FusedWitness, ChunkingError> {
        let Expansion {
            spare,
            port_starts,
            port_words,
            precompile_records,
            expand_scratch,
            record_precompiles,
            layout,
            bytecode,
            io,
            cycles,
            initial_ram,
            initial_registers,
            final_ram,
            final_ram_words,
        } = request;
        let admitted_rows = self.admitted_rows();
        let end_registers = self.end.registers;
        let trace_layout = Arc::new(TraceLayout::new(&layout));
        let (trace, bits, summary, precompiles, final_pc, expand_input) =
            if let Ok(fields) = trace_layout.fields().packed::<u64>() {
                let spare = SpareExpansion {
                    columns: spare,
                    port_starts,
                    port_words,
                    precompile_records,
                };
                let (witness, bits, summary, records, pc, expand_input) = self.expand_columns(
                    &bytecode,
                    &trace_layout,
                    fields,
                    (cycles, spare, expand_scratch),
                    io,
                    record_precompiles,
                )?;
                (
                    WitnessTrace::Narrow(witness),
                    bits,
                    summary,
                    records,
                    pc,
                    expand_input,
                )
            } else {
                drop(spare);
                let fields = trace_layout
                    .fields()
                    .packed()
                    .map_err(BinaryJoltKernelError::from)
                    .map_err(BinaryJoltProverError::from)?;
                let spare = SpareExpansion {
                    columns: None,
                    port_starts,
                    port_words,
                    precompile_records,
                };
                let (witness, bits, summary, records, pc, expand_input) = self.expand_columns(
                    &bytecode,
                    &trace_layout,
                    fields,
                    (cycles, spare, expand_scratch),
                    io,
                    record_precompiles,
                )?;
                (
                    WitnessTrace::Wide(witness),
                    bits,
                    summary,
                    records,
                    pc,
                    expand_input,
                )
            };
        // Release tape and fragment storage before building port events and admission.
        drop(self);
        let ram_ports =
            RamPortEvents::from_expansion(cycles, final_ram_words, summary.starts, summary.words)
                .map_err(BinaryJoltProverError::from)?;
        let calls = summary.calls;
        let final_registers = std::iter::once(0)
            .chain(end_registers)
            .take(initial_registers.len())
            .collect();
        let mut witness = BinaryJoltWitness {
            layout,
            bytecode,
            bits: CommittedBits::Canonical(bits),
            trace,
            ram_ports,
            port_calls: calls.into(),
            precompile_records: precompiles.map(Arc::new),
            variant_cycles: summary.selectors,
            initial_ram: Arc::new(initial_ram),
            initial_registers,
            final_registers,
            final_ram: final_ram.unwrap_or_default(),
            final_pc,
            id: Default::default(),
        };
        if admitted_rows < cycles {
            witness.trace.set_constant_tail(admitted_rows)?;
        }
        Ok(FusedWitness {
            witness,
            expand_input,
        })
    }

    fn expand_columns<D: ExpandCacheSlot>(
        &mut self,
        bytecode: &StaticBytecode,
        trace_layout: &Arc<TraceLayout>,
        fields: PackedFields<'_, D>,
        (cycles, spare, expand_scratch): (usize, SpareExpansion<D>, ExpandInputScratch),
        io: &MemoryLayout,
        record_precompiles: bool,
    ) -> Result<ExpandedChunk<D>, ChunkingError> {
        let SpareExpansion {
            columns: spare_columns,
            port_starts: spare_starts,
            port_words: mut spare_port_words,
            precompile_records: spare_precompiles,
        } = spare;
        let code = bytecode.bytecode();
        let layout = trace_layout.layout();
        let encoder =
            ExpandTable::get_or_build(&self.expand_cache, layout, code, fields, &self.expander)?;
        let first = usize::try_from(self.start.row).map_err(|_| ChunkingError::Dimension)?;
        let stride = self.cut.record_counts.len();
        if self.fragment_record_offsets.len() != self.fragments.len().saturating_mul(stride) {
            return Err(ChunkingError::Dimension);
        }
        let totals = self.classes.offsets(&self.cut.record_counts)?;
        let mut buffers = IntegerBuffers::new(&totals)?;
        let mut record_destination = buffers.destinations();
        let mut tasks = Vec::new();
        let mut next = 0;
        let mut offsets = RecordOffsets::default();
        let fragment_count = self.fragments.len();
        let mut group_start = 0;
        while group_start < fragment_count {
            let group_end = (group_start + SEGMENTS_PER_TASK).min(fragment_count);
            let items = &self.fragments[group_start..group_end];
            let end = self
                .fragments
                .get(group_end)
                .map_or(self.admitted_rows(), |item| item.output_offset);
            let end_offsets = if group_end < fragment_count {
                self.classes.offsets(
                    &self.fragment_record_offsets[group_end * stride..(group_end + 1) * stride],
                )?
            } else {
                totals
            };
            let count = end.checked_sub(next).ok_or(ChunkingError::Dimension)?;
            let ports = end_offsets
                .ports
                .checked_sub(offsets.ports)
                .ok_or(ChunkingError::Dimension)?;
            tasks.push((
                count,
                (
                    group_start,
                    items,
                    record_destination.take(&offsets, &end_offsets)?,
                    offsets,
                    end_offsets,
                    next,
                    count,
                    ports,
                ),
            ));
            next = end;
            offsets = end_offsets;
            group_start = group_end;
        }
        record_destination.finish()?;
        if next != self.admitted_rows() {
            return Err(ChunkingError::Dimension);
        }
        let mut final_pc = self.end.pc;
        let mut summary = Records {
            starts: spare_starts,
            ..Records::default()
        };
        summary.starts.clear();
        let (padding, padding_emit) = if next < cycles {
            let filler = padding_fact(code, self.cut.ending, final_pc)?;
            final_pc = filler.next_pc;
            let row = encoder.encode_padding(
                next,
                &filler,
                self.end.word_zero,
                &mut summary.selectors,
                &mut summary.positions,
            )?;
            for count in &mut summary.selectors {
                *count *= (cycles - next) as u64;
            }
            (Some((row.words, row.digit, row.bits)), Some(row.emit))
        } else {
            (None, None)
        };
        let emit_expand = encoder.can_emit_expand();
        let fragment_offsets = self.fragment_record_offsets.as_slice();
        let bulk_data = &self.data;
        let classes = self.classes;
        let ((words, digits, bits), results) = self.expander.init_columns_reusing(
            cycles,
            1 << layout.log_sheets(),
            spare_columns,
            tasks,
            padding,
            |expander,
             (
                group_start,
                items,
                mut record_destination,
                mut offsets,
                end_offsets,
                start,
                count,
                ports,
            ),
             destination| {
                let mut records = Records {
                    starts: Vec::with_capacity(ports),
                    words: Vec::with_capacity(ports.saturating_mul(2)),
                    ..Records::default()
                };
                let mut task_records = record_precompiles
                    .then(|| preallocate_task_records(&offsets, &end_offsets))
                    .transpose()?;
                let mut emitter = emit_expand.then(|| TaskExpandEmitter::new(start, count, cycles));
                let mut replay_state = expander.replay_state();
                let mut cycle = start;
                for (local_idx, item) in items.iter().enumerate() {
                    if item.output_offset != cycle {
                        return Err(ChunkingError::Dimension);
                    }
                    let next_idx = group_start + local_idx + 1;
                    let after = if local_idx + 1 < items.len() {
                        classes.offsets(
                            &fragment_offsets[next_idx * stride..(next_idx + 1) * stride],
                        )?
                    } else {
                        end_offsets
                    };
                    let mut fragment_records = record_destination.take(&offsets, &after)?;
                    let mut port_offsets = offsets;
                    let before_records = task_records.as_ref().map_or([0; 4], |r| {
                        [
                            r.bigint.len(),
                            r.keccak.len(),
                            r.gf.len(),
                            r.carryless.len(),
                        ]
                    });
                    let fragment = item.fragment(bulk_data)?;
                    if let Some(emitter) = &mut emitter {
                        emitter.hint_word_zero(fragment.entry.word_zero);
                    }
                    expander.visit_expand(
                        &mut replay_state,
                        fragment,
                        task_records.as_mut(),
                        |step, event| {
                            let (advice, port_event) = encoder.encode_step_into(
                                cycle,
                                first,
                                step,
                                event,
                                destination,
                                &mut records.selectors,
                                &mut records.positions,
                                emitter.as_mut(),
                            )?;
                            if let Some((opcode, word)) = advice {
                                fragment_records.advice(cycle, opcode, word)?;
                            }
                            if let Some(port_event) = port_event {
                                records.starts.push((cycle, records.words.len()));
                                match port_event {
                                    ExpandPortEvent::Call(mut call) => {
                                        call.cycle -= first;
                                        append_call_words(
                                            &call,
                                            io,
                                            &mut port_offsets,
                                            &mut records.words,
                                        )?;
                                        records.calls.push(call);
                                    }
                                    ExpandPortEvent::Straddle {
                                        is_store,
                                        first_address,
                                        pre,
                                        deltas,
                                    } => {
                                        append_straddle_words(
                                            is_store,
                                            first_address,
                                            pre,
                                            deltas,
                                            io,
                                            &mut port_offsets,
                                            &mut records.words,
                                        )?;
                                    }
                                }
                            }
                            cycle += 1;
                            Ok::<_, ChunkingError>(())
                        },
                    )?;
                    if let Some(task_records) = &mut task_records {
                        check_and_rebase_fragment(
                            task_records,
                            before_records,
                            &offsets,
                            &after,
                            first,
                        )?;
                    }
                    fragment_records.finish()?;
                    offsets = after;
                }
                record_destination.finish()?;
                records.precompiles = task_records;
                Ok::<_, ChunkingError>((records, emitter.map(TaskExpandEmitter::finish)))
            },
        )?;
        // Recycle or release tape and fragments before merging records and building the witness view.
        recycle_slab(
            std::mem::take(&mut self.data),
            self.slab_recycle.take().as_ref(),
        );
        self.fragments = Vec::new();
        let mut offsets = std::mem::take(&mut self.fragment_record_offsets);
        if let Some(tx) = self.offsets_recycle.take() {
            if offsets.capacity() != 0 {
                offsets.clear();
                let _ = tx.try_send(offsets);
            }
        }
        let integer_records = buffers.finish();
        let mut port_words = Vec::with_capacity(results.len());
        let mut precompile_parts = record_precompiles.then(|| Vec::with_capacity(results.len()));
        let mut expand_tasks = Vec::with_capacity(if emit_expand { results.len() } else { 0 });
        let mut next_word = 0_usize;
        for (result, expand_part) in results {
            let next = next_word
                .checked_add(result.words.len())
                .ok_or(ChunkingError::Dimension)?;
            let (words, precompiles) = summary.append(result, next_word);
            port_words.push(words);
            if let (Some(parts), Some(part)) = (&mut precompile_parts, precompiles) {
                parts.push(part);
            }
            if let Some(part) = expand_part {
                expand_tasks.push(part);
            }
            next_word = next;
        }
        let expand_input = if emit_expand {
            finalize_expand_input(
                cycles,
                next,
                layout.configuration().zicclsm(),
                expand_tasks,
                padding_emit.as_ref(),
                &words,
                &digits,
                fields,
                code,
                expand_scratch,
            )
        } else {
            drop(expand_scratch);
            None
        };
        let precompiles = precompile_parts
            .map(|parts| merge_execution_records_reusing(&totals, parts, spare_precompiles))
            .transpose()?;
        let non_empty_port_words = port_words.iter().filter(|w| !w.is_empty()).count();
        summary.words = match non_empty_port_words {
            0 => Vec::new(),
            1 => port_words
                .into_iter()
                .find(|w| !w.is_empty())
                .unwrap_or_default(),
            _ => {
                par_concat_into(&port_words, &mut spare_port_words);
                spare_port_words
            }
        };
        let columns = HostTraceColumns { words, digits };
        let mut witness = Witness::new(Arc::clone(trace_layout), columns, bytecode)?;
        if layout.configuration().m() {
            witness.integer_records = Some(Arc::new(integer_records));
        }
        witness.precompile_cycles = Some(Arc::new(std::mem::take(&mut summary.positions)));
        Ok((witness, bits, summary, precompiles, final_pc, expand_input))
    }
}
