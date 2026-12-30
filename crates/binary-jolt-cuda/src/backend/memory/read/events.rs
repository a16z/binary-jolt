use binary_jolt_arith::straddle::{kind_code, Pair};
use binary_jolt_arith::{Bytecode, Configuration, Layout};
use binary_jolt_isa::PortCall;
use binary_jolt_kernels::memory::ports::{RamPortError, RamPortEvents, RamPortId, RamPortWord};
use binary_jolt_prover::plane::CycleReader;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFamily;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use std::ops::Range;
use std::sync::{Arc, PoisonError};
use std::thread::{self, Builder};
use tracing::Dispatch;

use super::{
    device_error, BinaryJoltProverError, BinaryWitnessView, BitsCommitmentScheme, CheckedInputs,
    CpuKernels, CudaSession, DigitWord, ProofScope, RamPortCounts,
};
use crate::device::schedule::ram::ports::{CallCounts, PortLease};
use crate::device::{RamDigest, ReadPortScratch, StreamInputs};

#[derive(Debug, Default)]
pub(in crate::backend) struct ReadPorts {
    prepared: Option<Box<PreparedEvents>>,
    pub(super) digest: Option<RamDigest>,
    pub(in crate::backend::memory) lease: Option<PortLease>,
}

#[derive(Debug)]
struct PreparedEvents {
    scope: ProofScope,
    events: RamPortEvents,
    bytecode: Arc<Bytecode>,
    layout: Layout,
    cycles: usize,
    plan: RamPortPlan,
    encoded: Encoded,
}

impl CudaSession<'_> {
    pub(in crate::backend) fn with_read_preparation<S: BitsCommitmentScheme, D: DigitWord, R>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        run: impl FnOnce() -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        let layouts = self.shape.memory_layouts_for(checked.families());
        let Some((binding, read)) = self.binding.as_ref().zip(layouts.read.as_ref()) else {
            return run();
        };
        if read.ingress.is_none() || witness.ram_port_events().is_empty() || !read.holds(checked) {
            return run();
        }
        let Ok(reader) = kernels.session().cycle_reader(witness) else {
            return run();
        };
        let plan = checked.port_plan();
        let hash = checked.continuation().is_none()
            && self.stream.is_some()
            && StreamInputs::can_cache_initial(self.context(), read.initial);
        let scratch = self.host_scratch.take_read_ports();
        // Keep CUDA and transcript access on the caller, including on a single-worker pool.
        let _overlap = tracing::info_span!("cuda.router_cycles.with_read_preparation").entered();
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let mut digest = None;
        let (result, encoded) = rayon::in_place_scope(|pool_scope| {
            if hash {
                let slot = &mut digest;
                let initial_ram = reader.common().initial_ram();
                let pool_dispatch = dispatch.clone();
                pool_scope.spawn(move |_| {
                    tracing::dispatcher::with_default(&pool_dispatch, || {
                        let _span =
                            tracing::info_span!("cuda.memory.read.precompute.digest").entered();
                        *slot = RamDigest::prepare(initial_ram);
                    });
                });
            }
            // Run both halves on dedicated threads joined before
            // exiting the pool scope, so a one-worker global pool cannot deadlock.
            thread::scope(|os_scope| {
                let worker = Builder::new()
                    .name("read-precompute-0".into())
                    .spawn_scoped(os_scope, || {
                        tracing::dispatcher::with_default(&dispatch, || {
                            let _span =
                                tracing::info_span!("cuda.memory.read.precompute").entered();
                            encode_two_core(&reader, plan, scratch, &dispatch)
                        })
                    });
                let result = run();
                let encoded = worker.ok().and_then(|handle| handle.join().ok());
                (result, encoded)
            })
        });
        let value = result?;
        if let Some(Ok(encoded)) = encoded {
            let mut ports = binding
                .ram_ports
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            ports.prepared = Some(Box::new(PreparedEvents {
                scope: kernels.session().proof_scope(),
                events: witness.ram_port_events().clone(),
                bytecode: Arc::clone(witness.bytecode()),
                layout: witness.layout().clone(),
                cycles: witness.cycle_count(),
                plan: plan.clone(),
                encoded,
            }));
            ports.digest = digest;
        }
        Ok(value)
    }

    pub(super) fn take_read_events(
        &self,
        scope: ProofScope,
        witness: BinaryWitnessView<'_>,
        plan: &RamPortPlan,
    ) -> Option<Encoded> {
        let prepared = self
            .binding
            .as_ref()?
            .ram_ports
            .lock()
            .ok()?
            .prepared
            .take()?;
        if prepared.scope == scope
            && &prepared.plan == plan
            && prepared.events.shares_source(witness.ram_port_events())
            && Arc::ptr_eq(&prepared.bytecode, witness.bytecode())
            && prepared.layout == *witness.layout()
            && prepared.cycles == witness.cycle_count()
        {
            Some(prepared.encoded)
        } else {
            self.host_scratch
                .return_read_ports(prepared.encoded.buffers);
            None
        }
    }

    pub(super) fn take_read_port_scratch(&self) -> [ReadPortScratch; 2] {
        self.host_scratch.take_read_ports()
    }

    pub(super) fn return_read_port_buffers(&self, buffers: [ReadPortScratch; 2]) {
        self.host_scratch.return_read_ports(buffers);
    }
}

#[derive(Debug)]
pub(super) struct Encoded {
    pub(super) buffers: [ReadPortScratch; 2],
    pub(super) calls: CallCounts,
    pub(super) counts: RamPortCounts,
}

struct EncodeState {
    configuration: Configuration,
    records: Vec<[u64; 6]>,
    deltas: Vec<u64>,
    calls: Vec<(PortCall, u32)>,
    counts: RamPortCounts,
}

impl EncodeState {
    fn new(
        configuration: Configuration,
        plan: &RamPortPlan,
        records: Vec<[u64; 6]>,
        deltas: Vec<u64>,
    ) -> Self {
        let calls = plan
            .families()
            .iter()
            .flat_map(|family| family.lowering.flavours())
            .filter(|flavour| flavour.active)
            .map(|flavour| (flavour.call, 0_u32))
            .collect();
        let writer_families = plan.writers().count();
        let counts = RamPortCounts {
            families: plan.families().len(),
            writer_families,
            protected: writer_families != 0,
            ..RamPortCounts::default()
        };
        Self {
            configuration,
            records,
            deltas,
            calls,
            counts,
        }
    }

    fn into_scratch(self) -> ReadPortScratch {
        ReadPortScratch {
            records: self.records,
            deltas: self.deltas,
        }
    }

    fn encode_record<D: DigitWord>(
        &mut self,
        reader: &CycleReader<'_, D>,
        family: &RamPortFamily,
        cycle: usize,
        words: &[RamPortWord],
        id: RamPortId,
    ) -> Result<(), BinaryJoltProverError> {
        let fetch = reader.port_fetch(cycle)?;
        let tag = u64::from(u32::try_from(cycle).map_err(|_| RamPortError::Capacity)?);
        let record = if let Some(crossing) = family.lowering.straddle_family() {
            let invalid = || RamPortError::Straddle { cycle };
            let [low, high] = words else {
                return Err(invalid().into());
            };
            let kind = fetch
                .variant
                .line_for(self.configuration)
                .access
                .and_then(|access| access.kind)
                .ok_or_else(invalid)?;
            let offset = fetch.pos & 7;
            if !crossing.pairs().contains(&Pair { kind, offset })
                || fetch.ram_index != low.address as u64
                || high.id != (RamPortId { lane: 1, ..id })
                || high.address != low.address + 1
                || words
                    .iter()
                    .any(|word| word.access.delta().is_some() != family.writes)
            {
                return Err(invalid().into());
            }
            self.counts.writers += usize::from(family.writes) * words.len();
            let code = kind_code(kind).ok_or_else(invalid)?;
            [
                tag | (u64::from(code) << 32) | (u64::from(offset) << 40),
                low.address as u64,
                low.access.old().ok_or_else(invalid)?,
                high.access.old().ok_or_else(invalid)?,
                low.access.delta().unwrap_or(0),
                high.access.delta().unwrap_or(0),
            ]
        } else {
            let (call, live) = self
                .calls
                .iter_mut()
                .find(|(call, _)| u64::from(call.advice_code()) == fetch.fetched.imm)
                .ok_or(RamPortError::Shape)?;
            if RamPortPlan::family(*call) != id.family {
                return Err(RamPortError::Shape.into());
            }
            *live += 1;
            let start = self.deltas.len();
            let [a, b, c] = call_bases(*call, id, words, &mut self.deltas)?;
            self.counts.writers += self.deltas.len() - start;
            [
                tag | (fetch.fetched.imm << 32) | (1 << 63),
                a,
                b,
                c,
                start as u64,
                id.record as u64,
            ]
        };
        self.counts.occurrences += words.len();
        self.counts.writer_groups += usize::from(family.writes);
        self.records.push(record);
        Ok(())
    }
}

struct Half {
    state: EncodeState,
    ranks: Vec<Option<Range<usize>>>,
}

// A failed speculative encoding is checked again in cycle order at Read, so
// a later port error cannot mask an earlier one or a router error.
pub(super) fn encode_reusing<D: DigitWord>(
    kernels: &CpuKernels<'_, D>,
    witness: BinaryWitnessView<'_>,
    plan: &RamPortPlan,
    [scratch, _]: [ReadPortScratch; 2],
) -> Result<Encoded, BinaryJoltProverError> {
    let reader = kernels
        .session()
        .cycle_reader(witness)
        .map_err(device_error)?;
    let total = reader.common().ram_port_events().record_count();
    let head = encode_range(&reader, plan, 0..total, scratch)?;
    finish(head.state, ReadPortScratch::default())
}

fn finish(mut head: EncodeState, tail: ReadPortScratch) -> Result<Encoded, BinaryJoltProverError> {
    head.counts.groups = head.records.len() + tail.records.len();
    head.counts.cycles = head.counts.groups;
    Ok(Encoded {
        calls: CallCounts::new(&head.calls).map_err(device_error)?,
        counts: head.counts,
        buffers: [head.into_scratch(), tail],
    })
}

fn encode_range<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    plan: &RamPortPlan,
    range: Range<usize>,
    scratch: ReadPortScratch,
) -> Result<Half, BinaryJoltProverError> {
    let witness = reader.common();
    let events = witness.ram_port_events();
    let ReadPortScratch {
        mut records,
        mut deltas,
    } = scratch;
    records.clear();
    records.reserve_exact(range.len());
    deltas.clear();
    if deltas.capacity() == 0 {
        deltas.reserve_exact(events.word_count().div_ceil(2));
    }
    let mut state = EncodeState::new(witness.layout().configuration(), plan, records, deltas);
    let mut ranks = vec![None; plan.families().len()];
    let head = range.start == 0;
    for index in range {
        let (cycle, words) = events.record_at(index).ok_or(RamPortError::Shape)?;
        let id = words.first().ok_or(RamPortError::Shape)?.id;
        let (family, rank) = plan
            .families()
            .iter()
            .zip(&mut ranks)
            .find(|(family, _)| family.id == id.family)
            .ok_or(RamPortError::Shape)?;
        let first = if head { 0 } else { id.record };
        let span = rank.get_or_insert(first..first);
        if id.record != span.end || id.port != 0 || id.lane != 0 {
            return Err(RamPortError::Shape.into());
        }
        span.end = span.end.checked_add(1).ok_or(RamPortError::Shape)?;
        state.encode_record(reader, family, cycle, words, id)?;
    }
    Ok(Half { state, ranks })
}

fn merge_encoded_halves(head: Half, tail: Half) -> Result<Encoded, BinaryJoltProverError> {
    for (left, right) in head.ranks.iter().zip(&tail.ranks) {
        let next = left.as_ref().map_or(0, |r| r.end);
        if right.as_ref().is_some_and(|r| r.start != next) {
            return Err(RamPortError::Shape.into());
        }
    }
    let (mut head, mut tail) = (head.state, tail.state);
    // Crossing deltas are inline. Calls index the concatenated writing-port stream.
    let delta_offset = head.deltas.len() as u64;
    if delta_offset != 0 {
        for [tag, _, _, _, start, _] in &mut tail.records {
            if *tag & (1 << 63) != 0 {
                *start = start
                    .checked_add(delta_offset)
                    .ok_or(RamPortError::Capacity)?;
            }
        }
    }
    for ((_, left), (_, right)) in head.calls.iter_mut().zip(&tail.calls) {
        *left = left.checked_add(*right).ok_or(RamPortError::Capacity)?;
    }
    head.counts.occurrences += tail.counts.occurrences;
    head.counts.writers += tail.counts.writers;
    head.counts.writer_groups += tail.counts.writer_groups;
    finish(head, tail.into_scratch())
}

fn encode_two_core<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    plan: &RamPortPlan,
    [left, right]: [ReadPortScratch; 2],
    dispatch: &Dispatch,
) -> Result<Encoded, BinaryJoltProverError> {
    let total = reader.common().ram_port_events().record_count();
    if total < 2 {
        let head = encode_range(reader, plan, 0..total, left)?;
        return finish(head.state, right);
    }
    let mid = total / 2;
    thread::scope(|scope| {
        let worker = Builder::new()
            .name("read-precompute-1".into())
            .spawn_scoped(scope, || {
                tracing::dispatcher::with_default(dispatch, || {
                    let _span = tracing::info_span!("cuda.memory.read.precompute.half1").entered();
                    encode_range(reader, plan, mid..total, right)
                })
            })
            .map_err(|_| RamPortError::Shape)?;
        let head = {
            let _span = tracing::info_span!("cuda.memory.read.precompute.half0").entered();
            encode_range(reader, plan, 0..mid, left)
        };
        let tail = worker.join().map_err(|_| RamPortError::Shape)?;
        merge_encoded_halves(head?, tail?)
    })
}

fn call_bases(
    call: PortCall,
    id: RamPortId,
    mut words: &[RamPortWord],
    deltas: &mut Vec<u64>,
) -> Result<[u64; 3], RamPortError> {
    let mut bases = [0; 3];
    for (port, abi) in call.ports().enumerate() {
        let (lanes, rest) = words
            .split_at_checked(abi.words)
            .ok_or(RamPortError::Shape)?;
        words = rest;
        bases[port] = lanes.first().ok_or(RamPortError::Shape)?.address as u64;
        for (lane, word) in lanes.iter().enumerate() {
            if word.id != (RamPortId { port, lane, ..id })
                || word.access.delta().is_some() != abi.access.writes()
            {
                return Err(RamPortError::Shape);
            }
            if let Some(delta) = word.access.delta() {
                deltas.push(delta);
            }
        }
    }
    if !words.is_empty() {
        return Err(RamPortError::Shape);
    }
    Ok(bases)
}
