use std::{
    iter, mem,
    path::{Path, PathBuf},
    sync::Arc,
    thread::{self, Builder},
};

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use super::{NativeSegmentOptions, NativeSegmentProgram};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use crate::PrebuiltGuest;
use binary_jolt_arith::{
    family::capacity::{RecordEntries, RecordEntry, RecordType},
    TraceExponent,
};
use binary_jolt_cuda::{
    device::{
        execute::{ExecChunkInput, ExecProgram, ExecRecordDomains},
        ExpandCapacity,
    },
    CudaBackend, DeviceExecTarget, GpuError, MemoryWork, Shape,
};
use binary_jolt_prover::{
    continuation::{capacity::CapacityPolicy, reserve_scout_chunk, SCOUT_BATCH_SIZE},
    error::BinaryJoltProverError,
    plane::{DeviceChunkInputs, DeviceChunkWitness},
    prover::prove_device_with_untrusted_advice_observed_in,
};
use binary_jolt_tracer::segment::{Segment, SEGMENT_ROWS};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::{
    admission::{
        descriptor::{DomainContext, RegistrationDescriptor},
        Dimensions,
    },
    advice::{check_context, AdviceRegion},
    continuation::Role,
    join::union::decode_output,
    program::ProgramMode,
    statement::{CheckedInputs, FamilyDescriptor, Statement},
    whir::WhirBits,
};
use jolt_program::execution::TraceInputs;
use tracing::field::Empty;

use super::{
    ends_with_success, node_rows, BinaryJoltBackend, BinaryJoltProgram, Bytecode, DecodeMode,
    Error, Guest, GuestImage, HostNode, LeafPreparation, NodeImage, NodeKind, NodeProof,
    NodeProver, NodeResult, NodeRowsError, NodeSource, PipelineResult, SerializedNodeProof,
    TRACE_CAP,
};

/// Proves recursion nodes on one CUDA device from scouted segments, allocating
/// or replanning its arena on dispatch.
#[derive(Default)]
pub struct GpuNodeProver {
    ordinal: usize,
    scout_dir: Option<PathBuf>,
    arena: Option<Arena>,
    idle: Option<CudaBackend>,
    next_plan_token: u64,
}

struct Arena {
    program: [u8; 32],
    advice_log_words: u8,
    expansion: ExpandCapacity,
    families: FamilyDescriptor,
    shape: Shape,
    backend: CudaBackend,
}

struct GpuNodePlan {
    program: [u8; 32],
    advice_log_words: u8,
    expansion: ExpandCapacity,
    families: FamilyDescriptor,
    committed_rows: usize,
    shape: Shape,
}

pub struct GpuNodeRequest {
    statement: Statement,
    advice: Vec<u8>,
    exec_program: Arc<ExecProgram>,
    exec_input: ExecChunkInput,
    cycles: usize,
    expanded_rows: usize,
    final_pc: u64,
    initial_ram: Vec<(u64, u64)>,
    final_ram: Arc<Vec<u64>>,
    initial_registers: Vec<u64>,
    final_registers: Vec<u64>,
    #[cfg(all(test, unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    records: RecordEntries,
    plan: GpuNodePlan,
}

fn device(error: impl Into<Box<dyn Error + Send + Sync>>) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(error.into())
}

impl GpuNodeProver {
    pub fn new(ordinal: usize) -> Self {
        Self {
            ordinal,
            scout_dir: None,
            arena: None,
            idle: None,
            next_plan_token: 0,
        }
    }

    /// Bind every loaded node to the authenticated scout in this directory.
    #[must_use]
    pub fn with_prebuilt_scout(mut self, directory: PathBuf) -> Self {
        self.scout_dir = Some(directory);
        self
    }

    /// Build the segment object on the builder from the same admitted guest and key.
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    pub fn build_node_scout(guest: PrebuiltGuest, directory: &Path) -> PipelineResult<()> {
        let image = HostNode::load(
            guest.image,
            NodeKind::Upper,
            rows::node()?,
            Some(&guest.key),
        )?;
        let node = image.prepared;
        let _ = NativeSegmentProgram::build_prebuilt_dir(
            directory,
            &node.source.program,
            DecodeMode::DataHoles,
            node.preprocessing.bytecode(),
            Some(node.source.protected),
            &node.source.scout_domains.0,
            NativeSegmentOptions::default(),
        )?;
        Ok(())
    }

    fn finish_backends(&mut self) -> Result<(), GpuError> {
        let mut first_error = None;
        if let Some(arena) = self.arena.take() {
            if let Err(error) = arena.backend.finish_idle() {
                let _ = first_error.get_or_insert(error);
            }
        }
        if let Some(backend) = self.idle.take() {
            if let Err(error) = backend.finish_idle() {
                let _ = first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }
}

impl NodeSource {
    fn load_segment(&mut self, directory: &Path, bytecode: &Bytecode) -> PipelineResult<()> {
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            self.segment = Some(NativeSegmentProgram::load_prebuilt_dir(
                directory,
                &self.program,
                DecodeMode::DataHoles,
                bytecode,
                Some(self.protected.clone()),
                &self.scout_domains.0,
                NativeSegmentOptions::default(),
            )?);
            Ok(())
        }
        #[cfg(not(all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))))]
        {
            let _ = (directory, bytecode);
            Err("GPU nodes require a native segment scout".into())
        }
    }
}

impl NodeProver for GpuNodeProver {
    type Image = HostNode;
    type Request = GpuNodeRequest;
    type Proof = SerializedNodeProof;

    fn load(
        &mut self,
        image: GuestImage,
        kind: NodeKind,
        row: RegistrationDescriptor,
        key: Option<&[u8]>,
    ) -> PipelineResult<NodeImage<HostNode>> {
        // Release any arena from an earlier run before a new base stream allocates on the card.
        self.finish_backends()?;
        let directory = self
            .scout_dir
            .as_deref()
            .ok_or("missing prebuilt node scout directory")?;
        let (guest, memory, protected, pending, admission) =
            Guest::prepare_node_scout(&image.elf, &image.traps, kind, &row, key)?;
        let prepare_source = || -> PipelineResult<NodeSource> {
            // Admission decoded this ELF under the registration's profile. The
            // scout consumes only its source and bytecode, never the pending key.
            let (mut source, scout) = NodeSource::new(
                image.elf,
                guest,
                memory,
                protected,
                |elf, image, profile| {
                    BinaryJoltProgram::from_predecoded_with_mode(
                        elf,
                        image,
                        profile,
                        DecodeMode::DataHoles,
                    )
                },
            )?;
            let load = tracing::info_span!("recursion.node.scout.load")
                .in_scope(|| source.load_segment(directory, scout.bytecode()));
            source.program.join_prebuilt_segment_source()?;
            load?;
            Ok(source)
        };
        // The commitment uses Rayon. Never block a worker waiting for work
        // that may need the same pool.
        let (source, preprocessing) = if rayon::current_thread_index().is_some() {
            (prepare_source()?, pending.finish(&admission)?)
        } else {
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            thread::scope(|scope| -> PipelineResult<_> {
                let commitment =
                    Builder::new()
                        .name("node-key".into())
                        .spawn_scoped(scope, move || {
                            tracing::dispatcher::with_default(&dispatch, || {
                                pending.finish(&admission)
                            })
                        })?;
                let source = prepare_source();
                let key = commitment.join();
                let source = source?;
                let preprocessing = key.map_err(|_| "node key worker panicked")??;
                Ok((source, preprocessing))
            })?
        };
        let loaded = HostNode::bind(source, preprocessing, kind, row)?;
        if key.is_some_and(|expected| expected != loaded.key) {
            return Err("node key disagrees with admitted ELF".into());
        }
        Ok(loaded)
    }

    #[expect(non_snake_case, reason = "dimension names follow the cycle layout")]
    fn prepare(node: &HostNode, public: &[u8], advice: &[u8]) -> NodeResult<GpuNodeRequest> {
        let public = node
            .source
            .input_binding
            .encode_checked(public, node.source.memory.max_input_size)?;
        let _ = AdviceRegion::new(&node.source.layout, advice.len() as u64)?;
        let pre = &node.preprocessing;
        let bytecode = pre.bytecode();
        let scouting = tracing::info_span!(
            "recursion.node.scout",
            batches = Empty,
            segments = Empty,
            recycled_words = Empty
        )
        .entered();
        let mut scout = node.start_segment(TraceInputs::new(
            public.clone(),
            advice.to_vec(),
            Vec::new(),
            node.source.memory,
        ))?;
        if let Some(slab) = node.exec_programs.take_scout_slab() {
            let _ = scouting.record("recycled_words", slab.tape.capacity());
            scout.install_recycled_slab(slab);
        }
        let domain_count = node.source.scout_domains.0.count();
        let domain_types = &node.source.scout_domains.1;
        let mut counts = [0_u64; RecordType::COUNT];
        let mut segments = Vec::new();
        let mut expanded_rows = 0_usize;
        let mut highest_word = 0_u64;
        let mut batch = vec![Segment::default(); SCOUT_BATCH_SIZE];
        let mut batches = 0_usize;
        loop {
            let remaining = (TRACE_CAP - expanded_rows) / SEGMENT_ROWS;
            let limit = remaining.clamp(1, SCOUT_BATCH_SIZE);
            let (produced, _) = scout.next_segments_into(&mut batch[..limit])?;
            if produced == 0 {
                break;
            }
            batches += 1;
            for &seg in &batch[..produced] {
                let seg_rows = usize::try_from(seg.census.rows)?;
                expanded_rows = expanded_rows
                    .checked_add(seg_rows)
                    .ok_or(NodeRowsError::Overflow)?;
                if expanded_rows > TRACE_CAP {
                    return Err(NodeRowsError::AboveCap {
                        rows: expanded_rows,
                        cap: TRACE_CAP,
                    }
                    .into());
                }
                highest_word = highest_word.max(seg.census.highest_word);
                // Small guests need no full-chunk allocation. Grow the slab once for production nodes.
                if segments.len() == (1 << 22) / SEGMENT_ROWS {
                    reserve_scout_chunk(&mut scout, TRACE_CAP, domain_count);
                    let _ = segments
                        .try_reserve((TRACE_CAP / SEGMENT_ROWS).saturating_sub(segments.len()));
                }
                let start = usize::try_from(seg.census.record_start)?;
                let end = start
                    .checked_add(domain_count)
                    .ok_or("node segment record count overflow")?;
                let slice = scout
                    .data()
                    .record_counts
                    .get(start..end)
                    .ok_or("node segment record counts out of bounds")?;
                for (dom, &count) in slice.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    let ty = domain_types
                        .get(dom)
                        .copied()
                        .ok_or("node segment emitted unknown record domain")?;
                    if matches!(ty, RecordType::Bigint(_)) {
                        return Err("recursion node trace contains a bigint instruction".into());
                    }
                    counts[usize::from(ty.id())] = counts[usize::from(ty.id())]
                        .checked_add(count)
                        .ok_or("node record count overflow")?;
                }
                segments.push(seg);
            }
        }
        let _ = scouting.record("batches", batches);
        let _ = scouting.record("segments", segments.len());
        if segments.is_empty() {
            return Err("node execution produced zero segments".into());
        }
        let final_ckpt = scout.checkpoint();
        let final_pc = final_ckpt.pc;
        if !ends_with_success(bytecode, scout.device(), final_pc, &public, advice) {
            return Err(
                "node execution failed the SUCCESS halt, public input or advice checks".into(),
            );
        }
        drop(scouting);
        let planning = tracing::info_span!("recursion.node.plan").entered();
        let mut device_io = scout.device().clone();
        let region =
            AdviceRegion::new(&node.source.layout, device_io.untrusted_advice.len() as u64)?;
        let receipt = decode_output(&device_io.outputs)?;
        if receipt.kind != node.kind {
            return Err("node receipt kind disagrees with the proof mode".into());
        }
        let verifier = pre.verifier();
        let metadata = verifier.program().metadata();
        let highest_address = node
            .source
            .layout
            .get_lowest_address()
            .checked_add(highest_word.checked_mul(8).ok_or(NodeRowsError::Overflow)?)
            .ok_or(NodeRowsError::Overflow)?;
        let log_K_ram =
            node_rows::ram_exponent(&node.source.layout, metadata, region, Some(highest_address))?;
        let log_T = node_rows::node_exponent(expanded_rows, TRACE_CAP)?;
        node.row.validate_context::<WhirBits>(&DomainContext {
            dimensions: Dimensions {
                trace_bits: log_T,
                ram_bits: log_K_ram,
                bytecode_bits: node.bytecode_bits,
            },
            mode: ProgramMode::Committed,
            role: Role::Single,
            parameter_set: node.row.fields().parameter_set,
            metadata,
        })?;
        let advice_bytes = mem::take(&mut device_io.untrusted_advice);
        let statement = Statement {
            continuation: None,
            device: device_io,
        };
        let log_trace = TraceExponent::try_from(u64::from(log_T))?;
        verifier.admit_default_integer_route(&statement, log_trace)?;
        check_context(verifier, &statement, log_trace)?;

        let ram_words = 1_usize
            .checked_shl(u32::from(log_K_ram))
            .ok_or(NodeRowsError::Overflow)?;
        let ram = tracing::info_span!("recursion.node.final_ram", ram_words).entered();
        let mut final_ram = vec![0_u64; ram_words];
        scout.copy_final_ram_into_zeroed(&mut final_ram);
        drop(ram);
        let data = scout.take_data();
        drop(scout);

        let policy = CapacityPolicy::default();
        let mut entries = Vec::new();
        for (id, count) in counts.into_iter().enumerate() {
            let ty = RecordType::from_id(id as u8).ok_or("unknown node record type")?;
            let count = u32::try_from(count)?;
            if let Some(capacity) = policy.capacity(ty, count)? {
                entries.push(RecordEntry::new(
                    ty,
                    capacity.get(),
                    ty.has_count().then_some(count),
                )?);
            }
        }
        let records = RecordEntries::new(entries)?;
        #[cfg(all(test, unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        let saved_records = records.clone();
        let checked = CheckedInputs::of_record_header(
            pre, &statement, log_trace, log_K_ram, records, final_pc, true,
        )?;
        let initial_ram = node.initial_ram(&checked, &advice_bytes)?;
        let regs = checked.layout().configuration().register_count();
        let initial_registers = vec![0_u64; regs];
        let final_registers: Vec<u64> = iter::once(0)
            .chain(final_ckpt.registers)
            .take(regs)
            .collect();
        let cycles = 1_usize
            .checked_shl(u32::from(log_T))
            .ok_or(NodeRowsError::Overflow)?;
        let committed_rows = cycles
            .checked_shl(checked.families().placement().log_committed_sheets() as u32)
            .ok_or(NodeRowsError::Overflow)?;
        let expansion = ExpandCapacity::for_descriptor(checked.families(), bytecode.rows().len());
        let shape_span = tracing::info_span!(
            "recursion.node.shape",
            expanded_rows,
            cycles,
            committed_rows
        );
        let pack_span = tracing::info_span!("cuda.exec.pack");
        // Packing needs the checked layout, but no tables from the device plan.
        let pack = || -> NodeResult<_> {
            let program = node
                .exec_programs
                .get(pre, checked.families().layout(), || {
                    Ok(ExecRecordDomains::from_record_domains(
                        &node.source.scout_domains.0,
                    ))
                })?;
            let input = ExecChunkInput::from_segment_data(
                &program, bytecode, &segments, data, cycles, final_pc,
            )
            .map_err(device)?;
            Ok((program, input))
        };
        let (shape, packed) = {
            let mut guard = node
                .artifacts
                .lock()
                .map_err(|_| device("node planner poisoned"))?;
            let artifacts = &mut *guard;
            let build = || Shape::strict_node(pre, &checked, region, expansion, artifacts);
            rayon::join(|| shape_span.in_scope(build), || pack_span.in_scope(pack))
        };
        let shape = shape.map_err(device)?;
        let (exec_program, exec_input) = packed?;
        let plan = GpuNodePlan {
            program: node.program_digest,
            advice_log_words: region.log_words(),
            expansion,
            families: checked.families().clone(),
            committed_rows,
            shape,
        };
        drop(planning);
        Ok(GpuNodeRequest {
            statement,
            advice: advice_bytes,
            exec_program,
            exec_input,
            cycles,
            expanded_rows,
            final_pc,
            initial_ram,
            final_ram: Arc::new(final_ram),
            initial_registers,
            final_registers,
            #[cfg(all(test, unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
            records: saved_records,
            plan,
        })
    }

    fn dispatch(
        &mut self,
        node: &HostNode,
        request: GpuNodeRequest,
    ) -> NodeResult<SerializedNodeProof> {
        self.dispatch_with_lookahead(node, request, || {})
    }

    fn dispatch_with_lookahead(
        &mut self,
        node: &HostNode,
        request: GpuNodeRequest,
        start_next: impl FnOnce(),
    ) -> NodeResult<SerializedNodeProof> {
        let GpuNodeRequest {
            statement,
            advice,
            exec_program,
            exec_input,
            cycles,
            expanded_rows,
            final_pc,
            initial_ram,
            final_ram,
            initial_registers,
            final_registers,
            #[cfg(all(test, unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
                records: _,
            plan,
        } = request;
        let pre = &node.preprocessing;
        let matches_arena = self.arena.as_ref().is_some_and(|arena| {
            arena.program == plan.program
                && arena.advice_log_words == plan.advice_log_words
                && arena.expansion.holds(plan.expansion)
                && arena.families == plan.families
        });
        let binding = tracing::info_span!("recursion.node.bind", matches_arena).entered();
        if !matches_arena {
            // Sessions borrow their original shape. Replan the idle backend when one exists.
            let existing = self
                .arena
                .take()
                .map(|arena| arena.backend)
                .or_else(|| self.idle.take());
            let backend = match existing {
                Some(backend) => backend.replan(&plan.shape).map_err(device)?,
                None => CudaBackend::new(self.ordinal, &plan.shape).map_err(device)?,
            };
            self.arena = Some(Arena {
                program: plan.program,
                advice_log_words: plan.advice_log_words,
                expansion: plan.expansion,
                families: plan.families.clone(),
                shape: plan.shape,
                backend,
            });
        }
        self.next_plan_token = self.next_plan_token.wrapping_add(1).max(1);
        let plan_token = self.next_plan_token;
        let bytes = exec_input.h2d_breakdown(exec_program.program_bytes());
        let counts = exec_input.sidecar_counts();
        let wire = {
            let arena = self
                .arena
                .as_ref()
                .ok_or_else(|| device("missing node CUDA arena"))?;
            let session = arena.backend.session(&arena.shape).map_err(device)?;
            if !session.stage_image(pre) {
                return Err(device("could not stage the node image").into());
            }
            let target = DeviceExecTarget::single_chunk(
                plan.program,
                plan_token,
                cycles,
                plan.committed_rows,
            );
            drop(binding);
            let exec_out = tracing::info_span!(
                "recursion.node.replay",
                segments = exec_input.segment_count(),
                h2d_bytes = bytes.total_with_program_bytes(),
                tape_bytes = bytes.tape_bytes,
                binary = counts.binary,
                ports = counts.port,
                straddles = counts.straddle,
                m = counts.m,
            )
            .in_scope(|| session.execute_device_segments(pre, target, &exec_program, exec_input))?;
            let assembling = tracing::info_span!("recursion.node.sidecars").entered();
            let witness = DeviceChunkWitness::from_device_sidecars(DeviceChunkInputs {
                layout: plan.families.layout().clone(),
                bytecode: pre.shared_bytecode().clone(),
                cycles,
                constant_tail: (expanded_rows < cycles).then_some(expanded_rows),
                initial_ram: Arc::new(initial_ram),
                initial_registers,
                final_registers,
                final_ram,
                final_pc,
                capacity_policy: CapacityPolicy::default(),
                post_words: exec_out.post_words,
                io: statement.device.memory_layout.clone(),
                sidecars: exec_out.sidecars,
                exec_id: Some(exec_out.exec_id),
            })?;
            drop(assembling);
            // Admission and GF forms still use the host pool through the outer proof.
            let mut start_next = Some(start_next);
            let wire = prove_device_with_untrusted_advice_observed_in(
                pre,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
                &session,
                &advice,
                |batch| {
                    if batch == "router.slots" {
                        if let Some(start) = start_next.take() {
                            start();
                        }
                    }
                },
            )?;
            if !session.strict_release_completions().published
                || session.memory_fallbacks() != MemoryWork::default()
            {
                return Err(device("incomplete strict CUDA node proof").into());
            }
            wire
        };
        Ok(SerializedNodeProof {
            statement,
            wire,
            expanded_rows,
        })
    }

    fn prepare_ahead(
        _active: Option<&GpuNodeRequest>,
    ) -> Option<LeafPreparation<HostNode, GpuNodeRequest>> {
        rayon::current_thread_index()
            .is_none()
            .then_some(Self::prepare)
    }

    fn expanded_rows(request: &GpuNodeRequest) -> Option<usize> {
        Some(request.expanded_rows)
    }

    fn proof_bytes(proof: &SerializedNodeProof) -> Option<usize> {
        Some(proof.wire.len())
    }

    fn verify(node: &HostNode, proof: SerializedNodeProof) -> NodeResult<NodeProof> {
        node.verify(proof)
    }

    fn route(&self) -> &'static str {
        "strict_node_cuda"
    }

    fn reuse_cuda_backend(&mut self, ordinal: usize, backend: CudaBackend) {
        if self.ordinal == ordinal && self.arena.is_none() {
            self.idle = Some(backend);
        }
    }

    fn finish(mut self) -> PipelineResult<()> {
        self.finish_backends()?;
        Ok(())
    }
}

#[cfg(all(test, unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
#[expect(
    clippy::unwrap_used,
    reason = "the synthetic node must prove and verify"
)]
mod tests;
