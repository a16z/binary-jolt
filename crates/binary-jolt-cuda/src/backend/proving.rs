//! Dispatch each proof stage through its bound CUDA session.

use super::pcs::CompactCommitInput;
use super::*;
use crate::device::schedule::preparation_pool;
use crate::device::telemetry::Producer;
use crate::device::whir::FoldedAuxiliaryOracle;
use binary_jolt_arith::linear::{EquationError, Unsupported};
use binary_jolt_prover::prover::backend::{
    KeccakNativeProof, KeccakProverError, PortPartition, RoutedClaims,
};
use binary_jolt_prover::stages::link::keccak::port_link::ShardDraws;

impl Shape {
    pub(super) fn slots_fold_stage(&self, families: &FamilyDescriptor) -> Stage {
        // A hosted auxiliary outcome keeps OUTER scratch until the caller
        // finishes the batch. A joint sparse proof publishes only endpoints.
        if self
            .bitz_layouts_for(families)
            .is_some_and(|bitz| bitz.sparse.is_empty() && bitz.auxiliary_reduction().is_some())
        {
            Stage::Slots
        } else {
            Stage::Outer
        }
    }
}

impl CudaSession<'_> {
    fn device_shards_stream<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        (transcript, vectors): (&mut T, &mut VectorProver),
        wire: &mut WireOutput,
        sends: &mut ClearSends,
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        use super::bitz::shared::Kernels;
        use binary_jolt_prover::stages::link::keccak::port_link;
        let mut receipt = None;
        let proof = port_link::prove_device_shards(
            partitions,
            events,
            (
                transcript,
                ShardDraws::<VectorProver>::Stream(vectors, wire, sends),
            ),
            |shape, inputs, point| Kernels::seed(self, shape, inputs, point, &mut receipt),
        )?;
        if receipt.is_none() {
            return Err(device(BitzError::ScheduleReceipt).into());
        }
        Ok(proof)
    }

    fn has_resident_ports_for<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
    ) -> bool {
        self.for_proof(checked).is_ok_and(|session| {
            session.bind_scope(proof).is_ok()
                && session
                    .shape
                    .memory_layouts_for(checked.families())
                    .covers_hosted_ports(checked)
        })
    }

    fn prove_bitz_front<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        input: BitzInput<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
        sends: &mut ClearSends,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let admitted = AdmittedArithmetic::from_checked(checked).map_err(device)?;
        let strict = self.is_strict();
        let joint = admitted.is_bigint_route();
        let bigint_input = matches!(&input, BitzInput::Bigint { .. });
        let placed_layout = self.shape.bitz_layouts_for(checked.families());
        // `prove_strict_bigint_with_keccak` records the stage for live shared ticks.
        let tracked_by_ticks = admitted.has_live_arithmetic()
            && self.has_strict_bigint()
            && matches!(&input, BitzInput::Shared(adapter) if adapter.has_shared_ticks());
        let prove = |session: &CudaSession<'_>| {
            if let BitzInput::Shared(adapter) = input {
                if adapter.has_shared_ticks() && session.has_strict_bigint() {
                    return adapter.with_shared_keccak(
                        transcript,
                        sends,
                        |transcript, vectors, keccak| {
                            session.prove_strict_bigint_with_keccak(
                                checked,
                                &admitted,
                                transcript,
                                keccak,
                                Some(vectors),
                                wire,
                            )
                        },
                    );
                }
                if adapter.has_shared_ticks() {
                    return Err(session.fail_device_stage("keccak.shared"));
                }
            }
            match session.prove_strict_bigint(checked, &admitted, transcript, None, None, wire)? {
                StrictDispatch::Completed(run) => return Ok(*run),
                StrictDispatch::NotInstalled => {}
            }
            if (strict && (joint || bigint_input)) || placed_layout.is_some() {
                if let Some(layouts) = session.shape.bitz_layouts_for(checked.families()) {
                    return layouts.submit_placed(&session.context, None);
                }
                bitz::check_placement(true, joint || placed_layout.is_some(), bigint_input)?;
            }
            bitz::check_placement(true, joint, bigint_input)?;
            if !admitted.has_live_arithmetic() {
                return Ok(IntegerRun::empty());
            }
            Err(session.fail_device_stage("bitz.arithmetic"))
        };
        if tracked_by_ticks {
            prove(self)
        } else if (strict
            && (joint || bigint_input)
            && (admitted.has_live_arithmetic() || !self.has_strict_bigint()))
            || placed_layout.is_some()
        {
            // A direct request without ingress still gets the typed placement error.
            match self.for_proof(checked) {
                Ok(proof) => proof.track(Stage::Bitz, || prove(&proof)),
                Err(_) => self.track_for(None, Stage::Bitz, || prove(self)),
            }
        } else if admitted.has_live_arithmetic() {
            let proof = self.for_proof(checked)?;
            proof.track(Stage::Bitz, || prove(&proof))
        } else {
            prove(self)
        }
    }
}

impl ProvingBackend for CudaSession<'_> {
    type Oracle<S: BitsCommitmentProver> = CudaOracle<S>;
    type Sink = ClearSends;

    fn hooks(&self) -> BackendHooks<'_> {
        let snapshots = if let Some(oracles) = self.oracles {
            oracles.hooks().snapshots
        } else if self.shape.is_release_oracle() {
            Some(self as &dyn ContinuationSnapshots)
        } else {
            self.shape
                .continuation_snapshot_slots()
                .map(|_| self as &dyn ContinuationSnapshots)
        };
        BackendHooks {
            snapshots,
            integer_mask: None,
        }
    }

    fn query<S: BitsCommitmentScheme>(
        &self,
        op: BackendQuery<'_, '_, S>,
    ) -> Result<QueryOut, BinaryJoltProverError> {
        match op {
            BackendQuery::CheckConfiguration(configuration) => {
                if self.shape.strict_release_configuration() != Some(configuration) {
                    return Err(device(CudaError::Configuration { configuration }));
                }
                strict_release_configuration_capability(configuration).map_err(device)?;
                Ok(QueryOut::Unit)
            }
            BackendQuery::HasResidentPorts { checked, proof } => {
                Ok(QueryOut::Bool(self.has_resident_ports_for(checked, proof)))
            }
            BackendQuery::PromoteBigintResident {
                checked,
                proof,
                family,
            } => Ok(QueryOut::Promoted(
                self.for_proof(checked)?
                    .promote_strict_bigint_resident(checked, proof, family)?,
            )),
            BackendQuery::ReleaseBigintResident(proof) => {
                self.clear_attached_bigint(Some(proof));
                Ok(QueryOut::Unit)
            }
            BackendQuery::RecordSharedKeccakSplit {
                checked,
                vector_draws,
                proof_fields,
            } => {
                self.record_strict_shared_keccak_split(checked, vector_draws, proof_fields)?;
                Ok(QueryOut::Unit)
            }
            BackendQuery::CheckHostBigintRegistration { .. } => {
                Err(self.fail_device_stage("bigint.register"))
            }
        }
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        self.ingress_and_commit_compact_stream(
            input.checked,
            input.commit,
            CompactCommitInput {
                rows: input.rows,
                compact: input.compact,
                rects: input.rects,
                reader: input.reader,
            },
            transcript,
        )
    }

    fn open_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
        _sends: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError> {
        if !request.equations.is_empty() {
            return Err(scheme(EquationError::Unsupported(Unsupported::Device)));
        }
        let scope = self.oracle_proof_scope(&oracle);
        self.check_strict_bigint_whir_close(oracle.device_shape(), scope)
            .map_err(scheme)?;
        let opened = self.open_tracked(setup, oracle, request.request, transcript, wire);
        if opened.is_err() {
            self.invalidate_strict_bigint();
            return opened;
        }
        if self.shape.is_strict_release() && self.resident_session_binding().active_generation != 0
        {
            self.verify_strict_release_after_main_open()
                .map_err(scheme)?;
        }
        opened
    }

    fn advice<T: PreparedTranscript>(
        &self,
        op: AdviceOp<'_, '_, T, Self::Sink>,
    ) -> Result<AdviceOut, BinaryJoltProverError> {
        match op {
            AdviceOp::Commit {
                region,
                rows,
                transcript,
            } => {
                let committed = self.run_in_session_mode(|| {
                    let _observation = Observation::isolate();
                    self.oracles
                        .unwrap_or(self)
                        .commit_session_advice(region, rows, transcript)
                })?;
                Ok(AdviceOut::Committed(Box::new(committed)))
            }
            AdviceOp::Reduce {
                state,
                expected_generation,
                request,
                transcript,
                wire,
                sends: _,
            } => {
                let reduced = self.run_in_session_mode(|| {
                    let _observation = Observation::isolate();
                    self.oracles.unwrap_or(self).reduce_session_advice_stream(
                        state,
                        expected_generation,
                        request,
                        transcript,
                        wire,
                    )
                })?;
                Ok(AdviceOut::Reduced(Box::new(reduced)))
            }
            AdviceOp::Open {
                state,
                expected_generation,
                opening,
                transcript,
                wire,
                sends: _,
            } => {
                self.oracles.unwrap_or(self).open_session_advice_stream(
                    state,
                    expected_generation,
                    opening,
                    transcript,
                    wire,
                )?;
                Ok(AdviceOut::Opened)
            }
        }
    }

    fn front<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        op: FrontOp<'_, '_, '_, S, T, D, Self::Sink>,
    ) -> Result<FrontOut, BinaryJoltProverError> {
        match op {
            FrontOp::PrepareIntegerTrace { kernels, witness } => {
                if self.is_strict() && self.shape.has_bitz_layouts() {
                    let native = witness.bits().map_err(device)?;
                    let proof = self.scoped(|binding| {
                        binding
                            .rows
                            .as_ref()
                            .and_then(Weak::upgrade)
                            .is_some_and(|rows| ptr::eq(rows.as_ptr(), native.as_ptr()))
                    })?;
                    proof.track(Stage::Expand, || {
                        proof.bind_scope(kernels.session().proof_scope())?;
                        let mut slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
                        drop(slot.take());
                        let missing = || {
                            device(CudaError::Stage {
                                stage: "trace.expand",
                            })
                        };
                        let staged = self.rows_for_expansion(native).ok_or_else(missing)?;
                        let expanded = self
                            .measure(4, || {
                                proof.expand_trace(kernels, witness, native, staged, None)
                            })?
                            .ok_or_else(missing)?;
                        *slot = Some(expanded);
                        self.record(4);
                        Ok::<(), BinaryJoltProverError>(())
                    })?;
                }
                Ok(FrontOut::Unit)
            }
            FrontOp::ProveBitz {
                checked,
                input,
                transcript,
                wire,
                sends,
            } => Ok(FrontOut::IntegerRun(Box::new(
                self.prove_bitz_front(checked, input, transcript, wire, sends)?,
            ))),
            FrontOp::PrepareBigintResident {
                checked,
                proof,
                active_cycles,
                family,
                transcript,
            } => {
                self.for_proof(checked)?.prepare_strict_bigint_resident(
                    checked,
                    proof,
                    active_cycles,
                    family,
                    transcript,
                )?;
                Ok(FrontOut::Unit)
            }
            FrontOp::ProveBigintResident {
                checked,
                bridge,
                transcript,
                vectors,
                keccak,
                wire,
            } => {
                let run = self.for_proof(checked)?.prove_strict_bigint_resident(
                    checked, bridge, transcript, vectors, keccak, wire,
                )?;
                Ok(FrontOut::IntegerRun(Box::new(run)))
            }
            FrontOp::RegisterBigintResident {
                checked,
                bridge,
                normalized,
                transcript,
                vectors,
            } => {
                let run = self.register_strict_bigint_resident(
                    checked, bridge, normalized, transcript, vectors,
                )?;
                Ok(FrontOut::BigintRun(run))
            }
            FrontOp::BindPlacedOuter {
                checked,
                run,
                transcript,
            } => {
                let bound = self.bind_deferred_placed_outer(checked, run, transcript)?;
                Ok(FrontOut::IntegerRun(Box::new(bound)))
            }
            FrontOp::CommitBitzAuxiliary { .. } => {
                Err(self.fail_device_stage("bitz.auxiliary.host_rows"))
            }
            FrontOp::OpenBitzAuxiliary {
                state,
                claim,
                transcript,
                wire,
                sends: _,
            } => {
                self.open_auxiliary_checked(state, |oracle| {
                    oracle
                        .open_stream(&claim.opening(), transcript, wire)
                        .map_err(device)
                })?;
                Ok(FrontOut::Unit)
            }
            FrontOp::KeccakPortShards {
                partitions,
                events,
                transcript,
                vectors,
                wire,
                sends,
            } => {
                let shards = self.device_shards_stream(
                    partitions,
                    events,
                    (transcript, vectors),
                    wire,
                    sends,
                )?;
                Ok(FrontOut::KeccakShards(Box::new(shards)))
            }
        }
    }

    fn with_outer_preparation<S: BitsCommitmentScheme, R>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        witness: BinaryWitnessView<'_>,
        prove: impl FnOnce() -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        if !self.is_strict() || self.shape.outer_layout().is_none() {
            return prove();
        }
        let pool = preparation_pool().map_err(device)?;
        let layout = witness.layout();
        let rows = witness.bytecode().rows();
        let ports = witness.ram_port_events();
        let routers = self.shape.router_layouts_for(checked.families());
        let upload = routers.crossings.as_ref().filter(|_| {
            layout.configuration().zicclsm() && self.crossing_maps_for(proof).is_none()
        });
        let mut crossings = None;
        let run = pool.in_place_scope(|tasks| {
            if let Some(cache) = self.stream.as_deref() {
                tasks.spawn(move |_| outer::prepare_descriptor(cache, layout, rows));
                if let Some(cycles) = &routers.cycles {
                    let program = &cycles.program;
                    tasks.spawn(move |_| program.prepare_static_inputs(cache));
                }
            }
            if let Some(upload) = upload {
                let output = &mut crossings;
                tasks.spawn(move |_| {
                    let _span = tracing::info_span!("cuda.outer.crossing_input").entered();
                    *output = upload.prepare_input(ports).ok();
                });
            }
            prove()
        })?;
        if let Some(input) = crossings {
            let mut slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(trace) = slot.as_mut().filter(|trace| trace.belongs_to_proof(proof)) {
                let slot = trace
                    .crossing_input
                    .get_mut()
                    .unwrap_or_else(PoisonError::into_inner);
                *slot = Some(input);
            }
        }
        Ok(run)
    }

    fn prove_batch<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        op: BatchOp<'_, '_, '_, S, T, D, Self::Sink>,
    ) -> Result<BatchOut, BinaryJoltProverError> {
        match op {
            BatchOp::Outer {
                checked,
                kernels,
                witness,
                transcript,
                vectors,
                wire,
                sends,
            } => {
                let mut slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
                let proof = self.for_proof(checked)?;
                proof.bind_scope(kernels.session().proof_scope())?;
                let early = self.is_strict()
                    && checked.families().has_integer_records()
                    && self.shape.bitz_layouts_for(checked.families()).is_some();
                let expanded = if early {
                    slot.take_if(|trace| trace.belongs_to_proof(kernels.session().proof_scope()))
                } else {
                    drop(slot.take());
                    let native = witness.bits().ok();
                    let staged = native.and_then(|native| self.rows_for_expansion(native));
                    proof.track(Stage::Expand, || {
                        let expanded = self.measure(4, || match (native, staged) {
                            (Some(native), Some(staged)) => proof.expand_trace(
                                kernels,
                                witness,
                                native,
                                staged,
                                Some(checked.families()),
                            ),
                            _ => Ok(None),
                        })?;
                        if expanded.is_none() {
                            return Err(self.fail_device_stage("trace.expand"));
                        }
                        Ok::<_, BinaryJoltProverError>(expanded)
                    })?
                };
                let proved = proof.track(Stage::Outer, || {
                    self.measure(3, || {
                        if early && expanded.is_none() {
                            return Err(self.fail_device_stage("trace.expand"));
                        }
                        proof.prove_outer(
                            checked,
                            kernels,
                            witness,
                            transcript,
                            vectors,
                            expanded.as_ref(),
                            wire,
                            sends,
                        )
                    })
                })?;
                if expanded.is_some() && !early {
                    self.record(4);
                }
                if proof.shape.slots_fold_stage(checked.families()) == Stage::Outer {
                    let trace = expanded
                        .as_ref()
                        .ok_or_else(|| proof.fail_device_stage("trace.expand"))?;
                    proof.track_producer(
                        proof.binding.as_ref().map(|binding| binding.proof),
                        Stage::Slots,
                        Producer::SlotsFold,
                        || {
                            proof.start_router_slots(
                                checked,
                                kernels.session().proof_scope(),
                                witness,
                                &proved,
                                trace,
                            )
                        },
                    )?;
                }
                *slot = expanded;
                Ok(BatchOut::Outer(Box::new(proved)))
            }
            BatchOp::RouterSlots {
                checked,
                kernels,
                witness,
                transcript,
                outer,
                wire,
                sends,
            } => {
                let proof = self.for_proof(checked)?;
                let proved = proof.track(Stage::Slots, || {
                    let scope = kernels.session().proof_scope();
                    proof.bind_scope(scope)?;
                    let result = proof.prove_router_slots(
                        checked, kernels, witness, transcript, outer, wire, sends,
                    );
                    drop(proof.take_resident_slots_prefix(scope));
                    result.inspect_err(|_| proof.clear_attached_bigint(Some(scope)))
                })?;
                Ok(BatchOut::RouterSlots(Box::new(proved)))
            }
            BatchOp::RouterCycles {
                checked,
                kernels,
                witness,
                transcript,
                vectors,
                wire,
                outer,
                slots,
                sends,
            } => {
                let proof = self.for_proof(checked)?;
                let proved = proof.track(Stage::Cycles, || {
                    let scope = kernels.session().proof_scope();
                    proof.bind_scope(scope)?;
                    let result = proof.prove_router_cycles(
                        checked,
                        kernels,
                        witness,
                        (transcript, vectors, wire),
                        outer,
                        slots,
                        sends,
                    );
                    drop(proof.take_resident_cycles(scope));
                    result.inspect_err(|_| proof.clear_attached_bigint(Some(scope)))
                });
                proof.release_crossing_maps();
                Ok(BatchOut::RouterCycles(Box::new(proved?)))
            }
            BatchOp::MemoryRead {
                checked,
                kernels,
                transcript,
                vectors,
                wire,
                inputs,
                sends,
            } => {
                let output = self.for_proof(checked)?.prove_memory_read(
                    checked,
                    kernels,
                    (transcript, vectors, wire),
                    inputs,
                    sends,
                )?;
                Ok(BatchOut::MemoryRead(Box::new(output)))
            }
            BatchOp::MemoryImage {
                checked,
                kernels,
                witness,
                transcript,
                wire,
                slots,
                read,
                sends,
            } => {
                let output = self.for_proof(checked)?.prove_memory_image(
                    checked,
                    kernels,
                    witness,
                    (transcript, wire),
                    slots,
                    read,
                    sends,
                )?;
                Ok(BatchOut::MemoryImage(Box::new(output)))
            }
            BatchOp::MemoryValue {
                checked,
                kernels,
                transcript,
                wire,
                inputs,
                sends,
            } => {
                let output = self.for_proof(checked)?.prove_memory_value(
                    checked,
                    kernels,
                    (transcript, wire),
                    inputs,
                    sends,
                )?;
                Ok(BatchOut::MemoryValue(Box::new(output)))
            }
            BatchOp::MemoryBytecode {
                checked,
                kernels,
                transcript,
                wire,
                inputs,
                host,
                sends,
            } => {
                if checked.is_zero_knowledge() {
                    return Err(device(CudaError::ZeroKnowledge));
                }
                let output = self.for_proof(checked)?.prove_memory_bytecode(
                    checked,
                    kernels,
                    (transcript, wire),
                    inputs,
                    host,
                    sends,
                )?;
                Ok(BatchOut::MemoryBytecode(Box::new(output)))
            }
            BatchOp::ReduceCycles {
                checked,
                kernels,
                transcript,
                wire,
                inputs,
                families,
                host,
                sends,
            } => {
                let proof = self.for_proof(checked)?;
                let result = proof.track(Stage::Reduce, || {
                    proof.bind_scope(kernels.session().proof_scope())?;
                    let _slab = proof
                        .placed_for_reduction(kernels.session().proof_scope())
                        .map_err(device)?;
                    proof.prove_reduce_cycles(
                        checked,
                        kernels,
                        (transcript, wire),
                        inputs,
                        families,
                        host,
                        sends,
                    )
                });
                if let Some(gate) = self
                    .reduce_gate
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take()
                {
                    if result.is_ok() && self.context.record_after_reduce().is_ok() {
                        gate.signal_ready();
                    } else {
                        gate.cancel();
                    }
                }
                if result.is_err() {
                    self.invalidate_strict_bigint();
                }
                Ok(BatchOut::ReduceCycles(Box::new(result?)))
            }
            BatchOp::ReduceColumns {
                member,
                point,
                columns,
                coefficient,
                residual,
                transcript,
                wire,
                sends,
            } => {
                let claim = self.prove_reduce_columns(
                    member,
                    point,
                    columns,
                    (coefficient, residual),
                    (transcript, wire),
                    sends,
                )?;
                Ok(BatchOut::ReduceColumns(Box::new(claim)))
            }
        }
    }
}

impl CudaSession<'_> {
    pub(super) fn checked_ingress<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        stage: impl FnOnce() -> Result<CudaResidentRows, BinaryJoltProverError>,
    ) -> Result<CudaResidentRows, BinaryJoltProverError> {
        let digest = *checked.preprocessing().program().binding_digest();
        self.track_ingress(checked, || {
            let _hosted_ports = self
                .shape
                .memory_layouts_for(checked.families())
                .check_hosted_port_capability(checked)
                .inspect_err(|_| telemetry::decline("ingress.capability", true))
                .map_err(device)?;
            let configuration = checked.layout().configuration();
            strict_release_configuration_capability(configuration)
                .inspect_err(|_| telemetry::decline("ingress.capability", true))
                .map_err(device)?;
            if self.shape.outer_products_for(checked.families()).is_none() {
                virtual_operand_capability(checked.families())
                    .inspect_err(|_| telemetry::decline("ingress.capability", true))
                    .map_err(device)?;
            }
            self.shape
                .check_binding(checked)
                .inspect_err(|_| telemetry::decline("ingress.binding", true))
                .map_err(device)?;
            if configuration.zbc()
                && !self
                    .shape
                    .router_layouts_for(checked.families())
                    .covers_binary(checked.layout(), !checked.families().binary().is_empty())
            {
                telemetry::decline("ingress.capability", true);
                return Err(device(CudaError::Configuration { configuration }));
            }
            if self
                .proofs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .program
                .is_some_and(|prior| prior != digest)
            {
                telemetry::decline("ingress.program", true);
                return Err(device(CudaError::Continuation));
            }
            if self.shape.requires_device() {
                self.bind_whir_program(checked)?;
            }
            if self.shape.is_strict_release() {
                let _ = self.begin_strict_release_cut(checked.families().clone())?;
            }
            let _span = tracing::info_span!("cuda.ingress").entered();
            self.release_retired_front();
            self.measure(0, stage)
        })
    }

    fn open_auxiliary_checked<R>(
        &self,
        state: BitzAuxiliaryState,
        open: impl FnOnce(FoldedAuxiliaryOracle) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        let CudaAuxiliaryCommitted { source, oracle } =
            *state.downcast::<CudaAuxiliaryCommitted>().map_err(|_| {
                self.invalidate_strict_bigint();
                device(FoldedWhirError::Binding)
            })?;
        self.check_strict_bigint_auxiliary_open(&source)
            .map_err(device)?;
        if !self.context.same_context(&oracle.rows().ctx) {
            self.invalidate_strict_bigint();
            return Err(device(FoldedWhirError::Binding));
        }
        let opened = open(oracle);
        if opened.is_err() {
            let generation = self.resident_session_binding().active_generation;
            if generation != 0 {
                self.poison_resident_generation(generation);
            }
            self.invalidate_strict_bigint();
            return opened;
        }
        self.record_strict_bigint_auxiliary_open(&source)
            .map_err(device)?;
        self.note_whir_aux_open_completion();
        if self.shape.is_strict_release() && self.resident_session_binding().active_generation != 0
        {
            let _ = self.verify_strict_release_completions().map_err(device)?;
        }
        opened
    }
}
