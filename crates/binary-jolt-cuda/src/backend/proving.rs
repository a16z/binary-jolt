//! Dispatch each proof stage through its bound CUDA session.

use super::*;
use crate::bitz::pack::x_ingress::scatter_bigint_bands_on_device;
use crate::device::schedule::preparation_pool;
use crate::device::schedule::router_slots::device_gather::crossing_bit_sums;
use crate::device::whir::FoldedAuxiliaryOracle;
use binary_jolt_prover::family::DeviceBigintClaim;
use binary_jolt_prover::prover::backend::{
    KeccakNativeProof, KeccakProverError, PortPartition, RoutedClaims,
};
use binary_jolt_prover::stages::link::keccak::port_link::ShardDraws;
use binary_jolt_verifier::bitz::bridge::weights::OmegaTensor;
use binary_jolt_verifier::continuation::Continuation;
use binary_jolt_verifier::grinding::VectorChallenges;

impl CudaSession<'_> {
    fn device_shards<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        channels: (&mut T, ShardDraws<'_, impl VectorChallenges<T>>),
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        #[cfg(feature = "cuda")]
        {
            use super::bitz::shared::Kernels;
            use binary_jolt_prover::stages::link::keccak::port_link;
            let mut receipt = None;
            let proof = port_link::prove_device_shards(
                partitions,
                events,
                channels,
                |shape, inputs, point| Kernels::seed(self, shape, inputs, point, &mut receipt),
            )?;
            if receipt.is_none() {
                return Err(device(BitzError::ScheduleReceipt).into());
            }
            Ok(proof)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (partitions, events, channels);
            self.invalidate_strict_bigint();
            Err(device(CapabilityMiss::Stage {
                stage: "keccak.gkr",
            })
            .into())
        }
    }
}

impl ProvingBackend for CudaSession<'_> {
    type Sink = ClearSends;
    fn continuation_snapshots(&self) -> Option<&dyn ContinuationSnapshots> {
        if let Some(oracles) = self.oracles {
            return oracles.continuation_snapshots();
        }
        if self.shape.is_release_oracle() {
            return Some(self);
        }
        self.shape
            .continuation_snapshot_slots()
            .map(|_| self as &dyn ContinuationSnapshots)
    }

    type Oracle<S: BitsCommitmentProver> = CudaOracle<S>;
    type Resident = CudaResidentRows;

    fn has_resident_ports<S: BitsCommitmentScheme>(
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

    fn crossing_bit_sums<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        slot: usize,
        tiles: &[OmegaTensor],
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        let session = self.for_proof(checked)?;
        session.bind_scope(proof)?;
        let layout = session
            .shape
            .router_layouts_for(checked.families())
            .crossing_prefix
            .get(slot)
            .copied()
            .flatten()
            .ok_or_else(|| device(FoldedWhirError::Binding))?;
        session.with_router_trace(proof, |trace| {
            crossing_bit_sums(&session.context, trace, slot, tiles, layout)
        })
    }

    fn uses_device_memory_prefix<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
    ) -> bool {
        cfg!(feature = "cuda") && self.has_resident_ports(checked, proof)
    }

    fn prepare_integer_trace<D: DigitWord>(
        &self,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        let _ = witness;
        if self.is_strict() && self.shape.has_bitz_layouts() {
            let scope = kernels.session().proof_scope();
            let slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
            if slot
                .as_ref()
                .is_some_and(|trace| trace.belongs_to_proof(scope))
            {
                return Ok(());
            }
            return Err(self.fail_device_stage("trace.expand"));
        }
        Ok(())
    }

    fn keccak_port_shards<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        self.device_shards(
            partitions,
            events,
            (transcript, ShardDraws::Component(vectors)),
        )
    }

    fn keccak_port_shards_stream<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        (transcript, vectors): (&mut T, &mut VectorProver),
        wire: &mut WireOutput,
        sends: &mut Self::Sink,
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        self.device_shards(
            partitions,
            events,
            (
                transcript,
                ShardDraws::<VectorProver>::Stream(vectors, wire, sends),
            ),
        )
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
        let upload = self
            .shape
            .router_layouts_for(checked.families())
            .crossings
            .as_ref()
            .filter(|_| {
                witness.device_exec_id().is_none()
                    && layout.configuration().zicclsm()
                    && self.crossing_maps_for(proof).is_none()
            });
        let mut crossings = None;
        let run = pool.in_place_scope(|tasks| {
            if let Some(cache) = self.stream.as_deref() {
                tasks.spawn(move |_| outer::prepare_descriptor(cache, layout, rows));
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

    fn prove_bitz<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        input: BitzInput<'_>,
        transcript: &mut T,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        self.prove_bitz_stream(
            checked,
            input,
            transcript,
            &mut WireOutput::default(),
            &mut ClearSends,
        )
    }

    fn prove_bitz_stream<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        input: BitzInput<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
        sends: &mut Self::Sink,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let admitted = AdmittedArithmetic::from_checked(checked).map_err(device)?;
        let strict = self.is_strict();
        let joint = admitted.is_bigint_route();
        let bigint_input = matches!(&input, BitzInput::Bigint { .. } | BitzInput::Device);
        let placed_layout = self.shape.bitz_layouts_for(checked.families());
        // `prove_strict_bigint_with_keccak` records the stage for live shared ticks.
        let tracked_by_ticks = admitted.has_live_arithmetic()
            && self.has_strict_bigint()
            && matches!(&input, BitzInput::Shared(adapter)
                if adapter.resident_handle().is_none() && adapter.has_shared_ticks());
        let prove = |session: &CudaSession<'_>| {
            if let BitzInput::Shared(adapter) = input {
                if adapter.resident_handle().is_some() {
                    return Err(session.fail_device_stage("bitz.resident_front"));
                }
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

    fn prepare_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        active_cycles: usize,
        family: Option<&FamilyWitness>,
        transcript: &mut T,
    ) -> Result<(), BinaryJoltProverError> {
        self.for_proof(checked)?.prepare_strict_bigint_resident(
            checked,
            proof,
            active_cycles,
            family,
            transcript,
        )
    }

    fn promote_bigint_resident<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        family: &FamilyWitness,
    ) -> Result<Option<ResidentBigintSource>, BinaryJoltProverError> {
        self.for_proof(checked)?
            .promote_strict_bigint_resident(checked, proof, family)
    }

    fn release_bigint_resident(&self, proof: ProofScope) {
        self.clear_attached_bigint(Some(proof));
    }

    fn prove_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        bridge: &dyn ResidentBigintBridge,
        transcript: &mut T,
        vectors: &mut VectorProver,
        #[cfg(not(target_os = "zkvm"))] keccak: Option<&mut dyn SharedKeccakDriver>,
        wire: &mut WireOutput,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        self.for_proof(checked)?.prove_strict_bigint_resident(
            checked,
            bridge,
            transcript,
            vectors,
            #[cfg(not(target_os = "zkvm"))]
            keccak,
            wire,
        )
    }

    fn record_shared_keccak_split<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        vector_draws: usize,
        proof_fields: usize,
    ) -> Result<(), BinaryJoltProverError> {
        self.record_strict_shared_keccak_split(checked, vector_draws, proof_fields)
    }

    fn check_host_bigint_registration<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
    ) -> Result<(), BinaryJoltProverError> {
        Err(self.fail_device_stage("bigint.register"))
    }

    fn register_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        bridge: &dyn ResidentBigintBridge,
        normalized: &NormalizedLeaves,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
        self.register_strict_bigint_resident(checked, bridge, normalized, transcript, vectors)
    }

    fn bind_placed_outer<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        run: IntegerRun,
        transcript: &mut T,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        self.bind_deferred_placed_outer(checked, run, transcript)
    }

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> CudaOracle<S> {
        CudaOracle::Host {
            binding: None,
            state,
            expansion_owner: None,
            record_rows: None,
        }
    }

    fn host_state<S: BitsCommitmentProver>(
        oracle: CudaOracle<S>,
    ) -> Result<S::DispatchState, CudaOracle<S>> {
        match oracle {
            CudaOracle::Host { state, .. } => Ok(state),
            device @ CudaOracle::Device(_) => Err(device),
        }
    }

    fn defer_trace<S: BitsCommitmentProver>(&self, oracle: CudaOracle<S>) -> CudaOracle<S> {
        match oracle {
            CudaOracle::Host {
                binding,
                state,
                expansion_owner,
                record_rows,
            } => CudaOracle::Host {
                binding,
                state: S::defer_trace_codeword(state),
                expansion_owner,
                record_rows,
            },
            device @ CudaOracle::Device(_) => device,
        }
    }

    fn check_configuration(
        &self,
        configuration: Configuration,
    ) -> Result<(), BinaryJoltProverError> {
        if self.shape.strict_release_configuration() != Some(configuration) {
            return Err(device(CudaError::Capability(
                CapabilityMiss::Configuration { configuration },
            )));
        }
        strict_release_configuration_capability(configuration)
            .map_err(|miss| device(CudaError::Capability(miss)))
    }

    fn check_program(&self, program: &Bytecode) -> Result<(), BinaryJoltProverError> {
        self.check_configuration(program.configuration())
    }

    fn commit_advice<T: PreparedTranscript>(
        &self,
        region: AdviceRegion,
        rows: &Arc<[[u64; ROW_WORDS]]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, AdviceCommitmentState), BinaryJoltProverError> {
        self.run_in_session_mode(|| {
            let _observation = Observation::isolate();
            self.oracles
                .unwrap_or(self)
                .commit_session_advice(region, rows, transcript)
        })
    }

    fn reduce_advice<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        self.reduce_advice_for_generation(state, None, request, transcript)
    }

    fn reduce_advice_for_generation<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        self.run_in_session_mode(|| {
            let _observation = Observation::isolate();
            self.oracles.unwrap_or(self).reduce_session_advice(
                state,
                expected_generation,
                request,
                transcript,
            )
        })
    }

    fn reduce_advice_stream<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
        sends: &mut Self::Sink,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        self.reduce_advice_stream_for_generation(state, None, request, transcript, wire, sends)
    }

    fn reduce_advice_stream_for_generation<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
        _sends: &mut Self::Sink,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        self.run_in_session_mode(|| {
            let _observation = Observation::isolate();
            self.oracles.unwrap_or(self).reduce_session_advice_stream(
                state,
                expected_generation,
                request,
                transcript,
                wire,
            )
        })
    }

    fn open_advice<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        self.open_advice_for_generation(state, None, opening, transcript)
    }

    fn open_advice_for_generation<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        self.oracles.unwrap_or(self).open_session_advice(
            state,
            expected_generation,
            opening,
            transcript,
        )
    }

    fn open_advice_stream<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
        sends: &mut Self::Sink,
    ) -> Result<(), BinaryJoltProverError> {
        self.open_advice_stream_for_generation(state, None, opening, transcript, wire, sends)
    }

    fn open_advice_stream_for_generation<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
        _sends: &mut Self::Sink,
    ) -> Result<(), BinaryJoltProverError> {
        self.oracles.unwrap_or(self).open_session_advice_stream(
            state,
            expected_generation,
            opening,
            transcript,
            wire,
        )
    }

    fn commit_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        _source: &AuxSource,
        _rows: Arc<[[u64; 4]]>,
        _transcript: &mut T,
    ) -> Result<AuxiliaryCommitted, BinaryJoltProverError> {
        Err(self.fail_device_stage("bitz.auxiliary.host_rows"))
    }

    fn open_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        state: BitzAuxiliaryState,
        claim: &ColumnsClaim,
        transcript: &mut T,
    ) -> Result<Vec<u8>, BinaryJoltProverError> {
        self.open_auxiliary_checked(state, |oracle| {
            auxiliary::open_with(transcript, |transcript| {
                oracle.open(&claim.opening(), transcript).map_err(device)
            })
        })
    }

    fn open_bitz_auxiliary_stream<T: PreparedTranscript>(
        &self,
        state: BitzAuxiliaryState,
        claim: &ColumnsClaim,
        transcript: &mut T,
        wire: &mut WireOutput,
        _sends: &mut Self::Sink,
    ) -> Result<(), BinaryJoltProverError> {
        self.open_auxiliary_checked(state, |oracle| {
            oracle
                .open_stream(&claim.opening(), transcript, wire)
                .map_err(device)
        })
    }

    fn ingress<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a, CudaResidentRows>,
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        self.checked_ingress(checked, || self.stage_ingress(rows))
    }

    fn prepare_batch_replay<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        witness: BinaryWitnessView<'_>,
        family: Option<&FamilyWitness>,
        rows: Option<&Arc<[BitsRow]>>,
    ) -> Result<Option<ResidentRowHandle>, BinaryJoltProverError> {
        if rows.is_some() {
            return Ok(None);
        }
        let mut pending = self
            .staged
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pending_device_exec
            .take()
            .ok_or_else(|| device(FoldedWhirError::Binding))?;
        #[cfg(any(test, feature = "test-utils"))]
        let diag = self.diagnostic();
        #[cfg(not(any(test, feature = "test-utils")))]
        let diag = false;
        let digest = *checked.preprocessing().program().binding_digest();
        let (result, ingress_events) = run_observed(diag, || {
            observe_batch(Stage::Ingress, || {
                self.admit_ingress_checked(checked)?;
                let expected_cycles = 1_usize
                    .checked_shl(
                        u32::try_from(checked.log_T())
                            .map_err(|_| device(FoldedWhirError::Geometry))?,
                    )
                    .ok_or_else(|| device(FoldedWhirError::Geometry))?;
                let expected_native = expected_cycles
                    .checked_mul(1_usize << checked.layout().log_sheets())
                    .ok_or_else(|| device(FoldedWhirError::Geometry))?;
                let expected_total = 1_usize
                    .checked_shl(
                        u32::try_from(checked.families().placement().log_rows())
                            .map_err(|_| device(FoldedWhirError::Geometry))?,
                    )
                    .ok_or_else(|| device(FoldedWhirError::Geometry))?;
                let expected_cut = checked.continuation().map_or(0, Continuation::index);
                if witness.device_exec_id() != Some(pending.exec_id)
                    || pending.exec_id.program != digest
                    || pending.exec_id.cut != expected_cut
                    || pending.exec_id.arena_generation != pending.claimed.generation()
                    || pending.cycles != expected_cycles
                    || pending.native_rows != expected_native
                    || pending.total_rows != expected_total
                    || witness.cycle_count() != expected_cycles
                    || !pending.claimed.belongs_to(self.context.whir_workspace())
                {
                    return Err(device(FoldedWhirError::Binding));
                }
                self.measure(0, || {
                    let _span = tracing::info_span!("cuda.ingress.overlay").entered();
                    #[cfg(all(feature = "test-utils", feature = "cuda"))]
                    crate::device::vram::mark(
                        "ingress",
                        self.context.device().copy.addr(),
                        self.context.scratch().addr(),
                        pending.claimed.generation(),
                    );
                    let has_bigint = checked.families().has_bigint_records();
                    let needs_tail_zero = pending.total_rows > pending.native_rows;
                    if needs_tail_zero {
                        whir::zero_committed_tail(
                            &self.context,
                            pending.rows_offset,
                            pending.native_rows,
                            pending.total_rows,
                        )
                        .map_err(device)?;
                    }
                    self.shape
                        .memory_layouts_for(checked.families())
                        .reserve_exec_history(&self.context, &mut pending.arena, witness)
                        .map_err(device)?;
                    if has_bigint {
                        self.bind_exec_bigint(checked, proof, &pending.arena)?;
                    }
                    let routers = self.shape.router_layouts_for(checked.families());
                    let crossings = routers.crossings.as_ref();
                    if let Some(id) = routers.integer_cycles {
                        let placement = checked
                            .families()
                            .integer_placement()
                            .ok_or_else(|| device(FoldedWhirError::Binding))?;
                        pending.arena.integer_cycles = Some(
                            self.context
                                .reserve(id, placement.live() as usize)
                                .map_err(device)?,
                        );
                    }
                    for (slot, prefix) in routers.crossing_prefix.iter().enumerate() {
                        if let Some(prefix) = prefix {
                            let (_, n) = routers.crossing_cycles[slot]
                                .ok_or_else(|| device(FoldedWhirError::Binding))?;
                            let words = self
                                .context
                                .reserve(prefix.words, n * (3 + 2 * slot))
                                .map_err(device)?;
                            self.context.zero_table(&words).map_err(device)?;
                            pending.arena.crossing_words[slot] = Some(words);
                            let calls = self
                                .context
                                .reserve(prefix.calls, 2 * n.next_multiple_of(4))
                                .map_err(device)?;
                            self.context.zero_table(&calls).map_err(device)?;
                            pending.arena.crossing_calls[slot] = Some(calls);
                        }
                    }
                    for (out, entry) in pending
                        .arena
                        .crossing_cycles
                        .iter_mut()
                        .zip(routers.crossing_cycles)
                    {
                        if let Some((id, n)) = entry {
                            let table = self.context.reserve(id, n).map_err(device)?;
                            self.context
                                .fill_table_byte(&table, u8::MAX)
                                .map_err(device)?;
                            *out = Some(table);
                        }
                    }
                    let masks = crossings
                        .map(|layout| {
                            layout
                                .reserve_masks(&self.context, checked.families().straddle_records())
                        })
                        .transpose()
                        .map_err(device)?
                        .unwrap_or_default();
                    let counts = pending
                        .arena
                        .place_records(
                            checked.families(),
                            family,
                            pending.rows_offset,
                            pending.total_rows,
                            &masks,
                        )
                        .map_err(device)?;
                    if let Some(layout) = crossings {
                        *pending
                            .expanded
                            .crossing_input
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner) =
                            Some(layout.placed(witness.ram_port_events(), masks, counts));
                    }
                    let maps = pending
                        .expanded
                        .rank_maps
                        .get_mut()
                        .unwrap_or_else(PoisonError::into_inner);
                    maps.integer = pending
                        .arena
                        .integer_cycles
                        .take()
                        .map(DeviceTable::into_read_only);
                    maps.crossing_calls = std::mem::take(&mut pending.arena.crossing_calls)
                        .map(|t| t.map(DeviceTable::into_read_only));
                    maps.crossing_words = std::mem::take(&mut pending.arena.crossing_words)
                        .map(|t| t.map(DeviceTable::into_read_only));
                    maps.crossings = std::mem::take(&mut pending.arena.crossing_cycles)
                        .map(|t| t.map(DeviceTable::into_read_only));
                    if let Some(mut history) = pending.arena.history.take() {
                        history.crossings = counts;
                        *pending
                            .expanded
                            .exec_history
                            .get_mut()
                            .unwrap_or_else(PoisonError::into_inner) = Some(history);
                    }
                    let scratch = pending.arena.into_scratch();
                    let bigint_claim = if has_bigint {
                        let placement = checked
                            .families()
                            .bigint_placement()
                            .ok_or_else(|| device(FoldedWhirError::Binding))?;
                        let resident = self
                            .resident_bigint_session(proof)
                            .ok_or_else(|| device(FoldedWhirError::Binding))?;
                        let views = resident.views();
                        if let Err(err) = scatter_bigint_bands_on_device(
                            &self.context,
                            pending.rows_offset,
                            pending.total_rows,
                            placement,
                            &views,
                            &scratch,
                        ) {
                            self.clear_attached_bigint(Some(proof));
                            return Err(device(err));
                        }
                        Some(DeviceBigintClaim::new(pending.exec_id, *placement.counts()))
                    } else {
                        None
                    };
                    if let Some(fam) = family {
                        fam.validate_device_placement(
                            checked.families(),
                            pending.exec_id,
                            bigint_claim.as_ref(),
                        )?;
                    }
                    telemetry::attribute_local_h2d(pending.exec_h2d_bytes);
                    pending.claimed.mark_staged();
                    Ok::<(), BinaryJoltProverError>(())
                })
            })
        });
        let mut history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        let proof_id = history.proofs.len();
        let mut events = ingress_events;
        if result.is_ok() {
            events.extend(pending.exec_events);
        }
        history.proofs.push(ProofExecution {
            #[cfg(any(test, feature = "test-utils"))]
            session: self.session_id(),
            proof: proof_id,
            cut: checked.continuation().map(|header| header.index()),
            scope: result.is_ok().then_some(proof),
            integer: checked.families().has_integer_records()
                || checked.families().has_bigint_records(),
            image: checked.preprocessing().key().is_some() && !checked.role().has_input(),
            #[cfg(any(test, feature = "test-utils"))]
            diagnostic: diag,
            events,
        });
        result?;
        if self.stream.is_some() {
            history.program = Some(digest);
        }
        history
            .pending
            .retain(|entry| entry.admission.strong_count() != 0 && entry.is_live());
        history.pending.push(ProofBinding {
            ram_ports: Default::default(),
            compact_ports: Default::default(),
            rows: None,
            device_only: true,
            admission: Arc::downgrade(checked.shared_io()),
            proof: proof_id,
            #[cfg(any(test, feature = "test-utils"))]
            diagnostic: diag,
            thread: std::thread::current().id(),
            history: Arc::downgrade(&self.proofs),
        });
        drop(history);
        let existing = self.reserved_replay_invocation(proof);
        self.clear_proof_router_state();
        let invocation = match existing {
            Some(invocation) => invocation,
            None => crate::device::schedule::ram::ports::next_invocation().map_err(device)?,
        };
        self.reserve_replay_invocation(proof, invocation);
        *self.expanded.lock().unwrap_or_else(PoisonError::into_inner) =
            Some(pending.expanded.bind_proof(proof));
        let token = self.next_resident_token.fetch_add(1, Ordering::AcqRel);
        self.staged
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .resident_commit = Some((
            token,
            CudaResidentRows {
                proof: Some(proof_id),
                claimed: pending.claimed,
                host: None,
                row_count: pending.total_rows,
            },
        ));
        self.record(0);
        Ok(Some(ResidentRowHandle::new(CudaResidentToken { token })))
    }

    fn commit_resident_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: ResidentRowHandle,
        transcript: &mut T,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        self.commit_resident_trace_impl(commit, rows, transcript)
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_, CudaResidentRows>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        self.commit_trace_with(commit, rows, transcript, execution, None)
    }

    fn open_trace_stream<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
        _sends: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError> {
        let scope = self.oracle_proof_scope(&oracle);
        self.check_strict_bigint_whir_close(oracle.device_shape(), scope)
            .map_err(scheme)?;
        let opened = self.open_tracked(setup, oracle, request, transcript, wire);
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

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut WireOutput,
        sends: &mut Self::Sink,
    ) -> Result<Output, BinaryJoltProverError> {
        let mut slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
        let proof = self.for_proof(checked)?;
        let scope = kernels.session().proof_scope();
        proof.bind_scope(scope)?;
        let expanded = slot.take_if(|trace| trace.belongs_to_proof(scope));
        if expanded.is_none() {
            return Err(self.fail_device_stage("trace.expand"));
        }
        let proved = proof.track(Stage::Outer, || {
            self.measure(3, || {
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
        *slot = expanded;
        Ok(proved)
    }

    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &Output,
        out: &mut WireOutput,
        sends: &mut Self::Sink,
    ) -> Result<RouterSlotsBatchOutput, BinaryJoltProverError> {
        let proof = self.for_proof(checked)?;
        proof.track(Stage::Slots, || {
            let scope = kernels.session().proof_scope();
            proof.bind_scope(scope)?;
            let result =
                proof.prove_router_slots(checked, kernels, witness, transcript, outer, out, sends);
            drop(proof.take_resident_slots_prefix(scope));
            result.inspect_err(|_| proof.clear_attached_bigint(Some(scope)))
        })
    }

    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        transcript: (&mut T, &mut VectorProver, &mut WireOutput),
        outer: &Output,
        slots: &RouterSlotsBatchOutput,
        sends: &mut Self::Sink,
    ) -> Result<(RouterCycleValues, RouterCyclesBatchOutput), BinaryJoltProverError> {
        let proof = self.for_proof(checked)?;
        let proved = proof.track(Stage::Cycles, || {
            let scope = kernels.session().proof_scope();
            proof.bind_scope(scope)?;
            let result = proof
                .prove_router_cycles(checked, kernels, witness, transcript, outer, slots, sends);
            drop(proof.take_resident_cycles(scope));
            result.inspect_err(|_| proof.clear_attached_bigint(Some(scope)))
        });
        proof.release_crossing_maps();
        proved
    }

    fn memory_read_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut WireOutput),
        inputs: MemoryReadInputs<'_>,
        sends: &mut Self::Sink,
    ) -> Result<MemoryReadBatchOutput, BinaryJoltProverError> {
        self.for_proof(checked)?.prove_memory_read(
            checked,
            kernels,
            (transcript, vectors, wire),
            inputs,
            sends,
        )
    }

    fn memory_image_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        channels: (&mut T, &mut WireOutput),
        slots: &RouterSlotsBatchOutput,
        read: &MemoryReadBatchOutput,
        sends: &mut Self::Sink,
    ) -> Result<MemoryImageBatchOutput, BinaryJoltProverError> {
        self.for_proof(checked)?
            .prove_memory_image(checked, kernels, witness, channels, slots, read, sends)
    }

    fn memory_value_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryValueInputs<'_>,
        sends: &mut Self::Sink,
    ) -> Result<MemoryValueBatchOutput, BinaryJoltProverError> {
        self.for_proof(checked)?
            .prove_memory_value(checked, kernels, channels, inputs, sends)
    }

    fn memory_bytecode_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(
            &mut T,
            &mut CpuKernels<'_, D>,
            &mut WireOutput,
            &mut Self::Sink,
        ) -> Result<(), BinaryJoltProverError>,
        sends: &mut Self::Sink,
    ) -> Result<MemoryBytecodeBatchOutput, BinaryJoltProverError> {
        if checked.is_zero_knowledge() {
            return Err(device(CapabilityMiss::ZeroKnowledge));
        }
        self.for_proof(checked)?
            .prove_memory_bytecode(checked, kernels, channels, inputs, host, sends)
    }

    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: (&mut T, &mut WireOutput),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
        sends: &mut Self::Sink,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        let proof = self.for_proof(checked)?;
        let result = proof.track(Stage::Reduce, || {
            proof.bind_scope(kernels.session().proof_scope())?;
            let _slab = proof
                .placed_for_reduction(kernels.session().proof_scope())
                .map_err(device)?;
            proof.prove_reduce_cycles(checked, kernels, transcript, inputs, families, host, sends)
        });
        if result.is_err() {
            self.invalidate_strict_bigint();
        }
        result
    }

    fn reduce_columns<T: PreparedTranscript>(
        &self,
        member: &FamilyMember,
        point: &[F128],
        columns: &[F128],
        coefficient: F128,
        residual: F128,
        transcript: (&mut T, &mut WireOutput),
        sends: &mut Self::Sink,
    ) -> Result<Option<ColumnsClaim>, BinaryJoltProverError> {
        self.prove_reduce_columns(
            member,
            point,
            columns,
            (coefficient, residual),
            transcript,
            sends,
        )
    }
}

impl CudaSession<'_> {
    fn admit_ingress_checked<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), BinaryJoltProverError> {
        let digest = *checked.preprocessing().program().binding_digest();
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
            return Err(device(CapabilityMiss::Configuration { configuration }));
        }
        if self
            .proofs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .program
            .is_some_and(|prior| prior != digest)
        {
            telemetry::decline("ingress.program", true);
            return Err(device(CapabilityMiss::Continuation));
        }
        if self.shape.requires_device() {
            self.bind_whir_program(checked)?;
        }
        if self.shape.is_strict_release() {
            let _ = self.begin_strict_release_cut(checked.families().clone())?;
        }
        self.release_retired_front();
        Ok(())
    }

    pub(super) fn checked_ingress<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        stage: impl FnOnce() -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError>,
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        self.track_ingress(checked, || {
            self.admit_ingress_checked(checked)?;
            let _span = tracing::info_span!("cuda.ingress").entered();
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
