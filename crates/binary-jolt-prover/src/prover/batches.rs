use super::backend::{
    AdvisedRam, LinkWitness, MemoryBytecodeInputs, MemoryImageBatchOutput, MemoryReadInputs,
    MemoryValueInputs, ReduceCyclesInputs,
};
use super::*;
use crate::bitz::bridge::committed::{ArithmeticSources, CoverageOutput, G2Run};
use crate::bitz::bridge::native::NativeColumns;
#[cfg(not(target_os = "zkvm"))]
use crate::bitz::bridge::straddle::Run as StraddleRun;
use crate::bitz::front::{shape, IntegerRun, OuterMembers};
use crate::stages::hosted::{gf as gf_product, HostedProver};
#[cfg(not(target_os = "zkvm"))]
use crate::stages::link::keccak::framework::KeccakChain;
use crate::state::MemberGroup;
#[cfg(not(target_os = "zkvm"))]
use crate::state::{PortReplayState, SetPortReplay};
use bigint::schedule::Schedule as BigintSchedule;
use binary_jolt_arith::FamilyKind;
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::bridge::ports::{OwnedPortPrefix, PortPrefix};
use binary_jolt_verifier::bitz::front::advice_claims;
use binary_jolt_verifier::grinding::private_column_loss;
use binary_jolt_verifier::stages::memory::bytecode::verify::{endpoint_bits, exchange_endpoint};
use binary_jolt_verifier::stages::reduce::cycles::family::{FamilyClaims, TensorClaim};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::stages::reduce::ports::LateInputs;
use jolt_prover::ProverError;
use jolt_transcript::ClearDomain;
mod cut;
pub(crate) mod gf;
mod lookup;
pub(super) mod openings;
mod prefix;
pub(super) mod records;
pub(super) mod stall;

pub(crate) mod family_inputs;
mod header;
pub(super) use header::Start;
mod integer_coverage;
#[cfg(not(target_os = "zkvm"))]
pub(in crate::prover) mod ports;
mod setup;
pub(super) use family_inputs::FamilyInput;
use family_inputs::{integer_bridge_witness, FamilyTables};

use crate::plane::BinaryWitnessView;
pub(super) use setup::prove_batches;
use setup::OuterSetup;

// Keep the later batches' stack probes, including their advice scratch, after
// the observer starts timing the outer batch.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the committed proof's inputs and the registered outer setup"
)]
fn prove_from_outer<
    S: BitsCommitmentDriver,
    T: PreparedTranscript,
    D: DigitWord,
    E: StageSink,
    B: DriverBackend<S, E>,
>(
    preprocessing: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S::Scheme>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    mut transcript: T,
    state: B::Oracle,
    geometry: BitsGeometry,
    (mut wire, initial_ram, final_ram): (Wire, InitialRam<'_>, &[u64]),
    observe: &mut impl FnMut(&'static str),
    source_through_slots: Span,
    OuterSetup {
        mut vectors,
        family,
        #[cfg(not(target_os = "zkvm"))]
        mut keccak_chain,
        #[cfg(not(target_os = "zkvm"))]
        hash_gathers,
        execution,
        mut integer_run,
        mut bigint,
        classes,
    }: OuterSetup<'_>,
    witness: BinaryWitnessView<'_>,
    advice: impl ProverAdvice,
    dispatch: B,
    sends: &mut E,
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    let proving = dispatch.backend();
    let family_tables = family.as_ref().map(FamilyInput::tables);
    let coverage_slot = execution.coverage();
    let integer_slot = coverage_slot.and_then(|slot| slot.integer.as_ref());
    macro_rules! step {
        ($name:literal) => {
            #[cfg(feature = "test-utils")]
            kernels
                .session()
                .preparation()
                .step_fault($name)
                .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
        };
    }
    macro_rules! batch {
        ($name:literal, $call:expr) => {{
            step!($name);
            observe($name);
            tracing::info_span!(concat!("rv64i.", $name))
                .in_scope(|| $call.map_err(|error| error.in_batch($name)))?
        }};
    }
    let setup = tracing::info_span!("rv64i.spartan.outer.setup", part = "bind").entered();
    if let Some(run) = integer_run.take() {
        integer_run = Some(
            proving
                .front::<S::Scheme, T, D>(FrontOp::BindPlacedOuter {
                    checked,
                    run,
                    transcript: &mut transcript,
                })?
                .into_integer_run()?,
        );
    }
    let prologue = if let Some(run) = integer_run.as_mut() {
        let OuterMembers {
            prologue,
            sparse,
            auxiliary,
        } = run.outer_members(checked, &mut transcript, &mut wire)?;
        kernels.apply_state(HostMembers {
            group: MemberGroup::Sparse,
            members: sparse,
        });
        if let Some(member) = auxiliary {
            kernels.apply_state(HostMembers {
                group: MemberGroup::Auxiliary,
                members: vec![member],
            });
        }
        prologue
    } else {
        None
    };
    let binary_native = gf_product::prepare(
        checked,
        witness.binary_witness,
        family.as_ref().map(|input| input.witness),
    )?
    .into_iter()
    .map(|(forms, kind, native)| {
        kernels.apply_state(forms);
        (kind, native)
    })
    .collect();
    drop(setup);
    #[cfg(not(target_os = "zkvm"))]
    let resident = proving
        .query(BackendQuery::HasResidentPorts {
            checked,
            proof: kernels.session().proof_scope(),
        })?
        .into_bool()?;
    let mut prove_outer = || {
        let _outer = tracing::info_span!("rv64i.spartan.outer").entered();
        proving
            .prove_batch(BatchOp::Outer {
                checked,
                kernels,
                witness,
                transcript: &mut transcript,
                vectors: &mut vectors,
                wire: &mut wire,
                sends,
            })
            .and_then(BatchOut::into_outer)
            .map_err(|error| error.in_batch("spartan.outer"))
    };
    #[cfg(target_os = "zkvm")]
    let spartan_outer_output = prove_outer()?;
    #[cfg(not(target_os = "zkvm"))]
    let (spartan_outer_output, prepared_hash) = match &hash_gathers {
        Some(hash) if resident => {
            let events = witness.ram_port_events();
            let trace = 1 << checked.log_T();
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            let mut prepared = None;
            let slot = &mut prepared;
            // Keep outer on the caller while letting a pool worker steal preparation.
            let outer = rayon::in_place_scope(|scope| {
                scope.spawn(move |_| {
                    *slot = Some(tracing::dispatcher::with_default(&dispatch, || {
                        hash.prepare(events, trace, resident)
                    }));
                });
                prove_outer()
            });
            (outer?, prepared)
        }
        _ => (prove_outer()?, None),
    };
    let finish = tracing::info_span!("rv64i.spartan.outer.setup", part = "finish").entered();
    if let Some(run) = integer_run.as_mut() {
        let sparse = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Sparse));
        let auxiliary = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Auxiliary));
        run.finish_outer(prologue, &sparse, &auxiliary)?;
    }
    let products = gf_product::endpoint(
        binary_native,
        kernels.apply_state(TakeHostedOutcomes(MemberGroup::Products)),
    )?;
    let mut coverage = execution.register_integer_coverage(
        checked,
        family.as_ref(),
        integer_run.as_ref(),
        (
            &mut transcript,
            &mut vectors
                .writing(|word| wire.append("integer.membership", "nonce", &word.to_le_bytes())),
        ),
    )?;
    for product in products {
        let run = gf::register(checked, product, (&mut transcript, &mut vectors, &mut wire))?;
        G2Run::add_product(&mut coverage, run);
    }
    drop(finish);
    let advice = advice.into_committed();
    // The M bridge plans fixed record selectors even when the guest has no advice.
    let m_only = integer_slot.is_some()
        && checked.families().first_present().is_none()
        && !checked.families().has_bigint_records();
    // A device batch's member is taken before anything of its stage can fail,
    // so the stage's result, whatever ends it, commits or cancels the member.
    macro_rules! complete {
        ($batch:ident, $staged:ident) => {{
            let (batch, stage) = (DeviceBatch::$batch, $staged());
            tracing::info_span!(concat!("rv64i.batch_complete.", stringify!($batch)))
                .in_scope(|| kernels.apply_state(CompleteDeviceBatch { batch, stage }))?
        }};
    }
    let prefix = tracing::info_span!("rv64i.family.router_prefix").entered();
    // Only the straddle draws use the transcript here. Slot queues are consumed
    // in MemberGroup order regardless of which prefix finishes first.
    let mut prepared_integer = None;
    let other_prefixes = rayon::in_place_scope(|scope| {
        if let Some(integer) = coverage.as_ref().filter(|run| run.has_gathers()) {
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            let slot = &mut prepared_integer;
            scope.spawn(move |_| {
                *slot = Some(tracing::dispatcher::with_default(&dispatch, || {
                    integer.prefix_members()
                }));
            });
        }
        bigint.prefix(kernels)?;
        #[cfg(not(target_os = "zkvm"))]
        if let Some(prepared) = prepared_hash {
            kernels.apply_state(prepared?);
        } else if let Some(hash) = &hash_gathers {
            let members =
                hash.prepare(witness.ram_port_events(), 1 << checked.log_T(), resident)?;
            kernels.apply_state(members);
        }
        #[cfg(target_os = "zkvm")]
        {
            Ok::<_, BinaryJoltProverError>(())
        }
        #[cfg(not(target_os = "zkvm"))]
        let proof_scope = kernels.session().proof_scope();
        #[cfg(not(target_os = "zkvm"))]
        StraddleRun::queue(
            checked,
            (resident, |slot, tiles| {
                match proving.query(BackendQuery::CrossingBitSums {
                    checked,
                    proof: proof_scope,
                    slot,
                    tiles,
                })? {
                    QueryOut::CrossingBitSums(sums) => Ok(sums),
                    _ => Err(shape()),
                }
            }),
            family.as_ref().map(|f| f.witness),
            kernels,
            &mut transcript,
            &mut vectors,
            &mut wire,
            sends,
        )
    });
    if let Some(prepared) = prepared_integer {
        for group in prepared? {
            kernels.apply_state(group);
        }
    }
    #[cfg(target_os = "zkvm")]
    other_prefixes?;
    #[cfg(not(target_os = "zkvm"))]
    let mut scalar = other_prefixes?;
    drop(prefix);
    let mut staged = || {
        tracing::info_span!("rv64i.take_router_slots")
            .in_scope(|| kernels.apply_state(TakeRouterSlots))
            .map_err(|error| error.in_batch("router.slots"))?;
        Ok(batch!(
            "router.slots",
            proving
                .prove_batch(BatchOp::RouterSlots {
                    checked,
                    kernels,
                    witness,
                    transcript: &mut transcript,
                    outer: &spartan_outer_output,
                    wire: &mut wire,
                    sends,
                })
                .and_then(BatchOut::into_router_slots)
        ))
    };
    let router_slots_output = complete!(RouterSlots, staged);
    let r_bit = router_slots_output.x.get(..6).ok_or_else(shape)?;
    let bridge_cycles = tracing::info_span!("rv64i.family.router_cycles").entered();
    #[cfg(not(target_os = "zkvm"))]
    let (hash_exit, hash_residual) = {
        let exit = hash_gathers
            .map(|hash| hash.complete(r_bit, kernels))
            .transpose()?;
        let residual = exit
            .as_ref()
            .map_or_else(F128::default, |hash| hash.residual());
        (exit, residual)
    };
    #[cfg(target_os = "zkvm")]
    let hash_residual = F128::default();
    #[cfg(not(target_os = "zkvm"))]
    let registration = scalar.cycles(
        kernels,
        family.as_ref().map(|f| f.witness),
        checked.log_T(),
        &router_slots_output.x,
    )?;
    #[cfg(not(target_os = "zkvm"))]
    let hash_residual = hash_residual + scalar.ram_residual;
    #[cfg(target_os = "zkvm")]
    let registration = None;
    bigint.cycles(
        kernels,
        &router_slots_output.x,
        coverage.as_mut(),
        hash_residual,
        registration,
    )?;
    #[cfg(not(target_os = "zkvm"))]
    let memory = {
        let include_words = !proving
            .query(BackendQuery::HasResidentPorts {
                checked,
                proof: kernels.session().proof_scope(),
            })?
            .into_bool()?;
        let mut memory = bigint.memory(include_words)?;
        if let Some(hash) = &hash_exit {
            hash.memory(&mut memory, include_words)?;
        }
        scalar.append_memory(
            family.as_ref().map(|f| f.witness),
            &router_slots_output.x,
            &mut memory,
            include_words,
        )?;
        memory
    };
    #[cfg(target_os = "zkvm")]
    let memory = None;
    drop(bridge_cycles);
    drop(source_through_slots);
    #[cfg(not(target_os = "zkvm"))]
    let (port_records, advice_cycles) = tracing::info_span!("rv64i.family.link_records")
        .in_scope(|| ports::link_records(checked, family.as_ref(), witness))?;
    #[cfg(target_os = "zkvm")]
    let (port_records, advice_cycles) = (Vec::new(), &[][..]);
    let mut port_records = Some(port_records);
    let mut staged = || {
        tracing::info_span!("rv64i.take_routers")
            .in_scope(|| kernels.apply_state(TakeRouters))
            .map_err(|error| error.in_batch("router.cycles"))?;
        step!("router.cycles");
        observe("router.cycles");
        tracing::info_span!("rv64i.router.cycles").in_scope(|| {
            let empty = Default::default();
            let straddles = family
                .as_ref()
                .map_or(&empty, |input| &input.witness.straddles);
            let link_witness = LinkWitness {
                witness,
                records: port_records.take().unwrap_or_default(),
                advice: advice_cycles,
                straddles,
                straddle_order: family
                    .as_ref()
                    .filter(|input| !input.witness.has_placed_crossings())
                    .map_or_else(Default::default, |input| {
                        input.witness.straddles.each_ref().map(|rows| {
                            let mut ranks = vec![0; rows.live()];
                            for rank in 0..rows.len() {
                                if let Some(ordinal) = rows.ordinal(rank) {
                                    ranks[ordinal] = rank;
                                }
                            }
                            ranks
                        })
                    }),
            };
            let stage = proving
                .prove_batch(BatchOp::RouterCycles {
                    checked,
                    kernels,
                    witness: link_witness,
                    transcript: &mut transcript,
                    vectors: &mut vectors,
                    wire: &mut wire,
                    outer: &spartan_outer_output,
                    slots: &router_slots_output,
                    sends,
                })
                .and_then(BatchOut::into_router_cycles);
            stage.map_err(|error| error.in_batch("router.cycles"))
        })
    };
    let (router_cycles, mut router_cycles_output) = complete!(Routers, staged);
    drop(spartan_outer_output);
    let records = tracing::info_span!("rv64i.family.prepare_records").entered();
    #[cfg(not(target_os = "zkvm"))]
    scalar.finish(kernels, &mut transcript)?;
    let mut bigint = bigint.finish(
        kernels,
        router_cycles_output.r_3(),
        coverage.as_mut(),
        (&mut transcript, &mut vectors, &mut wire),
    )?;
    let (residual, binary_columns) = gf::coverage(
        coverage.as_ref().map_or(&[][..], G2Run::products),
        &router_cycles,
        &mut router_cycles_output,
        (&mut transcript, &mut wire, sends),
    )?;
    #[cfg(not(target_os = "zkvm"))]
    let keccak_port_link = checked
        .keccak_port_link(
            (&router_cycles_output.ports, &router_cycles.ports),
            (r_bit, router_cycles_output.r_3()),
        )
        .map_err(BinaryJoltVerifierError::from)?;
    #[cfg(not(target_os = "zkvm"))]
    let keccak_link = keccak_port_link.as_slice();
    if let Some(integer) = coverage.as_mut().filter(|run| run.has_integer()) {
        let classes = (checked.families().bigint_placement()).zip(bigint.cycle());
        integer.prepare_family_records(
            family_tables,
            checked.families(),
            (residual.as_ref().unwrap_or(&router_cycles), classes),
            router_cycles_output.r_3(),
            (&mut transcript, &mut vectors, &mut wire),
            sends,
        )?;
    }
    #[cfg(not(target_os = "zkvm"))]
    let mut combined_prefix = PortPrefix::join(
        PortPrefix::join(
            bigint.port_prefix(checked.families())?,
            hash_exit
                .as_ref()
                .map(|hash| hash.port_prefix())
                .transpose()?
                .flatten(),
        ),
        scalar
            .registrations
            .prefix(&ClearDomain, r_bit, scalar.alpha, &scalar.bound)?,
    )
    .as_ref()
    .map(PortPrefix::to_owned);
    let mut prepared_binary = Vec::new();
    drop(records);
    let staged = || {
        tracing::info_span!("rv64i.prepare_read_checks")
            .in_scope(|| {
                kernels.apply_state(TakeReadChecks {
                    initial: initial_ram,
                })
            })
            .map_err(|error| error.in_batch("memory.read"))?;
        step!("memory.read");
        observe("memory.read");
        tracing::info_span!("rv64i.memory.read").in_scope(|| {
            let stage = proving
                .prove_batch(BatchOp::MemoryRead {
                    checked,
                    kernels,
                    transcript: &mut transcript,
                    vectors: &mut vectors,
                    wire: &mut wire,
                    inputs: MemoryReadInputs {
                        #[cfg(not(target_os = "zkvm"))]
                        port_prefix: combined_prefix.as_ref(),
                        witness,
                        router_slots: &router_slots_output,
                        router_cycles: &router_cycles_output,
                        memory,
                    },
                    sends,
                })
                .and_then(BatchOut::into_memory_read);
            stage.map_err(|error| error.in_batch("memory.read"))
        })
    };
    let memory_read_output = complete!(ReadChecks, staged);
    let memory_image_output = match checked.program_shape() {
        ProgramShape::Committed(_) if !checked.role().has_input() => {
            let mut staged = || {
                kernels
                    .apply_state(TakeImage)
                    .map_err(|error| error.in_batch("memory.image"))?;
                step!("memory.image");
                observe("memory.image");
                tracing::info_span!("rv64i.memory.image").in_scope(|| {
                    let stage = proving
                        .prove_batch(BatchOp::MemoryImage {
                            checked,
                            kernels,
                            witness,
                            transcript: &mut transcript,
                            wire: &mut wire,
                            slots: &router_slots_output,
                            read: &memory_read_output,
                            sends,
                        })
                        .and_then(BatchOut::into_memory_image);
                    stage.map_err(|error| error.in_batch("memory.image"))
                })
            };
            let staged = staged();
            let memory_image_output = tracing::info_span!("rv64i.batch_complete.Image")
                .in_scope(|| kernels.apply_state(CompleteImage { stage: staged }))?;
            Some(memory_image_output)
        }
        ProgramShape::Public { .. } | ProgramShape::Committed(_) => None,
    };
    let address = memory_read_output.a_ram().map_err(|_| shape())?;
    let prefix = advice.prefix(checked)?;
    let advice =
        advice.reduce_stream(proving, address, r_bit, &mut transcript, &mut wire, sends)?;
    let mut snapshot = crate::snapshot_columns::values(
        checked,
        (initial_ram, final_ram),
        address,
        proving.hooks().snapshots,
    )?;
    let requests = tracing::info_span!("continuation.requests.transcript").in_scope(|| {
        continuation::requests_with(checked, address, r_bit, &mut transcript, |input| {
            let (tag, columns) = if input {
                ("snapshot.in", snapshot.c_in.take())
            } else {
                ("snapshot.out", snapshot.c_out.take())
            };
            let columns = columns.ok_or(ProofDecodeError::ProofShape)?;
            let event = continuation::snapshot_event(input).1;
            let sent = sends.send(&event, columns.as_ref()).into_owned();
            wire.fields(tag, &sent);
            Ok((columns, sent))
        })
    })?;
    drop(snapshot);
    let mut staged = || {
        step!("memory.value");
        observe("memory.value");
        let result = tracing::info_span!("rv64i.memory.value").in_scope(|| {
            let stage = proving
                .prove_batch(BatchOp::MemoryValue {
                    checked,
                    kernels,
                    transcript: &mut transcript,
                    wire: &mut wire,
                    inputs: MemoryValueInputs {
                        witness,
                        router_slots: &router_slots_output,
                        memory_read: &memory_read_output,
                        memory_image: memory_image_output.as_ref(),
                        snapshots: &requests.evaluations,
                        advice: AdvisedRam {
                            genesis: advice.genesis_evaluation(),
                        },
                    },
                    sends,
                })
                .and_then(BatchOut::into_memory_value);
            stage.map_err(|error| error.in_batch("memory.value"))
        })?;
        step!("memory.value.finished");
        Ok(result)
    };
    let memory_value_output = complete!(Value, staged);
    drop(requests);
    let bigint_lanes = bigint.lane_claims();
    #[cfg(not(target_os = "zkvm"))]
    let mut prepared_ports = None;
    let mut endpoint = None;
    let stall_column = (checked.is_zero_knowledge())
        .then(|| stall::column(checked, witness.layout(), witness.host_bits()?))
        .transpose()?;
    let stall_read = (stall_column.as_deref())
        .map(|column| stall::read(column, router_cycles_output.r_3()))
        .transpose()?;
    let mut staged = || {
        tracing::info_span!("rv64i.take_bytecode")
            .in_scope(|| kernels.apply_state(TakeBytecode))
            .map_err(|error| error.in_batch("memory.bytecode"))?;
        step!("memory.bytecode");
        observe("memory.bytecode");
        let result = tracing::info_span!("rv64i.memory.bytecode").in_scope(|| {
            let r_3 = router_cycles_output.r_3();
            endpoint =
                exchange_endpoint(checked, r_3, &mut transcript, &mut ClearDomain, |event| {
                    let mut lanes = endpoint_bits(checked)?;
                    lanes.extend(stall_read);
                    let sent = sends.send(event, &lanes).into_owned();
                    wire.fields("endpoint", &sent);
                    Ok((lanes, sent))
                })?;
            let mut host = |_transcript: &mut T,
                            kernels: &mut CpuKernels<'_, D>,
                            _wire: &mut Wire,
                            _sends: &mut E| {
                #[cfg(not(target_os = "zkvm"))]
                let resident_ports = proving
                    .query(BackendQuery::HasResidentPorts {
                        checked,
                        proof: kernels.session().proof_scope(),
                    })?
                    .into_bool()?;
                #[cfg(not(target_os = "zkvm"))]
                if let Some(chain) = keccak_chain.as_mut() {
                    let shares = resident_ports
                        .then(|| chain.resident_addresses(keccak_link))
                        .transpose()?;
                    chain.prepare_host_stream(
                        keccak_link,
                        (r_bit, router_cycles_output.r_3()),
                        shares.as_deref(),
                        (_transcript, &mut vectors, _wire, _sends),
                        kernels,
                    )?;
                }
                if let Some(integer) = coverage.as_mut() {
                    integer.queue_records(kernels)?;
                }
                for run in coverage.as_ref().map_or(&[][..], G2Run::products) {
                    let (claims, member) = gf::prepare(
                        run,
                        checked,
                        family.as_ref().map(|input| input.witness),
                        &memory_value_output,
                        router_cycles_output.r_3(),
                        (_transcript, &mut vectors, _wire),
                    )?;
                    kernels.apply_state(HostMembers {
                        group: MemberGroup::Binary,
                        members: vec![member],
                    });
                    prepared_binary.push(claims);
                }
                bigint.queue_records(family.as_ref(), kernels)?;
                #[cfg(not(target_os = "zkvm"))]
                let keccak_addresses = keccak_chain
                    .as_ref()
                    .map_or_else(Vec::new, KeccakChain::bound_addresses);
                #[cfg(not(target_os = "zkvm"))]
                let port_transcript_before = {
                    let mut snapshot =
                        BinaryJoltTranscript::new_with_seed(&[0u8; 32].into(), &0u64, [0; 32]);
                    snapshot.duplex_sponge_state = _transcript
                        .integer_prover_transcript()
                        .duplex_sponge_state
                        .clone();
                    snapshot
                };
                #[cfg(not(target_os = "zkvm"))]
                let port_vector_cp = vectors.checkpoint();
                #[cfg(not(target_os = "zkvm"))]
                if let Some(prepared) = ports::prepare(
                    checked,
                    (family.as_ref(), resident_ports),
                    (&memory_read_output, &memory_value_output),
                    combined_prefix
                        .as_ref()
                        .map(OwnedPortPrefix::as_prefix)
                        .as_ref(),
                    (
                        r_bit,
                        LateInputs {
                            draws: &router_cycles_output.ports,
                            values: &router_cycles.ports,
                            r_3: router_cycles_output.r_3(),
                            keccak_addresses: &keccak_addresses,
                        },
                        &router_cycles_output,
                    ),
                    _transcript,
                    &mut vectors,
                )? {
                    let (port_nonces, port_plan) = vectors.replay_slice(port_vector_cp);
                    for word in &port_nonces.0 {
                        _wire.append("memory.bytecode.ports", "nonce", &word.to_le_bytes());
                    }
                    kernels.apply_state(SetPortReplay(PortReplayState::new(
                        combined_prefix.take(),
                        router_cycles.ports.clone(),
                        keccak_addresses,
                        port_nonces,
                        port_plan,
                        &port_transcript_before,
                    )));
                    prepared_ports = Some((prepared.members.len(), prepared.endpoints));
                    kernels.apply_state(HostMembers {
                        group: MemberGroup::Ports,
                        members: prepared.members,
                    });
                }
                Ok(())
            };
            let stage = proving
                .prove_batch(BatchOp::MemoryBytecode {
                    checked,
                    kernels,
                    transcript: &mut transcript,
                    wire: &mut wire,
                    inputs: MemoryBytecodeInputs {
                        witness,
                        router_slots: &router_slots_output,
                        router_cycles: &router_cycles_output,
                        memory_read: &memory_read_output,
                        memory_value: &memory_value_output,
                        bigint_lanes,
                        stall: stall_read,
                    },
                    host: &mut host,
                    sends,
                })
                .and_then(BatchOut::into_memory_bytecode);
            stage.map_err(|error| error.in_batch("memory.bytecode"))
        })?;
        step!("memory.bytecode.finished");
        Ok(result)
    };
    let staged = staged();
    let memory_bytecode_output = tracing::info_span!("rv64i.batch_complete.Bytecode")
        .in_scope(|| kernels.apply_state(CompleteBytecode { stage: staged }))?;
    let finish_records = tracing::info_span!("rv64i.family.finish_records").entered();
    #[cfg(not(target_os = "zkvm"))]
    drop((hash_exit, keccak_port_link));
    drop(router_cycles);
    #[cfg(not(target_os = "zkvm"))]
    let mut port_claims = if let Some((count, endpoints)) = prepared_ports {
        let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Ports));
        if outcomes.len() != count {
            return Err(shape());
        }
        drop(outcomes);
        let (_, claims) =
            endpoints.finish(checked.port_families(), Some(checked.program_shape()))?;
        Some(claims)
    } else {
        None
    };
    bigint.finish_records(kernels)?;
    let mut binary_claims = if prepared_binary.is_empty() {
        None
    } else {
        let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Binary));
        if outcomes.len() != prepared_binary.len() {
            return Err(shape());
        }
        let mut targets = Vec::new();
        for (product, outcome) in prepared_binary.iter().zip(outcomes) {
            targets.extend(
                product
                    .finish(&ClearDomain, &outcome.point, &outcome.output_claims)
                    .map_err(BinaryJoltVerifierError::from)?,
            );
        }
        Some(targets)
    };
    let mut bridge_columns = binary_jolt_verifier::verifier::bigint::merge_columns(
        &ClearDomain,
        bigint.take_columns(),
        binary_columns,
    );
    let mut integer_claims = match (coverage, coverage_slot) {
        (Some(integer), Some(_)) => {
            let CoverageOutput { claims, columns } = integer.finish(kernels)?;
            bridge_columns = binary_jolt_verifier::verifier::bigint::merge_columns(
                &ClearDomain,
                bridge_columns,
                columns,
            );
            Some(claims)
        }
        _ => None,
    };
    drop(finish_records);
    #[cfg(not(target_os = "zkvm"))]
    if let Some(chain) = keccak_chain.as_mut() {
        tracing::info_span!("rv64i.keccak.host_finish")
            .in_scope(|| chain.finish_host(router_cycles_output.r_3(), kernels))?;
    }
    // As batch `router.cycles`'s router member, the stage's root is taken before anything
    // of the stage can fail.
    let mut family_member = None;
    let mut staged = || {
        tracing::info_span!("rv64i.tail_take")
            .in_scope(|| kernels.apply_state(TakeTail))
            .map_err(|error| error.in_batch("reduce.cycles"))?;
        step!("reduce.cycles");
        observe("reduce.cycles");
        tracing::info_span!("rv64i.reduce.cycles").in_scope(|| {
            let mut families = |_: &mut T| {
                let mut claims = FamilyClaims::default();
                if let Some(integer_claims) = integer_claims.take() {
                    let _span =
                        tracing::info_span!("mext.reduce_cycles.claims", family = "IntegerM")
                            .entered();
                    let placement = checked.families().integer_placement().ok_or(
                        BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape),
                    )?;
                    claims.extend_integer(placement, integer_claims)?;
                    if let Some(run) = integer_run.as_ref() {
                        let advice = advice_claims(placement, run.host_normalized()?)
                            .map_err(BinaryJoltVerifierError::from)?;
                        claims.extend_integer_advice(advice)?;
                    }
                }
                if let Some(extra) = binary_claims.take() {
                    let _span = tracing::info_span!(
                        "mext.reduce_cycles.claims",
                        families = ?checked.families().binary().iter()
                            .filter_map(|shape| FamilyKind::from_code(shape.kind))
                            .collect::<Vec<_>>(),
                    )
                    .entered();
                    claims.extend_binary(checked.families(), extra)?;
                }
                #[cfg(not(target_os = "zkvm"))]
                let keccak_claims = if let Some(chain) = keccak_chain.take() {
                    let _span = tracing::info_span!("mext.reduce_cycles.claims", family = "Keccak")
                        .entered();
                    let (_, extra) = chain.finish()?;
                    Some(extra)
                } else {
                    None
                };
                let bigint_claims = bigint.take_claims(checked, integer_run.as_ref())?;
                #[cfg(not(target_os = "zkvm"))]
                let (keccak_claims, bigint_claims) = match port_claims.take() {
                    Some(mut port_claims) => {
                        let straddles = (!port_claims.straddle.is_empty()).then(|| {
                            tracing::info_span!("mext.reduce_cycles.claims", family = "Straddle")
                                .entered()
                        });
                        claims.extend_straddles(
                            port_claims.take_straddles(scalar.registrations.claims()),
                        );
                        drop(straddles);
                        port_claims
                            .join(keccak_claims, bigint_claims)
                            .map_err(BinaryJoltVerifierError::from)?
                    }
                    None => (keccak_claims, bigint_claims),
                };
                #[cfg(not(target_os = "zkvm"))]
                if let Some(extra) = keccak_claims {
                    claims.extend_keccak(extra)?;
                }
                if let Some(reads) = bigint_claims {
                    claims.extend_bigint(reads)?;
                }
                Ok(claims.ordered())
            };
            let mut host =
                |claims: Vec<TensorClaim>, transcript: &mut T, kernels: &mut CpuKernels<'_, D>| {
                    if !checked.families().has_live_records() {
                        return Ok(());
                    }
                    let Some(tables) = family_tables else {
                        return Ok(());
                    };
                    let draw = tracing::info_span!(
                        "mext.reduce_cycles.draw",
                        binary_families = checked.families().binary().len(),
                        straddle_records = ?checked.families().straddle_records(),
                    )
                    .entered();
                    let member = FamilyMember::draw(
                        claims,
                        checked.log_T(),
                        checked.families().placement().log_committed_sheets(),
                        checked.layout().log_sheets(),
                        transcript,
                    )?;
                    drop(draw);
                    let member = Arc::new(member);
                    let rows = match tables {
                        FamilyTables::Host(rows) => Some(Arc::clone(rows)),
                        FamilyTables::Resident(_) => None,
                    };
                    let prover = FamilyProver::from_drawn(Arc::clone(&member), rows, m_only)?;
                    kernels.apply_state(HostMembers {
                        group: MemberGroup::Family,
                        members: vec![Box::new(prover)],
                    });
                    family_member = Some(member);
                    Ok(())
                };
            let stage = proving
                .prove_batch(BatchOp::ReduceCycles {
                    checked,
                    kernels,
                    transcript: &mut transcript,
                    wire: &mut wire,
                    inputs: ReduceCyclesInputs {
                        witness,
                        router_slots: &router_slots_output,
                        router_cycles: &router_cycles_output,
                        memory_read: &memory_read_output,
                        memory_value: &memory_value_output,
                        memory_bytecode: &memory_bytecode_output,
                        bridge: bridge_columns.take(),
                    },
                    families: &mut families,
                    host: &mut host,
                    sends,
                })
                .and_then(BatchOut::into_reduce_cycles);
            stage.map_err(|error| error.in_batch("reduce.cycles"))
        })
    };
    let staged = staged();
    let (reduce_cycles, reduce_cycles_output) = tracing::info_span!("rv64i.tail_complete")
        .in_scope(|| {
            kernels.apply_state(CompleteTail {
                batch: "reduce.cycles",
                stage: staged,
            })
        })?;
    drop((
        bigint,
        router_slots_output,
        router_cycles_output,
        memory_read_output,
        memory_value_output,
    ));
    step!("fold");
    let sheet_fold = tracing::info_span!("rv64i.sheet_fold").entered();
    let _ = vectors.finish()?;
    observe("open");
    // The column continuation closes the family member and supplies the trace
    // opening for growth. Other routes fold the trace sheets and draw `rho`.
    let outcome = match &family_member {
        Some(_) => Some(
            kernels
                .apply_state(TakeHostedOutcomes(MemberGroup::Family))
                .pop()
                .ok_or_else(shape)?,
        ),
        None => None,
    };
    let column_reduction = match (&family_member, family_tables, outcome) {
        (Some(member), Some(tables), Some(outcome)) if member.defers_columns() => {
            Some(match tables {
                FamilyTables::Host(rows) => prove_columns_stream(
                    member,
                    rows,
                    &reduce_cycles_output.point,
                    &reduce_cycles.0,
                    outcome.weight(),
                    outcome.residual(),
                    (&mut transcript, &mut wire),
                    sends,
                )?,
                FamilyTables::Resident(_) => proving
                    .prove_batch::<S::Scheme, T, D>(BatchOp::ReduceColumns {
                        member,
                        point: &reduce_cycles_output.point,
                        columns: &reduce_cycles.0,
                        coefficient: outcome.weight(),
                        residual: outcome.residual(),
                        transcript: &mut transcript,
                        wire: &mut wire,
                        sends,
                    })?
                    .into_reduce_columns()?
                    .ok_or_else(shape)?,
            })
        }
        _ => None,
    };
    drop(family);
    let folded;
    let rho;
    let trace = if let Some(claim) = &column_reduction {
        claim.opening()
    } else {
        if checked.is_zero_knowledge() {
            let loss = private_column_loss(checked.layout().log_sheets());
            lookup::grind("open", (loss, 0), (&mut transcript, &mut wire))?;
        }
        folded = SheetFold::new(
            checked.layout(),
            &reduce_cycles.0,
            &reduce_cycles_output.point,
            &mut transcript,
        )?;
        rho = transcript
            .challenge_vector(LOG_SHEET_COLUMNS)
            .map_err(BinaryJoltVerifierError::from)?;
        BitsOpening {
            geometry,
            column_point: &rho,
            row_point: &folded.row_point,
            columns: &folded.columns,
        }
    };
    drop(sheet_fold);
    let rows = &preprocessing.statics.rows;
    lookup::prove(checked, endpoint, rows, (&mut transcript, &mut wire), sends)?;
    if let Some(column) = &stall_column {
        let trace = (witness.layout(), witness.host_bits()?);
        stall::prove(checked, column, trace, (&mut transcript, &mut wire), sends)?;
    }
    if let Some(log_T) = cut::host(checked) {
        let columns = cut::columns(checked, log_T, witness.layout(), witness.host_bits()?)?;
        cut::prove(log_T, columns, (&mut transcript, &mut wire), sends)?;
    }
    records::prove(
        &classes,
        checked.log_T(),
        (&mut transcript, &mut wire),
        sends,
    )?;
    prefix::prove(prefix, (&mut transcript, &mut wire), sends)?;
    sends.conclude(&mut transcript, &mut wire)?;
    step!("request");
    let request = OpeningRequest {
        trace,
        statics: StaticOpening::of_faces(
            checked.static_geometry(),
            memory_bytecode_output.face_claim(),
            memory_image_output
                .as_ref()
                .map(MemoryImageBatchOutput::face_claim),
        )
        .map_err(BinaryJoltVerifierError::ProofShape)?,
    };
    step!("open");
    let committed = matches!(
        (&preprocessing.statics.state, &request.statics),
        (Some(_), Some(_))
    );
    let opening = match (&preprocessing.statics.state, &request.statics) {
        (Some(static_state), Some(statics)) => TraceOpeningRequest::Committed {
            trace: &request.trace,
            static_state,
            statics,
        },
        (None, None) => TraceOpeningRequest::Public(&request.trace),
        _ => return Err(shape()),
    };
    kernels.session().proof_scope().open_all(|| {
        tracing::info_span!("rv64i.open").in_scope(|| {
            dispatch
                .open(
                    &preprocessing.scheme,
                    state,
                    opening.into(),
                    &mut transcript,
                    &mut wire,
                    sends,
                )
                .map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))
        })?;
        if committed {
            observe("static_open");
        }
        if let Some(integer) = integer_run {
            tracing::info_span!("rv64i.integer.open")
                .in_scope(|| integer.open_stream(proving, &mut transcript, &mut wire, sends))?;
        }
        advice.open_stream(proving, &mut transcript, &mut wire, sends)
    })?;
    let seal = if checked.continuation().is_some() {
        Some(
            tracing::info_span!("continuation.seal")
                .in_scope(|| continuation::seal(&mut transcript))?,
        )
    } else {
        None
    };
    let _ = seal;
    step!("assembly");
    #[cfg(feature = "test-utils")]
    super::wire_log::finish(&wire);
    Ok((wire.into_bytes(), transcript))
}
