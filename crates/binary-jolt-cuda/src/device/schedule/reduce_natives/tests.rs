#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::Cell;

use super::*;
use crate::device::schedule::TailMode;
use crate::device::Device;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::{BitsCommitmentProver, PcsDispatchError};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::{BinaryJoltWitness, DigitWord};
use binary_jolt_prover::prover::backend::{BatchProof, BitsColumns, ReduceCyclesBatchOutput};
use binary_jolt_prover::prover::{
    commit_cpu_trace, open_cpu_trace, prove_admitted_in, BatchOp, BatchOut, ClearSends, CpuBackend,
    LinearTraceRequest, ProverPreprocessing, ProvingBackend, TraceCommitInput,
};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
use binary_jolt_transcript::schedule::{
    extract, replay_stream, Channel, ClaimChannels, EndState, Output as Wire, ProducerInputs, Run,
    Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::program::{Isa, MachineConfig, ProgramMode};
use binary_jolt_verifier::stages::reduce::cycles::verify::from_upstream;
use binary_jolt_verifier::stages::reduce::cycles::{
    ReduceCyclesBatchChallenges, ReduceCyclesBatchInputClaims, ReduceCyclesBatchSumchecks,
};
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::verifier::{
    verify as verify_proof, ByteAdmission, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::params::ParameterSet;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::One;
use jolt_poly::CompressedPoly;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

type Batch = ReduceCyclesBatchSumchecks<F128>;
type Challenges = ReduceCyclesBatchChallenges<F128>;
type Claims = ReduceCyclesBatchInputClaims<F128>;
type Proved = (BatchProof<BitsColumns>, Vec<F128>);
type Relations<'a> = (&'a Batch, &'a Claims, &'a Challenges);
type Runner = fn(
    usize,
    &Layout,
    Relations<'_>,
    &[BitsRow],
    &mut ProverState<LaneKeccak>,
    &mut Wire,
) -> Proved;

const TAG: [u8; TAG_BYTES] = protocol_tag(b"folded reduce natives");

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn schedule(batch: &Batch, challenges: &Challenges, claims: &Claims) -> Schedule {
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let degrees = batch.degree_schedule().unwrap();
    extract(
        ClaimRecorder::default(),
        channels,
        &degrees,
        &[F128::one(); SHEET_COLUMNS],
        |rec, tape| {
            batch
                .begin_batch(claims, challenges, rec, tape)
                .map(|(head, _)| head)
        },
    )
    .unwrap()
}

fn values(schedule: &Schedule, claims: [F128; MEMBERS]) -> Values {
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    let inputs = schedule.batch_claim().unwrap().inputs;
    let start = inputs.start as usize;
    fields[start..start + inputs.len as usize].copy_from_slice(&claims.map(Some));
    let mut values = Values::new(fields, Vec::new());
    values.mark_derived(inputs).unwrap();
    values
}

fn natives<'a>(
    batch: &'a Batch,
    claims: &'a Claims,
    challenges: &'a Challenges,
) -> NativesInputs<'a> {
    NativesInputs {
        bytecode: &batch.bytecode_read_cycle,
        ram: &batch.ram_ra_product,
        ram_challenges: &challenges.ram_ra_product,
        bits: &batch.bits_reduction,
        bits_claims: &claims.bits_reduction,
        bits_challenges: &challenges.bits_reduction,
        mirror: &batch.chunk_mirror,
        mirror_challenges: &challenges.chunk_mirror,
    }
}

fn receipt(run: &Run, log_t: usize) -> Proved {
    let proof = BatchProof {
        rounds: CompressedSumcheckProof {
            round_polynomials: (run.records.rounds.iter())
                .map(|m| CompressedPoly::new(m.compressed.clone()))
                .collect(),
            pow_nonces: run.records.nonces.iter().flatten().copied().collect(),
        },
        values: BitsColumns(run.records.computed.clone()),
    };
    (
        proof,
        run.records.squeezed[MEMBERS..MEMBERS + log_t].to_vec(),
    )
}

fn run_on_device(
    schedule: &Schedule,
    layout: &Layout,
    inputs: &NativesInputs<'_>,
    rows: &[BitsRow],
    values: &Values,
    start: &EndState,
) -> Run {
    let mut shape = Shape::new(rows.len().trailing_zeros(), 1, Vec::new());
    let declaration = NativesDeclaration::new(&mut shape, schedule.clone(), layout, 0..=0).unwrap();
    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    let prepared = declaration.prepare(&ctx, inputs, rows).unwrap();
    assert_eq!(
        prepared.launches(TailMode::Auto).unwrap(),
        declaration.lowered.spans.len()
    );
    prepared.run(start, values, TailMode::Auto).unwrap()
}

fn prove_on_device(
    log_t: usize,
    layout: &Layout,
    (batch, claims, challenges): Relations<'_>,
    rows: &[BitsRow],
    transcript: &mut ProverState<LaneKeccak>,
    out: &mut Wire,
) -> Proved {
    let schedule = schedule(batch, challenges, claims);
    let inputs = natives(batch, claims, challenges);
    let (head, _) = batch
        .begin_batch(
            claims,
            challenges,
            &mut ClaimRecorder::default(),
            &mut tape(),
        )
        .unwrap();
    let input_claims: [F128; MEMBERS] = std::array::from_fn(|k| head.members[k].input_claim);
    let values = values(&schedule, input_claims);
    let start = EndState::capture(transcript).unwrap();
    let run = run_on_device(&schedule, layout, &inputs, rows, &values, &start);
    let wire: Vec<F128> = (run.records.rounds.iter())
        .flat_map(|m| m.compressed.clone())
        .collect();
    let first = (2 * MEMBERS + log_t) as u32;
    let columns = |slot: u32, _: ProducerInputs<'_>| {
        let column = slot.checked_sub(first);
        let value = column.and_then(|k| run.records.computed.get(k as usize));
        value.copied().ok_or(Failure::Sink)
    };
    let _ = replay_stream(
        &schedule,
        transcript,
        &mut values.clone(),
        &run,
        &wire,
        columns,
        out,
    )
    .unwrap();
    receipt(&run, log_t)
}

struct Tap(Runner, Cell<usize>);

impl ProvingBackend for Tap {
    type Sink = ClearSends;
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        input: TraceCommitInput<'_, '_, S, D>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        let rows = input.host_rows()?;
        commit_cpu_trace(input.commit, rows, transcript, input.defer)
    }

    fn open_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: S::DispatchState,
        request: LinearTraceRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Wire,
        _: &mut Self::Sink,
    ) -> Result<(), PcsDispatchError> {
        open_cpu_trace(setup, oracle, request, transcript, wire)
    }

    fn prove_batch<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        op: BatchOp<'_, '_, '_, S, T, D, Self::Sink>,
    ) -> Result<BatchOut, BinaryJoltProverError> {
        match op {
            BatchOp::ReduceCycles {
                checked,
                kernels,
                transcript,
                wire,
                inputs,
                families,
                host,
                sends: _,
            } => {
                let upstream = from_upstream(
                    checked,
                    inputs.router_slots,
                    inputs.router_cycles,
                    inputs.memory_read,
                    inputs.memory_value,
                    inputs.memory_bytecode,
                )?
                .with_bridge(inputs.bridge);
                let family_claims = families(transcript)?;
                let challenges = (upstream.batch.draw_challenges(transcript))
                    .map_err(BinaryJoltVerifierError::from)?;
                host(family_claims, transcript, kernels)?;
                let claims = upstream.claims.concrete();
                let relations = (&upstream.batch, &claims, &challenges);
                let rows = inputs.witness.bits().unwrap();
                let native = transcript.integer_prover_transcript();
                let (proof, point) = (self.0)(
                    checked.log_T(),
                    checked.layout(),
                    relations,
                    rows,
                    native,
                    wire,
                );
                self.1.set(self.1.get() + 1);
                Ok(BatchOut::ReduceCycles(Box::new((
                    proof.values,
                    ReduceCyclesBatchOutput { point },
                ))))
            }
            other => CpuBackend.prove_batch(other),
        }
    }
}

fn prove(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    proving: &impl ProvingBackend<Sink = ClearSends>,
) -> Vec<u8> {
    let backend = BinaryJoltBackend::optimized();
    let proof = prove_admitted_in(
        preprocessing,
        statement,
        witness,
        None,
        &backend,
        proving,
        &ParameterSet::default(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap();
    let verifier = preprocessing.verifier();
    verify_proof(VerifyRequest::bytes(
        verifier,
        statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    proof
}

// keep: (c) on a device, each configuration's native batch proves through ProofContext with the CPU's bytes
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_natives_prove_with_cpu_bytes() {
    let (rv64i, m) = (Configuration::RV64I, Configuration::RV64I.with(Addon::M));
    let mask = Configuration::from_mask(63).unwrap();
    // The second dictionary spans one warp at log_T = 10 and two at 11.
    for (configuration, log_t) in [(rv64i, 7), (m, 7), (mask, 7), (mask, 10), (mask, 11)] {
        let program = Program::CountingLoop;
        let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
            program,
            log_t,
            program.words(),
            3,
            ProgramMode::Committed,
            configuration,
        );
        let check = |preprocessing: &ProverPreprocessing<WhirBits>| {
            let cpu = prove(preprocessing, &statement, &witness, &CpuBackend);
            let tap = Tap(prove_on_device, Cell::new(0));
            let folded = prove(preprocessing, &statement, &witness, &tap);
            assert_eq!(tap.1.get(), 1, "one native batch");
            assert!(
                folded == cpu,
                "{configuration:?} at log_T = {log_t}: proof bytes differ from the CPU's"
            );
        };
        check(&preprocessing);
        for suite in HashSuite::ALL.into_iter().filter(|_| configuration == mask) {
            let r = rows::fixture_for(configuration, 2, suite).unwrap();
            let machine = MachineConfig {
                program: ProgramMode::Committed,
                isa: Isa::default(),
            };
            let descriptor = ProverPreprocessing::new_descriptor(
                preprocessing.bytecode().clone(),
                preprocessing.image(),
                machine,
                (),
                r.digest(),
                &Admission::admit(DescriptorPolicy::experimental(), &r.encode()).unwrap(),
                preprocessing.program().metadata().entry_pc,
            );
            check(&descriptor.unwrap());
        }
    }
}

// keep: (b) small layouts need space for all eight weights and nine indices per group
#[test]
fn small_banks_cover_the_last_escape_byte() {
    let layout = Layout::new(3, 3, 0).unwrap();
    for (log_t, bytes) in [(5, 1728), (6, 2144)] {
        let banks = NativesLayout::new(&layout, log_t).unwrap().bank_fields();
        assert!(banks[1] * size_of::<F128>() >= bytes);
    }
}

// keep: (c) the second dictionary must fit after both Bits and the live digit columns in A
#[test]
fn second_dictionary_fits_bank_a() {
    let group_bytes = 8 * size_of::<F128>() + 21 * size_of::<u32>();
    for bits in [1, 20] {
        let layout = Layout::new(bits, bits, 0).unwrap();
        for log_t in [10, 11] {
            let native = NativesLayout::new(&layout, log_t).unwrap();
            let cycles = 1usize << log_t;
            let used = (native.factors() - LEADING_FACTORS + 2) * native.bank_columns()[0];
            let start = used.max(cycles) * size_of::<F128>();
            let end = start + group_bytes * (cycles / 32);
            assert!(end <= native.bank_fields()[0] * size_of::<F128>());
        }
    }
}
