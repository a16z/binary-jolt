//! Real stage proofs, clear and hiding, against the rows their replays record
//! and the residual that the hiding proof carries.
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "a panic is how a test fails"
)]

#[expect(
    dead_code,
    reason = "the shared guest builders serve the prover's tests"
)]
#[path = "../../binary-jolt-prover/tests/support/bigint_fixture.rs"]
mod bigint_fixture;
#[expect(
    dead_code,
    reason = "the shared guest builders serve the prover's tests"
)]
#[path = "../../binary-jolt-prover/tests/support/binary_multiply.rs"]
mod binary_fixture;
use binary_jolt_trace as segment_replay;

use bigint_fixture::{Call, MBlock};
use binary_jolt_arith::family::capacity::{RecordType, Reservation, Reservations};
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout, TraceExponent};
use binary_jolt_isa::decode_instruction;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::backend::Output;
use binary_jolt_prover::prover::wire_log::{capture, Item, FIELD_KINDS};
use binary_jolt_prover::prover::{
    self, prove_with_sends, ProverPreprocessing, StageSink, WitnessAdmission,
};
use binary_jolt_prover::test_programs::{
    asm, program_fixture, program_words_fixture_with_facts, Program,
};
use binary_jolt_verifier::admission::descriptor::{
    DescriptorDigest, DomainError, RegistrationDescriptor,
};
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::advice::AdvicePolicy;
use binary_jolt_verifier::commitment::StaticGeometry;
use binary_jolt_verifier::domain::{StageDomain, TraceRead};
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::key::ProgramKey;
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode, PublicProgram};
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::stages::memory::records;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::{
    BinaryJoltTranscript, BinaryJoltVerifierTranscript, PreparedTranscript, RecordedTranscript,
    SessionTranscript,
};
use binary_jolt_verifier::verifier::{
    replay_shape_in, replay_stages_in, ByteAdmission, Bytes, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::lanes::{
    binary_pads, classes_allowance, crossing_pads, front_pads, private_trace_carry, CarryMode,
    PACKING_FIELDS,
};
use binary_jolt_verifier::ClearDomain;
use binary_jolt_zk_common::residual::DEGREE;
use binary_jolt_zk_common::rows::Event;
use binary_jolt_zk_common::{AffineRow, ClearSends, EventId, Role, Sends, F128};
use binary_jolt_zk_prover::residual::{cells, intermediates};
use binary_jolt_zk_prover::{pads, BodyError, Hiding, RecordError, Seed, Streams, ZkDriver};
use binary_jolt_zk_verifier::opening::{self, OpeningError};
use binary_jolt_zk_verifier::residual::{self, Grinds, Site};
use binary_jolt_zk_verifier::rows::{Plan, Recorded};
use binary_jolt_zk_verifier::{
    session, verify, Context, Counting, EntryError, Equation, Front, Opening, Recording,
    ResidualError, ResidualProof, StaticSlot, ZkBits,
};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use std::borrow::Cow;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

type Fixture<'a, S = TransparentBits> = (&'a ProverPreprocessing<S>, &'a Statement);

fn request<'a>(
    (preprocessing, statement): Fixture<'a>,
    proof: &'a [u8],
) -> VerifyRequest<TransparentBits, Bytes<'a, TransparentBits>, Single> {
    let verifier = preprocessing.verifier();
    let admission = ByteAdmission::Execution;
    VerifyRequest::bytes(verifier, statement, proof, admission, Single::default())
}

/// The stages of `proof` over `domain`, through the last draw before the
/// openings, and the offset of the first byte after them.
fn replay<D: StageDomain>(
    fixture: Fixture<'_>,
    proof: &[u8],
    domain: &mut D,
) -> (RecordedTranscript, usize) {
    let (transcript, stream) = replay_stages_in(request(fixture, proof), domain).unwrap();
    (transcript, stream.position())
}

/// The plan of the shape that the header of `proof` declares.
fn shape_plan<S: BitsCommitmentProver>(
    (preprocessing, statement): Fixture<'_, S>,
    proof: &[u8],
) -> Result<Plan, ResidualError> {
    let verifier = preprocessing.verifier();
    let header = inspect(proof, verifier, statement).unwrap();
    let dimensions = (header.log_T(), header.log_K_ram());
    let reserved = header.records().reservations();
    let mut counting = Counting::default();
    replay_shape_in(
        verifier,
        statement,
        dimensions,
        reserved,
        None,
        &mut counting,
    )?;
    Ok(counting.finish()?)
}

/// The proof of `witness` with every send passed through `sends`.
fn prove_through<E: StageSink>(
    (preprocessing, statement): Fixture<'_>,
    witness: &BinaryJoltWitness,
    sends: &mut E,
) -> Vec<u8> {
    let backend = BinaryJoltBackend::optimized();
    prove_with_sends(preprocessing, statement, witness, &backend, sends).unwrap()
}

/// The rows of `proof` recorded against `plan`, the transcript after them and
/// the offset of the first byte after the stages.
fn record(
    fixture: Fixture<'_>,
    plan: &Plan,
    proof: &[u8],
) -> (Recorded, RecordedTranscript, usize) {
    let (recorded, transcript, at) = record_stages(request(fixture, proof), plan).unwrap();
    let relation = recorded.relation();
    assert!(!relation.affine.is_empty() && !relation.products.is_empty());
    (recorded, transcript, at)
}

/// The rows that the stages of `request` record against `plan`, the
/// transcript after them and the offset of the first byte after them.
fn record_stages<T: SessionTranscript>(
    request: VerifyRequest<TransparentBits, Bytes<'_, TransparentBits>, Single>,
    plan: &Plan,
) -> Result<(Recorded, T, usize), ResidualError> {
    let mut recording = Recording::new(plan)?;
    let (transcript, stream) = replay_stages_in(request, &mut recording)?;
    Ok((recording.finish()?, transcript, stream.position()))
}

/// The rows that fail at `pads`, with the intermediates those pads give.
fn false_rows(recorded: &Recorded, pads: &[F128]) -> usize {
    let block = intermediates(recorded, pads).unwrap();
    let relation = recorded.relation();
    let affine = relation.affine.iter().map(|row| row.evaluate(pads, &block));
    let products = (relation.products.iter()).map(|row| row.evaluate(pads, &block));
    let zero = F128::from_raw(0);
    affine
        .chain(products)
        .filter(|value| *value.as_ref().unwrap() != zero)
        .count()
}

/// Whether every residual equation of `opening` holds at `private`.
fn holds(opening: &Opening, private: &[F128]) -> bool {
    let zero = F128::from_raw(0);
    (opening.equations.iter()).all(|(_, row)| row.evaluate(private, &[]).unwrap() == zero)
}

/// The sponge lanes and absorb cursor of `transcript`.
fn sponge<T: PreparedTranscript>(transcript: &T) -> ([u64; 25], usize) {
    let pow = transcript.prepare_pow().unwrap();
    (*pow.lanes(), pow.nonce_word_index())
}

/// Logs each send with its fields and what `sink` returns for them, passes
/// every skip and absorb on to `sink`, and keeps the sponge state after the
/// sink concludes.
struct Log<S>(
    S,
    Vec<(Event, Vec<F128>, Vec<F128>)>,
    Option<([u64; 25], usize)>,
);

impl<S: Sends<F128>> Sends<F128> for Log<S> {
    fn send<'f>(&mut self, event: &EventId<'_>, fields: &'f [F128]) -> Cow<'f, [F128]> {
        let sent = self.0.send(event, fields);
        self.1.push((event.into(), fields.to_vec(), sent.to_vec()));
        sent
    }
    fn absorb(&mut self, event: &EventId<'_>) {
        self.0.absorb(event);
    }
    fn skip(&mut self, event: &EventId<'_>) {
        self.0.skip(event);
    }
}

impl<S: StageSink> StageSink for Log<S> {
    fn conclude<T: PreparedTranscript>(
        &mut self,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), BinaryJoltProverError> {
        self.0.conclude(transcript, wire)?;
        self.2 = Some(sponge(transcript));
        Ok(())
    }
}

/// Proves `witness` clear and hiding, checks the hiding proof against the
/// clear one, and returns the first auxiliary pad index and the residual's
/// difficulties at `ρ` and `τ`.
fn hiding_proof_matches_clear(
    fixture: Fixture<'_>,
    witness: &BinaryJoltWitness,
) -> (usize, [Option<GrindBits>; 2]) {
    let (preprocessing, statement) = fixture;
    let backend = BinaryJoltBackend::optimized();
    let mut clear = Log(ClearSends, Vec::new(), None);
    let (proof, mut clear_items) = capture(|| prove_through(fixture, witness, &mut clear));
    let clear_items = clear_items.pop().unwrap();
    let clear_proof = prover::prove(preprocessing, statement, witness, &backend).unwrap();
    assert_eq!(proof, clear_proof);
    let (replayed, at) = replay(fixture, &proof, &mut ClearDomain);
    let plan = shape_plan(fixture, &proof).unwrap();
    let (rows, recorded, _) = record(fixture, &plan, &proof);
    assert_eq!(recorded.events(), replayed.events());
    let layout = plan.layout().unwrap();
    let zeros = vec![F128::from_raw(0); layout.num_pads];
    assert_eq!(false_rows(&rows, &zeros), 0);

    let streams = Streams::new(Seed::new([7; 32]), DescriptorDigest([0; 32]));
    let mut session = streams.session(Role::Single, 0).unwrap();
    let pads = pads(&plan, &mut session).unwrap();
    let cells = cells(&plan, &session).unwrap();
    let recorder = |bytes: &[u8]| -> Result<Recorded, RecordError> {
        let stages = record_stages::<BinaryJoltVerifierTranscript<'_>>;
        Ok(stages(request(fixture, bytes), &plan)?.0)
    };
    let sink = Hiding::new(recorder, &plan, (&pads, &cells));
    let mut hiding = Log(sink, Vec::new(), None);
    let (hidden, mut hidden_items) = capture(|| prove_through(fixture, witness, &mut hiding));
    let mut hidden_items = hidden_items.pop().unwrap();
    let Log(sink, padded, state) = hiding;
    let claims = sink.finish().unwrap().unwrap();
    let events = |log: &[(Event, _, _)]| log.iter().map(|(e, ..)| e.clone()).collect::<Vec<_>>();
    assert_eq!(events(&padded), events(&clear.1));
    let zero = F128::from_raw(0);
    assert!(pads[..layout.auxiliary.start]
        .iter()
        .all(|pad| *pad != zero));
    let mut base = 0;
    for (_, input, output) in &padded {
        assert_eq!(input.len(), output.len());
        for (j, (input, output)) in input.iter().zip(output).enumerate() {
            assert_eq!(*output, *input + pads[base + j]);
        }
        base += input.len();
    }
    assert_eq!(base, layout.auxiliary.start);

    // The clear row caps a proof at the clear length, which the residual
    // segment overruns, so the replays read the stages through a view of that
    // length and the verifier reads the residual from the bytes after them.
    let admitted = &hidden[..proof.len()];
    let mut recount = Counting::default();
    let _ = replay(fixture, admitted, &mut recount);
    assert_eq!(recount.finish().unwrap(), plan);
    let (rows, stages, stage_end) = record(fixture, &plan, admitted);
    assert_eq!(stage_end, at);
    assert_eq!(false_rows(&rows, &pads), 0);
    let mut changed = pads.clone();
    changed[0] += F128::from_raw(1);
    assert!(false_rows(&rows, &changed) > 0);

    let shape = plan.shape();
    let grinds = Grinds::of(shape).unwrap();
    let end = at + ResidualProof::len(shape, &grinds);
    let verify = |bytes: &[u8], mut transcript: RecordedTranscript| {
        let residual = ResidualProof::read(&bytes[at..end], at, &rows, &grinds)?;
        let opening = residual::verify(&rows, &residual, &grinds, &mut transcript)?;
        Ok::<_, ResidualError>((opening, transcript))
    };
    let (opening, verifier) = verify(&hidden, stages).unwrap();
    assert_eq!(opening, claims);
    assert_eq!(Some(sponge(&verifier)), state);
    let private = [&pads[..], &cells].concat();
    assert!(holds(&opening, &private));

    // The hiding proof keeps the clear layout and the clear trace rows, its
    // stage field spans hold exactly the logged sends, and it adds the
    // residual segment where the stages end. Its fields differ from the clear
    // proof's from the first padded send on, since the challenges differ.
    let segment = end - at;
    let residual = (hidden_items.iter()).position(|item| item.label == "binary-residual");
    let residual = hidden_items.remove(residual.unwrap());
    assert_eq!(residual.range, at..end);
    let hidden_layout = hidden_items.iter().map(|item| {
        let shift = if item.range.start >= at { segment } else { 0 };
        (item.label, item.range.start - shift..item.range.end - shift)
    });
    let clear_layout = clear_items
        .iter()
        .map(|item| (item.label, item.range.clone()));
    assert!(hidden_layout.eq(clear_layout));
    let trace = |items: &[Item], bytes: &[u8]| {
        let rows = items.iter().filter(|item| item.label == "trace.rows");
        rows.map(|item| bytes[item.range.clone()].to_vec())
            .collect::<Vec<_>>()
    };
    let rows_written = trace(&hidden_items, &hidden);
    assert_ne!(rows_written, Vec::<Vec<u8>>::new());
    assert_eq!(rows_written, trace(&clear_items, &proof));
    let stage_fields = (hidden_items.iter())
        .filter(|item| item.range.end <= at && FIELD_KINDS.contains(&item.kind))
        .flat_map(|item| &hidden[item.range.clone()]);
    let logged = padded.iter().flat_map(|(_, _, output)| output);
    assert!(stage_fields
        .copied()
        .eq(logged.flat_map(|x| x.to_raw().to_le_bytes())));

    let sites = [Site::Rho, Site::Tau, Site::Epsilon].into_iter();
    let before = sites
        .filter(|&site| grinds.at(site, shape).is_some())
        .count();
    let mut tampered = hidden.clone();
    tampered[at + 16 * rows.definitions().len() + 8 * before + 16 * (1 + DEGREE)] ^= 1;
    let rejected = verify(&tampered, record(fixture, &plan, admitted).1);
    assert!(matches!(
        rejected,
        Err(ResidualError::Grind(Site::Round(0)))
    ));
    let bits = [Site::Rho, Site::Tau].map(|site| grinds.at(site, shape));
    (layout.auxiliary.start, bits)
}

// keep: (c) on public and committed RV64I the clear sink keeps the clear
// bytes, and the shape replay plans the pads that the recorder adds: the
// hiding proof sends the same events, each field plus the next nonzero pad,
// replays to the same plan and records rows that hold at its pads and fail
// once a pad changes. Its own residual leaves the prover and the verifier at
// one sponge state with the same claims, which hold at the pads and cells,
// its bytes differ from the clear proof in the padded fields and the
// residual segment, whose length the plan's shape alone gives, and a changed
// round nonce is rejected. The first proof's 3 affine rows and 22 products
// give `ρ` 1 bit and `τ` 3, which a swap of the two counts would change.
#[test]
fn hiding_stage_proofs_carry_their_residual() {
    let words = vec![asm::addi(5, 0, 1), asm::jolt_success()];
    let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
        Program::ShiftXor,
        1,
        words,
        0,
        ProgramMode::Public,
        Default::default(),
    );
    let (auxiliary, bits) = hiding_proof_matches_clear((&preprocessing, &statement), &witness);
    assert_eq!(
        (auxiliary, bits),
        (381, [GrindBits::new(1), GrindBits::new(3)])
    );
    let (statement, preprocessing, witness) = program_fixture(Program::ByteCopy, 7);
    let _ = hiding_proof_matches_clear((&preprocessing, &statement), &witness);
}

// keep: (c) the plan of a public RV64I shape is the plan of each of its proofs:
// programs of five and eight instructions, in one bytecode exponent and proved
// at one trace exponent, end at different PCs after different cycle counts and
// replay to the plan of the shape both headers declare.
#[test]
fn shape_plans_the_proofs_of_its_programs() {
    let backend = BinaryJoltBackend::optimized();
    let plans = [4, 7].map(|n| {
        let words = [vec![asm::addi(5, 0, 1); n], vec![asm::jolt_success()]].concat();
        let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
            Program::ShiftXor,
            3,
            words,
            0,
            ProgramMode::Public,
            Default::default(),
        );
        let proof = prover::prove(&preprocessing, &statement, &witness, &backend).unwrap();
        let fixture = (&preprocessing, &statement);
        let mut counting = Counting::default();
        let (counted, _) = replay(fixture, &proof, &mut counting);
        assert_eq!(
            counted.events(),
            replay(fixture, &proof, &mut ClearDomain).0.events()
        );
        let replayed = counting.finish().unwrap();
        assert_eq!(replayed, shape_plan(fixture, &proof).unwrap());
        replayed
    });
    assert_eq!(plans[0], plans[1]);
}

// keep: (c) a native Keccak proof (RV64I with Xkeccak, one Keccak call) is
// planned over the value domain through its wrapper, GKR, routing and Keccak
// links and the reduction stage's join of the Keccak and Xbigint claims, to
// the end of the stages.
#[test]
fn native_keccak_plan_runs_through_the_stages() {
    let config = Configuration::RV64I.with(Addon::Xkeccak);
    let row = bigint_fixture::descriptor_with_configuration(config).encode();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row).unwrap();
    let keccak = bigint_fixture::trace_configured_calls(6, &[Call::Keccak], config, &admission);
    let fixture = (&keccak.preprocessing, &keccak.statement);
    let backend = BinaryJoltBackend::optimized();
    let proof = prover::prove(fixture.0, fixture.1, &keccak.witness, &backend).unwrap();
    let plan = shape_plan(fixture, &proof);
    assert!(plan.is_ok(), "{plan:?}");
}

/// `zk`'s program under the ZK fixture row of `suite`.
fn under_suite(
    zk: &ProverPreprocessing<ZkDriver>,
    suite: HashSuite,
) -> ProverPreprocessing<ZkDriver> {
    let mut fields = zk.verifier().admission().selected_row().fields().clone();
    fields.hash_suite = suite.id();
    let row = RegistrationDescriptor::from_fields_unchecked(fields).encode();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row).unwrap();
    let config = MachineConfig::default();
    let (bytecode, image) = (zk.bytecode().clone(), zk.image());
    ProverPreprocessing::admitted(bytecode, image, config, (), &admission, RAM_START_ADDRESS)
        .unwrap()
}

// keep: (e) a kind-8 public proof under each hash suite lays out the clear
// stage items with the ZK-only items in place and verifies; the verifier
// refuses each tampered root, answer, nonce, opening byte, length and frame at
// its first check. In every public configuration outside BitZ, a second seed
// changes the bytes, a second trace of the same shape keeps the layout, and
// both verify. A committed program with a 3-variable static table is refused.
// One with 6 variables round-trips its key, registers its lookup read before
// the stall exit, verifies and is refused against another key's static table.
// Guests with Zbc or Xgf128 reserve their classes, run the binary record
// stages and verify with equal offsets across two traces; a Zbc class of five
// live records under capacity 8 is refused with a typed error. The Zicclsm
// guest with five one-record load classes and four-record load and store
// classes verifies with one records host, its hand-computed Classes columns
// and offsets equal across two traces; with three of four crossing loads its
// prover refuses with a typed error.
#[test]
fn kind_8_proof_verifies_and_refuses_tampered_openings() {
    let backend = BinaryJoltBackend::optimized();
    let words = vec![asm::addi(5, 0, 1), asm::jolt_success()];
    let (statement, clear, witness, _) = program_words_fixture_with_facts(
        Program::ShiftXor,
        1,
        words.clone(),
        0,
        ProgramMode::Public,
        Default::default(),
    );
    let (proof, mut items) = capture(|| prover::prove(&clear, &statement, &witness, &backend));
    let proof = proof.unwrap();
    let (_, at) = replay((&clear, &statement), &proof, &mut ClearDomain);
    let config = Default::default();
    let fixture = program_words_fixture_with_facts::<ZkDriver>;
    let (_, zk, witness, _) = fixture(Program::ShiftXor, 1, words, 0, ProgramMode::Public, config);
    let layout = |items: Vec<Item>, after: &str, end: usize| {
        assert!(items.iter().any(|item| item.label == after));
        let items = items.into_iter().skip_while(|item| item.label != after);
        let stages = items.skip(1).take_while(|item| item.range.end <= end);
        stages
            .map(|item| (item.label, item.range.len()))
            .collect::<Vec<_>>()
    };
    let clear_stages = layout(items.pop().unwrap(), "trace.commitment", at);
    assert_ne!(clear_stages.len(), 0);
    for suite in HashSuite::ALL {
        let zk = under_suite(&zk, suite);
        let seed = Seed::new([7; 32]);
        let prove = || binary_jolt_zk_prover::prove(&zk, &statement, &witness, &backend, seed);
        let (hidden, mut hidden_items) = capture(prove);
        let hidden = hidden.unwrap();
        let verifier = zk.verifier();
        let digest = verifier.admission().selected_row().digest();
        let context = Context::new(verifier, &digest, &statement, AdvicePolicy::Forbid, 0).unwrap();
        let hidden_items = hidden_items.pop().unwrap();
        let residual = hidden_items
            .iter()
            .find(|item| item.label == "binary-residual");
        let residual = residual.unwrap().range.start;
        let opening = hidden_items.iter().find(|item| item.label == "opening");
        let opening = opening.unwrap().range.start;
        let mut stages = layout(hidden_items, "proof.front", residual);
        let hidden_only = ["endpoint", "memory.lookup", "memory.stall"];
        let only = stages.iter().enumerate();
        let only = only.filter(|(_, (label, _))| hidden_only.contains(label));
        let only = only
            .map(|(i, &(label, len))| (i, label, len))
            .collect::<Vec<_>>();
        assert_eq!(only, HIDDEN_ONLY);
        stages.retain(|(label, _)| !hidden_only.contains(label));
        assert_eq!(stages, clear_stages);
        let refusal = |bytes: &[u8]| verify(bytes, &context, verifier).unwrap_err();
        let unwire = |error: EntryError| match error {
            EntryError::Verifier(BinaryJoltVerifierError::Wire { at, error }) => (at, error),
            error => panic!("{error:?}"),
        };
        let wire = |bytes: &[u8]| unwire(refusal(bytes));
        verify(&hidden, &context, verifier).unwrap();
        let header = binary_jolt_zk_verifier::inspect(&hidden, &context).unwrap();
        let body = header.body_offset;
        let shape = (header.log_T, header.log_K_ram);
        let front = Front::new(verifier, &statement, shape, header.reservations.clone()).unwrap();
        let sites = front.schedule().finalizer_sites().unwrap();
        let bits = [sites.cells, sites.bits, sites.joint, sites.delta];
        let bits = bits.map(|site| site.map_or(0, GrindBits::get));
        assert_eq!((header.log_T.get(), bits), (1, [5, 3, 0, 1]));
        let nonces = |sites: &[Option<GrindBits>]| 8 * sites.iter().flatten().count();
        let u = opening + nonces(&[sites.cells, sites.bits, sites.joint]);
        let a = u + (PACKING_FIELDS - 1) * 16 + nonces(&[sites.delta]);
        let flipped = |at: usize, bit: usize| {
            let mut flipped = hidden.clone();
            flipped[at] ^= 1 << bit;
            refusal(&flipped)
        };
        let _ = flipped(body + 2, 0);
        let positive = (opening..u).step_by(8).chain(sites.delta.map(|_| a - 8));
        for at in positive {
            let _ = flipped(at, 0);
        }
        let traced = (0..128).find(|&b| trace(F128::from_raw(1 << b)) == F128::from_raw(1));
        let traced = traced.unwrap();
        let untraced = flipped(u + 16 + traced / 8, traced % 8);
        assert!(matches!(
            untraced,
            EntryError::Opening(OpeningError::Trace(1))
        ));
        let _ = flipped(a + 16 + 40, 0);
        let second = body + 2 + 32 + 16;
        assert_eq!(
            wire(&hidden[..=second]),
            (second, ProofDecodeError::Truncated)
        );
        let cut = wire(&hidden[..opening - 1]);
        assert_eq!(cut, (opening - 48, ProofDecodeError::Truncated));
        let cut = wire(&hidden[..opening + 5]);
        assert_eq!(cut, (opening, ProofDecodeError::Truncated));
        let bridge = (a + 16, ProofDecodeError::Truncated);
        assert_eq!(wire(&hidden[..a + 16]), bridge);
        let trailing = [&hidden[..], &[0]].concat();
        let end = (hidden.len(), ProofDecodeError::TrailingBytes);
        assert_eq!(wire(&trailing), end);
        let mut long = hidden[..body].to_vec();
        long.resize(16 << 20, 0);
        assert_eq!(wire(&long), (0, ProofDecodeError::Length));
        let ceiling = front.ceiling(body).unwrap() as usize;
        assert!(hidden.len() <= ceiling && ceiling < long.len());
        let plan = front.plan().unwrap();
        let recorded = front.rows(&plan, &long, &context).unwrap_err();
        assert_eq!(unwire(recorded), (0, ProofDecodeError::Length));
        let mut wider = hidden.clone();
        wider[41] = 2;
        let shape = EntryError::from(DomainError::Context("shape"));
        let refused = front.rows(&plan, &wider, &context).unwrap_err();
        assert_eq!(format!("{refused:?}"), format!("{shape:?}"));
        let t = u32::from(header.log_T.get());
        let span = t as usize;
        let at = front.coordinates(0).unwrap();
        let zero = F128::from_raw(0);
        let (points, column) = (vec![zero; span + 1], [zero; 8]);
        let read = |len: usize| TraceRead::Columns {
            row_point: points[..len].to_vec(),
            column_point: column.to_vec(),
        };
        let list = |equations: [_; 6], len| Opening {
            obligations: (plan.obligations().iter())
                .map(|id| (id.clone(), AffineRow::constant(zero), read(len)))
                .collect(),
            equations: equations.map(|e| (e, AffineRow::constant(zero))),
        };
        let mut swapped = Equation::SUFFIX;
        swapped.swap(0, 1);
        let (_, session) = session(&hidden, &context).unwrap();
        let mut transcript = BinaryJoltTranscript::from_session(&session);
        let mut submit = |opening, at| {
            let grind = |t: &BinaryJoltTranscript, bits: GrindBits| {
                Ok::<_, OpeningError>(t.prepare_pow().unwrap().search(bits.get().into()).unwrap())
            };
            let planned = plan.obligations();
            opening::submit(opening, planned, at, &mut transcript, grind)
        };
        let swapped = submit(list(swapped, span), at).err();
        assert!(matches!(swapped, Some(OpeningError::Order)));
        let off = submit(list(Equation::SUFFIX, span + 1), at).err();
        assert!(matches!(off, Some(OpeningError::Row(n)) if n == span + 1));
        // Without advice the native weights stop at the trace prefix, before any statics.
        let joint = submit(list(Equation::SUFFIX, span), at.with_statics(32)).unwrap();
        assert_eq!(joint.native_len(), at.prefix());
    }
    let public = ProgramMode::Public;
    for configuration in Configuration::ALL {
        if configuration.m() || configuration.xbigint() {
            continue;
        }
        let verified = |zk: &ProverPreprocessing<ZkDriver>,
                        statement: &Statement,
                        witness: &BinaryJoltWitness,
                        seed| {
            let seed = Seed::new([seed; 32]);
            let run = || binary_jolt_zk_prover::prove(zk, statement, witness, &backend, seed);
            let (proof, mut items) = capture(run);
            let (proof, verifier) = (proof.unwrap(), zk.verifier());
            let digest = verifier.admission().selected_row().digest();
            let context = Context::new(verifier, &digest, statement, AdvicePolicy::Forbid, 0);
            verify(&proof, &context.unwrap(), verifier).unwrap();
            let items = items.pop().unwrap().into_iter();
            let layout = items.map(|item| (item.label, item.range.start));
            (proof, layout.collect::<Vec<_>>())
        };
        let prove = |immediate, seed| {
            let words = vec![asm::addi(5, 0, immediate), asm::jolt_success()];
            let (statement, zk, witness, _) =
                fixture(Program::ShiftXor, 1, words, 0, public, configuration);
            verified(&zk, &statement, &witness, seed)
        };
        let (proof, layout) = prove(1, 7);
        assert_ne!(prove(1, 8).0, proof);
        assert_eq!(prove(2, 7).1, layout);
        let committed = |immediate, n| {
            let words = [
                vec![asm::addi(5, 0, immediate); n],
                vec![asm::jolt_success()],
            ];
            let mode = ProgramMode::Committed;
            fixture(Program::ShiftXor, 4, words.concat(), 0, mode, configuration)
        };
        let seed = || Seed::new([7; 32]);
        let (statement, zk, witness, _) = committed(1, 1);
        let narrow = binary_jolt_zk_prover::prove(&zk, &statement, &witness, &backend, seed());
        let width = |e: &_| matches!(e, EntryError::Opening(OpeningError::StaticWidth(3)));
        assert!(
            matches!(&narrow, Err(BodyError::Entry(e)) if width(e)),
            "{narrow:?}"
        );
        let ((statement, zk, witness, _), (_, other, _, _)) = (committed(1, 15), committed(2, 15));
        let proof = binary_jolt_zk_prover::prove(&zk, &statement, &witness, &backend, seed());
        let (proof, verifier) = (proof.unwrap(), zk.verifier());
        let (admission, key) = (verifier.admission(), verifier.key().unwrap());
        assert_eq!(key.metadata().geometry.packed_variables(), 6);
        let digest = admission.selected_row().digest();
        let read =
            ProgramKey::<ZkBits>::from_bytes_descriptor(&(), digest, &key.to_bytes(), admission);
        assert_eq!(read.unwrap().to_bytes(), key.to_bytes());
        let slot = [&[0, 0xff, StaticSlot::SET][..], &key.static_key().root].concat();
        assert!(key.to_bytes().windows(35).any(|w| w == slot));
        let context = Context::new(verifier, &digest, &statement, AdvicePolicy::Forbid, 0).unwrap();
        verify(&proof, &context, verifier).unwrap();
        let header = binary_jolt_zk_verifier::inspect(&proof, &context).unwrap();
        let shape = (header.log_T, header.log_K_ram);
        let front = Front::new(verifier, &statement, shape, header.reservations.clone()).unwrap();
        let plan = front.plan().unwrap();
        let stages: Vec<_> = plan
            .obligations()
            .iter()
            .map(|id| &*id.producer().stage)
            .collect();
        assert!(
            stages
                .windows(2)
                .any(|w| w == ["memory.lookup", "memory.stall"]),
            "{stages:?}"
        );
        let statics = other.verifier().key().map(|key| key.static_state());
        let refused = front.finish_with(&plan, (&proof, &context, header), statics);
        let opening = matches!(
            refused,
            Err(EntryError::Verifier(BinaryJoltVerifierError::Opening(_)))
        );
        assert!(opening, "{refused:?}");
        if configuration.zbc() || configuration.xgf128() || configuration.zicclsm() {
            let admission = Admission::fixture::<ZkBits>(configuration, public);
            let guest = |stored, pairs, mode| {
                let mut words = binary_fixture::guest_words(configuration);
                words[2] = asm::addi(2, 0, stored);
                if let Some(at) = words.iter().position(|w| *w == asm::addi(19, 0, 7)) {
                    words[at] = asm::addi(19, 0, stored);
                    let mut crossings = [asm::sd(18, 19, 7), asm::ld(19, 18, 7)].repeat(pairs);
                    crossings.push(asm::lw(20, 18, 6));
                    crossings.extend((1..5).map(|offset| asm::ld(20, 18, offset)));
                    let _ = words.splice(at + 3..at + 3, crossings);
                }
                if mode == ProgramMode::Committed {
                    let end = words.len() - 1;
                    let _ = words.splice(end..end, [asm::addi(0, 0, 0); 8]);
                }
                let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
                let prepare = binary_fixture::prepare_elf_with_scheme::<ZkDriver>;
                let admission = Admission::fixture::<ZkBits>(configuration, mode);
                prepare(&elf, configuration, mode, &[], (), &admission)
            };
            let (seven, nine) = (guest(7, 3, public), guest(9, 3, public));
            let (zk, statement, witness) = (&seven.preprocessing, &seven.statement, &seven.witness);
            let (_, layout) = verified(zk, statement, witness, 7);
            let other = verified(&nine.preprocessing, &nine.statement, &nine.witness, 7);
            assert_eq!(other.1, layout);
            if configuration.zbc() || configuration.xgf128() {
                assert!(layout.iter().any(|(label, _)| *label == "binary.records"));
                let committed = guest(7, 3, ProgramMode::Committed);
                let (zk, statement) = (&committed.preprocessing, &committed.statement);
                let _ = verified(zk, statement, &committed.witness, 7);
            }
            if configuration == Configuration::RV64I.with(Addon::Zbc) {
                let mut words = binary_fixture::guest_words(configuration);
                let _ = words.splice(8..8, [words[8]; 4]);
                let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
                let prepare = binary_fixture::prepare_elf_with_scheme::<ZkDriver>;
                let five = prepare(&elf, configuration, public, &[], (), &admission);
                let (zk, statement, seed) =
                    (&five.preprocessing, &five.statement, Seed::new([7; 32]));
                let refused =
                    binary_jolt_zk_prover::prove(zk, statement, &five.witness, &backend, seed);
                let dead = matches!(
                    refused.err(),
                    Some(BodyError::DeadRecords {
                        class: 3,
                        live: 5,
                        capacity: 8
                    })
                );
                assert!(dead);
            }
            if !(configuration.zbc() || configuration.xgf128()) {
                // At log_T 5 the host grinds, then sends log₂ 64 rounds of three fields
                // with their nonces and the exit of 2 + 3·5 fields.
                let at = layout
                    .iter()
                    .position(|(label, _)| *label == "memory.records");
                let sizes = layout[at.unwrap()..].windows(2);
                let sizes = sizes.take_while(|w| w[0].0 == "memory.records");
                let sizes = sizes.map(|w| w[1].1 - w[0].1).collect::<Vec<_>>();
                assert_eq!(sizes, [&[8][..], &[48, 8].repeat(6), &[16 * 17]].concat());
                let (checked, _) = WitnessAdmission::new(zk, statement, witness).unwrap();
                let code = (witness.layout(), witness.bytecode().as_ref());
                let records = prover::crossing_records(&checked, code, witness.bits()).unwrap();
                let classes = records.classes.iter().map(|c| (c.ty().id(), c.capacity()));
                let expected = [
                    (35, 1),
                    (40, 1),
                    (41, 1),
                    (42, 1),
                    (43, 1),
                    (46, 4),
                    (67, 4),
                ];
                assert!(classes.eq(expected));
                let cycles = [18, 19, 20, 21, 22, 11, 13, 15, 17, 10, 12, 14, 16];
                assert_eq!(records.cycles, cycles);
                // The activity, then for h = 1..=5 whether each cycle mod 2^h is below the
                // next one's, across classes too, the last record against zero.
                let columns = records.block.chunks(64).map(|column| {
                    let bits = column.iter().map(|&bit| char::from(b'0' + u8::from(bit)));
                    bits.collect::<String>()
                });
                let expected = [
                    "1111111111111",
                    "1010100000000",
                    "1011101010100",
                    "1111011011100",
                    "1111111011100",
                    "1111011101110",
                ];
                assert!(columns.eq(expected.map(|column| format!("{column:0<64}"))));
                // With two pairs each 4-record class holds 3 live records and one neutral.
                let three = guest(7, 2, public);
                let (zk, statement, witness) =
                    (&three.preprocessing, &three.statement, &three.witness);
                let _ = verified(zk, statement, witness, 7);
                let (checked, _) = WitnessAdmission::new(zk, statement, witness).unwrap();
                let code = (witness.layout(), witness.bytecode().as_ref());
                let records = prover::crossing_records(&checked, code, witness.bits()).unwrap();
                let activity = records.block.iter().take(14);
                let activity = activity.map(|&bit| char::from(b'0' + u8::from(bit)));
                assert_eq!(activity.collect::<String>(), "11111111011100");
            }
        }
    }
}

// keep: (e) three calls of one Xbigint flavour under capacity 4 join the records host with a
// neutral rank at cycle 0: the verifier's cells decode each rank's pointer from the trace, every
// rank passes the host's check, and a gap in the activity fails it.
#[test]
fn records_host_checks_an_xbigint_class_with_a_dead_rank() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xbigint);
    let calls = (3..6).map(|left| Call::MulMod(0, [left, 0, 0, 0], [5, 0, 0, 0]));
    let admission = Admission::fixture::<ZkBits>(configuration, ProgramMode::Public);
    let (calls, m) = (calls.collect::<Vec<_>>(), MBlock::Run(&[]));
    let guest =
        bigint_fixture::trace_calls_impl::<ZkDriver>(8, &calls, configuration, m, None, &admission);
    let (zk, statement, witness) = (&guest.preprocessing, &guest.statement, &guest.witness);
    let (checked, _) = WitnessAdmission::new(zk, statement, witness).unwrap();
    let code = (witness.layout(), witness.bytecode().as_ref());
    let records = prover::crossing_records(&checked, code, witness.bits()).unwrap();
    let classes = records.classes.iter().map(|c| (c.ty().id(), c.capacity()));
    assert!(classes.eq([(19, 4)]));
    let cycles = &records.cycles;
    assert!(cycles.len() == 4 && cycles[0] > 0 && cycles[..3].is_sorted() && cycles[3] == 0);
    let cells = checked.families().pointer_cells(&records.classes).unwrap();
    let bits = prover::family_commitment(zk, statement, witness)
        .unwrap()
        .1
        .unwrap()
        .1;
    for (rank, &cycle) in (0..).zip(cycles) {
        let mut pointer = 0;
        let read = |(column, row): (usize, u64)| bits[row as usize][column / 64] >> (column % 64);
        cells
            .indicators(rank, |mask, cell| pointer ^= mask * (read(cell) & 1))
            .unwrap();
        assert_eq!(pointer, cycle);
    }
    let t = checked.log_T();
    let allowance = records.block.len() / (1 + t);
    let coefficients: Vec<_> = (0..3 + 3 * t as u128)
        .map(|k| F128::from_raw(3 + 2 * k))
        .collect();
    let field = |on: bool| F128::from_raw(u128::from(on));
    let holds = |block: &[bool]| {
        (0..allowance).all(|j| {
            let a = |i: usize| field(block.get(i) == Some(&true));
            let x = |i: usize, h| field(cycles.get(i).is_some_and(|c| c >> h & 1 == 1));
            let lanes = [a(j), if j + 1 < 4 { a(j + 1) } else { field(false) }].into_iter();
            let lanes = lanes
                .chain((0..t).map(|h| x(j, h)))
                .chain((0..t).map(|h| x(j + 1, h)));
            let lanes: Vec<_> = lanes.chain((1..=t).map(|h| a(h * allowance + j))).collect();
            records::check(
                &mut ClearDomain,
                (field(true), t),
                &coefficients,
                &lanes,
                &field(false),
            )
            .is_ok()
        })
    };
    assert!(holds(&records.block));
    let mut gap = records.block.clone();
    gap[1] = false;
    assert!(!holds(&gap));
}

// keep: (a) a kind-8 proof of one MUL, with and without Xbigint, runs the BitZ
// front under the row's ZK schedule and work cap with its pads and registers its
// pad-bit claims on `J_bits`. Under M the masked integer prover writes the whole
// proof, which the verifier refuses at the auxiliary opening that the hiding
// auxiliary commitment will open; the prover refuses Xbigint.
#[test]
fn kind_8_mul_runs_the_bitz_front_with_pads() {
    let m = Configuration::RV64I.with(Addon::M);
    for configuration in [m, m.with(Addon::Xbigint)] {
        // MUL x10, x6, x7.
        let words = vec![0x0273_0533, asm::jolt_success()];
        let fixture = program_words_fixture_with_facts::<ZkDriver>;
        let public = ProgramMode::Public;
        let (statement, zk, witness, _) =
            fixture(Program::ShiftXor, 1, words, 0, public, configuration);
        let backend = BinaryJoltBackend::optimized();
        let seed = Seed::new([7; 32]);
        let proved = binary_jolt_zk_prover::prove(&zk, &statement, &witness, &backend, seed);
        if configuration.xbigint() {
            let unsupported =
                BinaryJoltVerifierError::Descriptor(DomainError::Context("configuration"));
            let refused = BodyError::Prover(BinaryJoltProverError::Verifier(unsupported));
            assert_eq!(
                format!("{proved:?}"),
                format!("{:?}", Err::<(), _>(refused))
            );
            continue;
        }
        let (proof, verifier) = (proved.unwrap(), zk.verifier());
        let digest = verifier.admission().selected_row().digest();
        let context = Context::new(verifier, &digest, &statement, AdvicePolicy::Forbid, 0).unwrap();
        let header = binary_jolt_zk_verifier::inspect(&proof, &context).unwrap();
        let shape = (header.log_T, header.log_K_ram);
        let front = Front::new(verifier, &statement, shape, header.reservations.clone()).unwrap();
        assert_eq!(front.plan().unwrap().obligations().len(), 6);
        let refused = verify(&proof, &context, verifier);
        let hidden = |e: &_| {
            let check = "auxiliary opening";
            matches!(e, BinaryJoltVerifierError::HiddenValue { check: c } if *c == check)
        };
        assert!(
            matches!(&refused, Err(EntryError::Verifier(e)) if hidden(e)),
            "{refused:?}"
        );
    }
}

/// The absolute trace `x + x² + … + x^(2^127)`.
fn trace(x: F128) -> F128 {
    let squares = std::iter::successors(Some(x), |y| Some(*y * *y));
    squares.take(128).fold(F128::from_raw(0), |s, y| s + y)
}

/// The index, label and length of each stage item that only a kind-8 front
/// sends: its private endpoint vector of 66 fields, the lookup round and its
/// nonce, and the stall group's initial nonce, its round with its nonce and its
/// exit.
const HIDDEN_ONLY: [(usize, &str, usize); 7] = [
    (103, "endpoint", 1056),
    (365, "memory.lookup", 32),
    (366, "memory.lookup", 8),
    (367, "memory.stall", 8),
    (368, "memory.stall", 48),
    (369, "memory.stall", 8),
    (370, "memory.stall", 48),
];

/// A public verifier of a one-instruction program under `configuration` at
/// bytecode exponent `n_bc` and RAM exponent `ram`, with its statement.
fn public_front(
    configuration: Configuration,
    n_bc: usize,
    ram: usize,
) -> (VerifierPreprocessing<ZkBits>, Statement) {
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: 8 << 31,
        program_size: Some(8),
    })
    .unwrap();
    let lowest = memory_layout.get_lowest_address();
    let device = JoltDevice {
        memory_layout,
        ..JoltDevice::default()
    };
    let admission = Admission::fixture::<ZkBits>(configuration, ProgramMode::Public);
    let digest = admission.selected_row().digest();
    let profile = configuration.source_profile();
    let halt = decode_instruction(asm::jolt_success(), RAM_START_ADDRESS, false, &profile);
    let layout = Layout::new_with_configuration(n_bc, ram, lowest, configuration).unwrap();
    let bytecode = Bytecode::preprocess(&[halt.unwrap()], &layout).unwrap();
    let program = PublicProgram::new(&bytecode, vec![], RAM_START_ADDRESS).unwrap();
    let verifier = VerifierPreprocessing::public(program, (), &admission);
    let statement = Statement {
        continuation: None,
        device,
    };
    (verifier.with_descriptor(digest).unwrap(), statement)
}

/// Reservations of `loads` and `stores` crossing classes of the given capacities.
fn crossing(loads: &[u32], stores: &[u32]) -> Reservations {
    let load = loads
        .iter()
        .zip(0..)
        .map(|(&c, i)| (RecordType::StraddleLoad(i), c));
    let store = stores
        .iter()
        .zip(0..)
        .map(|(&c, i)| (RecordType::StraddleStore(i), c));
    let mut classes: Vec<_> = load.chain(store).collect();
    classes.sort_by_key(|(ty, _)| ty.id());
    Reservations::new(
        classes
            .into_iter()
            .map(|(ty, c)| Reservation::new(ty, c).unwrap()),
    )
    .unwrap()
}

// keep: (c) at both ends of the admitted trace range, the plan of a Zicclsm
// front without records has the closed form's pads, and at the Classes
// allowance the plans of every crossing class and of one load and one store
// class with the longest straddle table add at most the crossing
// pads, so the scheduled level-0 carry holds them with the shape, residual and
// bridge cells (two cycles hold too few records for these fronts at log_T 1).
// One record more than the allowance is refused. A public program's bytecode,
// encoded rows and halt table each hold `2^n` entries: this one-instruction
// front peaks at 2.6 GB at `n = 24`, so the admitted 28 would need about 41 GB.
#[test]
fn private_trace_carry_covers_the_front() {
    for (n_bc, ram) in [(24, 31), (2, Configuration::RV64I.min_log_ram())] {
        let zicclsm = Configuration::RV64I.with(Addon::Zicclsm);
        let (verifier, statement) = public_front(zicclsm, n_bc, ram);
        for t in [1, 16, 22, 28] {
            let shape = (TraceExponent::try_from(t).unwrap(), ram as u8);
            let front = |reservations| Front::new(&verifier, &statement, shape, reservations);
            let a = classes_allowance(t as u32).unwrap() as u32;
            let (loads, classes) = (RecordType::LOAD_CLASSES, RecordType::STRADDLE_CLASSES);
            let every = |first| {
                let ones = vec![1; loads - 1];
                crossing(&[vec![first], ones].concat(), &vec![1; classes - loads])
            };
            let over = front(every(a - classes as u32 + 2)).err().unwrap();
            let records = (a + 1).into();
            let allowance = a.into();
            assert!(
                matches!(over, EntryError::Classes { records: r, allowance: l } if (r, l) == (records, allowance))
            );
            let fronts = [
                every(a - classes as u32 + 1),
                crossing(&[a / 2 + 1], &[a / 2 - 1]),
            ];
            let none = front(Reservations::default()).unwrap();
            let pads = |front: &Front| front.plan().unwrap().layout().unwrap().num_pads;
            let base = pads(&none);
            assert_eq!(
                (t, n_bc, base),
                (t, n_bc, front_pads(t as u32, n_bc, ram).unwrap() as usize)
            );
            for reservations in fronts.into_iter().filter(|_| t > 1) {
                let pads = pads(&front(reservations).unwrap());
                let crossing = crossing_pads(t as u32).unwrap() as usize;
                assert!(
                    pads - base <= crossing,
                    "t = {t}, n = {n_bc}: {pads} − {base} > {crossing}"
                );
            }
        }
    }
}

// keep: (c) the binary rows' carry holds binary fronts beyond the slack of the rows
// without binary pads: the committed one-sheet front at (log_T, n_bc,
// log_image_words, log_K_ram) = (16, 20, 16, 31) with 2^(t−3) records per Xgf128
// class, 2^(t−5) per Zbc class, 2,048 crossing loads and 1,024 stores needs 3,540
// cells, 4 more than the committed carry without them, and the same reservations
// on a public program at n_bc = 20 need 2,989, 24 more than the public carry. Both
// plan, and so does the public n_bc = 2 front with those binary classes and one
// crossing load and store about half the allowance each at log_T 16, 22 and 28.
// binary_pads bounds the pad growth of the review's three layouts, whose placement
// raises the read-address chunks, and Zbc or Xgf128 alone opens the binary row.
#[test]
fn binary_fronts_fit_the_binary_carry() {
    fn front(
        (verifier, statement): &(VerifierPreprocessing<ZkBits>, Statement),
        (t, ram): (u32, u8),
        mut classes: Vec<(RecordType, u32)>,
    ) -> Result<Front<'_>, EntryError> {
        classes.sort_by_key(|(ty, _)| ty.id());
        let classes = classes.into_iter().map(|(ty, c)| Reservation::new(ty, c));
        let reservations = Reservations::new(classes.map(Result::unwrap)).unwrap();
        let shape = (TraceExponent::try_from(u64::from(t)).unwrap(), ram);
        Front::new(verifier, statement, shape, reservations)
    }
    let binary = |gf: &[u32], zbc: &[u32]| {
        let gf = gf
            .iter()
            .zip(0..)
            .map(|(&c, i)| (RecordType::GfMultiply(i), c));
        let zbc = zbc
            .iter()
            .zip(0..)
            .map(|(&c, i)| (RecordType::CarrylessMultiply(i), c));
        gf.chain(zbc).collect::<Vec<_>>()
    };
    let uniform = |[gf, zbc, load, store]: [u32; 4]| {
        let mut classes = binary(&[gf; 3], &[zbc; 3]);
        classes.extend([
            (RecordType::StraddleLoad(0), load),
            (RecordType::StraddleStore(0), store),
        ]);
        classes
    };
    let zicclsm = Configuration::RV64I.with(Addon::Zicclsm);
    for (addon, opens) in [
        (None, false),
        (Some(Addon::Zbc), true),
        (Some(Addon::Xgf128), true),
    ] {
        let configuration = addon.map_or(zicclsm, |addon| zicclsm.with(addon));
        let program = public_front(configuration, 2, 31);
        let front = front(&program, (16, 31), Vec::new()).unwrap();
        let level = front.schedule().private_level(0).unwrap().unwrap();
        let carry = private_trace_carry(16, CarryMode::Public, opens).unwrap();
        assert_eq!(level.carry() as u64, carry, "{addon:?}");
    }
    let configuration = zicclsm.with(Addon::Zbc).with(Addon::Xgf128);
    let layouts = [
        (27, 16, 19, binary(&[1 << 26, 1 << 25], &[(1 << 25) - 1])),
        (28, 15, 24, binary(&[1 << 27, 1 << 26, 1 << 25], &[1 << 24])),
        (28, 2, 31, binary(&[1 << 24], &[1 << 24])),
    ];
    for (t, n_bc, ram, classes) in layouts {
        let program = public_front(configuration, n_bc, ram);
        let pads = |classes| {
            let plan = front(&program, (t, ram as u8), classes).and_then(|f| f.plan());
            plan.unwrap().layout().unwrap().num_pads as u64
        };
        let growth = pads(classes) - pads(Vec::new());
        let priced = binary_pads(t).unwrap();
        assert!(growth <= priced, "t = {t}, n = {n_bc}: {growth} > {priced}");
    }
    let public = public_front(configuration, 2, 31);
    for t in [16_u32, 22, 28] {
        let a = classes_allowance(t).unwrap() as u32;
        let full = uniform([1 << (t - 3), 1 << (t - 5), a / 2 + 1, a / 2 - 1]);
        let fits = front(&public, (t, 31), full).and_then(|f| f.plan()).err();
        assert!(fits.is_none(), "t = {t}: {fits:?}");
    }
    let (verifier, statement) = public;
    let admission = Admission::fixture::<ZkBits>(configuration, ProgramMode::Committed);
    let mut metadata = verifier.program().metadata().clone();
    metadata.geometry = StaticGeometry::new(20, 16).unwrap();
    let digest = admission.selected_row().digest();
    let slot = StaticSlot {
        convention: None,
        root: [1; 32],
    };
    let key = ProgramKey::new_descriptor(&(), digest, [0; 32], metadata, slot, &admission);
    let committed = VerifierPreprocessing::committed(key.unwrap(), (), &admission);
    let wide = public_front(configuration, 20, 31);
    let classes = uniform([8192, 2048, 2048, 1024]);
    for program in [&(committed, statement), &wide] {
        let plan = front(program, (16, 31), classes.clone())
            .and_then(|f| f.plan())
            .err();
        assert!(plan.is_none(), "{plan:?}");
    }
}

// keep: (a) a placement of two committed sheets proves and verifies: two Xgf128
// multiplies beside full crossing classes at (log_T, n_bc, log_K_ram) = (6, 6, 20)
// take a second sheet, which the private opening reads.
#[test]
fn kind_8_proves_a_second_sheet() {
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let configuration = configuration.with(Addon::Xgf128);
    let mut words = [vec![asm::auipc(18, 1024)], vec![asm::ld(19, 18, 7); 32]].concat();
    for (count, offset) in [(16, 1), (8, 2), (4, 3)] {
        words.extend(vec![asm::sd(18, 19, offset); count]);
    }
    words.extend([binary_fixture::binary_word(0xb, 0x60, 0, 8, 2, 4); 2]);
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let mode = ProgramMode::Public;
    let admission = Admission::fixture::<ZkBits>(configuration, mode);
    let memory = MemoryConfig {
        stack_size: 4096,
        heap_size: 1 << 22,
        ..MemoryConfig::default()
    };
    let prepare = binary_fixture::prepare_elf_configured_with_scheme::<ZkDriver>;
    let two = prepare(&elf, configuration, mode, &[], (), memory, None, &admission);
    let (zk, statement, seed) = (&two.preprocessing, &two.statement, Seed::new([7; 32]));
    let backend = BinaryJoltBackend::optimized();
    let proof = binary_jolt_zk_prover::prove(zk, statement, &two.witness, &backend, seed);
    let verifier = zk.verifier();
    let digest = verifier.admission().selected_row().digest();
    let context = Context::new(verifier, &digest, statement, AdvicePolicy::Forbid, 0);
    verify(&proof.unwrap(), &context.unwrap(), verifier).unwrap();
}

// keep: (e) the records host's classes are refused at entry above the Classes allowance: at
// log_T 16, 2^15 records of the first Xbigint flavour exceed its 2^12 ranks. Before Xbigint
// joined the host, this placement reached the refusal of its four unpriced sheets.
#[test]
fn kind_8_refuses_xbigint_records_above_the_allowance() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xbigint);
    let (verifier, statement) = public_front(configuration, 2, 31);
    let bigint = Reservation::new(RecordType::from_id(19).unwrap(), 1 << 15);
    let reservations = Reservations::new([bigint.unwrap()]).unwrap();
    let shape = (TraceExponent::try_from(16_u64).unwrap(), 31);
    let refused = Front::new(&verifier, &statement, shape, reservations).err();
    let classes = |e: &EntryError| {
        matches!(
            e,
            EntryError::Classes {
                records: 32_768,
                allowance: 4_096
            }
        )
    };
    assert!(refused.as_ref().is_some_and(classes), "{refused:?}");
}

#[test]
#[ignore]
fn z110c_probe() {
    use std::collections::BTreeMap;
    let full = Configuration::RV64I.with(Addon::Zicclsm).with(Addon::M).with(Addon::Xbigint);
    let full = full.with(Addon::Zbc).with(Addon::Xgf128);
    let mut cases: Vec<(u32, usize, usize, Vec<u8>, u32)> = vec![
        (16, 16, 19, vec![19, 20, 21, 22, 23], 32763),
        (28, 16, 19, vec![19], (1 << 27) - 1),
    ];
    for t in [8u32, 16, 22, 28] {
        for (b, a) in [(16usize, 19usize), (2, 31), (12, 12), (8, 31)] {
            for k in [1u8, 2, 10] {
                let ids: Vec<u8> = (19..19 + k).collect();
                cases.push((t, b, a, ids.clone(), (1 << (t - 1)) - 1));
                cases.push((t, b, a, ids, 1 << (t - 4)));
            }
        }
    }
    let mut cache: BTreeMap<(usize, usize), (VerifierPreprocessing<ZkBits>, Statement)> = BTreeMap::new();
    for (t, n_bc, ram, ids, bin) in cases {
        let pf = cache.entry((n_bc, ram)).or_insert_with(|| public_front(full, n_bc, ram));
        let (verifier, statement) = (&pf.0, &pf.1);
        let shape = (TraceExponent::try_from(u64::from(t)).unwrap(), ram as u8);
        let by = |classes: Vec<(RecordType, u32)>| -> Result<(usize, BTreeMap<String, usize>, Option<u64>), String> {
            let mut classes = classes;
            classes.sort_by_key(|(ty, _)| ty.id());
            let r = Reservations::new(classes.into_iter().map(|(ty, c)| Reservation::new(ty, c).unwrap())).map_err(|e| format!("{e:?}"))?;
            eprintln!("Z110MARK");
            let f = Front::new(verifier, statement, shape, r).map_err(|e| format!("front {e:?}"))?;
            let carry = f.schedule().private_level(0).ok().flatten().map(|l| l.carry() as u64);
            let p = f.plan().map_err(|e| format!("plan {e:?}"))?;
            let mut m = BTreeMap::new();
            for step in p.steps() {
                let step = step.unwrap();
                *m.entry(format!("{}/{:?}", step.event.stage, step.event.message)).or_default() += step.pads.len();
            }
            let end = p.steps().last().map_or(0, |s| s.unwrap().pads.end);
            *m.entry("~slots".into()).or_default() += p.layout().unwrap().num_pads - end;
            Ok((p.layout().unwrap().num_pads, m, carry))
        };
        let xb: Vec<_> = ids.iter().map(|&id| (RecordType::from_id(id).unwrap(), 1)).collect();
        let bins = vec![(RecordType::GfMultiply(0), bin), (RecordType::CarrylessMultiply(0), bin)];
        let runs = [
            ("none", Vec::new()),
            ("bin", bins.clone()),
            ("xb", xb.clone()),
            ("xbbin", [xb, bins].concat()),
        ];
        let mut res = BTreeMap::new();
        for (label, classes) in runs {
            res.insert(label, by(classes));
        }
        let get = |l: &str| res[l].as_ref().map(|r| r.0 as i64).map_err(|e| e.clone());
        match (get("none"), get("bin"), get("xb"), get("xbbin")) {
            (Ok(n), Ok(b), Ok(x), Ok(xb)) => {
                let (m0, m1) = (&res["xb"].as_ref().unwrap().1, &res["xbbin"].as_ref().unwrap().1);
                let (b0, b1) = (&res["none"].as_ref().unwrap().1, &res["bin"].as_ref().unwrap().1);
                let mut deltas = Vec::new();
                let keys: std::collections::BTreeSet<_> = m0.keys().chain(m1.keys()).chain(b0.keys()).chain(b1.keys()).collect();
                for k in keys {
                    let g = |m: &BTreeMap<String, usize>| *m.get(k.as_str()).unwrap_or(&0) as i64;
                    let d = (g(m1) - g(m0)) - (g(b1) - g(b0));
                    if d != 0 { deltas.push(format!("{k}:{d:+}")); }
                }
                println!("Z110C t={t} n_bc={n_bc} ram={ram} k={} bin={bin} none={n} bin={b} xb={x} xbbin={xb} growth_xb={} growth_plain={} excess={} law={} carry={:?} | {}",
                    ids.len(), xb - x, b - n, (xb - x) - (b - n), binary_pads(t).unwrap(), res["xbbin"].as_ref().unwrap().2, deltas.join(" "));
            }
            (a, b, c, d) => println!("Z110C t={t} n_bc={n_bc} ram={ram} k={} bin={bin} ERR {:?} {:?} {:?} {:?}", ids.len(), a.err(), b.err(), c.err(), d.err()),
        }
    }
}

fn chunked_front(
    configuration: Configuration,
    n_bc: usize,
    ram: usize,
    chunks: usize,
) -> Option<(VerifierPreprocessing<ZkBits>, Statement)> {
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: 8 << 31,
        program_size: Some(8),
    })
    .unwrap();
    let lowest = memory_layout.get_lowest_address();
    let device = JoltDevice { memory_layout, ..JoltDevice::default() };
    let admission = Admission::fixture::<ZkBits>(configuration, ProgramMode::Public);
    let digest = admission.selected_row().digest();
    let profile = configuration.source_profile();
    let halt = decode_instruction(asm::jolt_success(), RAM_START_ADDRESS, false, &profile);
    let layout = Layout::new_with_configuration(n_bc, ram, lowest, configuration).unwrap();
    let layout = layout.with_read_address_counts(layout.bytecode_ra().len(), chunks).ok()?;
    let bytecode = Bytecode::preprocess(&[halt.unwrap()], &layout).ok()?;
    let program = PublicProgram::new(&bytecode, vec![], RAM_START_ADDRESS).ok()?;
    let verifier = VerifierPreprocessing::public(program, (), &admission);
    let statement = Statement { continuation: None, device };
    Some((verifier.with_descriptor(digest).ok()?, statement))
}

#[test]
#[ignore]
fn z110c_chunks() {
    use std::collections::BTreeMap;
    let full = Configuration::RV64I.with(Addon::Zicclsm).with(Addon::M).with(Addon::Xbigint);
    for ram in [12usize, 16, 19, 24, 31] {
        for chunks in ram.div_ceil(5)..=ram.min(12) {
            let Some((verifier, statement)) = chunked_front(full, 4, ram, chunks) else {
                println!("Z110K ram={ram} c={chunks} no front");
                continue;
            };
            for t in [16u32, 28] {
                let shape = (TraceExponent::try_from(u64::from(t)).unwrap(), ram as u8);
                let pads = |ids: &[u8]| -> Result<(usize, BTreeMap<String, usize>), String> {
                    let r = Reservations::new(ids.iter().map(|&id| Reservation::new(RecordType::from_id(id).unwrap(), 1).unwrap())).map_err(|e| format!("{e:?}"))?;
                    let f = Front::new(&verifier, &statement, shape, r).map_err(|e| format!("{e:?}"))?;
                    let p = f.plan().map_err(|e| format!("{e:?}"))?;
                    let mut m = BTreeMap::new();
                    for step in p.steps() {
                        let step = step.unwrap();
                        *m.entry(format!("{}/{:?}", step.event.stage, step.event.message)).or_default() += step.pads.len();
                    }
                    let end = p.steps().last().map_or(0, |s| s.unwrap().pads.end);
                    *m.entry("~slots".into()).or_default() += p.layout().unwrap().num_pads - end;
                    Ok((p.layout().unwrap().num_pads, m))
                };
                let base = pads(&[]);
                for ids in [&[19u8][..], &[20], &[19, 20]] {
                    match (&base, pads(ids)) {
                        (Ok((b, mb)), Ok((x, mx))) => {
                            let mut d = Vec::new();
                            for (k, v) in &mx { let o = *mb.get(k).unwrap_or(&0) as i64; if *v as i64 != o { d.push(format!("{k}:{:+}", *v as i64 - o)); } }
                            println!("Z110K ram={ram} c={chunks} t={t} ids={ids:?} cost={} | {}", x as i64 - *b as i64, d.join(" "));
                        }
                        (b, x) => println!("Z110K ram={ram} c={chunks} t={t} ids={ids:?} ERR {:?} {:?}", b.as_ref().err(), x.err()),
                    }
                }
            }
        }
    }
}
