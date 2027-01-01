//! Known round messages and openings for the CPU proving stages.

use crate::{support, wire};
use jolt_transcript::ClearDomain;

#[path = "known_answers/claim_flow.rs"]
mod claim_flow;
#[path = "known_answers/labels.rs"]
mod labels;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    plane::BinaryJoltWitness,
    prover::{prove, ProverPreprocessing},
    test_programs::{
        asm, program_fixture, program_fixture_under, program_words_fixture_with_facts, Program,
    },
};
use binary_jolt_verifier::{
    program::ProgramMode,
    proof::{inspect, inspect_checked},
    stages::reduce::cycles::ReduceCyclesBatchSumchecks,
    statement::Statement,
    transcript::RecordedTranscript,
    verifier::read_router,
};
use jolt_field::{One, Zero, F128};
use jolt_kernels::ProverInputs;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use sha2::{Digest, Sha256};

/// Binds a batch's round messages and openings, each vector with its length.
#[derive(Default)]
struct Answer(Sha256);

impl Answer {
    fn absorb(&mut self, values: &[F128]) {
        self.0.update((values.len() as u64).to_le_bytes());
        for value in values {
            self.0.update(value.to_raw().to_le_bytes());
        }
    }

    fn hex(self) -> String {
        hex::encode(self.0.finalize())
    }
}

/// Each batch's digest in proof order. Reports every changed batch at once.
fn assert_stages(
    (statement, preprocessing, witness): &(
        Statement,
        ProverPreprocessing<TransparentBits>,
        BinaryJoltWitness,
    ),
    configured_families: usize,
    expected: [(&'static str, &str); 7],
) {
    let backend = BinaryJoltBackend::optimized();
    let (proof, items) =
        wire::capture(|| prove(preprocessing, statement, witness, &backend).unwrap());
    let key = preprocessing.verifier();
    let checked = inspect_checked(&proof, key, statement).unwrap();
    let header = inspect(&proof, key, statement).unwrap();
    let _ = wire::check(&proof, key, statement);
    assert_eq!(header.records().iter().len(), 0);
    let layout = witness.layout();
    assert_eq!(
        layout.configuration().families().count(),
        configured_families
    );
    let router = read_router::<_, RecordedTranscript>(&checked, &header, None, &[]).unwrap();
    assert!(router.products.is_empty());
    let mut router = router;
    let cycles = router
        .read_cycles(&checked, &mut ClearDomain)
        .unwrap()
        .values;
    assert_eq!(cycles.advice, None);
    let actual = expected.map(|(label, _)| {
        let mut answer = Answer::default();
        for range in wire::ranges(&items, label, "fields") {
            answer.absorb(&wire::values(&proof, range));
        }
        let openings = wire::outputs(&proof, &items, label);
        answer.absorb(&openings);
        match label {
            "router.cycles" => answer.absorb(&[
                cycles.rs1_value,
                cycles.rs2_value,
                cycles.rd_pre_value,
                cycles.imm,
                cycles.fall_through_pc,
                cycles.pc_plus_imm,
                cycles.pc,
                cycles.next_pc,
                cycles.variant_bits,
                cycles.variant,
                cycles.shift_kind,
                cycles.pos_ra_0,
                cycles.pos_ra_1,
                cycles.ram_read_value,
                cycles.access_kind,
                cycles.key_kind,
                cycles.branch,
                cycles.should_branch,
            ]),
            "reduce.cycles" => {
                let tail = ReduceCyclesBatchSumchecks::for_geometry(checked.log_T(), layout)
                    .unwrap()
                    .project(&ClearDomain, openings.clone())
                    .unwrap();
                answer.absorb(&tail.bytecode_read_cycle.chunks);
                answer.absorb(&tail.ram_ra_product.chunks);
                answer.absorb(&tail.chunk_mirror.flips);
            }
            _ => {}
        }
        (label, answer.hex())
    });
    assert_eq!(
        actual.each_ref().map(|(label, hex)| (*label, hex.as_str())),
        expected
    );
}

// keep: (d) every round message and opening of each CPU batch of a committed program
#[test]
fn committed_stages_known_answer() {
    assert_stages(
        &program_fixture(Program::Separating, 6),
        0,
        [
            (
                "spartan.outer",
                "6a3feae68bc47f9fffb4968bde0ad784b6e61aa182bf6720b35bcdcb609b0b81",
            ),
            (
                "router.slots",
                "a16b2d13c896119c74dfe8e7f34284d66ba1922f3eeb12f1056fa567ef140b20",
            ),
            (
                "router.cycles",
                "4163862cd176f353db16f880417ddc0269ebaa0e13f26802ba2533b326197265",
            ),
            (
                "memory.read",
                "60aa03c39cbd27803dcd4c5a9cff0deae891ad0d99781824f93a29f1b97678e9",
            ),
            (
                "memory.value",
                "2be2a27bb543df6a443f5c1cdad4a1f62e4f3e2b80d8f1931139650d1ec2536c",
            ),
            (
                "memory.bytecode",
                "0a9aadea26e5c08c5c3e484bfd08139a55d2062b4551107026d03f62dcae9401",
            ),
            (
                "reduce.cycles",
                "c2178c3611b1fd57790545621300807e4273a7a3b039657b1313a167e43d5595",
            ),
        ],
    );
}

// keep: (d) the same batches of a public program whose configured binary families have no records
#[test]
fn public_stages_with_empty_families_known_answer() {
    let program = Program::CountingLoop;
    let mut words = program.words();
    let halt = words.pop().unwrap();
    // Widen RAM and split the bytecode address across two chunks.
    words.extend([asm::addi(0, 0, 0); 56]);
    words.push(halt);
    let configuration = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let (statement, preprocessing, witness, _) =
        program_words_fixture_with_facts(program, 8, words, 3, ProgramMode::Public, configuration);
    assert_stages(
        &(statement, preprocessing, witness),
        2,
        [
            (
                "spartan.outer",
                "3f24e8cf7831971e536cf0f049a04ee656f3539ab988bfa523727323866b54c7",
            ),
            (
                "router.slots",
                "a06309de01b2506b0bf1483d3a0a32fe5837c1a161a65570cb3d7b3ffbd38045",
            ),
            (
                "router.cycles",
                "39f886cc46aa6c3b2487472ec13d9fa02874863ed9804fd7ff07d6e5f96b6bc4",
            ),
            (
                "memory.read",
                "6f8fa339fa0f3b08f1df2c3c9b23152bb33cc68b43c9b37384f180187ae07a3f",
            ),
            (
                "memory.value",
                "2ec249d00a802533b12f07570cb0907834fcfb6959b91d51c476dbc93b2b95e0",
            ),
            (
                "memory.bytecode",
                "9b0095c58209edac6b56999b0e95dffde095a17ed6a46f2c7ed730b037c1a2ba",
            ),
            (
                "reduce.cycles",
                "3d9cccc621cc89c491f9898fb2b02f53efe8e9e322138296038ff3d2170fd85c",
            ),
        ],
    );
}

/// The bytecode address member bound at `coordinate` in every round, or at the
/// sampled point, with the entry, next and kappa challenges optionally zero.
struct Binding {
    coordinate: Option<F128>,
    zero: [bool; 3],
    expected: &'static str,
}

// keep: (d) bytecode address messages and openings at field and Boolean points, including Zicclsm
#[test]
fn bytecode_address_bindings_known_answer() {
    let (zero, one) = (Some(F128::zero()), Some(F128::one()));
    let binding = |coordinate, zero, expected| Binding {
        coordinate,
        zero,
        expected,
    };
    assert_bindings(
        6,
        Configuration::RV64I,
        &[
            binding(
                zero,
                [true, false, false],
                "3cab24e2c76470073d576c279adcbd64c985939d6f364c16dea6bb262ddfe972",
            ),
            binding(
                one,
                [false, true, false],
                "9ef2f86152a89ab7d8130d4ba0494562220a38c94cf5f86ed4d95927f094cc56",
            ),
            binding(
                zero,
                [false, false, true],
                "f4d23c717246b8b6e84ace3751811195045f3b9c4d4a3dd13558a7da1163852d",
            ),
            binding(
                one,
                [true; 3],
                "3d87c3f39af1b4b32feb38fa8f3d3ae6c3f6cfffeb9a9a85642f17b8118c1e97",
            ),
            binding(
                None,
                [true, true, false],
                "9a5a4e030efef98485d53550af5a494cfba49d5d326913cd71ea390dfac5aece",
            ),
        ],
    );
    assert_bindings(
        8,
        Configuration::RV64I.with(Addon::Zicclsm),
        &[binding(
            None,
            [false; 3],
            "316a54c7598c8132ebe090ea427a749ca0751b6425a0034325c028fb0ae8b5ed",
        )],
    );
}

fn assert_bindings(cycle_variables: u8, configuration: Configuration, bindings: &[Binding]) {
    let (statement, preprocessing, witness) = program_fixture_under(
        Program::Separating,
        cycle_variables,
        ProgramMode::Committed,
        configuration,
    );
    let batches = support::reference_batches(&statement, &preprocessing, &witness);
    let batch = &batches.memory_bytecode;
    let inputs = &batch.inputs;
    let relation = &inputs.batch.bytecode_read_address;
    let claims = &inputs.claims.bytecode_read_address;
    let points = &inputs.points.bytecode_read_address;
    let original = inputs
        .batch
        .draw_challenges(&mut batch.transcript.fork())
        .unwrap()
        .bytecode_read_address;
    let sampled = &batch.output.points.bytecode_read_address.address_claim;
    let backend = BinaryJoltBackend::optimized();
    let mut actual = Vec::new();
    for &Binding {
        coordinate, zero, ..
    } in bindings
    {
        let address = coordinate.map_or_else(|| sampled.clone(), |c| vec![c; relation.rounds()]);
        let mut challenges = original.clone();
        let cells = [
            &mut challenges.entry,
            &mut challenges.next,
            &mut challenges.kappa,
        ];
        for (cell, zero) in cells.into_iter().zip(zero) {
            if zero {
                *cell = F128::zero();
            }
        }
        let mut kernel = backend
            .memory_bytecode
            .bytecode_read_address
            .prepare_with_plane(
                &mut support::proof_state(&preprocessing, &witness),
                support::narrow(&witness).plane_view(),
                ProverInputs {
                    relation,
                    claims,
                    points,
                    challenges: &challenges,
                },
            )
            .unwrap();
        let mut claim = relation.input_claim(claims, &challenges).unwrap();
        let mut answer = Answer::default();
        let mut bind = None;
        for (round, &coordinate) in address.iter().enumerate() {
            let message = kernel.prove_round(bind, round, claim).unwrap();
            answer.absorb(message.coefficients());
            claim = message.evaluate(coordinate);
            bind = Some(coordinate);
        }
        kernel.finish_rounds(bind.unwrap()).unwrap();
        let output = kernel.output_claims(claims).unwrap();
        let output_points = relation.derive_opening_points(&address, points).unwrap();
        assert_eq!(
            relation
                .expected_output(points, &output, &output_points, &challenges)
                .unwrap(),
            claim,
            "{configuration} coordinate={coordinate:?} zero={zero:?} terminal equation",
        );
        answer.absorb(&[output.address_claim]);
        answer.absorb(&output.columns);
        actual.push(answer.hex());
    }
    let expected: Vec<_> = bindings.iter().map(|binding| binding.expected).collect();
    assert_eq!(actual, expected, "{configuration} t={cycle_variables}");
}
