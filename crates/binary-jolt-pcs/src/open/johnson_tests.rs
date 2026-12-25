#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests assert valid synthetic schedules"
)]
//! Opening proofs over synthetic Johnson schedules,
//! `docs/book/src/02-commitment.md`.

use super::open_with_schedule;
use super::test_support::{challenge_tape, Claim, Recorded, RecordedExt, Words};
use crate::backend::CommitPlan;
use crate::commit::{
    commit_private_lanes, commit_with_extras, commit_with_schedule, CommitMessage,
};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::fold::RoundRecord;
use binary_jolt_verifier::whir::lanes::Lanes;
use binary_jolt_verifier::whir::params::{
    CommitmentDescriptor, LevelKind, OpeningParameters, OracleContext, Queries, Schedule,
    OOD_SAMPLES,
};
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirLevelMessage, WhirOpeningProof};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{One, F128};
use jolt_transcript::{FieldTranscript, ScriptedTranscript};

struct Opened {
    schedule: Schedule,
    commitment: WhirCommitment,
    proof: WhirOpeningProof,
    claim: Claim,
    initial: Recorded,
    tape: Vec<F128>,
}

impl Opened {
    fn new(schedule: Schedule, seed: u64) -> Self {
        let t = schedule.mu() - 1;
        let geometry = BitsGeometry { log_rows: t };
        let mut rng = Words(seed);
        let rows = rng.rows(t);
        let claim = Claim::new(&rows, rng.elements(t), rng.elements(8));
        let initial = Recorded::new(b"whir_johnson");
        let mut transcript = initial.fork();
        let (commitment, state) =
            commit_with_schedule(geometry, schedule.clone(), &rows, &mut transcript).unwrap();
        let opening = claim.opening();
        let proof = open_with_schedule(schedule.clone(), state, &opening, &mut transcript).unwrap();
        let tape = challenge_tape(&transcript.events()[initial.events().len()..]);
        Self {
            schedule,
            commitment,
            proof,
            claim,
            initial,
            tape,
        }
    }

    fn verify<T: FieldTranscript<F128>>(
        &self,
        proof: &WhirOpeningProof,
        mut transcript: T,
    ) -> Result<(), WhirError> {
        let request = self.claim.opening();
        let state = WhirBits::verify_commit_with_schedule(
            request.geometry,
            self.schedule.clone(),
            &self.commitment,
            &mut transcript,
        )?;
        WhirBits::verify_opening_with_schedule(
            self.schedule.clone(),
            state,
            &request,
            proof,
            &mut transcript,
        )
    }

    /// The verdict on a tampered proof whose challenges stay the prover's, so
    /// the check that owns the tampered value rejects it rather than the first
    /// check after the transcripts diverge. The ordinary verifier rejects it
    /// too.
    fn tampered(
        &self,
        level: usize,
        change: impl FnOnce(&mut Vec<RoundRecord>, &mut Vec<F128>),
    ) -> WhirError {
        self.tampered_proof(|proof| {
            let level = &mut proof.levels[level];
            let (WhirLevelMessage::Intermediate { overflow, .. }
            | WhirLevelMessage::Final { overflow, .. }) = &mut level.message;
            change(&mut level.rounds, overflow);
        })
    }

    /// [`Self::tampered`] for any change to the proof.
    fn tampered_proof(&self, change: impl FnOnce(&mut WhirOpeningProof)) -> WhirError {
        let mut proof = self.proof.clone();
        change(&mut proof);
        assert!(self.verify(&proof, self.initial.fork()).is_err());
        let pinned = ScriptedTranscript::with_script(self.initial.fork(), self.tape.clone());
        self.verify(&proof, pinned).unwrap_err()
    }

    /// The out-of-domain answers that level `level`'s message sends.
    fn answers(proof: &mut WhirOpeningProof, level: usize) -> &mut Vec<F128> {
        let WhirLevelMessage::Intermediate { values, .. } = &mut proof.levels[level].message else {
            panic!("an intermediate level")
        };
        values
    }
}

pub(super) fn schedule(t: usize, levels: &[(usize, usize, usize)], johnson: &[usize]) -> Schedule {
    counted(t, levels, johnson, Queries::All)
}

fn counted(
    t: usize,
    levels: &[(usize, usize, usize)],
    johnson: &[usize],
    queries: Queries,
) -> Schedule {
    let levels: Vec<_> = levels
        .iter()
        .map(|&(k, c, d)| (k, c, d, queries, None))
        .collect();
    johnson.iter().fold(
        Schedule::from_levels(BitsGeometry { log_rows: t }, &levels).unwrap(),
        |schedule, &index| schedule.with_johnson_level(index).unwrap(),
    )
}

fn plus_one(value: &mut F128) {
    *value += F128::one();
}

// keep: (d) Johnson level openings round-trip through the wire codec
#[test]
fn johnson_levels_open_verify_and_round_trip_the_wire() {
    let two = [(5, 7, 8), (3, 4, 7)];
    for (t, levels, johnson) in [
        (7, &[(5, 3, 5)][..], &[0][..]),
        (7, &[(4, 4, 5)][..], &[0][..]),
        (11, &two[..], &[0][..]),
        (11, &two[..], &[1][..]),
        (11, &two[..], &[0, 1][..]),
        (11, &[(4, 8, 10), (3, 5, 9), (2, 3, 6)][..], &[1][..]),
        (11, &[(4, 8, 10), (3, 5, 9), (2, 3, 6)][..], &[1, 2][..]),
    ] {
        let opened = Opened::new(schedule(t, levels, johnson), 0x51ed_270b_9a3c_4f11);
        opened.verify(&opened.proof, opened.initial.fork()).unwrap();
        for (index, level) in opened.proof.levels.iter().enumerate() {
            let k = if johnson.contains(&index) {
                levels[index].0
            } else {
                0
            };
            assert_eq!(level.message.overflow().len(), k);
            assert!(level
                .rounds
                .iter()
                .all(|record| matches!(record, RoundRecord::Affine(_)) == (k > 0)));
        }
        let mut bytes = Vec::new();
        opened
            .proof
            .write_for_schedule(&mut bytes, &opened.schedule)
            .unwrap();
        assert_eq!(
            WhirOpeningProof::read_with_schedule(&bytes, &opened.schedule),
            Some(opened.proof.clone())
        );
    }
}

// keep: (a) a synthetic commitment on the shifted domain opens and verifies
// there, and a verifier on the clear domain rejects its proof
#[test]
fn shifted_commitments_verify_only_on_their_domain() {
    let three = [(4, 8, 10), (3, 5, 9), (2, 3, 6)];
    for (levels, johnson) in [
        (&three[..], &[1, 2][..]),
        (&[(5, 7, 8), (3, 4, 7)], &[0, 1]),
    ] {
        let clear = schedule(11, levels, johnson);
        let shifted = clear.clone().with_shifted_domain();
        let opened = Opened::new(shifted, 0x3c6e_f372_fe94_f82b);
        opened.verify(&opened.proof, opened.initial.fork()).unwrap();
        let mismatched = Opened {
            schedule: clear,
            ..opened
        };
        assert!(mismatched
            .verify(&mismatched.proof, mismatched.initial.fork())
            .is_err());
    }
}

// keep: (e) private lane dimensions follow the layout law from the carry, and
// the layout, transition and level-0 lane checks reject the rest (the review
// examples)
#[test]
fn private_lanes_follow_the_layout_law() {
    let two = counted(11, &[(5, 7, 8), (3, 4, 7)], &[0, 1], Queries::Count(4));
    let lanes = two.clone().with_private_lanes(0).unwrap().private_lanes();
    let dimensions = lanes
        .unwrap()
        .unwrap()
        .into_iter()
        .map(|l| (l.carry(), l.coefficients()));
    assert_eq!(dimensions.collect::<Vec<_>>(), [(0, 208), (80, 72)]);
    let one = counted(4, &[(3, 2, 6)], &[0], Queries::Count(1)).with_private_lanes(0);
    let rows = Words(5).rows(4);
    let extras = Words(6).elements(4 * 8).into();
    let request = commit_private_lanes(
        BitsGeometry { log_rows: 4 },
        one.unwrap(),
        &rows,
        extras,
        &mut Recorded::new(b"one"),
    );
    let expected = WhirError::Shape {
        part: WhirPart::LaneValues,
        expected: 36 * 8,
        actual: 4 * 8,
    };
    assert_eq!(request.err(), Some(expected));
    let flat = counted(7, &[(3, 5, 6), (3, 2, 6)], &[0, 1], Queries::Count(1));
    let narrow = counted(
        11,
        &[(4, 8, 10), (3, 5, 9), (2, 3, 6)],
        &[0, 1, 2],
        Queries::Count(4),
    );
    let all = counted(11, &[(5, 7, 8), (3, 4, 7)], &[0, 1], Queries::All);
    let exact = counted(11, &[(5, 7, 8), (3, 4, 7)], &[1], Queries::Count(4));
    let wide = counted(11, &[(6, 6, 8)], &[0], Queries::Count(4));
    for (schedule, carry, level) in [
        (wide, 0, 0),
        (two, 4096, 0),
        (flat, 0, 1),
        (narrow, 0, 2),
        (all, 0, 0),
        (exact, 0, 0),
    ] {
        let error = schedule.with_private_lanes(carry).err();
        assert_eq!(error, Some(WhirError::InvalidSchedule { level }));
    }
    let top = counted(32, &[(3, 30, 31)], &[0], Queries::Count(1));
    assert!(top.clone().with_private_lanes(0).is_ok());
    let error = top.with_private_lanes(1).err();
    assert_eq!(error, Some(WhirError::InvalidSchedule { level: 0 }));
}

// keep: (b) the commit table covers a later level whose transform span exceeds
// level 0's
#[test]
fn private_commit_tables_cover_every_level_span() {
    let geometry = BitsGeometry { log_rows: 7 };
    let levels = [
        (3, 5, 8, Queries::Count(1), None),
        (3, 2, 7, Queries::Count(50), None),
    ];
    let johnson = Schedule::from_levels(geometry, &levels)
        .unwrap()
        .with_johnson_level(0)
        .unwrap()
        .with_johnson_level(1)
        .unwrap();
    let wide = johnson.with_private_lanes(0).unwrap();
    assert_eq!(wide.transform_logs().unwrap(), [6, 7]);
    let plan = CommitPlan::new(geometry, OracleContext::Geometry(wide)).unwrap();
    assert!(plan.domain().unwrap().validate_dimensions(7, 7).is_ok());
}

// keep: (a) a private commitment encodes its lanes' extra coefficients on the
// shifted domain, as the synthetic raw encoder does, and differs from the clear
// one; the verifier's commit check
// and the prover's opening refuse the extras they cannot handle yet
#[test]
fn private_commitments_encode_extras_and_openings_refuse_them() {
    let geometry = BitsGeometry { log_rows: 11 };
    let levels = [(5, 7, 8), (3, 4, 7)];
    let clear = counted(11, &levels, &[0, 1], Queries::Count(4));
    let private = clear.clone().with_private_lanes(0).unwrap();
    let descriptor = |schedule| CommitmentDescriptor::try_from(schedule).unwrap();
    assert!(!descriptor(&private).compatible_with(&descriptor(&clear)));
    let plan = CommitPlan::new(geometry, OracleContext::Geometry(private.clone())).unwrap();
    let encoding = plan.encoding().unwrap();
    let mut rng = Words(0x5be0_cd19_137e_2179);
    let rows = rng.rows(11);
    let extras = rng.elements(encoding.extra_positions() * encoding.lanes());
    let message = CommitMessage::Packed(&rows);
    let encoded = commit_with_extras(
        encoding,
        Lanes::Shifted,
        plan.hash_suite(),
        message,
        &extras,
    );
    let initial = Recorded::new(b"whir_private");
    let mut transcript = initial.fork();
    let (commitment, state) = commit_private_lanes(
        geometry,
        private.clone(),
        &rows,
        extras.into(),
        &mut transcript,
    )
    .unwrap();
    assert_eq!(&commitment.root, encoded.unwrap().1.root());
    let rows_only = commit_with_schedule(geometry, private.clone(), &rows, &mut initial.fork());
    assert!(matches!(
        rows_only.err(),
        Some(WhirError::Shape {
            part: WhirPart::LaneValues,
            ..
        })
    ));
    let claim = Claim::new(&rows, rng.elements(11), rng.elements(8));
    let opened = open_with_schedule(private.clone(), state, &claim.opening(), &mut transcript);
    let refused = Some(WhirError::UnsupportedExtras { level: 0 });
    assert_eq!(opened.err(), refused);
    let verdict =
        WhirBits::verify_commit_with_schedule(geometry, private, &commitment, &mut initial.fork());
    assert_eq!(verdict.err(), refused);
}

// keep: (e) verifier rejects mutations of Johnson proof components
#[test]
fn johnson_tampering_is_rejected_with_its_typed_error() {
    let opened = Opened::new(
        schedule(11, &[(5, 7, 8), (3, 4, 7)], &[0, 1]),
        0x0bad_c0de_1234_5678,
    );
    for level in 0..2 {
        for coefficient in 0..4 {
            let error = opened.tampered(level, |rounds, _| {
                let RoundRecord::Affine(record) = &mut rounds[1] else {
                    panic!("Johnson level holds affine records")
                };
                plus_one(&mut record[coefficient]);
            });
            assert_eq!(
                error,
                WhirError::ClosingIdentityMismatch,
                "{level} {coefficient}"
            );
        }
    }
    let error = opened.tampered(0, |_, overflow| plus_one(&mut overflow[2]));
    assert_eq!(error, WhirError::ClosingIdentityMismatch);
    let error = opened.tampered(1, |_, overflow| plus_one(&mut overflow[0]));
    assert!(
        matches!(error, WhirError::FinalCodeMismatch { .. }),
        "{error:?}"
    );
    for level in 0..2 {
        let error = opened.tampered(level, |_, overflow| overflow.push(F128::one()));
        assert!(
            matches!(
                error,
                WhirError::Shape {
                    part: WhirPart::Overflow,
                    ..
                }
            ),
            "{error:?}"
        );
    }
}

/// The production Johnson schedule at `t = 15`, a Johnson level 0 with two
/// commit samples and a Johnson level 1 entered with two out-of-domain
/// samples, opens and verifies. The same shapes with a sampled scalar (exact)
/// level 0 and without grinding pin the tampering verdicts: each tampered
/// value reaches the final claim identity under the prover's challenges,
/// where a grinding site after it would otherwise reject first.
// keep: (e) verifier rejects mutated samples and affine rounds
#[test]
fn samples_and_affine_rounds_reject_with_typed_errors() {
    let geometry = BitsGeometry { log_rows: 15 };
    let production = Schedule::public_trace(geometry, Default::default()).unwrap();
    let kinds: Vec<_> = production.levels().iter().map(|level| level.kind).collect();
    assert_eq!(kinds, [LevelKind::Johnson, LevelKind::Johnson]);
    assert_eq!(production.commit_samples(), OOD_SAMPLES);
    assert_eq!(production.samples_after(0), OOD_SAMPLES);
    let opened = Opened::new(production.clone(), 0x5a4e_7e1d_0c3b_2a19);
    opened.verify(&opened.proof, opened.initial.fork()).unwrap();
    let shapes: Vec<_> = production
        .levels()
        .iter()
        .map(|level| (level.k, level.c, level.d, level.queries, None))
        .collect();
    let parameters = OpeningParameters {
        bridge_grind_bits: None,
        closing_grind_bits: vec![None; production.res()],
    };
    let schedule = Schedule::from_levels_with_parameters(geometry, &shapes, parameters)
        .unwrap()
        .with_johnson_level(1)
        .unwrap();
    let opened = Opened::new(schedule, 0x5a4e_7e1d_0c3b_2a19);
    opened.verify(&opened.proof, opened.initial.fork()).unwrap();
    assert_eq!(Opened::answers(&mut opened.proof.clone(), 0).len(), 2);
    // A wrong out-of-domain answer.
    for sample in 0..2 {
        let error = opened.tampered_proof(|proof| plus_one(&mut Opened::answers(proof, 0)[sample]));
        assert_eq!(error, WhirError::ClosingIdentityMismatch, "sample {sample}");
    }
    // Answers that are each right for the other point: γ_1 binds each answer
    // to its own sample.
    let error = opened.tampered_proof(|proof| Opened::answers(proof, 0).swap(0, 1));
    assert_eq!(error, WhirError::ClosingIdentityMismatch);
    // A first Johnson round inconsistent with the γ-batched claim.
    for coefficient in 0..2 {
        let error = opened.tampered(1, |rounds, _| {
            let RoundRecord::Affine(record) = &mut rounds[0] else {
                panic!("Johnson level holds affine records")
            };
            plus_one(&mut record[coefficient]);
        });
        assert_eq!(
            error,
            WhirError::ClosingIdentityMismatch,
            "u slot {coefficient}"
        );
    }
    // e_0 or e_1 off by one, in every round.
    for round in 0..opened.schedule.levels()[1].k {
        for coefficient in [2, 3] {
            let error = opened.tampered(1, |rounds, _| {
                let RoundRecord::Affine(record) = &mut rounds[round] else {
                    panic!("Johnson level holds affine records")
                };
                plus_one(&mut record[coefficient]);
            });
            assert_eq!(
                error,
                WhirError::ClosingIdentityMismatch,
                "round {round} e slot {coefficient}"
            );
        }
    }
}
