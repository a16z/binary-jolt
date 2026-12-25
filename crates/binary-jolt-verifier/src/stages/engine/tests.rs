#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests assert successful setup"
)]

use super::*;
use crate::proof::stream::Stream;
use crate::stages::memory::image::verify::Inputs;
use crate::stages::memory::image::{
    ImageInitEval, MemoryImageBatchInputPoints, MemoryImageBatchSumchecks,
};
use crate::transcript::{recorded_fixture, BinaryJoltVerifierTranscript, RecordedTranscript};
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use binary_jolt_transcript::LaneKeccak;
use jolt_field::Zero;
use jolt_poly::CompressedPoly;
use jolt_sumcheck::round_pow_bits;
use jolt_transcript::Transcript;
use std::cell::Cell;

/// One native member over one round, sharing it with one hosted member.
struct Toy<'c> {
    window: usize,
    extra_term: bool,
    terminal_ran: &'c Cell<bool>,
    hosted_rounds: &'static [usize],
}

struct Member<'c>(&'c Cell<bool>, &'static [usize]);

impl<D: StageDomain> Hosted<D, D::Value, Vec<D::Value>> for Member<'_> {
    fn degrees(&self) -> &[usize] {
        self.1
    }

    fn input(&self, _: &D::Value, domain: &mut D) -> Read<D::Value> {
        Ok(domain.constant(F128::zero()))
    }

    fn terminal(&self, _: &Vec<D::Value>, _: &[F128], domain: &mut D) -> Read<Sum<D::Value>> {
        self.0.set(true);
        Ok(Sum::new(domain.constant(F128::zero())))
    }
}

impl<D: StageDomain> Batch<D> for Toy<'_> {
    const STAGE: &'static str = "toy";
    type Inputs = D::Value;
    type Points = ();
    type Outputs = Vec<D::Value>;

    fn prelude(&self) -> Read<BatchPrelude<F128>> {
        let mut prelude = BatchPrelude::try_new_scheduled(
            vec![geometry(vec![(0, 1)])],
            DegreeSchedule::binary_uniform(1, 1),
        )
        .unwrap();
        prelude.members[0].windows[0].0 = self.window;
        Ok(prelude)
    }

    fn parts(&self) -> Read<(Part, Part)> {
        let sent = Part {
            reads: vec![1],
            events: vec![(Action::Send, 1)],
        };
        Ok((sent.clone(), sent))
    }

    fn hosted(&self) -> Read<Members<'_, Self, D>> {
        Ok(vec![Box::new(Member(
            self.terminal_ran,
            self.hosted_rounds,
        ))])
    }

    fn inputs<E: Evidence<D>>(&self, wire: &mut Wire<'_, D, E>) -> Read<(D::Value, Vec<D::Value>)> {
        let _ = wire.read(1)?;
        let [claim] = wire.decode_array()?;
        Ok((claim.clone(), vec![claim]))
    }

    fn points(&self, _: &[F128]) -> Read<()> {
        Ok(())
    }

    fn outputs<E: Evidence<D>>(
        &self,
        wire: &mut Wire<'_, D, E>,
        _: &D::Value,
        (): &(),
    ) -> Read<Vec<D::Value>> {
        let _ = wire.read(1)?;
        wire.decode(1)
    }

    fn native_terminal(
        &self,
        outputs: &Vec<D::Value>,
        (): &(),
        _: &mut D,
    ) -> Read<Vec<Sum<D::Value>>> {
        let terms = 1 + usize::from(self.extra_term);
        Ok((0..terms).map(|_| Sum::new(outputs[0].clone())).collect())
    }
}

/// Serves its fields in order and reduces the rounds to the claim at a fixed point.
struct Scripted {
    transcript: RecordedTranscript,
    fields: Vec<F128>,
}

impl Evidence<ClearDomain> for Scripted {
    type Transcript = RecordedTranscript;

    fn transcript(&mut self) -> &mut RecordedTranscript {
        &mut self.transcript
    }

    fn fields(&mut self, width: usize, fields: &mut Vec<F128>) -> Read<()> {
        fields.extend(self.fields.drain(..width));
        Ok(())
    }

    fn rounds(
        &mut self,
        _: &'static str,
        schedule: &DegreeSchedule,
        claim: F128,
        _: &mut ClearDomain,
    ) -> Read<(Vec<F128>, F128)> {
        Ok((vec![F128::zero(); schedule.num_rounds()], claim))
    }
}

type Verifier = BinaryJoltVerifierTranscript<'static>;

fn image() -> Inputs {
    let relation =
        ImageInitEval::new(vec![F128::from_raw(3); 6], vec![F128::from_raw(5); 6], 0, 2).unwrap();
    Inputs {
        points: MemoryImageBatchInputPoints {
            image_init_eval: relation.input_points(),
        },
        batch: MemoryImageBatchSumchecks {
            image_init_eval: relation,
        },
    }
}

/// Zero rounds of the image schedule's widths, with a zero nonce wherever a
/// round grinds.
fn image_rounds(inputs: &Inputs) -> CompressedSumcheckProof<F128> {
    let prelude = <Inputs as Batch<ClearDomain>>::prelude(inputs).unwrap();
    let mut proof = CompressedSumcheckProof {
        round_polynomials: Vec::new(),
        pow_nonces: Vec::new(),
    };
    for width in prelude.degree_schedule().degrees() {
        let coefficients = vec![F128::zero(); width];
        proof
            .round_polynomials
            .push(CompressedPoly::new(coefficients));
        if round_pow_bits::<F128, Verifier>(width).unwrap() > 0 {
            proof.pow_nonces.push(0);
        }
    }
    proof
}

fn verify_image(transcript: &mut Verifier) -> Read<()> {
    let inputs = image();
    let rounds = image_rounds(&inputs);
    let fields = vec![F128::zero(); 1 + SHEET_COLUMNS];
    let mut evidence = Decoded::new("MemoryImageBatch", transcript, &rounds, fields);
    let checked = verify(Instance::new(&inputs)?, &mut evidence, &mut ClearDomain);
    checked.map(drop)
}

fn verifier() -> Verifier {
    jolt_transcript::verifier_transcript::<LaneKeccak>(&[7; 32], &0u64, &[])
}

// keep: (b) a native window that overflows the merged schedule fails before any read or bind
#[test]
fn invalid_native_window_leaves_channel_unchanged() {
    for hosted_rounds in [&[1][..], &[1, 1]] {
        let ran = Cell::new(false);
        let toy = Toy {
            window: usize::MAX,
            extra_term: false,
            terminal_ran: &ran,
            hosted_rounds,
        };
        let mut channel = Channel {
            stream: Stream::new(&[0; 32], 48),
            transcript: recorded_fixture(b"native-window"),
        };
        let before = channel.transcript.events().to_vec();
        let result = Instance::new(&toy)
            .and_then(|instance| verify(instance, &mut channel, &mut ClearDomain));
        assert!(matches!(
            result,
            Err(BinaryJoltVerifierError::Verifier(
                VerifierError::StageClaimSumcheckFailed { .. }
            ))
        ));
        assert_eq!(channel.stream.position(), 48);
        assert_eq!(channel.transcript.events(), before);
    }
}

// keep: (e) one native term too many fails the weight split before any hosted terminal runs
#[test]
fn an_extra_native_term_fails_before_the_hosted_terminals() {
    let ran = Cell::new(false);
    let toy = Toy {
        window: 0,
        extra_term: true,
        terminal_ran: &ran,
        hosted_rounds: &[1],
    };
    let mut evidence = Scripted {
        transcript: recorded_fixture(b"weight-split"),
        fields: vec![F128::zero(); 2],
    };
    let result = verify(
        Instance::new(&toy).unwrap(),
        &mut evidence,
        &mut ClearDomain,
    );
    assert!(matches!(
        result,
        Err(BinaryJoltVerifierError::Verifier(
            VerifierError::StageClaimSumcheckFailed { reason, .. }
        )) if reason == "final-claim terms do not match the batch members"
    ));
    assert!(!ran.get());
}

// keep: (e) a structured proof whose transcript refuses the coefficient draw is rejected by the transcript
#[test]
fn structured_refused_draw_is_transcript_rejected() {
    let mut transcript = verifier();
    assert!(transcript.check_public_grind(1, None).is_err());
    assert!(matches!(
        verify_image(&mut transcript),
        Err(BinaryJoltVerifierError::Verifier(
            VerifierError::TranscriptRejected
        ))
    ));
}

// keep: (e) admitted structured rounds that fail replay keep the upstream reduction error, which `batch_label` maps to the stage
#[test]
fn structured_replay_failure_is_the_reduction_error() {
    assert!(matches!(
        verify_image(&mut verifier()),
        Err(BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed {
            stage,
            reason,
        })) if stage == "memory.image" && reason == "round 0: proof of work rejected"
    ));
}

// keep: (e) a standalone check rejects a bad schedule before it absorbs a claim
#[test]
fn standalone_rejects_bad_schedules_before_absorbing_claims() {
    let ran = Cell::new(false);
    let member = Member(&ran, &[2]);
    let mut transcript = recorded_fixture(b"standalone");
    let proof = CompressedSumcheckProof::default();
    let verify = |degree, transcript: &mut _| {
        let rounds = DegreeSchedule::binary_uniform(1, degree);
        let batch = HostedOnly::new("test", &rounds, vec![(&member as _, F128::zero(), 0)]);
        batch.verify(transcript, &proof, Vec::new())
    };
    assert!(matches!(
        verify(1, &mut transcript),
        Err(BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed { reason, .. }))
            if reason == "the round schedule does not match the members"
    ));
    assert!(verify(2, &mut transcript).is_err());
    assert_eq!(transcript.events(), []);
}
