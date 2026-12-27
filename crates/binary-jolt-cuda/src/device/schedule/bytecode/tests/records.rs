use super::*;
use crate::device::schedule::bytecode::hosted::{RecordSchedule, Source};
use crate::device::schedule::ram::batch::Batch;
use crate::device::MEMORY_BYTECODE;
use binary_jolt_prover::recorder::Steps;
use binary_jolt_prover::stages::hosted::{HostedProver, HostedRecording};
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::grinding::RoundBatch;
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::sumcheck::degree_schedule;
use jolt_sumcheck::{
    prove_batch, BatchMember, BatchPrelude, SequentialRounds, SumcheckError, SumcheckRecorder,
};

#[derive(Clone)]
struct TestRecord {
    outputs: Vec<F128>,
    degrees: Vec<usize>,
    claim: F128,
}

impl ProveRounds<F128> for TestRecord {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let leading = field(round as u64 + 11);
        let constant = bind.unwrap_or_else(|| field(13));
        let degree = self.degrees[round];
        let mut coefficients = vec![F128::zero(); degree + 1];
        coefficients[0] = constant;
        coefficients[1] = claim;
        if degree > 1 {
            coefficients[1] += leading;
            coefficients[degree] = leading;
        }
        Ok(UnivariatePoly::new(coefficients))
    }

    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}

impl HostedProver for TestRecord {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.claim
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self.outputs.clone())
    }
}

struct CpuBatch {
    #[cfg_attr(
        not(feature = "cuda"),
        expect(dead_code, reason = "CUDA parity test verifies transcript end state")
    )]
    cpu: ProverState<LaneKeccak>,
    #[cfg_attr(
        not(feature = "cuda"),
        expect(dead_code, reason = "CUDA parity test verifies native output fields")
    )]
    native_outputs: Vec<F128>,
    recording: HostedRecording<CompressedSumcheckProof<F128>>,
    #[cfg_attr(
        not(feature = "cuda"),
        expect(dead_code, reason = "CUDA parity test verifies evaluation point")
    )]
    point: Vec<F128>,
}

fn cpu_batch(fixture: &Fixture, log_k: usize, members: Vec<Box<dyn HostedProver>>) -> CpuBatch {
    let mut cpu = tape();
    let recorder = ClaimRecorder::new(Steps::skip_inputs("memory.bytecode", 1));
    let mut recorder = HostedRecorder::new(recorder, members);
    recorder.absorb_input_claims(&[fixture.claim], &mut cpu);
    assert_eq!(
        EndState::capture(&cpu).unwrap(),
        EndState::capture(&tape()).unwrap()
    );
    let coefficient = recorder.draw_batching_coefficient(&mut cpu).unwrap();
    let head = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: fixture.claim,
            coefficient,
            windows: vec![(0, log_k)],
        }],
        degree_schedule(&vec![usize::from(DEGREE); log_k]).unwrap(),
    )
    .unwrap();
    recorder.schedule(&head, &mut cpu).unwrap();
    let mut host = fixture.host();
    let proved = prove_batch(
        &head,
        &mut [&mut host.pairs],
        &mut SequentialRounds,
        &mut recorder,
        &mut cpu,
    )
    .unwrap();
    let address = host
        .pairs
        .final_values()
        .unwrap()
        .values()
        .iter()
        .map(|(h, r)| *h * *r)
        .sum();
    let columns = packed_columns(&fixture.words, &proved.challenges).unwrap();
    let native_outputs = std::iter::once(address).chain(columns).collect::<Vec<_>>();
    let recording = recorder.finish_hosted(&native_outputs, &mut cpu).unwrap();

    CpuBatch {
        cpu,
        native_outputs,
        recording,
        point: proved.challenges,
    }
}

// keep: (b) every queued record gets its own claim slot, coefficient and endpoint range
#[test]
fn hosted_record_layout_routes_multiple_claims() {
    let batch = RoundBatch::Bytecode;
    let hosting =
        Hosting::from_integer_schedule(&[(batch, &[4; 5]), (batch, &[]), (batch, &[3; 2])], &[]);
    let schedule = RecordSchedule::from_hosting(4, &hosting, &[3, 2, 1]).unwrap();
    let members = schedule
        .members()
        .map(|(_, member)| member.clone())
        .collect();
    let mut shape = Shape::new(7, 1, vec![]);
    let stage = MEMORY_BYTECODE;
    let _ = Batch::declare(
        &mut shape,
        schedule.schedule().clone(),
        members,
        stage..=stage,
    )
    .unwrap();
    let claims = schedule.schedule().batch_claim().unwrap();
    let native = field(7);
    let records = [field(11), field(12), field(13)];
    assert!(schedule.values(native, &records[..2]).is_err());
    assert!(schedule.values(native, &[field(9); 4]).is_err());
    let values = schedule.values(native, &records).unwrap();
    assert_eq!(values.derived_ranges(), [claims.inputs]);
    assert_eq!(claims.inputs.len, 4);
    assert_eq!(claims.coefficients.len, claims.inputs.len);
    let routes = schedule
        .members()
        .map(|(source, member)| (source, member.offset));
    let ordered = routes
        .zip(values.read(claims.inputs).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        ordered,
        vec![
            ((Source::Native, 1), &native),
            ((Source::Record(0), 0), &records[0]),
            ((Source::Record(1), 5), &records[1]),
            ((Source::Record(2), 3), &records[2]),
        ]
    );

    let computed = schedule
        .schedule()
        .ops()
        .iter()
        .find_map(|op| match op {
            Op::Absorb {
                values,
                source: FieldSource::Computed,
                ..
            } => Some(*values),
            _ => None,
        })
        .unwrap();
    let first = computed.start;
    let end = first + computed.len;
    let slots = Values::new(
        (0..schedule.schedule().slot_counts().0).map(|index| {
            (first..end)
                .contains(&index)
                .then(|| field(u64::from(index)))
        }),
        Vec::new(),
    );
    let ranges = [
        (Source::Native, OUTPUTS),
        (Source::Record(0), 3),
        (Source::Record(1), 2),
        (Source::Record(2), 1),
    ];
    let mut next = first;
    for (route, width) in ranges {
        let end = next + width as u32;
        let expected = (next..end)
            .map(|index| field(u64::from(index)))
            .collect::<Vec<_>>();
        assert_eq!(schedule.outputs(route, &slots).unwrap(), expected);
        next = end;
    }
}

mod device {
    use super::*;
    use crate::device::schedule::bytecode::projection::{
        bind, Family, Group, Operation, Piece, ResidentProjection, Step,
    };
    use crate::device::schedule::hosted_records::{
        tests::Bigint, Cuda as RecordCuda, RecordBuffers, RecordCore, RecordIds, RecordImage,
        RecordStep,
    };
    use crate::device::{Device, DeviceTable};
    use binary_jolt_prover::error::BinaryJoltProverError;

    struct Indicators<'a> {
        image: &'a RecordImage,
        tables: RecordBuffers,
    }

    impl ResidentProjection for Indicators<'_> {
        fn inputs(&self) -> Vec<&DeviceTable<F128>> {
            self.tables.regions().all().to_vec()
        }

        fn enqueue(&self, member: usize, step: Step<'_>) -> Result<i32, Failure> {
            assert_eq!(member, 0);
            assert!(step.scratch.is_some());
            let local = match step.operation {
                Operation::Round { round, degree } => RecordStep::Round {
                    round,
                    degree: usize::from(degree),
                },
                Operation::Outputs { fields } => RecordStep::Terminal {
                    first: 0,
                    len: fields,
                },
            };
            let core = RecordCore::for_batch(self.image, self.tables.regions())
                .map_err(|_| Failure::TableShape)?;
            core.emit(step.slots, &RecordCuda, local)
                .map(|(status, _)| status)
        }

        fn piece(&self) -> Result<Piece<'_>, BinaryJoltProverError> {
            Err(BinaryJoltProverError::Device(
                "synthetic indicator fixture".into(),
            ))
        }
    }

    // keep: (c) the mixed device fixture fits and schedules all indicator outputs, even without CUDA
    #[test]
    fn mixed_record_projection_layout() {
        drop(projected_records());
    }

    // keep: (d) native address rounds, distinct record suffixes and a scalar share one device transcript
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
    fn mixed_record_projections_match_cpu_bytes() {
        projected_records()();
    }

    fn projected_records() -> impl FnOnce() {
        let log_k = 4;
        let plan =
            BytecodePlan::new(&schedule(log_k, Configuration::RV64I).schedule, log_k).unwrap();
        let fixture = Fixture::new(Geometry::new(7, log_k).unwrap(), 9);
        let job = fixture.job(&plan);
        let profiles = [(6, 17), (2, 9)];
        // Bytecode binds bigint inputs through the cycle reads and coverage claims.
        let records =
            profiles.map(|(rounds, count)| Bigint::new(rounds, count).with_derived_input());
        let scalar = TestRecord {
            outputs: vec![F128::zero()],
            degrees: vec![],
            claim: field(99),
        };
        let batch = RoundBatch::Bytecode;
        let hosting = Hosting::from_integer_schedule(
            &[
                (batch, records[0].degrees()),
                (batch, records[1].degrees()),
                (batch, &[]),
            ],
            &[],
        );
        let schedule = RecordSchedule::from_hosting(log_k, &hosting, &[17, 9, 1]).unwrap();
        let values = schedule
            .values(
                fixture.claim,
                &[
                    records[0].input_claim(),
                    records[1].input_claim(),
                    scalar.claim,
                ],
            )
            .unwrap();
        let mut shape = Shape::new(7, 1, vec![]);
        let layout = BytecodeLayout::declare(&mut shape, &plan, job.geometry(), 0..=0).unwrap();
        let scratch = shape.table(32, 0..=0).unwrap();
        let images = records.each_ref().map(|member| {
            RecordImage::lower(&member.device_spec().unwrap(), member.degrees()).unwrap()
        });
        let ids = images
            .each_ref()
            .map(|image| RecordIds::declare(&mut shape, image, 0..=0).unwrap());
        let members = schedule.members().map(|(_, m)| m.clone()).collect();
        let batch =
            Batch::declare(&mut shape, schedule.schedule().clone(), members, 0..=0).unwrap();
        let mut queued: Vec<Box<dyn HostedProver>> = records
            .into_iter()
            .map(|r| Box::new(r) as Box<dyn HostedProver>)
            .collect();
        queued.push(Box::new(scalar));
        let cpu = cpu_batch(&fixture, log_k, queued);
        let _ = crate::device::fits(&shape).unwrap();
        for ((_, member), outcome) in schedule.members().skip(1).zip(&cpu.recording.1) {
            assert_eq!(member.outputs, outcome.output_claims.len());
            assert_eq!(member.degrees.len(), outcome.point.len());
        }
        move || {
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let scratch = ctx.reserve(scratch, 32).unwrap();
            let native = layout.upload(&job, &ctx).unwrap();
            let producers = images
                .iter()
                .zip(&ids)
                .map(|(image, ids)| Indicators {
                    image,
                    tables: RecordBuffers::upload(&ctx, image, ids).unwrap(),
                })
                .collect::<Vec<_>>();
            let groups = profiles
                .into_iter()
                .enumerate()
                .map(|(class, (rounds, fields))| {
                    Group::sending(
                        Family::BigintRecord { class },
                        vec![vec![14; rounds]],
                        fields,
                    )
                })
                .collect::<Vec<_>>();
            let mut members = vec![native.member().unwrap()];
            for (producer, group) in producers.iter().zip(&groups) {
                members.extend(bind(producer, group, Some(&scratch)));
            }
            use crate::device::schedule::ram::batch::{BoundMember, LocalStep};
            members.push(BoundMember {
                inputs: vec![],
                emit: Box::new(|slots, local| {
                    assert!(matches!(local, LocalStep::Outputs { first: 0, len: 1 }));
                    let (out, stream) = slots.destination();
                    // SAFETY: the scalar has one leased output field and no round.
                    Ok((
                        unsafe { cuda_memset_async(out, 0, size_of::<F128>(), stream) },
                        0,
                    ))
                }),
            });
            let run = batch
                .run(
                    &ctx,
                    &EndState::capture(&tape()).unwrap(),
                    &values,
                    &members,
                )
                .unwrap();
            let (recorded, outcomes) = cpu.recording;
            assert!(run
                .records
                .rounds
                .iter()
                .map(|r| r.compressed.as_slice())
                .eq(recorded
                    .proof
                    .round_polynomials
                    .iter()
                    .map(|p| p.coeffs_except_linear_term())));
            let outputs = cpu
                .native_outputs
                .into_iter()
                .chain(outcomes.into_iter().flat_map(|o| o.output_claims));
            assert!(outputs.eq(run.records.computed));
            assert_eq!(run.end_state, EndState::capture(&cpu.cpu).unwrap());
        }
    }
}
