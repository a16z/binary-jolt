#![expect(clippy::unwrap_used, reason = "fixed device parity fixture")]

use binary_jolt_arith::LOG_SHEET_COLUMNS;
use binary_jolt_prover::bitz::auxiliary::{member_for_rows, reduce};
use binary_jolt_prover::stages::hosted::{prove_standalone, HostedProver};
use binary_jolt_verifier::bitz::leaves::AuxiliaryEndpoint;
use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion};
use binary_jolt_verifier::stages::hosted::HostSchedule;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::transcript::{recorded_fixture, PreparedTranscript};
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::FieldTranscript;

use super::*;
use crate::bitz::aux_reduce::plan::lift_table;
use crate::device::Device;

pub(crate) fn hosted_reduction(
    member: Box<dyn HostedProver>,
    transcript: &mut impl PreparedTranscript,
) -> (CompressedSumcheckProof<F128>, ColumnsClaim) {
    let schedule = HostSchedule::standalone(&[member.degrees()])
        .unwrap()
        .into_schedule();
    let (recorded, mut outcomes) = prove_standalone(vec![member], schedule, transcript).unwrap();
    let output = outcomes.pop().unwrap();
    let (column, row) = output.point.split_at(LOG_SHEET_COLUMNS);
    let partials = output.output_claims.try_into().unwrap();
    (
        recorded.proof,
        ColumnsClaim::new(column.to_vec(), row.to_vec(), partials),
    )
}

// keep: (d) Device projections and downloaded rows must reproduce the hosted rounds and terminal claim.
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn folded_auxiliary_reduction_matches_cpu() {
    for (log_bits, expected_lanes) in [(9, 1), (20, 32)] {
        projection_and_reduction_parity(log_bits, &[8, 8], Some(expected_lanes));
    }
    projection_and_reduction_parity(20, &[8, 8, 8], None);
}

fn projection_and_reduction_parity(log_bits: u8, row_logs: &[u8], lanes: Option<usize>) {
    let version = BitzVersion::DEFAULT;
    let levels = Levels::checked(log_bits, row_logs, &version).unwrap();
    let root = AuxRoot::at_rate(&levels, 3).unwrap();
    let source = AuxSource::new(&levels, root.as_ref()).unwrap().unwrap();
    if let Some(lanes) = lanes {
        let schedule = source.schedule().unwrap();
        assert_eq!(schedule.levels()[0].lanes().unwrap(), lanes);
    }
    if lanes == Some(1) {
        assert_eq!(source.geometry().log_rows, 1);
    }
    let rows = (0..1_u64 << source.geometry().log_rows)
        .map(|i| [3, 5, 7, 11].map(|w| (i + w).wrapping_mul(0xa51c_a6e5_b29d_943f)))
        .collect::<Vec<_>>();
    let mut terms = Vec::new();
    let mut values = Vec::new();
    for (index, table) in source.layout().tables().iter().enumerate() {
        let table_bits = usize::from(table.log_bits());
        let local_terms = [6, 8].map(|row_bits| TensorTerm {
            table: index + 1,
            rows: (0..1 << row_bits).map(|i| F128::from_raw(13 + i)).collect(),
            columns: (0..table_bits - row_bits)
                .map(|i| F128::from_raw(73 + i as u128))
                .collect(),
        });
        let first = table.offset() as usize / u64::BITS as usize;
        let end = first + (1 << (table_bits - u64::BITS.ilog2() as usize));
        values.extend(
            reduce::evaluate_terms(&rows.as_flattened()[first..end], &local_terms.each_ref())
                .unwrap(),
        );
        terms.extend(local_terms);
    }
    let claims = [AuxiliaryEndpoint {
        terms,
        value: values.iter().copied().sum(),
    }];
    let mut cpu = recorded_fixture(b"bitz-hosted-auxiliary");
    let mut cuda = recorded_fixture(b"bitz-hosted-auxiliary");
    let member = member_for_rows(&source, rows.clone().into(), &claims, &mut cpu).unwrap();
    let expected = hosted_reduction(member, &mut cpu);
    let mut shape = Shape::new(9, 1, Vec::new());
    let row_id = shape.table(rows.len(), 0..=u32::MAX).unwrap();
    let point = &expected.1.column_point[..SYMBOL_LOG];
    let reference = lift_table(point).unwrap();
    let lift_id = shape
        .table(reference.len() / FIELD_WORDS, 0..=u32::MAX)
        .unwrap();
    let reduction = FoldedReduction::declare_resident(&mut shape, &source, &levels).unwrap();
    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    // Check the bit-to-symbol transition before it can change the next challenge.
    {
        let lift = ctx.reserve(lift_id, reference.len() / FIELD_WORDS).unwrap();
        Weights::lift(&lift, point).unwrap();
        let actual = lift.to_host().unwrap();
        for (i, &words) in reference.as_chunks::<FIELD_WORDS>().0.iter().enumerate() {
            assert_eq!(actual[i], from_limbs(words), "auxiliary lift entry {i}");
        }
    }
    let host_rows = rows;
    let rows = DeviceTable::from_host(&ctx, row_id, &host_rows)
        .unwrap()
        .into_read_only();
    let mut hosted = recorded_fixture(b"bitz-hosted-auxiliary");
    let gammas: Vec<F128> = hosted.challenge_vector(claims.len()).unwrap();
    let member = reduction
        .member(
            &rows,
            &source,
            &claims,
            &gammas,
            gammas[0] * claims[0].value,
        )
        .unwrap();
    assert_eq!(hosted_reduction(member, &mut hosted), expected);
    assert_eq!(cpu.events(), hosted.events());
    let member =
        member_for_rows(&source, rows.to_host().unwrap().into(), &claims, &mut cuda).unwrap();
    assert_eq!(hosted_reduction(member, &mut cuda), expected);
    assert_eq!(cpu.events(), cuda.events());
}
