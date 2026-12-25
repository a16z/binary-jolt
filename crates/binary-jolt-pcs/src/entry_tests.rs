#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests enter fixed-length levels"
)]

use super::enter_private_level;
use crate::commit::commit_private_lanes;
use crate::open::test_support::{packed_rows, Recorded, RecordedExt, Words};
use crate::rounds::{level_block_len, AffineResponse, RoundState};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::whir::challenge::draw_element;
use binary_jolt_verifier::whir::fold::RoundRecord;
use binary_jolt_verifier::whir::lanes::LaneRows;
use binary_jolt_verifier::whir::params::{Queries, Schedule};
use binary_jolt_verifier::whir::test_utils::private_entry_claim;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Field, One, Ring, Zero, F128};

fn inner(left: &[F128], right: &[F128]) -> F128 {
    left.iter().zip(right).map(|(&x, &y)| x * y).sum()
}

/// `W_j` at each point for `j < 33`, by the definition `W_0 = X`,
/// `W_(j+1) = κ_j·(W_j² + W_j)` with `κ_j^−1 = W_j(β_(j+1))·(W_j(β_(j+1)) + 1)`.
fn basis_values(points: &[F128]) -> Vec<[F128; 33]> {
    let mut at: Vec<F128> = (1..34).map(|j| F128::from_raw(1 << j)).collect();
    let mut values = points.to_vec();
    let mut out = vec![[F128::zero(); 33]; points.len()];
    for j in 0..33 {
        for (row, &value) in out.iter_mut().zip(&values) {
            row[j] = value;
        }
        let kappa = (at[j] * (at[j] + F128::one())).inverse().unwrap();
        for value in values.iter_mut().chain(&mut at) {
            *value = kappa * (value.square() + *value);
        }
    }
    out
}

// keep: (c) the prover's private entry and affine rounds agree with the
// verifier's claim, and its weight is the spec's `γ·s_1 + γ²·s_2 + ε·ω` on
// a last and an ordinary layout-law level; a changed mask claim moves the
// verifier's claim off the prover's
#[test]
fn private_entry_matches_the_verifier_and_the_spec_weights() {
    for (t, levels, carry, q) in [
        (4, &[(3, 2, 6)][..], 0, 1),
        (11, &[(5, 7, 8), (3, 4, 7)], 5, 4),
    ] {
        let geometry = BitsGeometry { log_rows: t };
        let shapes: Vec<_> = levels
            .iter()
            .map(|&(k, c, d)| (k, c, d, Queries::Count(q), None))
            .collect();
        let schedule = (0..levels.len())
            .fold(Schedule::from_levels(geometry, &shapes).unwrap(), |s, i| {
                s.with_johnson_level(i).unwrap()
            })
            .with_private_lanes(carry)
            .unwrap();
        let lanes = schedule.private_lanes().unwrap().unwrap()[0];
        let (k, c, _) = levels[0];
        let last = levels.len() == 1;
        let rows = LaneRows::new(k, c, carry, q as usize, last).unwrap();
        let (l, d) = (1 << k, rows.coefficients);
        let mut rng = Words(0x6a09_e667_f3bc_c908 ^ t as u64);
        let words = rng.rows(t);
        let extras = rng.elements((d - (1 << c)) * l);
        let message: Vec<_> = packed_rows(&words)
            .into_iter()
            .chain(extras.clone())
            .collect();
        let initial = Recorded::new(b"private_entry");
        let mut prover = initial.fork();
        let (commitment, _) = commit_private_lanes(
            geometry,
            schedule.clone(),
            &words,
            extras.into(),
            &mut prover,
        )
        .unwrap();
        let mut verifier = initial.fork();
        let state =
            WhirBits::verify_commit_with_schedule(geometry, schedule, &commitment, &mut verifier)
                .unwrap();
        let pads = state.pads().unwrap();

        let start = rng.elements(message.len());
        let sigma = inner(&start, &message);
        let mut weight = start.clone();
        let entry =
            enter_private_level(&mut prover, &lanes, &message, &mut weight, Some(pads)).unwrap();
        let parity = |u: usize| F128::from_raw((u.count_ones() & 1).into());
        let a = rows.p.trailing_zeros() as usize;
        let lift = if last {
            basis_values(&[F128::from_raw(1 << a)])[0][a - 1]
        } else {
            F128::zero()
        };
        let n = pads.prefix() as usize;
        let samples = basis_values(&pads.points());
        let mut expected = start.clone();
        for (t, value) in expected.iter_mut().enumerate() {
            let (s, u) = (t / l, t % l);
            let mut scale = entry.gamma;
            for (j, row) in pads.matrix().into_iter().enumerate() {
                *value += scale
                    * match t.checked_sub(n) {
                        None => (0..33)
                            .filter(|b| t >> b & 1 == 1)
                            .fold(F128::one(), |x, b| x * samples[j][b]),
                        Some(h) => row.get(h).copied().unwrap_or(F128::zero()),
                    };
                scale *= entry.gamma;
            }
            if s == rows.m + rows.p / 2 - 1 {
                *value += entry.epsilon;
            } else if s == rows.m + rows.p - 1 {
                *value += entry.epsilon * (F128::one() + parity(u) + lift);
            }
        }
        assert_eq!(weight, expected);
        let claim = |mask: F128, records: &[RoundRecord]| {
            private_entry_claim(&state, &mut verifier.fork(), sigma, mask, records).unwrap()
        };
        assert_eq!(claim(entry.mask, &[]), inner(&expected, &message));

        let mut round_state = RoundState::new(message.clone(), weight).unwrap();
        let mut records = Vec::new();
        let block_len = level_block_len(message.len());
        let _overflow = round_state
            .run_affine_blocks(d, k, false, block_len, &mut |record| {
                let record = RoundRecord::Affine(record);
                record.append(&mut prover);
                records.push(record);
                let a = draw_element(&mut prover)?;
                Ok(AffineResponse {
                    a,
                    b: draw_element(&mut prover)?,
                })
            })
            .unwrap();
        let folded = inner(&round_state.message, &round_state.weight);
        assert_eq!(claim(entry.mask, &records), folded);
        assert_ne!(claim(entry.mask + F128::one(), &records), folded);
    }
}
