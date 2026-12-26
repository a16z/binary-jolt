#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests enter fixed-length levels"
)]

use super::{enter_private_level, grind};
use crate::base::{bind_base, close_main};
use crate::commit::{commit_private_lanes, PrivateTree};
use crate::open::test_support::{packed_rows, Recorded, RecordedExt, Words};
use crate::rounds::{level_block_len, AffineResponse, RoundState};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::whir::base::BaseClose;
use binary_jolt_verifier::whir::challenge::{draw_element, draw_positions};
use binary_jolt_verifier::whir::code::Domain;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::fold::{FoldChallenges, RoundRecord};
use binary_jolt_verifier::whir::lanes::LaneRows;
use binary_jolt_verifier::whir::mask::{absorb_claim, draw_nonzero, MaskWeight};
use binary_jolt_verifier::whir::merkle::{Leaves, TreeTag};
use binary_jolt_verifier::whir::params::{Queries, Schedule};
use binary_jolt_verifier::whir::test_utils::{
    private_close, private_entry_claim, private_level_claim, MaskedTail,
};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Field, One, Ring, Zero, F128};
use jolt_transcript::ProverTranscript;

const ENTRY_BITS: u32 = 3;
const BATCH_BITS: u32 = 5;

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

// keep: (c) the private entry and rounds of the prover match the verifier's
// claim and the spec's weight `γ·s_1 + γ²·s_2 + ε·ω`, and the entry refuses
// samples and slices of another layout before it touches the transcript
#[test]
fn private_entry_matches_the_verifier_and_the_spec_weights() {
    let mut previous = None;
    for (t, levels, carry, q) in [
        (4, &[(3, 2, 6)][..], 1, 1),
        (11, &[(5, 7, 8), (3, 4, 7)], 5, 4),
    ] {
        let geometry = BitsGeometry { log_rows: t };
        let shapes: Vec<_> = levels
            .iter()
            .map(|&(k, c, d)| (k, c, d, Queries::Count(q), None))
            .collect();
        let mut schedule = (0..levels.len())
            .fold(Schedule::from_levels(geometry, &shapes).unwrap(), |s, i| {
                s.with_johnson_level(i).unwrap()
            })
            .with_private_lanes(carry)
            .unwrap()
            .with_entry_grind_bits(GrindBits::new(ENTRY_BITS));
        if levels.len() > 1 {
            let folds = schedule.levels()[0].fold_grind_bits.clone();
            schedule = schedule
                .with_level_grinding(0, folds, GrindBits::new(BATCH_BITS))
                .unwrap();
        }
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
        let tree_tag = TreeTag([0; 11]);
        let tree = PrivateTree {
            tag: tree_tag.clone(),
            base_mask: last.then(|| Words(1).elements(d)),
        };
        let (commitment, committed) = commit_private_lanes(
            geometry,
            schedule.clone(),
            &words,
            extras.into(),
            tree,
            &mut prover,
        )
        .unwrap();
        let mut verifier = initial.fork();
        let state = WhirBits::verify_commit_with_schedule(
            geometry,
            schedule.clone(),
            &commitment,
            &mut verifier,
        )
        .unwrap();
        let pads = state.pads().unwrap();

        let prefix = pads.prefix() as usize;
        let mut start = rng.elements(message.len());
        start[prefix..].fill(F128::zero());
        let sigma = inner(&start, &message);
        let bits = GrindBits::new(ENTRY_BITS);
        let len = message.len();
        let (samples, values) = (WhirPart::CommitSamples, WhirPart::LaneValues);
        let other = previous
            .as_ref()
            .map(|other| (Some(other), len, len, samples));
        for (pads, message_len, weight_len, part) in [
            (None, len, len, samples),
            (Some(pads), len - 1, len, values),
            (Some(pads), len, len - 1, values),
        ]
        .into_iter()
        .chain(other)
        {
            let (mut transcript, mut weight) = (prover.fork(), start.clone());
            let entered = enter_private_level(
                &mut transcript,
                &lanes,
                bits,
                &message[..message_len],
                &mut weight[..weight_len],
                pads,
            );
            assert!(matches!(entered, Err(WhirError::Shape { part: p, .. }) if p == part));
            assert_eq!(
                (transcript.events(), weight),
                (prover.events(), start.clone())
            );
        }
        let mut weight = start.clone();
        let entry =
            enter_private_level(&mut prover, &lanes, bits, &message, &mut weight, Some(pads))
                .unwrap();
        assert!(entry.nonce.is_some());
        let parity = |u: usize| F128::from_raw((u.count_ones() & 1).into());
        let a = rows.p.trailing_zeros() as usize;
        let lift = if last {
            basis_values(&[F128::from_raw(1 << a)])[0][a - 1]
        } else {
            F128::zero()
        };
        let samples = basis_values(&pads.points());
        let mut expected = start.clone();
        for (t, value) in expected.iter_mut().enumerate() {
            let (s, u) = (t / l, t % l);
            let mut scale = entry.gamma;
            for (j, row) in pads.matrix().into_iter().enumerate() {
                *value += scale
                    * match t.checked_sub(prefix) {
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
            private_entry_claim(
                &state,
                &mut verifier.fork(),
                sigma,
                (mask, entry.nonce),
                records,
            )
        };
        assert_eq!(claim(entry.mask, &[]), Ok(inner(&expected, &message)));

        let mut round_state = RoundState::new(message.clone(), weight).unwrap();
        let (mut records, mut rounds) = (Vec::new(), Vec::new());
        let block_len = level_block_len(message.len());
        let (overflow, _) = round_state
            .run_affine_blocks(d, k, false, block_len, &mut |record| {
                let record = RoundRecord::Affine(record);
                record.append(&mut prover);
                records.push(record);
                let [a, b] = [(); 2].map(|()| draw_element(&mut prover).unwrap());
                rounds.push(FoldChallenges::Affine { a, b });
                Ok(AffineResponse { a, b })
            })
            .unwrap();
        let folded = inner(&round_state.message, &round_state.weight);
        assert_eq!(claim(entry.mask, &records), Ok(folded));
        assert_ne!(claim(entry.mask + F128::one(), &records), Ok(folded));

        // A one-level schedule closes over `m*` from the mask its commit kept,
        // and the close rejects each base value and closing record changed.
        if last {
            let level = &schedule.levels()[0];
            let shape = (&lanes, (Domain::Shifted, level.d), None);
            let dense = &mut round_state;
            let base = bind_base(&mut prover, &committed, dense, (overflow, &rounds), shape);
            let base = base.unwrap();
            let nonce = grind(&mut prover, level.grind_bits).unwrap();
            let positions = draw_positions(&mut prover, level).unwrap();
            let code = committed.codeword.as_ref().unwrap();
            let lanes = positions.iter().flat_map(|&x| &code[x * l..(x + 1) * l]);
            let lanes = lanes.flat_map(|v| [v.to_raw() as u64, (v.to_raw() >> 64) as u64]);
            let leaves = Leaves::new(lanes.collect(), 2 * l).unwrap();
            let digests = committed.tree.multiproof(&positions, 0).unwrap();
            let bits = &schedule.parameters().closing_grind_bits;
            let (closing, nonces) = close_main(&mut prover, dense, 1 << c, bits).unwrap();
            type Input<'a> = (&'a [[F128; 2]], &'a [RoundRecord], &'a [F128]);
            let close = |base: &BaseClose, (closing, records, carried): Input<'_>| {
                let tail = MaskedTail {
                    carried,
                    base,
                    base_bits: None,
                    tag: &tree_tag,
                    nonce,
                    leaves: (&leaves, &digests),
                    rounds: closing,
                    nonces: &nonces,
                };
                let main = start[..l << c].iter().enumerate();
                let bridge = |q: &[F128]| Ok(main.map(|(t, &w)| w * eq_index(q, t).unwrap()).sum());
                let entry = (sigma, (entry.mask, entry.nonce));
                private_close(&state, &mut verifier.fork(), entry, records, tail, bridge)
            };
            let carried = &start[l << c..prefix];
            let honest = (&closing[..], &records[..], carried);
            assert_eq!(close(&base, honest), Ok(()));
            let extra = [&records[..], &records[..1]].concat();
            for (input, part) in [
                ((&closing[1..], &records[..], carried), WhirPart::Rounds),
                ((&closing[..], &extra[..], carried), WhirPart::Rounds),
                (
                    (&closing[..], &records[..], &carried[1..]),
                    WhirPart::LaneValues,
                ),
            ] {
                let refused = close(&base, input);
                assert!(matches!(refused, Err(WhirError::Shape { part: p, .. }) if p == part));
            }
            let mut changed = closing.clone();
            changed[c - 1][1] += F128::one();
            assert_eq!(
                close(&base, (&changed, &records, carried)),
                Err(WhirError::ClosingIdentityMismatch)
            );
            let tampers: [fn(&mut BaseClose); 5] = [
                |base| base.scalars[0] += F128::one(),
                |base| base.scalars[1] += F128::one(),
                |base| base.h += F128::one(),
                |base| base.masked[0] += F128::one(),
                |base| base.overflow[0] += F128::one(),
            ];
            for tamper in tampers {
                let mut changed = base.clone();
                tamper(&mut changed);
                assert!(close(&changed, honest).is_err());
            }
        }

        // A later level binds `μ`, answers its batch site, then draws `λ`,
        // `γ` and `ε` in that order.
        if !last {
            let [mask, query, sample] = rng.elements(3)[..] else {
                unreachable!()
            };
            let mut reference = verifier.fork();
            absorb_claim(&mut reference, mask).unwrap();
            let nonce = reference.public_grind(BATCH_BITS).unwrap();
            let nonce = nonce.map(|nonce| u32::try_from(nonce).unwrap());
            let [lambda, gamma] = [(); 2].map(|()| draw_element(&mut reference).unwrap());
            let epsilon = draw_nonzero(&mut reference).unwrap();
            let terms = (query, sample);
            let entered =
                private_level_claim(&state, &mut verifier.fork(), 1, sigma, (mask, nonce), terms);
            let expected = sigma + lambda * query + gamma * sample + epsilon * mask;
            assert_eq!(entered.unwrap(), expected);
        }
        previous = state.pads().cloned();
    }
    let wide = 1usize << (usize::BITS - 3);
    assert!([(3, wide), (usize::BITS as usize, 0)]
        .into_iter()
        .all(|(k, m)| MaskWeight::new(k, m, 8, false).is_none()));
}
