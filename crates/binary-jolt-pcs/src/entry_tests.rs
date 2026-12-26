#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests enter fixed-length levels"
)]

use super::enter_private_level;
use crate::base::bind_base;
use crate::commit::{commit_private_lanes, PrivateTree};
use crate::open::test_support::{packed_rows, Recorded, RecordedExt, Words};
use crate::open::{open_private, FreshLevel};
use crate::rounds::RoundState;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::proof::stream::Stream;
use binary_jolt_verifier::whir::base::BaseClose;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::lanes::LaneRows;
use binary_jolt_verifier::whir::mask::MaskWeight;
use binary_jolt_verifier::whir::merkle::TreeTag;
use binary_jolt_verifier::whir::params::{Queries, Schedule};
use binary_jolt_verifier::whir::verify::{PrivateClaim, PrivateProofs};
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirLevelMessage, WhirOpeningProof};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Field, One, Ring, Zero, F128};
use std::cell::Cell;

const FOLD_BITS: u32 = 2;
const ENTRY_BITS: u32 = 3;
const BATCH_BITS: u32 = 5;
const BASE_BITS: u32 = 4;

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

// keep: (c) the private entry of the prover matches the spec's weight
// `γ·s_1 + γ²·s_2 + ε·ω` and refuses samples, slices and positions of another
// layout before it touches the transcript; the opening program then opens one
// and two private levels through the wire, after the clear codeword release;
// every reader verifies them, two commitments open jointly, and the verifier
// refuses tampers, a proof count or bytes off the member list and, before any
// draw, a sampled path past its bound
#[test]
fn private_openings_match_the_verifier_and_the_spec_weights() {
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
        let batch = |i: usize| GrindBits::new(BATCH_BITS).filter(|_| i + 1 < levels.len());
        let schedule = (0..levels.len())
            .fold(Schedule::from_levels(geometry, &shapes).unwrap(), |s, i| {
                let folds = vec![GrindBits::new(FOLD_BITS); levels[i].0];
                let s = s.with_johnson_level(i).unwrap();
                s.with_level_grinding(i, folds, batch(i)).unwrap()
            })
            .with_bridge_grind_bits(GrindBits::new(FOLD_BITS))
            .with_private_lanes(carry)
            .unwrap()
            .with_entry_grind_bits(GrindBits::new(ENTRY_BITS))
            .with_base_grind_bits(GrindBits::new(BASE_BITS));
        let (k, c, _) = levels[0];
        let last = levels.len() == 1;
        let rows = LaneRows::new(k, c, carry, q as usize, last).unwrap();
        let (l, d) = (1 << k, rows.coefficients);
        let mut rng = Words(0x6a09_e667_f3bc_c908 ^ t as u64);
        let words = rng.rows(t);
        let mut extras = vec![F128::zero(); (d - (1 << c)) * l];
        let lanes = (rows.m..rows.m + rows.p).chain(rows.b..d);
        let lanes = lanes.flat_map(|s| l * (s - (1 << c))..l * (s + 1 - (1 << c)));
        for t in (0..carry + 2).chain(lanes) {
            extras[t] = rng.element();
        }
        let message: Vec<_> = packed_rows(&words)
            .into_iter()
            .chain(extras.clone())
            .collect();
        let initial = Recorded::new(b"private_entry");
        let tags: Vec<_> = (0..levels.len() as u64).map(|i| TreeTag([i; 11])).collect();
        let commit = |members: usize| {
            let mut prover = initial.fork();
            let committed: Vec<_> = (0..members)
                .map(|_| {
                    let tree = PrivateTree {
                        tag: tags[0].clone(),
                        base_mask: last.then(|| Words(1).elements(d)),
                    };
                    let (schedule, extras) = (schedule.clone(), extras.clone().into());
                    let committed =
                        commit_private_lanes(geometry, schedule, &words, extras, tree, &mut prover);
                    committed.unwrap()
                })
                .collect();
            (committed, prover)
        };
        let (mut committed, prover) = commit(1);
        let (commitment, mut committed) = committed.remove(0);
        committed.defer_codeword();
        let verified = || {
            let mut verifier = initial.fork();
            let schedule = schedule.clone();
            let state = WhirBits::verify_commit_with_schedule(
                geometry,
                schedule,
                &commitment,
                &mut verifier,
            );
            (state.unwrap(), verifier)
        };
        let state = verified().0;
        let pads = state.pads().unwrap();

        let prefix = pads.prefix() as usize;
        let mut start = rng.elements(message.len());
        start[prefix..].fill(F128::zero());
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
                (&schedule, 0),
                &message[..message_len],
                &mut weight[..weight_len],
                pads,
                &[],
            );
            assert!(matches!(entered, Err(WhirError::Shape { part: p, .. }) if p == part));
            assert_eq!(
                (transcript.events(), weight),
                (prover.events(), start.clone())
            );
        }
        let (mut transcript, mut weight) = (prover.fork(), start.clone());
        let entry = (&schedule, 0);
        let entry = enter_private_level(
            &mut transcript,
            entry,
            &message,
            &mut weight,
            Some(pads),
            &[],
        );
        let entry = entry.unwrap();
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
        if last {
            let (mut transcript, zero) = (prover.fork(), vec![F128::zero(); 39]);
            let mut short = RoundState::new(zero.clone(), zero.clone()).unwrap();
            let refused = bind_base(
                &mut transcript,
                &schedule,
                &zero,
                &mut short,
                (Vec::new(), &[]),
            );
            assert!(matches!(
                refused,
                Err(WhirError::Shape {
                    expected: 40,
                    actual: 39,
                    ..
                })
            ));
            assert_eq!(transcript.events(), prover.events());
        }

        let fresh = |rng: &mut Words| -> Vec<_> {
            (1..levels.len())
                .map(|i| {
                    let next = schedule.private_level(i).unwrap().unwrap();
                    let (rows, l) = (next.rows(), next.values() / next.coefficients());
                    let base = i + 1 == levels.len();
                    FreshLevel {
                        tree: PrivateTree {
                            tag: tags[i].clone(),
                            base_mask: base.then(|| rng.elements(next.coefficients())),
                        },
                        pads: [rng.element(), rng.element()],
                        masks: rng.elements(l * rows.p),
                        seeds: rng.elements(l * rows.r),
                    }
                })
                .collect()
        };
        let packing = |eta| {
            let mut weight = start[..prefix].to_vec();
            weight[0] += eta;
            Ok(weight)
        };
        let mut prover = prover;
        let members = vec![(committed, fresh(&mut rng))];
        let proof = open_private(members, |_, eta| packing(eta), &mut prover).unwrap();
        let proof = proof.into_iter().next().unwrap();
        assert!(proof.bridge_nonce.is_some() && proof.levels[0].round_nonces[0].is_some());
        let mut bytes = Vec::new();
        proof.write_for_schedule(&mut bytes, &schedule).unwrap();
        assert_eq!(
            WhirOpeningProof::read_with_schedule(&bytes, &schedule),
            Some(proof.clone())
        );
        let main = start[..l << c].iter().enumerate();
        let (called, quiet) = (Cell::new(false), Cell::new(false));
        let joined = |commitments: &[WhirCommitment],
                      proofs: PrivateProofs<'_, '_>,
                      carried: &[F128],
                      tags: &[TreeTag]| {
            let mut verifier = initial.fork();
            let members: Vec<_> = commitments
                .iter()
                .map(|commitment| {
                    let schedule = schedule.clone();
                    let state = WhirBits::verify_commit_with_schedule(
                        geometry,
                        schedule,
                        commitment,
                        &mut verifier,
                    );
                    (state.unwrap(), tags)
                })
                .collect();
            let before = verifier.events().to_vec();
            let claim = |_, eta| {
                called.set(true);
                let main = main.clone();
                let bridge = move |q: &[F128]| {
                    let at = |t| eq_index(q, t).unwrap();
                    Ok(main.map(|(t, &w)| w * at(t)).sum::<F128>() + eta * at(0))
                };
                PrivateClaim {
                    sigma: inner(&start, &message) + eta * message[0],
                    carried,
                    main: bridge,
                }
            };
            let verdict = WhirBits::verify_private_opening(&members, proofs, claim, &mut verifier);
            quiet.set(verifier.events() == before);
            verdict
        };
        let single = std::slice::from_ref(&commitment);
        let verify = |proof: &WhirOpeningProof, carried: &[F128], tags: &[TreeTag]| {
            joined(
                single,
                PrivateProofs::Owned(std::slice::from_ref(proof)),
                carried,
                tags,
            )
        };
        let carried = &start[l << c..prefix];
        let mut ordered = Vec::new();
        proof.write_ordered(&mut ordered, &schedule).unwrap();
        let mut stream = Stream::new(&ordered, 0);
        for proofs in [
            PrivateProofs::Owned(std::slice::from_ref(&proof)),
            PrivateProofs::Bytes(&bytes),
            PrivateProofs::Stream(&mut stream),
        ] {
            assert_eq!(joined(single, proofs, carried, &tags), Ok(()));
        }
        assert!(stream.finish().is_ok());
        let (committed, mut prover) = commit(2);
        let (commitments, states): (Vec<_>, Vec<_>) = committed.into_iter().unzip();
        let members = states.into_iter().map(|state| (state, fresh(&mut rng)));
        let proofs = open_private(members.collect(), |_, eta| packing(eta), &mut prover).unwrap();
        let mut both = Vec::new();
        for proof in &proofs {
            proof.write_for_schedule(&mut both, &schedule).unwrap();
        }
        let (malformed, long) = (
            Err(WhirError::JoinFormatMismatch),
            [&both[..], &[0]].concat(),
        );
        for (proofs, verdict) in [
            (PrivateProofs::Owned(&proofs), Ok(())),
            (PrivateProofs::Bytes(&both), Ok(())),
            (
                PrivateProofs::Bytes(&both[..both.len() - 1]),
                malformed.clone(),
            ),
            (PrivateProofs::Bytes(&long), malformed.clone()),
        ] {
            assert_eq!(joined(&commitments, proofs, carried, &tags), verdict);
        }
        let short = joined(
            &commitments,
            PrivateProofs::Owned(&proofs[1..]),
            carried,
            &tags,
        );
        assert!(short == malformed && quiet.get());
        assert_eq!(verify(&proof, carried, &tags), Ok(()));
        let refused = verify(&proof, carried, &tags[1..]);
        assert!(matches!(
            refused,
            Err(WhirError::Shape {
                part: WhirPart::Levels,
                ..
            })
        ));
        let refused = verify(&proof, &carried[1..], &tags);
        assert!(matches!(
            refused,
            Err(WhirError::Shape {
                part: WhirPart::LaneValues,
                ..
            })
        ));
        let tampers: [fn(&mut BaseClose); 5] = [
            |base| base.scalars[0] += F128::one(),
            |base| base.scalars[1] += F128::one(),
            |base| base.h += F128::one(),
            |base| base.masked[0] += F128::one(),
            |base| base.overflow[0] += F128::one(),
        ];
        for tamper in tampers {
            let mut changed = proof.clone();
            let message = changed.levels.last_mut().map(|level| &mut level.message);
            if let Some(WhirLevelMessage::Base(close)) = message {
                tamper(close);
            }
            assert!(verify(&changed, carried, &tags).is_err());
        }
        let mut changed = proof.clone();
        changed.closing_rounds[levels[levels.len() - 1].1 - 1][1] += F128::one();
        assert_eq!(
            verify(&changed, carried, &tags),
            Err(WhirError::ClosingIdentityMismatch)
        );
        if last {
            let mut long = proof.clone();
            let digest = long.levels[0].digests[0];
            long.levels[0].digests.push(digest);
            called.set(false);
            assert_eq!(
                verify(&long, carried, &tags),
                Err(WhirError::Shape {
                    part: WhirPart::Digests,
                    expected: 6,
                    actual: 7,
                })
            );
            assert!(quiet.get() && !called.get());
        }

        let opened = |later: Vec<FreshLevel>, weight: usize| {
            let (mut committed, mut prover) = commit(1);
            let one_hot = (0..weight).map(|i| F128::from_raw((i + 1 == weight).into()));
            let packing = |_, _| Ok(one_hot.clone().collect());
            let members = vec![(committed.remove(0).1, later)];
            open_private(members, packing, &mut prover).err()
        };
        assert_eq!(
            opened(fresh(&mut rng), prefix + 1),
            Some(WhirError::Shape {
                part: WhirPart::LaneValues,
                expected: prefix,
                actual: prefix + 1,
            })
        );
        if !last {
            assert!(matches!(
                opened(Vec::new(), 0),
                Some(WhirError::Shape {
                    part: WhirPart::Levels,
                    ..
                })
            ));
            let mut short = fresh(&mut rng);
            short[0].masks.truncate(1);
            assert!(matches!(
                opened(short, 0),
                Some(WhirError::Shape {
                    part: WhirPart::LaneValues,
                    ..
                })
            ));
            let mut unmasked = fresh(&mut rng);
            unmasked[0].tree.base_mask = None;
            assert_eq!(
                opened(unmasked, 0),
                Some(WhirError::UnsupportedExtras { level: 1 })
            );
            let next = schedule.private_level(1).unwrap().unwrap();
            let mut weight = vec![F128::zero(); next.values()];
            let values = weight.clone();
            for positions in [&[0, 0][..], &[]] {
                let (mut transcript, entry) = (prover.fork(), (&schedule, 1));
                let entered = enter_private_level(
                    &mut transcript,
                    entry,
                    &values,
                    &mut weight,
                    Some(pads),
                    positions,
                );
                assert_eq!(entered.err(), Some(WhirError::Positions { level: 0 }));
                assert_eq!(transcript.events(), prover.events());
            }
        }
        previous = state.pads().cloned();
    }
    let wide = 1usize << (usize::BITS - 3);
    assert!([(3, wide), (usize::BITS as usize, 0)]
        .into_iter()
        .all(|(k, m)| MaskWeight::new(k, m, 8, false).is_none()));
}
