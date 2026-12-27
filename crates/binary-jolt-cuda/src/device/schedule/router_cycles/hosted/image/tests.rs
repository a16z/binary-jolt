#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use super::super::{equality, HostedCyclesCapacity, HostedCyclesProgram, Relation};
use super::carryless::{private_link_bank_bytes, BinaryImageWeights};
use super::*;
use binary_jolt_arith::{FamilyKind, Mode};
use binary_jolt_isa::GfPairWords;
use binary_jolt_verifier::points::{eq_index, WordLift};
use jolt_field::Field;

const CYCLES: usize = 1 << 14;

fn value(i: usize) -> F128 {
    packed(i as u64 + 1, 7 * i as u64)
}

fn lanes(cycles: &[usize]) -> impl Iterator<Item = F128> + '_ {
    cycles.chunks(LANES).map(|lanes| {
        let lanes = lanes.iter().enumerate();
        F128::from_raw(lanes.map(|(i, &cycle)| (cycle as u128) << (32 * i)).sum())
    })
}

// keep: (c) split uploads reconstruct a flat device image, with shared cycle
// indices for pushed reads and distinct weights on identical sorted support.
#[test]
fn split_fills_match_the_flat_image() {
    let lift: Vec<_> = (0..5).map(value).collect();
    let rows = [BytecodeRow {
        imm: 9,
        ..BytecodeRow::default()
    }];
    let map: Vec<_> = (0..9001).map(|i| CYCLES - 1 - i).collect();
    let entries: Vec<_> = (0..260)
        .map(|i| (i * 2, i as u64 + 1))
        .chain([(CYCLES - 1, 13)])
        .collect();
    let support: Vec<_> = (0..9003).map(|i| (i + i / 3, value(i))).collect();
    let weights = SparseCycleColumn::new(14, support.clone()).unwrap();
    let second_values: Vec<_> = (0..support.len())
        .map(|i| value(i + support.len()))
        .collect();
    let second = SparseCycleColumn::new(
        14,
        support
            .iter()
            .zip(&second_values)
            .map(|(&(cycle, _), &value)| (cycle, value))
            .collect(),
    )
    .unwrap();

    let mut image = Builder::new(CYCLES, lift.clone(), rows.len());
    let sparse = CycleColumnSpec::Sparse {
        cycles: CYCLES,
        entries: &entries,
    };
    let projections = vec![
        image.projection(sparse, LIFT).unwrap().unwrap(),
        image.weights(&weights).unwrap(),
        image.weights(&second).unwrap(),
    ];
    let windows = vec![(1, 3), (4, 0), (7, 8190)];
    let at = image.pushed_cycles(&map, windows.clone()).unwrap();
    let full = image.pushed_cycles(&map, vec![(0, map.len())]).unwrap();
    let len = image.len;
    assert_eq!(image.pushed_cycles(&map, windows.clone()).unwrap(), at);
    let coverage = image.unit_weights(&map).unwrap();
    assert_eq!(
        coverage,
        descriptor(UNIT_WEIGHTS, map.len() as u32, u64::from(full))
    );
    assert_eq!(image.len, len);
    let scale = value(17);
    let scaled = image.push(Source::Scaled(&second_values, scale));
    let image = image.finish(projections.clone(), vec![value(3), coverage], 1);

    let offsets = |cycles: &[usize]| {
        let offsets = (0..=CYCLES / BUCKET_CYCLES)
            .map(|bucket| {
                cycles
                    .iter()
                    .take_while(|&&cycle| cycle < bucket * BUCKET_CYCLES)
                    .count()
            })
            .chain([cycles.len(); LANES - 1])
            .collect::<Vec<_>>();
        lanes(&offsets).collect::<Vec<_>>()
    };
    let mut flat = lift;
    assert_eq!(fetched(&rows[0]), packed(9, 0));
    assert_eq!(
        projections[0],
        descriptor(
            SPARSE_WORD | LIFT | BUCKETED,
            entries.len() as u32,
            (META_FIELDS + flat.len()) as u64
        )
    );
    flat.extend(
        entries
            .iter()
            .map(|&(cycle, word)| packed(cycle as u64, word)),
    );
    flat.extend(offsets(
        &entries.iter().map(|&(cycle, _)| cycle).collect::<Vec<_>>(),
    ));
    let (cycles, values): (Vec<_>, Vec<_>) = support.into_iter().unzip();
    let weights_at = META_FIELDS + flat.len();
    flat.extend(lanes(&cycles));
    flat.extend(offsets(&cycles));
    let values_at = META_FIELDS + flat.len();
    assert_eq!(
        projections[1],
        Builder::weighted(values.len(), weights_at as u32, values_at, BUCKETED).unwrap()
    );
    flat.extend(values);
    let values_at = META_FIELDS + flat.len();
    assert_eq!(
        projections[2],
        Builder::weighted(second_values.len(), weights_at as u32, values_at, BUCKETED).unwrap()
    );
    flat.extend_from_slice(&second_values);
    assert_eq!(META_FIELDS + flat.len(), at as usize);
    flat.extend(lanes(&[&map[1..4], &map[7..8197]].concat()));
    assert_eq!(META_FIELDS + flat.len(), full as usize);
    flat.extend(lanes(&map));
    assert_eq!(META_FIELDS + flat.len(), scaled);
    flat.extend(second_values.iter().map(|&field| field * scale));
    let tables = (META_FIELDS + flat.len()) as u64;
    let meta = [packed(tables, 3), packed(tables + 3, 2), packed(1, 1)];
    flat.extend(projections);
    flat.extend([value(3), coverage]);
    let flat = [&meta[..], &flat].concat();

    for slot in [1, 1021, FILL + 3, flat.len()] {
        let mut out = vec![value(0); flat.len()];
        for (i, fields) in out.chunks_mut(slot).enumerate() {
            image.fill(i * slot, fields).unwrap();
        }
        assert!(out == flat, "slots of {slot} fields");
    }
    assert!(image.fill(1, &mut vec![value(0); flat.len()]).is_err());
}

// keep: (a) host data that names a cycle outside the trace or a record outside
// its map never reaches the device.
#[test]
fn foreign_cycles_and_records_are_refused() {
    let map = [0, 1, CYCLES];
    let mut image = Builder::new(CYCLES, Vec::new(), 0);
    assert!(image.pushed_cycles(&map, vec![(0, 2)]).is_ok());
    for span in [(0, 3), (2, 1), (2, 2), (4, 0)] {
        assert!(image.pushed_cycles(&map, vec![span]).is_err(), "{span:?}");
    }
    for entries in [&[(1, 0), (1, 0)][..], &[(2, 0), (1, 0)], &[(CYCLES, 0)]] {
        let sparse = CycleColumnSpec::Sparse {
            cycles: CYCLES,
            entries,
        };
        assert!(image.projection(sparse, 0).is_err(), "{entries:?}");
    }
}

// keep: (c) the folded weight opening gives the record-order endpoint even
// when multiple record ranks point to the same cycle.
#[test]
fn weight_endpoint_uses_folded_cycle_weights() {
    let draws = [value(5), value(7), value(11)];
    let records = [(3, value(1)), (0, value(2)), (3, value(3)), (7, value(4))];
    let alpha = value(31);
    let mut weights = SparseCycleColumn::new(
        draws.len(),
        records
            .iter()
            .map(|&(cycle, weight)| (cycle, alpha * weight))
            .collect(),
    )
    .unwrap();
    let mut builder = Builder::new(1 << draws.len(), Vec::new(), 0);
    let offset = builder.len;
    let opening = CycleWeightOpening {
        column: 1,
        inverse: alpha.inverse().unwrap(),
    };
    assert!(builder.weight_endpoint(opening, 1).is_err());
    let endpoint = builder.weight_endpoint(opening, 2).unwrap();
    assert_eq!(endpoint, descriptor(WEIGHT_ENDPOINT, 3, offset as u64));
    let image = builder.finish(Vec::new(), vec![endpoint], 1);
    let mut inverse = [value(0)];
    image.fill(offset, &mut inverse).unwrap();

    let one = F128::from_raw(1);
    let expected: F128 = records
        .iter()
        .map(|&(cycle, weight)| {
            draws.iter().enumerate().fold(weight, |term, (bit, &r)| {
                term * if cycle & (1 << bit) == 0 { one + r } else { r }
            })
        })
        .sum();
    for draw in draws {
        weights.bind(draw).unwrap();
    }
    assert_eq!(inverse[0] * weights.value().unwrap(), expected);
}

// keep: (c) Zbc endpoints weight by record rank across bucket and packed flavour boundaries
#[test]
fn carryless_image_matches_record_order() {
    let rows = [BytecodeRow::default()];
    let r_bit = (1..7).map(value).collect::<Vec<_>>();
    for (rounds, live) in [(0, 0), (0, 1), (2, 3), (7, 99), (7, 128)] {
        let challenges = BinaryImageWeights {
            alpha: (7..12).map(value).collect(),
            r_link: (12..12 + rounds).map(value).collect(),
        };
        let calls: Vec<_> = (0..live).map(|i| (7 * i + 3, (i % 3) as u8)).collect();
        let capacity = HostedCyclesCapacity::carryless(10, rows.len(), 1 << rounds).unwrap();
        let program =
            HostedCyclesProgram::carryless(10, &rows, &r_bit, &challenges, &calls).unwrap();
        assert_eq!(program.geometry.relation, Relation::Carryless);
        assert_eq!((capacity.columns, program.wire_fields()), (6, 5));
        if live == 1 << rounds {
            assert_eq!(program.image.len(), capacity.input_fields);
        }
        let mut image = vec![value(0); program.image.len()];
        program.image.fill(0, &mut image).unwrap();
        let endpoints = image[1].to_raw() as usize;
        assert_eq!(image[endpoints + 3], descriptor(SOURCE_ENDPOINT, 6, 0));
        let indices = (image[endpoints + 4].to_raw() >> 64) as usize;
        assert_eq!(
            image[endpoints + 4],
            descriptor(UNIT_WEIGHTS, live as u32, indices as u64)
        );
        for (rank, &(cycle, flavour)) in calls.iter().enumerate() {
            let row = image[indices + rank / 4].to_raw() >> (32 * (rank % 4));
            assert_eq!(row as u32 as usize, cycle);
            let expected = eq_index(&challenges.r_link, rank).unwrap();
            for f in 0..3 {
                let base = (image[endpoints + f].to_raw() >> 96) as usize;
                let meta = image[base].to_raw();
                let bits = meta as u32;
                let tags = (meta >> 32) as u32 as usize;
                let eq = (meta >> 64) as usize;
                let tag = (image[tags + rank / 64].to_raw() >> (2 * (rank % 64))) as usize & 3;
                let weight = image[base + 1 + tag]
                    * image[eq + (rank & ((1 << bits) - 1))]
                    * image[eq + (1 << bits) + (rank >> bits)];
                assert_eq!(
                    weight,
                    if f == usize::from(flavour) {
                        expected
                    } else {
                        F128::from_raw(0)
                    }
                );
            }
        }
        for invalid in [&[(1024, 0)][..], &[(1, 3)], &[(3, 2), (3, 1)]] {
            assert!(
                HostedCyclesProgram::carryless(10, &rows, &r_bit, &challenges, invalid).is_err()
            );
        }
    }
}

// keep: (c) GF link images match record order, sparse high projections, and the direct GF polynomial
#[test]
fn gf_image_matches_record_order_and_direct_evaluation() {
    let rows = [BytecodeRow::default()];
    let r_bit = (1..7).map(value).collect::<Vec<_>>();
    let lift = WordLift::new(&r_bit).unwrap();
    for (rounds, live) in [(0, 1), (2, 3), (7, 99), (7, 128)] {
        let log_t = 10;
        let challenges = BinaryImageWeights {
            alpha: (7..15).map(value).collect(),
            r_link: (15..15 + rounds).map(value).collect(),
        };
        let calls: Vec<_> = (0..live).map(|i| (7 * i + 3, (i % 3) as u8)).collect();
        let pairs: Vec<_> = calls
            .iter()
            .enumerate()
            .map(|(i, &(cycle, _))| GfPairWords {
                cycle: cycle as u64,
                rs1_hi: if i == 1 { 0 } else { (i as u64 + 1) * 0x101 },
                rs2_hi: (i as u64 + 1) * 0x203,
                rd_hi_pre: (i as u64 + 1) * 0x405,
                rd_hi_post: 0,
            })
            .collect();
        let capacity = HostedCyclesCapacity::gf(log_t, rows.len(), 1 << rounds).unwrap();
        let program =
            HostedCyclesProgram::gf(log_t, &rows, &r_bit, &challenges, &calls, &pairs).unwrap();
        assert_eq!(program.geometry.relation, Relation::Carryless);
        assert_eq!((capacity.columns, program.wire_fields()), (9, 8));
        assert!(program.image.len() <= capacity.input_fields);

        let mut image = vec![value(0); program.image.len()];
        program.image.fill(0, &mut image).unwrap();
        let projs = image[0].to_raw() as usize;
        let endpoints = image[1].to_raw() as usize;
        assert_eq!(image[endpoints + 3], descriptor(SOURCE_ENDPOINT, 6, 0));
        assert_eq!(image[endpoints + 4], descriptor(SOURCE_ENDPOINT, 12, 0));
        assert_eq!(image[endpoints + 5], descriptor(SOURCE_ENDPOINT, 14, 0));
        assert_eq!(image[endpoints + 6], descriptor(SOURCE_ENDPOINT, 16, 0));
        let indices = (image[endpoints + 7].to_raw() >> 64) as usize;
        assert_eq!(
            image[endpoints + 7],
            descriptor(UNIT_WEIGHTS, live as u32, indices as u64)
        );

        let r3: Vec<F128> = (40..40 + log_t).map(value).collect();
        let eq_r3 = equality(&r3);
        let rs1: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 17 + 5).collect();
        let rs2: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 29 + 7).collect();
        let rd_pre: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 43 + 11).collect();
        let inc: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 61 + 13).collect();
        let imm: Vec<u64> = (0..1 << log_t).map(|c| c as u64 * 73 + 19).collect();
        let mut advice = vec![false; 1 << log_t];
        for &(cycle, _) in &calls {
            advice[cycle] = true;
        }
        let mut high_cols: [Vec<u64>; 3] = std::array::from_fn(|_| vec![0u64; 1 << log_t]);
        for pair in &pairs {
            let c = pair.cycle as usize;
            high_cols[0][c] = pair.rs1_hi;
            high_cols[1][c] = pair.rs2_hi;
            high_cols[2][c] = pair.rd_hi_pre;
        }
        let mle_word = |words: &[u64]| -> F128 {
            words
                .iter()
                .zip(&eq_r3)
                .map(|(&w, &e)| lift.evaluate(w) * e)
                .sum()
        };
        let eval_weight = |desc: F128| -> F128 {
            let base = (desc.to_raw() >> 96) as usize;
            let meta = image[base].to_raw();
            let bits = meta as u32;
            let tags = (meta >> 32) as u32 as usize;
            let eq = (meta >> 64) as usize;
            (0..live)
                .map(|rank| {
                    let row = image[indices + rank / 4].to_raw() >> (32 * (rank % 4));
                    let cycle = row as u32 as usize;
                    let tag = (image[tags + rank / 64].to_raw() >> (2 * (rank % 64))) as usize & 3;
                    let w = image[base + 1 + tag]
                        * image[eq + (rank & ((1 << bits) - 1))]
                        * image[eq + (1 << bits) + (rank >> bits)];
                    w * eq_r3[cycle]
                })
                .sum()
        };
        let source_openings = [
            mle_word(&rs1),
            mle_word(&rs2),
            mle_word(&rd_pre),
            mle_word(&inc),
            advice
                .iter()
                .zip(&eq_r3)
                .filter_map(|(&a, &e)| a.then_some(e))
                .sum(),
            mle_word(&imm),
            mle_word(&high_cols[0]),
            mle_word(&high_cols[1]),
            mle_word(&high_cols[2]),
        ];
        let image_final: F128 = (0..9)
            .map(|col| source_openings[col] * eval_weight(image[projs + 2 * col + 1]))
            .sum();

        let [a, b, c, lane, code, h0, h1, h2]: [F128; 8] =
            challenges.alpha.as_slice().try_into().unwrap();
        let [rs1, rs2, pre, inc, advice, imm, rs1_hi, rs2_hi, pre_hi] = source_openings;
        let expected: F128 = calls
            .iter()
            .enumerate()
            .map(|(rank, &(cycle, flavour))| {
                let low = match flavour {
                    0 => a * rs1 + b * rs2 + c * (pre + inc),
                    1 => a * rs1 + b * rs2 + c * inc,
                    _ => a * pre + b * rs1 + c * (rs2 + pre + inc),
                };
                let high = if flavour == 2 {
                    h0 * pre_hi + h1 * rs1_hi + h2 * rs2_hi
                } else {
                    h0 * rs1_hi + h1 * rs2_hi + h2 * pre_hi
                };
                let tag = lift.evaluate(u64::from(Mode::Gf(flavour).code()));
                let weight = eq_index(&challenges.r_link, rank).unwrap() * eq_r3[cycle];
                weight * (low + high + lane * advice + code * (imm + tag * advice))
            })
            .sum();
        assert_eq!(image_final, expected, "rounds {rounds} live {live}");
        for flavour in 0..3 {
            let expected: F128 = calls
                .iter()
                .enumerate()
                .filter(|(_, (_, tag))| usize::from(*tag) == flavour)
                .map(|(rank, &(cycle, _))| {
                    eq_index(&challenges.r_link, rank).unwrap() * eq_r3[cycle]
                })
                .sum();
            assert_eq!(eval_weight(image[endpoints + flavour]), expected);
        }

        // Reject mismatched pair count or cycle order.
        if !pairs.is_empty() {
            assert!(HostedCyclesProgram::gf(
                log_t,
                &rows,
                &r_bit,
                &challenges,
                &calls,
                &pairs[..pairs.len() - 1],
            )
            .is_err());
            let mut wrong = pairs.clone();
            wrong[0].cycle ^= 1;
            assert!(
                HostedCyclesProgram::gf(log_t, &rows, &r_bit, &challenges, &calls, &wrong).is_err()
            );
        }
    }
}

// keep: (b) private link bank sizing includes sparse folded parent key bytes even when live reaches capacity
#[test]
fn private_link_bank_bytes_includes_sparse_parent_keys() {
    // Edge case: log_t = 10, depth = 4, 64 GF calls occupying 63 parents at level 4
    // requires 63 * (16 * 7 + 4) + 32 * (16 * 7) = 7,308 + 3,584 = 10,892 bytes (not 10,752).
    let gf_64 = private_link_bank_bytes(10, FamilyKind::GfMultiply, 64, 4).unwrap();
    let required_63_parents = 63 * (16 * 7 + 4) + 32 * (16 * 7);
    assert_eq!(required_63_parents, 10_892);
    assert!(gf_64 >= required_63_parents, "got {gf_64}");
    assert_eq!(gf_64, 63 * (16 * 7 + 4) + 31 * (16 * 7 + 4));

    // When pigeonhole forces full density at both levels (live > 1024 - 16), key bytes drop to zero.
    let gf_full = private_link_bank_bytes(10, FamilyKind::GfMultiply, 1024, 4).unwrap();
    assert_eq!(gf_full, 64 * (16 * 7) + 32 * (16 * 7));

    // Carryless edge case at capacity and invalid inputs.
    let cl_64 = private_link_bank_bytes(10, FamilyKind::CarrylessMultiply, 64, 4).unwrap();
    assert_eq!(cl_64, 63 * (16 * 4 + 4) + 31 * (16 * 4 + 4));
    assert_eq!(
        private_link_bank_bytes(4, FamilyKind::GfMultiply, 16, 4).unwrap(),
        0
    );
    assert!(private_link_bank_bytes(10, FamilyKind::Keccak, 1, 4).is_err());
    assert!(private_link_bank_bytes(10, FamilyKind::GfMultiply, 1025, 4).is_err());
}

// keep: (c) compact projected gather images match Omega endpoints and combined
// per-cycle weights across multi-row tables, duplicate cycles, collapse, and joins.
#[test]
fn projected_gather_image_matches_omega_and_fits_budget() {
    use binary_jolt_verifier::bitz::bridge::claims::{SourceGather, SourceId};
    use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};

    let log_t = 6;
    let cycles = 1usize << log_t;
    let r_bit: Vec<F128> = (1..7).map(value).collect();
    let r_cycle: Vec<F128> = (20..20 + log_t).map(value).collect();
    let eq_cycle = equality(&r_cycle);

    // Registration 0 (live = 5, duplicate cycle 2): multi-row Word table (low_log=2) + word_window.
    let rec0 = vec![2, 7, 2, 19, 63];
    let p_multi = vec![value(30), value(31)];
    let table4: Vec<F128> = (0..4 * 64).map(|i| value(100 + i)).collect();
    let t_multi = OmegaTensor::new(0, p_multi, TableBits::Word, table4)
        .unwrap()
        .scaled(value(41));
    let word_pt: [F128; 6] = std::array::from_fn(|i| value(50 + i));
    let t_word = OmegaTensor::word_window(0, vec![value(60), value(61), value(62)], &word_pt)
        .unwrap()
        .scaled(value(43));
    let omega0 = Omega::tensors(vec![t_multi, t_word]).unwrap();
    let omega1 = Omega::tensors(vec![OmegaTensor::scalar_window(
        0,
        vec![value(70), value(71), value(72)],
    )
    .unwrap()])
    .unwrap();
    let gather0 = SourceGather {
        source: SourceId::RdOut,
        omega: omega0.clone(),
        value: F128::zero(),
    };
    let gather1 = SourceGather {
        source: SourceId::Rs1Value,
        omega: omega1.clone(),
        value: F128::zero(),
    };
    let alpha0 = value(11);
    let alpha1 = F128::zero();

    // Registration 1 (live = 3, 4 distinct points -> triggers tiny-interval single-term collapse).
    let rec1 = vec![5, 11, 41];
    let tiny_tensors: Vec<_> = (0..4)
        .map(|k| {
            OmegaTensor::scalar_window(0, vec![value(80 + 2 * k), value(81 + 2 * k)])
                .unwrap()
                .scaled(value(90 + k))
        })
        .collect();
    let omega_tiny = Omega::tensors(tiny_tensors).unwrap();
    let gather2 = SourceGather {
        source: SourceId::RdOut,
        omega: omega_tiny.clone(),
        value: F128::zero(),
    };
    let alpha2 = value(13);

    // Unprojected sibling weights: shares col 0 (RdOut) and owns col 2 (Rs2Value).
    let w_s_rd = SparseCycleColumn::new(log_t, vec![(2, value(201)), (9, value(202))]).unwrap();
    let w_s_rs2 = SparseCycleColumn::new(log_t, vec![(15, value(203))]).unwrap();

    let mut builder = Builder::new(cycles, Vec::new(), 0);
    // Pass 1: compile all projected gathers before pushing record_cycles (keeps 26-bit offsets small).
    let c0 = builder
        .compile_projected_gather(&gather0, alpha0, &r_bit, rec0.len(), Some(0))
        .unwrap();
    let c1 = builder
        .compile_projected_gather(&gather1, alpha1, &r_bit, rec0.len(), Some(1))
        .unwrap();
    let c2 = builder
        .compile_projected_gather(&gather2, alpha2, &r_bit, rec1.len(), Some(0))
        .unwrap();
    let c_empty = builder
        .compile_projected_gather(&gather2, alpha2, &r_bit, 0, Some(0))
        .unwrap();

    // Pass 2: push packed cycle maps once, finish gathers, share cycle maps with coverage endpoints.
    let cyc_off0 = builder.pushed_cycles(&rec0, vec![(0, rec0.len())]).unwrap();
    let cyc_off1 = builder.pushed_cycles(&rec1, vec![(0, rec1.len())]).unwrap();
    let ep0 = builder.finish_projected_gather(c0, cyc_off0).unwrap();
    let ep1 = builder.finish_projected_gather(c1, cyc_off0).unwrap();
    let ep2 = builder.finish_projected_gather(c2, cyc_off1).unwrap();
    let ep_empty = builder.finish_projected_gather(c_empty, cyc_off1).unwrap();
    let cov0 = builder.unit_weights(&rec0).unwrap();
    let cov1 = builder.unit_weights(&rec1).unwrap();

    let sparse_rd = builder.weights(&w_s_rd).unwrap();
    let sparse_rs2 = builder.weights(&w_s_rs2).unwrap();
    let wt0 = builder.projected_weight(vec![sparse_rd]).unwrap();
    let wt1 = zero_descriptor();
    let wt2 = sparse_rs2;

    let dummy_src = zero_descriptor();
    let built = builder.finish(
        vec![dummy_src, wt0, dummy_src, wt1, dummy_src, wt2],
        vec![ep0, ep1, ep2, ep_empty, cov0, cov1],
        4,
    );

    let mut image = vec![F128::zero(); built.len()];
    built.fill(0, &mut image).unwrap();
    let projs_off = image[0].to_raw() as usize;
    let eps_off = image[1].to_raw() as usize;

    let eval_term = |folded_packed: u32, eq_packed: u32, coeff: F128, local: usize| -> F128 {
        let mut w = coeff;
        let low_log = ((folded_packed >> 26) & 31) as usize;
        if folded_packed >> 31 != 0 {
            let off = (folded_packed & 0x03ff_ffff) as usize;
            w *= image[off + (local & ((1 << low_log) - 1))];
        }
        if eq_packed >> 31 != 0 {
            let off = (eq_packed & 0x03ff_ffff) as usize;
            let lo_bits = ((eq_packed >> 26) & 31) as usize;
            let split = 1usize << lo_bits;
            let high = local >> low_log;
            w *= image[off + (high & (split - 1))] * image[off + split + (high >> lo_bits)];
        }
        w
    };
    let eval_gather = |desc: F128| -> (u32, u32, F128, F128, Vec<F128>) {
        let lo = desc.to_raw() as u64;
        let hi = (desc.to_raw() >> 64) as u64;
        assert_eq!((lo & 255) as u32, PROJECTED_GATHER);
        let terms_count = ((lo >> 8) & 0x00ff_ffff) as usize;
        let cycles_off = (lo >> 32) as u32;
        let terms_off = hi as u32 as usize;
        let col = (hi >> 32) as u32;
        let alpha = image[terms_off - 1];
        let mut by_cycle = vec![F128::zero(); cycles];
        for t in 0..terms_count {
            let w0 = image[terms_off + 2 * t].to_raw();
            let coeff = image[terms_off + 2 * t + 1];
            let start = w0 as u32 as usize;
            let len = (w0 >> 32) as u32 as usize;
            let folded_packed = (w0 >> 64) as u32;
            let eq_packed = (w0 >> 96) as u32;
            for local in 0..len {
                let r = start + local;
                let cyc =
                    (image[cycles_off as usize + r / 4].to_raw() >> (32 * (r % 4))) as u32 as usize;
                by_cycle[cyc] += eval_term(folded_packed, eq_packed, coeff, local);
            }
        }
        let endpoint: F128 = by_cycle.iter().zip(&eq_cycle).map(|(&w, &e)| w * e).sum();
        (cycles_off, col, alpha, endpoint, by_cycle)
    };
    let ref_omega_by_cycle = |omega: &Omega, rec: &[usize]| -> Vec<F128> {
        let mut by_cycle = vec![F128::zero(); cycles];
        for tensor in omega.table_tensors() {
            let folded = tensor.fold_bits(&r_bit).unwrap();
            let start = tensor.start();
            let end = (start + (1 << tensor.local_log())).min(rec.len());
            let low_log = tensor.low_log();
            for r in start..end {
                let local = r - start;
                let eq_h = eq_index(tensor.point(), local >> low_log).unwrap();
                by_cycle[rec[r]] += folded[local & ((1 << low_log) - 1)] * eq_h;
            }
        }
        by_cycle
    };

    let (got_cyc0_a, col0, a0, end0, by_cyc0) = eval_gather(image[eps_off]);
    let (got_cyc0_b, col1, a1, end1, by_cyc1) = eval_gather(image[eps_off + 1]);
    let (got_cyc1, col2, a2, end2, by_cyc2) = eval_gather(image[eps_off + 2]);
    let ref0 = ref_omega_by_cycle(&omega0, &rec0);
    let ref1 = ref_omega_by_cycle(&omega1, &rec0);
    let ref2 = ref_omega_by_cycle(&omega_tiny, &rec1);

    assert_eq!(
        (got_cyc0_a, got_cyc0_b, got_cyc1),
        (cyc_off0, cyc_off0, cyc_off1)
    );
    assert_eq!((col0, col1, col2), (0, u32::MAX, 0));
    assert_eq!((a0, a1, a2), (alpha0, F128::zero(), alpha2));
    assert_eq!(by_cyc0, ref0);
    assert_eq!(by_cyc1, ref1);
    assert_eq!(by_cyc2, ref2);
    assert_eq!(
        end0,
        ref0.iter()
            .zip(&eq_cycle)
            .map(|(&w, &e)| w * e)
            .sum::<F128>()
    );
    assert_eq!(
        end1,
        ref1.iter()
            .zip(&eq_cycle)
            .map(|(&w, &e)| w * e)
            .sum::<F128>()
    );
    assert_eq!(
        end2,
        ref2.iter()
            .zip(&eq_cycle)
            .map(|(&w, &e)| w * e)
            .sum::<F128>()
    );

    // Tiny interval on registration 1 collapsed into 1 single ProjectedTerm.
    assert_eq!(((image[eps_off + 2].to_raw() as u64 >> 8) & 0x00ff_ffff), 1);
    // Empty live prefix produced ZERO.
    assert_eq!((image[eps_off + 3].to_raw() as u64 & 255) as u32, ZERO);

    // Cached coverage UNIT_WEIGHTS shares the exact packed record_cycles offset.
    assert_eq!(
        image[eps_off + 4],
        descriptor(UNIT_WEIGHTS, rec0.len() as u32, u64::from(cyc_off0))
    );
    assert_eq!(
        image[eps_off + 5],
        descriptor(UNIT_WEIGHTS, rec1.len() as u32, u64::from(cyc_off1))
    );

    // Column descriptors match joined layout: PROJECTED(1 sparse), ZERO, WEIGHTED.
    let raw_wt0 = image[projs_off + 1].to_raw();
    assert_eq!((raw_wt0 & 255) as u32, PROJECTED);
    assert_eq!((raw_wt0 >> 32) as u32, 1);
    assert_eq!((image[projs_off + 3].to_raw() & 255) as u32, ZERO);
    assert_eq!((image[projs_off + 5].to_raw() & 255) as u32, WEIGHTED);

    // Combined col 0 weights match alpha0 * ref0 + alpha2 * ref2 + sparse_rd at every cycle.
    let mut combined_col0: Vec<F128> = by_cyc0
        .iter()
        .zip(&by_cyc2)
        .map(|(&w0, &w2)| a0 * w0 + a2 * w2)
        .collect();
    combined_col0[2] += value(201);
    combined_col0[9] += value(202);
    for (c, ((&got, &r0), &r2)) in combined_col0.iter().zip(&ref0).zip(&ref2).enumerate() {
        let mut expected = alpha0 * r0 + alpha2 * r2;
        if c == 2 {
            expected += value(201);
        }
        if c == 9 {
            expected += value(202);
        }
        assert_eq!(got, expected, "cycle {c}");
    }
}
