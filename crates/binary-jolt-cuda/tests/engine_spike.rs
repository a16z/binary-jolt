//! Standalone Phase P2 go/no-go spike tests for the declaration-driven GPU
//! sumcheck batch engine (`binary_jolt_cuda::device::engine`).
//!
//! - CPU tests (non-ignored): validate declaration invariants, lower real
//!   `spartan.outer` and `memory.read` schedules across mask-63 and T20..T26
//!   shapes under both SHA3-256 and Keccak-256, and check pure-Rust field,
//!   Gruen, and protected-mask reference parity.
//! - Device tests (`--features cuda,test-utils -- --ignored`): verify 100%
//!   byte-identical `Run` receipts against CPU ground truth and existing device
//!   schedules for both `spartan.outer` (`RowsFirst` and `BitsLate`) and
//!   `memory.read` (`registers_read_checking` + `ram_read_checking` + optional
//!   `ram_output_check`), plus a side-by-side RTX 5090 timing harness.

#![expect(
    clippy::unwrap_used,
    reason = "integration tests assert fixture and parity invariants by panicking"
)]

use std::ops::Range;

use binary_jolt_arith::word_mask::WordMask;
use binary_jolt_arith::{Configuration, Layout};
use binary_jolt_cuda::device::engine::{
    batch_pad_weight, eval_spartan_outer_expr, gruen_step_no_at_one, itoh_tsujii_inv,
    less_than_point_cpu, memory_read_decl, protected_mask_cpu, spartan_outer_decl,
    summarize_memory_read_plan, summarize_outer_plan, BatchDecl, BindOrder, EvalDecl, Expr,
    LoweredSchedule, MemoryReadShape, OuterShape, PhaseDecl, PhaseKind, Strategy, SummandKind,
};
use binary_jolt_cuda::Shape;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::HostedRecorder;
use binary_jolt_transcript::schedule::{
    extract, BatchClaim, Channel, ClaimChannels, EndState, FieldSource, Op, RoundEncoding,
    RoundForm, Schedule, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::stages::memory::read::verify::{
    MemoryReadBatchInputClaims, MemoryReadBatchSumchecks,
};
use binary_jolt_verifier::stages::spartan::lane::{
    SpartanLaneBatchInputClaims, SpartanLaneBatchSumchecks, LANE_ROW_VARIABLES,
};
use jolt_field::{Field, One, Zero, F128};
use jolt_transcript::{protocol_tag, ProverState};
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;

fn rng_f128(rng: &mut ChaCha20Rng) -> F128 {
    let lo = u128::from(rng.next_u64());
    let hi = u128::from(rng.next_u64());
    F128::from_raw(lo | (hi << 64))
}

fn suite_transcript(suite: HashSuite, tag: &[u8]) -> ProverState<LaneKeccak> {
    let mut domain = Vec::with_capacity(tag.len() + 16);
    domain.extend_from_slice(match suite {
        HashSuite::Sha3_256 => b"sha3-256/",
        HashSuite::Keccak256 => b"keccak-256/",
    });
    domain.extend_from_slice(tag);
    let session = protocol_tag(&domain);
    let instance = protocol_tag(tag);
    ProverState::<LaneKeccak>::new(&session.into(), &instance)
}

fn build_outer_schedule_protocol(log_t: usize) -> (Schedule, Values) {
    let tau = vec![F128::zero(); LANE_ROW_VARIABLES + log_t];
    let batch = SpartanLaneBatchSumchecks::new(log_t, tau).unwrap();
    let mut blank = suite_transcript(HashSuite::Sha3_256, b"outer-geo");
    let challenges = batch.draw_challenges(&mut blank).unwrap();
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let degrees = batch.degree_schedule().unwrap();
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let recorder = HostedRecorder::new(ClaimRecorder::default(), Vec::new());
    let schedule = extract(
        recorder,
        channels,
        &degrees,
        &[F128::one(); 3],
        |rec, tape| {
            batch
                .begin_batch(&inputs, &challenges, rec, tape)
                .map(|(head, _)| head)
        },
    )
    .unwrap();
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    let claim_slot = schedule.batch_claim().unwrap().inputs.start;
    fields[claim_slot as usize] = Some(F128::zero());
    let mut values = Values::new(fields, Vec::new());
    values
        .mark_derived(schedule.batch_claim().unwrap().inputs)
        .unwrap();
    (schedule, values)
}

fn build_memory_read_schedule_protocol(
    log_t: usize,
    ram_bits: usize,
    has_output: bool,
) -> (Schedule, Values) {
    let config = Configuration::from_mask(63).unwrap();
    let layout = Layout::new_with_configuration(1, ram_bits, 0, config).unwrap();
    let mut batch = MemoryReadBatchSumchecks::for_geometry(log_t, &layout).unwrap();
    if !has_output {
        batch.ram_output_check = None;
    }
    let mut blank = suite_transcript(HashSuite::Sha3_256, b"mem-read-geo");
    let challenges = batch.draw_challenges(&mut blank).unwrap();
    let inputs = MemoryReadBatchInputClaims {
        registers_read_checking: Default::default(),
        ram_read_checking: Default::default(),
        ram_output_check: has_output.then(Default::default),
    };
    let degrees = batch.degree_schedule().unwrap();
    let outputs = if has_output { 7 } else { 6 };
    let channels = ClaimChannels {
        inputs: Channel::Private,
        outputs: Channel::Public,
    };
    let schedule = extract(
        ClaimRecorder::default(),
        channels,
        &degrees,
        &vec![F128::one(); outputs],
        |rec, tape| {
            batch
                .begin_batch(&inputs, &challenges, rec, tape)
                .map(|(head, _)| head)
        },
    )
    .unwrap();
    let n_members = if has_output { 3 } else { 2 };
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    let claim = schedule.batch_claim().unwrap();
    for m in 0..n_members {
        fields[(claim.inputs.start as usize) + m] = Some(F128::zero());
    }
    let mut values = Values::new(fields, Vec::new());
    values.mark_derived(claim.inputs).unwrap();
    (schedule, values)
}

fn build_synthetic_batch_schedule(decl: &BatchDecl, member_claims: &[F128]) -> (Schedule, Values) {
    let n_members = decl.members.len();
    assert_eq!(member_claims.len(), n_members);
    let total_rounds = decl.total_rounds();
    let total_outputs: usize = decl.members.iter().map(|m| m.eval.count).sum();
    let coeff_start = n_members as u32;
    let draw_start = coeff_start + n_members as u32;
    let out_start = draw_start + total_rounds as u32;
    let total_fields = out_start + total_outputs as u32;

    let mut builder = Schedule::builder(total_fields, 0, 0);
    builder
        .push(Op::Absorb {
            channel: Channel::Private,
            values: ValueRange {
                start: 0,
                len: n_members as u32,
            },
            source: FieldSource::Slots,
        })
        .unwrap();
    builder
        .push(Op::Squeeze {
            into: ValueRange {
                start: coeff_start,
                len: n_members as u32,
            },
        })
        .unwrap();
    for r in 0..total_rounds {
        let deg = usize::from(decl.joint_degree(r));
        builder
            .push(Op::AbsorbRound {
                round: r as u32,
                form: RoundForm::Plain { degree: deg },
                encoding: RoundEncoding::Private,
            })
            .unwrap();
        builder
            .push(Op::Squeeze {
                into: ValueRange {
                    start: draw_start + r as u32,
                    len: 1,
                },
            })
            .unwrap();
    }
    builder
        .push(Op::Absorb {
            channel: Channel::Public,
            values: ValueRange {
                start: out_start,
                len: total_outputs as u32,
            },
            source: FieldSource::Computed,
        })
        .unwrap();

    let claim = BatchClaim {
        inputs: ValueRange {
            start: 0,
            len: n_members as u32,
        },
        coefficients: ValueRange {
            start: coeff_start,
            len: n_members as u32,
        },
    };
    let schedule = builder.build(Some(claim)).unwrap();
    let mut fields = vec![None; total_fields as usize];
    for (i, &c) in member_claims.iter().enumerate() {
        fields[i] = Some(c);
    }
    let values = Values::new(fields, Vec::new());
    (schedule, values)
}

// keep: (e) soundness and shape invariants reject malformed batch declarations
#[test]
fn decl_validation_rejects_malformed_batches() {
    let empty = BatchDecl {
        name: "empty",
        members: Vec::new(),
    };
    assert!(empty.validate().is_err());

    let valid_outer = spartan_outer_decl(10, BindOrder::RowsFirst);
    assert!(valid_outer.validate().is_ok());

    let mut too_many = valid_outer.clone();
    let template = valid_outer.members[0].clone();
    too_many.members.push(template.clone());
    too_many.members.push(template.clone());
    too_many.members.push(template);
    assert!(too_many.validate().is_err());

    let mut addr_after_gruen = memory_read_decl(10, 5, 12, false, false);
    addr_after_gruen.members[0].phases.swap(0, 1);
    assert!(addr_after_gruen.validate().is_err());

    let mut bad_degree = spartan_outer_decl(10, BindOrder::RowsFirst);
    bad_degree.members[0].phases[0].degree = 2;
    assert!(bad_degree.validate().is_err());

    let mut bad_expr = spartan_outer_decl(10, BindOrder::RowsFirst);
    bad_expr.members[0].phases[1].expr = Expr::mul(
        Expr::eq_point(0, "tau"),
        Expr::mul(Expr::table(0, "a"), Expr::table(1, "b")),
    );
    assert!(bad_expr.validate().is_err());

    let mut zero_outputs = spartan_outer_decl(10, BindOrder::RowsFirst);
    zero_outputs.members[0].eval = EvalDecl {
        name: "empty",
        count: 0,
        requires_operand_claims: false,
        adds_io_extra: false,
    };
    assert!(zero_outputs.validate().is_err());

    let mut bad_kind = spartan_outer_decl(10, BindOrder::RowsFirst);
    bad_kind.members[0].phases[0] = PhaseDecl {
        name: "zero_rounds",
        rounds: 0,
        degree: 3,
        kind: PhaseKind::Gruen {
            summand: SummandKind::SpartanOuter,
            decoded_rounds: 0,
        },
        strategy: Strategy::OuterPackedRows,
        expr: bad_kind.members[0].phases[0].expr.clone(),
    };
    assert!(bad_kind.validate().is_err());
}

// keep: (a) public contract: real mask-63 and T20-T26 schedules lower and plan under both hash suites
#[test]
fn plan_shapes_outer_and_memory_read() {
    for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
        let t = suite_transcript(suite, b"plan-check");
        let start = EndState::capture(&t).unwrap();
        assert_eq!(start.lanes.len(), 25);
    }

    for &log_t in &[6usize, 10, 20, 22, 24, 26] {
        let (schedule, _values) = build_outer_schedule_protocol(log_t);
        for order in [BindOrder::RowsFirst, BindOrder::BitsLate] {
            let decl = spartan_outer_decl(log_t, order);
            let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
            let summary = summarize_outer_plan(&decl, &lowered, log_t);
            assert_eq!(summary.total_rounds, LANE_ROW_VARIABLES + log_t);
            assert_eq!(summary.readbacks, 1);
            assert!(summary.tail_rounds > 0);
            assert!(summary.estimated_launches < 40);

            if order == BindOrder::RowsFirst || log_t <= 16 {
                let mut shape = Shape::new(log_t as u32, 1, Vec::new());
                let outer_shape = OuterShape::declare(&mut shape, &lowered, log_t, order, 0..=0);
                assert!(
                    outer_shape.is_ok(),
                    "outer declare failed at log_t={log_t} order={order:?}"
                );
            }
        }
    }

    for &(log_t, ram_bits, has_output, has_protection) in &[
        (6usize, 8usize, true, true),
        (10, 14, false, true),
        (20, 20, true, true),
        (24, 22, true, false),
        (26, 25, true, true),
        (26, 25, false, true),
    ] {
        let (schedule, _values) = build_memory_read_schedule_protocol(log_t, ram_bits, has_output);
        let decl = memory_read_decl(log_t, 5, ram_bits, has_output, has_protection);
        let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
        let summary = summarize_memory_read_plan(&decl, &lowered, log_t, ram_bits, 5);
        assert_eq!(summary.total_rounds, ram_bits + log_t);
        assert_eq!(summary.readbacks, 1);
        assert!(summary.tail_rounds > 0);

        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let mem_shape = MemoryReadShape::declare(
            &mut shape,
            &lowered,
            log_t,
            5,
            ram_bits,
            1024,
            has_output,
            0..=0,
        );
        assert!(
            mem_shape.is_ok(),
            "memory_read declare failed at log_t={log_t} ram_bits={ram_bits}"
        );
    }

    // Also verify 6-bit register configuration lowering via synthetic schedule.
    let decl6 = memory_read_decl(12, 6, 14, true, true);
    let (sched6, _) = build_synthetic_batch_schedule(&decl6, &[F128::zero(); 3]);
    let lowered6 = LoweredSchedule::lower(&sched6, &decl6).unwrap();
    let summary6 = summarize_memory_read_plan(&decl6, &lowered6, 12, 14, 6);
    assert_eq!(summary6.total_rounds, 26);
    assert_eq!(decl6.members[0].offset, 8);
    assert_eq!(decl6.members[1].offset, 0);
    assert_eq!(decl6.members[2].offset, 0);
}

// keep: (c) ground-truth invariant: pure-Rust field inversion, Gruen reconstruction without at_one, pad weight, and protected WordMask parity
#[test]
fn pure_rust_field_and_gruen_reference_parity() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x5032_5350_494b_4501);
    assert_eq!(itoh_tsujii_inv(F128::zero()), F128::zero());
    assert_eq!(itoh_tsujii_inv(F128::one()), F128::one());
    for _ in 0..256 {
        let x = rng_f128(&mut rng);
        if x != F128::zero() {
            let inv = itoh_tsujii_inv(x);
            assert_eq!(inv, x.inverse().unwrap());
            assert_eq!(inv * x, F128::one());
        }
    }

    // Gruen reconstruction without at_one (tau != 0, tau == 0, scalar == 0).
    for case in 0..64 {
        let q0 = rng_f128(&mut rng);
        let q1 = rng_f128(&mut rng);
        let q_lead = rng_f128(&mut rng);
        let scalar = if case % 17 == 0 {
            F128::zero()
        } else {
            rng_f128(&mut rng)
        };
        let tau = if case % 7 == 0 {
            F128::zero()
        } else {
            rng_f128(&mut rng)
        };
        let r = rng_f128(&mut rng);

        // True unscaled polynomial p(X) = scalar * ((1 + tau) + X) * (q0 + (q0 + q1 + q_lead) X + q_lead X^2).
        let l0 = scalar * (F128::one() + tau);
        let b = q0 + q1 + q_lead;
        let expected_c0 = l0 * q0;
        let expected_c1 = l0 * b + scalar * q0;
        let expected_c2 = l0 * q_lead + scalar * b;
        let expected_c3 = scalar * q_lead;
        let claim = expected_c0 + (expected_c0 + expected_c1 + expected_c2 + expected_c3);
        let claim_direct = scalar * ((F128::one() + tau) * q0 + tau * q1);
        assert_eq!(claim, claim_direct);

        let at_one = (tau == F128::zero() || scalar == F128::zero()).then_some(q1);
        let [c0, c1, c2, c3] = gruen_step_no_at_one(q0, q_lead, at_one, claim, scalar, tau);
        assert_eq!(c0, expected_c0);
        assert_eq!(c1, expected_c1);
        assert_eq!(c2, expected_c2);
        assert_eq!(c3, expected_c3);
        let next_claim = c0 + r * (c1 + r * (c2 + r * c3));
        assert_eq!(
            next_claim,
            scalar * (F128::one() + tau + r) * (q0 + r * (b + r * q_lead))
        );

        // Verify `eval_spartan_outer_expr` matches `eq * (a * b + c)`.
        let a = rng_f128(&mut rng);
        let b_val = rng_f128(&mut rng);
        let c_val = rng_f128(&mut rng);
        assert_eq!(
            eval_spartan_outer_expr(scalar, a, b_val, c_val).unwrap(),
            scalar * (a * b_val + c_val)
        );
    }

    // Batch pad weight transition: weight * (1 + r).
    assert_eq!(
        batch_pad_weight(F128::from_raw(12345), F128::zero()),
        F128::from_raw(12345)
    );
    assert_eq!(
        batch_pad_weight(F128::from_raw(12345), F128::one()),
        F128::zero()
    );

    // Protected WordMask parity against binary_jolt_arith::word_mask::WordMask.
    let ranges: [Range<u64>; 3] = [0..3, 7..15, 29..41];
    let point: Vec<F128> = (0..6).map(|_| rng_f128(&mut rng)).collect();
    let gamma = rng_f128(&mut rng);
    let mut mask = WordMask::new(&ranges);
    for &p in &point {
        mask.bind_low(p);
    }
    assert_eq!(
        protected_mask_cpu(&point, &ranges, gamma, 0),
        gamma * mask.at_suffix(0)
    );
    assert_eq!(
        protected_mask_cpu(&point, &ranges, gamma, 1),
        gamma * mask.at_suffix(1)
    );

    // less_than_point_cpu parity against Boolean sum over `[0, bound)`.
    for bound in [0u64, 1, 5, 19, 32, 63, 64] {
        let mut expected = F128::zero();
        for k in 0..bound {
            let mut eq = F128::one();
            for (bit, &p) in point.iter().enumerate() {
                eq *= if ((k >> bit) & 1) == 0 {
                    F128::one() + p
                } else {
                    p
                };
            }
            expected += eq;
        }
        assert_eq!(less_than_point_cpu(&point, bound), expected);
    }
}

mod cpu_ref {
    use std::ops::Range;

    use binary_jolt_arith::word_mask::WordMask;
    use binary_jolt_cuda::device::engine::BindOrder;
    use binary_jolt_kernels::outer::lane_rows::{IrregularRows, IRREGULAR};
    use binary_jolt_transcript::schedule::{
        Failure, FieldSource, Op, OpSink, ProducerInputs, RoundMessage, Run, Schedule,
    };
    use binary_jolt_verifier::stages::spartan::lane::LANE_ROW_VARIABLES;
    use jolt_field::{One, Zero, F128};
    use rand_chacha::rand_core::{RngCore, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    use super::rng_f128;

    pub(crate) const LANE_ROWS: usize = 1 << LANE_ROW_VARIABLES;
    const THETA_4: F128 = F128::from_raw(1u128 << 4);
    pub(crate) const FLAG_RIGHT_KEY: u8 = 1;
    pub(crate) const FLAG_LESS_THAN: u8 = 2;
    pub(crate) const FLAG_ZERO: u8 = 8;
    pub(crate) const FLAG_CONST_A: u8 = 16;
    pub(crate) const FLAG_CONST_B: u8 = 32;

    /// LSB-first multilinear equality table: `point[k]` selects bit `k` of the index.
    pub(crate) fn eq_table_cpu(point: &[F128]) -> Vec<F128> {
        let mut table = vec![F128::one()];
        for &x in point {
            let one_minus_x = F128::one() + x;
            let half = table.len();
            table.resize(half * 2, F128::zero());
            for i in 0..half {
                let v = table[i];
                table[i] = v * one_minus_x;
                table[i + half] = v * x;
            }
        }
        table
    }

    pub(crate) fn lift_u64_cpu(lift: &[F128; 64], word: u64) -> F128 {
        let mut acc = F128::zero();
        for (bit, &weight) in lift.iter().enumerate() {
            if ((word >> bit) & 1) != 0 {
                acc += weight;
            }
        }
        acc
    }

    pub(crate) fn bind_low_cpu(table: &mut Vec<F128>, r: F128) {
        let half = table.len() / 2;
        let mut next = Vec::with_capacity(half);
        for i in 0..half {
            let lo = table[2 * i];
            let hi = table[2 * i + 1];
            next.push(lo + r * (lo + hi));
        }
        *table = next;
    }

    pub(crate) fn eval_poly_horner_cpu(poly: &[F128; 4], degree: usize, r: F128) -> F128 {
        let mut v = poly[degree];
        for k in (0..degree).rev() {
            v = v * r + poly[k];
        }
        v
    }

    pub(crate) fn compressed_round_msg(coeffs: &[F128], degree: usize) -> RoundMessage {
        let mut c = vec![F128::zero(); degree + 1];
        for (dst, &src) in c.iter_mut().zip(coeffs) {
            *dst = src;
        }
        let mut compressed = Vec::with_capacity(degree);
        compressed.push(c[0]);
        compressed.extend_from_slice(&c[2..]);
        RoundMessage {
            compressed,
            omitted: c[1],
        }
    }

    fn round_op_index(schedule: &Schedule, target_round: usize) -> Option<usize> {
        let mut seen = 0usize;
        for (op_idx, op) in schedule.ops().iter().enumerate() {
            if matches!(op, Op::AbsorbRound { .. }) {
                if seen == target_round {
                    return Some(op_idx);
                }
                seen += 1;
            }
        }
        None
    }

    fn squeeze_op_index(schedule: &Schedule, target_idx: usize) -> Option<(usize, usize)> {
        let mut seen = 0usize;
        for (op_idx, op) in schedule.ops().iter().enumerate() {
            if let Op::Squeeze { into } = op {
                let len = into.len as usize;
                if target_idx < seen + len {
                    return Some((op_idx, target_idx - seen));
                }
                seen += len;
            }
        }
        None
    }

    fn computed_op_index(schedule: &Schedule, target_idx: usize) -> Option<(usize, usize)> {
        let mut seen = 0usize;
        for (op_idx, op) in schedule.ops().iter().enumerate() {
            if let Op::Absorb {
                values,
                source: FieldSource::Computed,
                ..
            } = op
            {
                let len = values.len as usize;
                if target_idx < seen + len {
                    return Some((op_idx, target_idx - seen));
                }
                seen += len;
            }
        }
        None
    }

    fn grind_op_index(schedule: &Schedule, target_idx: usize) -> Option<usize> {
        let mut seen = 0usize;
        for (op_idx, op) in schedule.ops().iter().enumerate() {
            if matches!(op, Op::Grind { .. }) {
                if seen == target_idx {
                    return Some(op_idx);
                }
                seen += 1;
            }
        }
        None
    }

    pub(crate) fn assert_runs_byte_identical(
        label: &str,
        schedule: &Schedule,
        actual: &Run,
        expected: &Run,
    ) {
        assert_eq!(
            actual.records.rounds.len(),
            expected.records.rounds.len(),
            "{label}: round count mismatch (actual={} expected={})",
            actual.records.rounds.len(),
            expected.records.rounds.len()
        );
        for (round_idx, (act, exp)) in actual
            .records
            .rounds
            .iter()
            .zip(&expected.records.rounds)
            .enumerate()
        {
            let op_idx = round_op_index(schedule, round_idx);
            assert_eq!(
                act.compressed.len(),
                exp.compressed.len(),
                "{label}: op={op_idx:?} round={round_idx} compressed len mismatch"
            );
            for (eval_idx, (&a, &e)) in act.compressed.iter().zip(&exp.compressed).enumerate() {
                assert_eq!(
                    a,
                    e,
                    "{label}: round mismatch at op={op_idx:?} round={round_idx} eval=compressed[{eval_idx}]: \
                     actual=0x{:032x} ({}) expected=0x{:032x} ({})",
                    a.to_raw(),
                    a.to_raw(),
                    e.to_raw(),
                    e.to_raw()
                );
            }
            assert_eq!(
                act.omitted,
                exp.omitted,
                "{label}: round mismatch at op={op_idx:?} round={round_idx} eval=omitted: \
                 actual=0x{:032x} ({}) expected=0x{:032x} ({})",
                act.omitted.to_raw(),
                act.omitted.to_raw(),
                exp.omitted.to_raw(),
                exp.omitted.to_raw()
            );
        }
        assert_eq!(
            actual.records.squeezed.len(),
            expected.records.squeezed.len(),
            "{label}: squeezed count mismatch"
        );
        for (idx, (&a, &e)) in actual
            .records
            .squeezed
            .iter()
            .zip(&expected.records.squeezed)
            .enumerate()
        {
            assert_eq!(
                a,
                e,
                "{label}: squeezed mismatch at op/offset={:?} squeeze_idx={idx}: \
                 actual=0x{:032x} ({}) expected=0x{:032x} ({})",
                squeeze_op_index(schedule, idx),
                a.to_raw(),
                a.to_raw(),
                e.to_raw(),
                e.to_raw()
            );
        }
        assert_eq!(
            actual.records.computed.len(),
            expected.records.computed.len(),
            "{label}: computed eval count mismatch"
        );
        for (eval_idx, (&a, &e)) in actual
            .records
            .computed
            .iter()
            .zip(&expected.records.computed)
            .enumerate()
        {
            assert_eq!(
                a,
                e,
                "{label}: computed eval mismatch at op/offset={:?} eval_idx={eval_idx}: \
                 actual=0x{:032x} ({}) expected=0x{:032x} ({})",
                computed_op_index(schedule, eval_idx),
                a.to_raw(),
                a.to_raw(),
                e.to_raw(),
                e.to_raw()
            );
        }
        assert_eq!(
            actual.records.nonces.len(),
            expected.records.nonces.len(),
            "{label}: nonce count mismatch"
        );
        for (idx, (&a, &e)) in actual
            .records
            .nonces
            .iter()
            .zip(&expected.records.nonces)
            .enumerate()
        {
            assert_eq!(
                a,
                e,
                "{label}: nonce mismatch at op={:?} grind_idx={idx}: actual={a:?} expected={e:?}",
                grind_op_index(schedule, idx),
            );
        }
        assert_eq!(
            actual.end_state, expected.end_state,
            "{label}: end_state mismatch after all ops"
        );
    }

    // --- CPU dense and sparse ground truth for `spartan.outer` (`RowsFirst` and `BitsLate`) ---

    pub(crate) struct OuterFixture {
        pub(crate) log_t: usize,
        pub(crate) active_cycles: usize,
        pub(crate) resident_words: bool,
        pub(crate) words_u64: Vec<u64>,
        pub(crate) flags: Vec<u8>,
        pub(crate) irregular: Vec<IrregularRows>,
        pub(crate) tau: Vec<F128>,
    }

    impl OuterFixture {
        pub(crate) fn regular_with_patches(
            seed: u64,
            log_t: usize,
            active_cycles: usize,
            zero_tau: bool,
        ) -> Self {
            let mut rng = ChaCha20Rng::seed_from_u64(seed);
            let mut words_u64 = vec![0u64; 3 * active_cycles];
            let mut flags = vec![0u8; active_cycles];
            let mut irregular = Vec::new();

            for c in 0..active_cycles {
                if c % 19 == 5 && irregular.len() < 4 {
                    flags[c] = IRREGULAR;
                    let mut a = [F128::zero(); LANE_ROWS];
                    let mut b = [F128::zero(); LANE_ROWS];
                    let mut c_rows = [F128::zero(); LANE_ROWS];
                    for r in 0..LANE_ROWS {
                        a[r] = rng_f128(&mut rng);
                        b[r] = rng_f128(&mut rng);
                        c_rows[r] = a[r] * b[r];
                    }
                    irregular.push((c, [a.to_vec(), b.to_vec(), c_rows.to_vec()]));
                } else {
                    let a = rng.next_u64();
                    let b = rng.next_u64();
                    let right_key = (rng.next_u32() & 1) != 0;
                    // Satisfy `A * (B + right_key * theta4) = C + less_than * theta4` row-wise.
                    let c_word = a & b;
                    let less_than = right_key && ((a & 1) != 0);
                    let mut flag = 0u8;
                    if right_key {
                        flag |= FLAG_RIGHT_KEY;
                    }
                    if less_than {
                        flag |= FLAG_LESS_THAN;
                    }
                    words_u64[3 * c] = a;
                    words_u64[3 * c + 1] = b;
                    words_u64[3 * c + 2] = c_word;
                    flags[c] = flag;
                }
            }
            let mut tau: Vec<F128> = (0..LANE_ROW_VARIABLES + log_t)
                .map(|_| rng_f128(&mut rng))
                .collect();
            if zero_tau {
                tau[0] = F128::zero();
                tau[3] = F128::zero();
                tau[LANE_ROW_VARIABLES] = F128::zero();
            }
            Self {
                log_t,
                active_cycles,
                resident_words: false,
                words_u64,
                flags,
                irregular,
                tau,
            }
        }

        pub(crate) fn resident_checked(seed: u64, log_t: usize, active_cycles: usize) -> Self {
            let mut rng = ChaCha20Rng::seed_from_u64(seed);
            let mut words_u64 = vec![0u64; 2 * active_cycles];
            let mut flags = vec![0u8; active_cycles];
            for c in 0..active_cycles {
                let kind = c % 5;
                match kind {
                    0 => {
                        flags[c] = FLAG_ZERO;
                    }
                    1 => {
                        // Resident-word invariant (`cuda/outer/resident.cu`): `FLAG_RIGHT_KEY`
                        // is valid only when `a == 0` or `a == u64::MAX` (`FLAG_CONST_A`).
                        let a = if ((c / 5) & 1) == 0 { u64::MAX } else { 0 };
                        let b = rng.next_u64();
                        let right_key = (rng.next_u32() & 1) != 0;
                        let less_than = right_key && ((a & 1) != 0);
                        let mut flag = FLAG_CONST_A;
                        if right_key {
                            flag |= FLAG_RIGHT_KEY;
                        }
                        if less_than {
                            flag |= FLAG_LESS_THAN;
                        }
                        words_u64[2 * c] = a;
                        words_u64[2 * c + 1] = b;
                        flags[c] = flag;
                    }
                    2 => {
                        let a = rng.next_u64();
                        let b = if ((c / 5) & 1) == 0 { u64::MAX } else { 0 };
                        words_u64[2 * c] = a;
                        words_u64[2 * c + 1] = b;
                        flags[c] = FLAG_CONST_B;
                    }
                    _ => {
                        let a = rng.next_u64();
                        let b = rng.next_u64();
                        words_u64[2 * c] = a;
                        words_u64[2 * c + 1] = b;
                        flags[c] = 0;
                    }
                }
            }
            let tau: Vec<F128> = (0..LANE_ROW_VARIABLES + log_t)
                .map(|_| rng_f128(&mut rng))
                .collect();
            Self {
                log_t,
                active_cycles,
                resident_words: true,
                words_u64,
                flags,
                irregular: Vec::new(),
                tau,
            }
        }

        fn expand_cycles(&self, order: BindOrder, cycle_capacity: usize) -> [Vec<F128>; 3] {
            let total = cycle_capacity * LANE_ROWS;
            let mut az = vec![F128::zero(); total];
            let mut bz = vec![F128::zero(); total];
            let mut cz = vec![F128::zero(); total];

            let mut patch_idx = 0usize;
            for c in 0..self.active_cycles {
                let flag = self.flags[c];
                if (flag & IRREGULAR) != 0 {
                    let (p_cycle, p_lanes) = &self.irregular[patch_idx];
                    assert_eq!(*p_cycle, c);
                    patch_idx += 1;
                    for (r, ((&a, &b), &cv)) in p_lanes[0]
                        .iter()
                        .zip(&p_lanes[1])
                        .zip(&p_lanes[2])
                        .enumerate()
                    {
                        let idx = match order {
                            BindOrder::RowsFirst => c * LANE_ROWS + r,
                            BindOrder::BitsLate => r * cycle_capacity + c,
                        };
                        az[idx] = a;
                        bz[idx] = b;
                        cz[idx] = cv;
                    }
                    continue;
                }
                if (flag & FLAG_ZERO) != 0 {
                    continue;
                }
                let (a_w, b_w, c_w) = if self.resident_words {
                    let a = self.words_u64[2 * c];
                    let b = self.words_u64[2 * c + 1];
                    (a, b, a & b)
                } else {
                    (
                        self.words_u64[3 * c],
                        self.words_u64[3 * c + 1],
                        self.words_u64[3 * c + 2],
                    )
                };
                for r in 0..LANE_ROWS {
                    let mut a_val = F128::from_raw(u128::from((a_w >> r) & 1));
                    let mut b_val = F128::from_raw(u128::from((b_w >> r) & 1));
                    let mut c_val = F128::from_raw(u128::from((c_w >> r) & 1));
                    if self.resident_words && (flag & FLAG_CONST_A) != 0 {
                        a_val = F128::from_raw(u128::from(a_w & 1));
                    }
                    if self.resident_words && (flag & FLAG_CONST_B) != 0 {
                        b_val = F128::from_raw(u128::from(b_w & 1));
                    }
                    if r == 0 && (flag & FLAG_RIGHT_KEY) != 0 {
                        b_val += THETA_4;
                    }
                    if r == 0 && (flag & FLAG_LESS_THAN) != 0 {
                        c_val += THETA_4;
                    }
                    if self.resident_words && ((flag & (FLAG_CONST_A | FLAG_CONST_B)) != 0) {
                        c_val = a_val * b_val;
                    }
                    let idx = match order {
                        BindOrder::RowsFirst => c * LANE_ROWS + r,
                        BindOrder::BitsLate => r * cycle_capacity + c,
                    };
                    az[idx] = a_val;
                    bz[idx] = b_val;
                    cz[idx] = c_val;
                }
            }
            [az, bz, cz]
        }

        pub(crate) fn expand_dense(&self, order: BindOrder) -> [Vec<F128>; 3] {
            self.expand_cycles(order, 1usize << self.log_t)
        }

        #[cfg(all(feature = "cuda", feature = "test-utils"))]
        pub(crate) fn pack_patches_host(&self) -> Vec<F128> {
            use binary_jolt_cuda::device::schedule::outer::ROW_PATCH_FIELDS;

            let mut out = Vec::with_capacity(self.irregular.len() * ROW_PATCH_FIELDS);
            for (cycle, lanes) in &self.irregular {
                out.push(F128::from_raw(*cycle as u128));
                for lane in lanes {
                    out.extend_from_slice(lane);
                }
            }
            out
        }
    }

    pub(crate) struct CpuOuterSink {
        eq: Vec<F128>,
        az: Vec<F128>,
        bz: Vec<F128>,
        cz: Vec<F128>,
        round_idx: usize,
        out_idx: usize,
        bound_last: bool,
    }

    impl CpuOuterSink {
        pub(crate) fn new(fixture: &OuterFixture, order: BindOrder) -> Self {
            let [az, bz, cz] = fixture.expand_dense(order);
            let eq = eq_table_cpu(&fixture.tau);
            Self {
                eq,
                az,
                bz,
                cz,
                round_idx: 0,
                out_idx: 0,
                bound_last: false,
            }
        }
    }

    impl OpSink for CpuOuterSink {
        fn round_message(
            &mut self,
            round: u32,
            inputs: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            assert_eq!(round as usize, self.round_idx);
            let alpha = inputs.recorded.squeezed[0];
            if self.round_idx > 0 {
                let prev_r = inputs.recorded.squeezed[self.round_idx];
                bind_low_cpu(&mut self.eq, prev_r);
                bind_low_cpu(&mut self.az, prev_r);
                bind_low_cpu(&mut self.bz, prev_r);
                bind_low_cpu(&mut self.cz, prev_r);
            }
            let half = self.eq.len() / 2;
            let mut c0 = F128::zero();
            let mut c1 = F128::zero();
            let mut c2 = F128::zero();
            let mut c3 = F128::zero();
            for i in 0..half {
                let e0 = self.eq[2 * i];
                let de = e0 + self.eq[2 * i + 1];
                let a0 = self.az[2 * i];
                let da = a0 + self.az[2 * i + 1];
                let b0 = self.bz[2 * i];
                let db = b0 + self.bz[2 * i + 1];
                let cc0 = self.cz[2 * i];
                let dc = cc0 + self.cz[2 * i + 1];

                // Q(X) = (a0 + da X)(b0 + db X) + (cc0 + dc X)
                let q0 = a0 * b0 + cc0;
                let q1 = a0 * db + da * b0 + dc;
                let q2 = da * db;
                c0 += e0 * q0;
                c1 += e0 * q1 + de * q0;
                c2 += e0 * q2 + de * q1;
                c3 += de * q2;
            }
            self.round_idx += 1;
            Ok(compressed_round_msg(
                &[alpha * c0, alpha * c1, alpha * c2, alpha * c3],
                3,
            ))
        }

        fn computed_field(
            &mut self,
            _slot: u32,
            inputs: ProducerInputs<'_>,
        ) -> Result<F128, Failure> {
            if !self.bound_last {
                let last_r = inputs.recorded.squeezed[self.round_idx];
                bind_low_cpu(&mut self.eq, last_r);
                bind_low_cpu(&mut self.az, last_r);
                bind_low_cpu(&mut self.bz, last_r);
                bind_low_cpu(&mut self.cz, last_r);
                self.bound_last = true;
            }
            let val = match self.out_idx {
                0 => self.az[0],
                1 => self.bz[0],
                2 => self.cz[0],
                _ => return Err(Failure::Sink),
            };
            self.out_idx += 1;
            Ok(val)
        }
    }

    /// Zero-padded `RowsFirst` CPU reference sink that allocates only `active_cycles * 64`
    /// entries, enabling fast CPU ground truth for tiled `log_t = 16, active_cycles = 256` shapes.
    pub(crate) struct SparseCpuOuterSink {
        active_rounds: usize,
        eq_active: Vec<F128>,
        eq_tail: Vec<F128>,
        az: Vec<F128>,
        bz: Vec<F128>,
        cz: Vec<F128>,
        round_idx: usize,
        out_idx: usize,
        bound_last: bool,
    }

    impl SparseCpuOuterSink {
        pub(crate) fn new(fixture: &OuterFixture) -> Self {
            let active_log_t = fixture.active_cycles.ilog2() as usize;
            let active_rounds = LANE_ROW_VARIABLES + active_log_t;
            let [az, bz, cz] = fixture.expand_cycles(BindOrder::RowsFirst, fixture.active_cycles);
            let eq_active = eq_table_cpu(&fixture.tau[..active_rounds]);
            let eq_tail = eq_table_cpu(&fixture.tau[active_rounds..]);
            Self {
                active_rounds,
                eq_active,
                eq_tail,
                az,
                bz,
                cz,
                round_idx: 0,
                out_idx: 0,
                bound_last: false,
            }
        }
    }

    impl OpSink for SparseCpuOuterSink {
        fn round_message(
            &mut self,
            round: u32,
            inputs: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            assert_eq!(round as usize, self.round_idx);
            let alpha = inputs.recorded.squeezed[0];
            if self.round_idx > 0 {
                let prev_r = inputs.recorded.squeezed[self.round_idx];
                if self.round_idx <= self.active_rounds {
                    bind_low_cpu(&mut self.eq_active, prev_r);
                    bind_low_cpu(&mut self.az, prev_r);
                    bind_low_cpu(&mut self.bz, prev_r);
                    bind_low_cpu(&mut self.cz, prev_r);
                } else {
                    let scale = F128::one() + prev_r;
                    self.az[0] *= scale;
                    self.bz[0] *= scale;
                    self.cz[0] *= scale;
                    bind_low_cpu(&mut self.eq_tail, prev_r);
                }
            }
            let (c0, c1, c2, c3) = if self.round_idx < self.active_rounds {
                let half = self.eq_active.len() / 2;
                let mut s0 = F128::zero();
                let mut s1 = F128::zero();
                let mut s2 = F128::zero();
                let mut s3 = F128::zero();
                for i in 0..half {
                    let e0 = self.eq_active[2 * i];
                    let de = e0 + self.eq_active[2 * i + 1];
                    let a0 = self.az[2 * i];
                    let da = a0 + self.az[2 * i + 1];
                    let b0 = self.bz[2 * i];
                    let db = b0 + self.bz[2 * i + 1];
                    let cc0 = self.cz[2 * i];
                    let dc = cc0 + self.cz[2 * i + 1];
                    let q0 = a0 * b0 + cc0;
                    let q1 = a0 * db + da * b0 + dc;
                    let q2 = da * db;
                    s0 += e0 * q0;
                    s1 += e0 * q1 + de * q0;
                    s2 += e0 * q2 + de * q1;
                    s3 += de * q2;
                }
                let tail0 = self.eq_tail[0];
                (s0 * tail0, s1 * tail0, s2 * tail0, s3 * tail0)
            } else {
                let e_act = self.eq_active[0];
                let e0 = e_act * self.eq_tail[0];
                let de = e0 + e_act * self.eq_tail[1];
                let a0 = self.az[0];
                let b0 = self.bz[0];
                let cc0 = self.cz[0];
                let ab = a0 * b0;
                let q0 = ab + cc0;
                let q1 = cc0;
                let q2 = ab;
                (e0 * q0, e0 * q1 + de * q0, e0 * q2 + de * q1, de * q2)
            };
            self.round_idx += 1;
            Ok(compressed_round_msg(
                &[alpha * c0, alpha * c1, alpha * c2, alpha * c3],
                3,
            ))
        }

        fn computed_field(
            &mut self,
            _slot: u32,
            inputs: ProducerInputs<'_>,
        ) -> Result<F128, Failure> {
            if !self.bound_last {
                let last_r = inputs.recorded.squeezed[self.round_idx];
                if self.round_idx <= self.active_rounds {
                    bind_low_cpu(&mut self.eq_active, last_r);
                    bind_low_cpu(&mut self.az, last_r);
                    bind_low_cpu(&mut self.bz, last_r);
                    bind_low_cpu(&mut self.cz, last_r);
                } else {
                    let scale = F128::one() + last_r;
                    self.az[0] *= scale;
                    self.bz[0] *= scale;
                    self.cz[0] *= scale;
                    bind_low_cpu(&mut self.eq_tail, last_r);
                }
                self.bound_last = true;
            }
            let val = match self.out_idx {
                0 => self.az[0],
                1 => self.bz[0],
                2 => self.cz[0],
                _ => return Err(Failure::Sink),
            };
            self.out_idx += 1;
            Ok(val)
        }
    }

    // --- CPU dense ground truth for `memory.read` (3 members) ---

    pub(crate) type OutputFixtureData = (Vec<u64>, Vec<u64>, Range<u64>, Vec<F128>);

    pub(crate) struct MemoryReadFixture {
        pub(crate) log_t: usize,
        pub(crate) reg_bits: usize,
        pub(crate) ram_bits: usize,
        pub(crate) reg_ops: Vec<([usize; 3], bool)>,
        pub(crate) reg_inc: Vec<F128>,
        pub(crate) reg_coeffs: [F128; 3],
        pub(crate) reg_initial: Vec<F128>,
        pub(crate) ram_addrs: Vec<u64>,
        pub(crate) ram_stores: Vec<bool>,
        pub(crate) ram_inc: Vec<F128>,
        pub(crate) ram_initial: Vec<(u64, u64)>,
        pub(crate) ram_lift: [F128; 64],
        pub(crate) ram_ranges: Vec<Range<u64>>,
        pub(crate) ram_gamma: F128,
        pub(crate) r_cycle: Vec<F128>,
        pub(crate) output: Option<OutputFixtureData>,
    }

    impl MemoryReadFixture {
        pub(crate) fn generate(
            seed: u64,
            log_t: usize,
            reg_bits: usize,
            ram_bits: usize,
            has_output: bool,
            has_protection: bool,
        ) -> Self {
            let mut rng = ChaCha20Rng::seed_from_u64(seed);
            let cycles = 1usize << log_t;
            let reg_count = 1usize << reg_bits;
            let ram_words = 1usize << ram_bits;

            let mut reg_ops = Vec::with_capacity(cycles);
            let mut reg_inc = Vec::with_capacity(cycles);
            for _ in 0..cycles {
                let rs1 = (rng.next_u32() as usize) & (reg_count - 1);
                let rs2 = (rng.next_u32() as usize) & (reg_count - 1);
                let rd = (rng.next_u32() as usize) & (reg_count - 1);
                let store = rng.next_u32().trailing_zeros() >= 2;
                reg_ops.push(([rs1, rs2, rd], store));
                reg_inc.push(if store {
                    F128::zero()
                } else {
                    rng_f128(&mut rng)
                });
            }
            let reg_coeffs = [rng_f128(&mut rng), rng_f128(&mut rng), rng_f128(&mut rng)];
            let reg_initial: Vec<F128> = (0..reg_count).map(|_| rng_f128(&mut rng)).collect();

            let ram_lift: [F128; 64] = std::array::from_fn(|_| rng_f128(&mut rng));
            let mut ram_initial = Vec::new();
            let init_step = (ram_words / 16).max(1);
            let mut addr = 1u64;
            while (addr as usize) < ram_words && ram_initial.len() < 16 {
                ram_initial.push((addr, rng.next_u64()));
                addr += init_step as u64;
            }

            let mut ram_addrs = Vec::with_capacity(cycles);
            let mut ram_stores = Vec::with_capacity(cycles);
            let mut ram_inc = Vec::with_capacity(cycles);
            let mut cur_ram = vec![0u64; ram_words.min(1 << 20)];
            if ram_words <= cur_ram.len() {
                for &(a, w) in &ram_initial {
                    cur_ram[a as usize] = w;
                }
            }
            for _ in 0..cycles {
                let a = (rng.next_u64()) & ((ram_words as u64) - 1);
                let is_store = (rng.next_u32() & 2) == 0;
                let delta_word = if is_store { rng.next_u64() } else { 0 };
                ram_addrs.push(a);
                ram_stores.push(is_store);
                ram_inc.push(lift_u64_cpu(&ram_lift, delta_word));
                if is_store && (a as usize) < cur_ram.len() {
                    cur_ram[a as usize] ^= delta_word;
                }
            }

            let (ram_ranges, ram_gamma) = if has_protection && ram_words >= 32 {
                let q = (ram_words as u64) / 8;
                (
                    vec![0..q.max(1), (2 * q)..(3 * q + 1).min(ram_words as u64)],
                    rng_f128(&mut rng),
                )
            } else {
                (Vec::new(), F128::zero())
            };
            let r_cycle: Vec<F128> = (0..log_t).map(|_| rng_f128(&mut rng)).collect();

            let output = if has_output {
                let win_start = (ram_words as u64 / 4).min(ram_words as u64 - 2);
                let win_end = (win_start + (ram_words as u64 / 4).max(2)).min(ram_words as u64);
                let window = win_start..win_end;
                let final_words = if ram_words <= cur_ram.len() {
                    cur_ram[..ram_words].to_vec()
                } else {
                    vec![0u64; ram_words]
                };
                // Enforce `final_words[k] == io[k]` inside `window` so `ram_output_check` input claim is 0.
                let io: Vec<u64> = window.clone().map(|k| final_words[k as usize]).collect();
                let tau: Vec<F128> = (0..ram_bits).map(|_| rng_f128(&mut rng)).collect();
                Some((final_words, io, window, tau))
            } else {
                None
            };

            Self {
                log_t,
                reg_bits,
                ram_bits,
                reg_ops,
                reg_inc,
                reg_coeffs,
                reg_initial,
                ram_addrs,
                ram_stores,
                ram_inc,
                ram_initial,
                ram_lift,
                ram_ranges,
                ram_gamma,
                r_cycle,
                output,
            }
        }

        pub(crate) fn streaming_claims(&self) -> Vec<F128> {
            let ram_words = 1usize << self.ram_bits;
            let eq_cycle = eq_table_cpu(&self.r_cycle);

            let mut reg_state = self.reg_initial.clone();
            let mut reg_claim = F128::zero();
            for (j, &w_eq) in eq_cycle.iter().enumerate() {
                let ([rs1, rs2, rd], store) = self.reg_ops[j];
                let sum = self.reg_coeffs[0] * reg_state[rs1]
                    + self.reg_coeffs[1] * reg_state[rs2]
                    + self.reg_coeffs[2] * reg_state[rd];
                reg_claim += w_eq * sum;
                if !store {
                    reg_state[rd] += self.reg_inc[j];
                }
            }

            let mut ram_state = vec![F128::zero(); ram_words];
            for &(a, w) in &self.ram_initial {
                ram_state[a as usize] = lift_u64_cpu(&self.ram_lift, w);
            }
            let mask = WordMask::<F128>::new(&self.ram_ranges);
            let mut ram_claim = F128::zero();
            for (j, &w_eq) in eq_cycle.iter().enumerate() {
                let a = self.ram_addrs[j] as usize;
                let mut val = ram_state[a];
                if self.ram_stores[j] {
                    if !self.ram_ranges.is_empty() && mask.at_suffix(a as u64) != F128::zero() {
                        val += self.ram_gamma * self.ram_inc[j];
                    }
                    ram_state[a] += self.ram_inc[j];
                }
                ram_claim += w_eq * val;
            }

            let mut claims = vec![reg_claim, ram_claim];
            if self.output.is_some() {
                claims.push(F128::zero());
            }
            claims
        }

        pub(crate) fn build_dense_members(
            &self,
        ) -> (
            DenseReadMember,
            DenseReadMember,
            Option<DenseOutputMember>,
            Vec<F128>,
        ) {
            let cycles = 1usize << self.log_t;
            let reg_count = 1usize << self.reg_bits;
            let ram_words = 1usize << self.ram_bits;
            let eq_cycle = eq_table_cpu(&self.r_cycle);

            // Member 0: registers_read_checking over (addr[reg_bits], cycle[log_t]), low=addr, high=cycle.
            let mut reg_ra = vec![F128::zero(); reg_count * cycles];
            let mut reg_val = vec![F128::zero(); reg_count * cycles];
            let mut reg_state = self.reg_initial.clone();
            let mut reg_claim = F128::zero();
            for (j, &w_eq) in eq_cycle.iter().enumerate() {
                let ([rs1, rs2, rd], store) = self.reg_ops[j];
                let base = j * reg_count;
                reg_val[base..base + reg_count].copy_from_slice(&reg_state);
                reg_ra[base + rs1] += self.reg_coeffs[0];
                reg_ra[base + rs2] += self.reg_coeffs[1];
                reg_ra[base + rd] += self.reg_coeffs[2];
                for k in 0..reg_count {
                    reg_claim += w_eq * reg_ra[base + k] * reg_val[base + k];
                }
                if !store {
                    reg_state[rd] += self.reg_inc[j];
                }
            }
            let mut reg_eq = vec![F128::zero(); reg_count * cycles];
            for (j, &w_eq) in eq_cycle.iter().enumerate() {
                reg_eq[j * reg_count..(j + 1) * reg_count].fill(w_eq);
            }
            let reg_member = DenseReadMember {
                offset: self.ram_bits - self.reg_bits,
                eq: reg_eq,
                ra: reg_ra,
                val: reg_val,
            };

            // Member 1: ram_read_checking over (addr[ram_bits], cycle[log_t]).
            let mut ram_ra = vec![F128::zero(); ram_words * cycles];
            let mut ram_val = vec![F128::zero(); ram_words * cycles];
            let mut ram_state = vec![F128::zero(); ram_words];
            for &(a, w) in &self.ram_initial {
                ram_state[a as usize] = lift_u64_cpu(&self.ram_lift, w);
            }
            let mask = WordMask::<F128>::new(&self.ram_ranges);
            let mut ram_claim = F128::zero();
            for (j, &w_eq) in eq_cycle.iter().enumerate() {
                let a = self.ram_addrs[j] as usize;
                let base = j * ram_words;
                ram_val[base..base + ram_words].copy_from_slice(&ram_state);
                let ra_sel = F128::one();
                let mut extra_prot = F128::zero();
                if self.ram_stores[j]
                    && !self.ram_ranges.is_empty()
                    && mask.at_suffix(a as u64) != F128::zero()
                {
                    extra_prot = self.ram_gamma * self.ram_inc[j];
                }
                ram_ra[base + a] = ra_sel;
                for k in 0..ram_words {
                    ram_claim += w_eq * ram_ra[base + k] * ram_val[base + k];
                }
                ram_claim += w_eq * extra_prot;
                if self.ram_stores[j] {
                    if !self.ram_ranges.is_empty() {
                        for k in 0..ram_words {
                            if mask.at_suffix(k as u64) != F128::zero() {
                                ram_val[base + k] += self.ram_gamma * self.ram_inc[j];
                            }
                        }
                    }
                    ram_state[a] += self.ram_inc[j];
                }
            }
            let mut ram_eq = vec![F128::zero(); ram_words * cycles];
            for (j, &w_eq) in eq_cycle.iter().enumerate() {
                ram_eq[j * ram_words..(j + 1) * ram_words].fill(w_eq);
            }
            let ram_member = DenseReadMember {
                offset: 0,
                eq: ram_eq,
                ra: ram_ra,
                val: ram_val,
            };

            let mut claims = vec![reg_claim, ram_claim];
            let out_member = self.output.as_ref().map(|(final_words, io, window, tau)| {
                let eq_tau = eq_table_cpu(tau);
                let mut m = vec![F128::zero(); ram_words];
                let mut d = vec![F128::zero(); ram_words];
                let mut out_claim = F128::zero();
                for k in 0..ram_words {
                    let fk = lift_u64_cpu(&self.ram_lift, final_words[k]);
                    let in_win = (k as u64) >= window.start && (k as u64) < window.end;
                    if in_win {
                        m[k] = F128::one();
                        let ik =
                            lift_u64_cpu(&self.ram_lift, io[(k as u64 - window.start) as usize]);
                        d[k] = fk + ik;
                    } else {
                        d[k] = fk;
                    }
                    out_claim += eq_tau[k] * m[k] * d[k];
                }
                claims.push(out_claim);
                DenseOutputMember {
                    eq: eq_tau,
                    m,
                    d,
                    io_words: io.clone(),
                    window: window.clone(),
                }
            });

            (reg_member, ram_member, out_member, claims)
        }
    }

    pub(crate) struct DenseReadMember {
        offset: usize,
        eq: Vec<F128>,
        ra: Vec<F128>,
        val: Vec<F128>,
    }

    pub(crate) struct DenseOutputMember {
        eq: Vec<F128>,
        m: Vec<F128>,
        d: Vec<F128>,
        io_words: Vec<u64>,
        window: Range<u64>,
    }

    fn triple_round_poly(a: &[F128], b: &[F128], c: &[F128]) -> [F128; 4] {
        let half = a.len() / 2;
        let mut s = [F128::zero(); 4];
        for i in 0..half {
            let a0 = a[2 * i];
            let da = a0 + a[2 * i + 1];
            let b0 = b[2 * i];
            let db = b0 + b[2 * i + 1];
            let c0 = c[2 * i];
            let dc = c0 + c[2 * i + 1];
            let ab0 = a0 * b0;
            let ab1 = a0 * db + da * b0;
            let ab2 = da * db;
            s[0] += ab0 * c0;
            s[1] += ab0 * dc + ab1 * c0;
            s[2] += ab1 * dc + ab2 * c0;
            s[3] += ab2 * dc;
        }
        s
    }

    pub(crate) struct CpuMemoryReadSink<'a> {
        fixture: &'a MemoryReadFixture,
        reg: DenseReadMember,
        ram: DenseReadMember,
        out: Option<DenseOutputMember>,
        reg_initial_claim: F128,
        reg_weight: F128,
        out_prev_poly: [F128; 4],
        out_tail_claim: F128,
        total_rounds: usize,
        round_idx: usize,
        outputs: Option<Vec<F128>>,
        out_cursor: usize,
    }

    impl<'a> CpuMemoryReadSink<'a> {
        pub(crate) fn new(
            fixture: &'a MemoryReadFixture,
            reg: DenseReadMember,
            ram: DenseReadMember,
            out: Option<DenseOutputMember>,
            reg_initial_claim: F128,
        ) -> Self {
            Self {
                fixture,
                reg,
                ram,
                out,
                reg_initial_claim,
                reg_weight: F128::zero(),
                out_prev_poly: [F128::zero(); 4],
                out_tail_claim: F128::zero(),
                total_rounds: fixture.ram_bits + fixture.log_t,
                round_idx: 0,
                outputs: None,
                out_cursor: 0,
            }
        }
    }

    impl OpSink for CpuMemoryReadSink<'_> {
        fn round_message(
            &mut self,
            round: u32,
            inputs: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            let r = round as usize;
            assert_eq!(r, self.round_idx);
            let n_members = if self.out.is_some() { 3 } else { 2 };
            let coeffs = &inputs.recorded.squeezed[..n_members];
            let prev = if r > 0 {
                inputs.recorded.squeezed[n_members + r - 1]
            } else {
                F128::zero()
            };

            if r > 0 {
                if r > self.reg.offset {
                    bind_low_cpu(&mut self.reg.eq, prev);
                    bind_low_cpu(&mut self.reg.ra, prev);
                    bind_low_cpu(&mut self.reg.val, prev);
                }
                bind_low_cpu(&mut self.ram.eq, prev);
                bind_low_cpu(&mut self.ram.ra, prev);
                bind_low_cpu(&mut self.ram.val, prev);
                if let Some(out) = self.out.as_mut() {
                    if r - 1 < self.fixture.ram_bits {
                        bind_low_cpu(&mut out.eq, prev);
                        bind_low_cpu(&mut out.m, prev);
                        bind_low_cpu(&mut out.d, prev);
                    }
                }
            }

            let mut total = [F128::zero(); 4];
            let deg = if r < self.fixture.ram_bits && self.out.is_none() {
                2
            } else {
                3
            };

            // Member 0: registers, padded with `(1 + X)` on leading idle rounds `r < offset`.
            if r < self.reg.offset {
                self.reg_weight = if r == 0 {
                    coeffs[0]
                } else {
                    self.reg_weight * (F128::one() + prev)
                };
                let v = self.reg_weight * self.reg_initial_claim;
                total[0] += v;
                total[1] += v;
            } else {
                if r == 0 {
                    self.reg_weight = coeffs[0];
                } else if r == self.reg.offset {
                    self.reg_weight *= F128::one() + prev;
                }
                let poly = triple_round_poly(&self.reg.eq, &self.reg.ra, &self.reg.val);
                for k in 0..4 {
                    total[k] += self.reg_weight * poly[k];
                }
            }

            // Member 1: RAM (active across all rounds).
            {
                let poly = triple_round_poly(&self.ram.eq, &self.ram.ra, &self.ram.val);
                for k in 0..4 {
                    total[k] += coeffs[1] * poly[k];
                }
            }

            // Member 2: ram_output_check, active on `0..ram_bits`, padded with `(1 + X)` thereafter.
            if let Some(out) = self.out.as_ref() {
                if r < self.fixture.ram_bits {
                    let poly = triple_round_poly(&out.eq, &out.m, &out.d);
                    self.out_prev_poly = poly;
                    for k in 0..4 {
                        total[k] += coeffs[2] * poly[k];
                    }
                } else {
                    let v = if r == self.fixture.ram_bits {
                        coeffs[2] * eval_poly_horner_cpu(&self.out_prev_poly, 3, prev)
                    } else {
                        self.out_tail_claim * (F128::one() + prev)
                    };
                    self.out_tail_claim = v;
                    total[0] += v;
                    total[1] += v;
                }
            }

            self.round_idx += 1;
            Ok(compressed_round_msg(&total, deg))
        }

        fn computed_field(
            &mut self,
            _slot: u32,
            inputs: ProducerInputs<'_>,
        ) -> Result<F128, Failure> {
            if self.outputs.is_none() {
                let n_members = if self.out.is_some() { 3 } else { 2 };
                let last_r = inputs.recorded.squeezed[n_members + self.total_rounds - 1];
                bind_low_cpu(&mut self.reg.eq, last_r);
                bind_low_cpu(&mut self.reg.ra, last_r);
                bind_low_cpu(&mut self.reg.val, last_r);
                bind_low_cpu(&mut self.ram.eq, last_r);
                bind_low_cpu(&mut self.ram.ra, last_r);
                bind_low_cpu(&mut self.ram.val, last_r);
                if let Some(out) = self.out.as_mut() {
                    if self.total_rounds - 1 < self.fixture.ram_bits {
                        bind_low_cpu(&mut out.eq, last_r);
                        bind_low_cpu(&mut out.m, last_r);
                        bind_low_cpu(&mut out.d, last_r);
                    }
                }

                let challenges =
                    &inputs.recorded.squeezed[n_members..n_members + self.total_rounds];
                let reg_addr = &challenges[self.reg.offset..self.fixture.ram_bits];
                let cyc_pt = &challenges[self.fixture.ram_bits..];
                let reg_addr_eq = eq_table_cpu(reg_addr);
                let cyc_eq = eq_table_cpu(cyc_pt);
                let mut reg_claims = [F128::zero(); 3];
                for (j, &(ops, _)) in self.fixture.reg_ops.iter().enumerate() {
                    let w = cyc_eq[j];
                    for op in 0..3 {
                        reg_claims[op] += w * reg_addr_eq[ops[op]];
                    }
                }

                // Compute unmasked `ram_val(a_ram, r_cycle)` directly for member 1 terminal claim!
                // Wait: in `ram_read_checking`, the terminal claim `ram_val` is the UNMASKED
                // `Val(a_ram, r_cycle)` (without `gamma * mask * Store * Inc`), because the
                // verifier adds `gamma * mask(a_ram) * ra(a_ram, r_cycle) * inc_at(...)` or
                // waits: let's check what `bje_ram_cycle_decode` writes for `ram_val`!
                // In `memory_read.cu`, `bje_ram_cycle_decode` tracks `val` WITH the protection
                // fold (`val = raw + pw * Store * Inc`? NO: check `ram_cycle_prepare`!).
                let ram_addr = &challenges[..self.fixture.ram_bits];
                let ram_addr_eq = eq_table_cpu(ram_addr);
                let mut ram_ra_eval = F128::zero();
                let mut ram_val_eval = F128::zero();
                let mut cur_val = F128::zero();
                for &(a, w) in &self.fixture.ram_initial {
                    cur_val += ram_addr_eq[a as usize] * lift_u64_cpu(&self.fixture.ram_lift, w);
                }
                let prot_w = if self.fixture.ram_ranges.is_empty() {
                    F128::zero()
                } else {
                    let mut m = WordMask::<F128>::new(&self.fixture.ram_ranges);
                    for &c in ram_addr {
                        m.bind_low(c);
                    }
                    self.fixture.ram_gamma * m.at_suffix(0)
                };
                for (j, &w_cyc) in cyc_eq.iter().enumerate() {
                    let a = self.fixture.ram_addrs[j] as usize;
                    let w_addr = ram_addr_eq[a];
                    ram_ra_eval += w_cyc * w_addr;
                    let mut v_j = cur_val;
                    if self.fixture.ram_stores[j] {
                        v_j += prot_w * self.fixture.ram_inc[j];
                        cur_val += w_addr * self.fixture.ram_inc[j];
                    }
                    ram_val_eval += w_cyc * v_j;
                }
                assert_eq!(self.ram.ra[0], ram_ra_eval, "dense vs direct ram_ra");
                assert_eq!(self.ram.val[0], ram_val_eval, "dense vs direct ram_val");

                let mut outs = vec![
                    reg_claims[0],
                    reg_claims[1],
                    reg_claims[2],
                    self.reg.val[0],
                    ram_ra_eval,
                    ram_val_eval,
                ];
                if let Some(out) = self.out.as_ref() {
                    let mut io_eval = F128::zero();
                    for (idx, &w) in out.io_words.iter().enumerate() {
                        let k = out.window.start as usize + idx;
                        io_eval += ram_addr_eq[k] * lift_u64_cpu(&self.fixture.ram_lift, w);
                    }
                    outs.push(out.d[0] + io_eval);
                }
                self.outputs = Some(outs);
            }
            let outs = self.outputs.as_ref().unwrap();
            let val = *outs.get(self.out_cursor).ok_or(Failure::Sink)?;
            self.out_cursor += 1;
            Ok(val)
        }
    }
}

// keep: (b) bug regression: verify CPU reference sinks (`eq_table_cpu` LSB-first, sparse outer, and `(1+X)` batch padding in `CpuMemoryReadSink`) satisfy `run_host` without a GPU
#[test]
fn cpu_reference_sinks_satisfy_run_host() {
    use binary_jolt_transcript::schedule::run_host;
    use cpu_ref::{
        assert_runs_byte_identical, eq_table_cpu, CpuMemoryReadSink, CpuOuterSink,
        MemoryReadFixture, OuterFixture, SparseCpuOuterSink,
    };

    // 1. LSB-first `eq_table_cpu` check: bit `k` selects `point[k]`.
    let mut rng = ChaCha20Rng::seed_from_u64(0x9090);
    let pt: Vec<F128> = (0..5).map(|_| rng_f128(&mut rng)).collect();
    let eq = eq_table_cpu(&pt);
    for (idx, &val) in eq.iter().enumerate() {
        let mut expected = F128::one();
        for (bit, &x) in pt.iter().enumerate() {
            expected *= if ((idx >> bit) & 1) != 0 {
                x
            } else {
                F128::one() + x
            };
        }
        assert_eq!(
            val, expected,
            "eq_table_cpu LSB-first mismatch at idx={idx}"
        );
    }

    // 2. Dense vs sparse `CpuOuterSink` byte parity on padded `RowsFirst` + `BitsLate`.
    for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
        let fixture = OuterFixture::resident_checked(0x202, 8, 64);
        let (schedule, values) = build_outer_schedule_protocol(8);
        let mut t_dense = suite_transcript(suite, b"cpu-ref-outer-sparse");
        let mut t_sparse = suite_transcript(suite, b"cpu-ref-outer-sparse");
        let mut dense_sink = CpuOuterSink::new(&fixture, BindOrder::RowsFirst);
        let mut sparse_sink = SparseCpuOuterSink::new(&fixture);
        let dense_run = run_host(
            &schedule,
            &mut t_dense,
            &mut values.clone(),
            &mut dense_sink,
        )
        .unwrap();
        let sparse_run = run_host(
            &schedule,
            &mut t_sparse,
            &mut values.clone(),
            &mut sparse_sink,
        )
        .unwrap();
        assert_runs_byte_identical(
            "cpu-ref-dense-vs-sparse",
            &schedule,
            &sparse_run,
            &dense_run,
        );

        let reg_fixture = OuterFixture::regular_with_patches(0x101, 6, 64, true);
        let (reg_sched, reg_vals) = build_outer_schedule_protocol(6);
        let mut t_bl = suite_transcript(suite, b"cpu-ref-bits-late");
        let mut bl_sink = CpuOuterSink::new(&reg_fixture, BindOrder::BitsLate);
        let _ = run_host(&reg_sched, &mut t_bl, &mut reg_vals.clone(), &mut bl_sink).unwrap();
    }

    // 3. `CpuMemoryReadSink` with leading/trailing `(1 + X)` padding passes `run_host`.
    for &(name, log_t, reg_bits, ram_bits, has_output, has_protection, use_protocol) in &[
        (
            "mask63-3member-prot",
            6usize,
            5usize,
            8usize,
            true,
            true,
            true,
        ),
        ("reg6-2phase-prot", 7, 6, 10, false, true, false),
        ("3phase-output-unprot", 6, 5, 8, true, false, true),
    ] {
        let fixture = MemoryReadFixture::generate(
            0x400 + log_t as u64 + ram_bits as u64,
            log_t,
            reg_bits,
            ram_bits,
            has_output,
            has_protection,
        );
        let (reg_dense, ram_dense, out_dense, claims) = fixture.build_dense_members();
        assert_eq!(
            claims,
            fixture.streaming_claims(),
            "{name}: streaming vs dense claims"
        );
        let decl = memory_read_decl(log_t, reg_bits, ram_bits, has_output, has_protection);
        let (schedule, values) = if use_protocol {
            let (sched, _) = build_memory_read_schedule_protocol(log_t, ram_bits, has_output);
            let mut fields = vec![None; sched.slot_counts().0 as usize];
            let claim = sched.batch_claim().unwrap();
            for (i, &c) in claims.iter().enumerate() {
                fields[(claim.inputs.start as usize) + i] = Some(c);
            }
            let mut vals = Values::new(fields, Vec::new());
            vals.mark_derived(claim.inputs).unwrap();
            (sched, vals)
        } else {
            build_synthetic_batch_schedule(&decl, &claims)
        };
        let mut transcript = suite_transcript(HashSuite::Sha3_256, name.as_bytes());
        let mut sink = CpuMemoryReadSink::new(&fixture, reg_dense, ram_dense, out_dense, claims[0]);
        let _ = run_host(&schedule, &mut transcript, &mut values.clone(), &mut sink).unwrap();
    }
}

#[cfg(all(feature = "cuda", feature = "test-utils"))]
mod device_spike {
    use std::env;
    use std::ops::Range;
    use std::time::Instant;

    use binary_jolt_cuda::device::engine::baseline::{
        arena_bytes, reserve_bank, resident_row_patches, run_existing_memory_read, upload_bytes,
        upload_packed_ram_trace, ExistingMemoryReadInputs, ExistingMemoryReadShape,
        TelemetrySnapshot,
    };
    use binary_jolt_cuda::device::engine::bisect::{
        bisect_eq_split, bisect_eq_suffix, bisect_fused_round, bisect_ram_addr_fold,
    };
    use binary_jolt_cuda::device::engine::{
        memory_read_decl, protected_mask_cpu, run_memory_read, run_spartan_outer,
        spartan_outer_decl, split_point_layout, suffix_windows, BindOrder, LoweredSchedule,
        MemoryReadInputs, MemoryReadShape, OuterInputs, OuterShape, RamOutputInputs, SummandKind,
    };
    use binary_jolt_cuda::device::schedule::outer::{
        bank_fields as outer_bank_fields, replay_outer, row_fields, FoldedOuter, OuterPlan,
        OuterTables, RowPatches, RowTables, ROW_PATCH_FIELDS,
        SCRATCH_FIELDS as OUTER_SCRATCH_FIELDS,
    };
    use binary_jolt_cuda::device::schedule::ram::output::pack_words;
    use binary_jolt_cuda::device::schedule::ram::{RamInitial, RamRanges, RamTrace};
    use binary_jolt_cuda::device::schedule::registers::pack_operands;
    use binary_jolt_cuda::device::schedule::{SchedulePlan, TailMode};
    use binary_jolt_cuda::{Device, DeviceTable, ProofContext, Shape, TableId};
    use binary_jolt_transcript::schedule::{
        run_host, EndState, Output as WireOutput, Run, Schedule, Values,
    };
    use binary_jolt_verifier::hash_suite::HashSuite;
    use binary_jolt_verifier::stages::spartan::lane::LANE_ROW_VARIABLES;
    use jolt_field::{One, Zero, F128};
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha20Rng;
    use rayon::prelude::*;

    use super::cpu_ref::{
        assert_runs_byte_identical, bind_low_cpu, eq_table_cpu, CpuMemoryReadSink, CpuOuterSink,
        MemoryReadFixture, OuterFixture, SparseCpuOuterSink, FLAG_CONST_A, FLAG_CONST_B,
        FLAG_LESS_THAN, FLAG_RIGHT_KEY, FLAG_ZERO,
    };
    use super::{
        build_memory_read_schedule_protocol, build_outer_schedule_protocol,
        build_synthetic_batch_schedule, rng_f128, suite_transcript,
    };

    fn run_existing_outer_device(
        schedule: &Schedule,
        start: &EndState,
        values: &Values,
        fixture: &OuterFixture,
    ) -> Run {
        let log_t = fixture.log_t;
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let plan = OuterPlan::new(schedule, log_t).unwrap();
        let lowered = SchedulePlan::new(&mut shape, schedule.clone()).unwrap();
        let active_log_t = fixture.active_cycles.ilog2() as usize;
        let [a_len, b_len] = outer_bank_fields(active_log_t).unwrap();
        let banks: [_; 6] = std::array::from_fn(|k| {
            shape
                .table::<F128>(if k < 3 { a_len } else { b_len }, 0..=0)
                .unwrap()
        });
        let (cycle_eq_host, windows) = plan.cycle_equality(&fixture.tau).unwrap();
        let (row_eq_host, row_window) = plan.row_equality(&fixture.tau).unwrap();
        let tau_id = shape.table::<F128>(fixture.tau.len(), 0..=0).unwrap();
        let eq_id = shape.table::<F128>(cycle_eq_host.len(), 0..=0).unwrap();
        let row_eq_id = shape.table::<F128>(row_eq_host.len(), 0..=0).unwrap();
        let scratch_id = shape.table::<F128>(OUTER_SCRATCH_FIELDS, 0..=0).unwrap();
        let [_cyc, word_fields, flag_fields, patch_fields] =
            row_fields(log_t, fixture.irregular.len()).unwrap();
        let words_id = shape.table::<F128>(word_fields, 0..=0).unwrap();
        let flags_id = shape.table::<F128>(flag_fields, 0..=0).unwrap();
        let patches_id = shape.table::<F128>(patch_fields.max(1), 0..=0).unwrap();

        let dev = Device::new(0, &shape).unwrap();
        let local_ctx = dev.begin().unwrap();
        let words_packed = pack_words(&fixture.words_u64);
        let words_t = DeviceTable::from_host(&local_ctx, words_id, &words_packed).unwrap();
        let row_patches = RowPatches::upload(
            &local_ctx,
            [flags_id, patches_id],
            &fixture.flags,
            &fixture.irregular,
        )
        .unwrap();
        let a0 = reserve_bank(&local_ctx, banks[0], a_len).unwrap();
        let a1 = reserve_bank(&local_ctx, banks[1], a_len).unwrap();
        let a2 = reserve_bank(&local_ctx, banks[2], a_len).unwrap();
        let b0 = reserve_bank(&local_ctx, banks[3], b_len).unwrap();
        let b1 = reserve_bank(&local_ctx, banks[4], b_len).unwrap();
        let b2 = reserve_bank(&local_ctx, banks[5], b_len).unwrap();
        let tau_t = DeviceTable::from_host(&local_ctx, tau_id, &fixture.tau).unwrap();
        let eq_t = DeviceTable::from_host(&local_ctx, eq_id, &cycle_eq_host).unwrap();
        let row_eq_t = DeviceTable::from_host(&local_ctx, row_eq_id, &row_eq_host).unwrap();
        let scratch_t = DeviceTable::from_host(
            &local_ctx,
            scratch_id,
            &vec![F128::zero(); OUTER_SCRATCH_FIELDS],
        )
        .unwrap();

        let tables = OuterTables {
            a: [&a0, &a1, &a2],
            b: [&b0, &b1, &b2],
            tau: &tau_t,
            eq: &eq_t,
            scratch: &scratch_t,
        };
        let rows = RowTables {
            words: &words_t,
            patches: &row_patches,
            eq: &row_eq_t,
            window: row_window,
        };
        let producer =
            FoldedOuter::with_rows_prefix(&plan, tables, windows, rows, fixture.active_cycles)
                .unwrap();
        let prepared = lowered.prepare(&local_ctx).unwrap();
        prepared
            .run(start, values, &producer, TailMode::Auto)
            .unwrap()
    }

    fn upload_outer_fixture(
        ctx: &ProofContext,
        ids: [TableId<F128>; 3],
        fixture: &OuterFixture,
    ) -> (
        DeviceTable<F128>,
        DeviceTable<F128>,
        Option<DeviceTable<F128>>,
    ) {
        let words_packed = pack_words(&fixture.words_u64);
        let words = DeviceTable::from_host(ctx, ids[0], &words_packed).unwrap();
        let flags = upload_bytes(ctx, ids[1], &fixture.flags).unwrap();
        let patches = if fixture.irregular.is_empty() {
            None
        } else {
            let host = fixture.pack_patches_host();
            Some(DeviceTable::from_host(ctx, ids[2], &host).unwrap())
        };
        (words, flags, patches)
    }

    // keep: (c) ground-truth invariant: spartan.outer on the batch engine matches CPU and existing CUDA receipts byte-for-byte across RowsFirst, BitsLate, both hash suites, patches, tau=0, and T20
    #[test]
    #[ignore = "device suite: engine spike (RTX 5090 rental)"]
    fn device_spartan_outer_parity() {
        for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
            // Case 1: Regular 3-word + irregular patches + tau_j == 0 (RowsFirst, log_t = 6).
            {
                let fixture = OuterFixture::regular_with_patches(0x101, 6, 64, true);
                let (schedule, values) = build_outer_schedule_protocol(6);
                let mut cpu_transcript = suite_transcript(suite, b"outer-reg-patch");
                let start = EndState::capture(&cpu_transcript).unwrap();
                let mut cpu_sink = CpuOuterSink::new(&fixture, BindOrder::RowsFirst);
                let expected = run_host(
                    &schedule,
                    &mut cpu_transcript,
                    &mut values.clone(),
                    &mut cpu_sink,
                )
                .unwrap();

                let decl = spartan_outer_decl(6, BindOrder::RowsFirst);
                let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
                let mut shape = Shape::new(6, 1, Vec::new());
                let outer_shape =
                    OuterShape::declare(&mut shape, &lowered, 6, BindOrder::RowsFirst, 0..=0)
                        .unwrap();
                let w_id = shape
                    .table(fixture.words_u64.len().div_ceil(2), 0..=0)
                    .unwrap();
                let f_id = shape
                    .table(fixture.flags.len().div_ceil(16), 0..=0)
                    .unwrap();
                let p_id = shape
                    .table((fixture.irregular.len() * ROW_PATCH_FIELDS).max(1), 0..=0)
                    .unwrap();
                let dev = Device::new(0, &shape).unwrap();
                let ctx = dev.begin().unwrap();
                let (words, flags, patches) =
                    upload_outer_fixture(&ctx, [w_id, f_id, p_id], &fixture);

                let (actual, metrics) = run_spartan_outer(
                    &ctx,
                    &outer_shape,
                    &schedule,
                    &start,
                    &values,
                    &OuterInputs {
                        words: &words,
                        flags: &flags,
                        patches: patches.as_ref(),
                        patch_count: fixture.irregular.len(),
                        resident_words: false,
                        active_cycles: fixture.active_cycles,
                        tau: &fixture.tau,
                        resident_zero_round0: false,
                    },
                )
                .unwrap();
                assert_eq!(metrics.readbacks, 1);
                assert_runs_byte_identical(
                    &format!("outer-regular-{suite:?}"),
                    &schedule,
                    &actual,
                    &expected,
                );

                // Cross-check against existing `FoldedOuter` and `replay_outer`.
                let existing = run_existing_outer_device(&schedule, &start, &values, &fixture);
                assert_runs_byte_identical(
                    &format!("outer-vs-existing-{suite:?}"),
                    &schedule,
                    &actual,
                    &existing,
                );

                let plan = OuterPlan::new(&schedule, 6).unwrap();
                let wire: Vec<F128> = actual
                    .records
                    .rounds
                    .iter()
                    .flat_map(|m| m.compressed.iter().copied())
                    .collect();
                let mut replay_t = suite_transcript(suite, b"outer-reg-patch");
                let mut out = WireOutput::default();
                let evals: [F128; 3] = actual.records.computed.as_slice().try_into().unwrap();
                let reduced = replay_outer(
                    &plan,
                    &schedule,
                    &mut replay_t,
                    &mut values.clone(),
                    &actual,
                    (&wire, &evals),
                    &mut out,
                )
                .unwrap()
                .unwrap();
                let eq: F128 = fixture
                    .tau
                    .iter()
                    .zip(&reduced.point)
                    .map(|(&t, &r)| F128::one() + t + r)
                    .product();
                let [az, bz, cz] = [
                    actual.records.computed[0],
                    actual.records.computed[1],
                    actual.records.computed[2],
                ];
                assert_eq!(
                    reduced.value,
                    actual.records.squeezed[0] * eq * (az * bz + cz)
                );
            }

            // Case 2: Resident checked 2-word + padded active_cycles < logical_cycles (both round0 modes).
            for resident_zero_round0 in [false, true] {
                let fixture = OuterFixture::resident_checked(0x202, 8, 64);
                let (schedule, values) = build_outer_schedule_protocol(8);
                let mut cpu_transcript = suite_transcript(suite, b"outer-res-pad");
                let start = EndState::capture(&cpu_transcript).unwrap();
                let mut cpu_sink = CpuOuterSink::new(&fixture, BindOrder::RowsFirst);
                let expected = run_host(
                    &schedule,
                    &mut cpu_transcript,
                    &mut values.clone(),
                    &mut cpu_sink,
                )
                .unwrap();

                let decl = spartan_outer_decl(8, BindOrder::RowsFirst);
                let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
                let mut shape = Shape::new(8, 1, Vec::new());
                let outer_shape =
                    OuterShape::declare(&mut shape, &lowered, 8, BindOrder::RowsFirst, 0..=0)
                        .unwrap();
                let w_id = shape
                    .table(fixture.words_u64.len().div_ceil(2), 0..=0)
                    .unwrap();
                let f_id = shape
                    .table(fixture.flags.len().div_ceil(16), 0..=0)
                    .unwrap();
                let p_id = shape.table(1, 0..=0).unwrap();
                let dev = Device::new(0, &shape).unwrap();
                let ctx = dev.begin().unwrap();
                let (words, flags, patches) =
                    upload_outer_fixture(&ctx, [w_id, f_id, p_id], &fixture);

                let (actual, metrics) = run_spartan_outer(
                    &ctx,
                    &outer_shape,
                    &schedule,
                    &start,
                    &values,
                    &OuterInputs {
                        words: &words,
                        flags: &flags,
                        patches: patches.as_ref(),
                        patch_count: 0,
                        resident_words: true,
                        active_cycles: fixture.active_cycles,
                        tau: &fixture.tau,
                        resident_zero_round0,
                    },
                )
                .unwrap();
                assert_eq!(metrics.readbacks, 1);
                assert_runs_byte_identical(
                    &format!("outer-resident-r0={resident_zero_round0}-{suite:?}"),
                    &schedule,
                    &actual,
                    &expected,
                );
            }

            // Case 3: `BindOrder::BitsLate` (regular + patches + padded prefix) vs CPU cycle-first sumcheck.
            for &(log_t, active) in &[(6usize, 64usize), (8, 64)] {
                let fixture =
                    OuterFixture::regular_with_patches(0x303 + log_t as u64, log_t, active, false);
                let (schedule, values) = build_outer_schedule_protocol(log_t);
                let mut cpu_transcript = suite_transcript(suite, b"outer-bits-late");
                let start = EndState::capture(&cpu_transcript).unwrap();
                let mut cpu_sink = CpuOuterSink::new(&fixture, BindOrder::BitsLate);
                let expected = run_host(
                    &schedule,
                    &mut cpu_transcript,
                    &mut values.clone(),
                    &mut cpu_sink,
                )
                .unwrap();

                let decl = spartan_outer_decl(log_t, BindOrder::BitsLate);
                let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
                let mut shape = Shape::new(log_t as u32, 1, Vec::new());
                let outer_shape =
                    OuterShape::declare(&mut shape, &lowered, log_t, BindOrder::BitsLate, 0..=0)
                        .unwrap();
                let w_id = shape
                    .table(fixture.words_u64.len().div_ceil(2), 0..=0)
                    .unwrap();
                let f_id = shape
                    .table(fixture.flags.len().div_ceil(16), 0..=0)
                    .unwrap();
                let p_id = shape
                    .table((fixture.irregular.len() * ROW_PATCH_FIELDS).max(1), 0..=0)
                    .unwrap();
                let dev = Device::new(0, &shape).unwrap();
                let ctx = dev.begin().unwrap();
                let (words, flags, patches) =
                    upload_outer_fixture(&ctx, [w_id, f_id, p_id], &fixture);

                let (actual, metrics) = run_spartan_outer(
                    &ctx,
                    &outer_shape,
                    &schedule,
                    &start,
                    &values,
                    &OuterInputs {
                        words: &words,
                        flags: &flags,
                        patches: patches.as_ref(),
                        patch_count: fixture.irregular.len(),
                        resident_words: false,
                        active_cycles: fixture.active_cycles,
                        tau: &fixture.tau,
                        resident_zero_round0: false,
                    },
                )
                .unwrap();
                assert_eq!(metrics.readbacks, 1);
                assert_runs_byte_identical(
                    &format!("outer-bits-late-T{log_t}-{suite:?}"),
                    &schedule,
                    &actual,
                    &expected,
                );
            }
        }
    }

    // keep: (c) ground-truth invariant: memory.read on the batch engine matches CPU and existing CUDA receipts byte-for-byte across both hash suites, reg_bits 5/6, protection, and ram_output_check
    #[test]
    #[ignore = "device suite: engine spike (RTX 5090 rental)"]
    fn device_memory_read_parity() {
        let cases = [
            (
                "mask63-3member-prot",
                6usize,
                5usize,
                8usize,
                true,
                true,
                true,
            ),
            ("reg6-2phase-prot", 7, 6, 10, false, true, false),
            ("3phase-output-unprot", 8, 5, 13, true, false, true),
        ];

        for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
            for &(
                name,
                log_t,
                reg_bits,
                ram_bits,
                has_output,
                has_protection,
                use_protocol_sched,
            ) in &cases
            {
                let fixture = MemoryReadFixture::generate(
                    0x400 + log_t as u64 + ram_bits as u64,
                    log_t,
                    reg_bits,
                    ram_bits,
                    has_output,
                    has_protection,
                );
                let (reg_dense, ram_dense, out_dense, claims) = fixture.build_dense_members();
                let decl = memory_read_decl(log_t, reg_bits, ram_bits, has_output, has_protection);
                let (schedule, values) = if use_protocol_sched {
                    let (sched, _) =
                        build_memory_read_schedule_protocol(log_t, ram_bits, has_output);
                    let mut fields = vec![None; sched.slot_counts().0 as usize];
                    let claim = sched.batch_claim().unwrap();
                    for (i, &c) in claims.iter().enumerate() {
                        fields[(claim.inputs.start as usize) + i] = Some(c);
                    }
                    let mut vals = Values::new(fields, Vec::new());
                    vals.mark_derived(claim.inputs).unwrap();
                    (sched, vals)
                } else {
                    build_synthetic_batch_schedule(&decl, &claims)
                };

                let mut cpu_transcript = suite_transcript(suite, name.as_bytes());
                let start = EndState::capture(&cpu_transcript).unwrap();
                let mut cpu_sink =
                    CpuMemoryReadSink::new(&fixture, reg_dense, ram_dense, out_dense, claims[0]);
                let expected = run_host(
                    &schedule,
                    &mut cpu_transcript,
                    &mut values.clone(),
                    &mut cpu_sink,
                )
                .unwrap();

                let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
                let mut shape = Shape::new(log_t as u32, 1, Vec::new());
                let mem_shape = MemoryReadShape::declare(
                    &mut shape,
                    &lowered,
                    log_t,
                    reg_bits,
                    ram_bits,
                    fixture.ram_initial.len().max(1),
                    has_output,
                    0..=0,
                )
                .unwrap();
                let existing_shape = ExistingMemoryReadShape::declare(
                    &mut shape,
                    schedule.clone(),
                    log_t,
                    reg_bits,
                    ram_bits,
                    has_output,
                    1..=1,
                )
                .unwrap();

                let cycles = 1usize << log_t;
                let ram_words = 1usize << ram_bits;
                let reg_ops_id = shape.table(cycles.div_ceil(4), 0..=1).unwrap();
                let reg_inc_id = shape.table(cycles, 0..=1).unwrap();
                let ram_trace_id = shape.table(cycles / 2, 0..=1).unwrap();
                let ram_inc_id = shape.table(cycles, 0..=1).unwrap();
                let ram_init_id = shape
                    .table(fixture.ram_initial.len().max(1), 0..=1)
                    .unwrap();
                let ram_lift_id = shape.table(64, 0..=1).unwrap();
                let ram_ranges_id = shape.table(fixture.ram_ranges.len().max(1), 0..=1).unwrap();
                let out_final_id = shape.table((ram_words / 2).max(1), 0..=1).unwrap();
                let out_io_id = shape.table((ram_words / 2).max(1), 0..=1).unwrap();

                let dev = Device::new(0, &shape).unwrap();
                let ctx = dev.begin().unwrap();

                let reg_ops_dev = DeviceTable::from_host(
                    &ctx,
                    reg_ops_id,
                    &pack_operands(fixture.reg_ops.iter().copied()),
                )
                .unwrap();
                let reg_inc_dev =
                    DeviceTable::from_host(&ctx, reg_inc_id, &fixture.reg_inc).unwrap();
                let ram_trace = RamTrace::upload(
                    &ctx,
                    ram_trace_id,
                    &fixture.ram_addrs,
                    &fixture.ram_stores,
                    ram_bits,
                    log_t,
                )
                .unwrap();
                let ram_inc_dev =
                    DeviceTable::from_host(&ctx, ram_inc_id, &fixture.ram_inc).unwrap();
                let ram_initial =
                    RamInitial::upload(&ctx, ram_init_id, &fixture.ram_initial, ram_bits).unwrap();
                let ram_lift_dev =
                    DeviceTable::from_host(&ctx, ram_lift_id, &fixture.ram_lift).unwrap();
                let ram_ranges =
                    RamRanges::upload(&ctx, ram_ranges_id, &fixture.ram_ranges, ram_bits).unwrap();

                let out_tables = fixture
                    .output
                    .as_ref()
                    .map(|(final_words, io, window, tau)| {
                        let fw =
                            DeviceTable::from_host(&ctx, out_final_id, &pack_words(final_words))
                                .unwrap();
                        let io_t =
                            DeviceTable::from_host(&ctx, out_io_id, &pack_words(io)).unwrap();
                        (fw, io_t, window.clone(), tau.as_slice())
                    });

                let (actual, metrics) = run_memory_read(
                    &ctx,
                    &mem_shape,
                    &schedule,
                    &start,
                    &values,
                    &MemoryReadInputs {
                        reg_operands: &reg_ops_dev,
                        reg_inc: &reg_inc_dev,
                        reg_coeffs: fixture.reg_coeffs,
                        reg_initial: &fixture.reg_initial,
                        ram_trace: ram_trace.table(),
                        ram_inc: &ram_inc_dev,
                        ram_initial: ram_initial.table(),
                        ram_initial_count: fixture.ram_initial.len(),
                        ram_lift: &ram_lift_dev,
                        ram_ranges: &fixture.ram_ranges,
                        ram_gamma: fixture.ram_gamma,
                        r_cycle: &fixture.r_cycle,
                        output: out_tables.as_ref().map(|(fw, io_t, window, tau)| {
                            RamOutputInputs {
                                final_words: fw,
                                io: io_t,
                                window: window.clone(),
                                tau,
                            }
                        }),
                    },
                )
                .unwrap();
                assert_eq!(metrics.readbacks, 1);
                assert_runs_byte_identical(
                    &format!("memory_read-{name}-{suite:?}-vs-cpu"),
                    &schedule,
                    &actual,
                    &expected,
                );

                let existing = run_existing_memory_read(
                    &ctx,
                    &existing_shape,
                    &start,
                    &values,
                    &ExistingMemoryReadInputs {
                        reg_operands: &reg_ops_dev,
                        reg_inc: &reg_inc_dev,
                        reg_coeffs: fixture.reg_coeffs,
                        reg_initial: &fixture.reg_initial,
                        ram_trace: &ram_trace,
                        ram_inc: &ram_inc_dev,
                        ram_initial: &ram_initial,
                        ram_lift: &ram_lift_dev,
                        ram_ranges: &ram_ranges,
                        ram_gamma: fixture.ram_gamma,
                        r_cycle: &fixture.r_cycle,
                        output: out_tables.as_ref().map(|(fw, io_t, window, tau)| {
                            RamOutputInputs {
                                final_words: fw,
                                io: io_t,
                                window: window.clone(),
                                tau,
                            }
                        }),
                    },
                )
                .unwrap();
                assert_runs_byte_identical(
                    &format!("memory_read-{name}-{suite:?}-vs-existing"),
                    &schedule,
                    &actual,
                    &existing,
                );
            }
        }
    }

    const RAM_STORE_BIT: u64 = 1u64 << 63;

    #[inline]
    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn splitmix_f128(state: &mut u64) -> F128 {
        let lo = u128::from(splitmix64(state));
        let hi = u128::from(splitmix64(state));
        F128::from_raw(lo | (hi << 64))
    }

    fn build_byte_lift(lift: &[F128; 64]) -> Box<[[F128; 256]]> {
        let mut table = vec![[F128::zero(); 256]; 8].into_boxed_slice();
        for (byte_idx, slot) in table.iter_mut().enumerate() {
            let base = byte_idx * 8;
            for v in 1..256usize {
                let lsb = v.trailing_zeros() as usize;
                slot[v] = slot[v & (v - 1)] + lift[base + lsb];
            }
        }
        table
    }

    #[inline]
    fn lift_u64_fast(table: &[[F128; 256]], word: u64) -> F128 {
        let bytes = word.to_le_bytes();
        table[0][usize::from(bytes[0])]
            + table[1][usize::from(bytes[1])]
            + table[2][usize::from(bytes[2])]
            + table[3][usize::from(bytes[3])]
            + table[4][usize::from(bytes[4])]
            + table[5][usize::from(bytes[5])]
            + table[6][usize::from(bytes[6])]
            + table[7][usize::from(bytes[7])]
    }

    fn median_and_min(samples: &mut [f64]) -> (f64, f64) {
        samples.sort_by(f64::total_cmp);
        let min = samples[0];
        let n = samples.len();
        let median = if (n & 1) == 1 {
            samples[n / 2]
        } else {
            f64::midpoint(samples[n / 2 - 1], samples[n / 2])
        };
        (median, min)
    }

    /// Low-RAM, parallel-generated `spartan.outer` benchmark fixture packed directly
    /// into device-ready `F128` buffers (avoids double-buffering `Vec<u64>` at T26).
    struct BenchOuterFixture {
        words_packed: Vec<F128>,
        flags: Vec<u8>,
        tau: Vec<F128>,
    }

    impl BenchOuterFixture {
        fn regular_3word(seed: u64, log_t: usize) -> Self {
            let cycles = 1usize << log_t;
            let mut words_packed = vec![F128::zero(); 3 * (cycles / 2)];
            let mut flags = vec![0u8; cycles];
            const CHUNK_PAIRS: usize = 1 << 14;
            words_packed
                .par_chunks_mut(3 * CHUNK_PAIRS)
                .zip(flags.par_chunks_mut(2 * CHUNK_PAIRS))
                .enumerate()
                .for_each(|(chunk_idx, (w_chunk, f_chunk))| {
                    let mut s = seed ^ (chunk_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let pairs = f_chunk.len() / 2;
                    for p in 0..pairs {
                        let a0 = splitmix64(&mut s);
                        let b0 = splitmix64(&mut s);
                        let c0 = a0 & b0;
                        let rk0 = (splitmix64(&mut s) & 1) != 0;
                        let lt0 = rk0 && ((a0 & 1) != 0);
                        f_chunk[2 * p] = (if rk0 { FLAG_RIGHT_KEY } else { 0 })
                            | (if lt0 { FLAG_LESS_THAN } else { 0 });

                        let a1 = splitmix64(&mut s);
                        let b1 = splitmix64(&mut s);
                        let c1 = a1 & b1;
                        let rk1 = (splitmix64(&mut s) & 1) != 0;
                        let lt1 = rk1 && ((a1 & 1) != 0);
                        f_chunk[2 * p + 1] = (if rk1 { FLAG_RIGHT_KEY } else { 0 })
                            | (if lt1 { FLAG_LESS_THAN } else { 0 });

                        w_chunk[3 * p] = F128::from_raw(u128::from(a0) | (u128::from(b0) << 64));
                        w_chunk[3 * p + 1] =
                            F128::from_raw(u128::from(c0) | (u128::from(a1) << 64));
                        w_chunk[3 * p + 2] =
                            F128::from_raw(u128::from(b1) | (u128::from(c1) << 64));
                    }
                });
            let mut tau_s = seed ^ 0xA5A5_5A5A_1234_5678;
            let tau: Vec<F128> = (0..LANE_ROW_VARIABLES + log_t)
                .map(|_| splitmix_f128(&mut tau_s))
                .collect();
            Self {
                words_packed,
                flags,
                tau,
            }
        }

        fn resident_2word(seed: u64, log_t: usize) -> Self {
            let cycles = 1usize << log_t;
            let mut words_packed = vec![F128::zero(); cycles];
            let mut flags = vec![0u8; cycles];
            const CHUNK: usize = 1 << 15;
            words_packed
                .par_chunks_mut(CHUNK)
                .zip(flags.par_chunks_mut(CHUNK))
                .enumerate()
                .for_each(|(chunk_idx, (w_chunk, f_chunk))| {
                    let mut s = seed ^ (chunk_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let base = chunk_idx * CHUNK;
                    for (local, (w_dst, f_dst)) in
                        w_chunk.iter_mut().zip(f_chunk.iter_mut()).enumerate()
                    {
                        let c = base + local;
                        match c % 5 {
                            0 => {
                                *f_dst = FLAG_ZERO;
                            }
                            1 => {
                                let a = if ((c / 5) & 1) == 0 { u64::MAX } else { 0 };
                                let b = splitmix64(&mut s);
                                let rk = (splitmix64(&mut s) & 1) != 0;
                                let lt = rk && ((a & 1) != 0);
                                *f_dst = FLAG_CONST_A
                                    | (if rk { FLAG_RIGHT_KEY } else { 0 })
                                    | (if lt { FLAG_LESS_THAN } else { 0 });
                                *w_dst = F128::from_raw(u128::from(a) | (u128::from(b) << 64));
                            }
                            2 => {
                                let a = splitmix64(&mut s);
                                let b = if ((c / 5) & 1) == 0 { u64::MAX } else { 0 };
                                *f_dst = FLAG_CONST_B;
                                *w_dst = F128::from_raw(u128::from(a) | (u128::from(b) << 64));
                            }
                            _ => {
                                let a = splitmix64(&mut s);
                                let b = splitmix64(&mut s);
                                *f_dst = 0;
                                *w_dst = F128::from_raw(u128::from(a) | (u128::from(b) << 64));
                            }
                        }
                    }
                });
            let mut tau_s = seed ^ 0x5A5A_A5A5_8765_4321;
            let tau: Vec<F128> = (0..LANE_ROW_VARIABLES + log_t)
                .map(|_| splitmix_f128(&mut tau_s))
                .collect();
            Self {
                words_packed,
                flags,
                tau,
            }
        }
    }

    type BenchOutputPacked = (Vec<F128>, Vec<F128>, Range<u64>, Vec<F128>);

    /// Low-RAM, parallel-generated `memory.read` benchmark fixture modeled on a steady
    /// mask-63 chunk of block 26437503 (`reg_bits=5`, `ram_bits=25`, 5 protected ranges,
    /// ~62.5% idle / ~25% load / ~12.5% store RAM mix, ~75% register writes).
    struct BenchMemoryReadFixture {
        reg_ops_packed: Vec<F128>,
        reg_inc: Vec<F128>,
        reg_coeffs: [F128; 3],
        reg_initial: Vec<F128>,
        ram_trace_packed: Vec<F128>,
        ram_inc: Vec<F128>,
        ram_initial: Vec<(u64, u64)>,
        ram_lift: [F128; 64],
        ram_ranges: Vec<Range<u64>>,
        ram_gamma: F128,
        r_cycle: Vec<F128>,
        output: Option<BenchOutputPacked>,
        claims: Vec<F128>,
    }

    impl BenchMemoryReadFixture {
        fn generate(
            seed: u64,
            log_t: usize,
            reg_bits: usize,
            ram_bits: usize,
            has_output: bool,
        ) -> Self {
            let cycles = 1usize << log_t;
            let reg_count = 1usize << reg_bits;
            let ram_words = 1usize << ram_bits;

            let mut meta_s = seed;
            let reg_coeffs = [
                splitmix_f128(&mut meta_s),
                splitmix_f128(&mut meta_s),
                splitmix_f128(&mut meta_s),
            ];
            let reg_initial: Vec<F128> =
                (0..reg_count).map(|_| splitmix_f128(&mut meta_s)).collect();
            let ram_lift: [F128; 64] = std::array::from_fn(|_| splitmix_f128(&mut meta_s));
            let byte_lift = build_byte_lift(&ram_lift);

            let init_count = (ram_words / 2).clamp(1, 65_536);
            let init_step = (ram_words / init_count).max(1) as u64;
            let ram_initial: Vec<(u64, u64)> = (0..init_count)
                .map(|i| ((i as u64) * init_step, splitmix64(&mut meta_s)))
                .collect();

            // 5 sorted, disjoint protected ranges matching production `PROTECTED_RANGES = 5`.
            let step = (ram_words as u64) / 16;
            let ram_ranges = if step >= 2 {
                vec![
                    0..step,
                    (2 * step)..(3 * step),
                    (5 * step)..(6 * step),
                    (8 * step)..(9 * step + 1),
                    (11 * step)..(12 * step),
                ]
            } else {
                std::iter::once(0..1).collect()
            };
            let ram_gamma = splitmix_f128(&mut meta_s);
            let r_cycle: Vec<F128> = (0..log_t).map(|_| splitmix_f128(&mut meta_s)).collect();
            let lo_bits = log_t / 2;
            let eq_lo = eq_table_cpu(&r_cycle[..lo_bits]);
            let eq_hi = eq_table_cpu(&r_cycle[lo_bits..]);

            // Phase A: RAM trace + increments + streaming RAM claim (ram_state dropped
            // before allocating register tables to keep T26 peak host RSS below 3 GiB).
            let mut ram_trace_packed = vec![F128::zero(); cycles / 2];
            let mut ram_inc = vec![F128::zero(); cycles];
            let ram_span = (ram_words - 1) as u64;
            const RAM_CHUNK_PAIRS: usize = 1 << 14;
            let ram_seed = seed ^ 0x1111_2222_3333_4444;
            ram_trace_packed
                .par_chunks_mut(RAM_CHUNK_PAIRS)
                .zip(ram_inc.par_chunks_mut(2 * RAM_CHUNK_PAIRS))
                .enumerate()
                .for_each(|(chunk_idx, (t_chunk, inc_chunk))| {
                    let mut s = ram_seed ^ (chunk_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    for (p, t_dst) in t_chunk.iter_mut().enumerate() {
                        let mut packed = [0u64; 2];
                        for (lane, slot) in packed.iter_mut().enumerate() {
                            let u = splitmix64(&mut s);
                            let kind = u & 7;
                            if kind < 5 {
                                // 62.5% idle non-memory cycle (`addr = 0, !store`).
                                *slot = 0;
                                inc_chunk[2 * p + lane] = F128::zero();
                            } else {
                                let addr = 1 + ((u >> 3) % ram_span);
                                let is_store = kind == 7;
                                *slot = addr | if is_store { RAM_STORE_BIT } else { 0 };
                                inc_chunk[2 * p + lane] = if is_store {
                                    let delta = splitmix64(&mut s);
                                    lift_u64_fast(&byte_lift, delta)
                                } else {
                                    F128::zero()
                                };
                            }
                        }
                        *t_dst =
                            F128::from_raw(u128::from(packed[0]) | (u128::from(packed[1]) << 64));
                    }
                });

            let mut ram_claim = F128::zero();
            let output = if has_output {
                let mut ram_words_state = vec![0u64; ram_words];
                for &(a, w) in &ram_initial {
                    ram_words_state[a as usize] = w;
                }
                let mut ram_state = vec![F128::zero(); ram_words];
                for &(a, w) in &ram_initial {
                    ram_state[a as usize] = lift_u64_fast(&byte_lift, w);
                }
                // Replay chunk seeds to also track exact final u64 words for `ram_output_check`.
                let mut chunk_s = ram_seed;
                let mut chunk_idx = 0usize;
                for (hi, &w_hi) in eq_hi.iter().enumerate() {
                    let mut block_ram = F128::zero();
                    for (lo, &w_lo) in eq_lo.iter().enumerate() {
                        let j = (hi << lo_bits) | lo;
                        if j.is_multiple_of(2 * RAM_CHUNK_PAIRS) {
                            chunk_s =
                                ram_seed ^ (chunk_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                            chunk_idx += 1;
                        }
                        let u = splitmix64(&mut chunk_s);
                        let delta = if (u & 7) == 7 {
                            splitmix64(&mut chunk_s)
                        } else {
                            0
                        };
                        let raw = ram_trace_packed[j >> 1].to_raw();
                        let w = if (j & 1) == 0 {
                            raw as u64
                        } else {
                            (raw >> 64) as u64
                        };
                        let is_store = (w & RAM_STORE_BIT) != 0;
                        let addr = (w & !RAM_STORE_BIT) as usize;
                        let mut val = ram_state[addr];
                        if is_store {
                            let inc = ram_inc[j];
                            if ram_ranges.iter().any(|r| r.contains(&(addr as u64))) {
                                val += ram_gamma * inc;
                            }
                            ram_state[addr] += inc;
                            ram_words_state[addr] ^= delta;
                        }
                        block_ram += w_lo * val;
                    }
                    ram_claim += w_hi * block_ram;
                }
                drop(ram_state);
                let win_start = (ram_words as u64 / 4).min(ram_words as u64 - 2);
                let win_end = (win_start + (ram_words as u64 / 4).max(2)).min(ram_words as u64);
                let window = win_start..win_end;
                let mut io_words = vec![0u64; ram_words];
                io_words[window.start as usize..window.end as usize]
                    .copy_from_slice(&ram_words_state[window.start as usize..window.end as usize]);
                let final_packed = pack_words(&ram_words_state);
                drop(ram_words_state);
                let io_packed = pack_words(&io_words);
                drop(io_words);
                let tau_out: Vec<F128> =
                    (0..ram_bits).map(|_| splitmix_f128(&mut meta_s)).collect();
                Some((final_packed, io_packed, window, tau_out))
            } else {
                let mut ram_state = vec![F128::zero(); ram_words];
                for &(a, w) in &ram_initial {
                    ram_state[a as usize] = lift_u64_fast(&byte_lift, w);
                }
                for (hi, &w_hi) in eq_hi.iter().enumerate() {
                    let mut block_ram = F128::zero();
                    for (lo, &w_lo) in eq_lo.iter().enumerate() {
                        let j = (hi << lo_bits) | lo;
                        let raw = ram_trace_packed[j >> 1].to_raw();
                        let w = if (j & 1) == 0 {
                            raw as u64
                        } else {
                            (raw >> 64) as u64
                        };
                        let is_store = (w & RAM_STORE_BIT) != 0;
                        let addr = (w & !RAM_STORE_BIT) as usize;
                        let mut val = ram_state[addr];
                        if is_store {
                            let inc = ram_inc[j];
                            if ram_ranges.iter().any(|r| r.contains(&(addr as u64))) {
                                val += ram_gamma * inc;
                            }
                            ram_state[addr] += inc;
                        }
                        block_ram += w_lo * val;
                    }
                    ram_claim += w_hi * block_ram;
                }
                None
            };

            // Phase B: Registers operands + increments + streaming register claim.
            let mut reg_ops_packed = vec![F128::zero(); cycles.div_ceil(4)];
            let mut reg_inc = vec![F128::zero(); cycles];
            let reg_mask = (reg_count - 1) as u32;
            const REG_CHUNK_QUADS: usize = 1 << 13;
            let reg_seed = seed ^ 0x5555_6666_7777_8888;
            reg_ops_packed
                .par_chunks_mut(REG_CHUNK_QUADS)
                .zip(reg_inc.par_chunks_mut(4 * REG_CHUNK_QUADS))
                .enumerate()
                .for_each(|(chunk_idx, (op_chunk, inc_chunk))| {
                    let mut s = reg_seed ^ (chunk_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    for (q, op_dst) in op_chunk.iter_mut().enumerate() {
                        let mut field_raw = 0u128;
                        for lane in 0..4usize {
                            let u = splitmix64(&mut s);
                            let rs1 = (u as u32) & reg_mask;
                            let rs2 = ((u >> 6) as u32) & reg_mask;
                            let rd = ((u >> 12) as u32) & reg_mask;
                            let store = (u >> 18).trailing_zeros() >= 2;
                            let word = rs1 | (rs2 << 6) | (rd << 12) | (u32::from(store) << 18);
                            field_raw |= u128::from(word) << (32 * lane);
                            inc_chunk[4 * q + lane] = if store {
                                F128::zero()
                            } else {
                                splitmix_f128(&mut s)
                            };
                        }
                        *op_dst = F128::from_raw(field_raw);
                    }
                });

            let mut reg_state = reg_initial.clone();
            let mut reg_claim = F128::zero();
            for (hi, &w_hi) in eq_hi.iter().enumerate() {
                let mut block_reg = F128::zero();
                for (lo, &w_lo) in eq_lo.iter().enumerate() {
                    let j = (hi << lo_bits) | lo;
                    let word =
                        ((reg_ops_packed[j >> 2].to_raw() >> ((j & 3) * 32)) & 0xffff_ffff) as u32;
                    let rs1 = (word & 0x3f) as usize;
                    let rs2 = ((word >> 6) & 0x3f) as usize;
                    let rd = ((word >> 12) & 0x3f) as usize;
                    let store = ((word >> 18) & 1) != 0;
                    let sum = reg_coeffs[0] * reg_state[rs1]
                        + reg_coeffs[1] * reg_state[rs2]
                        + reg_coeffs[2] * reg_state[rd];
                    block_reg += w_lo * sum;
                    if !store {
                        reg_state[rd] += reg_inc[j];
                    }
                }
                reg_claim += w_hi * block_reg;
            }

            let mut claims = vec![reg_claim, ram_claim];
            if has_output {
                claims.push(F128::zero());
            }
            Self {
                reg_ops_packed,
                reg_inc,
                reg_coeffs,
                reg_initial,
                ram_trace_packed,
                ram_inc,
                ram_initial,
                ram_lift,
                ram_ranges,
                ram_gamma,
                r_cycle,
                output,
                claims,
            }
        }
    }

    struct OuterBenchResult {
        engine_ms: f64,
        engine_min_ms: f64,
        engine_launches: usize,
        engine_syncs: u64,
        existing_ms: f64,
        existing_min_ms: f64,
        existing_launches: u64,
        existing_graph_nodes: u64,
        existing_syncs: u64,
        engine_vram_bytes: u64,
        existing_vram_bytes: u64,
        combined_vram_bytes: u64,
        fixture_ms: f64,
    }

    struct OuterBenchSpec<'a> {
        label: &'a str,
        log_t: usize,
        resident: bool,
        iters: usize,
        dry_run: bool,
        sched: &'a Schedule,
        vals: &'a Values,
        start: &'a EndState,
        lowered: &'a LoweredSchedule,
    }

    fn bench_outer_variant(spec: &OuterBenchSpec<'_>) -> OuterBenchResult {
        let log_t = spec.log_t;
        let resident = spec.resident;
        let iters = spec.iters;
        let cycles = 1usize << log_t;
        let t_fix = Instant::now();
        let fixture = if resident {
            BenchOuterFixture::resident_2word(0x5090_0011, log_t)
        } else {
            BenchOuterFixture::regular_3word(0x5090_0001, log_t)
        };
        let fixture_ms = t_fix.elapsed().as_secs_f64() * 1e3;

        let plan = OuterPlan::new(spec.sched, log_t).unwrap();
        let [a_len, b_len] = outer_bank_fields(log_t).unwrap();
        let (cycle_eq_host, windows) = plan.cycle_equality(&fixture.tau).unwrap();
        let (row_eq_host, row_window) = plan.row_equality(&fixture.tau).unwrap();
        let word_fields = fixture.words_packed.len();
        let flag_fields = fixture.flags.len().div_ceil(16);

        // Compute exact isolated VRAM for each side (`live = 11..=11` avoids phantom 0..=10).
        let engine_vram_bytes = {
            let mut s = Shape::new(1, 1, Vec::new());
            let _ = OuterShape::declare(&mut s, spec.lowered, log_t, BindOrder::RowsFirst, 11..=11)
                .unwrap();
            let _ = s.table::<F128>(word_fields, 11..=11).unwrap();
            let _ = s.table::<F128>(flag_fields, 11..=11).unwrap();
            let _ = s.table::<F128>(1, 11..=11).unwrap();
            arena_bytes(&s).unwrap()
        };
        let existing_vram_bytes = {
            let mut s = Shape::new(1, 1, Vec::new());
            let _ = SchedulePlan::new(&mut s, spec.sched.clone()).unwrap();
            for k in 0..6 {
                let _ = s
                    .table::<F128>(if k < 3 { a_len } else { b_len }, 11..=11)
                    .unwrap();
            }
            let _ = s.table::<F128>(fixture.tau.len(), 11..=11).unwrap();
            let _ = s.table::<F128>(cycle_eq_host.len(), 11..=11).unwrap();
            let _ = s.table::<F128>(row_eq_host.len(), 11..=11).unwrap();
            let _ = s.table::<F128>(OUTER_SCRATCH_FIELDS, 11..=11).unwrap();
            let _ = s.table::<F128>(word_fields, 11..=11).unwrap();
            let _ = s.table::<F128>(flag_fields, 11..=11).unwrap();
            let _ = s.table::<F128>(1, 11..=11).unwrap();
            arena_bytes(&s).unwrap()
        };

        // Combined side-by-side arena: shared `words` in `11..=12`, engine working in `11..=11`,
        // existing working in `12..=12`, `Shape::new(log_t.min(23), ...)` saturates 16 MiB DMA
        // slabs without whole-proof phantom reservations colliding at T26.
        let mut shape = Shape::new(log_t.min(23) as u32, 1, Vec::new());
        let outer_shape = OuterShape::declare(
            &mut shape,
            spec.lowered,
            log_t,
            BindOrder::RowsFirst,
            11..=11,
        )
        .unwrap();
        let lowered = SchedulePlan::new(&mut shape, spec.sched.clone()).unwrap();
        let banks: [_; 6] = std::array::from_fn(|k| {
            shape
                .table::<F128>(if k < 3 { a_len } else { b_len }, 12..=12)
                .unwrap()
        });
        let tau_id = shape.table::<F128>(fixture.tau.len(), 12..=12).unwrap();
        let eq_id = shape.table::<F128>(cycle_eq_host.len(), 12..=12).unwrap();
        let row_eq_id = shape.table::<F128>(row_eq_host.len(), 12..=12).unwrap();
        let scratch_id = shape.table::<F128>(OUTER_SCRATCH_FIELDS, 12..=12).unwrap();
        let words_id = shape.table::<F128>(word_fields, 11..=12).unwrap();
        let eng_flags_id = shape.table::<F128>(flag_fields, 11..=11).unwrap();
        let ext_flags_id = shape.table::<F128>(flag_fields, 12..=12).unwrap();
        let ext_patches_id = shape.table::<F128>(1, 12..=12).unwrap();
        let combined_vram_bytes = arena_bytes(&shape).unwrap();

        if spec.dry_run {
            return OuterBenchResult {
                engine_ms: 0.0,
                engine_min_ms: 0.0,
                engine_launches: 0,
                engine_syncs: 0,
                existing_ms: 0.0,
                existing_min_ms: 0.0,
                existing_launches: 0,
                existing_graph_nodes: 0,
                existing_syncs: 0,
                engine_vram_bytes,
                existing_vram_bytes,
                combined_vram_bytes,
                fixture_ms,
            };
        }

        let dev = Device::new(0, &shape).unwrap();
        let ctx = dev.begin().unwrap();
        let words_t = DeviceTable::from_host(&ctx, words_id, &fixture.words_packed).unwrap();
        drop(fixture.words_packed);
        let tau_host = fixture.tau;

        // Engine phase uses only `11..=11` + shared `words_t` (`11..=12`), then drops
        // `eng_flags_t` before the existing phase leases `12..=12` (arena-aliasing steps).
        let (eng_run, eng_metrics, engine_ms, engine_min_ms, engine_syncs) = {
            let eng_flags_t = upload_bytes(&ctx, eng_flags_id, &fixture.flags).unwrap();
            let inputs = OuterInputs {
                words: &words_t,
                flags: &eng_flags_t,
                patches: None,
                patch_count: 0,
                resident_words: resident,
                active_cycles: cycles,
                tau: &tau_host,
                resident_zero_round0: resident,
            };

            // Warm-up engine (excluded from timing).
            let (eng_run, eng_metrics) = run_spartan_outer(
                &ctx,
                &outer_shape,
                spec.sched,
                spec.start,
                spec.vals,
                &inputs,
            )
            .unwrap();
            ctx.sync().unwrap();

            let mut eng_samples = Vec::with_capacity(iters);
            let mut engine_syncs = 0u64;
            for i in 0..iters {
                let before = TelemetrySnapshot::now();
                let t0 = Instant::now();
                let _ = run_spartan_outer(
                    &ctx,
                    &outer_shape,
                    spec.sched,
                    spec.start,
                    spec.vals,
                    &inputs,
                )
                .unwrap();
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
                if i == 0 {
                    engine_syncs = TelemetrySnapshot::now().since(before).waits;
                }
                eng_samples.push(elapsed_ms);
            }
            let (engine_ms, engine_min_ms) = median_and_min(&mut eng_samples);
            (eng_run, eng_metrics, engine_ms, engine_min_ms, engine_syncs)
        };

        // Existing `FoldedOuter` on the exact same resident `words_t` and flags (`12..=12`).
        let row_patches = if resident {
            resident_row_patches(&ctx, [ext_flags_id, ext_patches_id], &fixture.flags).unwrap()
        } else {
            RowPatches::upload(&ctx, [ext_flags_id, ext_patches_id], &fixture.flags, &[]).unwrap()
        };
        drop(fixture.flags);
        let a0 = reserve_bank(&ctx, banks[0], a_len).unwrap();
        let a1 = reserve_bank(&ctx, banks[1], a_len).unwrap();
        let a2 = reserve_bank(&ctx, banks[2], a_len).unwrap();
        let b0 = reserve_bank(&ctx, banks[3], b_len).unwrap();
        let b1 = reserve_bank(&ctx, banks[4], b_len).unwrap();
        let b2 = reserve_bank(&ctx, banks[5], b_len).unwrap();
        let tau_t = DeviceTable::from_host(&ctx, tau_id, &tau_host).unwrap();
        let eq_t = DeviceTable::from_host(&ctx, eq_id, &cycle_eq_host).unwrap();
        let row_eq_t = DeviceTable::from_host(&ctx, row_eq_id, &row_eq_host).unwrap();
        let scratch_t =
            DeviceTable::from_host(&ctx, scratch_id, &vec![F128::zero(); OUTER_SCRATCH_FIELDS])
                .unwrap();
        let tables = OuterTables {
            a: [&a0, &a1, &a2],
            b: [&b0, &b1, &b2],
            tau: &tau_t,
            eq: &eq_t,
            scratch: &scratch_t,
        };
        let rows = RowTables {
            words: &words_t,
            patches: &row_patches,
            eq: &row_eq_t,
            window: row_window,
        };
        let producer = FoldedOuter::with_rows_prefix(&plan, tables, windows, rows, cycles).unwrap();
        let prepared = lowered.prepare(&ctx).unwrap();

        // Warm-up existing (captures CUDA graph; excluded from timing) + byte-identical check.
        let warm_before = TelemetrySnapshot::now();
        let ext_run = prepared
            .run(spec.start, spec.vals, &producer, TailMode::Auto)
            .unwrap();
        let warm_delta = TelemetrySnapshot::now().since(warm_before);
        assert_runs_byte_identical(spec.label, spec.sched, &eng_run, &ext_run);
        ctx.sync().unwrap();

        let mut ext_samples = Vec::with_capacity(iters);
        let mut existing_launches = 0u64;
        let mut existing_graph_nodes = warm_delta.graph_nodes;
        let mut existing_syncs = 0u64;
        for i in 0..iters {
            let before = TelemetrySnapshot::now();
            let t0 = Instant::now();
            let _ = prepared
                .run(spec.start, spec.vals, &producer, TailMode::Auto)
                .unwrap();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            if i == 0 {
                let delta = TelemetrySnapshot::now().since(before);
                existing_launches = delta.launches;
                existing_graph_nodes = existing_graph_nodes.max(delta.graph_nodes);
                existing_syncs = delta.waits;
            }
            ext_samples.push(elapsed_ms);
        }
        let (existing_ms, existing_min_ms) = median_and_min(&mut ext_samples);

        OuterBenchResult {
            engine_ms,
            engine_min_ms,
            engine_launches: eng_metrics.launches,
            engine_syncs,
            existing_ms,
            existing_min_ms,
            existing_launches,
            existing_graph_nodes,
            existing_syncs,
            engine_vram_bytes,
            existing_vram_bytes,
            combined_vram_bytes,
            fixture_ms,
        }
    }

    // keep: (a) public contract: RTX 5090 side-by-side timing harness comparing the batch engine against existing spartan.outer and memory.read schedules on identical inputs up to production T26 block 26437503 geometry
    #[test]
    #[ignore = "device suite: engine spike (RTX 5090 rental)"]
    #[expect(
        clippy::print_stdout,
        reason = "the rental benchmark harness prints one JSON line per shape with timings, telemetry, and GO/NO-GO verdict"
    )]
    fn device_bench_engine_vs_current() {
        let log_t: usize = env::var("ENGINE_SPIKE_LOG_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        let default_ram_bits = match log_t {
            26.. => 25,
            24..=25 => 23,
            _ => 18,
        };
        let ram_bits: usize = env::var("ENGINE_SPIKE_RAM_BITS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_ram_bits);
        let has_output: bool = env::var("ENGINE_SPIKE_HAS_OUTPUT")
            .is_ok_and(|s| s == "1" || s.eq_ignore_ascii_case("true"));
        let iters: usize = env::var("ENGINE_SPIKE_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5)
            .max(5);
        let dry_run: bool = env::var("ENGINE_SPIKE_DRY_RUN")
            .is_ok_and(|s| s == "1" || s.eq_ignore_ascii_case("true"));
        let reg_bits = 5usize;
        let cycles = 1usize << log_t;
        let ram_words = 1usize << ram_bits;

        // --- 1. `spartan.outer` (3-word regular + 2-word resident checked, scoped separately) ---
        let (outer_sched, outer_vals) = build_outer_schedule_protocol(log_t);
        let outer_start =
            EndState::capture(&suite_transcript(HashSuite::Sha3_256, b"bench-outer")).unwrap();
        let outer_decl = spartan_outer_decl(log_t, BindOrder::RowsFirst);
        let outer_lowered = LoweredSchedule::lower(&outer_sched, &outer_decl).unwrap();

        let outer_3w = bench_outer_variant(&OuterBenchSpec {
            label: "bench-outer-3word-parity",
            log_t,
            resident: false,
            iters,
            dry_run,
            sched: &outer_sched,
            vals: &outer_vals,
            start: &outer_start,
            lowered: &outer_lowered,
        });
        let outer_res = bench_outer_variant(&OuterBenchSpec {
            label: "bench-outer-resident-parity",
            log_t,
            resident: true,
            iters,
            dry_run,
            sched: &outer_sched,
            vals: &outer_vals,
            start: &outer_start,
            lowered: &outer_lowered,
        });

        // --- 2. `memory.read` (steady block 26437503 geometry: reg_bits=5, protected, optional output) ---
        let t_mem_fix = Instant::now();
        let mem_fixture =
            BenchMemoryReadFixture::generate(0x5090_0002, log_t, reg_bits, ram_bits, has_output);
        let mem_fixture_ms = t_mem_fix.elapsed().as_secs_f64() * 1e3;

        let (mem_sched, _) = build_memory_read_schedule_protocol(log_t, ram_bits, has_output);
        let mut mem_fields = vec![None; mem_sched.slot_counts().0 as usize];
        let mem_claim_range = mem_sched.batch_claim().unwrap().inputs;
        for (i, &c) in mem_fixture.claims.iter().enumerate() {
            mem_fields[(mem_claim_range.start as usize) + i] = Some(c);
        }
        let mut mem_vals = Values::new(mem_fields, Vec::new());
        mem_vals.mark_derived(mem_claim_range).unwrap();
        let mem_start =
            EndState::capture(&suite_transcript(HashSuite::Sha3_256, b"bench-mem")).unwrap();
        let mem_decl = memory_read_decl(log_t, reg_bits, ram_bits, has_output, true);
        let mem_lowered = LoweredSchedule::lower(&mem_sched, &mem_decl).unwrap();
        let init_len = mem_fixture.ram_initial.len().max(1);
        let ranges_len = mem_fixture.ram_ranges.len().max(1);

        let mem_engine_vram_bytes = {
            let mut s = Shape::new(1, 1, Vec::new());
            let _ = MemoryReadShape::declare(
                &mut s,
                &mem_lowered,
                log_t,
                reg_bits,
                ram_bits,
                init_len,
                has_output,
                11..=11,
            )
            .unwrap();
            let _ = s.table::<F128>(cycles.div_ceil(4), 11..=11).unwrap();
            let _ = s.table::<F128>(cycles, 11..=11).unwrap();
            let _ = s.table::<F128>(cycles / 2, 11..=11).unwrap();
            let _ = s.table::<F128>(cycles, 11..=11).unwrap();
            let _ = s.table::<F128>(init_len, 11..=11).unwrap();
            let _ = s.table::<F128>(64, 11..=11).unwrap();
            if has_output {
                let _ = s.table::<F128>((ram_words / 2).max(1), 11..=11).unwrap();
                let _ = s.table::<F128>((ram_words / 2).max(1), 11..=11).unwrap();
            }
            arena_bytes(&s).unwrap()
        };
        let mem_existing_vram_bytes = {
            let mut s = Shape::new(1, 1, Vec::new());
            let _ = ExistingMemoryReadShape::declare(
                &mut s,
                mem_sched.clone(),
                log_t,
                reg_bits,
                ram_bits,
                has_output,
                11..=11,
            )
            .unwrap();
            let _ = s.table::<F128>(cycles.div_ceil(4), 11..=11).unwrap();
            let _ = s.table::<F128>(cycles, 11..=11).unwrap();
            let _ = s.table::<F128>(cycles / 2, 11..=11).unwrap();
            let _ = s.table::<F128>(cycles, 11..=11).unwrap();
            let _ = s.table::<F128>(init_len, 11..=11).unwrap();
            let _ = s.table::<F128>(64, 11..=11).unwrap();
            let _ = s.table::<F128>(ranges_len, 11..=11).unwrap();
            if has_output {
                let _ = s.table::<F128>((ram_words / 2).max(1), 11..=11).unwrap();
                let _ = s.table::<F128>((ram_words / 2).max(1), 11..=11).unwrap();
            }
            arena_bytes(&s).unwrap()
        };

        let mut shape = Shape::new(log_t.min(23) as u32, 1, Vec::new());
        let mem_shape = MemoryReadShape::declare(
            &mut shape,
            &mem_lowered,
            log_t,
            reg_bits,
            ram_bits,
            init_len,
            has_output,
            11..=11,
        )
        .unwrap();
        let existing_shape = ExistingMemoryReadShape::declare(
            &mut shape,
            mem_sched.clone(),
            log_t,
            reg_bits,
            ram_bits,
            has_output,
            12..=12,
        )
        .unwrap();
        let reg_ops_id = shape.table(cycles.div_ceil(4), 11..=12).unwrap();
        let reg_inc_id = shape.table(cycles, 11..=12).unwrap();
        let ram_trace_id = shape.table(cycles / 2, 11..=12).unwrap();
        let ram_inc_id = shape.table(cycles, 11..=12).unwrap();
        let ram_init_id = shape.table(init_len, 11..=12).unwrap();
        let ram_lift_id = shape.table(64, 11..=12).unwrap();
        let ram_ranges_id = shape.table(ranges_len, 11..=12).unwrap();
        let out_ids = has_output.then(|| {
            (
                shape.table((ram_words / 2).max(1), 11..=12).unwrap(),
                shape.table((ram_words / 2).max(1), 11..=12).unwrap(),
            )
        });
        let mem_combined_vram_bytes = arena_bytes(&shape).unwrap();

        if dry_run {
            println!(
                "{{\"dry_run\":true,\"log_t\":{log_t},\"ram_bits\":{ram_bits},\"reg_bits\":{reg_bits},\
                 \"has_output\":{has_output},\"iters\":{iters},\
                 \"outer_3w_fixture_ms\":{:.1},\"outer_res_fixture_ms\":{:.1},\"mem_fixture_ms\":{mem_fixture_ms:.1},\
                 \"outer_3w_engine_vram_bytes\":{},\"outer_3w_existing_vram_bytes\":{},\"outer_3w_combined_vram_bytes\":{},\
                 \"outer_res_engine_vram_bytes\":{},\"outer_res_existing_vram_bytes\":{},\"outer_res_combined_vram_bytes\":{},\
                 \"mem_engine_vram_bytes\":{mem_engine_vram_bytes},\"mem_existing_vram_bytes\":{mem_existing_vram_bytes},\
                 \"mem_combined_vram_bytes\":{mem_combined_vram_bytes}}}",
                outer_3w.fixture_ms,
                outer_res.fixture_ms,
                outer_3w.engine_vram_bytes,
                outer_3w.existing_vram_bytes,
                outer_3w.combined_vram_bytes,
                outer_res.engine_vram_bytes,
                outer_res.existing_vram_bytes,
                outer_res.combined_vram_bytes,
            );
            return;
        }

        let dev = Device::new(0, &shape).unwrap();
        let ctx = dev.begin().unwrap();
        let reg_ops_dev =
            DeviceTable::from_host(&ctx, reg_ops_id, &mem_fixture.reg_ops_packed).unwrap();
        drop(mem_fixture.reg_ops_packed);
        let reg_inc_dev = DeviceTable::from_host(&ctx, reg_inc_id, &mem_fixture.reg_inc).unwrap();
        drop(mem_fixture.reg_inc);
        let ram_trace = upload_packed_ram_trace(
            &ctx,
            ram_trace_id,
            &mem_fixture.ram_trace_packed,
            ram_bits,
            log_t,
        )
        .unwrap();
        drop(mem_fixture.ram_trace_packed);
        let ram_inc_dev = DeviceTable::from_host(&ctx, ram_inc_id, &mem_fixture.ram_inc).unwrap();
        drop(mem_fixture.ram_inc);
        let ram_initial_count = mem_fixture.ram_initial.len();
        let ram_initial =
            RamInitial::upload(&ctx, ram_init_id, &mem_fixture.ram_initial, ram_bits).unwrap();
        drop(mem_fixture.ram_initial);
        let ram_lift_dev =
            DeviceTable::from_host(&ctx, ram_lift_id, &mem_fixture.ram_lift).unwrap();
        let ram_ranges =
            RamRanges::upload(&ctx, ram_ranges_id, &mem_fixture.ram_ranges, ram_bits).unwrap();
        let out_dev = mem_fixture.output.map(|(fw_host, io_host, window, tau)| {
            let (fw_id, io_id) = out_ids.unwrap();
            let fw_dev = DeviceTable::from_host(&ctx, fw_id, &fw_host).unwrap();
            let io_dev = DeviceTable::from_host(&ctx, io_id, &io_host).unwrap();
            (fw_dev, io_dev, window, tau)
        });

        let engine_inputs = MemoryReadInputs {
            reg_operands: &reg_ops_dev,
            reg_inc: &reg_inc_dev,
            reg_coeffs: mem_fixture.reg_coeffs,
            reg_initial: &mem_fixture.reg_initial,
            ram_trace: ram_trace.table(),
            ram_inc: &ram_inc_dev,
            ram_initial: ram_initial.table(),
            ram_initial_count,
            ram_lift: &ram_lift_dev,
            ram_ranges: &mem_fixture.ram_ranges,
            ram_gamma: mem_fixture.ram_gamma,
            r_cycle: &mem_fixture.r_cycle,
            output: out_dev
                .as_ref()
                .map(|(fw_dev, io_dev, window, tau)| RamOutputInputs {
                    final_words: fw_dev,
                    io: io_dev,
                    window: window.clone(),
                    tau,
                }),
        };
        let existing_inputs = ExistingMemoryReadInputs {
            reg_operands: &reg_ops_dev,
            reg_inc: &reg_inc_dev,
            reg_coeffs: mem_fixture.reg_coeffs,
            reg_initial: &mem_fixture.reg_initial,
            ram_trace: &ram_trace,
            ram_inc: &ram_inc_dev,
            ram_initial: &ram_initial,
            ram_lift: &ram_lift_dev,
            ram_ranges: &ram_ranges,
            ram_gamma: mem_fixture.ram_gamma,
            r_cycle: &mem_fixture.r_cycle,
            output: out_dev
                .as_ref()
                .map(|(fw_dev, io_dev, window, tau)| RamOutputInputs {
                    final_words: fw_dev,
                    io: io_dev,
                    window: window.clone(),
                    tau,
                }),
        };

        // Warm-up (excluded from timing) + byte-identical parity check.
        let (eng_run, mem_metrics) = run_memory_read(
            &ctx,
            &mem_shape,
            &mem_sched,
            &mem_start,
            &mem_vals,
            &engine_inputs,
        )
        .unwrap();
        let warm_ext_before = TelemetrySnapshot::now();
        let ext_run = run_existing_memory_read(
            &ctx,
            &existing_shape,
            &mem_start,
            &mem_vals,
            &existing_inputs,
        )
        .unwrap();
        let warm_ext_delta = TelemetrySnapshot::now().since(warm_ext_before);
        assert_runs_byte_identical("bench-memory-read-parity", &mem_sched, &eng_run, &ext_run);
        ctx.sync().unwrap();

        let mut mem_eng_samples = Vec::with_capacity(iters);
        let mut mem_engine_syncs = 0u64;
        for i in 0..iters {
            let before = TelemetrySnapshot::now();
            let t0 = Instant::now();
            let _ = run_memory_read(
                &ctx,
                &mem_shape,
                &mem_sched,
                &mem_start,
                &mem_vals,
                &engine_inputs,
            )
            .unwrap();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            if i == 0 {
                mem_engine_syncs = TelemetrySnapshot::now().since(before).waits;
            }
            mem_eng_samples.push(elapsed_ms);
        }
        let (mem_engine_ms, mem_engine_min_ms) = median_and_min(&mut mem_eng_samples);
        ctx.sync().unwrap();

        let mut mem_ext_samples = Vec::with_capacity(iters);
        let mut mem_existing_launches = 0u64;
        let mut mem_existing_graph_nodes = warm_ext_delta.graph_nodes;
        let mut mem_existing_syncs = 0u64;
        for i in 0..iters {
            let before = TelemetrySnapshot::now();
            let t0 = Instant::now();
            let _ = run_existing_memory_read(
                &ctx,
                &existing_shape,
                &mem_start,
                &mem_vals,
                &existing_inputs,
            )
            .unwrap();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            if i == 0 {
                let delta = TelemetrySnapshot::now().since(before);
                mem_existing_launches = delta.launches;
                mem_existing_graph_nodes = mem_existing_graph_nodes.max(delta.graph_nodes);
                mem_existing_syncs = delta.waits;
            }
            mem_ext_samples.push(elapsed_ms);
        }
        let (mem_existing_ms, mem_existing_min_ms) = median_and_min(&mut mem_ext_samples);

        let outer_ratio = outer_3w.engine_ms / outer_3w.existing_ms;
        let outer_res_ratio = outer_res.engine_ms / outer_res.existing_ms;
        let mem_ratio = mem_engine_ms / mem_existing_ms;
        let verdict = if outer_ratio <= 1.05 && outer_res_ratio <= 1.05 && mem_ratio <= 1.05 {
            "GO"
        } else {
            "NO-GO"
        };
        println!(
            "{{\"log_t\":{log_t},\"ram_bits\":{ram_bits},\"reg_bits\":{reg_bits},\
             \"has_output\":{has_output},\"has_protection\":true,\
             \"warmup_iters\":1,\"iters\":{iters},\
             \"spartan_outer_engine_ms\":{:.3},\"spartan_outer_engine_min_ms\":{:.3},\
             \"spartan_outer_existing_ms\":{:.3},\"spartan_outer_existing_min_ms\":{:.3},\
             \"spartan_outer_ratio\":{outer_ratio:.4},\
             \"spartan_outer_engine_launches\":{},\"spartan_outer_engine_syncs\":{},\
             \"spartan_outer_existing_launches\":{},\"spartan_outer_existing_graph_nodes\":{},\"spartan_outer_existing_syncs\":{},\
             \"spartan_outer_resident_engine_ms\":{:.3},\"spartan_outer_resident_engine_min_ms\":{:.3},\
             \"spartan_outer_resident_existing_ms\":{:.3},\"spartan_outer_resident_existing_min_ms\":{:.3},\
             \"spartan_outer_resident_ratio\":{outer_res_ratio:.4},\
             \"spartan_outer_resident_engine_launches\":{},\"spartan_outer_resident_engine_syncs\":{},\
             \"spartan_outer_resident_existing_launches\":{},\"spartan_outer_resident_existing_graph_nodes\":{},\"spartan_outer_resident_existing_syncs\":{},\
             \"memory_read_engine_ms\":{mem_engine_ms:.3},\"memory_read_engine_min_ms\":{mem_engine_min_ms:.3},\
             \"memory_read_existing_ms\":{mem_existing_ms:.3},\"memory_read_existing_min_ms\":{mem_existing_min_ms:.3},\
             \"memory_read_ratio\":{mem_ratio:.4},\
             \"memory_read_engine_launches\":{},\"memory_read_engine_kernels\":{},\"memory_read_engine_syncs\":{mem_engine_syncs},\
             \"memory_read_existing_launches\":{mem_existing_launches},\"memory_read_existing_graph_nodes\":{mem_existing_graph_nodes},\"memory_read_existing_syncs\":{mem_existing_syncs},\
             \"vram_outer_3w_combined_bytes\":{},\"vram_outer_res_combined_bytes\":{},\"vram_mem_combined_bytes\":{mem_combined_vram_bytes},\
             \"verdict\":\"{verdict}\"}}",
            outer_3w.engine_ms,
            outer_3w.engine_min_ms,
            outer_3w.existing_ms,
            outer_3w.existing_min_ms,
            outer_3w.engine_launches,
            outer_3w.engine_syncs,
            outer_3w.existing_launches,
            outer_3w.existing_graph_nodes,
            outer_3w.existing_syncs,
            outer_res.engine_ms,
            outer_res.engine_min_ms,
            outer_res.existing_ms,
            outer_res.existing_min_ms,
            outer_res.engine_launches,
            outer_res.engine_syncs,
            outer_res.existing_launches,
            outer_res.existing_graph_nodes,
            outer_res.existing_syncs,
            mem_metrics.launches,
            mem_metrics.kernels,
            outer_3w.combined_vram_bytes,
            outer_res.combined_vram_bytes,
        );
    }

    // keep: (c) ground-truth invariant: bisecting probe verifying bje_eq_build (split point, protected-range weight, and suffix windows) against pure-Rust LSB-first eq_table_cpu
    #[test]
    #[ignore = "device suite: engine spike (RTX 5090 rental)"]
    fn device_bisect_eq_build() {
        let mut rng = ChaCha20Rng::seed_from_u64(0xB15E_0001);
        for bits in [5usize, 8, 13] {
            let point: Vec<F128> = (0..bits).map(|_| rng_f128(&mut rng)).collect();
            let (lo_bits, _, _) = split_point_layout(bits, false);
            let lo_len = 1usize << lo_bits;
            let ranges = [2u64..7u64, 12u64..19u64];
            let gamma = rng_f128(&mut rng);
            let (split_actual, pw_actual) =
                bisect_eq_split(&point, lo_bits, &ranges, gamma).unwrap();
            let expected_lo = eq_table_cpu(&point[..lo_bits as usize]);
            let expected_hi = eq_table_cpu(&point[lo_bits as usize..]);
            for (i, (&a, &e)) in split_actual[..lo_len].iter().zip(&expected_lo).enumerate() {
                assert_eq!(
                    a,
                    e,
                    "bje_eq_build(split bits={bits}) lo[{i}]: actual=0x{:032x} expected=0x{:032x}",
                    a.to_raw(),
                    e.to_raw()
                );
            }
            for (i, (&a, &e)) in split_actual[lo_len..].iter().zip(&expected_hi).enumerate() {
                assert_eq!(
                    a,
                    e,
                    "bje_eq_build(split bits={bits}) hi[{i}]: actual=0x{:032x} expected=0x{:032x}",
                    a.to_raw(),
                    e.to_raw()
                );
            }
            let expected_pw = protected_mask_cpu(&point, &ranges, gamma, 0);
            assert_eq!(
                pw_actual,
                expected_pw,
                "bje_eq_build(split bits={bits}) pw_out: actual=0x{:032x} expected=0x{:032x}",
                pw_actual.to_raw(),
                expected_pw.to_raw()
            );

            let suffix_actual = bisect_eq_suffix(&point).unwrap();
            let windows = suffix_windows(bits);
            for (round, win) in windows.iter().enumerate() {
                let tail = &point[round + 1..];
                let lb = win.lo_bits as usize;
                let exp_lo = eq_table_cpu(&tail[..lb]);
                let exp_hi = eq_table_cpu(&tail[lb..]);
                for (i, &e) in exp_lo.iter().enumerate() {
                    let a = suffix_actual[win.lo_offset as usize + i];
                    assert_eq!(
                        a,
                        e,
                        "bje_eq_build(suffix bits={bits} round={round}) lo[{i}]: actual=0x{:032x} expected=0x{:032x}",
                        a.to_raw(),
                        e.to_raw()
                    );
                }
                for (i, &e) in exp_hi.iter().enumerate() {
                    let a = suffix_actual[win.hi_offset as usize + i];
                    assert_eq!(
                        a,
                        e,
                        "bje_eq_build(suffix bits={bits} round={round}) hi[{i}]: actual=0x{:032x} expected=0x{:032x}",
                        a.to_raw(),
                        e.to_raw()
                    );
                }
            }
        }
    }

    // keep: (c) ground-truth invariant: bisecting probe verifying single fold (bje_ram_addr_fold) and single bind+round (bje_round_fused scalar and warp-32 coalesced paths) against pure-Rust references
    #[test]
    #[ignore = "device suite: engine spike (RTX 5090 rental)"]
    fn device_bisect_bind_and_round() {
        let mut rng = ChaCha20Rng::seed_from_u64(0xB15E_0002);

        // 1. Single fold: `bje_ram_addr_fold` (1-step and 2-step).
        let slices = 6usize;
        let stride = 64u32;
        let r0 = rng_f128(&mut rng);
        let r1 = rng_f128(&mut rng);
        for steps in [1u32, 2u32] {
            let input: Vec<F128> = (0..slices * stride as usize)
                .map(|_| rng_f128(&mut rng))
                .collect();
            let folded =
                bisect_ram_addr_fold(&input, slices, stride, stride, r0, r1, steps).unwrap();
            let new_w = (stride >> steps) as usize;
            for s in 0..slices {
                let mut expected = input[s * stride as usize..(s + 1) * stride as usize].to_vec();
                bind_low_cpu(&mut expected, r0);
                if steps == 2 {
                    bind_low_cpu(&mut expected, r1);
                }
                for j in 0..new_w {
                    let a = folded[s * stride as usize + j];
                    let e = expected[j];
                    assert_eq!(
                        a,
                        e,
                        "bje_ram_addr_fold(steps={steps}) slice={s} slot={j}: actual=0x{:032x} expected=0x{:032x}",
                        a.to_raw(),
                        e.to_raw()
                    );
                }
            }
        }

        // 2. Single bind + round: `bje_round_fused` (scalar pairs=8 and warp-32 coalesced pairs=64).
        let cases = [
            (SummandKind::SpartanOuter, 8usize, None, false, false),
            (
                SummandKind::SpartanOuter,
                8,
                Some(rng_f128(&mut rng)),
                false,
                true,
            ),
            (
                SummandKind::SpartanOuter,
                64,
                Some(rng_f128(&mut rng)),
                false,
                false,
            ),
            (
                SummandKind::PairQuad,
                64,
                Some(rng_f128(&mut rng)),
                true,
                false,
            ),
        ];
        for (idx, &(summand, pairs, challenge, at_one, zero_tau)) in cases.iter().enumerate() {
            let cols = match summand {
                SummandKind::SpartanOuter => 3,
                SummandKind::PairQuad => 2,
                SummandKind::PairedReg => 4,
            };
            let in_len = if challenge.is_some() {
                4 * pairs
            } else {
                2 * pairs
            };
            let from: Vec<Vec<F128>> = (0..cols)
                .map(|_| (0..in_len).map(|_| rng_f128(&mut rng)).collect())
                .collect();
            let pair_bits = pairs.ilog2() as usize;
            let pair_pt: Vec<F128> = (0..pair_bits).map(|_| rng_f128(&mut rng)).collect();
            let (lo_bits, _, _) = split_point_layout(pair_bits, false);
            let eq_lo = eq_table_cpu(&pair_pt[..lo_bits as usize]);
            let eq_hi = eq_table_cpu(&pair_pt[lo_bits as usize..]);
            let tau = if zero_tau {
                F128::zero()
            } else {
                rng_f128(&mut rng)
            };

            let mut bound_ref = from.clone();
            if let Some(r) = challenge {
                for col in &mut bound_ref {
                    bind_low_cpu(col, r);
                }
            }
            let lo_mask = (1usize << lo_bits) - 1;
            let (mut q0, mut q1, mut q2) = (F128::zero(), F128::zero(), F128::zero());
            for i in 0..pairs {
                let w = eq_lo[i & lo_mask] * eq_hi[i >> lo_bits];
                match summand {
                    SummandKind::SpartanOuter => {
                        let (a0, a1) = (bound_ref[0][2 * i], bound_ref[0][2 * i + 1]);
                        let (b0, b1) = (bound_ref[1][2 * i], bound_ref[1][2 * i + 1]);
                        let (c0, c1) = (bound_ref[2][2 * i], bound_ref[2][2 * i + 1]);
                        q0 += w * (a0 * b0 + c0);
                        q1 += w * (a1 * b1 + c1);
                        q2 += w * ((a0 + a1) * (b0 + b1));
                    }
                    SummandKind::PairQuad => {
                        let (x0, x1) = (bound_ref[0][2 * i], bound_ref[0][2 * i + 1]);
                        let (y0, y1) = (bound_ref[1][2 * i], bound_ref[1][2 * i + 1]);
                        q0 += w * (x0 * y0);
                        q1 += w * (x1 * y1);
                        q2 += w * ((x0 + x1) * (y0 + y1));
                    }
                    SummandKind::PairedReg => unreachable!(),
                }
            }
            let l0 = F128::one() + tau;
            let initial_claim = l0 * q0 + tau * q1;
            let b = q0 + q1 + q2;
            let expected_poly = [l0 * q0, l0 * b + q0, l0 * q2 + b, q2];

            let (out_banks, actual_poly) = bisect_fused_round(
                summand,
                &from,
                &eq_lo,
                &eq_hi,
                lo_bits,
                tau,
                initial_claim,
                challenge,
                at_one,
            )
            .unwrap();
            for k in 0..cols {
                for (i, (&a, &e)) in out_banks[k].iter().zip(&bound_ref[k]).enumerate() {
                    assert_eq!(
                        a,
                        e,
                        "bje_round_fused(case={idx} pairs={pairs}) bank[{k}][{i}]: actual=0x{:032x} expected=0x{:032x}",
                        a.to_raw(),
                        e.to_raw()
                    );
                }
            }
            for k in 0..4 {
                assert_eq!(
                    actual_poly[k],
                    expected_poly[k],
                    "bje_round_fused(case={idx} pairs={pairs}) poly[{k}]: actual=0x{:032x} expected=0x{:032x}",
                    actual_poly[k].to_raw(),
                    expected_poly[k].to_raw()
                );
            }
        }
    }

    // keep: (c) ground-truth invariant: bisecting probe running every spartan.outer engine kernel path (untiled + tiled rows, resident round-0 fast path, decode, fused, BitsLate, tail) solely against pure-Rust CPU ground truth
    #[test]
    #[ignore = "device suite: engine spike (RTX 5090 rental)"]
    fn device_bisect_outer_cpu_only() {
        // 1. Untiled regular + irregular patches + tau=0 (RowsFirst, log_t=6).
        for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
            let fixture = OuterFixture::regular_with_patches(0x101, 6, 64, true);
            let (schedule, values) = build_outer_schedule_protocol(6);
            let mut cpu_transcript = suite_transcript(suite, b"bisect-outer-reg");
            let start = EndState::capture(&cpu_transcript).unwrap();
            let mut cpu_sink = CpuOuterSink::new(&fixture, BindOrder::RowsFirst);
            let expected = run_host(
                &schedule,
                &mut cpu_transcript,
                &mut values.clone(),
                &mut cpu_sink,
            )
            .unwrap();

            let decl = spartan_outer_decl(6, BindOrder::RowsFirst);
            let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
            let mut shape = Shape::new(6, 1, Vec::new());
            let outer_shape =
                OuterShape::declare(&mut shape, &lowered, 6, BindOrder::RowsFirst, 0..=0).unwrap();
            let w_id = shape
                .table(fixture.words_u64.len().div_ceil(2), 0..=0)
                .unwrap();
            let f_id = shape
                .table(fixture.flags.len().div_ceil(16), 0..=0)
                .unwrap();
            let p_id = shape
                .table((fixture.irregular.len() * ROW_PATCH_FIELDS).max(1), 0..=0)
                .unwrap();
            let dev = Device::new(0, &shape).unwrap();
            let ctx = dev.begin().unwrap();
            let (words, flags, patches) = upload_outer_fixture(&ctx, [w_id, f_id, p_id], &fixture);
            let (actual, _) = run_spartan_outer(
                &ctx,
                &outer_shape,
                &schedule,
                &start,
                &values,
                &OuterInputs {
                    words: &words,
                    flags: &flags,
                    patches: patches.as_ref(),
                    patch_count: fixture.irregular.len(),
                    resident_words: false,
                    active_cycles: fixture.active_cycles,
                    tau: &fixture.tau,
                    resident_zero_round0: false,
                },
            )
            .unwrap();
            assert_runs_byte_identical(
                &format!("bisect-outer-untiled-{suite:?}"),
                &schedule,
                &actual,
                &expected,
            );
        }

        // 2. Tiled row rounds (`log_t = 16, active_cycles = 256` -> `eq_lo_bits == 8`,
        //    exercising the exact tiled `bje_outer_rows` / `bje_outer_rows0_resident` loops).
        for &(label, resident, r0_fast) in &[
            ("tiled-regular", false, false),
            ("tiled-resident-std", true, false),
            ("tiled-resident-r0", true, true),
        ] {
            let fixture = if resident {
                OuterFixture::resident_checked(0x711E, 16, 256)
            } else {
                OuterFixture::regular_with_patches(0x711F, 16, 256, false)
            };
            let (schedule, values) = build_outer_schedule_protocol(16);
            let mut cpu_transcript = suite_transcript(HashSuite::Sha3_256, label.as_bytes());
            let start = EndState::capture(&cpu_transcript).unwrap();
            let mut cpu_sink = SparseCpuOuterSink::new(&fixture);
            let expected = run_host(
                &schedule,
                &mut cpu_transcript,
                &mut values.clone(),
                &mut cpu_sink,
            )
            .unwrap();

            let decl = spartan_outer_decl(16, BindOrder::RowsFirst);
            let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
            let mut shape = Shape::new(16, 1, Vec::new());
            let outer_shape =
                OuterShape::declare(&mut shape, &lowered, 16, BindOrder::RowsFirst, 0..=0).unwrap();
            let w_id = shape
                .table(fixture.words_u64.len().div_ceil(2), 0..=0)
                .unwrap();
            let f_id = shape
                .table(fixture.flags.len().div_ceil(16), 0..=0)
                .unwrap();
            let p_id = shape
                .table((fixture.irregular.len() * ROW_PATCH_FIELDS).max(1), 0..=0)
                .unwrap();
            let dev = Device::new(0, &shape).unwrap();
            let ctx = dev.begin().unwrap();
            let (words, flags, patches) = upload_outer_fixture(&ctx, [w_id, f_id, p_id], &fixture);
            let (actual, _) = run_spartan_outer(
                &ctx,
                &outer_shape,
                &schedule,
                &start,
                &values,
                &OuterInputs {
                    words: &words,
                    flags: &flags,
                    patches: patches.as_ref(),
                    patch_count: fixture.irregular.len(),
                    resident_words: resident,
                    active_cycles: fixture.active_cycles,
                    tau: &fixture.tau,
                    resident_zero_round0: r0_fast,
                },
            )
            .unwrap();
            assert_runs_byte_identical(
                &format!("bisect-outer-{label}"),
                &schedule,
                &actual,
                &expected,
            );
        }

        // 3. `BindOrder::BitsLate` (regular + patches, unpadded `log_t=6` and padded `log_t=8`).
        for &(log_t, active) in &[(6usize, 64usize), (8, 64)] {
            let bl_fixture =
                OuterFixture::regular_with_patches(0x309 + log_t as u64, log_t, active, false);
            let (bl_sched, bl_vals) = build_outer_schedule_protocol(log_t);
            let mut bl_t = suite_transcript(HashSuite::Keccak256, b"bisect-bits-late");
            let bl_start = EndState::capture(&bl_t).unwrap();
            let mut bl_sink = CpuOuterSink::new(&bl_fixture, BindOrder::BitsLate);
            let bl_expected =
                run_host(&bl_sched, &mut bl_t, &mut bl_vals.clone(), &mut bl_sink).unwrap();
            let bl_decl = spartan_outer_decl(log_t, BindOrder::BitsLate);
            let bl_lowered = LoweredSchedule::lower(&bl_sched, &bl_decl).unwrap();
            let mut bl_shape_arena = Shape::new(log_t as u32, 1, Vec::new());
            let bl_shape = OuterShape::declare(
                &mut bl_shape_arena,
                &bl_lowered,
                log_t,
                BindOrder::BitsLate,
                0..=0,
            )
            .unwrap();
            let w_id = bl_shape_arena
                .table(bl_fixture.words_u64.len().div_ceil(2), 0..=0)
                .unwrap();
            let f_id = bl_shape_arena
                .table(bl_fixture.flags.len().div_ceil(16), 0..=0)
                .unwrap();
            let p_id = bl_shape_arena
                .table(
                    (bl_fixture.irregular.len() * ROW_PATCH_FIELDS).max(1),
                    0..=0,
                )
                .unwrap();
            let dev = Device::new(0, &bl_shape_arena).unwrap();
            let ctx = dev.begin().unwrap();
            let (words, flags, patches) =
                upload_outer_fixture(&ctx, [w_id, f_id, p_id], &bl_fixture);
            let (bl_actual, _) = run_spartan_outer(
                &ctx,
                &bl_shape,
                &bl_sched,
                &bl_start,
                &bl_vals,
                &OuterInputs {
                    words: &words,
                    flags: &flags,
                    patches: patches.as_ref(),
                    patch_count: bl_fixture.irregular.len(),
                    resident_words: false,
                    active_cycles: bl_fixture.active_cycles,
                    tau: &bl_fixture.tau,
                    resident_zero_round0: false,
                },
            )
            .unwrap();
            assert_runs_byte_identical(
                &format!("bisect-outer-bits-late-T{log_t}"),
                &bl_sched,
                &bl_actual,
                &bl_expected,
            );
        }
    }

    // keep: (c) ground-truth invariant: bisecting probe running every memory.read engine kernel path (reg checkpoints/scan/decode slow+fast/claims untiled+tiled, ram radix/checkpoints/fold/scan prot+unprot/cycle multi-chunk, ram_output_check, tail) solely against pure-Rust CPU ground truth
    #[test]
    #[ignore = "device suite: engine spike (RTX 5090 rental)"]
    fn device_bisect_memory_read_cpu_only() {
        let cases = [
            (
                "mask63-3member-prot",
                6usize,
                5usize,
                8usize,
                true,
                true,
                true,
            ),
            ("reg6-2phase-prot", 7, 6, 10, false, true, false),
            ("3phase-output-unprot", 8, 5, 13, true, false, true),
            // `log_t = 13, ram_bits = 5`: hits `reg_decode` fast path (`chunk_len == 128`),
            // tiled `reg_claims` (`lo_bits == 7`), multi-chunk `ram_cycle` (2 chunks of 4096),
            // and warp-32 coalesced `bje_round_fused` (`pairs >= 32`).
            ("fast-decode-2chunk", 13, 5, 5, false, false, false),
        ];

        for &(name, log_t, reg_bits, ram_bits, has_output, has_protection, use_protocol_sched) in
            &cases
        {
            let suite = if use_protocol_sched {
                HashSuite::Sha3_256
            } else {
                HashSuite::Keccak256
            };
            let fixture = MemoryReadFixture::generate(
                0x510 + log_t as u64 + ram_bits as u64,
                log_t,
                reg_bits,
                ram_bits,
                has_output,
                has_protection,
            );
            let (reg_dense, ram_dense, out_dense, claims) = fixture.build_dense_members();
            let decl = memory_read_decl(log_t, reg_bits, ram_bits, has_output, has_protection);
            let (schedule, values) = if use_protocol_sched {
                let (sched, _) = build_memory_read_schedule_protocol(log_t, ram_bits, has_output);
                let mut fields = vec![None; sched.slot_counts().0 as usize];
                let claim = sched.batch_claim().unwrap();
                for (i, &c) in claims.iter().enumerate() {
                    fields[(claim.inputs.start as usize) + i] = Some(c);
                }
                let mut vals = Values::new(fields, Vec::new());
                vals.mark_derived(claim.inputs).unwrap();
                (sched, vals)
            } else {
                build_synthetic_batch_schedule(&decl, &claims)
            };

            let mut cpu_transcript = suite_transcript(suite, name.as_bytes());
            let start = EndState::capture(&cpu_transcript).unwrap();
            let mut cpu_sink =
                CpuMemoryReadSink::new(&fixture, reg_dense, ram_dense, out_dense, claims[0]);
            let expected = run_host(
                &schedule,
                &mut cpu_transcript,
                &mut values.clone(),
                &mut cpu_sink,
            )
            .unwrap();

            let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
            let mut shape = Shape::new(log_t as u32, 1, Vec::new());
            let mem_shape = MemoryReadShape::declare(
                &mut shape,
                &lowered,
                log_t,
                reg_bits,
                ram_bits,
                fixture.ram_initial.len().max(1),
                has_output,
                0..=0,
            )
            .unwrap();

            let cycles = 1usize << log_t;
            let ram_words = 1usize << ram_bits;
            let reg_ops_id = shape.table(cycles.div_ceil(4), 0..=0).unwrap();
            let reg_inc_id = shape.table(cycles, 0..=0).unwrap();
            let ram_trace_id = shape.table(cycles / 2, 0..=0).unwrap();
            let ram_inc_id = shape.table(cycles, 0..=0).unwrap();
            let ram_init_id = shape
                .table(fixture.ram_initial.len().max(1), 0..=0)
                .unwrap();
            let ram_lift_id = shape.table(64, 0..=0).unwrap();
            let out_final_id = shape.table((ram_words / 2).max(1), 0..=0).unwrap();
            let out_io_id = shape.table((ram_words / 2).max(1), 0..=0).unwrap();

            let dev = Device::new(0, &shape).unwrap();
            let ctx = dev.begin().unwrap();
            let reg_ops_dev = DeviceTable::from_host(
                &ctx,
                reg_ops_id,
                &pack_operands(fixture.reg_ops.iter().copied()),
            )
            .unwrap();
            let reg_inc_dev = DeviceTable::from_host(&ctx, reg_inc_id, &fixture.reg_inc).unwrap();
            let ram_trace = RamTrace::upload(
                &ctx,
                ram_trace_id,
                &fixture.ram_addrs,
                &fixture.ram_stores,
                ram_bits,
                log_t,
            )
            .unwrap();
            let ram_inc_dev = DeviceTable::from_host(&ctx, ram_inc_id, &fixture.ram_inc).unwrap();
            let ram_initial =
                RamInitial::upload(&ctx, ram_init_id, &fixture.ram_initial, ram_bits).unwrap();
            let ram_lift_dev =
                DeviceTable::from_host(&ctx, ram_lift_id, &fixture.ram_lift).unwrap();
            let out_tables = fixture
                .output
                .as_ref()
                .map(|(final_words, io, window, tau)| {
                    let fw = DeviceTable::from_host(&ctx, out_final_id, &pack_words(final_words))
                        .unwrap();
                    let io_t = DeviceTable::from_host(&ctx, out_io_id, &pack_words(io)).unwrap();
                    (fw, io_t, window.clone(), tau.as_slice())
                });

            let (actual, metrics) = run_memory_read(
                &ctx,
                &mem_shape,
                &schedule,
                &start,
                &values,
                &MemoryReadInputs {
                    reg_operands: &reg_ops_dev,
                    reg_inc: &reg_inc_dev,
                    reg_coeffs: fixture.reg_coeffs,
                    reg_initial: &fixture.reg_initial,
                    ram_trace: ram_trace.table(),
                    ram_inc: &ram_inc_dev,
                    ram_initial: ram_initial.table(),
                    ram_initial_count: fixture.ram_initial.len(),
                    ram_lift: &ram_lift_dev,
                    ram_ranges: &fixture.ram_ranges,
                    ram_gamma: fixture.ram_gamma,
                    r_cycle: &fixture.r_cycle,
                    output: out_tables
                        .as_ref()
                        .map(|(fw, io_t, window, tau)| RamOutputInputs {
                            final_words: fw,
                            io: io_t,
                            window: window.clone(),
                            tau,
                        }),
                },
            )
            .unwrap();
            assert_eq!(metrics.readbacks, 1);
            assert_runs_byte_identical(
                &format!("bisect-memory-read-{name}-{suite:?}"),
                &schedule,
                &actual,
                &expected,
            );
        }
    }
}
