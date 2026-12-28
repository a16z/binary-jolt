//! Device parity check for the Phase P2 batch engine core against the CPU prover.

use std::ptr;
use std::sync::Arc;

use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::ram_output::RamOutputCore;
use binary_jolt_transcript::schedule::{
    run_host, BatchClaim, Channel, EndState, Failure, FieldSource, Op, OpSink, ProducerInputs,
    RoundEncoding, RoundForm, RoundMessage, Schedule, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::ProveRounds;
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

use super::{
    compute_tail_start, grid_blocks, suffix_fields, suffix_windows, BatchDecl, BatchSession,
    BindOrder, CoreStorage, EqMode, EqSource, EvalDecl, Expr, FusedRoundArgs, LoweredSchedule,
    MemberDecl, PhaseDecl, PhaseKind, Strategy, SummandKind, TableLease, TailMember, ABSENT,
    FUSED_WRITE_OUT, MAX_MEMBERS, SINK_AT_ONE, SINK_CLAIM_KNOWN, SINK_FINISH_ROUND,
    SINK_GRUEN_CUBIC, SINK_GRUEN_FIRST, SINK_RESET_WIRE, TAIL_PRESENT,
};
use crate::device::{Device, DeviceTable, Shape};

const TAG: [u8; TAG_BYTES] = protocol_tag(b"p2 engine core parity");
const N_VARS: usize = 14;
const DEGREE: usize = 3;

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &7u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw((u128::from(mix(seed)) << 64) | u128::from(mix(!seed)))
}

fn eq_eval(point: &[F128], index: usize) -> F128 {
    point
        .iter()
        .enumerate()
        .map(|(k, &r)| {
            if (index >> k) & 1 == 1 {
                r
            } else {
                F128::one() + r
            }
        })
        .product()
}

fn build_schedule(rounds: usize) -> Schedule {
    let slot = |start: usize, len: usize| ValueRange {
        start: start as u32,
        len: len as u32,
    };
    let draws = 1 + rounds;
    let mut builder = Schedule::builder((1 + draws + 1) as u32, 0, 0);
    let mut ops = vec![Op::Label(&TAG), Op::Squeeze { into: slot(1, 1) }];
    for round in 0..rounds {
        ops.push(Op::AbsorbRound {
            round: round as u32,
            form: RoundForm::Plain { degree: DEGREE },
            encoding: RoundEncoding::Private,
        });
        ops.push(Op::Squeeze {
            into: slot(2 + round, 1),
        });
    }
    ops.push(Op::Absorb {
        channel: Channel::Public,
        values: slot(1 + draws, 1),
        source: FieldSource::Computed,
    });
    for op in ops {
        #[expect(clippy::unwrap_used, reason = "fixture schedule construction")]
        builder.push(op).unwrap();
    }
    #[expect(clippy::unwrap_used, reason = "fixture schedule construction")]
    builder
        .build(Some(BatchClaim {
            inputs: slot(0, 1),
            coefficients: slot(1, 1),
        }))
        .unwrap()
}

struct CpuRamOutputSink {
    core: RamOutputCore,
    claim: F128,
    last: Option<UnivariatePoly<F128>>,
    output: Option<F128>,
}

impl OpSink for CpuRamOutputSink {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let squeezed = inputs.recorded.squeezed;
        let bind = if round == 0 {
            None
        } else {
            let &r_prev = squeezed.last().ok_or(Failure::Sink)?;
            if let Some(last) = &self.last {
                self.claim = last.evaluate(r_prev);
            }
            Some(r_prev)
        };
        let poly = self
            .core
            .prove_round(bind, round as usize, self.claim)
            .map_err(|_| Failure::Sink)?;
        let scale = squeezed[0];
        let coeff = |k: usize| poly.coefficients().get(k).copied().unwrap_or(F128::zero()) * scale;
        let message = RoundMessage {
            compressed: (0..DEGREE).map(|k| coeff(k + usize::from(k > 0))).collect(),
            omitted: coeff(1),
        };
        self.last = Some(poly);
        Ok(message)
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        if self.output.is_none() {
            let &bind = inputs.recorded.squeezed.last().ok_or(Failure::Sink)?;
            self.core.finish_rounds(bind).map_err(|_| Failure::Sink)?;
            self.output = Some(self.core.final_value());
        }
        self.output.take().ok_or(Failure::Sink)
    }
}

// keep: (c) engine core fused rounds, universal tail, eq builder, and receipt match CPU prover
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
fn core_pair_quad_batch_matches_cpu_prover() {
    let words_len = 1usize << N_VARS;
    let mask_range = 137..14_921;
    let final_words: Vec<u64> = (0..words_len)
        .map(|i| field(0x1000 + i as u64).to_raw() as u64)
        .collect();
    let io = vec![0u64; mask_range.len()];
    let weights: [F128; 64] = std::array::from_fn(|b| field(0x9000 + b as u64));
    let lift = Arc::new(BitLinearMap::new(&weights));

    // Include a singular tau[5] == 0 entry to exercise the Gruen at-one fallback in tail.
    let mut tau: Vec<F128> = (0..N_VARS).map(|i| field(0x2000 + i as u64)).collect();
    tau[5] = F128::zero();

    let mask_col: Vec<F128> = (0..words_len)
        .map(|i| {
            if mask_range.contains(&i) {
                F128::one()
            } else {
                F128::zero()
            }
        })
        .collect();
    let val_col: Vec<F128> = final_words.iter().map(|&w| lift.evaluate(w)).collect();
    let initial_claim: F128 = mask_range
        .clone()
        .map(|i| eq_eval(&tau, i) * val_col[i])
        .sum();

    let schedule = build_schedule(N_VARS);
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    fields[0] = Some(initial_claim);
    let values = Values::new(fields, Vec::new());
    let start = EndState::capture(&tape()).unwrap();

    let mut cpu_sink = CpuRamOutputSink {
        core: RamOutputCore::new(
            Arc::new(final_words),
            mask_range,
            &io,
            Arc::clone(&lift),
            &tau,
        )
        .unwrap(),
        claim: initial_claim,
        last: None,
        output: None,
    };
    let cpu_run = run_host(&schedule, &mut tape(), &mut values.clone(), &mut cpu_sink).unwrap();

    let decl = BatchDecl {
        name: "core.pair_quad",
        members: vec![MemberDecl {
            name: "pair_quad",
            offset: 0,
            bind_order: BindOrder::RowsFirst,
            phases: vec![PhaseDecl {
                name: "gruen_cycles",
                rounds: N_VARS,
                degree: DEGREE as u8,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::PairQuad,
                    decoded_rounds: 0,
                },
                strategy: Strategy::FusedBank,
                expr: Expr::mul(
                    Expr::eq_point(0, "tau"),
                    Expr::mul(Expr::table(0, "mask"), Expr::table(1, "val")),
                ),
            }],
            eval: EvalDecl {
                name: "final_val",
                count: 1,
                requires_operand_claims: false,
                adds_io_extra: false,
            },
            initial_claim_known: true,
        }],
    };
    let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
    let tail_start = compute_tail_start(&decl, &lowered, &[0], &[N_VARS]);
    assert_eq!(tail_start, 2);

    let mut shape = Shape::new(N_VARS as u32, 1, Vec::new());
    let core = CoreStorage::declare(&mut shape, &lowered, 0..=0).unwrap();
    let tau_id = shape.table::<F128>(N_VARS, 0..=0).unwrap();
    let eq_id = shape.table::<F128>(suffix_fields(N_VARS), 0..=0).unwrap();
    let a0_id = shape.table::<F128>(words_len, 0..=0).unwrap();
    let a1_id = shape.table::<F128>(words_len, 0..=0).unwrap();
    let b0_id = shape.table::<F128>(words_len / 2, 0..=0).unwrap();
    let b1_id = shape.table::<F128>(words_len / 2, 0..=0).unwrap();

    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    let tau_dev = DeviceTable::from_host(&ctx, tau_id, &tau).unwrap();
    let eq_dev = ctx.reserve(eq_id, suffix_fields(N_VARS)).unwrap();
    let bank_a = [
        DeviceTable::from_host(&ctx, a0_id, &mask_col).unwrap(),
        DeviceTable::from_host(&ctx, a1_id, &val_col).unwrap(),
    ];
    let bank_b = [
        ctx.reserve(b0_id, words_len / 2).unwrap(),
        ctx.reserve(b1_id, words_len / 2).unwrap(),
    ];

    let mut session = BatchSession::start(&ctx, core, &decl, &lowered, &start, &values).unwrap();
    session.run_prefix().unwrap();
    session
        .build_eq(
            EqSource::Table {
                table: &tau_dev,
                offset: 0,
            },
            &eq_dev,
            N_VARS as u32,
            EqMode::SuffixWindows,
            None,
        )
        .unwrap();

    let windows = suffix_windows(N_VARS);
    let mut active_in_a = true;
    for round in 0..tail_start {
        let pairs = 1u64 << (N_VARS - round - 1);
        let (src, dst) = if active_in_a {
            (&bank_a, &bank_b)
        } else {
            (&bank_b, &bank_a)
        };
        let do_bind = round > 0;
        let challenge_slot = if do_bind {
            lowered.round_challenge_slot(round - 1).unwrap()
        } else {
            ABSENT
        };
        let mut sink_flags = SINK_RESET_WIRE | SINK_FINISH_ROUND;
        if round == 0 {
            sink_flags |= SINK_GRUEN_FIRST | SINK_CLAIM_KNOWN;
        }
        if tau[round] == F128::zero() {
            sink_flags |= SINK_AT_ONE;
        }
        let sink = session
            .make_sink(
                tau_dev.device(),
                0,
                round,
                round,
                DEGREE as u8,
                SINK_GRUEN_CUBIC,
                sink_flags,
                grid_blocks(pairs),
            )
            .unwrap();
        let args = FusedRoundArgs {
            from: [src[0].device(), src[1].device(), ptr::null(), ptr::null()],
            to: if do_bind {
                [
                    dst[0].device_mut(),
                    dst[1].device_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ]
            } else {
                [ptr::null_mut(); 4]
            },
            eq: eq_dev.device(),
            lo_offset: windows[round].lo_offset,
            hi_offset: windows[round].hi_offset,
            pairs,
            lo_bits: windows[round].lo_bits,
            summand: SummandKind::PairQuad as u32,
            challenge_slot,
            flags: if do_bind { FUSED_WRITE_OUT } else { 0 },
            sink,
        };
        let leases = [
            TableLease::of(&tau_dev),
            TableLease::of(&eq_dev),
            TableLease::of(&src[0]),
            TableLease::of(&src[1]),
            TableLease::of(&dst[0]),
            TableLease::of(&dst[1]),
        ];
        session.run_fused_round(&args, &leases).unwrap();
        session.run_round_grinds(&lowered.rounds()[round]).unwrap();
        if do_bind {
            active_in_a = !active_in_a;
        }
    }

    let mut members = [TailMember::empty(); MAX_MEMBERS];
    let tail_rounds = N_VARS - tail_start;
    let mut member = TailMember::empty();
    member.bank_a = [
        bank_a[0].device_mut(),
        bank_a[1].device_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
    ];
    member.bank_b = [
        bank_b[0].device_mut(),
        bank_b[1].device_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
    ];
    member.tau = tau_dev.device();
    member.eq = eq_dev.device();
    for step in 0..tail_rounds {
        let w = windows[tail_start + step];
        member.lo_offsets[step] = w.lo_offset;
        member.hi_offsets[step] = w.hi_offset;
        member.lo_bits[step] = w.lo_bits;
    }
    member.pairs = 1u32 << (N_VARS - tail_start - 1);
    member.cols = SummandKind::PairQuad.cols() as u32;
    member.summand = SummandKind::PairQuad as u32;
    member.active_in_a = u32::from(active_in_a);
    member.first_local_round = tail_start as u32;
    member.active_log_t = N_VARS as u32;
    member.terminal_out_slot = lowered.contiguous_output_slot(0, 1).unwrap();
    member.terminal_lanes = 1;
    member.terminal_first_col = 1;
    member.needs_entry_bind = 1;
    member.flags = TAIL_PRESENT;
    members[0] = member;

    let tail_args = session.make_tail_args(tail_start, members, true).unwrap();
    let tail_leases = [
        TableLease::of(&tau_dev),
        TableLease::of(&eq_dev),
        TableLease::of(&bank_a[0]),
        TableLease::of(&bank_a[1]),
        TableLease::of(&bank_b[0]),
        TableLease::of(&bank_b[1]),
    ];
    session.run_tail(&tail_args, &tail_leases).unwrap();

    let gpu_run = session.finish().unwrap();
    assert_eq!(gpu_run, cpu_run);
}
