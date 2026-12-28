//! Device parity and validation tests for the Phase P2 batch engine core against the CPU prover.

use std::ops::Range;
use std::sync::Arc;

use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::ram_output::RamOutputCore;
use binary_jolt_transcript::schedule::{
    replay, run_host, BatchClaim, Channel, EndState, Failure, FieldSource, Op, OpSink,
    ProducerInputs, ReducedClaim, RoundEncoding, RoundForm, RoundMessage, Run, Schedule,
    ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::ProveRounds;
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

use super::{
    compute_tail_start, split_point_layout, suffix_fields, suffix_windows, BatchDecl, BatchSession,
    CoreStorage, DirectRoundSpec, EngineError, EqMode, EqProtection, EqSource, EvalDecl, Expr,
    ExternalSinkMode, ExternalSinkSpec, FusedGruenSpec, FusedRoundSpec, LoweredSchedule,
    MemberDecl, PhaseDecl, PhaseKind, PolyInput, SummandKind, TableAccess, TailGruenSpec,
    TailMemberSpec, TailTerminalSpec, MAX_BLOCKS,
};
use crate::device::{Device, DeviceTable, ProofContext, Shape, TableId, SUCCESS};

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

fn slot(start: usize, len: usize) -> ValueRange {
    ValueRange {
        start: start as u32,
        len: len as u32,
    }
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

fn bind_table(table: &mut Vec<F128>, r: F128) {
    *table = table
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| p[0] + r * (p[0] + p[1]))
        .collect();
}

fn eval_horner(coeffs: &[F128], x: F128) -> F128 {
    coeffs
        .iter()
        .rev()
        .fold(F128::zero(), |acc, &c| acc * x + c)
}

fn plain_quad_round(a: &[F128], b: &[F128]) -> [F128; 3] {
    let (mut p0, mut p2, mut odd) = (F128::zero(), F128::zero(), F128::zero());
    for (ap, bp) in a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0.iter()) {
        p0 += ap[0] * bp[0];
        odd += ap[1] * bp[1];
        p2 += (ap[0] + ap[1]) * (bp[0] + bp[1]);
    }
    [p0, p0 + odd + p2, p2]
}

fn deg5_product_round(tables: &[Vec<F128>; 5]) -> [F128; 6] {
    let mut sum = [F128::zero(); 6];
    for i in 0..(tables[0].len() / 2) {
        let mut poly = [F128::zero(); 6];
        poly[0] = F128::one();
        for (deg, tbl) in tables.iter().enumerate() {
            let (c0, c1) = (tbl[2 * i], tbl[2 * i] + tbl[2 * i + 1]);
            let mut next = [F128::zero(); 6];
            for k in 0..=deg {
                next[k] += poly[k] * c0;
                next[k + 1] += poly[k] * c1;
            }
            poly = next;
        }
        for (dst, src) in sum.iter_mut().zip(poly) {
            *dst += src;
        }
    }
    sum
}

fn compress_poly(coeffs: &[F128], native_deg: usize) -> RoundMessage {
    let mut compressed = Vec::with_capacity(native_deg);
    compressed.push(coeffs.first().copied().unwrap_or(F128::zero()));
    for k in 2..=native_deg {
        compressed.push(coeffs.get(k).copied().unwrap_or(F128::zero()));
    }
    RoundMessage {
        compressed,
        omitted: coeffs.get(1).copied().unwrap_or(F128::zero()),
    }
}

#[expect(clippy::unwrap_used, reason = "replay failure fails the test")]
fn assert_replay(schedule: &Schedule, values: &Values, run: &Run) -> ReducedClaim {
    let round_fields: Vec<F128> = run
        .records
        .rounds
        .iter()
        .flat_map(|r| r.compressed.iter().copied())
        .collect();
    let mut computed = run.records.computed.iter().copied();
    replay(
        schedule,
        &mut tape(),
        &mut values.clone(),
        run,
        &round_fields,
        |_, _| computed.next().ok_or(Failure::Sink),
    )
    .unwrap()
    .unwrap()
}

struct BankPairIds {
    a: [TableId<F128>; 2],
    b: [TableId<F128>; 2],
    half: usize,
}

type BankTables = ([DeviceTable<F128>; 2], [DeviceTable<F128>; 2]);

impl BankPairIds {
    fn declare(shape: &mut Shape, len: usize) -> Result<Self, EngineError> {
        let half = (len / 2).max(2);
        Ok(Self {
            a: [shape.table(len, 0..=0)?, shape.table(len, 0..=0)?],
            b: [shape.table(half, 0..=0)?, shape.table(half, 0..=0)?],
            half,
        })
    }

    fn init(
        self,
        ctx: &ProofContext,
        col0: &[F128],
        col1: &[F128],
    ) -> Result<BankTables, EngineError> {
        Ok((
            [
                DeviceTable::from_host(ctx, self.a[0], col0)?,
                DeviceTable::from_host(ctx, self.a[1], col1)?,
            ],
            [
                ctx.reserve(self.b[0], self.half)?,
                ctx.reserve(self.b[1], self.half)?,
            ],
        ))
    }
}

fn pair_quad_decl(rounds: usize) -> BatchDecl {
    BatchDecl {
        name: "core.pair_quad",
        members: vec![MemberDecl {
            name: "pair_quad",
            offset: 0,
            phases: vec![PhaseDecl {
                name: "gruen_cycles",
                rounds,
                degree: DEGREE as u8,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::PairQuad,
                },
                expr: Some(Expr::mul(
                    Expr::eq_point(0, "tau"),
                    Expr::mul(Expr::table(0, "mask"), Expr::table(1, "val")),
                )),
            }],
            eval: EvalDecl {
                name: "final_val",
                count: 1,
            },
            initial_claim_known: true,
        }],
    }
}

#[expect(clippy::unwrap_used, reason = "fixture schedule construction")]
fn build_single_schedule(rounds: usize, wire_degree: usize, redraw_coeff_slot: bool) -> Schedule {
    let mut builder = Schedule::builder((2 + rounds + 1) as u32, 0, 0);
    builder.push(Op::Label(&TAG)).unwrap();
    builder.push(Op::Squeeze { into: slot(1, 1) }).unwrap();
    for round in 0..rounds {
        builder
            .push(Op::AbsorbRound {
                round: round as u32,
                form: RoundForm::Plain {
                    degree: wire_degree,
                },
                encoding: RoundEncoding::Private,
            })
            .unwrap();
        let dst = if redraw_coeff_slot && round == 0 {
            1
        } else {
            2 + round
        };
        builder.push(Op::Squeeze { into: slot(dst, 1) }).unwrap();
    }
    builder
        .push(Op::Absorb {
            channel: Channel::Public,
            values: slot(2 + rounds, 1),
            source: FieldSource::Computed,
        })
        .unwrap();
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
        let sq = inputs.recorded.squeezed;
        let bind = if round == 0 {
            None
        } else {
            let &r_prev = sq.last().ok_or(Failure::Sink)?;
            if let Some(last) = &self.last {
                self.claim = last.evaluate(r_prev);
            }
            Some(r_prev)
        };
        let poly = self
            .core
            .prove_round(bind, round as usize, self.claim)
            .map_err(|_| Failure::Sink)?;
        let scale = sq[0];
        let scaled: Vec<F128> = (0..=DEGREE)
            .map(|k| poly.coefficients().get(k).copied().unwrap_or(F128::zero()) * scale)
            .collect();
        self.last = Some(poly);
        Ok(compress_poly(&scaled, DEGREE))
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

struct PairQuadFixture {
    tau: Vec<F128>,
    mask_col: Vec<F128>,
    val_col: Vec<F128>,
    initial_claim: F128,
    final_words: Vec<u64>,
    mask_range: Range<usize>,
    io: Vec<u64>,
    lift: Arc<BitLinearMap<F128>>,
}

impl PairQuadFixture {
    fn new(rounds: usize, zero_tau_indices: &[usize]) -> Self {
        let len = 1usize << rounds;
        let start = (len / 120).max(1);
        let end = (len - len / 12).max(start + 1);
        let mask_range = start..end;
        let final_words: Vec<u64> = (0..len)
            .map(|i| field(0x1000 + i as u64).to_raw() as u64)
            .collect();
        let io = vec![0u64; mask_range.len()];
        let weights: [F128; 64] = std::array::from_fn(|b| field(0x9000 + b as u64));
        let lift = Arc::new(BitLinearMap::new(&weights));
        let mut tau: Vec<F128> = (0..rounds).map(|i| field(0x2000 + i as u64)).collect();
        for &idx in zero_tau_indices {
            tau[idx] = F128::zero();
        }
        let mask_col: Vec<F128> = (0..len)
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
        Self {
            tau,
            mask_col,
            val_col,
            initial_claim,
            final_words,
            mask_range,
            io,
            lift,
        }
    }

    #[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
    fn ram_core(&self) -> RamOutputCore {
        RamOutputCore::new(
            Arc::new(self.final_words.clone()),
            self.mask_range.clone(),
            &self.io,
            Arc::clone(&self.lift),
            &self.tau,
        )
        .unwrap()
    }

    #[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
    fn run_cpu(&self, schedule: &Schedule, values: &Values) -> Run {
        let mut sink = CpuRamOutputSink {
            core: self.ram_core(),
            claim: self.initial_claim,
            last: None,
            output: None,
        };
        run_host(schedule, &mut tape(), &mut values.clone(), &mut sink).unwrap()
    }

    #[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
    fn run_gpu(
        &self,
        schedule: &Schedule,
        decl: &BatchDecl,
        values: &Values,
        forced_tail_start: Option<usize>,
        omit_at_one_round: Option<usize>,
    ) -> Result<Run, EngineError> {
        let rounds = self.tau.len();
        let lowered = LoweredSchedule::lower(schedule, decl)?;
        let tail_start = forced_tail_start
            .unwrap_or_else(|| compute_tail_start(decl, &lowered, &[0], &[rounds]));
        let start = EndState::capture(&tape()).unwrap();

        let mut shape = Shape::new(rounds as u32, 1, Vec::new());
        let core = CoreStorage::declare(&mut shape, &lowered, 0..=0)?;
        let tau_id = shape.table::<F128>(rounds, 0..=0)?;
        let eq_id = shape.table::<F128>(suffix_fields(rounds), 0..=0)?;
        let bank_ids = BankPairIds::declare(&mut shape, self.mask_col.len())?;

        let device = Device::new(0, &shape)?;
        let ctx = device.begin()?;
        let tau_dev = DeviceTable::from_host(&ctx, tau_id, &self.tau)?;
        let eq_dev = ctx.reserve(eq_id, suffix_fields(rounds))?;
        let (bank_a, bank_b) = bank_ids.init(&ctx, &self.mask_col, &self.val_col)?;

        let mut session = BatchSession::start(&ctx, core, decl, &lowered, &start, values)?;
        session.run_prefix()?;
        session.build_eq(
            EqSource::Table {
                table: &tau_dev,
                offset: 0,
            },
            &eq_dev,
            rounds as u32,
            EqMode::SuffixWindows,
            None,
        )?;

        let windows = suffix_windows(rounds);
        let mut active_in_a = true;
        for (round, &window) in windows.iter().enumerate().take(tail_start) {
            let (src, dst) = if active_in_a {
                (&bank_a, &bank_b)
            } else {
                (&bank_b, &bank_a)
            };
            let do_bind = round > 0;
            let from_refs = [&src[0], &src[1]];
            let dst_refs = [&dst[0], &dst[1]];
            session.run_fused_round(&FusedRoundSpec {
                member_idx: 0,
                batch_round: round,
                summand: SummandKind::PairQuad,
                from: &from_refs,
                to: do_bind.then_some(&dst_refs[..]),
                pairs: 1u64 << (rounds - round - 1),
                bind_prev: do_bind,
                gruen: Some(FusedGruenSpec {
                    tau: &tau_dev,
                    eq: &eq_dev,
                    window,
                    at_one: self.tau[round] == F128::zero() && omit_at_one_round != Some(round),
                    zero_high: false,
                }),
                reset_wire: true,
                finish_round: true,
                blocks: None,
            })?;
            session.run_round_grinds(round)?;
            if do_bind {
                active_in_a = !active_in_a;
            }
        }

        let (a_refs, b_refs) = ([&bank_a[0], &bank_a[1]], [&bank_b[0], &bank_b[1]]);
        session.run_tail(
            tail_start,
            &[TailMemberSpec {
                member_idx: 0,
                summand: SummandKind::PairQuad,
                bank_a: &a_refs,
                bank_b: &b_refs,
                active_in_a,
                pairs: 1u32 << (rounds - tail_start - 1),
                needs_entry_bind: tail_start > 0,
                gruen: Some(TailGruenSpec {
                    tau: &tau_dev,
                    eq: &eq_dev,
                    windows: &windows[tail_start..],
                    active_log_t: rounds as u32,
                }),
                terminal: Some(TailTerminalSpec {
                    first_output: 0,
                    first_col: 1,
                    lanes: 1,
                    extra: None,
                }),
            }],
            true,
        )?;
        session.finish()
    }
}

fn single_values(schedule: &Schedule, init: F128) -> Values {
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    fields[0] = Some(init);
    Values::new(fields, Vec::new())
}

// keep: (c) engine core fused rounds, universal tail, eq builder, and receipt match CPU prover
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
fn core_pair_quad_batch_matches_cpu_prover() {
    let fixture = PairQuadFixture::new(N_VARS, &[5]);
    let schedule = build_single_schedule(N_VARS, DEGREE, false);
    let values = single_values(&schedule, fixture.initial_claim);
    let cpu_run = fixture.run_cpu(&schedule, &values);
    let gpu_run = fixture
        .run_gpu(&schedule, &pair_quad_decl(N_VARS), &values, None, None)
        .unwrap();
    assert_eq!(gpu_run, cpu_run);
}

// keep: (c) fused rounds with zero tau coordinates match CPU when at_one is set and fault otherwise
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
fn core_fused_zero_coordinate_matches_cpu_prover() {
    let fixture = PairQuadFixture::new(N_VARS, &[0, 1]);
    let schedule = build_single_schedule(N_VARS, DEGREE, false);
    let values = single_values(&schedule, fixture.initial_claim);
    let decl = pair_quad_decl(N_VARS);
    let cpu_run = fixture.run_cpu(&schedule, &values);
    let gpu_run = fixture
        .run_gpu(&schedule, &decl, &values, Some(2), None)
        .unwrap();
    assert_eq!(gpu_run, cpu_run);

    let err = fixture
        .run_gpu(&schedule, &decl, &values, Some(2), Some(1))
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::ScheduleOp {
            kind: Failure::RoundSum,
            ..
        }
    ));
}

// keep: (b) schedule with prefix exit, computed absorbs, and RestartClaim matches CPU prover
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
fn core_prefix_exit_and_restart_matches_cpu_prover() {
    const TOTAL: usize = 6;
    const PREFIX: usize = 2;

    let native_x: Vec<F128> = (0..(1 << TOTAL))
        .map(|i| field(0x3000 + i as u64))
        .collect();
    let native_y: Vec<F128> = (0..(1 << TOTAL))
        .map(|i| field(0x3100 + i as u64))
        .collect();
    let prefix_x: Vec<F128> = (0..(1 << PREFIX))
        .map(|i| field(0x3200 + i as u64))
        .collect();
    let prefix_y: Vec<F128> = (0..(1 << PREFIX))
        .map(|i| field(0x3300 + i as u64))
        .collect();
    let extra_share = field(0x3400);
    let native_init: F128 = native_x.iter().zip(&native_y).map(|(&a, &b)| a * b).sum();
    let prefix_init: F128 = prefix_x.iter().zip(&prefix_y).map(|(&a, &b)| a * b).sum();

    // Slots: 0..2 inputs, 2..4 coeffs, 4..10 challenges, 10..13 exit computed, 13..15 terminal.
    let mut builder = Schedule::builder(15, 0, 0);
    builder.push(Op::Label(&TAG)).unwrap();
    builder.push(Op::Squeeze { into: slot(2, 2) }).unwrap();
    for r in 0..TOTAL {
        builder
            .push(Op::AbsorbRound {
                round: r as u32,
                form: RoundForm::Plain { degree: 2 },
                encoding: RoundEncoding::Private,
            })
            .unwrap();
        builder
            .push(Op::Squeeze {
                into: slot(4 + r, 1),
            })
            .unwrap();
        if r + 1 == PREFIX {
            for s in 10..13 {
                builder
                    .push(Op::Absorb {
                        channel: Channel::Public,
                        values: slot(s, 1),
                        source: FieldSource::Computed,
                    })
                    .unwrap();
            }
            builder.push(Op::RestartClaim { from: 10 }).unwrap();
        }
    }
    builder
        .push(Op::Absorb {
            channel: Channel::Public,
            values: slot(13, 2),
            source: FieldSource::Computed,
        })
        .unwrap();
    let schedule = builder
        .build(Some(BatchClaim {
            inputs: slot(0, 2),
            coefficients: slot(2, 2),
        }))
        .unwrap();

    let mut fields = vec![None; 15];
    fields[0] = Some(native_init);
    fields[1] = Some(prefix_init);
    let values = Values::new(fields, Vec::new());

    struct PrefixCpu {
        nx: Vec<F128>,
        ny: Vec<F128>,
        px: Vec<F128>,
        py: Vec<F128>,
        extra: F128,
        c0: F128,
        c1: F128,
        last_n: [F128; 3],
        last_p: [F128; 3],
    }
    impl OpSink for PrefixCpu {
        fn round_message(
            &mut self,
            round: u32,
            inputs: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            let sq = inputs.recorded.squeezed;
            if round == 0 {
                (self.c0, self.c1) = (sq[0], sq[1]);
            } else {
                let &r = sq.last().ok_or(Failure::Sink)?;
                bind_table(&mut self.nx, r);
                bind_table(&mut self.ny, r);
                if (round as usize) < PREFIX {
                    bind_table(&mut self.px, r);
                    bind_table(&mut self.py, r);
                }
            }
            self.last_n = plain_quad_round(&self.nx, &self.ny);
            let mut combined = self.last_n.map(|v| v * self.c0);
            if (round as usize) < PREFIX {
                self.last_p = plain_quad_round(&self.px, &self.py);
                for (d, v) in combined.iter_mut().zip(self.last_p) {
                    *d += v * self.c1;
                }
            }
            Ok(compress_poly(&combined, 2))
        }
        fn computed_field(&mut self, s: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
            let &r = inputs.recorded.squeezed.last().ok_or(Failure::Sink)?;
            match s {
                10 => Ok(self.c0 * eval_horner(&self.last_n, r)),
                11 => Ok(self.c1 * eval_horner(&self.last_p, r)),
                12 => Ok(self.extra),
                13 => {
                    bind_table(&mut self.nx, r);
                    bind_table(&mut self.ny, r);
                    Ok(self.nx[0])
                }
                14 => Ok(self.ny[0]),
                _ => Err(Failure::Sink),
            }
        }
    }
    let mut cpu = PrefixCpu {
        nx: native_x.clone(),
        ny: native_y.clone(),
        px: prefix_x.clone(),
        py: prefix_y.clone(),
        extra: extra_share,
        c0: F128::zero(),
        c1: F128::zero(),
        last_n: [F128::zero(); 3],
        last_p: [F128::zero(); 3],
    };
    let cpu_run = run_host(&schedule, &mut tape(), &mut values.clone(), &mut cpu).unwrap();
    let replayed = assert_replay(&schedule, &values, &cpu_run);
    assert_eq!(replayed.exits.len(), 1);
    assert_eq!(replayed.exits[0].native_claim, cpu_run.records.computed[0]);
    assert_eq!(
        replayed.exits[0].prefix_claim,
        cpu_run.records.computed[0] + cpu_run.records.computed[1]
    );

    let plain_expr = Expr::mul(Expr::table(0, "x"), Expr::table(1, "y"));
    let member_plain = |name, rounds, eval_name, count| MemberDecl {
        name,
        offset: 0,
        phases: vec![PhaseDecl {
            name: "quad",
            rounds,
            degree: 2,
            kind: PhaseKind::Plain {
                summand: Some(SummandKind::PlainQuad),
            },
            expr: Some(plain_expr.clone()),
        }],
        eval: EvalDecl {
            name: eval_name,
            count,
        },
        initial_claim_known: false,
    };
    let decl = BatchDecl {
        name: "core.prefix_exit",
        members: vec![
            member_plain("native", TOTAL, "term", 2),
            member_plain("prefix", PREFIX, "exit", 3),
        ],
    };
    let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
    assert_eq!(lowered.exits().len(), 1);
    assert_eq!(lowered.exits()[0].after_round, PREFIX - 1);
    assert_eq!(lowered.exits()[0].restart_from, Some(10));
    let tail_start = compute_tail_start(&decl, &lowered, &[0, 0], &[TOTAL, PREFIX]);
    assert_eq!(tail_start, PREFIX);

    let mut shape = Shape::new(TOTAL as u32, 1, Vec::new());
    let core = CoreStorage::declare(&mut shape, &lowered, 0..=0).unwrap();
    let n_ids = BankPairIds::declare(&mut shape, 1 << TOTAL).unwrap();
    let p_ids = BankPairIds::declare(&mut shape, 1 << PREFIX).unwrap();
    let extra_id = shape.table::<F128>(1, 0..=0).unwrap();

    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    let (n_a, n_b) = n_ids.init(&ctx, &native_x, &native_y).unwrap();
    let (p_a, p_b) = p_ids.init(&ctx, &prefix_x, &prefix_y).unwrap();
    let extra_dev = DeviceTable::from_host(&ctx, extra_id, &[extra_share]).unwrap();

    let start = EndState::capture(&tape()).unwrap();
    let mut session = BatchSession::start(&ctx, core, &decl, &lowered, &start, &values).unwrap();
    session.run_prefix().unwrap();

    let (mut n_in_a, mut p_in_a) = (true, true);
    for r in 0..PREFIX {
        let do_bind = r > 0;
        let (n_src, n_dst) = if n_in_a { (&n_a, &n_b) } else { (&n_b, &n_a) };
        let (p_src, p_dst) = if p_in_a { (&p_a, &p_b) } else { (&p_b, &p_a) };
        let (nf, nt, pf, pt) = (
            [&n_src[0], &n_src[1]],
            [&n_dst[0], &n_dst[1]],
            [&p_src[0], &p_src[1]],
            [&p_dst[0], &p_dst[1]],
        );
        session
            .run_fused_round(&FusedRoundSpec {
                member_idx: 0,
                batch_round: r,
                summand: SummandKind::PlainQuad,
                from: &nf,
                to: do_bind.then_some(&nt[..]),
                pairs: 1u64 << (TOTAL - r - 1),
                bind_prev: do_bind,
                gruen: None,
                reset_wire: true,
                finish_round: false,
                blocks: None,
            })
            .unwrap();
        session
            .run_fused_round(&FusedRoundSpec {
                member_idx: 1,
                batch_round: r,
                summand: SummandKind::PlainQuad,
                from: &pf,
                to: do_bind.then_some(&pt[..]),
                pairs: 1u64 << (PREFIX - r - 1),
                bind_prev: do_bind,
                gruen: None,
                reset_wire: false,
                finish_round: true,
                blocks: None,
            })
            .unwrap();
        if do_bind {
            (n_in_a, p_in_a) = (!n_in_a, !p_in_a);
        }
    }
    session.write_member_claim(0, PREFIX - 1, 0).unwrap();
    session.write_member_claim(1, PREFIX - 1, 1).unwrap();
    session
        .write_output_from_table(2, &extra_dev, 0, 1)
        .unwrap();
    session.run_exit(0).unwrap();

    let (na_refs, nb_refs) = ([&n_a[0], &n_a[1]], [&n_b[0], &n_b[1]]);
    session
        .run_tail(
            tail_start,
            &[TailMemberSpec {
                member_idx: 0,
                summand: SummandKind::PlainQuad,
                bank_a: &na_refs,
                bank_b: &nb_refs,
                active_in_a: n_in_a,
                pairs: 1u32 << (TOTAL - tail_start - 1),
                needs_entry_bind: true,
                gruen: None,
                terminal: Some(TailTerminalSpec {
                    first_output: lowered.post_first_output(),
                    first_col: 0,
                    lanes: 2,
                    extra: None,
                }),
            }],
            true,
        )
        .unwrap();
    assert_eq!(session.finish().unwrap(), cpu_run);
}

// keep: (b) redrawn coefficient slot matches CPU, and lowerer/runner guards reject invalid inputs
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
fn core_redrawn_coefficient_slot_matches_cpu_prover() {
    const ROUNDS: usize = 4;
    let fixture = PairQuadFixture::new(ROUNDS, &[]);
    let schedule = build_single_schedule(ROUNDS, DEGREE, true);
    let values = single_values(&schedule, fixture.initial_claim);
    let decl = pair_quad_decl(ROUNDS);
    let cpu_run = fixture.run_cpu(&schedule, &values);
    let gpu_run = fixture
        .run_gpu(&schedule, &decl, &values, Some(2), None)
        .unwrap();
    assert_eq!(gpu_run, cpu_run);

    // Lowerer rejections: duplicate coefficient draw before round 0 and under-sized wire width.
    let mut dup = Schedule::builder(5, 0, 0);
    for op in [
        Op::Squeeze { into: slot(1, 1) },
        Op::Squeeze { into: slot(1, 1) },
        Op::AbsorbRound {
            round: 0,
            form: RoundForm::Plain { degree: DEGREE },
            encoding: RoundEncoding::Private,
        },
        Op::Squeeze { into: slot(2, 1) },
        Op::Absorb {
            channel: Channel::Public,
            values: slot(3, 1),
            source: FieldSource::Computed,
        },
    ] {
        dup.push(op).unwrap();
    }
    let dup_sched = dup
        .build(Some(BatchClaim {
            inputs: slot(0, 1),
            coefficients: slot(1, 1),
        }))
        .unwrap();
    assert!(matches!(
        LoweredSchedule::lower(&dup_sched, &pair_quad_decl(1)),
        Err(EngineError::ScheduleOp {
            kind: Failure::ClaimShape,
            ..
        })
    ));
    assert!(matches!(
        LoweredSchedule::lower(&build_single_schedule(ROUNDS, DEGREE - 1, false), &decl),
        Err(EngineError::ScheduleOp {
            kind: Failure::RoundWidth,
            ..
        })
    ));

    // Runner launch-API guards: aliasing, read-only output, invalid draw slot, zero-bit protection, block cap.
    let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
    let start = EndState::capture(&tape()).unwrap();
    let (_, _, split_len) = split_point_layout(ROUNDS, false);
    let tbl_len = split_len.max(1 << ROUNDS);
    let mut shape = Shape::new(ROUNDS as u32, 1, Vec::new());
    let core = CoreStorage::declare(&mut shape, &lowered, 0..=0).unwrap();
    let t_id = shape.table::<F128>(tbl_len, 0..=0).unwrap();
    let eq_id = shape.table::<F128>(suffix_fields(ROUNDS), 0..=0).unwrap();
    let ro_id = shape.table::<F128>(1 << ROUNDS, 0..=0).unwrap();
    let pw_id = shape.table::<F128>(1, 0..=0).unwrap();

    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    let tbl = DeviceTable::from_host(&ctx, t_id, &vec![F128::one(); tbl_len]).unwrap();
    let eq_dev = ctx.reserve(eq_id, suffix_fields(ROUNDS)).unwrap();
    let ro_tbl = DeviceTable::from_host(&ctx, ro_id, &vec![F128::one(); 1 << ROUNDS])
        .unwrap()
        .into_read_only();
    let pw_dev = ctx.reserve(pw_id, 1).unwrap();
    let mut session = BatchSession::start(&ctx, core, &decl, &lowered, &start, &values).unwrap();

    let src = EqSource::Table {
        table: &tbl,
        offset: 0,
    };
    assert!(session
        .build_eq(
            src,
            &tbl,
            ROUNDS as u32,
            EqMode::SplitPoint { lo_bits: 2 },
            None
        )
        .is_err());
    assert!(session
        .build_eq(
            src,
            &ro_tbl,
            ROUNDS as u32,
            EqMode::SplitPoint { lo_bits: 2 },
            None
        )
        .is_err());
    assert!(session
        .build_eq(
            EqSource::Draws(&[0; ROUNDS]),
            &eq_dev,
            ROUNDS as u32,
            EqMode::SuffixWindows,
            None
        )
        .is_err());
    assert!(session
        .build_eq(
            src,
            &eq_dev,
            0,
            EqMode::SplitPoint { lo_bits: 0 },
            Some(EqProtection {
                ranges: &tbl,
                gamma: &tbl,
                range_count: 1,
                pw_out: &pw_dev,
                pw_offset: 0
            })
        )
        .is_err());
    assert!(session
        .build_eq(
            src,
            &eq_dev,
            ROUNDS as u32,
            EqMode::SplitPoint { lo_bits: 2 },
            Some(EqProtection {
                ranges: &tbl,
                gamma: &tbl,
                range_count: 1,
                pw_out: &eq_dev,
                pw_offset: 0
            })
        )
        .is_err());
    let gruen = Some(FusedGruenSpec {
        tau: &tbl,
        eq: &eq_dev,
        window: suffix_windows(ROUNDS)[0],
        at_one: true,
        zero_high: false,
    });
    assert!(session
        .run_fused_round(&FusedRoundSpec {
            member_idx: 0,
            batch_round: 0,
            summand: SummandKind::PairQuad,
            from: &[&tbl, &ro_tbl],
            to: Some(&[&tbl, &pw_dev]),
            pairs: 1 << (ROUNDS - 1),
            bind_prev: false,
            gruen,
            reset_wire: true,
            finish_round: true,
            blocks: None
        })
        .is_err());
    assert!(session
        .run_fused_round(&FusedRoundSpec {
            member_idx: 0,
            batch_round: 0,
            summand: SummandKind::PairQuad,
            from: &[&tbl, &ro_tbl],
            to: None,
            pairs: 1 << (ROUNDS - 1),
            bind_prev: false,
            gruen,
            reset_wire: true,
            finish_round: true,
            blocks: Some(MAX_BLOCKS + 1)
        })
        .is_err());

    let ext_sink = ExternalSinkSpec {
        member_idx: 0,
        batch_round: 0,
        member_degree: 3,
        mode: ExternalSinkMode::GruenCubic {
            tau: &tbl,
            at_one: true,
        },
        reset_wire: true,
        finish_round: false,
        blocks: 1,
    };
    // SAFETY: closures below perform no CUDA memory accesses and return SUCCESS or validation errors.
    unsafe {
        assert!(session
            .launch_external("bje_test_ro", None, &[TableAccess::write(&ro_tbl)], |_| {
                Ok(SUCCESS)
            })
            .is_err());
        assert!(session
            .launch_external(
                "bje_test_alias",
                None,
                &[TableAccess::read(&tbl), TableAccess::write(&tbl)],
                |_| Ok(SUCCESS),
            )
            .is_err());
        assert!(session
            .launch_external(
                "bje_test_blocks",
                Some(ExternalSinkSpec {
                    blocks: MAX_BLOCKS + 1,
                    ..ext_sink
                }),
                &[],
                |_| Ok(SUCCESS),
            )
            .is_err());
        assert!(session
            .launch_external(
                "bje_test_unregistered",
                None,
                &[TableAccess::read(&tbl)],
                |v| {
                    assert!(v.input(&eq_dev).is_err());
                    assert!(v.output(&tbl).is_err());
                    assert!(v.coeff_ptr(1).is_err());
                    assert!(v.draw_ptr(0).is_err());
                    let _ = v.input(&eq_dev)?;
                    Ok(SUCCESS)
                }
            )
            .is_err());
        session
            .launch_external(
                "bje_test_checked",
                Some(ext_sink),
                &[TableAccess::read(&ro_tbl), TableAccess::write(&pw_dev)],
                |v| {
                    assert!(v.sink().is_some());
                    assert!(!v.fault_ptr().is_null());
                    assert!(!v.coeff_ptr(0)?.is_null());
                    assert!(!v.challenge_ptr(0)?.is_null());
                    assert!(!v.draw_ptr(v.lowered().coeff_slots()[0])?.is_null());
                    assert!(!v.output_slot_ptr(0, 2)?.is_null());
                    assert!(!v.input(&tbl)?.is_null());
                    assert!(!v.input(&ro_tbl)?.is_null());
                    assert!(!v.output(&pw_dev)?.is_null());
                    Ok(SUCCESS)
                },
            )
            .unwrap();
    }
}

// keep: (b) cubic native polynomial padded to scheduled wire width 8 matches CPU prover
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
fn core_padded_cubic_width_8_matches_cpu_prover() {
    const ROUNDS: usize = 4;
    const WIRE_WIDTH: usize = 8;
    let fixture = PairQuadFixture::new(ROUNDS, &[]);
    let schedule = build_single_schedule(ROUNDS, WIRE_WIDTH, false);
    let values = single_values(&schedule, fixture.initial_claim);
    let decl = pair_quad_decl(ROUNDS);
    let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
    assert_eq!(lowered.rounds()[0].native_degree, DEGREE as u8);
    assert_eq!(lowered.rounds()[0].scheduled_width, WIRE_WIDTH as u32);

    let cpu_run = fixture.run_cpu(&schedule, &values);
    let gpu_run = fixture
        .run_gpu(&schedule, &decl, &values, Some(2), None)
        .unwrap();
    assert_eq!(gpu_run, cpu_run);
    assert_eq!(gpu_run.records.rounds[0].compressed.len(), WIRE_WIDTH);
    assert!(gpu_run.records.rounds[0].compressed[DEGREE..]
        .iter()
        .all(Zero::is_zero));
}

struct RouterShapeState {
    f: Vec<F128>,
    w: Vec<F128>,
    scalar: F128,
    sum: F128,
    poly: [F128; 3],
}

impl RouterShapeState {
    fn new(f: Vec<F128>, w: Vec<F128>) -> Self {
        let sum = f.iter().zip(&w).map(|(&a, &b)| a * b).sum();
        Self {
            f,
            w,
            scalar: F128::one(),
            sum,
            poly: [F128::zero(); 3],
        }
    }

    fn bind(&mut self, active: bool, r: F128) {
        if !active {
            self.scalar *= F128::one() + r;
            return;
        }
        self.sum = eval_horner(&self.poly, r);
        bind_table(&mut self.f, r);
        bind_table(&mut self.w, r);
    }

    fn message(&mut self, active: bool) -> [F128; 3] {
        if !active {
            let c = self.scalar * self.sum;
            return [c, c, F128::zero()];
        }
        self.poly = plain_quad_round(&self.f, &self.w);
        self.poly.map(|v| self.scalar * v)
    }
}

// keep: (a) 5-member batch with scalar member, degree-5 direct producer, and router sum matches CPU
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
fn core_five_members_with_scalar_and_degree5_matches_cpu_prover() {
    const TOTAL: usize = 4;
    const MEMBERS: usize = 5;

    let m0 = PairQuadFixture::new(TOTAL, &[]);
    let m1_tables: [Vec<F128>; 5] = std::array::from_fn(|t| {
        (0..8)
            .map(|i| field(0x5000 + (t as u64) * 64 + i))
            .collect()
    });
    let m1_init: F128 = (0..8)
        .map(|i| m1_tables.iter().map(|t| t[i]).product::<F128>())
        .sum();
    let shape_a = RouterShapeState::new(
        (0..4).map(|i| field(0x6000 + i)).collect(),
        (0..4).map(|i| field(0x6100 + i)).collect(),
    );
    let shape_b = RouterShapeState::new(
        (0..2).map(|i| field(0x6200 + i)).collect(),
        (0..2).map(|i| field(0x6300 + i)).collect(),
    );
    let m2_init = shape_a.sum + shape_b.sum;
    let m3_x: Vec<F128> = (0..4).map(|i| field(0x7000 + i)).collect();
    let m3_y: Vec<F128> = (0..4).map(|i| field(0x7100 + i)).collect();
    let m3_init: F128 = m3_x.iter().zip(&m3_y).map(|(&a, &b)| a * b).sum();
    let m4_init = field(0x8000);

    // Slots: 0..5 inputs, 5..10 coeffs, 10..14 challenges, 14..19 computed outputs.
    let mut builder = Schedule::builder(19, 0, 0);
    builder.push(Op::Label(&TAG)).unwrap();
    builder
        .push(Op::Squeeze {
            into: slot(5, MEMBERS),
        })
        .unwrap();
    for r in 0..TOTAL {
        builder
            .push(Op::AbsorbRound {
                round: r as u32,
                form: RoundForm::Plain {
                    degree: if r < 3 { 5 } else { 3 },
                },
                encoding: RoundEncoding::Private,
            })
            .unwrap();
        builder
            .push(Op::Squeeze {
                into: slot(10 + r, 1),
            })
            .unwrap();
    }
    builder
        .push(Op::Absorb {
            channel: Channel::Public,
            values: slot(14, MEMBERS),
            source: FieldSource::Computed,
        })
        .unwrap();
    let schedule = builder
        .build(Some(BatchClaim {
            inputs: slot(0, MEMBERS),
            coefficients: slot(5, MEMBERS),
        }))
        .unwrap();

    let mut fields = vec![None; 19];
    for (i, v) in [m0.initial_claim, m1_init, m2_init, m3_init, m4_init]
        .into_iter()
        .enumerate()
    {
        fields[i] = Some(v);
    }
    let values = Values::new(fields, Vec::new());

    struct FiveCpu {
        m0: RamOutputCore,
        m0_claim: F128,
        m0_last: Option<UnivariatePoly<F128>>,
        m1: [Vec<F128>; 5],
        m1_polys: Vec<[F128; 6]>,
        m1_last: [F128; 6],
        shapes: [RouterShapeState; 2],
        m2_polys: Vec<[F128; 3]>,
        m2_last: [F128; 3],
        m3_x: Vec<F128>,
        m3_y: Vec<F128>,
        m3_init: F128,
        m3_last: [F128; 3],
        m4_init: F128,
        weights: [F128; MEMBERS],
        outputs: [F128; MEMBERS],
        finished: bool,
    }
    impl OpSink for FiveCpu {
        fn round_message(
            &mut self,
            round: u32,
            inputs: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            let r = round as usize;
            let sq = inputs.recorded.squeezed;
            let bind = if r == 0 {
                self.weights.copy_from_slice(&sq[..MEMBERS]);
                None
            } else {
                let &rp = sq.last().ok_or(Failure::Sink)?;
                if let Some(last) = &self.m0_last {
                    self.m0_claim = last.evaluate(rp);
                }
                if r < 3 {
                    for tbl in &mut self.m1 {
                        bind_table(tbl, rp);
                    }
                    self.shapes[0].bind(r == 1, rp);
                    self.shapes[1].bind(r == 2, rp);
                } else {
                    self.weights[1] *= eval_horner(&self.m1_last, rp);
                    self.weights[2] *= eval_horner(&self.m2_last, rp);
                    self.weights[3] *= eval_horner(&self.m3_last, rp);
                }
                if r == 1 {
                    self.weights[3] *= F128::one() + rp;
                } else if r == 2 {
                    bind_table(&mut self.m3_x, rp);
                    bind_table(&mut self.m3_y, rp);
                }
                self.weights[4] *= F128::one() + rp;
                Some(rp)
            };

            let native_deg = if r < 3 { 5 } else { 3 };
            let mut sum = [F128::zero(); 6];
            let add_pad = |sum: &mut [F128; 6], v: F128| {
                sum[0] += v;
                sum[1] += v;
            };

            let p0 = self
                .m0
                .prove_round(bind, r, self.m0_claim)
                .map_err(|_| Failure::Sink)?;
            for (k, &c) in p0.coefficients().iter().enumerate() {
                sum[k] += self.weights[0] * c;
            }
            self.m0_last = Some(p0);

            if r < 3 {
                let p1 = deg5_product_round(&self.m1);
                self.m1_polys.push(p1);
                self.m1_last = p1;
                for (k, &c) in p1.iter().enumerate() {
                    sum[k] += self.weights[1] * c;
                }
                let pa = self.shapes[0].message(r == 0 || r == 2);
                let pb = self.shapes[1].message(r == 1);
                let p2 = [pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2]];
                self.m2_polys.push(p2);
                self.m2_last = p2;
                for (k, &c) in p2.iter().enumerate() {
                    sum[k] += self.weights[2] * c;
                }
            } else {
                add_pad(&mut sum, self.weights[1]);
                add_pad(&mut sum, self.weights[2]);
            }

            if r == 0 {
                add_pad(&mut sum, self.weights[3] * self.m3_init);
            } else if r < 3 {
                self.m3_last = plain_quad_round(&self.m3_x, &self.m3_y);
                for (k, &c) in self.m3_last.iter().enumerate() {
                    sum[k] += self.weights[3] * c;
                }
            } else {
                add_pad(&mut sum, self.weights[3]);
            }
            add_pad(&mut sum, self.weights[4] * self.m4_init);
            Ok(compress_poly(&sum[..=native_deg], native_deg))
        }
        fn computed_field(&mut self, s: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
            if !self.finished {
                let &rl = inputs.recorded.squeezed.last().ok_or(Failure::Sink)?;
                self.m0.finish_rounds(rl).map_err(|_| Failure::Sink)?;
                self.outputs = [
                    self.m0.final_value(),
                    field(0xA001),
                    field(0xA002),
                    field(0xA003),
                    self.m4_init,
                ];
                self.finished = true;
            }
            Ok(self.outputs[(s - 14) as usize])
        }
    }

    let mut cpu = FiveCpu {
        m0: m0.ram_core(),
        m0_claim: m0.initial_claim,
        m0_last: None,
        m1: m1_tables,
        m1_polys: Vec::new(),
        m1_last: [F128::zero(); 6],
        shapes: [shape_a, shape_b],
        m2_polys: Vec::new(),
        m2_last: [F128::zero(); 3],
        m3_x: m3_x.clone(),
        m3_y: m3_y.clone(),
        m3_init,
        m3_last: [F128::zero(); 3],
        m4_init,
        weights: [F128::zero(); MEMBERS],
        outputs: [F128::zero(); MEMBERS],
        finished: false,
    };
    let cpu_run = run_host(&schedule, &mut tape(), &mut values.clone(), &mut cpu).unwrap();
    let _ = assert_replay(&schedule, &values, &cpu_run);

    let decl = BatchDecl {
        name: "core.five_members",
        members: vec![
            pair_quad_decl(TOTAL).members.remove(0),
            MemberDecl {
                name: "deg5",
                offset: 0,
                phases: vec![PhaseDecl {
                    name: "deg5",
                    rounds: 3,
                    degree: 5,
                    kind: PhaseKind::Plain { summand: None },
                    expr: None,
                }],
                eval: EvalDecl {
                    name: "m1_out",
                    count: 1,
                },
                initial_claim_known: false,
            },
            MemberDecl {
                name: "router_sum",
                offset: 0,
                phases: vec![PhaseDecl {
                    name: "router",
                    rounds: 3,
                    degree: 2,
                    kind: PhaseKind::Plain { summand: None },
                    expr: None,
                }],
                eval: EvalDecl {
                    name: "m2_out",
                    count: 1,
                },
                initial_claim_known: false,
            },
            MemberDecl {
                name: "plain_mid",
                offset: 1,
                phases: vec![PhaseDecl {
                    name: "mid",
                    rounds: 2,
                    degree: 2,
                    kind: PhaseKind::Plain {
                        summand: Some(SummandKind::PlainQuad),
                    },
                    expr: Some(Expr::mul(Expr::table(0, "x"), Expr::table(1, "y"))),
                }],
                eval: EvalDecl {
                    name: "m3_out",
                    count: 1,
                },
                initial_claim_known: false,
            },
            MemberDecl {
                name: "scalar",
                offset: TOTAL,
                phases: Vec::new(),
                eval: EvalDecl {
                    name: "scalar_out",
                    count: 1,
                },
                initial_claim_known: true,
            },
        ],
    };
    let lowered = LoweredSchedule::lower(&schedule, &decl).unwrap();
    let tail_start =
        compute_tail_start(&decl, &lowered, &[0, 3, 3, 3, TOTAL], &[TOTAL, 0, 0, 2, 0]);
    assert_eq!(tail_start, 3);

    let mut direct_host: Vec<F128> = cpu
        .m1_polys
        .iter()
        .flat_map(|p| p.iter().copied())
        .collect();
    let m2_base = direct_host.len();
    for (r, p) in cpu.m2_polys.iter().enumerate() {
        if r == 1 {
            direct_host.extend_from_slice(&[p[0], p[1], p[1] + p[2]]);
        } else {
            direct_host.extend_from_slice(p);
        }
    }
    let out_tail_host = cpu.outputs[1..].to_vec();

    let mut shape = Shape::new(TOTAL as u32, 1, Vec::new());
    let core = CoreStorage::declare(&mut shape, &lowered, 0..=0).unwrap();
    let tau_id = shape.table::<F128>(TOTAL, 0..=0).unwrap();
    let eq_id = shape.table::<F128>(suffix_fields(TOTAL), 0..=0).unwrap();
    let m0_ids = BankPairIds::declare(&mut shape, m0.mask_col.len()).unwrap();
    let m3_ids = BankPairIds::declare(&mut shape, 4).unwrap();
    let direct_id = shape.table::<F128>(direct_host.len(), 0..=0).unwrap();
    let out_id = shape.table::<F128>(out_tail_host.len(), 0..=0).unwrap();

    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    let tau_dev = DeviceTable::from_host(&ctx, tau_id, &m0.tau).unwrap();
    let eq_dev = ctx.reserve(eq_id, suffix_fields(TOTAL)).unwrap();
    let (m0_a, m0_b) = m0_ids.init(&ctx, &m0.mask_col, &m0.val_col).unwrap();
    let (m3_a, m3_b) = m3_ids.init(&ctx, &m3_x, &m3_y).unwrap();
    let direct_dev = DeviceTable::from_host(&ctx, direct_id, &direct_host).unwrap();
    let out_dev = DeviceTable::from_host(&ctx, out_id, &out_tail_host).unwrap();

    let start = EndState::capture(&tape()).unwrap();
    let mut session = BatchSession::start(&ctx, core, &decl, &lowered, &start, &values).unwrap();
    session.run_prefix().unwrap();
    session
        .build_eq(
            EqSource::Table {
                table: &tau_dev,
                offset: 0,
            },
            &eq_dev,
            TOTAL as u32,
            EqMode::SuffixWindows,
            None,
        )
        .unwrap();

    let windows = suffix_windows(TOTAL);
    let mut m0_in_a = true;
    for (r, &window) in windows.iter().enumerate().take(tail_start) {
        let do_bind = r > 0;
        let (src, dst) = if m0_in_a {
            (&m0_a, &m0_b)
        } else {
            (&m0_b, &m0_a)
        };
        let (from_refs, to_refs) = ([&src[0], &src[1]], [&dst[0], &dst[1]]);
        session
            .run_fused_round(&FusedRoundSpec {
                member_idx: 0,
                batch_round: r,
                summand: SummandKind::PairQuad,
                from: &from_refs,
                to: do_bind.then_some(&to_refs[..]),
                pairs: 1u64 << (TOTAL - r - 1),
                bind_prev: do_bind,
                gruen: Some(FusedGruenSpec {
                    tau: &tau_dev,
                    eq: &eq_dev,
                    window,
                    at_one: false,
                    zero_high: false,
                }),
                reset_wire: true,
                finish_round: false,
                blocks: None,
            })
            .unwrap();
        if do_bind {
            m0_in_a = !m0_in_a;
        }
        session
            .run_direct_round(&DirectRoundSpec {
                member_idx: 1,
                batch_round: r,
                poly: PolyInput::Monomials {
                    coeffs: &direct_dev,
                    offset: r * 6,
                    degree: 5,
                },
                reset_wire: false,
                finish_round: false,
            })
            .unwrap();
        let m2_poly = if r == 1 {
            PolyInput::Deg2Direct {
                sums: &direct_dev,
                offset: m2_base + r * 3,
            }
        } else {
            PolyInput::Monomials {
                coeffs: &direct_dev,
                offset: m2_base + r * 3,
                degree: 2,
            }
        };
        session
            .run_direct_round(&DirectRoundSpec {
                member_idx: 2,
                batch_round: r,
                poly: m2_poly,
                reset_wire: false,
                finish_round: r == 0,
            })
            .unwrap();
        if r == 1 || r == 2 {
            let bind_m3 = r == 2;
            let (m3_from, m3_to) = ([&m3_a[0], &m3_a[1]], [&m3_b[0], &m3_b[1]]);
            session
                .run_fused_round(&FusedRoundSpec {
                    member_idx: 3,
                    batch_round: r,
                    summand: SummandKind::PlainQuad,
                    from: &m3_from,
                    to: bind_m3.then_some(&m3_to[..]),
                    pairs: 1u64 << (2 - (r - 1) - 1),
                    bind_prev: bind_m3,
                    gruen: None,
                    reset_wire: false,
                    finish_round: true,
                    blocks: None,
                })
                .unwrap();
        }
    }

    let (m0_a_refs, m0_b_refs) = ([&m0_a[0], &m0_a[1]], [&m0_b[0], &m0_b[1]]);
    session
        .run_tail(
            tail_start,
            &[TailMemberSpec {
                member_idx: 0,
                summand: SummandKind::PairQuad,
                bank_a: &m0_a_refs,
                bank_b: &m0_b_refs,
                active_in_a: m0_in_a,
                pairs: 1,
                needs_entry_bind: true,
                gruen: Some(TailGruenSpec {
                    tau: &tau_dev,
                    eq: &eq_dev,
                    windows: &windows[tail_start..],
                    active_log_t: TOTAL as u32,
                }),
                terminal: Some(TailTerminalSpec {
                    first_output: 0,
                    first_col: 1,
                    lanes: 1,
                    extra: None,
                }),
            }],
            false,
        )
        .unwrap();
    session.write_output_from_table(1, &out_dev, 0, 4).unwrap();
    session.run_post().unwrap();
    assert_eq!(session.finish().unwrap(), cpu_run);
}
