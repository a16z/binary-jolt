//! Host contract tests and device parity suite for the batch engine.

use binary_jolt_transcript::schedule::{
    replay_stream, run_host, BatchClaim, Channel, EndState, Failure, FieldSource, Op, OpSink,
    Output, ProducerInputs, RoundEncoding, RoundForm, RoundMessage, Schedule, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{Zero, F128};
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

use super::{
    define_tables, replay_run, replay_run_filtered, ChunkStorage, CoreStorage, LoweredSchedule,
    MemberSpec, SummandKind, OUTER_OUTPUTS,
};
use crate::device::schedule::bytecode::hosted::RecordSchedule;
use crate::device::schedule::ScheduleError;
use crate::device::{fits, Shape, StaticInput};

const TAG: [u8; TAG_BYTES] = protocol_tag(b"p2 engine core parity");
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

fn honest_poly(seed: u64, deg: usize, sum: F128) -> Vec<F128> {
    let mut c: Vec<F128> = (0..=deg).map(|k| field(seed + k as u64)).collect();
    c[1] = sum + c[2..].iter().copied().sum::<F128>();
    c
}

fn eval_poly(coeffs: &[F128], x: F128) -> F128 {
    coeffs
        .iter()
        .rev()
        .fold(F128::zero(), |acc, &c| acc * x + c)
}

fn compress_poly(coeffs: &[F128], wire_degree: usize) -> RoundMessage {
    let mut compressed = vec![F128::zero(); wire_degree];
    if let Some(&c0) = coeffs.first() {
        compressed[0] = c0;
    }
    if coeffs.len() > 2 {
        for (dst, &src) in compressed[1..].iter_mut().zip(&coeffs[2..]) {
            *dst = src;
        }
    }
    RoundMessage {
        compressed,
        omitted: coeffs.get(1).copied().unwrap_or(F128::zero()),
    }
}

#[expect(clippy::unwrap_used, reason = "fixture schedule construction")]
fn build_schedule(
    members: usize,
    total: usize,
    wire_degree: usize,
    redraw_coeff: bool,
    dup_coeff: bool,
    exit: Option<(usize, usize)>,
    post_outputs: usize,
) -> Schedule {
    let (base, exit_start) = (2 * members, 2 * members + total);
    let post_start = exit_start + exit.map_or(0, |(_, n)| n);
    let mut b = Schedule::builder((post_start + post_outputs) as u32, 0, 0);
    let sq = |start, len| Op::Squeeze {
        into: slot(start, len),
    };
    let pub_abs = |start, len| Op::Absorb {
        channel: Channel::Public,
        values: slot(start, len),
        source: FieldSource::Computed,
    };
    b.push(Op::Label(&TAG)).unwrap();
    b.push(sq(members, members)).unwrap();
    if dup_coeff {
        b.push(sq(members, members)).unwrap();
    }
    for r in 0..total {
        let form = RoundForm::Plain {
            degree: wire_degree,
        };
        let encoding = RoundEncoding::Private;
        b.push(Op::AbsorbRound {
            round: r as u32,
            form,
            encoding,
        })
        .unwrap();
        let dst = if redraw_coeff && r == 0 {
            members
        } else {
            base + r
        };
        b.push(sq(dst, 1)).unwrap();
        if let Some((prefix, n)) = exit {
            if r + 1 == prefix {
                b.push(pub_abs(exit_start, n)).unwrap();
                b.push(Op::RestartClaim {
                    from: exit_start as u32,
                })
                .unwrap();
            }
        }
    }
    b.push(pub_abs(post_start, post_outputs)).unwrap();
    let bc = BatchClaim {
        inputs: slot(0, members),
        coefficients: slot(members, members),
    };
    b.build(Some(bc)).unwrap()
}

fn values_with_inputs(schedule: &Schedule, inputs: &[F128]) -> Values {
    let mut fields = vec![None; schedule.slot_counts().0 as usize];
    for (i, &v) in inputs.iter().enumerate() {
        fields[i] = Some(v);
    }
    Values::new(fields, Vec::new())
}

define_tables! {
    struct SampleWithCore / SampleWithCoreLive / SampleWithCoreLens {
        core: CoreStorage,
        tau: F128,
        banks: [F128; 2],
        static(StaticInput::Router) fold: F128,
        id_only scratch: u64,
    }
}

define_tables! {
    struct SampleNoCore / SampleNoCoreLive / SampleNoCoreLens {
        x: F128,
        y: [u32; 2],
    }
}

// keep: (a) IC3 define_tables!/CoreStorage::bytes and IC4 from_schedule/lower/replay_run contracts
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "contract assertion failure fails the test"
)]
fn ic3_ic4_tables_lowering_and_replay_contract() {
    let single = build_schedule(1, 4, DEGREE, false, false, None, 1);
    let lowered = LoweredSchedule::from_schedule(&single).unwrap();
    assert_eq!(lowered.total_rounds(), 4);
    assert_eq!(lowered.members(), &[MemberSpec::plain(0, 4)]);

    let exit_sched = build_schedule(2, 4, 2, false, false, Some((2, 3)), 2);
    let lowered_exit = LoweredSchedule::from_schedule(&exit_sched).unwrap();
    assert_eq!(lowered_exit.post_first_output(), 3);
    assert_eq!(
        lowered_exit.members(),
        &[MemberSpec::plain(0, 4), MemberSpec::plain(0, 2)]
    );

    let mut shape = Shape::new(4, 1, Vec::new());
    let lens = SampleWithCoreLens {
        tau: 4,
        banks: 16,
        fold: 8,
        scratch: 12,
    };
    let with_core = SampleWithCore::declare(&mut shape, &lowered, 0..=0, lens).unwrap();
    assert_eq!(
        with_core.bytes(),
        CoreStorage::bytes(&lowered) + (4 + 32 + 8) * 16 + 12 * 8
    );
    let no_core =
        SampleNoCore::declare(&mut shape, 0..=0, SampleNoCoreLens { x: 5, y: 7 }).unwrap();
    assert_eq!(no_core.bytes(), 5 * 16 + 7 * 8);
    let c1 = ChunkStorage::declare(&mut shape, 16).unwrap();
    let c2 = ChunkStorage::declare(&mut shape, 64).unwrap();
    assert_eq!(c1, c2);
    let _ = shape.declaring(|s| -> Result<(), ()> {
        let _ = ChunkStorage::declare(s, 128).unwrap();
        Err(())
    });
    let plan = fits(&shape).unwrap();
    assert_eq!(plan.chunk_storage(), Some(c1));

    let gruen = [MemberSpec::gruen(0, 4, SummandKind::PairQuad, true).with_gruen_start(1)];
    assert!(LoweredSchedule::lower(&single, &gruen).is_ok());
    let narrow = build_schedule(1, 4, DEGREE - 1, false, false, None, 1);
    let g0 = [MemberSpec::gruen(0, 4, SummandKind::PairQuad, true)];
    assert!(matches!(
        LoweredSchedule::lower(&narrow, &g0),
        Err(ScheduleError::Op {
            kind: Failure::RoundWidth,
            ..
        })
    ));
    assert!(LoweredSchedule::lower(&single, &[MemberSpec::plain(2, 3)]).is_err());
    let dup = build_schedule(1, 1, DEGREE, false, true, None, 1);
    assert!(matches!(
        LoweredSchedule::from_schedule(&dup),
        Err(ScheduleError::Op {
            kind: Failure::ClaimShape,
            ..
        })
    ));

    struct StubSink(F128, Vec<F128>);
    impl OpSink for StubSink {
        fn round_message(
            &mut self,
            r: u32,
            inp: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            let sq = inp.recorded.squeezed;
            let claim = if r == 0 {
                sq[0] * self.0
            } else {
                eval_poly(&self.1, *sq.last().ok_or(Failure::Sink)?)
            };
            self.1 = honest_poly(100 + u64::from(r) * 16, DEGREE, claim);
            Ok(compress_poly(&self.1, DEGREE))
        }
        fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
            Ok(field(99))
        }
    }
    let init = field(7);
    let vals = values_with_inputs(&single, &[init]);
    let mut host_tape = tape();
    let run = run_host(
        &single,
        &mut host_tape,
        &mut vals.clone(),
        &mut StubSink(init, Vec::new()),
    )
    .unwrap();
    let (mut t1, mut t2) = (tape(), tape());
    let (r1, proof) = replay_run(
        &single,
        &mut t1,
        &mut vals.clone(),
        run.clone(),
        &mut Output::default(),
    )
    .unwrap();
    let r2 = replay_run_filtered(
        &single,
        &mut t2,
        &mut vals.clone(),
        &run,
        &mut Output::default(),
        |_, _| true,
    )
    .unwrap();
    assert_eq!((r1, proof.round_polynomials.len()), (r2, 4));
    assert_eq!(
        EndState::capture(&t1).unwrap(),
        EndState::capture(&host_tape).unwrap()
    );
    assert_eq!(
        EndState::capture(&t2).unwrap(),
        EndState::capture(&t1).unwrap()
    );
}

// keep: (b) outer replay used to emit one extra field per derived input claim.
#[test]
#[expect(clippy::unwrap_used, reason = "the fixture must execute and replay")]
fn outer_receipt_preserves_wire_framing() {
    use std::io::{stdout, Write};

    use crate::capability::RELEASE_CONFIGURATION;
    use binary_jolt_verifier::stages::hosted::boolean_rounds;
    use binary_jolt_verifier::stages::spartan::lane::SpartanLaneBatchSumchecks;
    use binary_jolt_verifier::transcript::{Identity, ProgramMode};
    use binary_jolt_verifier::HashSuite;

    struct Sink;
    impl OpSink for Sink {
        fn round_message(
            &mut self,
            _: u32,
            _: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            Ok(compress_poly(&[F128::zero(); DEGREE + 1], DEGREE))
        }

        fn computed_field(&mut self, slot: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
            Ok(field(u64::from(slot)))
        }
    }

    let outer = SpartanLaneBatchSumchecks::for_geometry(14).unwrap();
    let native = boolean_rounds(&outer.degree_schedule().unwrap());
    for suite in HashSuite::ALL {
        let id = Identity::new(RELEASE_CONFIGURATION, ProgramMode::Committed, 5)
            .with_hash_suite(suite)
            .session_id(false);
        let start = || ProverState::<LaneKeccak>::new_with_seed(&id.into(), &7u64, [0; 32]);
        for hosted in [0, 2] {
            let degrees = [DEGREE; 4];
            let layout = RecordSchedule::from_windows(
                &native,
                OUTER_OUTPUTS,
                &vec![&degrees[..]; hosted],
                &vec![4; hosted],
            )
            .unwrap();
            let schedule = layout.schedule();
            let mut values = layout
                .values(F128::zero(), &vec![F128::zero(); hosted])
                .unwrap();
            let run = run_host(schedule, &mut start(), &mut values.clone(), &mut Sink).unwrap();
            let wire = run
                .records
                .rounds
                .iter()
                .flat_map(|r| r.compressed.iter().copied())
                .collect::<Vec<_>>();
            let (mut standard, mut engine) = (start(), start());
            let (mut expected, mut actual) = (Output::logged(), Output::logged());
            let claim = replay_stream(
                schedule,
                &mut standard,
                &mut values.clone(),
                &run,
                &wire,
                |slot, _| Ok(field(u64::from(slot))),
                &mut expected,
            )
            .unwrap();
            let (reduced, _) =
                replay_run(schedule, &mut engine, &mut values, run, &mut actual).unwrap();
            assert_eq!(Some(reduced), claim);
            assert_eq!(actual.position(), expected.position());
            assert_eq!(actual.items(), expected.items());
            assert_eq!(actual.bytes(), expected.bytes());
            let end = EndState::capture(&engine).unwrap();
            assert_eq!(end, EndState::capture(&standard).unwrap());
            writeln!(
                stdout().lock(),
                "{suite:?} inputs={} bytes={} cursor={} items={} absorb={} squeeze={} end_state=equal",
                hosted + 1,
                actual.bytes().len(),
                actual.position(),
                actual.items().len(),
                end.absorb_pos,
                end.squeeze_pos,
            )
            .unwrap();
        }
    }
}

#[cfg(feature = "cuda")]
mod device_tests {
    use std::sync::Arc;

    use binary_jolt_arith::BitLinearMap;
    use binary_jolt_kernels::ram_output::RamOutputCore;
    use binary_jolt_transcript::schedule::{
        run_host, EndState, Failure, OpSink, Output, ProducerInputs, RoundMessage, Run, Schedule,
        Values,
    };
    use jolt_field::{One, Zero, F128};
    use jolt_poly::UnivariatePoly;
    use jolt_sumcheck::ProveRounds;

    use super::{
        build_schedule, compress_poly, eval_poly, field, honest_poly, tape, values_with_inputs,
        SampleNoCore, SampleNoCoreLens, SampleWithCore, SampleWithCoreLens, DEGREE,
    };
    use crate::device::engine::{
        compute_tail_start, define_tables, replay_run, split_point_layout, suffix_fields,
        suffix_windows, BatchSession, ChunkStorage, ChunkTranscript, CoreStorage, DirectRoundSpec,
        EqMode, EqSource, EqWindow, ExternalSinkMode, ExternalSinkSpec, FusedGruenSpec,
        FusedRoundSpec, LoweredSchedule, MemberHooks, MemberSpec, MultiPlainQuadRoundSpec,
        MultiPlainQuadShapeSpec, MultiPlainQuadTerminalShape, PolyInput, RoundStep, SummandKind,
        TableAccess, TailGruenSpec, TailMemberSpec, TailTerminalSpec, CHUNK_FAULT_OUTER_STATUS,
        MAX_BLOCKS, MAX_DEGREE,
    };
    use crate::device::schedule::ScheduleError;
    use crate::device::{Device, DeviceTable, Shape, SUCCESS};

    const N_VARS: usize = 14;
    const WIRE_WIDTH: usize = 8;

    fn eq_eval(point: &[F128], idx: usize) -> F128 {
        point
            .iter()
            .enumerate()
            .map(|(k, &r)| {
                if (idx >> k) & 1 == 1 {
                    r
                } else {
                    F128::one() + r
                }
            })
            .product()
    }

    fn dot(a: &[F128], b: &[F128]) -> F128 {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }

    fn bind_vec(v: &[F128], r: F128) -> Vec<F128> {
        v.as_chunks::<2>()
            .0
            .iter()
            .map(|c| c[0] + r * (c[0] + c[1]))
            .collect()
    }

    fn add_scaled(dst: &mut [F128], w: F128, poly: &[F128]) {
        for (d, &c) in dst.iter_mut().zip(poly) {
            *d += w * c;
        }
    }

    fn quad_poly(f: &[F128], w: &[F128]) -> [F128; 3] {
        let pairs = f.as_chunks::<2>().0.iter().zip(w.as_chunks::<2>().0);
        let p0: F128 = pairs.clone().map(|(a, b)| a[0] * b[0]).sum();
        let c2: F128 = pairs.map(|(a, b)| (a[0] + a[1]) * (b[0] + b[1])).sum();
        [p0, dot(f, w) + c2, c2]
    }

    define_tables! {
        struct PairQuadTables / PairQuadLive / PairQuadLens {
            core: CoreStorage,
            tau: F128,
            eq: F128,
            bank_a: [F128; 2],
            bank_b: [F128; 2],
        }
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
            r: u32,
            inp: ProducerInputs<'_>,
        ) -> Result<RoundMessage, Failure> {
            let sq = inp.recorded.squeezed;
            let bind = if r == 0 {
                None
            } else {
                let &ch = sq.last().ok_or(Failure::Sink)?;
                if let Some(last) = &self.last {
                    self.claim = last.evaluate(ch);
                }
                Some(ch)
            };
            let poly = self
                .core
                .prove_round(bind, r as usize, self.claim)
                .map_err(|_| Failure::Sink)?;
            let scaled: Vec<F128> = (0..=DEGREE)
                .map(|k| poly.coefficients().get(k).copied().unwrap_or(F128::zero()) * sq[0])
                .collect();
            self.last = Some(poly);
            Ok(compress_poly(&scaled, DEGREE))
        }

        fn computed_field(&mut self, _: u32, inp: ProducerInputs<'_>) -> Result<F128, Failure> {
            if self.output.is_none() {
                let &ch = inp.recorded.squeezed.last().ok_or(Failure::Sink)?;
                self.core.finish_rounds(ch).map_err(|_| Failure::Sink)?;
                self.output = Some(self.core.final_value());
            }
            self.output.take().ok_or(Failure::Sink)
        }
    }

    #[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
    fn run_pair_quad_gpu(
        tau: &[F128],
        mask_col: &[F128],
        val_col: &[F128],
        schedule: &Schedule,
        values: &Values,
        omit_at_one: Option<usize>,
    ) -> Result<Run, ScheduleError> {
        let rounds = tau.len();
        let spec = [MemberSpec::gruen(0, rounds, SummandKind::PairQuad, true)];
        let lowered = LoweredSchedule::lower(schedule, &spec)?;
        let start = EndState::capture(&tape()).unwrap();
        let mut shape = Shape::new(rounds as u32, 1, Vec::new());
        let lens = PairQuadLens {
            tau: rounds,
            eq: suffix_fields(rounds),
            bank_a: mask_col.len(),
            bank_b: (mask_col.len() / 2).max(2),
        };
        let tables = PairQuadTables::declare(&mut shape, &lowered, 0..=0, lens)?;
        assert!(tables.bytes() > CoreStorage::bytes(&lowered));
        let ctx = Device::new(0, &shape)?.begin()?;
        let live = tables.reserve(&ctx, |_| {})?;
        ctx.write_host(&live.tau, tau)?;
        ctx.write_host(&live.bank_a[0], mask_col)?;
        ctx.write_host(&live.bank_a[1], val_col)?;

        struct Hooks<'a> {
            live: &'a PairQuadLive,
            tau: &'a [F128],
            windows: Vec<EqWindow>,
            in_a: bool,
            omit_at_one: Option<usize>,
        }
        impl MemberHooks for Hooks<'_> {
            type Error = ScheduleError;

            fn prepare(&mut self, s: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
                let src = EqSource::Table {
                    table: &self.live.tau,
                    offset: 0,
                };
                s.build_eq(
                    src,
                    &self.live.eq,
                    self.tau.len() as u32,
                    EqMode::SuffixWindows,
                    None,
                )
            }

            fn tail_start(&self, s: &BatchSession<'_>) -> usize {
                let ts = compute_tail_start(s.lowered(), &[0], &[self.tau.len()]);
                assert_eq!(ts, 2);
                ts
            }

            fn run_round(
                &mut self,
                s: &mut BatchSession<'_>,
                step: RoundStep,
            ) -> Result<(), ScheduleError> {
                let (src, dst) = if self.in_a {
                    (&self.live.bank_a, &self.live.bank_b)
                } else {
                    (&self.live.bank_b, &self.live.bank_a)
                };
                let bind = step.batch_round > 0;
                let (from, to) = ([&src[0], &src[1]], [&dst[0], &dst[1]]);
                let at_one = self.tau[step.batch_round] == F128::zero()
                    && self.omit_at_one != Some(step.batch_round);
                s.run_fused_round(&FusedRoundSpec {
                    member_idx: 0,
                    batch_round: step.batch_round,
                    summand: SummandKind::PairQuad,
                    from: &from,
                    to: bind.then_some(&to[..]),
                    pairs: 1u64 << (self.tau.len() - step.batch_round - 1),
                    bind_prev: bind,
                    gruen: Some(FusedGruenSpec {
                        tau: &self.live.tau,
                        eq: &self.live.eq,
                        window: self.windows[step.batch_round],
                        at_one,
                        zero_high: false,
                    }),
                    reset_wire: step.reset_wire,
                    finish_round: step.finish_round,
                    blocks: None,
                })?;
                if bind {
                    self.in_a = !self.in_a;
                }
                Ok(())
            }

            fn run_tail(
                &mut self,
                s: &mut BatchSession<'_>,
                ts: usize,
                inline_post: bool,
            ) -> Result<(), ScheduleError> {
                let a = [&self.live.bank_a[0], &self.live.bank_a[1]];
                let b = [&self.live.bank_b[0], &self.live.bank_b[1]];
                let gruen = TailGruenSpec {
                    tau: &self.live.tau,
                    eq: &self.live.eq,
                    windows: &self.windows[ts..],
                    active_log_t: self.tau.len() as u32,
                };
                let terminal = TailTerminalSpec {
                    first_output: 0,
                    first_col: 1,
                    lanes: 1,
                    extra: None,
                };
                s.run_tail(
                    ts,
                    &[TailMemberSpec {
                        member_idx: 0,
                        summand: SummandKind::PairQuad,
                        bank_a: &a,
                        bank_b: &b,
                        active_in_a: self.in_a,
                        pairs: 1u32 << (self.tau.len() - ts - 1),
                        needs_entry_bind: ts > 0,
                        gruen: Some(gruen),
                        terminal: Some(terminal),
                    }],
                    inline_post,
                )
            }
        }
        let mut hooks = Hooks {
            live: &live,
            tau,
            windows: suffix_windows(rounds),
            in_a: true,
            omit_at_one,
        };
        BatchSession::start(&ctx, tables.core, &lowered, &start, values)?.execute(&mut hooks)
    }

    /// 3-member, 3-round IC2 parity batch vs CPU `run_host`: multi-shape masked `PlainQuad`
    /// (`[0b111, 0b001, 0b010]` covering all 4 `(bind, active)` paths, multi-CTA arrival, and
    /// terminal `bind` true/false), `SampleEval` (deg `MAX_DEGREE = 31`), and `OmittedLinear` +
    /// `preweighted` across 2 inactive pad rounds + `write_member_claim`.
    #[expect(clippy::unwrap_used, reason = "device parity failure fails the test")]
    fn assert_ic2_modes_and_multi_plain_quad_match_cpu() {
        const TOTAL: usize = 3;
        const MASKS: [u32; 3] = [0b111, 0b001, 0b010];
        let schedule = build_schedule(3, TOTAL, MAX_DEGREE, false, false, None, 5);
        let init_m0: Vec<(Vec<F128>, Vec<F128>)> = MASKS
            .iter()
            .enumerate()
            .map(|(s, &m)| {
                let len = 1usize << m.count_ones();
                let mk = |b: u64| {
                    (0..len)
                        .map(|i| field(b + (s as u64) * 32 + i as u64))
                        .collect()
                };
                (mk(0x4000), mk(0x5000))
            })
            .collect();
        let (init1, init2) = (field(0x3001), field(0x3002));
        let (p0, q0) = (
            honest_poly(0x3100, MAX_DEGREE, init1),
            honest_poly(0x3300, 5, init2),
        );
        let init0: F128 = init_m0.iter().map(|(f, w)| dot(f, w)).sum();
        let values = values_with_inputs(&schedule, &[init0, init1, init2]);

        struct CpuJoint {
            shapes: Vec<(Vec<F128>, Vec<F128>, F128)>,
            p0: Vec<F128>,
            q0: Vec<F128>,
            a1: F128,
            a2: F128,
            out: usize,
        }
        impl OpSink for CpuJoint {
            fn round_message(
                &mut self,
                r: u32,
                inp: ProducerInputs<'_>,
            ) -> Result<RoundMessage, Failure> {
                let sq = inp.recorded.squeezed;
                let (a0, a1, a2) = (sq[0], sq[1], sq[2]);
                (self.a1, self.a2) = (a1, a2);
                if r > 0 {
                    let rp = sq[2 + r as usize];
                    for (s, (f, w, sc)) in self.shapes.iter_mut().enumerate() {
                        if (MASKS[s] >> (r - 1)) & 1 == 1 {
                            (*f, *w) = (bind_vec(f, rp), bind_vec(w, rp));
                        } else {
                            *sc *= F128::one() + rp;
                        }
                    }
                }
                let mut joint = vec![F128::zero(); MAX_DEGREE + 1];
                for (s, (f, w, sc)) in self.shapes.iter().enumerate() {
                    let poly = if (MASKS[s] >> r) & 1 == 1 {
                        quad_poly(f, w)
                    } else {
                        let sum = dot(f, w);
                        [sum, sum, F128::zero()]
                    };
                    add_scaled(&mut joint, a0 * *sc, &poly);
                }
                match r {
                    0 => {
                        add_scaled(&mut joint, a1, &self.p0);
                        add_scaled(&mut joint, a2, &self.q0);
                    }
                    1 => {
                        let pad = a1 * eval_poly(&self.p0, sq[3]) + a2 * eval_poly(&self.q0, sq[3]);
                        add_scaled(&mut joint, pad, &[F128::one(); 2]);
                    }
                    _ => {
                        let pad = (a1 * eval_poly(&self.p0, sq[3])
                            + a2 * eval_poly(&self.q0, sq[3]))
                            * (F128::one() + sq[4]);
                        add_scaled(&mut joint, pad, &[F128::one(); 2]);
                    }
                }
                Ok(compress_poly(&joint, MAX_DEGREE))
            }

            fn computed_field(&mut self, _: u32, inp: ProducerInputs<'_>) -> Result<F128, Failure> {
                let (sq, i) = (inp.recorded.squeezed, self.out);
                self.out += 1;
                Ok(match i {
                    0..=2 if (MASKS[i] >> (TOTAL - 1)) & 1 == 1 => {
                        bind_vec(&self.shapes[i].0, sq[5])[0]
                    }
                    0..=2 => self.shapes[i].0[0],
                    3 => {
                        self.a1
                            * eval_poly(&self.p0, sq[3])
                            * (F128::one() + sq[4])
                            * (F128::one() + sq[5])
                    }
                    _ => {
                        self.a2
                            * eval_poly(&self.q0, sq[3])
                            * (F128::one() + sq[4])
                            * (F128::one() + sq[5])
                    }
                })
            }
        }
        let mut cpu = CpuJoint {
            shapes: init_m0
                .iter()
                .map(|(f, w)| (f.clone(), w.clone(), F128::one()))
                .collect(),
            p0: p0.clone(),
            q0: q0.clone(),
            a1: F128::zero(),
            a2: F128::zero(),
            out: 0,
        };
        let cpu_run = run_host(&schedule, &mut tape(), &mut values.clone(), &mut cpu).unwrap();
        let s0: Vec<F128> = (0..p0.len() as u64)
            .map(|x| eval_poly(&p0, F128::from_raw(u128::from(x))))
            .collect();
        let o0: Vec<F128> = [q0[0], q0[2], q0[3], q0[4], q0[5], q0[1]]
            .into_iter()
            .map(|c| cpu.a2 * c)
            .collect();
        let specs = [
            MemberSpec::plain(0, TOTAL),
            MemberSpec::plain(0, 1).with_degrees(vec![MAX_DEGREE as u8]),
            MemberSpec::plain(0, 1).with_degrees(vec![5]),
        ];
        let lowered = LoweredSchedule::lower(&schedule, &specs).unwrap();
        define_tables! {
            struct JointTables / JointLive / JointLens {
                core: CoreStorage,
                fold: [F128; 2],
                weight: [F128; 2],
                shape_state: F128,
                s0: F128,
                o0: F128,
            }
        }
        let offsets = [0usize, 8, 10];
        let mut shape = Shape::new(TOTAL as u32, 1, Vec::new());
        let lens = JointLens {
            fold: 12,
            weight: 12,
            shape_state: 15,
            s0: s0.len(),
            o0: 6,
        };
        let tables = JointTables::declare(&mut shape, &lowered, 0..=0, lens).unwrap();
        assert!(tables.bytes() > CoreStorage::bytes(&lowered));
        let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
        let live = tables.reserve(&ctx, |_| {}).unwrap();
        let (mut f_all, mut w_all) = (vec![F128::zero(); 12], vec![F128::zero(); 12]);
        for (s, (f, w)) in init_m0.iter().enumerate() {
            f_all[offsets[s]..offsets[s] + f.len()].copy_from_slice(f);
            w_all[offsets[s]..offsets[s] + w.len()].copy_from_slice(w);
        }
        ctx.write_host(&live.fold[0], &f_all).unwrap();
        ctx.write_host(&live.weight[0], &w_all).unwrap();
        ctx.write_host(&live.s0, &s0).unwrap();
        ctx.write_host(&live.o0, &o0).unwrap();

        struct JointHooks<'a> {
            live: &'a JointLive,
            offsets: [usize; 3],
            lens: [usize; 3],
            bank: [usize; 3],
        }
        impl MemberHooks for JointHooks<'_> {
            type Error = ScheduleError;

            fn run_round(
                &mut self,
                s: &mut BatchSession<'_>,
                step: RoundStep,
            ) -> Result<(), ScheduleError> {
                if step.member_idx == 0 {
                    let r = step.batch_round;
                    let (mut specs, mut next_lens, mut next_bank) =
                        (Vec::with_capacity(3), self.lens, self.bank);
                    for sh in 0..3 {
                        let active = ((MASKS[sh] >> r) & 1) == 1;
                        let bind = r > 0 && ((MASKS[sh] >> (r - 1)) & 1) == 1;
                        let len = self.lens[sh];
                        let items = if bind && active {
                            len / 4
                        } else if bind || active || r == 0 {
                            len / 2
                        } else {
                            0
                        } as u64;
                        let (src, dst, off) = (self.bank[sh], 1 - self.bank[sh], self.offsets[sh]);
                        specs.push(MultiPlainQuadShapeSpec {
                            fold_in: &self.live.fold[src],
                            fold_in_offset: off,
                            weight_in: &self.live.weight[src],
                            weight_in_offset: off,
                            fold_out: bind.then_some((&self.live.fold[dst], off)),
                            weight_out: bind.then_some((&self.live.weight[dst], off)),
                            items,
                            bind,
                            active,
                            blocks: (sh == 0 && items >= 2).then_some(2),
                        });
                        if bind {
                            (next_lens[sh], next_bank[sh]) = (len / 2, dst);
                        }
                    }
                    s.run_multi_plain_quad_round(&MultiPlainQuadRoundSpec {
                        member_idx: 0,
                        batch_round: r,
                        shapes: &specs,
                        shape_state: &self.live.shape_state,
                        reset_wire: step.reset_wire,
                        finish_round: step.finish_round,
                    })?;
                    (self.lens, self.bank) = (next_lens, next_bank);
                    return Ok(());
                }
                let (poly, preweighted) = match (step.member_idx, step.batch_round) {
                    (1, 0) => (
                        PolyInput::SampleEval {
                            samples: &self.live.s0,
                            offset: 0,
                            degree: MAX_DEGREE as u8,
                        },
                        false,
                    ),
                    (2, 0) => (
                        PolyInput::OmittedLinear {
                            coeffs: &self.live.o0,
                            offset: 0,
                            degree: 5,
                        },
                        true,
                    ),
                    _ => unreachable!(),
                };
                s.run_direct_round(&DirectRoundSpec {
                    member_idx: step.member_idx,
                    batch_round: step.batch_round,
                    poly,
                    preweighted,
                    reset_wire: step.reset_wire,
                    finish_round: step.finish_round,
                })
            }

            fn on_terminal(&mut self, s: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
                let shapes: Vec<_> = (0..3)
                    .map(|sh| MultiPlainQuadTerminalShape {
                        fold: &self.live.fold[self.bank[sh]],
                        offset: self.offsets[sh],
                        bind: ((MASKS[sh] >> (TOTAL - 1)) & 1) == 1,
                    })
                    .collect();
                s.run_multi_plain_quad_terminal(0, TOTAL - 1, &shapes)?;
                s.write_member_claim(1, 2, 3)?;
                s.write_member_claim(2, 2, 4)
            }
        }
        let start = EndState::capture(&tape()).unwrap();
        let mut hooks = JointHooks {
            live: &live,
            offsets,
            lens: [8, 2, 2],
            bank: [0; 3],
        };
        let gpu_run = BatchSession::start(&ctx, tables.core, &lowered, &start, &values)
            .unwrap()
            .execute(&mut hooks)
            .unwrap();
        assert_eq!(gpu_run, cpu_run);
        let _ = replay_run(
            &schedule,
            &mut tape(),
            &mut values.clone(),
            gpu_run,
            &mut Output::default(),
        )
        .unwrap();
    }

    #[expect(clippy::unwrap_used, reason = "guard assertion failure fails the test")]
    fn assert_launch_and_span_guards() {
        const ROUNDS: usize = 4;
        let sched = build_schedule(2, ROUNDS, DEGREE, false, false, Some((2, 3)), 2);
        let specs = [
            MemberSpec::gruen(0, ROUNDS, SummandKind::PairQuad, true),
            MemberSpec::plain(0, 2),
        ];
        let lowered = LoweredSchedule::lower(&sched, &specs).unwrap();
        let start = EndState::capture(&tape()).unwrap();
        let tbl_len = split_point_layout(ROUNDS, false).2.max(1 << ROUNDS);
        let mut shape = Shape::new(ROUNDS as u32, 1, Vec::new());
        let sc_lens = SampleWithCoreLens {
            tau: tbl_len,
            banks: 4,
            fold: 4,
            scratch: 4,
        };
        let sc = SampleWithCore::declare(&mut shape, &lowered, 0..=0, sc_lens).unwrap();
        let sn = SampleNoCore::declare(&mut shape, 0..=0, SampleNoCoreLens { x: 2, y: 2 }).unwrap();
        let ro_id = shape.table::<F128>(1 << ROUNDS, 0..=0).unwrap();
        let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
        let lc = sc.reserve(&ctx, |_| {}).unwrap();
        let ln = sn.reserve(&ctx, |l| l.x = 1).unwrap();
        let got_lens = (
            lc.tau.len(),
            lc.banks[0].len(),
            lc.fold.len(),
            ln.x.len(),
            ln.y[0].len(),
        );
        assert_eq!(got_lens, (tbl_len, 4, 4, 1, 2));
        let ro = DeviceTable::from_host(&ctx, ro_id, &vec![F128::one(); 1 << ROUNDS])
            .unwrap()
            .into_read_only();
        let vals = values_with_inputs(&sched, &[field(0x21), field(0x22)]);
        let mut sess = BatchSession::start(&ctx, sc.core, &lowered, &start, &vals).unwrap();

        let src = EqSource::Table {
            table: &lc.tau,
            offset: 0,
        };
        let split = EqMode::SplitPoint { lo_bits: 2 };
        assert!(sess
            .build_eq(src, &lc.tau, ROUNDS as u32, split, None)
            .is_err());
        assert!(sess.build_eq(src, &ro, ROUNDS as u32, split, None).is_err());
        let mode = ExternalSinkMode::GruenCubic {
            tau: &lc.tau,
            at_one: true,
        };
        let ext = ExternalSinkSpec {
            member_idx: 0,
            batch_round: 0,
            member_degree: 3,
            mode,
            preweighted: false,
            reset_wire: true,
            finish_round: false,
            blocks: 1,
        };
        let bad_pw = ExternalSinkSpec {
            preweighted: true,
            ..ext
        };
        let bad_bk = ExternalSinkSpec {
            blocks: MAX_BLOCKS + 1,
            ..ext
        };
        let ro_w = [TableAccess::write(&ro)];
        let alias = [TableAccess::read(&lc.tau), TableAccess::write(&lc.tau)];
        let ok_acc = [TableAccess::read(&ro), TableAccess::write(&lc.fold)];
        // SAFETY: closures perform no CUDA memory accesses and test guard rejections.
        unsafe {
            for (sp, acc) in [
                (None, &ro_w[..]),
                (None, &alias[..]),
                (Some(bad_pw), &[][..]),
                (Some(bad_bk), &[][..]),
            ] {
                assert!(sess
                    .launch_external("bad", sp, acc, |_| Ok(SUCCESS))
                    .is_err());
            }
            sess.launch_external("ok", Some(ext), &ok_acc, |v| {
                assert!(
                    v.sink().is_some() && !v.fault_ptr().is_null() && v.output(&lc.tau).is_err()
                );
                assert!(!v.output_slot_ptr(0, 3)?.is_null() && v.output_slot_ptr(3, 1).is_err());
                Ok(SUCCESS)
            })
            .unwrap();
        }
        assert!(
            sess.write_output_from_table(3, &lc.banks[0], 0, 1).is_err()
                && sess.run_post().is_err()
        );
        sess.run_exit(0).unwrap();
        assert!(
            sess.run_exit(0).is_err()
                && sess.write_output_from_table(0, &lc.banks[0], 0, 1).is_err()
        );
        sess.write_output_from_table(3, &lc.banks[0], 0, 2).unwrap();
        sess.run_post().unwrap();
        assert!(sess.write_member_claim(0, 0, 3).is_err() && sess.run_post().is_err());
    }

    #[expect(clippy::unwrap_used, reason = "chunk parity assertion fails the test")]
    fn assert_chunk_transcript_chaining_and_fault_latch() {
        const ROUNDS: usize = 1;
        let sched = build_schedule(1, ROUNDS, 2, false, false, None, 1);
        let specs = [MemberSpec::plain(0, ROUNDS)];
        let lowered = LoweredSchedule::lower(&sched, &specs).unwrap();
        let p0 = [field(11), field(12), field(13)];
        let claim = p0[1] + p0[2];
        let values = values_with_inputs(&sched, &[claim]);

        struct ConstCpu {
            poly: [F128; 3],
            alpha: F128,
        }
        impl OpSink for ConstCpu {
            fn round_message(
                &mut self,
                r: u32,
                inp: ProducerInputs<'_>,
            ) -> Result<RoundMessage, Failure> {
                if r == 0 {
                    self.alpha = inp.recorded.squeezed[0];
                }
                let scaled: Vec<F128> = self.poly.iter().map(|&c| self.alpha * c).collect();
                Ok(compress_poly(&scaled, 2))
            }
            fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
                Ok(field(99))
            }
        }
        let mut cpu_tape = tape();
        let cpu1 = run_host(
            &sched,
            &mut cpu_tape,
            &mut values.clone(),
            &mut ConstCpu {
                poly: p0,
                alpha: F128::zero(),
            },
        )
        .unwrap();
        let cpu2 = run_host(
            &sched,
            &mut cpu_tape,
            &mut values.clone(),
            &mut ConstCpu {
                poly: p0,
                alpha: F128::zero(),
            },
        )
        .unwrap();

        define_tables! {
            struct ChainTables / ChainLive / ChainLens {
                core: CoreStorage,
                polys: F128,
                out_val: F128,
                extra: F128,
                status_ok: F128,
                status_bad: F128,
            }
        }
        let mut shape = Shape::new(ROUNDS as u32, 1, Vec::new());
        let tables = ChainTables::declare(
            &mut shape,
            &lowered,
            0..=0,
            ChainLens {
                polys: 3,
                out_val: 1,
                extra: 3,
                status_ok: 1,
                status_bad: 1,
            },
        )
        .unwrap();
        assert!(tables.bytes() > 0);
        let core2 = CoreStorage::declare(&mut shape, &lowered, 0..=0).unwrap();
        let chunk_storage = ChunkStorage::declare(&mut shape, 2 * lowered.data_len() + 4).unwrap();
        let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
        let live = tables.reserve(&ctx, |_| {}).unwrap();
        let extra_vals = [field(101), field(102), field(103)];
        ctx.write_host(&live.polys, &p0).unwrap();
        ctx.write_host(&live.out_val, &[field(99)]).unwrap();
        ctx.write_host(&live.extra, &extra_vals).unwrap();
        ctx.write_host(&live.status_ok, &[F128::from_raw(5)])
            .unwrap();
        ctx.write_host(&live.status_bad, &[F128::from_raw(6)])
            .unwrap();

        struct DirectHooks<'a> {
            live: &'a ChainLive,
        }
        impl MemberHooks for DirectHooks<'_> {
            type Error = ScheduleError;
            fn run_round(
                &mut self,
                s: &mut BatchSession<'_>,
                step: RoundStep,
            ) -> Result<(), ScheduleError> {
                s.run_direct_round(&DirectRoundSpec {
                    member_idx: 0,
                    batch_round: step.batch_round,
                    poly: PolyInput::Monomials {
                        coeffs: &self.live.polys,
                        offset: 0,
                        degree: 2,
                    },
                    preweighted: false,
                    reset_wire: step.reset_wire,
                    finish_round: step.finish_round,
                })
            }
            fn on_terminal(&mut self, s: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
                s.write_output_from_table(0, &self.live.out_val, 0, 1)
            }
        }

        let start = EndState::capture(&tape()).unwrap();
        let mut chunk = ChunkTranscript::begin(&ctx, chunk_storage).unwrap();
        chunk
            .check_u128_bound(&live.status_ok, 0, 5, CHUNK_FAULT_OUTER_STATUS)
            .unwrap();
        let s1 = BatchSession::start(&ctx, tables.core, &lowered, &start, &values).unwrap();
        chunk
            .execute_batch(
                s1,
                &mut DirectHooks { live: &live },
                Some((&live.extra, 3)),
                false,
            )
            .unwrap();
        let s2 = BatchSession::start_for_chunk(&ctx, core2, &lowered, None, &values).unwrap();
        chunk
            .execute_batch(s2, &mut DirectHooks { live: &live }, None, true)
            .unwrap();
        let receipt = chunk.flush().unwrap();
        assert_eq!(receipt.runs.len(), 2);
        assert_eq!(receipt.runs[0], cpu1);
        assert_eq!(receipt.runs[1], cpu2);
        assert_eq!(receipt.extras[0], extra_vals);
        assert_eq!(receipt.extras[1], [] as [F128; 0]);

        let mut fault_chunk = ChunkTranscript::begin(&ctx, chunk_storage).unwrap();
        fault_chunk
            .check_u128_bound(&live.status_bad, 0, 5, CHUNK_FAULT_OUTER_STATUS)
            .unwrap();
        let s3 = BatchSession::start(&ctx, tables.core, &lowered, &start, &values).unwrap();
        fault_chunk
            .execute_batch(s3, &mut DirectHooks { live: &live }, None, true)
            .unwrap();
        assert_eq!(
            fault_chunk.flush_with_faults().unwrap().unwrap_err(),
            CHUNK_FAULT_OUTER_STATUS
        );
    }

    // keep: (c) engine core parity via BatchSession::execute (PairQuad Gruen + IC2 sink modes & multi-shape PlainQuad vs CPU prover, fault and launch/span guards)
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    #[expect(clippy::unwrap_used, reason = "fixture failure fails the test")]
    fn core_pair_quad_batch_matches_cpu_prover() {
        let len = 1usize << N_VARS;
        let mask_range = (len / 120).max(1)..(len - len / 12).max(2);
        let final_words: Vec<u64> = (0..len)
            .map(|i| field(0x1000 + i as u64).to_raw() as u64)
            .collect();
        let w = std::array::from_fn(|b| field(0x9000 + b as u64));
        let lift = Arc::new(BitLinearMap::new(&w));
        let mut tau: Vec<F128> = (0..N_VARS).map(|i| field(0x2000 + i as u64)).collect();
        for idx in [0, 1, 5] {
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
        let val_col: Vec<F128> = final_words
            .iter()
            .map(|&word| lift.evaluate(word))
            .collect();
        let initial_claim: F128 = mask_range
            .clone()
            .map(|i| eq_eval(&tau, i) * val_col[i])
            .sum();

        let schedule = build_schedule(1, N_VARS, WIRE_WIDTH, true, false, None, 1);
        let values = values_with_inputs(&schedule, &[initial_claim]);
        let g = [MemberSpec::gruen(0, N_VARS, SummandKind::PairQuad, true)];
        let lowered = LoweredSchedule::lower(&schedule, &g).unwrap();
        let r0 = &lowered.rounds()[0];
        assert_eq!(
            (r0.native_degree, r0.scheduled_width),
            (DEGREE as u8, WIRE_WIDTH as u32)
        );
        let io = vec![0u64; mask_range.len()];
        let core = RamOutputCore::new(Arc::new(final_words), mask_range, &io, lift, &tau).unwrap();
        let mut sink = CpuRamOutputSink {
            core,
            claim: initial_claim,
            last: None,
            output: None,
        };
        let cpu_run = run_host(&schedule, &mut tape(), &mut values.clone(), &mut sink).unwrap();
        let gpu_run =
            run_pair_quad_gpu(&tau, &mask_col, &val_col, &schedule, &values, None).unwrap();
        assert_eq!(gpu_run, cpu_run);
        for round in &gpu_run.records.rounds {
            assert_eq!(round.compressed.len(), WIRE_WIDTH);
            assert!(round.compressed[DEGREE..].iter().all(Zero::is_zero));
        }
        let fault = run_pair_quad_gpu(&tau, &mask_col, &val_col, &schedule, &values, Some(1));
        assert!(matches!(
            fault,
            Err(ScheduleError::Op {
                kind: Failure::RoundSum,
                ..
            })
        ));
        assert_ic2_modes_and_multi_plain_quad_match_cpu();
        assert_chunk_transcript_chaining_and_fault_latch();
        assert_launch_and_span_guards();
    }
}
