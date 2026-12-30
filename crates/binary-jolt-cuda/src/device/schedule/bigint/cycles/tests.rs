#![expect(clippy::expect_used, reason = "fixture failures fail the test")]

use super::*;
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_prover::test_programs::{program_fixture_under, Program};
use binary_jolt_verifier::bitz::bigint::{BigintClassPlacement, BigintHeader};
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::HashSuite;

use crate::device::schedule::ram::ports::FamilyHistory;
use crate::device::Device;

fn f(raw: u128) -> F128 {
    F128::from_raw(raw)
}

fn mix(seed: u64) -> F128 {
    let a = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ seed;
    let b = (!seed).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(17) ^ !seed;
    F128::from_raw((u128::from(a) << 64) | u128::from(b))
}

fn test_identity(log_t: u32, address_bits: u32) -> HistoryIdentity {
    HistoryIdentity {
        proof: ProofScope::fixture().expect("scope"),
        cut: 1,
        generation: 1,
        statement: [0x01; 32],
        program: [0x11; 32],
        descriptor: [0x22; 32],
        suite: HashSuite::Sha3_256,
        incoming: [0; 32],
        lowest_address: 0x8000_0000,
        address_bits,
        log_t,
    }
}

fn ported_class() -> BigintClassPlacement {
    let config = Configuration::RV64I.with(Addon::Xbigint);
    let (statement, pp, witness) =
        program_fixture_under(Program::CountingLoop, 6, ProgramMode::Committed, config);
    let mut counts = [0u64; BIGINT_CLASSES];
    counts[1] = 2;
    let header = BigintHeader {
        counts,
        integer_counts: Default::default(),
    };
    let flavour = BigintFlavour::from_index(1).expect("flavour");
    let entry = RecordEntry::new(RecordType::Bigint(flavour), 2, Some(2)).expect("record entry");
    let checked = CheckedInputs::of_statement(
        pp.verifier(),
        &statement,
        TraceExponent::literal::<6>(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .expect("checked")
    .with_key_bigint_counts(header)
    .expect("with key bigint counts")
    .with_record_entries(RecordEntries::new(vec![entry]).expect("entries"))
    .expect("with record entries");
    let class = checked
        .families()
        .bigint_placement()
        .expect("placement")
        .ported()
        .next()
        .expect("ported class");
    class.clone()
}

fn run_fault_latch_cases() {
    let log_t = 5usize;
    let cycles = 1usize << log_t;
    let pc = &ported_class();
    let tiles = pc.ports().expect("ports");
    let rec_log = tiles.capacity_log() as usize;
    let row_count = 13usize;
    let words: Vec<_> = (0..cycles)
        .map(|c| {
            ((c as u64 + 1).wrapping_mul(0x1000_0001_0001_0003) ^ (999 * 17)).rotate_left(c as u32)
        })
        .collect();
    let history = |mut shape: Shape, id, headers: &[u32]| {
        let old_len = 2 * tiles.bases().len() * tiles.words();
        let delta_len = 2 * tiles.words();
        let id_h = shape.table::<u32>(8, 0..=0).expect("headers");
        let id_o = shape.table::<u64>(old_len, 0..=0).expect("old");
        let id_d = shape.table::<u64>(delta_len, 0..=0).expect("deltas");
        let id_f = shape.table::<u32>(2, 0..=0).expect("fault");
        let ctx = Device::new(0, &shape)
            .expect("device")
            .begin()
            .expect("ctx");
        let history = FamilyHistory::Bigint {
            headers: DeviceTable::from_host(&ctx, id_h, headers).expect("headers"),
            old: ctx.reserve(id_o, old_len).expect("old"),
            deltas: ctx.reserve(id_d, delta_len).expect("deltas"),
        };
        let fault = DeviceTable::from_host(&ctx, id_f, &[0u32, 0]).expect("fault");
        let view =
            ResidentBigintPortView::from_history(id, 1, pc, history, fault.clone()).expect("view");
        (ctx, view, fault)
    };
    let run_case = |bad_headers: &[u32],
                    oob_row: Option<u32>|
     -> Result<Vec<F128>, ScheduleError> {
        let id = test_identity(log_t as u32, 12);
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let layout =
            BigintCyclesLayout::declare(&mut shape, log_t, &[(rec_log, true)], 0).expect("declare");
        let id_w = shape.table::<u64>(cycles, 0..=0).expect("w");
        let id_idx = shape.table::<u32>(cycles, 0..=0).expect("idx");
        let img_len = 8 * 256 + 1 + row_count * 5;
        let id_img = shape.table::<F128>(img_len, 0..=0).expect("img");
        let id_draws = shape.table::<F128>(2 + log_t, 0..=0).expect("draws");
        let id_out = shape.table::<F128>(6, 0..=0).expect("out");
        let (ctx, view, _) = history(shape, id, bad_headers);

        let w = DeviceTable::from_host(&ctx, id_w, &words).expect("w");
        let mut indices: Vec<_> = (0..cycles)
            .map(|c| ((c + 999) % row_count) as u32)
            .collect();
        if let Some(row) = oob_row {
            indices[2] = row;
            indices[3] = row;
        }
        let idx_dev = DeviceTable::from_host(&ctx, id_idx, &indices).expect("idx");
        let mut img_host = vec![F128::zero(); img_len];
        for r in 0..row_count {
            let base = 8 * 256 + 1 + r * 5;
            img_host[base] = mix(300 + r as u64);
            img_host[base + 4] = pack_u64(0, 2);
        }
        let img_dev = DeviceTable::from_host(&ctx, id_img, &img_host).expect("img");
        let family_id = view.family_id();
        let spec = StagedClassSpec {
            view,
            family_id,
            tau: vec![f(3); rec_log],
            s_adv: f(5),
            s_imm: f(7),
            link: Some(StagedClassLinkSpec {
                r_link: vec![f(11); rec_log],
                alpha_inc: f(13),
                reg_alphas: vec![f(17), f(19)],
                reg_mask: 3,
                wire_fields: 4,
            }),
        };
        let admitted = [
            (
                ResidentCycleKind::PortLink {
                    family_id,
                    rounds: log_t,
                    output_slots: 4,
                },
                4,
            ),
            (
                ResidentCycleKind::BigintCycle {
                    log_t,
                    ported_classes: 1,
                    sends_scalar_cells: false,
                },
                4,
            ),
        ];
        let (group, roles) =
            BigintCyclesGroup::stage_group(&ctx, &layout, &[spec], f(29), f(31), true, &admitted)
                .expect("stage");
        group.bind_draw(roles[0], 0).expect("bind link");
        group.bind_draw(roles[1], 1).expect("bind cyc");
        let draws_dev =
            DeviceTable::from_host(&ctx, id_draws, &vec![f(23); 2 + log_t]).expect("draws");
        let out_dev = DeviceTable::from_host(&ctx, id_out, &[F128::zero(); 6]).expect("out");
        let mut words_addrs = [0u64; 8];
        for i in [0, 1, 2, 5] {
            words_addrs[i] = w.device().addr() as u64;
        }
        let resident = RouterCyclesResident {
            words: words_addrs,
            index: idx_dev.device().addr() as u64,
            rows: 0,
            image: img_dev.device().addr() as u64,
            image_bytes: 0,
            image_endpoints: (8 * 256) as u64,
            row_count: row_count as u64,
            endpoint: 0,
            position_cache: 0,
            cycles,
            prefix: 8,
            word_count: 6,
            sheets: 0,
            crossings: [0; 2],
            history_fault: 0,
        };
        let mut round_tables = vec![
            group.banks[0].clone(),
            group.banks[1].clone(),
            group.split_eq.clone(),
            group.partials.clone(),
            group.config.clone(),
            group.fault_ordered.clone(),
            w.ordered_fields(),
            idx_dev.ordered_fields(),
            img_dev.clone(),
            draws_dev.clone(),
            out_dev.clone(),
        ];
        round_tables.extend(group.header_tables.iter().cloned());
        dispatch_kernel(
            &ctx,
            "bjg_bigint_cycles_round",
            round_tables.iter(),
            |stream| {
                group
                    .enqueue_group_round_with(
                        out_dev.device_mut(),
                        stream,
                        |table| Ok(table.device().addr() as u64),
                        |slot| {
                            Ok(draws_dev
                                .device()
                                .wrapping_byte_add(slot * size_of::<F128>())
                                .addr() as u64)
                        },
                        resident,
                        0,
                        2,
                    )
                    .expect("round 0")
            },
        )
        .expect("dispatch round 0");
        group.check_fault()?;
        assert_eq!(group.fault.to_host().expect("fault")[0], 0);
        Ok(out_dev.to_host().expect("read out"))
    };

    let run_z_link_case = |bad_headers: &[u32]| -> Result<F128, BigintScheduleError> {
        let id = test_identity(log_t as u32, 12);
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let id_rbit = shape.table::<F128>(6, 0..=0).expect("rbit");
        let id_rlink = shape.table::<F128>(rec_log.max(1), 0..=0).expect("rlink");
        let id_ralpha = shape.table::<F128>(2, 0..=0).expect("ralpha");
        let id_zeq = shape
            .table::<F128>(split_eq_fields(rec_log), 0..=0)
            .expect("zeq");
        let id_zpart = shape.table::<F128>(MAX_ROUND_BLOCKS, 0..=0).expect("zpart");
        let id_zout = shape.table::<F128>(1, 0..=0).expect("zout");
        let (ctx, view, f_dev) = history(shape, id, bad_headers);

        let rbit = DeviceTable::from_host(&ctx, id_rbit, &[f(3); 6]).expect("rbit");
        let rlink = DeviceTable::from_host(&ctx, id_rlink, &vec![f(5); rec_log]).expect("rlink");
        let ralpha = DeviceTable::from_host(&ctx, id_ralpha, &[f(7), f(11)]).expect("ralpha");
        let eval = |identity, invocation| {
            eval_class_link_target(
                &ctx,
                identity,
                invocation,
                &view,
                &rbit,
                Some(&rlink),
                &ralpha,
                id_zeq,
                id_zpart,
                id_zout,
            )
        };
        let mut foreign_id = id;
        foreign_id.generation = 99;
        for (identity, invocation) in [(foreign_id, 1), (id, 2)] {
            assert!(matches!(
                eval(identity, invocation),
                Err(BigintScheduleError::GenerationMismatch)
            ));
        }
        assert_eq!(f_dev.to_host().expect("fault")[0], 0);
        let res = eval(id, 1);
        if res.is_ok() {
            assert_eq!(f_dev.to_host().expect("fault")[0], 0);
        } else {
            assert_ne!(f_dev.to_host().expect("fault")[0], 0);
        }
        res
    };

    let fl1 = 1u32 << 26;
    let valid = [2 | fl1, 8, 16, 0, 5 | fl1, 24, 32, 0];
    let oob_cycle = [2 | fl1, 8, 16, 0, 32 | fl1, 24, 32, 0];
    let eq_cycle = [5 | fl1, 8, 16, 0, 5 | fl1, 24, 32, 0];
    let desc_cycle = [6 | fl1, 8, 16, 0, 5 | fl1, 24, 32, 0];
    let wrong_flavour = [2, 8, 16, 0, 5 | fl1, 24, 32, 0];
    let oob_base = [2 | fl1, 4094, 16, 0, 5 | fl1, 24, 32, 0];

    // Control: valid headers & valid row pass with clear fault latch.
    let control = run_case(&valid, None).expect("control");
    assert!(run_z_link_case(&valid).is_ok());

    // Bad headers set the device fault latch and surface the typed error.
    for bad in [
        &oob_cycle,
        &eq_cycle,
        &desc_cycle,
        &wrong_flavour,
        &oob_base,
    ] {
        assert!(matches!(
            run_case(bad, None),
            Err(ScheduleError::Op {
                op_index: 0,
                kind: Failure::TableShape
            })
        ));
    }
    for bad in [&oob_cycle, &wrong_flavour, &oob_base] {
        assert!(matches!(
            run_z_link_case(bad),
            Err(BigintScheduleError::DeviceFault)
        ));
    }

    // Out-of-range bytecode row index (`row == row_count` and `u32::MAX`) preserves native
    // `router_cycles.cu` bounds check: clamps Advice and Imm to zero without faulting or OOB read.
    let oob_eq = run_case(&valid, Some(row_count as u32)).expect("oob eq");
    let oob_max = run_case(&valid, Some(u32::MAX)).expect("oob max");
    assert_eq!(oob_eq, oob_max);
    assert_ne!(oob_eq, control);
}

mod device {
    use super::*;

    // keep: (e) CUDA fault latch rejects bad headers and foreign identities/invocations with typed errors, clamps OOB bytecode rows to zero without faulting, and stays clear on clean runs
    #[test]
    #[ignore = "device suite: requires CUDA GPU"]
    fn device_fault_latch_rejects_bad_headers_and_oob_row_clamps_to_zero() {
        run_fault_latch_cases();
    }
}
