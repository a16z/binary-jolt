#![expect(
    clippy::unwrap_used,
    reason = "fixture construction and oracle comparisons"
)]

use super::{Buffers, Descriptor};
use binary_jolt_arith::column::CONTROL_RESIDUAL;
use binary_jolt_arith::decode::CrossingControl;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{
    Addon, BaseWords, BitsRow, BytecodeRow, Configuration, LaneWitness, Layout, Variant,
};
use binary_jolt_kernels::outer::lane_rows::LaneSplit;

const T: usize = 128;

struct Fixture {
    layout: Layout,
    code: Vec<BytecodeRow>,
    rows: [BitsRow; T],
    rs2: [u64; T],
    masks: [[u64; T / 64]; 2],
}

impl Fixture {
    fn new() -> Self {
        let cfg = Configuration::RV64I.with(Addon::Zicclsm);
        let layout = Layout::new_with_configuration(7, cfg.min_log_ram(), 0, cfg).unwrap();
        let mut code = vec![
            BytecodeRow {
                variant: Some(Variant::SUCCESS),
                ..BytecodeRow::default()
            };
            T
        ];
        let mut rows = [[0; 4]; T];
        let mut rs2 = [0; T];
        let mut masks = [[0_u64; T / 64]; 2];
        for ((family, mask), first) in Family::ALL.into_iter().zip(&mut masks).zip([20, 60]) {
            for (i, pair) in family.pairs().iter().enumerate() {
                let c = first + i;
                code[c].variant = Variant::ALL
                    .into_iter()
                    .find(|v| v.line_for(cfg).access.and_then(|a| a.kind) == Some(pair.kind));
                assert!(code[c].variant.is_some());
                code[c].imm = 1;
                rs2[c] = u64::from(pair.offset - 1);
                layout.pos_ra()[0]
                    .write_digit(&mut rows[c], pair.offset)
                    .unwrap();
                mask[c / 64] |= 1 << (c % 64);
            }
        }
        Self {
            layout,
            code,
            rows,
            rs2,
            masks,
        }
    }

    fn split(&self, masks: [[u64; T / 64]; 2]) -> LaneSplit {
        LaneSplit::collect(T, |c| {
            let base = BaseWords {
                rs2_value: self.rs2[c],
                ..BaseWords::default()
            };
            let mut lane = LaneWitness::compute(&self.layout, &self.code[c], &base, &self.rows[c]);
            for mask in masks {
                let placed = (mask[c / 64] >> (c % 64)) & 1;
                lane.0[0] ^= placed << (CONTROL_RESIDUAL + CrossingControl::BIT);
            }
            Ok::<_, ()>(lane.lane_values())
        })
        .unwrap()
    }
}

// keep: (d) both count maps affect the full lane polynomial before regularity and patch selection.
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(
    unsafe_code,
    reason = "the fixture leases all inputs through the checked receipt"
)]
fn resident_crossing_outer_matches_cpu_polynomials() {
    use super::{count, launch};
    use crate::device::schedule::outer::{
        bank_fields, FoldedOuter, OuterTables, RowPatches, RowTables, ROW_PATCH_FIELDS,
        SCRATCH_FIELDS,
    };
    use crate::device::schedule::TailMode;
    use crate::device::{Device, DeviceTable, Shape, OUTER};
    use binary_jolt_arith::LANE_ROW_VARIABLES;
    use binary_jolt_kernels::round::RoundEngine;
    use binary_jolt_transcript::schedule::EndState;
    use binary_jolt_transcript::LaneKeccak;
    use jolt_field::F128;
    use jolt_sumcheck::ProveRounds;
    use jolt_transcript::{protocol_tag, ProverState};

    let f = Fixture::new();
    let d = Descriptor::new(&f.layout, &f.code).unwrap();
    let mut shape = Shape::new(T.ilog2(), 1, Vec::new());
    shape.outer(2).unwrap();
    let ids = [T * 2, T / 4, T / 2, T / 2, d.words().len().div_ceil(2), 1]
        .map(|n| (shape.table::<F128>(n, OUTER..=OUTER).unwrap(), n));
    let map_ids = [(); 2].map(|()| shape.table::<u64>(T / 64, OUTER..=OUTER).unwrap());
    let fault_id = shape.table::<u32>(4, OUTER..=OUTER).unwrap();
    let layout = shape.outer_layout().unwrap();
    let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
    let inputs = ids.map(|(id, n)| ctx.reserve(id, n).unwrap());
    let [rows, index, zero, rs2, code, status] = &inputs;
    let [tau_id, eq_id, scratch_id, word_id, flag_id, patch_id, row_id] = layout.inputs;
    let words = ctx.reserve(word_id, 3 * T / 2).unwrap();
    let flags = ctx.reserve(flag_id, T / 16).unwrap();
    let patches = ctx.reserve(patch_id, 2 * ROW_PATCH_FIELDS).unwrap();
    ctx.stage_table(rows, &f.rows).unwrap();
    ctx.stage_table(index, &(0..T as u32).collect::<Vec<_>>())
        .unwrap();
    ctx.stage_table(zero, &[0_u64; T]).unwrap();
    ctx.stage_table(rs2, &f.rs2).unwrap();
    ctx.stage_table(code, d.words()).unwrap();
    let addr = |t: &DeviceTable<F128>| t.device().addr() as u64;
    let mut trace = [addr(zero); 8];
    trace[1] = addr(rs2);
    let buffers = Buffers {
        rows: addr(rows),
        trace,
        index: addr(index),
        descriptor: addr(code),
        words: addr(&words),
        flags: addr(&flags),
        status: addr(status),
        patches: addr(&patches),
    };
    let submit = |masks: Option<[[u64; T / 64]; 2]>, failed: u32, capacity| {
        let maps: [Option<DeviceTable<u64>>; 2] = std::array::from_fn(|i| {
            masks.as_ref().map(|m| {
                DeviceTable::from_host(&ctx, map_ids[i], &m[i])
                    .unwrap()
                    .into_read_only()
            })
        });
        let fault = DeviceTable::from_host(&ctx, fault_id, &[failed, 0, 0, 0])
            .unwrap()
            .into_read_only();
        if let [Some(m0), Some(m1)] = &maps {
            let (mut check, words) = (buffers, [0; 8].map(|_| m0.clone()));
            check.index = fault.device().addr() as u64;
            check.trace = [m0.device().addr() as u64; 8];
            assert!(check.matches_trace(&fault, &words));
            check.trace[0] = m1.device().addr() as u64;
            assert!(!check.matches_trace(&fault, &words));
        }
        let mut args = d.args(buffers, T, capacity);
        let records = masks.map_or([None; 2], |_| [Some((5, 26)), Some((4, 11))]);
        let leases = args
            .bind_maps(&ctx, records, maps.each_ref().map(Option::as_ref), &fault)
            .unwrap();
        let tables = inputs
            .iter()
            .chain([&words, &flags, &patches])
            .chain(&leases);
        // SAFETY: every buffer covers T cycles and the launch includes the masks and fault.
        ctx.launch("bj_outer_resident", tables, |stream| unsafe {
            launch(&args, stream)
        })
        .unwrap();
        count(&status.to_host().unwrap())
    };
    // With no crossing records a failed Keccak replay still poisons the receipt.
    let no_crossings = Descriptor::new(&f.layout, &[f.code[0]; T]).unwrap();
    ctx.stage_table(code, no_crossings.words()).unwrap();
    for capacity in [0, 2] {
        assert_eq!(submit(None, 1, capacity), None);
        assert_eq!(submit(None, 0, capacity), Some(0));
    }
    ctx.stage_table(code, d.words()).unwrap();
    assert_eq!(submit(Some(f.masks), 1, 2), None);
    let mut overlap = f.masks;
    overlap[1][0] |= 1 << 31;
    assert_eq!(submit(Some(overlap), 0, 2), None);
    let mut wrong = f.masks;
    wrong[1][0] ^= 1 << 63;
    wrong[0][1] ^= 1 << 63;
    assert_eq!(submit(Some(wrong), 0, 2), Some(2));
    let expected: Vec<_> = f
        .split(wrong)
        .irregular
        .into_iter()
        .flat_map(|(cycle, lane)| {
            std::iter::once(F128::from_raw(cycle as u128)).chain(lane.into_iter().flatten())
        })
        .collect();
    assert_eq!(patches.to_host().unwrap(), expected);
    // Malformed descriptors and out-of-range bytecode indices poison the receipt.
    let mut malformed = d.words().to_vec();
    malformed[0] = u64::MAX;
    ctx.stage_table(code, &malformed).unwrap();
    assert_eq!(submit(Some(f.masks), 0, 2), None);
    ctx.stage_table(code, d.words()).unwrap();
    let mut bad_index: Vec<u32> = (0..T as u32).collect();
    bad_index[32] = T as u32;
    ctx.stage_table(index, &bad_index).unwrap();
    assert_eq!(submit(Some(f.masks), 0, 2), None);
    ctx.stage_table(index, &(0..T as u32).collect::<Vec<_>>())
        .unwrap();
    assert_eq!(submit(Some(f.masks), 0, 2), Some(0));
    // SAFETY: the device receipt certified all T regular lanes and no patches.
    let patches = unsafe { RowPatches::on_device(flags, patches, T, 0) }.unwrap();
    let tau: Vec<_> = (0..layout.log_t + LANE_ROW_VARIABLES)
        .map(|i| F128::from_raw(321 + 37 * i as u128))
        .collect();
    let (eq, windows) = layout.plan.cycle_equality(&tau).unwrap();
    let (row_eq, window) = layout.plan.row_equality(&tau).unwrap();
    let [a, b] = bank_fields(layout.log_t).unwrap();
    let [a0, a1, a2, b0, b1, b2] = std::array::from_fn(|i| {
        ctx.reserve(layout.banks[i], if i < 3 { a } else { b })
            .unwrap()
    });
    let tables = OuterTables {
        a: [&a0, &a1, &a2],
        b: [&b0, &b1, &b2],
        tau: &DeviceTable::from_host(&ctx, tau_id, &tau).unwrap(),
        eq: &DeviceTable::from_host(&ctx, eq_id, &eq).unwrap(),
        scratch: &ctx.reserve(scratch_id, SCRATCH_FIELDS).unwrap(),
    };
    let row_tables = RowTables {
        words: &words,
        patches: &patches,
        eq: &DeviceTable::from_host(&ctx, row_id, &row_eq).unwrap(),
        window,
    };
    let producer = FoldedOuter::with_rows(&layout.plan, tables, windows, row_tables).unwrap();
    let tag = protocol_tag(b"crossing outer");
    let tape = ProverState::<LaneKeccak>::new_with_seed(&tag.into(), &7u64, [0; 32]);
    let start = EndState::capture(&tape).unwrap();
    let run = layout
        .lowered
        .prepare(&ctx)
        .unwrap()
        .run(&start, &layout.values().unwrap(), &producer, TailMode::Auto)
        .unwrap();
    let split = f.split(f.masks);
    let mut cpu = RoundEngine::from_words(split.words, split.flags, split.irregular, &tau).unwrap();
    let draws = &run.records.squeezed;
    let mut claim = F128::default();
    assert_eq!(run.records.rounds.len(), cpu.num_rounds());
    for (r, message) in run.records.rounds.iter().enumerate() {
        let poly = cpu
            .prove_round((r != 0).then_some(draws[r]), r, claim)
            .unwrap();
        let coeff = |i: usize| poly.coefficients().get(i).copied().unwrap_or_default() * draws[0];
        assert_eq!(message.compressed, [coeff(0), coeff(2), coeff(3)]);
        assert_eq!(message.omitted, coeff(1));
        claim = poly.evaluate(draws[r + 1]);
    }
    cpu.finish_rounds(*draws.last().unwrap()).unwrap();
    assert_eq!(run.records.computed, cpu.final_values().unwrap());
}
