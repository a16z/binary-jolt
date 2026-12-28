#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use super::super::{HostedCyclesCapacity, HostedCyclesProgram};
use super::*;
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

// keep: (a) T26 worst-case M + scalar straddle mixes fit the arena plan without a fixed 256 MiB cap,
// and joined compilation obeys CycleGroupLayout::accepts_member against the planned input_fields.
#[test]
fn t26_hosted_projection_plan_fit_and_joined_admission() {
    use std::mem::size_of;
    use std::slice;

    use super::super::CycleGroupLayout;
    use crate::continuation_plan::SNAPSHOT_SLOTS;
    use crate::device::budget::{fits, StreamArtifacts, ARENA_RESERVE_BYTES, DEVICE_BYTES};
    use crate::device::whir::trace_retains_codeword;
    use crate::device::{ExpandCapacity, Refusal, Shape};
    use binary_jolt_arith::{Addon, Bytecode, Configuration, FamilyKind, Layout};
    use binary_jolt_pcs::backend::CheckedCommitShape;
    use binary_jolt_prover::stages::hosted::device::{
        CycleOutputSpec, CycleProjectionSpec, NativeCyclesSpec,
    };
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::advice::AdviceRegion;
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::bitz::bridge::claims::SourceId;
    use binary_jolt_verifier::commitment::BitsGeometry;
    use binary_jolt_verifier::continuation::Role;
    use binary_jolt_verifier::key::{FamilyEntry, ProgramKey};
    use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
    use binary_jolt_verifier::statement::FamilyDescriptor;
    use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
    use binary_jolt_verifier::whir::WhirBits;
    use binary_jolt_verifier::HashSuite;
    use common::jolt_device::{MemoryConfig, MemoryLayout};

    let config = Configuration::ALL_ON.with(Addon::Xbigint);
    let row = rows::scoped_eth_block_for(config, HashSuite::Sha3_256).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let bytes = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
    ));
    let key = ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), bytes, &admission)
        .unwrap();
    let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
    let meta = preprocessing.program().metadata();
    let layout = Layout::new_with_configuration(
        meta.geometry.log_K_bytecode(),
        25,
        meta.lowest_address,
        meta.profile.configuration(),
    )
    .unwrap();
    let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
    let memory = MemoryLayout::new(&MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32 << 20,
        max_output_size: 80,
        stack_size: 32 << 20,
        heap_size: 1536 << 20,
        program_size: Some(0),
    });
    let mut advice_shape = Shape::new(0, 1, Vec::new());
    advice_shape
        .continuation_advice(AdviceRegion::new(&memory, 32 << 20).unwrap())
        .unwrap();
    let oracle_bytes = fits(&advice_shape).unwrap().bytes()
        + fits(&Shape::release_snapshot_slot(25).unwrap())
            .unwrap()
            .bytes()
            * SNAPSHOT_SLOTS as u64;

    let plan_case = |sl_exp: u8, ss_exp: u8, k_exp: u8, mul: u64, working: bool| {
        let exponents: Vec<u8> = FamilyEntry::exponent_slots(&meta.families)
            .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::StraddleLoad) => sl_exp,
                Some(FamilyKind::StraddleStore) => ss_exp,
                Some(FamilyKind::Keccak) if slot == 1 => k_exp,
                _ => 0,
            })
            .collect();
        let mut integer_counts = [0u64; 13];
        integer_counts[0] = mul;
        let families = FamilyDescriptor::new(&layout, 26, &meta.families, &exponents)
            .unwrap()
            .with_bigint_counts(
                &preprocessing,
                &BigintHeader {
                    counts: [0; 10],
                    integer_counts,
                },
                Some(Role::Middle),
            )
            .unwrap();
        let log_rows = families.placement().log_rows();
        let commit = CheckedCommitShape::trace(
            BitsGeometry { log_rows },
            ParameterSet::default(),
            TraceOpening::Committed {
                statics: meta.geometry,
            },
        )
        .unwrap()
        .with_hash_suite(HashSuite::Sha3_256);
        let mut artifacts = StreamArtifacts::default();
        let mut shape = Shape::new(26, 1_u32 << (log_rows - 26), Vec::new());
        shape
            .commit_shapes_with_artifacts(slice::from_ref(&commit), Some(&mut artifacts))
            .unwrap();
        if working {
            shape.external_oracles(oracle_bytes);
        }
        let cut_families = [&families];
        let capacity =
            ExpandCapacity::for_stream_descriptors(26, config.zicclsm(), 0, &cut_families);
        shape.outer(1 << (26 - 12)).unwrap();
        shape
            .declare_strict_release_stream(
                &cut_families,
                &bytecode,
                *preprocessing.program().binding_digest(),
                Some(preprocessing.key().unwrap().descriptor_digest()),
                HashSuite::Sha3_256,
                config,
                &mut artifacts,
            )
            .unwrap();
        shape.expand(capacity).unwrap();
        shape.memory_image(meta.geometry.log_image_words()).unwrap();
        fits(&shape)
    };

    // Review R2's 2^24 straddle load joined to M (641 MiB gather input) fits with retained codeword.
    let m1_sl24 = plan_case(25, 0, 0, 1, true).unwrap();
    assert!(trace_retains_codeword(&m1_sl24));
    assert!(m1_sl24.bytes() + oracle_bytes <= DEVICE_BYTES - ARENA_RESERVE_BYTES);
    // 2^25 straddle loads joined to M (1,281 MiB) and 2^23 M + 2^24 loads + 2^14 Keccak both fit.
    assert!(
        plan_case(26, 0, 0, 1, true).unwrap().bytes() + oracle_bytes
            <= DEVICE_BYTES - ARENA_RESERVE_BYTES
    );
    let m23_sl24 = plan_case(25, 0, 15, 1 << 23, true).unwrap();
    assert!(trace_retains_codeword(&m23_sl24));
    assert!(m23_sl24.bytes() + oracle_bytes <= DEVICE_BYTES - ARENA_RESERVE_BYTES);
    // 2^24 loads + 2^24 stores exceeds the working ceiling at admission, and fits on an integrated cut.
    assert!(matches!(
        plan_case(25, 25, 0, 1, true),
        Err(Refusal::Exceeds { .. })
    ));
    assert!(plan_case(25, 25, 0, 1, false).unwrap().bytes() < DEVICE_BYTES);

    // Joined compile_compact admits an image exceeding 256 MiB (16,777,216 fields)
    // and CycleGroupLayout::accepts_member enforces only the planned input_fields reservation.
    let (log_t, cycles, r_bit) = (4, 16, [F128::zero(); 6]);
    let sparse = SparseCycleColumn::new(log_t, vec![(3, value(77))]).unwrap();
    let chunk_records = (1usize << 20) * LANES;
    let buf = vec![0usize; chunk_records + 17];
    let regs: Vec<Option<CycleProjectionSpec<'_>>> = (0..17)
        .map(|i| {
            Some(CycleProjectionSpec {
                gathers: &[],
                alphas: &[],
                record_cycles: &buf[i..i + chunk_records],
            })
        })
        .collect();
    let empty_out = |scalars: &'static [usize]| CycleOutputSpec {
        pushed_reads: &[],
        weight_openings: &[],
        scalar_slots: scalars,
        coverage: &[],
        cached_coverage_cycles: None,
    };
    let member = NativeCyclesSpec {
        group_key: 7,
        first: empty_out(&[0]),
        joined: (1..17).map(|_| (0, empty_out(&[]))).collect(),
    };
    let unprojected = [(0usize, &sparse)];
    let program = HostedCyclesProgram::compile_compact(
        Builder::new(cycles, Vec::new(), 0),
        member,
        &r_bit,
        vec![(
            SourceId::Rs1Value,
            CycleColumnSpec::Native {
                cycles,
                kind: NativeKind::Word(0),
            },
        )],
        &[],
        (&regs, &unprojected),
        &[],
    )
    .unwrap();
    assert!(program.image.len() > (256 << 20) / size_of::<F128>());
    let mut shape = Shape::new(log_t as u32, 1, Vec::new());
    let exact = HostedCyclesCapacity {
        columns: 1,
        input_fields: program.image.len(),
        wire_fields: program.wire_fields(),
        resident_wire_fields: 0,
    };
    let short = HostedCyclesCapacity {
        input_fields: program.image.len() - 1,
        ..exact
    };
    assert!(
        CycleGroupLayout::declare(&mut shape, log_t, 0..=0, &[exact], 0)
            .unwrap()
            .accepts_member(0, &program)
    );
    assert!(
        !CycleGroupLayout::declare(&mut shape, log_t, 0..=0, &[short], 0)
            .unwrap()
            .accepts_member(0, &program)
    );
}
