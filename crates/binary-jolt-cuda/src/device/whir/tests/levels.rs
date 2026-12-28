//! Kept-level WHIR arena planning and device opening tests.

use std::sync::Arc;

use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_pcs::levels::JoinedLevels;
use binary_jolt_pcs::ntt::Encoder;
use binary_jolt_pcs::query::LevelZeroQueryCapacity;
use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
use binary_jolt_verifier::whir::code::{Domain, DomainTable};
use binary_jolt_verifier::whir::join::JoinContext;
use binary_jolt_verifier::whir::join_schedule::Selection;
use binary_jolt_verifier::whir::params::{Level, ParameterSet, Schedule, TraceOpening};

use super::super::levels::{encode_launches, EncodeAt, KeptLevels};
use super::super::{ArenaLaunch, WhirArena};
use crate::device::plan::WhirReadbackOracle;
use crate::device::whir::layout::OracleLayout;
use crate::device::{fits, ArenaPlan, Refusal, Shape};

// keep: (a) the one-sheet trace arenas of log T 18 to 26 keep every later WHIR level in the fold part
#[test]
fn trace_arenas_keep_later_levels() {
    for log_t in [18, 20, 22, 24, 25, 26] {
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: log_t as usize,
            },
            ParameterSet::trace(1).unwrap(),
            TraceOpening::Public,
        )
        .unwrap();
        let mut shape = Shape::new(log_t, 1, Vec::new());
        shape.commit(&commit).unwrap();
        let plan = fits(&shape).unwrap();
        let arena = WhirArena::new(&plan, &commit).unwrap();
        let schedule = commit.plan().schedule();
        assert!(schedule.levels().len() > 1, "{log_t}");
        assert!(KeptLevels::plan(&arena, schedule).is_some(), "{log_t}");
    }
}

// keep: (b) a T26 selected join keeps the large first level and exports at its entrance
#[test]
fn trace_arena_keeps_selected_join_prefix() {
    let geometry = BitsGeometry { log_rows: 26 };
    let parameters = ParameterSet::trace(1).unwrap();
    let statics = StaticGeometry::new(2, 18).unwrap();
    let selection = Selection::new(geometry, statics, parameters).unwrap();
    let join = match selection {
        Selection::Join(join) => Some(join),
        Selection::TwoRecursions => None,
    }
    .unwrap();
    let commit =
        CheckedCommitShape::trace(geometry, parameters, TraceOpening::Committed { statics })
            .unwrap();
    let mut shape = Shape::new(geometry.log_rows as u32, 1, Vec::new());
    shape.commit(&commit).unwrap();
    let plan = fits(&shape).unwrap();
    let arena = WhirArena::new(&plan, &commit).unwrap();
    let export_level = join.trace_count - 1;
    let kept =
        KeptLevels::plan_prefix(&arena, &join.trace, export_level, join.query_count).unwrap();
    assert_eq!(export_level, 1);
    assert!(kept.keeps(0));
    assert!(!kept.keeps(export_level));
    let entrance = &join.trace.levels()[export_level];
    assert_eq!(32 << entrance.c, 4 << 20);
    let table = DomainTable::for_domain(Domain::Clear, entrance.c, entrance.d).unwrap();
    let encoder = Encoder::new(&table, entrance.c, entrance.d, 1 << entrance.k).unwrap();
    let layout = OracleLayout::from_encoder(&encoder).unwrap();
    assert_eq!(
        layout.opening_forward_passes().collect::<Vec<_>>(),
        [(16, 9), (7, 8)]
    );
    // Verify L0 fuses `(8, 8, 6)` and L1 keeps SM120-safe `(9, 8)` + `MerkleBottom`.
    let l0_launches = arena.encoding().unwrap();
    let l0_ntt: Vec<(u32, u32, bool)> = l0_launches
        .iter()
        .filter_map(|launch| match *launch {
            ArenaLaunch::Transform { high, count, .. } => Some((high, count, false)),
            ArenaLaunch::TransformMerkle { high, count, .. } => Some((high, count, true)),
            _ => None,
        })
        .collect();
    assert_eq!(l0_ntt, [(21, 8, false), (13, 8, false), (5, 6, true)]);
    assert!(!l0_launches
        .iter()
        .any(|launch| matches!(launch, ArenaLaunch::MerkleBottom { .. })));
    let l1_at = EncodeAt {
        message: 0,
        codeword: 0,
        tree: 0,
        bases: 0,
        leaf_words: 64,
    };
    let l1_launches = encode_launches(&layout, &l1_at, layout.opening_forward_passes()).unwrap();
    let l1_ntt: Vec<(u32, u32, bool)> = l1_launches
        .iter()
        .filter_map(|launch| match *launch {
            ArenaLaunch::Transform { high, count, .. } => Some((high, count, false)),
            ArenaLaunch::TransformMerkle { high, count, .. } => Some((high, count, true)),
            _ => None,
        })
        .collect();
    assert_eq!(l1_ntt, [(16, 9, false), (7, 8, false)]);
    assert_eq!(
        l1_launches
            .iter()
            .filter(|launch| matches!(launch, ArenaLaunch::MerkleBottom { .. }))
            .count(),
        1
    );
}

fn check_replies(
    plan: &ArenaPlan,
    arena: &WhirArena,
    levels: &[Level],
    entrance: Option<usize>,
    tail: &[Level],
) {
    let mut reserved = 0;
    for (index, level) in levels.iter().chain(tail).enumerate() {
        let capacity = match entrance.filter(|_| index + 1 == levels.len()) {
            Some(queries) => LevelZeroQueryCapacity::selected(level, queries).unwrap(),
            None => LevelZeroQueryCapacity::new(level).unwrap(),
        };
        reserved += capacity.output_bytes().unwrap();
        assert!(arena.open_indices.bytes >= capacity.index_bytes().unwrap());
        assert!(arena.open_digests.bytes >= capacity.siblings() as u64 * 32);
        assert!(arena.groups.bytes >= (capacity.queries() * level.leaf_bytes) as u64);
    }
    let slot = arena.readback_oracle.unwrap();
    assert!(matches!(
        slot,
        WhirReadbackOracle::Trace | WhirReadbackOracle::Static
    ));
    assert!(plan.whir_readback_range(slot).len() as u64 >= reserved);
}

fn check_placement(
    geometry: BitsGeometry,
    statics: StaticGeometry,
    parameters: ParameterSet,
) -> Result<u64, Refusal> {
    let commit =
        CheckedCommitShape::trace(geometry, parameters, TraceOpening::Committed { statics })
            .unwrap();
    let mut shape = Shape::new(geometry.log_rows as u32, 1, Vec::new());
    shape.commit(&commit)?;
    let plan = fits(&shape)?;
    let arena = WhirArena::new(&plan, &commit).unwrap();
    let other = &arena.static_layout.as_ref().unwrap().arena;
    assert!(plan
        .whir_openings
        .iter()
        .any(|p| Arc::ptr_eq(p, &arena.opening)));
    let schedule = Schedule::static_opening(statics).unwrap();
    match Selection::new(geometry, statics, parameters).unwrap() {
        Selection::TwoRecursions => {
            let trace = commit.plan().schedule();
            let _ = KeptLevels::plan(&arena, trace).unwrap();
            let _ = KeptLevels::plan(other, &schedule).unwrap();
            check_replies(&plan, &arena, trace.levels(), None, &[]);
            check_replies(&plan, other, schedule.levels(), None, &[]);
        }
        Selection::Join(join) => {
            let trace = &join.trace.levels()[..join.trace_count];
            let prefix = &schedule.levels()[..join.static_count];
            let request = JoinedLevels::new_resident(
                &join.trace,
                join.trace_count - 1,
                join.query_count,
                prefix.last().unwrap(),
                &join.tail,
            )
            .unwrap()
            .unwrap();
            let _ = KeptLevels::plan_join(&arena, &request).unwrap();
            let _ =
                KeptLevels::plan_prefix(other, &schedule, join.static_count - 1, join.query_count)
                    .unwrap();
            check_replies(
                &plan,
                &arena,
                trace,
                Some(join.query_count),
                join.tail.levels(),
            );
            check_replies(&plan, other, prefix, Some(join.query_count), &[]);
            let first = &join.tail.levels()[0];
            let oracle = (16_u64 << (first.d + first.k)) + ((2_u64 << first.d) - 1) * 32;
            assert!(arena.banks.fold.bytes >= oracle + (32 << (join.m + 1)));
        }
    }
    Ok(arena.banks.fold.bytes)
}

// keep: (b) the set-4 tail needs over 256 MiB for both the forced T20 join and the selected T21 join.
#[test]
fn selected_t20_join_reserves_tail_and_entrances() {
    let parameters = ParameterSet::default();
    let static_geometry = StaticGeometry::new(1, 24).unwrap();
    let t20 = BitsGeometry { log_rows: 20 };
    assert_eq!(
        Selection::new(t20, static_geometry, parameters).unwrap(),
        Selection::TwoRecursions
    );
    let forced = Selection::force_join(t20, static_geometry, parameters)
        .unwrap()
        .unwrap();
    let t21 = BitsGeometry { log_rows: 21 };
    let (selection, _, _, tail) = Selection::committed_with_source(JoinContext {
        geometry: t21,
        static_geometry,
        parameters,
    })
    .unwrap();
    let Selection::Join(join) = selection else {
        unreachable!("T21 selects a join")
    };
    let first = &join.tail.levels()[0];
    assert_eq!(
        (tail.unwrap().id(), join.m, first.k, first.d),
        (4, 19, 5, 19)
    );
    assert_eq!(forced.tail, join.tail);
    for geometry in [t20, t21] {
        assert!(check_placement(geometry, static_geometry, parameters).unwrap() > 256 << 20);
    }
}

// keep: (c) each admitted production selection fits its chain and all outstanding replies.
#[test]
fn admitted_trace_static_pairs_keep_the_selected_chain() {
    for log_rows in 7..=26 {
        for static_log in 2..=25 {
            let geometry = BitsGeometry { log_rows };
            let statics = StaticGeometry::new(1, static_log + 1).unwrap();
            let placed = check_placement(geometry, statics, ParameterSet::default());
            assert!(
                matches!(placed, Ok(_) | Err(Refusal::Exceeds { .. })),
                "trace {log_rows}, static {static_log}: {placed:?}"
            );
        }
    }
}

#[cfg(feature = "cuda")]
mod device {
    use binary_jolt_verifier::hash_suite::HashSuite;
    use binary_jolt_verifier::transcript::{recorded_fixture, PreparedTranscript};

    use super::super::super::levels::KeptLevels;
    use super::super::super::{commit, ArenaStream, WhirArena, WhirStream};
    use super::super::commit_shape;
    use super::super::device::Case;
    use crate::device::{Device, DeviceTelemetry, Shape};

    // keep: (a) on a device, openings that keep levels 1.. in the fold part match the CPU prover byte for byte under both hash suites, including a four-level schedule whose last level has 16-lane leaves
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_kept_levels_open_like_cpu_large() {
        for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
            for (log_t, sheets, log_rows, levels) in [
                (14, 4, 16, 2),
                (17, 4, 19, 3),
                (20, 4, 22, 3),
                (22, 4, 24, 4),
            ] {
                let commit_shape = commit_shape(log_rows, suite);
                let mut shape = Shape::new(log_t, sheets, Vec::new());
                shape.commit(&commit_shape).unwrap();
                let device = Device::new(0, &shape).unwrap();
                let ctx = device.begin().unwrap();
                let arena = WhirArena::new(device.plan(), &commit_shape).unwrap();
                let schedule = commit_shape.plan().schedule();
                assert_eq!(schedule.levels().len(), levels, "{log_rows}");
                assert!(KeptLevels::plan(&arena, schedule).is_some(), "{log_rows}");
                let case = Case::with_suite(log_rows, suite);
                let rows = ArenaStream(ctx.clone());
                rows.upload(arena.rows.offset, case.rows.as_flattened())
                    .unwrap();
                for scheduled in [false, true] {
                    let mut transcript = recorded_fixture(b"folded-whir");
                    let resident = ctx.resident_rows(case.rows.len());
                    let (commitment, oracle) =
                        commit(&ctx, resident, commit_shape.clone(), &mut transcript).unwrap();
                    if scheduled {
                        let before = DeviceTelemetry::now();
                        case.check(&commitment, oracle, transcript.integer_prover_transcript());
                        let delta = DeviceTelemetry::now().since(before);
                        assert_eq!(delta.whir_query_waits, 1);
                        assert!(delta.whir_scalar_windows > 0);
                    } else {
                        case.check(&commitment, oracle, &mut transcript);
                    }
                }
            }
        }
    }
}
