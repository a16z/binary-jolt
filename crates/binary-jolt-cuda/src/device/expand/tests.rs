#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use binary_jolt_arith::Bytecode;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};

use super::*;
use crate::device::{fits, ArenaPlan, ExpandRefusal, Shape, DEVICE_BYTES};

fn committed(log_t: u32, records: Option<u32>) -> Shape {
    let sheets = records.unwrap_or(1);
    let log_rows = log_t + sheets.ilog2();
    let commit = CheckedCommitShape::trace(
        BitsGeometry {
            log_rows: log_rows as usize,
        },
        ParameterSet::trace(1).unwrap(),
        TraceOpening::Public,
    )
    .unwrap();
    let mut shape = Shape::new(log_t, sheets, records.into_iter().map(|_| 22).collect());
    shape.commit(&commit).unwrap();
    shape
}

fn region(plan: &ArenaPlan, name: &str) -> u64 {
    plan.regions()
        .iter()
        .find(|(region, _)| region.name == name)
        .unwrap()
        .0
        .bytes
}

fn bare(log_t: u32) -> Shape {
    Shape::new(log_t, 1, Vec::new())
}

// keep: (e) a validated source must not authorize another program of the same length
#[test]
fn stream_rejects_foreign_bytecode_after_binding() {
    let layout = Layout::new(3, 3, 0).unwrap();
    let program = Arc::new(Bytecode::with_rows_for_test(Vec::new(), &layout));
    let origin = TraceOrigin::new(&layout, program.rows());
    let stream = StreamInputs::new(Arc::clone(&program), &origin);
    let other = Arc::new(Bytecode::with_rows_for_test(
        vec![BytecodeRow {
            exit: true,
            ..BytecodeRow::default()
        }],
        &layout,
    ));
    assert!(matches!(
        stream.bind_source(&layout, &other),
        Err(GpuError::Op(OpError::ForeignTable))
    ));
    let equivalent = Arc::new((*program).clone());
    assert_eq!(stream.bind_source(&layout, &equivalent).unwrap(), origin);
    assert_eq!(stream.bind_source(&layout, &program).unwrap(), origin);
    assert!(matches!(
        stream.bind_source(&layout, &other),
        Err(GpuError::Op(OpError::ForeignTable))
    ));
    assert_eq!(stream.origin(&layout, program.rows()).unwrap(), origin);
}

// keep: (e) ExpandedTrace is not Clone so no handle can outlive the session lock
#[test]
fn expanded_trace_handles_cannot_be_cloned() {
    trait NotClone {
        const IS_CLONE: bool = false;
    }
    impl<T: ?Sized> NotClone for T {}
    struct Wrapper<T>(T);
    impl<T: Clone> Wrapper<T> {
        const IS_CLONE: bool = true;
    }
    const {
        assert!(!Wrapper::<ExpandedTrace>::IS_CLONE);
        assert!(Wrapper::<u8>::IS_CLONE);
    }
}

// keep: (a) at log T 26 the declared expansion replaces its estimate and the RV64I and mask-63 plans fit the device
#[test]
fn declared_expansion_fits_at_log_t_26() {
    let log_t = 26;
    for (name, records, zicclsm, words) in [("rv64i", None, false, 6), ("mask63", Some(2), true, 8)]
    {
        let mut shape = committed(log_t, records);
        let estimated = fits(&shape).unwrap();
        assert_eq!(region(&estimated, "trace.expand"), 68 << log_t, "{name}");
        shape
            .expand(ExpandCapacity::for_trace(log_t, zicclsm, 1 << 16))
            .unwrap();
        let plan = fits(&shape).unwrap();
        let layout = shape.expand_layout().unwrap();
        assert_eq!(region(&plan, "trace.expand"), 0, "{name}");
        assert_eq!(
            layout.resident_bytes(),
            (words * 8 + 4) << log_t,
            "{name}: resident words and index"
        );
        assert!(plan.bytes() <= DEVICE_BYTES, "{name}: {}", plan.bytes());
        assert!(
            layout.upload_bytes() <= plan.upload_bytes(),
            "{name}: exec_program upload fits pinned slot"
        );
        let mut large_prog = committed(log_t, records);
        large_prog
            .expand(ExpandCapacity::for_trace(log_t, zicclsm, 1 << 19))
            .unwrap();
        let large_plan = fits(&large_prog).unwrap();
        assert_eq!(
            large_plan.bytes(),
            plan.bytes(),
            "{name}: transient exec_program must not raise peak arena bytes"
        );
    }
}

// keep: (e) a shape declares expansion once, and a failed declaration withdraws its tables
#[test]
fn expansion_declares_once_and_failures_withdraw() {
    let capacity = ExpandCapacity::for_trace(12, false, 64);
    let mut shape = bare(12);
    shape.expand(capacity).unwrap();
    let declared = fits(&shape).unwrap();
    assert_eq!(shape.expand(capacity), Err(ExpandRefusal::Declared));
    assert_eq!(fits(&shape).unwrap().tables, declared.tables);

    let mut shape = bare(12);
    let huge = ExpandCapacity {
        bytecode_rows: usize::MAX / 4,
        ..capacity
    };
    assert!(matches!(shape.expand(huge), Err(ExpandRefusal::Plan(_))));
    assert!(shape.expand_layout().is_none());
    assert_eq!(
        fits(&shape).unwrap().tables,
        fits(&bare(12)).unwrap().tables
    );
    shape.expand(capacity).unwrap();
    assert_eq!(fits(&shape).unwrap().tables, declared.tables);
    assert_eq!(
        shape.expand_bytes(),
        Some(shape.expand_layout().unwrap().bytes())
    );
}
