#![expect(
    clippy::unwrap_used,
    reason = "the projection oracle constructs valid shapes"
)]

use super::{Declaration, KeccakPartition, KeccakPortShape, Rect};
use binary_jolt_arith::Layout;
use binary_jolt_verifier::stages::link::keccak_port::KeccakSegment;

fn rectangles(shape: &KeccakPortShape, next: &mut u64) -> Vec<Rect> {
    let mut rects = Vec::new();
    for segment in shape.segments() {
        for exponent in shape.segment_exponents(segment) {
            let rect = if segment == KeccakSegment::Flags {
                Rect {
                    row: 0,
                    column: 14 + shape.partition().index() * 2,
                    log_rows: exponent - 1,
                    log_columns: 1,
                }
            } else {
                let h = 1u64 << (exponent - 8);
                let row = next.next_multiple_of(h);
                *next = row + h;
                Rect {
                    row,
                    column: 0,
                    log_columns: 8,
                    log_rows: exponent - 8,
                }
            };
            rects.push(rect);
        }
    }
    rects
}

// keep: (e) Reject reordered bases, a truncated table and flags sharing the same bits.
#[test]
fn placement_requires_admitted_rectangles() {
    let layout = Layout::new(8, 20, 0x8000_0000).unwrap();
    let mut next = 1024;
    let shapes = KeccakPartition::ALL
        .map(|part| KeccakPortShape::with_records(part, 9 + part.index(), 26, &layout).unwrap());
    let rects = shapes.each_ref().map(|s| rectangles(s, &mut next));
    let lower = |spans: &[Vec<Rect>; 2], rows| {
        Declaration::lower(
            shapes.iter().zip(spans.iter().map(Vec::as_slice)),
            [9, 10],
            4096,
            rows,
        )
    };
    let admitted = lower(&rects, next).unwrap();
    let mut swapped = rects[0].clone();
    let base = |port| shapes[0].first_segment(KeccakSegment::Base(port)).unwrap();
    swapped.swap(base(0), base(1));
    assert!(!admitted.matches(0, &swapped));
    assert!(lower(&rects, next - 1).is_err());
    let mut collision = rects;
    let flag = shapes[1].first_segment(KeccakSegment::Flags).unwrap();
    collision[1][flag].column = 14;
    assert!(lower(&collision, next).is_err());
}
