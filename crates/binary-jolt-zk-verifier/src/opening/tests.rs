use super::{Coordinates, Padding, Unit, BITS, BRIDGE_CELLS};

// keep: (c) the S3 padding-run fixture: an unfilled half of main and one
// spare bit of the last shape cell.
#[test]
fn padding_covers_the_unfilled_cells_and_the_spare_shape_bits() {
    let (main, shape_cells) = (1 << 17, 3);
    let at = Coordinates {
        main,
        clear: 1 << 16,
        shape_bits: shape_cells * BITS - 1,
        pads: main + shape_cells,
        private: 0,
        prefix: main + shape_cells + BRIDGE_CELLS,
    };
    let runs = at.padding();
    let expected = [
        Padding {
            unit: Unit::Cell,
            start: 1 << 16,
            len: 1 << 16,
        },
        Padding {
            unit: Unit::Bit,
            start: (main + shape_cells) * BITS - 1,
            len: 1,
        },
    ];
    assert_eq!(runs, expected);
    assert_eq!(runs.iter().map(Padding::draws).collect::<Vec<_>>(), [16, 0]);
}
