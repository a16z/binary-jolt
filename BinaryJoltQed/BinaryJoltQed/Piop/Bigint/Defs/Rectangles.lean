import BinaryJoltQed.Piop.Integer.Bridge.Defs.Pointer
import BinaryJoltQed.Piop.Integer.Records.Defs.Layout
import BinaryJoltQed.Spec.Full.Defs.Placement

/-!
# The rectangles of a packed record table

A packed record table gives each of $B$ record ranks a row of `width` cells. Rust cuts the table
into dyadic pieces. The cells split into aligned spans, one per set bit of `width`, widest first.
The ranks split the same way by the set bits of $B$. Each pair of a cell span and a rank span is
one piece, with the cell spans outside. The allocator's rectangles are paired with the pieces in
that order.

For an Xbigint call pointer, the ranks are the class capacity and the cells are the stored
indicators of one record.

Rust items and their Lean names:

* `RecordPiece`, `pieces`: `RecordPiece`, `recordPieces`.
* `RecordRects::new`, `Pointer::pointer_rects`: `recordRects`.

## Main definitions

* `RecordPiece`, `recordPieces`: the pieces of a packed record table, in Rust's order.
* `RecordPiece.Holds`: a piece holds a rank and a cell offset.
* `recordRects`: the record spans that `RecordRects::new` pairs with the allocator's rectangles.
-/

namespace BinaryJoltQed.Piop.Bigint

open Integer.Records (dyadicRanges)
open Integer.Bridge (RecordSpan)

/-- **One piece of a packed record table**: an aligned span of cells and an aligned span of
ranks.

How to read the fields: the piece holds the $2^{l}$ ranks from `first` and, for each, the
$2^{w}$ cells from `offset`, with $l$ = `logRecords` and $w$ = `logWidth`.
`crates/binary-jolt-arith/src/family/capacity/table.rs:17` (`RecordPiece`) -/
structure RecordPiece where
  /-- The first cell offset of the piece. -/
  offset : ℕ
  /-- The exponent of the number of cells per rank. -/
  logWidth : ℕ
  /-- The first rank of the piece. -/
  first : ℕ
  /-- The exponent of the number of ranks. -/
  logRecords : ℕ
  deriving DecidableEq, Repr

/-- **A piece holds a rank and a cell offset**: both lie in the piece's spans. -/
def RecordPiece.Holds (piece : RecordPiece) (rank offset : ℕ) : Prop :=
  piece.first ≤ rank ∧ rank < piece.first + 2 ^ piece.logRecords ∧
    piece.offset ≤ offset ∧ offset < piece.offset + 2 ^ piece.logWidth

/-- **The pieces of a table** of `ranks` records with `width` cells each, in Rust's order.

How to read it: for each aligned span of the cells, widest first, one piece per aligned span of
the ranks, widest first.
`crates/binary-jolt-arith/src/family/capacity/table.rs:156` (`pieces`),
`crates/binary-jolt-arith/src/family/capacity.rs:98` (`ranges`) -/
def recordPieces (width ranks : ℕ) : List RecordPiece :=
  (dyadicRanges width).flatMap fun cells =>
    (dyadicRanges ranks).map fun span => ⟨cells.1, cells.2, span.1, span.2⟩

/-- **A rectangle placed on a piece**: the record span with the piece's ranks and cells and the
rectangle's position in the committed table.
`crates/binary-jolt-arith/src/family/pointer/packed.rs:166` (`RecordRects::new`) -/
def RecordPiece.place (piece : RecordPiece) (rect : Full.Rect) : RecordSpan where
  first := piece.first
  logRecords := piece.logRecords
  offset := piece.offset
  logWidth := piece.logWidth
  row := rect.row
  column := rect.column
  logColumns := rect.logColumns

/-- **The record spans that `RecordRects::new` builds**: the allocator's rectangles, in order,
each placed on the next piece.

Why no checks: Rust rejects a rectangle list whose length is not the number of pieces. It also
rejects a rectangle whose size differs from its piece's. Those checks never change which piece a
rectangle holds. So an accepted table has exactly these spans.
`crates/binary-jolt-arith/src/family/pointer/packed.rs:166` (`RecordRects::new`),
`crates/binary-jolt-arith/src/family/pointer/packed.rs:68` (`Pointer::pointer_rects`) -/
def recordRects (rects : List Full.Rect) (ranks width : ℕ) : List RecordSpan :=
  List.zipWith RecordPiece.place (recordPieces width ranks) rects

end BinaryJoltQed.Piop.Bigint
