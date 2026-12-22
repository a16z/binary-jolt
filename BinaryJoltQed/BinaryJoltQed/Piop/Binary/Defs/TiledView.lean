import BinaryJoltQed.Piop.Binary.Defs.PlacedView
import BinaryJoltQed.Piop.Binary.Proofs.ClassTiles
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank

/-!
# The view of a placed binary family with its class tiles

`BinaryView.onPlacement` takes the kind, the record dimension and the committed word from the
pointer. It keeps the base view's live count and classes, so it needs the premise that the live
records fit the record cube. This file also takes the live count and the classes from the
public statement: they are those of the family's class tiles (`Full.Epoch1.binaryCensus`). The
bound then holds by `CommittedPointer.live_le_ofPlacement`, so the view needs no premise.

The trace sources and the cycle of each record stay the base view's. They are trace tables and
committed pointers, which the statement does not fix.

## Main definitions

* `PlacedBinaryFamily`: what locates a binary family's committed records: the placement, the
  statement's record entries and the committed cells.
* `PlacedBinaryFamily.pointer`, `PlacedBinaryFamily.census`: its committed pointer and its
  class census.
* `BinaryView.onPlacedFamily`: the view of the family, with the class tiles of the statement.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open Interactive Verifier.Transcript
open Records.PublicTiles (Census)

/-- **A binary family on its placement**: the data that locates its committed records. The
family is Xgf128 when `gf` is set, else Zbc.

How to read the fields: `layout` is the descriptor's digit layout and `cell` the committed bit
of each cell. `placement`, `logKRam`, `logKBytecode` and `entries` locate the family's
rectangles, as in `CommittedPointer.ofPlacement`. The entries are the statement's record
entries, which also give the class counts.

Why the two proof fields: `valid` is the header reader's check on the entries. `present` says
the placement holds the family. Admission places every binary family with a positive capacity.
`crates/binary-jolt-arith/src/family/capacity/entries.rs:211` (`RecordEntries::new`),
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:617` (`RetainedShape::place`)
-/
structure PlacedBinaryFamily (O : OracleBundle) (logT : ℕ) (gf : Bool) where
  /-- The descriptor's digit layout. -/
  layout : DigitLayout logT
  /-- The admitted placement. -/
  placement : Full.Placement
  /-- The RAM exponent. -/
  logKRam : ℕ
  /-- The bytecode exponent. -/
  logKBytecode : ℕ
  /-- The statement's record entries. -/
  entries : Full.Epoch1.RecordEntries
  /-- The entries pass the header reader's checks. -/
  valid : entries.valid = true
  /-- The placement holds the family. -/
  present : (Full.Epoch1.binaryRectsOf placement logT logKRam logKBytecode entries gf).isSome
  /-- The committed bit of each cell, by column and row. -/
  cell : O.Data → ℕ × ℕ → Bool

namespace PlacedBinaryFamily

variable {O : OracleBundle} {logT : ℕ} {gf : Bool} (family : PlacedBinaryFamily O logT gf)

/-- **The committed pointer of the family**: its family, rectangles and auxiliary width are the
placement's. -/
def pointer : CommittedPointer O logT :=
  CommittedPointer.ofPlacement family.layout family.placement family.logKRam family.logKBytecode
    family.entries gf family.present family.cell

/-- **The class census of the family**: its class counts from the statement's record entries.
-/
def census : Census (Fin 3) :=
  Full.Epoch1.binaryCensus family.entries gf

/-- **The live records fit the record cube of the family's capacity.** -/
theorem live_le : family.census.live ≤ 2 ^ Full.clog2 family.pointer.family.capacity :=
  CommittedPointer.live_le_ofPlacement family.layout family.placement family.logKRam
    family.logKBytecode family.entries gf family.present family.cell family.valid

end PlacedBinaryFamily

namespace BinaryView

variable {O : OracleBundle} {gf : Bool}

/-- **The view of a placed binary family, with the class tiles of the statement.**

* The kind is the family's kind.
* The record dimension is $\lceil \log_2 B \rceil$ for the family capacity $B$.
* The live count and the class of each record are those of the class census.
* The committed word of each record is the placed word of the word group.

How to read it: `base` gives only the trace exponent, the trace sources and the cycle of each
record. It needs no premise: the live records fit the record cube by
`PlacedBinaryFamily.live_le`.
`crates/binary-jolt-verifier/src/stages/hosted/gf.rs:18` (`rounds`),
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:77` (`RegisteredProduct::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/gf.rs:107` (`register_with`) -/
def onPlacedFamily (base : BinaryView O) (family : PlacedBinaryFamily O base.logT gf) :
    BinaryView O where
  kind := BinaryKind.ofGf family.pointer.family.gf
  logT := base.logT
  logRecords := Full.clog2 family.pointer.family.capacity
  live := family.census.live
  live_le := family.live_le
  classOf record := (family.census.unrank record).map Prod.fst
  classOf_isSome record := by
    simpa only [Option.isSome_map] using family.census.unrank_isSome_iff record
  source := base.source
  pointer := base.pointer
  committed := family.pointer.placedWord

end BinaryView

end BinaryJoltQed.Piop.Binary
