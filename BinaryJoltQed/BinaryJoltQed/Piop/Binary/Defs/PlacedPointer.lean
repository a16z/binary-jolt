import BinaryJoltQed.Piop.Binary.Defs.CommittedPointer

/-!
# The committed pointer of a placed binary family

A `CommittedPointer` takes its family, auxiliary width and rectangles as free fields. Other
modules build it by hand, so its fields stay as they are. This file builds it from a
placement instead. The family and its rectangles are those that `Full.Epoch1.binaryRectsOf`
returns, and the auxiliary width is the placement's (`Full.Epoch1.binaryAux`).

The constructor only looks the family up. It does not check that the placement is admitted
(`Full.Epoch1.PlacementAdmitted`). So it does not show that the rectangles have the segment
sizes or that the digit columns fit the auxiliary width. Admission is a separate check.

## Main definitions

* `CommittedPointer.ofPlacement`: the committed pointer of the family `gf` of a placement.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open Interactive Verifier.Transcript

namespace CommittedPointer

variable {O : OracleBundle}

/-- **The committed pointer of the binary family `gf` on a placement.** Its family and
rectangles are those the placement gives for `gf`. Its auxiliary width is the placement's
pointer width.

How to read the arguments: `layout` is the descriptor's digit layout and `cell` the committed
bit of each cell. `placement`, `logT`, `logKRam`, `logKBytecode` and `entries` locate the
family's rectangles.

Why the premise: `hPresent` says the placement holds the family. Admission places every
present binary family, and `binaryRectsOf` is `none` only for an absent family or an
incomplete run of rectangles.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:617` (`RetainedShape::place`),
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:424`
(`BinaryRecordShape::group_widths`) -/
def ofPlacement {logT : ℕ} (layout : DigitLayout logT) (placement : Full.Placement)
    (logKRam logKBytecode : ℕ) (entries : Full.Epoch1.RecordEntries) (gf : Bool)
    (hPresent : (Full.Epoch1.binaryRectsOf placement logT logKRam logKBytecode entries gf).isSome)
    (cell : O.Data → ℕ × ℕ → Bool) : CommittedPointer O logT where
  layout := layout
  family := ((Full.Epoch1.binaryRectsOf placement logT logKRam logKBytecode entries gf).get
    hPresent).1
  aux := Full.Epoch1.binaryAux placement logT
  rects := ((Full.Epoch1.binaryRectsOf placement logT logKRam logKBytecode entries gf).get
    hPresent).2
  cell := cell

end CommittedPointer

end BinaryJoltQed.Piop.Binary
