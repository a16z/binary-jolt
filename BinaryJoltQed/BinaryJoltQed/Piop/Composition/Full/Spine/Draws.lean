import BinaryJoltQed.Piop.Composition.Full.Spine.CarrylessSlots
import BinaryJoltQed.Piop.Composition.Full.Spine.JointTick
import BinaryJoltQed.Spec.Full.Defs.Header

/-!
# The host values exposed at each position

At each `HostPosition` the full host exposes the values it has drawn or received so far. Add-ons
read them there. This file gives one record per position. Each record holds the shared host
fields, then one optional component per binary product.

* `outer`: the point $\tau$ of `spartan.outer`, then one point per product.
* `beforeSlots`: the outer endpoint and lane values, then each product's outer report.
* `afterCycles`: the word-bit point $r_{\mathrm{bit}}$ and the cycle point $r_3$.
* `bytecode`: $r_{\mathrm{bit}}$, $r_3$, the write point $r_5$, then each product's record input.
* `reduce`: the cycle point $r_3$.
* `beforeOuter`: the output of the exponent and Keccak ticks, when Xkeccak or Xbigint is on.

A product's component is `none` when the shape has no capacity for its family.

## Main definitions

* `productLogRecords`: the record exponent of a product family.
* `OuterDraws`, `SlotsDraws`, `CycleDraws`, `BytecodeDraws`, `ReduceDraws`: the records.
* `HostDraws`: the record at each position.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Spec.Full.Epoch1 (Shape)
open Verifier.Transcript (F128)
open Integer.Bridge (wordBits)
open BinaryJoltQed.Piop.Binary (RecordInput)

/-- **The record exponent of a product family**: the bit width of its capacity minus one. It is
the number of rounds of the product's zero-check in `spartan.outer`.
`crates/binary-jolt-verifier/src/stages/hosted/gf.rs:18` (`rounds`) -/
abbrev productLogRecords (s : Shape) (kind : _root_.BinaryJoltQed.Full.FamilyKind) : ℕ :=
  _root_.BinaryJoltQed.Full.clog2 (_root_.BinaryJoltQed.Full.Epoch1.familyCapacity s.records kind)

/-- **The draws of `spartan.outer`**: the lane point $\tau$, then each product's point.

Why $6 + \log T$ coordinates: the lane has 64 rows, six row variables, then the cycle variables.
Rust draws the Xgf128 point before the carry-less point.
`crates/binary-jolt-verifier/src/stages/spartan/lane/verify.rs:71` (`draw_outer`) -/
structure OuterDraws (s : Shape) : Type where
  /-- The lane point $\tau$: six row coordinates, then the cycle coordinates. -/
  tau : Fin (6 + s.core.logT) → F128
  /-- The Xgf128 product's point, if the shape has Xgf128 records. -/
  gfTau : Option (Fin (productLogRecords s .gfMultiply) → F128)
  /-- The carry-less product's point, if the shape has carry-less records. -/
  carrylessTau : Option (Fin (productLogRecords s .carrylessMultiply) → F128)

/-- **The host values before `router.slots`**: the outer endpoint $\rho_1 \mathbin{+\!\!+} r_1$,
the lane values $a_z, b_z, c_z$, then each product's outer report.
`crates/binary-jolt-verifier/src/verifier/outer.rs:142` (`verify_batch`, the lane values),
`crates/binary-jolt-verifier/src/stages/hosted/gf.rs:12` (`ProductEndpoint`) -/
structure SlotsDraws (s : Shape) : Type where
  /-- The outer endpoint $\rho_1 \mathbin{+\!\!+} r_1$. -/
  point : Fin (6 + s.core.logT) → F128
  /-- The lane values $a_z, b_z, c_z$. -/
  laneValues : Fin 3 → F128
  /-- The Xgf128 product's outer report. -/
  gf : Option (OuterReport (productLogRecords s .gfMultiply))
  /-- The carry-less product's outer report. -/
  carryless : Option (OuterReport (productLogRecords s .carrylessMultiply))

/-- **The host values after `router.cycles`**: the word-bit point $r_{\mathrm{bit}}$, the first
six coordinates of the slot point, and the cycle point $r_3$.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:452` (`r_bit`, `r_3`) -/
structure CycleDraws (s : Shape) : Type where
  /-- The word-bit point $r_{\mathrm{bit}}$. -/
  bitPoint : Fin wordBits → F128
  /-- The cycle point $r_3$. -/
  cyclePoint : Fin s.core.logT → F128

/-- **The host values at `memory.bytecode`**: $r_{\mathrm{bit}}$, $r_3$, the write point $r_5$,
then each product's record input. A record input is the pushed weights, the count and the high
increment: five weights for the carry-less product, nine for Xgf128.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:87` (`from_upstream`) -/
structure BytecodeDraws (s : Shape) : Type where
  /-- The word-bit point $r_{\mathrm{bit}}$. -/
  bitPoint : Fin wordBits → F128
  /-- The cycle point $r_3$. -/
  cyclePoint : Fin s.core.logT → F128
  /-- The write point $r_5$. -/
  writePoint : Fin s.core.logT → F128
  /-- The Xgf128 product's record input. -/
  gf : Option (RecordInput 9)
  /-- The carry-less product's record input. -/
  carryless : Option (RecordInput 5)

/-- **The host values at `reduce.cycles`**: the cycle point $r_3$ of the cycle output.
`crates/binary-jolt-verifier/src/verifier/reduce.rs:29` (`verify_stream`) -/
structure ReduceDraws (s : Shape) : Type where
  /-- The cycle point $r_3$. -/
  cyclePoint : Fin s.core.logT → F128

/-- **The values that the full host exposes at each position.** Before `spartan.outer` it
exposes the output of the exponent and Keccak ticks when Xkeccak or Xbigint is on, and nothing
otherwise.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:71` (`read_body`) -/
def HostDraws (s : Shape) : HostPosition → Type
  | .beforeOuter => Gate (jointTickLive s) JointTickOutput
  | .outer => OuterDraws s
  | .beforeSlots => SlotsDraws s
  | .afterCycles => CycleDraws s
  | .bytecode => BytecodeDraws s
  | .reduce => ReduceDraws s

end BinaryJoltQed.Piop.Composition.Full.Spine
