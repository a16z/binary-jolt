import BinaryJoltQed.Piop.Composition.Full.Spine.EndCounts

/-!
# The host records after `router.cycles` and at `reduce.cycles`, with the add-on values

`CycleDraws` and `ReduceDraws` hold the shared host values only: $r_{\mathrm{bit}}$ and $r_3$
after the cycles, and $r_3$ at `reduce.cycles`. The add-ons also leave values at these two
positions (`AfterCycles.lean`). This file writes out the two records with those values as
fields, so `HostDraws` can take them by replacing its two cases.

* After `router.cycles`: the shared values, then the Xgf128 product's values, then the
  carry-less product's values.
* At `reduce.cycles`: the cycle point, then the endpoints of Xgf128, the carry-less product,
  Xkeccak and Xbigint.

Each add-on field is `none` when the shape has no records of that family.

## Main definitions

* `AddonCycleDraws`: `CycleDraws` with the two products' cycle values.
* `AddonReduceDraws`: `ReduceDraws` with the four add-ons' endpoints.
* `AddonReduceDraws.WellFormed`: every present endpoint has the counts of the shape.
* `AddonHostDraws`: `HostDraws` with the two records replaced.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Spec.Full.Epoch1 (Shape)

/-- **The host values after `router.cycles`, with the products' values**: $r_{\mathrm{bit}}$
and $r_3$, then each product's pushed weights, reads and count.

Why Xgf128 comes first: the other host records list it first too (`OuterDraws`, `SlotsDraws`).
`crates/binary-jolt-verifier/src/verifier/lanes.rs:452` (`r_bit`, `r_3`),
`crates/binary-jolt-verifier/src/verifier/lanes.rs:286` (`cycle_batch`, the products) -/
structure AddonCycleDraws (s : Shape) : Type extends CycleDraws s where
  /-- The Xgf128 product's values, if the shape has Xgf128 records. -/
  gf : Option GfCycleOutput
  /-- The carry-less product's values, if the shape has carry-less records. -/
  carryless : Option CarrylessCycleOutput

/-- **The host values at `reduce.cycles`, with the add-ons' endpoints**: the cycle point $r_3$,
then the endpoints of Xgf128, the carry-less product, Xkeccak and Xbigint.

Why this order: Rust's bytecode host lists the Keccak members, the integer member, the binary
members and the Xbigint members. The products come first here only to match the earlier
records. The order of fields does not change any claim.
`crates/binary-jolt-verifier/src/verifier/reduce.rs:29` (`verify_stream`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:224` (`verify`, `BytecodeHosts`) -/
structure AddonReduceDraws (s : Shape) : Type extends ReduceDraws s where
  /-- The Xgf128 product's endpoint, if the shape has Xgf128 records. -/
  gf : Option (ProductReduceEnd (productLogRecords s .gfMultiply))
  /-- The carry-less product's endpoint, if the shape has carry-less records. -/
  carryless : Option (ProductReduceEnd (productLogRecords s .carrylessMultiply))
  /-- Xkeccak's endpoints, if the shape has Keccak records. -/
  keccak : Option KeccakReduceEnd
  /-- Xbigint's endpoints, if the shape has Xbigint records. -/
  bigint : Option BigintReduceEnd

/-- **Every present endpoint has the counts of the shape.**

How to read the argument: `mirrors` gives the Xbigint call pointer, which the shape does not
record. -/
def AddonReduceDraws.WellFormed (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors) {s : Shape}
    (d : AddonReduceDraws s) : Prop :=
  (∀ e ∈ d.gf, e.WellFormed s .gf128) ∧ (∀ e ∈ d.carryless, e.WellFormed s .carryless) ∧
    (∀ e ∈ d.keccak, e.WellFormed s) ∧ (∀ e ∈ d.bigint, e.WellFormed mirrors s)

/-- **The values that the full host exposes at each position, with the add-on values** after
`router.cycles` and at `reduce.cycles`. It agrees with `HostDraws` at the other four
positions. -/
def AddonHostDraws (s : Shape) : HostPosition → Type
  | .beforeOuter => HostDraws s .beforeOuter
  | .outer => HostDraws s .outer
  | .beforeSlots => HostDraws s .beforeSlots
  | .afterCycles => AddonCycleDraws s
  | .bytecode => HostDraws s .bytecode
  | .reduce => AddonReduceDraws s

end BinaryJoltQed.Piop.Composition.Full.Spine
