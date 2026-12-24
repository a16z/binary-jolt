import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Layout
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.OuterMembers
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.PinnedFront

/-!
# The segment inputs of a shape, with the front and outer inputs built from it

The layout reads the BitZ front's and the outer batch's dimensions from `StageWires`. Rust
computes both from the shape: the front from the pinned arithmetic
(`PinnedArithmetic::from_layout`, `crates/binary-jolt-verifier/src/bitz/prepared.rs:63-72`) and
the outer members from the degree lists of the sparse geometry and the product records
(`outer_plan`, `crates/binary-jolt-verifier/src/verifier/outer.rs:180-206`). This file builds
them the same way (`pinnedInputs`, `OuterInputs.ofShape`), so that their agreement with the
ledger follows from `pinnedInputs_agrees` and `OuterInputs.ofShape_agrees`.

What stays an input: the integer layout and the parts of the front that the shape does not
list (`ShapeWireInputs`, see `Instances/Host/PinnedFront.lean`), the prologue's coefficient
count and each outer member's output count and deferral flag, and the other segment inputs
(`SegmentWires`).

## Main definitions

* `ShapeWireInputs`: the segment inputs of a shape, with the inputs of the front and the outer
  batch that the shape does not list.
* `ShapeWireInputs.wires`: the stage wires, with the front and outer inputs from the shape.
* `ShapeWireInputs.FrontFacts`: the facts about the integer layout that the front's agreement
  reads.

## Main results

* `ShapeWireInputs.front_agrees`, `ShapeWireInputs.outer_agrees`: the built front and outer
  inputs agree with the shape.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Epoch1 (coordinates)
open Ledger.Full (FullShape)
open Spec.Full.Epoch1 (Shape)
open Integer (IntegerSystem ExponentSchedule LeafSources SamplerWork)

/-- **The segment inputs of a shape, with the inputs of the front and the outer batch that the
shape does not list**: the integer layout `system` that `from_layout` reads, the sampler's work
meter, the shared ticks, the leaf sources and the split count of the front
(`pinnedInputs`), and the prologue's coefficient count and each outer member's output count and
deferral flag (`OuterInputs.ofShape`). -/
structure ShapeWireInputs (s : Shape) extends SegmentWires s where
  /-- The admitted integer layout, as an integer system.
  `crates/binary-jolt-verifier/src/bitz/prepared.rs::placed_layout` -/
  system : IntegerSystem
  /-- The sampler's work meter. -/
  work : SamplerWork
  /-- The protocol of each shared tick of the forest and the Keccak GKR. -/
  shared : ℕ → ℕ → OracleProtocolSpec
  /-- The leaf sources of the exponent forest. -/
  sources : LeafSources
  /-- The split values that the prover sends when the plan has no forest. -/
  splits : ℕ
  /-- The coefficients of the front's sparse prologue. -/
  sparseDraws : ℕ
  /-- The output count of the outer member at each position. -/
  outputs : ℕ → ℕ
  /-- The deferral flag of the outer member at each position. -/
  defers : ℕ → Bool

namespace ShapeWireInputs

variable {s : Shape} (w : ShapeWireInputs s) (full : FullShape)

/-- **The front's inputs at the shape**: those of `from_layout` at the layout and the plan of the
shape's front (`pinnedInputs`). Without a front the front's wire is empty and reads nothing, and
when `from_layout` rejects Rust rejects the proof; the inputs are then the layout's with the
fixed prime at rank 0 and no schedule, which no statement reads.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109-149` (`read_body`) -/
def front : FrontInputs :=
  (pinnedInputs full w.system w.work w.shared w.sources w.splits).getD
    ⟨w.shared, fixedSource 0, w.system, w.sources, w.splits, none⟩

/-- **The stage wires at the shape**: the segment inputs, with the front's inputs from the pinned
arithmetic (`front`) and the outer inputs from the ledger's outer members
(`OuterInputs.ofShape`). -/
def wires : StageWires s :=
  { w.toSegmentWires with
    front := w.front full
    outer := OuterInputs.ofShape full w.sparseDraws w.outputs w.defers }

/-- **The facts about the integer layout that the front's agreement reads.** Unproved: the
layout is computed upstream of `from_layout`
(`crates/binary-jolt-verifier/src/bitz/prepared.rs::placed_layout`), which the library does not
model.
* `accepts`: `from_layout` accepts, the layout having the plan's bit and slot exponents
  (`crates/binary-jolt-verifier/src/bitz/prepared.rs:66-67`).
* `mEquations`, `bigintEquations`: the layout has the ledger's equation slots, the M layout's
  without Xbigint and the Xbigint version's with it.
* `priced`: each shared tick of the plan's forest and the Keccak GKR is exactly priced by its
  rows; the shape does not list the shared ticks. -/
structure FrontFacts : Prop where
  /-- `from_layout` accepts at the plan of the shape's front. -/
  accepts : ∀ front, full.front = some front →
    w.system.logBits = front.plan.logBits ∧ w.system.logRecords = front.plan.logSlots
  /-- The layout has the M layout's equation slots without Xbigint. -/
  mEquations : ∀ front, full.xbigint = false → full.front = some front →
    w.system.equationCount = front.equations
  /-- The layout has the Xbigint version's equation slots with Xbigint. -/
  bigintEquations : ∀ arithmetic, full.xbigint = true → full.arithmetic = some arithmetic →
    w.system.equationCount = arithmetic.equations
  /-- The shared ticks are exactly priced. -/
  priced : ∀ front, full.front = some front → ∀ schedule,
    front.plan.toExponentSchedule = some schedule → ∀ shape, full.keccak = some shape →
      SharedTickPriced schedule shape w.shared

variable {w full}

/-- **The front's inputs built from the shape agree with it** (`pinnedInputs_agrees`). Without a
front the agreement says nothing; with one, `from_layout` accepts (`FrontFacts.accepts`). -/
theorem front_agrees (facts : w.FrontFacts full) : (w.wires full).front.Agrees full := by
  change (w.front full).Agrees full
  unfold front
  cases pinned : pinnedInputs full w.system w.work w.shared w.sources w.splits with
  | some inputs =>
    exact pinnedInputs_agrees full w.system w.work w.shared w.sources w.splits facts.mEquations
      facts.bigintEquations facts.priced inputs pinned
  | none =>
    cases front_eq : full.front with
    | some front =>
      have accepted := facts.accepts front front_eq
      simp only [pinnedInputs, front_eq, Option.bind_some, PinnedArithmetic.fromLayout,
        accepted, and_self, dite_true, Option.map_some, reduceCtorEq] at pinned
    | none =>
      refine ⟨fun _ _ some_eq => absurd (front_eq.symm.trans some_eq) (by simp), ?_⟩
      intro arithmetic xbigint arithmetic_eq
      have some_eq : full.front = some arithmetic.front := by
        rw [FullShape.front, xbigint, arithmetic_eq]
        rfl
      exact absurd (front_eq.symm.trans some_eq) (by simp)

/-- **The outer inputs built from the shape agree with it** when the prologue draws nothing
exactly when its nonce row has no coordinate (`OuterInputs.ofShape_agrees`). -/
theorem outer_agrees
    (prologue : ∀ front, full.front = some front →
      (w.sparseDraws = 0 ↔ coordinates front.prologueGroups = 0)) :
    (w.wires full).outer.Agrees full :=
  OuterInputs.ofShape_agrees full w.sparseDraws w.outputs w.defers prologue

end ShapeWireInputs

end BinaryJoltQed.Piop.Composition.Full
