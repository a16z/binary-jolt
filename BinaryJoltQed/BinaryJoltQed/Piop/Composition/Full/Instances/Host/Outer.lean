import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.IndexedOuter
import BinaryJoltQed.Piop.Hosted.Defs.Protocol
import BinaryJoltQed.Piop.Integer.Records.Defs.Protocol

/-!
# Spartan's outer stage as the library's outer batch

At `spartan.outer` the host layout draws the sparse prologue when the ledger has a BitZ front,
then the F2 point, then the hosted outer batch with the outer members (`outerWire`). Without a
front, products or outer members, this is the wire of the epoch-1 outer batch
`IndexedOuter.run`: the point $\tau$ of $6 + t$ coordinates, then the routed host with no
member. That script reads the sheet bundle, so the host step reads the sheets of the committed
oracles through `sheetMap` and keeps the committed oracles (`Integer.keepOracles`).

At every shape, including those with a front, products or outer members, the stage is the
library's scripts in Rust's order (`hostedOuterScripts`): the M front's sparse prologue draw
`Integer.Records.sparseDraw` when the ledger has a front, the point vector of $\tau$ and the
product points, drawn as one vector as Rust's phase draws them, then the host batch
`Hosted.hostProtocol` with the outer members. What stays an input there is what Rust reads
from the earlier stages and the committed oracles: the native part of the host at each instance,
the hosted members (the sparse members, the auxiliary member and one product member per product
family), and the host's input claims, read from the carried value, the prologue's draws and the
point.

## Main definitions

* `OuterFits`: the shapes at which the outer wire is the epoch-1 outer batch's.
* `indexedOuterScripts`: the scripts of `spartan.outer` at those shapes.
* `outerPrologue`: the sparse prologue draw when the ledger has a front, else no move.
* `hostedOuterScripts`: the scripts of `spartan.outer` at every shape.

## Main results

* `outerWire_eq_indexed`: at those shapes the outer wire is the epoch-1 outer batch's.
* `outerWire_eq_prologue`: the outer wire is the prologue's, then the point, then the host batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor Hosted
open Ledger.Full (FullShape)
open Spec.Full.Epoch1 (Shape)
open Ledger.Epoch1 (coordinates)
open Verifier.Transcript (F128)
open Schedule

/-- **The outer stage has no front, no product and no outer member.** Then the outer stage draws
only the point $\tau$ and runs the routed host with no member, as the epoch-1 outer batch.
`crates/binary-jolt-verifier/src/verifier/outer.rs:63-84` (`verify_batch`) -/
structure OuterFits (full : FullShape) (outer : OuterInputs) : Prop where
  /-- The ledger has no BitZ front, so no sparse prologue runs. -/
  front : full.front = none
  /-- No product draws its own point. -/
  products : full.base.products = []
  /-- The host batch has no member beside the native claim. -/
  members : outer.members = []

/-- **Without a front, product or member, the outer wire is the epoch-1 outer batch's**, at the
ledger's trace exponent. -/
theorem outerWire_eq_indexed {full : FullShape} {outer : OuterInputs}
    (fits : OuterFits full outer) :
    outerWire full outer = Composition.Epoch1.IndexedOuter.wire full.base.logT := by
  unfold outerWire
  rw [fits.front, fits.members, coordinates_f2Groups full.base fits.products]
  rfl

variable {I σ : Type}

/-- **The scripts of `spartan.outer` at a shape with no front, product or outer member.** The
step runs the epoch-1 outer batch `IndexedOuter.run` on the instance that `inst` reads, with its
sheet queries answered from the committed oracles (`sheetMap`), keeps the committed oracles and
folds the outer result into the carried value with `merge`. `off` says that the placement
reserves no integer pointer, and `logT` that the ledger has the shape's trace exponent.
`crates/binary-jolt-verifier/src/verifier/outer.rs:43` (`verify_outer_with_products`) -/
def indexedOuterScripts (s : Shape) (full : FullShape) {admitted : Verifier.Admitted}
    {O : OracleBundle} (view : Reduce.Cycles.TableView admitted O)
    (w : StageWires s) (fits : OuterFits full w.outer) (logT : full.base.logT = s.core.logT)
    (off : s.core.placement.integer = none) (inst : I → σ → Spec.Epoch1.Instance s.core)
    (merge : σ → HostOutput (outerShape s.core.logT) [] → σ) :
    SegmentScripts I (committedBundle s) σ (stageSegments full view w .spartanOuter) :=
  let script :
      SegmentScript I (committedBundle s) σ (Composition.Epoch1.IndexedOuter.spec s.core) :=
    { Out := HostOutput (outerShape s.core.logT) []
      uniform := Composition.Epoch1.IndexedOuter.specUniform s.core
      script := fun i x => Integer.keepOracles
        ((Composition.Epoch1.IndexedOuter.run off (inst i x)).mapBundle
          (c' := .base (committedBundle s)) (sheetMap s)) (OracleMap.id (committedBundle s))
      merge := merge }
  ((congrArg (SegmentScript I (committedBundle s) σ)
    ((outerWire_eq_indexed fits).trans (by rw [logT]))).mpr script, PUnit.unit)

/-- **The wire of the outer stage's sparse prologue**: the sparse draw of `count` coefficients
when the ledger has a front, no move otherwise. -/
abbrev prologueSpec : Bool → ℕ → OracleProtocolSpec
  | true, count => Integer.Records.sparseDrawProtocolSpec count
  | false, _ => OracleProtocolSpec.done

/-- **The output of the outer stage's sparse prologue**: the sparse draws with a front. -/
abbrev PrologueOutput : Bool → ℕ → Type
  | true, count => Integer.Records.SparseOutput Unit count
  | false, _ => Unit

/-- Uniform sampling of every challenge of the sparse prologue. -/
@[reducible] noncomputable instance prologueUniform :
    (front : Bool) → (count : ℕ) → Choreo.HasUniformChallenges (prologueSpec front count)
  | true, count => Integer.Records.sparsePrologueUniformChallenges count
  | false, _ => Choreo.HasUniformChallenges.done

/-- **The outer stage's sparse prologue**: with a front, the M front's sparse draw, one vector
of the sparse and auxiliary coefficients and no move at zero coefficients; without one, no move.
Rust also checks a grinding nonce before a draw with a positive loss, which is outside this
protocol.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:330-357` (`outer_stream`, the
calls of `SparsePrologue::verify` and `AuxDraw::new`) -/
def outerPrologue (B : OracleBundle) : (front : Bool) → (count : ℕ) →
    Choreo .oracle (.base B) B Unit Unit (PrologueOutput front count) (prologueSpec front count)
  | true, count => Integer.Records.sparseDraw Unit B count ()
  | false, _ => Choreo.done () (OracleMap.id (Choreo.OracleScope.base B).bundle)

/-- **The outer wire is the sparse prologue's, then the point, then the host batch.** -/
theorem outerWire_eq_prologue (full : FullShape) (outer : OuterInputs) :
    outerWire full outer = (prologueSpec full.front.isSome outer.sparseDraws).append fun _ =>
      OracleProtocolSpec.challenge (Fin (coordinates full.base.f2Groups) → F128)
        (hostProtocolSpec (outerShape full.base.logT) outer.members) := by
  unfold outerWire
  cases full.front.isSome <;> rfl

/-- **The scripts of `spartan.outer` at every shape.** The step runs the sparse prologue when
the ledger has a front (`outerPrologue`), draws the point vector of $\tau$ and the product points
as one vector, then runs the host batch `Hosted.hostProtocol` with the outer members, and folds
its output into the carried value with `merge`. It runs on the committed oracles `B` the stage
reads: `committedBundle s` before the front's payload, `PostFront (committedBundle s) s` after
it, where the auxiliary member reads the payload. The inputs are what the shape does not fix:

* `native`: the native part of the host at the instance and the carried value;
* `members`: the hosted members, in Rust's order: the sparse members, the auxiliary member,
  then one member per product family with records;
* `claims`: the host's input claims, read from the carried value, the prologue's draws and the
  point.

`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:322-364` (`outer_stream`),
`crates/binary-jolt-verifier/src/verifier/outer.rs:72-87` (`Outer::draw`: the outer and product
points in one phase, then the batch challenges) -/
def hostedOuterScripts (full : FullShape) {admitted : Verifier.Admitted} {O : OracleBundle}
    (view : Reduce.Cycles.TableView admitted O) {s : Shape} (w : StageWires s) {B : OracleBundle}
    (native : I → σ → NativePart B (outerShape full.base.logT))
    (members : HostedMembers B w.outer.members)
    (claims : I → σ → PrologueOutput full.front.isSome w.outer.sparseDraws →
      (Fin (coordinates full.base.f2Groups) → F128) →
      Fin ((outerShape full.base.logT).claimCount + w.outer.members.length) → F128)
    (merge : σ → HostOutput (outerShape full.base.logT) w.outer.members → σ) :
    SegmentScripts I B σ (stageSegments full view w .spartanOuter) :=
  let script : SegmentScript I B σ
      ((prologueSpec full.front.isSome w.outer.sparseDraws).append fun _ =>
        OracleProtocolSpec.challenge (Fin (coordinates full.base.f2Groups) → F128)
          (hostProtocolSpec (outerShape full.base.logT) w.outer.members)) :=
    { Out := HostOutput (outerShape full.base.logT) w.outer.members
      uniform := @Choreo.HasUniformChallenges.append _ _ (prologueUniform _ _) fun _ =>
        inferInstance
      script := fun i x =>
        (outerPrologue B full.front.isSome w.outer.sparseDraws).bind fun pro =>
          .challenge _ fun point => hostProtocol (native i x) members (claims i x pro point)
      merge := merge }
  ((congrArg (SegmentScript I B σ) (outerWire_eq_prologue full w.outer)).mpr
    script, PUnit.unit)

end BinaryJoltQed.Piop.Composition.Full
