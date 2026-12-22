import BinaryJoltQed.Spec.Full.Epoch1.BaseAdmission
import BinaryJoltQed.Spec.Full.Epoch1.Shape

/-!
# The pointer chunk check of the joint plan

The verifier compares the pointer chunk count of the joint plan with the digit count of the M
pointer of the placement. A mismatch rejects the proof.

Rust runs this check only when the placement has an M pointer. On the M route, a plan without an
M pointer is rejected before the check. On the Xbigint route, every call to the check is guarded
by the M pointer, and the plan route does not call it.

When the placement has an M pointer, the verifier rebinds the plan to that pointer first. The
rebound plan counts the digits of that pointer, so the check holds by computation.

## Main definitions

* `pointerChunksMatch`: Rust's comparison.
* `Shape.PointerChunksChecked`: the comparison holds wherever Rust runs it.

## Main results

* `pointerChunksMatch_of_jointPlanOf`: the rebound plan passes the comparison.
* `shapeOf_pointerChunksChecked`: today's shape passes the check.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Bytecode

/-- **Rust's pointer chunk comparison.** The pointer chunk count of the plan equals the digit count
of the M pointer of the placement. Both sides are `none` when there is no M pointer.

Read `pointerChunksMatch placement plan`.

`crates/binary-jolt-verifier/src/bitz/prepared.rs:203` (`ArithmeticShape::check_pointer_chunks`) -/
def pointerChunksMatch (placement : _root_.BinaryJoltQed.Full.Placement)
    (plan : _root_.BinaryJoltQed.Full.JointPlan) : Bool :=
  plan.pointerChunks == placement.integerPointer.map List.length

/-- **The pointer chunk check holds wherever Rust runs it.** For the plan of the shape, when the
placement has an M pointer, the comparison holds.

Read `s.PointerChunksChecked`. The premise on the M pointer is where Rust runs the check. Without
an M pointer, the M route rejects any plan before the check. The Xbigint route guards each call
by the M pointer.

`crates/binary-jolt-verifier/src/bitz/prepared.rs:176` (`ArithmeticShape::new`),
`crates/binary-jolt-verifier/src/bitz/prepared.rs:368` (`PreparedInteger::prepare`),
`crates/binary-jolt-verifier/src/statement/bigint.rs:186` (`FamilyDescriptor::bigint_shape`),
`crates/binary-jolt-verifier/src/statement/bigint.rs:644` (`CheckedInputs::prepare_bigint_shape`) -/
def Shape.PointerChunksChecked (s : Shape) : Prop :=
  ∀ plan ∈ s.plan, s.placement.integerPointer.isSome →
    pointerChunksMatch s.placement plan = true

/-- **The rebound plan passes the pointer chunk check.** The verifier rebinds a selected plan to
the M pointer of the placement. The rebound plan counts the digits of that pointer.

Read `pointerChunksMatch_of_jointPlanOf pointer mem`. `pointer` names the M pointer of the
placement. `mem` says `plan` is the plan that `jointPlanOf` selects.

`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:183` (`BitzPlan::with_admitted_pointer`) -/
theorem pointerChunksMatch_of_jointPlanOf {mirrors : Full.Epoch1.Mirrors} {cfg : Configuration}
    {logT : ℕ} {entries : Full.Epoch1.RecordEntries}
    {placement : _root_.BinaryJoltQed.Full.Placement} {widths : List ℕ}
    {plan : _root_.BinaryJoltQed.Full.JointPlan}
    (pointer : placement.integerPointer = some widths)
    (mem : plan ∈ (jointPlanOf mirrors cfg logT entries placement).getD none) :
    pointerChunksMatch placement plan = true := by
  unfold jointPlanOf at mem
  split at mem
  · simp at mem
  · split at mem
    · simp [pointer] at mem
      subst mem
      simp [pointerChunksMatch, rebindPlan, pointer]
    · simp at mem

/-- **Today's shape passes the pointer chunk check.** Its plan is the selected plan rebound to the
M pointer of its placement. No law on the mirrors is needed.

Read `shapeOf_pointerChunksChecked mirrors core`. `core` is the base shape. -/
theorem shapeOf_pointerChunksChecked (mirrors : Full.Epoch1.Mirrors) (core : Spec.Epoch1.Shape) :
    (shapeOf core (fullPlacement core) (fullPlan mirrors core)).PointerChunksChecked := by
  unfold Shape.PointerChunksChecked
  have planEq : (shapeOf core (fullPlacement core) (fullPlan mirrors core)).plan =
      fullPlan mirrors core := rfl
  have placementEq : (shapeOf core (fullPlacement core) (fullPlan mirrors core)).placement =
      fullPlacement core := rfl
  rw [planEq, placementEq]
  intro plan mem present
  rw [fullPlan] at mem
  obtain ⟨widths, pointer⟩ := Option.isSome_iff_exists.mp present
  exact pointerChunksMatch_of_jointPlanOf pointer mem

end BinaryJoltQed.Spec.Full.Epoch1
