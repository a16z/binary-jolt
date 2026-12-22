import BinaryJoltQed.Spec.Full.Epoch1.BaseAdmission

/-!
# Proposed laws for the epoch-1 mirrors

`Full.Epoch1.Mirrors` holds the allocator, the integer placement and the planner as free
functions. Header admission of today's instance therefore keeps two premises about them: the
mirrors choose the full placement, and the planner returns a plan. This module states the laws
that would discharge those premises. It adds no field to `Full.Epoch1.Mirrors`.

## Main definitions

* `PlacementMirrorLaw`: on today's instance, the empty placement and the integer placement give
  the full placement.
* `PlannerPresenceLaw`: on today's instance with an M record, the planner returns a plan.

## Main results

* `present_of_plannerPresenceLaw`: the planner law discharges the `present` premise of
  `shapeOf_headerAdmitted_of_instance`.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Bytecode

/-- **On today's instance, the placement mirrors give the full placement.** Today's instance has
no retained family, so Rust starts from the empty placement. It then places the M segments when
the configuration has M or Xbigint.

Read `PlacementMirrorLaw mirrors`. For each admitted instance, `placeEmpty` returns some base. The
integer step over that base returns `fullPlacement core`.

The law discharges `placementChosen` of `shapeOf_headerAdmitted_of_instance`, together with two
facts of today's instance that are not proved here. The default native layout exists, and no
retained family is present.

`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::with_retained_layout`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::place` -/
def PlacementMirrorLaw (mirrors : Full.Epoch1.Mirrors) : Prop :=
  ∀ core : Spec.Epoch1.Shape, Spec.Epoch1.Instance core →
    ∃ base, mirrors.placeEmpty core.configuration core.logT core.logKRam.toNat
        core.logKBytecode = some base ∧
      (if core.configuration.m || core.configuration.xbigint then
        mirrors.placeIntegers core.configuration core.logT core.logKRam.toNat core.logKBytecode
          core.records.reserved base
      else some base) = some (fullPlacement core)

/-- **On today's instance with an M record, the planner returns a plan.** Rust's planner returns
a plan or an error when some class is present. The law says that it does not fail on a header
that today's verifier admits.

Read `PlannerPresenceLaw mirrors`. For each admitted instance with a positive reserved count, the
planner mirror returns `some (some plan)`.

`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:363` (`plan_present_with`) -/
def PlannerPresenceLaw (mirrors : Full.Epoch1.Mirrors) : Prop :=
  ∀ core : Spec.Epoch1.Shape, Spec.Epoch1.Instance core →
    Full.Epoch1.integerReserved core.records.reserved +
        Full.Epoch1.bigintReserved core.records.reserved ≠ 0 →
      ∃ plan, mirrors.plan core.configuration core.logT core.records.reserved = some (some plan)

/-- **The planner law discharges the presence premise.** With no reserved record there is no
plan, which is a success. Otherwise the law gives a plan.

Read `present_of_plannerPresenceLaw law i`. -/
theorem present_of_plannerPresenceLaw {mirrors : Full.Epoch1.Mirrors} {core : Spec.Epoch1.Shape}
    (law : PlannerPresenceLaw mirrors) (i : Spec.Epoch1.Instance core) :
    (jointPlanOf mirrors core.configuration core.logT core.records.reserved
      (fullPlacement core)).isSome = true := by
  unfold jointPlanOf
  split
  · rfl
  · rename_i reserved
    obtain ⟨plan, chosen⟩ := law core i reserved
    rw [chosen]
    rfl

end BinaryJoltQed.Spec.Full.Epoch1
