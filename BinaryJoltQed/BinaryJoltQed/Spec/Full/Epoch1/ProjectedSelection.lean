import BinaryJoltQed.Spec.Full.Epoch1.ProjectedPlacement

/-!
# The projection of the full placement, from the placement search alone

`basePlacement_fullPlacement` takes an admitted instance. Its proof reads one fact from the
instance: today's placement search, at the header of some final PC, returns the shape's
placement. This module proves the same projection from that fact alone. A statement about a
shape without an instance can then use today's placement, given the search.

The M capacities of a header do not depend on its final PC (`integerReserved_eq_sum`). So any
PC works, and the instance's own PC is one.

## Main definitions

* `PlacementSelected`: today's search returns the shape's placement at some final PC.

## Main results

* `placementSelected_of_instance`: an admitted instance gives the search fact.
* `basePlacement_fullPlacement_of_selected`: the search fact gives the projection.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Bytecode Verifier

/-- **Today's placement search returns the shape's placement.** At the header of some final PC,
the search over chunk choices and M layouts gives `core.placement`.

This is the first clause of the placement admission of an instance. A shape alone does not carry
it: a shape names a placement, and only admission checks that the search chose it.
`crates/binary-jolt-arith/src/integer/placement.rs:130` (`RecordPlacement::place`) -/
def PlacementSelected (core : Spec.Epoch1.Shape) : Prop :=
  ∃ pc : UInt64,
    Spec.Epoch1.selectedPlacement (core.header pc) core.logKBytecode = some core.placement

/-- **An admitted instance gives the search fact**, at its own final PC. -/
theorem placementSelected_of_instance {core : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance core) :
    PlacementSelected core :=
  ⟨i.finalPc, i.placement.1⟩

/-- The M part of the search result, as `selected_of_instance` states it for an instance. -/
private theorem integer_of_selected {core : Spec.Epoch1.Shape} {pc : UInt64}
    (selected : Spec.Epoch1.selectedPlacement (core.header pc) core.logKBytecode =
      some core.placement) :
    match core.placement.integer with
    | none => Full.Epoch1.integerReserved core.records = 0
    | some layout => Full.Epoch1.integerReserved core.records ≠ 0 ∧
        SearchedIntegerLayout core.logT (core.header pc).integerCapacity layout := by
  unfold Spec.Epoch1.selectedPlacement at selected
  have searched := (selectPlacement_searched selected).2
  rw [← integerReserved_eq_sum core pc] at searched
  exact searched

/-- The projected M layout of the full placement is the searched M layout. -/
private theorem integer_basePlacement_of_selected {core : Spec.Epoch1.Shape} {pc : UInt64}
    (selected : Spec.Epoch1.selectedPlacement (core.header pc) core.logKBytecode =
      some core.placement) :
    (basePlacement (fullPlacement core)).integer = core.placement.integer := by
  have chosen := integer_of_selected selected
  cases hI : core.placement.integer with
  | none => simp [basePlacement, fullPlacement, fullInteger, hI]
  | some integer =>
    rw [hI] at chosen
    obtain ⟨nonzero, searched⟩ := chosen
    have nz : ((List.finRange 13).map fun opcode =>
        core.records.capacityOf (.m opcode)).sum ≠ 0 := nonzero
    simp only [basePlacement, fullPlacement, fullInteger, hI, Option.bind_some,
      Full.Epoch1.integerReservation, nz, ↓reduceIte]
    exact congrArg some (projectedLayout_eq (integerReserved_eq_sum core pc) searched)

/-- **The projection of the full placement is today's placement, given the search.** This is
`basePlacement_fullPlacement` with the search fact in place of an admitted instance.

Why `PlacementSelected`: the M layout of today's placement is the searched one. Without the
search, a shape may name an M layout that the projection does not rebuild.
`crates/binary-jolt-arith/src/integer/advice.rs:123` (`AdviceLayout::padded`),
`crates/binary-jolt-arith/src/integer/placement.rs:130` (`RecordPlacement::place`) -/
theorem basePlacement_fullPlacement_of_selected {core : Spec.Epoch1.Shape}
    (selected : PlacementSelected core) : basePlacement (fullPlacement core) = core.placement := by
  obtain ⟨pc, selected⟩ := selected
  have rects : ((fullPlacement core).rects ++ (fullPlacement core).integerRects).map baseRect =
      core.placement.rects := by
    have back : ∀ rect, baseRect (fullRect rect) = rect := fun _ => rfl
    simp only [fullPlacement, ← List.map_append, List.take_append_drop, List.map_map,
      Function.comp_def, back, List.map_id']
  have integer := integer_basePlacement_of_selected selected
  clear selected
  revert integer rects
  generalize hp : core.placement = p
  intro integer rects
  cases p
  simp only [basePlacement] at integer rects ⊢
  rw [integer, rects]
  simp [fullPlacement, hp]

end BinaryJoltQed.Spec.Full.Epoch1
