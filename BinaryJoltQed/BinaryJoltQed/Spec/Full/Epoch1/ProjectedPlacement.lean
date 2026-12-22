import BinaryJoltQed.Spec.Full.Epoch1.PlacementAdmitted

/-!
# The projection of the full placement gives back today's placement

`basePlacement` projects a full placement to today's placement. It rebuilds the M layout from the
reservation and keeps the physical ranks, padded or not, as Rust's `AdviceLayout::padded` does.
This module proves that the projection of `fullPlacement core` is today's placement, for every
admitted instance, including one whose M ranks are padded.

## Main results

* `adviceLayout_inWord`: today's advice layout rebuilt from its own advice choice is unchanged.
* `reservation_ranks`: the full reservation has today's physical ranks.
* `projectedLayout_eq`: the projected M layout is the searched one.
* `basePlacement_fullPlacement`: the projection of the full placement is today's placement.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Bytecode Verifier

/-- The advice choice of today's layout is stable: `m && (m && i && c) && c = m && i && c`. -/
private theorem and_idem (m i c : Bool) : (m && (m && i && c) && c) = (m && i && c) := by
  cases m <;> cases i <;> cases c <;> rfl

/-- **Today's advice layout rebuilt from its own advice choice is unchanged.** The layout
interleaves the two halves only if the advice choice allows it. Passing the result back as the
advice choice decides the same way.

Read `adviceLayout_inWord capacities interleave chunks chunks'`. The pointer chunk count may
change. -/
theorem adviceLayout_inWord (capacities : Fin mClassCount → ℕ) (interleave : Bool)
    (chunks chunks' : ℕ) :
    Spec.adviceLayout capacities (Spec.adviceLayout capacities interleave chunks).inWord chunks' =
      Spec.adviceLayout capacities interleave chunks' := by
  simp only [Spec.adviceLayout, and_idem]

/-- **The full reservation has today's physical ranks.** Today's ranks are the reserved records
or their power-of-two padding. The reservation pads exactly when today's ranks differ from the
reserved records.

Read `reservation_ranks total shape`. `reserved` is the reserved record count, and `total` says
it is the sum of the capacities.

`crates/binary-jolt-arith/src/integer/advice.rs:123` (`AdviceLayout::padded`) -/
theorem reservation_ranks {capacities : Fin mClassCount → ℕ} {inWord : Bool} {ranks reserved : ℕ}
    (total : reserved = ∑ i, capacities i)
    (shape : ranks = reserved ∨ ranks = 2 ^ Nat.clog 2 reserved) :
    ({ capacities := capacities
       inWord := inWord
       padded := decide (ranks ≠ reserved) } : _root_.BinaryJoltQed.Full.IntegerReservation).ranks =
      ranks := by
  have sum : ({ capacities := capacities
                inWord := inWord
                padded := decide (ranks ≠ reserved) } :
      _root_.BinaryJoltQed.Full.IntegerReservation).total = reserved :=
    total ▸ (Fin.sum_univ_def capacities).symm
  unfold _root_.BinaryJoltQed.Full.IntegerReservation.ranks
  rw [sum, Full.clog2_eq_clog]
  by_cases same : ranks = reserved
  · rw [ite_eq_right_of_eq_false _ _ (eq_false (by simpa using same))]
    exact same.symm
  · rw [ite_eq_left_of_eq_true _ _ (eq_true (by simpa using same))]
    rcases shape with h | h
    · exact absurd h same
    · exact h.symm

/-- A layout with its own ranks is unchanged. -/
private theorem with_ranks {layout : Spec.IntegerPlacement} {ranks : ℕ}
    (h : ranks = layout.ranks) : { layout with ranks := ranks } = layout := by
  subst h
  rfl

/-- **The projected M layout is the searched one.** The projection rebuilds today's advice
layout from the reservation's capacities and advice choice, with the pointer's chunk count and
the reservation's ranks.

Read `projectedLayout_eq total searched`. `searched` says the layout came from today's search.

`crates/binary-jolt-arith/src/integer/placement.rs:169` (`RecordPlacement::place`) -/
theorem projectedLayout_eq {logT reserved : ℕ} {capacities : Fin mClassCount → ℕ}
    {layout : Spec.IntegerPlacement} (total : reserved = ∑ i, capacities i)
    (searched : SearchedIntegerLayout logT capacities layout) :
    { Spec.adviceLayout capacities layout.inWord
        (Protocol.Layout.balancedWidths logT layout.pointerChunks).length with
      ranks := ({ capacities := capacities
                  inWord := layout.inWord
                  padded := decide (layout.ranks ≠ reserved) } :
        _root_.BinaryJoltQed.Full.IntegerReservation).ranks } = layout := by
  obtain ⟨interleave, chunks, _, shape⟩ := searched
  have ranks : layout.ranks = reserved ∨ layout.ranks = 2 ^ Nat.clog 2 reserved := by
    rcases shape with rfl | rfl
    · exact Or.inl total.symm
    · exact Or.inr (by rw [total]; rfl)
  have length : (Protocol.Layout.balancedWidths logT layout.pointerChunks).length =
      layout.pointerChunks := by
    simp [Protocol.Layout.balancedWidths]
  rw [reservation_ranks total ranks, length]
  rcases shape with rfl | rfl
  · rw [adviceLayout_inWord]
    exact with_ranks rfl
  · dsimp only
    rw [adviceLayout_inWord]
    rfl

/-- The projected M layout of the full placement is today's M layout. -/
private theorem integer_basePlacement {core : Spec.Epoch1.Shape}
    (i : Spec.Epoch1.Instance core) :
    (basePlacement (fullPlacement core)).integer = core.placement.integer := by
  have selected := (selected_of_instance i).2
  cases hI : core.placement.integer with
  | none => simp [basePlacement, fullPlacement, fullInteger, hI]
  | some integer =>
    rw [hI] at selected
    obtain ⟨nonzero, searched⟩ := selected
    have nz : ((List.finRange 13).map fun opcode =>
        core.records.capacityOf (.m opcode)).sum ≠ 0 := nonzero
    simp only [basePlacement, fullPlacement, fullInteger, hI, Option.bind_some,
      Full.Epoch1.integerReservation, nz, ↓reduceIte]
    exact congrArg some (projectedLayout_eq (integerReserved_eq_sum core i.finalPc) searched)

/-- **The projection of the full placement is today's placement.** The chunk counts, sheets and
rectangles are today's by construction. The M layout is today's, including padded ranks.

Read `basePlacement_fullPlacement i`. It holds for every admitted instance. A statement about
`(shapeOf core (fullPlacement core) plan).core` may therefore use today's placement.

`crates/binary-jolt-arith/src/integer/advice.rs:123` (`AdviceLayout::padded`),
`crates/binary-jolt-arith/src/integer/placement.rs:169` (`RecordPlacement::place`) -/
theorem basePlacement_fullPlacement {core : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance core) :
    basePlacement (fullPlacement core) = core.placement := by
  have rects : ((fullPlacement core).rects ++ (fullPlacement core).integerRects).map baseRect =
      core.placement.rects := by
    have back : ∀ rect, baseRect (fullRect rect) = rect := fun _ => rfl
    simp only [fullPlacement, ← List.map_append, List.take_append_drop, List.map_map,
      Function.comp_def, back, List.map_id']
  have integer := integer_basePlacement i
  revert integer rects
  generalize hp : core.placement = p
  intro integer rects
  cases p
  simp only [basePlacement] at integer rects ⊢
  rw [integer, rects]
  simp [fullPlacement, hp]

end BinaryJoltQed.Spec.Full.Epoch1
