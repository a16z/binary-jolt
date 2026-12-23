import BinaryJoltQed.Piop.Integer.Defs.Bigint.Layout

/-!
# The catalogue planner on M capacities is the M planner

Rust plans an M-only layout with the catalogue planner and zero Xbigint capacities. Lean has
two planners. The M planner is `Records.slotSpansWith` with `Records.optimalWidenMask`. The
catalogue planner is `classSpans`, `classPieces` and `classWidenMask`. This file proves that
the catalogue planner on M capacities gives the M planner's spans, pieces and widen mask. Each
M span and piece maps to the catalogue span and piece of its class.

## Main statements

* `classSpans_mCapacities`: the catalogue spans are the M spans.
* `classPieces_mCapacities`: the catalogue pieces are the M pieces.
* `classWidenMask_mCapacities`: the catalogue widen mask is the M widen mask.
* `classSlotCount_mCapacities`, `classBitCount_mCapacities`: the slot and bit counts agree.
-/

namespace BinaryJoltQed.Piop.Integer

open Records (MOpcode SlotSpan BitPiece slotSpansWith optimalWidenMask dyadicRanges
  dyadicExponents isPowerOfTwo setBits)

/-- **The catalogue capacities of M capacities**: each M class keeps its capacity, and each
Xbigint class has none.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:412` (`IntegerLayout::from_plan`) -/
def mCapacities (capacities : MOpcode → ℕ) : CatalogueClass → ℕ
  | .m op => capacities op
  | .bigint _ => 0

/-- **An M span as a catalogue span**: the same ranks and slots, in the opcode's class. -/
def Records.SlotSpan.toClassSpan (span : SlotSpan) : ClassSpan :=
  ⟨.m span.opcode, span.firstRank, span.logHeight, span.slotBase⟩

/-- **An M piece as a catalogue piece**: the same bits, in the catalogue span. -/
def Records.BitPiece.toClassPiece (piece : BitPiece) : ClassPiece :=
  ⟨piece.span.toClassSpan, piece.firstBit, piece.logWidth, piece.offset⟩

/-- Two opcodes with the same index are equal. -/
theorem MOpcode.index_val_eq_iff {a b : MOpcode} : a.index.val = b.index.val ↔ a = b := by
  refine ⟨fun h => ?_, fun h => h ▸ rfl⟩
  have inj : Function.Injective MOpcode.index := by
    intro x y
    rcases x with x | x <;> rcases y with y | y <;> cases x <;> cases y <;> decide
  exact inj (Fin.ext h)

/-- A count of zero has no dyadic ranges. -/
theorem dyadicRanges_zero : dyadicRanges 0 = [] := by
  simp [dyadicRanges, dyadicExponents, Nat.log2_zero]

/-- An M rank as a catalogue rank. -/
def mRank (rank : MOpcode × ℕ × ℕ) : CatalogueClass × ℕ × ℕ :=
  (.m rank.1, rank.2.1, rank.2.2)

/-- **The catalogue ranks of M capacities are the M ranks**, in the same order. -/
theorem classRanks_mCapacities (capacities : MOpcode → ℕ) :
    classRanks (mCapacities capacities) = (MOpcode.all.flatMap fun opcode =>
      (dyadicRanges (capacities opcode)).map fun (first, log) => (opcode, first, log)).map
        mRank := by
  simp only [classRanks, BitzVersion.catalogue, List.flatMap_append, List.flatMap_map,
    mCapacities, dyadicRanges_zero, List.map_nil, List.map_flatMap, List.map_map]
  have hnil : (bigintCatalogue.flatMap fun _ => ([] : List (CatalogueClass × ℕ × ℕ))) = [] := by
    simp
  rw [hnil, List.append_nil]
  refine List.flatMap_congr fun op _ => List.map_congr_left fun r _ => ?_
  obtain ⟨first, log⟩ := r
  rfl

/-- **Placed spans by position.** The span at position $i$ has the rank at position $i$, and
starts after the heights of the earlier ranks. -/
theorem placeSpans_getElem? : ∀ (base : ℕ) (ranks : List (CatalogueClass × ℕ × ℕ)) (i : ℕ),
    (placeSpans base ranks)[i]? = ranks[i]?.map fun rank =>
      ⟨rank.1, rank.2.1, rank.2.2, base + ((ranks.take i).map fun prior => 2 ^ prior.2.2).sum⟩
  | _, [], _ => rfl
  | base, (cls, first, log) :: rest, 0 => by simp [placeSpans]
  | base, (cls, first, log) :: rest, i + 1 => by
    simp only [placeSpans, List.getElem?_cons_succ, List.take_succ_cons, List.map_cons,
      List.sum_cons, placeSpans_getElem? (base + 2 ^ log) rest i, Nat.add_assoc]

/-- **Placed pieces by position.** The piece at position $i$ is the piece at position $i$, at
the offset after the areas of the earlier pieces. -/
theorem placePieces_getElem? : ∀ (offset : ℕ) (pieces : List ClassPiece) (i : ℕ),
    (placePieces offset pieces)[i]? = pieces[i]?.map fun piece =>
      { piece with
        offset := offset + ((pieces.take i).map fun prior => 2 ^ prior.logArea).sum }
  | _, [], _ => rfl
  | offset, piece :: rest, 0 => by simp [placePieces]
  | offset, piece :: rest, i + 1 => by
    simp only [placePieces, List.getElem?_cons_succ, List.take_succ_cons, List.map_cons,
      List.sum_cons, placePieces_getElem? (offset + 2 ^ piece.logArea) rest i, Nat.add_assoc]

/-- **The catalogue spans of M capacities are the M spans.** Both sort the ranks by decreasing
height, then class, then first rank, and place them from slot zero. An M class's number is its
opcode index.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:412` (`IntegerLayout::from_plan`) -/
theorem classSpans_mCapacities (capacities : MOpcode → ℕ) (widenMask : ℕ) :
    classSpans (mCapacities capacities) =
      (slotSpansWith capacities widenMask).spans.map SlotSpan.toClassSpan := by
  have hl : ∀ a ∈ (MOpcode.all.flatMap fun opcode =>
      (dyadicRanges (capacities opcode)).map fun (first, log) => (opcode, first, log)),
      ∀ b ∈ (MOpcode.all.flatMap fun opcode =>
      (dyadicRanges (capacities opcode)).map fun (first, log) => (opcode, first, log)),
      (fun (left right : MOpcode × ℕ × ℕ) =>
        decide (right.2.2 < left.2.2 ∨ right.2.2 = left.2.2 ∧
          (left.1.index < right.1.index ∨ left.1 = right.1 ∧ left.2.1 ≤ right.2.1))) a b =
      (fun (left right : CatalogueClass × ℕ × ℕ) =>
        decide (right.2.2 < left.2.2 ∨ right.2.2 = left.2.2 ∧
          (left.1.number < right.1.number ∨
            left.1.number = right.1.number ∧ left.2.1 ≤ right.2.1))) (mRank a) (mRank b) := by
    intro a _ b _
    simp only [mRank, CatalogueClass.number, Fin.lt_def, MOpcode.index_val_eq_iff]
  unfold classSpans
  rw [classRanks_mCapacities, ← List.map_mergeSort hl]
  simp only [slotSpansWith]
  refine List.ext_getElem? fun i => ?_
  rw [placeSpans_getElem?]
  simp only [List.getElem?_map, List.getElem?_zipIdx, Option.map_map]
  congr 1
  funext rank
  obtain ⟨op, first, log⟩ := rank
  simp only [Function.comp_apply, zero_add, ← List.map_take, List.map_map]
  rfl

/-- **The pieces of an M span are the M pieces.** An M class's width and widen bit are its
opcode's. -/
theorem ClassSpan.pieces_toClassSpan (widenMask : ℕ) (span : SlotSpan) :
    span.toClassSpan.pieces widenMask =
      (if isPowerOfTwo span.opcode.integerClass.logicalBits ||
          (widenMask &&& Records.widenBit span.opcode != 0) then
        [(⟨span, 0, Nat.clog 2 span.opcode.integerClass.logicalBits, 0⟩ : BitPiece)]
      else (dyadicRanges span.opcode.integerClass.logicalBits).map fun (first, log) =>
        (⟨span, first, log, 0⟩ : BitPiece)).map BitPiece.toClassPiece := by
  simp only [ClassSpan.pieces, SlotSpan.toClassSpan, CatalogueClass.logicalBits,
    CatalogueClass.widenBit, CatalogueClass.number, Records.widenBit]
  split_ifs with h
  · simp only [h, ↓reduceIte, List.map_cons, List.map_nil]
    rfl
  · simp only [h, Bool.false_eq_true, ↓reduceIte, List.map_map]
    refine List.map_congr_left fun r _ => ?_
    obtain ⟨first, log⟩ := r
    rfl

/-- **The catalogue pieces of M capacities are the M pieces.** Both sort the pieces by
decreasing area, then class, first rank and first bit, and place them from bit zero.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:412` (`IntegerLayout::from_plan`) -/
theorem classPieces_mCapacities (capacities : MOpcode → ℕ) (widenMask : ℕ) :
    classPieces (mCapacities capacities) widenMask =
      (slotSpansWith capacities widenMask).pieces.map BitPiece.toClassPiece := by
  have hl : ∀ a ∈ ((slotSpansWith capacities widenMask).spans.flatMap fun span =>
      if isPowerOfTwo span.opcode.integerClass.logicalBits ||
          (widenMask &&& Records.widenBit span.opcode != 0) then
        [(⟨span, 0, Nat.clog 2 span.opcode.integerClass.logicalBits, 0⟩ : BitPiece)]
      else (dyadicRanges span.opcode.integerClass.logicalBits).map fun (first, log) =>
        (⟨span, first, log, 0⟩ : BitPiece)),
      ∀ b ∈ ((slotSpansWith capacities widenMask).spans.flatMap fun span =>
      if isPowerOfTwo span.opcode.integerClass.logicalBits ||
          (widenMask &&& Records.widenBit span.opcode != 0) then
        [(⟨span, 0, Nat.clog 2 span.opcode.integerClass.logicalBits, 0⟩ : BitPiece)]
      else (dyadicRanges span.opcode.integerClass.logicalBits).map fun (first, log) =>
        (⟨span, first, log, 0⟩ : BitPiece)),
      (fun (left right : BitPiece) =>
        decide (right.logArea < left.logArea ∨ right.logArea = left.logArea ∧
          (left.span.opcode.index < right.span.opcode.index ∨
            left.span.opcode = right.span.opcode ∧ (left.span.firstRank < right.span.firstRank ∨
              left.span.firstRank = right.span.firstRank ∧ left.firstBit ≤ right.firstBit))))
        a b =
      (fun (left right : ClassPiece) =>
        decide (right.logArea < left.logArea ∨ right.logArea = left.logArea ∧
          (left.span.cls.number < right.span.cls.number ∨
            left.span.cls.number = right.span.cls.number ∧
              (left.span.firstRank < right.span.firstRank ∨
                left.span.firstRank = right.span.firstRank ∧ left.firstBit ≤ right.firstBit))))
        a.toClassPiece b.toClassPiece := by
    intro a _ b _
    simp only [BitPiece.toClassPiece, SlotSpan.toClassSpan, ClassPiece.logArea,
      BitPiece.logArea, CatalogueClass.number, Fin.lt_def, MOpcode.index_val_eq_iff]
  unfold classPieces
  rw [classSpans_mCapacities capacities widenMask, List.flatMap_map]
  simp only [ClassSpan.pieces_toClassSpan, ← List.map_flatMap]
  rw [← List.map_mergeSort hl]
  simp only [slotSpansWith]
  refine List.ext_getElem? fun i => ?_
  rw [placePieces_getElem?]
  simp only [List.getElem?_map, List.getElem?_zipIdx, Option.map_map]
  congr 1
  funext piece
  simp only [Function.comp_apply, zero_add, ← List.map_take, List.map_map]
  rfl

/-- The catalogue slot count of M capacities is the M slot count. -/
theorem classSlotCount_mCapacities (capacities : MOpcode → ℕ) (widenMask : ℕ) :
    classSlotCount (mCapacities capacities) = (slotSpansWith capacities widenMask).equations := by
  rw [classSlotCount, classSpans_mCapacities capacities widenMask, List.map_map]
  rfl

/-- The catalogue bit count of M capacities is the M bit count. -/
theorem classBitCount_mCapacities (capacities : MOpcode → ℕ) (widenMask : ℕ) :
    classBitCount (mCapacities capacities) widenMask =
      (slotSpansWith capacities widenMask).bits := by
  rw [classBitCount, classPieces_mCapacities, List.map_map]
  rfl

/-- Keeping no entry of a list gives the empty list. -/
theorem filterMap_const_none {α β : Type} (l : List α) :
    l.filterMap (fun _ => (none : Option β)) = [] := by
  simp

/-- **The catalogue widen mask of M capacities is the M widen mask.** The Xbigint classes add no
logical bits and offer no widening, and each M class's widen bit is its opcode's.
`crates/binary-jolt-arith/src/family/capacity/slots.rs:58` (`optimal_widen_mask`) -/
theorem classWidenMask_mCapacities (capacities : MOpcode → ℕ) :
    classWidenMask (mCapacities capacities) = optimalWidenMask capacities := by
  unfold classWidenMask optimalWidenMask
  simp only [BitzVersion.catalogue, List.map_append, List.sum_append, List.filterMap_append,
    List.map_map, List.filterMap_map, Function.comp_def, mCapacities, CatalogueClass.logicalBits,
    CatalogueClass.widenBit, CatalogueClass.number, Records.widenBit, Nat.mul_zero,
    List.map_const', List.sum_replicate_nat, Nat.add_zero, true_or,
    ↓reduceIte, filterMap_const_none, List.append_nil]

end BinaryJoltQed.Piop.Integer
