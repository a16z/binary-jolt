import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.JointClaims

/-!
# The order of the M leaf classes: the M-only layout and Rust's joint layout differ

The joint front states its M leaf claims on the M-only layout of a plan (`planMLayout`, no class
widened): `planReadMPiece k` takes class `k` of that layout's class list. Rust has no M-only
layout. It compiles the M rectangles in place on the joint layout, whose widen mask may widen an
M class, and assigns the M classes in order of first use over the joint rectangles
(`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs:16-64`, `original_sizes`). Rust
sorts the bit pieces by decreasing area
(`crates/binary-jolt-arith/src/family/capacity/slots.rs:191-198`, `SlotSpans::with_widen_mask`),
so a widened class has one wide piece at the front where the M-only layout has a wide piece and a
narrow one, and the narrow piece can fall after another class's piece.
The two class lists then differ.

This file models Rust's M class list on the joint layout (`jointMClasses`) and gives a plan where
the two lists differ at index 4: one `DIVU` record and two `MULW` records, with the widen mask
that Rust chooses by default (`divuMulw_classWidenMask`). Rust accepts that plan: its rectangles
are the pieces of the default mask
(`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:497-499`, `spans_for_layout`). At that
plan `planReadMPiece 4` is a claim about the `rs1` word of `MULW`, while Rust binds the fifth
split value to the zero-divisor flag of `DIVU`. With the M-only layout built from the joint widen
mask the lists agree on this plan (`divuMulw_widenedClasses`).

## Main definitions

* `jointMClasses`: the M classes Rust compiles on a plan's joint layout, in Rust's order.
* `divuMulwCapacities`: one `DIVU` record and two `MULW` records.

## Main statements

* `divuMulw_planAdmitted`: Rust's default widen mask of that plan is admitted.
* `divuMulw_classWidenMask`: that mask widens `DIVU`.
* `planReadMSources_classes_ne_jointMClasses`: the M-only class list and Rust's joint list have
  the same length and differ at index 4.
-/

namespace BinaryJoltQed.Piop.Integer

open Records (MOpcode RecordWord RecordFlag)

/-- **The M classes Rust compiles on a plan's joint layout**, in Rust's order. Rust visits the
rectangles of the joint layout in bit order, skips the rectangles of a span whose first rank is
not zero and those of Xbigint classes, reads the sources of the rectangle's columns in view
order, and gives each new (opcode, source) pair the next index. The Xbigint classes follow the M
classes. The reads of each column are those of `LeafSources.classes`.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs:27-64` (`original_sizes`),
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:515-546` (`check_rectangles`: the joint
rectangles are the pieces of the plan's widen mask) -/
def jointMClasses (capacities : CatalogueClass → ℕ) (widenMask : ℕ) : List PieceClass :=
  (((classPieces capacities widenMask).filter fun piece => piece.span.firstRank == 0).flatMap
    fun piece => match piece.span.cls with
      | .m opcode => ((((recordReads opcode).drop piece.firstBit).take
          (2 ^ piece.logWidth)).flatten.map fun coordinate => PieceClass.mk opcode coordinate.1)
      | .bigint _ => []).eraseDups

/-- **One `DIVU` record and two `MULW` records.** `DIVU` has $4 \cdot 64 + 1 = 257$ logical bits,
`MULW` has $4 \cdot 32 = 128$. -/
def divuMulwCapacities : CatalogueClass → ℕ
  | .m (.inl .divu) => 2 ^ 0
  | .m (.inr .mulw) => 2 ^ 1
  | _ => 0

/-- **Rust's default widen mask of the plan widens `DIVU`.** The plan has $257 + 2 \cdot 128 =
513$ logical bits and $1024 - 513 = 511$ spare bits; widening `DIVU` to 512 columns costs 255 and
saves one piece. `crates/binary-jolt-arith/src/family/capacity/slots.rs:58-121`
(`optimal_widen_mask`) -/
theorem divuMulw_classWidenMask :
    classWidenMask divuMulwCapacities = Records.widenBit (.inl .divu) := by
  decide +kernel

/-! ### The spans and pieces of the plan -/

deriving instance DecidableEq for ClassPiece

/-- The `DIVU` span: rank 0 in slot 2. -/
private def divuSpan : ClassSpan := ⟨.m (.inl .divu), 0, 0, 2⟩

/-- The `MULW` span: ranks 0 and 1 in slots 0 and 1. -/
private def mulwSpan : ClassSpan := ⟨.m (.inr .mulw), 0, 1, 0⟩

/-- The plan's spans: the two `MULW` ranks in slots 0 and 1, the `DIVU` rank in slot 2. -/
private theorem divuMulw_classSpans : classSpans divuMulwCapacities =
    [mulwSpan, divuSpan] := by
  have ranks : classRanks divuMulwCapacities =
      [(.m (.inl .divu), 0, 0), (.m (.inr .mulw), 0, 1)] := by decide +kernel
  rw [classSpans, ranks, List.mergeSort_pair]
  decide +kernel

/-- The pieces with `DIVU` widened: the `DIVU` piece of 512 columns, then the `MULW` piece. -/
private theorem divuMulw_classPieces_widened :
    classPieces divuMulwCapacities (Records.widenBit (.inl .divu)) =
      [⟨divuSpan, 0, 9, 0⟩, ⟨mulwSpan, 0, 7, 512⟩] := by
  have unsorted : (classSpans divuMulwCapacities).flatMap
      (ClassSpan.pieces (Records.widenBit (.inl .divu))) =
      [⟨mulwSpan, 0, 7, 0⟩, ⟨divuSpan, 0, 9, 0⟩] := by
    rw [divuMulw_classSpans]
    decide +kernel
  rw [classPieces, unsorted, List.mergeSort_pair]
  decide +kernel

/-- The pieces with no class widened: the `DIVU` piece of 256 columns, the `MULW` piece of the
same area, then the one-column `DIVU` piece. -/
private theorem divuMulw_classPieces_split :
    classPieces divuMulwCapacities 0 =
      [⟨divuSpan, 0, 8, 0⟩, ⟨mulwSpan, 0, 7, 256⟩,
        ⟨divuSpan, 256, 0, 512⟩] := by
  have unsorted : (classSpans divuMulwCapacities).flatMap (ClassSpan.pieces 0) =
      [⟨mulwSpan, 0, 7, 0⟩, ⟨divuSpan, 0, 8, 0⟩] ++
        [⟨divuSpan, 256, 0, 0⟩] := by
    rw [divuMulw_classSpans]
    decide +kernel
  rw [classPieces, unsorted, List.mergeSort_append _ _ (by decide) (by decide),
    List.mergeSort_pair, List.mergeSort_singleton]
  have mulwFirst : classPieceBefore ⟨mulwSpan, 0, 7, 0⟩ ⟨divuSpan, 0, 8, 0⟩ = false := by
    decide +kernel
  have divuWide : classPieceBefore ⟨divuSpan, 0, 8, 0⟩ ⟨divuSpan, 256, 0, 0⟩ = true := by
    decide +kernel
  have mulwWide : classPieceBefore ⟨mulwSpan, 0, 7, 0⟩ ⟨divuSpan, 256, 0, 0⟩ = true := by
    decide +kernel
  simp only [mulwFirst, Bool.false_eq_true, ↓reduceIte, List.cons_merge_cons, divuWide,
    mulwWide, List.nil_merge]
  decide +kernel

/-- The plan's capacities are the catalogue capacities of its M capacities. -/
private theorem mCapacities_divuMulw :
    mCapacities (planMCapacities divuMulwCapacities) = divuMulwCapacities := by
  funext cls
  cases cls <;> rfl

/-- Distinct M pieces are distinct catalogue pieces. -/
private theorem toClassPiece_injective : Function.Injective Records.BitPiece.toClassPiece := by
  rintro ⟨s, f, w, o⟩ ⟨s', f', w', o'⟩ h
  simp only [Records.BitPiece.toClassPiece, ClassPiece.mk.injEq,
    Records.SlotSpan.toClassSpan_inj] at h
  obtain ⟨rfl, rfl, rfl, rfl⟩ := h
  rfl

/-- The M-only spans of the plan, for any widen mask. -/
private theorem divuMulw_slotSpans (widenMask : ℕ) :
    (Records.slotSpansWith (planMCapacities divuMulwCapacities) widenMask).spans =
      [⟨.inr .mulw, 0, 1, 0⟩, ⟨.inl .divu, 0, 0, 2⟩] := by
  refine List.map_injective_iff.2 (fun _ _ h => Records.SlotSpan.toClassSpan_inj.1 h) ?_
  rw [← classSpans_mCapacities _ widenMask, mCapacities_divuMulw, divuMulw_classSpans]
  rfl

/-- The M-only pieces of the plan with no class widened. -/
private theorem divuMulw_slotPieces_split :
    (Records.slotSpansWith (planMCapacities divuMulwCapacities) 0).pieces =
      [⟨⟨.inl .divu, 0, 0, 2⟩, 0, 8, 0⟩, ⟨⟨.inr .mulw, 0, 1, 0⟩, 0, 7, 256⟩,
        ⟨⟨.inl .divu, 0, 0, 2⟩, 256, 0, 512⟩] := by
  refine toClassPiece_injective.list_map ?_
  rw [← classPieces_mCapacities, mCapacities_divuMulw, divuMulw_classPieces_split]
  rfl

/-- The M-only pieces of the plan with `DIVU` widened. -/
private theorem divuMulw_slotPieces_widened :
    (Records.slotSpansWith (planMCapacities divuMulwCapacities)
      (Records.widenBit (.inl .divu))).pieces =
      [⟨⟨.inl .divu, 0, 0, 2⟩, 0, 9, 0⟩, ⟨⟨.inr .mulw, 0, 1, 0⟩, 0, 7, 512⟩] := by
  refine toClassPiece_injective.list_map ?_
  rw [← classPieces_mCapacities, mCapacities_divuMulw, divuMulw_classPieces_widened]
  rfl

/-! ### The two class lists -/

/-- **Rust accepts the plan with its default widen mask.** -/
theorem divuMulw_planAdmitted :
    PlanAdmitted divuMulwCapacities (classWidenMask divuMulwCapacities) := by
  refine ⟨fun cls => ?_, ?_, rfl, ?_⟩
  · unfold divuMulwCapacities
    split <;> decide
  · rw [classSlotCount, divuMulw_classSpans]
    decide
  · rw [divuMulw_classWidenMask, classBitCount, divuMulw_classPieces_widened]
    decide +kernel

/-- **Rust's M classes of the plan.** The widened `DIVU` piece of 512 columns comes first and
reads all `DIVU` sources, then the `MULW` piece of 128 columns and two rows. -/
theorem divuMulw_jointMClasses :
    jointMClasses divuMulwCapacities (classWidenMask divuMulwCapacities) =
      [⟨.inl .divu, .word .rs1⟩, ⟨.inl .divu, .word .rs2⟩, ⟨.inl .divu, .word .rd⟩,
        ⟨.inl .divu, .word .advice⟩, ⟨.inl .divu, .flag .zeroDivisor⟩,
        ⟨.inr .mulw, .word .rs1⟩, ⟨.inr .mulw, .word .rs2⟩, ⟨.inr .mulw, .word .rd⟩,
        ⟨.inr .mulw, .word .advice⟩] := by
  rw [divuMulw_classWidenMask, jointMClasses, divuMulw_classPieces_widened]
  decide +kernel

/-- **The M-only classes of the plan.** With no class widened, `DIVU` has a piece of 256 columns
and one of a single column; the `MULW` piece of area 256 sorts between them, so the zero-divisor
flag of `DIVU` comes last. -/
theorem divuMulw_planMClasses (sources : LeafSources)
    (layout : sources.layout = planMLayout divuMulwCapacities divuMulwCapacities) :
    sources.classes =
      [⟨.inl .divu, .word .rs1⟩, ⟨.inl .divu, .word .rs2⟩, ⟨.inl .divu, .word .rd⟩,
        ⟨.inl .divu, .word .advice⟩, ⟨.inr .mulw, .word .rs1⟩, ⟨.inr .mulw, .word .rs2⟩,
        ⟨.inr .mulw, .word .rd⟩, ⟨.inr .mulw, .word .advice⟩,
        ⟨.inl .divu, .flag .zeroDivisor⟩] := by
  unfold LeafSources.classes
  simp only [layout, planMLayout, Records.p1Layout, divuMulw_slotSpans, divuMulw_slotPieces_split]
  decide +kernel

/-- **With the joint widen mask, the M-only classes of the plan are Rust's.** The M layout of the
plan's M capacities with Rust's default mask has the class list `jointMClasses` computes. -/
theorem divuMulw_widenedClasses (sources : LeafSources)
    (layout : sources.layout = Records.p1Layout (planMCapacities divuMulwCapacities)
      (planMCounts divuMulwCapacities divuMulwCapacities) (classWidenMask divuMulwCapacities)) :
    sources.classes = jointMClasses divuMulwCapacities (classWidenMask divuMulwCapacities) := by
  rw [divuMulw_jointMClasses]
  unfold LeafSources.classes
  simp only [layout, divuMulw_classWidenMask, Records.p1Layout, divuMulw_slotSpans,
    divuMulw_slotPieces_widened]
  decide +kernel

variable {logRows : ℕ}
  (read : ConfiguredBits logRows → (cls : CatalogueClass) → ℕ → cls.Record)
  (fits : ∀ op, divuMulwCapacities (.m op) < 2 ^ 32)
  (present : ∃ op, divuMulwCapacities (.m op) ≠ 0)

/-- **The M leaf claims of the joint front do not follow Rust's class order.** At the plan with
one `DIVU` and two `MULW` records and Rust's default widen mask, which Rust accepts
(`divuMulw_planAdmitted`), the M-only layout and Rust's joint layout have nine M classes each,
and class 4 differs: the M-only layout gives the `rs1` word of `MULW`, the class that
`planReadMPiece 4` states its claim about, while Rust binds the fifth split value to the
zero-divisor flag of `DIVU`.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs:27-64` (`original_sizes`) -/
theorem planReadMSources_classes_ne_jointMClasses :
    (planReadMSources divuMulwCapacities divuMulwCapacities read fits present).classes.length =
        (jointMClasses divuMulwCapacities (classWidenMask divuMulwCapacities)).length ∧
      (planReadMSources divuMulwCapacities divuMulwCapacities read fits present).classes[4]? =
        some ⟨.inr .mulw, .word .rs1⟩ ∧
      (jointMClasses divuMulwCapacities (classWidenMask divuMulwCapacities))[4]? =
        some ⟨.inl .divu, .flag .zeroDivisor⟩ := by
  rw [divuMulw_planMClasses _ rfl, divuMulw_jointMClasses]
  exact ⟨rfl, rfl, rfl⟩

end BinaryJoltQed.Piop.Integer
