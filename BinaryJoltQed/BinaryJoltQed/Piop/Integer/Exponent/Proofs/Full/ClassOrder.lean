import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.JointClaims

/-!
# The order of the M leaf classes on the M-only layout and on Rust's joint layout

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

They agree at every plan: for every widen mask, the class list of the M-only layout built with
that mask is `jointMClasses` (`p1Layout_classes_eq_jointMClasses`). Rust sorts the pieces by a key
of the piece alone, so the M pieces of the sorted joint list, in order, are the sorted pieces of
the M-only layout with the same mask (`classPieces_filter_isM`), and the first-use order of the
classes follows. `jointMClasses` stays a transcription of Rust's loop.

The M-only layout with the joint mask is not always admitted (`MLayout.Admitted`): at a plan with
three `DIVU` records and two `INVMOD` records, which Rust accepts, the joint mask widens `DIVU`
into spare bits that only the `INVMOD` records create, and the M-only layout's bit exponent
exceeds that of the M-only default mask (`divuInvmod_mLayout_not_admitted`).

## Main definitions

* `jointMClasses`: the M classes Rust compiles on a plan's joint layout, in Rust's order.
* `ClassPiece.unplaced`: a piece without its slot base and offset.
* `divuMulwCapacities`: one `DIVU` record and two `MULW` records.
* `divuInvmodCapacities`: three `DIVU` records and two `INVMOD` records.

## Main statements

* `filter_mergeSort`: filtering a merge sort gives the merge sort of the filtered list.
* `classPieces_filter_isM`: the M pieces of the joint layout, in order, are the pieces of the
  M-only layout with the same widen mask.
* `p1Layout_classes_eq_jointMClasses`: with the joint widen mask, the M-only layout's class list
  is Rust's joint list.
* `divuMulw_planAdmitted`: Rust's default widen mask of that plan is admitted.
* `divuMulw_classWidenMask`: that mask widens `DIVU`.
* `planReadMSources_classes_ne_jointMClasses`: the M-only class list and Rust's joint list have
  the same length and differ at index 4.
* `classSlotCount_eq_sum`, `classBitCount_eq_sum`: the slot and bit counts before the sorts.
* `divuInvmod_planAdmitted`, `divuInvmod_mLayout_not_admitted`: Rust accepts the second plan, and
  its M-only layout with the joint mask is not admitted.
-/

namespace BinaryJoltQed.Piop.Integer

open Records (MOpcode RecordWord RecordFlag BitPiece slotSpansWith dyadicRanges)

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

/-! ### The M pieces of the joint layout -/

/-- A list splits at most once into a prefix whose entries fail a test and a suffix whose
entries pass it. -/
private theorem append_split_eq {α : Type} (q : α → Bool) : ∀ (xs xs' ys ys' : List α),
    (∀ b ∈ xs, q b = false) → (∀ b ∈ xs', q b = false) → (∀ b ∈ ys, q b = true) →
      (∀ b ∈ ys', q b = true) → xs ++ ys = xs' ++ ys' → xs = xs'
  | [], [], _, _, _, _, _, _, _ => rfl
  | [], b :: _, _, _, _, hx', hy, _, h => by
    have := hy b (by rw [List.nil_append] at h; simp [h])
    simp [hx' b (by simp)] at this
  | a :: _, [], _, _, hx, _, _, hy', h => by
    have := hy' a (by rw [List.nil_append] at h; simp [← h])
    simp [hx a (by simp)] at this
  | a :: xs, b :: xs', ys, ys', hx, hx', hy, hy', h => by
    simp only [List.cons_append, List.cons.injEq] at h
    rw [h.1, append_split_eq q xs xs' ys ys' (fun c hc => hx c (by simp [hc]))
      (fun c hc => hx' c (by simp [hc])) hy hy' h.2]

/-- **Filtering a merge sort gives the merge sort of the filtered list.** Merge sort is stable:
it keeps the entries that compare both ways in their input order, so removing entries changes
the order of none of the others. -/
theorem filter_mergeSort {α : Type} {le : α → α → Bool}
    (trans : ∀ a b c, le a b → le b c → le a c) (total : ∀ a b, le a b || le b a)
    (p : α → Bool) : ∀ l : List α, (l.mergeSort le).filter p = (l.filter p).mergeSort le
  | [] => by simp
  | a :: l => by
    obtain ⟨l₁, l₂, h₁, h₂, h₃⟩ := List.mergeSort_cons trans total a l
    have ih := filter_mergeSort trans total p l
    rw [h₂, List.filter_append] at ih
    have after : ∀ b ∈ l₂, le a b := by
      have sorted := List.pairwise_mergeSort trans total (a :: l)
      rw [h₁] at sorted
      exact (List.pairwise_cons.1 (List.pairwise_append.1 sorted).2.1).1
    rw [h₁, List.filter_append, List.filter_cons]
    cases hp : p a
    · rw [List.filter_cons_of_neg (by simp [hp])]
      simpa only [Bool.false_eq_true, ↓reduceIte] using ih
    · obtain ⟨m₁, m₂, g₁, g₂, g₃⟩ := List.mergeSort_cons trans total a (l.filter p)
      have after' : ∀ b ∈ m₂, le a b := by
        have sorted := List.pairwise_mergeSort trans total (a :: l.filter p)
        rw [g₁] at sorted
        exact (List.pairwise_cons.1 (List.pairwise_append.1 sorted).2.1).1
      rw [List.filter_cons_of_pos hp, g₁]
      simp only [↓reduceIte]
      have joined := ih.trans g₂
      have eq₁ := append_split_eq (le a) _ _ _ _
        (fun b hb => by simpa using h₃ b (List.mem_filter.1 hb).1)
        (fun b hb => by simpa using g₃ b hb) (fun b hb => after b (List.mem_filter.1 hb).1)
        after' joined
      rw [eq₁] at joined ⊢
      rw [List.append_cancel_left joined]

/-- **A span without its slots**: slot base zero. -/
def ClassSpan.unplaced (span : ClassSpan) : ClassSpan := { span with slotBase := 0 }

/-- **A piece without its place**: its span without slots, and offset zero. Rust's order of the
pieces and the sources that a piece's columns read depend only on this. -/
def ClassPiece.unplaced (piece : ClassPiece) : ClassPiece :=
  ⟨piece.span.unplaced, piece.firstBit, piece.logWidth, 0⟩

/-- Whether a piece belongs to an M class. -/
def ClassPiece.isM (piece : ClassPiece) : Bool := piece.span.cls.isM

/-- Placement changes only the offsets. -/
private theorem placePieces_unplaced : ∀ (offset : ℕ) (pieces : List ClassPiece),
    (placePieces offset pieces).map ClassPiece.unplaced = pieces.map ClassPiece.unplaced
  | _, [] => rfl
  | offset, piece :: rest =>
    congrArg₂ List.cons rfl (placePieces_unplaced (offset + 2 ^ piece.logArea) rest)

/-- Placement changes only the slot bases. -/
private theorem placeSpans_unplaced :
    ∀ (base : ℕ) (ranks : List (CatalogueClass × ℕ × ℕ)),
    (placeSpans base ranks).map ClassSpan.unplaced =
      ranks.map fun rank => (⟨rank.1, rank.2.1, rank.2.2, 0⟩ : ClassSpan)
  | _, [] => rfl
  | base, (_, _, log) :: rest =>
    congrArg₂ List.cons rfl (placeSpans_unplaced (base + 2 ^ log) rest)

/-- The pieces of a span, without place, are the pieces of the span without slots. -/
private theorem ClassSpan.pieces_unplaced (widenMask : ℕ) (span : ClassSpan) :
    (span.pieces widenMask).map ClassPiece.unplaced = span.unplaced.pieces widenMask := by
  dsimp only [ClassSpan.pieces, ClassSpan.unplaced]
  split_ifs
  · rfl
  · rw [List.map_map]
    exact List.map_congr_left fun ⟨_, _⟩ _ => rfl

/-- The pieces of an M span are its M pieces; an Xbigint span has none. -/
private theorem ClassSpan.filter_isM_pieces (widenMask : ℕ) (span : ClassSpan) :
    (span.pieces widenMask).filter ClassPiece.isM =
      if span.cls.isM then span.pieces widenMask else [] := by
  split_ifs with h
  · exact List.filter_eq_self.mpr fun _ hp => by
      rw [ClassPiece.isM, ClassSpan.span_of_mem_pieces hp]
      exact h
  · exact List.filter_eq_nil_iff.mpr fun _ hp => by
      rw [ClassPiece.isM, ClassSpan.span_of_mem_pieces hp]
      exact h

/-- A flat map over a filtered list skips the dropped entries. -/
private theorem flatMap_filter_eq_ite {α β : Type} (p : α → Bool) (g : α → List β) :
    ∀ l : List α, (l.filter p).flatMap g = l.flatMap fun a => if p a then g a else []
  | [] => rfl
  | a :: l => by cases h : p a <;> simp [h, flatMap_filter_eq_ite p g l]

/-- **The M ranks of a plan are the ranks of its M capacities**, in the same order. -/
private theorem classRanks_filter_isM (capacities : CatalogueClass → ℕ) :
    (classRanks capacities).filter (fun rank => rank.1.isM) =
      classRanks (mCapacities (planMCapacities capacities)) := by
  have each (cls : CatalogueClass) :
      (((dyadicRanges (capacities cls)).map fun (first, log) => (cls, first, log)).filter
          fun rank => rank.1.isM) =
        (dyadicRanges (mCapacities (planMCapacities capacities) cls)).map
          fun (first, log) => (cls, first, log) := by
    cases cls with
    | m op =>
      refine List.filter_eq_self.mpr fun r hr => ?_
      obtain ⟨⟨_, _⟩, -, rfl⟩ := List.mem_map.mp hr
      rfl
    | bigint call =>
      rw [show mCapacities (planMCapacities capacities) (.bigint call) = 0 from rfl,
        dyadicRanges_zero, List.map_nil]
      refine List.filter_eq_nil_iff.mpr fun r hr => ?_
      obtain ⟨⟨_, _⟩, -, rfl⟩ := List.mem_map.mp hr
      simp [CatalogueClass.isM]
  rw [classRanks, classRanks, List.filter_flatMap]
  exact List.flatMap_congr fun cls _ => each cls

/-- **The pieces of a plan without place are the pieces of its sorted ranks.** -/
private theorem classPieces_unplaced (capacities : CatalogueClass → ℕ) (widenMask : ℕ) :
    (classPieces capacities widenMask).map ClassPiece.unplaced =
      (((classRanks capacities).mergeSort classRankBefore).flatMap fun rank =>
        (⟨rank.1, rank.2.1, rank.2.2, 0⟩ : ClassSpan).pieces widenMask).mergeSort
          classPieceBefore := by
  rw [classPieces, placePieces_unplaced,
    List.map_mergeSort (r := classPieceBefore) (s := classPieceBefore)
      (f := ClassPiece.unplaced) fun _ _ _ _ => rfl, List.map_flatMap]
  simp only [ClassSpan.pieces_unplaced]
  rw [← List.flatMap_map (f := ClassSpan.unplaced) (g := ClassSpan.pieces widenMask), classSpans,
    placeSpans_unplaced, List.flatMap_map]

/-- **The M pieces of the joint layout, in order, are the pieces of the M-only layout with the
same widen mask**, up to their slots and bits. Rust sorts the pieces by a key of the piece alone
(area, class, first rank, first bit), and the M ranks of the joint plan are the ranks of its M
capacities, so removing the Xbigint pieces from the sorted joint list leaves the sorted M list.
`crates/binary-jolt-arith/src/family/capacity/slots.rs:191-198` (`SlotSpans::with_widen_mask`) -/
theorem classPieces_filter_isM (capacities : CatalogueClass → ℕ) (widenMask : ℕ) :
    ((classPieces capacities widenMask).filter ClassPiece.isM).map ClassPiece.unplaced =
      (slotSpansWith (planMCapacities capacities) widenMask).pieces.map
        fun piece => piece.toClassPiece.unplaced := by
  have trans : ∀ a b c : ClassPiece, classPieceBefore a b → classPieceBefore b c →
      classPieceBefore a c := fun a b c hab hbc => by
    simp only [classPieceBefore, decide_eq_true_eq] at hab hbc ⊢
    omega
  have total : ∀ a b : ClassPiece, classPieceBefore a b || classPieceBefore b a := fun a b => by
    simp only [classPieceBefore, Bool.or_eq_true, decide_eq_true_eq]
    omega
  have rankTrans : ∀ a b c : CatalogueClass × ℕ × ℕ, classRankBefore a b →
      classRankBefore b c → classRankBefore a c := fun a b c hab hbc => by
    simp only [classRankBefore, decide_eq_true_eq] at hab hbc ⊢
    omega
  have rankTotal : ∀ a b : CatalogueClass × ℕ × ℕ,
      classRankBefore a b || classRankBefore b a := fun a b => by
    simp only [classRankBefore, Bool.or_eq_true, decide_eq_true_eq]
    omega
  have commute : ((classPieces capacities widenMask).filter ClassPiece.isM).map
      ClassPiece.unplaced = ((classPieces capacities widenMask).map ClassPiece.unplaced).filter
        ClassPiece.isM := by
    rw [List.filter_map]
    rfl
  rw [commute, show (fun piece : BitPiece => piece.toClassPiece.unplaced) =
      ClassPiece.unplaced ∘ BitPiece.toClassPiece from rfl, ← List.map_map,
    ← classPieces_mCapacities, classPieces_unplaced,
    classPieces_unplaced, filter_mergeSort trans total, List.filter_flatMap]
  simp only [ClassSpan.filter_isM_pieces]
  rw [← flatMap_filter_eq_ite
    (fun rank : CatalogueClass × ℕ × ℕ => rank.1.isM)
    (fun rank => (⟨rank.1, rank.2.1, rank.2.2, 0⟩ : ClassSpan).pieces widenMask),
    filter_mergeSort rankTrans rankTotal,
    classRanks_filter_isM]

/-! ### The M classes of the M-only layout follow Rust's joint order -/

/-- The M classes that the rank-zero pieces of a list read, in order of first use. -/
private def piecesMClasses (pieces : List ClassPiece) : List PieceClass :=
  ((pieces.filter fun piece => piece.span.firstRank == 0).flatMap fun piece =>
    match piece.span.cls with
    | .m opcode => ((((recordReads opcode).drop piece.firstBit).take
        (2 ^ piece.logWidth)).flatten.map fun coordinate => PieceClass.mk opcode coordinate.1)
    | .bigint _ => []).eraseDups

/-- The class list of the pieces depends only on the pieces without place. -/
private theorem piecesMClasses_unplaced (pieces : List ClassPiece) :
    piecesMClasses (pieces.map ClassPiece.unplaced) = piecesMClasses pieces := by
  unfold piecesMClasses
  rw [List.filter_map, List.flatMap_map]
  rfl

/-- The class list of the pieces depends only on their M pieces. -/
private theorem piecesMClasses_filter_isM (pieces : List ClassPiece) :
    piecesMClasses (pieces.filter ClassPiece.isM) = piecesMClasses pieces := by
  unfold piecesMClasses
  congr 1
  induction pieces with
  | nil => rfl
  | cons piece pieces ih =>
    obtain ⟨⟨cls, first, height, base⟩, bit, width, offset⟩ := piece
    cases cls <;> by_cases hf : first = 0 <;>
      simp only [List.filter_cons, ClassPiece.isM, CatalogueClass.isM, beq_iff_eq, hf,
        Bool.false_eq_true, ↓reduceIte, List.flatMap_cons, List.nil_append, ih]

/-- **Each M piece of the M-only layout lies in one of its spans.** -/
private theorem slotSpansWith_span_mem {caps : MOpcode → ℕ} {widenMask : ℕ} {piece : BitPiece}
    (mem : piece ∈ (slotSpansWith caps widenMask).pieces) :
    piece.span ∈ (slotSpansWith caps widenMask).spans := by
  have inPlaced := List.mem_map_of_mem (f := BitPiece.toClassPiece) mem
  rw [← classPieces_mCapacities caps widenMask, classPieces] at inPlaced
  obtain ⟨unplaced, hu, hspan, -, -⟩ := mem_placePieces inPlaced
  obtain ⟨span, hs, hp⟩ := List.mem_flatMap.1 (List.mem_mergeSort.1 hu)
  rw [ClassSpan.span_of_mem_pieces hp] at hspan
  rw [hspan, classSpans_mCapacities caps widenMask] at hs
  obtain ⟨t, ht, same⟩ := List.mem_map.1 hs
  rw [(Records.SlotSpan.toClassSpan_inj (t := piece.span)).1 same] at ht
  exact ht

/-- **The rank start of an M-only block is its span's first rank.**
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:256` (`IntegerLayout::packed`) -/
private theorem p1Layout_rankStart (caps counts : MOpcode → ℕ) (widenMask : ℕ) {i : ℕ}
    {span : Records.SlotSpan} (hi : (slotSpansWith caps widenMask).spans[i]? = some span) :
    (Records.p1Layout caps counts widenMask).rankStarts.getD i 0 = span.firstRank := by
  have first := spanRanksFollowCapacity (mCapacities caps) i span.toClassSpan (by
    rw [classSpans_mCapacities caps widenMask, List.getElem?_map, hi, Option.map_some])
  rw [show span.firstRank = span.toClassSpan.firstRank from rfl, first,
    classSpans_mCapacities caps widenMask]
  simp only [Records.MLayout.rankStarts, Records.p1Layout, List.getD_eq_getElem?_getD,
    List.getElem?_map, List.getElem?_zipIdx, hi, Option.map_some, Option.getD_some,
    ← List.map_take, List.filter_map, List.map_map, Function.comp_def,
    Records.SlotSpan.toClassSpan, CatalogueClass.m.injEq]
  congr 2
  rw [zero_add]
  exact List.filter_congr fun _ _ => Bool.beq_eq_decide_eq _ _

/-- The leaf compiler's class list on a P1 layout reads the pieces of rank zero in bit order. -/
private theorem p1Layout_classes_pieces (caps counts : MOpcode → ℕ) (widenMask : ℕ)
    (sources : LeafSources) (layout : sources.layout = Records.p1Layout caps counts widenMask) :
    sources.classes =
      piecesMClasses ((slotSpansWith caps widenMask).pieces.map BitPiece.toClassPiece) := by
  have block : ∀ piece ∈ (slotSpansWith caps widenMask).pieces,
      (Records.p1Layout caps counts widenMask).rankStarts.getD
          ((slotSpansWith caps widenMask).spans.findIdx (· == piece.span)) 0 =
        piece.span.firstRank ∧
      (Records.p1Layout caps counts widenMask).blocks[
          (slotSpansWith caps widenMask).spans.findIdx (· == piece.span)]? =
        some ⟨piece.span.opcode, min (counts piece.span.opcode - piece.span.firstRank)
          (2 ^ piece.span.logHeight), piece.span.logHeight, piece.span.slotBase⟩ := by
    intro piece mem
    have found : ∃ x ∈ (slotSpansWith caps widenMask).spans, (x == piece.span) = true :=
      ⟨piece.span, slotSpansWith_span_mem mem, beq_self_eq_true _⟩
    have hi : (slotSpansWith caps widenMask).spans[
        (slotSpansWith caps widenMask).spans.findIdx (· == piece.span)]? = some piece.span := by
      rw [List.findIdx_getElem?_eq_getElem_of_exists found]
      exact congrArg some
        (eq_of_beq (List.findIdx_getElem (w := List.findIdx_lt_length_of_exists found)))
    refine ⟨p1Layout_rankStart caps counts widenMask hi, ?_⟩
    simp only [Records.p1Layout, List.getElem?_map, hi, Option.map_some]
  have hp : (Records.p1Layout caps counts widenMask).placement = .perClass
      ((slotSpansWith caps widenMask).pieces.map fun piece =>
        (⟨(slotSpansWith caps widenMask).spans.findIdx (· == piece.span), piece.firstBit,
          piece.logWidth, piece.offset⟩ : Records.Rectangle)) := rfl
  unfold LeafSources.classes piecesMClasses
  rw [layout, hp]
  dsimp only
  congr 1
  rw [List.filter_map, List.flatMap_map, List.filter_map, List.flatMap_map]
  refine (congrArg (List.flatMap _ ·) (List.filter_congr fun piece mem => ?_)).trans
    (List.flatMap_congr fun piece mem => ?_)
  · simp only [Function.comp_apply]
    rw [(block piece mem).1]
    rfl
  · rw [(block piece (List.mem_of_mem_filter mem)).2]
    rfl

/-- **The M classes of the M-only layout with the joint widen mask come in Rust's order.** For
every plan, every widen mask and every live count, the leaf compiler's class list on the P1 layout
of the plan's M capacities with that mask is `jointMClasses`, Rust's list on the joint layout:
the M pieces of the joint layout come in the order of the M-only pieces
(`classPieces_filter_isM`), and the class list reads only the M pieces of rank zero, in order.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs:27-64` (`original_sizes`) -/
theorem p1Layout_classes_eq_jointMClasses (capacities : CatalogueClass → ℕ)
    (counts : MOpcode → ℕ) (widenMask : ℕ) (sources : LeafSources)
    (layout : sources.layout =
      Records.p1Layout (planMCapacities capacities) counts widenMask) :
    sources.classes = jointMClasses capacities widenMask := by
  rw [p1Layout_classes_pieces _ _ _ sources layout,
    show jointMClasses capacities widenMask = piecesMClasses (classPieces capacities widenMask)
      from rfl, ← piecesMClasses_filter_isM (classPieces capacities widenMask),
    ← piecesMClasses_unplaced ((classPieces capacities widenMask).filter ClassPiece.isM),
    classPieces_filter_isM, show (fun piece : BitPiece => piece.toClassPiece.unplaced) =
      ClassPiece.unplaced ∘ BitPiece.toClassPiece from rfl, ← List.map_map,
    piecesMClasses_unplaced]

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

/-! ### A plan whose M-only layout with the joint widen mask is not admitted -/

/-- **The slot count of a plan is the sum of its rank heights**, before the sort. -/
theorem classSlotCount_eq_sum (capacities : CatalogueClass → ℕ) :
    classSlotCount capacities = ((classRanks capacities).map fun rank => 2 ^ rank.2.2).sum := by
  rw [classSlotCount, classSpans, show (fun span : ClassSpan => 2 ^ span.logHeight) =
      (fun rank : CatalogueClass × ℕ × ℕ => 2 ^ rank.2.2) ∘ ClassSpan.rank from rfl,
    ← List.map_map, placeSpans_map_rank]
  exact ((List.mergeSort_perm _ _).map _).sum_eq

/-- **The bit count of a plan is the sum of its piece areas**, before either sort. -/
theorem classBitCount_eq_sum (capacities : CatalogueClass → ℕ) (widenMask : ℕ) :
    classBitCount capacities widenMask = (((classRanks capacities).flatMap fun rank =>
      (⟨rank.1, rank.2.1, rank.2.2, 0⟩ : ClassSpan).pieces widenMask).map
        fun piece => 2 ^ piece.logArea).sum := by
  have area : ((classPieces capacities widenMask).map fun piece => 2 ^ piece.logArea) =
      ((classPieces capacities widenMask).map ClassPiece.unplaced).map
        fun piece => 2 ^ piece.logArea := by
    rw [List.map_map]
    rfl
  rw [classBitCount, area, classPieces_unplaced]
  exact (((List.mergeSort_perm _ _).trans
    ((List.mergeSort_perm _ _).flatMap_right _)).map _).sum_eq

/-- **Three `DIVU` records and two `INVMOD` records over the secp256k1 base field.** `DIVU` has
$4 \cdot 64 + 1 = 257$ logical bits and `INVMOD` has 1024. -/
def divuInvmodCapacities : CatalogueClass → ℕ
  | .m (.inl .divu) => 3
  | .bigint (.invmod .secp256k1Base) => 2
  | _ => 0

/-- **Rust's default widen mask of the plan widens `DIVU`.** The plan has $3 \cdot 257 + 2048 =
2819$ logical bits and $4096 - 2819 = 1277$ spare bits; widening `DIVU` costs $3 \cdot 255 =
765$. `crates/binary-jolt-arith/src/family/capacity/slots.rs:58-121` (`optimal_widen_mask`) -/
theorem divuInvmod_classWidenMask :
    classWidenMask divuInvmodCapacities = Records.widenBit (.inl .divu) := by
  decide +kernel

/-- **Rust accepts the plan with its default widen mask.** -/
theorem divuInvmod_planAdmitted :
    PlanAdmitted divuInvmodCapacities (classWidenMask divuInvmodCapacities) := by
  refine ⟨fun cls => ?_, ?_, rfl, ?_⟩
  · unfold divuInvmodCapacities
    split <;> decide
  · rw [classSlotCount_eq_sum]
    decide +kernel
  · rw [divuInvmod_classWidenMask, classBitCount_eq_sum]
    decide +kernel

/-- **The M-only layout with the joint widen mask is not admitted.** At the plan with three
`DIVU` records and two `INVMOD` records, which Rust accepts (`divuInvmod_planAdmitted`), the
joint mask widens `DIVU`: the M-only layout with that mask has $3 \cdot 512 = 1536$ bits, bit
exponent 11, while the M-only default mask gives the logical size of 771 bits, exponent 10.
`MLayout.Admitted` asks that the two exponents agree, so no live count makes this layout
admitted. The widened `DIVU` fits the joint layout's spare bits, which the `INVMOD` records
create, and not the spare bits of the M-only layout.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:497-499` (`spans_for_layout`) -/
theorem divuInvmod_mLayout_not_admitted (counts : MOpcode → ℕ) :
    ¬ (Records.p1Layout (planMCapacities divuInvmodCapacities) counts
      (classWidenMask divuInvmodCapacities)).Admitted := by
  rintro ⟨-, -, mask, hclog, same⟩
  have caps : (Records.p1Layout (planMCapacities divuInvmodCapacities) counts
      (classWidenMask divuInvmodCapacities)).capacities = planMCapacities divuInvmodCapacities :=
    Records.MLayout.capacity_map _ _ rfl
  rw [caps] at hclog same
  have bits := congrArg Records.MLayout.logBits same
  change Nat.clog 2 (slotSpansWith (planMCapacities divuInvmodCapacities)
      (classWidenMask divuInvmodCapacities)).bits =
    Nat.clog 2 (slotSpansWith (planMCapacities divuInvmodCapacities) mask).bits at bits
  rw [← bits, (Records.Admission.minimal_area _ 0).2.2, ← classBitCount_mCapacities,
    divuInvmod_classWidenMask, classBitCount_eq_sum] at hclog
  revert hclog
  decide +kernel

end BinaryJoltQed.Piop.Integer
