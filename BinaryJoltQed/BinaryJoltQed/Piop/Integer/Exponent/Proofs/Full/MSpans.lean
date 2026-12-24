import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Padding
import BinaryJoltQed.Piop.Integer.Proofs.Bigint.Layout.MPlanner
import BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Size

/-!
# The M classes of a joint plan, laid out alone

The leaf compiler of the M classes reads an M layout (`Records.MLayout`). Rust has no M layout
of a joint plan: it compiles the M rectangles of the joint layout in place
(`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs:16-64`, `original_sizes`). This
file builds an M layout of the plan's M classes alone, the P1 layout of their capacities with no
widened class, and matches its logical bits with the joint plan's. The M-only layout is a device
of the proof: each logical bit of each M rank has one position in it and one in the joint
layout, and the match sends the first to the second.

With no widened class every placed bit is below its class width, and the M-only layout is
admitted when some M capacity is positive and every M capacity fits in 32 bits.

## Main definitions

* `planMLayout`: the P1 layout of the plan's M capacities with widen mask zero.
* `planRankPosition`: the position of a logical bit of a class rank in a plan.
* `RankPositionsMatch`: two positions hold the same logical bit of the same class rank.

## Main statements

* `planMLayout_admitted`: the M-only layout is admitted.
* `exists_span_of_capacity_eq`: a span of one plan has a span of the same rank in a plan with
  the same capacity for its class.
* `planRankPosition_inj`: a plan places distinct bits of distinct ranks apart.
* `exists_planRankPosition_match`: each placed bit of the M-only layout has a joint position.
* `planMLayout_slotRecord`: an M-only slot holds the rank of its span.
-/

namespace BinaryJoltQed.Piop.Integer

open Records (MOpcode MLayout dyadicRanges dyadicStart isPowerOfTwo slotSpansWith)

/-! ### The M-only layout -/

/-- **The M capacities of a plan**: the capacity of each M class. -/
def planMCapacities (capacities : CatalogueClass → ℕ) (op : MOpcode) : ℕ := capacities (.m op)

/-- **The M live counts of a plan**, at most the capacity. A rank of a span is below the
capacity, so the bound changes no record. -/
def planMCounts (capacities counts : CatalogueClass → ℕ) (op : MOpcode) : ℕ :=
  min (counts (.m op)) (capacities (.m op))

/-- **The M-only layout of a plan**: the P1 layout of its M capacities, no class widened. Rust
never builds it: the joint layout holds the M blocks
(`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:426`, `IntegerLayout::from_bigint_plan`). -/
@[irreducible]
def planMLayout (capacities counts : CatalogueClass → ℕ) : MLayout :=
  Records.p1Layout (planMCapacities capacities) (planMCounts capacities counts) 0

/-- The M-only layout's live counts are the plan's M live counts. -/
theorem planMLayout_counts (capacities counts : CatalogueClass → ℕ) :
    (planMLayout capacities counts).counts = planMCounts capacities counts := by
  unfold planMLayout
  rfl

/-- The M logical bits of capacities below $2^{32}$ fit in $2^{48}$ bits. -/
private theorem mLogical_le (caps : MOpcode → ℕ) (fits : ∀ op, caps op < 2 ^ 32) :
    (MOpcode.all.map fun op => op.integerClass.logicalBits * caps op).sum ≤
      2 ^ Records.maxLogBits :=
  calc _ ≤ (MOpcode.all.map fun op => op.integerClass.logicalBits * 2 ^ 32).sum :=
        List.sum_le_sum fun op _ => Nat.mul_le_mul_left _ (fits op).le
    _ ≤ 2 ^ Records.maxLogBits := by decide +kernel

/-- **The M-only layout is admitted** when some M capacity is positive and every M capacity
fits in 32 bits. With widen mask zero the bit count is the logical size
(`Records.Admission.minimal_area`), so it rounds to the default mask's power of two. -/
theorem planMLayout_admitted {capacities : CatalogueClass → ℕ} (counts : CatalogueClass → ℕ)
    (fits : ∀ op, capacities (.m op) < 2 ^ 32) (present : ∃ op, capacities (.m op) ≠ 0) :
    (planMLayout capacities counts).Admitted := by
  unfold planMLayout
  have caps : (Records.p1Layout (planMCapacities capacities) (planMCounts capacities counts)
      0).capacities = planMCapacities capacities :=
    Records.MLayout.capacity_map _ _ rfl
  obtain ⟨hzero, -, hopt⟩ := Records.Admission.minimal_area (planMCapacities capacities) 0
  refine ⟨?_, ⟨?_, ?_, fun op => ?_⟩, 0, ?_, ?_⟩
  · change Nat.clog 2 (slotSpansWith _ 0).bits ≤ _
    rw [hzero]
    exact Nat.clog_le_of_le_pow (mLogical_le _ fits)
  · rw [caps]; exact present
  · rw [caps]; exact fits
  · rw [caps]; exact min_le_right _ _
  · rw [caps, hzero, hopt]
  · rw [caps]; rfl

/-! ### Spans of two plans -/

/-- **A rank of a plan** is a class of the catalogue and a dyadic range of its capacity. -/
theorem mem_classRanks_iff {capacities : CatalogueClass → ℕ} {cls : CatalogueClass}
    {first log : ℕ} : (cls, first, log) ∈ classRanks capacities ↔
      cls ∈ BitzVersion.xbigint.catalogue ∧ (first, log) ∈ dyadicRanges (capacities cls) := by
  simp only [classRanks, List.mem_flatMap, List.mem_map, Prod.mk.injEq, Prod.exists]
  constructor
  · rintro ⟨c, hc, f, l, hm, rfl, rfl, rfl⟩
    exact ⟨hc, hm⟩
  · rintro ⟨hc, hm⟩
    exact ⟨cls, hc, first, log, hm, rfl, rfl, rfl⟩

/-- The ranks of a plan's spans are its ranks. -/
theorem mem_classSpans_rank_iff {capacities : CatalogueClass → ℕ}
    {rank : CatalogueClass × ℕ × ℕ} :
    rank ∈ (classSpans capacities).map ClassSpan.rank ↔ rank ∈ classRanks capacities := by
  rw [classSpans_eq, placeSpans_map_rank]
  exact List.mem_mergeSort

/-- **The span correspondence**: a span of one plan has a span of the same class, first rank
and height in a plan that gives its class the same capacity. Both are the dyadic ranges of that
capacity. -/
theorem exists_span_of_capacity_eq {capacities capacities' : CatalogueClass → ℕ}
    {span : ClassSpan} (h : span ∈ classSpans capacities)
    (heq : capacities span.cls = capacities' span.cls) :
    ∃ span' ∈ classSpans capacities', span'.rank = span.rank := by
  have hr := mem_classSpans_rank_iff.1 (List.mem_map_of_mem (f := ClassSpan.rank) h)
  simp only [ClassSpan.rank, mem_classRanks_iff] at hr
  exact List.mem_map.1 (mem_classSpans_rank_iff.2 (by
    simp only [ClassSpan.rank, mem_classRanks_iff]
    exact ⟨hr.1, heq ▸ hr.2⟩))

/-- A dyadic range of `n` ends at most at `n`. -/
theorem add_pow_le_of_mem_dyadicRanges {n first log : ℕ} (h : (first, log) ∈ dyadicRanges n) :
    first + 2 ^ log ≤ n := by
  obtain ⟨j, hj, he⟩ := List.mem_map.1 h
  simp only [Prod.mk.injEq] at he
  obtain ⟨rfl, rfl⟩ := he
  have pos := Nat.one_le_two_pow (n := j)
  have mem : dyadicStart n j + (2 ^ j - 1) ∈ List.range n := by
    rw [← Records.LayoutProof.flatMap_dyadicExponents_eq_range]
    exact List.mem_flatMap.2 ⟨j, hj, List.mem_map.2 ⟨2 ^ j - 1, List.mem_range.2 (by omega),
      rfl⟩⟩
  have := List.mem_range.1 mem
  omega

/-- The ranks of a span of a plan are below its class's capacity. -/
theorem rank_lt_of_mem_classSpans {capacities : CatalogueClass → ℕ} {span : ClassSpan}
    (h : span ∈ classSpans capacities) {rank : ℕ}
    (hi : rank < span.firstRank + 2 ^ span.logHeight) : rank < capacities span.cls := by
  have hr := mem_classSpans_rank_iff.1 (List.mem_map_of_mem (f := ClassSpan.rank) h)
  simp only [ClassSpan.rank, mem_classRanks_iff] at hr
  have := add_pow_le_of_mem_dyadicRanges hr.2
  omega

/-- **With no widened class a placed bit is below its class width.** -/
theorem lt_logicalBits_of_bitPosition {capacities : CatalogueClass → ℕ} {slot bit x : ℕ}
    (h : (planLayout capacities 0).bitPosition slot bit = some x) :
    ∃ span ∈ classSpans capacities, span.holds slot = true ∧ bit < span.cls.logicalBits := by
  obtain ⟨span, hspan, hs, piece, hp, hold, -⟩ := planLayout_bitPosition_eq h
  obtain ⟨hps, lo, hi⟩ := of_decide_eq_true hold
  obtain ⟨unplaced, hu, hus, huf, huw⟩ := mem_placePieces hp
  obtain ⟨owner, -, hmem⟩ := List.mem_flatMap.1 ((List.mergeSort_perm _ _).mem_iff.1 hu)
  have howner := ClassSpan.span_of_mem_pieces hmem
  rw [hus, hps] at howner
  subst howner
  refine ⟨_, hspan, hs, ?_⟩
  rw [← huf, ← huw] at hi
  rw [← huf] at lo
  dsimp only [ClassSpan.pieces] at hmem
  split at hmem
  · next hw =>
    rw [List.mem_singleton] at hmem
    subst hmem
    have pow : isPowerOfTwo span.cls.logicalBits = true := by simpa using hw
    have := of_decide_eq_true pow
    dsimp only at lo hi
    omega
  · obtain ⟨⟨f, l⟩, hm, he⟩ := List.mem_map.1 hmem
    have := add_pow_le_of_mem_dyadicRanges hm
    rw [← he] at lo hi
    dsimp only at lo hi
    omega

/-! ### Positions of ranks -/

/-- **The position of logical bit `bit` of rank `rank` of class `cls`** in the plan's layout,
through the slot of the rank (`planRankSlot`). -/
def planRankPosition (capacities : CatalogueClass → ℕ) (widenMask : ℕ) (cls : CatalogueClass)
    (rank bit : ℕ) : Option ℕ :=
  (planRankSlot capacities cls rank).bind fun slot =>
    (planLayout capacities widenMask).bitPosition slot bit

/-- **The slot of a rank** lies in a span of the rank's class that holds the rank, below the
slot count, and has the rank's class. -/
theorem planRankSlot_spec {capacities : CatalogueClass → ℕ} (widenMask : ℕ)
    {cls : CatalogueClass} {rank slot : ℕ} (h : planRankSlot capacities cls rank = some slot) :
    ∃ span ∈ classSpans capacities, span.cls = cls ∧ span.holds slot = true ∧
      rank = span.firstRank + (slot - span.slotBase) ∧
      slot < 2 ^ (planLayout capacities widenMask).logSlots ∧
      (planLayout capacities widenMask).slotClass slot = some cls := by
  obtain ⟨span, hf, rfl⟩ := Option.map_eq_some_iff.1 h
  have found := List.find?_some hf
  simp only [decide_eq_true_eq] at found
  obtain ⟨hc, lo, hi⟩ := found
  have hspan := List.mem_of_find?_eq_some hf
  have holds : span.holds (span.slotBase + (rank - span.firstRank)) = true :=
    decide_eq_true ⟨Nat.le_add_right _ _, by omega⟩
  refine ⟨span, hspan, hc, holds, by omega, slot_lt_of_span hspan (by omega), ?_⟩
  simp only [planLayout, classSpans_find_eq hspan holds, Option.map_some, hc]

/-- **The slot of a rank of a span** is its offset in the span. -/
theorem planRankSlot_of_holds {capacities : CatalogueClass → ℕ} {span : ClassSpan}
    (h : span ∈ classSpans capacities) {slot : ℕ} (hs : span.holds slot = true) :
    planRankSlot capacities span.cls (span.firstRank + (slot - span.slotBase)) = some slot := by
  obtain ⟨lo, hi⟩ := of_decide_eq_true hs
  rw [planRankSlot_eq h (Nat.le_add_right _ _) (by omega)]
  congr 1
  omega

/-- **One slot holds one rank**: two ranks with the same slot are the same rank of the same
class. -/
theorem planRankSlot_inj {capacities : CatalogueClass → ℕ} {cls cls' : CatalogueClass}
    {rank rank' slot : ℕ} (h : planRankSlot capacities cls rank = some slot)
    (h' : planRankSlot capacities cls' rank' = some slot) : cls = cls' ∧ rank = rank' := by
  obtain ⟨span, hspan, rfl, hs, rfl, -⟩ := planRankSlot_spec 0 h
  obtain ⟨span', hspan', rfl, hs', rfl, -⟩ := planRankSlot_spec 0 h'
  have := (classSpans_find_eq hspan hs).symm.trans (classSpans_find_eq hspan' hs')
  cases this
  exact ⟨rfl, rfl⟩

/-- **A plan places distinct bits of distinct ranks apart.** -/
theorem planRankPosition_inj {capacities : CatalogueClass → ℕ} {widenMask : ℕ}
    {cls cls' : CatalogueClass} {rank rank' bit bit' x : ℕ}
    (h : planRankPosition capacities widenMask cls rank bit = some x)
    (h' : planRankPosition capacities widenMask cls' rank' bit' = some x) :
    cls = cls' ∧ rank = rank' ∧ bit = bit' := by
  obtain ⟨slot, hslot, hx⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨slot', hslot', hx'⟩ := Option.bind_eq_some_iff.1 h'
  obtain ⟨-, -, -, -, -, hlt, -⟩ := planRankSlot_spec widenMask hslot
  obtain ⟨-, -, -, -, -, hlt', -⟩ := planRankSlot_spec widenMask hslot'
  obtain ⟨rfl, rfl⟩ := (planLayout_placesBitsApart capacities widenMask).apart hlt hlt' hx hx'
  obtain ⟨rfl, rfl⟩ := planRankSlot_inj hslot hslot'
  exact ⟨rfl, rfl, rfl⟩

/-- **A rank of one plan has a slot in another** that gives its class the same capacity, and
each logical bit below the class width has a position there. -/
theorem exists_planRankPosition {capacities capacities' : CatalogueClass → ℕ}
    {cls : CatalogueClass} {rank slot : ℕ} (h : planRankSlot capacities cls rank = some slot)
    (heq : capacities cls = capacities' cls) (widenMask : ℕ) {bit : ℕ}
    (hbit : bit < cls.logicalBits) :
    ∃ x < 2 ^ (planLayout capacities' widenMask).logBits,
      planRankPosition capacities' widenMask cls rank bit = some x := by
  obtain ⟨span, hspan, rfl, hs, hrank, -⟩ := planRankSlot_spec 0 h
  obtain ⟨lo, hi⟩ := of_decide_eq_true hs
  obtain ⟨span', hspan', he⟩ := exists_span_of_capacity_eq hspan heq
  simp only [ClassSpan.rank, Prod.mk.injEq] at he
  obtain ⟨hc, hf, hl⟩ := he
  have hslot' := planRankSlot_eq hspan' (rank := rank) (by omega) (by rw [hl]; omega)
  rw [hc] at hslot'
  obtain ⟨-, -, -, -, -, hlt, hcls⟩ := planRankSlot_spec widenMask hslot'
  obtain ⟨x, hx, hpos⟩ :=
    (planLayout_placesBitsApart capacities' widenMask).positioned hlt hcls bit hbit
  exact ⟨x, hx, by simp only [planRankPosition, hslot', Option.bind_some, hpos]⟩

/-! ### The match of M-only and joint positions -/

/-- **Two positions hold the same logical bit of the same class rank**: `index` in the M-only
layout of the plan's M classes, `index'` in the plan's layout, with the bit below the class
width. -/
def RankPositionsMatch (capacities : CatalogueClass → ℕ) (widenMask index index' : ℕ) : Prop :=
  ∃ cls rank bit, bit < cls.logicalBits ∧
    planRankPosition (mCapacities (planMCapacities capacities)) 0 cls rank bit = some index ∧
    planRankPosition capacities widenMask cls rank bit = some index'

namespace RankPositionsMatch

variable {capacities : CatalogueClass → ℕ} {widenMask index index' : ℕ}

/-- A matched joint position is below the joint bit count. -/
theorem lt (h : RankPositionsMatch capacities widenMask index index') :
    index' < 2 ^ (planLayout capacities widenMask).logBits := by
  obtain ⟨cls, rank, bit, hbit, -, hx⟩ := h
  obtain ⟨slot, hslot, hpos⟩ := Option.bind_eq_some_iff.1 hx
  obtain ⟨-, -, -, -, -, hlt, hc⟩ := planRankSlot_spec widenMask hslot
  obtain ⟨x, hx, hpos'⟩ :=
    (planLayout_placesBitsApart capacities widenMask).positioned hlt hc bit hbit
  rw [hpos] at hpos'
  cases hpos'
  exact hx

/-- One M-only position matches at most one joint position. -/
theorem unique {index'' : ℕ} (h : RankPositionsMatch capacities widenMask index index')
    (h' : RankPositionsMatch capacities widenMask index index'') : index' = index'' := by
  obtain ⟨cls, rank, bit, -, hm, hx⟩ := h
  obtain ⟨cls', rank', bit', -, hm', hx'⟩ := h'
  obtain ⟨rfl, rfl, rfl⟩ := planRankPosition_inj hm hm'
  exact Option.some_injective _ (hx.symm.trans hx')

/-- One joint position matches at most one M-only position. -/
theorem injective {index'' : ℕ} (h : RankPositionsMatch capacities widenMask index index')
    (h' : RankPositionsMatch capacities widenMask index'' index') : index = index'' := by
  obtain ⟨cls, rank, bit, -, hm, hx⟩ := h
  obtain ⟨cls', rank', bit', -, hm', hx'⟩ := h'
  obtain ⟨rfl, rfl, rfl⟩ := planRankPosition_inj hx hx'
  exact Option.some_injective _ (hm.symm.trans hm')

end RankPositionsMatch

/-- An M-only span has an M class. -/
theorem exists_m_of_mem_classSpans {capacities : MOpcode → ℕ} {span : ClassSpan}
    (h : span ∈ classSpans (mCapacities capacities)) : ∃ op, span.cls = .m op := by
  have pos := capacity_pos_of_mem_classSpans h
  cases hc : span.cls with
  | m op => exact ⟨op, rfl⟩
  | bigint call => rw [hc] at pos; exact absurd pos (lt_irrefl 0)

/-- **Each placed bit of the M-only layout has a joint position.** -/
theorem exists_rankPositionsMatch {capacities : CatalogueClass → ℕ} (widenMask : ℕ)
    {slot bit index : ℕ} (h : (planLayout (mCapacities (planMCapacities capacities)) 0).bitPosition
      slot bit = some index) :
    ∃ index', RankPositionsMatch capacities widenMask index index' := by
  obtain ⟨span, hspan, hs, hbit⟩ := lt_logicalBits_of_bitPosition h
  obtain ⟨op, hop⟩ := exists_m_of_mem_classSpans hspan
  have hslot := planRankSlot_of_holds hspan hs
  obtain ⟨x, -, hx⟩ := exists_planRankPosition hslot (capacities' := capacities)
    (by rw [hop]; rfl) widenMask hbit
  exact ⟨x, span.cls, _, bit, hbit, by simp only [planRankPosition, hslot, Option.bind_some, h],
    hx⟩

/-- **Each logical bit of a joint M slot has an M-only position**, placed in the M-only
layout. -/
theorem exists_rankPositionsMatch_of_joint {capacities : CatalogueClass → ℕ} {widenMask : ℕ}
    {slot bit index' : ℕ} {op : MOpcode}
    (hc : (planLayout capacities widenMask).slotClass slot = some (.m op))
    (hbit : bit < (CatalogueClass.m op).logicalBits)
    (h : (planLayout capacities widenMask).bitPosition slot bit = some index') :
    ∃ mslot < 2 ^ (planLayout (mCapacities (planMCapacities capacities)) 0).logSlots,
      ∃ index < 2 ^ (planLayout (mCapacities (planMCapacities capacities)) 0).logBits,
      (planLayout (mCapacities (planMCapacities capacities)) 0).bitPosition mslot bit =
        some index ∧ RankPositionsMatch capacities widenMask index index' := by
  obtain ⟨span, hf, hcls⟩ := Option.map_eq_some_iff.1 hc
  have hspan := List.mem_of_find?_eq_some hf
  have hslot := planRankSlot_of_holds hspan (List.find?_some hf)
  rw [hcls] at hslot
  obtain ⟨x, hxlt, hx⟩ := exists_planRankPosition hslot
    (capacities' := mCapacities (planMCapacities capacities)) rfl 0 hbit
  obtain ⟨mslot, hm, hpos⟩ := Option.bind_eq_some_iff.1 hx
  obtain ⟨-, -, -, -, -, hlt, -⟩ := planRankSlot_spec 0 hm
  exact ⟨mslot, hlt, x, hxlt, hpos, _, _, bit, hbit, hx,
    by simp only [planRankPosition, hslot, Option.bind_some, h]⟩

open Classical in
/-- **The joint place of an M-only position**: the joint position that holds the same logical
bit of the same class rank, or zero when the position holds no bit. -/
noncomputable def planMPlace (capacities : CatalogueClass → ℕ) (widenMask index : ℕ) : ℕ :=
  if h : ∃ index', RankPositionsMatch capacities widenMask index index' then h.choose else 0

/-- The joint place of a matched position is its match. -/
theorem planMPlace_eq {capacities : CatalogueClass → ℕ} {widenMask index index' : ℕ}
    (h : RankPositionsMatch capacities widenMask index index') :
    planMPlace capacities widenMask index = index' := by
  unfold planMPlace
  split
  · next ex => exact ex.choose_spec.unique h
  · next ex => exact absurd ⟨_, h⟩ ex

/-- Every joint place is below the joint bit count. -/
theorem planMPlace_lt (capacities : CatalogueClass → ℕ) (widenMask index : ℕ) :
    planMPlace capacities widenMask index < 2 ^ (planLayout capacities widenMask).logBits := by
  unfold planMPlace
  split
  · next h => exact h.choose_spec.lt
  · exact Nat.two_pow_pos _

/-! ### The M-only slots -/

/-- **An M-only slot holds the rank of its span**: the M-only layout reads the slot's record at
the span's first rank plus the slot's offset, as its blocks' rank starts are the spans' first
ranks (`spanRanksFollowCapacity`). -/
theorem planMLayout_slotRecord {capacities counts : CatalogueClass → ℕ}
    (ha : (planMLayout capacities counts).Admitted) {span : ClassSpan}
    (hspan : span ∈ classSpans (mCapacities (planMCapacities capacities))) {op : MOpcode}
    (hcls : span.cls = .m op) {slot : ℕ} (hs : span.holds slot = true) :
    (planMLayout capacities counts).slotRecord slot =
      some (op, span.firstRank + (slot - span.slotBase)) := by
  obtain ⟨lo, hi⟩ := of_decide_eq_true hs
  obtain ⟨i, hi'⟩ := List.mem_iff_getElem?.1 hspan
  have first := spanRanksFollowCapacity _ i span hi'
  rw [classSpans_mCapacities (planMCapacities capacities) 0, List.getElem?_map,
    Option.map_eq_some_iff] at hi'
  obtain ⟨sp, hsp, rfl⟩ := hi'
  simp only [Records.SlotSpan.toClassSpan, CatalogueClass.m.injEq] at hcls lo hi first ⊢
  subst hcls
  have get : (planMLayout capacities counts).blocks[i]? =
      some ⟨sp.opcode, min (planMCounts capacities counts sp.opcode - sp.firstRank)
        (2 ^ sp.logHeight), sp.logHeight, sp.slotBase⟩ := by
    simp only [planMLayout, Records.p1Layout, List.getElem?_map, hsp, Option.map_some]
  obtain ⟨rs, hp⟩ : ∃ rs, (planMLayout capacities counts).placement = .perClass rs :=
    ⟨_, by unfold planMLayout; rfl⟩
  have block := Records.LayoutProof.slot_block hp ha.placed get (j := slot - sp.slotBase)
    (by show slot - sp.slotBase < 2 ^ sp.logHeight; omega)
  dsimp only at block
  rw [show sp.slotBase + (slot - sp.slotBase) = slot by omega] at block
  rw [block, first, classSpans_mCapacities (planMCapacities capacities) 0]
  simp only [Records.MLayout.rankStarts, planMLayout, Records.p1Layout,
    List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_zipIdx, hsp, Option.map_some,
    Option.getD_some, ← List.map_take, List.filter_map, List.map_map, Function.comp_def,
    Records.SlotSpan.toClassSpan, CatalogueClass.m.injEq]
  congr 4
  rw [zero_add]
  congr 1
  exact List.filter_congr fun x _ => by rw [Bool.eq_iff_iff]; simp

/-! ### A small joint plan -/

/-- Eight `MUL` records and one `MULMOD` record over the secp256k1 base field. -/
private def smallJointCapacities : CatalogueClass → ℕ
  | .m (.inl .mul) => 8
  | .bigint (.mulmod .secp256k1Base) => 1
  | _ => 0

/-- The small joint plan's spans: the `MUL` span, then the `MULMOD` span. -/
private theorem smallJointSpans : classSpans smallJointCapacities =
    [⟨.m (.inl .mul), 0, 3, 0⟩, ⟨.bigint (.mulmod .secp256k1Base), 0, 0, 8⟩] := by
  rw [classSpans, List.mergeSort_of_pairwise (by decide +kernel)]
  decide +kernel

/-- The small plan's M-only layout is admitted. -/
example : (planMLayout smallJointCapacities smallJointCapacities).Admitted :=
  planMLayout_admitted _ (fun op => by rcases op with op | op <;> cases op <;> decide)
    ⟨.inl .mul, by decide⟩

/-- Bit 5 of the second `MUL` record sits at position 261 of both layouts. -/
example : RankPositionsMatch smallJointCapacities 0 261 261 := by
  refine ⟨.m (.inl .mul), 1, 5, by decide, by decide +kernel, ?_⟩
  simp only [planRankPosition, planRankSlot, planLayout, classPieces, smallJointSpans]
  rw [List.mergeSort_of_pairwise (by decide +kernel)]
  decide +kernel

end BinaryJoltQed.Piop.Integer
