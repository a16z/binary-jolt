import BinaryJoltQed.Piop.Stages.Configured.Cycle.Routers
import BinaryJoltQed.Piop.Stages.Ports.StraddleGroup
import BinaryJoltQed.Piop.Stages.Zicclsm.SlotsRoute

/-!
# The cycle routers of `RV64I_Zicclsm`

The native batch of `router.cycles` under mask 2 (`CycleRouterConfig.routers`): the RV64I
cells, one count cell `Cnt_P` per declared straddle family `P`, and the cell `Inc` when the load
family is declared. Each router's source table at the slot point `x` is the mask-2 source
`zicclsmSource` read at the mask-2 source slots `zicclsmSourceSlot` of `x`, the table that the
fold claims of `router.slots` read (`zicclsmSlotFold`):

* Variant: the RV64I source plus `Cnt_load` at source index `64 · 13` and `Cnt_store` at
  `64 · 14`, so its reading at `x_{0:10}` adds `eq(x_{0:10}, 64 · 13) Cnt_load` and
  `eq(x_{0:10}, 64 · 14) Cnt_store`;
* Memory: three words selected by `x_9 x_10`, `RamRead`, `RdPre` and, with the load family,
  `Inc`.

The verifier's source (`CycleRouterConfig.sourceValue`) is the reading at `r₃` of the source
table (`zicclsmSourceTable_mle`). A count of an absent family is zero
(`StraddleReading.AbsentCountsZero`), as in the reading of the decoded rows
(`ZicclsmAdmitted.readingOf_absentCountsZero`), so the verifier reads no count cell for it.

## Main definitions

* `zicclsmCycleConfig`: the mask-2 cells.
* `zicclsmCellTable`, `zicclsmSourceTable`: the cell tables and the source tables at `x`.
* `zicclsmCycleRouters`, `zicclsmCycleBatch`: the routers and their batch on the decoded rows.

## Main statements

* `zicclsmSourceTable_mle`: the source tables at `r₃` are the verifier's sources.
* `zicclsmCycleBatch_memberFacts`, `zicclsmCycleBatch_rounds`, `zicclsmCycleBatch_degree`.

## References

* `crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleVariantSymbolic`
  (`output_expression`, lines 142-155: the count terms) and `RouterCycleMemorySymbolic`
  (`output_expression`, lines 321-331: `Inc` with an occupied straddle load).
* `crates/binary-jolt-verifier/src/public/routes.rs::variant_count_weights` (lines 55-66).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice eqAt)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

/-! ## Readings of word-selected tables -/

section Reading

variable {n : ℕ}

/-- An indicator on the cube reads as the weight `eq(x, k)` of its index. -/
private theorem mleAt_point (x : Fin n → F128) (k : ℕ) (hk : k < 2 ^ n) (c : F128) :
    mleAt x (fun j => if j.val = k then c else 0) = c * eqAt x k := by
  have h (j : Fin (2 ^ n)) : j.val = k ↔ j = ⟨k, hk⟩ := by rw [Fin.ext_iff]
  simp [mleAt, eqAt, Nat.mod_eq_of_lt hk, h, mul_comm]

/-- **A word selected by the high bits of its index** reads as `eq(y, k)` times the word read
at the low part `x`. -/
private theorem mleAt_selectWord (x : Fin 6 → F128) (y : Fin n → F128) (k : ℕ) (hk : k < 2 ^ n)
    (word : Fin 64 → F128) :
    mleAt (Fin.append x y) (fun j =>
      (if (Tables.slice j 6 n).val = k then 1 else 0) * word (Tables.slice j 0 6)) =
      eqAt y k * mleAt x word := by
  let f := fun (a : Fin 64) (b : Fin (2 ^ n)) => (if b.val = k then 1 else 0) * word a
  change mleAt (Fin.append x y) (fun j => f (Tables.slice j 0 6) (Tables.slice j 6 n)) = _
  have hHigh (a : Fin 64) : mleAt y (f a) = eqAt y k * word a := by
    have := mleAt_point y k hk (word a)
    simp only [f, ite_mul, one_mul, zero_mul]
    rw [this, mul_comm]
  rw [mleAt_append_slice x y f]
  simp_rw [hHigh]
  exact mleAt_const_mul _ _ _

/-- **A one-bit choice of two words** reads as `eq(y, 0)` times the first word plus `eq(y, 1)`
times the second, each read at `x`. -/
private theorem mleAt_selectPair (x : Fin 6 → F128) (y : Fin 1 → F128) (a b : Fin 64 → F128) :
    mleAt (Fin.append x y) (fun j =>
      let u : F128 := Tables.ofBool ((Tables.slice j 6 1).val = 1)
      (1 + u) * a (Tables.slice j 0 6) + u * b (Tables.slice j 0 6)) =
      eqAt y 0 * mleAt x a + eqAt y 1 * mleAt x b := by
  rw [← mleAt_selectWord x y 0 (by decide), ← mleAt_selectWord x y 1 (by decide), ← mleAt_add]
  apply congrArg (mleAt _)
  funext j
  generalize Tables.slice j 6 1 = digit
  fin_cases digit <;> simp [Tables.ofBool, CharTwo.add_self_eq_zero]

end Reading

/-! ## The cells -/

variable (occ : ZicclsmOccupancy)

/-- The family of a straddle slot: slot `false` is the load family, slot `true` the store
family. -/
def slotFamily : Bool → Family
  | false => .load
  | true => .store

/-- **The mask-2 cells**: the count cells are the declared families, the count of slot `s`
at the Variant source index `64 · (13 + s)` (`VARIANT_COUNT_SOURCES`), `Inc` is a cell exactly
when the load family is declared, and the Memory word index has the two slots `x_9 x_10`.
`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::native_reads`
(lines 166-172) -/
def zicclsmCycleConfig : CycleRouterConfig where
  Count := OccupiedSlot occ
  countSource s := 64 * (13 + s.1.toNat)
  inc := occ.hasLoad
  memoryBits := 2

/-- **The counts of the absent families are zero**: the reading of the decoded rows gives an
absent family the zero count. -/
def StraddleReading.AbsentCountsZero {L : StageLayout} (R : StraddleReading L) : Prop :=
  ∀ s j, (occ.slot s).isSome = false → R.count (slotFamily s) j = 0

/-- The reading of the decoded rows gives each absent family the zero count. -/
theorem ZicclsmAdmitted.readingOf_absentCountsZero (adm : ZicclsmAdmitted) (rows : StraddleRows) :
    (adm.readingOf rows).AbsentCountsZero adm.occupancy := by
  intro s j h
  cases s <;>
    simp only [ZicclsmAdmitted.readingOf, slotFamily, ZicclsmOccupancy.records] <;>
    simp only [ZicclsmOccupancy.slot] at h <;> simp [h]

section Tables

variable (adm : ZicclsmAdmitted) (w : adm.layout.BitTable) (R : StraddleReading adm.layout)
  (x : Fin 17 → F128)

/-- A table on the 64 word bits and the cycles, read at the bit point `x_{0:6}`. -/
abbrev zicclsmWordAt (T : Fin 64 → Fin (2 ^ adm.layout.logT) → F128) :
    Fin (2 ^ adm.layout.logT) → F128 :=
  fun j => mleAt (slice x 0 6) fun a : Fin 64 => T a j

/-- A selector table on `b` index bits and the cycles, read at the slice `x_{l:l+b}`. -/
abbrev zicclsmSliceAt {b : ℕ} (l : ℕ) (T : Fin (2 ^ b) → Fin (2 ^ adm.layout.logT) → F128) :
    Fin (2 ^ adm.layout.logT) → F128 :=
  fun j => mleAt (slice x l b) fun a => T a j

/-- **The table of each mask-2 cell at the slot point `x`**: the RV64I cells at the slices of
`x` that `router.cycles` opens them at, `RamRead` on the history with the record increments
(`zicclsmRamRead`), the count of each declared family, and `Inc` at `x_{0:6}`.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleVariant`
(`derive_opening_points`, lines 263-295) and
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleMemory`
(`derive_opening_points`, lines 506-528) -/
def zicclsmCellTable : (zicclsmCycleConfig adm.occupancy).Cell → Fin (2 ^ adm.layout.logT) → F128
  | .inl (.word n) => zicclsmWordAt adm x (Tables.variantWord adm.widths (bitsField w) adm.pub n)
  | .inl .variantBits => zicclsmSliceAt adm x 0 (Tables.variantBits adm.widths (bitsField w))
  | .inl .variant => zicclsmSliceAt adm x 10 (Tables.variant adm.widths (bitsField w) adm.pub)
  | .inl .shiftKind => zicclsmSliceAt adm x 12 (Tables.shiftKind adm.widths (bitsField w) adm.pub)
  | .inl (.pos δ) => zicclsmSliceAt adm x (6 + 3 * δ.val) (Tables.posTable (bitsField w) δ)
  | .inl .ramRead => zicclsmWordAt adm x (zicclsmRamRead adm w R)
  | .inl .accessKind => zicclsmSliceAt adm x 11 (Tables.accessKind adm.widths (bitsField w) adm.pub)
  | .inl .keyKind => zicclsmSliceAt adm x 14 (Tables.keyKind adm.widths (bitsField w) adm.pub)
  | .inl .branch => Tables.branch adm.widths (bitsField w) adm.pub
  | .inl .shouldBranch => Tables.sbTable (bitsField w)
  | .inr (.inl s) => R.count (slotFamily s.1)
  | .inr (.inr _) => zicclsmWordAt adm x (Tables.incTable (bitsField w))

/-- **The source table of router `ρ` at `x`**: the mask-2 source read at the mask-2 source slots
of `x`, `y ↦ Source_ρ(x_src, y)`. -/
def zicclsmSourceTable (ρ : LaneRouter) : Fin (2 ^ adm.layout.logT) → F128 :=
  fun j => mleAt (fun i => x (zicclsmSourceSlot ρ i)) fun s => zicclsmSource adm w R ρ s j

end Tables

/-! ## The sources at `r₃` -/

section Source

variable {occ}

/-- A sum over the declared slots of a function that vanishes on the absent slots is its sum
over both slots. -/
private theorem sum_occupiedSlot (g : Bool → F128) (G : (zicclsmCycleConfig occ).Count → F128)
    (h : ∀ s, (occ.slot s).isSome = false → g s = 0) (hG : ∀ f, G f = g f.1) :
    ∑ f, G f = g true + g false := by
  rw [Finset.sum_congr rfl fun f _ => hG f]
  change ∑ s : {s : Bool // (occ.slot s).isSome = true}, g s.1 = _
  rw [← Finset.sum_subtype (Finset.univ.filter fun s => (occ.slot s).isSome = true) (by simp) g,
    Finset.sum_filter, Fintype.sum_bool]
  congr 1 <;> split_ifs with hs <;> first | rfl | exact (h _ (by simpa using hs)).symm

variable (adm : ZicclsmAdmitted) (w : adm.layout.BitTable) (R : StraddleReading adm.layout)
  (x : Fin 17 → F128) (r : Fin adm.layout.logT → F128)

/-- The verifier's source of router `ρ` at the true cells at `r`. -/
abbrev zicclsmTrueSource (ρ : LaneRouter) : F128 :=
  (zicclsmCycleConfig adm.occupancy).sourceValue x ρ fun k => mleAt r (zicclsmCellTable adm w R x k)

private theorem shift_mle :
    mleAt r (zicclsmSourceTable adm w R x .shift) = zicclsmTrueSource adm w R x r .shift := by
  have hPoint : (fun i => x (zicclsmSourceSlot .shift i)) = slice x 0 6 := by
    funext i; fin_cases i <;> rfl
  unfold zicclsmSourceTable
  rw [hPoint]
  rfl

private theorem branch_mle :
    mleAt r (zicclsmSourceTable adm w R x .branch) = zicclsmTrueSource adm w R x r .branch := by
  have hPoint : (fun i => x (zicclsmSourceSlot .branch i)) =
      Fin.append (slice x 0 6) (slice x 6 1) := by
    funext i; fin_cases i <;> rfl
  have hPair (j : Fin (2 ^ adm.layout.logT)) := mleAt_selectPair (slice x 0 6) (slice x 6 1)
    (fun a => Tables.ft adm.widths (bitsField w) adm.pub a j)
    (fun a => Tables.pcImm adm.widths (bitsField w) adm.pub a j)
  unfold zicclsmSourceTable
  rw [hPoint]
  simp only [zicclsmSource, Constraints.Run.sourceBits, Tables.LaneRouter.sourceBits, Tables.source,
    hPair, mleAt_add,
    mleAt_const_mul]
  rfl

private theorem compare_mle :
    mleAt r (zicclsmSourceTable adm w R x .compare) = zicclsmTrueSource adm w R x r .compare := by
  have hPoint : (fun i => x (zicclsmSourceSlot .compare i)) =
      Fin.append (slice x 0 6) (slice x 12 2) := by
    funext i; fin_cases i <;> rfl
  have hWord (n : Fin 3) (j : Fin (2 ^ adm.layout.logT)) :=
    mleAt_selectWord (slice x 0 6) (slice x 12 2) n.val (by omega) (fun a =>
      Tables.compareWord adm.widths (bitsField w) adm.pub n a j)
  have hOne : mleAt (Fin.append (slice x 0 6) (slice x 12 2)) (fun s =>
      if (Tables.slice s 6 2).val = 3 ∧ (Tables.slice s 0 6).val = 0 then 1 else 0) =
      eqAt (slice x 0 6) 0 * eqAt (slice x 12 2) 3 := by
    rw [mul_comm, ← one_mul (eqAt (slice x 0 6) 0), ← mleAt_point (slice x 0 6) 0 (by decide) 1,
      ← mleAt_selectWord _ _ 3 (by decide)]
    simp only [ite_mul, one_mul, zero_mul, ite_and]
  unfold zicclsmSourceTable
  rw [hPoint]
  simp only [zicclsmSource, Constraints.Run.sourceBits, Tables.LaneRouter.sourceBits, Tables.source]
  simp only [mleAt_add, mleAt_sum, hWord, hOne, mleAt_const_mul, mleAt_const]
  rw [Fin.sum_univ_three]
  rfl

/-- The Memory source under mask 2 is three words selected by the high bits of its index. -/
private theorem memory_shape (s : Fin (2 ^ (6 + 2))) (j : Fin (2 ^ adm.layout.logT)) :
    zicclsmSource adm w R .memory s j =
      (if (Tables.slice s 6 2).val = 0 then 1 else 0) *
          zicclsmRamRead adm w R (Tables.slice s 0 6) j +
        (if (Tables.slice s 6 2).val = 1 then 1 else 0) *
          Tables.rdPre adm.widths (bitsField w) adm.pub (Tables.slice s 0 6) j +
        (if (Tables.slice s 6 2).val = 2 then 1 else 0) *
          (if adm.occupancy.hasLoad then Tables.incTable (bitsField w) (Tables.slice s 0 6) j
            else 0) := by
  have hs : s.val < 256 := s.isLt
  have hq : (Tables.slice s 6 2).val = s.val / 64 := by
    show s.val / 2 ^ 6 % 2 ^ 2 = s.val / 64
    omega
  have hb : (Tables.slice s 0 6 : Fin 64) = ⟨s.val % 64, Nat.mod_lt _ (by norm_num)⟩ :=
    Fin.ext (by show s.val / 2 ^ 0 % 2 ^ 6 = s.val % 64; omega)
  have h4 : s.val / 64 = 0 ∨ s.val / 64 = 1 ∨ s.val / 64 = 2 ∨ s.val / 64 = 3 := by omega
  rcases h4 with h | h | h | h <;> cases hL : adm.occupancy.hasLoad <;>
    simp [zicclsmSource, hq, hb, h, hL]

private theorem memory_mle :
    mleAt r (zicclsmSourceTable adm w R x .memory) = zicclsmTrueSource adm w R x r .memory := by
  have hPoint : (fun i => x (zicclsmSourceSlot .memory i)) =
      Fin.append (slice x 0 6) (slice x 9 2) := by
    funext i; fin_cases i <;> rfl
  unfold zicclsmSourceTable
  rw [hPoint]
  change mleAt r (fun j => mleAt (Fin.append (slice x 0 6) (slice x 9 2) : Fin (6 + 2) → F128)
    fun s : Fin (2 ^ (6 + 2)) => zicclsmSource adm w R .memory s j) = _
  have hRam (j : Fin (2 ^ adm.layout.logT)) := mleAt_selectWord (slice x 0 6) (slice x 9 2) 0
    (by decide) fun a => zicclsmRamRead adm w R a j
  have hRd (j : Fin (2 ^ adm.layout.logT)) := mleAt_selectWord (slice x 0 6) (slice x 9 2) 1
    (by decide) fun a => Tables.rdPre adm.widths (bitsField w) adm.pub a j
  have hInc (j : Fin (2 ^ adm.layout.logT)) := mleAt_selectWord (slice x 0 6) (slice x 9 2) 2
    (by decide) fun a => Tables.incTable (bitsField w) a j
  simp only [zicclsmTrueSource, CycleRouterConfig.sourceValue]
  have hInc' : (zicclsmCycleConfig adm.occupancy).inc = adm.occupancy.hasLoad := rfl
  by_cases hL : adm.occupancy.hasLoad = true
  · simp only [memory_shape, hL, ite_true, mleAt_add, hRam, hRd, hInc, mleAt_const_mul, hInc',
      dite_true]
    rfl
  · simp only [memory_shape, hL, Bool.false_eq_true, ite_false, mul_zero, add_zero, mleAt_add,
      hRam, hRd, mleAt_const_mul, hInc', dite_false]
    rfl

variable {R} in
private theorem variant_mle (hR : R.AbsentCountsZero adm.occupancy) :
    mleAt r (zicclsmSourceTable adm w R x .variant) = zicclsmTrueSource adm w R x r .variant := by
  have hSplit : slice x 0 10 = Fin.append (slice x 0 6) (slice x 6 4) := by
    funext i; fin_cases i <;> rfl
  have hPoint : (fun i => x (zicclsmSourceSlot .variant i)) =
      Fin.append (slice x 0 6) (slice x 6 4) := by
    rw [← hSplit]; funext i; fin_cases i <;> rfl
  have hWord (n : Fin 8) (j : Fin (2 ^ adm.layout.logT)) :=
    mleAt_selectWord (slice x 0 6) (slice x 6 4) n.val (by omega) (fun a =>
      Tables.variantWord adm.widths (bitsField w) adm.pub n a j)
  have hAbsent (s : Bool) (hs : (adm.occupancy.slot s).isSome = false) :
      eqAt (slice x 0 10) (64 * (13 + s.toNat)) * mleAt r (R.count (slotFamily s)) = 0 := by
    rw [show R.count (slotFamily s) = fun _ => 0 from funext fun j => hR s j hs, mleAt_const,
      mul_zero]
  unfold zicclsmSourceTable
  rw [hPoint]
  simp only [zicclsmSource, Constraints.Run.sourceBits, Tables.LaneRouter.sourceBits, Tables.source]
  simp only [mleAt_add, mleAt_sum, hWord, mleAt_const_mul, mleAt_mul_const, mleAt_const,
    mleAt_point (Fin.append (slice x 0 6) (slice x 6 4)) 768 (by decide),
    mleAt_point (Fin.append (slice x 0 6) (slice x 6 4)) 832 (by decide),
    mleAt_point (Fin.append (slice x 0 6) (slice x 6 4)) 896 (by decide)]
  rw [← hSplit]
  simp only [zicclsmTrueSource, CycleRouterConfig.sourceValue]
  rw [sum_occupiedSlot (g := fun s => eqAt (slice x 0 10) (64 * (13 + s.toNat)) *
    mleAt r (R.count (slotFamily s))) (h := hAbsent)]
  · simp only [zicclsmCellTable, Bool.toNat_true, Bool.toNat_false, slotFamily,
      Nat.reduceAdd, Nat.reduceMul]
    ring
  · intro f
    rfl

/-- **The mask-2 source tables at `r₃` are the verifier's sources** at the true cells, when the
counts of the absent families are zero. -/
theorem zicclsmSourceTable_mle (hR : R.AbsentCountsZero adm.occupancy) (ρ : LaneRouter) :
    mleAt r (zicclsmSourceTable adm w R x ρ) = zicclsmTrueSource adm w R x r ρ := by
  cases ρ
  exacts [variant_mle adm w x r hR, shift_mle adm w R x r, memory_mle adm w R x r,
    compare_mle adm w R x r, branch_mle adm w R x r]

end Source

/-! ## The routers and their batch -/

variable {O : OracleBundle} (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- The straddle reading of the decoded rows. -/
abbrev zicclsmReadingOf (d : O.Data) : StraddleReading adm.layout :=
  adm.readingOf (adm.straddleRowsOf view d)

/-- **The cycle routers of `RV64I_Zicclsm`** on the committed data: the mask-2 cells and source
tables of the bit table and of the reading of the decoded rows, the reading that the fold claims
of `router.slots` use (`zicclsmSlotsNative`). -/
def zicclsmCycleRouters : CycleRouters O adm.layout.logT :=
  (zicclsmCycleConfig adm.occupancy).routers
    (fun d x => zicclsmCellTable adm (bitsOf d) (zicclsmReadingOf adm view d) x)
    (fun d x => zicclsmSourceTable adm (bitsOf d) (zicclsmReadingOf adm view d) x)
    fun d x r ρ => zicclsmSourceTable_mle adm (bitsOf d) (zicclsmReadingOf adm view d) x r
      (adm.readingOf_absentCountsZero _) ρ

/-- **The native batch of `router.cycles` for `RV64I_Zicclsm`.** -/
abbrev zicclsmCycleBatch :
    Batch O (CycleRoutersInput adm.layout.logT)
      (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell) :=
  (zicclsmCycleRouters adm view bitsOf).batch

/-- The member facts of the mask-2 native batch. -/
theorem zicclsmCycleBatch_memberFacts : (zicclsmCycleBatch adm view bitsOf).MemberFacts :=
  (zicclsmCycleRouters adm view bitsOf).batch_memberFacts

/-- The mask-2 native batch has the `t` cycle rounds. -/
theorem zicclsmCycleBatch_rounds : (zicclsmCycleBatch adm view bitsOf).rounds = adm.layout.logT :=
  rfl

/-- Every round of the mask-2 native batch has degree five. -/
theorem zicclsmCycleBatch_degree (j : Fin (zicclsmCycleBatch adm view bitsOf).rounds) :
    (zicclsmCycleBatch adm view bitsOf).degree j = 5 :=
  rfl

end BinaryJoltQed.Piop.Stages
