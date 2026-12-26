import BinaryJoltQed.Piop.Stages.Router.Cycles
import BinaryJoltQed.Piop.Stages.Router.Slots

/-!
# From the output claims of `router.slots` to the input claims of `router.cycles`

`router.slots` leaves the cycle point `r₁` of `spartan.outer`, the slot point `x` and five sent
folds, and claims that each sent fold is the fold `Fold_ρ(x)` of its router
(`routerSlotsStage_post`). Rust passes `r₁`, `x` and the five folds on to `router.cycles`
unchanged (`RouterSlotsOutput.cyclesInput`). This file proves that the output claims of
`router.slots` are the fold claims of `router.cycles` (`RouterFoldsHold`) at that input.

The fold of router `ρ` is the extension of the table
`Fold_ρ[s, h] = ∑_j eq(r₁, j) Source_ρ[s, j] Select_ρ[h, j]` at the source slots `x_src` and the
selector slots `x_sel` of `x`, so it is the cycle sum
`∑_j eq(r₁, j) · Source_ρ(x_src, j) · Select_ρ(x_sel, j)` (`slotFold_eq_sum`). The member of
`router.cycles` lists the selector factor as the product of its parts, each read at a slice of
`x`: the selector slots of Shift, Memory and Compare are the concatenation of the slices that
`Pos₀`, `Pos₁` and the kind table read, the selector slots of Variant are `x_{10:16}`, and Branch
has no selector slots. Reading a product of tables on slices of the index at a concatenated
point is the product of the readings (`mleAt_append_mul`, `mleAt_append_mul₃`).

The input claims of `router.cycles` also include that every chunk of the committed witness is
one-hot (`ChunksOneHot`). That is a claim about the witness, not one of the claims that
`router.slots` leaves: `routerCyclesStage_pre_of_slots_post` takes it as a hypothesis.

## Main definitions

* `RouterSlotsOutput.cyclesInput`: the input of `router.cycles` built from the output of
  `router.slots`.

## Main statements

* `slotFold_eq_sum`: the fold of a router is a cycle sum of its source and selector factors.
* `routerFoldsHold_of_post`: the output claims of `router.slots` are the fold claims of
  `router.cycles`.
* `routerCyclesStage_pre_of_slots_post`: with the one-hot claim, they give the input claims of
  the stage `router.cycles`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {admitted : Admitted}

/-- **The input of `router.cycles` built from the output of `router.slots`**: the cycle point
`r₁` of `spartan.outer`, the slot point `x` and the five sent folds, in router order. Rust reads
`r₁` from `spartan.outer` and `x` and the folds from the output of `router.slots`
(`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`, lines 106-120,
which reads `r₁` in `batch`, line 184, and `input_values`, lines 122-139); `router.slots` carries
the same `r₁` in its output record. -/
def RouterSlotsOutput.cyclesInput (z : RouterSlotsOutput admitted) :
    RouterCyclesInput admitted where
  r₁ := z.r₁
  x := z.x
  variantFold := z.folds.variant
  shiftFold := z.folds.shift
  memoryFold := z.folds.memory
  compareFold := z.folds.compare
  branchFold := z.folds.branch

/-! ## The fold as a cycle sum -/

/-- A two-part table that is a cycle sum of a product of a low table and a high table reads at
`(u, v)` as the cycle sum of the product of their readings. -/
private theorem twoPartValue_cycleSum {m n T : ℕ} (u : Fin m → F128) (v : Fin n → F128)
    (E : Fin T → F128) (S : Fin (2 ^ m) → Fin T → F128) (G : Fin (2 ^ n) → Fin T → F128) :
    twoPartValue u v (fun s h => ∑ j, E j * (S s j * G h j)) =
      ∑ j, E j * mleAt u (fun s => S s j) * mleAt v (fun h => G h j) := by
  have expand (j : Fin T) : E j * mleAt u (fun s => S s j) * mleAt v (fun h => G h j) =
      ∑ s, ∑ h, eq u (bits s) * eq v (bits h) * (E j * (S s j * G h j)) := by
    simp only [mleAt]
    rw [mul_assoc (E j), Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun _ _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp only [expand, twoPartValue, Finset.mul_sum]
  exact (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans Finset.sum_comm

variable (w : BitTable admitted) (r₁ : Fin admitted.logT → F128) (x : Fin 17 → F128)

/-- **The fold of router `ρ` is a cycle sum**:
`Fold_ρ(x) = ∑_j eq(r₁, j) · Source_ρ(x_src, j) · Select_ρ(x_sel, j)`, the source factor of the
member of `router.cycles` times the selector table read at the selector slots of `x`. Rust opens
the fold at `restriction_for(ρ, x)`, the source slots then the selector slots
(`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::derive_opening_points`,
lines 117-131). -/
theorem slotFold_eq_sum (ρ : LaneRouter) :
    slotFold admitted w r₁ x ρ = ∑ j, eqFactor r₁ j * sourceFactor w x ρ j *
      atAddress (Tables.select admitted.widths (fieldTable w) admitted.pub ρ)
        (fun i => x (ρ.selectSlot i)) j :=
  twoPartValue_cycleSum _ _ _ _ _

/-! ## The selector factors -/

/-- The selector slots of Variant are the slice `x_{10:16}` that `Variant` reads. -/
theorem variant_selectSlot : (fun i => x (LaneRouter.variant.selectSlot i)) = slice x 10 6 := by
  refine funext fun (i : Fin 6) => ?_
  fin_cases i <;> rfl

/-- The selector slots of Shift are the slices `x_{6:9}`, `x_{9:12}` and `x_{12:15}` that `Pos₀`,
`Pos₁` and `ShiftKind` read. -/
theorem shift_selectSlot : (fun i => x (LaneRouter.shift.selectSlot i)) =
    Fin.append (Fin.append (slice x 6 3) (slice x 9 3)) (slice x 12 3) := by
  refine funext fun (i : Fin 9) => ?_
  fin_cases i <;> rfl

/-- The selector slots of Memory are the slices `x_{6:9}` and `x_{11:15}` that `Pos₀` and
`AccessKind` read. -/
theorem memory_selectSlot : (fun i => x (LaneRouter.memory.selectSlot i)) =
    Fin.append (slice x 6 3) (slice x 11 4) := by
  refine funext fun (i : Fin 7) => ?_
  fin_cases i <;> rfl

/-- The selector slots of Compare are the slices `x_{6:9}`, `x_{9:12}` and `x_{14:17}` that
`Pos₀`, `Pos₁` and `KeyKind` read. -/
theorem compare_selectSlot : (fun i => x (LaneRouter.compare.selectSlot i)) =
    Fin.append (Fin.append (slice x 6 3) (slice x 9 3)) (slice x 14 3) := by
  refine funext fun (i : Fin 9) => ?_
  fin_cases i <;> rfl

/-- The selector table of router `ρ` read at the selector slots of `x`, on the cycles. -/
def selectFactor (ρ : LaneRouter) : Fin (2 ^ admitted.logT) → F128 :=
  atAddress (Tables.select admitted.widths (fieldTable w) admitted.pub ρ)
    (fun i => x (ρ.selectSlot i))

/-- **The Variant selector factor** is `Variant(x_{10:16}, ·)`. -/
theorem selectFactor_variant (j : Fin (2 ^ admitted.logT)) : selectFactor w x .variant j =
    atAddress (Tables.variant admitted.widths (fieldTable w) admitted.pub) (slice x 10 6) j :=
  congrArg (fun u => atAddress (Tables.select admitted.widths (fieldTable w) admitted.pub .variant)
    u j) (variant_selectSlot x)

/-- **The Shift selector factor** is
`Pos₀(x_{6:9}, ·) · Pos₁(x_{9:12}, ·) · ShiftKind(x_{12:15}, ·)`.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleShift` -/
theorem selectFactor_shift (j : Fin (2 ^ admitted.logT)) : selectFactor w x .shift j =
    posFactor w x 0 j * posFactor w x 1 j *
      atAddress (Tables.shiftKind admitted.widths (fieldTable w) admitted.pub) (slice x 12 3) j :=
  (congrArg (fun u => atAddress (Tables.select admitted.widths (fieldTable w) admitted.pub .shift)
    u j) (shift_selectSlot x)).trans
    (mleAt_append_mul₃ _ _ _ (fun a => Tables.posTable (fieldTable w) 0 a j)
      (fun a => Tables.posTable (fieldTable w) 1 a j)
      (fun a => Tables.shiftKind admitted.widths (fieldTable w) admitted.pub a j))

/-- **The Memory selector factor** is `Pos₀(x_{6:9}, ·) · AccessKind(x_{11:15}, ·)`.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleMemory` -/
theorem selectFactor_memory (j : Fin (2 ^ admitted.logT)) : selectFactor w x .memory j =
    posFactor w x 0 j *
      atAddress (Tables.accessKind admitted.widths (fieldTable w) admitted.pub) (slice x 11 4) j :=
  (congrArg (fun u => atAddress (Tables.select admitted.widths (fieldTable w) admitted.pub .memory)
    u j) (memory_selectSlot x)).trans
    (mleAt_append_mul _ _ (fun a => Tables.posTable (fieldTable w) 0 a j)
      (fun a => Tables.accessKind admitted.widths (fieldTable w) admitted.pub a j))

/-- **The Compare selector factor** is
`Pos₀(x_{6:9}, ·) · Pos₁(x_{9:12}, ·) · KeyKind(x_{14:17}, ·)`.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleCompare` -/
theorem selectFactor_compare (j : Fin (2 ^ admitted.logT)) : selectFactor w x .compare j =
    posFactor w x 0 j * posFactor w x 1 j *
      atAddress (Tables.keyKind admitted.widths (fieldTable w) admitted.pub) (slice x 14 3) j :=
  (congrArg (fun u => atAddress (Tables.select admitted.widths (fieldTable w) admitted.pub .compare)
    u j) (compare_selectSlot x)).trans
    (mleAt_append_mul₃ _ _ _ (fun a => Tables.posTable (fieldTable w) 0 a j)
      (fun a => Tables.posTable (fieldTable w) 1 a j)
      (fun a => Tables.keyKind admitted.widths (fieldTable w) admitted.pub a j))

/-- **The Branch selector factor** is `Branch · SB`: Branch has no selector slots, so its
selector table is read at the empty point.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleBranch` -/
theorem selectFactor_branch (j : Fin (2 ^ admitted.logT)) : selectFactor w x .branch j =
    Tables.branch admitted.widths (fieldTable w) admitted.pub j * Tables.sbTable (fieldTable w) j :=
  mleAt_const _ _

/-- **The summand of the fold is the summand of the member**: `eq(r₁, j)` times the source factor
times the selector factor is the product of the factors of the member of router `ρ` in
`router.cycles` at the cycle `j`. -/
theorem summand_eq_routerFactors (c : RouterCyclesInput admitted) (ρ : LaneRouter)
    (j : Fin (2 ^ admitted.logT)) :
    eqFactor c.r₁ j * sourceFactor w c.x ρ j * selectFactor w c.x ρ j =
      ((routerFactors c w ρ).map fun f => f j).prod := by
  cases ρ <;>
    simp only [routerFactors, variantFactors, shiftFactors, memoryFactors, compareFactors,
      branchFactors, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one,
      selectFactor_variant, selectFactor_shift, selectFactor_memory, selectFactor_compare,
      selectFactor_branch, mul_assoc]

/-! ## The seam -/

/-- The folds with value `v ρ` have the fold `v ρ` at router `ρ`. -/
private theorem RouterSlotsFolds.get_ofFn_apply (v : LaneRouter → F128) (ρ : LaneRouter) :
    (RouterSlotsFolds.ofFn v).get ρ = v ρ := by
  cases ρ <;> rfl

/-- **The output claims of `router.slots` are the fold claims of `router.cycles`**: if each sent
fold is the fold `Fold_ρ(x)` of its router (`routerSlotsStage_post`), then at the input
`z.cyclesInput` each claimed fold is the cycle sum of the product of its member's factors. -/
theorem routerFoldsHold_of_post (z : RouterSlotsOutput admitted)
    (post : z.folds = slotTrueFolds admitted w z.r₁ z.x) : RouterFoldsHold z.cyclesInput w := by
  have fold (ρ : LaneRouter) : z.cyclesInput.fold ρ =
      ∑ j, ((routerFactors z.cyclesInput w ρ).map fun f => f j).prod := by
    have h : z.cyclesInput.fold ρ = slotFold admitted w z.r₁ z.x ρ := by
      rw [show z.cyclesInput.fold ρ = z.folds.get ρ by cases ρ <;> rfl, post]
      exact RouterSlotsFolds.get_ofFn_apply _ ρ
    exact h.trans ((slotFold_eq_sum w z.r₁ z.x ρ).trans
      (Finset.sum_congr rfl fun j _ => summand_eq_routerFactors w z.cyclesInput ρ j))
  exact ⟨fold .variant, fold .shift, fold .memory, fold .compare, fold .branch⟩

variable {O : OracleBundle} (bitsOf : O.Data → BitTable admitted)

/-- **The seam from `router.slots` into `router.cycles`**: the output claims of `router.slots`,
with the claim that every chunk of the committed witness is one-hot, are the input claims of
`router.cycles` at `z.cyclesInput`. The one-hot claim is not a claim of `router.slots`; it is a
fact about the witness that the composition supplies. -/
theorem routerCyclesStage_pre_of_slots_post (z : RouterSlotsOutput admitted) (d : O.Data)
    (post : (routerSlotsStage admitted bitsOf).Post z d)
    (oneHot : ChunksOneHot admitted.widths (fieldTable (bitsOf d))) :
    (routerCyclesStage admitted bitsOf).Pre z.cyclesInput d :=
  (routerCyclesStage_pre bitsOf z.cyclesInput d).mpr
    ⟨routerFoldsHold_of_post (bitsOf d) z ((routerSlotsStage_post admitted bitsOf z d).mp post),
      oneHot⟩

end BinaryJoltQed.Piop.Stages
