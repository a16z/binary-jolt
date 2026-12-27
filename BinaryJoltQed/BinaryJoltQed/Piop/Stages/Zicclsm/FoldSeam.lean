import BinaryJoltQed.Piop.Stages.Router.ToCycles
import BinaryJoltQed.Piop.Stages.Zicclsm.CycleRouters

/-!
# The fold claims of `router.slots` are the fold claims of `router.cycles` under mask 2

`router.slots` claims that each sent fold is the mask-2 fold `Fold_ρ(x)` of its router
(`zicclsmSlotFold`), and `router.cycles` claims that each fold is the cycle sum of the product of
its member's factors (`CycleRouters.FoldsHold`). Rust passes the slot point `x` and the five
folds on unchanged and reads `r₁` from `spartan.outer`
(`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`, lines 106-120).

The fold is the extension of `Fold_ρ[s, h] = ∑_j eq(r₁, j) Source_ρ[s, j] Select_ρ[h, j]` at the
mask-2 source slots and the selector slots of `x`, so it is the cycle sum
`∑_j eq(r₁, j) · Source_ρ(x_src, j) · Select_ρ(x_sel, j)` (`zicclsmSlotFold_eq_sum`). The source
factor is the source table of the mask-2 cycle routers (`zicclsmSourceTable`) by definition. The
selector slots are those of RV64I, so each selector factor splits into the selector cells that
the member of `router.cycles` lists, as in RV64I (`zicclsmSelect_eq_prod`).

## Main statements

* `zicclsmSlotFold_eq_sum`: the mask-2 fold is a cycle sum of the source and selector factors.
* `zicclsmSelect_eq_prod`: each selector factor is the product of the member's selector cells.
* `zicclsmCycleRouters_foldsHold_iff`: the fold claims of `router.cycles` are the fold claims of
  `router.slots` at the same cycle point, slot point and folds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- A two-part table that is a cycle sum of a weighted product of a low and a high table reads at
`(u, v)` as the cycle sum of the weighted product of their readings. -/
theorem twoPartValue_weightedSum {m n T : ℕ} (u : Fin m → F128) (v : Fin n → F128)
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

variable (adm : ZicclsmAdmitted) (w : adm.layout.BitTable) (R : StraddleReading adm.layout)
  (r₁ : Fin adm.layout.logT → F128) (x : Fin 17 → F128)

/-- **The mask-2 fold of router `ρ` is a cycle sum**:
`Fold_ρ(x) = ∑_j eq(r₁, j) · Source_ρ(x_src, j) · Select_ρ(x_sel, j)`, with the mask-2 source
table at `x` and the selector table read at the selector slots of `x`. Rust opens the fold at
`restriction_for(ρ, x)`, the source slots then the selector slots
(`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::derive_opening_points`,
lines 117-131). -/
theorem zicclsmSlotFold_eq_sum (ρ : LaneRouter) :
    zicclsmSlotFold adm w R r₁ x ρ = ∑ j, eq r₁ (bits j) * zicclsmSourceTable adm w R x ρ j *
      mleAt (fun i => x (ρ.selectSlot i))
        (fun h => Tables.select adm.widths (bitsField w) adm.pub ρ h j) :=
  twoPartValue_weightedSum _ _ _ _ _

/-- **Each mask-2 selector factor is the product of the member's selector cells**: Variant
`Variant(x_{10:16}, ·)`, Shift `Pos₀ Pos₁ ShiftKind`, Memory `Pos₀ AccessKind`, Compare
`Pos₀ Pos₁ KeyKind` and Branch `Branch SB`, each cell read at the slice of `x` that
`router.cycles` opens it at.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleVariant`
(`derive_opening_points`, lines 263-295) -/
theorem zicclsmSelect_eq_prod (ρ : LaneRouter) (j : Fin (2 ^ adm.layout.logT)) :
    mleAt (fun i => x (ρ.selectSlot i))
        (fun h => Tables.select adm.widths (bitsField w) adm.pub ρ h j) =
      (((zicclsmCycleConfig adm.occupancy).selectors ρ).map
        fun k => zicclsmCellTable adm w R x k j).prod := by
  cases ρ
  · rw [variant_selectSlot x]
    exact (mul_one _).symm
  · rw [shift_selectSlot x]
    refine (mleAt_append_mul₃ _ _ _ (fun a => Tables.posTable (bitsField w) 0 a j)
      (fun a => Tables.posTable (bitsField w) 1 a j)
      (fun a => Tables.shiftKind adm.widths (bitsField w) adm.pub a j)).trans ?_
    simp only [CycleRouterConfig.selectors, List.map_cons, List.map_nil, List.prod_cons,
      List.prod_nil, mul_one, mul_assoc]
    rfl
  · rw [memory_selectSlot x]
    refine (mleAt_append_mul _ _ (fun a => Tables.posTable (bitsField w) 0 a j)
      (fun a => Tables.accessKind adm.widths (bitsField w) adm.pub a j)).trans ?_
    simp only [CycleRouterConfig.selectors, List.map_cons, List.map_nil, List.prod_cons,
      List.prod_nil, mul_one]
    rfl
  · rw [compare_selectSlot x]
    refine (mleAt_append_mul₃ _ _ _ (fun a => Tables.posTable (bitsField w) 0 a j)
      (fun a => Tables.posTable (bitsField w) 1 a j)
      (fun a => Tables.keyKind adm.widths (bitsField w) adm.pub a j)).trans ?_
    simp only [CycleRouterConfig.selectors, List.map_cons, List.map_nil, List.prod_cons,
      List.prod_nil, mul_one, mul_assoc]
    rfl
  · refine (mleAt_const _ _).trans ?_
    simp only [CycleRouterConfig.selectors, List.map_cons, List.map_nil, List.prod_cons,
      List.prod_nil, mul_one]
    rfl

variable {O : OracleBundle} (view : TableView adm.layout O) (bitsOf : O.Data → adm.layout.BitTable)

/-- **The fold claims of `router.cycles` are the fold claims of `router.slots`**: at a cycle
input `c`, each claimed fold is the cycle sum of its member's factors exactly when it is the
mask-2 fold `Fold_ρ(x)` at the cycle point `r₁` and slot point `x` of `c`, on the reading of the
decoded rows that both stages use. -/
theorem zicclsmCycleRouters_foldsHold_iff (c : CycleRoutersInput adm.layout.logT) (d : O.Data) :
    (zicclsmCycleRouters adm view bitsOf).FoldsHold c d ↔
      ∀ ρ, c.fold ρ = zicclsmSlotFold adm (bitsOf d) (zicclsmReadingOf adm view d) c.r₁ c.x ρ := by
  refine forall_congr' fun ρ => iff_of_eq (congrArg (c.fold ρ = ·) ?_)
  rw [zicclsmSlotFold_eq_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [zicclsmSelect_eq_prod adm (bitsOf d) (zicclsmReadingOf adm view d), mul_assoc]
  simp only [CycleRouters.factors, List.map_cons, List.prod_cons, List.map_map]
  rfl

end BinaryJoltQed.Piop.Stages
