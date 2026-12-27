import BinaryJoltQed.Piop.Stages.Router.SlotsRoute
import BinaryJoltQed.Piop.Stages.Spartan.Lane

/-!
# The route algebra of `router.slots` for any slot geometry and routes

The facts of `Router/SlotsRoute.lean`, stated once for any slot geometry and any routed witness,
so that each configuration of `router.slots` is one instance. A router's geometry is a source
slot map `src` and a selector slot map `sel` into the 17 coordinates of the slot point with
disjoint images (Rust `source_slots_for` and `selector_slots_for`,
`crates/binary-jolt-verifier/src/public/routes.rs:305-314`); the slots outside both are idle. A
routed witness is the sum of the router contributions `Route_ρ[c, s, h] S_ρ[s, j] H_ρ[h, j]` plus
the constant one of the control column. For such a witness the lane factors satisfy the paper's
slot-routing identity `eq:piop-2a`,

`c_A A + c_B B′ + C″ + θ⁴ eq(ρ₁, 1) = ∑_u ∑_ρ W_ρ(u) Fold_ρ(u)`,

and the route weight `W_ρ` and the fold `Fold_ρ` are multilinear in the slot point. The lane
side of the identity, which reads no router (`laneClaim_eq_columnSum`, the control-column weight
`laneWeight_controlColumn`, its cancellation `cycleSum_remove_control` and the sum
transpositions `sum_routers_out`, `sum_cycles_inside`), is stated once in
`Router/SlotsRoute.lean` and used here.

## Main definitions

* `slotPadAt`, `slotIdleOf`, `slotWeightOf`, `slotFoldOf`, with their cube tables: the padded
  point, the idle factor, the route weight and the fold of one router of a slot geometry.
* `routedWitnessOf`, `routeCoeffOf`, `routerFoldOf`: the routed witness, the coefficients of the
  route weight and the fold table of any routes, sources and selectors.

## Main statements

* `mleAt_slotWeightOf`, `mleAt_slotFoldOf`: the weight and the fold are multilinear.
* `sum_slotWeightOf_mul_slotFoldOf`: the cube sum of one router samples its fold.
* `slotRouting_of_routes`: the slot-routing identity of any routes.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt laneWeight)
open BinaryJoltQed.Protocol.Encoding (theta weight)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)

/-! ## The route algebra of one slot geometry -/

section Geometry

variable {n m : ℕ} (src : Fin n → Fin 17) (sel : Fin m → Fin 17)

/-- **The padded point** of a source index `s` and a selector index `h`: the bits of `s` on the
source slots `src`, the bits of `h` on the selector slots `sel` and zero elsewhere. -/
def slotPadAt (s : Fin (2 ^ n)) (h : Fin (2 ^ m)) : Fin 17 → F128 :=
  Function.extend (Fin.append src sel) (Fin.append (bits s) (bits h)) fun _ => 0

/-- **The idle factor** `∏_j (1 + x_j)` over the slots `j` that neither map reads. -/
def slotIdleOf (x : Fin 17 → F128) : F128 :=
  ∏ j, if ∃ i, Fin.append src sel i = j then 1 else 1 + x j

/-- **The route weight** of a router with coefficients `coeff`:
`Idle(x) ∑_{c,s,h} coeff[c, s, h] eq(x_src, s) eq(x_sel, h)`. -/
def slotWeightOf (coeff : Fin 448 → Fin (2 ^ n) → Fin (2 ^ m) → F128) (x : Fin 17 → F128) :
    F128 :=
  slotIdleOf src sel x * ∑ col, ∑ s, ∑ h, coeff col s h *
    eq (fun i => x (src i)) (bits s) * eq (fun i => x (sel i)) (bits h)

/-- **The fold** of a router with table `F`: the extension of `F` read at the source slots of `x`,
then at its selector slots. -/
def slotFoldOf (F : Fin (2 ^ n) → Fin (2 ^ m) → F128) (x : Fin 17 → F128) : F128 :=
  twoPartValue (fun i => x (src i)) (fun i => x (sel i)) F

/-- The route weight on the cube. -/
def slotWeightTableOf (coeff : Fin 448 → Fin (2 ^ n) → Fin (2 ^ m) → F128) :
    Fin (2 ^ 17) → F128 :=
  fun k => slotWeightOf src sel coeff (bits k)

/-- The fold on the cube. -/
def slotFoldTableOf (F : Fin (2 ^ n) → Fin (2 ^ m) → F128) : Fin (2 ^ 17) → F128 :=
  fun k => slotFoldOf src sel F (bits k)

variable {src sel} (inj : Function.Injective (Fin.append src sel))
include inj

/-- The padded point reads `s` on the source slots and `h` on the selector slots. -/
theorem slotPadAt_slots (s : Fin (2 ^ n)) (h : Fin (2 ^ m)) :
    (fun i => slotPadAt src sel s h (src i)) = bits s ∧
      (fun i => slotPadAt src sel s h (sel i)) = bits h := by
  have read := inj.extend_apply (Fin.append (bits s) (bits h)) (fun _ => (0 : F128))
  refine ⟨funext fun i => ?_, funext fun i => ?_⟩
  · simpa only [slotPadAt, Fin.append_left] using read (Fin.castAdd _ i)
  · simpa only [slotPadAt, Fin.append_right] using read (Fin.natAdd _ i)

/-- **One equality weight at the padded point** is the idle factor times the equality weights at
the source and selector slots. -/
theorem eq_slotPadAt (x : Fin 17 → F128) (s : Fin (2 ^ n)) (h : Fin (2 ^ m)) :
    eq x (slotPadAt src sel s h) = slotIdleOf src sel x *
      (eq (fun i => x (src i)) (bits s) * eq (fun i => x (sel i)) (bits h)) := by
  rw [slotPadAt, eq_extend_zero inj, slotIdleOf]
  congr 1
  unfold eq
  rw [Fin.prod_univ_add]
  simp only [Function.comp_apply, Fin.append_left, Fin.append_right]

/-- **The route weight is a sum of equality weights at the padded points**. -/
theorem slotWeightOf_eq_sum (coeff : Fin 448 → Fin (2 ^ n) → Fin (2 ^ m) → F128)
    (x : Fin 17 → F128) :
    slotWeightOf src sel coeff x =
      ∑ col, ∑ s, ∑ h, coeff col s h * eq (slotPadAt src sel s h) x := by
  rw [slotWeightOf, Finset.mul_sum]
  refine Finset.sum_congr rfl fun col _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun h _ => ?_
  rw [show eq (slotPadAt src sel s h) x = eq x (slotPadAt src sel s h) from
    Finset.prod_congr rfl fun _ _ => by ring, eq_slotPadAt inj]
  ring

/-- **The route weight is multilinear in the slot point**. -/
theorem mleAt_slotWeightOf (coeff : Fin 448 → Fin (2 ^ n) → Fin (2 ^ m) → F128)
    (x : Fin 17 → F128) :
    mleAt x (slotWeightTableOf src sel coeff) = slotWeightOf src sel coeff x := by
  have table : slotWeightTableOf src sel coeff = fun k =>
      ∑ col, ∑ s, ∑ h, coeff col s h * eq (slotPadAt src sel s h) (bits k) :=
    funext fun k => slotWeightOf_eq_sum inj coeff (bits k)
  simp only [table, slotWeightOf_eq_sum inj, mleAt_sum, mleAt_const_mul, mleAt_eq]

omit inj in
/-- The fold as a polynomial in the 17 slot variables. -/
theorem eval_rename_slotFold (F : Fin (2 ^ n) → Fin (2 ^ m) → F128) (x : Fin 17 → F128) :
    eval x (rename (Fin.append src sel) (MLE (twoPart F))) = slotFoldOf src sel F x := by
  rw [eval_rename, eval_MLE_twoPart]
  simp only [Function.comp_apply, Fin.append_left, Fin.append_right]
  rfl

/-- **The fold is multilinear in the slot point**. -/
theorem mleAt_slotFoldOf (F : Fin (2 ^ n) → Fin (2 ^ m) → F128) (x : Fin 17 → F128) :
    mleAt x (slotFoldTableOf src sel F) = slotFoldOf src sel F x := by
  have ext := eval_eq_mleAt_of_degreeOf_le_one (rename (Fin.append src sel) (MLE (twoPart F)))
    (degreeOf_rename_le_of_injective inj _ (MLE_degreeOf _)) x
  simp only [eval_rename_slotFold] at ext
  exact ext.symm

/-- **The fold at a padded point** is the entry of its table. -/
theorem slotFoldOf_slotPadAt (F : Fin (2 ^ n) → Fin (2 ^ m) → F128) (s : Fin (2 ^ n))
    (h : Fin (2 ^ m)) : slotFoldOf src sel F (slotPadAt src sel s h) = F s h := by
  rw [slotFoldOf, (slotPadAt_slots inj s h).1, (slotPadAt_slots inj s h).2, ← mleAt_mleAt,
    mleAt_bits, mleAt_bits]

/-- **The cube sum of one router** samples its fold at the padded points:
`∑_u W(u) Fold(u) = ∑_{c,s,h} coeff[c, s, h] F[s, h]`. -/
theorem sum_slotWeightOf_mul_slotFoldOf (coeff : Fin 448 → Fin (2 ^ n) → Fin (2 ^ m) → F128)
    (F : Fin (2 ^ n) → Fin (2 ^ m) → F128) :
    ∑ k, slotWeightTableOf src sel coeff k * slotFoldTableOf src sel F k =
      ∑ col, ∑ s, ∑ h, coeff col s h * F s h := by
  simp only [← slotFoldOf_slotPadAt inj F, ← mleAt_slotFoldOf inj F, slotWeightTableOf,
    slotWeightOf_eq_sum inj, mleAt, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun col _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  exact Finset.sum_comm

end Geometry

/-! ## The slot-routing identity of any routes -/

section Routes

variable {nB : LaneRouter → ℕ} (src : (ρ : LaneRouter) → Fin (nB ρ) → Fin 17) {T : ℕ}
  (route : (ρ : LaneRouter) → Fin 448 → Fin (2 ^ nB ρ) → Fin (2 ^ ρ.selectBits) → Bool)
  (S : (ρ : LaneRouter) → Fin (2 ^ nB ρ) → Fin (2 ^ T) → F128)
  (H : (ρ : LaneRouter) → Fin (2 ^ ρ.selectBits) → Fin (2 ^ T) → F128)

/-- **The routed witness** of the routes `route` with sources `S` and selectors `H`:
`Z[c, j] + [c = 1] = ∑_ρ ∑_{s,h} Route_ρ[c, s, h] S_ρ[s, j] H_ρ[h, j]`. -/
def routedWitnessOf (col : Fin 448) (j : Fin (2 ^ T)) : F128 :=
  (∑ ρ, ∑ s, ∑ h, Tables.ofBool (route ρ col s h) * S ρ s j * H ρ h j) +
    if col.val = Lane.controlResidualColumn then 1 else 0

/-- The coefficient `Route_ρ[c, s, h] · w(c)` of the route weight. -/
def routeCoeffOf (ρ₁ : Fin 6 → F128) (c : Fin 2 → F128) (ρ : LaneRouter) (col : Fin 448)
    (s : Fin (2 ^ nB ρ)) (h : Fin (2 ^ ρ.selectBits)) : F128 :=
  Tables.ofBool (route ρ col s h) * laneWeight ρ₁ (c 0) (c 1) theta col.val

/-- The fold table `Fold_ρ[s, h] = ∑_j eq(r₁, j) S_ρ[s, j] H_ρ[h, j]`. -/
def routerFoldOf (r₁ : Fin T → F128) (ρ : LaneRouter) (s : Fin (2 ^ nB ρ))
    (h : Fin (2 ^ ρ.selectBits)) : F128 :=
  ∑ j, eq r₁ (bits j) * (S ρ s j * H ρ h j)

/-- **The slot-routing identity of any routes**: for source slot maps `src` that are disjoint
from the selector slots of each router, the lane factors of the routed witness of any routes
satisfy `c_A A + c_B B′ + C″ + θ⁴ eq(ρ₁, 1) = ∑_u ∑_ρ W_ρ(u) Fold_ρ(u)`. -/
theorem slotRouting_of_routes
    (inj : ∀ ρ, Function.Injective (Fin.append (src ρ) ρ.selectSlot))
    (ρ₁ : Fin 6 → F128) (r₁ : Fin T → F128) (c : Fin 2 → F128) :
    slotClaim ρ₁ c (laneTrueValues (routedWitnessOf route S H) ρ₁ r₁) =
      ∑ k, ∑ ρ, slotWeightTableOf (src ρ) ρ.selectSlot (routeCoeffOf route ρ₁ c ρ) k *
        slotFoldTableOf (src ρ) ρ.selectSlot (routerFoldOf S H r₁ ρ) k := by
  rw [Finset.sum_comm]
  refine Eq.trans ?_ (Finset.sum_congr rfl fun ρ _ =>
    (sum_slotWeightOf_mul_slotFoldOf (inj ρ) _ _).symm)
  rw [slotClaim, ← laneWeight_controlColumn ρ₁ (c 0) (c 1)]
  refine (congrArg (· + _) (laneClaim_eq_columnSum _ ρ₁ r₁ (c 0) (c 1))).trans ?_
  refine (cycleSum_remove_control r₁ (fun col => laneWeight ρ₁ (c 0) (c 1) theta col.val)
    (fun col j => ∑ ρ, ∑ s, ∑ h, Tables.ofBool (route ρ col s h) * S ρ s j * H ρ h j)).trans ?_
  rw [sum_routers_out]
  refine Finset.sum_congr rfl fun ρ _ => ?_
  rw [sum_cycles_inside]
  rfl

end Routes

end BinaryJoltQed.Piop.Stages
