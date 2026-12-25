import BinaryJoltQed.Piop.Stages.Window

/-!
# Products of tables on a member's window

Many members of a batch are products of the multilinear extensions of a few tables, and the
tables are often given on the Boolean cube `{0,1}ⁿ` of all the batch's rounds. A member whose
window does not cover all rounds is a polynomial in the window's variables only. It reads each
table at the Boolean point that agrees with its variables on the window and is `0` on the idle
rounds (`MemberWindow.pad`). This file defines that product and proves the three facts about it
that an instance of `Batch.MemberFacts` asks: its degree, its sum over the cube and its value at
the member's point.

## Main definitions

* `MemberWindow.pad`, `MemberWindow.padPoint`: a Boolean point or a field point of the window,
  extended by `0` on the idle rounds.
* `MemberWindow.tableProduct`: the product `∏_i T̃_i` of the multilinear extensions of tables on
  the batch's cube, read on the window.

## Main statements

* `MemberWindow.mem_idle_range`: a round is idle for a window of consecutive rounds exactly when
  it comes before or after the window.
* `MemberWindow.degreeOf_tableProduct_le`: each variable has degree at most the number of tables.
* `MemberWindow.cubeSum_tableProduct`: if the product of the tables vanishes at every Boolean
  point with an idle coordinate `1`, the sum over the window's cube is the sum over the batch's.
* `MemberWindow.eval_tableProduct`: at a point `u` of the window, the product is the product of
  the tables' extensions at `padPoint u`, the batch point that is `u` on the window and `0` on the
  idle rounds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.MemberWindow

open MvPolynomial
open Verifier.Transcript (F128)

variable {n : ℕ} (w : MemberWindow n)

/-- **The Boolean point of the batch's cube** that is `y` on the window and `0` on the idle
rounds. -/
def pad (y : Fin w.len → Fin 2) : Fin n → Fin 2 :=
  Function.extend w.coords y 0

/-- **The batch point** that is `u` on the window and `0` on the idle rounds, at which the idle
factor is one. -/
def padPoint (u : Fin w.len → F128) : Fin n → F128 :=
  Function.extend w.coords u 0

/-- **The product of tables on the window**: `∏_i T̃_i`, where `T̃_i` is the multilinear extension,
in the window's variables, of the table `T_i` of the batch's cube read at the points `pad y`. -/
def tableProduct {ι : Type} [Fintype ι] (T : ι → (Fin n → Fin 2) → F128) :
    MvPolynomial (Fin w.len) F128 :=
  ∏ i, MLE fun y => T i (w.pad y)

/-- A round is idle for the window of `len` rounds from round `offset` exactly when it comes
before the window or after it. -/
theorem mem_idle_range {offset len : ℕ} {fits : offset + len ≤ n} {j : Fin n} :
    j ∈ (range offset len fits).idle ↔ j.val < offset ∨ offset + len ≤ j.val := by
  rw [mem_idle]
  refine ⟨fun h => by_contra fun hj => h ⟨j.val - offset, by change _ < len; omega⟩
    (Fin.ext (by change offset + (j.val - offset) = j.val; omega)), ?_⟩
  rintro h k rfl
  have : k.val < len := k.isLt
  change offset + k.val < offset ∨ offset + len ≤ offset + k.val at h
  omega

/-- The padded point reads `y` on the window. -/
theorem pad_coords (y : Fin w.len → Fin 2) (k : Fin w.len) : w.pad y (w.coords k) = y k :=
  w.injective.extend_apply y 0 k

/-- The padded point is `0` on the idle rounds. -/
theorem pad_idle (y : Fin w.len → Fin 2) {j : Fin n} (hj : j ∈ w.idle) : w.pad y j = 0 :=
  Function.extend_apply' _ _ _ fun ⟨k, hk⟩ => (w.mem_idle.mp hj) k hk

/-- The padded field point reads `u` on the window. -/
theorem padPoint_coords (u : Fin w.len → F128) (k : Fin w.len) :
    w.padPoint u (w.coords k) = u k :=
  w.injective.extend_apply u 0 k

/-- The padded field point is `0` on the idle rounds. -/
theorem padPoint_idle (u : Fin w.len → F128) {j : Fin n} (hj : j ∈ w.idle) :
    w.padPoint u j = 0 :=
  Function.extend_apply' _ _ _ fun ⟨k, hk⟩ => (w.mem_idle.mp hj) k hk

/-- The member's point, padded, is the batch point `r` on the window and `0` on the idle rounds. -/
theorem padPoint_point (r : Fin n → F128) (j : Fin n) :
    w.padPoint (w.point r) j = if j ∈ w.idle then 0 else r j := by
  split_ifs with hj
  · exact w.padPoint_idle _ hj
  · obtain ⟨k, rfl⟩ : ∃ k, w.coords k = j := by simpa [mem_idle] using hj
    exact w.padPoint_coords _ k

/-- **The sum over the window's cube is the sum over the batch's cube** of a function that
vanishes at every Boolean point with an idle coordinate `1`: the padded points are exactly the
Boolean points that are `0` on the idle rounds. -/
theorem sum_pad (F : (Fin n → Fin 2) → F128) (vanish : ∀ z, ∀ j ∈ w.idle, z j = 1 → F z = 0) :
    ∑ y, F (w.pad y) = ∑ z, F z := by
  have inj : Function.Injective w.pad := fun u v h => funext fun k => by
    rw [← w.pad_coords u k, h, w.pad_coords]
  refine Fintype.sum_of_injective w.pad inj _ _ (fun z notPad => ?_) fun _ => rfl
  by_contra hz
  refine notPad ⟨fun k => z (w.coords k), funext fun j => ?_⟩
  by_cases hj : j ∈ w.idle
  · rw [w.pad_idle _ hj]
    have : z j ≠ 1 := fun one => hz (vanish z j hj one)
    revert this
    generalize z j = b
    fin_cases b <;> simp
  · obtain ⟨k, rfl⟩ : ∃ k, w.coords k = j := by simpa [mem_idle] using hj
    exact w.pad_coords _ k

/-- Each variable of the product has degree at most the number of tables, one from each
multilinear extension. -/
theorem degreeOf_tableProduct_le {ι : Type} [Fintype ι] (T : ι → (Fin n → Fin 2) → F128)
    (k : Fin w.len) : (w.tableProduct T).degreeOf k ≤ Fintype.card ι := by
  refine (degreeOf_prod_le _ _ _).trans ?_
  refine (Finset.sum_le_sum fun i _ => MLE_degreeOf _ k).trans ?_
  simp

/-- The grid point `![0, 1] ∘ y` is the Boolean point `y` read in the field. -/
private theorem grid (y : Fin w.len → Fin 2) :
    (![0, 1] : Fin 2 → F128) ∘ y = fun k => ((y k : ℕ) : F128) := by
  funext k
  change (![0, 1] : Fin 2 → F128) (y k) = _
  generalize y k = b
  fin_cases b <;> simp

/-- **The sum of the product over the window's cube** is `∑_z ∏_i T_i(z)` over the batch's cube,
if the product of the tables vanishes at every Boolean point with an idle coordinate `1`. -/
theorem cubeSum_tableProduct {ι : Type} [Fintype ι] (T : ι → (Fin n → Fin 2) → F128)
    (vanish : ∀ z, ∀ j ∈ w.idle, z j = 1 → ∏ i, T i z = 0) :
    Hosted.cubeSum (w.tableProduct T) = ∑ z, ∏ i, T i z := by
  unfold Hosted.cubeSum tableProduct
  simp only [grid, map_prod]
  refine Eq.trans (Finset.sum_congr rfl fun y _ => Finset.prod_congr rfl fun i _ =>
    MLE_eval_zeroOne y _) (w.sum_pad _ vanish)

/-- **The product at a point of the window.** At `u`, each table's extension in the window's
variables is the table's extension in all the variables at `padPoint u`: the equality kernel at a
point that is `0` on an idle round vanishes on the Boolean points that are `1` there. -/
theorem eval_tableProduct {ι : Type} [Fintype ι] (T : ι → (Fin n → Fin 2) → F128)
    (u : Fin w.len → F128) :
    eval u (w.tableProduct T) = ∏ i, eval (w.padPoint u) (MLE (T i)) := by
  rw [tableProduct, map_prod]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [MLE_eval, MLE_eval]
  refine Eq.trans (Finset.sum_congr rfl fun y _ => ?_) (w.sum_pad _ fun z j hj one => ?_)
  · congr 1
    rw [eqTilde_eq_prod, eqTilde_eq_prod, ← Finset.prod_sdiff (Finset.subset_univ
      (Finset.univ.image w.coords)), Finset.prod_image fun a _ b _ h => w.injective h,
      Finset.prod_eq_one (s := Finset.univ \ Finset.univ.image w.coords) fun j hj => by
        simp [w.pad_idle y hj, w.padPoint_idle u hj], one_mul]
    simp only [pad_coords, padPoint_coords]
  · rw [eqTilde_eq_prod, Finset.prod_eq_zero (Finset.mem_univ j) (by
      simp [one, w.padPoint_idle u hj]), zero_mul]

end BinaryJoltQed.Piop.Stages.MemberWindow
