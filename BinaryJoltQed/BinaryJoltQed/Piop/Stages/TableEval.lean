import ArkLib.Data.CodingTheory.ProximityGenerator.ZeroEvading
import BinaryJoltQed.Exec.Committed
import BinaryJoltQed.Exec.SparseIo
import BinaryJoltQed.Piop.Stages.Seq

/-!
# Tables at field points, and the draws that test them

A stage member is often a product of the multilinear extensions of a few tables on the Boolean
cube of its window, and its claims are tables read at field points. This file collects the facts
about such products and readings that the stages share.

A table `f` indexed by integers is read at a field point `x` as its multilinear extension
`f̃(x) = ∑_i eq(x, i) f(i)` (`EvalContext.mleAt`). A table on two integer parts, low part first,
is read at `(x, y)` as `twoPartValue x y f = ∑_{i,j} eq(x, i) eq(y, j) f(i, j)`, and a table on
three parts as `threePartValue`. On the cube of `m + n` variables the two-part table is
`twoPart f`, and on `n` variables a one-part table is `onePart f`.

## Main definitions

* `twoPartValue`, `threePartValue`: the extensions of tables on two and three integer parts.
* `onePart`, `twoPart`: tables on one and two integer parts as tables on the cube.

## Main statements

* `degreeOf_prod_MLE_le`, `cubeSum_prod_MLE`, `eval_prod_MLE`: a product of multilinear
  extensions has degree at most the number of factors in each variable, sums over the cube to the
  sum of the product of the tables, and at a point is the product of the extensions there.
* `eval_MLE_onePart`, `eval_MLE_twoPart`, `sum_onePart`, `sum_twoPart`: one- and two-part tables
  on the cube, read at a point and summed.
* `mleAt_const`, `mleAt_eq`, `mleAt_add`, `mleAt_const_mul`, `mleAt_mleAt`,
  `twoPartValue_const_left`, `twoPartValue_mleAt`, `mleAt_sum`, `mleAt_mul_const`, `mleAt_bits`:
  rules for reading tables at points.
* `eval_MLE`: the multilinear extension of a table on the cube is the table read at a point.
* `mleAt_lt`, `mleAt_ite_lt`: the comparison tables read at a point.
* `cubeSum_add`: the sum over the cube is additive.
* `prob_mleAt_eq_zero_le`, `prob_dot_eq`, `prob_affine_zero`: a nonzero table vanishes at a
  uniform point with probability at most `n / |F|`, and a uniform combination hides a difference,
  or a nonzero affine function vanishes, with probability at most `1 / |F|`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial Matrix OracleComp CoreDefinitions
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

/-- **A table on two integer parts read at a field point**, low part first:
`∑_{i,j} eq(x, i) eq(y, j) f(i, j)`, the extension of `BooleanTable.ofTwo` at `(x, y)`. -/
def twoPartValue {m n : ℕ} (x : Fin m → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) : F128 :=
  ∑ i, ∑ j, eq x (bits i) * eq y (bits j) * f i j

/-- **A table on three integer parts read at a field point**, low part first:
`∑_{i,j,k} eq(x, i) eq(y, j) eq(z, k) f(i, j, k)`. -/
def threePartValue {m n l : ℕ} (x : Fin m → F128) (y : Fin n → F128) (z : Fin l → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → Fin (2 ^ l) → F128) : F128 :=
  ∑ i, ∑ j, ∑ k, eq x (bits i) * eq y (bits j) * eq z (bits k) * f i j k

section Products

variable {n : ℕ}

/-- The multilinear extension of a table on the cube at `x` is the table, indexed low bit
first, read at `x`. -/
theorem eval_MLE (x : Fin n → F128) (f : (Fin n → Fin 2) → F128) :
    eval x (MLE f) = mleAt x fun i => f (finFunctionFinEquiv.symm i) := by
  rw [mleAt, ← finFunctionFinEquiv.sum_comp, MLE_eval]
  refine Finset.sum_congr rfl fun b _ => ?_
  have digits : (bits (finFunctionFinEquiv b) : Fin n → F128) = (b : Fin n → F128) :=
    funext (Exec.bits_finFunctionFinEquiv b)
  rw [Equiv.symm_apply_apply, digits, eq_eq_eqTilde, eqTilde, eqPolynomial_symm]
  rfl

/-- Each variable of a product of multilinear extensions has degree at most the number of
factors. -/
theorem degreeOf_prod_MLE_le {ι : Type} [Fintype ι] (T : ι → (Fin n → Fin 2) → F128)
    (k : Fin n) : (∏ i, MLE (T i)).degreeOf k ≤ Fintype.card ι := by
  refine (degreeOf_prod_le _ _ _).trans ?_
  refine (Finset.sum_le_sum fun i _ => MLE_degreeOf _ k).trans ?_
  simp

/-- The grid point `![0, 1] ∘ y` is the Boolean point `y` read in the field. -/
private theorem grid (y : Fin n → Fin 2) :
    (![0, 1] : Fin 2 → F128) ∘ y = fun k => ((y k : ℕ) : F128) := by
  funext k
  change (![0, 1] : Fin 2 → F128) (y k) = _
  generalize y k = b
  fin_cases b <;> simp

/-- **A product of multilinear extensions sums over the cube** to `∑_y ∏_i T_i(y)`. -/
theorem cubeSum_prod_MLE {ι : Type} [Fintype ι] (T : ι → (Fin n → Fin 2) → F128) :
    Hosted.cubeSum (∏ i, MLE (T i)) = ∑ y, ∏ i, T i y := by
  unfold Hosted.cubeSum
  simp only [grid, map_prod]
  exact Finset.sum_congr rfl fun y _ => Finset.prod_congr rfl fun i _ => MLE_eval_zeroOne y _

/-- **A product of multilinear extensions at a point** is the product of the extensions there. -/
theorem eval_prod_MLE {ι : Type} [Fintype ι] (T : ι → (Fin n → Fin 2) → F128)
    (u : Fin n → F128) : eval u (∏ i, MLE (T i)) = ∏ i, eval u (MLE (T i)) :=
  map_prod _ _ _

end Products

section Parts

variable {m n l : ℕ}

/-- **A table on one integer part as a table on the cube**: the value at the Boolean point `y`
is the value at the integer whose bits, least significant first, are `y`. -/
def onePart (f : Fin (2 ^ n) → F128) (y : Fin n → Fin 2) : F128 :=
  f (finFunctionFinEquiv y)

/-- **A table on two integer parts as a table on the cube of `m + n` variables**: the first `m`
coordinates give the low index and the last `n` the high index, as `BooleanTable.ofTwo` reads
them. -/
def twoPart (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) (y : Fin (m + n) → Fin 2) : F128 :=
  f (finFunctionFinEquiv fun i => y (Fin.castAdd n i))
    (finFunctionFinEquiv fun i => y (Fin.natAdd m i))

/-- A one-part table on the cube, at a point, is the table read there. -/
theorem eval_MLE_onePart (f : Fin (2 ^ n) → F128) (u : Fin n → F128) :
    eval u (MLE (onePart f)) = mleAt u f :=
  (eval_MLE u _).trans (Exec.extension_ofOne f u)

/-- **A two-part table on the cube, at a point,** is the two-part reading at the point's low
and high parts. -/
theorem eval_MLE_twoPart (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) (u : Fin (m + n) → F128) :
    eval u (MLE (twoPart f)) =
      twoPartValue (fun i => u (Fin.castAdd n i)) (fun i => u (Fin.natAdd m i)) f := by
  refine (eval_MLE u _).trans ((Exec.extension_ofTwo f u).trans ?_)
  simp only [mleAt, twoPartValue, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- A one-part table sums over the cube to the sum over its indices. -/
theorem sum_onePart (f : Fin (2 ^ n) → F128) : ∑ y, onePart f y = ∑ k, f k :=
  finFunctionFinEquiv.sum_comp f

/-- A two-part table sums over the cube to the double sum over its indices. -/
theorem sum_twoPart (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    ∑ y, twoPart f y = ∑ i, ∑ j, f i j := by
  rw [← (Fin.appendEquiv m n).sum_comp, Fintype.sum_prod_type, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [← finFunctionFinEquiv.sum_comp]
  simp only [twoPart, Fin.appendEquiv_apply, Fin.append_left, Fin.append_right]

/-- A constant table reads as the constant at every point. -/
theorem mleAt_const (x : Fin n → F128) (c : F128) : mleAt x (fun _ => c) = c := by
  have one := Exec.mleAt_one x
  simp only [mleAt, mul_one] at one
  simp only [mleAt, ← Finset.sum_mul, one, one_mul]

/-- The table of equality weights `eq(y, ·)` reads as `eq(y, x)` at `x`. -/
theorem mleAt_eq (x y : Fin n → F128) : mleAt x (fun j => eq y (bits j)) = eq y x := by
  have h := eval_MLE x fun b => eq y (bits (finFunctionFinEquiv b))
  simp only [Equiv.apply_symm_apply] at h
  rw [← h, eq_eq_eqTilde y x]
  refine congrArg (eval x)
    (eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _ (eqPolynomial_degreeOf y) ?_).symm
  intro b
  rw [eq_eq_eqTilde]
  exact congrArg (fun z => eqTilde y z) (funext (Exec.bits_finFunctionFinEquiv b)).symm

/-- Reading at a point is additive in the table. -/
theorem mleAt_add (x : Fin n → F128) (f g : Fin (2 ^ n) → F128) :
    mleAt x (fun i => f i + g i) = mleAt x f + mleAt x g := by
  simp only [mleAt, mul_add, Finset.sum_add_distrib]

/-- Reading at a point commutes with a constant factor. -/
theorem mleAt_const_mul (x : Fin n → F128) (c : F128) (f : Fin (2 ^ n) → F128) :
    mleAt x (fun i => c * f i) = c * mleAt x f := by
  simp only [mleAt, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- Reading a table of readings is the two-part reading. -/
theorem mleAt_mleAt (x : Fin m → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    mleAt x (fun i => mleAt y (f i)) = twoPartValue x y f := by
  simp only [mleAt, twoPartValue, Finset.mul_sum, mul_assoc]

/-- A two-part table that does not depend on its low part reads as its high part. -/
theorem twoPartValue_const_left (x : Fin m → F128) (y : Fin n → F128)
    (g : Fin (2 ^ n) → F128) :
    twoPartValue x y (fun _ j => g j) = mleAt y g := by
  rw [← mleAt_mleAt, mleAt_const]

/-- **Reading the middle part first gives the three-part reading.** -/
theorem twoPartValue_mleAt (x : Fin m → F128) (p : Fin l → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ l) → Fin (2 ^ n) → F128) :
    twoPartValue x y (fun i k => mleAt p fun j => f i j k) = threePartValue x p y f := by
  simp only [twoPartValue, threePartValue, mleAt, Finset.mul_sum]
  refine Finset.sum_congr rfl fun _ _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- Reading at a point commutes with a sum of tables. -/
theorem mleAt_sum {ι : Type} [Fintype ι] (x : Fin n → F128) (f : ι → Fin (2 ^ n) → F128) :
    mleAt x (fun k => ∑ i, f i k) = ∑ i, mleAt x (f i) := by
  simp only [mleAt, Finset.mul_sum]
  exact Finset.sum_comm

/-- Reading at a point commutes with a constant factor on the right. -/
theorem mleAt_mul_const (x : Fin n → F128) (f : Fin (2 ^ n) → F128) (c : F128) :
    mleAt x (fun i => f i * c) = mleAt x f * c := by
  simp only [mleAt, Finset.sum_mul, mul_assoc]

/-- A table read at a Boolean point is its entry there. -/
theorem mleAt_bits (j : Fin (2 ^ n)) (f : Fin (2 ^ n) → F128) : mleAt (bits j) f = f j := by
  simp only [mleAt, eq_bits, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ,
    ite_true]

/-- `lt(x, y)` is the two-part reading at `(x, y)` of the indicator of `a < b`. -/
private theorem lt_eq_twoPartValue (x y : Fin n → F128) :
    lt x y = twoPartValue x y fun a b => if a < b then 1 else 0 := by
  refine (lt_eq_MLE x y).trans ((eval_MLE_twoPart
    (fun a b : Fin (2 ^ n) => if a < b then (1 : F128) else 0) (Fin.append x y)).trans ?_)
  simp only [Fin.append_left, Fin.append_right]

/-- **The comparison table `lt(·, r)` reads as `lt(x, r)` at `x`.** -/
theorem mleAt_lt (x r : Fin n → F128) : mleAt x (fun j => lt (bits j) r) = lt x r := by
  simp only [lt_eq_twoPartValue, ← mleAt_mleAt, mleAt_bits]

/-- **The indicator of the cycles after `a` reads as `lt(a, x)` at `x`.** -/
theorem mleAt_ite_lt (a : Fin (2 ^ n)) (x : Fin n → F128) :
    mleAt x (fun j => if a < j then 1 else 0) = lt (bits a) x := by
  simp only [lt_eq_twoPartValue, ← mleAt_mleAt, mleAt_bits]

/-- The sum over the cube is additive. -/
theorem cubeSum_add (f g : MvPolynomial (Fin n) F128) :
    Hosted.cubeSum (f + g) = Hosted.cubeSum f + Hosted.cubeSum g := by
  simp only [Hosted.cubeSum, map_add, Finset.sum_add_distrib]

end Parts

/-! ## The draws -/

/-- **A nonzero table vanishes at a uniform point with probability at most `n / |F|`**: its
reading is a nonzero multilinear polynomial in `n` variables. -/
theorem prob_mleAt_eq_zero_le {n : ℕ} (f : Fin (2 ^ n) → F128) (h : ¬ ∀ i, f i = 0) :
    Pr{let x ← $ᵗ (Fin n → F128)}[mleAt x f = 0] ≤ (n : ℝ≥0∞) / Fintype.card F128 := by
  let v := f ∘ (finFunctionFinEquiv : (Fin n → Fin 2) ≃ _)
  have nonzero : v ≠ 0 := fun zero => h fun i => by
    simpa [v] using congrFun zero (finFunctionFinEquiv.symm i)
  have value (x : Fin n → F128) : mleAt x f = eqGenerator F128 n x ⬝ᵥ v := by
    rw [mleAt, ← finFunctionFinEquiv.sum_comp]
    refine Finset.sum_congr rfl fun b _ => ?_
    have digits : (bits (finFunctionFinEquiv b) : Fin n → F128) = (b : Fin n → F128) :=
      funext (Exec.bits_finFunctionFinEquiv b)
    rw [digits, eq_eq_eqTilde, eqTilde_eq_prod]
    rfl
  simp_rw [value]
  exact prob_dotProduct_eqGenerator_eq_zero_le v nonzero

/-- **A uniform combination hides a difference with probability at most `1 / |F|`.** -/
theorem prob_dot_eq {n : ℕ} (v w : Fin n → F128) (h : v ≠ w) :
    Pr{let x ← $ᵗ (Fin n → F128)}[x ⬝ᵥ v = x ⬝ᵥ w] ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  have bound := prob_dotProduct_independentGenerator_eq_zero (v - w) (sub_ne_zero.mpr h)
  simpa only [independentGenerator, dotProduct_sub, sub_eq_zero, one_div] using bound.le

/-- **A nonzero affine function vanishes at a uniform point with probability at most
`1 / |F|`**: on each line in a direction of nonzero slope it has at most one zero. -/
theorem prob_affine_zero {V : Type} [AddCommGroup V] [Module F128 V] [SampleableType V]
    [Fintype V] (f : V → F128) (aff : ∀ x y t, f (x + t • y) = f x + t * (f y - f 0))
    (h : ¬ ∀ x, f x = 0) :
    Pr{let x ← $ᵗ V}[f x = 0] ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  by_cases constant : ∀ y, f y = f 0
  · have never (x : V) : f x ≠ 0 := fun hx => h fun y =>
      (constant y).trans ((constant x).symm.trans hx)
    exact (prEvent_eq_zero_of_forall_not _ _ never).trans_le bot_le
  obtain ⟨y, hy⟩ := not_forall.mp constant
  let shift : V × F128 ≃ V × F128 :=
    { toFun := fun z => (z.1 + z.2 • y, z.2)
      invFun := fun z => (z.1 - z.2 • y, z.2)
      left_inv := by intro z; simp
      right_inv := by intro z; simp }
  rw [← SampleableType.prEvent_uniformSample_fst (β := F128) (fun x => f x = 0),
    ← SampleableType.prEvent_uniformSample_equiv shift (fun z => f z.1 = 0)]
  apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
  intro x
  have injective : Function.Injective (fun t : F128 => f (x + t • y)) := by
    intro a b hab
    change f (x + a • y) = f (x + b • y) at hab
    rw [aff, aff] at hab
    exact mul_right_cancel₀ (sub_ne_zero.mpr hy) (add_left_cancel hab)
  have bound := SampleableType.prEvent_uniformSample_apply_eq_le injective 0
  rw [Nat.card_eq_fintype_card] at bound
  exact bound

end BinaryJoltQed.Piop.Stages
