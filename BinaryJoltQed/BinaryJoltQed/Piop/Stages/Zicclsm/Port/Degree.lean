import BinaryJoltQed.Piop.Stages.TableEval

/-!
# Functions of a point with bounded degree in each coordinate

A claim value that the verifier computes from a point, such as a sum of column products whose
columns read the point through equality kernels, is a polynomial in the point's coordinates. When
each coordinate has degree at most one, the value is the multilinear extension of its values on
the Boolean cube, so it equals the reading `mleAt x` of those values at the point. This file
tracks the degree bound through sums and products: a product of factors that read disjoint
coordinates stays multilinear.

## Main definitions

* `DegreeWithin b F`: `F` is a polynomial of degree at most `b i` in coordinate `i`.

## Main statements

* `DegreeWithin.add`, `DegreeWithin.mul`, `DegreeWithin.sum`, `DegreeWithin.list_prod`: the
  bounds add over products and stay over sums.
* `DegreeWithin.eq_comp`: the equality kernel `eq(x ∘ e, z)` on injective coordinates `e` has
  degree one on the image of `e` and zero elsewhere.
* `DegreeWithin.eq_mleAt`: a function of degree at most one in each coordinate is the reading of
  its cube values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {n : ℕ}

/-- **A polynomial function of degree at most `b i` in coordinate `i`** of its point. -/
def DegreeWithin (b : Fin n → ℕ) (F : (Fin n → F128) → F128) : Prop :=
  ∃ P : MvPolynomial (Fin n) F128, (∀ i, P.degreeOf i ≤ b i) ∧ ∀ x, F x = eval x P

namespace DegreeWithin

variable {b b' : Fin n → ℕ} {F G : (Fin n → F128) → F128}

theorem const (b : Fin n → ℕ) (c : F128) : DegreeWithin b fun _ => c :=
  ⟨C c, fun i => (degreeOf_C c i).trans_le (Nat.zero_le _), fun _ => (eval_C c).symm⟩

theorem mono (h : DegreeWithin b F) (hb : ∀ i, b i ≤ b' i) : DegreeWithin b' F :=
  let ⟨P, hP, hF⟩ := h
  ⟨P, fun i => (hP i).trans (hb i), hF⟩

theorem add (hF : DegreeWithin b F) (hG : DegreeWithin b G) :
    DegreeWithin b fun x => F x + G x :=
  let ⟨P, hP, hFP⟩ := hF
  let ⟨Q, hQ, hGQ⟩ := hG
  ⟨P + Q, fun i => (degreeOf_add_le i P Q).trans (max_le (hP i) (hQ i)),
    fun x => by show F x + G x = _; rw [hFP, hGQ, map_add]⟩

theorem mul (hF : DegreeWithin b F) (hG : DegreeWithin b' G) :
    DegreeWithin (fun i => b i + b' i) fun x => F x * G x :=
  let ⟨P, hP, hFP⟩ := hF
  let ⟨Q, hQ, hGQ⟩ := hG
  ⟨P * Q, fun i => (degreeOf_mul_le i P Q).trans (Nat.add_le_add (hP i) (hQ i)),
    fun x => by show F x * G x = _; rw [hFP, hGQ, map_mul]⟩

theorem const_mul (c : F128) (hF : DegreeWithin b F) : DegreeWithin b fun x => c * F x :=
  ((const (fun _ => 0) c).mul hF).mono fun i => (Nat.zero_add (b i)).le

theorem mul_const (c : F128) (hF : DegreeWithin b F) : DegreeWithin b fun x => F x * c :=
  (hF.mul (const (fun _ => 0) c)).mono fun i => (Nat.add_zero (b i)).le

theorem sum {ι : Type} (s : Finset ι) {F : ι → (Fin n → F128) → F128}
    (h : ∀ j, DegreeWithin b (F j)) : DegreeWithin b fun x => ∑ j ∈ s, F j x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa only [Finset.sum_empty] using const b 0
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (h a).add ih

/-- **A product of factors has the sum of their bounds.** -/
theorem list_prod {α : Type} (b : α → Fin n → ℕ) (F : α → (Fin n → F128) → F128) :
    ∀ L : List α, (∀ a ∈ L, DegreeWithin (b a) (F a)) →
      DegreeWithin (fun i => (L.map fun a => b a i).sum) fun x => (L.map fun a => F a x).prod
  | [], _ => by
    simpa only [List.map_nil, List.prod_nil, List.sum_nil] using const (fun _ => 0) 1
  | a :: L, h => by
    simp only [List.map_cons, List.prod_cons, List.sum_cons]
    exact (h a List.mem_cons_self).mul
      (list_prod b F L fun c hc => h c (List.mem_cons_of_mem a hc))

/-- **The equality kernel on injective coordinates**: `eq(x ∘ e, z)` has degree one in the
coordinates `e` reads and zero in the others. -/
theorem eq_comp {w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e) (z : Fin w → F128) :
    DegreeWithin (fun i => if ∃ k, e k = i then 1 else 0) fun x => eq (x ∘ e) z := by
  classical
  refine ⟨∏ k, (1 + X (e k) + C (z k)), fun i => (degreeOf_prod_le i _ _).trans ?_,
    fun x => ?_⟩
  · have factor (k : Fin w) : ((1 + X (e k) + C (z k) : MvPolynomial (Fin n) F128)).degreeOf i ≤
        if e k = i then 1 else 0 := by
      refine (degreeOf_add_le i _ _).trans (max_le ((degreeOf_add_le i _ _).trans
        (max_le ((degreeOf_one i).trans_le (Nat.zero_le _)) ?_))
        ((degreeOf_C _ i).trans_le (Nat.zero_le _)))
      rw [degreeOf_X]
      exact (if_congr eq_comm rfl rfl).le
    refine (Finset.sum_le_sum fun k _ => factor k).trans ?_
    dsimp only
    split_ifs with hi
    · obtain ⟨k₀, rfl⟩ := hi
      rw [Finset.sum_congr rfl fun k _ => if_congr he.eq_iff rfl rfl, Finset.sum_ite_eq']
      exact (ite_eq_left (Finset.mem_univ k₀)).le
    · exact (Finset.sum_eq_zero fun k _ => ite_eq_right fun hk => hi ⟨k, hk⟩).le
  · simp only [eq, Function.comp, eval_prod, eval_add, map_one, eval_X, eval_C]

/-- **A function of degree at most one in each coordinate is the reading of its cube values**
at every point. -/
theorem eq_mleAt (hb : ∀ i, b i ≤ 1) (h : DegreeWithin b F) (x : Fin n → F128) :
    F x = mleAt x fun j => F (bits j) := by
  obtain ⟨P, hP, hF⟩ := h
  have hM := eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq
    (fun v => eval (fun i => ((v i : Fin 2) : F128)) P) P (fun i => (hP i).trans (hb i))
    fun _ => rfl
  rw [hF x]
  conv_lhs => rw [hM]
  rw [eval_MLE]
  refine congrArg _ (funext fun j => ?_)
  have digits := funext (Exec.bits_finFunctionFinEquiv (F := F128) (finFunctionFinEquiv.symm j))
  rw [Equiv.apply_symm_apply] at digits
  rw [hF, digits]

end DegreeWithin

end BinaryJoltQed.Piop.Stages
