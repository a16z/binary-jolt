import BinaryJoltQed.Piop.Stages.Ports.Products

/-!
# Member gaps with tables in the draw

Rust's unused-pointer read $G$ of a pointer weighs its committed columns with the padding
coefficients $\beta''$ of the port draw, and on a layout that is not affine also adds $\beta''$
to its constant (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-159`, the reads at
lines 511-529). The prover sends one value for $G$, so the table of that endpoint field, constant
included, is an affine polynomial in the draw. This module states a member's gap, its target
minus its sum over the cube, for tables whose entries are polynomials in the draw, and bounds its
total degree by a budget per term: the coefficient's degree plus the draw degrees of its columns
at most one. With tables that do not depend on the draw it is `MemberProducts.gap`.

## Main definitions

* `Column.drawPoly`: a column at a point as a polynomial in the draw.
* `ProductTerm.sumPolyDrawn`, `MemberProducts.gapDrawn`: a term's sum over the cube and a
  member's gap, as polynomials in the draw.

## Main statements

* `MemberProducts.eval_gapDrawn`: the gap at a draw is the target minus the cube sum of the
  member's polynomial with the tables at that draw.
* `MemberProducts.totalDegree_gapDrawn_le`: within the budget, the gap has total degree at most
  $n + 1$, so the draw keeps its error $(M + 1)/|F|$.
* `MemberProducts.gapDrawn_C`: with tables constant in the draw the gap is `MemberProducts.gap`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

variable {P Draw Field : Type} {n : ℕ}

namespace Column

/-- **A column at the point `x` as a polynomial in the draw**, for tables `tabP` whose entries
are polynomials in the draw: a public column is a constant, and a committed one the reading of
its table at `x` with the entries left as polynomials. -/
def drawPoly (p : P) (tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial Draw F128) :
    {ℓ : Bool} → (Fin (n + ℓ.toNat) → F128) → Column P Field n ℓ → MvPolynomial Draw F128
  | _, x, .mask t => C (mleAt (fun _ => x (laneCube ⟨0, by omega⟩)) (t p))
  | ℓ, x, .pub t => C (mleAt (x ∘ recordVar ℓ) (t p))
  | _, x, .pubLane t => C (twoPartValue (fun i => x (laneCube (Fin.castAdd n i)))
      (fun j => x (laneCube (Fin.natAdd 1 j))) (t p))
  | ℓ, x, .read f => ∑ k, C (eq (x ∘ recordVar ℓ) (bits k)) * tabP f 0 k
  | _, x, .readLane f => ∑ i, ∑ k,
      C (eq (fun i => x (laneCube (Fin.castAdd n i))) (bits i) *
        eq (fun j => x (laneCube (Fin.natAdd 1 j))) (bits k)) * tabP f i k

/-- The draw degree of a column: that of its field's table for a committed column, else zero. -/
def drawDeg (dt : Field → ℕ) {ℓ : Bool} : Column P Field n ℓ → ℕ
  | .mask _ | .pub _ | .pubLane _ => 0
  | .read f | .readLane f => dt f

theorem eval_drawPoly (p : P) (tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial Draw F128)
    (c : Draw → F128) {ℓ : Bool} (x : Fin (n + ℓ.toNat) → F128) (col : Column P Field n ℓ) :
    eval c (col.drawPoly p tabP x) = eval x (col.poly p fun f i k => eval c (tabP f i k)) := by
  cases col with
  | mask t => simp only [drawPoly, poly, eval_C, eval_rename, eval_MLE_onePart, Function.comp_def]
  | pub t => simp only [drawPoly, poly, eval_C, eval_rename, eval_MLE_onePart]
  | pubLane t => simp only [drawPoly, poly, eval_C, eval_rename, eval_MLE_twoPart,
      Function.comp_def]
  | read f => simp only [drawPoly, poly, map_sum, map_mul, eval_C, eval_rename,
      eval_MLE_onePart, mleAt]
  | readLane f => simp only [drawPoly, poly, map_sum, map_mul, eval_C, eval_rename,
      eval_MLE_twoPart, twoPartValue, Function.comp_def]

theorem totalDegree_drawPoly_le (p : P)
    (tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial Draw F128) (dt : Field → ℕ)
    (htab : ∀ f i k, (tabP f i k).totalDegree ≤ dt f) {ℓ : Bool}
    (x : Fin (n + ℓ.toNat) → F128) (col : Column P Field n ℓ) :
    (col.drawPoly p tabP x).totalDegree ≤ col.drawDeg dt := by
  have term (a : F128) (f : Field) (i : Fin (2 ^ 1)) (k : Fin (2 ^ n)) :
      (C a * tabP f i k).totalDegree ≤ dt f :=
    (totalDegree_mul _ _).trans (by rw [totalDegree_C, zero_add]; exact htab f i k)
  cases col with
  | mask t | pub t | pubLane t =>
    simp only [drawPoly, totalDegree_C]
    exact Nat.zero_le _
  | read f => exact (totalDegree_finsetSum _ _).trans (Finset.sup_le fun k _ => term _ f 0 k)
  | readLane f =>
    exact (totalDegree_finsetSum _ _).trans (Finset.sup_le fun i _ =>
      (totalDegree_finsetSum _ _).trans (Finset.sup_le fun k _ => term _ f i k))

/-- With tables constant in the draw a column is the constant of its value at the point. -/
theorem drawPoly_C (p : P) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) {ℓ : Bool}
    (x : Fin (n + ℓ.toNat) → F128) (col : Column P Field n ℓ) :
    col.drawPoly (Draw := Draw) p (fun f i k => C (tab f i k)) x = C (eval x (col.poly p tab)) := by
  cases col with
  | mask t => simp only [drawPoly, poly, eval_rename, eval_MLE_onePart, Function.comp_def]
  | pub t => simp only [drawPoly, poly, eval_rename, eval_MLE_onePart]
  | pubLane t => simp only [drawPoly, poly, eval_rename, eval_MLE_twoPart, Function.comp_def]
  | read f => simp only [drawPoly, poly, ← map_mul, ← map_sum, eval_rename, eval_MLE_onePart,
      mleAt]
  | readLane f => simp only [drawPoly, poly, ← map_mul, ← map_sum, eval_rename,
      eval_MLE_twoPart, twoPartValue, Function.comp_def]

end Column

namespace ProductTerm

variable {ℓ : Bool} (t : ProductTerm P Draw Field n ℓ) (p : P)
  (tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial Draw F128) (τ : Fin n → Draw)

/-- The term's sum over the cube as a polynomial in the draw, for tables in the draw. -/
def sumPolyDrawn : MvPolynomial Draw F128 :=
  t.coef p * ∑ y : Fin (n + ℓ.toNat) → Fin 2,
    cond t.tau (eqDraw τ ((![0, 1] ∘ y) ∘ recordVar ℓ)) 1 *
      (t.factors.map (Column.drawPoly p tabP (![0, 1] ∘ y))).prod

theorem cubeSum_polyDrawn (c : Draw → F128) :
    Hosted.cubeSum (t.poly p (fun f i k => eval c (tabP f i k)) τ c) =
      eval c (t.sumPolyDrawn p tabP τ) := by
  simp only [Hosted.cubeSum, poly, sumPolyDrawn, map_mul, map_sum, eval_C, Finset.mul_sum,
    map_list_prod, List.map_map]
  refine Finset.sum_congr rfl fun y _ => congrArg (_ * ·) (congrArg₂ (· * ·) ?_ ?_)
  · cases t.tau
    · simp only [Bool.cond_false, map_one]
    · simp only [Bool.cond_true, eval_eqColumn, eval_eqDraw]
  · exact congrArg List.prod (List.map_congr_left fun col _ =>
      (Column.eval_drawPoly p tabP c _ col).symm)

theorem totalDegree_sumPolyDrawn_le (dt : Field → ℕ)
    (htab : ∀ f i k, (tabP f i k).totalDegree ≤ dt f)
    (hb : (t.coef p).totalDegree + (t.factors.map (Column.drawDeg dt)).sum ≤ 1) :
    (t.sumPolyDrawn p tabP τ).totalDegree ≤ n + 1 := by
  have hprod (y : Fin (n + ℓ.toNat) → Fin 2) :
      ((t.factors.map (Column.drawPoly p tabP (![0, 1] ∘ y))).prod).totalDegree ≤
        (t.factors.map (Column.drawDeg dt)).sum := by
    refine (totalDegree_list_prod _).trans ?_
    rw [List.map_map]
    exact List.sum_le_sum fun col _ => Column.totalDegree_drawPoly_le p tabP dt htab _ col
  have hy (y : Fin (n + ℓ.toNat) → Fin 2) :
      (cond t.tau (eqDraw τ ((![0, 1] ∘ y) ∘ recordVar ℓ)) 1 *
        (t.factors.map (Column.drawPoly p tabP (![0, 1] ∘ y))).prod).totalDegree ≤
          n + (t.factors.map (Column.drawDeg dt)).sum := by
    refine (totalDegree_mul _ _).trans (Nat.add_le_add ?_ (hprod y))
    cases t.tau
    · simp only [Bool.cond_false, totalDegree_one, zero_le]
    · exact totalDegree_eqDraw_le τ _
  refine (totalDegree_mul _ _).trans ?_
  have := (totalDegree_finsetSum Finset.univ _).trans (Finset.sup_le fun y _ => hy y)
  omega

theorem sumPolyDrawn_C (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    t.sumPolyDrawn p (fun f i k => C (tab f i k)) τ = t.sumPoly p tab τ := by
  unfold sumPolyDrawn sumPoly
  refine congrArg (_ * ·) (Finset.sum_congr rfl fun y _ => congrArg₂ (· * ·) rfl ?_)
  simp only [map_list_prod, List.map_map]
  exact congrArg List.prod (List.map_congr_left fun col _ => Column.drawPoly_C p tab _ col)

end ProductTerm

namespace MemberProducts

variable {ℓ : Bool} (M : MemberProducts P Draw Field n ℓ) (p : P)
  (tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial Draw F128) (τ : Fin n → Draw)

/-- **The member's gap for tables in the draw**: its target minus its sum over the cube, as a
polynomial in the draw. -/
def gapDrawn : MvPolynomial Draw F128 :=
  M.target p - (M.terms.map (ProductTerm.sumPolyDrawn · p tabP τ)).sum

theorem eval_gapDrawn (c : Draw → F128) :
    eval c (M.gapDrawn p tabP τ) =
      eval c (M.target p) - Hosted.cubeSum (M.poly p (fun f i k => eval c (tabP f i k)) τ c) := by
  simp only [gapDrawn, poly, map_sub, map_list_sum, cubeSum_list_sum, List.map_map]
  exact congrArg (_ - ·) (congrArg List.sum
    (List.map_congr_left fun t _ => (t.cubeSum_polyDrawn p tabP τ c).symm))

/-- **The gap's degree within the budget**: when every term's coefficient degree plus the draw
degrees of its columns is at most one, the gap has total degree at most $n + 1$. In the straddle
relations $G$ enters only terms with coefficient one and no other column in the draw. -/
theorem totalDegree_gapDrawn_le (dt : Field → ℕ)
    (htab : ∀ f i k, (tabP f i k).totalDegree ≤ dt f)
    (hb : ∀ t ∈ M.terms, (t.coef p).totalDegree + (t.factors.map (Column.drawDeg dt)).sum ≤ 1) :
    (M.gapDrawn p tabP τ).totalDegree ≤ n + 1 := by
  refine (totalDegree_sub _ _).trans (max_le ((M.target_le p).trans (by omega)) ?_)
  have key : ∀ L : List (ProductTerm P Draw Field n ℓ),
      (∀ t ∈ L, (t.coef p).totalDegree + (t.factors.map (Column.drawDeg dt)).sum ≤ 1) →
        ((L.map (ProductTerm.sumPolyDrawn · p tabP τ)).sum).totalDegree ≤ n + 1 := by
    intro L hL
    induction L with
    | nil => simp
    | cons t ts ih =>
      rw [List.map_cons, List.sum_cons]
      exact (totalDegree_add _ _).trans (max_le
        (t.totalDegree_sumPolyDrawn_le p tabP τ dt htab (hL t List.mem_cons_self))
        (ih fun u hu => hL u (List.mem_cons_of_mem t hu)))
  exact key M.terms hb

theorem gapDrawn_C (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    M.gapDrawn p (fun f i k => C (tab f i k)) τ = M.gap p tab τ := by
  simp only [gapDrawn, gap, ProductTerm.sumPolyDrawn_C]

end MemberProducts

end StraddlePort

end BinaryJoltQed.Piop.Stages
