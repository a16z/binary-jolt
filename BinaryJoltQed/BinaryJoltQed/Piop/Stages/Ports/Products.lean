import BinaryJoltQed.Piop.Stages.TableEval

/-!
# Members as sums of column products

A port member is a sum of product terms. Each term is a coefficient times a product of columns,
and each column is the multilinear extension of a table on some of the member's variables: the
lane variable, the record variables, or both. The verifier evaluates a public column itself; a
committed column is one endpoint field. The table of a field is on lane and records; a field
read on the records only uses its lane-zero row, and its endpoint value is that row read at the
record point, while a field read on lane and records has as endpoint value its table read at the
lane coordinate and the record point (`endpointRead`): the prover sends one lane-weighted value,
not one per lane. This is Rust's `RecordCheck` of `ProductTerm`s with each column's
`ColumnScope` (`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:398-431`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:324-339`).

A member has `n` record variables and, when `ℓ` holds, one lane variable, bound first: its
variables are `Fin (n + ℓ.toNat)`, with the lane at index zero. A coefficient is an affine
polynomial in the drawn parameters, and a term may carry the equality column $\mathrm{eq}(\tau, g)$
at the drawn record point $\tau$; no other column depends on the draw.

## Main definitions

* `Column`: a public or committed column with its scope.
* `endpointRead`, `Column.Scoped`: the honest endpoint value of a field, by its scope.
* `Column.value`: a column's value from the sent linear parts and the public constants.
* `ProductTerm`, `MemberProducts`: the terms of a member and its target.
* `MemberProducts.poly`, `MemberProducts.value`, `MemberProducts.gap`, `MemberProducts.deg`: the
  member's polynomial, its value at a point from the endpoint values, its target minus its sum
  over the cube as a polynomial in the draw, and the degree bound of each variable.

## Main statements

* `MemberProducts.degreeOf_poly_le`: each variable has at most its degree bound, Rust's
  `RecordCheck::scoped_degrees`.
* `MemberProducts.value_honest`: the honest linear parts, each read by its field's scope, plus
  the constants give the value of the polynomial of the affine tables.
* `MemberProducts.eval_gap`, `MemberProducts.totalDegree_gap_le`: the gap at a draw, and its total
  degree at most $n + 1$.

## Scope

A committed column on lane and records (`Column.readLane`) is one sent field per lane, combined
at the lane coordinate by the verifier. Rust instead opens such a column, the store increment's
two-word form, as one value at the sampled lane point, with the lane weights in the tensor
functional (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs:247-256` and
`:273-279`). The two agree on the member's value but not on the sent values or the endpoint
claims. No column carries an affine constant or a weight that depends on the draw; Rust's
pointer reads have both (see the scope of `Ports/Relations.lean`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

variable {n : ℕ}

/-- The variables of a member on the lane and records, lane first. -/
def laneCube (i : Fin (1 + n)) : Fin (n + true.toNat) :=
  ⟨i, by rw [Bool.toNat_true]; omega⟩

/-- Record variable `j` of a member, after the lane variable when the member has one. -/
def recordVar (ℓ : Bool) (j : Fin n) : Fin (n + ℓ.toNat) :=
  ⟨ℓ.toNat + j, by omega⟩

theorem recordVar_true (j : Fin n) : recordVar true j = laneCube (Fin.natAdd 1 j) :=
  Fin.ext rfl

theorem laneCube_injective : Function.Injective (laneCube (n := n)) :=
  fun a b h => Fin.ext (show a.val = b.val from congrArg (fun z : Fin (n + true.toNat) => z.val) h)

theorem recordVar_injective (ℓ : Bool) : Function.Injective (recordVar (n := n) ℓ) :=
  fun _ _ h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))

/-- A polynomial renamed injectively has no degree in a variable outside the image. -/
theorem degreeOf_rename_eq_zero {σ τ : Type} {f : σ → τ} (hf : Function.Injective f)
    (p : MvPolynomial σ F128) {k : τ} (hk : ∀ i, f i ≠ k) : (rename f p).degreeOf k = 0 := by
  classical
  rw [degreeOf, degrees_rename_of_injective hf, Multiset.count_eq_zero, Multiset.mem_map]
  exact fun ⟨i, _, hi⟩ => hk i hi

/-- **A column of a member** over public data `P`, with its scope. Rust's `ColumnScope::Slot` is
`mask`; `Call` is `pub` and `read`; `Record` is `pubLane` and `readLane`. -/
inductive Column (P Field : Type) (n : ℕ) : Bool → Type where
  /-- A public table on the lane, such as the lane mask `[ℓ < w]`. -/
  | mask (t : P → Fin (2 ^ 1) → F128) : Column P Field n true
  /-- A public table on the records, such as a tile or the trace weight. -/
  | pub {ℓ : Bool} (t : P → Fin (2 ^ n) → F128) : Column P Field n ℓ
  /-- A public table on the lane and the records, such as a pushed weight. -/
  | pubLane (t : P → Fin (2 ^ 1) → Fin (2 ^ n) → F128) : Column P Field n true
  /-- A committed endpoint field on the records. -/
  | read {ℓ : Bool} (f : Field) : Column P Field n ℓ
  /-- A committed column on the lane and the records: one lane-weighted endpoint field. -/
  | readLane (f : Field) : Column P Field n true

/-- **The honest endpoint value of a field** by its scope: a field on the records only is its
table's lane-zero row read at the record point `y`; a field on lane and records is its table
read at the lane coordinate `z` and the record point, Rust's lane-weighted read
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:297-299`). -/
def endpointRead (lane : Bool) (z : Fin 1 → F128) (y : Fin n → F128)
    (t : Fin (2 ^ 1) → Fin (2 ^ n) → F128) : F128 :=
  if lane then twoPartValue z y t else mleAt y (t 0)

/-- **An affine table reads as its linear part plus the constant.** -/
theorem mleAt_affine (y : Fin n → F128) (t : Fin (2 ^ n) → F128) (κ : F128) :
    mleAt y (fun k => t k + κ) = mleAt y t + κ :=
  (mleAt_add y t fun _ => κ).trans (congrArg (mleAt y t + ·) (mleAt_const y κ))

/-- **An affine table on lane and records reads as its linear part plus the constant.** -/
theorem twoPartValue_affine (x : Fin 1 → F128) (y : Fin n → F128)
    (t : Fin (2 ^ 1) → Fin (2 ^ n) → F128) (κ : F128) :
    twoPartValue x y (fun i k => t i k + κ) = twoPartValue x y t + κ := by
  simp only [← mleAt_mleAt, mleAt_affine]

variable {P Draw Field : Type}

namespace Column

/-- The multilinear extension of a column on the member's variables. A record read uses the
lane-zero row of its field's table. -/
def poly (p : P) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    {ℓ : Bool} → Column P Field n ℓ → MvPolynomial (Fin (n + ℓ.toNat)) F128
  | _, .mask t => rename (fun _ : Fin 1 => laneCube ⟨0, by omega⟩) (MLE (onePart (t p)))
  | ℓ, .pub t => rename (recordVar ℓ) (MLE (onePart (t p)))
  | _, .pubLane t => rename laneCube (MLE (twoPart (t p)))
  | ℓ, .read f => rename (recordVar ℓ) (MLE (onePart (tab f 0)))
  | _, .readLane f => rename laneCube (MLE (twoPart (tab f)))

/-- **The value of a column at the member's point** `x`, as the verifier computes it from the
endpoint values `sent` and the public constants `κ`: a public column it evaluates, and a
committed one it reads as the sent linear part plus the field's constant, Rust's terminal
`linear + constant`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:199-209`). -/
def value (p : P) (κ : Field → F128) (sent : Field → F128) :
    {ℓ : Bool} → (Fin (n + ℓ.toNat) → F128) → Column P Field n ℓ → F128
  | _, x, .mask t => mleAt (fun _ => x (laneCube ⟨0, by omega⟩)) (t p)
  | ℓ, x, .pub t => mleAt (x ∘ recordVar ℓ) (t p)
  | _, x, .pubLane t => twoPartValue (fun i => x (laneCube (Fin.castAdd n i)))
      (fun j => x (laneCube (Fin.natAdd 1 j))) (t p)
  | _, _, .read f => sent f + κ f
  | _, _, .readLane f => sent f + κ f

/-- **Each committed column reads its field by the field's scope**: a record read a field on the
records only, a read on lane and records a field on both. -/
def Scoped (lane : Field → Bool) : {ℓ : Bool} → Column P Field n ℓ → Prop
  | _, .mask _ | _, .pub _ | _, .pubLane _ => True
  | _, .read f => lane f = false
  | _, .readLane f => lane f = true

/-- Whether the column depends on the lane variable. -/
def onLane : {ℓ : Bool} → Column P Field n ℓ → Bool
  | _, .mask _ | _, .pubLane _ | _, .readLane _ => true
  | _, .pub _ | _, .read _ => false

/-- Whether the column depends on the record variables. -/
def onRecord : {ℓ : Bool} → Column P Field n ℓ → Bool
  | _, .mask _ => false
  | _, .pub _ | _, .pubLane _ | _, .read _ | _, .readLane _ => true

/-- The degree of a column in variable `k`: one when its scope holds `k`, else zero. -/
def deg {ℓ : Bool} (c : Column P Field n ℓ) (k : Fin (n + ℓ.toNat)) : ℕ :=
  if k.val < ℓ.toNat then c.onLane.toNat else c.onRecord.toNat

/-- A table on the records has degree at most one in each record variable and none in the
lane. -/
private theorem degreeOf_record_le (ℓ : Bool) (q : MvPolynomial (Fin n) F128)
    (hq : ∀ i, q.degreeOf i ≤ 1) (k : Fin (n + ℓ.toNat)) :
    (rename (recordVar ℓ) q).degreeOf k ≤ if k.val < ℓ.toNat then 0 else 1 := by
  split_ifs with hk
  · refine (degreeOf_rename_eq_zero (recordVar_injective ℓ) q fun i hi => ?_).le
    have := congrArg Fin.val hi
    simp only [recordVar] at this
    omega
  · have hi : recordVar ℓ ⟨k.val - ℓ.toNat, by omega⟩ = k :=
      Fin.ext (by simp only [recordVar]; omega)
    rw [← hi, degreeOf_rename_of_injective (recordVar_injective ℓ)]
    exact hq _

theorem degreeOf_poly_le (p : P) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) {ℓ : Bool}
    (c : Column P Field n ℓ) (k : Fin (n + ℓ.toNat)) : (c.poly p tab).degreeOf k ≤ c.deg k := by
  cases c with
  | mask t =>
    have inj : Function.Injective (fun _ : Fin 1 => laneCube (n := n) ⟨0, by omega⟩) :=
      fun a b _ => Subsingleton.elim a b
    unfold deg
    split_ifs with hk
    · have hk1 : k.val < 1 := hk
      have hk' : laneCube ⟨0, by omega⟩ = k := Fin.ext (Nat.lt_one_iff.mp hk1).symm
      rw [← hk']
      exact (degreeOf_rename_of_injective inj 0).trans_le (MLE_degreeOf _ _)
    · exact (degreeOf_rename_eq_zero inj _ fun _ hi =>
        hk (by rw [← hi]; exact Nat.zero_lt_one)).le
  | pub t =>
    refine (degreeOf_record_le _ _ (MLE_degreeOf _) k).trans ?_
    unfold deg; split_ifs <;> simp [onLane, onRecord]
  | read f =>
    refine (degreeOf_record_le _ _ (MLE_degreeOf _) k).trans ?_
    unfold deg; split_ifs <;> simp [onLane, onRecord]
  | pubLane t =>
    unfold poly
    rw [← show laneCube ⟨k.val, by have : k.val < n + 1 := k.isLt; omega⟩ = k from rfl,
      degreeOf_rename_of_injective laneCube_injective]
    exact (MLE_degreeOf _ _).trans (by unfold deg; split_ifs <;> simp [onLane, onRecord])
  | readLane f =>
    unfold poly
    rw [← show laneCube ⟨k.val, by have : k.val < n + 1 := k.isLt; omega⟩ = k from rfl,
      degreeOf_rename_of_injective laneCube_injective]
    exact (MLE_degreeOf _ _).trans (by unfold deg; split_ifs <;> simp [onLane, onRecord])

theorem deg_le_one {ℓ : Bool} (c : Column P Field n ℓ) (k : Fin (n + ℓ.toNat)) : c.deg k ≤ 1 := by
  unfold deg; split_ifs <;> exact Bool.toNat_le _

/-- **The honest endpoint values give each column its value**: with every field's linear part
read by its scope at the record point and, on lane and records, at the member's lane variable,
the verifier's value, which adds the constants `κ`, is the value at the point of the extension of
the affine tables `tab + κ`. -/
theorem value_honest (p : P) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128)
    (κ : Field → F128) (lane : Field → Bool) (z : Fin 1 → F128) {ℓ : Bool}
    (x : Fin (n + ℓ.toNat) → F128) (c : Column P Field n ℓ) (hc : c.Scoped lane)
    (hz : ∀ h : ℓ = true, z = fun k => x (Fin.cast (by rw [h]) (laneCube (Fin.castAdd n k)))) :
    c.value p κ (fun f => endpointRead (lane f) z (x ∘ recordVar ℓ) (tab f)) x =
      eval x (c.poly p fun f i k => tab f i k + κ f) := by
  cases c with
  | mask t => simp only [value, poly, eval_rename, eval_MLE_onePart, Function.comp_def]
  | pub t => simp only [value, poly, eval_rename, eval_MLE_onePart]
  | read f =>
    simp only [Scoped] at hc
    simp only [value, poly, eval_rename, eval_MLE_onePart, endpointRead, hc, Bool.false_eq_true,
      ↓reduceIte, mleAt_affine]
  | pubLane t => simp only [value, poly, eval_rename, eval_MLE_twoPart, Function.comp_apply]
  | readLane f =>
    simp only [Scoped] at hc
    simp only [value, poly, eval_rename, eval_MLE_twoPart, hc, endpointRead, hz rfl,
      Function.comp_def, recordVar_true, Fin.cast_eq_self, ite_true, twoPartValue_affine]

end Column

/-- **The equality column** $\mathrm{eq}(\tau, g)$ at a record point `t`. -/
def eqColumn (ℓ : Bool) (t : Fin n → F128) : MvPolynomial (Fin (n + ℓ.toNat)) F128 :=
  rename (recordVar ℓ) (MLE (onePart fun j => eq t (bits j)))

theorem eval_eqColumn (ℓ : Bool) (t : Fin n → F128) (x : Fin (n + ℓ.toNat) → F128) :
    eval x (eqColumn ℓ t) = eq t (x ∘ recordVar ℓ) := by
  rw [eqColumn, eval_rename, eval_MLE_onePart, mleAt_eq]

theorem degreeOf_eqColumn_le (ℓ : Bool) (t : Fin n → F128) (k : Fin (n + ℓ.toNat)) :
    (eqColumn ℓ t).degreeOf k ≤ if k.val < ℓ.toNat then 0 else 1 :=
  Column.degreeOf_record_le ℓ _ (MLE_degreeOf _) k

/-- **$\mathrm{eq}(\tau, b)$ as a polynomial in the draw**, for the record point at the draw
coordinates `τ` and a fixed point `b`. -/
def eqDraw (τ : Fin n → Draw) (b : Fin n → F128) : MvPolynomial Draw F128 :=
  ∏ i, (1 + X (τ i) + C (b i))

theorem eval_eqDraw (τ : Fin n → Draw) (b : Fin n → F128) (c : Draw → F128) :
    eval c (eqDraw τ b) = eq (fun i => c (τ i)) b := by
  simp only [eqDraw, map_prod, map_add, map_one, eval_X, eval_C, eq]

theorem totalDegree_eqDraw_le (τ : Fin n → Draw) (b : Fin n → F128) :
    (eqDraw τ b).totalDegree ≤ n := by
  refine (totalDegree_finsetProd _ _).trans ?_
  refine (Finset.sum_le_sum fun i _ => (totalDegree_add _ _).trans (max_le
    ((totalDegree_add _ _).trans (max_le (by rw [totalDegree_one]; omega)
      (totalDegree_X _).le)) (by rw [totalDegree_C]; omega))).trans ?_
  simp

/-- **A product term**: an affine coefficient in the draw, the equality column when `tau` holds,
and a list of columns. Rust's `ProductTerm` with its `Coefficient`. -/
structure ProductTerm (P Draw Field : Type) (n : ℕ) (ℓ : Bool) where
  /-- The coefficient, a polynomial in the draw. -/
  coef : P → MvPolynomial Draw F128
  /-- The coefficient is affine. -/
  coef_le : ∀ p, (coef p).totalDegree ≤ 1
  /-- Whether the term carries $\mathrm{eq}(\tau, g)$ at the drawn record point. -/
  tau : Bool
  /-- The other columns. -/
  factors : List (Column P Field n ℓ)

namespace ProductTerm

variable {ℓ : Bool} (t : ProductTerm P Draw Field n ℓ) (p : P)
  (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) (τ : Fin n → Draw)

/-- The term's polynomial at the draw `c`. -/
def poly (c : Draw → F128) : MvPolynomial (Fin (n + ℓ.toNat)) F128 :=
  C (eval c (t.coef p)) *
    (cond t.tau (eqColumn ℓ fun i => c (τ i)) 1 * (t.factors.map (Column.poly p tab)).prod)

/-- The term's value at the point `x` from the endpoint values and the constants. -/
def value (c : Draw → F128) (κ sent : Field → F128) (x : Fin (n + ℓ.toNat) → F128) : F128 :=
  eval c (t.coef p) * (cond t.tau (eq (fun i => c (τ i)) (x ∘ recordVar ℓ)) 1 *
    (t.factors.map (Column.value p κ sent x)).prod)

/-- The term's sum over the cube, as a polynomial in the draw. -/
def sumPoly : MvPolynomial Draw F128 :=
  t.coef p * ∑ y : Fin (n + ℓ.toNat) → Fin 2,
    cond t.tau (eqDraw τ ((![0, 1] ∘ y) ∘ recordVar ℓ)) 1 *
      C (eval (![0, 1] ∘ y) (t.factors.map (Column.poly p tab)).prod)

/-- The degree bound of the term in variable `k`: the columns whose scope holds `k`. -/
def deg (k : Fin (n + ℓ.toNat)) : ℕ :=
  cond t.tau (if k.val < ℓ.toNat then 0 else 1) 0 + (t.factors.map (Column.deg · k)).sum

private theorem degreeOf_prod_le (k : Fin (n + ℓ.toNat)) (cs : List (Column P Field n ℓ)) :
    ((cs.map (Column.poly p tab)).prod).degreeOf k ≤ (cs.map (Column.deg · k)).sum := by
  induction cs with
  | nil => simp only [List.map_nil, List.prod_nil, List.sum_nil, ← C_1, degreeOf_C, le_refl]
  | cons c cs ih =>
    rw [List.map_cons, List.prod_cons, List.map_cons, List.sum_cons]
    exact (degreeOf_mul_le k _ _).trans (Nat.add_le_add (c.degreeOf_poly_le p tab k) ih)

theorem degreeOf_poly_le (c : Draw → F128) (k : Fin (n + ℓ.toNat)) :
    (t.poly p tab τ c).degreeOf k ≤ t.deg k := by
  refine (degreeOf_C_mul_le _ k _).trans ((degreeOf_mul_le k _ _).trans
    (Nat.add_le_add ?_ (degreeOf_prod_le p tab k t.factors)))
  cases t.tau
  · simp only [Bool.cond_false, ← C_1, degreeOf_C, le_refl]
  · exact degreeOf_eqColumn_le ℓ _ k

theorem value_honest (κ : Field → F128) (lane : Field → Bool) (z : Fin 1 → F128)
    (c : Draw → F128) (x : Fin (n + ℓ.toNat) → F128) (hs : ∀ col ∈ t.factors, col.Scoped lane)
    (hz : ∀ h : ℓ = true, z = fun k => x (Fin.cast (by rw [h]) (laneCube (Fin.castAdd n k)))) :
    t.value p τ c κ (fun f => endpointRead (lane f) z (x ∘ recordVar ℓ) (tab f)) x =
      eval x (t.poly p (fun f i k => tab f i k + κ f) τ c) := by
  simp only [value, poly, map_mul, eval_C, map_list_prod, List.map_map]
  congr 2
  · cases t.tau
    · simp only [Bool.cond_false, map_one]
    · simp only [Bool.cond_true, eval_eqColumn]
  · exact congrArg List.prod (List.map_congr_left fun col hcol =>
      col.value_honest p tab κ lane z x (hs col hcol) hz)

theorem cubeSum_poly (c : Draw → F128) :
    Hosted.cubeSum (t.poly p tab τ c) = eval c (t.sumPoly p tab τ) := by
  simp only [Hosted.cubeSum, poly, sumPoly, map_mul, map_sum, eval_C, Finset.mul_sum]
  refine Finset.sum_congr rfl fun y _ => congrArg (_ * ·) (congrArg (· * _) ?_)
  cases t.tau
  · simp only [Bool.cond_false, map_one]
  · simp only [Bool.cond_true, eval_eqColumn, eval_eqDraw]

theorem totalDegree_sumPoly_le : (t.sumPoly p tab τ).totalDegree ≤ n + 1 := by
  refine (totalDegree_mul _ _).trans ?_
  rw [add_comm n 1]
  refine Nat.add_le_add (t.coef_le p) ((totalDegree_finsetSum _ _).trans
    (Finset.sup_le fun y _ => (totalDegree_mul _ _).trans ?_))
  rw [totalDegree_C, Nat.add_zero]
  cases t.tau
  · simp only [Bool.cond_false, totalDegree_one, zero_le]
  · exact totalDegree_eqDraw_le τ _

end ProductTerm

/-- **The products of a member**: its target, an affine polynomial in the draw from the input
claims, and its terms. Rust's `member_target` and the member's `RecordCheck`. -/
structure MemberProducts (P Draw Field : Type) (n : ℕ) (ℓ : Bool) where
  /-- The member's claim as a polynomial in the draw. -/
  target : P → MvPolynomial Draw F128
  /-- The target is affine. -/
  target_le : ∀ p, (target p).totalDegree ≤ 1
  /-- The product terms. -/
  terms : List (ProductTerm P Draw Field n ℓ)

namespace MemberProducts

variable {ℓ : Bool} (M : MemberProducts P Draw Field n ℓ) (p : P)
  (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) (τ : Fin n → Draw)

/-- The member's polynomial at the draw `c`. -/
def poly (c : Draw → F128) : MvPolynomial (Fin (n + ℓ.toNat)) F128 :=
  (M.terms.map (ProductTerm.poly · p tab τ c)).sum

/-- The member's terminal at the point `x` from the endpoint values and the constants. -/
def value (c : Draw → F128) (κ sent : Field → F128) (x : Fin (n + ℓ.toNat) → F128) : F128 :=
  (M.terms.map (ProductTerm.value · p τ c κ sent x)).sum

/-- The member's gap: its target minus its sum over the cube, as a polynomial in the draw. -/
def gap : MvPolynomial Draw F128 :=
  M.target p - (M.terms.map (ProductTerm.sumPoly · p tab τ)).sum

/-- **The degree bound of variable `k`**: the most columns whose scope holds `k` in one term, and
at least one. Rust's `RecordCheck::scoped_degrees`. -/
def deg (k : Fin (n + ℓ.toNat)) : ℕ :=
  (M.terms.map (ProductTerm.deg · k)).foldr max 1

theorem one_le_deg (k : Fin (n + ℓ.toNat)) : 1 ≤ M.deg k := by
  unfold deg
  induction M.terms with
  | nil => exact le_rfl
  | cons t ts ih => exact ih.trans (le_max_right _ _)

theorem le_deg (k : Fin (n + ℓ.toNat)) : ∀ t ∈ M.terms, t.deg k ≤ M.deg k := by
  unfold deg
  induction M.terms with
  | nil => simp
  | cons t ts ih =>
    intro u hu
    rcases List.mem_cons.mp hu with rfl | hu
    · exact le_max_left _ _
    · exact (ih u hu).trans (le_max_right _ _)

theorem deg_le {k : Fin (n + ℓ.toNat)} {B : ℕ} (one : 1 ≤ B) (h : ∀ t ∈ M.terms, t.deg k ≤ B) :
    M.deg k ≤ B := by
  unfold deg
  revert h
  induction M.terms with
  | nil => exact fun _ => one
  | cons t ts ih =>
    exact fun h => max_le (h t List.mem_cons_self) (ih fun u hu => h u (List.mem_cons_of_mem _ hu))

theorem degreeOf_poly_le (c : Draw → F128) (k : Fin (n + ℓ.toNat)) :
    (M.poly p tab τ c).degreeOf k ≤ M.deg k :=
  degreeOf_list_sum_le _ k fun q hq => by
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hq
    exact (t.degreeOf_poly_le p tab τ c k).trans (M.le_deg k t ht)

/-- **Every committed column of the member reads its field by the field's scope.** -/
def Scoped (lane : Field → Bool) : Prop :=
  ∀ t ∈ M.terms, ∀ col ∈ t.factors, col.Scoped lane

theorem value_honest (κ : Field → F128) (lane : Field → Bool) (z : Fin 1 → F128)
    (c : Draw → F128) (x : Fin (n + ℓ.toNat) → F128) (hs : M.Scoped lane)
    (hz : ∀ h : ℓ = true, z = fun k => x (Fin.cast (by rw [h]) (laneCube (Fin.castAdd n k)))) :
    M.value p τ c κ (fun f => endpointRead (lane f) z (x ∘ recordVar ℓ) (tab f)) x =
      eval x (M.poly p (fun f i k => tab f i k + κ f) τ c) := by
  simp only [value, poly, map_list_sum, List.map_map]
  exact congrArg List.sum (List.map_congr_left fun t ht =>
    t.value_honest p tab τ κ lane z c x (hs t ht) hz)

theorem eval_gap (c : Draw → F128) :
    eval c (M.gap p tab τ) = eval c (M.target p) - Hosted.cubeSum (M.poly p tab τ c) := by
  simp only [gap, poly, map_sub, map_list_sum, cubeSum_list_sum, List.map_map]
  exact congrArg (_ - ·) (congrArg List.sum
    (List.map_congr_left fun t _ => (t.cubeSum_poly p tab τ c).symm))

theorem totalDegree_gap_le : (M.gap p tab τ).totalDegree ≤ n + 1 := by
  refine (totalDegree_sub _ _).trans (max_le ((M.target_le p).trans (by omega)) ?_)
  induction M.terms with
  | nil => simp
  | cons t ts ih =>
    rw [List.map_cons, List.sum_cons]
    exact (totalDegree_add _ _).trans (max_le (t.totalDegree_sumPoly_le p tab τ) ih)

end MemberProducts

end StraddlePort

end BinaryJoltQed.Piop.Stages
