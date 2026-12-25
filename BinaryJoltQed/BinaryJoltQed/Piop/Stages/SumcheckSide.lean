import BinaryJoltQed.Piop.Stages.Batch

/-!
# A side family on the Sum-check: an identity that the challenges finish

Let `h_i` be polynomials in the `n` variables of a Sum-check with a degree schedule, with degree at
most `deg_j` in the variable `X_j` of round `j`. The *side claim* is that every `h_i` is the zero
polynomial. The Sum-check finishes it: its output claim is that every `h_i` vanishes at the point
`r` of the challenges.

After the challenges `r₀, …, r_{k−1}` of the first `k` rounds, the side claim is that every
`h_i(r₀, …, r_{k−1}, X_k, …, X_{n−1})` is the zero polynomial. If one is nonzero, it is a nonzero
polynomial in `X_k` of degree at most `deg_k` over the polynomials in the later variables, so the
challenge `r_k` makes it zero with probability at most `deg_k / |F|`. That is the error of round
`k` of the Sum-check, so the side claim and the sum claim together have the Sum-check's error
(`Router.Slots.Checked.and`).

## Main definitions

* `SumcheckSide.fixPrefix`: a polynomial with its first variables set to a list of challenges.
* `SumcheckSide.language`: the side claim after the challenges recorded in the loop's statement.

## Main statements

* `SumcheckSide.prob_fixPrefix_append_le`: a challenge turns a nonzero partially evaluated
  polynomial into zero with probability at most its degree in the challenge's variable over `|F|`.
* `SumcheckSide.scheduledSound`: the round loop is sound from the side claim to its value at the
  challenges, at the loop's errors.
* `soundAt_sumcheckWithSchedule_side`: the same, for `sumcheckWithSchedule`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open scoped ENNReal NNReal

namespace SumcheckSide

variable {n : ℕ}

/-- The substitution that sets the variable `X_j` to the challenge `L_j` for `j < |L|`. -/
def prefixSubst (L : List F128) (j : Fin n) : MvPolynomial (Fin n) F128 :=
  if j.val < L.length then MvPolynomial.C (L.getD j 0) else MvPolynomial.X j

/-- **A polynomial after the challenges `L`**: `p(L₀, …, L_{|L|−1}, X_{|L|}, …, X_{n−1})`, with
the first `|L|` variables set to the challenges in draw order. -/
def fixPrefix (L : List F128) (p : MvPolynomial (Fin n) F128) : MvPolynomial (Fin n) F128 :=
  MvPolynomial.eval₂ MvPolynomial.C (prefixSubst L) p

/-- The substitution of the next round: the variables of `L` are set to its challenges, `X_{|L|}`
becomes the variable of a univariate polynomial, and the later variables stay. -/
def roundSubst (L : List F128) (j : Fin n) : Polynomial (MvPolynomial (Fin n) F128) :=
  if j.val < L.length then Polynomial.C (MvPolynomial.C (L.getD j 0))
  else if j.val = L.length then Polynomial.X else Polynomial.C (MvPolynomial.X j)

/-- The polynomial after the challenges `L` as a univariate polynomial in `X_{|L|}`, whose
coefficients are polynomials in the later variables. -/
def roundPoly (L : List F128) (p : MvPolynomial (Fin n) F128) :
    Polynomial (MvPolynomial (Fin n) F128) :=
  MvPolynomial.eval₂ (Polynomial.C.comp MvPolynomial.C) (roundSubst L) p

/-- Evaluating the univariate polynomial substitutes its values into the variables. -/
theorem eval_roundPoly (L : List F128) (p : MvPolynomial (Fin n) F128)
    (a : MvPolynomial (Fin n) F128) (σ : Fin n → MvPolynomial (Fin n) F128)
    (hσ : ∀ j, (roundSubst L j).eval a = σ j) :
    (roundPoly L p).eval a = MvPolynomial.eval₂ MvPolynomial.C σ p := by
  rw [roundPoly, ← Polynomial.coe_evalRingHom, MvPolynomial.eval₂_comp_left]
  congr 1
  · exact RingHom.ext fun c => by simp
  · exact funext fun j => hσ j

/-- At a challenge `r`, the univariate polynomial gives the polynomial after the challenges
`L ++ [r]`. -/
theorem eval_C_roundPoly (L : List F128) (p : MvPolynomial (Fin n) F128) (r : F128) :
    (roundPoly L p).eval (MvPolynomial.C r) = fixPrefix (L ++ [r]) p := by
  refine eval_roundPoly L p _ _ fun j => ?_
  simp only [roundSubst, prefixSubst, List.length_append, List.length_singleton]
  by_cases lt : j.val < L.length
  · simp [lt, Nat.lt_succ_of_lt lt]
  by_cases eq : j.val = L.length
  · simp [eq]
  · simp [lt, eq, show ¬ j.val < L.length + 1 by omega]

/-- At the variable `X_{|L|}`, the univariate polynomial gives back the polynomial after `L`. -/
theorem eval_X_roundPoly (L : List F128) (p : MvPolynomial (Fin n) F128) (h : L.length < n) :
    (roundPoly L p).eval (MvPolynomial.X ⟨L.length, h⟩) = fixPrefix L p := by
  refine eval_roundPoly L p _ _ fun j => ?_
  simp only [roundSubst, prefixSubst]
  by_cases lt : j.val < L.length
  · simp [lt]
  by_cases eq : j.val = L.length
  · simp [show j = ⟨L.length, h⟩ from Fin.ext eq]
  · simp [lt, eq]

/-- With no challenges, the polynomial is unchanged. -/
theorem fixPrefix_nil (p : MvPolynomial (Fin n) F128) : fixPrefix [] p = p := by
  rw [fixPrefix, show prefixSubst (n := n) [] = MvPolynomial.X from funext fun j => by
    simp [prefixSubst]]
  exact MvPolynomial.eval₂_eta p

/-- With all `n` challenges, the polynomial is the constant of its value at their point. -/
theorem fixPrefix_full {L : List F128} (h : L.length = n) (p : MvPolynomial (Fin n) F128) :
    fixPrefix L p = MvPolynomial.C (MvPolynomial.eval (Hosted.pointOfChallenges n L) p) := by
  rw [MvPolynomial.eval, MvPolynomial.coe_eval₂Hom, MvPolynomial.eval₂_comp_left,
    RingHom.comp_id, fixPrefix]
  congr 1
  exact funext fun j => by simp [prefixSubst, h, Hosted.pointOfChallenges]

/-- The univariate polynomial has degree at most the degree of `p` in `X_{|L|}`. -/
theorem natDegree_roundPoly_le (L : List F128) (p : MvPolynomial (Fin n) F128)
    (h : L.length < n) : (roundPoly L p).natDegree ≤ p.degreeOf ⟨L.length, h⟩ := by
  have each (j : Fin n) : (roundSubst L j).natDegree ≤ if j = ⟨L.length, h⟩ then 1 else 0 := by
    by_cases lt : j.val < L.length
    · simp [roundSubst, lt, show j ≠ ⟨L.length, h⟩ from fun e => by simp [e] at lt]
    by_cases eq : j.val = L.length
    · simp [roundSubst, show j = ⟨L.length, h⟩ from Fin.ext eq]
    · simp [roundSubst, lt, eq, show j ≠ ⟨L.length, h⟩ from fun e => eq (congrArg Fin.val e)]
  rw [roundPoly, MvPolynomial.eval₂_eq']
  refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun m hm => ?_
  refine (Polynomial.natDegree_C_mul_le _ _).trans ((Polynomial.natDegree_prod_le _ _).trans ?_)
  refine (Finset.sum_le_sum fun j _ => Polynomial.natDegree_pow_le.trans
    (Nat.mul_le_mul_left (m j) (each j))).trans ?_
  simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  exact MvPolynomial.monomial_le_degreeOf _ hm

/-- **A challenge turns a nonzero polynomial into zero with probability at most `D / |F|`**: if
`p` after the challenges `L` is nonzero and has degree at most `D` in `X_{|L|}`, a uniform
challenge `r` makes `p` after `L ++ [r]` zero with probability at most `D / |F|`, since `r` is
then a root of a nonzero univariate polynomial of degree at most `D`. -/
theorem prob_fixPrefix_append_le {L : List F128} {p : MvPolynomial (Fin n) F128}
    (h : L.length < n) (hp : fixPrefix L p ≠ 0) {D : ℕ} (hD : p.degreeOf ⟨L.length, h⟩ ≤ D) :
    Pr{let r ← $ᵗ F128}[fixPrefix (L ++ [r]) p = 0] ≤
      (((D : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  have ne : roundPoly L p ≠ 0 := fun h0 => hp (by
    rw [← eval_X_roundPoly L p h, h0, Polynomial.eval_zero])
  have deg := (natDegree_roundPoly_le L p h).trans hD
  have bound := Probability.prob_degreeLE_eval_embedding_eq_le
    ⟨MvPolynomial.C, MvPolynomial.C_injective _ _⟩
    (p := ⟨roundPoly L p, Polynomial.mem_degreeLE.mpr (Polynomial.degree_le_of_natDegree_le deg)⟩)
    (q := 0) fun h0 => ne (congrArg Subtype.val h0)
  simpa only [Function.Embedding.coeFn_mk, ZeroMemClass.coe_zero, Polynomial.eval_zero,
    eval_C_roundPoly] using bound

variable {O : OracleBundle} {ι : Type}

/-- **The side claim after the recorded challenges**: in a statement of the loop with `k`
variables left, whose recorded challenges are `L`, if `|L| + k = n` then every `h_i` after the
challenges `L` is the zero polynomial. -/
def language (side : O.Data → ι → MvPolynomial (Fin n) F128) (bound k : ℕ) :
    Set ((F128 × (sumcheckSummand O bound).Stmt k) × O.Data) :=
  {q | q.1.2.2.length + k = n → ∀ i, fixPrefix q.1.2.2 (side q.2 i) = 0}

/-- **One round keeps a false side claim false** except with probability at most the round's
degree over `|F|`. -/
theorem roundSound (schedule : Fin n → ℕ) (side : O.Data → ι → MvPolynomial (Fin n) F128)
    (deg : ∀ d i j, (side d i).degreeOf j ≤ schedule j) (bound : ℕ) (k : Fin n) :
    (Choreo.oracleVerifier ((sumcheckSummand O bound).roundWith ![0, 1]
      (Hosted.scheduledCodec bound (Hosted.degreeLeftOf schedule k)) k)).rbrSoundnessUsing
      (language side bound (k + 1)) (language side bound k)
      ⟨Choreo.uniformDraw
        (Hosted.scheduledCodec bound (Hosted.degreeLeftOf schedule k)).roundProtocolSpec⟩
      (fun _ => (((Hosted.degreeLeftOf schedule k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨⟨t, x⟩, data⟩ hfalse => ?_
  have hlen : x.2.length + (k + 1) = n := by
    by_contra h
    exact hfalse fun h' => absurd h' h
  refine .messageKeep fun _ => .oracleChallenge
    (fun r => ∀ i, fixPrefix (x.2 ++ [r]) (side data i) = 0) (fun _ => ?_)
    fun r => .done fun hbad hacc => hbad ?_
  · obtain ⟨i, hi⟩ : ∃ i, fixPrefix x.2 (side data i) ≠ 0 := by
      by_contra! h
      exact hfalse fun _ => h
    refine (prEvent_mono _ _ _ fun r hr => hr i).trans
      (prob_fixPrefix_append_le (by omega) hi ?_)
    rw [Hosted.degreeLeftOf, dite_eq_left k.isLt]
    exact (deg data i _).trans (le_of_eq (congrArg schedule (Fin.ext (by dsimp only; omega))))
  · erw [Choreo.oracleVerifier_validAcceptance_iff, Sumcheck.Summand.eval_roundWith,
      Sumcheck.Summand.eval_round] at hacc
    simp only [List.mem_singleton, forall_eq] at hacc
    refine hacc.2 (show (x.2 ++ [r]).length + (k : ℕ) = n from ?_)
    rw [List.length_append, List.length_singleton]
    omega

/-- **The round loop is sound for the side claim**: from polynomials `h_i` not all zero, a run
ends with every `h_i` zero at the recorded challenges only through a bad challenge, whose
probability is the loop's error at that round. -/
theorem scheduledSound (schedule : Fin n → ℕ) (side : O.Data → ι → MvPolynomial (Fin n) F128)
    (deg : ∀ d i j, (side d i).degreeOf j ≤ schedule j) (bound : ℕ)
    (x₀ : (Hosted.symbolicSummand O bound).Stmt n) :
    (Choreo.oracleVerifier fun t : F128 => Hosted.scheduledSumcheck (sumcheckSummand O bound)
      (Hosted.degreeLeftOf schedule) n Unit (t, (x₀, []))).rbrSoundnessUsing
      {q | ∀ i, side q.2 i = 0}
      {q | ∀ i, MvPolynomial.eval (Hosted.pointOfChallenges n q.1.2.2) (side q.2 i) = 0}
      ⟨Choreo.uniformDraw
        (Hosted.scheduledSumcheckProtocolSpec bound (Hosted.degreeLeftOf schedule) n)⟩
      (Hosted.scheduledRbrError bound (Hosted.degreeLeftOf schedule) n) := by
  refine Hosted.specializeSound (s := fun _ : F128 => Hosted.scheduledSumcheck
      (sumcheckSummand O bound) (Hosted.degreeLeftOf schedule) n)
    (mid := fun _ => language side bound n) (fun t => (t, (x₀, [])))
    (fun _ _ h i => by simpa only [fixPrefix_nil] using h (Nat.zero_add n) i) fun _ => ?_
  refine Choreo.rbrSoundness_repeatDown
    (T := fun k => F128 × (sumcheckSummand O bound).Stmt k) (B := fun _ => O)
    (W := fun _ => Unit)
    (p := fun k => (Hosted.scheduledCodec bound (Hosted.degreeLeftOf schedule k)).roundProtocolSpec)
    n (fun k => (sumcheckSummand O bound).roundWith ![0, 1]
      (Hosted.scheduledCodec bound (Hosted.degreeLeftOf schedule k)) k)
    ((sumcheckSummand O bound).sumcheckWith ![0, 1] (Hosted.scheduledCodec bound 0) 0)
    (language side bound) _ (roundSound schedule side deg bound) ?_
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨t, x⟩, data⟩ hx => ?_
  refine .done fun _ hacc => hx fun hlen i => ?_
  have ht := ((Choreo.oracleVerifier_validAcceptance_iff _ (t, x) data _ _).mp hacc).2
  rw [fixPrefix_full hlen]
  exact (congrArg MvPolynomial.C (ht i)).trans (map_zero _)

end SumcheckSide

/-- **The Sum-check with a degree schedule is sound for a side family**: let `h_i` be polynomials
of the committed data in the rounds' variables, of degree at most `degree j` in each variable
`X_j`. From some `h_i` nonzero, a run ends with every `h_i` zero at the point of the challenges
only through a round `j` whose challenge is bad, which has probability at most `degree j / |F|`,
the error of the Sum-check in that round. The data is kept, so the output reads `h_i` at the same
data. -/
theorem soundAt_sumcheckWithSchedule_side {O : OracleBundle} {n : ℕ} {ι : Type}
    {g : O.Data → MvPolynomial (Fin n) F128} {degree : Fin n → ℕ}
    (side : O.Data → ι → MvPolynomial (Fin n) F128)
    (deg : ∀ d i j, (side d i).degreeOf j ≤ degree j) (c : SumClaim) (d : O.Data) :
    SoundAt (sumcheckWithSchedule g degree c) d (∀ i, side d i = 0)
      (fun e o => ∀ i, MvPolynomial.eval e.point (side o i) = 0)
      (Hosted.scheduledRbrError (Finset.univ.sup degree) (degreeLeft degree) n) :=
  soundAt_liftContext (Checked.of_sound (SumcheckSide.scheduledSound degree side deg _ _)
    (a := c.value) id fun _ hp => hp) fun _ _ h => h

end BinaryJoltQed.Piop.Stages
