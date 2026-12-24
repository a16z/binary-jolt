import BinaryJoltQed.Piop.Memory.Value.Proofs.Soundness
import BinaryJoltQed.Piop.Stages.BatchCert
import BinaryJoltQed.Piop.Stages.Memory.Value

/-!
# `memory.value` is certified

This file proves that the stage `memoryValueStage` is perfectly complete and round-by-round
sound, from the identities of the claims of `memory.read` (`Memory.Value.inputLanguage`) to the
openings at `r₅` (`Memory.Value.outputLanguage`). The error is `1 / |F|` at the draw of
`(γ_v, γ_f)`, `1 / |F|` at the batching coefficients and `4 / |F|` at each of the `t` rounds: in
total `2 / |F| + 4t / |F|`.

The draw charges `1 / |F|` because a failed RAM identity leaves a nonzero pair of RAM errors that
`(γ_v, γ_f)` must cancel. The batch needs only the member facts: each member's polynomial has
degree at most four, and at `r₅` it is its term at the openings, because the cycle tables extend
to `lt(r₅, r₄)` and `eq(r₄, r₅)`.

## Main statements

* `valueBatch_memberFacts`: the members of `valueBatch` satisfy `Batch.MemberFacts`.
* `ramCoefficients_cert`: the draw of `(γ_v, γ_f)` is certified with error `1 / |F|`.
* `memoryValue_cert`: `memory.value` is certified.

## Implementation notes

The extensions of the cycle tables `lt(·, r₄)` and `eq(r₄, ·)` and the affine extension
(`mleAt_beforeTable`, `mleAt_equalityTable`, `mleAt_affine`) restate the lemmas
`before_at_point`, `equality_at_point` and `affine_extension` of
`Piop/Memory/Value/Proofs/Soundness.lean`, which `Piop/Memory/Value/Proofs/Pair.lean` opens as
private lemmas.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Memory.Value
open BinaryJoltQed.Protocol
open EvalContext (mleAt)
open Verifier.Transcript (F128)
open scoped ENNReal

attribute [local instance] Memory.Value.fieldComparison Memory.Value.lawfulFieldComparison

variable {config : ValueConfig}

/-! ## The cycle tables -/

/-- `lt(j, r₄)` extends to `lt(x, r₄)`. -/
private theorem mleAt_beforeTable (r₄ x : Fin config.logT → F128) :
    mleAt x (beforeTable r₄) = lt x r₄ := by
  let indicator := fun a b : Fin (2 ^ config.logT) => if a < b then (1 : F128) else 0
  have split (point : Fin config.logT → F128) := (mleAt_cube (Fin.append point r₄)
    (BooleanTable.ofTwo _ _ indicator).eval).symm.trans
      (Exec.BooleanTable.extension_ofTwo indicator point r₄)
  rw [lt_eq_MLE]
  refine Eq.trans ?_ (split x).symm
  refine congrArg (mleAt x) (funext fun a => ?_)
  rw [beforeTable, lt_eq_MLE]
  refine (split (bits a)).trans ?_
  simp only [mleAt, eq_bits, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_univ, ite_true]

/-- `eq(r₄, j)` extends to `eq(r₄, x)`. -/
private theorem mleAt_equalityTable (r₄ x : Fin config.logT → F128) :
    mleAt x (equalityTable r₄) = eq r₄ x := by
  let f := fun v : Fin config.logT → Fin 2 => equalityTable r₄ (finFunctionFinEquiv v)
  have poly : MvPolynomial.eqPolynomial r₄ = MvPolynomial.MLE f := by
    refine MvPolynomial.eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _
      (MvPolynomial.eqPolynomial_degreeOf _) fun v => ?_
    unfold f equalityTable
    rw [eq_eq_eqTilde, show (bits (finFunctionFinEquiv v) : Fin config.logT → F128) =
      fun i => ((v i : ℕ) : F128) from funext (Exec.bits_finFunctionFinEquiv v)]
    rfl
  rw [eq_eq_eqTilde, MvPolynomial.eqTilde, poly, ← mleAt_cube]
  simp only [f, Equiv.apply_symm_apply]

/-- Extension is affine in a table. -/
private theorem mleAt_affine {n : ℕ} (x : Fin n → F128) (a b : F128) (t : Fin (2 ^ n) → F128) :
    mleAt x (fun j => a * t j + b) = a * mleAt x t + b := by
  have one := Exec.mleAt_one x
  simp only [mleAt, mul_one] at one
  simp only [mleAt, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, one, one_mul,
    Finset.mul_sum, mul_left_comm]

/-- At a vertex `v` of the cycle cube, a cycle table takes its value at the cycle `v`. -/
private theorem eval_cycle_vertex (t : Fin (2 ^ config.logT) → F128)
    (v : Fin config.logT → Fin 2) :
    MvPolynomial.eval ((![0, 1] : Fin 2 → F128) ∘ v)
      (CPoly.polyRingEquiv (restrictedCycle (noCyclesFixed config) t)) =
        t (finFunctionFinEquiv v) := by
  have grid : (![0, 1] : Fin 2 → F128) ∘ v = fun i => ((v i : ℕ) : F128) := funext fun i => by
    rw [Function.comp_apply]
    generalize v i = b
    fin_cases b <;> simp
  rw [CPoly.coe_polyRingEquiv, ← CPoly.eval_equiv, grid, restrictedCycle,
    Spartan.eval_restrictTable_boolean, noCyclesFixed, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean]

/-- At a point `x`, a cycle table takes the value of its extension at `x`. -/
private theorem eval_cycle (t : Fin (2 ^ config.logT) → F128) (x : Fin config.logT → F128) :
    MvPolynomial.eval x (CPoly.polyRingEquiv (restrictedCycle (noCyclesFixed config) t)) =
      mleAt x t := by
  rw [CPoly.coe_polyRingEquiv, restrictedCycle, noCyclesFixed]
  simp only [Spartan.restrictTable_eq_MLE, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean]
  rw [CPoly.CMvPolynomial.fromCMvPolynomial_MLE, ← mleAt_cube]
  simp only [Equiv.apply_symm_apply]

/-! ## The members -/

/-- The register identity says that the register claim is the sum of the register polynomial. -/
private theorem registerIdentity_iff (x : MemberData config) (d : config.Oracle.Data) :
    RegisterIdentity config x.input d ↔
      valueClaim config x .registers = Hosted.cubeSum (valuePolynomial config x d .registers) := by
  refine Eq.congr_right (Eq.trans ?_ (finFunctionFinEquiv.sum_comp _)).symm
  refine Finset.sum_congr rfl fun v _ => ?_
  simp only [valuePolynomial, registerResidual, map_add, map_mul, eval_cycle_vertex]
  ring

/-- The sum of the RAM polynomial is `γ_v S_v + γ_f S_f`, where `S_v` and `S_f` are the right
sides of the RAM value identity and the final RAM identity. -/
private theorem cubeSum_ram (x : ValueInput config) (d : config.Oracle.Data) :
    ∃ S_v S_f : F128,
      (RamValueIdentity config x d ↔ x.ramVal + initialMemoryAt config x.aRam x.p = S_v) ∧
      (RamFinalIdentity config x d ↔ x.ramFinal + initialMemoryAt config x.aRam x.p = S_f) ∧
      ∀ γ, Hosted.cubeSum (valuePolynomial config ⟨x, γ⟩ d .ram) = γ 0 * S_v + γ 1 * S_f :=
  ⟨_, _, Iff.rfl, Iff.rfl, fun γ => by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Eq.trans ?_ (finFunctionFinEquiv.sum_comp _)
    refine Finset.sum_congr rfl fun v _ => ?_
    simp only [valuePolynomial, ramResidual, map_add, map_mul, eval_cycle_vertex, ramWeightTable,
      protectionTable]
    ring⟩

/-- At `r₅`, the register polynomial is its term at the true openings. -/
private theorem eval_registers (x : MemberData config) (d : config.Oracle.Data)
    (r₅ : Fin config.logT → F128) :
    (valueBatch config).term x r₅ ((valueBatch config).honestSent x r₅ d) .registers =
      MvPolynomial.eval r₅ (valuePolynomial config x d .registers) := by
  simp only [valuePolynomial, registerResidual, map_add, map_mul, eval_cycle, mleAt_beforeTable]
  rfl

/-- At `r₅`, the RAM polynomial is its term at the true openings. -/
private theorem eval_ram (x : MemberData config) (d : config.Oracle.Data)
    (r₅ : Fin config.logT → F128) :
    (valueBatch config).term x r₅ ((valueBatch config).honestSent x r₅ d) .ram =
      MvPolynomial.eval r₅ (valuePolynomial config x d .ram) := by
  have weight : mleAt r₅ (ramWeightTable x) = x.γ 0 * lt r₅ x.input.r₄ + x.γ 1 :=
    (mleAt_affine r₅ (x.γ 0) (x.γ 1) (beforeTable x.input.r₄)).trans
      (by rw [mleAt_beforeTable])
  have protection : mleAt r₅ (protectionTable config x) =
      x.γ 0 * protectionWeightAt config x.input.γp x.input.aRam * eq x.input.r₄ r₅ := by
    have h := mleAt_affine r₅ (x.γ 0 * protectionWeightAt config x.input.γp x.input.aRam) 0
      (equalityTable x.input.r₄)
    simp only [add_zero, mleAt_equalityTable] at h
    exact h
  have ports : mleAt r₅ (portWriteTable config d x.input.aRam x.input.p) =
      ∑ P, portValuesAt config x.input.aRam x.input.p r₅ d P := by
    simp only [mleAt, portWriteTable, portValuesAt, Finset.mul_sum]
    exact Finset.sum_comm
  simp only [valuePolynomial, ramResidual, map_add, map_mul, eval_cycle, weight, protection,
    ports]
  let ℓ := lt r₅ x.input.r₄
  let A := mleAt r₅ (ramAddressTable config d x.input.aRam)
  let S := mleAt r₅ (storeTable config d)
  let I := mleAt r₅ (incrementTable config d x.input.p)
  show x.γ 0 * ℓ * A * S * I + x.γ 1 * A * S * I +
    (x.γ 0 * ℓ + x.γ 1) * ∑ P, portValuesAt config x.input.aRam x.input.p r₅ d P +
    x.γ 0 * protectionWeightAt config x.input.γp x.input.aRam * eq x.input.r₄ r₅ * S * I = _
  ring

/-- Each member's polynomial has degree at most four in each cycle variable: the bound that
`Memory.Value.memberSummand` carries, moved to Mathlib polynomials by `CPoly.polyRingEquiv`. -/
private theorem degreeOf_valuePolynomial_le (x : MemberData config) (d : config.Oracle.Data)
    (m : ValueMember) (k : Fin config.logT) : (valuePolynomial config x d m).degreeOf k ≤ 4 := by
  cases m
  · exact (congrFun (CPoly.degreeOf_equiv (S := F128)
      (p := registerResidual config d x (noCyclesFixed config))) k).symm.le.trans
        (((memberSummand config 0).poly (x, noCyclesFixed config) d).2 k)
  · exact (congrFun (CPoly.degreeOf_equiv (S := F128)
      (p := ramResidual config d x (noCyclesFixed config))) k).symm.le.trans
        (((memberSummand config 1).poly (x, noCyclesFixed config) d).2 k)

/-- **The members of `valueBatch` satisfy `MemberFacts`.** No member defers, the claims are
the sums by the definition of `Pre`, and true output claims say that the sent values are the
true openings. Each member's polynomial has degree at most four in each cycle variable, and at
the batch point `r₅` it is its term at the true openings. -/
theorem valueBatch_memberFacts : (valueBatch config).MemberFacts :=
  .ofHonest _ rfl (fun _ _ => Iff.rfl) (fun _ _ _ _ _ _ => ValueSent.ext_iff)
    degreeOf_valuePolynomial_le fun x d r₅ m => by
      cases m
      exacts [eval_registers x d r₅, eval_ram x d r₅]

/-! ## The draw of the RAM coefficients -/

/-- From true identities, the member claims hold at every `(γ_v, γ_f)`. -/
private theorem pre_of_inputLanguage {x : ValueInput config} {d : config.Oracle.Data}
    (h : (x, d) ∈ inputLanguage config) (γ : Fin 2 → F128) :
    (valueBatch config).Pre ⟨x, γ⟩ d := by
  obtain ⟨registers, ramValue, ramFinal⟩ := h
  obtain ⟨S_v, S_f, value, final, sum⟩ := cubeSum_ram x d
  rintro (_ | _)
  · exact (registerIdentity_iff ⟨x, γ⟩ d).mp registers
  · change γ 0 * (x.ramVal + _) + γ 1 * (x.ramFinal + _) = _
    rw [sum, value.mp ramValue, final.mp ramFinal]

/-- From false identities, the member claims hold with probability at most `1 / |F|` over
`(γ_v, γ_f)`. If the register identity fails, they never hold. Otherwise the errors
`(e_v, e_f)` of the RAM identities are not both zero, and the claims force
`γ_v e_v + γ_f e_f = 0`. -/
private theorem prob_pre_le {x : ValueInput config} {d : config.Oracle.Data}
    (h : (x, d) ∉ inputLanguage config) :
    Pr{let γ ← $ᵗ (Fin 2 → F128)}[(valueBatch config).Pre ⟨x, γ⟩ d] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  obtain ⟨S_v, S_f, value, final, sum⟩ := cubeSum_ram x d
  let ι := initialMemoryAt config x.aRam x.p
  by_cases registers : RegisterIdentity config x d
  · let e : Fin 2 → F128 := ![S_v - (x.ramVal + ι), S_f - (x.ramFinal + ι)]
    have nonzero : e ≠ 0 := fun zero => h ⟨registers,
      value.mpr (sub_eq_zero.mp (congrFun zero 0)).symm,
      final.mpr (sub_eq_zero.mp (congrFun zero 1)).symm⟩
    refine le_trans (prEvent_mono_of_support _ _ _ fun γ _ pre => ?_)
      (Probability.prob_dotProduct_eq_zero_eq_inv_card e nonzero).le
    have ram : γ 0 * (x.ramVal + ι) + γ 1 * (x.ramFinal + ι) = γ 0 * S_v + γ 1 * S_f :=
      (pre .ram).trans (sum γ)
    simp only [Fin.sum_univ_two, e, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_fin_one]
    linear_combination -ram
  · refine le_trans (prEvent_mono_of_support _ _
      (fun γ : Fin 2 → F128 => ∑ j, ![1, 0] j * γ j = 0)
      fun γ _ pre => absurd ((registerIdentity_iff ⟨x, γ⟩ d).mpr (pre .registers)) registers)
      (Probability.prob_dotProduct_eq_zero_eq_inv_card _
        fun zero => one_ne_zero (congrFun zero 0)).le

variable (config) in
/-- **The draw of `(γ_v, γ_f)` is certified** with error `1 / |F|`: from true identities the
member claims hold at every draw, and from false identities at a fraction `1 / |F|` of draws. -/
theorem ramCoefficients_cert : (ramCoefficients config).Cert :=
  drawStage_cert (fun _ _ γ h => pre_of_inputLanguage h γ) fun _ _ h => prob_pre_le h

/-! ## The stage -/

variable (config) in
/-- **`memory.value` is certified**, with total error `2 / |F| + 4t / |F|`: from true identities
every honest run accepts with the true openings at `r₅`, and from false identities a run ends
with true openings only through a bad draw of `(γ_v, γ_f)` or a bad challenge of the batch. -/
theorem memoryValue_cert : (memoryValueStage config).Cert :=
  (ramCoefficients_cert config).seq ((valueBatch config).stage_cert valueBatch_memberFacts)
    fun _ _ => Iff.rfl

end BinaryJoltQed.Piop.Stages
