import BinaryJoltQed.Piop.Memory.Value.Statements
import BinaryJoltQed.Piop.Stages.BatchCert
import BinaryJoltQed.Piop.Stages.MemoryValue

/-!
# `memory.value` is certified

This file proves that the stage `memoryValue` is perfectly complete and round-by-round sound,
from the identities of the claims of `memory.read` (`Memory.Value.inputLanguage`) to the openings
at `r₅` (`Memory.Value.outputLanguage`), with error `1 / |F|` at the draw of `(γ_v, γ_f)` and the
errors of the batch.

* The draw (`ramCoefficients_cert`): from true identities, the member claims hold at every
  `(γ_v, γ_f)`. If the register identity fails, the register claim fails at every draw; if a RAM
  identity fails, the combined RAM claim holds only when `(γ_v, γ_f)` cancels the nonzero pair of
  RAM errors, which has probability `1 / |F|`.
* The batch (`valueBatch_memberFacts`): each member's polynomial has degree at most four, its
  claim is its sum by the definition of `Pre`, and the terms are the members' values at `r₅`
  when the sent values are the openings, because the cycle tables extend to `lt(r₅, r₄)` and
  `eq(r₄, r₅)`.

## Main statements

* `valueBatch_memberFacts`: the members of `valueBatch` satisfy `Batch.MemberFacts`.
* `ramCoefficients_cert`: the draw of `(γ_v, γ_f)` is certified with error `1 / |F|`.
* `memoryValue_cert`: `memory.value` is certified.

## Implementation notes

The facts about the cycle tables (`mleAt_cube`, `mleAt_beforeTable`, `mleAt_equalityTable`,
`mleAt_affine`) are the private lemmas `mleAt_cube`, `before_at_point`, `equality_at_point` and
`affine_extension` of `Piop/Memory/Value/Proofs/Soundness.lean`, restated here because they are
private there; the degree bound is the one that `Memory.Value.memberSummand` carries.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Router.Slots (Checked)
open Memory.Value
open BinaryJoltQed.Protocol
open EvalContext (mleAt)
open Verifier.Transcript (F128)
open scoped ENNReal

attribute [local instance] Memory.Value.fieldComparison Memory.Value.lawfulFieldComparison

variable {config : ValueConfig}

/-! ## The cycle tables -/

/-- Little-endian multilinear extension is ArkLib's Boolean interpolation. -/
private theorem mleAt_cube {n : ℕ} (x : Fin n → F128) (f : (Fin n → Fin 2) → F128) :
    mleAt x (fun j => f (finFunctionFinEquiv.symm j)) =
      MvPolynomial.eval x (MvPolynomial.MLE f) := by
  rw [mleAt, MvPolynomial.MLE_eval, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Equiv.symm_apply_apply, ← eq_eq_eqTilde]
  congr 1
  unfold Protocol.eq
  exact Finset.prod_congr rfl fun i _ => by rw [Exec.bits_finFunctionFinEquiv, add_right_comm]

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

variable (config) in
/-- The right side of the RAM value identity, `∑_j lt(j, r₄) (RamRa Store Inc + ∑_P WA_P)(j) +
w eq(r₄, j) Store(j) Inc(p, j)`. -/
private def ramValueSum (x : ValueInput config) (d : config.Oracle.Data) : F128 :=
  ∑ j, (beforeTable x.r₄ j * (ramAddressTable config d x.aRam j * storeTable config d j *
      incrementTable config d x.p j + portWriteTable config d x.aRam x.p j) +
    protectionWeightAt config x.γp x.aRam * equalityTable x.r₄ j * storeTable config d j *
      incrementTable config d x.p j)

variable (config) in
/-- The right side of the final RAM identity, `∑_j (RamRa Store Inc + ∑_P WA_P)(j)`. -/
private def ramFinalSum (x : ValueInput config) (d : config.Oracle.Data) : F128 :=
  ∑ j, (ramAddressTable config d x.aRam j * storeTable config d j * incrementTable config d x.p j +
    portWriteTable config d x.aRam x.p j)

/-- The sum of the register polynomial is the right side of the register identity. -/
private theorem cubeSum_registers (x : MemberData config) (d : config.Oracle.Data) :
    Hosted.cubeSum (valuePolynomial config x d .registers) =
      ∑ j, beforeTable x.input.r₄ j * writeAddressTable config d x.input.aRam j *
        (1 + storeTable config d j) * incrementTable config d x.input.p j := by
  refine Eq.trans ?_ (finFunctionFinEquiv.sum_comp _)
  refine Finset.sum_congr rfl fun v _ => ?_
  simp only [valuePolynomial, registerResidual, map_add, map_mul, eval_cycle_vertex]
  ring

/-- The sum of the RAM polynomial combines the right sides of the two RAM identities. -/
private theorem cubeSum_ram (x : MemberData config) (d : config.Oracle.Data) :
    Hosted.cubeSum (valuePolynomial config x d .ram) =
      x.γ 0 * ramValueSum config x.input d + x.γ 1 * ramFinalSum config x.input d := by
  rw [ramValueSum, ramFinalSum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Eq.trans ?_ (finFunctionFinEquiv.sum_comp _)
  refine Finset.sum_congr rfl fun v _ => ?_
  simp only [valuePolynomial, ramResidual, map_add, map_mul, eval_cycle_vertex, ramWeightTable,
    protectionTable]
  ring

/-- At `r₅`, the register polynomial is its term at the true openings. -/
private theorem eval_registers (x : MemberData config) (d : config.Oracle.Data)
    (r₅ : Fin config.logT → F128) :
    MvPolynomial.eval r₅ (valuePolynomial config x d .registers) =
      (valueBatch config).term x r₅ ((valueBatch config).honestSent x r₅ d) .registers := by
  simp only [valuePolynomial, registerResidual, map_add, map_mul, eval_cycle, mleAt_beforeTable]
  rfl

/-- At `r₅`, the RAM polynomial is its term at the true openings. -/
private theorem eval_ram (x : MemberData config) (d : config.Oracle.Data)
    (r₅ : Fin config.logT → F128) :
    MvPolynomial.eval r₅ (valuePolynomial config x d .ram) =
      (valueBatch config).term x r₅ ((valueBatch config).honestSent x r₅ d) .ram := by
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
  show _ = x.γ 0 * ℓ * A * S * I + x.γ 1 * A * S * I +
    x.γ 0 * protectionWeightAt config x.input.γp x.input.aRam * eq x.input.r₄ r₅ * S * I +
    (x.γ 0 * ℓ + x.γ 1) * ∑ P, portValuesAt config x.input.aRam x.input.p r₅ d P
  ring

/-- **The members of `valueBatch` satisfy `MemberFacts`.** Each member's polynomial has degree at
most four in each cycle variable (`Memory.Value.memberSummand`). Its claim is its sum by the
definition of `Pre`. At the batch point `r₅`, each member's polynomial is its term at the true
openings, so the honest values give the terms, and true output claims say that the sent values
are the true openings. No member defers. -/
theorem valueBatch_memberFacts : (valueBatch config).MemberFacts where
  degree_le x d m k := by
    cases m
    · exact (congrFun (CPoly.degreeOf_equiv (S := F128)
        (p := registerResidual config d x (noCyclesFixed config))) k).symm.le.trans
          (((memberSummand config 0).poly (x, noCyclesFixed config) d).2 k)
    · exact (congrFun (CPoly.degreeOf_equiv (S := F128)
        (p := ramResidual config d x (noCyclesFixed config))) k).symm.le.trans
          (((memberSummand config 1).poly (x, noCyclesFixed config) d).2 k)
  claim_of_pre _ _ pre := pre
  pre_of_claim _ _ h := h
  honest_term x d r₅ m _ _ := by
    cases m
    exacts [(eval_registers x d r₅).symm, (eval_ram x d r₅).symm]
  honest_post _ _ _ _ _ := ⟨rfl, rfl⟩
  term_of_post x d r₅ _ sent _ post m _ := by
    obtain ⟨values, portValues⟩ := sent
    obtain ⟨honestValues, honestPorts⟩ := post
    change values = nativeValuesAt config x.input.aRam x.input.p r₅ d at honestValues
    change portValues = portValuesAt config x.input.aRam x.input.p r₅ d at honestPorts
    subst honestValues honestPorts
    cases m
    exacts [(eval_registers x d r₅).symm, (eval_ram x d r₅).symm]
  residual_of_post _ _ _ _ _ _ _ _ h := nomatch h

/-! ## The draw of the RAM coefficients -/

/-- From true identities, the member claims hold at every `(γ_v, γ_f)`. -/
private theorem pre_of_inputLanguage {x : ValueInput config} {d : config.Oracle.Data}
    (h : (x, d) ∈ inputLanguage config) (γ : Fin 2 → F128) :
    (valueBatch config).Pre ⟨x, γ⟩ d := by
  obtain ⟨registers, ramValue, ramFinal⟩ := h
  rintro (_ | _)
  · exact registers.trans (cubeSum_registers ⟨x, γ⟩ d).symm
  · refine Eq.trans ?_ (cubeSum_ram ⟨x, γ⟩ d).symm
    change γ 0 * (x.ramVal + _) + γ 1 * (x.ramFinal + _) = _
    rw [ramValue, ramFinal]
    rfl

/-- From false identities, the member claims hold with probability at most `1 / |F|` over
`(γ_v, γ_f)`. If the register identity fails, they never hold. Otherwise the errors
`(e_v, e_f)` of the RAM identities are not both zero, and the claims force
`γ_v e_v + γ_f e_f = 0`. -/
private theorem prob_pre_le {x : ValueInput config} {d : config.Oracle.Data}
    (h : (x, d) ∉ inputLanguage config) :
    Pr{let γ ← $ᵗ (Fin 2 → F128)}[(valueBatch config).Pre ⟨x, γ⟩ d] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let ι := initialMemoryAt config x.aRam x.p
  by_cases registers : RegisterIdentity config x d
  · let e : Fin 2 → F128 :=
      ![ramValueSum config x d - (x.ramVal + ι), ramFinalSum config x d - (x.ramFinal + ι)]
    have nonzero : e ≠ 0 := fun zero => h ⟨registers,
      (sub_eq_zero.mp (congrFun zero 0)).symm, (sub_eq_zero.mp (congrFun zero 1)).symm⟩
    refine le_trans (prEvent_mono_of_support _ _ _ fun γ _ pre => ?_)
      (Probability.prob_dotProduct_eq_zero_eq_inv_card e nonzero).le
    have ram : γ 0 * (x.ramVal + ι) + γ 1 * (x.ramFinal + ι) =
        γ 0 * ramValueSum config x d + γ 1 * ramFinalSum config x d :=
      (pre .ram).trans (cubeSum_ram ⟨x, γ⟩ d)
    simp only [Fin.sum_univ_two, e, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_fin_one]
    linear_combination -ram
  · refine le_trans (prEvent_mono_of_support _ _
      (fun γ : Fin 2 → F128 => ∑ j, ![1, 0] j * γ j = 0)
      fun γ _ pre => absurd ((pre .registers).trans (cubeSum_registers ⟨x, γ⟩ d)) registers)
      (Probability.prob_dotProduct_eq_zero_eq_inv_card _
        fun zero => one_ne_zero (congrFun zero 0)).le

variable (config) in
/-- **The draw of `(γ_v, γ_f)` is certified** with error `1 / |F|`: from true identities the
member claims hold at every draw, and from false identities at a fraction `1 / |F|` of draws. -/
theorem ramCoefficients_cert : (ramCoefficients config).Cert :=
  drawStage_cert (fun _ _ γ h => pre_of_inputLanguage h γ) fun _ _ h => prob_pre_le h

/-! ## The stage -/

variable (config) in
/-- **`memory.value` as a stage**, from the identities of the claims of `memory.read` to the
openings at `r₅`. The draw stage charges `1 / |F|` for `(γ_v, γ_f)` and the batch charges its
rounds. -/
def memoryValueStage : Stage config.Oracle (ValueInput config) (ValueOutput config) where
  spec := memoryValueSpec config
  script := memoryValue config
  Pre x d := (x, d) ∈ inputLanguage config
  Post y d := (y, d) ∈ outputLanguage config
  err := (ramCoefficients config).errThen (valueBatch config).stage.errThenOutput
  errBound := (Fintype.card F128 : ℝ≥0∞)⁻¹ + (valueBatch config).errBound

variable (config) in
/-- **`memory.value` is certified**: from true identities every honest run accepts with the true
openings at `r₅`, and from false identities a run ends with true openings only through a bad
draw of `(γ_v, γ_f)` or a bad challenge of the batch. -/
theorem memoryValue_cert : (memoryValueStage config).Cert := by
  have first := ramCoefficients_cert config
  have second := (valueBatch config).stage_cert valueBatch_memberFacts
  refine Stage.Cert.of_inputs ?_ ?_ ?_ ?_
  · exact fun x d => eval_bind_keeps (first.keeps x d) fun _ =>
      eval_bind_keeps (second.keeps _ d) fun _ _ => rfl
  · intro x d pre
    refine first.bindComplete pre fun drawn post => ?_
    exact CompleteAt.bind (second.completeAt post) fun _ _ reduced => completeAt_output reduced
  · intro x d
    refine first.bindScope (frame := True) (fun h => h.1) fun drawn => ?_
    exact (Checked.bind_of_accepts (second.soundAt _ d) fun _ _ => soundAt_output id).weaken
      (fun h => ⟨h, trivial⟩) fun _ _ h => h
  · exact first.sum_errThen_le second.sum_errThenOutput_le

end BinaryJoltQed.Piop.Stages
