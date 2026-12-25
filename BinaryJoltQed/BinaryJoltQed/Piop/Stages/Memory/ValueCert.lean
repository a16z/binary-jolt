import BinaryJoltQed.Piop.Stages.BatchCert
import BinaryJoltQed.Piop.Stages.Memory.Value

/-!
# `memory.value` is certified

This file proves that the stage `memoryValueStage` is perfectly complete and round-by-round
sound, from the identities of the claims of `memory.read` (`valueInputLanguage`) to the
openings at `r₅` (`valueOutputLanguage`). The error is `1 / |F|` at the draw of
`(γ_v, γ_f)`, `1 / |F|` at the batching coefficients and `4 / |F|` at each of the `t` rounds: in
total `(4t + 2) / |F|` (`memoryValueStage_errBound`).

The draw charges `1 / |F|` because a failed RAM identity leaves a nonzero pair of RAM errors that
`(γ_v, γ_f)` must cancel. The batch needs only the member facts: each member's polynomial has
degree at most four, and at `r₅` it is its term at the openings, because the cycle tables
`lt(·, r₄)` and `eq(r₄, ·)` read as `lt(r₅, r₄)` and `eq(r₄, r₅)` at `r₅` (`mleAt_lt`,
`mleAt_eq`).

The file also proves that the three identities say that the three value claims of `memory.read`
are the openings of the register value, protected RAM value and final RAM tables
(`valueInputLanguage_iff`), which the block `Memory/Block.lean` uses to join the two stages.

## Main statements

* `valueBatch_memberFacts`: the members of `valueBatch` satisfy `Batch.MemberFacts`.
* `ramCoefficients_cert`: the draw of `(γ_v, γ_f)` is certified with error `1 / |F|`.
* `memoryValueStage_cert`: `memory.value` is certified.
* `valueInputLanguage_iff`: the identities are the openings of the value tables.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open MvPolynomial (MLE eval)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open Verifier.Transcript (F128)
open scoped ENNReal

variable {admitted : Admitted}

/-! ## The members -/

section Members

variable (x : WithValue (ValueInput admitted) (Fin 2 → F128)) (bits : BitTable admitted)

/-- The register polynomial sums to the right side of the register identity. -/
private theorem cubeSum_registers :
    Hosted.cubeSum (valuePolynomial x bits .registers) =
      ∑ j, lt (Protocol.bits j) x.claims.r₄ * writeAddressTable bits x.claims.aRam j *
        (1 + storeTable bits j) * incrementTable bits x.claims.p j := by
  refine (cubeSum_prod_MLE _).trans ((sum_onePart fun j =>
    ∏ i, registerFactors bits x.claims i j).trans ?_)
  simp only [Fin.prod_univ_four]
  rfl

/-- The RAM polynomial sums to `γ_v S_v + γ_f S_f`, where `S_v` and `S_f` are the right sides of
the RAM value identity and the final RAM identity. -/
private theorem cubeSum_ram :
    Hosted.cubeSum (valuePolynomial x bits .ram) =
      x.value 0 * ∑ j, (lt (Protocol.bits j) x.claims.r₄ * ramAddressTable bits x.claims.aRam j *
          storeTable bits j * incrementTable bits x.claims.p j +
        protectionWeightAt x.claims.γp x.claims.aRam * eq x.claims.r₄ (Protocol.bits j) *
          storeTable bits j * incrementTable bits x.claims.p j) +
      x.value 1 * ∑ j, ramAddressTable bits x.claims.aRam j * storeTable bits j *
        incrementTable bits x.claims.p j := by
  change Hosted.cubeSum (∏ i, MLE (onePart (ramWriteFactors bits x.claims x.value i)) +
    ∏ i, MLE (onePart (protectionFactors bits x.claims x.value i))) = _
  rw [cubeSum_add, cubeSum_prod_MLE, cubeSum_prod_MLE]
  refine (congrArg₂ (· + ·) (sum_onePart fun j => ∏ i, ramWriteFactors bits x.claims x.value i j)
    (sum_onePart fun j => ∏ i, protectionFactors bits x.claims x.value i j)).trans ?_
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Fin.prod_univ_four, Fin.prod_univ_three, ramWriteFactors, protectionFactors,
    Matrix.cons_val]
  ring

end Members

/-- Each member's polynomial has degree at most four in each cycle variable: each is a product of
at most four multilinear extensions, or a sum of two such products. -/
private theorem degreeOf_valuePolynomial_le (x : WithValue (ValueInput admitted) (Fin 2 → F128))
    (bits : BitTable admitted) (m : ValueMember) (k : Fin admitted.logT) :
    (valuePolynomial x bits m).degreeOf k ≤ 4 := by
  cases m
  · exact (degreeOf_prod_MLE_le _ k).trans (by simp)
  · exact (MvPolynomial.degreeOf_add_le k _ _).trans (max_le
      ((degreeOf_prod_MLE_le _ k).trans (by simp)) ((degreeOf_prod_MLE_le _ k).trans (by simp)))

section Stage

variable {O : OracleBundle} (bitsOf : O.Data → BitTable admitted)

/-- At `r₅`, the register polynomial is its term at the true openings. -/
private theorem eval_registers (x : WithValue (ValueInput admitted) (Fin 2 → F128)) (d : O.Data)
    (r₅ : Fin admitted.logT → F128) :
    (valueBatch admitted bitsOf).term x r₅ ((valueBatch admitted bitsOf).honestSent x r₅ d)
        .registers = eval r₅ ((valueBatch admitted bitsOf).summand x d .registers) := by
  let W := mleAt r₅ (writeAddressTable (bitsOf d) x.claims.aRam)
  let S := mleAt r₅ (storeTable (bitsOf d))
  let I := mleAt r₅ (incrementTable (bitsOf d) x.claims.p)
  change lt r₅ x.claims.r₄ * W * I + lt r₅ x.claims.r₄ * W * S * I =
    eval r₅ (∏ i, MLE (onePart (registerFactors (bitsOf d) x.claims i)))
  rw [eval_prod_MLE]
  simp only [Fin.prod_univ_four, eval_MLE_onePart, registerFactors, Matrix.cons_val]
  simp only [mleAt_lt, mleAt_add, mleAt_const]
  ring

/-- At `r₅`, the RAM polynomial is its term at the true openings. -/
private theorem eval_ram (x : WithValue (ValueInput admitted) (Fin 2 → F128)) (d : O.Data)
    (r₅ : Fin admitted.logT → F128) :
    (valueBatch admitted bitsOf).term x r₅ ((valueBatch admitted bitsOf).honestSent x r₅ d)
        .ram = eval r₅ ((valueBatch admitted bitsOf).summand x d .ram) := by
  let A := mleAt r₅ (ramAddressTable (bitsOf d) x.claims.aRam)
  let S := mleAt r₅ (storeTable (bitsOf d))
  let I := mleAt r₅ (incrementTable (bitsOf d) x.claims.p)
  let w := protectionWeightAt x.claims.γp x.claims.aRam
  change x.value 0 * lt r₅ x.claims.r₄ * A * S * I + x.value 1 * A * S * I +
      x.value 0 * w * eq x.claims.r₄ r₅ * S * I =
    eval r₅ (∏ i, MLE (onePart (ramWriteFactors (bitsOf d) x.claims x.value i)) +
      ∏ i, MLE (onePart (protectionFactors (bitsOf d) x.claims x.value i)))
  rw [map_add, eval_prod_MLE, eval_prod_MLE]
  simp only [Fin.prod_univ_four, Fin.prod_univ_three, eval_MLE_onePart, ramWriteFactors,
    protectionFactors, Matrix.cons_val]
  simp only [mleAt_lt, mleAt_add, mleAt_const, mleAt_const_mul, mleAt_eq]
  ring

variable (admitted) in
/-- **The members of `valueBatch` satisfy `MemberFacts`.** No member defers, the claims are
the sums by the definition of `Pre`, and true output claims say that the sent values are the
true openings. Each member's polynomial has degree at most four in each cycle variable, and at
the batch point `r₅` it is its term at the true openings. -/
theorem valueBatch_memberFacts : (valueBatch admitted bitsOf).MemberFacts :=
  .ofHonest _ rfl (fun _ _ => Iff.rfl) (fun _ _ _ _ _ _ => Iff.rfl)
    (fun x d => degreeOf_valuePolynomial_le x (bitsOf d)) fun x d r₅ m => by
      cases m
      exacts [eval_registers bitsOf x d r₅, eval_ram bitsOf x d r₅]

/-! ## The draw of the RAM coefficients -/

/-- From true identities, the member claims hold at every `(γ_v, γ_f)`. -/
private theorem pre_of_inputLanguage {x : ValueInput admitted} {d : O.Data}
    (h : (x, bitsOf d) ∈ valueInputLanguage admitted) (γ : Fin 2 → F128) :
    (valueBatch admitted bitsOf).Pre ⟨x, γ⟩ d := by
  obtain ⟨registers, ramValue, ramFinal⟩ := h
  rintro (_ | _)
  · exact registers.trans (cubeSum_registers ⟨x, γ⟩ (bitsOf d)).symm
  · refine Eq.trans ?_ (cubeSum_ram ⟨x, γ⟩ (bitsOf d)).symm
    change γ 0 * (x.ramVal + _) + γ 1 * (x.ramFinal + _) = _
    rw [ramValue, ramFinal]

/-- From false identities, the member claims hold with probability at most `1 / |F|` over
`(γ_v, γ_f)`. If the register identity fails, they never hold. Otherwise the errors
`(e_v, e_f)` of the RAM identities are not both zero, and the claims force
`γ_v e_v + γ_f e_f = 0`. -/
private theorem prob_pre_le {x : ValueInput admitted} {d : O.Data}
    (h : (x, bitsOf d) ∉ valueInputLanguage admitted) :
    Pr{let γ ← $ᵗ (Fin 2 → F128)}[(valueBatch admitted bitsOf).Pre ⟨x, γ⟩ d] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let ι := initialMemoryAt x.aRam x.p
  by_cases registers : RegisterIdentity x (bitsOf d)
  · obtain ⟨S_v, S_f, value, final, sum⟩ : ∃ S_v S_f : F128,
        (RamValueIdentity x (bitsOf d) ↔ x.ramVal + ι = S_v) ∧
        (RamFinalIdentity x (bitsOf d) ↔ x.ramFinal + ι = S_f) ∧
        ∀ γ, Hosted.cubeSum (valuePolynomial ⟨x, γ⟩ (bitsOf d) .ram) = γ 0 * S_v + γ 1 * S_f :=
      ⟨_, _, Iff.rfl, Iff.rfl, fun γ => cubeSum_ram ⟨x, γ⟩ (bitsOf d)⟩
    let e : Fin 2 → F128 := ![S_v - (x.ramVal + ι), S_f - (x.ramFinal + ι)]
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
      fun γ _ pre => absurd ((pre .registers).trans (cubeSum_registers ⟨x, γ⟩ (bitsOf d)))
        registers)
      (Probability.prob_dotProduct_eq_zero_eq_inv_card _
        fun zero => one_ne_zero (congrFun zero 0)).le

variable (admitted) in
/-- **The draw of `(γ_v, γ_f)` is certified** with error `1 / |F|`: from true identities the
member claims hold at every draw, and from false identities at a fraction `1 / |F|` of draws. -/
theorem ramCoefficients_cert : (ramCoefficients admitted bitsOf).Cert :=
  drawStage_cert (fun _ _ γ h => pre_of_inputLanguage bitsOf h γ)
    fun _ _ h => prob_pre_le bitsOf h

/-! ## The stage -/

variable (admitted) in
/-- **`memory.value` is certified**, with the error `(4t + 2) / |F|` of
`memoryValueStage_errBound`: from true identities every honest run accepts with the true
openings at `r₅`, and from false identities a run ends with true openings only through a bad
draw of `(γ_v, γ_f)` or a bad challenge of the batch. -/
theorem memoryValueStage_cert : (memoryValueStage admitted bitsOf).Cert :=
  (ramCoefficients_cert admitted bitsOf).seq
    ((valueBatch admitted bitsOf).stage_cert (valueBatch_memberFacts admitted bitsOf))
    fun _ _ => Iff.rfl

end Stage

/-! ## The identities as openings -/

section Openings

variable (x : ValueInput admitted) (bits : BitTable admitted)

/-- The register history opens as the sum of writes weighted by the strict prefix. -/
private theorem register_opening :
    (mleAt (registerPoint x.aRam) fun k => mleAt x.p fun i => mleAt x.r₄ fun j =>
      Tables.regVal admitted.widths (fieldTable bits) admitted.pub k i j) =
    ∑ j, lt (Protocol.bits j) x.r₄ * writeAddressTable bits x.aRam j *
      (1 + storeTable bits j) * incrementTable bits x.p j := by
  simp only [Tables.regVal, mleAt_sum, mleAt_mul_const, mleAt_const_mul, mleAt_before]
  rfl

/-- The protection term uses the store at the current cycle, so it takes the equality weight. -/
private theorem protection_opening :
    (mleAt x.aRam fun k => mleAt x.p fun i => mleAt x.r₄ fun j =>
      x.γp * Tables.protectedMask admitted.protectedWords k *
        Tables.store admitted.widths (fieldTable bits) admitted.pub j *
        Tables.incTable (fieldTable bits) i j) =
    ∑ j, protectionWeightAt x.γp x.aRam * eq x.r₄ (Protocol.bits j) *
      storeTable bits j * incrementTable bits x.p j := by
  change (mleAt x.aRam fun k => mleAt x.p fun i =>
    ∑ j, eq x.r₄ (Protocol.bits j) *
      (x.γp * Tables.protectedMask admitted.protectedWords k * storeTable bits j *
        Tables.incTable (fieldTable bits) i j)) = _
  simp only [mleAt_sum, mleAt_const_mul, mleAt_mul_const, protectionWeightAt, incrementTable]
  exact Finset.sum_congr rfl fun _ _ => by ac_rfl

/-- The RAM value identity says that `RamVal` is the opening of the protected RAM value table. -/
private theorem ramValue_iff_opening :
    RamValueIdentity x bits ↔
      x.ramVal = mleAt x.aRam fun k => mleAt x.p fun i => mleAt x.r₄ fun j =>
        Tables.protectedRamVal admitted.widths (fieldTable bits) admitted.pub
          admitted.protectedWords x.γp k i j := by
  rw [RamValueIdentity, CharTwo.add_eq_iff_eq_add]
  refine iff_of_eq (congrArg (x.ramVal = ·) ?_)
  simp only [Tables.protectedRamVal, Tables.ramVal, mleAt_add, mleAt_const]
  rw [protection_opening]
  simp only [mleAt_sum, mleAt_before, mleAt_mul_const, mleAt_const_mul, Finset.sum_add_distrib]
  simp only [initialMemoryAt, ← mleAt_mleAt]
  rw [add_comm, ← add_assoc]
  rfl

/-- The final RAM identity says that `RamFinal` is the opening of the final RAM table. -/
private theorem ramFinal_iff_opening :
    RamFinalIdentity x bits ↔
      x.ramFinal = mleAt x.aRam fun k => mleAt x.p fun i =>
        Tables.ramFinal admitted.widths (fieldTable bits) admitted.pub k i := by
  rw [RamFinalIdentity, CharTwo.add_eq_iff_eq_add]
  refine iff_of_eq (congrArg (x.ramFinal = ·) ?_)
  simp only [Tables.ramFinal, mleAt_add, mleAt_sum, mleAt_mul_const, mleAt_const_mul]
  simp only [initialMemoryAt, ← mleAt_mleAt]
  exact add_comm _ _

/-- **The identities are the openings of the value tables.** The three identities hold exactly
when `RegistersVal`, `RamVal` and `RamFinal` are the openings at `(a_reg, p, r₄)`,
`(a_ram, p, r₄)` and `(a_ram, p)` of the register value table `Tables.regVal`, the protected RAM
value table `Tables.protectedRamVal` and the final RAM table `Tables.ramFinal`. -/
theorem valueInputLanguage_iff :
    (x, bits) ∈ valueInputLanguage admitted ↔
      (x.registersVal = mleAt (registerPoint x.aRam) fun k => mleAt x.p fun i =>
          mleAt x.r₄ fun j => Tables.regVal admitted.widths (fieldTable bits) admitted.pub k i j) ∧
        (x.ramVal = mleAt x.aRam fun k => mleAt x.p fun i => mleAt x.r₄ fun j =>
          Tables.protectedRamVal admitted.widths (fieldTable bits) admitted.pub
            admitted.protectedWords x.γp k i j) ∧
        x.ramFinal = mleAt x.aRam fun k => mleAt x.p fun i =>
          Tables.ramFinal admitted.widths (fieldTable bits) admitted.pub k i := by
  rw [register_opening, ← ramValue_iff_opening, ← ramFinal_iff_opening]
  exact Iff.rfl

end Openings

end BinaryJoltQed.Piop.Stages
