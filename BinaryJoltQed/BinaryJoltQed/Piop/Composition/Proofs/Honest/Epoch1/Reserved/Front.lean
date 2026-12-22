import BinaryJoltQed.Piop.Composition.Epoch1.Complete.Reserved
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Arithmetic
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrefixData

/-!
# The honest BitZ front and the sparse draw with an M reservation

The reserved branch reuses the epoch-5 fronts and the epoch-5 sparse draw unchanged. The
front proof chains the epoch-5 front lemmas. The sparse draw is `DrawProof.complete`.

## Main results

* `front_passes`: `FrontPasses`.
* `sparsePrologue_passes`: `SparseProloguePasses`.
-/

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedCompleteness

open Interactive Interaction OracleComp Integer
open CrossingRegistration.IntegerHost
open private PrefixCorrect.perfect fixed_prefix sampled_prefix from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Arithmetic
open private Integer.terminal_complete from BinaryJoltQed.Piop.Integer.Proofs.Single

section Prefix

variable {stage : IntegerStage} {spec : OracleProtocolSpec}
    {first : Choreo.OracleScript stage.Stage stage.bundle
      (stage.Stage × BitQuery stage.plan.system) stage.bundle spec}
    (perfect : Choreo.PerfectlyComplete first
      {i | i.1 ∈ stage.inputLanguage} {o | o.1 ∈ stage.queryLanguage})
    (earlier : stage.Stage) (data : stage.bundle.Data)
    (valid : (earlier, data) ∈ stage.inputLanguage)

include perfect valid in
/-- A terminal split needs no auxiliary data to satisfy the output language. -/
private theorem single_output (one : stage.levels.nonterminalCount = 0) :
    ∀ obs ∈ support (((first earlier).bind (stage.singleChecks one)).jointRunAux () data true),
      obs.2.2 = some obs.2.1.1 ∧
        (obs.2.1.1.1, (FrontOracles.single stage one).extend obs.2.1.1.2) ∈ stage.outputLanguage := by
  intro obs ho
  obtain ⟨accepted, reported⟩ :=
    (perfect.bind (Integer.terminal_complete stage one)) (earlier, data) () valid obs ho
  rw [FrontOracles.single_extend]
  exact ⟨accepted, (single_language_exact stage one _ _ _).mpr reported⟩

include perfect valid in
/-- A multilevel split is checked on the auxiliary payload sent by the front. -/
private theorem multiple_output (many : stage.levels.nonterminalCount ≠ 0) :
    ∀ obs ∈ support (((first earlier).bind stage.finishFront).jointRunAux () data true),
      obs.2.2 = some obs.2.1.1 ∧
        (obs.2.1.1.1, (FrontOracles.multiple stage).extend obs.2.1.1.2) ∈ stage.outputLanguage := by
  have finish : Choreo.PerfectlyComplete stage.finishFront
      {i | i.1 ∈ stage.queryLanguage} {o | o.1 ∈ stage.outputLanguage} :=
    (partials_complete stage).bind (exponentChecks_complete stage)
  intro obs ho
  rw [FrontOracles.multiple_extend many]
  exact (perfect.bind finish) (earlier, data) () valid obs ho

end Prefix

set_option maxHeartbeats 1200000 in
/-- **The honest BitZ front passes.** Every run of the selected front on sheets in its input
language accepts. It keeps the sheets and returns true split claims.

The proof splits on the level count and the prime plan, as `SparseReport.selected` does. Each
branch is an epoch-5 lemma:
* `fixed_prefix` and `sampled_prefix` in `Composition/Proofs/Honest/Arithmetic.lean` give the
  modular prefix. Both need `levels.maxRowLog = plan.rank + 1`, which
  `Admission.selected_rank` derives from `arithmetic.recovered` and the admitted plan.
* `Integer.terminal_complete` and `single_language_exact` finish a single level.
* `partials_complete` and `exponentChecks_complete` finish several levels.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
theorem front_passes : FrontPasses := by
  intro input valid arithmetic data honest
  let stage := (input.front valid arithmetic).stage
  let passes := fun reader : SparseReport.Reader stage =>
    ∀ obs ∈ support (reader.first.jointRunAux () data true),
      obs.2.2 = some obs.2.1.1 ∧
        (obs.2.1.1.1, reader.queries.extend obs.2.1.1.2) ∈ stage.outputLanguage
  suffices output : passes (SparseReport.selected input valid arithmetic) by
    intro obs ho
    obtain ⟨accepted, reported⟩ := output obs ho
    refine ⟨accepted, ?_, reported⟩
    rw [Choreo.jointRunAux_claim_eq_evalClaim (SparseReport.selected input valid arithmetic).first
      () data true obs ho]
    exact SparseReport.first_original (input := input) (valid := valid)
      (arithmetic := arithmetic) data obs.1
  have admitted : Spec.bitzPlanAdmitted input.frame.header.integerCapacity (some arithmetic.plan) :=
    decide_eq_true arithmetic.chosen
  have rows : stage.levels.maxRowLog = arithmetic.plan.rank.val + 1 :=
    Records.Admission.selected_rank admitted arithmetic.recovered
  have fixed := PrefixCorrect.perfect (fixed_prefix stage arithmetic.plan.rank rows)
  have sampled := fun choice =>
    PrefixCorrect.perfect (sampled_prefix stage arithmetic.plan.rank choice rows)
  by_cases one : arithmetic.levels.nonterminalCount = 0
  · simp only [SparseReport.selected, dite_eq_left one]
    cases arithmetic.plan.prime with
    | fixed => exact single_output fixed () data honest one
    | sampled choice => exact single_output (sampled choice) () data honest one
  · simp only [SparseReport.selected, dite_eq_right one]
    cases arithmetic.plan.prime with
    | fixed => exact multiple_output fixed () data honest one
    | sampled choice => exact multiple_output (sampled choice) () data honest one

/-- **The sparse draw passes.** It accepts every draw and keeps the oracle data. This is the
epoch-5 lemma `DrawProof.complete` at a single input pair.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
theorem sparsePrologue_passes : SparseProloguePasses := by
  intro Stage B count earlier data
  refine Integer.Records.DrawProof.complete (Stage := Stage) (bundle := B) (n := count)
    (L := {x | x = (earlier, data)})
    (K := {y | ∃ draws, y = (Integer.Records.updateOutput earlier count draws, data)}) ?_
  intro stage oracles input draws
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj input
  exact ⟨draws, rfl⟩

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedCompleteness
