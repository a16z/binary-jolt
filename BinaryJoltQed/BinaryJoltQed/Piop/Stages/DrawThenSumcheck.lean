import BinaryJoltQed.Piop.Stages.Sumcheck

/-!
# A draw, then a Sum-check

The smallest protocol of two stages over the committed data. Let `f` be a polynomial in `n`
variables of degree at most `b` in each, computed from the committed data.

1. `drawChallenge`: the verifier draws a challenge `ρ`. It reads no claim and checks nothing.
2. `sumcheck`: the Sum-check reduces the sum claim `∑_{x ∈ {0,1}ⁿ} f(x) = v` to the evaluation
   claim `f(r) = v'`.

```
protocol
  input c
  run ρ ← fun _ => (drawChallenge O).script ()
  run e, oracles o ← fun _ => (sumcheck f b).script c
  output ⟨ρ, e⟩, oracles o
```

The sum claim `c` stays in scope while the draw runs, and the Sum-check reads it from there.

## Main definitions

* `drawChallenge`: the draw as a stage.
* `DrawnEval`: the claims after the protocol, the challenge `ρ` and the evaluation claim.
* `drawThenSumcheck`: the protocol, one `protocol` block.
* `drawThenSumcheckStage`: the protocol as a stage, whose script is the block.

## Main statements

* `drawThenSumcheck_eq_bind`: the block is the draw bound to the Sum-check, by `rfl`.
* `eval_drawThenSumcheck`: the verifier's checks are the Sum-check's round checks, in order.
* `drawThenSumcheck_cert`: the protocol is perfectly complete and round-by-round sound, with
  total error at most `n · b / |F|`.

## References

* `crates/binary-jolt-verifier/src/stages/engine.rs:49-53` (`draw`).
* `crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` (the Sum-check rounds).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp PFunctor FreeM
open Sumcheck (sumcheckMessages sumcheckChallenges sumcheckRoundTargets sumcheckTarget)
open Sumcheck.Impl.Representation (evaluate)
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

variable {n : ℕ} {O : OracleBundle} (f : O.Data → MvPolynomial (Fin n) F128) (b : ℕ)

variable (O) in
/-- **The draw.** The verifier draws a challenge `ρ` and outputs it. It reads no claim, checks
nothing and keeps the committed data.
`crates/binary-jolt-verifier/src/stages/engine.rs:49-53` (`draw`) -/
def drawChallenge : Stage O Unit F128 where
  spec := OracleProtocolSpec.challenge F128 OracleProtocolSpec.done
  script :=
    protocol
      input (), oracles o
      verifier sends challenge ρ : F128
      output ρ, oracles o
  Pre _ _ := True
  Post _ _ := True
  err _ := 0
  errBound := 0

/-- **The draw is certified with error zero**: every run accepts, and no claim is at stake. -/
theorem drawChallenge_cert : (drawChallenge O).Cert where
  keeps _ _ _ := rfl
  complete d := by
    rintro ⟨⟨⟩, e⟩ ⟨⟩ ⟨same, -⟩ o ho
    change o ∈ support ((Choreo.challenge (m := .oracle) (c := .base O) F128 fun ρ =>
      Choreo.finish (OracleMap.weaken (c₀ := .base O) (c := .base O) (OracleMap.id O))
        (pure ρ)).jointRunAux () e true) at ho
    rw [Choreo.jointRunAux_challenge] at ho
    erw [mem_support_bind_iff] at ho
    obtain ⟨v, -, ho⟩ := ho
    erw [mem_support_bind_iff] at ho
    obtain ⟨r, hr, ho⟩ := ho
    rw [Choreo.support_simulateQ_liftChalChallenge, Choreo.jointRunAux_finish,
      mem_support_pure_iff] at hr
    erw [mem_support_pure_iff] at ho
    subst hr ho
    exact ⟨rfl, same, trivial⟩
  sound := Checked.sound fun _ _ => Checked.of_holds trivial
  bound _ := by simp only [drawChallenge, Finset.sum_const_zero, le_refl]

/-- **The claims after the protocol**: the drawn challenge and the evaluation claim. -/
structure DrawnEval (n : ℕ) where
  /-- The challenge `ρ`. -/
  challenge : F128
  /-- The evaluation claim `f(r) = v'` that the Sum-check leaves. -/
  eval : EvalClaim n

/-- The claims after the protocol hold when the evaluation claim holds. -/
def DrawnEval.Holds (c : DrawnEval n) (d : O.Data) : Prop :=
  c.eval.Holds f d

/-- **The protocol**: the verifier draws `ρ`, then the Sum-check reduces the sum claim
`∑_{x ∈ {0,1}ⁿ} f(x) = v` to the evaluation claim `f(r) = v'`. -/
def drawThenSumcheck : Choreo.OracleScript SumClaim O (DrawnEval n) O
    ((drawChallenge O).spec.append fun _ =>
      (sumcheck f b).spec.append fun _ => OracleProtocolSpec.done) Unit Unit :=
  protocol
    input c
    run ρ ← fun _ => (drawChallenge O).script ()
    run e, oracles o ← fun _ => (sumcheck f b).script c
    output ⟨ρ, e⟩, oracles o

/-- **The block is the draw bound to the Sum-check**, by definition. -/
theorem drawThenSumcheck_eq_bind :
    drawThenSumcheck f b = fun c =>
      ((drawChallenge O).script ()).bind fun ρ => ((sumcheck f b).script c).bind fun e =>
        Choreo.finish (OracleMap.weaken (c₀ := .base O) (c := .base O) (OracleMap.id O))
          (pure ⟨ρ, e⟩) :=
  rfl

/-- **The verifier's checks.** On the challenge `ρ` followed by the Sum-check's transcript `tr`,
let `gᵢ` and `rᵢ` be the round polynomials and the challenges of `tr`, decoded from the claimed
sum `v`. The verifier checks in round `i` that `gᵢ(0) + gᵢ(1)` is the target of round `i`: `v`
for the first round, and `gᵢ₋₁(rᵢ₋₁)` after it. It outputs `ρ` with the evaluation claim at
`r = (r₁, …, rₙ)` with the value `gₙ(rₙ)`, and keeps the committed data. -/
theorem eval_drawThenSumcheck (c : SumClaim) (d : O.Data) (ρ : F128)
    (tr : OracleTranscript (sumcheck f b).spec) :
    (drawThenSumcheck f b c).eval d (Generic.Transcript.append _ (fun _ => _) ⟨ρ, ⟨⟩⟩
        (Generic.Transcript.append _ (fun _ => _) tr ⟨⟩)) =
      let rounds := decodeRounds b (schedule n b) n c.value tr
      let g := sumcheckMessages F128 b n rounds
      (List.ofFn fun i => ⟨"sum", decide (evaluate F128 b (g i) 0 + evaluate F128 b (g i) 1 =
          sumcheckRoundTargets F128 b n c.value rounds i)⟩,
        ⟨ρ, sumcheckChallenges F128 b n rounds, sumcheckTarget F128 b n c.value rounds⟩, d) := by
  rw [drawThenSumcheck_eq_bind]
  erw [Choreo.eval_bind]
  dsimp only
  erw [Choreo.eval_bind, eval_sumcheck]
  exact Prod.ext ((List.nil_append _).trans (List.append_nil _)) (Prod.ext rfl rfl)

/-- **The protocol as a stage**: the block, from the sum claim to the drawn challenge and the
evaluation claim. Each challenge is charged by the stage that draws it. -/
def drawThenSumcheckStage : Stage O SumClaim (DrawnEval n) where
  spec := (drawChallenge O).spec.append fun _ =>
    (sumcheck f b).spec.append fun _ => OracleProtocolSpec.done
  script := drawThenSumcheck f b
  Pre := SumClaim.Holds f
  Post := DrawnEval.Holds f
  err := (drawChallenge O).errThen ((sumcheck f b).errThen fun _ => 0)
  errBound := (drawChallenge O).errBound + ((sumcheck f b).errBound + 0)

/-- **The protocol is certified**, for a polynomial of degree at most `b ≥ 1` in each variable:
from a true sum claim every honest run accepts with a true evaluation claim, and from a false sum
claim a run ends with a true evaluation claim only through a bad challenge of the Sum-check. The
errors along a run sum to at most `n · b / |F|`. -/
theorem drawThenSumcheck_cert (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) :
    (drawThenSumcheckStage f b).Cert ∧
      (drawThenSumcheckStage f b).errBound =
        n * (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  have draw := drawChallenge_cert (O := O)
  have sum := sumcheck_cert f b pos deg
  refine ⟨Stage.Cert.of_inputs ?_ ?_ ?_ ?_,
    by simp [drawThenSumcheckStage, drawChallenge, sumcheck]⟩
  · exact fun c d => eval_bind_keeps (draw.keeps () d) fun _ =>
      eval_bind_keeps (sum.keeps c d) fun _ _ => rfl
  · intro c d pre
    refine CompleteAt.bind (draw.completeAt trivial) fun ρ e drawn => ?_
    obtain ⟨rfl, -⟩ := drawn
    refine CompleteAt.bind (sum.completeAt pre) fun y e' reduced => ?_
    exact completeAt_output reduced
  · intro c d
    refine (Checked.bind_of_accepts (draw.checked_beside (SumClaim.Holds f c) () d)
      fun tr _ => ?_).weaken (fun h => h.2) fun _ _ h => h
    refine Checked.bind_of_accepts
      ((sum.checked_beside (fun _ => True) c _).weaken (fun h => ⟨trivial, h.1⟩) fun _ _ h => h)
      fun tr' _ => checked_output fun h => ⟨h, trivial⟩
  · exact draw.sum_errThen_le (sum.sum_errThen_le fun _ => by simp)
