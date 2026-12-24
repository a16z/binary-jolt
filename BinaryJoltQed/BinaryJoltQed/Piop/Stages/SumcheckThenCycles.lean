import BinaryJoltQed.Piop.Stages.Sumcheck
import BinaryJoltQed.Piop.Stages.Cycles

/-!
# A Sum-check, then the final cycle reduction

Two stages over one committed trace table, written as one protocol. The input holds two groups
of claims: a sum claim `∑_{x ∈ {0,1}ⁿ} f(x) = v` about a polynomial `f` of the committed data,
and the input claims of the final cycle reduction.

1. `sumcheck`: the Sum-check reduces the sum claim to the evaluation claim `f(r) = v'`.
2. `cycleReduction`: the final cycle reduction reduces its input claims to the column values
   `C_y = Bits(y, r₆)` and the family endpoint.

```
protocol
  input c
  run e ← fun _ => (sumcheck f b).script c.sum
  run y, oracles o ← fun _ => (cycleReduction view shape).script c.cycles
  output ⟨e, y⟩, oracles o
```

The input `c` stays in scope while the Sum-check runs, and the cycle reduction reads its claims
`c.cycles` from there. Claims exist as records only at the input and the output of the protocol.

## Main definitions

* `SumAndCycleClaims`: the claims before the protocol.
* `EvalAndColumnClaims`: the claims after the protocol.
* `sumcheckThenCycles`: the protocol, one `protocol` block.
* `sumcheckThenCyclesStage`: the protocol as a stage, whose script is the block.

## Main statements

* `sumcheckThenCycles_eq_bind`: the block is the Sum-check bound to the cycle reduction, by
  `rfl`.
* `eval_sumcheckThenCycles`: the verifier makes the Sum-check's round checks, then the cycle
  reduction's checks.
* `sumcheckThenCycles_cert`: the protocol is perfectly complete and round-by-round sound, with
  total error at most `n · b / |F| + (2 + t · D) / 2¹²⁸`.

## Implementation notes

The cycle reduction's input claims speak about the committed data, which the Sum-check keeps.
The certificate therefore runs the Sum-check with those claims beside its own
(`Stage.Cert.checked_beside`), and then the cycle reduction with the evaluation claim beside
its own.

## References

* `crates/binary-jolt-verifier/src/verifier.rs::verify_body` (the order of the stages).
* `crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` (the Sum-check rounds).
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` (the final
  cycle reduction).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Reduce.Cycles Hosted
open Router.Slots (Checked)
open Sumcheck (sumcheckChallenges sumcheckTarget)
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

variable {n : ℕ} {admitted : Admitted} {O : OracleBundle} (f : O.Data → MvPolynomial (Fin n) F128)
  (b : ℕ) (view : TableView admitted O) (shape : BatchShape admitted)

/-- **The claims before the protocol**: a sum claim and the cycle reduction's input. -/
structure SumAndCycleClaims (view : TableView admitted O) (shape : BatchShape admitted) where
  /-- The sum claim `∑_{x ∈ {0,1}ⁿ} f(x) = v`. -/
  sum : SumClaim
  /-- The claimed values and points of the cycle reduction's input claims
  (`CycleInputClaims`). -/
  cycles : ConfiguredInput view shape

/-- **The claims after the protocol**: the evaluation claim and the cycle reduction's output. -/
structure EvalAndColumnClaims (n : ℕ) (view : TableView admitted O) (shape : BatchShape admitted)
    where
  /-- The evaluation claim `f(r) = v'` that the Sum-check leaves. -/
  eval : EvalClaim n
  /-- The point `r₆`, the column values at `r₆` and the family endpoint
  (`CycleOutputClaims`). -/
  columns : CyclesOutput view shape

/-- The claims before the protocol hold: the sum claim and every input claim of the cycle
reduction. -/
def SumAndCycleClaims.Holds (c : SumAndCycleClaims view shape) (d : O.Data) : Prop :=
  c.sum.Holds f d ∧ CycleInputClaims view shape c.cycles d

/-- The claims after the protocol hold: the evaluation claim and every output claim of the cycle
reduction. -/
def EvalAndColumnClaims.Holds (c : EvalAndColumnClaims n view shape) (d : O.Data) : Prop :=
  c.eval.Holds f d ∧ CycleOutputClaims view shape c.columns d

/-- **The protocol**: the Sum-check reduces the sum claim to an evaluation claim, then the final
cycle reduction reduces its input claims to the column values at `r₆`. -/
def sumcheckThenCycles : Choreo.OracleScript (SumAndCycleClaims view shape) O
    (EvalAndColumnClaims n view shape) O
    ((sumcheck f b).spec.append fun _ =>
      (cycleReduction view shape).spec.append fun _ => OracleProtocolSpec.done) Unit Unit :=
  protocol
    input c
    run e ← fun _ => (sumcheck f b).script c.sum
    run y, oracles o ← fun _ => (cycleReduction view shape).script c.cycles
    output ⟨e, y⟩, oracles o

/-- **The block is the Sum-check bound to the cycle reduction**, by definition. -/
theorem sumcheckThenCycles_eq_bind :
    sumcheckThenCycles f b view shape = fun c =>
      ((sumcheck f b).script c.sum).bind fun e =>
        ((cycleReduction view shape).script c.cycles).bind fun y =>
          Choreo.finish (OracleMap.weaken (c₀ := .base O) (c := .base O) (OracleMap.id O))
            (pure ⟨e, y⟩) :=
  rfl

/-- **The verifier's checks**, in transcript order. On the Sum-check's transcript `tr₁`, then the
cycle reduction's member coefficients `κ`, batching coefficients `β`, rounds `tr₂`, column values
`C` and family outputs `M`, the verifier makes:

1. the round checks of the Sum-check from the claimed sum `v` (`eval_sumcheck`), to the point
   `r` and the value `gₙ(rₙ)`;
2. the round checks of the host's Sum-check from `t = β ⬝ᵥ hostClaims`, to the point `r'` and the
   final value `s`, then that at most one member defers and, when none does, the terminal
   `s = e` (`eval_cycleReduction`).

It outputs the evaluation claim at `r` with the cycle reduction's output at `r₆`, the last `t`
coordinates of `r'`, and keeps the committed data. -/
theorem eval_sumcheckThenCycles (c : SumAndCycleClaims view shape) (d : O.Data)
    (tr₁ : OracleTranscript (sumcheck f b).spec) (κ : MemberCoefficients shape)
    (β : Fin ((nativeShape view shape).claimCount + (familyShapes view shape).length) → F128)
    (tr₂ : OracleTranscript (hostRoundsProtocolSpec (nativeShape view shape)
      (familyShapes view shape)))
    (C : Fin (nativeShape view shape).valueCount → F128)
    (M : (member : Fin (familyShapes view shape).length) →
      Fin ((familyShapes view shape).get member).outputCount → F128) :
    (sumcheckThenCycles f b view shape c).eval d
        (Generic.Transcript.append _ (fun _ => _) tr₁ (Generic.Transcript.append _ (fun _ => _)
          (cycleTranscript view shape κ β tr₂ C M) ⟨⟩)) =
      let rounds := decodeRounds b (schedule n b) n c.sum.value tr₁
      let t := β ⬝ᵥ hostClaims view shape c.cycles κ
      let host := decodeRounds (hostDegreeBound (nativeShape view shape)
        (familyShapes view shape)) (degreeLeftOf (degreeSchedule (nativeShape view shape)
          (familyShapes view shape))) (hostRounds (nativeShape view shape)
            (familyShapes view shape)) t tr₂
      let r' := sumcheckChallenges F128 _ _ host
      let s := sumcheckTarget F128 _ _ t host
      let e := expectedFinalValue (nativePart view shape c.cycles κ) (familyMembers view shape)
        β r' C M
      (sumChecks b n c.sum.value rounds ++ (sumChecks _ _ t host ++
          [⟨"at most one deferral", decide (deferralCount (familyShapes view shape) ≤ 1)⟩,
            ⟨"hosted terminal",
              decide ((deferredMember (familyShapes view shape)).isSome ∨ s = e)⟩]),
        ⟨⟨sumcheckChallenges F128 b n rounds, sumcheckTarget F128 b n c.sum.value rounds⟩,
          ⟨tailPoint admitted.logT r', C, familyEndpointOf (c.cycles.family, κ.2.2.2.2) β r'
            ((deferredMember (familyShapes view shape)).map fun _ => s - e)⟩⟩, d) := by
  rw [sumcheckThenCycles_eq_bind]
  erw [Choreo.eval_bind, eval_sumcheck]
  dsimp only
  erw [Choreo.eval_bind, eval_cycleReduction]
  dsimp only
  exact Prod.ext (congrArg (_ ++ ·) (List.append_nil _)) rfl

/-- **The protocol as a stage**: the block, from the sum claim and the cycle reduction's input
to the evaluation claim and the column claims. Each challenge is charged by the stage that
draws it. -/
def sumcheckThenCyclesStage :
    Stage O (SumAndCycleClaims view shape) (EvalAndColumnClaims n view shape) where
  spec := (sumcheck f b).spec.append fun _ =>
    (cycleReduction view shape).spec.append fun _ => OracleProtocolSpec.done
  script := sumcheckThenCycles f b view shape
  Pre := SumAndCycleClaims.Holds f view shape
  Post := EvalAndColumnClaims.Holds f view shape
  err := (sumcheck f b).errThen ((cycleReduction view shape).errThen fun _ => 0)
  errBound := (sumcheck f b).errBound + ((cycleReduction view shape).errBound + 0)

/-- **The protocol is certified**, for a polynomial `f` of degree at most `b ≥ 1` in each
variable. From true input claims every honest run accepts with a true evaluation claim and true
column claims. From false input claims, false either in the sum claim or in a claim of the cycle
reduction, a run ends with true output claims only through a bad challenge. The errors along a
run sum to at most `n · b / |F| + (2 + t · D) / 2¹²⁸`. -/
theorem sumcheckThenCycles_cert (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) :
    (sumcheckThenCyclesStage f b view shape).Cert ∧
      (sumcheckThenCyclesStage f b view shape).errBound =
        n * (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) +
          (2 + (admitted.logT : ℝ≥0∞) * (Verifier.Stages.Reduce.Cycles.degree admitted : ℝ≥0∞)) /
            (2 : ℝ≥0∞) ^ 128 := by
  have sum := sumcheck_cert f b pos deg
  have cycles := cycleReduction_cert view shape
  refine ⟨Stage.Cert.of_inputs ?_ ?_ ?_ ?_,
    congrArg ((sumcheck f b).errBound + ·) (add_zero (cycleReduction view shape).errBound)⟩
  · exact fun c d => eval_bind_keeps (sum.keeps c.sum d) fun _ =>
      eval_bind_keeps (cycles.keeps c.cycles d) fun _ _ => rfl
  · intro c d ⟨sumPre, cyclesPre⟩
    refine CompleteAt.bind (sum.completeAt sumPre) fun e d' reduced => ?_
    obtain ⟨rfl, evalPost⟩ := reduced
    refine CompleteAt.bind (cycles.completeAt cyclesPre) fun y d'' reduced => ?_
    obtain ⟨rfl, columnPost⟩ := reduced
    exact completeAt_output ⟨rfl, evalPost, columnPost⟩
  · intro c d
    refine Checked.bind_of_accepts
      (sum.checked_beside (CycleInputClaims view shape c.cycles) c.sum d) fun tr _ => ?_
    refine Checked.bind_of_accepts
      ((cycles.checked_beside (EvalClaim.Holds f ((sumcheck f b).script c.sum |>.eval d tr).2.1)
        c.cycles _).weaken (fun h => ⟨h.2, h.1⟩) fun _ _ h => h)
      fun _ _ => checked_output fun h => ⟨h.2, h.1⟩
  · exact sum.sum_errThen_le (cycles.sum_errThen_le fun _ => by simp)

end BinaryJoltQed.Piop.Stages
