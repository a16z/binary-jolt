import BinaryJoltQed.Piop.Stages.Sumcheck
import BinaryJoltQed.Piop.Stages.Cycles

/-!
# A Sum-check followed by the final cycle reduction

Two stages over one committed trace table, written as one protocol. The input holds two groups
of claims: a sum claim `∑_{x ∈ {0,1}ⁿ} f(x) = v` about a polynomial `f` of the committed data,
and the input claims of the final cycle reduction.

1. The Sum-check (`Stages.sumcheck`) reduces the sum claim to the evaluation claim `f(r) = v'`.
   The cycle reduction's input claims pass through it.
2. The final cycle reduction (`Stages.cycleReduction`) reduces its input claims to the column
   values at `r₆` and the family endpoint. The evaluation claim passes through it.

```
protocol
  input c
  run (sumcheck f b).script.liftContext sumcheckCarryLift
  run (cycleReduction view shape).script.liftContext cycleCarryLift
```

## Main definitions

* `SumAndCycleClaims`, `EvalAndCycleClaims`, `EvalAndColumnClaims`: the claims before, between
  and after the two stages.
* `sumcheckThenCycles`: the protocol, one `protocol` block.

## Main statements

* `sumcheckThenCycles_eq_bind`: the block is the Sum-check bound to the cycle reduction, by
  `rfl`.
* `eval_sumcheckThenCycles`: the verifier makes the Sum-check's checks, then the cycle
  reduction's checks.
* `sumcheckThenCycles_cert`: the protocol is perfectly complete and round-by-round sound, with
  total error at most `n · b / |F| + (2 + t · D) / 2¹²⁸`.

## Implementation notes

A claim that a stage does not read passes through its lift unchanged: the lift copies the field,
and the certificate of the lifted stage (`Stage.Cert.carry`) needs only that the stage keeps the
committed data, about which the carried claim speaks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Reduce.Cycles
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

variable {n : ℕ} {admitted : Admitted} {O : OracleBundle} (f : O.Data → MvPolynomial (Fin n) F128)
  (b : ℕ) (view : TableView admitted O) (shape : BatchShape admitted)

/-- The claims before the protocol: a sum claim and the cycle reduction's input claims. -/
structure SumAndCycleClaims (view : TableView admitted O) (shape : BatchShape admitted) where
  /-- The sum claim `∑_{x ∈ {0,1}ⁿ} f(x) = v`. -/
  sum : SumClaim
  /-- The cycle reduction's input. -/
  cycles : ConfiguredInput view shape

/-- The claims after the Sum-check: the evaluation claim and the cycle reduction's input. -/
structure EvalAndCycleClaims (n : ℕ) (view : TableView admitted O) (shape : BatchShape admitted)
    where
  /-- The evaluation claim `f(r) = v'`. -/
  eval : EvalClaim n
  /-- The cycle reduction's input, untouched by the Sum-check. -/
  cycles : ConfiguredInput view shape

/-- The claims after the protocol: the evaluation claim and the cycle reduction's output. -/
structure EvalAndColumnClaims (n : ℕ) (view : TableView admitted O) (shape : BatchShape admitted)
    where
  /-- The evaluation claim `f(r) = v'`, untouched by the cycle reduction. -/
  eval : EvalClaim n
  /-- The column values at `r₆` and the family endpoint. -/
  cycles : CyclesOutput view shape

/-- The claims before the protocol hold: the sum claim and every input claim of the cycle
reduction. -/
def SumAndCycleClaims.Holds (c : SumAndCycleClaims view shape) (d : O.Data) : Prop :=
  c.sum.Holds f d ∧ CycleInputClaims view shape c.cycles d

/-- The claims after the Sum-check hold: the evaluation claim and every input claim of the cycle
reduction. -/
def EvalAndCycleClaims.Holds (c : EvalAndCycleClaims n view shape) (d : O.Data) : Prop :=
  c.eval.Holds f d ∧ CycleInputClaims view shape c.cycles d

/-- The claims after the protocol hold: the evaluation claim and every output claim of the cycle
reduction. -/
def EvalAndColumnClaims.Holds (c : EvalAndColumnClaims n view shape) (d : O.Data) : Prop :=
  c.eval.Holds f d ∧ CycleOutputClaims view shape c.cycles d

variable (O n) in
/-- The Sum-check on the sum claim; the cycle reduction's input passes through. -/
def sumcheckCarryLift : Choreo.ContextLift (SumAndCycleClaims view shape) SumClaim
    (EvalAndCycleClaims n view shape) (EvalClaim n) O O Unit Unit Unit Unit where
  proj := SumAndCycleClaims.sum
  lift c e := ⟨e, c.cycles⟩
  get _ _ := ()
  put _ _ _ := ()

variable (n) in
/-- The cycle reduction on its input; the evaluation claim passes through. -/
def cycleCarryLift : Choreo.ContextLift (EvalAndCycleClaims n view shape)
    (ConfiguredInput view shape) (EvalAndColumnClaims n view shape) (CyclesOutput view shape) O O
    Unit Unit Unit Unit where
  proj := EvalAndCycleClaims.cycles
  lift c y := ⟨c.eval, y⟩
  get _ _ := ()
  put _ _ _ := ()

/-- **The protocol**: the Sum-check reduces the sum claim to an evaluation claim, then the final
cycle reduction reduces its input claims to the column values at `r₆`. -/
def sumcheckThenCycles : Choreo.OracleScript (SumAndCycleClaims view shape) O
    (EvalAndColumnClaims n view shape) O
    ((Hosted.scheduledSumcheckProtocolSpec b (schedule n b) n).append fun _ =>
      reduceCyclesProtocolSpec view shape) Unit Unit :=
  protocol
    input c
    run (sumcheck f b).script.liftContext (sumcheckCarryLift n O view shape)
    run (cycleReduction view shape).script.liftContext (cycleCarryLift n view shape)

/-- **The block is the Sum-check bound to the cycle reduction**, by definition. -/
theorem sumcheckThenCycles_eq_bind :
    sumcheckThenCycles f b view shape = fun c =>
      ((sumcheck f b).script.liftContext (sumcheckCarryLift n O view shape) c).bind
        ((cycleReduction view shape).script.liftContext (cycleCarryLift n view shape)) :=
  rfl

/-- **The verifier's checks.** On the Sum-check's transcript `tr₁` followed by the cycle
reduction's transcript `tr₂`, the verifier runs the Sum-check on the sum claim, then the cycle
reduction on its input claims. It makes the Sum-check's checks, then the cycle reduction's, and
outputs the Sum-check's evaluation claim with the cycle reduction's output claims. -/
theorem eval_sumcheckThenCycles (c : SumAndCycleClaims view shape) (d : O.Data)
    (tr₁ : OracleTranscript (Hosted.scheduledSumcheckProtocolSpec b (schedule n b) n))
    (tr₂ : OracleTranscript (reduceCyclesProtocolSpec view shape)) :
    (sumcheckThenCycles f b view shape c).eval d
        (Generic.Transcript.append _ (fun _ => _) tr₁ tr₂) =
      let sum := ((sumcheck f b).script c.sum).eval d tr₁
      let cycles := (reduceCycles view shape c.cycles).eval sum.2.2 tr₂
      (sum.1 ++ cycles.1, ⟨sum.2.1, cycles.2.1⟩, cycles.2.2) :=
  eval_liftContext_bind (sumcheck f b).script (sumcheckCarryLift n O view shape)
    (cycleReduction view shape).script (cycleCarryLift n view shape) c d tr₁ tr₂

/-- The protocol as a stage: the Sum-check carrying the cycle reduction's input, then the cycle
reduction carrying the evaluation claim. Its script is the block (`sumcheckThenCycles_script`). -/
def sumcheckThenCyclesStage :
    Stage O (SumAndCycleClaims view shape) (EvalAndColumnClaims n view shape) :=
  ((sumcheck f b).carry (sumcheckCarryLift n O view shape) (SumAndCycleClaims.Holds f view shape)
      (EvalAndCycleClaims.Holds f view shape)).bind
    ((cycleReduction view shape).carry (cycleCarryLift n view shape)
      (EvalAndCycleClaims.Holds f view shape) (EvalAndColumnClaims.Holds f view shape))

/-- The script of the stage is the block. -/
theorem sumcheckThenCycles_script :
    (sumcheckThenCyclesStage f b view shape).script = sumcheckThenCycles f b view shape :=
  rfl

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
  refine ⟨Stage.Cert.bind ?_ ?_ rfl, rfl⟩
  · exact (sumcheck_cert f b pos deg).carry (fun c d => CycleInputClaims view shape c.cycles d)
      (fun _ _ => rfl) (fun _ _ => Iff.rfl) fun _ _ _ => Iff.rfl
  · exact (cycleReduction_cert view shape).carry (fun c d => c.eval.Holds f d) (fun _ _ => rfl)
      (fun _ _ => and_comm) fun _ _ _ => and_comm

end BinaryJoltQed.Piop.Stages
