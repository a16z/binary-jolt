import BinaryJoltQed.Piop.Stages.Stage
import BinaryJoltQed.Piop.Hosted.Proofs.Loop
import BinaryJoltQed.Piop.Hosted.Proofs.Statements

/-!
# A draw, then a Sum-check from a sum claim to an evaluation claim

The smallest protocol with a real reduction, written as two stages over the committed data and
composed by the generic theorems of `Stages.Stage`. Let `f` be a polynomial in `n` variables of
degree at most `b` in each, computed from the committed data.

1. `drawPoint`: the verifier draws a challenge `ρ`. No claim changes.
2. `sumcheck`: the Sum-check protocol reduces the claim `∑_{x ∈ {0,1}ⁿ} f(x) = v` to the claim
   `f(r) = v'`. In round `i` the prover sends the round polynomial `gᵢ` of degree at most `b`,
   the verifier checks `gᵢ(0) + gᵢ(1)` against the running claim and draws `rᵢ`. The final claim
   is at the point `r = (r₁, …, rₙ)` with the value `v' = gₙ(rₙ)`.

`drawThenSumcheck` writes the protocol as one script:

```
protocol
  input c
  run (drawPoint O).script.liftContext drawLift
  run (sumcheck f b).script.liftContext sumLift
```

The draw runs beside the sum claim, which passes through it; the Sum-check runs on the sum claim
and the drawn challenge passes through it.

## Main definitions

* `SumClaim`, `EvalClaim`: the claims `∑_{x ∈ {0,1}ⁿ} f(x) = v` and `f(r) = v`.
* `drawPoint`, `sumcheck`: the two stages.
* `Drawn`, `Reduced`: the claims after each stage of the protocol.
* `drawThenSumcheck`: the protocol, one `protocol` block.

## Main statements

* `drawThenSumcheck_eq_bind`: the block is the draw bound to the Sum-check, by `rfl`.
* `eval_drawThenSumcheck`: the verifier's checks are the Sum-check's round checks, in order.
* `drawThenSumcheck_cert`: the protocol is perfectly complete and round-by-round sound, with
  total error at most `n · b / |F|`.

## References

* `crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` (the Sum-check rounds).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp PFunctor FreeM
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

/-! ## The claims -/

/-- **A sum claim** `∑_{x ∈ {0,1}ⁿ} f(x) = value` about a polynomial `f` of the committed
data. -/
structure SumClaim where
  /-- The claimed sum `v`. -/
  value : F128

/-- **An evaluation claim** `f(point) = value` about a polynomial `f` in `n` variables of the
committed data. -/
structure EvalClaim (n : ℕ) where
  /-- The point `r`. -/
  point : Fin n → F128
  /-- The claimed value `f(r)`. -/
  value : F128

variable {n : ℕ} {O : OracleBundle} (f : O.Data → MvPolynomial (Fin n) F128) (b : ℕ)

/-- The sum claim holds of the committed data `d`: `∑_{x ∈ {0,1}ⁿ} f(x) = v`. -/
def SumClaim.Holds (c : SumClaim) (d : O.Data) : Prop :=
  Hosted.cubeSum (f d) = c.value

/-- The evaluation claim holds of the committed data `d`: `f(r) = v`. -/
def EvalClaim.Holds (c : EvalClaim n) (d : O.Data) : Prop :=
  MvPolynomial.eval c.point (f d) = c.value

/-! ## The draw -/

variable (O) in
/-- **The draw.** The verifier draws a challenge `ρ` and outputs it. It reads no claim, checks
nothing and keeps the committed data.
`crates/binary-jolt-verifier/src/stages/engine.rs:49-53` (`draw`) -/
def drawPoint : Stage O Unit F128 where
  spec := OracleProtocolSpec.challenge F128 OracleProtocolSpec.done
  script _ := Choreo.challenge (m := .oracle) (c := .base O) F128 fun ρ =>
    Choreo.finish (OracleMap.weaken (c₀ := .base O) (c := .base O) (OracleMap.id O)) (pure ρ)
  Pre _ _ := True
  Post _ _ := True
  err _ := 0
  errBound := 0

/-- **The draw is certified with error zero**: every run accepts, and no claim is at stake. -/
theorem drawPoint_cert : (drawPoint O).Cert where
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
  bound _ := by simp only [drawPoint, Finset.sum_const_zero, le_refl]

/-! ## The Sum-check -/

/-- The symbolic summand of degree `b`, which records the challenges. -/
abbrev summand (O : OracleBundle) (b : ℕ) :=
  (Hosted.symbolicSummand O b).recordChallenges

variable (n) in
/-- The degree schedule of the Sum-check: `b` in every one of the `n` rounds. -/
abbrev schedule : ℕ → ℕ :=
  Hosted.degreeLeftOf fun _ : Fin n => b

/-- Every run of the scheduled Sum-check over the symbolic summand keeps the committed data. -/
theorem scheduled_keeps (degree : ℕ → ℕ) :
    ∀ (k : ℕ) (input : F128 × (summand O b).Stmt k) (d : O.Data)
      (tr : OracleTranscript (Hosted.scheduledSumcheckProtocolSpec b degree k)),
      ((Hosted.scheduledSumcheck (summand O b) degree k Unit input).eval d tr).2.2 = d
  | 0, _, _, _ => rfl
  | k + 1, input, d, tr => by
    let spec := (Hosted.scheduledCodec b (degree k)).roundProtocolSpec
    let rest := fun _ : Path spec => Hosted.scheduledSumcheckProtocolSpec b degree k
    obtain ⟨⟨msg, r, ⟨⟩⟩, tail, rfl⟩ : ∃ first tail,
        tr = Generic.Transcript.append spec rest first tail :=
      ⟨_, _, (Generic.Transcript.append_split spec rest tr).symm⟩
    dsimp only [Hosted.scheduledSumcheck]
    erw [Choreo.repeatDown_succ, Choreo.eval_bind]
    let mid := ((summand O b).roundWith ![0, 1] (Hosted.scheduledCodec b (degree k)) k Unit
      input).eval d ⟨msg, r, ⟨⟩⟩
    exact scheduled_keeps degree k mid.2.1 mid.2.2 tail

/-- The Sum-check loop on the claimed sum `t` over `f`, before its claims are named. -/
abbrev sumcheckLoop (t : F128) :=
  Hosted.scheduledSumcheck (summand O b) (schedule n b) n Unit
    (t, (fun d => Hosted.boundedInput b (f d), []))

variable (O) in
/-- The Sum-check reads the claimed sum and names its result as an evaluation claim: the point
of its recorded challenges with the final value. -/
def sumcheckLift : Choreo.ContextLift SumClaim F128 (EvalClaim n)
    (F128 × (summand O b).Stmt 0) O O Unit Unit Unit Unit where
  proj := SumClaim.value
  lift _ y := ⟨Hosted.pointOfChallenges n y.2.2, y.1⟩
  get _ _ := ()
  put _ _ _ := ()

/-- **The Sum-check** over `f`, from the sum claim `∑_{x ∈ {0,1}ⁿ} f(x) = v` to the evaluation
claim `f(r) = v'`. In each of the `n` rounds the prover sends a round polynomial `g` of degree at
most `b`, the verifier checks that `g(0) + g(1)` is the running claim and draws the next
coordinate of `r`. A round charges the error `b / |F|`.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def sumcheck : Stage O SumClaim (EvalClaim n) where
  spec := Hosted.scheduledSumcheckProtocolSpec b (schedule n b) n
  script := Choreo.liftContext (sumcheckLoop f b) (sumcheckLift O b)
  Pre := SumClaim.Holds f
  Post := EvalClaim.Holds f
  err := Hosted.scheduledRbrError b (schedule n b) n
  errBound := n * (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)

/-- A round of degree at most `b` charges at most `b / |F|`. -/
theorem schedule_le (k : ℕ) : schedule n b k ≤ b := by
  unfold schedule Hosted.degreeLeftOf
  split_ifs
  exacts [le_rfl, Nat.zero_le _]

/-- **The Sum-check is certified**, for a polynomial of degree at most `b ≥ 1` in each variable:
it is perfectly complete (`Hosted.scheduledPerfectlyComplete`), round-by-round sound
(`Router.Slots.Checked.scheduled`), and its errors along a run sum to at most `n · b / |F|`. -/
theorem sumcheck_cert (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) :
    (sumcheck f b).Cert where
  keeps x d tr := by
    have lifted := Choreo.eval_liftContext (sumcheckLoop f b) (sumcheckLift O b (n := n)) x d tr
    exact (congrArg (fun r => r.2.2) lifted).trans (scheduled_keeps b _ n _ d tr)
  complete d := Choreo.PerfectlyComplete.liftContext
    (Hosted.scheduledPerfectlyComplete (O := O) (fun _ : Fin n => b) f (· = d) (fun _ => pos)
      (fun _ => le_rfl) deg Hosted.scheduled_codec_recovers)
    (fun x e _ h => by
      obtain ⟨same, sum⟩ := h
      subst same
      exact ⟨rfl, sum.symm⟩)
    fun _ _ _ o _ _ out => by
      obtain ⟨same, value⟩ := out
      refine ⟨same, ?_⟩
      rw [← same]
      exact value.symm
  sound := Checked.sound fun x d => by
    have inner := Checked.scheduled b n (fun _ => b) (fun _ => rfl) f deg x.value d fun _ => True
    exact checked_liftContext (inner.weaken (fun h => h.2.symm) fun _ _ h => h)
      fun _ _ h => And.intro trivial h.symm
  bound path := by
    refine (Choreo.sum_challengeNodesOn_repeatDownNodes_le n OracleProtocolSpec.done _ _
      (fun k => (((schedule n b k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) 0
      (fun k => (Hosted.scheduledCodec b (schedule n b k)).sum_challengeNodesOn_roundProtocolSpec_le
        _) (fun tail => by rcases tail with ⟨⟩; simp) path).trans ?_
    rw [add_zero]
    refine (Finset.sum_le_card_nsmul _ _ (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)
      fun k _ => ?_).trans_eq (by simp [nsmul_eq_mul, sumcheck])
    exact ENNReal.coe_le_coe.mpr (by gcongr; exact_mod_cast schedule_le b k)

/-! ## The protocol -/

/-- The claims after the draw: the drawn challenge and the sum claim. -/
structure Drawn where
  /-- The challenge `ρ`. -/
  point : F128
  /-- The sum claim, untouched by the draw. -/
  sum : SumClaim

/-- The claims after the Sum-check: the drawn challenge and the evaluation claim. -/
structure Reduced (n : ℕ) where
  /-- The challenge `ρ`. -/
  point : F128
  /-- The evaluation claim that the Sum-check leaves. -/
  eval : EvalClaim n

/-- The claims after the draw hold when the sum claim holds. -/
def Drawn.Holds (c : Drawn) (d : O.Data) : Prop :=
  c.sum.Holds f d

/-- The claims after the Sum-check hold when the evaluation claim holds. -/
def Reduced.Holds (c : Reduced n) (d : O.Data) : Prop :=
  c.eval.Holds f d

variable (O) in
/-- The draw beside the sum claim, which passes through. -/
def drawLift : Choreo.ContextLift SumClaim Unit Drawn F128 O O Unit Unit Unit Unit where
  proj _ := ()
  lift c ρ := ⟨ρ, c⟩
  get _ _ := ()
  put _ _ _ := ()

variable (O) in
/-- The Sum-check on the sum claim, with the drawn challenge passing through. -/
def sumLift : Choreo.ContextLift Drawn SumClaim (Reduced n) (EvalClaim n) O O Unit Unit Unit
    Unit where
  proj := Drawn.sum
  lift c e := ⟨c.point, e⟩
  get _ _ := ()
  put _ _ _ := ()

/-- **The protocol**: the verifier draws `ρ`, then the Sum-check reduces the sum claim
`∑_{x ∈ {0,1}ⁿ} f(x) = v` to the evaluation claim `f(r) = v'`. -/
def drawThenSumcheck : Choreo.OracleScript SumClaim O (Reduced n) O
    ((OracleProtocolSpec.challenge F128 OracleProtocolSpec.done).append fun _ =>
      Hosted.scheduledSumcheckProtocolSpec b (schedule n b) n) Unit Unit :=
  protocol
    input c
    run (drawPoint O).script.liftContext (drawLift O)
    run (sumcheck f b).script.liftContext (sumLift O)

/-- **The block is the draw bound to the Sum-check**, by definition. -/
theorem drawThenSumcheck_eq_bind :
    drawThenSumcheck f b = fun c =>
      ((drawPoint O).script.liftContext (drawLift O) c).bind
        ((sumcheck f b).script.liftContext (sumLift O)) :=
  rfl

/-- **The verifier's checks.** On the transcript of the challenge `ρ` and the Sum-check's
transcript `tr`, the verifier makes the Sum-check's checks, one `"sum"` check per round in round
order, and outputs `ρ` with the evaluation claim at the point of the Sum-check's challenges. -/
theorem eval_drawThenSumcheck (c : SumClaim) (d : O.Data) (ρ : F128)
    (tr : OracleTranscript (Hosted.scheduledSumcheckProtocolSpec b (schedule n b) n)) :
    (drawThenSumcheck f b c).eval d
        (Generic.Transcript.append _ (fun _ => _) ⟨ρ, ⟨⟩⟩ tr) =
      let rounds := (sumcheckLoop f b c.value).eval d tr
      (rounds.1, ⟨ρ, Hosted.pointOfChallenges n rounds.2.1.2.2, rounds.2.1.1⟩, rounds.2.2) := by
  rw [drawThenSumcheck_eq_bind]
  dsimp only
  erw [Choreo.eval_bind]
  erw [Choreo.eval_liftContext]
  dsimp only
  erw [Choreo.eval_liftContext]
  dsimp only [sumcheck]
  erw [Choreo.eval_liftContext]
  rfl

/-- The protocol as a stage: the draw carrying the sum claim, then the Sum-check carrying the
drawn challenge. Its script is the block (`drawThenSumcheck_script`). -/
def drawThenSumcheckStage : Stage O SumClaim (Reduced n) :=
  ((drawPoint O).carry (drawLift O) (SumClaim.Holds f) (Drawn.Holds f)).bind
    ((sumcheck f b).carry (sumLift O) (Drawn.Holds f) (Reduced.Holds f))

/-- The script of the stage is the block. -/
theorem drawThenSumcheck_script : (drawThenSumcheckStage f b).script = drawThenSumcheck f b :=
  rfl

/-- **The protocol is certified**, for a polynomial of degree at most `b ≥ 1` in each variable:
from a true sum claim every honest run accepts with a true evaluation claim, and from a false sum
claim a run ends with a true evaluation claim only through a bad challenge of the Sum-check. The
errors along a run sum to at most `n · b / |F|`. -/
theorem drawThenSumcheck_cert (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) :
    (drawThenSumcheckStage f b).Cert ∧
      (drawThenSumcheckStage f b).errBound =
        n * (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  refine ⟨Stage.Cert.bind ?_ ?_ rfl, zero_add _⟩
  · exact drawPoint_cert.carry (SumClaim.Holds f) (fun _ _ => rfl)
      (fun _ _ => (true_and _).symm.to_iff) fun _ _ _ => (true_and _).symm.to_iff
  · exact (sumcheck_cert f b pos deg).carry (fun _ _ => True) (fun _ _ => rfl)
      (fun _ _ => (and_true _).symm.to_iff) fun _ _ _ => (and_true _).symm.to_iff

end BinaryJoltQed.Piop.Stages
