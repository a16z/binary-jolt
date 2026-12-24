import BinaryJoltQed.Piop.Stages.Stage
import BinaryJoltQed.Piop.Hosted.Proofs.Loop
import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import ArkLib.ProofSystem.Sumcheck.BindingOrder
import ArkLib.Interactive.Choreo.Lift

/-!
# The Sum-check as a stage

Let `f` be a polynomial in `n` variables of degree at most `b` in each, computed from the
committed data. The Sum-check protocol reduces the sum claim `∑_{x ∈ {0,1}ⁿ} f(x) = v` to the
evaluation claim `f(r) = v'`. In round `i` the prover sends the round polynomial `gᵢ` of degree
at most `b`, the verifier checks `gᵢ(0) + gᵢ(1) = targetᵢ` and draws `rᵢ`; the target of the first
round is `v` and the target of round `i + 1` is `gᵢ(rᵢ)`. The output claim is at the point
`r = (r₁, …, rₙ)` with the value `v' = gₙ(rₙ)`.

## Main definitions

* `SumClaim`, `EvalClaim`: the claims `∑_{x ∈ {0,1}ⁿ} f(x) = v` and `f(r) = v`.
* `decodeRounds`: the round polynomials and challenges of a Sum-check transcript.
* `sumChecks`: the round checks `gᵢ(0) + gᵢ(1) = targetᵢ` of the decoded rounds.
* `summand`, `sumcheckLoop`: the Sum-check loop of `Hosted` over `f`.
* `nameEvalClaim`: the lift that reads the sum claim and names the loop's output as an evaluation
  claim.
* `sumcheck`: the Sum-check as a stage.

## Main statements

* `eval_scheduledSumcheck`: the verifier of the Sum-check with compressed round messages is the
  verifier of the plain Sum-check on the decoded round polynomials.
* `eval_recordedLoop`: the checks, the final target and the recorded point of the Sum-check loop
  over any polynomial of the committed data.
* `eval_sumcheck`: the verifier's checks, one `"sum"` check per round with its target, and its
  output claim.
* `sumcheck_cert`: the stage is perfectly complete and round-by-round sound, with total error at
  most `n · b / |F|`.

## Implementation notes

The prover sends each round polynomial without its coefficient of `X` (`Hosted.scheduledCodec`),
as the Rust verifier reads it, and the verifier recovers that coefficient from the target of the
round. The `"sum"` check of each round therefore holds by construction; the Sum-check's real
test is the final claim `f(r) = v'`, which a later stage checks. `eval_sumcheck` still lists the
round checks, in the form of ArkLib's `eval_spartan_rounds`, so that the transcript order is
visible.

The stage's script is the scheduled Sum-check loop of `Hosted`, whose summand records the
challenges, run through a `Choreo.liftContext` that reads the sum claim and names the loop's
output as an evaluation claim at the recorded point.

## References

* C. Lund, L. Fortnow, H. Karloff and N. Nisan, *Algebraic methods for interactive proof
  systems*, J. ACM 39(4), 1992.
* `crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` (the Sum-check rounds).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp PFunctor FreeM
open Sumcheck (sumcheckMessages sumcheckChallenges sumcheckRoundTargets sumcheckTarget)
open Sumcheck.Impl.Representation (Message evaluate)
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

/-! ## The rounds -/

/-- **The decoded rounds of a Sum-check transcript**, from the target `t` of the first round. The
prover sends each round polynomial `gᵢ` without its coefficient of `X`, and the verifier recovers
it from `gᵢ(0) + gᵢ(1) = targetᵢ`. This is the transcript of the plain Sum-check with the
recovered polynomials `gᵢ` and the same challenges `rᵢ`; the target of round `i + 1` is
`gᵢ(rᵢ)`. -/
def decodeRounds (bound : ℕ) (degreeLeft : ℕ → ℕ) :
    (k : ℕ) → F128 → OracleTranscript (Hosted.scheduledSumcheckProtocolSpec bound degreeLeft k) →
      OracleTranscript (Sumcheck.sumcheckProtocolSpec F128 bound k)
  | 0, _, _ => ⟨⟩
  | k + 1, t, ⟨msg, r, tr⟩ =>
    let g := (Hosted.scheduledCodec bound (degreeLeft k)).decode (Sumcheck.Rule.grid ![0, 1]) t msg
    ⟨g, r, decodeRounds bound degreeLeft k (evaluate F128 bound g r) tr⟩

/-- **The verifier of the Sum-check with compressed messages** is the verifier of the plain
Sum-check on the decoded rounds: on every transcript, also a rejected one, it makes the same
checks and outputs the same claim and oracle data. -/
theorem eval_scheduledSumcheck {bound : ℕ} (S : Sumcheck.Summand F128 bound)
    (degreeLeft : ℕ → ℕ) (k : ℕ) (W : Type) (c : F128 × S.Stmt k) (o : (S.Oracle k).Data)
    (tr : OracleTranscript (Hosted.scheduledSumcheckProtocolSpec bound degreeLeft k)) :
    (Hosted.scheduledSumcheck S degreeLeft k W c).eval o tr =
      (S.sumcheck ![0, 1] k W c).eval o (decodeRounds bound degreeLeft k c.1 tr) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨msg, r, tr⟩ := tr
    obtain ⟨t, x⟩ := c
    let C := Hosted.scheduledCodec bound (degreeLeft k)
    let g := C.decode (Sumcheck.Rule.grid ![0, 1]) t msg
    have h₁ := Choreo.eval_bind (S.roundWith ![0, 1] C k W (t, x))
      (Hosted.scheduledSumcheck S degreeLeft k W) o
      (⟨msg, r, ⟨⟩⟩ : OracleTranscript C.roundProtocolSpec) tr
    have h₂ := Choreo.eval_bind (S.round ![0, 1] k W (t, x)) (S.sumcheck ![0, 1] k W) o
      (⟨g, r, ⟨⟩⟩ : OracleTranscript (Sumcheck.roundProtocolSpec F128 bound))
      (decodeRounds bound degreeLeft k (evaluate F128 bound g r) tr)
    refine h₁.trans (Eq.trans ?_ h₂.symm)
    rw [Sumcheck.Summand.eval_roundWith, Sumcheck.Summand.eval_round]
    exact congrArg (fun e => ([_] ++ e.1, e.2.1, e.2.2))
      (ih (evaluate F128 bound g r, S.fixStmt r x) ((S.fixOracle r).f o) tr)

/-- The challenges recorded in draw order, read back as a point. -/
theorem pointOfChallenges_ofFn (r : Fin n → F128) :
    Hosted.pointOfChallenges n (List.ofFn r) = r := by
  funext i
  simp [Hosted.pointOfChallenges, List.getD, i.isLt]

/-! ## The stage -/

/-- The summand of the Sum-check: the polynomial `f` of the committed data, of degree at most `b`
in each variable, which also records the challenges drawn so far, so that the output claim can
name its point `r`. -/
abbrev summand (O : OracleBundle) (b : ℕ) :=
  (Hosted.symbolicSummand O b).recordChallenges

variable (n) in
/-- The degree schedule of the Sum-check: `b` in every one of the `n` rounds. -/
abbrev schedule : ℕ → ℕ :=
  Hosted.degreeLeftOf fun _ : Fin n => b

/-- Every run of the Sum-check over the summand keeps the committed data. -/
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

/-- The Sum-check loop over `f` from the claimed sum `t`, with no challenge recorded yet. -/
abbrev sumcheckLoop (t : F128) :=
  Hosted.scheduledSumcheck (summand O b) (schedule n b) n Unit
    (t, (fun d => Hosted.boundedInput b (f d), []))

variable (O) in
/-- The loop reads the claimed sum, and its output is the evaluation claim at the point of its
recorded challenges with the final target as the value. -/
def nameEvalClaim : Choreo.ContextLift SumClaim F128 (EvalClaim n)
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
  script := Choreo.liftContext (sumcheckLoop f b) (nameEvalClaim O b)
  Pre := SumClaim.Holds f
  Post := EvalClaim.Holds f
  err := Hosted.scheduledRbrError b (schedule n b) n
  errBound := n * (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)

/-- **The round checks of a Sum-check** on the decoded rounds `rounds` from the claimed sum `t`:
in round `i`, `gᵢ(0) + gᵢ(1)` is the target of round `i`, which is `t` for the first round and
`gᵢ₋₁(rᵢ₋₁)` after it. -/
def sumChecks (bound k : ℕ) (t : F128)
    (rounds : OracleTranscript (Sumcheck.sumcheckProtocolSpec F128 bound k)) :
    List Choreo.VerifierCheck :=
  List.ofFn fun i =>
    ⟨"sum", decide (evaluate F128 bound (sumcheckMessages F128 bound k rounds i) 0 +
      evaluate F128 bound (sumcheckMessages F128 bound k rounds i) 1 =
        sumcheckRoundTargets F128 bound k t rounds i)⟩

/-- **The Sum-check loop over a polynomial of the committed data**, on the transcript `tr` from
the claimed sum `t`, makes the round checks of the decoded rounds, ends with the final target
`gₖ(rₖ)`, records the challenges `r` and keeps the committed data. -/
theorem eval_recordedLoop (degree : ℕ → ℕ) (k : ℕ) (t : F128)
    (p : O.Data → Sumcheck.Input F128 b k) (d : O.Data)
    (tr : OracleTranscript (Hosted.scheduledSumcheckProtocolSpec b degree k)) :
    let run := (Hosted.scheduledSumcheck (summand O b) degree k Unit (t, (p, []))).eval d tr
    let rounds := decodeRounds b degree k t tr
    run.1 = sumChecks b k t rounds ∧ run.2.1.1 = sumcheckTarget F128 b k t rounds ∧
      Hosted.pointOfChallenges k run.2.1.2.2 = sumcheckChallenges F128 b k rounds ∧
      run.2.2 = d := by
  have keeps := scheduled_keeps b degree k (t, (p, [])) d tr
  have loop := eval_scheduledSumcheck (summand O b) degree k Unit (t, (p, [])) d tr
  dsimp only
  rw [loop] at keeps ⊢
  have point := (Hosted.symbolicSummand O b).eval_sumcheck_recordChallenges_point ![0, 1] k Unit
    t p [] d (decodeRounds b degree k t tr)
  rw [List.nil_append] at point
  refine ⟨(summand O b).eval_sumcheck_checks_boolean k Unit _ d _,
    (summand O b).eval_sumcheck_target ![0, 1] k Unit (t, (p, [])) d _, ?_, keeps⟩
  exact (congrArg (Hosted.pointOfChallenges k) point).trans (pointOfChallenges_ofFn _)

/-- **The verifier's checks.** Let `gᵢ` and `rᵢ` be the round polynomials and the challenges of
the transcript `tr`, decoded from the claimed sum `v` (`decodeRounds`). The verifier makes the
round checks `gᵢ(0) + gᵢ(1) = targetᵢ` (`sumChecks`). It outputs the evaluation claim at
`r = (r₁, …, rₙ)` with the value `gₙ(rₙ)`, and keeps the committed data. -/
theorem eval_sumcheck (c : SumClaim) (d : O.Data)
    (tr : OracleTranscript (Hosted.scheduledSumcheckProtocolSpec b (schedule n b) n)) :
    ((sumcheck f b).script c).eval d tr =
      let rounds := decodeRounds b (schedule n b) n c.value tr
      (sumChecks b n c.value rounds,
        ⟨sumcheckChallenges F128 b n rounds, sumcheckTarget F128 b n c.value rounds⟩, d) := by
  obtain ⟨checks, value, point, keeps⟩ :=
    eval_recordedLoop b (schedule n b) n c.value (fun d => Hosted.boundedInput b (f d)) d tr
  have lifted : ((sumcheck f b).script c).eval d tr =
      let run := (Hosted.scheduledSumcheck (summand O b) (schedule n b) n Unit
        (c.value, (fun d => Hosted.boundedInput b (f d), []))).eval d tr
      (run.1, ⟨Hosted.pointOfChallenges n run.2.1.2.2, run.2.1.1⟩, run.2.2) :=
    Choreo.eval_liftContext (sumcheckLoop f b) (nameEvalClaim O b) c d tr
  rw [lifted]
  exact Prod.ext checks (Prod.ext (congrArg₂ EvalClaim.mk point value) keeps)

/-- **A soundness tree survives a lift.** A tree for the script `s` at the projected statement
`L.proj x` is a tree for the lifted script at `x`, for any output test `post'` whose truth at a
lifted output gives `post` at the inner output. -/
theorem checked_liftContext {In Out X Y : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] {s : Choreo.OracleScript In O Out O p Unit Unit}
    {L : Choreo.ContextLift X In Y Out O O Unit Unit Unit Unit} {x : X} {d : O.Data}
    {state : Prop} {post : Out → O.Data → Prop} {post' : Y → O.Data → Prop}
    {ε : ChallengeNode oracleRoles p → ℝ≥0∞}
    (h : Checked (s (L.proj x)) ((L.oracles x).f d) state post ε)
    (finish : ∀ y e, post' (L.lift x y) e → post y e) :
    Checked (Choreo.liftContext s L x) d state post' ε := by
  obtain ⟨tree⟩ := h
  refine ⟨tree.weaken id fun tr accept => ?_⟩
  rw [Choreo.eval_liftContext] at accept
  exact ⟨accept.1, finish _ _ accept.2⟩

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
    have lifted := Choreo.eval_liftContext (sumcheckLoop f b) (nameEvalClaim O b (n := n)) x d tr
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

end BinaryJoltQed.Piop.Stages
