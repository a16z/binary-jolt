import BinaryJoltQed.Piop.Stages.Scope
import BinaryJoltQed.Piop.Stages.Window
import BinaryJoltQed.Piop.Stages.Sumcheck

/-!
# One batch of Sum-checks as a stage

A *batch* runs several Sum-checks at once, on one combined polynomial over one set of rounds. Each
Sum-check of the batch is a *member*. Member `m` has an input claim `∑_{y ∈ {0,1}^ℓ} f_m(y) = v_m`
about a polynomial `f_m` in `ℓ` variables of the committed data. Its variables occupy `ℓ` of the
`n` rounds of the batch, its *window*, given by an injective map from its variables to the rounds.
In every round outside its window the member is idle: it is extended to all `n` rounds by the
*idle factor* `∏_{j ∉ window} (1 − X_j)`, which is `1` at `X_j = 0` and `0` at `X_j = 1`, so
that the extended polynomial `f̂_m` has the same sum over `{0,1}ⁿ` as `f_m` over `{0,1}^ℓ`.

The verifier runs the batch as follows.

1. It draws one *batching coefficient* `β_m` for every member, uniformly and independently. The
   *combined claim* is `∑_m β_m v_m`, the sum over `{0,1}ⁿ` of `g = ∑_m β_m f̂_m`.
2. The Sum-check over `g` reduces the combined claim to the claim `g(r) = v'` at the point `r` of
   its challenges.
3. The prover sends the values the members leave as output claims (a record `SentOut`).
4. The *terminal check*: from these values the verifier computes each member's *term* `t_m`, the
   value of `f_m` at the member's point `r|_window` that they imply, and checks
   `v' = ∑_m β_m · s_m(r) · t_m`, where `s_m(r) = ∏_{j ∉ window} (1 − r_j)` is the idle factor at
   `r`. The *weight* of member `m` is `β_m · s_m(r)`.

A member may *defer* its terminal: then its term is not computed, the verifier checks nothing,
and it outputs the *residual* `v' − ∑_{m not deferred} β_m s_m(r) t_m`, which a later stage
checks against the deferred member's weighted value.

## Main definitions

* `sumcheckWithSchedule`: the Sum-check with a degree for each round, from a sum claim to an
  evaluation claim.
* `BatchSpec`: the public data of a batch: its members, rounds, windows, degrees, input claims,
  terms and output claims.
* `Batch`: a batch with the members' polynomials, the honest prover's values and the meaning of
  its input and output claims.
* `Batch.script`: the batch, one `protocol` block; `Batch.stage`: the batch as a stage.
* `BatchSpec.transcript`, `BatchSpec.checks`, `BatchSpec.output`: the transcript of a run, the
  verifier's checks on it and its output claims.
* `BatchSpec.rbrError`, `BatchSpec.errBound`: the error of each challenge and their sum.
* `Batch.MemberFacts`: what an instance proves about its members.

## Main statements

* `Batch.script_eq_bind`: the block is the draw, the rounds and the terminal, by `rfl`.
* `Batch.eval_stage`: on a full transcript, the verifier's checks are the round checks and then
  the terminal check `v' = ∑_m β_m s_m(r) t_m`, and its output claims carry the residual of a
  deferred member; the statement writes the sum out.
* `Batch.stage_cert`: a batch whose members satisfy `Batch.MemberFacts` is certified.

## Implementation notes

The coefficients are drawn as one challenge of type `Member → F`, which is the same distribution
as one draw per member. The rounds are `sumcheckWithSchedule`, the scheduled Sum-check loop
`Hosted.scheduledSumcheck` with its output named as an evaluation claim; round `j` has degree
`degree j`, and every round has degree at least one, for the idle factors. Here the sent values
are a message before the terminal check, and Rust appends them to the transcript after the check
(`engine.rs::verify`, line 773); no challenge falls between the two, so the order changes no
challenge.

**What `Batch` covers of Rust's `verify`.** `engine.rs::verify` (lines 671-786) runs one batch.
`Batch` covers the coefficients and the combined claim (lines 710-715), the rounds (719-725), the
sent values (727-730), the weights, the terms and the terminal check (732-771), and the append of
the sent values (773). The claims of hosted members, which Rust computes from the inputs
(698-700), are `claim`. Two parts of `verify` are other stages, on the lines before the batch in
a block:

* The input message (lines 693-696), in which the prover sends input claims that Rust binds
  before the coefficients, is the one-send stage `sendStage`. The batch then starts at the draw of
  the coefficients, and its input claims `In` carry values already sent.
* A challenge that a stage draws before its batch, such as the `γ` of `memory.read`, is the
  one-draw stage `drawStage`, a draw of the transcript (`engine.rs`, lines 49-53).

The prefix mode (lines 706-718), which `router.slots` uses when it has gathers, replaces the
rounds by a head, an exit message and a tail; it is outside `Batch`.

## References

* `crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 671-786), as above.
* `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`
  (lines 565-633): the idle factor `1 − r_j` (`idle_selector`, line 528) and the deferral of a
  member, whose residual is the final value minus the expected sum.
* `specs/stage-declarations.md`, "Windows and weights": the weight of a member; "Prefix mode".
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp PFunctor FreeM
open Sumcheck (sumcheckChallenges sumcheckTarget)
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

/-! ## The Sum-check with a degree schedule -/

/-- **The Sum-check with a degree schedule** over a polynomial `g` of the committed data in `n`
variables, from the sum claim `∑_{y ∈ {0,1}ⁿ} g(y) = v` to the evaluation claim `g(r) = v'`.
Round `j` (round `0` is drawn first) binds the variable `X_j`: the prover sends the round
polynomial of degree at most `degree j` without its coefficient of `X`, and the verifier draws
`r_j`. The output claim is at the point `r` of the challenges with the final value `v'`. It is
the Sum-check stage `sumcheck` with a degree for each round.
`crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 719-723) -/
def sumcheckWithSchedule {O : OracleBundle} {n : ℕ} (g : O.Data → MvPolynomial (Fin n) F128)
    (degree : Fin n → ℕ) :
    Choreo.OracleScript SumClaim O (EvalClaim n) O
      (Hosted.scheduledSumcheckProtocolSpec (Finset.univ.sup degree) (Hosted.degreeLeftOf degree)
        n) Unit Unit :=
  Choreo.liftContext
    (fun σ => Hosted.scheduledSumcheck (sumcheckSummand O (Finset.univ.sup degree))
      (Hosted.degreeLeftOf degree) n Unit (σ, (fun d => Hosted.boundedInput _ (g d), [])))
    (evalClaimLift O (Finset.univ.sup degree))

/-- **The verifier of the Sum-check with a degree schedule** on the transcript `tr` from the sum
claim `c`: with `gᵢ`, `rᵢ` the decoded rounds from the claimed sum `v`, it makes the round checks
`gᵢ(0) + gᵢ(1) = targetᵢ`, outputs the evaluation claim at `r = (r₁, …, rₙ)` with the value
`v' = gₙ(rₙ)`, and keeps the committed data. -/
theorem eval_sumcheckWithSchedule {O : OracleBundle} {n : ℕ}
    (g : O.Data → MvPolynomial (Fin n) F128) (degree : Fin n → ℕ) (c : SumClaim) (d : O.Data)
    (tr : OracleTranscript
      (Hosted.scheduledSumcheckProtocolSpec (Finset.univ.sup degree) (Hosted.degreeLeftOf degree)
        n)) :
    (sumcheckWithSchedule g degree c).eval d tr =
      let rounds := decodeRounds (Finset.univ.sup degree) (Hosted.degreeLeftOf degree) n c.value tr
      (roundChecks (Finset.univ.sup degree) n c.value rounds,
        ⟨sumcheckChallenges F128 (Finset.univ.sup degree) n rounds,
          sumcheckTarget F128 (Finset.univ.sup degree) n c.value rounds⟩, d) := by
  obtain ⟨checks, value, point, keeps⟩ := eval_recordedLoop (Finset.univ.sup degree)
    (Hosted.degreeLeftOf degree) n c.value (fun d => Hosted.boundedInput _ (g d)) d tr
  exact (Choreo.eval_liftContext (m := .oracle) _ (evalClaimLift O _) c d tr).trans
    (Prod.ext checks (Prod.ext (congrArg₂ EvalClaim.mk point value) keeps))

/-! ## The batch -/

/-- **The public data of a batch**, from input claims of type `In` to output claims of type
`Out`: what the verifier knows before any proof. Rust's `engine.rs::Batch` with its members'
`Hosted` parts.
`crates/binary-jolt-verifier/src/stages/engine.rs::Batch` -/
structure BatchSpec (In Out : Type) where
  /-- The members, one Sum-check each. -/
  Member : Type
  [fintype : Fintype Member]
  [decEq : DecidableEq Member]
  /-- The number of rounds `n`. -/
  rounds : ℕ
  /-- The window of each member. -/
  window : Member → MemberWindow rounds
  /-- The degree of the round polynomial in each round. -/
  degree : Fin rounds → ℕ
  /-- Every round has degree at least one, the degree of an idle factor. -/
  degree_pos : ∀ j, 1 ≤ degree j
  /-- The member whose terminal is deferred, if any. -/
  deferred : Option Member
  /-- What the output claims need to know of the batch point `r`. -/
  Points : Type
  /-- The values the prover sends after the rounds. -/
  SentOut : Type
  /-- The points of the output claims, from the batch point `r`. -/
  points : In → (Fin rounds → F128) → Points
  /-- The input claim `v_m` of each member. -/
  claim : In → Member → F128
  /-- The term `t_m` of each member: the value of its polynomial at its point that the sent values
  imply. -/
  term : In → Points → SentOut → Member → F128
  /-- The output claims, from the points, the coefficients, the sent values and the residual of
  the deferred member. -/
  makeOutput : In → Points → (Member → F128) → SentOut → Option F128 → Out

attribute [instance] BatchSpec.fintype BatchSpec.decEq

/-- **A batch** over the committed data `O`: its public data, the polynomial `f_m` of each member,
the values the honest prover sends, and what the input and output claims say about the data. -/
structure Batch (O : OracleBundle) (In Out : Type) extends BatchSpec In Out where
  /-- The polynomial `f_m` of each member, in the member's own variables. -/
  summand : In → O.Data → (m : Member) → MvPolynomial (Fin (window m).len) F128
  /-- The values the honest prover sends. -/
  honestSent : In → Points → O.Data → SentOut
  /-- The input claims are true of the committed data. -/
  Pre : In → O.Data → Prop
  /-- The output claims are true of the committed data. -/
  Post : Out → O.Data → Prop

namespace BatchSpec

variable {In Out : Type} (B : BatchSpec In Out)

/-- The largest degree of a round. -/
def degreeBound : ℕ :=
  Finset.univ.sup B.degree

/-- The messages and challenges of the rounds. -/
abbrev roundsSpec : OracleProtocolSpec :=
  Hosted.scheduledSumcheckProtocolSpec B.degreeBound (Hosted.degreeLeftOf B.degree) B.rounds

/-- The messages and challenges after the coefficients: the rounds, then the sent values. -/
abbrev roundsThenSentSpec : OracleProtocolSpec :=
  B.roundsSpec.append fun _ => OracleProtocolSpec.message B.SentOut fun _ => .done

/-- **The messages and challenges of a batch**: the coefficients, the rounds, the sent values. -/
abbrev spec : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (B.Member → F128) B.roundsThenSentSpec

/-- **The combined claim** `∑_m β_m v_m`. -/
def combinedClaim (x : In) (β : B.Member → F128) : F128 :=
  ∑ m, β m * B.claim x m

/-- **The expected final value** at the batch point `r`: `∑_m β_m s_m(r) t_m` over the members
that do not defer. -/
def expected (x : In) (r : Fin B.rounds → F128) (β : B.Member → F128) (sent : B.SentOut) :
    F128 :=
  ∑ m, if B.deferred = some m then 0 else
    β m * (B.window m).idleScale r * B.term x (B.points x r) sent m

/-- **The terminal check** on the final value `v'` of the rounds: `v'` is the expected value,
unless a member defers. -/
def Terminal (x : In) (r : Fin B.rounds → F128) (β : B.Member → F128) (value : F128)
    (sent : B.SentOut) : Prop :=
  B.deferred ≠ none ∨ value = B.expected x r β sent

instance (x : In) (r : Fin B.rounds → F128) (β : B.Member → F128) (value : F128)
    (sent : B.SentOut) : Decidable (B.Terminal x r β value sent) :=
  inferInstanceAs (Decidable (_ ∨ _))

/-- **The residual** of the deferred member: `v'` minus the expected value. -/
def residual (x : In) (r : Fin B.rounds → F128) (β : B.Member → F128) (value : F128)
    (sent : B.SentOut) : Option F128 :=
  B.deferred.map fun _ => value - B.expected x r β sent

/-- **The transcript of a batch**: the coefficients `β`, the transcript of the rounds, and the
sent values. -/
def transcript (β : B.Member → F128) (rounds : OracleTranscript B.roundsSpec)
    (sent : B.SentOut) : OracleTranscript B.spec :=
  ⟨β, Generic.Transcript.append _ (fun _ => _) rounds ⟨sent, ⟨⟩⟩⟩

/-- **The verifier's checks** on a transcript: with `gᵢ`, `rᵢ` the decoded rounds from the
combined claim, the round checks `gᵢ(0) + gᵢ(1) = targetᵢ`, then the terminal check at
`r = (r₁, …, rₙ)` with the final value `v' = gₙ(rₙ)`. -/
def checks (x : In) (β : B.Member → F128) (rounds : OracleTranscript B.roundsSpec)
    (sent : B.SentOut) : List Choreo.VerifierCheck :=
  let tr := decodeRounds B.degreeBound (Hosted.degreeLeftOf B.degree) B.rounds (B.combinedClaim x β)
    rounds
  let r := sumcheckChallenges F128 B.degreeBound B.rounds tr
  let value := sumcheckTarget F128 B.degreeBound B.rounds (B.combinedClaim x β) tr
  roundChecks B.degreeBound B.rounds (B.combinedClaim x β) tr ++
    [⟨"terminal", decide (B.Terminal x r β value sent)⟩]

/-- **The verifier's output claims** on a transcript, at the batch point `r` with the final value
`v'` of the decoded rounds. -/
def output (x : In) (β : B.Member → F128) (rounds : OracleTranscript B.roundsSpec)
    (sent : B.SentOut) : Out :=
  let tr := decodeRounds B.degreeBound (Hosted.degreeLeftOf B.degree) B.rounds (B.combinedClaim x β)
    rounds
  let r := sumcheckChallenges F128 B.degreeBound B.rounds tr
  let value := sumcheckTarget F128 B.degreeBound B.rounds (B.combinedClaim x β) tr
  B.makeOutput x (B.points x r) β sent (B.residual x r β value sent)

/-- The errors of the rounds: `deg_j / |F|` at the challenge of round `j`. -/
def roundsError : ChallengeNode oracleRoles B.roundsThenSentSpec → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles B.roundsSpec _
    (Hosted.scheduledRbrError B.degreeBound (Hosted.degreeLeftOf B.degree) B.rounds) fun _ _ => 0

/-- **The error of each challenge**: `1 / |F|` at the coefficients, and `deg_j / |F|` at the
challenge of round `j`. -/
def rbrError : ChallengeNode oracleRoles B.spec → ℝ≥0∞
  | ⟨.inl _, _⟩ => (Fintype.card F128 : ℝ≥0∞)⁻¹
  | ⟨.inr ⟨_, c⟩, h⟩ => B.roundsError ⟨c, h⟩

/-- **The total error of a batch**: `1 / |F| + ∑_j deg_j / |F|`. -/
def errBound : ℝ≥0∞ :=
  (Fintype.card F128 : ℝ≥0∞)⁻¹ +
    ∑ j : Fin B.rounds, (((B.degree j : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)

end BatchSpec

namespace Batch

variable {O : OracleBundle} {In Out : Type} (B : Batch O In Out)

/-- **The combined polynomial** `g = ∑_m β_m f̂_m` over all rounds. -/
def combinedPoly (x : In) (β : B.Member → F128) (d : O.Data) :
    MvPolynomial (Fin B.rounds) F128 :=
  ∑ m, MvPolynomial.C (β m) * (B.window m).embed (B.summand x d m)

/-- **The batch.** The verifier draws the coefficients `β`; the Sum-check over the combined
polynomial `g = ∑_m β_m f̂_m` reduces the combined claim `∑_m β_m v_m` to the evaluation claim
`g(r) = v'`, named `e`, at the batch point `r`; the prover sends the values `sent`; the verifier
checks `v' = ∑_m β_m s_m(r) t_m` (unless a member defers) and outputs the output claims with the
residual of the deferred member. -/
def script : Choreo.OracleScript In O Out O B.spec Unit Unit :=
  protocol
    input x
    verifier sends challenge β : B.Member → F128
    run e, oracles o' ← fun _ =>
      sumcheckWithSchedule (B.combinedPoly x β) B.degree ⟨B.combinedClaim x β⟩
    prover sends sent : B.SentOut := B.honestSent x (B.points x e.point) o'
    verifier checks "terminal" : B.Terminal x e.point β e.value sent
    output B.makeOutput x (B.points x e.point) β sent (B.residual x e.point β e.value sent),
      oracles o'

/-- **The block is the draw of the coefficients, the Sum-check and the terminal**, by definition:
the sent values, the terminal check and the output claims follow the Sum-check. -/
theorem script_eq_bind (x : In) :
    B.script x = Choreo.challenge (B.Member → F128) fun β =>
      (sumcheckWithSchedule (B.combinedPoly x β) B.degree ⟨B.combinedClaim x β⟩).bind fun e =>
        Choreo.send B.SentOut (fun _ d => pure ⟨B.honestSent x (B.points x e.point) d, ()⟩)
          fun sent => checkThenOutput "terminal" (decide (B.Terminal x e.point β e.value sent))
            (B.makeOutput x (B.points x e.point) β sent (B.residual x e.point β e.value sent)) :=
  rfl

/-- **The batch as a stage.** -/
def stage : Stage O In Out where
  spec := B.spec
  script := B.script
  Pre := B.Pre
  Post := B.Post
  err := B.rbrError
  errBound := B.errBound

/-- **The verifier's checks**, in transcript order. On the coefficients `β`, the rounds and the
sent values, let `gᵢ`, `rᵢ` be the decoded rounds from the combined claim `∑_m β_m v_m`, `r` the
batch point and `v' = gₙ(rₙ)` the final value. The verifier makes the round checks
`gᵢ(0) + gᵢ(1) = targetᵢ`, then the terminal check `v' = ∑_m β_m s_m(r) t_m` over the members
that do not defer, which passes at once when a member defers. It outputs the output claims at
the points of `r`, with the residual `v' − ∑_m β_m s_m(r) t_m` when a member defers, and keeps
the committed data. -/
theorem eval_stage (x : In) (d : O.Data) (β : B.Member → F128)
    (rounds : OracleTranscript B.roundsSpec) (sent : B.SentOut) :
    (B.stage.script x).eval d (B.transcript β rounds sent) =
      let tr := decodeRounds B.degreeBound (Hosted.degreeLeftOf B.degree) B.rounds
        (B.combinedClaim x β) rounds
      let r := sumcheckChallenges F128 B.degreeBound B.rounds tr
      let v' := sumcheckTarget F128 B.degreeBound B.rounds (B.combinedClaim x β) tr
      let expected := ∑ m, if B.deferred = some m then 0 else
        β m * (B.window m).idleScale r * B.term x (B.points x r) sent m
      (roundChecks B.degreeBound B.rounds (B.combinedClaim x β) tr ++
          [⟨"terminal", decide (B.deferred ≠ none ∨ v' = expected)⟩],
        B.makeOutput x (B.points x r) β sent (B.deferred.map fun _ => v' - expected), d) := by
  erw [Choreo.eval.eq_6, Choreo.eval_bind, eval_sumcheckWithSchedule]
  rfl

/-! ## The certificate -/

/-- **The value of member `m` at the batch point**: `f_m(r|_window)`. -/
def memberValue (x : In) (d : O.Data) (r : Fin B.rounds → F128) (m : B.Member) : F128 :=
  MvPolynomial.eval ((B.window m).point r) (B.summand x d m)

/-- **What an instance proves about its members.** Each member's polynomial has degree at most
the round degree in each variable. The input claims hold exactly when each member's claim is the
sum of its polynomial over the Boolean cube. The honest prover's values give each member that
does not defer its value at the batch point as its term, and true output claims, with the
deferred member's weighted value as the residual. Conversely, true output claims give each
member that does not defer its value as its term, and the deferred member's weighted value as
the residual. -/
structure MemberFacts : Prop where
  /-- Each variable of a member has at most the degree of the round in which it is bound. -/
  degree_le : ∀ x d m (k : Fin (B.window m).len),
    (B.summand x d m).degreeOf k ≤ B.degree ((B.window m).coords k)
  /-- True input claims are the sums of the members' polynomials. -/
  claim_of_pre : ∀ x d, B.Pre x d → ∀ m, B.claim x m = Hosted.cubeSum (B.summand x d m)
  /-- The input claims are true when they are the sums of the members' polynomials. -/
  pre_of_claim : ∀ x d, (∀ m, B.claim x m = Hosted.cubeSum (B.summand x d m)) → B.Pre x d
  /-- The honest values give each member that does not defer its value as its term. -/
  honest_term : ∀ x d r m, B.Pre x d → B.deferred ≠ some m →
    B.term x (B.points x r) (B.honestSent x (B.points x r) d) m = B.memberValue x d r m
  /-- The honest values give true output claims. -/
  honest_post : ∀ x d r β, B.Pre x d →
    B.Post (B.makeOutput x (B.points x r) β (B.honestSent x (B.points x r) d)
      (B.deferred.map fun m => β m * (B.window m).idleScale r * B.memberValue x d r m)) d
  /-- True output claims give each member that does not defer its value as its term. -/
  term_of_post : ∀ x d r β sent residual,
    B.Post (B.makeOutput x (B.points x r) β sent residual) d →
      ∀ m, B.deferred ≠ some m → B.term x (B.points x r) sent m = B.memberValue x d r m
  /-- True output claims give the deferred member's weighted value as the residual. -/
  residual_of_post : ∀ x d r β sent residual,
    B.Post (B.makeOutput x (B.points x r) β sent residual) d →
      ∀ m, B.deferred = some m →
        residual = some (β m * (B.window m).idleScale r * B.memberValue x d r m)

/-- The combined polynomial at `r` is `∑_m β_m s_m(r) f_m(r|_window)`. -/
theorem eval_combinedPoly (x : In) (β : B.Member → F128) (d : O.Data) (r : Fin B.rounds → F128) :
    MvPolynomial.eval r (B.combinedPoly x β d) =
      ∑ m, β m * (B.window m).idleScale r * B.memberValue x d r m := by
  simp only [combinedPoly, map_sum, map_mul, MvPolynomial.eval_C, MemberWindow.eval_embed,
    memberValue, mul_assoc]

/-- The sum of the combined polynomial over the Boolean cube is `∑_m β_m ∑_y f_m(y)`. -/
theorem cubeSum_combinedPoly (x : In) (β : B.Member → F128) (d : O.Data) :
    Hosted.cubeSum (B.combinedPoly x β d) = ∑ m, β m * Hosted.cubeSum (B.summand x d m) := by
  unfold Hosted.cubeSum combinedPoly
  simp only [map_sum, map_mul, MvPolynomial.eval_C]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun m _ => ?_
  have same := (B.window m).cubeSum_embed (B.summand x d m)
  unfold Hosted.cubeSum at same
  rw [← Finset.mul_sum, same]

/-- The combined polynomial has degree at most `deg j` in round `j`. -/
theorem degreeOf_combinedPoly_le (h : B.MemberFacts) (x : In) (β : B.Member → F128) (d : O.Data)
    (j : Fin B.rounds) : (B.combinedPoly x β d).degreeOf j ≤ B.degree j := by
  refine (MvPolynomial.degreeOf_sum_le _ _ _).trans (Finset.sup_le fun m _ => ?_)
  exact (MvPolynomial.degreeOf_C_mul_le _ _ _).trans
    ((B.window m).degreeOf_embed_le B.degree B.degree_pos _ (h.degree_le x d m) j)

/-- The expected value, with each term of a member that does not defer replaced by its value. -/
theorem expected_eq {x : In} {d : O.Data} {r : Fin B.rounds → F128} {β : B.Member → F128}
    {sent : B.SentOut}
    (terms : ∀ m, B.deferred ≠ some m → B.term x (B.points x r) sent m = B.memberValue x d r m) :
    B.expected x r β sent = ∑ m, if B.deferred = some m then 0 else
      β m * (B.window m).idleScale r * B.memberValue x d r m :=
  Finset.sum_congr rfl fun m _ => by
    by_cases hm : B.deferred = some m
    · simp only [hm, ite_true]
    · simp only [hm, ite_false, terms m hm]

/-- A sum over the members is the sum over the members that do not defer plus the deferred
member's summand. -/
theorem sum_eq_add_deferred (f : B.Member → F128) {m₀ : B.Member} (hm : B.deferred = some m₀) :
    ∑ m, f m = (∑ m, if B.deferred = some m then 0 else f m) + f m₀ := by
  have split (m : B.Member) :
      f m = (if B.deferred = some m then 0 else f m) + if m₀ = m then f m else 0 := by
    rw [hm]
    by_cases same : m₀ = m <;> simp [same]
  rw [Finset.sum_congr rfl fun m _ => split m, Finset.sum_add_distrib, Finset.sum_ite_eq]
  simp

/-- **The final value from the terminal check and the output claims.** If the terminal check
passes and the output claims are true, then the final value is the combined polynomial at the
batch point. -/
theorem value_of_post (h : B.MemberFacts) {x : In} {d : O.Data} {r : Fin B.rounds → F128}
    {β : B.Member → F128} {value : F128} {sent : B.SentOut}
    (terminal : B.Terminal x r β value sent)
    (post : B.Post (B.makeOutput x (B.points x r) β sent (B.residual x r β value sent)) d) :
    value = MvPolynomial.eval r (B.combinedPoly x β d) := by
  have terms := h.term_of_post x d r β sent _ post
  rw [B.eval_combinedPoly]
  rcases hdef : B.deferred with _ | m₀
  · rcases terminal with none | same
    · exact absurd hdef none
    · rw [same, B.expected_eq terms]
      simp [hdef]
  · have residual := h.residual_of_post x d r β sent _ post m₀ hdef
    rw [BatchSpec.residual, hdef, Option.map_some, Option.some.injEq] at residual
    rw [B.sum_eq_add_deferred _ hdef, ← B.expected_eq terms, ← residual, add_sub_cancel]

/-- **The honest run passes the terminal check** and leaves the deferred member's weighted value
as the residual. -/
theorem honest_terminal (h : B.MemberFacts) {x : In} {d : O.Data} (pre : B.Pre x d)
    {r : Fin B.rounds → F128} {β : B.Member → F128} {value : F128}
    (hv : value = MvPolynomial.eval r (B.combinedPoly x β d)) :
    B.Terminal x r β value (B.honestSent x (B.points x r) d) ∧
      B.residual x r β value (B.honestSent x (B.points x r) d) =
        B.deferred.map fun m => β m * (B.window m).idleScale r * B.memberValue x d r m := by
  have terms := fun m => h.honest_term x d r m pre
  rw [B.eval_combinedPoly] at hv
  cases hdef : B.deferred with
  | none =>
    refine ⟨Or.inr ?_, by simp only [BatchSpec.residual, hdef, Option.map_none]⟩
    rw [hv, B.expected_eq terms]
    simp [hdef]
  | some m₀ =>
    refine ⟨Or.inl (by simp [hdef]), ?_⟩
    simp only [BatchSpec.residual, hdef, Option.map_some, Option.some.injEq]
    rw [hv, B.sum_eq_add_deferred _ hdef, ← B.expected_eq terms, add_sub_cancel_left]

/-- **The Sum-check with a degree schedule is complete**: from a true sum claim, for a polynomial
of degree at most `degree j ≥ 1` in each variable `X_j`, every honest run accepts with a true
evaluation claim and keeps the data. -/
theorem completeAt_sumcheckWithSchedule {n : ℕ} {g : O.Data → MvPolynomial (Fin n) F128}
    {degree : Fin n → ℕ} (pos : ∀ j, 1 ≤ degree j) (deg : ∀ d j, (g d).degreeOf j ≤ degree j)
    {c : SumClaim} {d : O.Data} (sum : c.Holds g d) :
    CompleteAt (sumcheckWithSchedule g degree c) d fun e o => o = d ∧ e.value =
      MvPolynomial.eval e.point (g o) := by
  have full := Hosted.scheduledPerfectlyComplete (O := O) (bound := Finset.univ.sup degree)
    degree g (· = d) pos (fun j => Finset.le_sup (Finset.mem_univ j)) deg
    Hosted.scheduled_codec_recovers
  have lifted := Choreo.PerfectlyComplete.liftContext (L := evalClaimLift O _)
    (relIn' := holdsAt (SumClaim.Holds g) d)
    (relOut' := {z | z.1.2 = d ∧ z.1.1.value = MvPolynomial.eval z.1.1.point (g z.1.2)}) full
    (fun _ _ _ h => by obtain ⟨rfl, sum⟩ := h; exact ⟨rfl, sum.symm⟩) fun _ _ _ _ _ _ out => out
  exact fun obs hobs => lifted (c, d) () ⟨rfl, sum⟩ obs hobs

/-- **The Sum-check with a degree schedule is sound**: from a false sum claim, for a polynomial of
degree at most `degree j ≥ 1` in each variable `X_j`, a run ends with a true evaluation claim only
through a round `j` whose challenge is bad, which has probability at most `degree j / |F|`. -/
theorem soundAt_sumcheckWithSchedule {n : ℕ} {g : O.Data → MvPolynomial (Fin n) F128}
    {degree : Fin n → ℕ} (pos : ∀ j, 1 ≤ degree j) (deg : ∀ d j, (g d).degreeOf j ≤ degree j)
    {c : SumClaim} {d : O.Data} (A : O.Data → Prop) {state : Prop}
    (start : A d ∧ c.value = Hosted.cubeSum (g d) → state) :
    SoundAt (sumcheckWithSchedule g degree c) d state
      (fun e o => A o ∧ e.value = MvPolynomial.eval e.point (g o))
      (Hosted.scheduledRbrError (Finset.univ.sup degree) (Hosted.degreeLeftOf degree) n) :=
  soundAt_liftContext (Checked.of_sound (Hosted.scheduledSound (O := O)
      (bound := Finset.univ.sup degree) degree g A pos
      (fun j => Finset.le_sup (Finset.mem_univ j)) deg Hosted.decodedDegree)
    (a := c.value) start fun _ hp => hp) fun _ _ h => h

/-- **A batch is certified** when its members satisfy `Batch.MemberFacts`. It is perfectly complete.
From false input claims, the coefficients make the combined claim true with probability at most
`1 / |F|`, since a nonzero linear form in independent uniform coefficients vanishes with that
probability; from a false combined claim, a round of degree `deg_j` makes it true with
probability at most `deg_j / |F|`; and from a false final claim, the terminal check and true
output claims cannot both hold. The errors along a run sum to `B.errBound`. -/
theorem stage_cert (h : B.MemberFacts) : B.stage.Cert := by
  refine Stage.Cert.of_inputs (fun x d tr => ?_) (fun x d pre => ?_) (fun x d => ?_) fun path => ?_
  · obtain ⟨β, rounds, sent, rfl⟩ : ∃ β rounds sent, tr = B.transcript β rounds sent :=
      ⟨tr.1, _, _, (congrArg (Sigma.mk tr.1) (Generic.Transcript.append_split _ _ tr.2).symm)⟩
    exact congrArg (fun e => e.2.2) (B.eval_stage x d β rounds sent)
  · refine CompleteAt.challenge fun β => ?_
    have sum : B.combinedClaim x β = Hosted.cubeSum (B.combinedPoly x β d) := by
      rw [B.cubeSum_combinedPoly]
      exact Finset.sum_congr rfl fun m _ => congrArg (β m * ·) (h.claim_of_pre x d pre m)
    refine CompleteAt.bind (completeAt_sumcheckWithSchedule B.degree_pos
      (B.degreeOf_combinedPoly_le h x β) sum.symm) fun e o mid => ?_
    obtain ⟨rfl, value⟩ := mid
    obtain ⟨terminal, residual⟩ := B.honest_terminal h pre value
    refine CompleteAt.send (completeAt_finish_check (decide_eq_true terminal) ⟨rfl, ?_⟩)
    erw [residual]
    exact h.honest_post x o _ β pre
  · refine Checked.draw (fun β => B.combinedClaim x β = Hosted.cubeSum (B.combinedPoly x β d))
      (fun npre => ?_) fun β => ?_
    · have hv : (fun m => B.claim x m) - (fun m => Hosted.cubeSum (B.summand x d m)) ≠ 0 :=
        fun h0 => npre (h.pre_of_claim x d fun m => sub_eq_zero.mp (congrFun h0 m))
      have hProb := CoreDefinitions.prob_dotProduct_independentGenerator_eq_zero _ hv
      simp only [CoreDefinitions.independentGenerator, dotProduct_sub, sub_eq_zero,
        one_div] at hProb
      simp only [B.cubeSum_combinedPoly, BatchSpec.combinedClaim]
      exact hProb.le
    refine Checked.bind_of_accepts (soundAt_sumcheckWithSchedule B.degree_pos
      (B.degreeOf_combinedPoly_le h x β) (fun _ => True) fun hin => hin.2)
      fun tr _ => Checked.message fun sent => soundAt_done fun checks post =>
        ⟨trivial, B.value_of_post h (of_decide_eq_true (checks _ List.mem_cons_self)) post⟩
  · change ∑ c ∈ challengeNodesOn oracleRoles
      (OracleProtocolSpec.challenge (B.Member → F128) B.roundsThenSentSpec) path, B.rbrError c ≤ _
    obtain ⟨β, path⟩ := path
    rw [sum_challengeNodesOn_receiver (h := rfl)]
    refine add_le_add le_rfl ((sum_challengeNodesOn_combineDraw _ _ _ _ path).le.trans ?_)
    rw [Finset.sum_const_zero, add_zero]
    refine (Choreo.sum_challengeNodesOn_repeatDownNodes_le B.rounds OracleProtocolSpec.done _ _
      (fun k => (((Hosted.degreeLeftOf B.degree k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) 0
      (fun k => (Hosted.scheduledCodec B.degreeBound
        (Hosted.degreeLeftOf B.degree k)).sum_challengeNodesOn_roundProtocolSpec_le _)
      (fun tail => by rcases tail with ⟨⟩; simp) _).trans ?_
    rw [add_zero]
    refine le_of_eq (Fintype.sum_equiv Fin.revPerm _ _ fun k => ?_)
    simp only [Hosted.degreeLeftOf, k.isLt, dite_true, Fin.revPerm_apply, Fin.rev]
    congr 5
    omega

end Batch

end BinaryJoltQed.Piop.Stages
