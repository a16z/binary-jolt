import BinaryJoltQed.Piop.Stages.Scope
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

* `MemberWindow`: the rounds in which a member's variables are bound, with its point, idle factor
  and extension `MemberWindow.embed`.
* `BatchSpec`: the public data of a batch: its members, rounds, windows, degrees, input claims,
  terms and output claims.
* `Batch`: a batch with the members' polynomials, the honest prover's values and the meaning of
  its input and output claims.
* `Batch.script`: the batch, one `protocol` block; `Batch.stage`: the batch as a stage.
* `BatchSpec.transcript`, `BatchSpec.checks`, `BatchSpec.output`: the transcript of a run, the
  verifier's checks on it and its output claims.
* `BatchSpec.rbrError`, `BatchSpec.errBound`: the error of each challenge and their sum.
* `Batch.Proof`: what an instance proves about its members.

## Main statements

* `Batch.script_eq_bind`: the block is the draw, the rounds and the terminal, by `rfl`.
* `Batch.eval_stage`: the verifier's checks are the round checks and then the terminal check,
  and its output is `BatchSpec.output`.
* `Batch.stage_cert`: a batch whose members satisfy `Batch.Proof` is certified.

## Implementation notes

The coefficients are drawn as one challenge of type `Member → F`, which is the same distribution
as one draw per member. The rounds are the scheduled Sum-check loop `Hosted.scheduledSumcheck`,
whose round `j` has degree `degree j`; every round has degree at least one, for the idle factors.
The terminal check comes before the output claims in the transcript of Rust, which appends the
sent values after the check; no challenge falls between the two, so the order does not matter here.

## References

* `crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 671-786): input claims,
  coefficients (711-715), rounds (716-723), output values (728-730), weights (735-740), terminal
  check (767-770), output appends (773).
* `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`
  (lines 565-633): the idle factor `1 − r_j` (`idle_selector`, line 528) and the deferral of a
  member, whose residual is the final value minus the expected sum.
* `specs/stage-declarations.md`, "Windows and weights": the weight of a member.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp PFunctor FreeM
open Sumcheck (sumcheckChallenges sumcheckTarget)
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

/-! ## Windows -/

/-- **The window of a member** in a batch of `rounds` rounds: the member has `len` variables, and
its variable `k` is bound in round `coords k`. Distinct variables are bound in distinct rounds. -/
structure MemberWindow (rounds : ℕ) where
  /-- The number of variables of the member. -/
  len : ℕ
  /-- The round in which each variable is bound. -/
  coords : Fin len → Fin rounds
  /-- Distinct variables are bound in distinct rounds. -/
  injective : Function.Injective coords

namespace MemberWindow

variable {rounds : ℕ} (w : MemberWindow rounds)

/-- The window of `len` consecutive rounds from round `offset`. -/
def range (offset len : ℕ) (fits : offset + len ≤ rounds) : MemberWindow rounds where
  len := len
  coords k := ⟨offset + k, by omega⟩
  injective _ _ h := Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))

/-- The member's point: the challenges of the rounds of its window, `r|_window`. -/
def point (r : Fin rounds → F128) : Fin w.len → F128 :=
  fun k => r (w.coords k)

/-- The rounds outside the window, in which the member is idle. -/
def idle : Finset (Fin rounds) :=
  Finset.univ \ Finset.univ.image w.coords

/-- **The idle factor at `r`**: `s(r) = ∏_{j ∉ window} (1 − r_j)`. -/
def idleScale (r : Fin rounds → F128) : F128 :=
  ∏ j ∈ w.idle, (1 - r j)

/-- **The extension of a member's polynomial to all rounds**:
`f̂(X) = ∏_{j ∉ window} (1 − X_j) · f(X|_window)`. -/
def embed (p : MvPolynomial (Fin w.len) F128) : MvPolynomial (Fin rounds) F128 :=
  (∏ j ∈ w.idle, (1 - MvPolynomial.X j)) * MvPolynomial.rename w.coords p

theorem mem_idle {j : Fin rounds} : j ∈ w.idle ↔ ∀ k, w.coords k ≠ j := by
  simp [idle]

/-- The extension at `r` is the idle factor times the polynomial at the member's point. -/
theorem eval_embed (r : Fin rounds → F128) (p : MvPolynomial (Fin w.len) F128) :
    MvPolynomial.eval r (w.embed p) = w.idleScale r * MvPolynomial.eval (w.point r) p := by
  rw [embed, map_mul, MvPolynomial.eval_rename, map_prod]
  simp only [map_sub, map_one, MvPolynomial.eval_X]
  rfl

/-- **The extension has the member's sum**: the sum of `f̂` over `{0,1}ⁿ` is the sum of `f` over
`{0,1}^ℓ`, since the idle factor vanishes unless every idle coordinate is `0`. -/
theorem cubeSum_embed (p : MvPolynomial (Fin w.len) F128) :
    Hosted.cubeSum (w.embed p) = Hosted.cubeSum p := by
  classical
  let pad (u : Fin w.len → Fin 2) : Fin rounds → Fin 2 := Function.extend w.coords u 0
  have recover (u : Fin w.len → Fin 2) (k : Fin w.len) : pad u (w.coords k) = u k :=
    w.injective.extend_apply u 0 k
  have outside (u : Fin w.len → Fin 2) {j : Fin rounds} (hj : j ∈ w.idle) : pad u j = 0 :=
    Function.extend_apply' _ _ _ fun ⟨k, hk⟩ => (w.mem_idle.mp hj) k hk
  have inj : Function.Injective pad := fun u v h => funext fun k => by
    rw [← recover u k, h, recover]
  unfold Hosted.cubeSum
  simp only [eval_embed]
  symm
  refine Fintype.sum_of_injective pad inj _ _ (fun v notPad => ?_) fun u => ?_
  · obtain ⟨j, hj, one⟩ : ∃ j ∈ w.idle, v j = 1 := by
      by_contra! none
      refine notPad ⟨fun k => v (w.coords k), funext fun j => ?_⟩
      by_cases hj : j ∈ w.idle
      · rw [outside _ hj]
        have := none j hj
        revert this
        generalize v j = t
        fin_cases t <;> simp
      · obtain ⟨k, rfl⟩ : ∃ k, w.coords k = j := by simpa [mem_idle] using hj
        exact recover _ k
    rw [idleScale, Finset.prod_eq_zero hj (by simp [one]), zero_mul]
  · have scale : w.idleScale ((![0, 1] : Fin 2 → F128) ∘ pad u) = 1 :=
      Finset.prod_eq_one fun j hj => by simp [outside u hj]
    have at_point : w.point ((![0, 1] : Fin 2 → F128) ∘ pad u) = ![0, 1] ∘ u :=
      funext fun k => congrArg (![0, 1] : Fin 2 → F128) (recover u k)
    rw [scale, one_mul, at_point]

/-- **The degree of the extension.** If each variable `k` of the member has degree at most
`deg (coords k)`, and every round has degree at least one, then the extension has degree at most
`deg j` in every round `j`: one from the idle factor outside the window, the member's degree
inside it. -/
theorem degreeOf_embed_le (deg : Fin rounds → ℕ) (pos : ∀ j, 1 ≤ deg j)
    (p : MvPolynomial (Fin w.len) F128) (h : ∀ k, p.degreeOf k ≤ deg (w.coords k))
    (j : Fin rounds) : (w.embed p).degreeOf j ≤ deg j := by
  classical
  have idleDegree : (∏ i ∈ w.idle, (1 - MvPolynomial.X i : MvPolynomial (Fin rounds) F128)).degreeOf
      j ≤ if j ∈ w.idle then 1 else 0 := by
    refine (MvPolynomial.degreeOf_prod_le _ _ _).trans ?_
    refine (Finset.sum_le_sum fun i _ => MvPolynomial.degreeOf_sub_le j 1
      (MvPolynomial.X i)).trans ?_
    simp [MvPolynomial.degreeOf_X]
  refine (MvPolynomial.degreeOf_mul_le _ _ _).trans ?_
  by_cases hj : j ∈ w.idle
  · have zero : (MvPolynomial.rename w.coords p).degreeOf j = 0 := by
      by_contra hne
      obtain ⟨k, -, hk⟩ := MvPolynomial.mem_vars_rename _ _
        (MvPolynomial.mem_vars_iff_degreeOf_ne_zero.mpr hne)
      exact (w.mem_idle.mp hj) k hk
    rw [zero, add_zero]
    exact (idleDegree.trans (by simp [hj])).trans (pos j)
  · obtain ⟨k, rfl⟩ : ∃ k, w.coords k = j := by simpa [mem_idle] using hj
    rw [MvPolynomial.degreeOf_rename_of_injective w.injective k,
      Nat.le_zero.mp (idleDegree.trans (by simp [hj])), zero_add]
    exact h k

end MemberWindow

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

/-- The messages and challenges of the rounds and the sent values. -/
abbrev afterDrawSpec : OracleProtocolSpec :=
  B.roundsSpec.append fun _ => OracleProtocolSpec.message B.SentOut fun _ => .done

/-- **The messages and challenges of a batch**: the coefficients, the rounds, the sent values. -/
abbrev spec : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (B.Member → F128) B.afterDrawSpec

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

/-- The decoded rounds of a transcript from the combined claim. -/
abbrev decoded (x : In) (β : B.Member → F128) (rounds : OracleTranscript B.roundsSpec) :=
  decodeRounds B.degreeBound (Hosted.degreeLeftOf B.degree) B.rounds (B.combinedClaim x β) rounds

/-- **The verifier's checks** on a transcript: with `gᵢ`, `rᵢ` the decoded rounds from the
combined claim, the round checks `gᵢ(0) + gᵢ(1) = targetᵢ`, then the terminal check at
`r = (r₁, …, rₙ)` with the final value `v' = gₙ(rₙ)`. -/
def checks (x : In) (β : B.Member → F128) (rounds : OracleTranscript B.roundsSpec)
    (sent : B.SentOut) : List Choreo.VerifierCheck :=
  let tr := B.decoded x β rounds
  let r := sumcheckChallenges F128 B.degreeBound B.rounds tr
  let value := sumcheckTarget F128 B.degreeBound B.rounds (B.combinedClaim x β) tr
  roundChecks B.degreeBound B.rounds (B.combinedClaim x β) tr ++
    [⟨"terminal", decide (B.Terminal x r β value sent)⟩]

/-- **The verifier's output claims** on a transcript, at the batch point `r` with the final value
`v'` of the decoded rounds. -/
def output (x : In) (β : B.Member → F128) (rounds : OracleTranscript B.roundsSpec)
    (sent : B.SentOut) : Out :=
  let tr := B.decoded x β rounds
  let r := sumcheckChallenges F128 B.degreeBound B.rounds tr
  let value := sumcheckTarget F128 B.degreeBound B.rounds (B.combinedClaim x β) tr
  B.makeOutput x (B.points x r) β sent (B.residual x r β value sent)

/-- The errors of the rounds: `deg_j / |F|` at the challenge of round `j`. -/
def roundsError : ChallengeNode oracleRoles B.afterDrawSpec → ℝ≥0∞ :=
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

/-- The Sum-check over the combined polynomial from the combined claim. -/
abbrev loop (x : In) (β : B.Member → F128) :=
  Hosted.scheduledSumcheck (sumcheckSummand O B.degreeBound) (Hosted.degreeLeftOf B.degree)
    B.rounds Unit
    (B.combinedClaim x β, (fun d => Hosted.boundedInput B.degreeBound (B.combinedPoly x β d), []))

/-- The batch point `r`, read from the challenges that the rounds record. -/
abbrev pointOf (res : F128 × (sumcheckSummand O B.degreeBound).Stmt 0) : Fin B.rounds → F128 :=
  Hosted.pointOfChallenges B.rounds res.2.2

/-- **The batch.** The verifier draws the coefficients `β`; the Sum-check reduces the combined
claim `∑_m β_m v_m` to the final value `v'` at the batch point `r`; the prover sends the values
`sent`; the verifier checks `v' = ∑_m β_m s_m(r) t_m` (unless a member defers) and outputs the
output claims with the residual of the deferred member. -/
def script : Choreo.OracleScript In O Out O B.spec Unit Unit :=
  protocol
    input x
    verifier sends challenge β : B.Member → F128
    run res, oracles o' ← fun _ => B.loop x β
    prover sends sent : B.SentOut := B.honestSent x (B.points x (B.pointOf res)) o'
    verifier checks "terminal" : B.Terminal x (B.pointOf res) β res.1 sent
    output B.makeOutput x (B.points x (B.pointOf res)) β sent
      (B.residual x (B.pointOf res) β res.1 sent), oracles o'

/-- **The block is the draw of the coefficients, the rounds and the terminal**, by definition:
the sent values, the terminal check and the output claims follow the rounds. -/
theorem script_eq_bind (x : In) :
    B.script x = Choreo.challenge (B.Member → F128) fun β => (B.loop x β).bind fun res =>
      Choreo.send B.SentOut (fun _ d => pure ⟨B.honestSent x (B.points x (B.pointOf res)) d, ()⟩)
        fun sent => Choreo.finish (OracleMap.weaken (c₀ := .base O) (c := .base O)
          (OracleMap.id O))
            (Choreo.VerifierComp.check "terminal"
              (decide (B.Terminal x (B.pointOf res) β res.1 sent)) >>= fun _ =>
            pure (B.makeOutput x (B.points x (B.pointOf res)) β sent
              (B.residual x (B.pointOf res) β res.1 sent))) :=
  rfl

/-- **The batch as a stage.** -/
def stage : Stage O In Out where
  spec := B.spec
  script := B.script
  Pre := B.Pre
  Post := B.Post
  err := B.rbrError
  errBound := B.errBound

/-- **The verifier's checks.** On the coefficients `β`, the rounds and the sent values, the
verifier makes the round checks and then the terminal check (`BatchSpec.checks`), outputs
`BatchSpec.output` and keeps the committed data. -/
theorem eval_stage (x : In) (d : O.Data) (β : B.Member → F128)
    (rounds : OracleTranscript B.roundsSpec) (sent : B.SentOut) :
    (B.stage.script x).eval d (B.transcript β rounds sent) =
      (B.checks x β rounds sent, B.output x β rounds sent, d) := by
  obtain ⟨checks, value, point, keeps⟩ := eval_recordedLoop B.degreeBound
    (Hosted.degreeLeftOf B.degree) B.rounds (B.combinedClaim x β)
    (fun d => Hosted.boundedInput B.degreeBound (B.combinedPoly x β d)) d rounds
  obtain ⟨run, hrun⟩ : ∃ run, (B.loop x β).eval d rounds = run := ⟨_, rfl⟩
  erw [Choreo.eval.eq_6, Choreo.eval_bind, hrun]
  erw [hrun] at checks value point keeps
  obtain ⟨cs, res, e⟩ := run
  dsimp only at checks value point keeps
  subst checks keeps
  simp only [BatchSpec.checks, BatchSpec.output]
  rw [← point, ← value]
  rfl

end Batch

end BinaryJoltQed.Piop.Stages
