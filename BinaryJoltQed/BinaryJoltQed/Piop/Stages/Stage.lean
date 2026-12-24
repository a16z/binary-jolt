import BinaryJoltQed.Piop.Stages.Carry

/-!
# Stages of claims and their certificates

A polynomial IOP in Binary Jolt is a sequence of stages over the committed trace data. Each stage
takes input claims about the committed data, exchanges messages and challenges with the prover,
and leaves output claims about the same data. A stage is complete when an honest run from true
input claims accepts and leaves true output claims. It is sound when a run from false input claims
reaches an accepting transcript with true output claims only through a bad challenge, with the
probability of each bad challenge bounded by an error.

A `Stage` bundles an ArkLib oracle script from a record of input claims to a record of output
claims with what the claims say about the committed data and with the error of each challenge.
Its certificate (`Stage.Cert`) states completeness and soundness in ArkLib's terms. A protocol
is a `protocol` block of `run` lines over stages, each lifted with `Choreo.liftContext` so that
the claims it does not read pass through it:

```
protocol
  input c
  run stage₁.script.liftContext lift₁
  run stage₂.script.liftContext lift₂
```

Its certificate comes from `Stage.Cert.carry` for each lift and `Stage.Cert.bind` along the
block, which unfolds to `Choreo.bind` by `rfl`.

## Main definitions

* `Stage`: a stage over the committed data, from input claims to output claims.
* `Stage.Cert`: its certificate: it keeps the data, it is perfectly complete, it is
  round-by-round sound, and its errors along a run sum to at most its error bound.
* `Stage.bind`: one stage followed by another.
* `Stage.carry`: a stage run inside a larger record of claims, which carries the rest.

## Main statements

* `Stage.Cert.bind`: the certificate of a sequence, with the error bounds added.
* `Stage.Cert.carry`: the certificate of a stage that carries claims.
* `eval_liftContext_bind`: the verifier of two lifted stages in sequence runs the first stage's
  verifier on its claims, then the second's on the claims the first leaves.
* `Stage.Cert.checked`: the certificate as a soundness tree at each input, the form the
  theorems about the whole verifier consume.

## Implementation notes

Every stage here keeps the committed data: claim reductions read the trace commitment and commit
nothing. This is what lets a lift carry a claim about the data through a stage. Completeness is
stated at each committed table `d` (`holdsAt`), so that ArkLib's `PerfectlyComplete.liftContext`
and `PerfectlyComplete.bind` apply without a premise about the data. ArkLib's soundness of a lift
asks a condition that fails for carried claims; `Stages.rbrSoundness_liftContext_carry` replaces
it.

## References

* `sections/04_piop.tex` (`figures/piop_stages`): the stages of the PIOP and the claims each
  one hands to the next.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Router.Slots (Checked)
open scoped ENNReal

/-- **A stage** over the committed data `O`, from input claims of type `In` to output claims of
type `Out`. The verifier and the honest prover run `script`; `Pre` and `Post` say when the input
and the output claims are true of the committed data; the verifier charges the error `err c` at
each challenge `c`, and the errors along any run sum to at most `errBound`. -/
structure Stage (O : OracleBundle) (In Out : Type) where
  /-- The messages and challenges of the stage, in order. -/
  spec : OracleProtocolSpec
  /-- Every challenge is drawn uniformly from its type. -/
  [uniform : Choreo.HasUniformChallenges spec]
  /-- The verifier and the honest prover. -/
  script : Choreo.OracleScript In O Out O spec Unit Unit
  /-- The input claims are true of the committed data. -/
  Pre : In → O.Data → Prop
  /-- The output claims are true of the committed data. -/
  Post : Out → O.Data → Prop
  /-- The probability that a challenge turns a false claim into a true one. -/
  err : ChallengeNode oracleRoles spec → ℝ≥0∞
  /-- A bound on the total error along any run. -/
  errBound : ℝ≥0∞

attribute [instance] Stage.uniform

variable {O : OracleBundle} {In Mid Out X Y : Type}

/-- The claims `C` true of the committed table `d`, as a relation of ArkLib's completeness: the
statements `x` at the data `d` with `C x d`, with the empty prover state. -/
def holdsAt (C : In → O.Data → Prop) (d : O.Data) : Set ((In × O.Data) × Unit) :=
  {z | z.1.2 = d ∧ C z.1.1 d}

/-- **The certificate of a stage.** Every run keeps the committed data. From input claims true of
a table `d`, every honest run accepts with output claims true of `d`. The verifier is
round-by-round sound from `Pre` to `Post` with the error `err`: from false input claims, a run
ends with true output claims only if some challenge `c` turns the claims true, which has
probability at most `err c`. Along every run the errors sum to at most `errBound`. -/
structure Stage.Cert (s : Stage O In Out) : Prop where
  /-- Every run hands on the committed data unchanged. -/
  keeps : ∀ x d tr, ((s.script x).eval d tr).2.2 = d
  /-- Perfect completeness at each committed table. -/
  complete : ∀ d, Choreo.PerfectlyComplete s.script (holdsAt s.Pre d) (holdsAt s.Post d)
  /-- Round-by-round soundness with uniform challenges. -/
  sound : (Choreo.oracleVerifier s.script).rbrSoundness {z | s.Pre z.1 z.2}
    {z | s.Post z.1 z.2} s.err
  /-- The errors along every run. -/
  bound : ∀ path, ∑ c ∈ challengeNodesOn oracleRoles s.spec path, s.err c ≤ s.errBound

/-- **One stage followed by another.** The output claims of `s₁` are the input claims of `s₂`.
The errors are those of the stage that owns each challenge, and the error bounds add. -/
def Stage.bind (s₁ : Stage O In Mid) (s₂ : Stage O Mid Out) : Stage O In Out where
  spec := s₁.spec.append fun _ => s₂.spec
  script x := (s₁.script x).bind s₂.script
  Pre := s₁.Pre
  Post := s₂.Post
  err := combineDraw (m := fun _ => ℝ≥0∞) oracleRoles s₁.spec (fun _ => s₂.spec) s₁.err
    fun _ => s₂.err
  errBound := s₁.errBound + s₂.errBound

/-- **The certificate of a sequence.** If `s₁` and `s₂` are certified and the output claims of
`s₁` mean what the input claims of `s₂` mean, then `s₁` followed by `s₂` is certified with error
bound `s₁.errBound + s₂.errBound`. -/
theorem Stage.Cert.bind {s₁ : Stage O In Mid} {s₂ : Stage O Mid Out} (c₁ : s₁.Cert)
    (c₂ : s₂.Cert) (same : s₁.Post = s₂.Pre) : (s₁.bind s₂).Cert where
  keeps x d tr := by
    obtain ⟨tr₁, tr₂, rfl⟩ : ∃ tr₁ tr₂, tr = Generic.Transcript.append s₁.spec
        (fun _ => s₂.spec) tr₁ tr₂ :=
      ⟨_, _, (Generic.Transcript.append_split _ _ tr).symm⟩
    change (((s₁.script x).bind s₂.script).eval d _).2.2 = d
    rw [Choreo.eval_bind]
    exact (c₂.keeps _ _ tr₂).trans (c₁.keeps x d tr₁)
  complete d := by
    have second := c₂.complete d
    rw [← same] at second
    exact Choreo.PerfectlyComplete.bind (c₁.complete d) second
  sound := by
    have second := c₂.sound
    rw [← same] at second
    have both := Choreo.rbrSoundnessUsing_bind s₁.script s₂.script c₁.sound second
    have draw : Choreo.uniformDraw (s₁.bind s₂).spec = combineDraw oracleRoles s₁.spec
        (fun _ => s₂.spec) (Choreo.uniformDraw s₁.spec) fun _ => Choreo.uniformDraw s₂.spec :=
      Choreo.uniformDraw_append s₁.spec fun _ => s₂.spec
    rw [Choreo.rbrSoundness_iff_uniformDraw, draw]
    exact both
  bound path := (sum_challengeNodesOn_combineDraw _ _ _ _ path).le.trans
    (add_le_add (c₁.bound _) (c₂.bound _))

/-- **A stage that carries claims.** The stage `s` runs on the part `L.proj x` of a larger record
`x` of claims, and `L.lift x` puts its output back into the record. The record's input and output
claims mean `Pre'` and `Post'`. The protocol, the errors and the bound are those of `s`. -/
def Stage.carry (s : Stage O In Out) (L : Choreo.ContextLift X In Y Out O O Unit Unit Unit Unit)
    (Pre' : X → O.Data → Prop) (Post' : Y → O.Data → Prop) : Stage O X Y where
  spec := s.spec
  script := s.script.liftContext L
  Pre := Pre'
  Post := Post'
  err := s.err
  errBound := s.errBound

/-- **The certificate of a stage that carries claims.** Let the lift `L` read the committed data
unchanged and carry the claims `carried`: the record's input claims are the stage's input claims
and `carried`, and the record's output claims are the stage's output claims and `carried`. Then
the stage inside the record is certified with the same error bound. -/
theorem Stage.Cert.carry {s : Stage O In Out} (c : s.Cert)
    {L : Choreo.ContextLift X In Y Out O O Unit Unit Unit Unit} {Pre' : X → O.Data → Prop}
    {Post' : Y → O.Data → Prop} (carried : X → O.Data → Prop)
    (data : ∀ x d, (L.oracles x).f d = d)
    (pre : ∀ x d, Pre' x d ↔ s.Pre (L.proj x) d ∧ carried x d)
    (post : ∀ x y d, Post' (L.lift x y) d ↔ s.Post y d ∧ carried x d) :
    (s.carry L Pre' Post').Cert where
  keeps x d tr :=
    (congrArg (fun r => r.2.2) (Choreo.eval_liftContext s.script L x d tr)).trans
      ((c.keeps _ _ tr).trans (data x d))
  complete d := Choreo.PerfectlyComplete.liftContext (c.complete d)
    (fun x e _ h => ⟨(data x e).trans h.1, ((pre x d).1 h.2).1⟩)
    fun x _ _ o _ h out => ⟨out.1, (post x o.1 d).2 ⟨out.2, ((pre x d).1 h.2).2⟩⟩
  sound := rbrSoundness_liftContext_carry carried c.sound c.keeps data
    (fun x d h held => (pre x d).2 ⟨h, held⟩) fun x y d h => (post x y d).1 h
  bound := c.bound

/-- **The certificate as a soundness tree.** At every input `x` and committed table `d`, a run
from false input claims reaches an accepting transcript with true output claims only through a
bad challenge. This is the form (`Router.Slots.Checked`) that the theorems about the whole
verifier consume. -/
theorem Stage.Cert.checked {s : Stage O In Out} (c : s.Cert) (x : In) (d : O.Data) :
    Checked (s.script x) d (s.Pre x d) s.Post s.err :=
  Checked.of_sound c.sound id fun _ h => h

/-- **The verifier of two lifted stages in sequence.** On the transcript `tr₁` of the first
stage followed by the transcript `tr₂` of the second, the verifier runs the first stage on the
claims `L₁` gives it, puts its output claims back into the record, then runs the second stage on
the claims `L₂` gives it. -/
theorem eval_liftContext_bind {A B C D Z : Type} {spec₁ spec₂ : OracleProtocolSpec}
    (s₁ : Choreo.OracleScript A O B O spec₁ Unit Unit)
    (L₁ : Choreo.ContextLift X A Y B O O Unit Unit Unit Unit)
    (s₂ : Choreo.OracleScript C O D O spec₂ Unit Unit)
    (L₂ : Choreo.ContextLift Y C Z D O O Unit Unit Unit Unit) (x : X) (d : O.Data)
    (tr₁ : OracleTranscript spec₁) (tr₂ : OracleTranscript spec₂) :
    ((s₁.liftContext L₁ x).bind (s₂.liftContext L₂)).eval d
        (Generic.Transcript.append _ (fun _ => _) tr₁ tr₂) =
      let first := (s₁ (L₁.proj x)).eval ((L₁.oracles x).f d) tr₁
      let y := L₁.lift x first.2.1
      let second := (s₂ (L₂.proj y)).eval ((L₂.oracles y).f first.2.2) tr₂
      (first.1 ++ second.1, L₂.lift y second.2.1, second.2.2) := by
  erw [Choreo.eval_bind, Choreo.eval_liftContext]
  dsimp only
  erw [Choreo.eval_liftContext]

end BinaryJoltQed.Piop.Stages
