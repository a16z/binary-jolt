import BinaryJoltQed.Piop.Stages.Batch

/-!
# Two stages in sequence

Most blocks of the protocol run two stages, the second on the output claims of the first: a
draw of challenges and then a batch of Sum-checks, or two batches. `Stage.seq s₁ s₂ input` is
that block as a stage. The second stage reads `input y` of the output claims `y` of the first,
which is `y` itself or a record that reads the same claims under other names. That the claims
under the new names are true exactly when the old ones are is the premise `link` of
`Stage.Cert.seq`: it holds by definition in `memory.value`, and is a lemma about multilinear
polynomials in `Examples/EvalThenEval.lean`.

```
protocol
  input x
  run y ← fun _ => s₁.script x
  run z, oracles o ← fun _ => s₂.script (input y)
  output z, oracles o
```

A stage file writes its own block in this form and proves that it is `(Stage.seq s₁ s₂
input).script` by `rfl`; its checks theorem then follows from `Stage.eval_seq` (or, for a draw
followed by a batch, `eval_drawThenBatch`), and its certificate is `Stage.Cert.seq`.

## Main definitions

* `Stage.seq`: two stages in sequence, as a stage.
* `Stage.seqTranscript`: its transcript, from the transcripts of the two stages.

## Main statements

* `Stage.eval_seq`: the verifier's checks are those of the first stage and then of the second,
  and its output claims are the second stage's.
* `Stage.Cert.seq`: the sequence of two certified stages is certified when the first stage's
  output claims hold exactly when the second stage's input claims do.
* `BatchSpec.expected_of_full`: with every window full and no deferred member, the expected
  final value is `∑_m β_m t_m`.
* `eval_drawThenBatch`: the verifier's checks of a draw followed by a batch.

## Implementation notes

`Stage.Cert.seq` asks for the link of the two stages in both directions. Completeness needs
`s₁.Post y d → s₂.Pre (input y) d`. Soundness needs the converse: from false input claims of the
block, the first stage ends with false output claims except through a bad challenge, and those
must give false input claims of the second stage. With the forward direction alone the sequence
need not be sound: if `s₁` passes its input claims `P` on and `s₂` has the input claims `True`
and output claims `True`, the block ends with true output claims from false `P`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable {O : OracleBundle} {In Mid Mid' Out : Type}

/-- **Two stages in sequence**: the stage `s₁` runs on the input claims `x`, and `s₂` on
`input y` of its output claims `y`. The input claims are those of `s₁`, the output claims those
of `s₂`. Each challenge is charged by the stage that draws it, so the total error is
`s₁.errBound + s₂.errBound`. -/
def Stage.seq (s₁ : Stage O In Mid) (s₂ : Stage O Mid' Out) (input : Mid → Mid') :
    Stage O In Out where
  spec := s₁.spec.append fun _ => s₂.specThenOutput
  script :=
    protocol
      input x
      run y ← fun _ => s₁.script x
      run z, oracles o ← fun _ => s₂.script (input y)
      output z, oracles o
  Pre := s₁.Pre
  Post := s₂.Post
  err := s₁.errThen s₂.errThenOutput
  errBound := s₁.errBound + s₂.errBound

/-- **The transcript of two stages in sequence**: the first stage's transcript `tr₁`, then the
second's `tr₂`. -/
def Stage.seqTranscript (s₁ : Stage O In Mid) (s₂ : Stage O Mid' Out) {input : Mid → Mid'}
    (tr₁ : OracleTranscript s₁.spec) (tr₂ : OracleTranscript s₂.spec) :
    OracleTranscript (s₁.seq s₂ input).spec :=
  Generic.Transcript.append _ (fun _ => _) tr₁ (Generic.Transcript.append _ (fun _ => _) tr₂ ⟨⟩)

/-- **The verifier's checks of two stages in sequence**: on the transcript `tr₁` of the first
stage and `tr₂` of the second, the checks of the first stage and then those of the second, run
on the first stage's output claims; the output claims and the committed data are the second
stage's. -/
theorem Stage.eval_seq (s₁ : Stage O In Mid) (s₂ : Stage O Mid' Out) (input : Mid → Mid')
    (x : In) (d : O.Data) (tr₁ : OracleTranscript s₁.spec) (tr₂ : OracleTranscript s₂.spec) :
    ((s₁.seq s₂ input).script x).eval d (s₁.seqTranscript s₂ tr₁ tr₂) =
      let first := (s₁.script x).eval d tr₁
      let second := (s₂.script (input first.2.1)).eval first.2.2 tr₂
      (first.1 ++ second.1, second.2.1, second.2.2) := by
  change (((s₁.script x).bind fun y => (s₂.script (input y)).bind fun z => outputLine z).eval d
    (s₁.seqTranscript s₂ tr₁ tr₂)) = _
  erw [Choreo.eval_bind]
  dsimp only
  erw [Choreo.eval_bind]
  exact Prod.ext (congrArg (_ ++ ·) (List.append_nil _)) rfl

/-- **Two certified stages in sequence are certified** when the output claims of the first hold
exactly when the input claims that the second reads from them do. From true input claims every
honest run of the first stage ends with true output claims, so the second starts from true input
claims. From false input claims, the first stage ends with true output claims only through a bad
challenge, and otherwise the second stage starts from false input claims and ends with true
output claims only through a bad challenge of its own. -/
theorem Stage.Cert.seq {s₁ : Stage O In Mid} {s₂ : Stage O Mid' Out} {input : Mid → Mid'}
    (c₁ : s₁.Cert) (c₂ : s₂.Cert) (link : ∀ y d, s₁.Post y d ↔ s₂.Pre (input y) d) :
    (s₁.seq s₂ input).Cert := by
  refine Stage.Cert.of_inputs ?_ ?_ ?_ ?_
  · exact fun x d => eval_bind_keeps (c₁.keeps x d) fun _ =>
      eval_bind_keeps (c₂.keeps _ d) fun _ _ => rfl
  · intro x d pre
    refine c₁.bindComplete pre fun y post => ?_
    exact CompleteAt.bind (c₂.completeAt ((link y d).mp post)) fun _ _ reduced =>
      completeAt_output reduced
  · intro x d
    refine c₁.bindScope (frame := True) (fun h => h.1) fun y => ?_
    exact (Checked.bind_of_accepts (c₂.soundAt (input y) d) fun _ _ => soundAt_output id).weaken
      (fun h => ⟨(link y d).mpr h, trivial⟩) fun _ _ h => h
  · exact c₁.sum_errThen_le c₂.sum_errThenOutput_le

/-! ## A draw followed by a batch -/

/-- **The expected final value of a batch with full windows and no deferred member** is the plain
weighted sum `∑_m β_m t_m`: every idle factor is `1`. -/
theorem BatchSpec.expected_of_full {In Out : Type} (B : BatchSpec In Out)
    (full : ∀ m, B.window m = MemberWindow.full) (no_defer : B.deferred = none) (x : In)
    (r : Fin B.rounds → F128) (β : B.Member → F128) (sent : B.SentOut) :
    B.expected x r β sent = ∑ m, β m * B.term x (B.points x r) sent m := by
  refine Finset.sum_congr rfl fun m _ => ?_
  have idle : (B.window m).idleScale r = 1 := by
    rw [full m]
    exact Finset.prod_eq_one fun j hj => absurd rfl ((MemberWindow.full.mem_idle).mp hj j)
  simp only [no_defer, reduceCtorEq, ite_false, idle, mul_one]

/-- **The verifier's checks of a draw followed by a batch**, in transcript order. The verifier
draws `c` (`drawStage`), and the batch `B` runs on `y = input ⟨x, c⟩`: it draws the coefficients
`β`, makes the round checks of the decoded rounds from the combined claim `∑_m β_m v_m`, which
give the batch point `r` and the final value `v'`, reads the sent values, and makes the terminal
check. It outputs the batch's output claims at the points of `r` and keeps the committed data. -/
theorem eval_drawThenBatch {In' : Type} {C : Type} [SampleableType C] {Pre : In → O.Data → Prop}
    {Post : WithValue In C → O.Data → Prop} {ε : ℝ≥0∞} (B : Batch O In' Out)
    (input : WithValue In C → In') (x : In) (d : O.Data) (c : C) (β : B.Member → F128)
    (rounds : OracleTranscript B.roundsSpec) (sent : B.SentOut) :
    (((drawStage C Pre Post ε).seq B.stage input).script x).eval d
        ((drawStage C Pre Post ε).seqTranscript B.stage ⟨c, ⟨⟩⟩ (B.transcript β rounds sent)) =
      let y := input ⟨x, c⟩
      let claim := B.combinedClaim y β
      let tr := B.decode claim rounds
      let r := B.point tr
      let v' := B.finalValue claim tr
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.Terminal y r β v' sent)⟩],
        B.makeOutput y (B.points y r) β sent (B.residual y r β v' sent), d) := by
  erw [Stage.eval_seq]
  erw [show ((drawStage C Pre Post ε).script x).eval d ⟨c, ⟨⟩⟩ = ([], ⟨x, c⟩, d) from rfl]
  dsimp only
  erw [Batch.eval_stage]
  exact Prod.ext (List.nil_append _) rfl

end BinaryJoltQed.Piop.Stages
