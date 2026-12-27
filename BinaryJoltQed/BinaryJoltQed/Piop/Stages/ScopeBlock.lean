import BinaryJoltQed.Piop.Stages.Scope

/-!
# The data and the checks along a block of stages

A `protocol` block of `n` stages has three facts besides soundness and completeness: it keeps the
committed data, its errors along every path add up, and the verifier's checks are those of the
stages in order. This file gives the two steps that make the first and the last of these one line
per `run` line, so that the proof of a long block grows linearly with the number of lines and
never unfolds a stage.

* `Stage.Cert.keeps_bind`: a `run` line keeps the data when the rest of the block does. A block
  of `n` stages keeps the data by `n` nested steps, the last one at the `output` line (`rfl`).
* `eval_stage_bind_output`: the last `run` line and the `output` line evaluate to the checks and
  the output of the last stage, with no empty list of checks after them. With the step of the
  other `run` lines (`eval_stage_bind`), the checks of a block are `l₁ ++ (l₂ ++ (… ++ lₙ))`, the
  form in which the block's `eval_` theorem states them.

The errors add up by `Stage.Cert.sum_errThen_le`, one step per `run` line, and
`Stage.Cert.sum_errThenOutput_le` at the last.

## Main statements

* `Stage.Cert.keeps_bind`: a `run` line followed by a rest that keeps the data keeps it.
* `eval_stage_bind_output`: the checks and the output of the last `run` line and the `output`
  line.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp

variable {O : OracleBundle} {In Out B : Type} {q : OracleProtocolSpec}

/-- **A `run` line keeps the committed data when the rest of the block does.** A certified stage
keeps the data on every transcript (`Stage.Cert.keeps`), so the rest `k` runs on the data `d`
the block was given. -/
theorem Stage.Cert.keeps_bind {s : Stage O In Out} (cs : s.Cert) {x : In} {d : O.Data}
    {k : Out → Choreo .oracle (.base O) O Unit Unit B q}
    (hk : ∀ y tr, ((k y).eval d tr).2.2 = d) (tr : OracleTranscript (s.spec.append fun _ => q)) :
    (((s.script x).bind k).eval d tr).2.2 = d :=
  eval_bind_keeps (cs.keeps x d) hk tr

/-- **The checks of the last `run` line and the `output` line**: on the transcript `tr₁` of the
last stage `s`, the checks and the output claims of `s`, and the data the block was given. The
`output` line makes no check, and `s` keeps the data. -/
theorem eval_stage_bind_output {s : Stage O In Out} (cs : s.Cert) (x : In) (d : O.Data)
    (tr₁ : OracleTranscript s.spec) :
    ((s.script x).bind fun u => outputLine u).eval d
        (Generic.Transcript.append _ (fun _ => _) tr₁ ⟨⟩) =
      (((s.script x).eval d tr₁).1, ((s.script x).eval d tr₁).2.1, d) := by
  erw [Choreo.eval_bind]
  dsimp only
  rw [cs.keeps x d tr₁]
  exact Prod.ext (List.append_nil _) rfl

end BinaryJoltQed.Piop.Stages
