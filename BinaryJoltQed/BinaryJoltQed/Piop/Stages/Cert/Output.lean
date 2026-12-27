import BinaryJoltQed.Piop.Stages.Stage

/-!
# Output claims of a certified stage

A certified stage is complete: from input claims true of the committed data, every honest run
accepts and leaves output claims true of the same data (`Stage.Cert.completeAt`). Completeness
quantifies over the outcomes of the honest run, so it says nothing when the run has no outcome.
The honest run always has one: the prover's coins are uniform draws from nonempty ranges, and
every challenge type of a stage has a uniform sampler (`Choreo.HasUniformChallenges`), so it is
nonempty too. Hence true input claims always lead to some true output claims.

A soundness argument uses this to read facts from a later stage: when the input claims of a
certified stage hold, the input claims of the next stage hold at some output, and so do the
facts that those claims give about the committed data.

## Main statements

* `Stage.Cert.exists_post`: a certified stage maps every input whose input claims hold to some
  output whose output claims hold, at the same committed data.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp

variable {O : OracleBundle} {In Out : Type}

/-- Every query of an honest run has an answer: the prover's coins are drawn from a nonempty
range, and every challenge type of a stage is sampleable, hence nonempty. -/
theorem Stage.nonempty_range (s : Stage O In Out)
    (t : (unifSpec + challengeSpec oracleRoles s.spec).Domain) :
    Nonempty ((unifSpec + challengeSpec oracleRoles s.spec).Range t) := by
  rcases t with t | c
  · exact ⟨(0 : Fin (t + 1))⟩
  · obtain ⟨x, -⟩ := support_uniformSample_nonempty (α := challengeSpec oracleRoles s.spec c)
    exact ⟨x⟩

/-- **A certified stage has a true output at every true input.** If the input claims of a
certified stage `s` hold at the input `x` and the committed data `d`, then the output claims of
`s` hold at some output `y` and the same data `d`: the honest run from `x` has an outcome, and by
completeness its output claims are true of `d`. -/
theorem Stage.Cert.exists_post {s : Stage O In Out} (cs : s.Cert) {x : In} {d : O.Data}
    (pre : s.Pre x d) : ∃ y, s.Post y d := by
  have := s.nonempty_range
  obtain ⟨obs, hobs⟩ := support_nonempty ((s.script x).jointRunAux () d true)
  exact ⟨_, (cs.completeAt pre obs hobs).2.2⟩

end BinaryJoltQed.Piop.Stages
