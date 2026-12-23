import BinaryJoltQed.Piop.Composition.Full.MemoryStream.Protocol
import BinaryJoltQed.Piop.Memory.Value.Proofs.Pair

/-!
# What the pair value step returns

With pair writes the stream's value step runs the pair batch `Memory.Value.valueProtocol true`
on the record's input and stores the two extra values in the record (`valueStep`). The
certificate in `MemoryStream.Soundness` needs two facts about it.

* The pair batch returns the RAM point it read and the oracle data it started from, on every
  transcript (`pairBatch_eval_keeps`).
* The RAM identities on the value view are the identities with the stream's genesis term
  (`ramValue_valueView`, `ramFinal_valueView`).

## Main statements

* `pairBatch_eval_keeps`: the pair batch keeps the RAM point and the oracle data.
* `ramValue_valueView`, `ramFinal_valueView`: the RAM identities on `valueView`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.MemoryStream

open Interactive Interaction PFunctor Sumcheck
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Value (ValueConfig ValueInput HighIncrementTable UpstreamView
  projectInput valueProtocol valueProtocolSpec pairValueSummand quarticCodec
  coefficientPairProtocolSpec pairValuesProtocolSpec RamValueIdentity RamValueIdentityWith
  RamFinalIdentity RamFinalIdentityWith)

section PairBatch

variable (config : ValueConfig) (high : HighIncrementTable config)

/-- Fixing cycle coordinates leaves the shared oracle data unchanged. -/
private theorem pair_fixOracles {n : ℕ} (point : Fin n → F128) (witness : config.Oracle.Data) :
    ((pairValueSummand config high).fixOracles point).f witness = witness := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih (Fin.tail point)

/-- **The pair batch keeps the RAM point and the oracle data.** On every input, data and
transcript, the output's address point and bit point are the input's, and the returned data is
the data the batch started from, even on a run that fails its check.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs:269` (`verify_stream`) -/
theorem pairBatch_eval_keeps (input : ValueInput config) (witness : config.Oracle.Data)
    (transcript : OracleTranscript (valueProtocolSpec true config.logT config.portCount)) :
    ((valueProtocol true config high input).eval witness transcript).2.1.1.aRam = input.aRam ∧
      ((valueProtocol true config high input).eval witness transcript).2.1.1.p = input.p ∧
      ((valueProtocol true config high input).eval witness transcript).2.2 = witness := by
  obtain ⟨⟨γ, ⟨⟩⟩, afterRam, rfl⟩ : ∃ first rest,
      transcript = Generic.Transcript.append _ _ first rest :=
    ⟨_, _, (Generic.Transcript.append_split _ _ transcript).symm⟩
  obtain ⟨⟨β, ⟨⟩⟩, afterBatch, rfl⟩ : ∃ second rest,
      afterRam = Generic.Transcript.append coefficientPairProtocolSpec
        (fun _ => FreeM.append (quarticCodec.sumcheckProtocolSpec config.logT)
          fun _ => pairValuesProtocolSpec config.portCount) second rest :=
    ⟨_, _, (Generic.Transcript.append_split _ _ afterRam).symm⟩
  obtain ⟨rounds, ⟨rdWa, store, inc, rdReflected, incHi, ramRa, wa, ⟨⟩⟩, rfl⟩ :
      ∃ rounds messages,
      afterBatch = Generic.Transcript.append (quarticCodec.sumcheckProtocolSpec config.logT)
        (fun _ => pairValuesProtocolSpec config.portCount) rounds messages :=
    ⟨_, _, (Generic.Transcript.append_split _ _ afterBatch).symm⟩
  unfold valueProtocol Memory.Value.pairProtocol
  dsimp only
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind]
  dsimp only
  refine ⟨rfl, rfl, ?_⟩
  erw [Summand.eval_sumcheckWith, Summand.eval_sumcheck_data]
  exact pair_fixOracles config high _ witness

end PairBatch

/-- Adding the same element twice changes nothing in characteristic two. -/
private theorem add_twice (a b : F128) : a + b + b = a := by
  rw [add_assoc, CharTwo.add_self_eq_zero, add_zero]

variable {s : StreamConfig} {R : Type}

/-- **The value RAM identity on the value view** is the identity with the stream's genesis term
on `streamView`. The value view adds $g + \iota$ to the RAM value claim, and the identity adds
$\iota$ once more, with $\iota$ the public initial-memory evaluation.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251` (`input_expression`) -/
theorem ramValue_valueView (view : UpstreamView s.value R) (record : StreamRecord s R)
    (d : s.value.Oracle.Data) :
    RamValueIdentity s.value (projectInput (valueView view) record) d ↔
      RamValueIdentityWith s.value (streamSource.termAt (streamView view) record)
        (projectInput (streamView view) record) d := by
  simp only [RamValueIdentity, RamValueIdentityWith]
  dsimp only [projectInput, valueView, Memory.Value.genesisView]
  rw [add_twice]

/-- **The final RAM identity on the value view** is the identity with the stream's genesis term
on `streamView`, as in `ramValue_valueView`.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251` (`input_expression`) -/
theorem ramFinal_valueView (view : UpstreamView s.value R) (record : StreamRecord s R)
    (d : s.value.Oracle.Data) :
    RamFinalIdentity s.value (projectInput (valueView view) record) d ↔
      RamFinalIdentityWith s.value (streamSource.termAt (streamView view) record)
        (projectInput (streamView view) record) d := by
  simp only [RamFinalIdentity, RamFinalIdentityWith]
  dsimp only [projectInput, valueView, Memory.Value.genesisView]
  rw [add_twice]

end BinaryJoltQed.Piop.Composition.Full.MemoryStream
