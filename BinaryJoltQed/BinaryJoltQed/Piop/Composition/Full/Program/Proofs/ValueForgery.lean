import BinaryJoltQed.Piop.Composition.Full.Program.Proofs.HandoffStage

/-!
# Where the image batch's error enters the committed replay

Two facts about a committed key are easy to confuse.

* The encoding. The committed table encodes the source (`EncodesSource`). It is the hypothesis
  of the conditional relation `FullRelation`, so the replay may assume it.
* The value input. The claim that `memory.value` receives is the image claim of the committed
  table at its point. The image stage establishes it, with its own error.

The replay reads only the encoding (`ReplaysCommittedSourceAlong`). The encoding fixes the image
words, so it makes the image claim true at every point (`EncodesSource.mem_imageClaimLanguage_iff`).
The value input is a transcript value. It matters only where the transcript's checks are turned
into the transcript-free identities that the replay reads. This module says where its error
enters.

## What each stage contributes

* `memory.read` fixes the read point. Rust checks that `memory.image` starts there and that
  `memory.value` reads there. These are equalities of points (`ImageHandoff.outputPoint`,
  `ImageHandoff.samePoint`), not claims with an error.
* `memory.image` reduces the reported scalar to 256 column values of the image face.
* The static opening checks the 128 partial claims of those values (`ImageStageVerified`).

A forged value input has true partials and a false claim (`ImageHandoff.ValueForged`). The image
batch reaches one only after a bad challenge, from every read point
(`committedImageBatch_valueForged_round_by_round_sound`). So the read stage's choice of point
cannot help a forger, and the value input costs exactly `imageBatchError`.

Without a forgery, the encoding gives the value input in source terms
(`ImageHandoff.valueInput_eq_of_unforged`).

## Main definitions

* `ImageHandoff.ValueForged`: true partials and a false value input.
* `ReadThenImageValueSound`: the read stage followed by the image batch reaches a forged value
  input only after a bad challenge of the image batch. It is stated, not proved.

## Main statements

* `committedImageBatch_valueForged_round_by_round_sound`: the image batch's bound for a forged
  value input, with error `imageBatchError`.
* `ImageHandoff.valueInput_eq_of_unforged`: an unforged value input with true partials is the
  source's image evaluation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Program

open scoped ENNReal
open Interactive Interaction PFunctor
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Full (InstructionSet)
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Spec.Full.Epoch1 (ValidMetadata CommittedSource)
open BinaryJoltQed.Piop.Memory.Image (ImagePoint imageBatch imageBatchError
  imageBatchProtocolSpec imageClaimLanguage imagePartialOutput)

variable {cfg : Configuration} {key : ValidMetadata cfg} {logKRam : ℕ}
  {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam}

/-- **A forged value input.** The partial claims of the hand-off's output are those of the image
face of `table`. Yet the claim that `memory.value` receives is not the image claim of `table` at
its point.

This is the bad event of the image stage. The static opening does not catch it.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:47`
(`Output::checked_ram_initial_image`) -/
def ImageHandoff.ValueForged (table : CommittedTable (StaticShape.ofKey key))
    (handoff : ImageHandoff key logKRam fits) : Prop :=
  (handoff.valueInput, table) ∉ imageClaimLanguage (committedImageView key logKRam fits) ∧
    (handoff.output, table) ∈ imagePartialOutput (committedImageView key logKRam fits)

/-- **The image batch reaches a forged value input only after a bad challenge.** From every read
point, the image batch on the committed face ends in an output whose hand-off is forged only after
a bad challenge. The errors are those of `imageBatchError`.

How to read the Lean: the input language is empty, so the bound holds at every read point. The
output set is `ImageHandoff.ValueForged` of the output's own hand-off. It is the set of forged
outputs `imageForgedOutput`, read through the hand-off.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:110` (`verify_stream`) -/
theorem committedImageBatch_valueForged_round_by_round_sound :
    (Choreo.oracleVerifier (imageBatch (committedImageView key logKRam fits))).rbrSoundness ∅
      {output | (ImageHandoff.ofOutput output.1).ValueForged output.2}
      (imageBatchError (committedImageShape key logKRam fits)) :=
  committedImageBatch_forgery_round_by_round_sound

/-- **An unforged value input is the source's image evaluation.** Let `table` encode `source`.
Let the hand-off's partials be true, and its value input not forged. Then the claim that
`memory.value` receives is $\tilde M(a, r)$ at its point, for $M$ the RAM that holds the
source's image words.

Why each premise is there:
* `enc` is the hypothesis of the conditional relation. It turns the table's claim into the
  source's.
* `verified` is the static opening's fact (`ImageStageVerified`).
* `unforged` is what the image batch's soundness gives, up to `imageBatchError`. -/
theorem ImageHandoff.valueInput_eq_of_unforged {I : InstructionSet} {source : CommittedSource I}
    {table : CommittedTable (StaticShape.ofKey key)} {handoff : ImageHandoff key logKRam fits}
    (enc : EncodesSource key table source)
    (verified :
      (handoff.output, table) ∈ imagePartialOutput (committedImageView key logKRam fits))
    (unforged : ¬ handoff.ValueForged table) :
    handoff.valueInput.2 = mleAt handoff.valueInput.1.addressPoint fun k =>
      lift (source.imageWord k.val) handoff.valueInput.1.bitPoint := by
  have truth : (handoff.valueInput, table) ∈
      imageClaimLanguage (committedImageView key logKRam fits) := by
    by_contra wrong
    exact unforged ⟨wrong, verified⟩
  exact (enc.mem_imageClaimLanguage_iff handoff.valueInput).1 truth

/-- **The read stage followed by the image batch: the value input costs only the image batch's
error.** Let `read` be a stage that ends at the read point, on the committed table. Then the read
stage followed by the image batch ends in a forged value input only after a bad challenge. A
challenge of `read` costs 0. A challenge of the image batch costs `imageBatchError`.

This is a statement, not a theorem. It is the composition that gives the value input.

How to read the Lean: the input language is empty, so the bound holds at every input of `read`.
`read` stands for `memory.read` and the stages before it, with the committed table as output
oracle.

Why it should hold: the image batch's bound holds at every read point
(`committedImageBatch_valueForged_round_by_round_sound`). So `read` needs only the trivial bound
into the empty language, at error 0. `Choreo.rbrSoundnessUsing_bind` then composes the two.
The certificate of `memory.read` itself is not used: it bounds the RAM reads, not the image.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:64` (`from_upstream`),
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:110` (`verify_stream`) -/
def ReadThenImageValueSound {StmtIn : Type} {In : OracleBundle} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p]
    (read : Choreo.OracleScript StmtIn In (ImagePoint (committedImageShape key logKRam fits))
      (programSlot (StaticShape.ofKey key)).bundle p) : Prop :=
  (Choreo.oracleVerifier fun stmt =>
      (read stmt).bind (imageBatch (committedImageView key logKRam fits))).rbrSoundness ∅
    {output | (ImageHandoff.ofOutput output.1).ValueForged output.2}
    (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p
      (fun _ => imageBatchProtocolSpec (committedImageShape key logKRam fits)) (fun _ => 0)
      fun _ => imageBatchError (committedImageShape key logKRam fits))

end BinaryJoltQed.Piop.Composition.Full.Program
