import BinaryJoltQed.Piop.Composition.Full.Program.SourceRuns

/-!
# What the image stage must certify for a committed key

`fullSet_committed_programRuns` assumes `ImageClaimChecked`: on an accepting run, the image claim
that `memory.value` receives is the true image claim of the committed table. It asks this at one
point, the final point of `memory.read`, as Rust does. The image batch
proves this in one form. `committedImageBatch_round_by_round_sound` bounds the chance that an
accepting run ends outside `imageCarriedOutput`, the outputs whose claim is the true claim.

The full verifier on a committed key is not composed yet. This module states what its image stage
must certify, `ImageStageCertifies`. It proves that this gives `ImageClaimChecked`
(`ImageStageCertifies.imageClaimChecked`).

## Main definitions

* `ImageStageCertifies`: an accepting run hands `memory.value` the claim of an image batch output
  that the batch's soundness covers.

## Main statements

* `ImageStageCertifies.imageClaimChecked`: the certified claim is the true image claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Program

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Image (ImagePoint ImageOutput imageCarriedOutput)
open BinaryJoltQed.Spec.Full.Epoch1 (ValidMetadata)

variable {cfg : Configuration}

/-- **The image stage certifies the claim that `memory.value` uses.** Let `memory.value` read the
image claim `imageInput.2` at the point `imageInput.1`. On an accepting run, that claim and point
are those of an output of the image batch. That output reads `table`. It lies in
`imageCarriedOutput` with the carried claim `trueImageClaim`.

How to read it: `committedImageBatch_round_by_round_sound` says an accepting run of the batch
ends in that set, up to `imageBatchError`. The scheduled verifier must pass that output's claim
to `memory.value` unchanged.

Why it asks this at one point: Rust checks the claim at one point. The batch's input point is the
final point of `memory.read`. `checked_ram_initial_image` returns the claim only if `memory.value`
asks at that same point.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:64` (`from_upstream`),
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:47`
(`Output::checked_ram_initial_image`),
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs:94`
(`from_upstream_with_evaluators`) -/
def ImageStageCertifies (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key)) (Accepts : Prop)
    (imageInput : ImagePoint (committedImageShape key logKRam fits) × F128) : Prop :=
  Accepts → ∃ output : ImageOutput (committedImageShape key logKRam fits) ×
      CommittedTable (StaticShape.ofKey key),
    output.2 = table ∧ output.1.point = imageInput.1 ∧ output.1.claim = imageInput.2 ∧
      output ∈ imageCarriedOutput (committedImageView key logKRam fits)
        (trueImageClaim (committedImageView key logKRam fits))

/-- **A certified image claim is checked.** If the image stage certifies `imageInput`, then on an
accepting run its claim is the true image claim of `table` at its point: `ImageClaimChecked`.

The output's carried claim says its claim is the true claim at its point and data. The point and
data are those of `imageInput`. -/
theorem ImageStageCertifies.imageClaimChecked {key : ValidMetadata cfg} {logKRam : ℕ}
    {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam}
    {table : CommittedTable (StaticShape.ofKey key)} {Accepts : Prop}
    {imageInput : ImagePoint (committedImageShape key logKRam fits) × F128}
    (certifies : ImageStageCertifies key logKRam fits table Accepts imageInput) :
    ImageClaimChecked key logKRam fits table Accepts imageInput := by
  intro accepts
  obtain ⟨output, data, atPoint, sameClaim, carried⟩ := certifies accepts
  rw [← sameClaim, ← atPoint, ← data]
  exact carried.1

end BinaryJoltQed.Piop.Composition.Full.Program
