import BinaryJoltQed.Piop.Composition.Full.Program.ImageLink

/-!
# The image claim that `memory.value` receives from a committed key

With a committed key, `memory.value` does not compute its image term. The prover reports it as a
scalar at the start of `memory.image`. This module names the data of that hand-off in one run
(`ImageHandoff`). The RAM size is the frame's. The point is the final point of `memory.read`.
The scalar is the reported one, and the output is that of the image reduction. Its fields hold the
equalities that Rust checks between them and the input of `memory.value`.

Two facts about a hand-off are named.

* `ImageStageVerified`: on an accepting run, the static opening confirms the output's partial
  claims. The verifier checks this.
* `ImageClaimChecked`: on an accepting run, the reported scalar is the true image claim at the
  read point. The verifier does not check this directly. It is the truth obligation that the
  soundness of the image reduction (`committedImageReduction_round_by_round_sound`) bounds: a
  false scalar is a false input, and an accepting run with verified partials from a false input
  needs a bad challenge. So soundness composition must supply it, up to `imageRoundError`.

No deterministic implication from the first fact to the second is claimed.

## Main definitions

* `ImageHandoff`: the image stage's data in one run, with its equalities.
* `ImageStageVerified`, `ImageClaimChecked`: the checked partials and the truth obligation.

## Main statements

* `ImageClaimChecked.valueClaim_eq`: under the truth obligation, the claim that `memory.value`
  receives is the evaluation of an encoded source's image words.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Program

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Full (InstructionSet)
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Memory.Image (ImagePoint ImageOutput imageClaimLanguage imagePartialOutput)
open BinaryJoltQed.Spec.Full.Epoch1 (ValidMetadata CommittedSource)

variable {cfg : Configuration}

/-- **The image stage's data in one run, with a committed key.** The RAM has $2^{\mathtt{logKRam}}$
words. Fix it to the frame's size: the size is not chosen here.

* `readPoint`: the final point of `memory.read`, split at the RAM size into $(a, r)$.
* `scalar`: the image claim $v$ that the prover reports, Rust `ram_initial_image`.
* `output`: the output of the image reduction on `(readPoint, scalar)`.
* `valuePoint`: the point where `memory.value` reads its image term.

The four equalities are the ones Rust enforces. The output keeps the input point and scalar.
`memory.value` reads at the read point, or the verifier rejects.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:64` (`from_upstream`),
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:211` (`finish`),
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:47`
(`Output::checked_ram_initial_image`) -/
structure ImageHandoff (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam) where
  /-- The final point of `memory.read`, as the image batch's input point. -/
  readPoint : ImagePoint (committedImageShape key logKRam fits)
  /-- The image claim that the prover reports. -/
  scalar : F128
  /-- The output of the image reduction. -/
  output : ImageOutput (committedImageShape key logKRam fits)
  /-- The point where `memory.value` reads its image term. -/
  valuePoint : ImagePoint (committedImageShape key logKRam fits)
  /-- The output keeps the input point. -/
  outputPoint : output.point = readPoint
  /-- The output keeps the reported scalar. -/
  outputClaim : output.claim = scalar
  /-- `memory.value` reads at the image batch's point. -/
  samePoint : valuePoint = readPoint

/-- **The input of `memory.value`'s image term:** its point and the output's claim. -/
def ImageHandoff.valueInput {key : ValidMetadata cfg} {logKRam : ℕ}
    {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam}
    (handoff : ImageHandoff key logKRam fits) :
    ImagePoint (committedImageShape key logKRam fits) × F128 :=
  (handoff.valuePoint, handoff.output.claim)

/-- **The static opening confirms the image output's partial claims.** On an accepting run, the
128 partial claims of the output's column values are those of the image face of `table`.

The verifier checks this. It says nothing about the truth of the reported scalar.
`crates/binary-jolt-verifier/src/whir/bridge.rs:12` (`slice_claims`) -/
def ImageStageVerified (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key)) (Accepts : Prop)
    (handoff : ImageHandoff key logKRam fits) : Prop :=
  Accepts → (handoff.output, table) ∈ imagePartialOutput (committedImageView key logKRam fits)

/-- **The reported image claim is true on an accepting run.** The input `(readPoint, scalar)` of
the image reduction on `table` is in its input language: the scalar is the true image claim at
the read point.

This is the truth obligation of the image stage. Read `Accepts` as the identities that the full
verifier's soundness certifies. `committedImageReduction_round_by_round_sound` bounds the chance
that a run with verified partials has a false input. So the composed soundness supplies this,
up to `imageRoundError`.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:110` (`verify_stream`),
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs:94`
(`from_upstream_with_evaluators`) -/
def ImageClaimChecked (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key)) (Accepts : Prop)
    (handoff : ImageHandoff key logKRam fits) : Prop :=
  Accepts → ((handoff.readPoint, handoff.scalar), table) ∈
    imageClaimLanguage (committedImageView key logKRam fits)

/-- **The claim that `memory.value` receives is the source's image evaluation.** Let `table`
encode `source` under `key`. Under the truth obligation, on an accepting run, the claim at the
value point is $\tilde M(a, r)$, for $M$ the RAM that holds the source's image words.

The proof follows the hand-off's equalities to the reported scalar at the read point. Then it
uses `EncodesSource.mem_imageClaimLanguage_iff`. -/
theorem ImageClaimChecked.valueClaim_eq {I : InstructionSet} {key : ValidMetadata cfg}
    {logKRam : ℕ} {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam}
    {table : CommittedTable (StaticShape.ofKey key)} {Accepts : Prop}
    {handoff : ImageHandoff key logKRam fits} {source : CommittedSource I}
    (checked : ImageClaimChecked key logKRam fits table Accepts handoff)
    (enc : EncodesSource key table source) (accepts : Accepts) :
    handoff.valueInput.2 = mleAt handoff.valueInput.1.addressPoint fun k =>
      lift (source.imageWord k.val) handoff.valueInput.1.bitPoint := by
  have truth := (enc.mem_imageClaimLanguage_iff (handoff.readPoint, handoff.scalar)).1
    (checked accepts)
  simp only [ImageHandoff.valueInput, handoff.outputClaim, handoff.samePoint]
  exact truth

end BinaryJoltQed.Piop.Composition.Full.Program
