import BinaryJoltQed.Piop.Composition.Full.Instances.Plain.Complete
import BinaryJoltQed.Piop.Composition.Full.CompleteWithAbort

/-!
# Completeness of today's protocol at the projected statement, up to an abort error

The prime sampler of the integer argument can abort, so the epoch-1 protocol is complete up to
the sampler's abort probability. This file states, without proof, the two statements that carry
that error to the plain parts `plainParts projectedMap`.

## Main definitions

* `PlainCompleteTransport`: completeness of the epoch-1 reduction gives completeness of the plain
  parts at the same error, on the honest input of the shape's capacity profile read along the
  statement map.
* `ProjectedPartsCompleteUpTo`: `FullCompleteUpTo` for `plainParts projectedMap` at the epoch-1
  error of the projected shape.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open scoped ENNReal
open Interactive Interaction
open Spec.Full.Epoch1 (Shape)
open Schedule (PlainShape)

/-- **Completeness of today's script behind the full witness message, up to an error.**
Unproved. Fix a statement map, a plain shape `s` at which it is `some f`, and an error for each
epoch-1 shape. Suppose the epoch-1 reduction at `s.core` is complete up to `abort s.core` on
the inputs of the profile policy that pins the shape's declared capacities (`Policy.Input`)
under uniformly random challenges. Then the plain parts' reduction at `s` is complete up to the
same error on the full inputs whose honest sheets are such an input at `f x`. This is the
completeness counterpart of `plain_knowledgeSound`.

The policy is the shape's capacities and not the ladder: the full honest input fixes the live
counts and the final PC of the header, and the shape fixes the capacities, which the ladder need
not give.

The two honest provers differ in one input. The epoch-1 prover `binaryJoltProver` reads the
record pointers and the crossing route from its sheets, while the plain parts' route is `Unit`,
so their prover follows the script at the public defaults (`π = 0`, the zero crossing route). A
proof needs either that the honest messages do not depend on these values, or a route of the
plain parts that carries them.
`crates/binary-jolt-prover/src/prover.rs:531` (`prove`),
`crates/binary-jolt-prover/src/bitz/bridge/committed.rs::unified_pointers` -/
def PlainCompleteTransport
    (toEpoch1 : ∀ s : Shape, Option (PublicStatement s → Spec.Epoch1.Instance s.core))
    (abort : Spec.Epoch1.Shape → ℝ≥0∞) : Prop :=
  ∀ (s : Shape) (f : PublicStatement s → Spec.Epoch1.Instance s.core), PlainShape s →
    toEpoch1 s = some f →
    (∀ uniform : Choreo.HasUniformChallenges (Epoch1.binaryJoltProtocolSpec s.core),
      (Epoch1.binaryJoltReduction s.core).completeness
        (.ofStateless ⟨@Choreo.uniformDraw _ uniform⟩)
        {input | Epoch1.Policy.Input (.profile s.core.records.capacityOf) input.1.1 input.2}
        Set.univ (abort s.core)) →
    ∀ uniform : Choreo.HasUniformChallenges ((plainParts toEpoch1).spec s),
      ((plainParts toEpoch1).reduction s).completeness
        (.ofStateless ⟨@Choreo.uniformDraw _ uniform⟩)
        {input | Epoch1.Policy.Input (.profile s.core.records.capacityOf) (f input.1.1)
          ((plainParts toEpoch1).sheets s input.1 input.2)} Set.univ (abort s.core)

/-- **Completeness of today's protocol at the projected statement, up to the epoch-1 error.**
Unproved. The plain parts at the projection satisfy `FullCompleteUpTo` at `SupportFlags.plain`,
with the error `abort s.core` at every lane cursor: on every honest full input `HonestRun` of
every shape that the headline reads, the honest prover convinces the verifier except with
probability at most the epoch-1 error of the projected shape.

It follows from `PlainCompleteTransport projectedMap abort`, the epoch-1 completeness up to
`abort`, and the two links of `Plain/Complete.lean`: the honest sheets are today's
(`projectedParts_sheetsAreTodays`), and the honest run is a halting run of the projection
(`haltingSailRun_of_honestRun`). The remaining link is the header: on the honest run, the
profile policy of the shape's capacities declares the instance's header.
`crates/binary-jolt-prover/src/prover.rs:531` (`prove`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:173` (`verify_branch`) -/
def ProjectedPartsCompleteUpTo (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
    (abort : Spec.Epoch1.Shape → ℝ≥0∞) : Prop :=
  FullCompleteUpTo (fun _ => plainParts projectedMap) mirrors SupportFlags.plain
    fun s _ => abort s.core

end BinaryJoltQed.Piop.Composition.Full
