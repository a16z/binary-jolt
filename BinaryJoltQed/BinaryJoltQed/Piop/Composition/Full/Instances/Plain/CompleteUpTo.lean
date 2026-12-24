import BinaryJoltQed.Piop.Composition.Full.Instances.Plain.Header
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

## Main results

* `policyInput_of_honestRun`: the full honest input gives the epoch-1 input at the shape's
  capacity profile, with today's honest sheets.
* `ShapeProjects.policyInput`: the same at every projecting shape, at the projection map.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open scoped ENNReal
open Interactive Interaction
open Spec.Full.Epoch1 (Shape shapeOf)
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

The two honest provers read the same route: the plain parts' prover reads the record pointers
and the crossing route from its sheets at `f x` (`PlainRoute.honest`), as `binaryJoltProver`
does, while both verifiers run at the public defaults.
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

/-- **The full honest input is an epoch-1 input at the shape's capacity profile.** Take a full
statement `x` at `shapeOf core placement plan` that projects, any input oracle data and a full
witness `w` with the full honest input `HonestRun`. Then today's honest sheets of the projection
after `w.1` steps are an input of the profile policy of the shape's capacities: the run halts
(`haltingSailRun_of_honestRun`), the profile declares the projection's header
(`profileHeader_of_honestRun`), and the sheets encode the run (`Epoch1.honestTable_of_run`).
`crates/binary-jolt-prover/src/prover.rs:531` (`prove`) -/
theorem policyInput_of_honestRun {core : Spec.Epoch1.Shape}
    {placement : _root_.BinaryJoltQed.Full.Placement}
    {plan : Option _root_.BinaryJoltQed.Full.JointPlan}
    (x : PublicStatement (shapeOf core placement plan)) (h : x.Projects)
    (data : (programBundle (shapeOf core placement plan)).Data)
    (w : Spec.Full.Epoch1.Witness (shapeOf core placement plan))
    (honest : HonestRun (Program.committedSupplement fullTyping) (semanticInstance x data) w) :
    Epoch1.Policy.Input (.profile (shapeOf core placement plan).core.records.capacityOf)
      (x.toEpoch1 h) (Epoch1.encodeSheets (x.toEpoch1 h) w.1) := by
  have run : Spec.Epoch1.HaltingSailRun (x.toEpoch1 h) w.1 :=
    haltingSailRun_of_honestRun x h data w honest
  exact ⟨w.1, run, profileHeader_of_honestRun x h data w honest,
    Epoch1.honestTable_of_run (x.toEpoch1 h) w.1 run⟩

/-- **At a projecting shape the full honest input is an epoch-1 input of the projection** at the
shape's capacity profile, with today's honest sheets (`policyInput_of_honestRun`). -/
theorem ShapeProjects.policyInput {s : Shape} (h : ShapeProjects s) (x : PublicStatement s)
    (data : (programBundle s).Data) (w : Spec.Full.Epoch1.Witness s)
    (honest : HonestRun (Program.committedSupplement fullTyping) (semanticInstance x data) w) :
    Epoch1.Policy.Input (.profile s.core.records.capacityOf)
      ((shapeOfStatement h.plain x).toEpoch1 (h.projects x))
      (Epoch1.encodeSheets ((shapeOfStatement h.plain x).toEpoch1 (h.projects x)) w.1) := by
  obtain ⟨core, placement, plan, rfl⟩ : ∃ core placement plan, s = shapeOf core placement plan :=
    ⟨_, _, _, h.plain.eq_shapeOf⟩
  exact policyInput_of_honestRun (shapeOfStatement h.plain x) (h.projects x) data w honest

end BinaryJoltQed.Piop.Composition.Full
