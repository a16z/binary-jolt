import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.HostedSound
import BinaryJoltQed.Piop.Composition.Full.Interface.Completeness.Reduction

/-!
# Completeness of the hosted half from its stages' honest facts

The hosted half `BinaryJoltInputs.hostedParts` is complete up to the sampler's abort error
`fullAbortError` at a shape when its stages are: an invariant before each suffix of the body
that every running host stage and add-on stage carries to the next up to its error, that the
honest start value satisfies, and after which the closing script accepts, with the errors
summing to at most the abort error (`FullProtocolParts.StagesComplete`). The reduction pairs the
honest route with the default route, so the host batches and the image and advice stages must
ignore the route: the batches do when the host scripts do
(`HostedInputs.batches_routeFree`).

## Main definitions

* `BinaryJoltInputs.HostedStagesComplete`: the stages' honest facts at every admitted shape that
  is not plain, up to `fullAbortError` at each lane cursor.

## Main results

* `BinaryJoltInputs.HostedCompleteUpTo.of_stages`: they give `HostedCompleteUpTo`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open scoped ENNReal
open Spec.Full.Epoch1 (Shape slotSpanLogBits)
open Schedule (PlainShape)
open Integer (PublishedPrimeCountBound LaneCursor)

namespace BinaryJoltInputs

variable (inp : BinaryJoltInputs)

/-- **The honest facts of the hosted half's stages** at every shape that passes the plan checks
and release admission and is not plain, on its honest inputs, up to the sampler's abort error at
each lane cursor. Unproved: the host batches and the image and advice stages are inputs, and no
theorem yet derives an add-on stage's field from the add-ons' `honest` facts.
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`),
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:173` (`verify_branch`) -/
def HostedStagesComplete (hCount : PublishedPrimeCountBound) (work : Shape → ℕ) : Prop :=
  ∀ s, s.PlanLayoutAdmitted inp.mirrors slotSpanLogBits → s.ReleaseAdmitted inp.mirrors →
    ¬ PlainShape s → ∀ cursor : LaneCursor,
      Nonempty (inp.hostedParts.StagesComplete s
        {input | HonestRun (Program.committedSupplement fullTyping)
          (semanticInstance input.1.1 input.1.2) input.2}
        (fullAbortError hCount work s cursor))

variable {inp}

/-- **The stages' honest facts give `HostedCompleteUpTo`** where the host scripts and the image
and advice stages ignore the route (`FullProtocolParts.completeness_of_stagesComplete`,
`HostedInputs.batches_routeFree`).
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`),
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
theorem HostedCompleteUpTo.of_stages {hCount : PublishedPrimeCountBound} {work : Shape → ℕ}
    (scripts_routeFree : ∀ s, (inp.hosted.scripts s).RouteFree)
    (imageAdvice_routeFree : ∀ s st, (inp.imageAdvice s st).RouteFree)
    (h : inp.HostedStagesComplete hCount work) : inp.HostedCompleteUpTo hCount work :=
  fun s checked released plain cursor u => (h s checked released plain cursor).elim fun F =>
    inp.hostedParts.completeness_of_stagesComplete s
      (inp.hosted.batches_routeFree scripts_routeFree s)
      (addonStages_routeFree imageAdvice_routeFree s) F u

end BinaryJoltInputs

end BinaryJoltQed.Piop.Composition.Full
