import BinaryJoltQed.Piop.Composition.Full.Interface.TranscriptSplit

/-!
# The honest view of the scheduled host

`HonestViewProjects` asks that every reading of an honest run is an honest view. For the
scheduled host the reading is the split at the stages (`scheduledReading`), and its laws hold
(`scheduledReading_laws`). This file names what remains: the views of the honest run of the full
schedule (`ScheduledViewsHonest`).

`Host.scheduled` keeps the honest view of the host it is given. So that premise is a property of
the given host's `HonestView`, read against the full schedule. It holds when `HonestView` at each
position contains the decoded stages of every honest run. Proving it needs the joint run of
`fullRemaining` split stage by stage. ArkLib proves one bind
(`Choreo.append_mem_support_jointRunAux_bind_iff`). The induction over the stages is not done.

## Main definitions

* `ScheduledViewsHonest`: every reading of an honest run of the full schedule is an honest view
  of the given host.

## Main results

* `scheduled_honestViewProjects`: with lawful cuts and that premise, the scheduled host's honest
  view projects.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction Choreo OracleComp
open Spec.Full.Epoch1 (Shape)
open Schedule

variable (H : Host) (σ : Shape → Type) (facts : Shape → DerivedFacts)
  (batches : ∀ s, HostBatches (H.Route s × H.Instance s) (H.Bundle s) (σ s))
  (ext : ∀ s, Extensions (H.Route s × H.Instance s) (H.Bundle s) (σ s))
  (priced : ∀ s, PricedBy (H.schedule s) (fullWire (facts s) s (batches s) (ext s)))
  (hostFree : ∀ s, (batches s).RouteFree) (extFree : ∀ s st, (ext s st).RouteFree)

/-- **Every reading of an honest run of the full schedule is an honest view of `H`.** Take an
honest input `x` with witness `w`. Run the honest prover on its route with the full verifier
`fullRemaining`, on the honest commitment. At every outcome and position `p`, the stage reading
of the outcome's transcript is an honest view of `H`.

This is the premise that remains for the scheduled host. `Host.scheduled` copies the honest view
of `H`, so nothing in the schedule proves it.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
def ScheduledViewsHonest (chains : ∀ s, FullWireChains (facts s) s (batches s) (ext s))
    (cut : HostPosition → ℕ × ℕ)
    (decode : (s : Shape) → PublicStatement s → List StageMoves → H.Transcript s)
    (expose : (s : Shape) → (p : HostPosition) → List StageMoves → H.Draws s p) : Prop :=
  let R := scheduledReading H σ facts batches ext priced hostFree extFree chains cut decode expose
  ∀ s (x : H.Input s) (w : H.Witness s), H.HonestInput s x w →
    ∀ obs ∈ support (Choreo.jointRun
      (fun (_ : Unit) => fullRemaining (facts s) s (batches s) (ext s) (H.honestRoute s x w, x.1))
      () (H.commit s x w) ()),
    ∀ p, H.HonestView s x w p (R.read s x.1 obs.1 p).1 (R.read s x.1 obs.1 p).2.1
      (R.read s x.1 obs.1 p).2.2

/-- **The scheduled host's honest view projects** onto its stage reading. The reading obeys its
laws (`scheduledReading_laws` gives them from ordered cuts and a decoder that starts right). The
views of the honest run are honest views of `H` (`ScheduledViewsHonest`). -/
theorem scheduled_honestViewProjects
    (chains : ∀ s, FullWireChains (facts s) s (batches s) (ext s))
    (cut : HostPosition → ℕ × ℕ)
    (decode : (s : Shape) → PublicStatement s → List StageMoves → H.Transcript s)
    (expose : (s : Shape) → (p : HostPosition) → List StageMoves → H.Draws s p)
    (laws : (scheduledReading H σ facts batches ext priced hostFree extFree chains cut decode
      expose).Laws)
    (views : ScheduledViewsHonest H σ facts batches ext priced hostFree extFree chains cut decode
      expose) :
    HonestViewProjects (H.scheduled σ facts batches ext priced hostFree extFree)
      (scheduledReading H σ facts batches ext priced hostFree extFree chains cut decode expose) :=
  ⟨laws, views⟩

end BinaryJoltQed.Piop.Composition.Full
