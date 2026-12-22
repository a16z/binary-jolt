import BinaryJoltQed.Piop.Composition.Full.Interface.Proof

/-!
# The honest view as a projection of the verifier's honest run

The host's honest view `HonestView` is a field. Nothing in `Host` ties it to the verifier after
the commitments, `remaining`. A host could name views that no run of `remaining` produces.

This file states the tie. Read the transcript of one honest run of `remaining` at the six host
positions. Each reading must be an honest view. So the views that the add-ons' obligations
quantify over include every view of a real run.

The reading is a parameter here. For the host whose verifier is the schedule
(`Host.scheduled`), it splits the transcript of the full wire at the stage boundaries. That
split and its agreement with the joint run are not yet proved. The missing steps are listed in
the docstring of `HonestViewProjects`.

## Main definitions

* `HostReading`: a reading of the host's steps at each position from a transcript of the wire.
* `HonestViewProjects`: every reading of an honest run of `remaining` is an honest view.

## Main results

* `HonestViewProjects.hostStep`: such a reading of an honest run gives a host step at each
  position.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction Choreo OracleComp
open Spec.Full.Epoch1 (Shape)

/-- **A reading of the host's steps from a transcript of the verifier.** At each position `p` it
reads the transcript before the step, the values the host exposes and the transcript after. -/
abbrev HostReading (H : Host) : Type :=
  (s : Shape) → OracleTranscript (H.wire s) → (p : HostPosition) →
    H.Transcript s × H.Draws s p × H.Transcript s

/-- **The honest view contains every view of an honest run of the verifier.** Take an honest
input `x` with witness `w`. Run the honest prover on its route with the verifier `remaining`, on
the honest commitment. For every possible outcome and every position `p`, the reading at `p` of
the outcome's transcript is an honest view.

`honestView_exists` says that a view continues from every transcript. This says that the views
of the real run are among them. Together they tie `HonestView` to `remaining`.

For `Host.scheduled`, three steps remain unproved.
* The reading: split a transcript of `fullWire` at the six host positions. ArkLib splits one
  append (`Generic.Transcript.split`). The iterated split along the stage list is missing.
* The run: the joint run of `fullRemaining` decomposes stage by stage. ArkLib proves one bind
  (`Choreo.append_mem_support_jointRunAux_bindPath_iff`). The induction over the stage list is
  missing.
* The views: the host's `HonestView` must be defined as, or shown to contain, the stage
  projections. `Host.scheduled` keeps the view of the host it is given.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
def HonestViewProjects (H : Host) (read : HostReading H) : Prop :=
  ∀ s (x : H.Input s) (w : H.Witness s), H.HonestInput s x w →
    ∀ obs ∈ support (Choreo.jointRun (fun (_ : Unit) => H.remaining s (H.honestRoute s x w) x.1)
      () (H.commit s x w) ()),
    ∀ p, H.HonestView s x w p (read s obs.1 p).1 (read s obs.1 p).2.1 (read s obs.1 p).2.2

/-- **A reading of an honest run gives a host step at each position.** -/
def HonestViewProjects.hostStep {H : Host} {read : HostReading H}
    (h : HonestViewProjects H read) {s : Shape} {x : H.Input s} {w : H.Witness s}
    (hw : H.HonestInput s x w) {obs}
    (hobs : obs ∈ support (Choreo.jointRun
      (fun (_ : Unit) => H.remaining s (H.honestRoute s x w) x.1) () (H.commit s x w) ()))
    (p : HostPosition) : HostStep H s x w p :=
  ⟨(read s obs.1 p).1, (read s obs.1 p).2.1, (read s obs.1 p).2.2, h s x w hw obs hobs p⟩

end BinaryJoltQed.Piop.Composition.Full
