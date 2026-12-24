import BinaryJoltQed.Piop.Composition.Full.Instances.Join.Output
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.JoinSteps

/-!
# A true join input gives a true slot batch output, at a registration

`PrefixHandoff.JoinInputReadsBatch` says that true join input claims and true port exit claims
make every batch output stored before the join true. This file derives it from the output
language at a registration (`registered_output_of_sums`) and three facts about the components
around the slot batch, each a named premise:

* `JoinReadsFolds`: the join's native routers read the five folds of the stored batch output, so
  true join input claims make those folds true.
* `JoinReadsJoined`: the registration splits the stored output's pending claim, and the joined
  member's claim is its sum over the cycle cube when the join input claims are true.
* `PortedExitHonest`: true claims of the ported exit are the honest port fields of the batch
  output.

The join stage of the full configuration is abstract (`CycleJoinStage.stage`), so the first two
do not follow from its definition; the third relates the port inventory to the routed gathers,
which no lemma does yet.

## Main definitions

* `Schedule.SlotHandoff.PrefixHandoff.JoinReadsFolds`
* `Schedule.SlotHandoff.PrefixHandoff.JoinReadsJoined`
* `Schedule.SlotHandoff.PrefixHandoff.PortedExitHonest`

## Main results

* `Schedule.SlotHandoff.PrefixHandoff.joinInputReadsBatch_of_registered`: the three facts, a
  registration with the handoff's gathers and gathers that fit the exit give
  `JoinInputReadsBatch`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive
open Verifier.Transcript (F128)
open Spec.Full.Epoch1 (Shape)
open BinaryJoltQed.Piop.Binary (PortedClaims)
open BinaryJoltQed.Piop.Keccak.Link (LocalLogsOf)
open Ledger.Full (KeccakShape)
open Router.Cycles
open Router.Slots.Virtual (honestPortFields)

variable {s : Shape} (admitted : s.IndexCompatible) {keccak : KeccakShape}
  (hlogs : LocalLogsOf keccak s.records) (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
  (config : BinaryJoltQed.Piop.Memory.Read.ReadConfig) (sameT : config.logT = s.logT)
  {I σ : Type} {d : Schedule.CycleJoinStage I (committedBundle s) σ}
  (p : Schedule.SlotHandoff.PrefixHandoff d)
  (sent : d.link.Pre → PortedClaims
    (committedInventory admitted hlogs mirrors config sameT).providerCount)
  (reported : d.host.Joined → PortedClaims
    (committedInventory admitted hlogs mirrors config sameT).providerCount)
  (reported_after : ∀ u out (data : (committedBundle s).Data) tr,
    reported ((d.link.after u out).eval data tr).2.1 = sent u)

/-- **The join reads the slot batch's five folds.** At every stored output `u`, true join input
claims make the native folds of every batch output stored as `u` true under the handoff's
routing. Unproved here: the join stage of the full configuration is abstract, and the claim says
that its native routers are the five routers at the slot point and outer cycle point of the
stored output.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs:430` (`RouterSession::read_cycles`) -/
def Schedule.SlotHandoff.PrefixHandoff.JoinReadsFolds : Prop :=
  ∀ u data, d.stage.InputHolds (d.link.statement u) data →
    ∀ y sigma lambdas out, p.toPre y sigma lambdas out = u →
      (out.toOutput, data) ∈ Router.Slots.outputLanguage p.routing

/-- **The join reads the joined member of a registration.** At every stored output `u` with
true join input claims, the registration `regOf` at the outer output and the gather draw splits
the pending claim of every batch output stored as `u`, and the joined claim is its sum over the
cycle cube. Unproved here: the join stage of the full configuration is abstract, and the claim
says that its joined member is the registration's.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:62-90` (`Pending::split`),
`crates/binary-jolt-verifier/src/verifier/lanes.rs:213` (`RouterSession::cycle_batch`) -/
def Schedule.SlotHandoff.PrefixHandoff.JoinReadsJoined {families : Join.Families}
    (regOf : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) →
      Join.Registered (committedBundle s) d.view.logT families) : Prop :=
  ∀ u data, d.stage.InputHolds (d.link.statement u) data →
    ∀ y sigma lambdas out, p.toPre y sigma lambdas out = u →
      ∃ joined, (regOf y sigma lambdas).ofOutput out = some joined ∧
        Join.claimValue joined = Hosted.cubeSum (Join.joinSummand d.view.logT joined data)

/-- **True ported exit claims are the honest port fields.** At every stored output `u` whose
ported claims hold (the memory claim is the readers' old words and each increment claim is its
provider's increment part), every batch output stored as `u` carries the honest port fields:
$\alpha$ times the routed sums of the handoff's gathers at $r_{\mathrm{bit}}$, memory target
first. Unproved here: it says that the claims sent before the join are the output's port fields
and that the port inventory's old-word and increment weights are the gathers' memory and
increment products.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs:39-43` (`PortExit`),
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:227` (`PortView::includes`) -/
def Schedule.SlotHandoff.PrefixHandoff.PortedExitHonest : Prop :=
  ∀ u data, (d.link.portedExit (committedInventory admitted hlogs mirrors config sameT)
      sent reported reported_after).Holds (sent u) data →
    ∀ y sigma lambdas out, p.toPre y sigma lambdas out = u →
      out.port = honestPortFields d.view.logT (p.gathersOf y sigma lambdas) p.exit out.alpha
        out.prefixPoint data

/-- **A true join input gives a true slot batch output, at a registration.** Let the
registration `regOf` at each outer output and gather draw have the handoff's gathers, and let
those gathers fit the exit shape. Then the join reading the folds and the joined member, and the
ported exit giving the honest port fields, make the batch output true
(`registered_output_of_sums`). -/
theorem Schedule.SlotHandoff.PrefixHandoff.joinInputReadsBatch_of_registered
    {families : Join.Families}
    (regOf : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) →
      Join.Registered (committedBundle s) d.view.logT families)
    (gathers : ∀ y sigma lambdas, (regOf y sigma lambdas).gathers = p.gathersOf y sigma lambdas)
    (fits : ∀ y sigma lambdas, ∀ g ∈ p.gathersOf y sigma lambdas, g.Fits p.exit)
    (folds : p.JoinReadsFolds) (joined : p.JoinReadsJoined regOf)
    (ports : p.PortedExitHonest admitted hlogs mirrors config sameT sent reported
      reported_after) :
    p.JoinInputReadsBatch admitted hlogs mirrors config sameT sent reported reported_after := by
  intro u data held y sigma lambdas out stored
  obtain ⟨j, split, joint⟩ := joined u data held.1 y sigma lambdas out stored
  have fit : ∀ g ∈ (regOf y sigma lambdas).gathers, g.Fits p.exit := by
    rw [gathers]
    exact fits y sigma lambdas
  have honest : out.port = honestPortFields d.view.logT (regOf y sigma lambdas).gathers p.exit
      out.alpha out.prefixPoint data := by
    rw [gathers]
    exact ports u data held.2 y sigma lambdas out stored
  have h := registered_output_of_sums (domain := ⟨d.view.logT⟩) (regOf y sigma lambdas)
    p.routing out data (folds u data held.1 y sigma lambdas out stored) split joint fit honest
  rwa [gathers] at h

end BinaryJoltQed.Piop.Composition.Full
