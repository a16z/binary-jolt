import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Epoch1.Proofs.Transport.Reader
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Input
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Arithmetic
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Front
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Local.Play
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Provider
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RoutedProver

/-!
# Completeness of the reserved branch

Two statements give the result. `local_complete` is perfect completeness at the stored
cycles. `decision_transport` says that the public decision ignores the pointer and the route.
The prover of `binaryJoltReduction` reads the cycles from the sheets it sends. It therefore plays
the local reduction at those cycles against the public verifier.

The proof of `local_complete` first attaches the policy sheets. Acceptance by the public
verifier then reduces to acceptance of each supported play of the selected reader. The play
in `Local/Play.lean` follows the reports that the honest prover returns through the reserved
wire.

## Main results

* `local_complete`: `ReservedLocalComplete`.
* `decision_transport`: `ReservedDecisionTransport`.
* `binaryJoltReduction_runOutcome_eq`: the routed and local plays agree.
* `policy_complete`: `ReservedPolicyComplete`.
* `ladder_complete`: `ReservedComplete`.
-/

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedCompleteness

open Interactive Interaction OracleComp Verifier.Transcript
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open CrossingRegistration
open private attach_reserved from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Local.Prefix
open private play from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Local.Play
open private RoutedProver.run_congr from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RoutedProver

/-- **Completeness at the stored cycles.** Every run of `PublicVerifier.run π ρ` accepts on
an honest input whose active cycles agree with `π` and `ρ`.

The prefix `attach_reserved` attaches the policy sheets. It reduces acceptance to every
supported play of the selected reader on those sheets. Then `play` shows that each such play
accepts, in three parts.
* `supported` in `Local/Run.lean` passes the BitZ front, the sparse draw and the joint outer
  batch with the honest reports. It then passes coverage and the grouped slot prefix, up to the
  registered cycle batch. The pointer premise comes from `NamesCycles`.
* `LocalResume.resume` carries the record evidence through the two memory batches.
  `LocalRead.input` gives the memory input at the cycle return.
* `LocalBytecode.complete` gives every input of the final reduction.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem local_complete : ReservedLocalComplete := by
  intro s on policy π ρ
  refine attach_reserved π ρ on policy ?_
  intro i w input names k
  exact play i (⟨⟩, w) ρ k (input.commitment ⟨⟩) names

/-- **The public decision ignores the pointer and the route.** The verifier reads the reported
weights and the registered sources. It never reads the record table or the route.

`PublicVerifier.decisionOn_run_eq_defaultRun` proves this on both branches. Its proof compares
the two sparse reports, which share one packed input `PublicVerifier.input on i`.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
theorem decision_transport : ReservedDecisionTransport :=
  fun _ _ π ρ i d tr => PublicVerifier.decisionOn_run_eq_defaultRun π ρ i d tr

variable {s : Shape}

/-- **The routed play is the local play at the sheets' cycles.** Take the reduction of
`PublicVerifier.run` at the cycles of `w`. On the reserved branch it has the same outcome
distribution as `binaryJoltReduction s`. Both use the same prover, and their verifiers decide
alike. -/
theorem binaryJoltReduction_runOutcome_eq (on : s.placement.integer ≠ none) (i : Instance s)
    (d : OracleBundle.empty.Data) (w : s.Sheets) :
    (binaryJoltReduction s).runOutcome i d w =
      (Choreo.oracleReduction
        (PublicVerifier.run (honestPointer i w) (RunSlots.routeAt i w))).runOutcome i d w :=
  RoutedProver.run_congr _ _ i d w rfl fun tr =>
    (decision_transport s on (honestPointer i w) (RunSlots.routeAt i w) i d tr).symm

/-- **Completeness with an M reservation for every capacity policy.** The local statement at
the cycles of each input gives zero error, through `binaryJoltReduction_runOutcome_eq`.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round` -/
theorem policy_complete : ReservedPolicyComplete := by
  intro s on policy oracle
  rintro ⟨i, d⟩ w input
  have named : NamesCycles i w (honestPointer i w) (RunSlots.routeAt i w) :=
    ⟨fun _ _ => rfl, fun _ _ _ _ => rfl⟩
  have atCycles :=
    (local_complete s on policy (honestPointer i w) (RunSlots.routeAt i w)).completeness
      oracle (i, d) w ⟨input, named⟩
  dsimp only at atCycles ⊢
  rw [binaryJoltReduction_runOutcome_eq on i d w]
  exact atCycles

/-- **Completeness with an M reservation.** The ladder policy gives the honest prover inputs.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
theorem ladder_complete : ReservedComplete := by
  intro s on oracle
  simpa only [Policy.input_ladder] using policy_complete s on .ladder oracle

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedCompleteness
