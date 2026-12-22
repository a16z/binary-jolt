import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Live.Complete
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Complete

/-!
# Completeness of the epoch-1 PIOP on both branches

The placement of a shape selects one of two branches before any message. Without an M
reservation, `Unreserved.RoutedComplete` and `Unreserved.RoutedLadderComplete` give
completeness of `Unreserved.defaultRoutedReduction`. With a reservation,
`ReservedCompleteness.ReservedPolicyComplete` and `ReservedCompleteness.ReservedComplete` give
completeness of `ReservedCompleteness.routedReduction`. This module shows that both reductions
are `binaryJoltReduction` on their branch, and joins the two branches.

The honest prover `binaryJoltProver` runs `PublicVerifier.run` at the M pointers and the
crossing route that it reads from its sheets. The prover of `ReservedCompleteness.routedReduction`
reads the same values. The two reductions therefore agree by definition. The prover of
`Unreserved.defaultRoutedReduction` runs at the zero M pointer instead. Without a reservation
the verifier never reads the M pointer. The two provers therefore also agree.

## Main results

* `PublicVerifier.run_pointer_off`: without a reservation, `PublicVerifier.run` does not depend
  on the M pointer.
* `binaryJoltReduction_eq_defaultRouted`: the reduction without a reservation.
* `binaryJoltReduction_eq_reservedRouted`: the reduction with a reservation.
* `policyComplete`: zero completeness error for every capacity policy.
* `complete`: zero completeness error on the inputs with the ladder header.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PublicVerifier

open Spec.Epoch1 (Shape)
open UnreservedVerifier (Route)
open private Branch Branch.scripts branch_off from
  BinaryJoltQed.Piop.Composition.Defs.Epoch1.PublicVerifier

variable {s : Shape}

/-- Two equal branches give the same verifier at two M pointers if one of them does. -/
private theorem scripts_pointer {a b : Branch s} (same : a = b) (π π' : ℕ → ℕ) (ρ : Route)
    (atB : Branch.scripts b π ρ = Branch.scripts b π' ρ) :
    Branch.scripts a π ρ = Branch.scripts a π' ρ := by
  cases same
  exact atB

-- CHECK: crates/binary-jolt-verifier/src/bitz/front.rs::empty_front
/-- **Without an M reservation the verifier ignores the M pointer.** Fix a crossing route `ρ`.
The verifiers at the M pointers `π` and `π'` are one script.

Read `run π ρ` as the whole verifier at pointers `π` and route `ρ`. The premise `off` selects
the branch without an M table. That branch runs `UnreservedVerifier.remaining`, which takes
no M pointer.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
theorem run_pointer_off (off : s.placement.integer = none) (π π' : ℕ → ℕ) (ρ : Route) :
    run (s := s) π ρ = run π' ρ := by
  show SheetExtraction.withSheets (remaining π ρ) = SheetExtraction.withSheets (remaining π' ρ)
  exact congrArg _ (scripts_pointer (branch_off off) π π' ρ rfl)

end BinaryJoltQed.Piop.Composition.Epoch1.PublicVerifier

namespace BinaryJoltQed.Piop.Composition.Epoch1.Completeness

open Interactive Interaction OracleComp
open Spec.Epoch1 (Shape CapacityPolicy)
open CrossingRegistration
open UnreservedVerifier (zeroRoute)

variable {s : Shape}

-- CHECK: crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles
/-- **The reduction without an M reservation.** On this branch `binaryJoltReduction s` is the
witness-routed reduction `Unreserved.defaultRoutedReduction`.

Both verifiers are the verifier of `PublicVerifier.defaultRun`. Both provers read the crossing
route from the sheets. They differ only in the M pointer, which this branch never reads
(`PublicVerifier.run_pointer_off`). The premise `off` selects the branch without an M table.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
theorem binaryJoltReduction_eq_defaultRouted (off : s.placement.integer = none) :
    binaryJoltReduction s = Unreserved.defaultRoutedReduction (s := s) := by
  have prover : binaryJoltProver s = Unreserved.routedProver (s := s) (fun _ => 0) := by
    funext i d w
    change Choreo.oracleProver (PublicVerifier.run (honestPointer i w) (RunSlots.routeAt i w))
        i d w =
      Choreo.oracleProver (PublicVerifier.run (fun _ => 0) (RunSlots.routeAt i w)) i d w
    rw [PublicVerifier.run_pointer_off off (honestPointer i w) (fun _ => 0)]
  unfold binaryJoltReduction Unreserved.defaultRoutedReduction Unreserved.routedReduction
  rw [prover]
  rfl

-- CHECK: crates/binary-jolt-prover/src/bitz/bridge/committed.rs::unified_pointers
/-- **The reduction with an M reservation.** `binaryJoltReduction s` is the reduction
`ReservedCompleteness.routedReduction` by definition. Both provers read the M pointers and the
crossing route from the sheets. Both verifiers are the verifier of `PublicVerifier.defaultRun`.
`crates/binary-jolt-prover/src/bitz/bridge/committed.rs::unified_pointers` -/
theorem binaryJoltReduction_eq_reservedRouted :
    binaryJoltReduction s = ReservedCompleteness.routedReduction (s := s) :=
  rfl

-- CHECK: crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round
/-- **Completeness for every capacity policy.** For every shape, policy and stateful challenge
oracle, `binaryJoltReduction s` has completeness error zero on the inputs of the policy.

Read `Policy.Input policy i w` as a halting Sail run of instance `i` under the header of
`policy`, encoded in the sheets `w`. The proof splits on the placement. Without an M table,
`Unreserved.RoutedComplete` applies. With one, `ReservedCompleteness.ReservedPolicyComplete`
applies.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round` -/
theorem policyComplete (s : Shape) (policy : CapacityPolicy)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltProtocolSpec s))) :
    (binaryJoltReduction s).completeness oracle
      {input | Policy.Input policy input.1.1 input.2} Set.univ 0 := by
  by_cases off : s.placement.integer = none
  · rw [binaryJoltReduction_eq_defaultRouted off]
    exact LiveComplete.routed_complete off (fun _ => 0) zeroRoute policy oracle
  · rw [binaryJoltReduction_eq_reservedRouted]
    exact ReservedCompleteness.policy_complete s off policy oracle

-- CHECK: crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records
/-- **Completeness at the ladder header.** For every shape and stateful challenge oracle,
`binaryJoltReduction s` has completeness error zero on the inputs of `HonestProverInput`.

Read `HonestProverInput i w` as the honest input at the ladder policy, with the trace exponent
check of the sheets. The proof splits on the placement as `policyComplete` does.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
theorem complete (s : Shape)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltProtocolSpec s))) :
    (binaryJoltReduction s).completeness oracle
      {input | Nonempty (HonestProverInput input.1.1 input.2)} Set.univ 0 := by
  by_cases off : s.placement.integer = none
  · rw [binaryJoltReduction_eq_defaultRouted off]
    exact LiveComplete.routedLadder_complete off oracle
  · rw [binaryJoltReduction_eq_reservedRouted]
    exact ReservedCompleteness.ladder_complete s off oracle

end BinaryJoltQed.Piop.Composition.Epoch1.Completeness
