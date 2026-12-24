import BinaryJoltQed.Piop.Composition.Epoch1.Path
import BinaryJoltQed.Piop.Composition.Epoch1.Proofs.Complete
import BinaryJoltQed.Piop.Composition.Epoch1.Proofs.Sound

/-!
# Security of the epoch-1 PIOP for every configuration in scope

The guarantees concern the epoch-1 protocol `binaryJoltReduction` for every configuration in
scope. Their statements are in `Composition/Configured/Epoch1/Statements.lean`. Each guarantee
holds for every shape. The proofs therefore do not use the scope premise.

* `Epoch1.Completeness` joins the two completeness branches of the placement.
* `Epoch1.Soundness` joins the two extraction branches.
* `Epoch1.PathBound` gives the path bound.

## Main results

* `binaryJolt_complete` gives perfect completeness with the ideal prime sampler.
* `binaryJolt_policyComplete` gives perfect completeness for every capacity policy.
* `binaryJolt_rbrKnowledgeSound` gives knowledge soundness against Sail.
* `binaryJolt_pathError_le` bounds the sum of the errors on each path.
-/

namespace BinaryJoltQed.Piop.Composition.Configured.Epoch1

-- CHECK: crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records
/-- For every configuration in scope, the prover with the ideal prime sampler always succeeds.
This holds on every honest table of a Sail run with its matching ladder header.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
theorem binaryJolt_complete : Configured.Epoch1.BinaryJoltComplete := by
  intro s _ oracle
  exact Composition.Epoch1.Completeness.complete s oracle

-- CHECK: crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations
/-- For every configuration in scope and every capacity policy, the prover with the ideal prime
sampler always succeeds on every input of that policy.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem binaryJolt_policyComplete : Configured.Epoch1.BinaryJoltPolicyComplete := by
  intro s _ policy oracle
  exact Composition.Epoch1.Completeness.policyComplete s policy oracle

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- For every configuration in scope, the verifier satisfies ArkLib's variant of round-by-round
knowledge soundness ([BCFW25], Definition 4.2) with the node errors `binaryJoltNodeError`.
The proof assumes the published lower bounds on prime counts in the sampling intervals.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem binaryJolt_rbrKnowledgeSound (primeCount : Integer.PublishedPrimeCountBound) :
    Configured.Epoch1.BinaryJoltRbrKnowledgeSound := by
  intro s _
  exact Composition.Epoch1.Soundness.rbrKnowledgeSound primeCount s

-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- For every configuration in scope, the node errors on every path sum to at most the ledger
total.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
theorem binaryJolt_pathError_le : Configured.Epoch1.BinaryJoltPathErrorLe :=
  Composition.Epoch1.PathBound.configured_binaryJoltPathErrorLe

end BinaryJoltQed.Piop.Composition.Configured.Epoch1
