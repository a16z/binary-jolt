import BinaryJoltQed.Piop.Composition.Epoch1.Statements

/-!
# Completeness and knowledge soundness of the epoch-1 PIOP for every configuration in scope

These are the primary guarantees of the epoch-1 protocol `binaryJoltReduction`. A shape is
in scope when its configuration is RV64I, RV64IM, RV64I_Zicclsm or RV64IM_Zicclsm. One
verifier serves all four. The statements of `Composition/Epoch1/Statements.lean` are their
specialization to mask 3. The relations are unchanged: `HonestProverInput` specifies
completeness, and `Spec.Epoch1.HaltingSailRun` specifies soundness.

## Main results

* `BinaryJoltComplete` requires zero completeness error for every challenge oracle.
* `BinaryJoltPolicyComplete` is completeness for every capacity policy, with the header that
  the policy gives.
* `BinaryJoltRbrKnowledgeSound` covers every shape in scope.
* `BinaryJoltPathErrorLe` bounds the sum of the errors along each path by the ledger total.

`Configured/Epoch1/Proofs/Statements.lean` states these as theorems.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.Epoch1

open Interactive Interaction PFunctor.FreeM
open Spec.Epoch1 (Shape CapacityPolicy)
open Composition.Epoch1 (binaryJoltProtocolSpec)

-- CHECK: crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records
/-- **Completeness for every configuration in scope.** For every shape in scope, the honest
prover succeeds with probability one on every honest input.

Read the statement as ArkLib completeness with error zero for every stateful challenge
oracle. The input relation holds when some step count gives an `HonestProverInput`. This
is a halting Sail run with its honest header under the ladder policy, encoded in the
sheets. `Set.univ` imposes no condition on the output. The honest prover
`binaryJoltProver` reads the cycles of the records from its sheets. When the protocol
samples a prime, the model uses the ideal prime sampler, which always returns a prime.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
def BinaryJoltComplete : Prop :=
  ∀ s : Shape, s.configuration.InScope = true →
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltProtocolSpec s)),
      (Composition.Epoch1.binaryJoltReduction s).completeness oracle
        {input | Nonempty (Composition.Epoch1.HonestProverInput input.1.1 input.2)} Set.univ 0

-- CHECK: crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations
/-- **Completeness for every capacity policy.** Fix a shape in scope and a capacity policy.
The honest prover succeeds with probability one on every input of that policy.

Read `Policy.Input p` as the input relation of the policy. It holds for a halting Sail run,
the header that `p` gives for it, and an honest encoding in the sheets. A policy may reserve
more capacity than the ladder, but only through the header that it gives. `BinaryJoltComplete`
is the case of the ladder policy, which also checks the trace exponent of the sheets.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
def BinaryJoltPolicyComplete : Prop :=
  ∀ s : Shape, s.configuration.InScope = true → ∀ p : CapacityPolicy,
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltProtocolSpec s)),
      (Composition.Epoch1.binaryJoltReduction s).completeness oracle
        {input | Composition.Epoch1.Policy.Input p input.1.1 input.2} Set.univ 0

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- **Knowledge soundness for every configuration in scope.** Round-by-round knowledge
soundness (`BinaryJoltRbrKnowledgeSoundAt`) holds at every shape in scope. The theorem that
proves it assumes the published lower bound on the number of primes in each sampling
interval (`Integer.PublishedPrimeCountBound`).
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def BinaryJoltRbrKnowledgeSound : Prop :=
  ∀ s : Shape, s.configuration.InScope = true →
    Composition.Epoch1.BinaryJoltRbrKnowledgeSoundAt s

-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- **The path bound for every configuration in scope**. On every path through the protocol,
the challenge errors sum to at most the ledger total of the shape.

Read `path` as one path through the protocol tree, with every prover message chosen
adaptively. The ledger reads the configuration from the shape. The Rust verifier sets the
grinding bits of each squeeze phase from its own loss rule, not from the ledger. No theorem in
this development relates that rule to the ledger.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::price` -/
def BinaryJoltPathErrorLe : Prop :=
  ∀ s : Shape, s.configuration.InScope = true →
    ∀ path : Path (binaryJoltProtocolSpec s),
      ∑ node ∈ challengeNodesOn oracleRoles (binaryJoltProtocolSpec s) path,
        Composition.Epoch1.binaryJoltNodeError s node ≤ Composition.Epoch1.binaryJoltError s

end BinaryJoltQed.Piop.Composition.Configured.Epoch1
