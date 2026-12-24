import BinaryJoltQed.Piop.Composition.Defs.Epoch1.Honest
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.AlignedSupport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.VerifierAttachment

/-!
# Completeness statements without an M reservation

These statements cover every epoch-1 shape whose placement reserves no M table, with
any number of active crossing loads and stores. An active crossing record of family `f`
is one whose rank is below the census count `(i.frame.census f).live`.

The public verifier `PublicVerifier.run π ρ` takes a fixed crossing route `ρ` before it
sees any message. Its checks do not depend on `ρ`. The bundled honest prover of that
script, however, registers each active crossing record at the cycle that `ρ` names. When
`ρ` disagrees with the committed cycle of an active record, the registered weight lands on
the wrong cycle. The slot claim can then be false, and the slot sumcheck can reject. A
zero trace coefficient or equal source words at the two cycles can hide the error. The
sufficient condition proved here is that `ρ` names the committed cycle of every active
record. `LiveRouteComplete` therefore restricts the bundled pair to such inputs.

The Rust prover reads the crossing cycles from the witness, and `routedReduction` models
that prover. Its prover runs the bundled prover at the route `RunSlots.routeAt i w` of
the sheets `w` that it sends. Its verifier is the public verifier `PublicVerifier.run π ρ`.

## Main definitions

* `routedProver`, `routedReduction`, `defaultRoutedReduction`: the witness-routed pair.
* `RoutedComplete`: zero completeness error of `routedReduction` for every policy.
* `RoutedLadderComplete`: the same for the default verifier and the ladder input.
* `LiveRouteComplete`: zero completeness error of the bundled pair on the policy inputs
  whose active cycles the fixed route names.

The proofs are in `Proofs/Honest/Epoch1/Live/Complete.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Unreserved

open Interactive Interaction OracleComp
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open CrossingRegistration
open UnreservedVerifier (Route zeroRoute Live)

variable {s : Shape}

/-- **The witness-routed prover.** On instance `i` and sheets `w`, it runs the honest
prover of the public script at the crossing route `RunSlots.routeAt i w`. That route
names the cycle of each active crossing record in `w`.

In Lean, `Choreo.oracleProver` extracts the prover of a bundled script. The argument
`π` is the M pointer of the script, which this branch does not read.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
def routedProver (π : ℕ → ℕ) :
    OracleProver (PublicVerifier.spec s) (Instance s) .empty s.Sheets Unit .empty Unit :=
  fun i d w => Choreo.oracleProver (PublicVerifier.run π (RunSlots.routeAt i w)) i d w

/-- **The witness-routed reduction.** The prover is `routedProver π`, and the verifier is
the public verifier at the fixed crossing route `ρ`. The verifier never sees the prover's
route.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def routedReduction (π : ℕ → ℕ) (ρ : Route) :
    OracleReduction (PublicVerifier.spec s) (Instance s) .empty s.Sheets Unit .empty Unit where
  prover := routedProver π
  verifier := Choreo.oracleVerifier (PublicVerifier.run π ρ)

/-- The witness-routed reduction whose verifier is `PublicVerifier.defaultRun`. -/
abbrev defaultRoutedReduction :
    OracleReduction (PublicVerifier.spec s) (Instance s) .empty s.Sheets Unit .empty Unit :=
  routedReduction (fun _ => 0) zeroRoute

/-- The verifier of `defaultRoutedReduction` is that of the default public script. -/
theorem defaultRoutedReduction_verifier :
    (defaultRoutedReduction (s := s)).verifier =
      Choreo.oracleVerifier (PublicVerifier.defaultRun (s := s)) :=
  rfl

/-- **Completeness of the witness-routed pair for every policy.** If the shape reserves no
M table, the witness-routed reduction has completeness error zero. This holds for every M
pointer `π`, crossing route `ρ`, capacity policy and stateful challenge oracle. The
inputs are all honest inputs of the policy, with any number of active crossings.

In Lean, `Policy.Input policy i w` says that `w` encodes a halting run of instance `i`
under the header of `policy`. The output relation is `Set.univ`. Success therefore means
that the verifier accepts and returns the prover's claim.

The premise `s.placement.integer = none` selects the branch without an M table. -/
def RoutedComplete (s : Shape) : Prop :=
  s.placement.integer = none →
    ∀ (π : ℕ → ℕ) (ρ : Route) (policy : CapacityPolicy)
      (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (PublicVerifier.spec s))),
      (routedReduction π ρ).completeness oracle
        {x | Policy.Input policy x.1.1 x.2} Set.univ 0

/-- **Ladder completeness of the default witness-routed pair.** Without an M table, the
witness-routed prover against `PublicVerifier.defaultRun` has completeness error zero.
This holds on every input of `HonestProverInput`.

In Lean, `HonestProverInput i w` is the honest input at the ladder policy, including the
trace exponent check.

The premise `s.placement.integer = none` selects the branch without an M table. -/
def RoutedLadderComplete (s : Shape) : Prop :=
  s.placement.integer = none →
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (PublicVerifier.spec s)),
      (defaultRoutedReduction (s := s)).completeness oracle
        {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ 0

/-- **Completeness of the bundled pair where the route is correct.** Without an M table,
the bundled pair of `PublicVerifier.run π ρ` has completeness error zero. This holds on
each honest input of `policy` whose active crossing cycles `ρ` names.

In Lean, the input set pairs `Policy.Input policy i w` with `Live i w ρ`. The latter says
that `ρ f g = RunSlots.routeAt i w f g` for every family `f` and active rank `g`. It holds
for every route when no crossing record is active.

The premise `s.placement.integer = none` selects the branch without an M table. The input
condition `Live` is the sufficient condition proved here. Without it a wrong route can
make the slot claim of the bundled prover false. A single route need not suit every
input, since two honest sheets can order the same crossings differently. -/
def LiveRouteComplete (s : Shape) : Prop :=
  s.placement.integer = none →
    ∀ (π : ℕ → ℕ) (ρ : Route) (policy : CapacityPolicy)
      (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (PublicVerifier.spec s))),
      (Choreo.oracleReduction (PublicVerifier.run (s := s) π ρ)).completeness oracle
        {x | Policy.Input policy x.1.1 x.2 ∧ Live x.1.1 x.2 ρ} Set.univ 0

end BinaryJoltQed.Piop.Composition.Epoch1.Unreserved
