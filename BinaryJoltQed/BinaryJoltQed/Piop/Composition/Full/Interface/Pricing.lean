import BinaryJoltQed.Piop.Ledger.Defs.Full.Events
import BinaryJoltQed.Piop.Router.Slots.Proofs.Certificates

/-!
# Pricing the challenges of a protocol by a ledger

The ledger lists the priced challenges of the verifier in transcript order. This file ties the
challenge nodes of a protocol spec to that list by position. The `k`-th challenge on any path of
the protocol takes the `k`-th priced node of the ledger. A protocol is priced by a list of events
when every challenge has a node at its position. Its error per node is then read off the ledger.

## Main definitions

* `challengeIndex`: the number of challenges above a node on its path.
* `ledgerNodes`: the priced nodes of a list of events, in order.
* `PricedBy`: every challenge of a protocol has a ledger node at its position.
* `ledgerError`: the error of each challenge, read from its ledger node.

## Main results

* `pricedBy_nil_iff`: the empty list prices exactly the protocols without challenges.
* `pricedBy_done`: the empty protocol is priced by every list.
-/

noncomputable section

universe uA u

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor Interaction.TwoParty.Lens
open Router.Slots (Errors)
open scoped ENNReal

/-- **The position of a node among the challenges of its path.** It counts the challenge nodes
strictly above the node. The first challenge of every path has index zero.

Read `challengeIndex roles p n` by recursion on the node. At the root the count is zero. Below a
move, the count grows by one when the move is a challenge. -/
def challengeIndex {P : PFunctor.{uA, u}} (roles : PFunctor.Lens P rolePoly.{u}) :
    (p : FreeM P PUnit.{u + 1}) → Interactive.Node p → ℕ
  | .pure _, n => n.elim
  | .liftBind _ _, .inl _ => 0
  | .liftBind a next, .inr ⟨b, n⟩ =>
    open Classical in
    (if owner roles a = .receiver then 1 else 0) + challengeIndex roles (next b) n

/-- The priced nodes of a list of full ledger events, in transcript order.
`crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
def ledgerNodes (events : List Ledger.Full.Event) : List Ledger.Full.Node :=
  events.flatMap Ledger.Full.Event.nodes

/-- **The events price every challenge of the protocol.** The `k`-th challenge on every path has
a ledger node at position `k`.

An active exchange cannot pass with an empty list: its first challenge needs a node. A missing
or extra draw moves every later challenge onto a node of another site. -/
def PricedBy (events : List Ledger.Full.Event) (p : OracleProtocolSpec) : Prop :=
  ∀ n : ChallengeNode oracleRoles p,
    challengeIndex oracleRoles p n.1 < (ledgerNodes events).length

/-- **The error of each challenge, read from the ledger.** A challenge takes the error of the
node at its position. A challenge past the end of the list takes error `⊤`. `PricedBy` rules
that out. -/
def ledgerError (events : List Ledger.Full.Event) (p : OracleProtocolSpec) : Errors p :=
  fun n => (((ledgerNodes events)[challengeIndex oracleRoles p n.1]?).map
    (·.charge.error)).getD ⊤

/-- **The empty list prices exactly the protocols without challenges.** This is the check that
an add-on with an active exchange and no ledger row fails. -/
theorem pricedBy_nil_iff (p : OracleProtocolSpec) :
    PricedBy [] p ↔ IsEmpty (ChallengeNode oracleRoles p) := by
  simp only [PricedBy, ledgerNodes, List.flatMap_nil, List.length_nil, Nat.not_lt_zero]
  exact ⟨fun h => ⟨fun n => h n⟩, fun h n => h.false n⟩

/-- The empty protocol has no challenge, so every list prices it. -/
theorem pricedBy_done (events : List Ledger.Full.Event) :
    PricedBy events OracleProtocolSpec.done :=
  fun n => (show PEmpty from n.val).elim

end BinaryJoltQed.Piop.Composition.Full
