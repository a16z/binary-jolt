import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Compose
import BinaryJoltQed.Piop.Composition.Full.Interface.Host

/-!
# The schedule as the verifier of a host

The add-on interface states every add-on against a `Host`: the objects of the whole verifier,
then its verifier fields. This file makes the schedule of `Schedule/Compose.lean` into the
verifier fields of a host.

## The objects come from elsewhere

A host extends `HostObjects`: the instances, the committed oracles, the routes, the transcript,
the draws, the core identities, the decoded run, the admitted descriptor and the table of
`reduce.cycles`. The full instance and relation supply them. The verifier fields are the wire,
its uniform draws, the verifier, the ledger, the slot rows and the honest view. The schedule
supplies the wire, the draws and the verifier.

`Host.scheduled` therefore takes a host `H`, keeps its objects, ledger, slot rows and honest
view, and replaces its wire and verifier. An add-on's slots take only the objects, so slots over
`H` also serve the result. This is how the schedule avoids defining the host in terms of itself.

## Two laws stay premises

The host's laws `wire_priced` and `remaining_public` are premises of `Host.scheduled`. The first
says that the ledger of `H` prices every challenge of the full wire. It needs the map from a
shape to the ledger's shape, which the ledger package defines. The second says that the route
changes no public step. It needs that law of every stage.

The error of each challenge is no field. The interface reads it from the ledger by position
(`Host.error`), so it is that of `H.schedule` on the full wire (`Host.scheduled_error`).

## The verifier is the schedule by definition

The verifier of the scheduled host is the composition of the stage table (`fullRemaining`). So
the add-ons' exchanges sit in it in the order of the stage list, by definition. No path-level
statement about the verifier is needed for that.

## The order of the add-on stages

The stages run in Rust's order, not in the order of the `Addon` enumeration. That enumeration
lists Zbc, Xgf128, Xkeccak and Xbigint, but it is only an index. Rust runs the add-on stages so.

1. Before `spartan.outer`, Xbigint runs first: its front, then its registration. The Keccak chain
   and its RAM gathers follow.
   `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_router`),
   `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:159` (`verify_native_stream`).
2. Inside `spartan.outer` and before `router.slots`, the GF product comes before the carry-less
   product. `crates/binary-jolt-verifier/src/stages/hosted/gf.rs:18` (`rounds`).
3. After `router.cycles`, the Xbigint records come before the product reads.
   `crates/binary-jolt-verifier/src/verifier/lanes.rs:461` (`RegisteredBigint::prepare`).
4. Before `memory.bytecode`, the Keccak record phase comes before the product preparation.
   `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:100` (`draw_records`).

`Schedule/Order.lean` lists every stage in this order, with its Rust line.

## Routes

A route steers only the honest prover. The schedule's steps serve an instance paired with a
route, so a route enters the runs but never the wire.

## Main definitions

* `Step.ofScript`: a script that keeps the committed oracles, as a step.
* `Host.scheduled`: the host whose verifier is the full schedule.

## Main results

* `Host.scheduled_wire`, `Host.scheduled_remaining`: the wire and the verifier are the schedule's.
* `Host.scheduled_objects`: the objects and the ledger are those of the host supplied.
* `Host.scheduled_error`: the error of each challenge is read from that ledger.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape)

namespace Schedule

variable {I : Type} {B : OracleBundle} {σ Y : Type}

/-- **A script that keeps the committed oracles, as a step.** The script runs on the wire `p`
and returns a value of type `Y`. The step then merges that value into the value it passes on.
`crates/binary-jolt-verifier/src/grinding/phase.rs:13` (`PhaseSite`) -/
def Step.ofScript (p : OracleProtocolSpec) [u : Choreo.HasUniformChallenges p]
    (script : I → σ → Choreo .oracle (.base B) B Unit Unit Y p) (merge : σ → Y → σ) :
    Step I B σ where
  wire q := FreeM.append p fun _ => q
  uniform q h := @Choreo.HasUniformChallenges.append p (fun _ => q) u fun _ => h
  run i x _ k := (script i x).bind fun y => k (merge x y)

end Schedule

open Schedule

namespace Host

/-- **The host whose verifier is the full schedule.** The objects, the ledger, the slot rows and
the honest view are those of `H`. At each shape `s`, the schedule reads the derived facts
`facts s`, the host batches `batches s` and the extensions `ext s`. Its steps serve a route
paired with an instance.

* `wire s` is the full wire, and `remaining s r i` the full verifier at the route `r`.
* `priced` says that the ledger of `H` prices every challenge of the full wire.
* `routeFree` says that the route changes no public step of the full verifier.

`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
def scheduled (H : Host) (σ : Type) (facts : Shape → DerivedFacts)
    (batches : ∀ s, HostBatches (H.Route s × H.Instance s) (H.Bundle s) σ)
    (ext : ∀ s, Extensions (H.Route s × H.Instance s) (H.Bundle s) σ)
    (priced : ∀ s, PricedBy (H.schedule s) (fullWire (facts s) s (batches s) (ext s)))
    (routeFree : ∀ s r i, (fullRemaining (facts s) s (batches s) (ext s) (r, i)).toPublic =
      (fullRemaining (facts s) s (batches s) (ext s) (H.defaultRoute s, i)).toPublic) :
    Host where
  toHostObjects := H.toHostObjects
  wire s := fullWire (facts s) s (batches s) (ext s)
  wireUniform s := fullWireUniform (facts s) s (batches s) (ext s)
  remaining s r i := fullRemaining (facts s) s (batches s) (ext s) (r, i)
  remaining_public := routeFree
  schedule := H.schedule
  wire_priced := priced
  slotEvents := H.slotEvents
  slotEvents_infix := H.slotEvents_infix
  HonestView := H.HonestView
  honestView_exists := H.honestView_exists

variable (H : Host) (σ : Type) (facts : Shape → DerivedFacts)
  (batches : ∀ s, HostBatches (H.Route s × H.Instance s) (H.Bundle s) σ)
  (ext : ∀ s, Extensions (H.Route s × H.Instance s) (H.Bundle s) σ)
  (priced : ∀ s, PricedBy (H.schedule s) (fullWire (facts s) s (batches s) (ext s)))
  (routeFree : ∀ s r i, (fullRemaining (facts s) s (batches s) (ext s) (r, i)).toPublic =
    (fullRemaining (facts s) s (batches s) (ext s) (H.defaultRoute s, i)).toPublic)

/-- The wire of the scheduled host is the full wire. -/
theorem scheduled_wire (s : Shape) :
    (H.scheduled σ facts batches ext priced routeFree).wire s =
      fullWire (facts s) s (batches s) (ext s) :=
  rfl

/-- The verifier of the scheduled host is the full verifier, at the given route. -/
theorem scheduled_remaining (s : Shape) (r : H.Route s) (i : H.Instance s) :
    (H.scheduled σ facts batches ext priced routeFree).remaining s r i =
      fullRemaining (facts s) s (batches s) (ext s) (r, i) :=
  rfl

/-- **The scheduled host has the objects and the ledger of `H`.** So an add-on's slots over the
objects of `H` read the same objects in the scheduled host, and its rows sit in the same
ledger. -/
theorem scheduled_objects :
    let G := H.scheduled σ facts batches ext priced routeFree
    G.toHostObjects = H.toHostObjects ∧ G.schedule = H.schedule ∧ G.slotEvents = H.slotEvents :=
  ⟨rfl, rfl, rfl⟩

/-- **The error of each challenge of the scheduled host** is read from the ledger of `H`, by
position on the full wire. -/
theorem scheduled_error (s : Shape) :
    (H.scheduled σ facts batches ext priced routeFree).error s =
      ledgerError (H.schedule s) (fullWire (facts s) s (batches s) (ext s)) :=
  rfl

end Host

end BinaryJoltQed.Piop.Composition.Full
