import BinaryJoltQed.Piop.Composition.Full.Interface.Pricing
import BinaryJoltQed.Piop.Composition.Full.Interface.Run
import BinaryJoltQed.Piop.Composition.Full.Sound.BlockChain
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Table
import BinaryJoltQed.Piop.Router.Cycles.Defs.Join

/-!
# What every add-on reads from the whole verifier

An add-on, such as M or Xkeccak, adds instructions, records and checks to the verifier. It is
stated against objects that the whole verifier defines once for all configurations. These are
the full relation, the committed oracles, the verifier after the commitments and its ledger. They
also include the honest transcript, the run that the data encodes, and the identities that the
core of the verifier certifies.

This file collects those objects in two layers. `HostObjects` holds what add-on slots read: the
relation, the oracles, the threaded values and the core. `Host` adds the verifier, its wire,
its ledger and its honest run. A host whose verifier is a schedule of stages reads the add-ons'
slots, and the split keeps that definition from reading itself. Each field's docstring says which
part of the development supplies it. The laws tie the fields together: the verifier does not
depend on the prover's route, the ledger prices every challenge, an honest transcript always
continues, and the core turns valid add-on steps into the full relation.

## Main definitions

* `HostPosition`: the places of the verifier where add-ons read host values.
* `ExchangePosition`: the places where add-ons run exchanges of their own.
* `HostObjects`: the objects of the whole verifier that add-on slots read.
* `Host`: those objects with the verifier, its ledger and its honest run.
* `Host.error`: the error of each challenge of the verifier, read from the ledger.
* `Host.Block`: a soundness block of the verifier after the commitments.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction
open Spec.Full.Epoch1 (Shape Supplement HaltingRun)
open Schedule (Addon)
open Verifier.Transcript (F128)
open Integer.Bridge (wordBits)

/-- **A place in the verifier where add-ons read host values.** At each place the host draws
challenges or receives prover values. Add-ons read them through `Host.Draws`.

`beforeOuter` follows the arithmetic front. `outer` is `spartan.outer`. `beforeSlots` precedes
`router.slots`. `afterCycles` follows `router.cycles`. `bytecode` is the start of
`memory.bytecode`. `reduce` is `reduce.cycles`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:71` (`read_body`) -/
inductive HostPosition
  | beforeOuter
  | outer
  | beforeSlots
  | afterCycles
  | bytecode
  | reduce
  deriving DecidableEq, Repr

/-- **A place where an add-on runs an exchange of its own.** Each sits between two shared
batches. The ledger prices the exchange's draws at that place.
`crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
inductive ExchangePosition
  /-- After the arithmetic front, before `spartan.outer`. -/
  | beforeOuter
  /-- Before `router.slots`. -/
  | beforeSlots
  /-- After `router.cycles`. -/
  | afterCycles
  /-- At the start of `memory.bytecode`, before its batch. -/
  | beforeBytecode
  deriving DecidableEq, Repr

/-- **The objects of the whole verifier that every add-on reads.** The full relation, the
commitment phase and the core packages supply them. Add-on slots read only these fields.

Read the fields in three groups.
* The relation: the supplement `sup`, the oracles `Bundle`, the honest commitment `commit` and
  the prover's `Route`.
* The values threaded through the verifier: `Transcript`, `start` and `Draws`.
* What the core certifies and reads: `CoreIdentities`, `decodeRun`, `table` and the typed values
  that add-ons hand to the host.

The verifier itself is not here. A host built from a schedule of stages reads the add-ons' slots,
so the slots must not read the verifier. `Host` adds the verifier fields.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:71` (`read_body`) -/
structure HostObjects where
  /-- The record typing and committed tables of the full relation. The full relation supplies
  it. -/
  sup : Supplement
  /-- The committed oracles of a shape. The commitment phase supplies them. -/
  Bundle : Shape → OracleBundle
  /-- The honest commitment of an instance and witness. The commitment phase supplies it. -/
  commit : (s : Shape) → FullInstance sup s → Spec.Full.Epoch1.Witness s → (Bundle s).Data
  /-- The prover's choices that the verifier does not see, such as hints. The spine supplies
  them. -/
  Route : Shape → Type
  /-- The route that the soundness statements fix. -/
  defaultRoute : (s : Shape) → Route s
  /-- The route of the honest prover. -/
  honestRoute : (s : Shape) → FullInstance sup s → Spec.Full.Epoch1.Witness s → Route s
  /-- The public transcript so far. The host's later draws are functions of it. The spine
  supplies it. -/
  Transcript : Shape → Type
  /-- The transcript after the commitments. -/
  start : (s : Shape) → FullInstance sup s → Transcript s
  /-- The challenges and prover values that the host exposes to add-ons at a position. Examples
  are the front's outputs and the outer point. The spine supplies them. -/
  Draws : Shape → HostPosition → Type
  /-- The identities that the core of the verifier certifies. The core package supplies them. -/
  CoreIdentities : (s : Shape) → FullInstance sup s → (Bundle s).Data → Prop
  /-- The program and run that the committed data encodes. The core package supplies it. -/
  decodeRun : (s : Shape) → FullInstance sup s → (Bundle s).Data → RunView s
  /-- **The core closes the relation.** When the core identities hold and every enabled add-on's
  steps are valid on the decoded run, the instance has a witness. The core package proves it. -/
  extracts : ∀ s i d, CoreIdentities s i d →
    (∀ a : Addon, a.enabled s.configuration = true → AddonStepValid sup a i (decodeRun s i d)) →
    ∃ w, HaltingRun sup i w
  /-- The admitted descriptor of an instance, for the table view. The admission package supplies
  it. -/
  admitted : (s : Shape) → FullInstance sup s → Verifier.Admitted
  /-- The descriptor's trace exponent is the shape's. -/
  admitted_logT : ∀ s i, (admitted s i).logT = s.core.logT
  /-- The committed table that `reduce.cycles` reads. The commitment phase supplies it. -/
  table : (s : Shape) → (i : FullInstance sup s) → Reduce.Cycles.TableView (admitted s i) (Bundle s)
  /-- The lane pair and slot multipliers that the add-on closing the gather draws. -/
  ClosingDraw : Shape → Type
  /-- A post-cycle value that the host reads from an add-on, such as a product count, a column
  claim or the Xbigint increment. -/
  CycleExport : Shape → Type
  /-- An early port address that the shared port preparation reads, such as a Keccak address. -/
  PortAddress : Shape → Type
  /-- The native openings at a bit point and cycle point are true on the data. The router package
  supplies it. -/
  NativeTrue : (s : Shape) → (Bundle s).Data → (Fin wordBits → F128) →
    (Fin s.core.logT → F128) → List F128 → Prop
  /-- The live-record evaluation of an add-on's record classes at a cycle point. The advice
  coverage package supplies it.
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs:19`
  (`check_port_advice_coverage`) -/
  coverageTerm : (s : Shape) → FullInstance sup s → (Bundle s).Data → Addon →
    (Fin s.core.logT → F128) → F128
  /-- The honest commitment holds an add-on's records in the placement the shape declares. The
  placement package supplies it. -/
  EncodesRecords : (s : Shape) → FullInstance sup s → Spec.Full.Epoch1.Witness s → Addon → Prop

/-- **The objects and the verifier of the whole verifier.** The full verifier supplies one value
of this structure.

The fields beyond `HostObjects` are the verifier after the commitments, its `wire`, the ledger
`schedule`, and the honest run `HonestView`. The laws `remaining_public`, `wire_priced` and
`honestView_exists` keep them honest. Without them, a route could change the verifier, a
challenge could go unpriced, or the honest run could be empty.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
structure Host extends HostObjects where
  /-- The protocol spec of the verifier after the commitments. The spine supplies it. -/
  wire : Shape → OracleProtocolSpec
  /-- Every challenge of the wire is a uniform draw. -/
  wireUniform : ∀ s, Choreo.HasUniformChallenges (wire s)
  /-- The verifier after the commitments, on route `r`. The spine supplies it. -/
  remaining : (s : Shape) → Route s → FullInstance sup s →
    Choreo .oracle (.base (Bundle s)) .empty Unit Unit Unit (wire s)
  /-- **The route changes no public step.** Every route gives the same challenges, checks and
  outputs. Only the prover's messages differ. -/
  remaining_public : ∀ s r i, (remaining s r i).toPublic = (remaining s (defaultRoute s) i).toPublic
  /-- The full ledger of a shape, in transcript order. The ledger package supplies it.
  `crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
  schedule : Shape → List Ledger.Full.Event
  /-- **The ledger prices every challenge of the wire**, by position. -/
  wire_priced : ∀ s, PricedBy (schedule s) (wire s)
  /-- The ledger rows reserved for the add-ons' exchanges at a position, in add-on order. -/
  slotEvents : Shape → ExchangePosition → List Ledger.Full.Event
  /-- The reserved rows sit inside the ledger. -/
  slotEvents_infix : ∀ s p, slotEvents s p <:+: schedule s
  /-- **One honest step of the host.** From transcript `t` at position `p`, the honest run can
  expose `v` and continue with transcript `t'`. -/
  HonestView : (s : Shape) → FullInstance sup s → Spec.Full.Epoch1.Witness s →
    (p : HostPosition) → Transcript s → Draws s p → Transcript s → Prop
  /-- **An honest transcript always continues.** On a true statement every transcript has an
  honest next view. -/
  honestView_exists : ∀ s i w, HaltingRun sup i w → ∀ p t, ∃ v t', HonestView s i w p t v t'

attribute [instance] Host.wireUniform

namespace HostObjects

variable (H : HostObjects)

/-- The public input of a shape. -/
abbrev Instance (s : Shape) : Type := FullInstance H.sup s

/-- The witness of a shape. -/
abbrev Witness (_H : HostObjects) (s : Shape) : Type := Spec.Full.Epoch1.Witness s

end HostObjects

namespace Host

variable (H : Host)

/-- **The error of each challenge of the verifier**, read from the ledger by position.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
def error (s : Shape) : Router.Slots.Errors (H.wire s) := ledgerError (H.schedule s) (H.wire s)

/-- **A soundness block of the verifier after the commitments.** The verifier runs at the
default route, and each challenge takes its ledger error. -/
abbrev Block (s : Shape) : Type :=
  Full.Block (I := H.Instance s) (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)

/-- **An honest transcript never stops.** No true statement has a transcript without an honest
next view. An empty `HonestView` would make every honest obligation vacuous. -/
theorem not_forall_not_honestView {s : Shape} {i : H.Instance s} {w : H.Witness s}
    (hw : HaltingRun H.sup i w) (p : HostPosition) (t : H.Transcript s) :
    ¬ ∀ v t', ¬ H.HonestView s i w p t v t' := fun h =>
  let ⟨v, t', hv⟩ := H.honestView_exists s i w hw p t
  h v t' hv

end Host

end BinaryJoltQed.Piop.Composition.Full
