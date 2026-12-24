import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Addons
import BinaryJoltQed.Piop.Composition.Full.Interface.Examples
import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.Contents
import BinaryJoltQed.Piop.Composition.Full.Spine.Gf.Slots
import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Slots

/-!
# The add-on stages of the full protocol, from the add-ons' slots

The extension stages of the stage table run the add-ons' exchanges. This file reads them from
the slots of the add-ons that have exchanges, through `Schedule.slotExtensions`: at each add-on
stage, every exchange of the stage runs, in Rust's order, where its add-on is on and its part of
the stage runs (`Addon.callsAt`).

## Which add-on gives which slots

* Xbigint, Xkeccak, Xgf128 and the carry-less product: the slots of `BigintParts`,
  `KeccakParts`, `GfParts` and `CarrylessParts`, gated by the add-on's flag (and, for the last
  three, its family's records). These slots do not read the replay law that `slots` takes: it
  enters only their meaning. So the stages are those of the proved extensions for every replay
  law (`contents_xbigint`, `contents_xkeccak`, `contents_xgf128`, `contents_zbc`).
* M and Zicclsm: no slots. Their registrations, crossing values and M's pointer certificate run
  in host stages (`ExchangePosition.addons`), so the schedule never reads an exchange of theirs.

## Why the stages take slots, not proved extensions

A `ProvedExtension H` proves its add-on sound against the verifier of the host `H`, and that
verifier runs these stages. So a proved extension of the full protocol's host cannot be an input
of the stages: the stages take the slots, and the proofs are stated at the host built from them.

## Main definitions

* `AddonSlots`: the slots of the add-ons with exchanges.
* `AddonSlots.contents`: the contents of each add-on's slots.
* `AddonSlots.stages`: the extension stages that run them.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Spec.Full.Epoch1 (Shape)
open Schedule (Addon Extensions SlotAccess slotExtensions)
open Spine (BigintParts KeccakParts GfParts CarrylessParts gatedContents)

/-- **The slots of the add-ons with exchanges.** Each comes as its parts, whose slots the spine
defines.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:134` (the Xbigint front),
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:114` (the Keccak chain),
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:204` (the products) -/
structure AddonSlots (H : HostObjects) where
  /-- The Xbigint parts: the front, the registration and the record phase. -/
  bigint : BigintParts H
  /-- The Xkeccak parts. -/
  keccak : KeccakParts H
  /-- The Xgf128 parts. -/
  gf : GfParts H
  /-- The carry-less product's parts. -/
  carryless : CarrylessParts H

namespace AddonSlots

variable {H : HostObjects} (A : AddonSlots H)

/-- **The contents of each add-on's slots.** M and Zicclsm have the empty contents: the schedule
never calls them. -/
def contents : Addon → SlotContents H
  | .xbigint => gatedContents (fun s => Addon.xbigint.enabled s.configuration) A.bigint.contents
  | .xkeccak => gatedContents KeccakParts.runs A.keccak.contents
  | .xgf128 => gatedContents GfParts.runs A.gf.contents
  | .zbc => gatedContents CarrylessParts.runs A.carryless.contents
  | .m | .zicclsm => emptyContents H

/-- The Xbigint contents are those of the proved Xbigint slots, at every replay law. -/
theorem contents_xbigint (replay : A.bigint.Replay) :
    A.contents .xbigint = (A.bigint.slots replay).contents :=
  rfl

/-- The Xkeccak contents are those of the proved Xkeccak slots, at every replay law. -/
theorem contents_xkeccak (replay : A.keccak.Replay) :
    A.contents .xkeccak = (A.keccak.slots replay).contents :=
  rfl

/-- The Xgf128 contents are those of the proved Xgf128 slots, at every replay law. -/
theorem contents_xgf128 (replay : A.gf.Replay) :
    A.contents .xgf128 = (A.gf.slots replay).contents :=
  rfl

/-- The carry-less contents are those of the proved carry-less slots, at every replay law. -/
theorem contents_zbc (replay) : A.contents .zbc = (A.carryless.slots replay).contents :=
  rfl

/-- **The extension stages at a shape.** Each add-on stage runs the exchanges of its add-ons, at
the place `access a` where the value passed between stages keeps add-on `a`'s record. The image
of a committed program and the advice stages are `other`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`),
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
def stages (s : Shape) {σ : Type} (access : ∀ a, SlotAccess H (A.contents a) s σ)
    (other : Extensions (H.Route s × H.Instance s) (H.Bundle s) σ) :
    Extensions (H.Route s × H.Instance s) (H.Bundle s) σ :=
  slotExtensions (fun a p => (A.contents a).callAt s (access a) p) s.derivedFacts s other

end AddonSlots

end BinaryJoltQed.Piop.Composition.Full
