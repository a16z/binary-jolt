import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.BytecodeRows
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.KeccakExchanges
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.ProductExchanges
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.Slot.Pricing
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.PricedJoin

/-!
# The wires of the router stages and of the memory stream's draws

This file gives the wire of five stages of the host layout from the library's scripts, and
prices each by its ledger rows.

* `router.slots` runs the slot batch (`routerSlotsWire`). With a closing gather, that gather's
  registration has drawn the lane pair and the mix, and the stage runs the 17 rounds after them.
* `router.cycles` runs the configured cycle batch (`routerCyclesWire`): the link phase when
  present, the batching coefficients and the rounds.
* `bytecode.challenges` checks the public halt and draws the bytecode batch's coefficients as one
  vector (`bytecodeChallengesWire`). Rust draws them one at a time
  (`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:312-336`,
  `draw_challenges`), with no message in between.
* `keccak.records` draws each partition's record phase, then reads its address
  (`keccakRecordsWire`).
* `product.preparation` draws each product's record phase (`productPreparationWire`).

The slot batch reads an exit shape and gathers, and the cycle batch a link phase and an opening
type, that the shape does not list. The layout takes them as inputs. The link phase must draw
the coordinates of the ledger's link groups (`LinkPhaseAgrees`).

`keccak.finish` checks the Keccak records at the cycle point and reads no transcript
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:294-299`, `finish_records`). It has
no row and, like `commit`, no segment.

## Main results

* `routerSlotsWire_exactlyPricedBy`, `routerCyclesWire_exactlyPricedBy`,
  `bytecodeChallengesWire_exactlyPricedBy`, `keccakRecordsWire_exactlyPricedBy`,
  `productPreparationWire_exactlyPricedBy`: each wire draws exactly its stage's rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Epoch1 (coordinates)
open Ledger.Full (FullShape lift)
open Router.Slots.Virtual (RoutedGather)
open Router.Cycles (LinkPhase)
open VirtualOperands (ExitShape)

/-! ### The router stages -/

/-- **The wire of `router.slots`**: the 17 rounds of the slot batch after a closing gather, else
the configured slot batch with its own lane pair and mix.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:244` (`read_body`, the call of
`slots::verify_stream_with`),
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:185` (`reduce_prefix_in`) -/
def routerSlotsWire (full : FullShape) {B : OracleBundle} (exit : ExitShape)
    (gathers : List (RoutedGather B)) : OracleProtocolSpec :=
  if full.base.gathered then slotRoundsSpec exit
  else Router.Slots.Virtual.configuredProtocolSpec exit gathers

/-- **The slot batch draws exactly the rows of `router.slots`**, with or without a closing
gather, at every exit shape and gather list. -/
theorem routerSlotsWire_exactlyPricedBy (full : FullShape) {B : OracleBundle} (exit : ExitShape)
    (gathers : List (RoutedGather B)) :
    ExactlyPricedBy (FullShape.routerSlotsRows full) (routerSlotsWire full exit gathers) := by
  unfold routerSlotsWire
  cases closing : full.base.gathered
  · exact PricedByNodeCount.of_count (count_configuredSlots exit gathers) _ (by
      rw [FullShape.length_ledgerNodes_routerSlotsRows, closing]
      rfl)
  · exact routerSlotsRows_exactlyPricedBy_rounds full closing exit

/-- **The wire of `router.cycles`**: the configured cycle batch over the shape's cycle variables,
with the link phase `phase`, the five routers and the shape's hosted members.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:213` (`RouterSession::cycle_batch`) -/
def routerCyclesWire (full : FullShape) (phase : Option LinkPhase) (Opening : Type) :
    OracleProtocolSpec :=
  Router.Cycles.configuredProtocolSpec full.base.logT phase (5 + full.cycleMembers.length) Opening

/-- **The link phase draws the ledger's link coordinates**: it is present exactly when the link
groups have a coordinate, and then draws that many field elements.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:240` (`RouterSession::cycle_batch`) -/
structure LinkPhaseAgrees (full : FullShape) (phase : Option LinkPhase) : Prop where
  /-- The phase draws the coordinates of the link groups. -/
  draws : (phase.map (·.draws)).getD 0 = coordinates full.linkGroups
  /-- A present phase draws a field element. -/
  present : ∀ link ∈ phase, link.draws ≠ 0

/-- **The cycle batch draws exactly the rows of `router.cycles`** at a link phase that draws the
ledger's link coordinates. -/
theorem routerCyclesWire_exactlyPricedBy (full : FullShape) {phase : Option LinkPhase}
    (Opening : Type) (agrees : LinkPhaseAgrees full phase) :
    ExactlyPricedBy (lift (FullShape.routerCyclesRows full))
      (routerCyclesWire full phase Opening) :=
  (routerCyclesRows_charged full.base.logT _ Opening phase full 0 rfl rfl agrees.draws
    agrees.present (zero_le)).1

/-! ### The draws of the memory stream -/

/-- **The wire of `bytecode.challenges`**: the public halt check, then the bytecode batch's 17
native coefficients and its configured extra ones as one vector.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:328` (`draw_host_challenges`) -/
def bytecodeChallengesWire (full : FullShape) : OracleProtocolSpec :=
  Memory.Bytecode.configuredCoefficientProtocolSpec (full.bytecodeChallenges - 17)

/-- **The bytecode coefficients are exactly priced by the rows of `bytecode.challenges`.** -/
theorem bytecodeChallengesWire_exactlyPricedBy (full : FullShape) :
    ExactlyPricedBy (FullShape.stageRows full .bytecodeChallenges)
      (bytecodeChallengesWire full) :=
  FullShape.bytecodeChallenges_exactlyPricedBy full

/-- **The wire of `keccak.records`**: per occupied partition, its record phase, then its
address, when Keccak is occupied.
`crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs:194`
(`KeccakChain::draw_records`) -/
def keccakRecordsWire (full : FullShape) : OracleProtocolSpec :=
  match full.keccak with
  | some keccak => keccakRecordsProtocolSpec (keccakRecordLengths keccak.partitions)
  | none => OracleProtocolSpec.done

/-- **The Keccak record phases are exactly priced by the rows of `keccak.records`.** -/
theorem keccakRecordsWire_exactlyPricedBy (full : FullShape) :
    ExactlyPricedBy ((full.keccak.map Ledger.Full.KeccakShape.recordEvents).getD [])
      (keccakRecordsWire full) := by
  unfold keccakRecordsWire
  cases full.keccak with
  | none => exact exactlyPricedBy_done
  | some keccak => exact keccakRecords_exactlyPricedBy keccak

/-- **The wire of `product.preparation`**: per occupied product, its record phase.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:139` (`RegisteredProduct::prepare`) -/
def productPreparationWire (full : FullShape) : OracleProtocolSpec :=
  challengesThen (productPreparationLengths full.base.products) OracleProtocolSpec.done

/-- **The product record phases are exactly priced by the rows of `product.preparation`.** -/
theorem productPreparationWire_exactlyPricedBy (full : FullShape) :
    ExactlyPricedBy (lift (FullShape.productPreparationRows full))
      (productPreparationWire full) :=
  productPreparation_exactlyPricedBy full.base.products

end BinaryJoltQed.Piop.Composition.Full
