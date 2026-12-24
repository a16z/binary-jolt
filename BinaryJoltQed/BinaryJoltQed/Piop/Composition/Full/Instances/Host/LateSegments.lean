import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.BytecodeRows
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.KeccakExchanges
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.ProductExchanges
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.Slot.Pricing
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.PricedJoin
import BinaryJoltQed.Piop.Router.Cycles.Defs.Join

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

The slot batch reads an exit shape and gathers, and the cycle batch an opening type, that the
shape does not list. The layout takes them as inputs. The cycle batch's link phase is the
shape's (`fullLinkPhase`): it draws the ledger's port and crossing link groups, and it is absent
when there is none, as Rust skips the phase when `link_groups` is empty.

`keccak.finish` checks the Keccak records at the cycle point and reads no transcript
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:294-299`, `finish_records`). It has
no row and, like `commit`, no segment.

## Main results

* `fullLinkPhase_agrees`: the shape's link phase draws the coordinates of the ledger's link
  groups, and draws an element when present.
* `routerSlotsWire_exactlyPricedBy`, `routerCyclesWire_exactlyPricedBy`,
  `bytecodeChallengesWire_exactlyPricedBy`, `keccakRecordsWire_exactlyPricedBy`,
  `productPreparationWire_exactlyPricedBy`: each wire draws exactly its stage's rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Epoch1 (coordinates)
open Ledger (ChallengeGroup GroupKind group)
open Ledger.Full (FullShape PortFamily lift)
open Router.Slots.Virtual (RoutedGather)
open Router.Cycles (LinkPhase)
open Router.Cycles.Join (CrossingLinks crossingDraws)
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

/-- **The port link groups of the cycle batch**: each port family's link in its own relation, in
key order. Empty groups are left out, as Rust's phase groups leave them out.
`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs:161-184`
(`PortLinks::push_groups`) -/
def portLinkGroups (full : FullShape) : List ChallengeGroup :=
  full.ports.zipIdx.flatMap fun ((flag, family), relation) => family.linkGroups flag relation

/-- **The link groups of the full cycle batch**: the length of each port link group, one flag
family per Keccak partition and one class per Xbigint class, and the occupied crossing families
with their record dimensions.
`crates/binary-jolt-verifier/src/hosting.rs:203-210` (`Hosting::link_groups`),
`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs:58-86` (`PortLinks::new`) -/
def fullCrossingLinks (full : FullShape) : CrossingLinks where
  portGroups := (portLinkGroups full).map (·.kind.len)
  portFlags := full.keccakPartitions.length
  portClasses := full.bigintClasses.length
  load := full.base.load
  store := full.base.store

/-- **The link phase of the full cycle batch**: absent when there is no link group, else the
port draws followed by the crossing draws, as one phase.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs:354-386` (`draw_links`) -/
def fullLinkPhase (full : FullShape) : Option LinkPhase :=
  (fullCrossingLinks full).phase

/-- **The wire of `router.cycles`**: the configured cycle batch over the shape's cycle variables,
with the shape's link phase, the five routers and the shape's hosted members.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:213` (`RouterSession::cycle_batch`) -/
def routerCyclesWire (full : FullShape) (Opening : Type) : OracleProtocolSpec :=
  Router.Cycles.configuredProtocolSpec full.base.logT (fullLinkPhase full)
    (5 + full.cycleMembers.length) Opening

/-- **A link phase draws the ledger's link coordinates**: it is present exactly when the link
groups have a coordinate, and then draws that many field elements.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:240` (`RouterSession::cycle_batch`) -/
structure LinkPhaseAgrees (full : FullShape) (phase : Option LinkPhase) : Prop where
  /-- The phase draws the coordinates of the link groups. -/
  draws : (phase.map (·.draws)).getD 0 = coordinates full.linkGroups
  /-- A present phase draws a field element. -/
  present : ∀ link ∈ phase, link.draws ≠ 0

/-- A group that `group` keeps draws an element. -/
private theorem len_ne_zero_of_mem_group {kind : GroupKind} {relation : ℕ} {g : ChallengeGroup}
    (mem : g ∈ group kind relation) : g.kind.len ≠ 0 := by
  unfold group at mem
  split_ifs at mem with zero
  · exact absurd mem List.not_mem_nil
  · rw [List.mem_singleton] at mem
    subst mem
    exact zero

/-- Every port link group draws an element. -/
private theorem len_ne_zero_of_mem_portLinkGroups {full : FullShape} {g : ChallengeGroup}
    (mem : g ∈ portLinkGroups full) : g.kind.len ≠ 0 := by
  simp only [portLinkGroups, List.mem_flatMap] at mem
  obtain ⟨⟨⟨flag, family⟩, relation⟩, -, mem⟩ := mem
  unfold PortFamily.linkGroups at mem
  split_ifs at mem <;> rcases List.mem_append.1 mem with mem | mem <;>
    exact len_ne_zero_of_mem_group mem

/-- Raising the relation tags changes no group's length. -/
private theorem coordinates_shift (offset : ℕ) (groups : List ChallengeGroup) :
    coordinates (Ledger.Full.shiftRelations offset groups) = coordinates groups := by
  simp only [coordinates, Ledger.Full.shiftRelations, List.map_map]
  rfl

/-- **The crossing link groups draw each occupied family's two coefficients and record point.** -/
theorem coordinates_replayLinkGroups (base : Ledger.Epoch1.ReplayShape) :
    coordinates base.linkGroups =
      ((base.load.toList ++ base.store.toList).map crossingDraws).sum := by
  cases hl : base.load <;> cases hs : base.store <;>
    simp only [Ledger.Epoch1.ReplayShape.linkGroups, Ledger.Epoch1.ReplayShape.crossings, hl, hs,
      Option.map_none, Option.map_some, Option.toList_none, Option.toList_some, List.append_nil,
      List.nil_append, List.singleton_append, List.zipIdx_cons, List.zipIdx_nil,
      List.flatMap_cons, List.flatMap_nil, coordinates_append, coordinates_group, GroupKind.len,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, crossingDraws] <;> rfl

/-- A present link phase draws an element, when every port group does. -/
private theorem drawCount_ne_zero {links : CrossingLinks} (ports : ∀ n ∈ links.portGroups, n ≠ 0)
    (present : links.present = true) : links.drawCount ≠ 0 := by
  obtain ⟨groups, _, _, load, store⟩ := links
  simp only [CrossingLinks.present, Bool.or_eq_true, Bool.not_eq_true',
    List.isEmpty_eq_false_iff] at present
  simp only [CrossingLinks.drawCount, ne_eq, Nat.add_eq_zero_iff, not_and_or]
  rcases present with (nonempty | load) | store
  · left
    obtain ⟨n, mem⟩ := List.exists_mem_of_ne_nil _ nonempty
    exact fun zero => ports n mem (List.sum_eq_zero_iff.1 zero n mem)
  · right
    obtain ⟨m, rfl⟩ := Option.isSome_iff_exists.1 load
    cases store <;> simp [crossingDraws]
  · right
    obtain ⟨m, rfl⟩ := Option.isSome_iff_exists.1 store
    simp [crossingDraws]

/-- **The full link phase draws the ledger's link coordinates.** The port groups draw their
lengths and the crossing groups each occupied family's $2 + m$ elements. When some group is
present, it draws an element: `group` leaves out empty groups, and a crossing family draws its
two coefficients. -/
theorem fullLinkPhase_agrees (full : FullShape) : LinkPhaseAgrees full (fullLinkPhase full) := by
  have count : (fullCrossingLinks full).drawCount = coordinates full.linkGroups := by
    rw [FullShape.linkGroups, coordinates_append, coordinates_shift, coordinates_replayLinkGroups]
    rfl
  constructor
  · unfold fullLinkPhase CrossingLinks.phase
    split_ifs with present
    · exact count
    · rw [← count]
      simp only [CrossingLinks.present, Bool.or_eq_true, Bool.not_eq_true',
        List.isEmpty_eq_false_iff, Option.isSome_iff_ne_none, not_or, ne_eq, not_not] at present
      obtain ⟨⟨ports, load⟩, store⟩ := present
      simp only [CrossingLinks.drawCount, ports, load, store, Option.toList_none,
        List.append_nil, List.map_nil, List.sum_nil, Option.map_none, Option.getD_none,
        Nat.add_zero]
  · intro link mem
    unfold fullLinkPhase CrossingLinks.phase at mem
    split_ifs at mem with present
    · rw [Option.mem_def, Option.some_inj] at mem
      subst mem
      refine drawCount_ne_zero (fun n mem => ?_) present
      obtain ⟨g, gMem, rfl⟩ := List.mem_map.1 mem
      exact len_ne_zero_of_mem_portLinkGroups gMem
    · exact absurd mem (Option.not_mem_none _)

/-- **The cycle batch draws exactly the rows of `router.cycles`**, at the shape's link phase. -/
theorem routerCyclesWire_exactlyPricedBy (full : FullShape) (Opening : Type) :
    ExactlyPricedBy (lift (FullShape.routerCyclesRows full)) (routerCyclesWire full Opening) :=
  (routerCyclesRows_charged full.base.logT _ Opening (fullLinkPhase full) full 0 rfl rfl
    (fullLinkPhase_agrees full).draws (fullLinkPhase_agrees full).present (zero_le)).1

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
