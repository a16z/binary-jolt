import BinaryJoltQed.Piop.Binary.Proofs.PortExit.Families
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.ReadPlan

/-!
# The two-family port exit with plans built from read plans

Rust builds each family's endpoint plan from one read plan (`ReadPlan::new`). Lean mirrors that
construction as `PortedPlan.ofReadPlan`. This file states the two-family port exit for plans of
that form. It discharges the plan laws that the construction proves.

## Main statements

* `keccakRoutes_words_pos`, `bigintRoutes_words_pos`: a routed port has words.
* `PortInventory.holds_checked_of_read_plans`: the exit of `holds_checked_of_keccak_bigint`,
  with the Keccak plan built from flag selectors and the Xbigint plan from the live tile.

## What the read plan discharges

* `keccakHeads`, `bigintHeads`: `ofReadPlan_directHeadsLaneFree`.
* `keccakTiles`: a flag selector has no tile, so the law is vacuous.
* `bigintTiles`: the tile is the live selector by construction.
* `keccakAddressLists`, `bigintAddressLists`: `ofReadPlan_listsLinkAddress`.
* `bigintLinkable`: `ofReadPlan_linkable`.
* `keccakRouted`, `bigintRouted`: the catalogue's written ports have words.

The list reads (`keccakLists`, `bigintLists`) and the alias laws stay premises.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open scoped ENNReal
open Interactive Interaction PFunctor OracleComp Verifier.Transcript
open Router.Slots (Checked Errors bindPair pairErrors)
open BinaryJoltQed.Piop.Ports (PortId KeccakPortRecord BigintPortRecord)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open Memory.Bytecode (bytecodeNative bytecodeShape NativeConfiguration Occupancy Points
  addedDraws)
open Memory.Bytecode.HostComposition (errors)
open Memory.Read.Epoch1 (Endpoint)
open Reduce.Ports (HostedClaim claimShapes Vertex)
open Reduce.Ports.General
open Reduce.Ports.Epoch1 (Geometry Input PlacedBits)
open Reduce.Ports.Ported (PortedFamily PortedGeometry keccakDescriptor bigintDescriptor
  keccakKeyCalls keccakLaneBits keccakRecordBits keccakPortCount bigintLaneBits bigintRecordBits
  bigintPortCount OwnTerminalLaw EarlyPartition earlyClaims crossingContract placedView
  LinkAddressReads ClassLinkReads keccakAddressLinks bigintAddressLinks PortedPoints
  PortedLayouts PortedPlan PortedDegrees PointerOf AliasesShareLinearParts keccakWords
  keccakRoutes keccakSelector keccakIncrement bigintWords bigintRoutes bigintSelector
  bigintIncrement KeccakFlagsExclusive cornerPortTable cornerTableOf cornerCapacityOf
  FamilyReadPlan FamilySelector EndpointKey LinkSelector sentFlags)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord)
open BinaryJoltQed.Piop.Keccak.Link (CornerRecords)
open BinaryJoltQed.Piop.Ledger.Full (KeccakShape)

/-- **A routed port of a Keccak partition has words.** A port has an output view only when it
is written, and every written Keccak port holds at least one word.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:77` (`PortLowering::new`) -/
theorem keccakRoutes_words_pos (sponge : Bool) :
    ∀ f π, keccakRoutes sponge keccakKeyCalls f π = true →
      0 < keccakWords sponge keccakKeyCalls f π := by
  cases sponge <;> decide

/-- **A routed port of an Xbigint class has words.** Only the result port is written, and it
holds four words.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:77` (`PortLowering::new`) -/
theorem bigintRoutes_words_pos (flavour : Fin 10) :
    ∀ f π, bigintRoutes flavour f π = true → 0 < bigintWords flavour f π := by
  revert flavour
  decide

namespace PortInventory

variable {O : OracleBundle} {S A : Type}
  {contracts : PortId → PortFamilyContract O S} {ids : List PortId}
  {preceding : List (HostedClaim O)}
  {view : BinaryView O} {drawCount : ℕ}
  {outerSpec preSpec afterSpec bytecodeSpec : OracleProtocolSpec}
  {stage : CycleStage O}
  {host : BinaryHost view drawCount outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec}
  {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]

/-- **The two-family port exit with plans built from read plans.** It is
`holds_checked_of_keccak_bigint`, where each family's endpoint plan and `LinkAddr` address plans
come from one read plan, as in Rust.

How to read it. The Keccak plan is `PortedPlan.ofReadPlan` with flag selectors, since a Keccak
partition commits its flags. The Xbigint plan takes the live tile `bigintSelector live`, since a
class commits no flags. Each `LinkAddr` member keeps its router's parts and takes the read
plan's address plans (`LinkAddressReads.withReadPlan`).

Why each new premise is there:
* `keccakReads`, `bigintReads` to `bigintAliasClass`: the read plans and the plans' constant
  reads and alias classes, which Rust computes from the batch.
* `keccakRouter`, `keccakTerms`, `bigintRouter`, `bigintTerms`: each `LinkAddr` member's router
  parts and terms.
* `keccakUnstraddled`, `bigintUnstraddled`: neither family is a straddle family.
* `keccakTermFlags`, `bigintTermFlags`: a flag selector of a link term names a sent flag. For
  the Xbigint class no flag is sent, so its terms read the live tile.
* `bigintLinked`: the batch has a class link, since the class has one.

The other premises read as in `holds_checked_of_keccak_bigint`.

`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:78` (`ReadPlan::new`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:271` (`PortFamily::grouped`) -/
theorem holds_checked_of_read_plans (link : host.CycleJoin stage) (inventory : PortInventory O)
    (sent : link.Pre → PortedClaims inventory.providerCount)
    (reported : host.Joined → PortedClaims inventory.providerCount)
    (reported_after : ∀ u out (data : O.Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims inventory.providerCount) (data : O.Data)
    {s : Choreo .oracle (.base O) O Unit Unit A p} {checkedOut : A → O.Data → Prop}
    {readErr : Errors p}
    (memory : Checked s data (inventory.MemoryHolds claims data) checkedOut readErr)
    (keeps : ∀ tr, (s.eval data tr).2.2 = data) (statement : A → S)
    {admitted : Verifier.Admitted} (trace : O.Data → BitTable admitted)
    (nativeConfig : NativeConfiguration admitted) (occupancy : Occupancy)
    (points : A → Points admitted)
    (coefficients : A → Fin (17 + addedDraws nativeConfig occupancy) → F128)
    (nativeTargets : A → Fin (bytecodeShape admitted).claimCount → F128)
    (frame : PlacedHeader) (bits : O.Data → PlacedBits frame)
    (input : S → Input (Geometry.ofPlaced frame))
    (sponge : Bool) (keccakCapacity : ℕ)
    (keccakRecords : O.Data → List KeccakPortRecord) (keccakEndpoints : S → List Endpoint)
    (flavour : Fin 10) (bigintCapacity live : ℕ)
    (bigintRecords : O.Data → List (BigintPortRecord flavour))
    (bigintEndpoints : S → List Endpoint)
    (bigintWeights : ClassLinkReads O S (bigintRecordBits bigintCapacity))
    (crossing : ∀ id ∈ ids, id ≠ .keccak sponge → id ≠ .bigint flavour →
      ∃ family, contracts id = crossingContract _ family (placedView frame bits) input)
    (portedPoints : PortedPoints)
    (keccakLayouts : PortedLayouts (keccakPortCount sponge))
    (keccakIndicator :
      O.Data → PointerOf → ℕ → Vertex (keccakRecordBits keccakCapacity) → ℕ → F128)
    (keccakReads : FamilyReadPlan (keccakPortCount sponge))
    (keccakConstant : EndpointKey → Bool) (keccakAliasClass : EndpointKey → Option ℕ)
    (keccakRouter : LinkAddressReads O S (keccakRecordBits keccakCapacity))
    (keccakTerms : List (Fin (keccakPortCount sponge) × LinkSelector))
    (keccakPointBits : ℕ) (keccakMemberClaims : Reduce.Ports.Ported.PortedClaims S)
    (keccakDegrees : PortedDegrees (keccakLaneBits sponge keccakKeyCalls)
      (keccakRecordBits keccakCapacity))
    (keccakLaws : (keccakDescriptor sponge keccakKeyCalls keccakCapacity keccakRecords
      claims.router.point keccakEndpoints (PortedGeometry.ofLayouts keccakLayouts portedPoints
        keccakIndicator (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls)
        (fun data => keccakSelector (keccakRecords data))
        (fun data => keccakIncrement sponge claims.router.point (keccakRecords data))
        (PortedPlan.ofReadPlan keccakReads keccakLayouts (keccakWords sponge keccakKeyCalls)
          (keccakRoutes sponge keccakKeyCalls) keccakConstant keccakAliasClass .flags)
        keccakPointBits (inventory.layoutClaims claims (.keccak sponge) keccakMemberClaims)
        keccakDegrees)).DegreeLaws)
    (keccakLists : (PortedPlan.ofReadPlan keccakReads keccakLayouts
        (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls) keccakConstant
        keccakAliasClass (.flags : FamilySelector (keccakRecordBits keccakCapacity) 2)).ListsReads
      keccakLayouts (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls))
    (keccakAliases : ∀ data draws, AliasesShareLinearParts keccakConstant keccakAliasClass
      ((PortedPlan.ofReadPlan keccakReads keccakLayouts (keccakWords sponge keccakKeyCalls)
        (keccakRoutes sponge keccakKeyCalls) keccakConstant keccakAliasClass
        (.flags : FamilySelector (keccakRecordBits keccakCapacity) 2)).candidateReads
          keccakLayouts (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls))
      (PortedLayouts.keyLinear (laneBits := keccakLaneBits sponge keccakKeyCalls) keccakLayouts
        portedPoints (keccakReads.lowest / 8) (keccakWords sponge keccakKeyCalls)
        (keccakRoutes sponge keccakKeyCalls) (keccakSelector (keccakRecords data))
        (keccakIncrement sponge claims.router.point (keccakRecords data)) (keccakIndicator data)
        draws))
    (keccakUnstraddled : keccakReads.straddle = false)
    (keccakTermFlags : ∀ term ∈ keccakTerms, ∀ f, term.2 = .flag f →
      f ∈ sentFlags (FamilySelector.flags (recordBits := keccakRecordBits keccakCapacity)).source
        (keccakWords sponge keccakKeyCalls))
    (bigintLayouts : PortedLayouts (bigintPortCount flavour))
    (bigintIndicator :
      O.Data → PointerOf → ℕ → Vertex (bigintRecordBits bigintCapacity) → ℕ → F128)
    (bigintReads : FamilyReadPlan (bigintPortCount flavour))
    (bigintConstant : EndpointKey → Bool) (bigintAliasClass : EndpointKey → Option ℕ)
    (bigintRouter : LinkAddressReads O S (bigintRecordBits bigintCapacity))
    (bigintTerms : List (Fin (bigintPortCount flavour) × LinkSelector))
    (bigintPointBits : ℕ) (bigintMemberClaims : Reduce.Ports.Ported.PortedClaims S)
    (bigintDegrees : PortedDegrees (bigintLaneBits flavour) (bigintRecordBits bigintCapacity))
    (bigintLaws : (bigintDescriptor flavour bigintCapacity live bigintRecords claims.router.point
      bigintEndpoints (PortedGeometry.ofLayouts bigintLayouts portedPoints bigintIndicator
        (bigintWords flavour) (bigintRoutes flavour) (fun _ => bigintSelector live)
        (fun data => bigintIncrement flavour claims.router.point (bigintRecords data))
        (PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
          (bigintRoutes flavour) bigintConstant bigintAliasClass (.tiles (bigintSelector live)))
        bigintPointBits (inventory.layoutClaims claims (.bigint flavour) bigintMemberClaims)
        bigintDegrees)).DegreeLaws)
    (bigintLists : (PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
        (bigintRoutes flavour) bigintConstant bigintAliasClass
        (.tiles (bigintSelector (recordBits := bigintRecordBits bigintCapacity) live))).ListsReads
      bigintLayouts (bigintWords flavour) (bigintRoutes flavour))
    (bigintAliases : ∀ data draws, AliasesShareLinearParts bigintConstant bigintAliasClass
      ((PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
        (bigintRoutes flavour) bigintConstant bigintAliasClass
        (.tiles (bigintSelector (recordBits := bigintRecordBits bigintCapacity) live))).candidateReads
          bigintLayouts (bigintWords flavour) (bigintRoutes flavour))
      (PortedLayouts.keyLinear (laneBits := bigintLaneBits flavour) bigintLayouts portedPoints
        (bigintReads.lowest / 8) (bigintWords flavour) (bigintRoutes flavour)
        (bigintSelector live)
        (bigintIncrement flavour claims.router.point (bigintRecords data)) (bigintIndicator data)
        draws))
    (bigintUnstraddled : bigintReads.straddle = false)
    (bigintLinked : bigintReads.linked = true)
    (bigintTermFlags : ∀ term ∈ bigintTerms, ∀ f, term.2 = .flag f →
      f ∈ sentFlags (FamilySelector.tiles (bigintSelector (recordBits :=
        bigintRecordBits bigintCapacity) live)).source (bigintWords flavour))
    (earlyPartitions : List (EarlyPartition O)) (recordClaims : List (HostedClaim O))
    (split : preceding = earlyClaims earlyPartitions ++ recordClaims)
    (recordLaws : ∀ c ∈ recordClaims, OwnTerminalLaw c)
    (keccakListed : PortId.keccak sponge ∈ ids) (bigintListed : PortId.bigint flavour ∈ ids)
    (keccakNamed : contracts (.keccak sponge) = ((PortedFamily.ofDescriptor _ keccakLaws).withLinks
      (keccakAddressLinks ((keccakRouter.withReadPlan keccakTerms keccakReads keccakLayouts
        (keccakWords sponge keccakKeyCalls) keccakConstant).onLayouts
        (laneBits := keccakLaneBits sponge keccakKeyCalls) keccakLayouts portedPoints
        keccakIndicator (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls)
        (fun data => keccakSelector (keccakRecords data))
        (PortedPlan.ofReadPlan keccakReads keccakLayouts (keccakWords sponge keccakKeyCalls)
          (keccakRoutes sponge keccakKeyCalls) keccakConstant keccakAliasClass .flags)))).contract)
    (bigintNamed : contracts (.bigint flavour) = ((PortedFamily.ofDescriptor _ bigintLaws).withLinks
      (bigintAddressLinks ((bigintRouter.withReadPlan bigintTerms bigintReads bigintLayouts
        (bigintWords flavour) bigintConstant).onLayouts
        (laneBits := bigintLaneBits flavour) bigintLayouts portedPoints bigintIndicator
        (bigintWords flavour) (bigintRoutes flavour) (fun _ => bigintSelector live)
        (PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
          (bigintRoutes flavour) bigintConstant bigintAliasClass (.tiles (bigintSelector live))))
        (bigintLayouts.classLinkReads (laneBits := bigintLaneBits flavour) portedPoints
          bigintIndicator (bigintWords flavour) (bigintRoutes flavour)
          (PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
            (bigintRoutes flavour) bigintConstant bigintAliasClass (.tiles (bigintSelector live)))
          bigintWeights.linkPoint bigintWeights.tile bigintWeights.weight))).contract)
    (occupied : ∀ id : PortId, id.straddle? = none →
      (inventory.present id = true ↔ id = .bigint flavour ∨ id = .keccak sponge))
    (keccakCommitted : inventory.records (.keccak sponge) data =
      (keccakRecords data).map fun record => CommittedRecord.ofPort (.keccak sponge record))
    (bigintCommitted : inventory.records (.bigint flavour) data =
      ((bigintRecords data).take live).map fun record =>
        CommittedRecord.ofPort (.bigint flavour record))
    (keccakRegistered : ∀ a, checkedOut a data →
      keccakEndpoints (statement a) = claims.router.endpoints (.keccak sponge))
    (bigintRegistered : ∀ a, checkedOut a data →
      bigintEndpoints (statement a) = claims.router.endpoints (.bigint flavour))
    (entries : Full.Epoch1.RecordEntries) {keccakShape : KeccakShape}
    (corner : O.Data → CornerRecords keccakShape entries)
    (keccakTable : keccakRecords = fun data => cornerTableOf (corner data) sponge)
    (keccakCapacityOf : keccakCapacity = cornerCapacityOf keccakShape entries sponge)
    (corners : ∀ c, ∀ record ∈ cornerPortTable (corner data) c, KeccakFlagsExclusive record)
    (bigintCounts : bigintCapacity = Bigint.capacitiesOf entries flavour ∧
      live = Bigint.livesOf entries flavour)
    (entriesValid : entries.valid = true) (bigintTable : live ≤ (bigintRecords data).length)
    {portPost : A → PortOutput contracts ids ×
      Hosted.HostOutput (bytecodeShape admitted)
        (claimShapes preceding ++ portShapes contracts ids) → O.Data → Prop}
    (finish : ∀ a draws result e, result.2.2.2.2.isNone = true →
      portPost a (portOutput contracts ids draws preceding result, result) e →
      (result, e) ∈ Hosted.hostOutputLanguage
        (bytecodeNative (bundle := O) trace nativeConfig occupancy (points a) (coefficients a))
        (membersAt contracts ids preceding (statement a) draws)) :
    Checked (bindPair s fun a => portProtocol contracts ids
        (bytecodeNative (bundle := O) trace nativeConfig occupancy (points a) (coefficients a))
        preceding (nativeTargets a) (statement a)) data
      ((link.portedExit inventory sent reported reported_after).Holds claims data)
      (fun out e => checkedOut out.1 data ∧ portPost out.1 out.2 e)
      (pairErrors readErr (errors (drawErrors contracts ids) (errors (q := OracleProtocolSpec.done)
        (Hosted.hostRbrError (bytecodeShape admitted)
          (claimShapes preceding ++ portShapes contracts ids)) (fun _ => 0)))) :=
  holds_checked_of_keccak_bigint link inventory sent reported reported_after claims data memory
    keeps statement trace nativeConfig occupancy points coefficients nativeTargets frame bits input
    sponge keccakCapacity keccakRecords keccakEndpoints _ keccakLaws _ flavour bigintCapacity live
    bigintRecords bigintEndpoints _ bigintLaws _ bigintWeights crossing portedPoints keccakLayouts
    keccakIndicator _ keccakPointBits keccakMemberClaims keccakDegrees rfl keccakLists
    keccakAliases
    (PortedPlan.ofReadPlan_directHeadsLaneFree keccakReads keccakLayouts _ _ _ _ _)
    (fun _ _ source => by simp [PortedPlan.ofReadPlan, FamilySelector.source] at source)
    (keccakRoutes_words_pos sponge) bigintLayouts bigintIndicator _ bigintPointBits
    bigintMemberClaims bigintDegrees rfl bigintLists bigintAliases
    (PortedPlan.ofReadPlan_directHeadsLaneFree bigintReads bigintLayouts _ _ _ _ _)
    (fun _ _ source => by simpa [PortedPlan.ofReadPlan, FamilySelector.source] using source)
    (bigintRoutes_words_pos flavour)
    (PortedPlan.ofReadPlan_listsLinkAddress keccakReads keccakLayouts _ _ _ _ _ keccakRouter
      keccakTerms keccakUnstraddled keccakTermFlags)
    (PortedPlan.ofReadPlan_listsLinkAddress bigintReads bigintLayouts _ _ _ _ _ bigintRouter
      bigintTerms bigintUnstraddled bigintTermFlags)
    (PortedPlan.ofReadPlan_linkable bigintReads bigintLayouts _ _ _ _ _ Nat.one_pos bigintLinked
      bigintUnstraddled)
    earlyPartitions recordClaims split recordLaws keccakListed bigintListed keccakNamed
    bigintNamed occupied keccakCommitted bigintCommitted keccakRegistered bigintRegistered entries
    corner keccakTable keccakCapacityOf corners bigintCounts entriesValid bigintTable finish

end PortInventory

end BinaryJoltQed.Piop.Binary
