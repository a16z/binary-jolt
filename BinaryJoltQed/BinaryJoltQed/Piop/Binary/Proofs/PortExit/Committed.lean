import BinaryJoltQed.Piop.Binary.Proofs.PortExit.ReadPlan
import BinaryJoltQed.Piop.Composition.Full.Defs.PortedTables
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Keccak.GroupFlags
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.PlannedReaders

/-!
# The two-family port exit over the run's committed tables

The full verifier reads every Keccak and Xbigint record from the committed trace sheets. Lean
gathers those tables in `committedTables` and the run's port inventory in `committedInventory`.
This file states the two-family port exit at that inventory. The table premises of
`holds_checked_of_read_plans` then hold by definition.

## Main statements

* `classLive_le_committedClassTables`: a class with cells has a row for each live record.
* `keccakKey_lowersWrites`: a Keccak partition with both flavours called writes.
* `GroupFlagsAccepted`: the Keccak link's `GroupFlags` check accepts every corner at a good
  draw. It is the certificate that the Keccak link stage would give.
* `corners_of_groupFlagsAccepted`: that acceptance gives at most one flag per corner row.
* `PortInventory.holds_checked_of_committed_tables`: the exit at the run's inventory.

## What the committed tables discharge

* `keccakCommitted`, `bigintCommitted`: `committedBy_committedInventory`.
* `entries`, `corner`, `keccakTable`, `keccakCapacityOf`: the corners and capacities of the
  run's record entries, by definition.
* `bigintCounts`: the class's header capacity and live count, by definition.
* `entriesValid`: the shape's admission checks the record entries.
* `bigintTable`: the class table reads one row per live rank, given the class's cells.
* `corners`: the `GroupFlags` acceptance (`corners_of_groupFlagsAccepted`).

## What the read plans discharge

* `keccakLists`, `bigintLists`: `PortedPlan.ofReadPlan_listsReads`. The two families write
  (`keccakKey_lowersWrites`, `bigint_lowersWrites`). Each still asks that every port with digits
  has padding blocks (`padded`) and that every base digit has positive width (`positive`).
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
open Spec.Full.Epoch1 (Shape)
open Composition.Full (committedBundle committedInventory committedCorners committedKeccakRecords
  committedClassTables committedTables classLive classCells sheetClassTable UnreadInputs
  committedBy_committedInventory)
open BinaryJoltQed.Piop.Keccak.Link (LocalLogsOf cornerLog)
open Reduce.Ports.Ported (keccakGroupFlagsSum KeccakGroupFlagsMiss
  keccakCorner_flagsExclusive_of_groupFlags)

variable {shape : Shape} (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)

/-- **A class with cells has a row for each live record.** The committed table of Xbigint class
`flavour` reads one record per rank below the class's live count.

Why `bigintCells`: a class without cells in the placement has an empty table.

`crates/binary-jolt-prover/src/prover/bigint.rs:694` (`collect_jobs`) -/
theorem classLive_le_committedClassTables {flavour : Fin 10}
    (bigintCells : (classCells shape mirrors flavour).isSome = true)
    (data : (committedBundle shape).Data) :
    classLive shape flavour ≤ (committedClassTables mirrors flavour data).length := by
  obtain ⟨cells, hcells⟩ := Option.isSome_iff_exists.mp bigintCells
  simp only [committedClassTables, sheetClassTable, hcells, List.length_map, List.length_range,
    classLive, le_refl]

/-- **The Keccak link's `GroupFlags` check accepts every corner at a good draw.** For each
corner `c` there is a draw $(\rho, r)$ at which the member's sum over the corner's committed
table is zero, and the draw is not bad.

How to read it. `keccakGroupFlagsSum` is $\sum_x \rho \, \mathrm{eq}(r, x) \, Fl_1(x) \, Fl_0(x)$
over the corner's record cube. `KeccakGroupFlagsMiss` is a bad draw: some row sets both flags
and the sum is still zero.

Why it is a named statement. The `GroupFlags` member runs in the Keccak link, an earlier stage.
No Lean statement composes that stage with the port exit yet. Its soundness would give this
statement, except on a bad draw. `card_keccakGroupFlagsMiss_le` bounds the bad draws of one
corner by a fraction $(m + 1)/|F|$, with $m$ the corner's record bits.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:206` (in `members`) -/
def GroupFlagsAccepted {O : OracleBundle} {keccak : KeccakShape}
    {entries : _root_.BinaryJoltQed.Full.Epoch1.RecordEntries}
    (corner : O.Data → CornerRecords keccak entries) (data : O.Data) : Prop :=
  ∀ c, ∃ (rho : F128) (r : Fin (cornerLog keccak c) → F128),
    keccakGroupFlagsSum (cornerPortTable (corner data) c) (cornerLog keccak c) rho r = 0 ∧
      ¬KeccakGroupFlagsMiss (cornerPortTable (corner data) c) (cornerLog keccak c) rho r

/-- **An accepted `GroupFlags` check gives at most one flag per corner row.** This is the
premise `corners` of the port exit. -/
theorem corners_of_groupFlagsAccepted {O : OracleBundle} {keccak : KeccakShape}
    {entries : _root_.BinaryJoltQed.Full.Epoch1.RecordEntries}
    {corner : O.Data → CornerRecords keccak entries} {data : O.Data}
    (accepted : GroupFlagsAccepted corner data) :
    ∀ c, ∀ record ∈ cornerPortTable (corner data) c, KeccakFlagsExclusive record := fun c =>
  let ⟨rho, r, sum, hit⟩ := accepted c
  keccakCorner_flagsExclusive_of_groupFlags (corner data) c rho r sum hit

/-- **A Keccak partition whose key calls both flavours writes.** Some called flavour has a
written port with words, so the plan lists the value endpoint. It holds by computation.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:269` (`writes`) -/
theorem keccakKey_lowersWrites (sponge : Bool) :
    Reduce.Ports.Ported.lowersWrites (keccakWords sponge keccakKeyCalls)
      (keccakRoutes sponge keccakKeyCalls) = true := by
  revert sponge
  decide

namespace PortInventory

variable {S A : Type}
  {contracts : PortId → PortFamilyContract (committedBundle shape) S} {ids : List PortId}
  {preceding : List (HostedClaim (committedBundle shape))}
  {view : BinaryView (committedBundle shape)} {drawCount : ℕ}
  {outerSpec preSpec afterSpec bytecodeSpec : OracleProtocolSpec}
  {stage : CycleStage (committedBundle shape)}
  {host : BinaryHost view drawCount outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec}
  {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]
  (placed : shape.core.Placed) (pc : UInt64) (geometry : Reduce.Ports.Epoch1.Geometry)
  (compatible : shape.IndexCompatible) {keccakShape : KeccakShape}
  (hlogs : LocalLogsOf keccakShape shape.records) (inputs : UnreadInputs shape)

/-- **The two-family port exit over the run's committed tables.** It is
`holds_checked_of_read_plans` at the run's inventory `committedInventory`. The Keccak records
are partition `sponge`'s padded table in the run's corners. The Xbigint records are class
`flavour`'s table, with the header's capacity and live count.

How to read it. `placed`, `pc`, `geometry`, `compatible`, `hlogs`, `mirrors` and
`inputs` are the inputs of `committedInventory`. `compatible` is the shape's admission.

Why each new premise is there:
* `bigintCells`: the placement gives class `flavour` its cells, so the class table has a row for
  each live record (`classLive_le_committedClassTables`).
* `keccakPadded`, `bigintPadded`: each port with digits has padding blocks, so the plan lists
  its padding read. With `keccakPositive` and `bigintPositive`, every base digit has positive
  width, as in Rust's pointer layouts. These replace `keccakLists` and `bigintLists`.
* `groupFlags`: the Keccak link's `GroupFlags` check accepts every corner at a good draw. It
  replaces `corners`, which follows from it (`corners_of_groupFlagsAccepted`).
* `occupied`: among the families that are not crossings, the run occupies exactly the two
  families of the exit. The inventory's occupied families are `Composition.Full.occupied shape`.

The other premises read as in `holds_checked_of_read_plans`.

`crates/binary-jolt-verifier/src/verifier/lanes.rs:149` (`CycleSession::port_prefix`) -/
theorem holds_checked_of_committed_tables (link : host.CycleJoin stage)
    (sent : link.Pre → PortedClaims (committedInventory placed pc geometry compatible hlogs
      mirrors inputs).providerCount)
    (reported : host.Joined → PortedClaims (committedInventory placed pc geometry
      compatible hlogs mirrors inputs).providerCount)
    (reported_after : ∀ u out (data : (committedBundle shape).Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims (committedInventory placed pc geometry compatible hlogs mirrors
      inputs).providerCount) (data : (committedBundle shape).Data)
    {s : Choreo .oracle (.base (committedBundle shape)) (committedBundle shape) Unit Unit A p}
      {checkedOut : A → (committedBundle shape).Data → Prop}
    {readErr : Errors p}
    (memory : Checked s data ((committedInventory placed pc geometry compatible hlogs
      mirrors inputs).MemoryHolds claims data) checkedOut readErr)
    (keeps : ∀ tr, (s.eval data tr).2.2 = data) (statement : A → S)
    {admitted : Verifier.Admitted} (trace : (committedBundle shape).Data → BitTable admitted)
    (nativeConfig : NativeConfiguration admitted) (occupancy : Occupancy)
    (points : A → Points admitted)
    (coefficients : A → Fin (17 + addedDraws nativeConfig occupancy) → F128)
    (nativeTargets : A → Fin (bytecodeShape admitted).claimCount → F128)
    (frame : PlacedHeader) (bits : (committedBundle shape).Data → PlacedBits frame)
    (input : S → Input (Geometry.ofPlaced frame))
    (sponge : Bool) (keccakEndpoints : S → List Endpoint)
    (flavour : Fin 10) (bigintEndpoints : S → List Endpoint)
    (bigintWeights : ClassLinkReads (committedBundle shape) S (bigintRecordBits
      (Bigint.capacitiesOf shape.records flavour)))
    (crossing : ∀ id ∈ ids, id ≠ .keccak sponge → id ≠ .bigint flavour →
      ∃ family, contracts id = crossingContract _ family (placedView frame bits) input)
    (portedPoints : PortedPoints)
    (keccakLayouts : PortedLayouts (keccakPortCount sponge))
    (keccakIndicator :
      (committedBundle shape).Data → PointerOf → ℕ → Vertex (keccakRecordBits (cornerCapacityOf
        keccakShape shape.records sponge)) → ℕ → F128)
    (keccakReads : FamilyReadPlan (keccakPortCount sponge))
    (keccakConstant : EndpointKey → Bool) (keccakAliasClass : EndpointKey → Option ℕ)
    (keccakRouter : LinkAddressReads (committedBundle shape) S (keccakRecordBits (cornerCapacityOf
      keccakShape shape.records sponge)))
    (keccakTerms : List (Fin (keccakPortCount sponge) × LinkSelector))
    (keccakPointBits : ℕ) (keccakMemberClaims : Reduce.Ports.Ported.PortedClaims S)
    (keccakDegrees : PortedDegrees (keccakLaneBits sponge keccakKeyCalls)
      (keccakRecordBits (cornerCapacityOf keccakShape shape.records sponge)))
    (keccakLaws : (keccakDescriptor sponge keccakKeyCalls (cornerCapacityOf keccakShape
      shape.records sponge) ((committedTables compatible hlogs mirrors).keccak sponge)
      claims.router.point keccakEndpoints (PortedGeometry.ofLayouts keccakLayouts portedPoints
        keccakIndicator (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls)
        (fun data => keccakSelector ((committedTables compatible hlogs mirrors).keccak sponge data))
        (fun data => keccakIncrement sponge claims.router.point ((committedTables compatible hlogs
          mirrors).keccak sponge data))
        (PortedPlan.ofReadPlan keccakReads keccakLayouts (keccakWords sponge keccakKeyCalls)
          (keccakRoutes sponge keccakKeyCalls) keccakConstant keccakAliasClass .flags)
        keccakPointBits ((committedInventory placed pc geometry compatible hlogs mirrors
          inputs).layoutClaims claims (.keccak sponge) keccakMemberClaims)
        keccakDegrees)).DegreeLaws)
    (keccakPadded : ∀ π, 0 < (keccakLayouts.baseWidths π).length → keccakReads.padded π = true)
    (keccakPositive : ∀ π, ∀ w ∈ keccakLayouts.baseWidths π, 0 < w)
    (keccakAliases : ∀ data draws, AliasesShareLinearParts keccakConstant keccakAliasClass
      ((PortedPlan.ofReadPlan keccakReads keccakLayouts (keccakWords sponge keccakKeyCalls)
        (keccakRoutes sponge keccakKeyCalls) keccakConstant keccakAliasClass
        (.flags : FamilySelector (keccakRecordBits (cornerCapacityOf keccakShape shape.records
          sponge)) 2)).candidateReads
          keccakLayouts (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls))
      (PortedLayouts.keyLinear (laneBits := keccakLaneBits sponge keccakKeyCalls) keccakLayouts
        portedPoints (keccakReads.lowest / 8) (keccakWords sponge keccakKeyCalls)
        (keccakRoutes sponge keccakKeyCalls) (keccakSelector ((committedTables compatible hlogs
          mirrors).keccak sponge data))
        (keccakIncrement sponge claims.router.point ((committedTables compatible hlogs
          mirrors).keccak sponge data)) (keccakIndicator data)
        draws))
    (keccakUnstraddled : keccakReads.straddle = false)
    (keccakTermFlags : ∀ term ∈ keccakTerms, ∀ f, term.2 = .flag f →
      f ∈ sentFlags (FamilySelector.flags (recordBits := keccakRecordBits (cornerCapacityOf
        keccakShape shape.records sponge))).source
        (keccakWords sponge keccakKeyCalls))
    (bigintLayouts : PortedLayouts (bigintPortCount flavour))
    (bigintIndicator :
      (committedBundle shape).Data → PointerOf → ℕ → Vertex (bigintRecordBits (Bigint.capacitiesOf
        shape.records flavour)) → ℕ → F128)
    (bigintReads : FamilyReadPlan (bigintPortCount flavour))
    (bigintConstant : EndpointKey → Bool) (bigintAliasClass : EndpointKey → Option ℕ)
    (bigintRouter : LinkAddressReads (committedBundle shape) S (bigintRecordBits
      (Bigint.capacitiesOf shape.records flavour)))
    (bigintTerms : List (Fin (bigintPortCount flavour) × LinkSelector))
    (bigintPointBits : ℕ) (bigintMemberClaims : Reduce.Ports.Ported.PortedClaims S)
    (bigintDegrees : PortedDegrees (bigintLaneBits flavour) (bigintRecordBits (Bigint.capacitiesOf
      shape.records flavour)))
    (bigintLaws : (bigintDescriptor flavour (Bigint.capacitiesOf shape.records flavour) (classLive
      shape flavour) (committedClassTables mirrors flavour) claims.router.point
      bigintEndpoints (PortedGeometry.ofLayouts bigintLayouts portedPoints bigintIndicator
        (bigintWords flavour) (bigintRoutes flavour) (fun _ => bigintSelector (classLive shape
          flavour))
        (fun data => bigintIncrement flavour claims.router.point (committedClassTables mirrors
          flavour data))
        (PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
          (bigintRoutes flavour) bigintConstant bigintAliasClass (.tiles (bigintSelector (classLive
            shape flavour))))
        bigintPointBits ((committedInventory placed pc geometry compatible hlogs mirrors
          inputs).layoutClaims claims (.bigint flavour) bigintMemberClaims)
        bigintDegrees)).DegreeLaws)
    (bigintPadded : ∀ π, 0 < (bigintLayouts.baseWidths π).length → bigintReads.padded π = true)
    (bigintPositive : ∀ π, ∀ w ∈ bigintLayouts.baseWidths π, 0 < w)
    (bigintAliases : ∀ data draws, AliasesShareLinearParts bigintConstant bigintAliasClass
      ((PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
        (bigintRoutes flavour) bigintConstant bigintAliasClass
        (.tiles (bigintSelector (recordBits := bigintRecordBits (Bigint.capacitiesOf
          shape.records flavour)) (classLive shape flavour)))).candidateReads bigintLayouts
          (bigintWords flavour)
          (bigintRoutes flavour))
      (PortedLayouts.keyLinear (laneBits := bigintLaneBits flavour) bigintLayouts portedPoints
        (bigintReads.lowest / 8) (bigintWords flavour) (bigintRoutes flavour)
        (bigintSelector (classLive shape flavour))
        (bigintIncrement flavour claims.router.point (committedClassTables mirrors flavour data))
          (bigintIndicator data)
        draws))
    (bigintUnstraddled : bigintReads.straddle = false)
    (bigintLinked : bigintReads.linked = true)
    (bigintTermFlags : ∀ term ∈ bigintTerms, ∀ f, term.2 = .flag f →
      f ∈ sentFlags (FamilySelector.tiles (bigintSelector (recordBits :=
        bigintRecordBits (Bigint.capacitiesOf shape.records flavour)) (classLive shape
          flavour))).source (bigintWords flavour))
    (earlyPartitions : List (EarlyPartition (committedBundle shape))) (recordClaims : List
      (HostedClaim (committedBundle shape)))
    (split : preceding = earlyClaims earlyPartitions ++ recordClaims)
    (recordLaws : ∀ c ∈ recordClaims, OwnTerminalLaw c)
    (keccakListed : PortId.keccak sponge ∈ ids) (bigintListed : PortId.bigint flavour ∈ ids)
    (keccakNamed : contracts (.keccak sponge) = ((PortedFamily.ofDescriptor _ keccakLaws).withLinks
      (keccakAddressLinks ((keccakRouter.withReadPlan keccakTerms keccakReads keccakLayouts
        (keccakWords sponge keccakKeyCalls) keccakConstant).onLayouts
        (laneBits := keccakLaneBits sponge keccakKeyCalls) keccakLayouts portedPoints
        keccakIndicator (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls)
        (fun data => keccakSelector ((committedTables compatible hlogs mirrors).keccak sponge data))
        (PortedPlan.ofReadPlan keccakReads keccakLayouts (keccakWords sponge keccakKeyCalls)
          (keccakRoutes sponge keccakKeyCalls) keccakConstant keccakAliasClass .flags)))).contract)
    (bigintNamed : contracts (.bigint flavour) = ((PortedFamily.ofDescriptor _ bigintLaws).withLinks
      (bigintAddressLinks ((bigintRouter.withReadPlan bigintTerms bigintReads bigintLayouts
        (bigintWords flavour) bigintConstant).onLayouts
        (laneBits := bigintLaneBits flavour) bigintLayouts portedPoints bigintIndicator
        (bigintWords flavour) (bigintRoutes flavour) (fun _ => bigintSelector (classLive shape
          flavour))
        (PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
          (bigintRoutes flavour) bigintConstant bigintAliasClass (.tiles (bigintSelector (classLive
            shape flavour)))))
        (bigintLayouts.classLinkReads (laneBits := bigintLaneBits flavour) portedPoints
          bigintIndicator (bigintWords flavour) (bigintRoutes flavour)
          (PortedPlan.ofReadPlan bigintReads bigintLayouts (bigintWords flavour)
            (bigintRoutes flavour) bigintConstant bigintAliasClass (.tiles (bigintSelector
              (classLive shape flavour))))
          bigintWeights.linkPoint bigintWeights.tile bigintWeights.weight))).contract)
    (occupied : ∀ id : PortId, id.straddle? = none →
      (Composition.Full.occupied shape id = true ↔ id = .bigint flavour ∨ id = .keccak sponge))
    (keccakRegistered : ∀ a, checkedOut a data →
      keccakEndpoints (statement a) = claims.router.endpoints (.keccak sponge))
    (bigintRegistered : ∀ a, checkedOut a data →
      bigintEndpoints (statement a) = claims.router.endpoints (.bigint flavour))
    (groupFlags : GroupFlagsAccepted (committedCorners compatible hlogs committedKeccakRecords)
      data)
    (bigintCells : (classCells shape mirrors flavour).isSome = true)
    {portPost : A → PortOutput contracts ids ×
      Hosted.HostOutput (bytecodeShape admitted)
        (claimShapes preceding ++ portShapes contracts ids) → (committedBundle shape).Data → Prop}
    (finish : ∀ a draws result e, result.2.2.2.2.isNone = true →
      portPost a (portOutput contracts ids draws preceding result, result) e →
      (result, e) ∈ Hosted.hostOutputLanguage
        (bytecodeNative (bundle := (committedBundle shape)) trace nativeConfig occupancy (points a)
          (coefficients a))
        (membersAt contracts ids preceding (statement a) draws)) :
    Checked (bindPair s fun a => portProtocol contracts ids
        (bytecodeNative (bundle := (committedBundle shape)) trace nativeConfig occupancy (points a)
          (coefficients a))
        preceding (nativeTargets a) (statement a)) data
      ((link.portedExit (committedInventory placed pc geometry compatible hlogs mirrors
        inputs) sent reported reported_after).Holds claims data)
      (fun out e => checkedOut out.1 data ∧ portPost out.1 out.2 e)
      (pairErrors readErr (errors (drawErrors contracts ids) (errors (q := OracleProtocolSpec.done)
        (Hosted.hostRbrError (bytecodeShape admitted)
          (claimShapes preceding ++ portShapes contracts ids)) (fun _ => 0)))) :=
  holds_checked_of_read_plans link
    (committedInventory placed pc geometry compatible hlogs mirrors inputs) sent reported
    reported_after claims data memory keeps statement trace nativeConfig occupancy points
    coefficients nativeTargets frame bits input sponge _ _ keccakEndpoints flavour _ _ _
    bigintEndpoints bigintWeights crossing portedPoints keccakLayouts keccakIndicator keccakReads
    keccakConstant keccakAliasClass keccakRouter keccakTerms keccakPointBits keccakMemberClaims
    keccakDegrees keccakLaws
    (PortedPlan.ofReadPlan_listsReads _ _ _ _ _ _ _ (keccakKey_lowersWrites sponge) keccakPadded
      keccakPositive)
    keccakAliases keccakUnstraddled keccakTermFlags
    bigintLayouts bigintIndicator bigintReads bigintConstant bigintAliasClass bigintRouter
    bigintTerms bigintPointBits bigintMemberClaims bigintDegrees bigintLaws
    (PortedPlan.ofReadPlan_listsReads _ _ _ _ _ _ _
      (Reduce.Ports.Ported.bigint_lowersWrites flavour) bigintPadded bigintPositive)
    bigintAliases bigintUnstraddled bigintLinked bigintTermFlags earlyPartitions recordClaims split
    recordLaws keccakListed bigintListed keccakNamed bigintNamed occupied
    (committedBy_committedInventory placed pc geometry compatible hlogs mirrors inputs
      (.keccak sponge) rfl data)
    (committedBy_committedInventory placed pc geometry compatible hlogs mirrors inputs
      (.bigint flavour) rfl data)
    keccakRegistered bigintRegistered shape.records
    (committedCorners compatible hlogs committedKeccakRecords) rfl rfl
    (corners_of_groupFlagsAccepted groupFlags) ⟨rfl, rfl⟩
    compatible.records.1 (classLive_le_committedClassTables mirrors bigintCells data) finish

end PortInventory

end BinaryJoltQed.Piop.Binary
