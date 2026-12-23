import BinaryJoltQed.Piop.Binary.Proofs.PortExit.Continuation
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.NativeTerms
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Keccak
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Bigint
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.LinkMembers
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.Address
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.LinkWeights
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.ProviderLaws
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.LayoutOpens
import BinaryJoltQed.Piop.Bigint.Proofs.Registration
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.CrossingTerms
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.LawfulDraws
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ZicclsmPorts

/-!
# The ported exit with one Keccak family and one Xbigint family

The port reduction closes the host of `memory.bytecode`. Its batch lists the crossing families,
one Keccak partition and one Xbigint flavour, each with its link members. The two last are the
exit's providers. This file proves that the memory read batch and this port reduction, run in
order, check the whole ported exit (`PortInventory.holds_checked_of_keccak_bigint`).

## How the pieces fit

* `holds_checked_of_port_continuation` composes the memory segment and the port reduction. The
  bytecode host's points, coefficients and native targets are built from the memory output.
* `portProtocol_checked_of_lawful` gives the port reduction's soundness for a true host input.
  Its term premise comes from the bytecode host (`termsAgree_of_bytecode_host`).
* Every family is lawful: the two ported families by `withLinks_contract_lawful`, the crossing
  families by `zicclsmContract_lawful`.
* `cubeSum_keccakProvider` and `cubeSum_bigintProvider` give each provider's true increment.
* `keccakAddressLinks_readFields` and `bigintAddressLinks_readFields` show the link members read
  the honest fields.
* `liveWithin_of_valid` bounds the Xbigint live count by its capacity.

## What remains as a premise

The theorem's docstring lists each premise and what would prove it. In short: the layout
geometries' plan laws (`keccakLists` to `bigintRouted`, which give the fields' reader laws
through `ofLayouts_fieldsOpenColumns`), the link readers' laws (`keccakAddressOpens` to
`bigintCycleOpens`), the
earlier claims' own-terminal laws (`ownLaws`), the inventory's two providers and their claims
(`slots` to `bigintSent`), the committed records and the router's endpoints (`keccakCommitted`
to `bigintRegistered`), the record bounds (`keccakFits` to `bigintTable`) and the host's final
output check (`finish`).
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
open Memory.Read.Epoch1 (Endpoint FamilyReads)
open Reduce.Ports (HostedClaim claimShapes)
open Reduce.Ports.General
open Reduce.Ports.Epoch1 (Geometry Input PlacedBits Tables)
open Reduce.Ports.Ported (PortedFamily PortedDescriptor PortedGeometry keccakDescriptor
  bigintDescriptor keccakKeyCalls keccakLaneBits keccakRecordBits keccakPortCount bigintLaneBits
  bigintRecordBits bigintPortCount cubeSum_keccakProvider cubeSum_bigintProvider
  termsAgree_of_bytecode_host OwnTerminalLaw crossingContract placedView LinkAddressReads
  ClassLinkReads keccakAddressLinks bigintAddressLinks)
open Reduce.Ports.Ported.LinkAddressReads (keccakAddressLinks_readFields
  bigintAddressLinks_readFields)
open Reduce.Ports (Vertex)
open Reduce.Ports.Ported (PortedPoints PortedLayouts PortedPlan PortedDegrees PointerOf
  AliasesShareLinearParts keccakWords keccakRoutes keccakSelector keccakIncrement bigintWords
  bigintRoutes bigintSelector bigintIncrement pushedWeight ofLayouts_fieldsOpenColumns)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord)

namespace PortInventory

variable {O : OracleBundle} {S A : Type}
  {contracts : PortId → PortFamilyContract O S} {ids : List PortId}
  {preceding : List (HostedClaim O)}
  {view : BinaryView O} {drawCount : ℕ}
  {outerSpec preSpec afterSpec bytecodeSpec : OracleProtocolSpec}
  {stage : CycleStage O}
  {host : BinaryHost view drawCount outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec}
  {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]

/-- The family of each provider slot when there are two: `first` at `firstSlot`, `second`
elsewhere. -/
private def slotFamily {n : ℕ} (firstSlot : Fin n) (first second : PortedFamily O S) (k : Fin n) :
    PortedFamily O S :=
  if k = firstSlot then first else second

/-- A fact that holds at both slots, each with its own family, holds at every slot. -/
private theorem slotFamily_cases {n : ℕ} {firstSlot secondSlot : Fin n}
    (slots : ∀ k, k = firstSlot ∨ k = secondSlot) (distinct : firstSlot ≠ secondSlot)
    (first second : PortedFamily O S) (P : Fin n → PortedFamily O S → Prop)
    (atFirst : P firstSlot first) (atSecond : P secondSlot second) (k : Fin n) :
    P k (slotFamily firstSlot first second k) := by
  rcases slots k with rfl | rfl
  · simpa [slotFamily] using atFirst
  · simpa [slotFamily, Ne.symm distinct] using atSecond

/-- Every family of the batch is lawful: the two ported families by premise, the crossing
families because each is a straddle family's contract (`zicclsmContract_lawful`). -/
private theorem batch_lawful {sponge : Bool} {flavour : Fin 10} {keccak bigint : PortedFamily O S}
    {geometry : Geometry} {tables : O.Data → Tables geometry} {input : S → Input geometry}
    (keccakNamed : contracts (.keccak sponge) = keccak.contract)
    (bigintNamed : contracts (.bigint flavour) = bigint.contract)
    (keccakLawful : keccak.contract.Lawful) (bigintLawful : bigint.contract.Lawful)
    (crossing : ∀ id ∈ ids, id ≠ .keccak sponge → id ≠ .bigint flavour →
      ∃ family, contracts id = crossingContract geometry family tables input) :
    ∀ id ∈ ids, (contracts id).Lawful := by
  intro id hid
  by_cases hk : id = .keccak sponge
  · subst hk
    rw [keccakNamed]
    exact keccakLawful
  by_cases hb : id = .bigint flavour
  · subst hb
    rw [bigintNamed]
    exact bigintLawful
  obtain ⟨family, named⟩ := crossing id hid hk hb
  rw [named]
  intro statement first data n slice affine index
  exact zicclsmContract_lawful geometry tables family (input statement) first data slice affine
    index

/-- **The memory segment and a port reduction whose two providers are two families.** This is
`holds_checked_of_port_continuation` with the two provider families named, and the port
reduction's soundness from `portProtocol_checked_of_lawful`. -/
private theorem holds_checked_of_two_families (link : host.CycleJoin stage)
    (inventory : PortInventory O)
    (sent : link.Pre → PortedClaims inventory.providerCount)
    (reported : host.Joined → PortedClaims inventory.providerCount)
    (reported_after : ∀ u out (data : O.Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims inventory.providerCount) (data : O.Data)
    {s : Choreo .oracle (.base O) O Unit Unit A p} {checkedOut : A → O.Data → Prop}
    {readErr : Errors p}
    (memory : Checked s data (inventory.MemoryHolds claims data) checkedOut readErr)
    (keeps : ∀ tr, (s.eval data tr).2.2 = data) (statement : A → S)
    {shape : Hosted.NativeShape} (native : A → Hosted.NativePart O shape)
    (nativeTargets : A → Fin shape.claimCount → F128) (first second : PortedFamily O S)
    {firstSlot secondSlot : Fin inventory.providerCount}
    (slots : ∀ k, k = firstSlot ∨ k = secondSlot) (distinct : firstSlot ≠ secondSlot)
    (firstListed : inventory.providerId firstSlot ∈ ids)
    (secondListed : inventory.providerId secondSlot ∈ ids)
    (firstNamed : contracts (inventory.providerId firstSlot) = first.contract)
    (secondNamed : contracts (inventory.providerId secondSlot) = second.contract)
    (firstSent : ∀ a, first.residual (statement a) = claims.increments firstSlot)
    (secondSent : ∀ a, second.residual (statement a) = claims.increments secondSlot)
    (firstTrue : ∀ a, checkedOut a data →
      Hosted.cubeSum (first.incrementSummand (statement a) data) =
        (inventory.provider claims.router firstSlot data).incrementPart claims.router.point)
    (secondTrue : ∀ a, checkedOut a data →
      Hosted.cubeSum (second.incrementSummand (statement a) data) =
        (inventory.provider claims.router secondSlot data).incrementPart claims.router.point)
    (lawful : ∀ id ∈ ids, (contracts id).Lawful)
    (agree : ∀ a draws,
      Hosted.TermsAgree (native a) (membersAt contracts ids preceding (statement a) draws))
    {portPost : A → PortOutput contracts ids ×
      Hosted.HostOutput shape (claimShapes preceding ++ portShapes contracts ids) → O.Data → Prop}
    (finish : ∀ a draws result e, result.2.2.2.2.isNone = true →
      portPost a (portOutput contracts ids draws preceding result, result) e →
      (result, e) ∈ Hosted.hostOutputLanguage (native a)
        (membersAt contracts ids preceding (statement a) draws)) :
    Checked (bindPair s fun a => portProtocol contracts ids (native a) preceding (nativeTargets a)
        (statement a)) data
      ((link.portedExit inventory sent reported reported_after).Holds claims data)
      (fun out e => checkedOut out.1 data ∧ portPost out.1 out.2 e)
      (pairErrors readErr (errors (drawErrors contracts ids) (errors (q := OracleProtocolSpec.done)
        (Hosted.hostRbrError shape (claimShapes preceding ++ portShapes contracts ids))
        (fun _ => 0)))) :=
  holds_checked_of_port_continuation link inventory sent reported reported_after claims data
    memory keeps native preceding nativeTargets statement (slotFamily firstSlot first second)
    (fun k => slotFamily_cases slots distinct first second
      (fun k _ => inventory.providerId k ∈ ids) firstListed secondListed k)
    (fun k => slotFamily_cases slots distinct first second
      (fun k f => contracts (inventory.providerId k) = f.contract) firstNamed secondNamed k)
    (fun a k => slotFamily_cases slots distinct first second
      (fun k f => f.residual (statement a) = claims.increments k) (firstSent a) (secondSent a) k)
    (fun a hOut k => slotFamily_cases slots distinct first second
      (fun k f => Hosted.cubeSum (f.incrementSummand (statement a) data) =
        (inventory.provider claims.router k data).incrementPart claims.router.point)
      (firstTrue a hOut) (secondTrue a hOut) k)
    fun a => portProtocol_checked_of_lawful contracts ids (native a) preceding (nativeTargets a)
      (statement a) data lawful (agree a) (finish a)

/-- **The memory read batch and a port reduction with a Keccak and an Xbigint family check the
whole ported exit.** The port reduction closes the bytecode host. Its batch lists the crossing
families over the placed sheets, the Keccak partition `sponge` and the Xbigint flavour
`flavour`, each with its link members. The two last are the exit's providers. If the port
exit's claims are false, the memory segment and the port reduction pass their checks with both
output tests true only on a bad draw.

How to read it. The output test reads the pair `(a, b)` of the two outputs, as in
`holds_checked_of_ports`. The bytecode host is built from the memory output `a`: its points
`points a`, its batching coefficients `coefficients a` and its native targets `nativeTargets a`.
Both descriptors read the bit point $r_{\mathrm{bit}}$ of the claims'
router, `claims.router.point`. The Keccak descriptor lowers the flavours of a key's port plan,
`keccakKeyCalls`. The Xbigint descriptor reads the first `live` rows of its table. Any geometry
serves, such as `keccakGeometry` built from the endpoint plan.

Why each premise is there, and what would discharge each one that remains.
* `memory`, `keeps`: the memory segment, as in `holds_checked_of_ports`.
* `frame` to `crossing`: every family other than the two ported ones is a straddle family over
  the placed sheets. This is the shape of the batch, so it stays a premise.
* `portedPoints` to `bigintRouted`: each family's geometry is the layout geometry
  `PortedGeometry.ofLayouts` over its own layouts, indicator columns and plan. Both read the
  points `portedPoints` drawn before the port reduction. The equations `keccakLayout` and
  `bigintLayout` say so. The remaining five premises per family are the plan laws of
  `ofLayouts_fieldsOpenColumns`, which shows the readers find each column in the honest
  fields. The plan laws are facts about the public plan.
* `keccakAddressOpens`, `bigintAddressOpens`, `bigintCycleOpens`: the readers give each read of
  the `LinkAddr` member and the cycle digits of the `LinkWeights` member. With them the link
  members read the honest fields. A reader law for the layout geometry would prove them.
* `ownLaws`: each earlier claim reads only its own outputs. `integerRecord_ownTerminalLaw`,
  `binaryRecord_ownTerminalLaw` and `bigintRecord_ownTerminalLaw` prove it per record claim.
* `keccakListed` to `bigintNamed`: the batch runs each ported family under its name. This is
  the shape of the batch.
* `slots`, `keccakId`, `bigintId`: the inventory's providers are the two ported families. No
  lemma on this head computes `providerIds`. Missing: when the run occupies no other provider,
  `providerIds = [.bigint flavour, .keccak sponge]`, from `mem_providerIds` and the order of
  `providerOrder`. Those two slots then give all three premises.
* `keccakSent`, `bigintSent`: each layout geometry's claims record sends the provider's
  increment claim as the family's residual. The claims records are inputs here. Rust takes the
  residual from the port prefix's delta
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:104`, in
  `PortBatchInputs::new`). Missing: a constructor of the layout claims from the port prefix
  whose `residualClaim` is that delta.
* `keccakCommitted`, `bigintCommitted`: the inventory commits each family's records. For
  Xbigint these are the first `live` rows of the table. The record check would prove them.
* `keccakRegistered`, `bigintRegistered`: each descriptor's endpoints are the router's. A lemma
  that the port statement carries the router's endpoints would prove them.
* `keccakFits`, `keccakOneFlag`: the Keccak table's capacity holds its active records, and each
  sets one flag. No lemma on this head proves either. Missing for `keccakFits`: the Keccak
  record entries bound the active records by the capacity, as `liveWithin_of_valid` does for
  Xbigint. Missing for `keccakOneFlag`: each active record sets at least one flag.
  `keccakFlagsExclusive_of_groupFlags` gives at most one, off a bad draw.
* `bigintCounts`, `entriesValid`, `bigintTable`: the capacity and the live count are those of
  valid record entries, so the capacity holds the live records (`liveWithin_of_valid`). The
  table has a row for each live record. Missing for `bigintTable`: the committed table has
  `bigintCapacity` rows. With `liveWithin_of_valid` that would prove it.
* `finish`: the host's final output check, as in `portProtocol_checked_of_lawful`. It says:
  when no port terminal defers and `portPost` accepts, the host output is true. That is, the
  native values are the bytecode native part's values at the native point, each member's
  outputs are its true outputs at its point, and the residual is the deferred member's term
  (`Hosted.hostOutputLanguage`). It holds trivially when `portPost` is that language. In Rust
  the host's output claims pass to `reduce.cycles` and then to the opening
  (`crates/binary-jolt-verifier/src/verifier/openings.rs:39`, in `verify_stream`). Their
  soundness would give it. No theorem on this head composes the bytecode host's output with
  those stages; `Reduce.Cycles.output_iff` covers only the cycle reduction's own host.

`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs:85` (`PortExit::trace`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:125` (`prepare_ports`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:470`
(`with_port_members`) -/
theorem holds_checked_of_keccak_bigint (link : host.CycleJoin stage) (inventory : PortInventory O)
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
    (keccakGeometry : PortedGeometry O S (keccakLaneBits sponge keccakKeyCalls)
      (keccakRecordBits keccakCapacity) 2 (keccakPortCount sponge))
    (keccakLaws : (keccakDescriptor sponge keccakKeyCalls keccakCapacity keccakRecords
      claims.router.point keccakEndpoints keccakGeometry).DegreeLaws)
    (keccakAddress : LinkAddressReads O S (keccakRecordBits keccakCapacity))
    (flavour : Fin 10) (bigintCapacity live : ℕ)
    (bigintRecords : O.Data → List (BigintPortRecord flavour))
    (bigintEndpoints : S → List Endpoint)
    (bigintGeometry : PortedGeometry O S (bigintLaneBits flavour) (bigintRecordBits bigintCapacity)
      1 (bigintPortCount flavour))
    (bigintLaws : (bigintDescriptor flavour bigintCapacity live bigintRecords claims.router.point
      bigintEndpoints bigintGeometry).DegreeLaws)
    (bigintAddress : LinkAddressReads O S (bigintRecordBits bigintCapacity))
    (bigintWeights : ClassLinkReads O S (bigintRecordBits bigintCapacity))
    (crossing : ∀ id ∈ ids, id ≠ .keccak sponge → id ≠ .bigint flavour →
      ∃ family, contracts id = crossingContract _ family (placedView frame bits) input)
    (portedPoints : PortedPoints)
    (keccakLayouts : PortedLayouts (keccakPortCount sponge))
    (keccakIndicator :
      O.Data → PointerOf → ℕ → Vertex (keccakRecordBits keccakCapacity) → ℕ → F128)
    (keccakPlan : PortedPlan (keccakRecordBits keccakCapacity) 2 (keccakPortCount sponge))
    (keccakPointBits : ℕ) (keccakClaims : Reduce.Ports.Ported.PortedClaims S)
    (keccakDegrees : PortedDegrees (keccakLaneBits sponge keccakKeyCalls)
      (keccakRecordBits keccakCapacity))
    (keccakLayout : keccakGeometry = PortedGeometry.ofLayouts keccakLayouts portedPoints
      keccakIndicator (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls)
      (fun data => keccakSelector (keccakRecords data))
      (fun data => keccakIncrement sponge claims.router.point (keccakRecords data)) keccakPlan
      keccakPointBits keccakClaims keccakDegrees)
    (keccakLists : keccakPlan.ListsReads keccakLayouts (keccakWords sponge keccakKeyCalls)
      (keccakRoutes sponge keccakKeyCalls))
    (keccakAliases : ∀ data draws, AliasesShareLinearParts keccakPlan.constantRead
      keccakPlan.aliasClass (keccakPlan.candidateReads keccakLayouts
        (keccakWords sponge keccakKeyCalls) (keccakRoutes sponge keccakKeyCalls))
      (PortedLayouts.keyLinear (laneBits := keccakLaneBits sponge keccakKeyCalls) keccakLayouts
        portedPoints keccakPlan.origin (keccakWords sponge keccakKeyCalls)
        (keccakRoutes sponge keccakKeyCalls) (keccakSelector (keccakRecords data))
        (keccakIncrement sponge claims.router.point (keccakRecords data)) (keccakIndicator data)
        draws))
    (keccakHeads : keccakPlan.DirectHeadsLaneFree keccakLayouts)
    (keccakTiles : ∀ f table, keccakPlan.source f = .tile table →
      ∀ data, keccakSelector (keccakRecords data) f = table)
    (keccakRouted : ∀ f π, keccakRoutes sponge keccakKeyCalls f π = true →
      0 < keccakWords sponge keccakKeyCalls f π)
    (bigintLayouts : PortedLayouts (bigintPortCount flavour))
    (bigintIndicator :
      O.Data → PointerOf → ℕ → Vertex (bigintRecordBits bigintCapacity) → ℕ → F128)
    (bigintPlan : PortedPlan (bigintRecordBits bigintCapacity) 1 (bigintPortCount flavour))
    (bigintPointBits : ℕ) (bigintClaims : Reduce.Ports.Ported.PortedClaims S)
    (bigintDegrees : PortedDegrees (bigintLaneBits flavour) (bigintRecordBits bigintCapacity))
    (bigintLayout : bigintGeometry = PortedGeometry.ofLayouts bigintLayouts portedPoints
      bigintIndicator (bigintWords flavour) (bigintRoutes flavour) (fun _ => bigintSelector live)
      (fun data => bigintIncrement flavour claims.router.point (bigintRecords data)) bigintPlan
      bigintPointBits bigintClaims bigintDegrees)
    (bigintLists : bigintPlan.ListsReads bigintLayouts (bigintWords flavour) (bigintRoutes flavour))
    (bigintAliases : ∀ data draws, AliasesShareLinearParts bigintPlan.constantRead
      bigintPlan.aliasClass (bigintPlan.candidateReads bigintLayouts (bigintWords flavour)
        (bigintRoutes flavour))
      (PortedLayouts.keyLinear (laneBits := bigintLaneBits flavour) bigintLayouts portedPoints
        bigintPlan.origin (bigintWords flavour) (bigintRoutes flavour) (bigintSelector live)
        (bigintIncrement flavour claims.router.point (bigintRecords data)) (bigintIndicator data)
        draws))
    (bigintHeads : bigintPlan.DirectHeadsLaneFree bigintLayouts)
    (bigintTiles : ∀ f table, bigintPlan.source f = .tile table → bigintSelector live f = table)
    (bigintRouted : ∀ f π, bigintRoutes flavour f π = true → 0 < bigintWords flavour f π)
    (keccakAddressOpens : keccakAddress.OpensLinkAddress (keccakDescriptor sponge keccakKeyCalls
      keccakCapacity keccakRecords claims.router.point keccakEndpoints keccakGeometry))
    (bigintAddressOpens : bigintAddress.OpensLinkAddress (bigintDescriptor flavour bigintCapacity
      live bigintRecords claims.router.point bigintEndpoints bigintGeometry))
    (bigintCycleOpens : bigintWeights.OpensLinkCycle (bigintDescriptor flavour bigintCapacity
      live bigintRecords claims.router.point bigintEndpoints bigintGeometry))
    (ownLaws : ∀ c ∈ preceding, OwnTerminalLaw c)
    (keccakListed : PortId.keccak sponge ∈ ids) (bigintListed : PortId.bigint flavour ∈ ids)
    (keccakNamed : contracts (.keccak sponge) = ((PortedFamily.ofDescriptor (keccakDescriptor
      sponge keccakKeyCalls keccakCapacity keccakRecords claims.router.point keccakEndpoints
      keccakGeometry) keccakLaws).withLinks (keccakAddressLinks keccakAddress)).contract)
    (bigintNamed : contracts (.bigint flavour) = ((PortedFamily.ofDescriptor (bigintDescriptor
      flavour bigintCapacity live bigintRecords claims.router.point bigintEndpoints
      bigintGeometry) bigintLaws).withLinks
        (bigintAddressLinks bigintAddress bigintWeights)).contract)
    (keccakSlot bigintSlot : Fin inventory.providerCount)
    (slots : ∀ k, k = keccakSlot ∨ k = bigintSlot)
    (keccakId : inventory.providerId keccakSlot = .keccak sponge)
    (bigintId : inventory.providerId bigintSlot = .bigint flavour)
    (keccakSent : ∀ a, keccakClaims.residualClaim (statement a) = claims.increments keccakSlot)
    (bigintSent : ∀ a, bigintClaims.residualClaim (statement a) = claims.increments bigintSlot)
    (keccakCommitted : inventory.records (.keccak sponge) data =
      (keccakRecords data).map fun record => CommittedRecord.ofPort (.keccak sponge record))
    (bigintCommitted : inventory.records (.bigint flavour) data =
      ((bigintRecords data).take live).map fun record =>
        CommittedRecord.ofPort (.bigint flavour record))
    (keccakRegistered : ∀ a, checkedOut a data →
      keccakEndpoints (statement a) = claims.router.endpoints (.keccak sponge))
    (bigintRegistered : ∀ a, checkedOut a data →
      bigintEndpoints (statement a) = claims.router.endpoints (.bigint flavour))
    (keccakFits : (keccakRecords data).length ≤ keccakCapacity)
    (keccakOneFlag : ∀ record ∈ keccakRecords data,
      record.flags = #v[true, false] ∨ record.flags = #v[false, true])
    (entries : Full.Epoch1.RecordEntries)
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
          (claimShapes preceding ++ portShapes contracts ids)) (fun _ => 0)))) := by
  subst keccakLayout bigintLayout
  have keccakOpens := ofLayouts_fieldsOpenColumns (layouts := keccakLayouts)
    (points := portedPoints) (indicator := keccakIndicator)
    (words := keccakWords sponge keccakKeyCalls) (routes := keccakRoutes sponge keccakKeyCalls)
    (selector := fun data => keccakSelector (keccakRecords data))
    (increment := fun data => keccakIncrement sponge claims.router.point (keccakRecords data))
    (plan := keccakPlan)
    (fun statement =>
      pushedWeight (FamilyReads.memoryWeight ⟨[], keccakEndpoints statement⟩))
    (fun statement =>
      pushedWeight (FamilyReads.incrementWeight ⟨[], keccakEndpoints statement⟩))
    keccakPointBits keccakClaims keccakDegrees keccakLists keccakAliases keccakHeads keccakTiles
    keccakRouted
  have bigintOpens := ofLayouts_fieldsOpenColumns (layouts := bigintLayouts)
    (points := portedPoints) (indicator := bigintIndicator) (words := bigintWords flavour)
    (routes := bigintRoutes flavour) (selector := fun _ => bigintSelector live)
    (increment := fun data => bigintIncrement flavour claims.router.point (bigintRecords data))
    (plan := bigintPlan)
    (fun statement =>
      pushedWeight (FamilyReads.memoryWeight ⟨[], bigintEndpoints statement⟩))
    (fun statement =>
      pushedWeight (FamilyReads.incrementWeight ⟨[], bigintEndpoints statement⟩))
    bigintPointBits bigintClaims bigintDegrees bigintLists bigintAliases bigintHeads
    (fun f table source _ => bigintTiles f table source) bigintRouted
  have distinct : keccakSlot ≠ bigintSlot := by
    intro same
    subst same
    have clash := keccakId.symm.trans bigintId
    cases clash
  refine holds_checked_of_two_families link inventory sent reported reported_after claims data
    memory keeps statement
    (fun a => bytecodeNative (bundle := O) trace nativeConfig occupancy (points a) (coefficients a))
    nativeTargets
    ((PortedFamily.ofDescriptor _ keccakLaws).withLinks (keccakAddressLinks keccakAddress))
    ((PortedFamily.ofDescriptor _ bigintLaws).withLinks
      (bigintAddressLinks bigintAddress bigintWeights))
    slots distinct (by rw [keccakId]; exact keccakListed) (by rw [bigintId]; exact bigintListed)
    (by rw [keccakId]; exact keccakNamed)
    (by rw [bigintId]; exact bigintNamed) keccakSent bigintSent (fun a hOut => ?_)
    (fun a hOut => ?_)
    (batch_lawful keccakNamed bigintNamed (PortedDescriptor.withLinks_contract_lawful keccakLaws _)
      (PortedDescriptor.withLinks_contract_lawful bigintLaws _) crossing)
    (fun a draws => termsAgree_of_bytecode_host contracts ids trace nativeConfig occupancy
      (points a) (coefficients a) preceding (statement a) keccakLaws bigintLaws keccakOpens
      bigintOpens
      (keccakAddressLinks_readFields keccakAddressOpens)
      (bigintAddressLinks_readFields bigintAddressOpens bigintCycleOpens) keccakListed bigintListed
      (by simp) keccakNamed bigintNamed
      frame bits input crossing ownLaws draws) finish
  · exact cubeSum_keccakProvider inventory claims.router keccakSlot sponge keccakCapacity
      keccakRecords keccakEndpoints _ data (statement a) keccakLaws keccakId
      keccakCommitted (keccakRegistered a hOut) keccakFits keccakOneFlag
  · have bigintFits : live ≤ bigintCapacity := by
      rw [bigintCounts.1, bigintCounts.2]
      exact Bigint.liveWithin_of_valid entriesValid flavour
    exact cubeSum_bigintProvider inventory claims.router bigintSlot flavour bigintCapacity live
      bigintRecords bigintEndpoints _ data (statement a) bigintLaws bigintId
      bigintCommitted (bigintRegistered a hOut) bigintFits bigintTable

end PortInventory

end BinaryJoltQed.Piop.Binary
