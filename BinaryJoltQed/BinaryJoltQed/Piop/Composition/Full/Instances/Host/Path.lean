import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Batches
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.PortBatchShape

/-!
# The path facts of the host batches

`FullProtocolParts.HostedAt` asks four things of the batches at a shape beside the ledger and
the span map: the stage `reduce.cycles` is the cycle reduction (`batch`), every other body
stage's wire is the layout's segments (`wire`), each segment draws exactly its rows (`exact`),
and the closing script is priced by the tail rows (`close`). `Instances/Host/Batches.lean` gives
the first two for `hostedBatches`. This file gives the other two at `hostedLayout`.

Exact pricing holds stage by stage, from the pricing theorems of the segments. It needs the
layout's segment inputs to agree with the ledger shape where the shape does not fix them. At
`hostedLayout` the cycle batch's link phase is the shape's (`fullLinkPhase_agrees`) and the table
view has the placement's committed sheet exponent (`ReductionInputs.sheets_eq`). The memory
stream's configurations have the shape's dimensions (`SegmentWires.streamShape`), so they agree
with the ledger at every ledger parts (`streamShapeMatches_of_wires`). M's bridge view has the
shape's M windows (`SegmentWires.bridgeShape`), which are the ledger's reserved bridge, so it
matches that bridge (`pointerViewMatches_of_wires`). The rest are premises:

* the front inputs (`FrontInputs.Agrees`) at `m.front` and `bigint.front`;
* the outer inputs (`OuterInputs.Agrees`) at `spartan.outer`;
* the port batch's wire, which is that of a port batch with the ledger's shape
  (`PortBatchHasShape`), at `memory.bytecode`.

The front's segment draws the M front's rows at `m.front` only without Xbigint and the
arithmetic front's at `bigint.front` only with it. The stage table gives both: `m.front` runs
only without Xbigint, and `bigint.front` only with it (`xbigint_of_runs_mFront`,
`xbigint_of_runs_bigintFront`).

## Main results

* `reserved_eq_mBridgeWindows`, `pointerViewMatches_of_wires`: the ledger's reserved bridge has
  the shape's M windows, and M's bridge view matches it.
* `stageSegments_exact`: every segment of a stage other than the cycle reduction draws exactly
  its rows, at agreeing inputs.
* `hostedLayout_segs_exact`: the `exact` field of `HostedAt` at `hostedLayout`.
* `hostedBatches_close_pricedBy`: the `close` field.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Full (FullShape)
open Reduce.Cycles (TableView)
open Spec.Full.Epoch1 (Shape LedgerInputParts)
open Schedule

/-- **`m.front` runs only without Xbigint.**
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:123` (`read_body`) -/
theorem xbigint_of_runs_mFront {facts : DerivedFacts} {s : Shape}
    (runs : Stage.mFront.runs facts s = true) : s.configuration.xbigint = false := by
  change (s.configuration.m && !s.configuration.xbigint) = true at runs
  rw [Bool.and_eq_true, Bool.not_eq_true'] at runs
  exact runs.2

/-- **`bigint.front` runs only with Xbigint.**
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`) -/
theorem xbigint_of_runs_bigintFront {facts : DerivedFacts} {s : Shape}
    (runs : Stage.bigintFront.runs facts s = true) : s.configuration.xbigint = true := by
  change (s.configuration.xbigint && facts.xbigintArithmetic) = true at runs
  rw [Bool.and_eq_true] at runs
  exact runs.1

/-- Every slot registration segment draws exactly its rows. -/
private theorem slotRegistrationSegments_exact (full : FullShape) :
    ∀ x ∈ FullShape.slotRegistrationSegments full, ExactlyPricedBy x.1 x.2 := by
  intro x mem
  simp only [FullShape.slotRegistrationSegments, List.mem_append, List.mem_map] at mem
  rcases mem with (⟨bridge, -, rfl⟩ | ⟨⟨product, dims⟩, -, rfl⟩) |
    ⟨⟨family, records⟩, -, rfl⟩
  · exact mRegistration_exactlyPricedBy bridge
  · exact exactlyPricedBy_liftPhase _ rfl _ (coordinates_productGatherParts _ _)
  · exact crossingRegistration_exactlyPricedBy family records _

/-- Every batch of the memory stream draws exactly its rows. -/
private theorem streamSegments_exact {full : FullShape} {s : MemoryStream.StreamConfig}
    {config : Memory.Read.ReadConfig} (plan : Memory.Read.Epoch1.ReadPlan)
    {hasImage hasAdvice : Bool} (pair : Bool)
    (same : StreamShapeMatches full s config hasImage hasAdvice) :
    ∀ x ∈ streamSegments full s config plan hasImage hasAdvice pair, ExactlyPricedBy x.1 x.2 := by
  intro x mem
  simp only [streamSegments, List.mem_cons, List.mem_nil_iff, or_false] at mem
  rcases mem with rfl | rfl | rfl | rfl
  · exact readEvents_exactlyPricedBy full plan config same.ram same.time
  · exact imageEvents_exactlyPricedBy full s hasImage same.image same.imageWords
  · exact adviceEvents_exactlyPricedBy full s hasAdvice same.advice same.adviceWords
  · exact valueEvents_exactlyPricedBy full s pair same.valueTime

/-- **The memory stream's configurations agree with the ledger** at every ledger parts: the
ledger's stream dimensions are the shape's, and the configurations have them. -/
theorem streamShapeMatches_of_wires {s : Shape} (parts : LedgerInputParts) (w : StageWires s) :
    StreamShapeMatches (s.ledgerShape (s.ledgerInputs parts)) w.stream w.read
      (s.ledgerShape (s.ledgerInputs parts)).base.committed
      (s.ledgerShape (s.ledgerInputs parts)).advice.isSome where
  ram := w.streamShape.ram
  time := w.streamShape.time
  image := rfl
  imageWords := w.streamShape.imageWords
  advice := rfl
  adviceWords advice mem := by
    obtain ⟨region, inShape, rfl⟩ := Option.mem_map.1 mem
    exact w.streamShape.adviceWords region inShape
  valueTime := w.streamShape.valueTime

/-- **A list of digit widths draws one padding weight per digit and one mirror weight per digit
wider than one bit**: its mirror draws are its length plus its number of digits other than one.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs:258` (`MirrorCoefficients::affine_draws`) -/
theorem length_add_mirrored : (widths : List ℕ) →
    widths.length + (widths.filter (· != 1)).length = Ledger.mirrorDraws widths
  | [] => rfl
  | width :: rest => by
    have next := length_add_mirrored rest
    unfold Ledger.mirrorDraws Reduce.Ports.mirrorDrawCount at next ⊢
    show rest.length + 1 + _ =
      ∑ i : Fin (rest.length + 1), (1 + ((width :: rest).get i != 1).toNat)
    rw [Fin.sum_univ_succ]
    change _ = (1 + (width != 1).toNat) + ∑ i : Fin rest.length, (1 + (rest.get i != 1).toNat)
    rw [← next, List.filter_cons]
    cases width != 1 <;>
      simp only [↓reduceIte, List.length_cons, Bool.toNat_true, Bool.toNat_false,
        Bool.false_eq_true] <;> omega

/-- **The ledger's reserved bridge is the one of the shape's M windows**, at every ledger
inputs. -/
theorem reserved_eq_mBridgeWindows (s : Shape) (inputs : Spec.Full.Epoch1.LedgerInputs) :
    (s.ledgerShape inputs).base.reserved =
      (mBridgeWindows s).map Epoch1.CrossingRegistration.AdmittedShape.bridgeOf := by
  unfold mBridgeWindows
  simp only [Spec.Full.Epoch1.Shape.ledgerShape, Spec.Full.Epoch1.Shape.ledgerBase,
    Ledger.Epoch1.ReplayShape.reserved, Spec.Full.Epoch1.Shape.mTable]
  cases s.core.placement.integer <;> cases s.core.bitzPlan <;>
    first | rfl | (cases s.configuration.m <;> rfl)

/-- **M's bridge view matches every reserved bridge of the ledger** at every ledger parts: the
ledger's bridge has the shape's M windows, the view has them (`SegmentWires.bridgeShape`), and the
certificate mirrors each digit wider than one bit, as the ledger's mirror draws count.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:44-55` (`pointer_groups`) -/
theorem pointerViewMatches_of_wires {s : Shape} (parts : LedgerInputParts) (w : StageWires s) :
    ∀ bridge ∈ (s.ledgerShape (s.ledgerInputs parts)).base.reserved,
      PointerViewMatches w.bridge w.certificate bridge := by
  intro bridge mem
  rw [reserved_eq_mBridgeWindows] at mem
  obtain ⟨windows, inShape, rfl⟩ := Option.mem_map.1 mem
  have same := w.bridgeShape windows inShape
  refine ⟨same.logRecords, same.sourceCount, ?_⟩
  change _ = Ledger.mirrorDraws windows.widths
  rw [← same.widths, ← length_add_mirrored]
  exact Composition.mirror_count w.bridge w.certificate [] ⟨[], []⟩

section Segments

variable (full : FullShape) {admitted : Verifier.Admitted} {O : OracleBundle}
  (view : TableView admitted O) {s : Shape} (w : StageWires s)

/-- **Every segment of a stage other than the cycle reduction draws exactly its rows**, at
segment inputs that agree with the ledger shape (module docstring). The front's segment is
priced at `m.front` without Xbigint (`off`) and at `bigint.front` with it (`on`).
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem stageSegments_exact {I' : Type} {B' : OracleBundle} {σ' : Type}
    (front : w.front.Agrees full) (outer : w.outer.Agrees full)
    (pointer : ∀ bridge ∈ full.base.reserved, PointerViewMatches w.bridge w.certificate bridge)
    (stream : StreamShapeMatches full w.stream w.read full.base.committed full.advice.isSome)
    (committed : view.logCommittedSheets = full.base.logCommittedSheets)
    (port : Schedule.PortBatchStage I' B' σ') (portShape : PortBatchHasShape full port)
    (portWire : w.portBatch = Schedule.scheduledPortBatchSpec port.addons port.contracts port.ids
      port.committed (shape := port.shape))
    {st : Stage} (off : st = .mFront → full.xbigint = false)
    (on : st = .bigintFront → full.xbigint = true) :
    ∀ x ∈ stageSegments full view w st, ExactlyPricedBy x.1 x.2 := by
  intro x mem
  cases st
  case mFront => exact mFrontSegment_exactlyPricedBy full view w (off rfl) front x mem
  case bigintFront => exact bigintFrontSegment_exactlyPricedBy full view w (on rfl) front x mem
  case bigintRegistration | keccakNative | keccakRam | spartanOuter | routerSlots
    | routerCycles | bytecodeChallenges | keccakRecords | productPreparation =>
    exact scriptedSegments_exactlyPricedBy full view w outer (by decide) x mem
  case mRegistration => exact slotRegistrationSegments_exact full x (List.mem_of_mem_take mem)
  case productRegistration =>
    exact slotRegistrationSegments_exact full x (List.mem_of_mem_drop (List.mem_of_mem_take mem))
  case crossingValues => exact slotRegistrationSegments_exact full x (List.mem_of_mem_drop mem)
  case crossingWeights | bigintRecords | productReads | coverage | pointerCertificate =>
    rw [stageSegments] at mem
    exact gapSegment_exactlyPricedBy full w.bridge w.certificate pointer _ x
      (Option.mem_toList.1 mem)
  case memoryRead => exact streamSegments_exact w.plan w.pair stream x mem
  case memoryBytecode =>
    rw [stageSegments, List.mem_singleton] at mem
    subst mem
    simp only [FullShape.layoutRows, FullShape.streamAtRead, FullShape.portBatchRows,
      reduceCtorEq, ↓reduceIte, or_self, portWire]
    exact scheduledPortBatch_exactlyPricedBy full port portShape
  case columnOpening =>
    simp only [stageSegments, openingSegment, Option.toList_some, List.mem_singleton] at mem
    subst mem
    exact columnRows_exactlyPricedBy full view committed
  case sheetFold =>
    simp only [stageSegments, openingSegment, Option.toList_some, List.mem_singleton] at mem
    subst mem
    exact PricedByNodeCount.done _ (FullShape.length_ledgerNodes_sheetFoldRows full)
  case traceOpening =>
    simp only [stageSegments, openingSegment, Option.toList_some, List.mem_singleton] at mem
    subst mem
    exact exactlyPricedBy_done
  case auxiliaryOpening =>
    simp only [stageSegments, openingSegment, Option.toList_some, List.mem_singleton] at mem
    subst mem
    exact PricedByNodeCount.done _ (FullShape.length_ledgerNodes_auxiliaryRows full)
  case adviceOpening =>
    simp only [stageSegments, openingSegment, Option.toList_some, List.mem_singleton] at mem
    subst mem
    exact PricedByNodeCount.done _ (FullShape.length_ledgerNodes_adviceRows full)
  all_goals exact absurd mem List.not_mem_nil

/-- **Every segment draws exactly its rows, with the port batch of the full shape.** This is
`stageSegments_exact` at the port batch `port.toStage` of a port batch of the full shape, whose
ledger shape is proved (`FullPortBatch.portBatchHasShape`), so the port batch's shape is no
premise. The wire of `memory.bytecode` is still the free field `SegmentWires.portBatch`
(`portWire`). -/
theorem stageSegments_exact_fullPort {I' : Type} {B' : OracleBundle} {σ' : Type}
    (front : w.front.Agrees full) (outer : w.outer.Agrees full)
    (pointer : ∀ bridge ∈ full.base.reserved, PointerViewMatches w.bridge w.certificate bridge)
    (stream : StreamShapeMatches full w.stream w.read full.base.committed full.advice.isSome)
    (committed : view.logCommittedSheets = full.base.logCommittedSheets)
    (port : FullPortBatch full I' B' σ')
    (portWire : w.portBatch = Schedule.scheduledPortBatchSpec port.toStage.addons
      port.toStage.contracts port.toStage.ids port.toStage.committed
      (shape := port.toStage.shape))
    {st : Stage} (off : st = .mFront → full.xbigint = false)
    (on : st = .bigintFront → full.xbigint = true) :
    ∀ x ∈ stageSegments full view w st, ExactlyPricedBy x.1 x.2 :=
  stageSegments_exact full view w front outer pointer stream committed port.toStage
    port.portBatchHasShape portWire off on

end Segments

/-- **Each segment of the host layout draws exactly its rows**: the `exact` field of
`FullProtocolParts.HostedAt` at `hostedLayout`, at the ledger of the layout's parts. The
premises are the agreements of `stageSegments_exact` at the shape's segment inputs `wires s`.
The table view has the ledger's committed sheet exponent, the placement's
(`ReductionInputs.sheets_eq`), and M's bridge view matches the ledger's bridge
(`pointerViewMatches_of_wires`). A stage that does not run has no segment, and the front's segment
runs at the stage that matches Xbigint.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem hostedLayout_segs_exact (parts : Shape → LedgerInputParts) (red : ReductionInputs)
    (wires : ∀ s, StageWires s) (s : Shape) {I' : Type} {B' : OracleBundle} {σ' : Type}
    (front : (wires s).front.Agrees (s.ledgerShape (s.ledgerInputs (parts s))))
    (outer : (wires s).outer.Agrees (s.ledgerShape (s.ledgerInputs (parts s))))
    (port : Schedule.PortBatchStage I' B' σ')
    (portShape : PortBatchHasShape (s.ledgerShape (s.ledgerInputs (parts s))) port)
    (portWire : (wires s).portBatch = Schedule.scheduledPortBatchSpec port.addons port.contracts
      port.ids port.committed (shape := port.shape)) :
    ∀ st ∈ Stage.body, st ≠ .reduceCycles → ∀ x ∈ (hostedLayout parts red wires).segs s st,
      ExactlyPricedBy x.1 x.2 := by
  intro st _ _ x mem
  change x ∈ (if st.runs s.derivedFacts s then stageSegments _ (red.view s) (wires s) st
    else []) at mem
  split_ifs at mem with runs
  · refine stageSegments_exact _ (red.view s) (wires s) front outer
      (pointerViewMatches_of_wires (parts s) (wires s))
      (streamShapeMatches_of_wires (parts s) (wires s)) (red.sheets_eq s)
      port portShape portWire ?_ ?_ x mem
    · rintro rfl
      exact xbigint_of_runs_mFront runs
    · rintro rfl
      exact xbigint_of_runs_bigintFront runs
  · exact absurd mem List.not_mem_nil

/-- **The closing script of the host batches is priced by the layout's tail rows**: it draws
nothing, and the tail has no row. -/
theorem hostedBatches_close_pricedBy {I σ : Type} (parts : Shape → LedgerInputParts)
    (red : ReductionInputs) (wires : ∀ s, StageWires s) {s : Shape} {full : FullShape}
    (h : HostScripts I σ s full red (wires s)) :
    PricedBy ((hostedLayout parts red wires).tail s) (hostedBatches h).closeWire :=
  pricedBy_done _

end BinaryJoltQed.Piop.Composition.Full
