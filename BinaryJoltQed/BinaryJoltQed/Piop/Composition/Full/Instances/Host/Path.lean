import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Batches

/-!
# The path facts of the host batches

`FullProtocolParts.HostedAt` asks four things of the batches at a shape beside the ledger and
the span map: the stage `reduce.cycles` is the cycle reduction (`batch`), every other body
stage's wire is the layout's segments (`wire`), each segment draws exactly its rows (`exact`),
and the closing script is priced by the tail rows (`close`). `Instances/Host/Batches.lean` gives
the first two for `hostedBatches`. This file gives the other two at `hostedLayout`.

Exact pricing holds stage by stage, from the pricing theorems of the segments. It needs the
layout's segment inputs to agree with the ledger shape where the shape does not fix them:

* the front inputs (`FrontInputs.Agrees`) at `m.front` and `bigint.front`;
* the outer inputs (`OuterInputs.Agrees`) at `spartan.outer`;
* the cycle batch's link phase (`LinkPhaseAgrees`) at `router.cycles`;
* M's bridge view (`PointerViewMatches`) at `pointer.certificate`;
* the memory stream's configurations (`StreamShapeMatches`) at `memory.read`;
* the committed sheet exponent of the table view at `open.columns`;
* the port batch's wire, which is that of a port batch with the ledger's shape
  (`PortBatchHasShape`), at `memory.bytecode`.

The front's segment draws the M front's rows at `m.front` only without Xbigint and the
arithmetic front's at `bigint.front` only with it. The stage table gives both: `m.front` runs
only without Xbigint, and `bigint.front` only with it (`xbigint_of_runs_mFront`,
`xbigint_of_runs_bigintFront`).

## Main results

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

section Segments

variable (full : FullShape) {admitted : Verifier.Admitted} {O : OracleBundle}
  (view : TableView admitted O) {s : Shape} (w : StageWires s)

/-- **Every segment of a stage other than the cycle reduction draws exactly its rows**, at
segment inputs that agree with the ledger shape (module docstring). The front's segment is
priced at `m.front` without Xbigint (`off`) and at `bigint.front` with it (`on`).
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem stageSegments_exact {I' : Type} {B' : OracleBundle} {σ' : Type}
    (front : w.front.Agrees full) (outer : w.outer.Agrees full)
    (link : LinkPhaseAgrees full w.phase)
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
    exact scriptedSegments_exactlyPricedBy full view w outer link (by decide) x mem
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

end Segments

/-- **Each segment of the host layout draws exactly its rows**: the `exact` field of
`FullProtocolParts.HostedAt` at `hostedLayout`, at the ledger of the layout's parts. The
premises are the agreements of `stageSegments_exact` at the shape's segment inputs `wires s`
and table view `red.view s`. A stage that does not run has no segment, and the front's segment
runs at the stage that matches Xbigint.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem hostedLayout_segs_exact (parts : Shape → LedgerInputParts) (red : ReductionInputs)
    (wires : ∀ s, StageWires s) (s : Shape) {I' : Type} {B' : OracleBundle} {σ' : Type}
    (front : (wires s).front.Agrees (s.ledgerShape (s.ledgerInputs (parts s))))
    (outer : (wires s).outer.Agrees (s.ledgerShape (s.ledgerInputs (parts s))))
    (link : LinkPhaseAgrees (s.ledgerShape (s.ledgerInputs (parts s))) (wires s).phase)
    (pointer : ∀ bridge ∈ (s.ledgerShape (s.ledgerInputs (parts s))).base.reserved,
      PointerViewMatches (wires s).bridge (wires s).certificate bridge)
    (stream : StreamShapeMatches (s.ledgerShape (s.ledgerInputs (parts s))) (wires s).stream
      (wires s).read (s.ledgerShape (s.ledgerInputs (parts s))).base.committed
      (s.ledgerShape (s.ledgerInputs (parts s))).advice.isSome)
    (committed : (red.view s).logCommittedSheets =
      (s.ledgerShape (s.ledgerInputs (parts s))).base.logCommittedSheets)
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
  · refine stageSegments_exact _ (red.view s) (wires s) front outer link pointer stream committed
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
