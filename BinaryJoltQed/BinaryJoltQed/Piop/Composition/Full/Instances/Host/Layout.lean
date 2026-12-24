import BinaryJoltQed.Piop.Composition.Full.Hosted
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.EarlySegments
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.LateSegments
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.PortSegments
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.OpeningPricing
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.Slot.GatherPricing
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.StreamPricing

/-!
# The host's stage layout at every shape

`FullProtocolParts.Hosted` is stated at a `HostLayout`: the cycle reduction's dimensions, the
segments of every other body stage and the rows of the closing script. This file defines the
layout that Rust's verifier runs.

## Which stage draws which rows

Rust runs most stages as one call each, so a stage's segments list its ledger rows
(`FullShape.stageRows`). Two calls cover several stages, and their rows move to the first:

* `memory::stream::verify` runs the read batch, the image of a committed program, the advice
  reduction and `memory.value` under the stage mark `memory.read`
  (`crates/binary-jolt-verifier/src/verifier.rs:94`). So `memory.read` lists the rows of all four
  (`FullShape.streamAtRead`).
* The bytecode batch draws the port parameters before its own batching, so `memory.bytecode`
  lists both (`FullShape.portBatchRows`).

A stage that does not run at the shape has no segment, as the stage table skips it. The closing
script draws nothing: every row belongs to a body stage, and the final stage `finish` has none.

## Which segments have a definition

* The stages from `commit` to `spartan.outer`: `commit` has no segment, since the trace
  commitment is the witness message; the others are one segment each, with the wires of
  `Instances/Host/EarlySegments.lean`.
* `router.slots`, `router.cycles`, `bytecode.challenges`, `keccak.records` and
  `product.preparation`: one segment each, with the wires of `Instances/Host/LateSegments.lean`.
  `keccak.finish` draws nothing and has no segment.
* The slot registrations: `FullShape.slotRegistrationSegments`, split at the M registration, the
  product registrations and the crossing values.
* The five stages between the join and the memory stream: `gapSegment`.
* The memory stream: `streamSegments`.
* The opening stages: `openingSegment`.

The port batch's wire is a parameter (`SegmentWires.portBatch`); it is
`Schedule.scheduledPortBatchSpec` of the host's port batch (`portBatchSegment`).

## Main definitions

* `FullShape.layoutRows`: the rows of each stage in the host's layout.
* `mBridgeWindows`, `BridgeHasWindows`: M's bridge windows at a shape, and a bridge view that
  has them.
* `SegmentWires`, `StageWires`: the inputs of the segment definitions, and the port batch's wire.
* `ReductionInputs`: the cycle reduction's admitted context, table view and batch shape.
* `stageSegments`: the segments of each stage.
* `hostedLayout`: the layout.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Full (FullShape)
open Reduce.Cycles (TableView BatchShape)
open Spec.Full.Epoch1 (Shape LedgerInputParts)
open Schedule (Stage)
open Integer.Bridge (BridgeView PointerCertificateView)
open _root_.BinaryJoltQed.Piop.Composition (RecordWindows)
open Memory.Read (ReadConfig)
open Router.Slots.Virtual (RoutedGather)
open VirtualOperands (ExitShape)

namespace FullShape

variable (full : FullShape)

/-- **The rows of each stage in the host's layout**: the stage rows, with the port parameters
moved to the bytecode batch and the memory stream's rows moved to `memory.read`.
`crates/binary-jolt-verifier/src/verifier.rs:94` (the stage mark `memory.read`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
def layoutRows : Stage → List Ledger.Full.Event :=
  streamAtRead (portBatchRows full)

/-- **The layout's rows list the ledger in stage order.** -/
theorem body_flatMap_layoutRows : Stage.body.flatMap (layoutRows full) = full.schedule := by
  rw [layoutRows, body_flatMap_streamAtRead, body_flatMap_portBatchRows, schedule_eq_stageRows]

end FullShape

/-- **The memory stream's configurations have the shape's dimensions**: the read batch's RAM
and trace exponents, four image words per image row of a committed program, the advice region's
word exponent and the value batch's trace exponent. Rust builds them from the checked statement,
which the shape does not carry, so the layout takes them as inputs with these dimensions.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:23` (`verify`) -/
structure StreamWiresMatch (s : Shape) (stream : MemoryStream.StreamConfig) (read : ReadConfig) :
    Prop where
  /-- The RAM exponent is the read batch's. -/
  ram : s.logKRam.toNat = read.logKRam
  /-- The trace exponent is the read batch's. -/
  time : s.logT = read.logT
  /-- A committed image has four words per image row. -/
  imageWords : s.committedImage.isSome = true → s.committedImage.getD 0 = 2 + stream.imageRowBits
  /-- The advice word exponent is the advice batch's. -/
  adviceWords : ∀ advice ∈ s.advice, advice.logWords = stream.checked.toConfig.region.logWords
  /-- The value batch's trace exponent is the shape's. -/
  valueTime : stream.value.logT = s.logT

/-- **M's bridge windows at the shape**: the shape's M windows (`Shape.mWindows`) when the
placement reserves M records and the planner selects a BitZ plan, none otherwise. The ledger's
reserved bridge has these dimensions (`reserved_eq_mBridgeWindows`).
`crates/binary-jolt-verifier/src/hosting.rs:373` (`Hosting::before_bigint_records`) -/
def mBridgeWindows (s : Shape) : Option RecordWindows :=
  match s.core.placement.integer, s.core.bitzPlan with
  | some reservation, some plan => some (s.mWindows reservation plan)
  | _, _ => none

/-- **M's bridge view has the dimensions of the windows `windows`**: its record exponent, its
number of gather sources and its pointer digit widths. Rust builds the view from the
placement's record placement: the record exponent is the placement's, the registered gathers
must be the prepared composition's sources in order (else `ProofShape`), and the pointer digits
are the placement's pointer.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:280-313` (`register_integer`),
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:68-112` (`RegisteredCoverage::register`) -/
structure BridgeHasWindows {O : OracleBundle} (view : BridgeView O) (windows : RecordWindows) :
    Prop where
  /-- The record exponent is the windows'. -/
  logRecords : view.logRecords = windows.logRecords
  /-- The number of gather sources is the windows'. -/
  sourceCount : view.sourceCount = windows.sources
  /-- The pointer digit widths are the windows'. -/
  widths : List.ofFn view.pointer.width = windows.widths

/-- **The inputs of the segment definitions at a shape other than the front's and the outer
batch's, and the port batch's wire.**

* `bridge`, `certificate`: M's bridge view and pointer certificate, read by the segment of M's
  pointer certificate (`gapSegment`); the view has the shape's M windows (`bridgeShape`).
* `stream`, `read`, `plan`, `pair`: the memory stream's configurations, read plan and pairing
  flag (`streamSegments`); the configurations have the shape's dimensions (`streamShape`).
* `exit`, `gathers`: the slot batch's exit shape and gathers (`routerSlotsWire`).
* `Opening`: the cycle batch's opening type (`routerCyclesWire`).
* `portBatch`: the wire of the bytecode batch with its port parameters. -/
structure SegmentWires (s : Shape) where
  /-- M's bridge view. -/
  bridge : BridgeView (committedBundle s)
  /-- M's pointer certificate. -/
  certificate : PointerCertificateView bridge
  /-- M's bridge view has the shape's M windows. This stays a field: no definition builds a
  bridge view over the committed oracles from the shape's record placement, prepared composition
  and pointer, as Rust's `register_integer` does
  (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:280-313`). -/
  bridgeShape : ∀ windows ∈ mBridgeWindows s, BridgeHasWindows bridge windows
  /-- The memory stream's configuration. -/
  stream : MemoryStream.StreamConfig
  /-- The read batch's configuration. -/
  read : ReadConfig
  /-- The memory stream's configurations have the shape's dimensions. -/
  streamShape : StreamWiresMatch s stream read
  /-- The read batch's port plan. -/
  plan : Memory.Read.Epoch1.ReadPlan
  /-- Whether `memory.value` runs as a pair. -/
  pair : Bool
  /-- The slot batch's exit shape. -/
  exit : ExitShape
  /-- The slot batch's gathers. -/
  gathers : List (RoutedGather (committedBundle s))
  /-- The type of the cycle batch's opening message. -/
  Opening : Type
  /-- The wire of the bytecode batch with its port parameters. -/
  portBatch : OracleProtocolSpec

/-- **The inputs of the segment definitions at a shape, and the port batch's wire**: the
BitZ front's and the outer batch's dimensions (`frontWire`, `outerWire`) beside `SegmentWires`.
The hosted half builds both from the shape (`ShapeWireInputs.wires`). -/
structure StageWires (s : Shape) extends SegmentWires s where
  /-- The BitZ front's dimensions. -/
  front : FrontInputs
  /-- The outer batch's dimensions. -/
  outer : OuterInputs

/-- **The cycle reduction's dimensions at each shape.** Rust's admitted context binds the
statement: its public I/O and program, beside the header. So it is not a function of the shape,
and the layout takes it, the table view over the committed oracles and the batch shape as
parameters.
`crates/binary-jolt-verifier/src/verifier/openings.rs:40` (`reduce::verify_stream`) -/
structure ReductionInputs where
  /-- The admitted context of the cycle reduction. -/
  admitted : Shape → Verifier.Admitted
  /-- The context has the shape's trace exponent. -/
  logT_eq : ∀ s, (admitted s).logT = s.logT
  /-- The context has the chunk widths of the shape's placement. -/
  widths_eq : ∀ s, (admitted s).widths = s.core.widths
  /-- The committed table that the reduction reads. -/
  view : ∀ s, TableView (admitted s) (committedBundle s)
  /-- The committed table has the placement's sheet exponent.
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:214-218` (the placement's
  `log_committed_sheets`) -/
  sheets_eq : ∀ s, (view s).logCommittedSheets = s.placement.logSheets
  /-- The batch shape of the reduction. -/
  shape : ∀ s, BatchShape (admitted s)

section Segments

variable (full : FullShape) {admitted : Verifier.Admitted} {O : OracleBundle}
  (view : TableView admitted O) {s : Shape} (w : StageWires s)

/-- **The segments of each stage**, with their rows and wires. The cycle reduction has none here:
`reductionRowSegments` supplies its one segment. The stages whose rows moved to another stage
have none, and neither do `commit`, whose trace commitment is the witness message, and
`keccak.finish`, which draws nothing.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:97-110` (`read_body`) -/
def stageSegments (st : Stage) : List (List Ledger.Full.Event × OracleProtocolSpec) :=
  match st with
  | .commit => []
  | .mFront | .bigintFront => [(FullShape.layoutRows full st, frontWire full w.front)]
  | .bigintRegistration => [(FullShape.layoutRows full st, registrationWire full)]
  | .keccakNative => [(FullShape.layoutRows full st, keccakNativeWire full)]
  | .keccakRam => [(FullShape.layoutRows full st, keccakRamWire full)]
  | .spartanOuter => [(FullShape.layoutRows full st, outerWire full w.outer)]
  | .mRegistration =>
    (FullShape.slotRegistrationSegments full).take full.base.reserved.toList.length
  | .productRegistration =>
    ((FullShape.slotRegistrationSegments full).drop full.base.reserved.toList.length).take
      full.base.products.length
  | .crossingValues =>
    (FullShape.slotRegistrationSegments full).drop
      (full.base.reserved.toList.length + full.base.products.length)
  | .crossingWeights | .bigintRecords | .productReads | .coverage | .pointerCertificate =>
    (gapSegment full w.bridge w.certificate st).toList
  | .memoryRead =>
    streamSegments full w.stream w.read w.plan full.base.committed full.advice.isSome w.pair
  | .memoryBytecode => [(FullShape.layoutRows full .memoryBytecode, w.portBatch)]
  | .columnOpening | .sheetFold | .traceOpening | .auxiliaryOpening | .adviceOpening =>
    (openingSegment full view st).toList
  | .memoryImage | .adviceReduction | .memoryValue | .portParameters | .reduceCycles
  | .keccakFinish | .finish => []
  | .routerSlots => [(FullShape.layoutRows full st, routerSlotsWire full w.exit w.gathers)]
  | .routerCycles => [(FullShape.layoutRows full st, routerCyclesWire full w.Opening)]
  | .bytecodeChallenges => [(FullShape.layoutRows full st, bytecodeChallengesWire full)]
  | .keccakRecords => [(FullShape.layoutRows full st, keccakRecordsWire full)]
  | .productPreparation => [(FullShape.layoutRows full st, productPreparationWire full)]

end Segments

/-- **The host's stage layout.** At each shape the ledger is the shape's at the ledger parts
`parts s`. The cycle reduction reads the committed oracles at the inputs `red`. Every other stage
that runs has the segments `stageSegments`, and a skipped stage has none. The closing script
draws no row.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
def hostedLayout (parts : Shape → LedgerInputParts) (red : ReductionInputs)
    (wires : ∀ s, StageWires s) : HostLayout where
  admitted := red.admitted
  logT_eq := red.logT_eq
  widths_eq := red.widths_eq
  O := committedBundle
  view := red.view
  shape := red.shape
  segs s st :=
    if st.runs s.derivedFacts s then
      stageSegments (s.ledgerShape (s.ledgerInputs (parts s))) (red.view s) (wires s) st
    else []
  tail _ := []

end BinaryJoltQed.Piop.Composition.Full
