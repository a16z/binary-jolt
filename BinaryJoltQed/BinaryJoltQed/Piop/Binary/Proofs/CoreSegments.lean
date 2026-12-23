import BinaryJoltQed.Piop.Binary.Proofs.ColumnSegments
import BinaryJoltQed.Piop.Binary.Proofs.ReflectedWords

/-!
# The segments of a placed family over the core's table

`checked_columnZbcSegment` and `checked_columnGfSegment` take any base view, with the premise
`BinaryView.SourcesBoolean` that its trace columns hold Boolean words. This file takes the base
view of a core table and its program (`BinaryView.ofCore`). Its reflected high words are Rust's
(`Defs/ReflectedWords.lean`), so `SourcesBoolean` follows from one premise: every committed cell
is a bit (`TraceSources.ofCore_sourcesBoolean`). The epoch-1 tables meet that premise with no
condition (`Proofs/TableBits.lean`).

## Main statements

* `checked_coreZbcSegment`: the Zbc segment over the core's table.
* `checked_coreGfSegment`: the Xgf128 segment over the core's table.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open scoped ENNReal
open Interactive Verifier Verifier.Transcript Piop.Hosted
open Reduce.Cycles (TableView)
open Router.Slots (Checked Errors)
open Constraints.Run (GfProductHolds)

variable {O : OracleBundle} {table : O.Data → ℕ × ℕ → Bool}
  {outerSpec joinSpec bytecodeSpec : OracleProtocolSpec}
  [Choreo.HasUniformChallenges outerSpec] [Choreo.HasUniformChallenges joinSpec]
  [Choreo.HasUniformChallenges bytecodeSpec]
  {admitted : Admitted} (core : TableView admitted O)
  (bytecode : Memory.Bytecode.NativeConfiguration admitted)

set_option hygiene false in
/-- The base view of the core table and its program, in the statements below. -/
local notation "coreBase" => BinaryView.ofCore core bytecode

/-- **Soundness of the Zbc segment of a placed family over the core's table.** Read each live
record's operation from its class, its complementary word from its committed column, and its
`Rs1Value`, `Rs2Value` and `RdOut` words from the core's trace at its cycle. Suppose some live
record so read breaks the carry-less product equation. Then an accepting run ends with true
final claims only after a bad draw.

How to read it: this is `checked_columnZbcSegment` with the base view `BinaryView.ofCore core
bytecode`, written `coreBase`.

Why the premises: `hCells` replaces `hTrace`. It says every committed cell of the core table is
a bit. The epoch-1 tables meet it with no condition (`Composition.traceView_cellsBoolean`,
`Epoch1.Original.table_cellsBoolean`), and the full host under `HostTableBoolean`. The other
premises are those of `checked_columnZbcSegment`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:118` (`RegisteredProduct::prepare`)
-/
theorem checked_coreZbcSegment
    (family : PlacedBinaryFamily O table admitted.logT false)
    {preSpec afterSpec : OracleProtocolSpec}
    [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec]
    {stage : CycleStage O}
    (host : BinaryHost (((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
      ((((coreBase).onPlacedFamily family).decodedBy
        family.pointer.toDigitPointer).canonicalDrawCount
        family.pointer.toDigitPointer)
      outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec)
    (link : host.CycleJoin stage) (ports : link.PortExit) (linkError : ℝ≥0∞)
    (agree : stage.batch.TerminalAgrees) (contract : stage.native.OutputContract)
    (linkSound : Router.Cycles.LinkPhaseSound linkError stage.phase stage.native stage.hosted)
    (batch : BinaryHost.BytecodeBatch
      (view := ((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
      family.pointer.toDigitPointer ((coreBase).onPlacedFamily family).kind.writes host)
    (x : host.Input) (data : O.Data) (start : Prop) (hCells : core.CellsBoolean data)
    {outerOk : host.Outer → Prop} {outerErr : Errors outerSpec}
    (preErr : Errors preSpec) (afterErr : Errors afterSpec)
    (hOuter : host.OuterSound x data start outerOk outerErr)
    (hPre : link.PreSound ports family.pointer.toDigitPointer data outerOk preErr)
    {Rest : host.Output → O.Data → Prop}
    {sigma : host.Output → Fin (Full.clog2 family.pointer.family.capacity) → F128}
    {lambdas : host.Output → Fin 5 → F128}
    {draws : (w : host.Output) → Fin ((((coreBase).onPlacedFamily family).decodedBy
      family.pointer.toDigitPointer).records family.pointer.toDigitPointer
      ((coreBase).onPlacedFamily family).kind.writes (host.endpoint (batch.report w).1) (sigma w)
      (lambdas w)).drawCount → F128}
    {point : host.Output → Fin (Full.clog2 family.pointer.family.capacity) → F128}
    {values : (w : host.Output) → Fin ((((coreBase).onPlacedFamily family).decodedBy
      family.pointer.toDigitPointer).records family.pointer.toDigitPointer
      ((coreBase).onPlacedFamily family).kind.writes (host.endpoint (batch.report w).1) (sigma w)
      (lambdas w)).readCount → F128}
    (hSplit : batch.RecordReadsSplit Rest sigma lambdas draws point values) :
    Checked (segment
        (view := ((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
        family.pointer.toDigitPointer ((coreBase).onPlacedFamily family).kind.writes host x) data
      ((∀ record < family.census.live,
        ((((coreBase).onPlacedFamily family).decodedBy
          family.pointer.toDigitPointer).carrylessRecordAt
          data record).ProductHolds
          ((((coreBase).onPlacedFamily family).decodedBy
            family.pointer.toDigitPointer).carrylessRowAt
            data record)) ∧ start)
      (fun w out =>
        (Rest w out ∧
          ((((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer).records
            family.pointer.toDigitPointer ((coreBase).onPlacedFamily family).kind.writes
            (host.endpoint (batch.report w).1) (sigma w) (lambdas w)).StoredClaimsHold
            family.pointer out (host.bitPoint (batch.report w).2)
            (host.cyclePoint (batch.report w).2) (host.writePoint (batch.report w).2) (draws w)
            (point w) (values w)) ∧
          link.DeferredClaims ports (batch.report w).1 (batch.report w).2 out)
      (segmentErrors (Full.clog2 family.pointer.family.capacity)
        ((((coreBase).onPlacedFamily family).decodedBy
          family.pointer.toDigitPointer).canonicalDrawCount
          family.pointer.toDigitPointer)
        outerErr (stage.joinErrors linkError preErr afterErr) batch.err) :=
  checked_columnZbcSegment (coreBase) family host link ports linkError agree contract linkSound
    batch x data start (TraceSources.ofCore_sourcesBoolean core bytecode hCells) preErr afterErr
    hOuter hPre hSplit

/-- **Soundness of the Xgf128 segment of a placed family over the core's table.** Read each live
record's operation from its class, its high increment from its committed column, and its source
words and `ADVICE` selector from the core's trace at its cycle. The reflected high words are the
paired register reads of `reflectedRead`. Suppose some live record so read breaks the field
product equation. Then an accepting run ends with true final claims only after a bad draw.

How to read it: this is `checked_columnGfSegment` with the base view `BinaryView.ofCore core
bytecode`, written `coreBase`.

Why the premises: `hCells` replaces `hTrace`, as for Zbc. The other premises are those of
`checked_columnGfSegment`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:118` (`RegisteredProduct::prepare`)
-/
theorem checked_coreGfSegment
    (family : PlacedBinaryFamily O table admitted.logT true)
    {preSpec afterSpec : OracleProtocolSpec}
    [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec]
    {stage : CycleStage O}
    (host : BinaryHost (((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
      ((((coreBase).onPlacedFamily family).decodedBy
        family.pointer.toDigitPointer).canonicalDrawCount
        family.pointer.toDigitPointer)
      outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec)
    (link : host.CycleJoin stage) (ports : link.PortExit) (linkError : ℝ≥0∞)
    (agree : stage.batch.TerminalAgrees) (contract : stage.native.OutputContract)
    (linkSound : Router.Cycles.LinkPhaseSound linkError stage.phase stage.native stage.hosted)
    (batch : BinaryHost.BytecodeBatch
      (view := ((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
      family.pointer.toDigitPointer ((coreBase).onPlacedFamily family).kind.writes host)
    (x : host.Input) (data : O.Data) (start : Prop) (hCells : core.CellsBoolean data)
    {outerOk : host.Outer → Prop} {outerErr : Errors outerSpec}
    (preErr : Errors preSpec) (afterErr : Errors afterSpec)
    (hOuter : host.OuterSound x data start outerOk outerErr)
    (hPre : link.PreSound ports family.pointer.toDigitPointer data outerOk preErr)
    {Rest : host.Output → O.Data → Prop}
    {sigma : host.Output → Fin (Full.clog2 family.pointer.family.capacity) → F128}
    {lambdas : host.Output → Fin 5 → F128}
    {draws : (w : host.Output) → Fin ((((coreBase).onPlacedFamily family).decodedBy
      family.pointer.toDigitPointer).records family.pointer.toDigitPointer
      ((coreBase).onPlacedFamily family).kind.writes (host.endpoint (batch.report w).1) (sigma w)
      (lambdas w)).drawCount → F128}
    {point : host.Output → Fin (Full.clog2 family.pointer.family.capacity) → F128}
    {values : (w : host.Output) → Fin ((((coreBase).onPlacedFamily family).decodedBy
      family.pointer.toDigitPointer).records family.pointer.toDigitPointer
      ((coreBase).onPlacedFamily family).kind.writes (host.endpoint (batch.report w).1) (sigma w)
      (lambdas w)).readCount → F128}
    (hSplit : batch.RecordReadsSplit Rest sigma lambdas draws point values) :
    Checked (segment
        (view := ((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
        family.pointer.toDigitPointer ((coreBase).onPlacedFamily family).kind.writes host x) data
      ((∀ record < family.census.live, GfProductHolds
        ((((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer).gfSourcesAt
          data record)
        ((((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer).gfRecordAt
          data record)) ∧ start)
      (fun w out =>
        (Rest w out ∧
          ((((coreBase).onPlacedFamily family).decodedBy family.pointer.toDigitPointer).records
            family.pointer.toDigitPointer ((coreBase).onPlacedFamily family).kind.writes
            (host.endpoint (batch.report w).1) (sigma w) (lambdas w)).StoredClaimsHold
            family.pointer out (host.bitPoint (batch.report w).2)
            (host.cyclePoint (batch.report w).2) (host.writePoint (batch.report w).2) (draws w)
            (point w) (values w)) ∧
          link.DeferredClaims ports (batch.report w).1 (batch.report w).2 out)
      (segmentErrors (Full.clog2 family.pointer.family.capacity)
        ((((coreBase).onPlacedFamily family).decodedBy
          family.pointer.toDigitPointer).canonicalDrawCount
          family.pointer.toDigitPointer)
        outerErr (stage.joinErrors linkError preErr afterErr) batch.err) :=
  checked_columnGfSegment (coreBase) family host link ports linkError agree contract linkSound
    batch x data start (TraceSources.ofCore_sourcesBoolean core bytecode hCells) preErr afterErr
    hOuter hPre hSplit

end BinaryJoltQed.Piop.Binary
