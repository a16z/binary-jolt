import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.BytecodeBatch

/-!
# The binary segments with the scheduled bytecode batch

The binary segment theorems take the bytecode batch's hosted output language
(`BinaryHost.BytecodeBatch.HostedOutput`). A scheduled batch has it: `ScheduledBytecodeOutput`
gives it through `toHostedOutput`. This file states the segment theorems for a scheduled batch.
The output claims beside the record member's reads are the scheduled members' claims.

## Main statements

* `checked_placedZbcSegment_of_scheduled`: the Zbc segment on the placement, with a scheduled
  bytecode batch.
* `checked_tiledGfSegment_of_scheduled`: the Xgf128 segment of a placed family with its class
  tiles, with a scheduled bytecode batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open scoped ENNReal
open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Binary (BinaryView BinaryHost CommittedPointer CycleStage
  PlacedBinaryFamily segment segmentErrors checked_placedZbcSegment_of_hosted
  checked_tiledGfSegment_of_hosted)
open BinaryJoltQed.Piop.Router.Slots (Checked Errors)
open BinaryJoltQed.Constraints.Run (CarrylessRecord CarrylessRow GfRecord GfSources
  GfProductHolds)

variable {O : OracleBundle}
  {outerSpec joinSpec bytecodeSpec : OracleProtocolSpec}
  [Choreo.HasUniformChallenges outerSpec] [Choreo.HasUniformChallenges joinSpec]
  [Choreo.HasUniformChallenges bytecodeSpec]

/-- **Soundness of the Zbc segment on the placement, with the scheduled bytecode batch.** It is
`checked_placedZbcSegment_of_hosted` at the scheduled batch's hosted output
(`ScheduledBytecodeOutput.toHostedOutput`). The other output claims are the scheduled members'
claims beside the record member's reads.

Why the premise `S` is there: it says the batch hosts the native part, the enabled add-ons'
claims in Rust's order and the port claims. The record member is one of the add-on claims.
Why `hHosts` is a separate premise: `S` describes the batch's output language only. That the
port members' input claims are the router steps' increment claims is a fact about the batch's
input language (`BinaryHost.BytecodeBatch.HostsPorts`), and no field of `S` gives it. `hRead`
and `hHosts` let the final claims leave the port exit out (`checked_segment_checkingPorts`).
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:632` (`finish_stream`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:192` (the port hosts) -/
theorem checked_placedZbcSegment_of_scheduled (base : BinaryView O)
    (pointer : CommittedPointer O base.logT)
    (hLive : base.live ≤ 2 ^ _root_.BinaryJoltQed.Full.clog2 pointer.family.capacity)
    {placement : _root_.BinaryJoltQed.Full.Placement} {logKRam logKBytecode : ℕ}
    {entries : _root_.BinaryJoltQed.Full.Epoch1.RecordEntries}
    (hPlaced : _root_.BinaryJoltQed.Full.Epoch1.binaryRectsOf placement base.logT logKRam
      logKBytecode entries false = some (pointer.family, pointer.rects))
    (records : ℕ → CarrylessRecord) (rows : ℕ → CarrylessRow)
    {preSpec afterSpec : OracleProtocolSpec}
    [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec]
    {stage : CycleStage O}
    (host : BinaryHost ((base.onPlacement pointer hLive).decodedBy pointer.toDigitPointer)
      (((base.onPlacement pointer hLive).decodedBy pointer.toDigitPointer).canonicalDrawCount
        pointer.toDigitPointer)
      outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec)
    (link : host.CycleJoin stage) (ports : link.PortExit) (linkError : ℝ≥0∞)
    (agree : stage.batch.TerminalAgrees) (contract : stage.native.OutputContract)
    (linkSound : Router.Cycles.LinkPhaseSound linkError stage.phase stage.native stage.hosted)
    (batch : BinaryHost.BytecodeBatch
      (view := (base.onPlacement pointer hLive).decodedBy pointer.toDigitPointer)
      pointer.toDigitPointer (base.onPlacement pointer hLive).kind.writes host)
    (x : host.Input) (data : O.Data) (start : Prop)
    (hColumns : ∀ record < base.live,
      ((base.onPlacement pointer hLive).decodedBy pointer.toDigitPointer).CarrylessColumns
        data record (records record) (rows record))
    {outerOk : host.Outer → Prop} {outerErr : Errors outerSpec}
    (preErr : Errors preSpec) (afterErr : Errors afterSpec)
    (hOuter : host.OuterSound x data start outerOk outerErr)
    (hPre : link.PreSound ports pointer.toDigitPointer data outerOk preErr)
    (hosted opened : host.Joined → O.Data → Prop)
    (hRead : ports.ReadChecksMemory afterErr fun z d => hosted z d ∧ opened z d)
    (hHosts : batch.HostsPorts ports hosted)
    {sigma : host.Output → Fin (_root_.BinaryJoltQed.Full.clog2 pointer.family.capacity) → F128}
    {lambdas : host.Output → Fin 5 → F128}
    {draws : (w : host.Output) → Fin (((base.onPlacement pointer hLive).decodedBy
      pointer.toDigitPointer).records pointer.toDigitPointer
      (base.onPlacement pointer hLive).kind.writes (host.endpoint (batch.report w).1) (sigma w)
      (lambdas w)).drawCount → F128}
    {cfg : Bytecode.Configuration} (S : ScheduledBytecodeOutput cfg batch sigma lambdas draws) :
    Checked (segment (view := (base.onPlacement pointer hLive).decodedBy pointer.toDigitPointer)
        pointer.toDigitPointer (base.onPlacement pointer hLive).kind.writes host x) data
      ((∀ record < base.live, (records record).ProductHolds (rows record)) ∧ start)
      (fun w out =>
        (S.toHostedOutput.Rest w out ∧
          (((base.onPlacement pointer hLive).decodedBy pointer.toDigitPointer).records
            pointer.toDigitPointer (base.onPlacement pointer hLive).kind.writes
            (host.endpoint (batch.report w).1) (sigma w) (lambdas w)).StoredClaimsHold pointer
            out (host.bitPoint (batch.report w).2) (host.cyclePoint (batch.report w).2)
            (host.writePoint (batch.report w).2) (draws w) (S.toHostedOutput.point w)
            (S.toHostedOutput.values w)) ∧
          link.CheckedClaims opened (batch.report w).1 (batch.report w).2 out)
      (segmentErrors (_root_.BinaryJoltQed.Full.clog2 pointer.family.capacity)
        (((base.onPlacement pointer hLive).decodedBy pointer.toDigitPointer).canonicalDrawCount
          pointer.toDigitPointer)
        outerErr (stage.joinErrors linkError preErr afterErr) batch.err) :=
  checked_placedZbcSegment_of_hosted base pointer hLive hPlaced records rows host link ports
    linkError agree contract linkSound batch x data start hColumns preErr afterErr hOuter hPre
    hosted opened hRead hHosts
    S.toHostedOutput

/-- **Soundness of the Xgf128 segment of a placed family with its class tiles, with the scheduled
bytecode batch.** It is `checked_tiledGfSegment_of_hosted` at the scheduled batch's hosted output
(`ScheduledBytecodeOutput.toHostedOutput`). The other output claims are the scheduled members'
claims beside the record member's reads.

Why the premise `S` is there: it says the batch hosts the native part, the enabled add-ons'
claims in Rust's order and the port claims. The record member is one of the add-on claims.
Why `hHosts` is a separate premise: `S` describes the batch's output language only. That the
port members' input claims are the router steps' increment claims is a fact about the batch's
input language (`BinaryHost.BytecodeBatch.HostsPorts`), and no field of `S` gives it. `hRead`
and `hHosts` let the final claims leave the port exit out (`checked_segment_checkingPorts`).
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:632` (`finish_stream`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:192` (the port hosts) -/
theorem checked_tiledGfSegment_of_scheduled {table : O.Data → ℕ × ℕ → Bool}
    (base : BinaryView O) (family : PlacedBinaryFamily O table base.logT true)
    (records : ℕ → GfRecord) (sources : ℕ → GfSources)
    {preSpec afterSpec : OracleProtocolSpec}
    [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec]
    {stage : CycleStage O}
    (host : BinaryHost ((base.onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
      (((base.onPlacedFamily family).decodedBy family.pointer.toDigitPointer).canonicalDrawCount
        family.pointer.toDigitPointer)
      outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec)
    (link : host.CycleJoin stage) (ports : link.PortExit) (linkError : ℝ≥0∞)
    (agree : stage.batch.TerminalAgrees) (contract : stage.native.OutputContract)
    (linkSound : Router.Cycles.LinkPhaseSound linkError stage.phase stage.native stage.hosted)
    (batch : BinaryHost.BytecodeBatch
      (view := (base.onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
      family.pointer.toDigitPointer (base.onPlacedFamily family).kind.writes host)
    (x : host.Input) (data : O.Data) (start : Prop)
    (hColumns : ∀ record < family.census.live,
      ((base.onPlacedFamily family).decodedBy family.pointer.toDigitPointer).GfColumns
        data record (records record) (sources record))
    {outerOk : host.Outer → Prop} {outerErr : Errors outerSpec}
    (preErr : Errors preSpec) (afterErr : Errors afterSpec)
    (hOuter : host.OuterSound x data start outerOk outerErr)
    (hPre : link.PreSound ports family.pointer.toDigitPointer data outerOk preErr)
    (hosted opened : host.Joined → O.Data → Prop)
    (hRead : ports.ReadChecksMemory afterErr fun z d => hosted z d ∧ opened z d)
    (hHosts : batch.HostsPorts ports hosted)
    {sigma : host.Output →
      Fin (_root_.BinaryJoltQed.Full.clog2 family.pointer.family.capacity) → F128}
    {lambdas : host.Output → Fin 5 → F128}
    {draws : (w : host.Output) → Fin (((base.onPlacedFamily family).decodedBy
      family.pointer.toDigitPointer).records family.pointer.toDigitPointer
      (base.onPlacedFamily family).kind.writes (host.endpoint (batch.report w).1) (sigma w)
      (lambdas w)).drawCount → F128}
    {cfg : Bytecode.Configuration} (S : ScheduledBytecodeOutput cfg batch sigma lambdas draws) :
    Checked (segment
        (view := (base.onPlacedFamily family).decodedBy family.pointer.toDigitPointer)
        family.pointer.toDigitPointer (base.onPlacedFamily family).kind.writes host x) data
      ((∀ record < family.census.live, GfProductHolds (sources record) (records record)) ∧
        start)
      (fun w out =>
        (S.toHostedOutput.Rest w out ∧
          (((base.onPlacedFamily family).decodedBy family.pointer.toDigitPointer).records
            family.pointer.toDigitPointer (base.onPlacedFamily family).kind.writes
            (host.endpoint (batch.report w).1) (sigma w) (lambdas w)).StoredClaimsHold
            family.pointer out (host.bitPoint (batch.report w).2)
            (host.cyclePoint (batch.report w).2) (host.writePoint (batch.report w).2) (draws w)
            (S.toHostedOutput.point w) (S.toHostedOutput.values w)) ∧
          link.CheckedClaims opened (batch.report w).1 (batch.report w).2 out)
      (segmentErrors (_root_.BinaryJoltQed.Full.clog2 family.pointer.family.capacity)
        (((base.onPlacedFamily family).decodedBy family.pointer.toDigitPointer).canonicalDrawCount
          family.pointer.toDigitPointer)
        outerErr (stage.joinErrors linkError preErr afterErr) batch.err) :=
  checked_tiledGfSegment_of_hosted base family records sources host link ports linkError agree
    contract linkSound batch x data start hColumns preErr afterErr hOuter hPre
    hosted opened hRead hHosts S.toHostedOutput

end BinaryJoltQed.Piop.Composition.Full.Schedule
