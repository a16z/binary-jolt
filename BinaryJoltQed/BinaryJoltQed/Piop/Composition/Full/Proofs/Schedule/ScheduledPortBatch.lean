import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.PortBatchLaws
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.PortBatchStep

/-!
# A schedule that runs the port batch at `memory.bytecode`

The full schedule reads the `memory.bytecode` stage from `HostBatches.step .memoryBytecode`
through `stageStep`. That field is any `Step` the host supplies. `RunsPortBatch` says that the
step is the scheduled port batch, for a given statement map and merge.

This file names the property without fixing those two maps: `HostBatches.RunsPortBatchAt`. A
host with it runs the port batch at `memory.bytecode` in the schedule itself (`stageStep`). Its
batch satisfies the laws `portBatchLaws` when the families are lawful and the host terms agree.

## Main definitions

* `HostBatches.RunsPortBatchAt`: the host's `memory.bytecode` step is the port batch.

## Main results

* `HostBatches.runsPortBatchAt_of_runs`: `RunsPortBatch` at any two maps gives the property.
* `HostBatches.RunsPortBatchAt.stageStep_eq`: the schedule runs the port batch at
  `memory.bytecode`, whatever the extensions are.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Binary (BinaryView DigitPointer BinaryHost)
open BinaryJoltQed.Piop.Hosted (NativeShape NativePart)
open BinaryJoltQed.Piop.Reduce.Ports.General (PortFamilyContract)
open BinaryJoltQed.Piop.Ports (PortId)

variable {O : OracleBundle} {view : BinaryView O} {outerSpec joinSpec spec : OracleProtocolSpec}
  {digits : DigitPointer O view.logT} {writes : Bool}
  {cfg : Bytecode.Configuration}
  {host : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec}
  (A : AddonClaims (O := O) cfg (BytecodeStatement host))
  (contracts : PortId → PortFamilyContract O (BytecodeStatement host)) (ids : List PortId)
  {shape : NativeShape} (native : BytecodeStatement host → NativePart O shape)
  (nativeTargets : BytecodeStatement host → Fin shape.claimCount → F128)
  {I σ : Type}

/-- **The host's `memory.bytecode` step is the port batch.** Some statement map `stmtOf` and
some merge `merge` make the step `portBatchScript` at the statement `stmtOf i v`, with its
output merged by `merge`.

How to read it: this is `RunsPortBatch` with its two maps hidden. They are the host's choice:
how the earlier stages' value gives the batch its statement, and how the batch's output joins
that value.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:160` (the `prepare_ports_stream` call) -/
def HostBatches.RunsPortBatchAt (hb : HostBatches I O σ) : Prop :=
  ∃ (stmtOf : I → σ → BytecodeStatement host)
    (merge : σ → PortBatchOutput A contracts ids (shape := shape) → σ),
    RunsPortBatch A contracts ids native nativeTargets hb stmtOf merge

/-- `RunsPortBatch` at any two maps gives `RunsPortBatchAt`. -/
theorem HostBatches.runsPortBatchAt_of_runs {hb : HostBatches I O σ}
    {stmtOf : I → σ → BytecodeStatement host}
    {merge : σ → PortBatchOutput A contracts ids (shape := shape) → σ}
    (h : RunsPortBatch A contracts ids native nativeTargets hb stmtOf merge) :
    hb.RunsPortBatchAt A contracts ids native nativeTargets :=
  ⟨stmtOf, merge, h⟩

/-- **The schedule runs the port batch at `memory.bytecode`.** The stage is not an extension,
so `stageStep` reads the host's step there. For a host with `RunsPortBatchAt`, that step is the
port batch at some statement map and merge, whatever the extensions `ext` are.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
theorem HostBatches.RunsPortBatchAt.stageStep_eq {hb : HostBatches I O σ}
    (h : hb.RunsPortBatchAt A contracts ids native nativeTargets) (ext : Extensions I O σ) :
    ∃ (stmtOf : I → σ → BytecodeStatement host)
      (merge : σ → PortBatchOutput A contracts ids (shape := shape) → σ),
      stageStep hb ext .memoryBytecode =
        Step.ofScript (portBatchSpec A contracts ids (shape := shape))
          (fun i v => portBatchScript A contracts ids native nativeTargets (stmtOf i v)) merge := by
  obtain ⟨stmtOf, merge, step⟩ := h
  refine ⟨stmtOf, merge, ?_⟩
  simp only [stageStep, show Stage.memoryBytecode.isExtension = false from rfl,
    Bool.false_eq_true, ↓reduceIte]
  exact step

end BinaryJoltQed.Piop.Composition.Full.Schedule
