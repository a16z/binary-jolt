import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.BytecodePorts
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Step

/-!
# The `memory.bytecode` stage of the schedule

Rust runs `memory.bytecode` inside the port reduction (`portBatchScript`). This file gives the
schedule's host two ways to fill that stage.

* `BytecodeStage.ports` holds the port batch with the two maps that place it in the schedule:
  how the earlier stages' value gives the batch its statement, and how the batch's output joins
  that value. The stage is then the port batch by construction.
* `BytecodeStage.plain` holds any step. Today's epoch-1 hosts use it with the empty step. They
  run the bytecode batch inside their closing script instead.

## Why today's hosts do not use the port batch with no ports

The port batch with no port families (`ids = []`) is not the empty step. It still runs the
native bytecode claim and the add-ons' claims. Its add-on claims (`AddonClaims`) also need an
enabled binary product add-on to hold the record member. A plain configuration has none.
Today's hosts also have no binary view of their committed oracles. So they keep a plain step.

## Main definitions

* `PortBatchStage`: the port batch with its statement map and merge.
* `PortBatchStage.toStep`: the batch as a step of the schedule.
* `BytecodeStage`, `BytecodeStage.toStep`: the host's choice at `memory.bytecode`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Binary (BinaryView DigitPointer BinaryHost)
open BinaryJoltQed.Piop.Hosted (NativeShape NativePart)
open BinaryJoltQed.Piop.Reduce.Ports.General (PortFamilyContract)
open BinaryJoltQed.Piop.Ports (PortId)

/-- **The port batch, placed in the schedule.** The verifier serves instances of type `I`,
reads the committed oracles `B` and passes values of type `σ` between stages.

The fields are those of `portBatchScript`, then two maps.

* `view` through `binary` fix the binary segment that hands the batch its statement.
* `addons`, `contracts`, `ids`, `native` and `nativeTargets` are the batch's claims.
* `stmtOf i v` is the batch's statement at the instance `i`, after the earlier stages gave `v`.
* `merge v out` is the value passed on after the batch output `out`.

`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:160` (`verify`, the
`prepare_ports_stream` call),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:184`
(`prepare_ports_stream`) -/
structure PortBatchStage (I : Type) (B : OracleBundle) (σ : Type) where
  /-- The binary view of the committed oracles. -/
  view : BinaryView B
  /-- The wire of the binary segment's outer batch. -/
  outerSpec : OracleProtocolSpec
  /-- The wire of the binary segment's join. -/
  joinSpec : OracleProtocolSpec
  /-- The wire of the binary segment. -/
  spec : OracleProtocolSpec
  /-- The digit pointer of the record draw. -/
  digits : DigitPointer B view.logT
  /-- Whether the records carry writes. -/
  writes : Bool
  /-- The bytecode configuration: which add-ons are on. -/
  cfg : Bytecode.Configuration
  /-- The binary segment that hands the batch its statement. -/
  binary : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec
  /-- The add-ons' claims, in Rust's order. -/
  addons : AddonClaims (O := B) cfg (BytecodeStatement binary)
  /-- The contract of each port family. -/
  contracts : PortId → PortFamilyContract B (BytecodeStatement binary)
  /-- The port families of the batch, in key order. -/
  ids : List PortId
  /-- The shape of the native bytecode claim. -/
  shape : NativeShape
  /-- The native bytecode claim at each statement. -/
  native : BytecodeStatement binary → NativePart B shape
  /-- The targets of the native claims at each statement. -/
  nativeTargets : BytecodeStatement binary → Fin shape.claimCount → F128
  /-- The batch's statement at an instance, from the earlier stages' value. -/
  stmtOf : I → σ → BytecodeStatement binary
  /-- The value passed on after the batch. -/
  merge : σ → PortBatchOutput addons contracts ids (shape := shape) → σ

variable {I : Type} {B : OracleBundle} {σ : Type}

/-- **The port batch as a step of the schedule.** At the instance `i` and the earlier value `v`
the step runs `portBatchScript` at the statement `stmtOf i v`. It merges the output with `merge`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:160` (`verify`, the
`prepare_ports_stream` call) -/
def PortBatchStage.toStep (d : PortBatchStage I B σ) : Step I B σ :=
  Step.ofScript (portBatchSpec d.addons d.contracts d.ids (shape := d.shape))
    (fun i v => portBatchScript d.addons d.contracts d.ids d.native d.nativeTargets (d.stmtOf i v))
    d.merge

/-- **The host's choice at `memory.bytecode`.**

* `plain step`: the stage is `step`. Today's epoch-1 hosts give the empty step here.
* `ports batch`: the stage is the port batch `batch`, by construction.

`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
inductive BytecodeStage (I : Type) (B : OracleBundle) (σ : Type) where
  /-- Any step, for a host that runs the bytecode batch elsewhere. -/
  | plain (step : Step I B σ)
  /-- The port batch with its statement map and merge. -/
  | ports (batch : PortBatchStage I B σ)

/-- **The step that runs at `memory.bytecode`.** -/
def BytecodeStage.toStep : BytecodeStage I B σ → Step I B σ
  | .plain step => step
  | .ports batch => batch.toStep

end BinaryJoltQed.Piop.Composition.Full.Schedule
