import BinaryJoltQed.Piop.Binary.Proofs.PortChecks

/-!
# The step after the cycle join as the memory stream

Rust runs `memory.read`, then `memory.image`, the advice reduction and the continuation requests,
then `memory.value`, right after `router.cycles`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:39` (`memory_read::verify`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:48` (`memory_image::verify`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:56` (`advice::reduction`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:60` (`continuation::requests_with`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:69` (`memory_value::verify`).
This file writes the step after the join as those three parts and proves
`BinaryHost.CycleJoin.PortExit.ReadChecksMemory` from a certificate of each end.

## Main definitions

* `BinaryHost.CycleJoin.MemoryStream`: the step after the join as the read batch, the steps
  between it and the value stage, and the value stage.

## Main results

* `BinaryHost.CycleJoin.MemoryStream.readChecksMemory`: the read batch checks the memory claim,
  the steps between it and the value stage keep the read batch's output test, and the value
  stage checks that test. Then the step after the join checks the memory claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open scoped ENNReal
open Interactive Interaction PFunctor OracleComp Verifier.Transcript
open Router.Slots (Checked Errors)

variable {O : OracleBundle} {view : BinaryView O} {digits : DigitPointer O view.logT}
  {writes : Bool} {outerSpec preSpec readSpec midSpec valueSpec bytecodeSpec : OracleProtocolSpec}
  {stage : CycleStage O}
  {host : BinaryHost view (view.recordDrawCount digits writes) outerSpec
    (stage.joinSpec preSpec (FreeM.append readSpec fun _ => FreeM.append midSpec fun _ =>
      valueSpec)) bytecodeSpec}

/-- **The step after the join as the memory stream.** The step runs the read batch `read`, then
the steps `between` (`memory.image`, the advice reduction and the continuation requests), then
the value stage `value`.

Why each field is there.
* `after_eq` says what the step after the join is.
* `read_keeps` and `between_keeps` say that the read batch and the steps between keep the oracle
  data. So the read batch's output test still reads the same data when the value stage starts.
* `value` sees the outputs of both earlier parts: Rust's value stage takes the image claim, the
  continuation evaluations and the advice evaluation as its genesis term.

`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:39` (`memory_read::verify`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:69` (`memory_value::verify`) -/
structure BinaryHost.CycleJoin.MemoryStream (link : host.CycleJoin stage) : Type 1 where
  /-- The output of the read batch. -/
  ReadOut : Type
  /-- The output of the steps between the read batch and the value stage. -/
  MidOut : Type
  /-- The read batch. -/
  read : link.Pre → stage.batch.Out → Choreo .oracle (.base O) O Unit Unit ReadOut readSpec
  /-- `memory.image`, the advice reduction and the continuation requests. -/
  between : link.Pre → stage.batch.Out → ReadOut →
    Choreo .oracle (.base O) O Unit Unit MidOut midSpec
  /-- The value stage. -/
  value : link.Pre → stage.batch.Out → ReadOut → MidOut →
    Choreo .oracle (.base O) O Unit Unit host.Joined valueSpec
  /-- The step after the join is the three parts in order. -/
  after_eq : ∀ u out, link.after u out =
    (read u out).bind fun a => (between u out a).bind fun b => value u out a b
  /-- The read batch keeps the oracle data. -/
  read_keeps : ∀ u out (data : O.Data) tr, ((read u out).eval data tr).2.2 = data
  /-- The steps between keep the oracle data. -/
  between_keeps : ∀ u out a (data : O.Data) tr, ((between u out a).eval data tr).2.2 = data

variable [Choreo.HasUniformChallenges readSpec] [Choreo.HasUniformChallenges midSpec]
  [Choreo.HasUniformChallenges valueSpec]

/-- **The memory stream checks the memory claim.** Suppose the read batch accepts with a true
output test `readOk` only after a bad draw when the memory claim is false (`hRead`). Suppose the
value stage accepts with true claims `handed` only after a bad draw when `readOk` is false
(`hValue`), whatever the steps between output. Then the step after the join checks the memory
claim, at the read batch's errors, any errors `midErr` of the steps between, and the value
stage's errors.

How to read it: the steps between check nothing here. They keep the data, so `readOk` is as
true after them as before (`between_keeps`), and the value stage checks it. `hValue` holds at
every output of the steps between, so `handed` must contain the genesis claims that the value
stage takes from them. `PortInventory.memoryHolds_checked` gives `hRead` for the pair read batch,
and `pairValue_checked` gives `hValue` for the pair value stage without a genesis term. -/
theorem BinaryHost.CycleJoin.MemoryStream.readChecksMemory {link : host.CycleJoin stage}
    (ms : link.MemoryStream) (ports : link.PortExit) {readOk : ms.ReadOut → O.Data → Prop}
    {handed : host.Joined → O.Data → Prop} {readErr : Errors readSpec}
    (midErr : Errors midSpec) {valueErr : Errors valueSpec}
    (hRead : ∀ u out (data : O.Data),
      Checked (ms.read u out) data (ports.MemoryHolds (ports.sent u) data) readOk readErr)
    (hValue : ∀ u out a b (data : O.Data),
      Checked (ms.value u out a b) data (readOk a data) (fun z _ => handed z data) valueErr) :
    ports.ReadChecksMemory
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles readSpec
        (fun _ => FreeM.append midSpec fun _ => valueSpec) readErr fun _ =>
          combineDraw (m := fun _ => ℝ≥0∞) oracleRoles midSpec (fun _ => valueSpec) midErr
            fun _ => valueErr)
      handed := by
  intro u out data
  rw [ms.after_eq u out]
  refine Checked.bind_of_keeps (hRead u out data) (ms.read_keeps u out data) fun a => ?_
  refine Checked.bind_of_keeps (mid := fun _ _ => readOk a data) ?_
    (ms.between_keeps u out a data) fun b => hValue u out a b data
  by_cases hOk : readOk a data
  · exact Checked.of_holds hOk
  · exact Checked.impossible fun _ h => hOk h

end BinaryJoltQed.Piop.Binary
