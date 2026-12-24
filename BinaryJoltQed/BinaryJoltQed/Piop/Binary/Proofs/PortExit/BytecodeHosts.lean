import BinaryJoltQed.Piop.Binary.Proofs.PortChecks
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.BytecodePorts

/-!
# The scheduled port batch hosts the port families

The full configuration's `memory.bytecode` step is the scheduled port batch
(`portBytecodeBatch`): one host runs the native bytecode claim, the add-ons' claims and the port
families' claims. A true input of that batch makes every port family's claim true at every port
draw. This file reads the increment claims off those family claims, and so proves
`BinaryHost.BytecodeBatch.HostsPorts` for the scheduled batch.

## Main definitions

* `PortFamiliesCheckIncrements`: the port families' claims at every port draw make the reported
  increment claims true (a premise; unproved).

## Main results

* `portBytecodeBatch_hostsPorts`: the scheduled port batch hosts the port families, with no
  claim handed to it by the step after the join.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Binary (BinaryView DigitPointer BinaryHost CycleStage)
open BinaryJoltQed.Piop.Hosted (NativeShape NativePart)
open BinaryJoltQed.Piop.Reduce.Ports.General (PortFamilyContract portClaims)
open BinaryJoltQed.Piop.Ports (PortId)

variable {O : OracleBundle} {view : BinaryView O} {outerSpec preSpec afterSpec spec :
    OracleProtocolSpec} {digits : DigitPointer O view.logT} {writes : Bool}
  {cfg : Bytecode.Configuration} {stage : CycleStage O}
  {host : BinaryHost view (view.recordDrawCount digits writes) outerSpec
    (stage.joinSpec preSpec afterSpec) spec}
  (A : AddonClaims (O := O) cfg (BytecodeStatement host))
  (contracts : PortId → PortFamilyContract O (BytecodeStatement host)) (ids : List PortId)
  {shape : NativeShape} (native : BytecodeStatement host → NativePart O shape)
  (nativeTargets : BytecodeStatement host → Fin shape.claimCount → F128)

/-- **The port families check the increment claims** (a premise; unproved). At a statement of
the batch, suppose every port family's claim is true at every port draw. Then the increment
claims that the router steps report are true.

How to read it: this is a fact about the families `contracts`, not about the batch. Rust adds
$\mu'$ times the increment claim $c_{\Delta,P}$ to the target of family $P$'s write member, as
its residual. So a write member that is true at two values of $\mu'$ fixes $c_{\Delta,P}$ as
the provider's increment part. No Lean statement yet says that the families of the full
configuration are built this way: `PortBatchStage` takes them as a field.
`PortInventory.portChecked_of_committed_tables` certifies the families built over the run's
committed tables.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:38`
(`PortBatchInputs::new`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs:175` (`member_target`,
the write member) -/
def PortFamiliesCheckIncrements
    {link : (portHost A contracts ids native nativeTargets).CycleJoin stage}
    (ports : link.PortExit) : Prop :=
  ∀ (st : BytecodeStatement host) (data : O.Data),
    (∀ draws, ∀ c ∈ portFamilyClaims A contracts ids st draws,
      c.target = Hosted.cubeSum (c.member.summand data)) →
    ports.IncrementsHold (ports.reported st.joined) data

/-- **The scheduled port batch hosts the port families.** A true input of the batch makes every
reported increment claim true. The step after the join hands the batch no claim of its own
here: the native bytecode claim's targets are part of the batch's statement.

How to read it: a true input makes every hosted claim true at every port draw
(`portBatchInput`), the port families' claims among them. `hFamilies` turns those into the
increment claims. -/
theorem portBytecodeBatch_hostsPorts
    {err : Router.Slots.Errors (portBatchSpec A contracts ids (shape := shape))}
    (laws : PortBatchLaws A contracts ids native nativeTargets err)
    {link : (portHost A contracts ids native nativeTargets).CycleJoin stage}
    (ports : link.PortExit) (hFamilies : PortFamiliesCheckIncrements A contracts ids native
      nativeTargets ports) :
    (portBytecodeBatch A contracts ids native nativeTargets laws).HostsPorts ports
      fun _ _ => True :=
  fun y sigma lambdas z draws data h =>
    ⟨hFamilies ⟨y, sigma, lambdas, z, draws⟩ data fun d c hc =>
      h.2 d c (List.mem_append_right _ hc), trivial⟩

end BinaryJoltQed.Piop.Composition.Full.Schedule
