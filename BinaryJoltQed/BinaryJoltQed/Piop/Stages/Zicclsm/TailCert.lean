import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.Zicclsm.Tail

/-!
# The memory stages of the `RV64I_Zicclsm` tail pass on their points

As in the RV64I tail (`Piop/Stages/TailCert.lean`), the outputs of the memory stages keep the
points of their inputs, so that the claims a later stage reads can be stated at the output.
`Stage.Keeps` says that on every transcript each stage outputs the points it was given:

* `memory.read` with ports outputs the bit point `p` and the cycle point `r₃` of its input;
* `memory.value` with port writes outputs the address point `a_ram` and the bit point `p`;
* the mask-2 `memory.bytecode`, with or without the port members, outputs its whole input record.

## Main statements

* `memoryReadPortsStage_keeps`, `memoryValuePortsStageAt_keeps`, `memoryBytecodeZicclsmStage_keeps`:
  each memory stage of the mask-2 tail outputs the points of its input.

## References

* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::Output` (lines 48-60) and
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Output` (lines 50-59): the
  outputs that the later stages read.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {admitted : Admitted} {O : OracleBundle}
  (H : PortMemoryHooks O admitted.logKRam admitted.logT) (hasStore : Bool)
  (bitsOf : O.Data → BitTable admitted)

/-- **`memory.read` with ports passes on `p` and `r₃`**: the joint draw passes on its input, and
the batch builds its output with the input's `p` and `r₃`. -/
theorem memoryReadPortsStage_keeps :
    (memoryReadPortsStage H hasStore bitsOf).Keeps (fun x => (x.base.p, x.base.r₃))
      fun y => (y.openings.p, y.r₃) :=
  Stage.Keeps.seq (drawStage_keeps _) ((readPortsBatch H hasStore bitsOf).stageWithSide_keeps
    (readPortsMirror H hasStore bitsOf) (f := fun w => (w.claims.base.p, w.claims.base.r₃))
    (g := fun y => (y.openings.p, y.r₃)) fun _ _ _ _ _ => rfl) fun _ => rfl

/-- **`memory.value` with port writes passes on `a_ram` and `p`** of the value input that `view`
reads from its input. -/
theorem memoryValuePortsStageAt_keeps {I : Type} (view : I → ValueInput admitted × F128) :
    (memoryValuePortsStageAt admitted bitsOf H view).Keeps
      (fun x => ((view x).1.aRam, (view x).1.p)) fun z => (z.native.aRam, z.native.p) :=
  Stage.Keeps.seq (drawStage_keeps _) (Batch.stage_keeps (valuePortsBatchAt admitted bitsOf H view)
    (f := fun w => ((view w.claims).1.aRam, (view w.claims).1.p))
    (g := fun z => (z.native.aRam, z.native.p)) fun _ _ _ _ _ => rfl) fun _ => rfl

variable (adm : ZicclsmAdmitted) (bits : O.Data → adm.layout.BitTable) {PortIn : Type}
  {counts : DrawCounts} (G : Geometry adm.occupancy counts)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
    Fin (2 ^ adm.occupancy.dim s.1) → F128)

/-- **The mask-2 `memory.bytecode` passes on its input record**: the halt check passes its input
on, the draws of `γ` and of the port parameters keep it beside the drawn values, and the address
batch, alone or with the port members, builds its output record from it. -/
theorem memoryBytecodeZicclsmStage_keeps :
    (memoryBytecodeZicclsmStage adm bits G pubOf table).Keeps Prod.fst fun b => b.1.input := by
  unfold memoryBytecodeZicclsmStage
  split
  · exact Stage.Keeps.seq (g₁ := Prod.fst) (fun _ _ _ => rfl) (Stage.Keeps.seq
      (drawStage_keeps _) (Stage.Keeps.seq (drawStage_keeps (fun x => x.claims.1))
        ((zicclsmHostedBatch adm bits G pubOf table).stageWithSide_keeps
          (hostExtendSide (zicclsmBytecodeMirror adm bits id id fun _ => rfl))
          (f := fun w => w.1.claims.1) (g := fun b => b.1.input) fun _ _ _ _ _ => rfl)
        fun _ => rfl) fun _ => rfl) fun _ => rfl
  · exact Stage.Keeps.seq (g₁ := Prod.fst) (fun _ _ _ => rfl) (Stage.Keeps.seq
      (drawStage_keeps _) ((zicclsmBytecodeBatch adm bits (PortIn := PortIn)
        (fun y => (y, ZicclsmBytecode.noEndpoints (Field := G.Field))) Prod.fst).stageWithSide_keeps
        (zicclsmBytecodeMirror adm bits _ Prod.fst fun _ => rfl) (f := fun w => w.claims.1)
        (g := fun b => b.1.input) fun _ _ _ _ _ => rfl) fun _ => rfl) fun _ => rfl

end BinaryJoltQed.Piop.Stages
