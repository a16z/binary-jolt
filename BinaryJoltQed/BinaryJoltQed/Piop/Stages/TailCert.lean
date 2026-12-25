import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.Tail

/-!
# The points that the memory stages of the RV64I tail pass on

The inputs that the tail builds for `memory.bytecode` and `reduce.cycles` read points from the
outputs of the earlier memory stages, and the claims of the later stages are about the points of
the tail input. The two agree because each memory stage outputs the points it was given, on every
transcript (`Stage.Keeps`):

* `memory.read` outputs the bit point `p` and the cycle point `r₃` of its input;
* `memory.value` outputs the address point `a_ram` and the bit point `p` of its input;
* `memory.bytecode` outputs its whole input record.

## Main statements

* `memoryReadStage_keeps`, `memoryValueStage_keeps`, `memoryBytecodeStage_keeps`.

## References

* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` (lines 353-405)
  outputs the openings at `(p, a_ram, r₄)` with `r₃`.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Output` (lines 48-57)
  carries the input record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

variable (admitted : Admitted) {O : OracleBundle} (bitsOf : O.Data → BitTable admitted)

/-- **`memory.read` passes on `p` and `r₃`**: on every transcript its output holds the bit point
`p` and the cycle point `r₃` of its input; the draw passes on its input, and the batch builds its
output with the input's `p` and `r₃`. -/
theorem memoryReadStage_keeps :
    (memoryReadStage admitted bitsOf).Keeps (fun x => (x.p, x.r₃))
      fun y => (y.openings.p, y.r₃) :=
  Stage.Keeps.seq (drawStage_keeps _) ((readBatch admitted bitsOf).stageWithSide_keeps
    (readMirror admitted bitsOf) (f := fun w => (w.claims.p, w.claims.r₃))
    (g := fun y => (y.openings.p, y.r₃)) fun _ _ _ _ _ => rfl) fun _ => rfl

/-- **`memory.value` passes on `a_ram` and `p`**: on every transcript its output holds the address
point `a_ram` and the bit point `p` of its input. -/
theorem memoryValueStage_keeps :
    (memoryValueStage admitted bitsOf).Keeps (fun x => (x.aRam, x.p)) fun z => (z.aRam, z.p) :=
  Stage.Keeps.seq (drawStage_keeps _) (Batch.stage_keeps (valueBatch admitted bitsOf)
    (f := fun w => (w.claims.aRam, w.claims.p)) (g := fun z => (z.aRam, z.p))
    fun _ _ _ _ _ => rfl) fun _ => rfl

/-- **`memory.bytecode` passes on its input**: on every transcript its output record `b.input` is
the input it was given. -/
theorem memoryBytecodeStage_keeps :
    (memoryBytecodeStage admitted bitsOf).Keeps id fun b => b.input :=
  Stage.Keeps.seq (drawStage_keeps _) ((bytecodeBatch admitted bitsOf).stageWithSide_keeps
    (bytecodeMirror admitted bitsOf) (f := fun w => w.claims) (g := fun b => b.input)
    fun _ _ _ _ _ => rfl) fun _ => rfl

end BinaryJoltQed.Piop.Stages
