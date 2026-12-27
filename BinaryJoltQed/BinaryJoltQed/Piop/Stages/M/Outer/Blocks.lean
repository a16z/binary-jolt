import BinaryJoltQed.Piop.Stages.M.Outer.Cert

/-!
# The sparse blocks of the RV64IM front and the hosted `spartan.outer`

The sparse checks of `spartan.outer` read the same records as the integer front: for each block of
the M layout, the live records that the front decodes and virtualizes from the committed witness,
and the public dummy record of the opcode past the live count
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::word`). `blockRecords` is this
family on the data after the front (the trace beside the auxiliary payload); it is the records
of the sparse sources of the integer development (`blockRecords_eq_sparse`).

The steps of the prologue visit the blocks of the layout in Rust's order and, within a block, the
comparison, the decoder and the sign extension that the opcode's class has
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:713-823`), then the auxiliary coefficients
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:398-410`).

## Main definitions

* `Rv64imContext.blockRecords`: the records of a block, from the front's witness.
* `Rv64imContext.blockSteps`, `Rv64imContext.outerSteps`: the steps of the prologue.
* `Rv64imContext.outerStage`: the hosted `spartan.outer` on the data after the front.

## Main statements

* `signBit_lt_of_signExtension`: the sign bit of a class lies in the 64-bit word.
* `Rv64imContext.blockRecords_eq_sparse`: the records are those of the sparse sources.
* `Rv64imContext.outerStage_cert`: the stage is certified.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Piop.Integer.Records (MOpcode MRecord Block SparseShape SparseSources
  dummyRecord)
open BinaryJoltQed.Verifier (Admitted)

/-- **The sign bit of a class lies in the 64-bit word**: a class of width `w < 64` sign-extends
from bit `w − 1`, and a class of width 64 does not sign-extend. -/
theorem signBit_lt_of_signExtension (op : MOpcode) {s : ℕ}
    (h : op.integerClass.signExtension = some s) : s < 64 := by
  have e : op.integerClass.signExtension =
      if op.width < 64 then some (op.width - 1) else none := by
    unfold MOpcode.integerClass
    cases op.shape <;> rfl
  rw [e] at h
  split at h
  · cases h
    omega
  · cases h

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The records of a block** on the data after the front: the live record `i` that the front
decodes from the committed witness for `i` below the live count, and the opcode's dummy record
past it. `crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::word` -/
def blockRecords (block : Block) (d : ctx.front.extended.Data) (index : ℕ) : MRecord :=
  if index < block.records then
    ctx.front.plan.recordsOf (ctx.front.witness d.1) block.opcode index
  else dummyRecord block.opcode

/-- **The records of a block are those of the sparse sources** of the integer development, for
the block at position `k` of a sparse shape. -/
theorem blockRecords_eq_sparse {shape : SparseShape} {k : ℕ} {block : Block}
    (h : shape.blocks[k]? = some block) (auxiliary : ℕ → Records.SparseField)
    (d : ctx.front.extended.Data) (index : ℕ) :
    ctx.blockRecords block d index =
      (ctx.front.plan.sparseSources (ctx.front.witness d.1) shape auxiliary).records k index := by
  unfold SparseSources.records
  rw [h]
  rfl

/-- The claims after the front: the carried claims and the leaf split. -/
abbrev FrontOutput : Type :=
  ctx.front.Stage × ctx.front.Split

variable (inputOf : Block → ctx.front.Split → DecoderInput)

/-- **The steps of one block**, in Rust's order: the comparison draw when the opcode's class has
a comparison, the decoder draw for `REM` and `REMW`, with the pieces `inputOf block` of the leaf
split, and the sign-extension draw when the class sign-extends.
`crates/binary-jolt-verifier/src/bitz/sparse.rs:713-823` -/
def blockSteps (block : Block) : List (DrawStep ctx.front.extended ctx.FrontOutput) :=
  (match h : block.opcode.integerClass.comparison with
    | some c => [comparisonStep (⟨block.opcode, c, h, block.logCapacity, block.records,
        ctx.blockRecords block⟩ : M.ComparisonBlock _)]
    | none => []) ++
  (if h : block.opcode.shape = .rem then
      [decoderStep (⟨block.opcode, h, block.logCapacity, ctx.blockRecords block⟩ : DecoderBlock _)
        fun x => inputOf block x.2]
    else []) ++
  (match h : block.opcode.integerClass.signExtension with
    | some s => [signExtStep (⟨block.opcode, s, h, signBit_lt_of_signExtension _ h,
        block.logCapacity, ctx.blockRecords block⟩ : M.SignExtBlock _)]
    | none => [])

/-- **The steps of the prologue**: those of every block of the M layout in its order, then the
draw of the auxiliary coefficients on the front's auxiliary claims and the committed payload. -/
def outerSteps : List (DrawStep ctx.front.extended ctx.FrontOutput) :=
  ctx.front.plan.layout.blocks.flatMap (ctx.blockSteps inputOf) ++
    [auxStep ctx.front.levels ctx.frontAuxClaims Prod.snd]

variable {admitted : Admitted} (bitsOf : ctx.front.extended.Data → BitTable admitted)
  (Rest : ctx.FrontOutput → ctx.front.extended.Data → Prop)

/-- **The hosted `spartan.outer` of RV64IM** on the data after the front, with the steps of
`outerSteps`. -/
abbrev outerStage :=
  hostedOuterStage bitsOf (ctx.outerSteps inputOf).get Rest

theorem outerStage_cert : (ctx.outerStage inputOf bitsOf Rest).Cert :=
  hostedOuterStage_cert bitsOf _ Rest

end Rv64imContext

end BinaryJoltQed.Piop.Stages
