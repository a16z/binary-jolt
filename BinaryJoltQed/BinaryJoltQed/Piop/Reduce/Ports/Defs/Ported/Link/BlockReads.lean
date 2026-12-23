import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Link.Opening

/-!
# The early reads as Rust computes their block weights

`Opening.lean` takes each early read as given blocks of weights. This file builds those reads
the way Rust does, from a read's weights on the pointer layout.

## What Rust does

`link_reads` gives each cycle, mirrored or padding output one aux read: a weight on each layout
column of the cycle pointer and a public constant
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:275`, `link_reads`).
`link_claims` translates that read to each committed block of the cycle segment
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:52`). Local column `l`
of a block is committed indicator `start + l`. If that indicator lies in a committed chunk, its
weight is the read's weight on the matching layout column; otherwise it is zero
(`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:282`, `block_weights_with`).
Rust keeps a block when one of its local weights is not zero
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:53`).

A flag is read with weight one on its column of the two-column flag segment
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:38`).

`tensor_claims` then lifts a block's local weights to the committed cells and adds a public
correction to the claimed value (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs:18`).
Both are linear in the local weights. This file takes the lift as a pair of linear maps per block.

## How to read the model

* The read's layout weights are a function `aux : ℕ → F128`, zero off the layout.
  Rust stores a single-digit read only on its digit's chunk
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:171`, `digit_weights`). Its dense form
  is zero on the other chunks (`pointer.rs:178`, `weight_storage`). So both paths give the
  weights of this file.
* A committed indicator is matched to the first chunk that holds it, as `layout_column` does.
  Rust copies every chunk's overlap with the block. The two agree because the chunks are
  disjoint.

## Main definitions

* `PointerChunkPlace`, `layoutColumn?`: where a committed indicator sits on the layout.
* `blockColumnWeights`: Rust's local weights of a read on one block.
* `PointerBlockPlace`, `PointerBlockPlace.read`: a block, its lift, and the read on it.
* `EarlyAuxRead`, `EarlyLinkOutput`: an aux read, and one early output with its read.
* `earlyFlagRead`, `earlyPointerRead`, `earlyReadOf`: the model's reads built from Rust's weights.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript

/-- **One chunk of a committed pointer**: its committed indicators and its layout columns.

The chunk holds committed indicators `committedStart` to `committedStart + width - 1`. Its layout
columns start at `layoutStart`, in the same order.

`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:223` (`PointerSegments`) -/
structure PointerChunkPlace where
  /-- The first committed indicator of the chunk. -/
  committedStart : ℕ
  /-- The number of indicators of the chunk. -/
  width : ℕ
  /-- The first layout column of the chunk. -/
  layoutStart : ℕ

/-- **The layout column of a committed indicator**, if a chunk holds it.

The first chunk that holds `column` decides. The column keeps its offset in the chunk.

`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:231` (`layout_column`) -/
def layoutColumn? (chunks : List PointerChunkPlace) (column : ℕ) : Option ℕ :=
  (chunks.find? fun chunk =>
      decide (chunk.committedStart ≤ column ∧ column < chunk.committedStart + chunk.width)).map
    fun chunk => chunk.layoutStart + (column - chunk.committedStart)

/-- **Rust's local weights of a read on one block.**

The block holds committed indicators `start` to `start + width - 1`. Local column `l` reads the
layout weight of indicator `start + l`, or zero if no chunk holds it.

`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:282` (`block_weights_with`) -/
def blockColumnWeights (chunks : List PointerChunkPlace) (start width : ℕ) (aux : ℕ → F128) :
    Fin width → F128 :=
  fun column => ((layoutColumn? chunks (start + column.val)).map aux).getD 0

/-- **One committed block of the cycle segment**, and how its local weights reach the cells.

`lift` places local weights on the committed cells: the record equality at the endpoint, on the
block's rectangles, times the weight of each column. `correction` is what the lift adds to the
claimed value, for public zero records that store indicators. Both are linear.

`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:213` (`PointerSegment`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs:111` (lift),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs:117` (correction) -/
structure PointerBlockPlace (cycles columns : ℕ) where
  /-- The first committed indicator of the block. -/
  start : ℕ
  /-- The number of local columns of the block. -/
  width : ℕ
  /-- The lift of local weights to cell weights. -/
  lift : (Fin width → F128) →ₗ[F128] (Fin cycles → Fin columns → F128)
  /-- The correction the lift adds to the claimed value. -/
  correction : (Fin width → F128) →ₗ[F128] F128

/-- **A read on one block**, with Rust's local weights and their lift. -/
def PointerBlockPlace.read {cycles columns : ℕ} (block : PointerBlockPlace cycles columns)
    (chunks : List PointerChunkPlace) (aux : ℕ → F128) : EarlyBlockRead cycles columns where
  width := block.width
  columnWeights := blockColumnWeights chunks block.start block.width aux
  cellWeights := block.lift (blockColumnWeights chunks block.start block.width aux)
  offset := block.correction (blockColumnWeights chunks block.start block.width aux)
  lift_zero := fun zero => by simp only [zero, map_zero, and_self]

/-- **An aux read**: a weight on each layout column of the cycle pointer, and a public constant.

`crates/binary-jolt-verifier/src/stages/link/pointer.rs:31` (`AuxRead`) -/
structure EarlyAuxRead where
  /-- The weight on each layout column, zero off the layout. -/
  weights : ℕ → F128
  /-- The public constant. -/
  constant : F128

/-- **One early output and its read.** A flag names its column of the flag segment. A cycle,
mirrored or padding output carries its aux read.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:275` (`link_reads`) -/
inductive EarlyLinkOutput where
  /-- A flag, with its column of the flag segment. -/
  | flag (column : Fin 2)
  /-- A cycle, mirrored or padding output, with its aux read. -/
  | pointer (read : EarlyAuxRead)

/-- **A flag's read**: weight one on its column of the flag segment, lifted to the cells.

`lift` places the flag segment's two column weights on the committed cells.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:38` (in `link_claims`) -/
def earlyFlagRead {cycles columns : ℕ}
    (lift : (Fin 2 → F128) →ₗ[F128] (Fin cycles → Fin columns → F128)) (column : Fin 2) :
    EarlyOutputRead cycles columns :=
  .flag (lift (Pi.single column 1))

/-- **A pointer output's read**: the read on each block of the cycle segment, in block order,
and the aux read's constant.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:46` (in `link_claims`) -/
def earlyPointerRead {cycles columns : ℕ} (chunks : List PointerChunkPlace)
    (blocks : List (PointerBlockPlace cycles columns)) (aux : EarlyAuxRead) :
    EarlyOutputRead cycles columns :=
  .pointer (blocks.map fun block => block.read chunks aux.weights) aux.constant

/-- **The model's read of one early output**, built from Rust's weights.

`flagLift` lifts the flag segment. `chunks` and `blocks` place the cycle segment.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:36` (in `link_claims`) -/
def earlyReadOf {cycles columns : ℕ}
    (flagLift : (Fin 2 → F128) →ₗ[F128] (Fin cycles → Fin columns → F128))
    (chunks : List PointerChunkPlace) (blocks : List (PointerBlockPlace cycles columns)) :
    EarlyLinkOutput → EarlyOutputRead cycles columns
  | .flag column => earlyFlagRead flagLift column
  | .pointer aux => earlyPointerRead chunks blocks aux

end BinaryJoltQed.Piop.Reduce.Ports.Ported
