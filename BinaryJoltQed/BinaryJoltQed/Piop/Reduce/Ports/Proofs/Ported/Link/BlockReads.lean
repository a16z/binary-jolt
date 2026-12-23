import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Link.BlockReads
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.Opening

/-!
# The early reads built from Rust's block weights

This file states what the reads of `BlockReads.lean` compute. A pointer output's read is the sum,
over the cycle blocks, of the lifted local weights read on the cells, less the corrections and
the constant. Rust's test keeps exactly the blocks on which the read has a nonzero layout weight.

## Rust's test and the cell test

Rust tests a block's local column weights for zero. An earlier model tested the lifted cell
weights. The two tests agree when the lift is injective (`cellWeights_eq_zero_iff`). The lift
need not be injective: the record equality can vanish on a block's rectangle. The model now uses
Rust's test, and `outputCheck_holds_iff` holds with it.

## Main statements

* `blockColumnWeights_eq_zero_iff`: Rust's test on a block, in terms of the layout weights.
* `earlyPointerRead_value`, `earlyFlagRead_value`: the value of each read.
* `keptBlocks_earlyPointerRead`: the kept blocks are the reads of the blocks Rust keeps.
* `outputCheck_earlyReadOf_holds_iff`: each output's check, with Rust's reads.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript

/-- **Rust's test on a block, in layout terms.** The local weights are all zero exactly when
every indicator of the block that a chunk holds has layout weight zero. -/
theorem blockColumnWeights_eq_zero_iff (chunks : List PointerChunkPlace) (start width : ℕ)
    (aux : ℕ → F128) :
    blockColumnWeights chunks start width aux = 0 ↔
      ∀ column : Fin width, ∀ layout ∈ layoutColumn? chunks (start + column.val), aux layout = 0 := by
  rw [funext_iff]
  refine forall_congr' fun column => ?_
  simp only [blockColumnWeights, Pi.zero_apply]
  cases layoutColumn? chunks (start + column.val) <;> simp

/-- **A block's read on the cells**: the lifted local weights read on the cells, less the
correction. -/
theorem PointerBlockPlace.read_value {cycles columns : ℕ} (block : PointerBlockPlace cycles columns)
    (chunks : List PointerChunkPlace) (aux : ℕ → F128) (cells : Fin cycles → Fin columns → F128) :
    (block.read chunks aux).value cells =
      cellSum (block.lift (blockColumnWeights chunks block.start block.width aux)) cells -
        block.correction (blockColumnWeights chunks block.start block.width aux) :=
  rfl

/-- **A pointer output's value**: the sum over the cycle blocks of each block's read, less the
aux read's constant. -/
theorem earlyPointerRead_value {cycles columns : ℕ} (chunks : List PointerChunkPlace)
    (blocks : List (PointerBlockPlace cycles columns)) (aux : EarlyAuxRead)
    (cells : Fin cycles → Fin columns → F128) :
    (earlyPointerRead chunks blocks aux).value cells =
      (blocks.map fun block =>
        cellSum (block.lift (blockColumnWeights chunks block.start block.width aux.weights)) cells -
          block.correction (blockColumnWeights chunks block.start block.width aux.weights)).sum -
        aux.constant := by
  simp only [earlyPointerRead, EarlyOutputRead.value, List.map_map, Function.comp_def,
    PointerBlockPlace.read_value]

/-- **A flag's value**: the cells read with the lift of weight one on the flag's column. -/
theorem earlyFlagRead_value {cycles columns : ℕ}
    (lift : (Fin 2 → F128) →ₗ[F128] (Fin cycles → Fin columns → F128)) (column : Fin 2)
    (cells : Fin cycles → Fin columns → F128) :
    (earlyFlagRead lift column).value cells = cellSum (lift (Pi.single column 1)) cells :=
  rfl

/-- **The kept blocks are the reads of the blocks Rust keeps**: those with a nonzero local
weight, in block order. -/
theorem keptBlocks_earlyPointerRead {cycles columns : ℕ} (chunks : List PointerChunkPlace)
    (blocks : List (PointerBlockPlace cycles columns)) (aux : ℕ → F128) :
    keptBlocks (blocks.map fun block => block.read chunks aux) =
      (blocks.filter fun block => blockColumnWeights chunks block.start block.width aux ≠ 0).map
        fun block => block.read chunks aux := by
  simp only [keptBlocks, List.filter_map, Function.comp_def, PointerBlockPlace.read]

/-- **Rust's test and the cell test agree for an injective lift.** Then a block's cell weights
are zero exactly when its local weights are. -/
theorem cellWeights_eq_zero_iff {cycles columns : ℕ} (block : PointerBlockPlace cycles columns)
    (chunks : List PointerChunkPlace) (aux : ℕ → F128) (injective : Function.Injective block.lift) :
    (block.read chunks aux).cellWeights = 0 ↔ (block.read chunks aux).columnWeights = 0 := by
  simp only [PointerBlockPlace.read]
  refine ⟨fun zero => injective ?_, fun zero => ?_⟩
  · rw [zero]
    exact (LinearMap.map_zero _).symm
  · rw [zero]
    exact LinearMap.map_zero _

/-- **Each output's check, with Rust's reads**: it holds exactly when the sent value is the
read's value on the cells. For a pointer output that value is `earlyPointerRead_value`.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:36` (in `link_claims`) -/
theorem outputCheck_earlyReadOf_holds_iff {cycles columns : ℕ}
    (flagLift : (Fin 2 → F128) →ₗ[F128] (Fin cycles → Fin columns → F128))
    (chunks : List PointerChunkPlace) (blocks : List (PointerBlockPlace cycles columns))
    (output : EarlyLinkOutput) (value : F128) (cells : Fin cycles → Fin columns → F128) :
    (outputCheck (earlyReadOf flagLift chunks blocks output) value).Holds cells ↔
      value = (earlyReadOf flagLift chunks blocks output).value cells :=
  outputCheck_holds_iff _ value cells

end BinaryJoltQed.Piop.Reduce.Ports.Ported
