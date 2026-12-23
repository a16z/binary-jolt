import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.BlockLifts

/-!
# The Keccak early link of one committed corner

`KeccakLinkInputs` takes the flag cells, the aux reads and the block lifts as inputs. This file
builds one value of it from a Keccak corner of the committed shape, the table view and the
link's values. The flag cells are the corner's by definition. So the flag column identity keeps
only the premise that the view reads the flag cells.

## What Rust does

`finish_link` assembles the link from the shape's outputs, the aux reads at the cycle point and
the blocks of the cycle segment
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:391`, `finish_link`).

## What stays an input

`KeccakLinkValues` holds what the prover sends and the record point the router draws. The cycle
point $r_3$ and the padding coefficients are draws as well. None of them is a function of the
committed data.

## Main definitions

* `cornerLinkInputs`: the link's inputs for corner `c`.

## Main statements

* `cornerLinkInputs_flagCell`, `cornerLinkInputs_reads`, `cornerLinkInputs_blocks`: the three
  former inputs, by definition.
* `cornerLinkInputs_flagColumn_eq_keccakFlagBit`: the early partition's flag column is the flag
  bit of the committed corner table, given that the view reads the flag cells.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier Verifier.Transcript
open Spec.Full.Epoch1 (Shape)
open Composition.Full (committedCorners committedKeccakRecords committedBundle)
open BinaryJoltQed.Piop.Keccak.Link (cornerCapacity LocalLogsOf)
open Ledger.Full (KeccakShape)

variable {admitted : Admitted}

/-- **The Keccak early link's inputs for corner `c`.**

How to read it. The record bits are those of the corner's capacity. The flag cells and the
block lifts read the corner's committed cells. The aux reads are those `link_reads` computes.

Why each argument is there. `point` is the cycle point $r_3$. `padding u` is the padding
coefficient $\beta''_u$ of cycle chunk `u`. `values` holds the sent values and the record point.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:391` (`finish_link`) -/
def cornerLinkInputs (s : Shape) (keccak : KeccakShape) (c : Fin keccak.partitions.length)
    (view : Cycles.TableView admitted (committedBundle s)) (point : Fin admitted.logT → F128)
    (padding : Fin (keccakCycleWidths admitted.logT).length → F128)
    (values : KeccakLinkValues (keccakRecordBits (cornerCapacity keccak s.records c))) :
    KeccakLinkInputs view (keccakCycleShape admitted.logT) where
  recordBits := keccakRecordBits (cornerCapacity keccak s.records c)
  flagCell := cornerFlagCell s keccak c admitted.logT view.logCommittedSheets
  reads := keccakCycleReads point padding
  blocks := cornerCycleBlocks s keccak c _ admitted.logT view.logCommittedSheets
  values := values

variable (s : Shape) (keccak : KeccakShape) (c : Fin keccak.partitions.length)
  (view : Cycles.TableView admitted (committedBundle s)) (point : Fin admitted.logT → F128)
  (padding : Fin (keccakCycleWidths admitted.logT).length → F128)
  (values : KeccakLinkValues (keccakRecordBits (cornerCapacity keccak s.records c)))

/-- **The flag cells are corner `c`'s.** -/
theorem cornerLinkInputs_flagCell :
    (cornerLinkInputs s keccak c view point padding values).flagCell =
      cornerFlagCell s keccak c admitted.logT view.logCommittedSheets :=
  rfl

/-- **The aux reads are those `link_reads` computes.** -/
theorem cornerLinkInputs_reads :
    (cornerLinkInputs s keccak c view point padding values).reads =
      keccakCycleReads point padding :=
  rfl

/-- **The blocks are corner `c`'s cycle blocks.** -/
theorem cornerLinkInputs_blocks :
    (cornerLinkInputs s keccak c view point padding values).blocks =
      cornerCycleBlocks s keccak c _ admitted.logT view.logCommittedSheets :=
  rfl

/-- **The early partition's flag column is the flag bit of the committed corner table.**

How to read it. At the record vertex `x`, the record column of flag `f` equals flag `f` of the
record of rank `vertexIndex x` in corner `c`'s committed table.

Why each premise is there. `readsFlags`: the view reads the corner's flag cells from the sheets.
`admittedShape` and `hlogs` build the committed corners, as the port exit does. The placement
premise of `KeccakLinkInputs.flagColumn_eq_keccakFlagBit` holds by definition.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:38` (in `link_claims`) -/
theorem cornerLinkInputs_flagColumn_eq_keccakFlagBit (admittedShape : s.IndexCompatible)
    (hlogs : LocalLogsOf keccak s.records) (draws : KeccakEarlyDraws (keccakCycleShape admitted.logT))
    (data : (committedBundle s).Data) (readsFlags : ViewReadsFlagCells keccak c view data)
    (f : Fin 2) (x : Vertex (keccakRecordBits (cornerCapacity keccak s.records c))) :
    (keccakEarlyPartition (keccakCycleShape admitted.logT) draws
        (cornerLinkInputs s keccak c view point padding values).link).column data
        ((keccakCycleShape admitted.logT).flagPosition f) x =
      keccakFlagBit (cornerPortTable (committedCorners admittedShape hlogs
        (committedKeccakRecords (keccak := keccak)) data) c) f (vertexIndex x) :=
  (cornerLinkInputs s keccak c view point padding values).flagColumn_eq_keccakFlagBit
    admittedShape hlogs c rfl draws data readsFlags f x

end BinaryJoltQed.Piop.Reduce.Ports.Ported
