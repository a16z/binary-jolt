import BinaryJoltQed.Piop.Composition.Full.KeccakLink.CornerLink
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.PaddingSum
import BinaryJoltQed.Piop.Composition.Full.Spine.Draws

/-!
# The Keccak early link's inputs from the host's values

`cornerLinkInputs` takes the cycle point $r_3$, the padding coefficients and the link's values
as arguments. This file reads the cycle point from the full host's values at `memory.bytecode`,
and lists where each other input comes from. It ends with the premises that remain between the
early link modules and a checked early link.

## Where each input comes from

* The cycle point $r_3$: `BytecodeDraws.cyclePoint`. Rust passes the router cycle stage's $r_3$
  to the early link inside `memory.bytecode`
  (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:101`, `keccak_port_link`).
* The padding coefficients $\beta''_u$: the `padding` of each chunk's `MirrorCoefficients` in the
  partition's link draw `Spine.KeccakLinkDraw`, which the link draws in its own parameter block
  (`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:333`, `draw_link`;
  `crates/binary-jolt-verifier/src/stages/link/pointer.rs:214`, `MirrorCoefficients`).
  `Spine.KeccakReduceEnd.hostPadding` reads them.
* `KeccakLinkValues.linkPoint`, `lane`, `weightInputs`, `count` and `linkValue`: the fields of
  the partition's `Spine.KeccakFlagLink`, the router cycle stage's flag link draws `r_link` and
  `lane` and its values `weights`, `count` and `z_link`
  (`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs:395`, `FlagLinkDraw`;
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports/values.rs:14`, `FlagLinkValues`).
* `KeccakLinkValues.address`: `Spine.KeccakPartitionLink.address`, which the prover sends with the
  early record proof
  (`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:142`,
  `KeccakPortRecordProof`).

`Spine.KeccakReduceEnd.hostLinkValues` assembles `KeccakLinkValues` from these records, and
`Spine.KeccakReduceEnd.hostEarlyEndpoint` builds the partition's early endpoint.

## What remains between these modules and a checked early link

* `logT_eq` of `hostCornerLinkInputs`: a full shape has no admitted statement, so nothing
  supplies an equation between its $\log T$ and an admitted one. `hostLinkInputs` reads the table
  at the shape's own $\log T$ (`Cycles.SizedTable s.core.logT`), as the full host's table is, and
  needs no such premise.
* `ViewReadsFlagCells`: the view reads the corner's flag cells. The host table
  (`Cycles.SizedTable`) should supply it.
* The deferred families' claims need no premise. The model keeps each family's `values`, as
  production does (`DeferredFamily`, `orderedFamilyClaims_values`).
* `member`, `passed`, `holds`, `registered`, `familySize_eq`, `family_eq` of `RoutedFamily.lean`:
  the Keccak link stage, the verifier run, the cycle reduction's soundness and the builder of
  `Cycles.Upstream` supply them, as that file says.
* The padding pieces sum to the full padding read (`cyclePaddingPieces_weights_sum`), with no
  further premise.
* The aux reads give Rust's values on a one-hot vector over one chunk's layout columns
  (`keccakCycleReads_cycle_oneHot`, `keccakCycleReads_mirror_oneHot`). No theorem yet gives the
  early partition's cycle or mirrored column at a record vertex from these: that column reads the
  committed cells through the block weights and the block tiling (`cornerCycleBlocks`), and the
  tiling argument exists only for the padding weights (`PaddingSum.lean`). The open step is a
  lemma that evaluates the column of `cornerLinkInputs` at a vertex whose committed indicators are
  one-hot.

## Main definitions

* `hostCyclePoint`: the cycle point $r_3$ from the host's values at `memory.bytecode`.
* `hostLinkInputs`: the link's inputs for a corner, over the table at the shape's $\log T$, with
  $r_3$ from the host.
* `hostCornerLinkInputs`: the same over a table indexed by an exponent equal to the shape's.

## Main statements

* `hostCornerLinkInputs_rfl`: at equal exponents the two forms agree.
* `hostLinkInputs_reads`: the aux reads are those `link_reads` computes at the host's $r_3$.
* `hostLinkInputs_padding_sum`: the padding reads of the blocks sum to the full padding read.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier Verifier.Transcript
open Spec.Full.Epoch1 (Shape)
open Composition.Full (committedBundle)
open BinaryJoltQed.Piop.Keccak.Link (cornerCapacity)
open Ledger.Full (KeccakShape)
open _root_.BinaryJoltQed.Piop.Composition.Full.Spine (BytecodeDraws)

/-- **The cycle point $r_3$ from the host's values at `memory.bytecode`**, over the coordinates
of a table whose exponent `logT` equals the shape's. `hostLinkInputs` reads it at the shape's own
$\log T$, where `logT_eq` is `rfl`.

`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:101` (in `keccak_port_link`) -/
def hostCyclePoint {s : Shape} (draws : BytecodeDraws s) {logT : ℕ}
    (logT_eq : s.core.logT = logT) : Fin logT → F128 :=
  fun i => draws.cyclePoint (Fin.cast logT_eq.symm i)

/-- **The Keccak early link's inputs for corner `c`, with $r_3$ from the host.**

How to read it. `view` is the committed table at the shape's $\log T$, as the full host's table
is. `draws` are the host's values at `memory.bytecode`. `padding u` is the padding coefficient
$\beta''_u$ of cycle chunk `u`. `values` holds the sent values and the record point.

`crates/binary-jolt-verifier/src/statement/keccak.rs:131` (`keccak_port_link`) -/
def hostLinkInputs (s : Shape) (keccak : KeccakShape) (c : Fin keccak.partitions.length)
    (view : Cycles.SizedTable s.core.logT (committedBundle s)) (draws : BytecodeDraws s)
    (padding : Fin (keccakCycleWidths s.core.logT).length → F128)
    (values : KeccakLinkValues (keccakRecordBits (cornerCapacity keccak s.records c))) :
    KeccakLinkInputs view (keccakCycleShape s.core.logT) :=
  cornerLinkInputs s keccak c view draws.cyclePoint padding values

/-- **`hostLinkInputs` over a table indexed by an exponent equal to the shape's**, such as an
admitted statement's $\log T$. `logT_eq` says the two exponents agree. At `logT_eq := rfl` it is
`hostLinkInputs` (`hostCornerLinkInputs_rfl`).

`crates/binary-jolt-verifier/src/statement/keccak.rs:131` (`keccak_port_link`) -/
def hostCornerLinkInputs (s : Shape) (keccak : KeccakShape) (c : Fin keccak.partitions.length)
    {logT : ℕ} (view : Cycles.SizedTable logT (committedBundle s)) (draws : BytecodeDraws s)
    (logT_eq : s.core.logT = logT) (padding : Fin (keccakCycleWidths logT).length → F128)
    (values : KeccakLinkValues (keccakRecordBits (cornerCapacity keccak s.records c))) :
    KeccakLinkInputs view (keccakCycleShape logT) :=
  cornerLinkInputs s keccak c view (hostCyclePoint draws logT_eq) padding values

variable (s : Shape) (keccak : KeccakShape) (c : Fin keccak.partitions.length)
  (view : Cycles.SizedTable s.core.logT (committedBundle s)) (draws : BytecodeDraws s)
  (padding : Fin (keccakCycleWidths s.core.logT).length → F128)
  (values : KeccakLinkValues (keccakRecordBits (cornerCapacity keccak s.records c)))

/-- **At equal exponents the two forms agree.** -/
theorem hostCornerLinkInputs_rfl :
    hostCornerLinkInputs s keccak c view draws rfl padding values =
      hostLinkInputs s keccak c view draws padding values :=
  rfl

/-- **The aux reads are those `link_reads` computes at the host's $r_3$.** -/
theorem hostLinkInputs_reads :
    (hostLinkInputs s keccak c view draws padding values).reads =
      keccakCycleReads draws.cyclePoint padding :=
  rfl

/-- **The padding reads of the blocks sum to the full padding read.** On every layout column, the
weights of the link's padding outputs add up to the weight of $G$. -/
theorem hostLinkInputs_padding_sum (column : ℕ) :
    ∑ b, ((hostLinkInputs s keccak c view draws padding values).reads.padding b).weights column =
      (cycleFullPaddingRead s.core.logT padding).weights column :=
  cyclePaddingPieces_weights_sum s.core.logT padding column

end BinaryJoltQed.Piop.Reduce.Ports.Ported
