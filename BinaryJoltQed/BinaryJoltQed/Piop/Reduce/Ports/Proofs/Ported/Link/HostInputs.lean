import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.CornerLink
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.PaddingSum
import BinaryJoltQed.Piop.Composition.Full.Spine.Draws

/-!
# The Keccak early link's inputs from the host's values

`cornerLinkInputs` takes the cycle point $r_3$, the padding coefficients and the link's values
as arguments. This file reads the cycle point from the full host's values at `memory.bytecode`,
and lists where each other input must come from. It ends with the premises that remain between
the early link modules and a checked early link.

## Where each input comes from

* The cycle point $r_3$: `BytecodeDraws.cyclePoint`. Rust passes the router cycle stage's $r_3$
  to the early link inside `memory.bytecode`
  (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:101`, `keccak_port_link`).
* The padding coefficients $\beta''_u$: no host field. The link draws them itself, in its own
  parameter block, as the `padding` of each `MirrorCoefficients`
  (`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:333`, `draw_link`;
  `crates/binary-jolt-verifier/src/stages/link/pointer.rs:218`).
* `KeccakLinkValues.linkPoint` and `KeccakLinkValues.lane`: no host field. They are the router
  cycle stage's flag link draws `r_link` and `lane` for the partition's family
  (`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs:395`, `FlagLinkDraw`).
* `KeccakLinkValues.weightInputs`, `count` and `linkValue`: no host field. They are the router
  cycle stage's flag link values `weights`, `count` and `z_link`
  (`crates/binary-jolt-verifier/src/stages/router/cycles/ports/values.rs:14`, `FlagLinkValues`).
* `KeccakLinkValues.address`: no host field. The prover sends it with the early record proof
  (`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:142`,
  `KeccakPortRecordProof`).

So the spine's records give only $r_3$. The fields above that are missing belong in a record of
the router cycle stage's port links, and in the Keccak link's own draws and messages.

## What remains between these modules and a checked early link

* `logT_eq`: the shape's $\log T$ is the admitted one. The spine's admission supplies it.
* The padding coefficients and `KeccakLinkValues`: the Keccak link's draw record and the router
  cycle stage's port link record should supply them. Neither exists yet.
* `ViewReadsFlagCells`: the view reads the corner's flag cells. The host table (`TableView`,
  `SizedTable`) should supply it.
* `DeferredClaimsAreValues`: each deferred family's materialized claims carry its `values`.
  Rust never checks this. The port batch's deferred families should supply it, by proving
  that `materialize_claims` succeeds on every admitted family.
* `member`, `passed`, `holds`, `registered`, `familySize_eq`, `family` of `RoutedFamily.lean`:
  the Keccak link stage, the verifier run, the cycle reduction's soundness and the builder of
  `Cycles.Upstream` supply them, as that file says.
* The aux reads agree with Rust's on one-hot digits (`keccakCycleReads_cycle_oneHot`,
  `keccakCycleReads_mirror_oneHot`), and the padding pieces sum to the full padding read
  (`cyclePaddingPieces_weights_sum`). These need no further premise.

## Main definitions

* `hostCyclePoint`: the cycle point $r_3$ from the host's values at `memory.bytecode`.
* `hostCornerLinkInputs`: the link's inputs for a corner, with $r_3$ from the host.

## Main statements

* `hostCornerLinkInputs_reads`: the aux reads are those `link_reads` computes at the host's $r_3$.
* `hostCornerLinkInputs_padding_sum`: the padding reads of the blocks sum to the full padding
  read.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier Verifier.Transcript
open Spec.Full.Epoch1 (Shape)
open Composition.Full (committedBundle)
open BinaryJoltQed.Piop.Keccak.Link (cornerCapacity)
open Ledger.Full (KeccakShape)
open _root_.BinaryJoltQed.Piop.Composition.Full.Spine (BytecodeDraws)

variable {admitted : Admitted}

/-- **The cycle point $r_3$ from the host's values at `memory.bytecode`**, over $\log T$
coordinates.

Why `logT_eq` is there. The host's record counts the shape's $\log T$ coordinates. The link reads
the admitted $\log T$. The two are equal on an admitted shape.

`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:101` (in `keccak_port_link`) -/
def hostCyclePoint {s : Shape} (draws : BytecodeDraws s) {logT : ℕ}
    (logT_eq : s.core.logT = logT) : Fin logT → F128 :=
  fun i => draws.cyclePoint (Fin.cast logT_eq.symm i)

/-- **The Keccak early link's inputs for corner `c`, with $r_3$ from the host.**

How to read it. `draws` are the host's values at `memory.bytecode`. `padding u` is the padding
coefficient $\beta''_u$ of cycle chunk `u`. `values` holds the sent values and the record point.

Why `logT_eq` is there. The host's cycle point has the shape's $\log T$ coordinates, and the link
reads the admitted $\log T$.

`crates/binary-jolt-verifier/src/statement/keccak.rs:131` (`keccak_port_link`) -/
def hostCornerLinkInputs (s : Shape) (keccak : KeccakShape) (c : Fin keccak.partitions.length)
    (view : Cycles.TableView admitted (committedBundle s)) (draws : BytecodeDraws s)
    (logT_eq : s.core.logT = admitted.logT)
    (padding : Fin (keccakCycleWidths admitted.logT).length → F128)
    (values : KeccakLinkValues (keccakRecordBits (cornerCapacity keccak s.records c))) :
    KeccakLinkInputs view (keccakCycleShape admitted.logT) :=
  cornerLinkInputs s keccak c view (hostCyclePoint draws logT_eq) padding values

variable (s : Shape) (keccak : KeccakShape) (c : Fin keccak.partitions.length)
  (view : Cycles.TableView admitted (committedBundle s)) (draws : BytecodeDraws s)
  (logT_eq : s.core.logT = admitted.logT)
  (padding : Fin (keccakCycleWidths admitted.logT).length → F128)
  (values : KeccakLinkValues (keccakRecordBits (cornerCapacity keccak s.records c)))

/-- **The aux reads are those `link_reads` computes at the host's $r_3$.** -/
theorem hostCornerLinkInputs_reads :
    (hostCornerLinkInputs s keccak c view draws logT_eq padding values).reads =
      keccakCycleReads (hostCyclePoint draws logT_eq) padding :=
  rfl

/-- **The padding reads of the blocks sum to the full padding read.** On every layout column, the
weights of the link's padding outputs add up to the weight of $G$. -/
theorem hostCornerLinkInputs_padding_sum (column : ℕ) :
    ∑ b, ((hostCornerLinkInputs s keccak c view draws logT_eq padding values).reads.padding
        b).weights column =
      (cycleFullPaddingRead admitted.logT padding).weights column :=
  cyclePaddingPieces_weights_sum admitted.logT padding column

end BinaryJoltQed.Piop.Reduce.Ports.Ported
