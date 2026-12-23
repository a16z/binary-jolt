import BinaryJoltQed.Piop.Keccak.Chains.Proofs.Stream
import BinaryJoltQed.Piop.Keccak.Concrete.ProductSampler
import BinaryJoltQed.Piop.Keccak.Concrete.Rmfe
import BinaryJoltQed.Piop.Keccak.Link.Routing

/-!
# The full configuration's Keccak stream

The full configuration runs the Keccak GKR chain as a stream of layer sum-checks. This file
fixes that stream: the Keccak layers at the routed shape, with Rust's parameters. The chain's
error bound is in `Piop/Ledger/Proofs/Full/KeccakChain.lean`.

## Main definitions

* `fullKeccakStream`: the Keccak GKR layers at shape `gkrShape keccak`, with `ghashParams`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Ledger.Full

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Chains (LayerStream)
open BinaryJoltQed.Piop.Keccak (keccakTables keccakStream)
open BinaryJoltQed.Piop.Keccak.Concrete (ghashParams packing_correct)
open BinaryJoltQed.Piop.Keccak.Link (gkrShape)

/-- **The full configuration's Keccak stream**: the Keccak GKR layers at shape `gkrShape keccak`,
with Rust's parameters `ghashParams`. The full configuration runs this stream in its chain.
Each layer draws its product point uniformly outside the subfield (`uniformProductPoint`).
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:153` (`Routing::work_shape`) -/
def fullKeccakStream (keccak : KeccakShape) :
    LayerStream (keccakTables (gkrShape keccak) F128)
      (BinaryJoltQed.Piop.Keccak.LayerState (gkrShape keccak) F128) :=
  keccakStream ghashParams packing_correct

end BinaryJoltQed.Piop.Ledger.Full
