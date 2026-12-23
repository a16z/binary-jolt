import BinaryJoltQed.Piop.Composition.Full.Spine.Gated
import BinaryJoltQed.Piop.Integer.Records.Defs.Bridge
import BinaryJoltQed.Piop.Keccak.Link.Ram

/-!
# What the shared exponent and Keccak ticks leave for later stages

Before `spartan.outer`, the integer front runs its exponent forest. When Keccak is on and the
plan has shared ticks, Rust runs the forest and the Keccak GKR as one chain of ticks. This file
gives the type of what that run leaves for later stages.

The run ends each stream at a point with claimed values: the forest at its leaf, the Keccak GKR
at its last layer. The front then binds the leaves to native endpoints. The Keccak tail and the
routing finish give the Keccak RAM endpoints.

How to read the dimensions: the points are lists, as in Rust. The full shape does not yet give
the forest's leaf sources or the Keccak partition shape, so the lengths are not in the types.

## Main definitions

* `StreamEnd`: a point and the values claimed there.
* `JointTickOutput`: the two stream ends, the native endpoints and the Keccak RAM endpoints.
* `jointTickLive`: Xkeccak or Xbigint is on.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Spec.Full.Epoch1 (Shape)
open Schedule (Addon)
open Verifier.Transcript (F128)

/-- **The end of one stream of ticks**: the point that the last tick draws, and the values
claimed at that point.
`crates/binary-jolt-verifier/src/bitz/front.rs:477` (`verify_chains`) -/
structure StreamEnd : Type where
  /-- The point of the last tick, least significant coordinate first. -/
  point : List F128
  /-- The values claimed at the point. -/
  values : List F128

/-- **What the exponent forest and the Keccak GKR leave before `spartan.outer`.**

* `exponent`: the forest's leaf point and claim, when the front has a forest.
* `keccak`: the Keccak GKR's last layer point and claim, when Keccak runs.
* `native`: the front's native endpoints, bound from the leaves and normalized.
* `keccakRam`: the Keccak RAM endpoints of the routing finish.

How to read the run: with shared ticks, one chain returns both stream ends. Without shared
ticks, each stream ends on its own, and the same fields hold its end.
`crates/binary-jolt-verifier/src/bitz/front.rs:477` (`verify_chains`, the two ends),
`crates/binary-jolt-verifier/src/bitz/front.rs:467` (`normalize_endpoints`),
`crates/binary-jolt-verifier/src/bitz/front.rs:560` (`set_native`, the routed claims) -/
structure JointTickOutput : Type where
  /-- The forest's leaf point and claim. -/
  exponent : Option StreamEnd
  /-- The Keccak GKR's last layer point and claim. -/
  keccak : Option StreamEnd
  /-- The front's native endpoints. -/
  native : List Integer.Records.NativeEndpoint
  /-- The Keccak RAM endpoints of the routing finish. -/
  keccakRam : List Keccak.Link.Endpoint

/-- **Whether the joint tick output is exposed**: Xkeccak or Xbigint is on. The M front alone
stays inside the host's own stages.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:106` (`has_shared_ticks`),
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`xbigint`) -/
def jointTickLive (s : Shape) : Bool :=
  Addon.xkeccak.enabled s.configuration || Addon.xbigint.enabled s.configuration

end BinaryJoltQed.Piop.Composition.Full.Spine
