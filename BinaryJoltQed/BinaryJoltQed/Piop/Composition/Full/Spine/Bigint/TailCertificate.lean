import BinaryJoltQed.Piop.Composition.Full.Interface.Pricing
import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.Contents

/-!
# The certificate of the Xbigint front's tail

The front's head carries the integer equations on the committed bits to a true bit query
(`bitzFrontHead_checked`): if the equations fail, the head returns a bit query whose claims are
the committed bits' values only after a bad draw. The tail then commits the auxiliary payload and
runs the exponent forest (`crates/binary-jolt-verifier/src/bitz/front.rs:389` to `:404`), which
tests those claims against the committed bits.

## What stays unproved

The tail is an exchange that the slots take as a parameter (`BigintParts.tail`): its spec is
`FrontTail.spec`, but its script is not the library's. The library certifies the lone exponent
argument on its own bundle (`Integer.exponentFront_round_by_round_sound`), not the tail on the
host's bundle, and has no certificate of the forest in shared ticks with the Keccak GKR. So the
tail's certificate is the one named premise `BigintParts.TailChecked`.

## Main definitions

* `BigintParts.TailChecked`: the tail carries a true bit query to `post`, at the error of its
  ledger rows.

## Main results

* `BigintParts.front_checked`: the front carries the integer equations to `post`, at the head's
  error and then the tail's ledger error.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts

open Interactive Interaction
open Spec.Full.Epoch1 (Shape)
open Router.Slots (Checked)
open Integer (IntegerEquationsHold bitQueryLanguage bitzFrontProtocolSpec bitzFrontRoundError)

variable {H : HostObjects} (C : BigintParts H)

/-- **The tail's certificate.** This is unproved. Where the shape has an Xbigint front, the tail
at a bit query `q` accepts with a result that meets `post` only after a bad draw unless `q` is
true on the committed bits: its claims are the committed bits' values at its points. The error
is the one the ledger charges the tail's rows (`BigintParts.tailEvents`).

`post` is what the front's result establishes for the stages after it: the normalized endpoints
that the registration reads.
`crates/binary-jolt-verifier/src/bitz/front.rs:389` (`auxiliary::commit_stream`),
`crates/binary-jolt-verifier/src/bitz/front.rs:397` (`verify_exponent`) -/
def TailChecked (post : (s : Shape) → C.Fronted s × H.Transcript s → (H.Bundle s).Data → Prop) :
    Prop :=
  ∀ s, frontRuns s = true → ∀ (i : H.Instance s) (q : Integer.BitQuery (C.system s))
    (t : H.Transcript s) (v : H.Draws s .beforeOuter) (r : H.Route s) (d : (H.Bundle s).Data),
    letI := C.tailUniform s
    Checked ((C.tail s i q t v).protocol r) d ((q, C.bits s d) ∈ bitQueryLanguage (C.system s))
      (post s) (ledgerError (C.tailEvents s) (C.tailSpec s))

/-- **The front is certified, given its tail's certificate.** Where the shape has an Xbigint
front, if the integer equations fail on the committed bits, the front accepts with a result
that meets `post` only after a bad draw: the head's (`bitzFrontHead_checked`), then the tail's
(`TailChecked`). `large` asks that a fixed prime is at least $2^D$, as the head's soundness does.
`crates/binary-jolt-verifier/src/bitz/front.rs:372` (`verify_arithmetic_stream`) -/
theorem front_checked {post : (s : Shape) → C.Fronted s × H.Transcript s → (H.Bundle s).Data →
      Prop} (tail : C.TailChecked post) {s : Shape} (runs : frontRuns s = true)
    (large : ∀ prime hPrime hLarge hFits, C.source s = .fixed prime hPrime hLarge hFits →
      2 ^ (C.system s).logBound ≤ prime)
    (i : H.Instance s) (t : H.Transcript s) (v : H.Draws s .beforeOuter) (r : H.Route s)
    (d : (H.Bundle s).Data) :
    letI := C.frontUniform s
    Checked ((C.front s i t v).protocol r) d (IntegerEquationsHold (C.system s) (C.bits s d))
      (post s)
      (combineDraw (m := fun _ => ENNReal) oracleRoles (bitzFrontProtocolSpec (C.source s)
        (C.system s)) (fun _ => C.tailSpec s) (bitzFrontRoundError (C.source s) (C.system s))
        fun _ => ledgerError (C.tailEvents s) (C.tailSpec s)) :=
  @bitzFrontExchange_checked (H.Bundle s) _ _ (C.system s) (C.bits s) (C.source s) (C.tailSpec s)
    (C.tailUniform s) (fun q => C.tail s i q (C.afterHead s t q) v) large r d _ _
    fun q d' => tail s runs i q (C.afterHead s t q) v r d'

end BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts
