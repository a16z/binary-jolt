import BinaryJoltQed.Piop.Stages.M.Chain
import BinaryJoltQed.Piop.Stages.M.Outer.AuxHost

/-!
# The `Advice(r₃)` cell of `router.cycles` for RV64IM

The native batch of `router.cycles` for RV64IM sends the `Advice(r₃)` cell as a wire cell beside
the native cells: no summand reads it, and its output claim is that it is the fetched `ADVICE`
row indicator read at the native cycle point
(`crates/binary-jolt-verifier/src/claims/router_cycle.rs:72-76`). That table is the bridge's
advice selector, so the wire cell is the advice selector's extension at the native cycle point
(`M.adviceWire_eq`).

`M.AdviceCellTrue` asks for the same equality at the gather's cycle point, which the M checks
read. The output claims of `router.cycles` do not tie the two points together: the native batch
and the gather member each claim their own values at their own point. In every run both are the
point of the one hosted batch, but the stage's output claims do not record it. So
`M.AdviceCellTrue` at the wire cell is the statement that the two points agree on the advice
selector's extension, and it stays a premise.

## Main definitions

* `M.adviceWire`: the `Advice(r₃)` wire cell of the native output claims.

## Main statements

* `M.adviceWire_eq`: on true output claims of `router.cycles`, the wire cell is the advice
  selector's extension at the native cycle point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

namespace M

open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (multilinearAt)
open Integer.Bridge (BridgeView)

variable {O : Interactive.OracleBundle} (view : BridgeView O)

/-- **The `Advice(r₃)` wire cell** of the native output claims of `router.cycles` for RV64IM.
`crates/binary-jolt-verifier/src/claims/router_cycle.rs:72-76` -/
def adviceWire (z : CyclesNativeOut view) : F128 :=
  z.values (Sum.inr ())

/-- **The wire cell is the advice selector's extension at the native cycle point**: on true
output claims of `router.cycles`, the sent `Advice(r₃)` cell is `view.adviceTable` read at the
native batch's cycle point. -/
theorem adviceWire_eq {z : CyclesOut view} {d : O.Data}
    (post : (rv64imCyclesConcreteStage view).Post z d) :
    adviceWire view z.1 = multilinearAt z.1.r₃ (view.adviceTable d) := by
  rw [multilinearAt_eq_mleAt]
  exact congrFun post.1.1 (Sum.inr ())

end M

end BinaryJoltQed.Piop.Stages
