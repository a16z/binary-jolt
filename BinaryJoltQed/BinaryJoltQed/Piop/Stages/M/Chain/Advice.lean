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
selector's extension, and it stays a premise. Rust checks that the gather's point is the native
branch's point (`crates/binary-jolt-verifier/src/verifier/lanes.rs:680-687`); with that check as
the premise `M.CyclePointsAgree`, the wire cell satisfies `M.AdviceCellTrue`
(`M.adviceCellTrue_of_pointsAgree`).

## Main definitions

* `M.adviceWire`: the `Advice(r₃)` wire cell of the native output claims.
* `M.CyclePointsAgree`: the native and gather cycle points of `router.cycles` agree.

## Main statements

* `M.adviceWire_eq`: on true output claims of `router.cycles`, the wire cell is the advice
  selector's extension at the native cycle point.
* `M.adviceCellTrue_of_pointsAgree`: when the two points agree, the wire cell satisfies
  `M.AdviceCellTrue`.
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

/-- **The native and gather cycle points of `router.cycles` agree**: on its output claims, the
cycle point of the native batch is the cycle point of the gather member. This is unproved here:
the output claims of `router.cycles` in this model do not record it. Rust gives it by a check
after the batch: it rejects a proof whose gather endpoint point is not the native branch's point
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:680-687`, `cycle_batch`). -/
def CyclePointsAgree : Prop :=
  ∀ z d, (rv64imCyclesConcreteStage view).Post z d → z.1.r₃ = z.2.r₃

/-- **The `Advice(r₃)` cell is the advice selector when the cycle points agree**: with
`CyclePointsAgree`, the wire cell `adviceWire` satisfies `AdviceCellTrue`. -/
theorem adviceCellTrue_of_pointsAgree (same : CyclePointsAgree view) :
    AdviceCellTrue view (adviceWire view) := fun z d post =>
  (adviceWire_eq view post).trans (congrArg (multilinearAt · (view.adviceTable d)) (same z d post))

end M

end BinaryJoltQed.Piop.Stages
