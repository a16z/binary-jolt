import BinaryJoltQed.Piop.Stages.M.Unreserved.Tail

/-!
# Pieces of the seam from `router.cycles` to the tail when RV64IM reserves no M record

The seam `M.UnreservedCyclesFeedTail` (`ChainCert.lean`) says that the output claims of
`router.cycles` with no M record are the claims before the tail (`M.UnreservedTailHolds`). This
file proves the piece of it that has no counterpart on plain RV64I: the `Advice` term of the
configured `memory.bytecode`, whose claim is zero, holds exactly when the `ADVICE` side output
claim of `router.cycles` holds, that is, when the extension of the `ADVICE` lane vanishes at the
cycle point `r₃`. With no M record `router.cycles` sends no `Advice(r₃)` cell
(`crates/binary-jolt-verifier/src/proof/router_cycle.rs:107-110`), so the side family
`M.unreservedAdviceSide` charges the claim to `router.cycles`, where `r₃` is drawn.

## Main statements

* `M.adviceVanishes_iff_eval`: the true `Advice` term is the extension of the `ADVICE` lane at
  `r₃`.
* `M.unreservedAdviceTerm_iff`: the `Advice` term of the tail holds iff the side output claim
  holds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration adviceRowTable)
open MvPolynomial (MLE')
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace M

variable {admitted : Admitted} (native : NativeConfiguration admitted)

/-- **The true `Advice` term is the extension of the `ADVICE` lane at `r₃`**:
`∑_k [row k is ADVICE] R_router[k] = ∑_j eq(r₃, j) ∑_k [row k is ADVICE] Ra_bc[k, j]`, since the
router weight is `eq(r₃, ·)` and the row and cycle sums swap. So `AdviceVanishes`, which
`memory.bytecode` tests against the claim zero, is the side output claim of `router.cycles`. -/
theorem adviceVanishes_iff_eval (b : BytecodeInput admitted) (w : BitTable admitted) :
    AdviceVanishes native b w ↔
      MvPolynomial.eval b.r₃ (MLE' (unreservedAdviceCycle admitted native w)) = 0 := by
  have e : ∑ k, adviceRowTable native k * bytecodeReadTable b w .router k =
      MvPolynomial.eval b.r₃ (MLE' (unreservedAdviceCycle admitted native w)) := by
    rw [show MLE' (unreservedAdviceCycle admitted native w) =
        MvPolynomial.MLE (onePart (unreservedAdviceCycle admitted native w)) from rfl,
      eval_MLE_onePart]
    refine (sum_mul_weighted b.r₃ (adviceRowTable native)
      (fun k j => Tables.bcRa admitted.widths (fieldTable w) k j)).trans ?_
    exact congrArg (mleAt b.r₃) (funext fun _ => Finset.sum_congr rfl fun _ _ => mul_comm _ _)
  unfold AdviceVanishes
  rw [e]

variable {O : OracleBundle} {view : TableView admitted O} {shape : CycleBatchShape admitted}

/-- **The `Advice` term of the tail holds iff the `ADVICE` side output claim of `router.cycles`
holds**, at the input of `memory.bytecode` that the tail builds from `x` and any outputs `y`, `z`
of the memory stages: the claim is zero, and the true value is the extension of the `ADVICE` lane
at `r₃` (`M.adviceVanishes_iff_eval`).
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs:92-97` -/
theorem unreservedAdviceTerm_iff (x : TailInput view shape) (y : ReadStageOutput admitted)
    (z : ValueOutput admitted) (w : BitTable admitted) :
    configuredClaimedValue native (unreservedBytecodeInputOf x y z) (.inr ()) =
        configuredTrueValue native (rv64imAdvice native) (unreservedBytecodeInputOf x y z) w
          (.inr ()) ↔
      MvPolynomial.eval x.r₃ (MLE' (unreservedAdviceCycle admitted native w)) = 0 :=
  eq_comm.trans (adviceVanishes_iff_eval native (bytecodeInputOf x y z) w)

end M

end BinaryJoltQed.Piop.Stages
