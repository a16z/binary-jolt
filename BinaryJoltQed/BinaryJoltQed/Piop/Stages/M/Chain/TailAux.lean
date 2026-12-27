import BinaryJoltQed.Piop.Stages.M.Chain.Hosted
import BinaryJoltQed.Piop.Stages.M.Outer.AuxOpening

/-!
# The auxiliary claim that the reserved RV64IM middle passes to the tail

The last hosted step of the reserved RV64IM verifier is the draw of the auxiliary coefficients,
whose hosted group is the auxiliary member of `spartan.outer`. Registration does not test the
member's output: Rust turns its point and partials into the pending claim of the auxiliary
opening, which reads the committed payload
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:431-440`). So the
auxiliary member's output claim is among the claims the middle leaves
(`Rv64imContext.hostedTailClaims`), and the tail's auxiliary field must be that claim.

This file reads the member's output from the hosted stage's output as the input claim of the
auxiliary opening (`Rv64imContext.hostedAuxClaim`) and proves that the member's output claim is
the opening's input claim (`Rv64imContext.auxPost_iff_auxOpeningHolds`). It is the auxiliary
part of the map from the middle's output to the tail's input and of both directions of the seam
(`Rv64imContext.MiddleReadiesTail`, `Rv64imContext.TailChecksMiddle`).

## Main definitions

* `Rv64imContext.hostedAuxClaim`: the auxiliary member's output in the hosted stage's output.

## Main statements

* `Rv64imContext.hostedSteps_auxStepIndex`: the last hosted step is the auxiliary draw.
* `Rv64imContext.auxPost_iff_auxOpeningHolds`: the auxiliary member's output claim is the input
  claim of the auxiliary opening, for an opening that reads the committed payload.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer.Bridge (BridgeView)

/-- The output claim of a hosted group, moved along an equality of draw steps. -/
theorem DrawStep.post_cast {O : OracleBundle} {X : Type} {s t : DrawStep O X} (h : s = t)
    (o : s.Out) (d : O.Data) :
    s.group.Post o d ↔ t.group.Post (cast (congrArg DrawStep.Out h) o) d := by
  subst h
  exact Iff.rfl

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The last hosted step is the auxiliary draw** on the front's auxiliary claims and the
committed payload. -/
theorem hostedSteps_auxStepIndex :
    ctx.hostedSteps ctx.auxStepIndex = auxStep ctx.front.levels ctx.frontAuxClaims Prod.snd := by
  simp only [hostedSteps, outerSteps, auxStepIndex, List.length_append, List.length_flatMap,
    List.length_cons, List.length_nil, zero_add, add_tsub_cancel_right, List.get_eq_getElem,
    Std.le_refl, List.getElem_append_right, tsub_self, List.getElem_cons_zero]

variable (view : BridgeView ctx.front.extended)

/-- **The auxiliary member's output** in the hosted stage's output: the output of the last hosted
group, read as the point and partials that the auxiliary opening checks. -/
def hostedAuxClaim (y : M.HostedOuterOutput view ctx.hostedSteps) :
    AuxOpeningClaim ctx.front.levels :=
  cast (congrArg DrawStep.Out ctx.hostedSteps_auxStepIndex) (y.2.2.get ctx.auxStepIndex)

/-- **The auxiliary member's output claim is the opening's input claim**: for an opening `aux`
that reads the committed payload, the output claim of the last hosted group holds exactly when
the partials of `hostedAuxClaim y` are the honest ones at its point. -/
theorem auxPost_iff_auxOpeningHolds (aux : AuxClaimOracle ctx.front.levels ctx.front.extended)
    (reads : ∀ e, aux.f e = e.2) (y : M.HostedOuterOutput view ctx.hostedSteps)
    (e : ctx.front.extended.Data) :
    (ctx.hostedSteps ctx.auxStepIndex).group.Post (y.2.2.get ctx.auxStepIndex) e ↔
      AuxOpeningHolds ctx.front.levels aux (ctx.hostedAuxClaim view y) e := by
  refine (DrawStep.post_cast ctx.hostedSteps_auxStepIndex _ e).trans ?_
  unfold AuxOpeningHolds
  rw [reads]
  exact Iff.rfl

end Rv64imContext

end BinaryJoltQed.Piop.Stages
