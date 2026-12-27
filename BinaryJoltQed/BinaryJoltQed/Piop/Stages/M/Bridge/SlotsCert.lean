import BinaryJoltQed.Piop.Stages.Configured.SlotsCert
import BinaryJoltQed.Piop.Stages.M.Bridge.Slots

/-!
# The certificate of `router.slots` in prefix mode for RV64IM

The RV64IM instance of the prefix `router.slots` (`M/Bridge/Slots.lean`) is certified by the
generic certificate `prefixRouterSlotsStage_cert` (`Configured/SlotsCert.lean`), with the error
`36 / |F|`, under the route algebra of RV64IM (`M.Rv64imSlotsRoutes`): the slot-routing identity
at the RV64IM lane routes and the multilinearity of the fold. The route weight of the RV64IM
routes is multilinear by `routeSlotWeight_mle`.

## Main statements

* `M.Rv64imSlotsRoutes.facts`: the route algebra of RV64IM gives the facts of its native data.
* `M.rv64imPrefixRouterSlotsStage_cert`: the RV64IM stage.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {O : OracleBundle} {logT : ℕ}

/-! ## RV64IM -/

namespace M

open Integer.Bridge (CoverageOutput)

/-- **The route algebra of RV64IM** at the layout context `ctx`, the fold and the true lane
values of the committed RV64IM table: the slot-routing identity at the RV64IM lane routes and
the multilinearity of the fold. Unproved here: it is the RV64IM form of RV64I's
`slotRoutingIdentity` and `slotFoldMultilinear`, and needs the RV64IM routed witness of the
committed table. `crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::RouterShortLane`
(lines 18-29) -/
def Rv64imSlotsRoutes (ctx : Routes.Context)
    (fold : O.Data → (Fin logT → F128) → (Fin 17 → F128) → LaneRouter → F128)
    (trueValues : O.Data → (Fin 6 → F128) → (Fin logT → F128) → SpartanOuterValues) : Prop :=
  (∀ d ρ₁ r₁ c, (rv64imSlotsNative ctx fold trueValues).SumcheckClaim ρ₁ r₁ (trueValues d ρ₁ r₁)
      c d) ∧
    ∀ d r₁ x ρ, mleAt x (fun k => fold d r₁ (bits k) ρ) = fold d r₁ x ρ

/-- **The route algebra of RV64IM gives the facts of its native data**: the route weight of the
RV64IM routes is multilinear by `routeSlotWeight_mle`. -/
theorem Rv64imSlotsRoutes.facts {ctx : Routes.Context}
    {fold : O.Data → (Fin logT → F128) → (Fin 17 → F128) → LaneRouter → F128}
    {trueValues : O.Data → (Fin 6 → F128) → (Fin logT → F128) → SpartanOuterValues}
    (h : Rv64imSlotsRoutes ctx fold trueValues) : (rv64imSlotsNative ctx fold trueValues).Facts :=
  ⟨h.1, routeSlotWeight_mle _, h.2⟩

variable {logRecords sourceCount endpointCount : ℕ}

/-- **The RV64IM `router.slots` in prefix mode is certified**, with the error `36 / |F|`, under
the route algebra of RV64IM (`Rv64imSlotsRoutes`). Its exit is `c_native` alone, and a true
output claim is the pending cycle claim `ρ = ∑_j α G_j(r_bit)` (`rv64imSlotsGathers_post_iff`).
-/
theorem rv64imPrefixRouterSlotsStage_cert (ctx : Routes.Context)
    (fold : O.Data → (Fin logT → F128) → (Fin 17 → F128) → LaneRouter → F128)
    (trueValues : O.Data → (Fin 6 → F128) → (Fin logT → F128) → SpartanOuterValues)
    (routes : Rv64imSlotsRoutes ctx fold trueValues)
    (gather : CoverageOutput logRecords sourceCount endpointCount → Fin sourceCount → O.Data →
      MvPolynomial (Fin 6) F128)
    (gather_le : ∀ g j d i, (gather g j d).degreeOf i ≤ 2) :
    (prefixRouterSlotsStage (rv64imSlotsNative ctx fold trueValues)
      (rv64imSlotsGathers gather gather_le)).Cert :=
  prefixRouterSlotsStage_cert _ routes.facts _

end M

end BinaryJoltQed.Piop.Stages
