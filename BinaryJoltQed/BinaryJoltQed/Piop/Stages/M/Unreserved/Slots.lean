import BinaryJoltQed.Piop.Stages.M.Unreserved.Middle
import BinaryJoltQed.Piop.Stages.M.Unreserved.Sides
import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Facts
import BinaryJoltQed.Piop.Stages.Zicclsm.RouterSlotsCert

/-!
# `router.slots` when RV64IM reserves no M record

With no reserved M rank the M source list is empty
(`crates/binary-jolt-verifier/src/bitz/prepared.rs:469-491`), so the slot shape has no gather
(`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs:60-102`) and the verifier runs the
ordinary 17-round slot batch, not the prefix batch
(`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:90-99`), with the route tensors of
the configuration (`stream.rs:204-208`). This file builds that stage on the configured rows: the
RV64IM lane routes, the fold of the cycle routers of `M/Unreserved/Middle.lean`, and the true lane
values of the RV64IM routed witness. The batch carries the four side families of
`M/Unreserved/Sides.lean` on the configured rows, as the RV64I deferred stage carries them on
`admitted.pub`.

## Main definitions

* `M.unreservedCycleFold`: the fold of the cycle routers with no M record.
* `M.unreservedTrueValues`, `M.unreservedSlotsNative`: the true lane values and the native data.
* `M.unreservedSlotsStage`: `router.slots` in the ordinary form, with the four side families.

## Main statements

* `M.unreservedSlotsNative_facts`: the route facts hold, with no premise.
* `M.unreservedSlotsStage_cert`, `M.unreservedSlotsStage_errBound`: the stage is certified with
  error `36 / |F|`.
* `M.unreservedSlotsStage_pre_iff`, `M.unreservedSlotsStage_post_iff`: its input claims are the
  outer values and the four claims, its output claims the folds and the four claims at `x`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

namespace M

variable {O : OracleBundle} (admitted : Admitted) (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted)

/-- **The fold of router `ρ` with no M record** at the cycle point `r₁` and the slot point `x`:
the cube sum $\sum_j \mathrm{eq}(r_1, j)\,\mathrm{Source}_\rho(x, j) \prod_\ell
\mathrm{Select}_{\rho,\ell}(x, j)$ of the router's member in `router.cycles`.
`crates/binary-jolt-verifier/src/proof.rs::RouterFoldValues` (lines 176-182), read by
`router.cycles` as its input claims
(`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::input_values`, lines 122-139) -/
def unreservedCycleFold (d : O.Data) (r₁ : Fin admitted.logT → F128) (x : Fin 17 → F128)
    (ρ : LaneRouter) : F128 :=
  ∑ j, (((unreservedCycleRouters admitted native bitsOf).factors d ⟨r₁, x, fun _ => 0⟩ ρ).map
    fun f => f j).prod

/-- The product of the factors of the member of router `ρ` at cycle `j`.
No Rust counterpart: it unfolds the factors of a cycle router. -/
private theorem unreservedFactors_prod (d : O.Data) (r₁ : Fin admitted.logT → F128)
    (x : Fin 17 → F128) (ρ : LaneRouter) (j : Fin (2 ^ admitted.logT)) :
    (((unreservedCycleRouters admitted native bitsOf).factors d ⟨r₁, x, fun _ => 0⟩ ρ).map
        fun f => f j).prod =
      eq r₁ (bits j) * (rv64imSourceTable admitted.widths (fieldTable (bitsOf d)) native.pub x ρ j *
        ((rv64imCycleConfig.selectors ρ).map fun k =>
          rv64imCellTable admitted.widths (fieldTable (bitsOf d)) native.pub x k j).prod) := by
  simp only [CycleRouters.factors, unreservedCycleRouters, CycleRouterConfig.routers,
    List.map_cons, List.map_map, List.prod_cons, Function.comp_def]

/-- **The fold is the general fold** on the configured rows: the extension of
`Fold_ρ[s, h] = ∑_j eq(r₁, j) Source_ρ[s, j] Select_ρ[h, j]` read at the source slots, then the
selector slots, of `x`.
No Rust counterpart: it rewrites the fold as the general fold of the slot batch. -/
theorem unreservedCycleFold_eq_slotFoldOf (d : O.Data) (r₁ : Fin admitted.logT → F128)
    (x : Fin 17 → F128) (ρ : LaneRouter) :
    unreservedCycleFold admitted native bitsOf d r₁ x ρ = slotFoldOf ρ.sourceSlot ρ.selectSlot
      (routerFoldOf (Tables.source admitted.widths (fieldTable (bitsOf d)) native.pub)
        (Tables.select admitted.widths (fieldTable (bitsOf d)) native.pub) r₁ ρ) x := by
  refine Eq.trans ?_ (twoPartValue_sum_mul (fun i => x (ρ.sourceSlot i))
    (fun i => x (ρ.selectSlot i)) (fun j => eq r₁ (bits j))
    (Tables.source admitted.widths (fieldTable (bitsOf d)) native.pub ρ)
    (Tables.select admitted.widths (fieldTable (bitsOf d)) native.pub ρ)).symm
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [unreservedFactors_prod, mul_assoc, rv64imSelect_mle]
  rfl

/-- **The true lane values with no M record**: `A`, `B′` and `C″` at `(ρ₁, r₁)` of the routed
witness of the RV64IM routes at `ctx` on the configured rows.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223,
`lane_inputs(outer)`) -/
def unreservedTrueValues (ctx : Routes.Context) (d : O.Data) (ρ₁ : Fin 6 → F128)
    (r₁ : Fin admitted.logT → F128) : SpartanOuterValues :=
  laneTrueValues (Tables.routedWitness admitted.widths (fieldTable (bitsOf d)) native.pub
    (rv64imRouteTensors ctx)) ρ₁ r₁

/-- **The native data of `router.slots` with no M record**: the RV64IM lane routes at `ctx`, the
fold of the cycle routers and the true lane values on the configured rows.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:204-208` (the route tensors of the
configuration) -/
abbrev unreservedSlotsNative (ctx : Routes.Context) : SlotsNative O admitted.logT :=
  rv64imSlotsNative ctx (unreservedCycleFold admitted native bitsOf)
    (unreservedTrueValues admitted native bitsOf ctx)

/-- **The route facts hold with no M record**: the slot-routing identity at the true lane values,
and the multilinearity of the route weight and of the fold in the slot point.
No Rust counterpart: the routing identity and the degree facts that the soundness proof of the
slot batch reads. -/
theorem unreservedSlotsNative_facts (ctx : Routes.Context) :
    (unreservedSlotsNative admitted native bitsOf ctx).Facts where
  routing d ρ₁ r₁ c := by
    have h := slotRouting_of_routes LaneRouter.sourceSlot (rv64imRouteTensors ctx)
      (Tables.source admitted.widths (fieldTable (bitsOf d)) native.pub)
      (Tables.select admitted.widths (fieldTable (bitsOf d)) native.pub)
      routerSlotMap_injective ρ₁ r₁ c
    show slotClaim ρ₁ c (unreservedTrueValues admitted native bitsOf ctx d ρ₁ r₁) =
      ∑ k, ∑ ρ, routeSlotWeight (rv64imRouteTensors ctx) ρ₁ c (bits k) ρ *
        unreservedCycleFold admitted native bitsOf d r₁ (bits k) ρ
    refine h.trans (Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun ρ _ => ?_)
    rw [routeSlotWeight_eq_slotWeightOf, unreservedCycleFold_eq_slotFoldOf]
    rfl
  weight_mle := routeSlotWeight_mle _
  fold_mle d r₁ x ρ := by
    show mleAt x (fun k => unreservedCycleFold admitted native bitsOf d r₁ (bits k) ρ) =
      unreservedCycleFold admitted native bitsOf d r₁ x ρ
    simp only [unreservedCycleFold_eq_slotFoldOf]
    exact mleAt_slotFoldOf (routerSlotMap_injective ρ) _ x

/-- **`router.slots` with no M record**: the lane draw, then the ordinary 17-round batch, with no
gather. The batch carries the four side families on the configured rows
(`M.unreservedSidePoly`), which add no message and no check.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223) -/
def unreservedSlotsStage (ctx : Routes.Context) :
    Stage O (SlotsPrefixInput admitted.logT Unit) (SlotsOrdinaryOutput admitted.logT Unit) :=
  routerSlotsOrdinaryStage (unreservedSlotsNative admitted native bitsOf ctx)
    (fun _ d i => unreservedSidePoly native (bitsOf d) i)
    fun _ d i j => degreeOf_unreservedSidePoly_le native (bitsOf d) i j

/-- **The input claims of `router.slots` with no M record**: `az`, `bz`, `cz` are the true lane
values at `(ρ₁, r₁)` on the configured rows, and the four claims hold on the configured rows.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223) -/
theorem unreservedSlotsStage_pre_iff (ctx : Routes.Context)
    (y : SlotsPrefixInput admitted.logT Unit) (d : O.Data) :
    (unreservedSlotsStage admitted native bitsOf ctx).Pre y d ↔
      y.values = unreservedTrueValues admitted native bitsOf ctx d y.ρ₁ y.r₁ ∧
        UnreservedSlotInvariants native (bitsOf d) :=
  and_congr Iff.rfl (unreservedSidePoly_zero_iff native (bitsOf d))

/-- **The output claims of `router.slots` with no M record**: each sent fold is the fold of the
cycle routers at `(r₁, x)`, and the four claims hold at the slot point `x`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223),
`crates/binary-jolt-verifier/src/proof.rs::RouterFoldValues` (lines 176-182) -/
theorem unreservedSlotsStage_post_iff (ctx : Routes.Context)
    (y : SlotsOrdinaryOutput admitted.logT Unit) (d : O.Data) :
    (unreservedSlotsStage admitted native bitsOf ctx).Post y d ↔
      y.folds =
          RouterSlotsFolds.ofFn (unreservedCycleFold admitted native bitsOf d y.input.r₁ y.x) ∧
        UnreservedSlotsAt native y.x (bitsOf d) :=
  and_congr Iff.rfl (eval_unreservedSidePoly_iff native y.x (bitsOf d))

/-- **`router.slots` with no M record is certified**, with no premise.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223) -/
theorem unreservedSlotsStage_cert (ctx : Routes.Context) :
    (unreservedSlotsStage admitted native bitsOf ctx).Cert :=
  routerSlotsOrdinaryStage_cert _ (unreservedSlotsNative_facts admitted native bitsOf ctx) _ _

/-- **The error of `router.slots` with no M record** is `36 / |F|`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223) -/
theorem unreservedSlotsStage_errBound (ctx : Routes.Context) :
    (unreservedSlotsStage admitted native bitsOf ctx).errBound =
      (36 : ℝ≥0∞) / Fintype.card F128 :=
  routerSlotsOrdinaryStage_errBound _ _ _

end M

end BinaryJoltQed.Piop.Stages
