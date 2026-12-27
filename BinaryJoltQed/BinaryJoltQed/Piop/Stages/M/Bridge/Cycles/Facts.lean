import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Link
import BinaryJoltQed.Piop.Stages.Router.ToCycles
import BinaryJoltQed.Piop.Stages.Zicclsm.RouteAlgebra

/-!
# The route algebra of the RV64IM prefix `router.slots`

The certificate of M registration, prefix `router.slots` and `router.cycles`
(`M.registerThenCycles_cert`) takes the facts of the prefix's native data as a premise: the
slot-routing identity (the paper's `eq:piop-2a`) at the true lane values, and the
multilinearity of the route weight and of the fold in the slot point. This file proves them for
the RV64IM data of a bridge view, so the composed certificate holds with no premise
(`M.registerThenCycles_routed_cert`).

The fold of the prefix is the cube sum of the RV64IM cycle router's member
(`M.bridgeCycleFold`). It is the general fold `slotFoldOf` of the route algebra of
`Zicclsm/RouteAlgebra.lean` at the RV64I slot geometry (`LaneRouter.sourceSlot`,
`LaneRouter.selectSlot`), with the RV64I sources and selectors on the configured RV64IM public
rows (`M.bridgeCycleFold_eq_slotFoldOf`). This is the RV64IM form of the RV64I `slotFold_eq_sum`:
the selector table read at the selector slots is the product of the selector cells that the
member lists (`M.rv64imSelect_mle`). The route weight of any route tensor is the general route
weight `slotWeightOf` (`routeSlotWeight_eq_slotWeightOf`), so the general identity
`slotRouting_of_routes` gives the RV64IM one.

The true lane values are those of the routed witness of the RV64IM lane route tensor
(`M.bridgeTrueValues`): the routing identity holds at these values and at no others, since the
claim `c_A az + c_B bz + cz + θ⁴ eq(ρ₁, 1)` changes with `cz` and the cube sum does not.
Rust reduces this claim to the five router folds
(`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::RouterShortLane`, lines 18-29)
over the lane route tensors of the layout
(`crates/binary-jolt-verifier/src/preprocessing.rs::route_tensors`, lines 371-378).

## Main definitions

* `M.bridgeSource`, `M.bridgeSelect`: the RV64I sources and selectors on the RV64IM rows.
* `M.bridgeLaneWitness`, `M.bridgeTrueValues`: the RV64IM routed witness and its lane values.

## Main statements

* `routeSlotWeight_eq_slotWeightOf`: the route weight of a route tensor is the general one.
* `M.rv64imSelect_mle`: a selector table at the selector slots is the product of its cells.
* `M.bridgeCycleFold_eq_slotFoldOf`: the cycle routers' fold is the general fold.
* `M.bridgeSlotsNative_facts`: the facts of the RV64IM native data.
* `M.registerThenCycles_routed_cert`: the composed certificate with no premise.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter RouteTensor)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- **The route weight of a route tensor is the general route weight** of the RV64I slot
geometry, with the coefficients `Route_ρ[c, s, h] w(c)`. -/
theorem routeSlotWeight_eq_slotWeightOf (R : RouteTensor) (ρ₁ : Fin 6 → F128) (c : Fin 2 → F128)
    (x : Fin 17 → F128) (ρ : LaneRouter) :
    routeSlotWeight R ρ₁ c x ρ =
      slotWeightOf ρ.sourceSlot ρ.selectSlot (routeCoeffOf R ρ₁ c ρ) x :=
  (slotWeightOf_eq_sum (routerSlotMap_injective ρ) _ x).symm

namespace M

open Integer.Bridge (BridgeView)

/-- A two-part table that is a cycle sum of a product of a low table and a high table reads at
`(u, v)` as the cycle sum of the product of their readings. -/
private theorem twoPartValue_cycleSum_mul {m n T : ℕ} (u : Fin m → F128) (v : Fin n → F128)
    (E : Fin T → F128) (S : Fin (2 ^ m) → Fin T → F128) (G : Fin (2 ^ n) → Fin T → F128) :
    twoPartValue u v (fun s h => ∑ j, E j * (S s j * G h j)) =
      ∑ j, E j * mleAt u (fun s => S s j) * mleAt v (fun h => G h j) := by
  have expand (j : Fin T) : E j * mleAt u (fun s => S s j) * mleAt v (fun h => G h j) =
      ∑ s, ∑ h, eq u (bits s) * eq v (bits h) * (E j * (S s j * G h j)) := by
    simp only [mleAt]
    rw [mul_assoc (E j), Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun _ _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp only [expand, twoPartValue, Finset.mul_sum]
  exact (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans Finset.sum_comm

section Select

variable {t : ℕ} (widths : Layout.ChunkWidths) (bits : Fin (2 ^ t) → Fin 256 → F128)
  (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths))
  (x : Fin 17 → F128) (j : Fin (2 ^ t))

/-- **The selector table of router `ρ` at its selector slots is the product of its selector
cells**: `Select_ρ(x_sel, j)` is the product of the RV64IM cell tables that the member of `ρ` in
`router.cycles` lists, each read at its slice of `x`.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleVariant`
(`derive_opening_points`, lines 263-295) -/
theorem rv64imSelect_mle (ρ : LaneRouter) :
    mleAt (fun i => x (ρ.selectSlot i)) (fun h => Tables.select widths bits pub ρ h j) =
      ((rv64imCycleConfig.selectors ρ).map fun k =>
        rv64imCellTable widths bits pub x k j).prod := by
  cases ρ with
  | variant =>
    rw [variant_selectSlot x]
    exact (mul_one _).symm
  | shift =>
    rw [shift_selectSlot x]
    refine (mleAt_append_mul₃ _ _ _ (fun a => Tables.posTable bits 0 a j)
      (fun a => Tables.posTable bits 1 a j)
      (fun a => Tables.shiftKind widths bits pub a j)).trans ?_
    show _ = _ * (_ * (_ * 1))
    rw [mul_one, ← mul_assoc]
    rfl
  | memory =>
    rw [memory_selectSlot x]
    refine (mleAt_append_mul _ _ (fun a => Tables.posTable bits 0 a j)
      (fun a => Tables.accessKind widths bits pub a j)).trans ?_
    show _ = _ * (_ * 1)
    rw [mul_one]
    rfl
  | compare =>
    rw [compare_selectSlot x]
    refine (mleAt_append_mul₃ _ _ _ (fun a => Tables.posTable bits 0 a j)
      (fun a => Tables.posTable bits 1 a j)
      (fun a => Tables.keyKind widths bits pub a j)).trans ?_
    show _ = _ * (_ * (_ * 1))
    rw [mul_one, ← mul_assoc]
    rfl
  | branch =>
    show mleAt _ (fun _ => Tables.branch widths bits pub j * Tables.sbTable bits j) = _ * (_ * 1)
    rw [mleAt_const, mul_one]
    rfl

end Select

variable {O : OracleBundle} (view : BridgeView O)

/-- **The RV64I sources on the RV64IM rows**: `Source_ρ[s, j]` of the bridge's trace on the
configured public rows, the sources that the cycle routers read at the source slots. -/
abbrev bridgeSource (d : O.Data) :
    (ρ : LaneRouter) → Fin (2 ^ ρ.sourceBits) → Fin (2 ^ view.logT) → F128 :=
  Tables.source view.admitted.widths (fieldTable (view.trace d)) view.bytecode.pub

/-- **The RV64I selectors on the RV64IM rows**: `Select_ρ[h, j]` of the bridge's trace on the
configured public rows. -/
abbrev bridgeSelect (d : O.Data) :
    (ρ : LaneRouter) → Fin (2 ^ ρ.selectBits) → Fin (2 ^ view.logT) → F128 :=
  Tables.select view.admitted.widths (fieldTable (view.trace d)) view.bytecode.pub

/-- The product of the factors of the member of router `ρ` at cycle `j`: `eq(r₁, j)`, the
source table and the selector cells. -/
private theorem bridgeFactors_prod (d : O.Data) (r₁ : Fin view.logT → F128) (x : Fin 17 → F128)
    (ρ : LaneRouter) (j : Fin (2 ^ view.logT)) :
    (((bridgeCycleRouters view).factors d ⟨r₁, x, fun _ => 0⟩ ρ).map fun f => f j).prod =
      eq r₁ (bits j) * (rv64imSourceTable view.admitted.widths (fieldTable (view.trace d))
        view.bytecode.pub x ρ j * ((rv64imCycleConfig.selectors ρ).map fun k =>
          rv64imCellTable view.admitted.widths (fieldTable (view.trace d)) view.bytecode.pub x k
            j).prod) := by
  simp only [CycleRouters.factors, bridgeCycleRouters, rv64imCycleRouters, CycleRouters.withWire,
    CycleRouterConfig.routers, List.map_cons, List.map_map, List.prod_cons, Function.comp_def,
    Sum.elim_inl]

/-- **The fold of the cycle routers is the general fold**: `bridgeCycleFold` at `(r₁, x)` is the
extension of `Fold_ρ[s, h] = ∑_j eq(r₁, j) Source_ρ[s, j] Select_ρ[h, j]` read at the source
slots, then the selector slots, of `x`. Rust opens the fold at `restriction_for(ρ, x)`
(`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs:117-131`). -/
theorem bridgeCycleFold_eq_slotFoldOf (d : O.Data) (r₁ : Fin view.logT → F128)
    (x : Fin 17 → F128) (ρ : LaneRouter) :
    bridgeCycleFold view d r₁ x ρ = slotFoldOf ρ.sourceSlot ρ.selectSlot
      (routerFoldOf (bridgeSource view d) (bridgeSelect view d) r₁ ρ) x := by
  refine Eq.trans ?_ (twoPartValue_cycleSum_mul (fun i => x (ρ.sourceSlot i))
    (fun i => x (ρ.selectSlot i)) (fun j => eq r₁ (bits j)) (bridgeSource view d ρ)
    (bridgeSelect view d ρ)).symm
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [bridgeFactors_prod, mul_assoc, rv64imSelect_mle]
  rfl

/-- **The routed witness of RV64IM**: the routed witness of the RV64IM lane route tensor at the
layout context `ctx`, with the RV64I sources and selectors on the configured rows. -/
def bridgeLaneWitness (ctx : Routes.Context) (d : O.Data) :
    Fin 448 → Fin (2 ^ view.logT) → F128 :=
  Tables.routedWitness view.admitted.widths (fieldTable (view.trace d)) view.bytecode.pub
    (rv64imRouteTensors ctx)

/-- **The true lane values of RV64IM**: `A`, `B′` and `C″` of the RV64IM routed witness at
`(ρ₁, r₁)`, what the honest prover sends from `spartan.outer`. -/
def bridgeTrueValues (ctx : Routes.Context) (d : O.Data) (ρ₁ : Fin 6 → F128)
    (r₁ : Fin view.logT → F128) : SpartanOuterValues :=
  laneTrueValues (bridgeLaneWitness view ctx d) ρ₁ r₁

/-- The RV64IM routed witness is the general routed witness of its routes, sources and
selectors. -/
theorem bridgeLaneWitness_eq_routedWitnessOf (ctx : Routes.Context) (d : O.Data) :
    bridgeLaneWitness view ctx d =
      routedWitnessOf (rv64imRouteTensors ctx) (bridgeSource view d) (bridgeSelect view d) :=
  rfl

variable (ctx : Routes.Context)

/-- **The RV64IM native data satisfies the facts of the route algebra**: at the true lane values
of the RV64IM routed witness the slot-routing identity holds, and the route weight and the
cycle routers' fold are multilinear in the slot point. -/
theorem bridgeSlotsNative_facts : (bridgeSlotsNative view ctx (bridgeTrueValues view ctx)).Facts
    where
  routing d ρ₁ r₁ c := by
    have h := slotRouting_of_routes LaneRouter.sourceSlot (rv64imRouteTensors ctx)
      (bridgeSource view d) (bridgeSelect view d) routerSlotMap_injective ρ₁ r₁ c
    rw [← bridgeLaneWitness_eq_routedWitnessOf] at h
    show slotClaim ρ₁ c (laneTrueValues (bridgeLaneWitness view ctx d) ρ₁ r₁) =
      ∑ k, ∑ ρ, routeSlotWeight (rv64imRouteTensors ctx) ρ₁ c (bits k) ρ *
        bridgeCycleFold view d r₁ (bits k) ρ
    refine h.trans (Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun ρ _ => ?_)
    rw [routeSlotWeight_eq_slotWeightOf, bridgeCycleFold_eq_slotFoldOf]
    rfl
  weight_mle := routeSlotWeight_mle _
  fold_mle d r₁ x ρ := by
    show mleAt x (fun k => bridgeCycleFold view d r₁ (bits k) ρ) = bridgeCycleFold view d r₁ x ρ
    simp only [bridgeCycleFold_eq_slotFoldOf]
    exact mleAt_slotFoldOf (routerSlotMap_injective ρ) _ x

/-- **M registration, prefix `router.slots` and `router.cycles` in sequence are certified** on a
bridge view under the one-hot claim, with no premise, at the true lane values of the RV64IM
routed witness. -/
theorem registerThenCycles_routed_cert :
    (registerThenCycles view ctx (bridgeTrueValues view ctx)).Cert :=
  registerThenCycles_cert view ctx _ (bridgeSlotsNative_facts view ctx)

end M

end BinaryJoltQed.Piop.Stages
