import BinaryJoltQed.Piop.Stages.M.Bridge.OuterSeam
import BinaryJoltQed.Piop.Stages.M.Outer.Cert
import BinaryJoltQed.Piop.Stages.Zicclsm.SeamCarry

/-!
# The hosted `spartan.outer` of RV64IM, then the bridge

With reserved M ranks the verifier runs the hosted `spartan.outer` (the sparse prologue, the draw
of `τ` and the batch with the native lane member and the hosted members), then registers the
integer claims and runs `router.slots` in prefix mode and `router.cycles`
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:304-359`, `register_integer`
after the outer stage). This file composes the hosted stage `hostedOuterStage` with the bridge
`M.registerThenCycles`.

The native member of the hosted stage reads the lane witness routed from the bit table and the
public rows by a route tensor. At the bridge's bit table `view.trace`, the configured public rows
`view.bytecode.pub` and the RV64IM lane route tensor `rv64imRouteTensors ctx`, that witness is the
bridge's RV64IM routed witness `M.bridgeLaneWitness`, and the true values of the hosted stage are
the bridge's `M.bridgeTrueValues` (`M.outerLaneWitness_rv64im`, `M.outerTrueValues_rv64im`). So
the output claim of the native member is the arithmetic claim that registration reads, as for the
lane stage `laneOuterStage` that `M.outerThenBridge` uses; the link reuses
`M.laneOuterBeside_post_iff_bridge_pre`.

The bridge also reads the front's endpoint values, the class membership of the records and the
one-hot claim of the committed chunks (`M.BridgeCarry`). The hosted stage carries them in its
claims `Rest` through the prologue and the batch (`M.hostedBridgeRest`). The claims of the
hosted stage that the bridge does not read, the output claims of the hosted groups and the
prologue's unhosted claims (the zero claims of the sign extensions and `Rest`), pass beside the
bridge (`Stage.seqCarry`).

## Main definitions

* `M.hostedBridgeRest`: the carried claims of the hosted stage, the bridge's beside the rest.
* `M.hostedBridgeInput`: the input claims of registration from the hosted stage's output.
* `M.hostedOuterThenBridge`: the hosted `spartan.outer` at the RV64IM routes, then the bridge.

## Main statements

* `M.outerLaneWitness_rv64im`, `M.outerTrueValues_rv64im`: at the RV64IM rows and routes the
  hosted stage's lane witness and true values are the bridge's.
* `M.hostedOuterThenBridge_cert`: the composition is certified, with no premise.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

namespace M

open Interactive
open BinaryJoltQed.Protocol
open Integer.Bridge (BridgeView)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {O : OracleBundle} (view : BridgeView O) (ctx : Routes.Context)

/-- **The lane witness of the hosted stage at the RV64IM rows and routes is the bridge's**: the
witness routed from `view.trace` and `view.bytecode.pub` by `rv64imRouteTensors ctx` is
`bridgeLaneWitness view ctx`. -/
theorem outerLaneWitness_rv64im (d : O.Data) :
    outerLaneWitness (view.trace d) view.bytecode.pub (rv64imRouteTensors ctx) =
      bridgeLaneWitness view ctx d :=
  rfl

/-- **The true values of the hosted stage at the RV64IM rows and routes are the bridge's**:
`A`, `B′`, `C″` at `(ρ₁, r₁)` of the hosted stage's witness are `bridgeTrueValues`. -/
theorem outerTrueValues_rv64im (d : O.Data) (ρ₁ : Fin 6 → F128) (r₁ : Fin view.logT → F128) :
    outerTrueValues (view.trace d) ρ₁ r₁ view.bytecode.pub (rv64imRouteTensors ctx) =
      bridgeTrueValues view ctx d ρ₁ r₁ :=
  rfl

variable {X : Type} {n : ℕ} (steps : Fin n → DrawStep O X)
  (endpointsOf : X → Fin view.registration.endpointCount → F128) (Rest : X → O.Data → Prop)

/-- The output claims of the hosted stage over the bridge's admitted dimensions: the native
output claims, the prologue's state and the output claims of the hosted groups. -/
abbrev HostedOuterOutput : Type :=
  SpartanOuterOutput view.admitted × (PrologueState steps × JoinOut n fun i => (steps i).Out)

/-- **The carried claims of the hosted stage**: the claims the bridge reads beside `spartan.outer`
(`BridgeCarry`: the front's endpoint values `endpointsOf x` are true, the records are class
members and the committed chunks are one-hot), and `Rest`. -/
def hostedBridgeRest (x : X) (d : O.Data) : Prop :=
  BridgeCarry view (endpointsOf x) d ∧ Rest x d

/-- **The input claims of registration from the hosted stage's output**: the endpoint values of
the claims in the prologue's state, then the native output claims `(ρ₁, r₁, az, bz, cz)` as the
arithmetic claims. It is `bridgeInput` with any value for the drawn `τ`, which registration does
not read. -/
def hostedBridgeInput
    (y : HostedOuterOutput view steps) :
    RegisterInput view.registration.endpointCount (SlotsPrefixInput view.logT Unit) :=
  bridgeInput view (y.1.toLane, ⟨endpointsOf y.2.1.1, 0⟩)

/-- **The hosted claims that the bridge does not read**: the output claims of every hosted group
and the prologue's unhosted claims, which include the carried claims. -/
def hostedBridgeKept
    (y : HostedOuterOutput view steps)
    (d : O.Data) : Prop :=
  (∀ i, (steps i).group.Post (y.2.2.get i) d) ∧
    prologueKept steps (hostedBridgeRest view endpointsOf Rest) y.2.1 d

/-- **The hosted `spartan.outer` of RV64IM, then M registration, prefix `router.slots` and
`router.cycles`**: the hosted stage at the bridge's bit table, the configured public rows and the
RV64IM lane routes, carrying the bridge's claims beside `Rest`; registration reads its native
output claims and the endpoint values (`hostedBridgeInput`), and the hosted claims that the
bridge does not read pass beside it (`hostedBridgeKept`).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:304-359` (`register_integer`,
after the outer stage) -/
def hostedOuterThenBridge :=
  (hostedOuterStage view.trace view.bytecode.pub (rv64imRouteTensors ctx) steps
      (hostedBridgeRest view endpointsOf Rest)).seqCarry
    (registerThenCycles view ctx (bridgeTrueValues view ctx))
    (hostedBridgeInput view steps endpointsOf) (hostedBridgeKept view steps endpointsOf Rest)

/-- The input claims of registration at `hostedBridgeInput` are the native output claim at the
bridge's true values and the carried claims of the endpoint values in the prologue's state. -/
theorem bridge_pre_hostedBridgeInput
    (y : HostedOuterOutput view steps)
    (d : O.Data) :
    (registerThenCycles view ctx (bridgeTrueValues view ctx)).Pre
        (hostedBridgeInput view steps endpointsOf y) d ↔
      y.1.values = bridgeTrueValues view ctx d y.1.ρ₁ y.1.r₁ ∧
        BridgeCarry view (endpointsOf y.2.1.1) d :=
  (laneOuterBeside_post_iff_bridge_pre view ctx (y.1.toLane, ⟨endpointsOf y.2.1.1, 0⟩) d).symm

/-- **The hosted `spartan.outer` of RV64IM, then the bridge, is certified**, with no premise: the
hosted stage at the RV64IM rows and routes carrying the bridge's claims, then M registration,
prefix `router.slots` and `router.cycles` at the lane values of the RV64IM routed witness. The
native output claim of the hosted stage is registration's arithmetic claim
(`outerTrueValues_rv64im`), and the hosted claims that registration does not read pass beside
it. -/
theorem hostedOuterThenBridge_cert :
    (hostedOuterThenBridge view ctx steps endpointsOf Rest).Cert := by
  refine (hostedOuterStage_cert _ _ _ steps _).seqCarry (registerThenCycles_routed_cert view ctx)
    (fun y d post => ?_) fun y d pre kept => ?_
  · obtain ⟨⟨values, groups⟩, holds⟩ := (hostedOuterStage_post _ _ _ steps _ y d).mp post
    obtain ⟨-, carry, -⟩ := id holds
    exact ⟨(bridge_pre_hostedBridgeInput view ctx steps endpointsOf y d).mpr ⟨values, carry⟩,
      groups, holds⟩
  · obtain ⟨groups, holds⟩ := kept
    exact (hostedOuterStage_post _ _ _ steps _ y d).mpr
      ⟨⟨((bridge_pre_hostedBridgeInput view ctx steps endpointsOf y d).mp pre).1, groups⟩, holds⟩

end M

end BinaryJoltQed.Piop.Stages
