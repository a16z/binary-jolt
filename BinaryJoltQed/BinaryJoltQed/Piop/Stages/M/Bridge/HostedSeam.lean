import BinaryJoltQed.Piop.Stages.M.Bridge.OuterSeam
import BinaryJoltQed.Piop.Stages.M.Outer.WithPrologue
import BinaryJoltQed.Piop.Stages.Zicclsm.SeamCarry

/-!
# The hosted `spartan.outer` of RV64IM, then the bridge

With reserved M ranks the verifier runs the hosted `spartan.outer` (the sparse prologue, the draw
of `τ` and the batch with the native lane member and the hosted members), then registers the
integer claims and runs `router.slots` in prefix mode and `router.cycles`
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:320-375`, `register_integer`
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

The bridge also reads the class membership of the records, the one-hot claim of the committed
chunks and the front's endpoint values (`M.HostedBridgeCarry`). The hosted stage carries them in
its claims `Rest` through the prologue and the batch (`M.hostedOuterCarried`).

**Registration reads the sparse endpoints.** Rust appends the hosted stage's sparse endpoints to
the front's leaves before it registers the coverage: the zero claims of the sign extensions, the
sparse members' native endpoints and their normalized digit positions follow the front's native
endpoints (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:340-358`;
`crates/binary-jolt-verifier/src/bitz/leaves.rs:358-372`, `append_sparse`). Here the registered
endpoint values are the front's values followed by the sparse values read from the hosted
stage's output (`M.hostedEndpoints`), so registration tests the hosted groups' output claims and
the sign-extension claims through them (`M.SparseEndpointsAgree`). The hosted claims that
registration does not test, `Left` (for RV64IM the sparse advice claims and the auxiliary
member's output, which the tail tests), and `Rest` pass beside the bridge (`Stage.seqCarry`).

## Main definitions

* `M.hostedEndpoints`: the registered endpoint values, the front's then the sparse ones.
* `M.HostedOuterOutput`, `M.EndpointsHoldAt`: the hosted stage's output over the bridge's
  dimensions, and the truth of endpoint values at chosen registration slots.
* `M.hostedBesideBridge`: the hosted claims that the bridge does not read.
* `M.hostedOuterCarried`: the carried claims of the hosted stage, the bridge's beside the rest.
* `M.hostedBridgeInput`: the input claims of registration from the hosted stage's output.
* `M.SparseEndpointsAgree`: the sparse endpoints are the hosted claims that registration tests.
* `M.hostedOuterThenBridge`: the hosted `spartan.outer` at the RV64IM routes, then the bridge.

## Main statements

* `M.outerLaneWitness_rv64im`, `M.outerTrueValues_rv64im`: at the RV64IM rows and routes the
  hosted stage's lane witness and true values are the bridge's.
* `M.endpointsHold_hostedEndpoints`: the registered endpoints hold exactly when the front's and
  the sparse ones do.
* `M.hostedOuterThenBridge_cert`: the composition is certified under `M.SparseEndpointsAgree`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

namespace M

open Interactive
open BinaryJoltQed.Protocol
open Integer.Bridge (BridgeView virtualClaim)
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

/-- The output claims of the hosted stage over the bridge's admitted dimensions: the native
output claims, the prologue's state and the output claims of the hosted groups. -/
abbrev HostedOuterOutput : Type :=
  SpartanOuterOutput view.admitted × (PrologueState steps × JoinOut n fun i => (steps i).Out)

/-- **Endpoint values at chosen registration slots are true**: the value `values j` is the
weighted claim of the registered endpoint `index j` on the virtual source it names. With `index`
the identity this is `RegisterView.EndpointsHold`. -/
def EndpointsHoldAt {k : ℕ} (values : Fin k → F128)
    (index : Fin k → Fin view.registration.endpointCount) (d : O.Data) : Prop :=
  ∀ j, values j =
    virtualClaim (view.registration.endpointWeight (index j))
      (view.virtualSource (view.registration.endpointSource (index j)) d)

variable {front sparse : ℕ} (split : front + sparse = view.registration.endpointCount)

/-- The registration slot of the front's endpoint `i`: the front's endpoints come first. -/
def frontIndex (i : Fin front) : Fin view.registration.endpointCount :=
  Fin.cast split (Fin.castAdd sparse i)

/-- The registration slot of the sparse endpoint `j`: the sparse endpoints follow the front's. -/
def sparseIndex (j : Fin sparse) : Fin view.registration.endpointCount :=
  Fin.cast split (Fin.natAdd front j)

variable (frontOf : X → Fin front → F128)
  (sparseOf : HostedOuterOutput view steps → Fin sparse → F128)

/-- **The registered endpoint values from the hosted stage's output**, in Rust's order: the
front's native endpoints `frontOf x` of the claims `x` in the prologue's state, then the sparse
endpoints `sparseOf y` of the hosted stage (the zero claims of the sign extensions, the sparse
members' native endpoints, then their normalized digit positions). Rust appends the sparse
endpoints to the front's leaves and registers `leaves.native`
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:340-358`;
`crates/binary-jolt-verifier/src/bitz/leaves.rs:358-372`, `append_sparse`;
`crates/binary-jolt-verifier/src/bitz/sparse.rs:830-857`, `register`, which puts the
sign-extension claims first). -/
def hostedEndpoints (y : HostedOuterOutput view steps) :
    Fin view.registration.endpointCount → F128 :=
  fun i => Fin.append (frontOf y.2.1.1) (sparseOf y) (Fin.cast split.symm i)

/-- **The registered endpoints hold exactly when the front's and the sparse ones do.** -/
theorem endpointsHold_hostedEndpoints (y : HostedOuterOutput view steps) (d : O.Data) :
    (RegisterView.ofBridge view).EndpointsHold (hostedEndpoints view steps split frontOf sparseOf y)
        d ↔
      EndpointsHoldAt view (frontOf y.2.1.1) (frontIndex view split) d ∧
        EndpointsHoldAt view (sparseOf y) (sparseIndex view split) d := by
  refine ⟨fun h => ⟨fun i => ?_, fun j => ?_⟩, fun ⟨hf, hs⟩ i => ?_⟩
  · have := h (frontIndex view split i)
    simp only [hostedEndpoints, frontIndex, Fin.cast_cast, Fin.cast_eq_self,
      Fin.append_left] at this
    exact this
  · have := h (sparseIndex view split j)
    simp only [hostedEndpoints, sparseIndex, Fin.cast_cast, Fin.cast_eq_self,
      Fin.append_right] at this
    exact this
  · obtain ⟨k, rfl⟩ : ∃ k, Fin.cast split k = i := ⟨Fin.cast split.symm i, Fin.ext rfl⟩
    induction k using Fin.addCases with
    | left i =>
      simp only [hostedEndpoints, Fin.cast_cast, Fin.cast_eq_self, Fin.append_left]
      exact hf i
    | right j =>
      simp only [hostedEndpoints, Fin.cast_cast, Fin.cast_eq_self, Fin.append_right]
      exact hs j

/-- **The claims that pass beside the hosted `spartan.outer`**: the front's endpoint values are
true at their registration slots, the records are class members and the committed chunks are
one-hot. Registration and `router.cycles` read them; `spartan.outer` does not. -/
def HostedBridgeCarry (values : Fin front → F128) (d : O.Data) : Prop :=
  EndpointsHoldAt view values (frontIndex view split) d ∧
    (RegisterView.ofBridge view).MembershipHolds d ∧
    ChunksOneHot view.admitted.widths (fieldTable (view.trace d))

variable (Rest : X → O.Data → Prop)

/-- **The carried claims of the hosted stage**: the bridge's (`HostedBridgeCarry` at the front's
endpoint values `frontOf x`), and `Rest`. -/
def hostedOuterCarried (x : X) (d : O.Data) : Prop :=
  HostedBridgeCarry view split (frontOf x) d ∧ Rest x d

/-- **The input claims of registration from the hosted stage's output**: the registered endpoint
values (`hostedEndpoints`), then the native output claims `(ρ₁, r₁, az, bz, cz)` as the
arithmetic claims. It is `bridgeInput` with any value for the drawn `τ`, which registration does
not read. -/
def hostedBridgeInput (y : HostedOuterOutput view steps) :
    RegisterInput view.registration.endpointCount (SlotsPrefixInput view.logT Unit) :=
  bridgeInput view (y.1.toLane, ⟨hostedEndpoints view steps split frontOf sparseOf y, 0⟩)

variable (Left : HostedOuterOutput view steps → O.Data → Prop)

/-- **The sparse endpoints are the hosted claims that registration tests**: the output claims of
every hosted group and the unhosted claim of every step (the zero claim of each sign extension)
hold exactly when the sparse endpoint values `sparseOf y` are true at their registration slots
and the claims `Left y` that registration does not read hold. This is unproved here; it is a fact
of the endpoint compiler that turns the hosted members' endpoints into registered endpoints
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:830-857`, `register`). -/
def SparseEndpointsAgree : Prop :=
  ∀ y d, ((∀ i, (steps i).group.Post (y.2.2.get i) d) ∧
      ∀ i, (steps i).Unhosted y.2.1.1 (y.2.1.2 i) d) ↔
    EndpointsHoldAt view (sparseOf y) (sparseIndex view split) d ∧ Left y d

/-- **The hosted claims that the bridge does not read**: the claims `Left y` that registration
does not test, and `Rest`. -/
def hostedBesideBridge (y : HostedOuterOutput view steps) (d : O.Data) : Prop :=
  Left y d ∧ Rest y.2.1.1 d

/-- `hostedOuterCarried` under the name that the composed RV64IM chain still uses. -/
abbrev hostedBridgeRest (x : X) (d : O.Data) : Prop :=
  hostedOuterCarried view split frontOf Rest x d

/-- `hostedBesideBridge` under the name that the composed RV64IM chain still uses. -/
abbrev hostedBridgeKept (y : HostedOuterOutput view steps) (d : O.Data) : Prop :=
  hostedBesideBridge view steps Rest Left y d

/-- **The hosted `spartan.outer` of RV64IM, then M registration, prefix `router.slots` and
`router.cycles`**: the hosted stage at the bridge's bit table, the configured public rows and the
RV64IM lane routes, carrying the bridge's claims beside `Rest`; registration reads its native
output claims and the front's and sparse endpoint values (`hostedBridgeInput`), and the hosted
claims that registration does not test pass beside it (`hostedBesideBridge`).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:320-375` (`register_integer`,
after the outer stage) -/
def hostedOuterThenBridge :=
  (hostedOuterStage view.trace view.bytecode.pub (rv64imRouteTensors ctx) steps
      (hostedOuterCarried view split frontOf Rest)).seqCarry
    (registerThenCycles view ctx (bridgeTrueValues view ctx))
    (hostedBridgeInput view steps split frontOf sparseOf)
    (hostedBesideBridge view steps Rest Left)

/-- The input claims of registration at `hostedBridgeInput` are the native output claim at the
bridge's true values and the bridge's claims at the registered endpoint values. -/
theorem bridge_pre_hostedBridgeInput (y : HostedOuterOutput view steps) (d : O.Data) :
    (registerThenCycles view ctx (bridgeTrueValues view ctx)).Pre
        (hostedBridgeInput view steps split frontOf sparseOf y) d ↔
      y.1.values = bridgeTrueValues view ctx d y.1.ρ₁ y.1.r₁ ∧
        BridgeCarry view (hostedEndpoints view steps split frontOf sparseOf y) d :=
  (laneOuterBeside_post_iff_bridge_pre view ctx
    (y.1.toLane, ⟨hostedEndpoints view steps split frontOf sparseOf y, 0⟩) d).symm

/-- **The hosted `spartan.outer` of RV64IM, then the bridge, is certified** when the sparse
endpoints are the hosted claims that registration tests (`SparseEndpointsAgree`). Registration
tests the front's endpoints, the zero claims of the sign extensions and the hosted groups'
outputs through the sparse endpoints; the claims `Left` and `Rest` pass beside it. -/
theorem hostedOuterThenBridge_cert
    (agree : SparseEndpointsAgree view steps split sparseOf Left)
    (none : ∀ d, NoStraddleRecords view d) :
    (hostedOuterThenBridge view ctx steps split frontOf sparseOf Rest Left).Cert := by
  refine (hostedOuterStage_cert _ _ _ steps _).seqCarry
    (registerThenCycles_routed_cert view ctx none)
    (fun y d post => ?_) fun y d pre kept => ?_
  · obtain ⟨⟨values, groups⟩, unhosted, ⟨front, member, hot⟩, rest⟩ :=
      (hostedOuterStage_post _ _ _ steps _ y d).mp post
    obtain ⟨sparse, left⟩ := (agree y d).mp ⟨groups, unhosted⟩
    exact ⟨(bridge_pre_hostedBridgeInput view ctx steps split frontOf sparseOf y d).mpr
      ⟨values, (endpointsHold_hostedEndpoints view steps split frontOf sparseOf y d).mpr
        ⟨front, sparse⟩, member, hot⟩, left, rest⟩
  · obtain ⟨values, endpoints, member, hot⟩ :=
      (bridge_pre_hostedBridgeInput view ctx steps split frontOf sparseOf y d).mp pre
    obtain ⟨front, sparse⟩ :=
      (endpointsHold_hostedEndpoints view steps split frontOf sparseOf y d).mp endpoints
    obtain ⟨groups, unhosted⟩ := (agree y d).mpr ⟨sparse, kept.1⟩
    exact (hostedOuterStage_post _ _ _ steps _ y d).mpr
      ⟨⟨values, groups⟩, unhosted, ⟨front, member, hot⟩, kept.2⟩

end M

end BinaryJoltQed.Piop.Stages
