import BinaryJoltQed.Piop.Stages.Configured.Cycle.GatherCert
import BinaryJoltQed.Piop.Stages.M.Bridge.RegisterCert
import BinaryJoltQed.Piop.Stages.M.Bridge.SlotsCert
import BinaryJoltQed.Piop.Stages.Beside
import BinaryJoltQed.Piop.Stages.MapOut

/-!
# M registration, then `router.slots` in prefix mode

With reserved M ranks the verifier registers the integer claims after `spartan.outer` and then
runs `router.slots` in prefix mode on the outer claims and the registered gathers
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:330-385`, `register_integer`;
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`, lines 192-223).
The prefix adds every gather under one coefficient `α`
(`crates/binary-jolt-verifier/src/stages/engine/prefix.rs:107-110`), so it checks only the sum of
the gathers, and registration outputs exactly that summed claim (`RegisterView.GatherSumHolds`).

The two stages meet at the gather polynomials: the slots stage reads the summed claim as the cube
sum of the sum of the prefix gather polynomials `G_j`, and registration states it with the
weighted claims on the virtual sources. They agree when each `G_j` sums over the word-bit cube to
its gather's weighted claim (`RegisterView.GathersSum`). For the bridge's gather polynomials
(`bridgeGather`) this holds for all committed data, because the bridge defines each virtual
source from the trace and each gather weight vanishes off the live records.

The outer claims $(\rho_1, r_1, az, bz, cz)$ of `spartan.outer` pass through registration as its
arithmetic claims and enter the slots stage beside the gathers. The front's arithmetic claims do
not: the slots stage has no input claim that it passes on unchanged, so they need a stage that
keeps them beside this one.

## Main definitions

* `RegisterView.GathersSum`: each gather polynomial sums to its gather's weighted claim.
* `bridgeGather`: the bridge's prefix gather polynomials at the registered gather weights.
* `RegisterView.fixedClaims`: the endpoint claims at the view's own weights.
* `registerOuterStage`: registration with the outer claims beside it.
* `registerThenSlots`: registration, then the prefix `router.slots`.

## Main statements

* `RegisterView.gatherSumHolds_iff_holds`: the two forms of the summed gather claim agree.
* `rv64imSlotsGathers_holds`: true registered gathers give the summed claim of the prefix stage.
* `gathersSum_bridgeGather`: the bridge's gather polynomials sum to their weighted claims.
* `registerOuterStage_cert`: registration beside the outer claims is certified.
* `registerThenSlots_cert`, `registerThenSlots_errBound`: on a bridge view, the sequence is
  certified with error $m/q + 1/q + 36/q$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.M

open Interactive
open Verifier.Transcript (F128)
open Integer.Bridge (virtualClaim gatherWeight CoverageOutput BridgeView)
open scoped ENNReal

variable {O : OracleBundle} {logT : ℕ} (view : RegisterView O)

/-- **Each prefix gather polynomial sums to its gather's weighted claim**: for all registered
gathers `g`, committed data `d` and source `j`, the cube sum over the six word bits of
`gather g j d` is the weighted claim, on the virtual source `j`, of the gather weight of `j` at
the endpoint weights read from the registered claims of `g`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES` (line 37, the gather
polynomial over the word bits) -/
def RegisterView.GathersSum
    (gather : RegisteredGathers view.logRecords view.sourceCount view.endpointCount →
      Fin view.sourceCount → O.Data → MvPolynomial (Fin 6) F128) : Prop :=
  ∀ g d j, Hosted.cubeSum (gather g j d) =
    virtualClaim (gatherWeight (view.withClaims g.input).registration view.live
      g.coverage.membershipPoint g.coverage.coefficients j) (view.virtualSource j d)

/-- **The summed gather claim of registration is the gather claim of the prefix stage** at
registered gathers and committed data where each gather polynomial sums to its gather's weighted
claim at the registered claims' weights. -/
theorem RegisterView.gatherSumHolds_iff_holds
    (gather : RegisteredGathers view.logRecords view.sourceCount view.endpointCount →
      Fin view.sourceCount → O.Data → MvPolynomial (Fin 6) F128)
    (gather_le : ∀ g j d i, (gather g j d).degreeOf i ≤ 2)
    (g : RegisteredGathers view.logRecords view.sourceCount view.endpointCount) (d : O.Data)
    (sums : ∀ j, Hosted.cubeSum (gather g j d) =
      virtualClaim (gatherWeight (view.withClaims g.input).registration view.live
        g.coverage.membershipPoint g.coverage.coefficients j) (view.virtualSource j d)) :
    (view.withClaims g.input).GatherSumHolds g.coverage d ↔
      (rv64imSlotsGathers gather gather_le).Holds g d := by
  change ∑ j, g.coverage.gatherValues j = ∑ j, virtualClaim
      (gatherWeight (view.withClaims g.input).registration view.live
        g.coverage.membershipPoint g.coverage.coefficients j) (view.virtualSource j d) ↔
    ∑ j, g.coverage.gatherValues j = Hosted.cubeSum (∑ j, gather g j d)
  rw [cubeSum_fintype_sum]
  simp only [sums]
  exact Iff.rfl

/-- **True registered gathers give the summed claim of the prefix stage**: when each gather
value is its weighted claim on its virtual source at the registered claims' weights
(`RegisterView.GathersHold`) and each such claim is the cube sum of the source's prefix gather
polynomial, the sum of the gather values is the cube sum of the gathers' polynomial. The converse
fails: with two sources, adding the same nonzero error to both gather values keeps the sum in
characteristic two. -/
theorem rv64imSlotsGathers_holds
    (gather : RegisteredGathers view.logRecords view.sourceCount view.endpointCount →
      Fin view.sourceCount → O.Data → MvPolynomial (Fin 6) F128)
    (gather_le : ∀ g j d i, (gather g j d).degreeOf i ≤ 2)
    (g : RegisteredGathers view.logRecords view.sourceCount view.endpointCount) (d : O.Data)
    (gathers : (view.withClaims g.input).GathersHold g.coverage d)
    (pushed : ∀ j, virtualClaim (gatherWeight (view.withClaims g.input).registration view.live
      g.coverage.membershipPoint g.coverage.coefficients j)
      (view.virtualSource j d) = Hosted.cubeSum (gather g j d)) :
    (rv64imSlotsGathers gather gather_le).Holds g d :=
  (view.gatherSumHolds_iff_holds gather gather_le g d fun j => (pushed j).symm).mp
    ((view.withClaims g.input).gatherSumHolds_of_gathersHold d g.coverage gathers)

/-- **The bridge's prefix gather polynomials** at registered gathers: source `j` gets
`Integer.Bridge.prefixGatherSummand` at the gather weights `RegisteredGathers.weights`, which
read the endpoint weights from the registered claims and take the drawn membership point and
coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES`,
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
def bridgeGather (bridge : BridgeView O)
    (g : RegisteredGathers bridge.logRecords bridge.sourceCount bridge.registration.endpointCount)
    (j : Fin bridge.sourceCount) (d : O.Data) : MvPolynomial (Fin 6) F128 :=
  Integer.Bridge.prefixGatherSummand bridge (g.weights bridge) j d

/-- Each bridge gather polynomial has degree at most two in each word bit. -/
theorem bridgeGather_le (bridge : BridgeView O) :
    ∀ g j d i, (bridgeGather bridge g j d).degreeOf i ≤ 2 :=
  fun _ j d i => Integer.Bridge.prefixGatherSummand_degreeOf_le bridge _ j d i

/-- **The bridge's gather polynomials sum to their weighted claims** for all committed data:
the bridge reads each virtual source as the pointer-weighted sum of the trace over the cycles
(`Integer.Bridge.BridgeView.virtualSource`), which is the trace at the record's cycle when the
pointer digits select one cycle, and every registered gather weight vanishes off the live
records (`Integer.Bridge.gatherWeight_onLive` on `bridgeWithClaims`). -/
theorem gathersSum_bridgeGather (bridge : BridgeView O) :
    (RegisterView.ofBridge bridge).GathersSum (bridgeGather bridge) :=
  fun g d j => Integer.Bridge.cubeSum_prefixGatherSummand bridge _ j d
    (Integer.Bridge.gatherWeight_onLive (bridgeWithClaims bridge g.input)
      g.coverage.membershipPoint g.coverage.coefficients j)

/-- **The endpoint claims at the view's own weights**, with the values `values`: the claims a
caller registers when it has endpoint values only, at the weights of the view
(`Registration.endpointWeight`). -/
def RegisterView.fixedClaims (values : Fin view.endpointCount → F128) :
    Fin view.endpointCount → RegisteredClaim :=
  fun i => ⟨(view.registration.endpoint i).weight, values i⟩

/-- The claims at the view's own weights are true exactly when the values are true endpoint
values. -/
theorem RegisterView.claimsTrue_fixedClaims (values : Fin view.endpointCount → F128)
    (d : O.Data) : view.ClaimsTrue (view.fixedClaims values) d ↔ view.EndpointsHold values d :=
  Iff.rfl

/-- At the view's own weights, the summed gather claim is the view's. -/
theorem RegisterView.gatherSumHolds_fixedClaims (values : Fin view.endpointCount → F128)
    (g : CoverageOutput view.logRecords view.sourceCount view.endpointCount) (d : O.Data) :
    (view.withClaims (view.fixedClaims values)).GatherSumHolds g d ↔ view.GatherSumHolds g d :=
  Iff.rfl

/-- **M registration on a bridge view, with the outer claims beside it**: registration of the
endpoint claims `x.claims`, each with its weight and value, with the outer claims
$(\rho_1, r_1, az, bz, cz)$ of `spartan.outer` passed through, true when the outer values are
`N.trueValues`. It sends nothing, draws the membership point $\tau$ and the gather coefficients
$c$, and checks nothing. Its output is the input of the prefix `router.slots`: the outer claims
and the registered gathers, which keep the claims so that the slots stage reads the gather
weights at the claims' weights (`RegisteredGathers.weights`); its output claim is that stage's
input claim. -/
def registerOuterStage (bridge : BridgeView O) (N : SlotsNative O logT) :
    Stage O (RegisterInput bridge.registration.endpointCount (SlotsPrefixInput logT Unit))
      (SlotsPrefixInput logT (RegisteredGathers bridge.logRecords bridge.sourceCount
        bridge.registration.endpointCount)) :=
  ((registerIntegerStage (.ofBridge bridge)
      fun x : RegisterInput bridge.registration.endpointCount (SlotsPrefixInput logT Unit) =>
        x.claims).besideKept id
      Registered.input
      fun x d => x.arithmetic.values = N.trueValues d x.arithmetic.ρ₁ x.arithmetic.r₁).mapOut
    (fun z => ⟨z.input.arithmetic.ρ₁, z.input.arithmetic.r₁, z.input.arithmetic.values,
      ⟨z.input.claims, z.coverage⟩⟩)
    (fun x d => (RegisterView.ofBridge bridge).ClaimsTrue x.claims d ∧
      (RegisterView.ofBridge bridge).MembershipHolds d ∧
      x.arithmetic.values = N.trueValues d x.arithmetic.ρ₁ x.arithmetic.r₁)
    (prefixRouterSlotsStage N
      (rv64imSlotsGathers (bridgeGather bridge) (bridgeGather_le bridge))).Pre

/-- **M registration, then `router.slots` in prefix mode**, on a bridge view. Registration reads
the endpoint claims and the outer claims of `spartan.outer` (`registerOuterStage`); it sends
nothing, draws $\tau$ and the coefficients $c$, and checks nothing. The prefix stage reads the
outer claims and the registered gathers: it draws its batching coefficients, receives the
sumcheck rounds and the folds, and checks the rounds and the terminal claim
(`eval_rv64imPrefixRouterSlots`). The summed gather claim is the cube sum of the bridge's gather
polynomials (`bridgeGather`) at the gather weights of the registered claims. -/
def registerThenSlots (bridge : BridgeView O) (N : SlotsNative O logT) :
    Stage O (RegisterInput bridge.registration.endpointCount (SlotsPrefixInput logT Unit))
      (SlotsPrefixOutput logT
        (RegisteredGathers bridge.logRecords bridge.sourceCount bridge.registration.endpointCount)
        Unit) :=
  (registerOuterStage bridge N).seq
    (prefixRouterSlotsStage N (rv64imSlotsGathers (bridgeGather bridge) (bridgeGather_le bridge)))
    id

/-- **Registration beside the outer claims is certified** with the error of registration: the
outer claims pass through it (`registerIntegerStage_keeps`), and its summed gather claim at the
claims' weights is the prefix stage's gather claim for the bridge's gather polynomials. -/
theorem registerOuterStage_cert (bridge : BridgeView O) (N : SlotsNative O logT) :
    (registerOuterStage bridge N).Cert :=
  ((registerIntegerStage_cert _ _).besideKept (registerIntegerStage_keeps _ _) _).mapOut
    (fun _ _ => ⟨fun h => ⟨⟨h.1, h.2.1⟩, h.2.2⟩, fun h => ⟨h.1.1, h.1.2, h.2⟩⟩)
    fun z d => (and_congr ((RegisterView.ofBridge bridge).gatherSumHolds_iff_holds _
      (bridgeGather_le bridge) ⟨z.input.claims, z.coverage⟩ d
      (gathersSum_bridgeGather bridge _ d)) Iff.rfl).trans and_comm

/-- **M registration, then `router.slots` in prefix mode, is certified** on a bridge view under
the route algebra of the native data (`SlotsNative.Facts`). From true endpoints, class membership
and true outer values, every honest run accepts with true folds and the pending cycle claim; from
false input claims an accepting run ends with true output claims only through a bad challenge of
one of the two stages. -/
theorem registerThenSlots_cert (bridge : BridgeView O) (N : SlotsNative O logT) (h : N.Facts) :
    (registerThenSlots bridge N).Cert :=
  (registerOuterStage_cert bridge N).seq (prefixRouterSlotsStage_cert N h _) fun _ _ => Iff.rfl

/-- **The error of M registration, then `router.slots` in prefix mode**, is the sum of the two:
$m/q + 1/q$ for registration and $36/q$ for the prefix stage. -/
theorem registerThenSlots_errBound (bridge : BridgeView O) (N : SlotsNative O logT) :
    (registerThenSlots bridge N).errBound =
      (bridge.logRecords : ℝ≥0∞) / Fintype.card F128 + (Fintype.card F128 : ℝ≥0∞)⁻¹ +
        (36 : ℝ≥0∞) / Fintype.card F128 := by
  change (registerIntegerStage _ _).errBound + (prefixRouterSlotsStage _ _).errBound = _
  exact congrArg₂ (· + ·) (registerIntegerStage_errBound _ _) (prefixRouterSlotsStage_errBound _ _)

end BinaryJoltQed.Piop.Stages.M
