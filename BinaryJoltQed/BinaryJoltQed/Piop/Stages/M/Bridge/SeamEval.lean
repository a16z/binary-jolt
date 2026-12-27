import BinaryJoltQed.Piop.Stages.M.Bridge.Seam
import BinaryJoltQed.Piop.Stages.ScopeBlock

/-!
# The verifier's checks of M registration, then `router.slots` in prefix mode

Registration sends nothing, draws the membership point $\tau$ and the gather coefficients $c$,
and checks nothing (`eval_registerInteger`); the outer claims of `spartan.outer` pass beside it.
So the checks of `registerThenSlots` are those of the prefix stage, run on the outer claims and
the registered gathers (`eval_rv64imPrefixRouterSlots` states them as formulas); this file proves
the registration half.

## Main definitions

* `M.registerOuterOutput`: the output of registration beside the outer claims.
* `M.registerThenSlotsTranscript`: a transcript of registration, then of the prefix stage.

## Main statements

* `M.eval_registerOuterStage`: registration beside the outer claims checks nothing and outputs
  the outer claims and the registered gathers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.M

open Interactive
open Verifier.Transcript (F128)
open Integer.Bridge (BridgeView gatherValue)

variable {O : OracleBundle} {logT : ℕ} (bridge : BridgeView O) (N : SlotsNative O logT)

/-- **The output of registration beside the outer claims** on an input `x`, at the membership
point $\tau$ and the gather coefficients $c$: the outer claims $(\rho_1, r_1, az, bz, cz)$ of
`x`, the claims `x.claims`, $\tau$, $c$ and the gather values $G_j = \sum_{e \to j} c_e\,v_e$
(`gatherValue`) at the claims' weights. -/
def registerOuterOutput
    (x : RegisterInput bridge.registration.endpointCount (SlotsPrefixInput logT Unit))
    (τ : Fin bridge.logRecords → F128) (c : Fin (bridge.registration.endpointCount + 2) → F128) :
    SlotsPrefixInput logT
      (RegisteredGathers bridge.logRecords bridge.sourceCount bridge.registration.endpointCount) :=
  ⟨x.arithmetic.ρ₁, x.arithmetic.r₁, x.arithmetic.values, ⟨x.claims, ⟨τ, c,
    gatherValue ((RegisterView.ofBridge bridge).withClaims x.claims).registration bridge.live τ c
      (claimValues x.claims)⟩⟩⟩

/-- **Registration beside the outer claims checks nothing**: on the transcript of registration
with $\tau$ and $c$, the verifier makes no check, outputs `registerOuterOutput` and keeps the
committed data.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:86-134` (`RegisteredCoverage::register`) -/
theorem eval_registerOuterStage
    (x : RegisterInput bridge.registration.endpointCount (SlotsPrefixInput logT Unit))
    (d : O.Data) (τ : Fin bridge.logRecords → F128)
    (c : Fin (bridge.registration.endpointCount + 2) → F128) :
    ((registerOuterStage bridge N).script x).eval d
        (Stage.mapOutTranscript _ (registerIntegerTranscript _ _ τ c)) =
      ([], registerOuterOutput bridge x τ c, d) := by
  refine (Stage.eval_mapOut _ _ _ _ x d _).trans ?_
  dsimp only
  erw [eval_registerInteger]
  rfl

/-- **A transcript of M registration, then `router.slots` in prefix mode**: the membership point
$\tau$ and the gather coefficients $c$ of registration, then a transcript `tr` of the prefix
stage. -/
def registerThenSlotsTranscript (τ : Fin bridge.logRecords → F128)
    (c : Fin (bridge.registration.endpointCount + 2) → F128)
    (tr : OracleTranscript (prefixRouterSlotsStage N
      (rv64imSlotsGathers (bridgeGather bridge) (bridgeGather_le bridge))).spec) :
    OracleTranscript (registerThenSlots bridge N).spec :=
  (registerOuterStage bridge N).seqTranscript (input := id) _
    (Stage.mapOutTranscript _ (registerIntegerTranscript _ _ τ c)) tr

end BinaryJoltQed.Piop.Stages.M
