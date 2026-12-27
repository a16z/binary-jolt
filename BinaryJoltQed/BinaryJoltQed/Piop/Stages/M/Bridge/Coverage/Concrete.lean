import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Record
import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Concrete
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.PointerRelation

/-!
# The RV64IM cycle gather pushes the registered gather weights

`M.bridgeCycleSources` gives the M gather member of `router.cycles` one weight table per
registered source: the bridge's pushed weight table $W_j(r_{\mathrm{bit}}, \cdot)$ of the gather
weight $\Omega_j = \sum_{e \to j} c_e\,\omega_e$, which combines the endpoint and membership
weights with the gather coefficients $c$ at the membership point $\tau$ that coverage
registration drew (`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers`).
Rust pairs each registered source with the proof's pushed weight in registration order
(`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs`, lines 147-177).

So the cycle gather pushes the bridge's record weights at the registered gather weights, and
each of these weights vanishes off the live records. Both premises of
`M.mRecordClaimHolds_of_coverage` other than the pointer identity then hold, and the M checks
after `router.cycles` give the input claim of the M record reduction from the digit identity
at $r_3$ alone.

## Main definitions

* `M.registeredGatherWeights`: the gather weights $\Omega_j$ that the registration draws.

## Main statements

* `M.bridgeCycleSources_pushesRecords`: the cycle gather pushes the registered gather weights.
* `M.registeredGatherWeights_onLive`: each registered gather weight vanishes off the live
  records.
* `M.mRecordClaimHolds_of_bridgeCoverage`: the input claim of the M record reduction from the
  output claims of the M checks and the digit identity at $r_3$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer.Bridge (BridgeView PointerCertificateView DigitsMatchPointer WeightsOnLive
  gatherWeight_onLive wordBits)

namespace M

variable {O : OracleBundle} (view : BridgeView O)

/-- **The registered gather weights** on an input $y$ of the M gather member:
$\Omega_j = \sum_{e \to j} c_e\,\omega_e$ over the registered claims of source $j$, at the
membership point $\tau$ and the gather coefficients $c$ of $y$'s registration, with the
endpoint weights read from its registered claims (`RegisteredGathers.weights`).
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
def registeredGatherWeights (y : RouterCyclesInput
      (RegisteredGathers view.logRecords view.sourceCount view.registration.endpointCount)
      view.sourceCount) :
    Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128 :=
  y.registered.weights view

/-- **The RV64IM cycle gather pushes the registered gather weights**: on every input of the
gather member, the weight table of source $j$ on the cycles is the bridge's pushed weight table
$W_j(r_{\mathrm{bit}}, \cdot)$ of $\Omega_j$.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs` (lines 147-177) -/
theorem bridgeCycleSources_pushesRecords :
    (bridgeCycleSources view).PushesRecords view (registeredGatherWeights view) :=
  fun _ _ _ => cycleTable_onCycles _

/-- **A registered gather weight vanishes off the live records**: it combines the endpoint
weights, which lie on the record tiles, and the membership weights, which are built on the live
records only.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_weights` -/
theorem registeredGatherWeights_onLive (y : RouterCyclesInput
      (RegisteredGathers view.logRecords view.sourceCount view.registration.endpointCount)
      view.sourceCount) (j : Fin view.sourceCount) :
    WeightsOnLive view.live (registeredGatherWeights view y j) :=
  gatherWeight_onLive (bridgeWithClaims view y.registered.input) _ _ j

variable (certificate : PointerCertificateView view) {NOut : Type} (advice : NOut → F128)

/-- **The M checks after `router.cycles` for RV64IM give the input claim of the M record
reduction**: on the output claims of `M.postCyclesMStage` over the bridge view with the RV64IM
cycle gather, the record claim that the pointer certificate draws produce is the sum of the
record summand over the record cube, for the gather weights that the registration drew.

The one premise, `digits`, says that the direct digit products of the live records extend
their pointer indicators at $r_3$; `Integer.Bridge.pointerIdentities_holds` proves it outside
this layer.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`
(lines 159-219) -/
theorem mRecordClaimHolds_of_bridgeCoverage
    {Rest : NOut × (bridgeCycleSources view).gather.Out → O.Data → Prop}
    (u : (bridgeRecordView view certificate (bridgeCycleSources view) advice).Folded)
    (d : O.Data)
    (post : (postCyclesMStage (bridgeRecordView view certificate (bridgeCycleSources view)
      advice) Rest).Post u d)
    (digits : DigitsMatchPointer certificate d ((bridgeCycleSources view).cyclePoint u.input)) :
    MRecordClaimHolds view certificate
      (registeredGatherWeights view ((bridgeCycleSources view).gatherState u.input))
      (recordInputOfCoverage view certificate (bridgeCycleSources view) advice u.mirrored) d :=
  mRecordClaimHolds_of_coverage view certificate _ advice u d post
    (bridgeCycleSources_pushesRecords view) digits (registeredGatherWeights_onLive view _)

/-- **The M checks after `router.cycles` for RV64IM give the input claim of the M record
reduction**, with no premise: the direct digit products extend the pointer indicators at every
cycle point (`Integer.Bridge.PointerLayout.digitProduct_eq_indicator`). -/
theorem mRecordClaimHolds_of_bridgeCycles
    {Rest : NOut × (bridgeCycleSources view).gather.Out → O.Data → Prop}
    (u : (bridgeRecordView view certificate (bridgeCycleSources view) advice).Folded)
    (d : O.Data)
    (post : (postCyclesMStage (bridgeRecordView view certificate (bridgeCycleSources view)
      advice) Rest).Post u d) :
    MRecordClaimHolds view certificate
      (registeredGatherWeights view ((bridgeCycleSources view).gatherState u.input))
      (recordInputOfCoverage view certificate (bridgeCycleSources view) advice u.mirrored) d :=
  mRecordClaimHolds_of_bridgeCoverage view certificate advice u d post
    fun record _ => view.pointer.digitProduct_eq_indicator d record _

end M

end BinaryJoltQed.Piop.Stages
