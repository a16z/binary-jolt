import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Statement
import BinaryJoltQed.Piop.Composition.Full.Spine.KeccakDraws
import BinaryJoltQed.Piop.Composition.Full.KeccakLink.RamGathers
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.KeccakNative
import BinaryJoltQed.Piop.Keccak.Link.Routed
import BinaryJoltQed.Piop.Keccak.ArkLib.KeepsTables

/-!
# The native Keccak chain as one script on the host's data

Before `spartan.outer` the verifier runs the native Keccak chain and then draws the RAM gather
coefficients (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:174-178`). The
chain draws the low instance coordinates, reads the partitions' outputs, draws the partition
coordinate, runs the Keccak GKR, and reads and checks the split values
(`crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs:121-185`). The routing pass then
gives the RAM endpoints (`Routing::finish`,
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:330-451`), and the verifier draws one
coefficient per endpoint (`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:174-184`).

This file writes that chain as one script on the host's data, prices it by its ledger rows, and
certifies it from a correct Keccak trace: the low and top draws at their ledger rows
(`Statement.lean`), then the GKR's certificate and the RAM draw's.

## Main definitions

* `NativeRouted`: what the chain returns, the RAM draw and the routed claims.
* `ramDrawOf`, `ramDrop`: the RAM draw at the routing pass's endpoints with the pass's routed
  claims, then the step that drops the GKR tables.
* `nativeChain`: `routingStep`, `statementStep`, `gkrOnHost`, `finishScript`, then `ramDrop`.
* `afterStatementError`: the errors of the chain after the statement.
* `RamCertifiesBoundary`: the unproved fact the certificate takes, with what of it is proved.

## Main statements

* `nativeChain_exactlyPricedBy`: the chain is exactly priced by the native rows, then the RAM row.
* `gkrOnHost_keepsTables`: the GKR on the host's data ends with the host's data and its view.
* `ramDrop_checked`: the RAM step is certified at its ledger row from "every endpoint closes".
* `afterStatement_checked`: after the statement, the chain is certified from a true output claim
  on the viewed tables, given `RamCertifiesBoundary`.
* `nativeChain_checked`: the whole chain is certified from a correct Keccak trace on the viewed
  tables, given `RamCertifiesBoundary`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive Interaction
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open Piop.Keccak (Params OutputClaim Claims ChainHolds keccakTables keccakGkrProtocolSpec
  keccakGkrRoundError keccakGkr_keepsData)
open Piop.Keccak.Link (CheckedSplit SplitTargets NativeOutputs RamOpenings finishSpec
  finishScript gkrShape nativeStatement ramEndpoints ramEndpoints_length routingOpenings
  routingOpenings_checked checkedOpenings RamGathersClose RoutedClaim routedOf ramGathers_checked
  ramEvents_rootError finishScript_bind_checked)
open Ledger.Full (KeccakShape)
open VirtualOperands (RecordTable)
open Router.Slots.Virtual (RamSources)
open scoped ENNReal

variable {O : OracleBundle}

variable (keccak : KeccakShape) (tables : Fin keccak.partitions.length → RecordTable)
  (low : Fin keccak.low → F128) (outputs : NativeOutputs keccak)

/-- **What the native chain returns**: the RAM draw, and the claims that the routing pass hands
to the cycle reduction (`RoutedClaims`,
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:447-451`). -/
structure NativeRouted where
  /-- The RAM endpoints with their coefficients. -/
  draw : KeccakRamDraw
  /-- The routed claims, in Rust's order. -/
  routed : List (RoutedClaim keccak)

/-- **The RAM draw at the routing pass's endpoints, with the pass's routed claims.** The
endpoints are `ramEndpoints` at the openings the pass reads (`routingEndpoints_eq`). Coefficient
`i` is entry `i` of the drawn vector of `2 + n` values, cast along `ramEndpoints_length`. The
routed claims are `routedOf` at the same openings. Without a middle opening there is no draw:
Rust has failed already (`crates/binary-jolt-verifier/src/stages/link/keccak.rs:336-341`). -/
def ramDrawOf (claims : Claims (gkrShape keccak) F128) (targets : SplitTargets keccak)
    (c : Fin (2 + keccak.partitions.length) → F128) : Option (NativeRouted keccak) :=
  (routingOpenings keccak claims targets).map fun r =>
    ⟨⟨ramEndpoints keccak tables low outputs r,
      fun i => c (Fin.cast (ramEndpoints_length keccak tables low outputs r) i)⟩,
      routedOf targets outputs r⟩

/-- **The RAM draw, then the drop.** It is `Piop.Keccak.Link.keccakRamDraw` of `2 + n`
coefficients, whose output becomes `ramDrawOf`, and its final step keeps the host's data and
drops the GKR tables `T`.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:106` (`RoutedClaims::register_ram`) -/
def ramDrop (T : OracleBundle) (claims : Claims (gkrShape keccak) F128)
    (targets : SplitTargets keccak) :
    Choreo .oracle (.base (O.sum T)) O Unit Unit (Option (NativeRouted keccak))
      (keccakRamProtocolSpec (2 + keccak.partitions.length)) :=
  .challenge _ fun c =>
    Choreo.done (ramDrawOf keccak tables low outputs claims targets c) (OracleMap.fst O T)

/-- The protocol of the chain: the routing, the statement, the GKR, the finish, then the RAM
draw. -/
abbrev nativeChainSpec (params : Params F128) : OracleProtocolSpec :=
  PFunctor.FreeM.append (keccakRoutingProtocolSpec keccak) fun _ =>
    PFunctor.FreeM.append (keccakStatementProtocolSpec keccak) fun _ =>
      PFunctor.FreeM.append (keccakGkrProtocolSpec params (gkrShape keccak)) fun _ =>
        PFunctor.FreeM.append (keccakFinishProtocolSpec keccak) fun _ =>
          keccakRamProtocolSpec (2 + keccak.partitions.length)

variable (params : Params F128)

/-- Every challenge of the chain is a uniform draw, given a uniform sampler of the GKR's product
points. -/
instance nativeChainSpec_uniform [SampleableType params.productPoints] :
    Choreo.HasUniformChallenges (nativeChainSpec keccak params) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- **The native Keccak chain on the host's data.** The verifier draws the low instance
coordinates (`routingStep`); the prover sends the outputs (`honestOutputs` gives the honest ones)
and the verifier draws the partition coordinate (`statementStep`). The GKR runs from the native
statement on the tables `view` reads (`gkrOnHost`), the finish reads and checks the split values
(`honestSplit` gives the honest ones), and `ramDrop` draws the RAM coefficients and drops the GKR
tables.
`crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs:121-130` (`verify_stream`),
`crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs:137-151`
(`verify_native_stream`, `register_ram`) -/
def nativeChain (view : OracleMap O (keccakTables (gkrShape keccak) F128))
    (tables : Fin keccak.partitions.length → RecordTable)
    (honestOutputs : (Fin keccak.low → F128) → O.Data → NativeOutputs keccak)
    (honestSplit : Claims (gkrShape keccak) F128 →
      (O.sum (keccakTables (gkrShape keccak) F128)).Data → SplitTargets keccak)
    [SampleableType params.productPoints] :
    Choreo .oracle (.base O) O Unit Unit (Option (NativeRouted keccak))
      (nativeChainSpec keccak params) :=
  (routingStep (O := O) keccak).bind fun low =>
    (statementStep keccak low honestOutputs).bind fun r =>
      (gkrOnHost params (gkrShape keccak) view (nativeStatement keccak low r.2 r.1)).bind
        fun claims =>
          (finishScript keccak claims _ (honestSplit claims)).bind fun targets =>
            ramDrop keccak tables low r.1 _ claims targets

/-- **The chain is exactly priced by the native rows, then the RAM row.** The premise `points`
is that of `keccakNative_exactlyPricedBy`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:174-178` (`read_body`) -/
theorem nativeChain_exactlyPricedBy (points : 1 < params.productPoints.card) :
    ExactlyPricedBy (keccak.nativeEvents ++ keccak.ramEvents) (nativeChainSpec keccak params) := by
  rw [nativeEvents_eq]
  simp only [List.append_assoc]
  exact ExactlyPricedBy.append (keccakRouting_exactlyPricedBy keccak) fun _ =>
    ExactlyPricedBy.append (keccakStatement_exactlyPricedBy keccak) fun _ =>
      ExactlyPricedBy.append (keccakGkr_exactlyPricedBy params points keccak) fun _ =>
        ExactlyPricedBy.append (keccakFinish_exactlyPricedBy keccak) fun _ =>
          keccakRam_exactlyPricedBy keccak

variable {keccak} in
/-- **The RAM draw closes the router's sum**: the chain drew, and the two Keccak RAM gathers of
the draw have residuals that sum with `other` to zero on the data `d`. -/
def RamDrawCloses {M : OracleBundle} (logT : ℕ) (sources : RamSources M) (other : F128)
    (out : Option (NativeRouted keccak)) (d : M.Data) : Prop :=
  ∃ res : NativeRouted keccak, out = some res ∧
    RamGathersClose logT sources d res.draw.endpoints other res.draw.coefficients

/-- The RAM step at any count equal to the endpoint count, with any routed claims. -/
theorem ramDrop_checked_of_eq {T : OracleBundle} (logT : ℕ) (r : RamOpenings keccak)
    (routed : List (RoutedClaim keccak))
    (sources : RamSources (O.sum T)) (other : F128) (m : (O.sum T).Data) {count : ℕ}
    (h : (ramEndpoints keccak tables low outputs r).length = count)
    {err : Router.Slots.Errors (keccakRamProtocolSpec count)}
    (price : err ⟨.inl ⟨⟩, rfl⟩ = (Fintype.card F128 : ℝ≥0∞)⁻¹) :
    Checked (.challenge (Fin count → F128) fun c => Choreo.done
        (some (⟨⟨ramEndpoints keccak tables low outputs r, fun i => c (Fin.cast h i)⟩,
          routed⟩ : NativeRouted keccak)) (OracleMap.fst O T)) m
      (∀ e ∈ ramEndpoints keccak tables low outputs r, e.residual sources m = 0)
      (fun out _ => RamDrawCloses logT sources other out m) err := by
  subst h
  refine ramGathers_checked logT keccak tables low outputs r sources m other price fun c => ?_
  by_cases close : RamGathersClose logT sources m (ramEndpoints keccak tables low outputs r) other c
  · exact Checked.of_holds close
  · refine Checked.impossible fun _ ⟨res, eq, closes⟩ => close ?_
    cases eq
    exact closes

/-- **The RAM step is certified at its ledger row.** At a checked split, if some endpoint of the
routing pass does not close, the router's sum closes at the drawn coefficients for at most a
$1/q$ share of them.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:167` (`register_port_gathers`) -/
theorem ramDrop_checked {T : OracleBundle} (logT : ℕ) {claims : Claims (gkrShape keccak) F128}
    (split : CheckedSplit keccak claims) (sources : RamSources (O.sum T)) (other : F128)
    (m : (O.sum T).Data) :
    Checked (ramDrop keccak tables low outputs T claims split.targets) m
      (∀ e ∈ ramEndpoints keccak tables low outputs (checkedOpenings keccak claims split),
        e.residual sources m = 0)
      (fun out _ => RamDrawCloses logT sources other out m)
      (ledgerError keccak.ramEvents (keccakRamProtocolSpec (2 + keccak.partitions.length))) := by
  unfold ramDrop ramDrawOf
  rw [routingOpenings_checked keccak split]
  exact ramDrop_checked_of_eq keccak tables low outputs logT _ _ sources other m _
    (ramEvents_rootError keccak)

/-- **The GKR on the host's data keeps the host's data and the viewed tables.** The Keccak GKR
reads its tables and hands them on unchanged (`keccakGkr_keepsData`), so its run on the host's
data ends with the host's data beside the tables it viewed.
`crates/binary-jolt-keccak-gkr/src/verify.rs:241` (`verify`, which reads the tables only through
openings) -/
theorem gkrOnHost_keepsTables [SampleableType params.productPoints]
    (view : OracleMap O (keccakTables (gkrShape keccak) F128))
    (claim : OutputClaim (gkrShape keccak) F128) (d : O.Data) (tr) :
    ((gkrOnHost params (gkrShape keccak) view claim).eval d tr).2.2 = (d, view.f d) := by
  rw [gkrOnHost, eval_alongsideView, keccakGkr_keepsData params _ claim (view.f d) tr]
  rfl

/-- **True RAM equations make the GKR's boundary openings true on the host's data (unproved).**
At a checked split, if every endpoint of the routing pass closes on the RAM sources of the host's
data `d` beside its viewed tables, the GKR claims hold on the tables `view` reads from `d`.

Its boundary half is proved from named premises:
`Piop.Keccak.Link.CheckedSplit.boundaryHolds_of_routed` gives
`claims.BoundaryHolds (g.checkpointStates base)` for committed records `g`, from true routed
checkpoint claims and from each input target being segment 0's value of `base`. What no module
proves: (1) the viewed starts `(view.f d).start` are `g.checkpointStates base` for the records
`g` committed in `d`, with segment 0 of `base` the records' input words; (2) closed pre-state
endpoints then give each input target as that segment 0 value
(`crates/binary-jolt-verifier/src/stages/link/keccak/ram.rs:72-110`); (3) closed post-state
endpoints and true output flag claims give the output opening on `outputTable`
(`crates/binary-jolt-verifier/src/stages/link/keccak.rs:430-446`). The routed
claims are an output of `nativeChain` (`NativeRouted.routed`), and the opening stage certifies
them later. -/
def RamCertifiesBoundary (view : OracleMap O (keccakTables (gkrShape keccak) F128))
    (sources : RamSources (O.sum (keccakTables (gkrShape keccak) F128))) (d : O.Data) : Prop :=
  ∀ (claims : Claims (gkrShape keccak) F128) (split : CheckedSplit keccak claims),
    (∀ e ∈ ramEndpoints keccak tables low outputs (checkedOpenings keccak claims split),
      e.residual sources (d, view.f d) = 0) →
    claims.Holds (view.f d).start (view.f d).outputs

/-- **The errors of the chain after the statement**: the GKR's, none for the finish, then the RAM
row's. -/
abbrev afterStatementError : Router.Slots.Errors
    (PFunctor.FreeM.append (keccakGkrProtocolSpec params (gkrShape keccak)) fun _ =>
      PFunctor.FreeM.append (finishSpec keccak) fun _ =>
        keccakRamProtocolSpec (2 + keccak.partitions.length)) :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (keccakGkrProtocolSpec params (gkrShape keccak))
    (fun _ => PFunctor.FreeM.append (finishSpec keccak) fun _ =>
      keccakRamProtocolSpec (2 + keccak.partitions.length))
    (keccakGkrRoundError params (gkrShape keccak)) fun _ =>
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (finishSpec keccak)
        (fun _ => keccakRamProtocolSpec (2 + keccak.partitions.length)) (fun _ => 0)
        fun _ => ledgerError keccak.ramEvents
          (keccakRamProtocolSpec (2 + keccak.partitions.length))

/-- **The chain after the statement is certified.** Fix the low and partition draws and the
outputs, so the native statement `claim` is fixed. If `claim` is false on the tables viewed from
`d`, a run of the GKR, the finish and the RAM step passes every check and closes the router's
sum only after a bad challenge. The errors are the GKR's, none for the finish, then $1/q$ at the
RAM draw.

The premises: the packing is correct and the word tail is defined (`keccakGkr_rbrSound`), and
true RAM equations make the boundary openings true on `d` (`RamCertifiesBoundary`). -/
theorem afterStatement_checked [SampleableType params.productPoints]
    (hcorrect : params.rmfe.Correct)
    (htail : params.WordTailDefined) (view : OracleMap O (keccakTables (gkrShape keccak) F128))
    (claim : OutputClaim (gkrShape keccak) F128)
    (honestSplit : Claims (gkrShape keccak) F128 →
      (O.sum (keccakTables (gkrShape keccak) F128)).Data → SplitTargets keccak)
    (logT : ℕ) (sources : RamSources (O.sum (keccakTables (gkrShape keccak) F128)))
    (other : F128) (d : O.Data)
    (bridge : RamCertifiesBoundary keccak tables low outputs view sources d) :
    Checked ((gkrOnHost params (gkrShape keccak) view claim).bind fun claims =>
        (finishScript keccak claims _ (honestSplit claims)).bind fun targets =>
          ramDrop keccak tables low outputs _ claims targets)
      d (claim.Holds params (view.f d).start (view.f d).outputs)
      (fun out _ => RamDrawCloses logT sources other out (d, view.f d))
      (afterStatementError keccak params) := by
  refine Checked.bind_of_accepts (RunsGkr.checked params _ view hcorrect htail
    (gkrOnHost_runs params (gkrShape keccak) view claim) d) fun tr _ => ?_
  rw [gkrOnHost_keepsTables keccak params view claim d tr]
  refine finishScript_bind_checked fun split => ?_
  exact (ramDrop_checked keccak tables low outputs logT split sources other _).weaken
    (bridge _ split) fun _ _ h => h

/-- **The native Keccak chain is certified from a correct Keccak trace.** If the tables viewed
from `d` are not a correct Keccak trace, a run of the whole chain passes every check and closes
the router's sum only after a bad challenge: a bad low draw (at most $L/q$ of the routing row's
$2L/q$), a bad top draw (at most $T/q$ of the statement row's $2T/q$), a bad GKR challenge, or a
bad RAM draw ($1/q$). The errors are the routing and statement rows, then those of
`afterStatement_checked`.

The premises: distinct words have distinct packed values, the packing is correct and the word
tail is defined (`keccakGkr_rbrSound`), and true RAM equations make the boundary openings true on
`d` at every low draw and outputs (`RamCertifiesBoundary`).
`crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs:121-130` (`verify_stream`) -/
theorem nativeChain_checked [SampleableType params.productPoints]
    (hwords : params.WordsInjective) (hcorrect : params.rmfe.Correct)
    (htail : params.WordTailDefined) (view : OracleMap O (keccakTables (gkrShape keccak) F128))
    (honestOutputs : (Fin keccak.low → F128) → O.Data → NativeOutputs keccak)
    (honestSplit : Claims (gkrShape keccak) F128 →
      (O.sum (keccakTables (gkrShape keccak) F128)).Data → SplitTargets keccak)
    (logT : ℕ) (sources : RamSources (O.sum (keccakTables (gkrShape keccak) F128)))
    (other : F128) (d : O.Data)
    (bridge : ∀ low outputs, RamCertifiesBoundary keccak tables low outputs view sources d) :
    Checked (nativeChain keccak params view tables honestOutputs honestSplit) d
      (ChainHolds (gkrShape keccak) (view.f d).start (view.f d).outputs)
      (fun out _ => RamDrawCloses logT sources other out (d, view.f d))
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (keccakRoutingProtocolSpec keccak) _
        (ledgerError keccak.routingEvents (keccakRoutingProtocolSpec keccak)) fun _ =>
          combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (keccakStatementProtocolSpec keccak) _
            (ledgerError keccak.statementEvents (keccakStatementProtocolSpec keccak)) fun _ =>
              afterStatementError keccak params) := by
  refine Checked.bind_of_accepts (routingStep_checked keccak params hwords view d)
    fun trLow _ => ?_
  refine Checked.bind_of_accepts (statementStep_checked keccak params view _ honestOutputs d)
    fun trStatement _ => ?_
  exact afterStatement_checked keccak tables _ _ params hcorrect htail view _ honestSplit logT
    sources other d (bridge _ _)

end BinaryJoltQed.Piop.Composition.Full.Spine
