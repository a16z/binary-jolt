import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.Inputs
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.RouteFreePortBatch

/-!
# The host scripts ignore the route

The hosted half's host batches run the host scripts (`hostedBatches`) at the instance
`(route, statement)`. The route steers only the honest prover, so the batches must have the same
public part at every route (`HostBatches.RouteFree`). This file proves that law for the
batches from facts about the scripts' fields (`HostScripts.RouteFree`).

The library scripts (`reduce.cycles`, `crossing.weights`, `product.reads`, `open.columns`,
`keccak.finish`, `bigint.registration`, `router.slots`, `router.cycles`,
`pointer.certificate` and the read batch of `memory.read`) are route-free once the readers that
hand them their inputs read only the statement: they are the readers' fields of
`HostScripts.RouteFree`. Rust's verifier stages read the statement and the transcript, never the
prover's hidden choices (`crates/binary-jolt-verifier/src/verifier.rs:78-100`, `verify_body`).

The start value, the closing script and the stages that are typed only by their segments
(`SegmentScripts`) are inputs, so the law is asked of them as it stands: the start value does
not read the route, and every script has the same public part at every route.

## Main definitions

* `Schedule.ReadsStatement`: a reader of the instance that ignores the route.
* `Schedule.PublicIgnoresRoute`: a script whose public part ignores the route.
* `Schedule.SegmentScripts.RouteFree`: every script of a stage's segments ignores the route.
* `HostScripts.RouteFree`: the facts about the host scripts' fields that the law reads.

## Main results

* `Schedule.Step.routeFree_ofScript_of_public`, `Schedule.Step.routeFree_checkIf`: a script and
  a check that ignore the route are route-free.
* `routerSlotsStep_routeFree`: the slot step is route-free when its readers are.
* `HostScripts.stage_routeFree`, `hostedBatches_routeFree`: every stage, and the host batches.
* `HostedInputs.batches_routeFree`: the hosted half's batches are route-free.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Full (FullShape)
open Spec.Full.Epoch1 (Shape)
open Schedule
open Schedule.SlotHandoff (PrefixHandoff)
open Router.Slots.Virtual (RoutedGather)

namespace Schedule

variable {R J : Type} {B : OracleBundle} {σ : Type}

/-- **A reader of the instance that ignores the route**: at a route and a statement it gives
what it gives at any other route and that statement. -/
def ReadsStatement {α : Type*} (f : R × J → α) : Prop :=
  ∀ (r r' : R) (j : J), f (r, j) = f (r', j)

/-- **A script whose public part ignores the route.** Its prover messages may read the route;
its challenges, checks and results do not. -/
def PublicIgnoresRoute {Y : Type} {p : OracleProtocolSpec}
    (script : R × J → σ → Choreo .oracle (.base B) B Unit Unit Y p) : Prop :=
  ∀ (r r' : R) (j : J) (x : σ), (script (r, j) x).toPublic = (script (r', j) x).toPublic

/-- A script that reads the instance through a reader of the statement ignores the route. -/
theorem ReadsStatement.publicIgnoresRoute {Y : Type} {p : OracleProtocolSpec}
    {script : R × J → σ → Choreo .oracle (.base B) B Unit Unit Y p}
    (h : ReadsStatement script) : PublicIgnoresRoute script :=
  fun r r' j x => by rw [h r r' j]

/-- **A script stage whose public part ignores the route is route-free.** The merge does not
read the route, so the stage at two routes runs scripts with the same public part before rests
with the same public part. -/
theorem Step.routeFree_ofScript_of_public {Y : Type} (p : OracleProtocolSpec)
    [u : Choreo.HasUniformChallenges p]
    (script : R × J → σ → Choreo .oracle (.base B) B Unit Unit Y p) (merge : σ → Y → σ)
    (h : PublicIgnoresRoute script) :
    (Step.ofScript p script merge : Step (R × J) B σ).RouteFree := by
  intro r r' j x q k k' hk
  change ((script (r, j) x).bind fun y => k (merge x y)).toPublic =
    ((script (r', j) x).bind fun y => k' (merge x y)).toPublic
  rw [Choreo.toPublic_bind, Choreo.toPublic_bind, h r r' j x]
  simp only [hk]

/-- **A check that reads only the statement is route-free.** -/
theorem Step.routeFree_checkIf (on : Bool) (name : String) {ok : R × J → σ → Bool}
    (h : ReadsStatement ok) : (Step.checkIf on name ok : Step (R × J) B σ).RouteFree := by
  intro r r' j x q k k' hk
  change (if on then Choreo.check name (ok (r, j) x) (k x) else k x).toPublic =
    (if on then Choreo.check name (ok (r', j) x) (k' x) else k' x).toPublic
  rw [h r r' j]
  cases on
  · exact hk x
  · simp only [ite_true, Choreo.check, Choreo.toPublic, hk x]

/-- **Every script of a stage's segments has a public part that ignores the route.** -/
def SegmentScripts.RouteFree :
    {segs : List (List Ledger.Full.Event × OracleProtocolSpec)} →
      SegmentScripts (R × J) B σ segs → Prop
  | [], _ => True
  | _ :: _, (x, xs) => PublicIgnoresRoute x.script ∧ SegmentScripts.RouteFree xs

/-- **The step of a stage's segment scripts is route-free** when each script is. -/
theorem SegmentScripts.step_routeFree :
    {segs : List (List Ledger.Full.Event × OracleProtocolSpec)} →
      (xs : SegmentScripts (R × J) B σ segs) → xs.RouteFree → xs.step.RouteFree
  | [], _, _ => Step.routeFree_pass
  | _ :: _, (x, xs), ⟨hx, hxs⟩ =>
    Step.RouteFree.andThen (a := x.step)
      (Step.routeFree_ofScript_of_public (u := x.uniform) _ x.script x.merge hx)
      (SegmentScripts.step_routeFree xs hxs)

end Schedule

variable {R J σ : Type} {B : OracleBundle}

/-- **The slot step is route-free** when the cycle join stage's readers of the outer output and
the gather draw, and the handoff's readers of the lane pair and the mix, read only the
statement. Each of its three scripts reads the instance only through them.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:153-189` (`verify_inputs`) -/
theorem routerSlotsStep_routeFree (closing : Bool) (gathers : List (RoutedGather B))
    {d : CycleJoinStage (R × J) B σ} (p : PrefixHandoff d) (setPre : σ → d.link.Pre → σ)
    (setNative : σ → Router.Slots.Output ⟨d.view.logT⟩ → σ)
    (outer : ReadsStatement d.outerOf) (sigma : ReadsStatement d.sigmaOf)
    (lambdas : ReadsStatement d.lambdasOf) (lanes : ReadsStatement p.lanesOf)
    (mix : ReadsStatement p.mixOf) :
    (routerSlotsStep closing gathers p setPre setNative).RouteFree := by
  cases closing
  · cases gathers
    · exact Step.routeFree_ofScript_of_public _ _ _ fun r r' j x => by rw [outer r r' j]
    · exact Step.routeFree_ofScript_of_public _ _ _ fun r r' j x => by
        rw [outer r r' j, sigma r r' j, lambdas r r' j]
  · exact Step.routeFree_ofScript_of_public _ _ _ fun r r' j x => by
      change (p.handoff.rounds (d.outerOf (r, j) x) (d.sigmaOf (r, j) x) (d.lambdasOf (r, j) x)
          (p.lanesOf (r, j) x) (p.mixOf (r, j) x)).toPublic =
        (p.handoff.rounds (d.outerOf (r', j) x) (d.sigmaOf (r', j) x) (d.lambdasOf (r', j) x)
          (p.lanesOf (r', j) x) (p.mixOf (r', j) x)).toPublic
      rw [outer r r' j, sigma r r' j, lambdas r r' j, lanes r r' j, mix r r' j]

variable {s : Shape} {full : FullShape} {red : ReductionInputs} {w : StageWires s}

/-- **The facts about the host scripts' fields that the route-free law reads.**

* The readers that hand the library scripts their inputs read only the statement: the cycle
  reduction's input claims, the opening's input, the Keccak finishing check, the class checks of
  the Xbigint registration, the join's outer output and gather draw, the handoff's lane pair and
  mix, the certificate's cycle point and record input, and the read batch's input claims.
* The start value does not read the route.
* Every script of a stage typed by its segments, and the closing script, has the same public
  part at every route: these stages are inputs, so the law is asked of them as it stands.

Unproved: every field of `HostScripts` is an input. Rust's verifier stages read the statement
and the transcript only. `crates/binary-jolt-verifier/src/verifier.rs:78-100` (`verify_body`) -/
structure HostScripts.RouteFree (h : HostScripts (R × J) σ s full red w) : Prop where
  /-- The start value does not read the route. -/
  start : ReadsStatement h.start
  /-- The cycle reduction's input claims read only the statement. -/
  cyclesInput : ReadsStatement h.cyclesInput
  /-- The opening's input reads only the statement. -/
  openingInput : ReadsStatement h.openingInput
  /-- The Keccak finishing check reads only the statement. -/
  keccakFinish : ReadsStatement h.keccakFinish
  /-- The Xbigint registration's class checks read only the statement. -/
  registrationClassesOk : ReadsStatement h.registrationClassesOk
  /-- The join's outer output reads only the statement. -/
  joinOuter : ReadsStatement h.join.outerOf
  /-- The join's gather draw $\sigma$ reads only the statement. -/
  joinSigma : ReadsStatement h.join.sigmaOf
  /-- The join's gather draw $\lambda$ reads only the statement. -/
  joinLambdas : ReadsStatement h.join.lambdasOf
  /-- The handoff's lane pair reads only the statement. -/
  slotsLanes : ReadsStatement h.slots.lanesOf
  /-- The handoff's mix reads only the statement. -/
  slotsMix : ReadsStatement h.slots.mixOf
  /-- The certificate's cycle point reads only the statement. -/
  certificateCyclePoint : ReadsStatement h.certificateCyclePoint
  /-- The certificate's record input reads only the statement. -/
  certificateInput : ReadsStatement h.certificateInput
  /-- The read batch's input claims read only the statement. -/
  readInput : ReadsStatement h.readInput
  /-- The front's scripts without Xbigint ignore the route. -/
  mFront : h.mFront.RouteFree
  /-- The front's scripts with Xbigint ignore the route. -/
  bigintFront : h.bigintFront.RouteFree
  /-- The native Keccak scripts ignore the route. -/
  keccakNative : h.keccakNative.RouteFree
  /-- The Keccak RAM scripts ignore the route. -/
  keccakRam : h.keccakRam.RouteFree
  /-- The outer scripts ignore the route. -/
  spartanOuter : h.spartanOuter.RouteFree
  /-- M's registration scripts ignore the route. -/
  mRegistration : h.mRegistration.RouteFree
  /-- The product registration scripts ignore the route. -/
  productRegistration : h.productRegistration.RouteFree
  /-- The crossing values' scripts ignore the route. -/
  crossingValues : h.crossingValues.RouteFree
  /-- The Xbigint record scripts ignore the route. -/
  bigintRecords : h.bigintRecords.RouteFree
  /-- The coverage scripts ignore the route. -/
  coverage : h.coverage.RouteFree
  /-- The memory stream's scripts ignore the route. -/
  memoryStream : h.memoryStream.RouteFree
  /-- The bytecode challenge scripts ignore the route. -/
  bytecodeChallenges : h.bytecodeChallenges.RouteFree
  /-- The Keccak record scripts ignore the route. -/
  keccakRecords : h.keccakRecords.RouteFree
  /-- The product preparation scripts ignore the route. -/
  productPreparation : h.productPreparation.RouteFree
  /-- The bytecode batch's scripts ignore the route. -/
  memoryBytecode : h.memoryBytecode.RouteFree
  /-- The sheet fold's scripts ignore the route. -/
  sheetFold : h.sheetFold.RouteFree
  /-- The trace opening's scripts ignore the route. -/
  traceOpening : h.traceOpening.RouteFree
  /-- The auxiliary opening's scripts ignore the route. -/
  auxiliaryOpening : h.auxiliaryOpening.RouteFree
  /-- The advice opening's scripts ignore the route. -/
  adviceOpening : h.adviceOpening.RouteFree
  /-- The closing script has the same public part at every route. -/
  finish : ∀ (r r' : R) (j : J) (x : σ),
    (h.finish (r, j) x).toPublic = (h.finish (r', j) x).toPublic

namespace HostScripts

variable {h : HostScripts (R × J) σ s full red w}

/-- **Every stage of the host scripts is route-free**, from the facts about their fields. -/
theorem stage_routeFree (hr : h.RouteFree) (st : Stage) : (h.stage st).RouteFree := by
  cases st
  case reduceCycles =>
    exact Step.routeFree_ofScript_of_public _ _ _ fun r r' j x => by rw [hr.cyclesInput r r' j]
  case crossingWeights =>
    exact Step.routeFree_ofScript_of_public (u := Integer.Bridge.drawUniformChallenges _) _ _ _
      fun _ _ _ _ => rfl
  case productReads =>
    exact Step.routeFree_ofScript_of_public
      (u := Integer.Bridge.productRoundsUniformChallenges _) _ _ _ fun _ _ _ _ => rfl
  case columnOpening =>
    exact Step.routeFree_ofScript_of_public _ _ _ fun r r' j x => by rw [hr.openingInput r r' j]
  case keccakFinish => exact Step.routeFree_checkIf _ _ hr.keccakFinish
  case bigintRegistration =>
    change (registrationStep full.bigint h.registrationClassesOk h.registrationMerge).RouteFree
    unfold registrationStep
    split
    · exact Step.routeFree_ofScript_of_public _ _ _ fun r r' j x => by
        rw [hr.registrationClassesOk r r' j]
    · exact Step.routeFree_pass
  case routerSlots =>
    exact routerSlotsStep_routeFree _ _ _ _ _ hr.joinOuter hr.joinSigma hr.joinLambdas
      hr.slotsLanes hr.slotsMix
  case routerCycles => exact Step.routeFree_ofScript_of_public _ _ _ fun _ _ _ _ => rfl
  case pointerCertificate =>
    change (pointerCertificateStep w.bridge w.certificate full.base.reserved
      h.certificateCyclePoint h.certificateInput h.certificateMerge).RouteFree
    unfold pointerCertificateStep
    split
    · exact Step.routeFree_ofScript_of_public _ _ _ fun r r' j x => by
        rw [hr.certificateCyclePoint r r' j, hr.certificateInput r r' j]
    · exact Step.routeFree_ofScript_of_public _ _ _ fun r r' j x => by
        rw [hr.certificateInput r r' j]
  case memoryRead =>
    exact Step.RouteFree.andThen
      (Step.routeFree_ofScript_of_public
        (u := Memory.Read.pairUniformChallenges _ w.read.logKRam w.read.logT) _ _ _
        fun r r' j x => by rw [hr.readInput r r' j])
      (SegmentScripts.step_routeFree _ hr.memoryStream)
  case commit | memoryImage | adviceReduction | memoryValue | portParameters | finish =>
    exact Step.routeFree_pass
  case mFront => exact SegmentScripts.step_routeFree _ hr.mFront
  case bigintFront => exact SegmentScripts.step_routeFree _ hr.bigintFront
  case keccakNative => exact SegmentScripts.step_routeFree _ hr.keccakNative
  case keccakRam => exact SegmentScripts.step_routeFree _ hr.keccakRam
  case spartanOuter => exact SegmentScripts.step_routeFree _ hr.spartanOuter
  case mRegistration => exact SegmentScripts.step_routeFree _ hr.mRegistration
  case productRegistration => exact SegmentScripts.step_routeFree _ hr.productRegistration
  case crossingValues => exact SegmentScripts.step_routeFree _ hr.crossingValues
  case bigintRecords => exact SegmentScripts.step_routeFree _ hr.bigintRecords
  case coverage => exact SegmentScripts.step_routeFree _ hr.coverage
  case bytecodeChallenges => exact SegmentScripts.step_routeFree _ hr.bytecodeChallenges
  case keccakRecords => exact SegmentScripts.step_routeFree _ hr.keccakRecords
  case productPreparation => exact SegmentScripts.step_routeFree _ hr.productPreparation
  case memoryBytecode => exact SegmentScripts.step_routeFree _ hr.memoryBytecode
  case sheetFold => exact SegmentScripts.step_routeFree _ hr.sheetFold
  case traceOpening => exact SegmentScripts.step_routeFree _ hr.traceOpening
  case auxiliaryOpening => exact SegmentScripts.step_routeFree _ hr.auxiliaryOpening
  case adviceOpening => exact SegmentScripts.step_routeFree _ hr.adviceOpening

end HostScripts

/-- **The host batches of the host scripts are route-free**: the start value and the closing
script by `HostScripts.RouteFree`, and each stage by `HostScripts.stage_routeFree`, the plain
`memory.bytecode` stage included. -/
theorem hostedBatches_routeFree {h : HostScripts (R × J) σ s full red w} (hr : h.RouteFree) :
    (hostedBatches h).RouteFree where
  start := hr.start
  step st := by
    have same : (hostedBatches h).hostStep st = h.stage st := by cases st <;> rfl
    rw [same]
    exact HostScripts.stage_routeFree hr st
  close := hr.finish

/-- **The hosted half's batches are route-free** when its host scripts are at every shape. -/
theorem HostedInputs.batches_routeFree (h : HostedInputs) (hr : ∀ s, (h.scripts s).RouteFree)
    (s : Shape) : (h.batches s).RouteFree :=
  hostedBatches_routeFree (hr s)

end BinaryJoltQed.Piop.Composition.Full
