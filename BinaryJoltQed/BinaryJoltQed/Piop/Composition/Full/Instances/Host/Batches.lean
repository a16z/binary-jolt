import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Pricing
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Scripts
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.JoinSteps
import BinaryJoltQed.Piop.Openings.Defs.Protocol
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Protocol

/-!
# The host batches of the host layout

`FullProtocolParts.HostedAt` fixes the wire of every body stage and the pricing of its segments,
not what the stage checks. This file gives the host's stages as verifier scripts at the host
layout `hostedLayout`, so that the wires hold by construction and the scripts are the library's
where the library has one over the committed oracles.

## The stages that run a library script

* `reduce.cycles`: the cycle reduction `Reduce.Cycles.reduceCycles` at the layout's table view
  and batch shape. Certificate: `Reduce.Cycles.reduceCycles_round_by_round_sound`, and at the
  joint draw `Schedule.HostBatches.reduceCycles_spanCheckedAt`.
* `crossing.weights`: the vector draw `Integer.Bridge.drawVector` of one weight per crossing
  family. No certificate on its own; `JoinHost.afterBatch_rbrSoundness` covers it inside the
  phase after the cycle batch.
* `product.reads`: the product rounds `Integer.Bridge.productRounds` over the products' reads,
  covered by `JoinHost.afterBatch_rbrSoundness` in the same way.
* `open.columns`: the column opening `Openings.openColumns` at the layout's table view. Its
  soundness is `Openings.configured_opening_round_by_round_sound` for the configured opening,
  whose wire is this one when the family endpoint is deferred.
* `keccak.finish`: a named check with no move.
* `bigint.registration`: the Xbigint registration `Spine.BigintParts.registrationExchange`
  (`registrationStep`). Certificate: `Spine.BigintParts.registration_checked`.
* `pointer.certificate`: M's record preparation `Integer.Bridge.prepareRecords`, or the coverage
  check `Integer.Bridge.emptyRecordPreparation` without an M reservation
  (`pointerCertificateStep`).
* `router.slots`: the epoch-1 slot batch of the scripts' prefix handoff at their cycle join
  stage (`routerSlotsStep`): the 17 rounds after a closing gather, the lane pair, the mix and the
  handoff's rounds with a gather read, and the native batch `Router.Slots.Virtual.nilProtocol`
  with none. Certificates at the rows `FullShape.routerSlotsRows`, one per case:
  `routerSlotsStep_checkedAt_closing`, `routerSlotsStep_checkedAt_open` and
  `routerSlotsStep_checkedAt_native` (`Full/Instances/Host/RouterSlots.lean`).
* `router.cycles`: the configured cycle join of the scripts' cycle join stage at the statement
  that the slot batch's stored output gives (`Schedule.JoinSlots.joinStep`). Its wire is the
  layout's when the join's wire is the configured cycle batch's (`joinWire`). Certificate:
  `Schedule.JoinSlots.joinStep_checkedAt`.
* `memory.read`, its read batch: `Memory.Read.pairPortProtocol` at the layout's port plan
  (`pairReadStep`). The image, advice and value batches stay inputs.

## The stages kept as inputs

Each of the following has a wire in the layout but no library script over the committed oracles
at that wire. `HostScripts` takes its scripts as a named field whose type is the stage's
segments (`SegmentScripts`), so the field fixes the wire and leaves the checks free: `m.front`,
`bigint.front`, `keccak.native`, `keccak.ram`, `spartan.outer`, `m.registration`,
`product.registration`, `crossing.values`, `bigint.records`,
`coverage`, the image, advice and value batches of `memory.read`, `bytecode.challenges`,
`keccak.records`, `product.preparation`, `memory.bytecode`, `sheet.fold`, `trace.opening`,
`auxiliary.opening`, `advice.opening`, and the closing script `finish`.

### The library script of each stage kept as an input

Paths are under `Piop/`. "Any bundle" means the script takes any oracle bundle, so it runs over
`committedBundle s` with no map. `Choreo.mapBundle` only remaps a script's input oracles, so a
mapped script also needs `Integer.keepOracles` to end on `committedBundle s`
(`Integer/Defs/Single.lean:51`). The only map out of `committedBundle s` is `sheetMap s`
(`Composition/Full/PlainVerifier.lean:55`). No stage lacks only a bundle map.

Each entry gives the stage, the library script, the bundle it runs over and what stops it.

* `m.front`, `bigint.front`: `Integer.fullBitzFront`, `Integer/Exponent/Defs/Protocol.lean:249`;
  over `exponentOracles`; ends on the auxiliary oracle; no script without a forest or in shared
  ticks.
* `keccak.native`: `Piop.Keccak.keccakGkr` (GKR only), `Keccak/ArkLib/Reduction.lean:364`; over
  `keccakTables`; the Keccak tables are not committed oracles.
* `keccak.ram`: none; nearest `Integer.Bridge.drawVector`,
  `Integer/Bridge/Defs/Configured/Join.lean:551`; any bundle; wire length `2 + k` is not `n + 1`
  by definition.
* `spartan.outer`: `IndexedOuter.run`, `Composition/Proofs/Reduction/IndexedOuter.lean:133`; over
  `SheetBundle` through `sheetMap`. With no front, product or outer member, `indexedOuterScripts`
  gives the field. At every shape, `hostedOuterScripts` gives it from `Integer.Records.sparseDraw`
  and `Hosted.hostProtocol`, with the native part, the members and the input claims as inputs.
* `m.registration`: `Integer.Bridge.coverageProtocol`, `Integer/Bridge/Defs/Coverage.lean:155`; any
  bundle; dimensions agree only by proof; needs endpoint values.
* `product.registration`: `Spine.gatherDraws`, `Composition/Full/Spine/CarrylessSlots.lean:140`;
  any bundle; one product per run; spec differs from `challengesThen`.
* `crossing.values`: none; part of `RunSlots.exchange`; no separate script.
* `bigint.records`: `Integer.Bridge.bigintPrepare`, `Integer/Bridge/Defs/Configured/Join.lean:583`;
  any bundle; last draw is `F128`, the wire's `Fin 1 → F128`.
* `coverage`: inside `JoinHost.afterBatch`, `Integer/Bridge/Defs/Configured/Join.lean:906`; any
  bundle; fused with the other phases after the cycle batch.
* `memory.read` (rest): `MemoryStream.imageStep` and the advice and value steps,
  `Composition/Full/MemoryStream/Protocol.lean:219`; over the stream's oracles; needs a map to
  them and an upstream view.
* `bytecode.challenges`: none; inside `Memory.Bytecode.configuredProtocol`,
  `Memory/Bytecode/Defs/Configured.lean:368`; over `bitsOracle`; that script also runs the halt
  check and the rounds.
* `keccak.records`: none.
* `product.preparation`: `Spine.Gf.recordExchange`, `Composition/Full/Spine/Gf/Slots.lean:122`; any
  bundle; one product per run.
* `memory.bytecode`: `Schedule.scheduledPortBatchScript`,
  `Composition/Full/Defs/Schedule/PortBatchStage.lean:152`; any bundle; the wire is the free field
  `SegmentWires.portBatch`.
* `sheet.fold`: none.
* `trace.opening`: `Openings.directOpening`, `Openings/Defs/Protocol.lean:45`; any bundle; the
  alternative to `openColumns`, which the host runs.
* `auxiliary.opening`: `Openings.auxiliaryOpening`, `Openings/Defs/Protocol.lean:127`; over
  the auxiliary slot; the committed oracles hold no auxiliary oracle.
* `advice.opening`: none.

The stages whose rows the layout moves to another stage (`memory.image`, `advice.reduction`,
`memory.value`, `port.parameters`) and `commit`, whose trace commitment is the witness message,
are the empty step.

## Main definitions

* `Schedule.SegmentScript`, `Schedule.SegmentScripts`: scripts typed by their wires.
* `HostScripts`: the scripts of the host's stages at one shape.
* `HostScripts.stage`, `hostedBatches`, `hostedExtensions`: the stages as steps.

## Main results

* `hostedBatches_reductionBatchHasShape`: the stage `reduce.cycles` is the cycle reduction.
* `hostedBatches_wireIs`: every other body stage's wire is the layout's segments.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Full (FullShape)
open Reduce.Cycles (TableView BatchShape ConfiguredInput CyclesOutput reduceCycles
  reduceCyclesProtocolSpec)
open Spec.Full.Epoch1 (Shape LedgerInputParts)
open Integer.Bridge (RecordPreparationInput RecordPreparation)
open Memory.Read (ReadBits PortHooks PairReads PairReadInput PairReadOutput)
open Verifier.Transcript (F128)
open Schedule

namespace Schedule

variable {I : Type} {B : OracleBundle} {σ : Type}

/-- **A verifier script on the wire `p`.** It reads the instance and the carried value, runs on
`p` over the committed oracles `B`, keeps them, and returns a value of type `Out` that `merge`
folds into the carried value. -/
structure SegmentScript (I : Type) (B : OracleBundle) (σ : Type) (p : OracleProtocolSpec) where
  /-- The script's output. -/
  Out : Type
  /-- The script draws every challenge uniformly. -/
  uniform : Choreo.HasUniformChallenges p
  /-- The script at an instance and a carried value. -/
  script : I → σ → Choreo .oracle (.base B) B Unit Unit Out p
  /-- How the carried value takes the output. -/
  merge : σ → Out → σ

/-- **The script as a step.** -/
def SegmentScript.step {p : OracleProtocolSpec} (x : SegmentScript I B σ p) : Step I B σ :=
  Step.ofScript (u := x.uniform) p x.script x.merge

/-- **One script per segment**, each typed by its segment's wire. -/
def SegmentScripts (I : Type) (B : OracleBundle) (σ : Type) :
    List (List Ledger.Full.Event × OracleProtocolSpec) → Type 1
  | [] => PUnit
  | x :: xs => SegmentScript I B σ x.2 × SegmentScripts I B σ xs

/-- **The scripts of the segments, in order, as one step.** -/
def SegmentScripts.step :
    {segs : List (List Ledger.Full.Event × OracleProtocolSpec)} →
      SegmentScripts I B σ segs → Step I B σ
  | [], _ => Step.pass
  | _ :: _, (x, xs) => x.step.andThen (SegmentScripts.step xs)

/-- **The step of the segments' scripts has the segments' wires.** -/
theorem SegmentScripts.wireIs :
    {segs : List (List Ledger.Full.Event × OracleProtocolSpec)} →
      (xs : SegmentScripts I B σ segs) → xs.step.toRawStep.WireIs (segs.map Prod.snd)
  | [], _ => RawStep.wireIs_pass
  | y :: _, (x, xs) =>
    RawStep.WireIs.andThen (a := x.step.toRawStep) (ps := [y.2]) (fun _ => rfl)
      (SegmentScripts.wireIs xs)

end Schedule

/-- **The scripts of the host's stages at the shape `s`**, at the ledger shape `full`, the cycle
reduction's inputs `red` and the segment inputs `w` of the host layout. The instances have type
`I`, and each stage hands a value of type `σ` to the next.

The fields `cycles…`, `weights…`, `product…`, `opening…`, `registration…`, `join…`, `slots…`,
`certificate…` and `read…` give the library's scripts their inputs and say how they read the
carried value and fold their outputs into it. Every other field is the scripts of one stage that
has no library script at its wire, typed by the stage's segments (module docstring).
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
structure HostScripts (I σ : Type) (s : Shape) (full : FullShape) (red : ReductionInputs)
    (w : StageWires s) where
  /-- The value before the first stage. -/
  start : I → σ
  /-- The cycle reduction's input claims, read from the carried value.
  `crates/binary-jolt-verifier/src/verifier/openings.rs:40` (`reduce::verify_stream`) -/
  cyclesInput : I → σ → ConfiguredInput (red.view s) (red.shape s)
  /-- How the carried value takes the cycle reduction's output. -/
  cyclesMerge : σ → CyclesOutput (red.view s) (red.shape s) → σ
  /-- How the carried value takes the crossing weights.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`, `:446-448`
  (`straddles.bind`) -/
  weightsMerge : σ → (Fin full.base.crossings.length → F128) → σ
  /-- Whether Advice is opened, which the product rounds check.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`, `:464-477`
  (the product reads) -/
  productAdvice : Bool
  /-- The honest advice count of each product, read from the committed oracles. -/
  productCount : ℕ → (committedBundle s).Data → F128
  /-- How the carried value takes the product rounds' outcome. -/
  productMerge : σ →
    Integer.Bridge.ProductOutcome (full.base.products.map fun x => x.2.reads) → σ
  /-- How the column opening reads the committed table. -/
  openingAccess : Openings.ColumnAccess (red.view s)
  /-- The column opening's input claim, read from the carried value.
  `crates/binary-jolt-verifier/src/verifier/openings.rs:67` (`columns::verify_stream`) -/
  openingInput : I → σ → CyclesOutput (red.view s) (red.shape s)
  /-- The check of `keccak.finish` on the Keccak records at the cycle point.
  `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (`finish_records`) -/
  keccakFinish : I → σ → Bool
  /-- The scripts of `m.front`. -/
  mFront : SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .mFront)
  /-- The scripts of `bigint.front`. -/
  bigintFront :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .bigintFront)
  /-- Rust's class checks of `bigint.registration`, between its two draws: every placed class
  has port tiles and every native endpoint names a registered class.
  `crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:337-352` -/
  registrationClassesOk : I → σ → Bool
  /-- How the carried value takes the Xbigint class points and gather coefficients. -/
  registrationMerge : σ → (P G : ℕ) → (Fin P → F128) → (Fin G → F128) → σ
  /-- The scripts of `keccak.native`. -/
  keccakNative :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .keccakNative)
  /-- The scripts of `keccak.ram`. -/
  keccakRam :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .keccakRam)
  /-- The scripts of `spartan.outer`. -/
  spartanOuter :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .spartanOuter)
  /-- The scripts of `m.registration`. -/
  mRegistration :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .mRegistration)
  /-- The scripts of `product.registration`. -/
  productRegistration : SegmentScripts I (committedBundle s) σ
    (stageSegments full (red.view s) w .productRegistration)
  /-- The scripts of `crossing.values`. -/
  crossingValues :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .crossingValues)
  /-- The cycle join stage: the binary segment whose router steps start at `router.slots`, with
  the outer output and gather draw that they read from the carried value.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
  join : CycleJoinStage I (committedBundle s) σ
  /-- The epoch-1 slot batch at the join: its exit shape, routing, native input and gathers. -/
  slots : SlotHandoff.PrefixHandoff join
  /-- The slot batch has the layout's exit shape. -/
  slotsExit : slots.exit = w.exit
  /-- Where the carried value stores the slot batch's output, with a gather, and the join's
  output. -/
  joinSlots : JoinSlots join
  /-- The join's wire is the configured cycle batch at the shape's link phase, routers and
  members.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
  joinWire : join.stage.spec = routerCyclesWire full w.Opening
  /-- How the carried value takes the native slot batch's output, with no gather. -/
  slotsNativeMerge : σ → Router.Slots.Output ⟨join.view.logT⟩ → σ
  /-- The scripts of `bigint.records`. -/
  bigintRecords :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .bigintRecords)
  /-- The scripts of `coverage`. -/
  coverage : SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .coverage)
  /-- The cycle point $r_3$ of M's record preparation, read from the carried value. -/
  certificateCyclePoint : I → σ → Fin w.bridge.logT → F128
  /-- The record input of M's record preparation at each read count: the pushed weights, the
  column reads, $\mathrm{Advice}(r_3)$ and the other families' counts.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`, `:480-485` -/
  certificateInput : I → σ → (n : ℕ) → RecordPreparationInput w.bridge.sourceCount n
  /-- How the carried value takes the record preparation's outcome. -/
  certificateMerge : σ → (n : ℕ) → RecordPreparationInput w.bridge.sourceCount n ×
    RecordPreparation w.bridge w.certificate n → σ
  /-- The committed read bits of the read batch. -/
  readBits : (committedBundle s).Data → ReadBits w.read
  /-- The read hooks of the layout's port plan over the committed oracles. -/
  readHooks : PortHooks w.read (committedBundle s) w.plan.toPortPlan
  /-- The register pair reads over the committed oracles. -/
  readPairs : PairReads w.read (committedBundle s)
  /-- The read batch's input claims, read from the carried value.
  `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
  readInput : I → σ → PairReadInput w.read w.plan.toPortPlan
  /-- How the carried value takes the read batch's output. -/
  readMerge : σ → PairReadOutput w.read w.plan.toPortPlan → σ
  /-- The scripts of `memory.read` after the read batch: the image, the advice reduction and
  `memory.value`. -/
  memoryStream : SegmentScripts I (committedBundle s) σ
    (stageSegments full (red.view s) w .memoryRead).tail
  /-- The scripts of `bytecode.challenges`. -/
  bytecodeChallenges : SegmentScripts I (committedBundle s) σ
    (stageSegments full (red.view s) w .bytecodeChallenges)
  /-- The scripts of `keccak.records`. -/
  keccakRecords :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .keccakRecords)
  /-- The scripts of `product.preparation`. -/
  productPreparation : SegmentScripts I (committedBundle s) σ
    (stageSegments full (red.view s) w .productPreparation)
  /-- The scripts of `memory.bytecode`: the bytecode batch with its port parameters. -/
  memoryBytecode :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .memoryBytecode)
  /-- The scripts of `sheet.fold`. -/
  sheetFold : SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .sheetFold)
  /-- The scripts of `trace.opening`. -/
  traceOpening :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .traceOpening)
  /-- The scripts of `auxiliary.opening`. -/
  auxiliaryOpening : SegmentScripts I (committedBundle s) σ
    (stageSegments full (red.view s) w .auxiliaryOpening)
  /-- The scripts of `advice.opening`. -/
  adviceOpening :
    SegmentScripts I (committedBundle s) σ (stageSegments full (red.view s) w .adviceOpening)
  /-- The closing script: the end of the proof stream and the public output checks. It draws
  nothing. `crates/binary-jolt-verifier/src/verifier/openings.rs::finish` -/
  finish : I → σ → Schedule.Rest (committedBundle s) OracleProtocolSpec.done

namespace HostScripts

variable {I σ : Type} {s : Shape} {full : FullShape} {red : ReductionInputs} {w : StageWires s}
  (h : HostScripts I σ s full red w)

/-- **The step of each stage.** -/
def stage : Stage → Step I (committedBundle s) σ
  | .reduceCycles => Step.ofScript (reduceCyclesProtocolSpec (red.view s) (red.shape s))
    (fun i x => reduceCycles (red.view s) (red.shape s) (h.cyclesInput i x)) h.cyclesMerge
  | .crossingWeights =>
    Step.ofScript (u := Integer.Bridge.drawUniformChallenges _)
      (Integer.Bridge.drawSpec full.base.crossings.length)
      (fun _ _ => Integer.Bridge.drawVector _ full.base.crossings.length ()) h.weightsMerge
  | .productReads =>
    Step.ofScript (u := Integer.Bridge.productRoundsUniformChallenges _)
      (Integer.Bridge.productRoundsSpec (full.base.products.map fun x => x.2.reads))
      (fun _ _ => Integer.Bridge.productRounds _ h.productAdvice h.productCount 0 _ ())
      h.productMerge
  | .columnOpening => Step.ofScript (Openings.openColumnsProtocolSpec (red.view s))
    (fun i x => Openings.openColumns (red.view s) (red.shape s) h.openingAccess
      (h.openingInput i x)) fun x _ => x
  | .keccakFinish => Step.checkIf true "keccak.finish" h.keccakFinish
  | .mFront => h.mFront.step
  | .bigintFront => h.bigintFront.step
  | .bigintRegistration =>
    registrationStep full.bigint h.registrationClassesOk h.registrationMerge
  | .keccakNative => h.keccakNative.step
  | .keccakRam => h.keccakRam.step
  | .spartanOuter => h.spartanOuter.step
  | .mRegistration => h.mRegistration.step
  | .productRegistration => h.productRegistration.step
  | .crossingValues => h.crossingValues.step
  | .routerSlots =>
    routerSlotsStep full.base.gathered w.gathers h.slots h.joinSlots.setPre h.slotsNativeMerge
  | .routerCycles => h.joinSlots.joinStep
  | .bigintRecords => h.bigintRecords.step
  | .coverage => h.coverage.step
  | .pointerCertificate => pointerCertificateStep w.bridge w.certificate full.base.reserved
    h.certificateCyclePoint h.certificateInput h.certificateMerge
  | .memoryRead => (pairReadStep w.read w.plan.toPortPlan h.readBits h.readHooks h.readPairs
    h.readInput h.readMerge).andThen h.memoryStream.step
  | .bytecodeChallenges => h.bytecodeChallenges.step
  | .keccakRecords => h.keccakRecords.step
  | .productPreparation => h.productPreparation.step
  | .memoryBytecode => h.memoryBytecode.step
  | .sheetFold => h.sheetFold.step
  | .traceOpening => h.traceOpening.step
  | .auxiliaryOpening => h.auxiliaryOpening.step
  | .adviceOpening => h.adviceOpening.step
  | .commit | .memoryImage | .adviceReduction | .memoryValue | .portParameters | .finish =>
    Step.pass

/-- **The join at `router.cycles` has the configured cycle batch's wire**, the layout's
segment there. -/
theorem routerCycles_wireIs :
    (h.stage .routerCycles).toRawStep.WireIs [routerCyclesWire full w.Opening] := by
  have wire : h.joinSlots.joinStep.toRawStep.WireIs [h.join.stage.spec] := fun _ => rfl
  rw [h.joinWire] at wire
  exact wire

/-- **Every stage but the cycle reduction has the layout's segments as its wire.** -/
theorem stage_wireIs (st : Stage) (red_ne : st ≠ .reduceCycles) :
    (h.stage st).toRawStep.WireIs ((stageSegments full (red.view s) w st).map Prod.snd) := by
  cases st
  case reduceCycles => exact absurd rfl red_ne
  case crossingWeights | productReads | columnOpening | keccakFinish => exact fun _ => rfl
  case commit | memoryImage | adviceReduction | memoryValue | portParameters | finish =>
    exact RawStep.wireIs_pass
  case bigintRegistration => exact registrationStep_wireIs full _ _
  case pointerCertificate => exact pointerCertificateStep_wireIs _ _ _ _ _ _
  case routerSlots =>
    have wire := routerSlotsStep_wireIs full w.gathers h.slots h.joinSlots.setPre
      h.slotsNativeMerge
    rw [h.slotsExit] at wire
    exact wire
  case routerCycles => exact h.routerCycles_wireIs
  case memoryRead =>
    exact RawStep.WireIs.andThen (pairReadStep_wireIs _ _ _ _ _ _ _)
      (SegmentScripts.wireIs h.memoryStream)
  all_goals exact SegmentScripts.wireIs _

end HostScripts

/-- **The host batches of the host layout at one shape.** Every host stage is the scripts'
step, `memory.bytecode` as a plain step, and the closing script is the scripts' `finish`, with
no move.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def hostedBatches {I σ : Type} {s : Shape} {full : FullShape} {red : ReductionInputs}
    {w : StageWires s} (h : HostScripts I σ s full red w) :
    HostBatches I (committedBundle s) σ where
  start := h.start
  bytecode := .plain (h.stage .memoryBytecode)
  step := h.stage
  closeWire := OracleProtocolSpec.done
  closeUniform := Choreo.HasUniformChallenges.done
  close := h.finish

/-- **The add-on stages of the host layout at one shape**: the scripts' step at each stage. -/
def hostedExtensions {I σ : Type} {s : Shape} {full : FullShape} {red : ReductionInputs}
    {w : StageWires s} (h : HostScripts I σ s full red w) :
    Extensions I (committedBundle s) σ :=
  h.stage

section Run

variable {I σ : Type} {s : Shape} {red : ReductionInputs} {w : StageWires s}

/-- **Each stage of the schedule is the scripts' step**, at a host stage and at an add-on
stage alike. -/
theorem stageStep_hostedBatches {full : FullShape} (h : HostScripts I σ s full red w)
    (st : Stage) : stageStep (hostedBatches h) (hostedExtensions h) st = h.stage st := by
  cases st <;> rfl

/-- **The stage `reduce.cycles` of the host batches is the cycle reduction** at the layout's
table view and batch shape, when the ledger shape has the shape's trace exponent.
`crates/binary-jolt-verifier/src/verifier/openings.rs:40` (`reduce::verify_stream`) -/
theorem hostedBatches_reductionBatchHasShape {full : FullShape}
    (h : HostScripts I σ s full red w) (logT : full.base.logT = s.logT) :
    ReductionBatchHasShape (red.view s) (red.shape s) full (hostedBatches h) where
  logT := (red.logT_eq s).trans logT.symm
  wire _ := rfl

/-- **The stage `reduce.cycles` runs the library's cycle reduction** on the claims that the
scripts read from the carried value. -/
theorem hostedBatches_reductionBatchRuns {full : FullShape} (h : HostScripts I σ s full red w) :
    ReductionBatchRuns (hostedBatches h) (red.view s) (red.shape s) h.cyclesInput
      h.cyclesMerge :=
  rfl

/-- **Every other body stage's wire is the host layout's segments**, at the ledger of the
layout's parts. -/
theorem hostedBatches_wireIs (parts : Shape → LedgerInputParts) (wires : ∀ s, StageWires s)
    (h : HostScripts I σ s (s.ledgerShape (s.ledgerInputs (parts s))) red (wires s)) :
    ∀ st ∈ Stage.body, st ≠ .reduceCycles →
      (guardedStep s.derivedFacts s (hostedBatches h) (hostedExtensions h) st).toRawStep.WireIs
        (((hostedLayout parts red wires).segs s st).map Prod.snd) := by
  intro st _ red_ne
  have wire := h.stage_wireIs st red_ne
  rw [← stageStep_hostedBatches h st] at wire
  show (Step.when (st.runs s.derivedFacts s) _).toRawStep.WireIs
    ((if st.runs s.derivedFacts s then _ else []).map Prod.snd)
  cases st.runs s.derivedFacts s
  · exact RawStep.wireIs_pass
  · exact wire

end Run

end BinaryJoltQed.Piop.Composition.Full
