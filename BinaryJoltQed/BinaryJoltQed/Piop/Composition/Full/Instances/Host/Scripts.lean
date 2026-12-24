import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Layout
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.Slot.OpenBatch
import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.Registration

/-!
# The library scripts of four host stages

The host layout fixes the wire of `bigint.registration`, `router.slots`, `pointer.certificate`
and the read batch of `memory.read`. The library has a verifier script on each of these wires
over any oracle bundle. This file wraps each as a step over the committed oracles, with the
inputs that Rust reads from the earlier stages as parameters, and proves that the step has the
stage's wire.

* `bigint.registration`: the Xbigint registration `Spine.BigintParts.registrationExchange`, its
  point vector, class check and gather coefficients.
* `router.slots`: the epoch-1 slot batch of a prefix handoff. After a closing gather, its 17
  rounds (`SlotHandoff.roundsStep`); with a gather read and no closing gather, the lane pair, the
  mix and the handoff's rounds (`laneMixDraw`, the script of `PrefixHandoff.openBatch`); with no
  gather, the native batch `Router.Slots.Virtual.nilProtocol`.
* `pointer.certificate`: M's record preparation `Integer.Bridge.prepareRecords` with an M
  reservation, else the coverage check `Integer.Bridge.emptyRecordPreparation`.
* `memory.read` (reads): the read batch with register pair reads `Memory.Read.pairPortProtocol`
  at the layout's port plan.

## Main definitions

* `registrationStep`, `routerSlotsStep`, `pointerCertificateStep`, `pairReadStep`: the four
  scripts as steps.

## Main results

* `registrationStep_wireIs`, `routerSlotsStep_wireIs`, `pointerCertificateStep_wireIs`,
  `pairReadStep_wireIs`: each step has its stage's wire.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger (BridgePlan)
open Ledger.Epoch1 (coordinates)
open Ledger.Full (FullShape BigintRecords)
open Integer.Bridge (BridgeView PointerCertificateView RecordPreparationInput RecordPreparation
  recordPreparationProtocolSpec prepareRecords emptyRecordPreparation)
open Memory.Read (ReadConfig PortPlan ReadBits PortHooks PairReads PairReadInput PairReadOutput
  pairReadProtocolSpec pairPortProtocol pairUniformChallenges)
open Verifier.Transcript (F128)
open Router.Slots.Virtual (RoutedGather nilProtocol nilProtocolSpec)
open Schedule
open Schedule.SlotHandoff (PrefixHandoff)

variable {I σ : Type} {B : OracleBundle}

/-- **The step of `bigint.registration`.** With Xbigint records, the verifier draws the class
point vector, checks Rust's class checks `classesOk` (every placed class has port tiles, every
native endpoint names a registered class), draws the gather coefficients and folds both vectors
into the carried value with `merge`. Without Xbigint records the stage draws nothing.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::register` -/
def registrationStep (bigint : Option BigintRecords) (classesOk : I → σ → Bool)
    (merge : σ → (P G : ℕ) → (Fin P → F128) → (Fin G → F128) → σ) : Step I B σ :=
  match bigint with
  | some records =>
    Step.ofScript (bigintRegistrationProtocolSpec (coordinates (bigintPointGroups records))
        (records.endpoints + 2 * records.classes.length))
      (fun i x => (Spine.BigintParts.registrationExchange (O := B) (R := Unit) _ _
        (classesOk i x) x (merge x _ _)).protocol ())
      fun _ y => y.2
  | none => Step.pass

/-- **The registration step has the wire of `bigint.registration`.** -/
theorem registrationStep_wireIs (full : FullShape) (classesOk : I → σ → Bool)
    (merge : σ → (P G : ℕ) → (Fin P → F128) → (Fin G → F128) → σ) :
    (registrationStep (B := B) full.bigint classesOk merge).toRawStep.WireIs
      [registrationWire full] := by
  unfold registrationWire
  cases full.bigint <;> exact fun _ => rfl

/-- **The step of `router.slots`**: the epoch-1 slot batch of the prefix handoff `p` at the cycle
join stage `d`, on the outer output and gather draw that `d` reads from the carried value.

* After a closing gather (`closing`), the closing registration has drawn the lane pair and the
  mix, and the step runs the 17 rounds on the carried pair and mix (`SlotHandoff.roundsStep`).
* With no closing gather and a gather read (`gathers` not empty), the step draws the lane pair
  and the mix and runs the handoff's rounds on them, the script of `PrefixHandoff.openBatch`.
* With no gather, Rust runs the native rounds after the lane pair and the mix. The step is the
  library's native batch `nilProtocol` at the handoff's routing and native input. It rejects a
  port exit with a memory target before any draw, as Rust does.

`setPre` stores the batch's output for the cycle join, and `setNative` the native batch's.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (the `ProofShape`
check of `SlotsShape::admits`),
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::Slots::mode` (the native
rounds without a gather, the prefix with one) -/
def routerSlotsStep (closing : Bool) (gathers : List (RoutedGather B))
    {d : CycleJoinStage I B σ} (p : PrefixHandoff d) (setPre : σ → d.link.Pre → σ)
    (setNative : σ → Router.Slots.Output ⟨d.view.logT⟩ → σ) : Step I B σ :=
  match closing, gathers with
  | true, _ => p.handoff.roundsStep setPre
  | false, [] => Step.ofScript nilProtocolSpec
    (fun i v => nilProtocol ⟨d.view.logT⟩ p.routing p.exit (p.inputOf (d.outerOf i v))) setNative
  | false, _ :: _ => Step.ofScript (laneMixSpec.append fun _ => slotRoundsSpec p.handoff.exit)
    (fun i v => (laneMixDraw B).bind fun draws =>
      p.handoff.rounds (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v) draws.1 draws.2) setPre

/-- **The slot step has the wire of `router.slots`**, at the handoff's exit shape. -/
theorem routerSlotsStep_wireIs (full : FullShape) (gathers : List (RoutedGather B))
    {d : CycleJoinStage I B σ} (p : PrefixHandoff d) (setPre : σ → d.link.Pre → σ)
    (setNative : σ → Router.Slots.Output ⟨d.view.logT⟩ → σ) :
    (routerSlotsStep full.base.gathered gathers p setPre setNative).toRawStep.WireIs
      [routerSlotsWire full p.exit gathers] := by
  unfold routerSlotsWire
  cases full.base.gathered
  · cases gathers
    · exact fun _ => rfl
    · intro q
      change appendAll [_] q = appendAll [Router.Slots.Virtual.batchProtocolSpec p.exit] q
      rw [batchProtocolSpec_eq_laneMix]
      rfl
  · exact fun _ => rfl

/-- **The step of `pointer.certificate`.** With an M reservation, M's record preparation: the
prover sends the coverage contribution of the live records at the cycle point `cyclePoint`, the
verifier checks the advice coverage and draws the certificate and column-read coefficients in
one vector, and `merge` folds the outcome into the carried value. Without one, the verifier
checks the advice coverage with no M contribution and draws nothing. `input` is the record
input that the earlier stages hand over, at each read count.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def pointerCertificateStep (view : BridgeView B) (certificate : PointerCertificateView view)
    (reserved : Option BridgePlan) (cyclePoint : I → σ → Fin view.logT → F128)
    (input : I → σ → (n : ℕ) → RecordPreparationInput view.sourceCount n)
    (merge : σ → (n : ℕ) →
      RecordPreparationInput view.sourceCount n × RecordPreparation view certificate n → σ) :
    Step I B σ :=
  match reserved with
  | some bridge =>
    Step.ofScript (recordPreparationProtocolSpec view certificate bridge.readCount)
      (fun i x => prepareRecords view certificate (cyclePoint i x) bridge.readCount
        (input i x bridge.readCount))
      fun x y => merge x bridge.readCount y
  | none =>
    Step.ofScript OracleProtocolSpec.done (fun i x => emptyRecordPreparation (input i x 0))
      fun x _ => x

/-- **The record preparation step has the wire of `pointer.certificate`.** -/
theorem pointerCertificateStep_wireIs (view : BridgeView B)
    (certificate : PointerCertificateView view) (reserved : Option BridgePlan)
    (cyclePoint : I → σ → Fin view.logT → F128)
    (input : I → σ → (n : ℕ) → RecordPreparationInput view.sourceCount n)
    (merge : σ → (n : ℕ) →
      RecordPreparationInput view.sourceCount n × RecordPreparation view certificate n → σ) :
    (pointerCertificateStep view certificate reserved cyclePoint input merge).toRawStep.WireIs
      [pointerGapSpec view certificate reserved] := by
  cases reserved <;> exact fun _ => rfl

/-- **The step of the read batch of `memory.read`**: the read batch with register pair reads at
the port plan `plan`, over the committed bits `bitsOf`, port hooks `hooks` and pair reads
`reads`, on the input claims that `input` reads from the carried value.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (the call of
`memory_read::verify::verify_stream`) -/
def pairReadStep (config : ReadConfig) (plan : PortPlan) (bitsOf : B.Data → ReadBits config)
    (hooks : PortHooks config B plan) (reads : PairReads config B)
    (input : I → σ → PairReadInput config plan)
    (merge : σ → PairReadOutput config plan → σ) : Step I B σ :=
  Step.ofScript (u := pairUniformChallenges plan config.logKRam config.logT)
    (pairReadProtocolSpec plan config.logKRam config.logT)
    (fun i x => pairPortProtocol config B bitsOf plan hooks reads (input i x)) merge

/-- **The read step has the wire of the read batch.** -/
theorem pairReadStep_wireIs (config : ReadConfig) (plan : PortPlan)
    (bitsOf : B.Data → ReadBits config) (hooks : PortHooks config B plan)
    (reads : PairReads config B) (input : I → σ → PairReadInput config plan)
    (merge : σ → PairReadOutput config plan → σ) :
    (pairReadStep config plan bitsOf hooks reads input merge).toRawStep.WireIs
      [pairReadProtocolSpec plan config.logKRam config.logT] :=
  fun _ => rfl

end BinaryJoltQed.Piop.Composition.Full
