import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.JoinRows

/-!
# The router steps as three schedule steps, at the stages where Rust runs them

The binary host's router steps are the step before the join, the configured cycle join and the
step after it (`BinaryHost.CycleJoin`). Rust runs them at `router.slots`, `router.cycles` and
`memory.value`, with other stages in between (`JoinRows.lean`). The scheduled host prices each
stage by its own ledger rows. So it needs the three parts as three schedule steps.

This file builds that host. The value passed on keeps the output of the step before the join and
the join's output (`JoinSlots`). Each part is certified at its own rows: the slot batch's rows,
the rows of `router.cycles` and those of `memory.value`. The stages between the join and
`memory.value` must carry the join's output claims and the port exit claims. Their certificates
belong to those stages.

The join's step needs the configured join to hand the committed data on unchanged
(`JoinKeepsData`). This is not proved here. The one-step host avoids it, since there the binary
host's `join_keeps` covers the three parts together.

## Main definitions

* `Schedule.JoinKeepsData`: the configured join keeps the committed data. Unproved.
* `Schedule.JoinSlots`: where the value passed on keeps the parts' outputs.
* `Schedule.JoinSlots.preStep`, `joinStep`, `afterStep`: the three parts as schedule steps.
* `Schedule.HostBatches.withJoinSteps`: the host with the three parts at their stages.

## Main results

* `Schedule.JoinSlots.preStep_checkedAt`, `joinStep_checkedAt`, `afterStep_checkedAt`: each
  part is certified at its own rows.
* `Schedule.HostBatches.withJoinSteps_checkedAt`: the host's three stages, certified at the
  ledger's rows of `router.slots`, `router.cycles` and `memory.value`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive
open Router.Slots (Checked)
open Spec.Full.Epoch1 (Shape)
open BinaryJoltQed.Piop.Binary (PortedClaims CycleStage DigitPointer checked_of_true)
open BinaryJoltQed.Piop.Keccak.Link (LocalLogsOf)
open Ledger.Full (FullShape KeccakShape lift)
open scoped ENNReal

namespace Schedule

variable {I : Type} {B : OracleBundle} {σ : Type}

/-- **The configured join hands the committed data on unchanged.** At the data `data`, every
run of the join, at every statement and transcript, returns `data`.

This is not proved. The join reads the trace through oracle maps after its Sum-check, and no
lemma yet says those maps return the data they start from. The binary host's `join_keeps`
asserts it for the three router steps together.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:213` (`RouterSession::cycle_batch`) -/
def JoinKeepsData (stage : CycleStage B) (data : B.Data) : Prop :=
  ∀ statement tr, ((stage.join statement).eval data tr).2.2 = data

/-- **Where the value passed on keeps the parts' outputs.** `setPre` stores the output of the
step before the join and `preOf` reads it. `setOut` stores the join's output and `outOf` reads it.

Why each law is there: the join reads its statement from the stored output of the step before
it, and the step after the join reads both. Storing the join's output keeps the earlier one. -/
structure JoinSlots (d : CycleJoinStage I B σ) where
  /-- The stored output of the step before the join. -/
  preOf : σ → d.link.Pre
  /-- Store the output of the step before the join. -/
  setPre : σ → d.link.Pre → σ
  /-- The stored output of the join. -/
  outOf : σ → d.stage.batch.Out
  /-- Store the output of the join. -/
  setOut : σ → d.stage.batch.Out → σ
  /-- Reading after storing gives the stored output. -/
  preOf_setPre : ∀ v u, preOf (setPre v u) = u
  /-- Reading after storing gives the stored output. -/
  outOf_setOut : ∀ v out, outOf (setOut v out) = out
  /-- Storing the join's output keeps the earlier one. -/
  preOf_setOut : ∀ v out, preOf (setOut v out) = preOf v

namespace JoinSlots

variable {d : CycleJoinStage I B σ} (r : JoinSlots d)

/-- **The step before the join, at `router.slots`.** It runs on the outer output and gather
draw read from the value, and stores its output.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:227` (`read_body`, the call of
`slots::verify_stream`) -/
def preStep : Step I B σ :=
  Step.ofScript d.preSpec
    (fun i v => d.link.pre (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v)) r.setPre

/-- **The configured join, at `router.cycles`.** It runs at the statement given by the stored
output of the step before it, and stores its output.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:449` (`read_cycles`, the call of
`cycle_batch`) -/
def joinStep : Step I B σ :=
  Step.ofScript d.stage.spec (fun _ v => d.stage.join (d.link.statement (r.preOf v))) r.setOut

/-- **The step after the join, at `memory.value`.** It reads both stored outputs and merges the
router steps' output into the value with the stage's `merge`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:67` (`verify`, the call of
`memory_value::verify::verify_stream`) -/
def afterStep : Step I B σ :=
  Step.ofScript d.afterSpec (fun _ v => d.link.after (r.preOf v) (r.outOf v)) d.merge

end JoinSlots

/-- **The host with the three router steps at their stages.** The step before the join runs at
`router.slots`, the join at `router.cycles` and the step after it at `memory.value`. Every other
step, the start value, the bytecode stage and the closing script are those of `hb`.
`crates/binary-jolt-verifier/src/verifier.rs:70` (`verify_body`) -/
def HostBatches.withJoinSteps (hb : HostBatches I B σ) (d : CycleJoinStage I B σ)
    (r : JoinSlots d) : HostBatches I B σ :=
  { hb with step := fun st =>
      if st = .routerSlots then r.preStep else
      if st = .routerCycles then r.joinStep else
      if st = .memoryValue then r.afterStep else hb.step st }

variable (hb : HostBatches I B σ) (d : CycleJoinStage I B σ) (r : JoinSlots d)
  (ext : Extensions I B σ)

/-- **The schedule runs the step before the join at `router.slots`.** -/
theorem HostBatches.stageStep_withJoinSteps_routerSlots :
    stageStep (hb.withJoinSteps d r) ext .routerSlots = r.preStep := by
  simp only [stageStep, Stage.isExtension, HostBatches.hostStep, HostBatches.withJoinSteps,
    Bool.false_eq_true, ite_false, ite_true]

/-- **The schedule runs the join at `router.cycles`.** -/
theorem HostBatches.stageStep_withJoinSteps_routerCycles :
    stageStep (hb.withJoinSteps d r) ext .routerCycles = r.joinStep := by
  simp only [stageStep, Stage.isExtension, HostBatches.hostStep, HostBatches.withJoinSteps,
    Bool.false_eq_true, ite_false, ite_true, reduceCtorEq]

/-- **The schedule runs the step after the join at `memory.value`.** -/
theorem HostBatches.stageStep_withJoinSteps_memoryValue :
    stageStep (hb.withJoinSteps d r) ext .memoryValue = r.afterStep := by
  simp only [stageStep, Stage.isExtension, HostBatches.hostStep, HostBatches.withJoinSteps,
    Bool.false_eq_true, ite_false, ite_true, reduceCtorEq]

/-- **Every other stage is the original host's.** -/
theorem HostBatches.withJoinSteps_step_of_ne {st : Stage} (slots : st ≠ .routerSlots)
    (cycles : st ≠ .routerCycles) (value : st ≠ .memoryValue) :
    (hb.withJoinSteps d r).step st = hb.step st := by
  simp only [HostBatches.withJoinSteps, slots, cycles, value, ite_false]

end Schedule

open Schedule (Step HostBatches JoinSlots JoinKeepsData)

section Parts

variable {s : Shape} (placed : s.core.Placed) (pc : UInt64)
  (geometry : Reduce.Ports.Epoch1.Geometry) (admitted : s.IndexCompatible) {keccak : KeccakShape}
  (hlogs : LocalLogsOf keccak s.records) (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
  (inputs : UnreadInputs s) {I σ : Type} {d : Schedule.CycleJoinStage I (committedBundle s) σ}
  (r : JoinSlots d)

/-- **The step before the join is certified at its rows.** It goes from `JoinStart` to a true
join input and true port exit claims at the stored output.

Why each premise is there:
* `exact`: the rows price the step exactly, so the rest's draws follow them.
* `hPre`: the step before the join is sound for the ported exit, at the errors of the rows.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:227` (`read_body`) -/
theorem Schedule.JoinSlots.preStep_checkedAt
    (sent : d.link.Pre → PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (reported : d.host.Joined → PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (reported_after : ∀ u out (data : (committedBundle s).Data) tr,
      reported ((d.link.after u out).eval data tr).2.1 = sent u)
    (digits : DigitPointer (committedBundle s) d.view.logT) (data : (committedBundle s).Data)
    {outerOk : d.host.Outer → Prop} (rows : List Ledger.Full.Event)
    (exact : ExactlyPricedBy rows d.preSpec)
    (hPre : d.link.PreSound
      (d.link.portedExit (committedInventory placed pc geometry admitted hlogs mirrors inputs)
        sent reported reported_after) digits data outerOk (ledgerError rows d.preSpec))
    (i : I) :
    r.preStep.CheckedAt rows i data
      (fun v => JoinStart d.host digits data outerOk (d.outerOf i v) (d.sigmaOf i v)
        (d.lambdasOf i v))
      (fun v => d.stage.InputHolds (d.link.statement (r.preOf v)) data ∧
        PortExitHolds placed pc geometry admitted hlogs mirrors inputs (sent (r.preOf v)) data) :=
  Schedule.Step.checkedAt_ofScript _ _ r.setPre rows i data exact
    (fun v => d.link.pre_keeps (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v) data)
    (fun v => hPre (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v))
    fun v u h => by
      rw [r.preOf_setPre] at h
      exact ⟨h.1, (portedExit_holds_iff placed pc geometry admitted hlogs mirrors inputs d.link
        sent reported reported_after (sent u) data).2 h.2⟩

end Parts

section Join

variable {B : OracleBundle} {I σ : Type} {d : Schedule.CycleJoinStage I B σ} (r : JoinSlots d)

/-- **The join is certified at its rows.** It goes from a true join input to true join output
claims. Any fact `keep` on the stored output of the step before it is carried through.

Why each premise is there:
* `agree`, `contract`, `linkSound`: the configured join's own soundness.
* `keeps`: the join hands the data on unchanged, so the rest is needed at that data alone.
* `priced`: the rows price the join exactly, at its errors.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:449` (`read_cycles`) -/
theorem Schedule.JoinSlots.joinStep_checkedAt (linkError : ℝ≥0∞)
    (agree : d.stage.batch.TerminalAgrees)
    (contract : d.stage.native.OutputContract)
    (linkSound : Router.Cycles.LinkPhaseSound linkError d.stage.phase d.stage.native
      d.stage.hosted)
    (data : B.Data) (keeps : JoinKeepsData d.stage data) (rows : List Ledger.Full.Event)
    (priced : CycleRowsPriceJoin d.stage linkError rows) (keep : d.link.Pre → Prop) (i : I) :
    r.joinStep.CheckedAt rows i data
      (fun v => d.stage.InputHolds (d.link.statement (r.preOf v)) data ∧ keep (r.preOf v))
      (fun v => d.stage.OutputHolds (r.outOf v) data ∧ keep (r.preOf v)) := by
  refine Schedule.Step.checkedAt_ofScript _ _ r.setOut rows i data priced.exact
    (mid := fun v out e => d.stage.OutputHolds out e ∧ keep (r.preOf v))
    (fun v => keeps _) (fun v => ?_) fun v out h => by
      rwa [r.outOf_setOut, r.preOf_setOut] at h
  have sound := Router.Cycles.configured_round_by_round_sound d.stage.admitted
    ⟨B, d.stage.trace⟩ d.stage.Stmt d.stage.phase d.stage.native d.stage.hosted linkError agree
    contract linkSound
  rw [Choreo.rbrSoundness_iff_uniformDraw] at sound
  rw [← priced.errors]
  refine (Checked.of_sound (s := d.stage.join) sound id fun _ h => h).and ?_
  by_cases held : keep (r.preOf v)
  · exact checked_of_true held
  · exact Checked.impossible fun _ h => held h

/-- **The step after the join is certified at its rows.** It reports the join's output and the
port exit claims sent before the join. So its end claims hold when the stored ones do. It draws
at its rows but adds no error of its own.

Why each premise is there:
* `exact`: the rows price the step exactly, so the rest's draws follow them.
* `joined_merge`: the value passed on records the router steps' output.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:67` (`verify`) -/
theorem Schedule.JoinSlots.afterStep_checkedAt {C : Type} (sent : d.link.Pre → C)
    (reported : d.host.Joined → C)
    (reported_after : ∀ u out (data : B.Data) tr,
      reported ((d.link.after u out).eval data tr).2.1 = sent u)
    (holds : C → B.Data → Prop) (data : B.Data) (rows : List Ledger.Full.Event)
    (exact : ExactlyPricedBy rows d.afterSpec) (joined : σ → d.host.Joined)
    (joined_merge : ∀ v z, joined (d.merge v z) = z) (i : I) :
    r.afterStep.CheckedAt rows i data
      (fun v => d.stage.OutputHolds (r.outOf v) data ∧ holds (sent (r.preOf v)) data)
      (fun v => d.stage.OutputHolds (d.link.cycleOutput (joined v)) data ∧
        holds (reported (joined v)) data) := by
  refine Schedule.Step.checkedAt_ofScript _ _ d.merge rows i data exact
    (mid := fun _ z _ => d.stage.OutputHolds (d.link.cycleOutput z) data ∧
      holds (reported z) data)
    (fun v => d.link.after_keeps (r.preOf v) (r.outOf v) data) (fun v => ?_)
    fun v z h => by rwa [joined_merge] at h
  by_cases held : d.stage.OutputHolds (r.outOf v) data ∧ holds (sent (r.preOf v)) data
  · exact checked_of_true held
  · refine Checked.impossible fun tr h => held ?_
    rwa [d.link.after_output, reported_after] at h

end Join

section Host

variable {s : Shape} (placed : s.core.Placed) (pc : UInt64)
  (geometry : Reduce.Ports.Epoch1.Geometry) (admitted : s.IndexCompatible) {keccak : KeccakShape}
  (hlogs : LocalLogsOf keccak s.records) (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
  (inputs : UnreadInputs s) {I σ : Type}

/-- **The host's three router stages, each certified at the ledger's rows of its stage.** The
host runs the step before the join at `router.slots`, the join at `router.cycles` and the step
after it at `memory.value`. Each is certified at the rows the ledger gives that stage, in the
ledger's order (`FullShape.schedule_eq_joinParts`).

How to read the conditions: the slot batch goes from `JoinStart` to a true join input and true
port exit claims. The join carries the port exit claims and gives true output claims. The stages
between `router.cycles` and `memory.value` must carry both. The step after the join then gives
the router steps' output claims and the reported port exit claims.

Why each premise is there:
* `agree`, `contract`, `linkSound`, `hPre`: the configured join's own soundness and that of the
  slot batch.
* `keeps`: the join keeps the data. It is unproved (`JoinKeepsData`).
* `preExact`, `afterExact`, `priced`: the ledger's rows price each part exactly.
* `joined_merge`: the value passed on records the router steps' output.
`crates/binary-jolt-verifier/src/verifier.rs:70` (`verify_body`) -/
theorem Schedule.HostBatches.withJoinSteps_checkedAt (full : FullShape)
    (hb : HostBatches I (committedBundle s) σ)
    (d : Schedule.CycleJoinStage I (committedBundle s) σ) (r : JoinSlots d)
    (ext : Schedule.Extensions I (committedBundle s) σ)
    (sent : d.link.Pre → PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (reported : d.host.Joined → PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (reported_after : ∀ u out (data : (committedBundle s).Data) tr,
      reported ((d.link.after u out).eval data tr).2.1 = sent u)
    (linkError : ℝ≥0∞) (agree : d.stage.batch.TerminalAgrees)
    (contract : d.stage.native.OutputContract)
    (linkSound : Router.Cycles.LinkPhaseSound linkError d.stage.phase d.stage.native
      d.stage.hosted)
    (digits : DigitPointer (committedBundle s) d.view.logT) (data : (committedBundle s).Data)
    (keeps : JoinKeepsData d.stage data) {outerOk : d.host.Outer → Prop}
    (preExact : ExactlyPricedBy (FullShape.routerSlotsRows full) d.preSpec)
    (afterExact : ExactlyPricedBy (FullShape.memoryValueRows full) d.afterSpec)
    (priced : CycleRowsPriceJoin d.stage linkError (lift (FullShape.routerCyclesRows full)))
    (hPre : d.link.PreSound
      (d.link.portedExit (committedInventory placed pc geometry admitted hlogs mirrors inputs)
        sent reported reported_after) digits data outerOk
      (ledgerError (FullShape.routerSlotsRows full) d.preSpec))
    (joined : σ → d.host.Joined) (joined_merge : ∀ v z, joined (d.merge v z) = z) (i : I) :
    let held := PortExitHolds placed pc geometry admitted hlogs mirrors inputs
    (Schedule.stageStep (hb.withJoinSteps d r) ext .routerSlots).CheckedAt
        (FullShape.routerSlotsRows full) i data
        (fun v => JoinStart d.host digits data outerOk (d.outerOf i v) (d.sigmaOf i v)
          (d.lambdasOf i v))
        (fun v => d.stage.InputHolds (d.link.statement (r.preOf v)) data ∧
          held (sent (r.preOf v)) data) ∧
      (Schedule.stageStep (hb.withJoinSteps d r) ext .routerCycles).CheckedAt
        (lift (FullShape.routerCyclesRows full)) i data
        (fun v => d.stage.InputHolds (d.link.statement (r.preOf v)) data ∧
          held (sent (r.preOf v)) data)
        (fun v => d.stage.OutputHolds (r.outOf v) data ∧ held (sent (r.preOf v)) data) ∧
      (Schedule.stageStep (hb.withJoinSteps d r) ext .memoryValue).CheckedAt
        (FullShape.memoryValueRows full) i data
        (fun v => d.stage.OutputHolds (r.outOf v) data ∧ held (sent (r.preOf v)) data)
        (fun v => d.stage.OutputHolds (d.link.cycleOutput (joined v)) data ∧
          held (reported (joined v)) data) := by
  intro held
  rw [HostBatches.stageStep_withJoinSteps_routerSlots,
    HostBatches.stageStep_withJoinSteps_routerCycles,
    HostBatches.stageStep_withJoinSteps_memoryValue]
  exact ⟨r.preStep_checkedAt placed pc geometry admitted hlogs mirrors inputs sent reported
      reported_after digits data _ preExact hPre i,
    r.joinStep_checkedAt linkError agree contract linkSound data keeps _ priced
      (fun u => held (sent u) data) i,
    r.afterStep_checkedAt sent reported reported_after held data _ afterExact joined
      joined_merge i⟩

end Host

end BinaryJoltQed.Piop.Composition.Full
