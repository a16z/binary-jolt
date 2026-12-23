import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.CycleJoinStage

/-!
# A host that runs the cycle join at `router.cycles`

`HostBatches.RunsCycleJoin hb d` says that the host `hb` runs the cycle join stage `d` at
`router.cycles`. This file builds such a host from any host: it replaces the step at
`router.cycles` by the stage's step and keeps every other part. So `RunsCycleJoin` is a theorem
for it, not a premise.

The host keeps its `memory.bytecode` stage. A host whose bytecode stage is the port batch keeps
that batch, so one host can run both binary steps.

## Main definitions

* `HostBatches.withCycleJoin`: the host with the cycle join at `router.cycles`.

## Main results

* `HostBatches.withCycleJoin_runsCycleJoin`: that host runs the cycle join.
* `HostBatches.stageStep_withCycleJoin`: the schedule runs the cycle join at `router.cycles`.
* `HostBatches.withCycleJoin_step_of_ne`, `HostBatches.withCycleJoin_bytecode`: every other
  stage is the original host's.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open Interactive

variable {I : Type} {B : OracleBundle} {σ : Type}

/-- **The host with the cycle join at `router.cycles`.** Its step at `router.cycles` is the
step of the cycle join stage `d`. Every other step, the start value, the bytecode stage and the
closing script are those of `hb`.
`crates/binary-jolt-verifier/src/verifier.rs:72` (`verify_body`, the call of `read_cycles`) -/
def HostBatches.withCycleJoin (hb : HostBatches I B σ) (d : CycleJoinStage I B σ) :
    HostBatches I B σ :=
  { hb with step := fun st => if st = .routerCycles then d.toStep else hb.step st }

variable (hb : HostBatches I B σ) (d : CycleJoinStage I B σ)

/-- **The built host runs the cycle join.** -/
theorem HostBatches.withCycleJoin_runsCycleJoin : (hb.withCycleJoin d).RunsCycleJoin d := by
  simp only [HostBatches.RunsCycleJoin, HostBatches.withCycleJoin, ite_true]

/-- **The schedule runs the cycle join at `router.cycles`**, for any extensions `ext`. -/
theorem HostBatches.stageStep_withCycleJoin (ext : Extensions I B σ) :
    stageStep (hb.withCycleJoin d) ext .routerCycles = d.toStep :=
  (hb.withCycleJoin_runsCycleJoin d).stageStep_eq ext

/-- **Every other step is the original host's.** -/
theorem HostBatches.withCycleJoin_step_of_ne {st : Stage} (ne : st ≠ .routerCycles) :
    (hb.withCycleJoin d).step st = hb.step st :=
  ite_eq_right ne

/-- **The bytecode stage is the original host's**, the port batch when `hb` has it. -/
theorem HostBatches.withCycleJoin_bytecode : (hb.withCycleJoin d).bytecode = hb.bytecode :=
  rfl

end BinaryJoltQed.Piop.Composition.Full.Schedule
