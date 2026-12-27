import BinaryJoltQed.Piop.Integer.Proofs.PrimaryProducts
import BinaryJoltQed.Piop.Stages.M.Front.Selected

/-!
# The integer front at a selected plan, with no premise on the plan

The stage layer bounds the completeness error of the RV64IM integer front at a plan the planner
selected for admitted capacities, given `Stages.SelectedPlansAffordable`: every such plan with a
sampled prime leaves room in the work budget for one sampler attempt. That proposition is
`Integer.AdmittedSelectedPlanAllowanceCovers`, which `admittedSelectedPlanAllowanceCovers` proves
from the bound `primaryProductsWithin` on the prime-field products of the P1 layout. This file
joins the two, so the bound holds with no premise on the plan's reservation.

## Main statements

* `selectedPlansAffordable`: every selected plan over admitted capacities with a sampled prime
  leaves room for one sampler attempt.
* `Stages.Rv64imContext.bitzFrontOStage_cErrBound_lt_one_selected`: at a selected plan the
  front's completeness error is at most $0.2555$, so below one.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

/-- **Every plan the planner selects for admitted capacities leaves room for one sampler
attempt**, in the form the stage layer states it.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem selectedPlansAffordable : Stages.SelectedPlansAffordable :=
  admittedSelectedPlanAllowanceCovers primaryProductsWithin

end BinaryJoltQed.Piop.Integer

namespace BinaryJoltQed.Piop.Stages.Rv64imContext

open BinaryJoltQed.Piop.Integer
open scoped ENNReal

/-- **The integer front at a plan the planner selected for admitted capacities is complete with
error at most $0.2555$**, so below one. The plan leaves room for one sampler attempt
(`Integer.selectedPlansAffordable`), so the meter covers an attempt at every lane cursor and the
sampler aborts with probability at most $0.2555$ (`Integer.primeSchedule_abort_le_at`). The bound
takes no premise on the plan's reservation; it takes the selected source and the published prime
facts `hProth`, `hCount`.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::new` -/
theorem bitzFrontOStage_cErrBound_lt_one_selected (ctx : Rv64imContext)
    {hProth : ProthPrimesPrime} {hCount : PublishedPrimeCountBound}
    (selected : ctx.SelectedSource hProth hCount) :
    ctx.bitzFrontOStage.cErrBound ≤ 2555 / 10000 ∧ ctx.bitzFrontOStage.cErrBound < 1 :=
  ctx.bitzFrontOStage_cErrBound_lt_one_of_covers selectedPlansAffordable selected

end BinaryJoltQed.Piop.Stages.Rv64imContext
