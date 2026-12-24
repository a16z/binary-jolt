import BinaryJoltQed.Piop.Integer.Proofs.Affordable
import BinaryJoltQed.Spec.Defs.Plan
import Batteries.Tactic.OpenPrivate

/-!
# The room a selected plan leaves for the prime sampler

The planner's work check bounds the reservation of a selected plan with a sampled prime by the
budget minus that interval's expected sampler charge, and every such charge is at least 20,160
units. So the reservation is at most 241,984 units. One sampler attempt needs it at most
227,470.

That is not enough in general. For the capacities `wideCounts` the P1 layout prices 28,253
prime-field products, and the planner selects the five-level chain with row exponents
$(12, 12, 12, 12, 12)$ over $2^{36}$ bits. The reservation of that plan is 227,716 units, so
`SelectedPlanAllowanceCovers` fails. Lean's compiled evaluation of `Spec.selectedPlan`
returns that plan; the kernel cannot check the evaluation, which runs through well-founded
definitions such as `String.splitOn`, `List.mergeSort` and `Nat.clog`. These capacities sum to
more than $2^{27}$, so no admitted header declares them.

## Main definitions

* `wideCounts`, `WideCountsSelected`: the capacities and the plan the planner selects for them
  (evaluated, unproved).
* `AdmittedSelectedPlanAllowanceCovers`: the condition for every capacity vector that admission
  accepts (unproved).

## Main results

* `selected_reservation_le`: a selected plan with a sampled prime has a reservation of at most
  241,984 units.
* `not_selectedPlanAllowanceCovers`: the selected plan of `wideCounts` refutes
  `SelectedPlanAllowanceCovers`.
-/

namespace BinaryJoltQed.Piop.Integer

open Spec (BitzPlan BitzLayout BitzPrime BitzLevel selectedPlan)
open BinaryJoltQed.Piop.Integer.Records (MLayout)
open private Candidate Candidate.plan priceSchedule bestSchedule samplerCharge
  from BinaryJoltQed.Spec.Defs.Plan

/-- The plan the search returns comes from a priced chain, which fits the work budget together
with the expected sampler charge. -/
private theorem best_work {kind : BitzLayout} {layout : MLayout} {plan : BitzPlan}
    (best : bestSchedule kind layout = some plan) :
    plan.reservation + samplerCharge plan.rank plan.prime ≤ workBudget := by
  obtain ⟨candidate, head, rfl⟩ := Option.map_eq_some_iff.mp best
  obtain ⟨_, _, price⟩ :=
    List.mem_filterMap.mp (List.mem_mergeSort.mp (List.mem_of_head? head))
  unfold priceSchedule at price
  obtain ⟨_, _, inTable⟩ := Option.bind_eq_some_iff.mp price
  split at inTable
  · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq]
      at inTable
    obtain ⟨_, _, _, _, _, fits, rfl⟩ := inTable
    revert fits
    unfold guard
    split
    · intro _
      assumption
    · intro fits
      cases fits
  · contradiction

/-- Every published interval charges at least 20,160 units for the sampler.
`crates/binary-jolt-verifier/src/bitz/plan/sampler.rs::expected_charge` -/
private theorem charge_ge (rank : Fin 12) (choice : Fin 5) :
    20160 ≤ samplerCharge rank (.sampled choice) := by
  revert rank choice
  decide

/-- **A selected plan with a sampled prime reserves at most 241,984 units**: the planner admits
the plan only when its reservation plus the interval's expected sampler charge fits the budget
of 262,144 units, and every charge is at least 20,160 units. One sampler attempt needs a
reservation of at most 227,470 units (`AllowanceCovers`).
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select` -/
theorem selected_reservation_le {counts : Fin Verifier.mClassCount → ℕ} {plan : BitzPlan}
    {choice : Fin 5} (selected : selectedPlan counts = some plan)
    (sampled : plan.prime = .sampled choice) : plan.reservation + 20160 ≤ workBudget := by
  have best : ∃ kind layout, bestSchedule kind layout = some plan := by
    unfold selectedPlan at selected
    obtain ⟨_, _, bounded⟩ := Option.bind_eq_some_iff.mp selected
    obtain ⟨_, _, routed⟩ := Option.bind_eq_some_iff.mp bounded
    dsimp only at routed
    split at routed
    · rename_i hPrimary
      cases Option.some.inj routed
      exact ⟨_, _, hPrimary⟩
    · obtain ⟨_, _, shared⟩ := Option.bind_eq_some_iff.mp routed
      exact ⟨_, _, shared⟩
  obtain ⟨_, _, best⟩ := best
  have work := best_work best
  rw [sampled] at work
  have charge := charge_ge plan.rank choice
  omega

/-- Capacities of the thirteen M classes, in catalogue order, for which the selected plan
leaves too little room for a sampler attempt. Every capacity is $2^k - 1$, so each class has
$k$ rank spans, and no class widens. They sum to more than $2^{27}$, which admission rejects
(`Full.Epoch1.mCapacity_le_of_admitted`). -/
def wideCounts : Fin Verifier.mClassCount → ℕ :=
  ![2 ^ 24 - 1, 2 ^ 25 - 1, 2 ^ 23 - 1, 2 ^ 24 - 1, 2 ^ 23 - 1, 2 ^ 25 - 1, 2 ^ 24 - 1,
    2 ^ 24 - 1, 2 ^ 25 - 1, 2 ^ 25 - 1, 2 ^ 26 - 1, 2 ^ 24 - 1, 2 ^ 26 - 1]

/-- The plan the planner selects for `wideCounts`: the P1 layout with $2^{29}$ slots and
$2^{36}$ bits, five levels of $2^{12}$ rows, the first interval of the rank-12 prime table and a
reservation of 227,716 units. **Unproved**: Lean's compiled evaluation of `selectedPlan` returns
this plan, but the kernel cannot reduce the well-founded definitions it runs through. A proof
needs structurally recursive replacements of `String.splitOn`, `List.mergeSort`, `Nat.clog` and
`Nat.log` in the planner, or rewriting lemmas that compute them on these inputs.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
def WideCountsSelected : Prop :=
  selectedPlan wideCounts = some ⟨.primary, 29, 36,
    [⟨36, 12⟩, ⟨31, 12⟩, ⟨26, 12⟩, ⟨21, 12⟩, ⟨16, 12⟩], 11, .sampled 0, 227716, some 1⟩

/-- **The planner can select a plan that leaves too little room for an attempt**: if the
planner selects the plan `WideCountsSelected` describes, `SelectedPlanAllowanceCovers` fails,
since 227,716 + 34,674 exceeds the budget of 262,144 units. -/
theorem not_selectedPlanAllowanceCovers (selected : WideCountsSelected) :
    ¬ SelectedPlanAllowanceCovers := fun covers =>
  absurd (covers wideCounts _ 0 selected rfl) (by unfold AllowanceCovers workBudget; decide)

/-- **Every plan selected for admitted capacities leaves room for one sampler attempt.**
Unproved. Admission bounds the summed M capacities by $2^{27}$
(`Full.Epoch1.mCapacity_le_of_admitted`). A search over capacity vectors with that bound, run outside
Lean on a port of the planner that is not in this repository, found no selected reservation
above about 210,100 units, against the limit of 227,470. A proof needs two facts. For the shared layout, the census bounds of
`Spec.PriceBounds` give a reservation of at most `Spec.reservationBound` of the chain, which the
same port puts at 210,177 units at most for every published chain within the row cap. For the
P1 layout, it needs a bound on the prime-field products of the layout: at $2^{36}$ bits about
28,000 products already exceed the limit (`wideCounts` has 28,253).
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select` -/
def AdmittedSelectedPlanAllowanceCovers : Prop :=
  ∀ (counts : Fin Verifier.mClassCount → ℕ) (plan : BitzPlan) (choice : Fin 5),
    ∑ i, counts i ≤ 2 ^ 27 → selectedPlan counts = some plan → plan.prime = .sampled choice →
      AllowanceCovers plan

end BinaryJoltQed.Piop.Integer
