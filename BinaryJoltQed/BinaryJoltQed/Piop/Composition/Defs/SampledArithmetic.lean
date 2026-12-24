import BinaryJoltQed.Piop.Composition.Defs.Arithmetic

/-!
# The prime source of a plan with Rust's sampler

A plan with a sampled prime draws it with Rust's sampler, whose work meter depends on the plan's
rank, interval and reservation, on the defect bound of the integer system and on the transcript
cursor when the prime phase starts. A plan with the fixed prime draws nothing.

## Main definitions

* `sampledSchedule`: the prime schedule a plan publishes at a cursor.
* `sampledWork`: the sampler's work meter for that schedule.
* `sampledSource`: the plan's prime source, with Rust's sampler for a sampled prime.

## Main results

`sampledWork_eq_samplerWork` in `Proofs/SampledArithmetic.lean` identifies the meter with the one
of the schedule the plan selects; no proof of the composition uses it.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Integer

/-- **The prime schedule a plan publishes at a cursor**: the plan's rank, interval choice and
work reservation, the defect bound of `system`, and `cursor` as the transcript cursor when the
prime phase starts. A fixed plan has no interval choice and takes the first; its meter is never
read. The reservation is capped at the work budget and each cursor position at the lane rate.
Rust rejects a larger reservation (`PrimeError::WorkReservation`), the capped reservation gives
the same meter, and Rust's cursor never passes the rate.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::new` -/
def sampledSchedule (plan : Spec.BitzPlan) (system : IntegerSystem) (cursor : LaneCursor) :
    PrimeSchedule where
  system := system
  rank := plan.rank
  choice := match plan.prime with
    | .fixed => 0
    | .sampled choice => choice
  reservation := min plan.reservation workBudget
  reservation_le := min_le_right _ _
  entryCursor := ⟨min cursor.absorbed laneRate, min cursor.squeezed laneRate⟩
  entry_bounded := ⟨min_le_right _ _, min_le_right _ _⟩

/-- **The sampler's work meter for a plan**: the allowance left after the plan's reservation and
the projection grind, and the charge of each raw draw from the lane cursor at the prime phase.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::new`, called by
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_branch` with the transcript's
lane cursor. -/
def sampledWork (plan : Spec.BitzPlan) (system : IntegerSystem) (cursor : LaneCursor) :
    SamplerWork :=
  (sampledSchedule plan system cursor).samplerWork

/-- **The prime source of a plan with Rust's sampler**: the published fixed prime for a fixed
plan, and for a sampled plan the published interval of its choice with the meter `sampledWork`.
The interval carries only a nonemptiness bound, as in `idealInterval`; the sampler reads only
its endpoints.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def sampledSource (plan : Spec.BitzPlan) (system : IntegerSystem) (cursor : LaneCursor) :
    PrimeSource :=
  match plan.prime with
  | .fixed => fixedSource plan.rank
  | .sampled choice => .sampled (idealInterval plan.rank choice) (sampledWork plan system cursor)

end BinaryJoltQed.Piop.Composition
