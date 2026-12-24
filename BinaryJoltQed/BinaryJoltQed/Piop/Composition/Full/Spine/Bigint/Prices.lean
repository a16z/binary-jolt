import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.NodeCounts
import BinaryJoltQed.Piop.Composition.Full.Interface.Proof
import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.Contents

/-!
# The ledger prices of the Xbigint slots where Xbigint is on

The `prices` field of Xbigint's proof (`BigintParts.proof`) asks, where Xbigint is on, that the
ledger prices each exchange of the slots exactly, and that an exchange that does not run has no
rows (`AddonPricesMatch`). This file proves it from the per-stage row statements.

* Before `spartan.outer` the rows are the front's, where the shape has an Xbigint front: the
  ledger's prime rows and integer-argument rows price the front's head
  (`prime_exactlyPricedBy`, `integerArgument_exactlyPricedBy`), then the tail's rows. Then come
  the registration's
  (`BigintRecords.registrationEvents`), which price its two draws exactly
  (`bigintRegistration_exactlyPricedBy`). The advice claims' check draws nothing and has no row.
* After `router.cycles` the rows are the record phase's and the increment's
  (`BigintRecords.recordEvents`, `bigintRecords_exactlyPricedBy`).
* The slot gathers and the cycle member draw nothing of their own: `router.slots` and
  `router.cycles` draw for them, with their own rows. So the slots have no exchange and no row at
  `beforeSlots`; nothing before `memory.bytecode` either.

## Rows not compared here

* The tail of the front: the auxiliary commitment and the exponent forest, a parameter of the
  slots with its rows, so its pricing is the premise `TailPriced`.
* That the slots' front rows are the ledger's (`FullShape.frontEvents`): the slots read the
  ledger's arithmetic front as the parameter `BigintParts.arithmetic`, which no statement ties
  to `Shape.arithmeticFront` yet.
* The family coefficients (`.familyGammas .bigint`) of `reduce.cycles` and the record members'
  rounds in `memory.bytecode`: the host stages price them, not the slots.

## Main definitions

* `BigintParts.TailPriced`: the tail's rows price the tail.

## Main results

* `BigintParts.frontEvents_exactlyPricedBy`: the front's rows price the gated front, given the
  tail's pricing.
* `BigintParts.pricesOn`: where Xbigint is on, the ledger prices the slots.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive
open Spec.Full.Epoch1 (Shape)
open Schedule (Addon familyOccupied)

/-- **A gated exchange is priced by gated rows.** Where the flag is off, both are empty. -/
theorem exactlyPricedBy_gate {e : List Ledger.Full.Event} {q : OracleProtocolSpec} :
    (b : Bool) → ExactlyPricedBy e q → ExactlyPricedBy (if b = true then e else []) (gateSpec b q)
  | false, _ => exactlyPricedBy_done
  | true, h => h

/-- Xbigint has no exchange in a host stage. -/
theorem xbigint_hostedAt (p : ExchangePosition) : Addon.xbigint.hostedAt p = false := by
  cases p <;> rfl

/-- **The Xbigint exchange after `router.cycles` runs where Xbigint is on and its family has
records.** `crates/binary-jolt-verifier/src/verifier/lanes.rs:461` -/
theorem xbigint_runsAt_afterCycles (s : Shape) :
    Addon.xbigint.runsAt s.derivedFacts s .afterCycles =
      (Addon.xbigint.enabled s.configuration && familyOccupied s .bigint) := by
  simp only [Schedule.Addon.runsAt, Schedule.Addon.callStage?, Schedule.Addon.stagesAt,
    Schedule.Addon.partCondition, List.find?_cons, List.find?_nil, Schedule.Stage.condition,
    Schedule.Condition.holds]
  cases familyOccupied s .bigint <;> rfl

/-- **The Xbigint exchange before `spartan.outer` runs where its family has records**, whether
or not the front runs. `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:136` -/
theorem xbigint_runsAt_beforeOuter {s : Shape} (on : Addon.xbigint.enabled s.configuration = true)
    (occupied : familyOccupied s .bigint = true) :
    Addon.xbigint.runsAt s.derivedFacts s .beforeOuter = true := by
  simp only [Schedule.Addon.runsAt, Schedule.Addon.callStage?, Schedule.Addon.stagesAt,
    Schedule.Addon.partCondition, List.find?_cons, Schedule.Stage.condition,
    Schedule.Condition.holds, on, occupied, Bool.true_and]
  split <;> rfl

namespace BigintParts

variable {H : Host} (C : BigintParts H.toHostObjects) (replay : C.Replay)

/-- **The tail's rows price the tail.** This is unproved: the tail of the front (the auxiliary
commitment and the exponent forest) is a parameter of the slots (`BigintParts.tail`), and its
rows `BigintParts.tailEvents` are a parameter with it. With the tail's spec stated as the
library's payload and forest parts, `auxiliaryCommit_exactlyPricedBy` and
`frontForest_exactlyPricedBy` prove it at the plan's schedule.
`crates/binary-jolt-verifier/src/bitz/front.rs:389` (the auxiliary commitment),
`crates/binary-jolt-verifier/src/bitz/front.rs:397` (`verify_exponent`) -/
def TailPriced (s : Shape) : Prop :=
  ExactlyPricedBy (C.tailEvents s) (C.tailSpec s)

/-- **The front's rows price the gated front.** Where the shape has an Xbigint front, the
ledger's prime rows price the prime phase and its integer-argument rows the integer argument, at
the dimensions of `agrees`, and the tail's rows the tail. Elsewhere both are empty.
`crates/binary-jolt-verifier/src/bitz/front.rs:372` (`verify_arithmetic_stream`) -/
theorem frontEvents_exactlyPricedBy (s : Shape) (tail : C.TailPriced s) :
    ExactlyPricedBy (C.frontEvents s) (gateSpec (frontRuns s) (C.frontSpec s)) :=
  exactlyPricedBy_gate _ (((prime_exactlyPricedBy _ _ (C.agrees s).prime).append fun _ =>
    integerArgument_exactlyPricedBy _ _ (C.agrees s).logRecords (C.agrees s).logBits
      (C.agrees s).equations).append fun _ => tail)

/-- **Where the shape has an Xbigint front, the Xbigint exchange before `spartan.outer`
runs.** `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:126` -/
theorem xbigint_runsAt_beforeOuter_of_front {s : Shape}
    (on : Addon.xbigint.enabled s.configuration = true) (runs : frontRuns s = true) :
    Addon.xbigint.runsAt s.derivedFacts s .beforeOuter = true := by
  simp only [frontRuns] at runs
  simp only [Schedule.Addon.runsAt, Schedule.Addon.callStage?, Schedule.Addon.stagesAt,
    Schedule.Addon.partCondition, List.find?_cons, Schedule.Stage.condition,
    Schedule.Condition.holds, on, runs, Bool.true_and, Option.isSome_some]

/-- Where the Xbigint exchange before `spartan.outer` does not run, the front has no rows. -/
theorem frontEvents_of_idle {s : Shape} (on : Addon.xbigint.enabled s.configuration = true)
    (idle : Addon.xbigint.runsAt s.derivedFacts s .beforeOuter = false) :
    C.frontEvents s = [] := by
  have off : frontRuns s = false := by
    cases h : frontRuns s
    · rfl
    · exact absurd (xbigint_runsAt_beforeOuter_of_front on h) (by rw [idle]; decide)
  simp only [frontEvents, off, Bool.false_eq_true, ↓reduceIte]

/-- Where Xbigint is on, the slots' rows are those of `contents`. -/
theorem slots_events_of_on {s : Shape} (on : Addon.xbigint.enabled s.configuration = true)
    (p : ExchangePosition) : (C.slots replay).contents.events s p = C.contents.events s p := by
  simp only [slots, gatedContents, on, ↓reduceIte]

/-- Where Xbigint is on, the slots' protocols are those of `contents`. -/
theorem slots_spec_of_on {s : Shape} (on : Addon.xbigint.enabled s.configuration = true)
    (p : ExchangePosition) : (C.slots replay).contents.spec s p = C.contents.spec s p := by
  simp only [slots, gatedContents]
  rw [on]
  rfl

/-- **Where Xbigint is on, the ledger prices the slots**, given the tail's pricing. Before
`spartan.outer` the front's rows and the registration's rows price the front followed by the
gated registration (`bigintRegistration_exactlyPricedBy`); after `router.cycles` the record rows
price the gated record phase (`bigintRecords_exactlyPricedBy`). Where an exchange does not run,
the family has no records and the shape has no front, so the gated rows are empty.
`crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
theorem pricesOn {s : Shape} (on : Addon.xbigint.enabled s.configuration = true)
    (tail : C.TailPriced s) : AddonPricesMatch H .xbigint (C.slots replay).contents s := by
  intro p
  refine ⟨⟨fun _ => ?_, fun hosted => absurd hosted (by rw [xbigint_hostedAt]; decide)⟩,
    fun _ idle => ?_⟩
  · rw [C.slots_events_of_on replay on, C.slots_spec_of_on replay on]
    cases p
    · refine ExactlyPricedBy.append (C.frontEvents_exactlyPricedBy s tail) fun _ => ?_
      have run := ExactlyPricedBy.append
        (exactlyPricedBy_gate (occupied s)
          (bigintRegistration_exactlyPricedBy (s.bigintRecords (C.recordParts s))))
        fun _ => exactlyPricedBy_done
      rwa [List.append_nil] at run
    · exact exactlyPricedBy_done
    · exact exactlyPricedBy_gate _ (bigintRecords_exactlyPricedBy _)
    · exact exactlyPricedBy_done
  · rw [C.slots_events_of_on replay on]
    cases p
    · have off : occupied s = false := by
        cases h : occupied s
        · rfl
        · exact absurd (xbigint_runsAt_beforeOuter on h) (by rw [idle]; decide)
      change C.frontEvents s ++ (if occupied s = true then _ else []) = []
      rw [off, C.frontEvents_of_idle on idle]
      rfl
    · rfl
    · have off : occupied s = false := by
        rw [xbigint_runsAt_afterCycles, on, Bool.true_and] at idle
        exact idle
      change (if occupied s = true then _ else []) = []
      rw [off]
      rfl
    · rfl

end BigintParts

end BinaryJoltQed.Piop.Composition.Full.Spine
