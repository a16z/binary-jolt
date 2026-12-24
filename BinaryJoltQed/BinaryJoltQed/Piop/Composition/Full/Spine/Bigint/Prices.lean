import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.NodeCounts
import BinaryJoltQed.Piop.Composition.Full.Interface.Proof
import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.Contents

/-!
# The ledger prices of the Xbigint slots where Xbigint is on

The `prices` field of Xbigint's proof (`BigintParts.proof`) asks, where Xbigint is on, that the
ledger prices each exchange of the slots exactly, and that an exchange that does not run has no
rows (`AddonPricesMatch`). This file proves it from the per-stage row statements.

* Before `spartan.outer` the rows are the front's, then the registration's
  (`BigintRecords.registrationEvents`), which price its two draws exactly
  (`bigintRegistration_exactlyPricedBy`). The advice claims' check draws nothing and has no row.
* After `router.cycles` the rows are the record phase's and the increment's
  (`BigintRecords.recordEvents`, `bigintRecords_exactlyPricedBy`).
* The slot gathers and the cycle member draw nothing of their own: `router.slots` and
  `router.cycles` draw for them, with their own rows. So the slots have no exchange and no row at
  `beforeSlots`; nothing before `memory.bytecode` either.

## Rows not compared here

* The front's rows (`FullShape.frontEvents` under Xbigint): the front is a parameter of the
  slots, so its pricing is the premise `FrontPriced`. Its rows include the auxiliary commitment
  and the exponent forest, which the front's certificate does not cover.
* The family coefficients (`.familyGammas .bigint`) of `reduce.cycles` and the record members'
  rounds in `memory.bytecode`: the host stages price them, not the slots.

## Main definitions

* `BigintParts.FrontPriced`: the front's rows price its exchange, and it has none where the
  exchange before `spartan.outer` does not run.

## Main results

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

/-- **The front's rows price its exchange**, and the front has no row where the Xbigint
exchange before `spartan.outer` does not run. This is unproved: the front is a parameter of the
slots (`BigintParts.front`), since no module lifts the front's script `bitzFront` to an exchange
of the host, and its rows `BigintParts.frontEvents` are a parameter with it. The ledger's front
rows under Xbigint (`FullShape.frontEvents`) add the auxiliary commitment and the exponent forest
to the rows that the front's certificate covers.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`),
`crates/binary-jolt-verifier/src/bitz/front.rs:372` (`verify_arithmetic_stream`) -/
def FrontPriced (s : Shape) : Prop :=
  ExactlyPricedBy (C.frontEvents s) (C.frontSpec s) ∧
    (Addon.xbigint.runsAt s.derivedFacts s .beforeOuter = false → C.frontEvents s = [])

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

/-- **Where Xbigint is on, the ledger prices the slots**, given the front's pricing. Before
`spartan.outer` the front's rows and the registration's rows price the front followed by the
gated registration (`bigintRegistration_exactlyPricedBy`); after `router.cycles` the record rows
price the gated record phase (`bigintRecords_exactlyPricedBy`). Where an exchange does not run,
the family has no records, so the gated rows are empty, and the front has none by `front`.
`crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
theorem pricesOn {s : Shape} (on : Addon.xbigint.enabled s.configuration = true)
    (front : C.FrontPriced s) : AddonPricesMatch H .xbigint (C.slots replay).contents s := by
  intro p
  refine ⟨⟨fun _ => ?_, fun hosted => absurd hosted (by rw [xbigint_hostedAt]; decide)⟩,
    fun _ idle => ?_⟩
  · rw [C.slots_events_of_on replay on, C.slots_spec_of_on replay on]
    cases p
    · refine ExactlyPricedBy.append front.1 fun _ => ?_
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
      rw [off, front.2 idle]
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
