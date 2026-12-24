import BinaryJoltQed.Piop.Composition.Full.Interface.Host.GapPricing

/-!
# The Xbigint increment draw

After the cycle stage, the verifier prepares Xbigint's records and then draws the column
coefficient of the increment read (`crates/binary-jolt-verifier/src/verifier/lanes.rs:461-472`).
Rust always draws it when Xbigint has records: the cycle values decode the increment
unconditionally (`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:108`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:114`), `increment_claim` reads it through
the one `Inc` read of `RamPost` (`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:540`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:171`), and `ReadPlan::column_claim` draws
one scalar per read (`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs:155`).

The configured join draws it always (`Integer.Bridge.bigintSpec`). The ledger draws it only when
`BigintRecords.increment` is set, and the shape takes that flag as a parameter
(`Spec.Full.Epoch1.BigintRecordParts.increment`). So the ledger agrees with Rust exactly for the
shapes that set the flag. For those, the ledger's rows price the configured join's Xbigint
protocol exactly (`bigintSpec_exactlyPricedBy`).

## Main results

* `drawSpec_exactlyPricedBy`: a priced vector draw prices the configured join's vector draw.
* `exactlyPricedBy_scalarDraw`: a plain draw of one coefficient prices one scalar challenge.
* `bigintSpec_exactlyPricedBy`: with the increment sent, the Xbigint record rows price the
  configured join's Xbigint protocol.
* `bigintStage_exactlyPricedBy`: the same for the stage's rows of a full shape.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Verifier.Transcript (F128)
open Ledger (ChallengeGroup group)
open Ledger.Epoch1 (coordinates)
open Ledger.Full (FullShape)

/-- **A priced vector draw of the ledger prices the configured join's vector draw.** The join
draws the coordinates of `groups` as one vector, and nothing when there is none
(`Integer.Bridge.drawSpec`). The ledger leaves the draw out in that case too. -/
theorem drawSpec_exactlyPricedBy (site : Ledger.Full.Site) {guard : Ledger.Epoch1.Guard}
    (groups : List ChallengeGroup) (priced : guard.priced = true) :
    ExactlyPricedBy (Ledger.Full.draw site guard groups)
      (Integer.Bridge.drawSpec (coordinates groups)) := by
  have width := ledgerNodes_draw_length site groups priced
  cases count : coordinates groups with
  | zero =>
    rw [count, ite_eq_left rfl] at width
    exact ExactlyPricedBy.of_length_eq (e := []) width.symm exactlyPricedBy_done
  | succ m =>
    have draw := exactlyPricedBy_vectorDraw site groups priced exactlyPricedBy_done
    rw [List.append_nil, count] at draw
    exact draw

/-- **A plain draw of one coefficient prices one scalar challenge**, as `column_claim` draws for
one read (`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs:155`). -/
theorem exactlyPricedBy_scalarDraw (site : Ledger.Full.Site) :
    ExactlyPricedBy (Ledger.Full.plainLinear site 1)
      (OracleProtocolSpec.challenge F128 OracleProtocolSpec.done) := by
  have run := ExactlyPricedBy.challenge (C := F128) (e₁ := Ledger.Full.plainLinear site 1) ?_
    exactlyPricedBy_done
  · rw [List.append_nil] at run
    exact run
  rw [drawWidth_challenge, ite_eq_right (not_subsingleton F128), Ledger.Full.plainLinear,
    ledgerNodes_draw_length site _ rfl, coordinates_group]
  rfl

/-- **With the increment sent, the Xbigint record rows price the configured join's protocol.**
The rows are the record phase and the plain draw of the increment's coefficient. The configured
join draws the record coefficients as one vector, then the increment's coefficient as one scalar
(`Integer.Bridge.bigintSpec`).

`sent` says that the ledger lists the increment's draw. Rust always draws it
(`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:114`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs:469`); the shape takes it as a parameter.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:461` (`RouterSession::read_cycles`) -/
theorem bigintSpec_exactlyPricedBy (records : Ledger.Full.BigintRecords)
    (sent : records.increment = true) :
    ExactlyPricedBy records.recordEvents
      (Integer.Bridge.bigintSpec (some (coordinates records.recordGroups))) := by
  unfold Ledger.Full.BigintRecords.recordEvents
  rw [sent, ite_eq_left rfl]
  exact ExactlyPricedBy.append (drawSpec_exactlyPricedBy .bigintRecord records.recordGroups rfl)
    fun _ => exactlyPricedBy_scalarDraw .bigintIncrement

/-- **The Xbigint stage's rows price the configured join's Xbigint protocol**, when the shape
sends the increment with its records. Without Xbigint records, both are empty.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:461` (`RouterSession::read_cycles`) -/
theorem bigintStage_exactlyPricedBy (full : FullShape)
    (sent : ∀ records ∈ full.bigint, records.increment = true) :
    ExactlyPricedBy (FullShape.stageRows full .bigintRecords)
      (Integer.Bridge.bigintSpec (full.bigint.map fun records =>
        coordinates records.recordGroups)) := by
  unfold FullShape.stageRows
  cases bigint : full.bigint with
  | none => exact exactlyPricedBy_done
  | some records => exact bigintSpec_exactlyPricedBy records (sent records bigint)

end BinaryJoltQed.Piop.Composition.Full
