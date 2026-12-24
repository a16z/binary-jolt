import BinaryJoltQed.Piop.Composition.Full.Interface.AddonPricing
import BinaryJoltQed.Piop.Composition.Full.Interface.Exchange

/-!
# The Xbigint record phase, as an exchange

After `router.cycles` the verifier prepares the Xbigint record reductions
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:465`, `RegisteredBigint::prepare`).

1. It checks the shape of the cycle stage's Xbigint values: one coverage count per class, the
   obsolete lane value and tag zero, one pushed weight per gather weight, and each pushed weight
   on its class at offset zero (`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:477-509`).
2. It draws the `BigintRecord` phase: the pushed-weight coefficients, then per class its
   coverage coefficient $\beta$ and its pointer certificate's draws
   (`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:483-528`,
   `crates/binary-jolt-verifier/src/bitz/bridge/bigint_record.rs:151-153`).
3. When the cycle stage sends the increment, it draws one coefficient for its column read
   (`crates/binary-jolt-verifier/src/verifier/lanes.rs:469`, `increment_claim`).

Each class's record member then takes the input $\mu_A P_A + \mu_I P_I + \beta\, c$
(`Bigint.RecordReduction.inputClaim`), which the bytecode batch checks.

The script runs all shape checks before the phase. Rust runs the pushed-weight checks inside the
phase, between draws, but they read only the cycle stage's values and the registration's
gathers, which are fixed before the phase. So a run that fails one rejects in both orders.

## Main definitions

* `recordsExchange`: the shape check, the phase vector and the increment coefficient.

## Main statements

* `recordsExchange_exactlyPricedBy`: the ledger's rows `BigintRecords.recordEvents` price the
  exchange exactly.

## What is missing for a certificate

No statement of the Xbigint library bounds the error of these draws, so the exchange has no
certificate yet. It needs two statements, in `Piop/Bigint/Proofs/`:

* the split of the phase vector into each class's draws `Bigint.ClassDraws` in Rust's order
  (the shared pushed-weight coefficients, then $\beta$, the point and the mirror coefficients of
  each class), as `Bigint.splitGammas` does for the registration;
* a bound on the record members' input claims at those draws: when a reported pushed weight or
  coverage count is false, the input $\mu_A P_A + \mu_I P_I + \beta\, c$ equals the true one with
  probability at most $1/q$, and with true values it is the cube sum of the record member's
  summand (`Bigint.RecordReduction.member`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts

open Interactive Verifier.Transcript

variable {O : OracleBundle} {R : Type}

/-- **The Xbigint record phase, as an exchange.** The verifier checks `shapeOk`, draws the
record phase's vector of `D` coordinates and then the increment's one coefficient, and passes
both on with `after` of them (the transcript after the draws, for the host).

How to read the check: `shapeOk` stands for Rust's shape checks on the cycle stage's Xbigint
values: one coverage count per class, a zero obsolete lane value and tag, as many pushed weights
as gather weights, and each gather weight on its class at offset zero.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:477` (coverage count),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:480` (obsolete lane),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:485` (pushed count),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:507` (weight class and offset),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:483` (the phase),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:534` (`increment_claim`) -/
def recordsExchange {T : Type} (D : ℕ) (shapeOk : Bool)
    (after : (Fin D → F128) → (Fin 1 → F128) → T) :
    StageExchange O R ((Fin D → F128) × (Fin 1 → F128) × T) (bigintRecordsProtocolSpec D) where
  uniform := inferInstance
  protocol _ := Choreo.check "bigint record shape" shapeOk
    (.challenge _ fun v => .challenge _ fun w => Choreo.done (v, w, after v w) (OracleMap.id O))
  public_eq _ _ := rfl

/-- **The record phase is exactly priced by its rows**: the `BigintRecord` phase over the record
groups, then the increment's plain draw. -/
theorem recordsExchange_exactlyPricedBy (records : Ledger.Full.BigintRecords) :
    ExactlyPricedBy records.recordEvents
      (bigintRecordsProtocolSpec (Ledger.Epoch1.coordinates records.recordGroups)) :=
  bigintRecords_exactlyPricedBy records

end BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts
