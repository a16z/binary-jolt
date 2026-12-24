import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.PlainLedger
import BinaryJoltQed.Piop.Composition.Full.Sound.PlainFirstMessage
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Encoding

/-!
# Today's protocol as full protocol parts

The epoch-1 protocol is the full configuration with every add-on off. This file writes it as a
value of `FullProtocolParts`. At a plain shape (`Schedule.PlainShape`: add-on mask 0 to 3, a public
program, no advice) its verifier after the witness message is the epoch-1 verifier after the sheet
message, read at the epoch-1 instance of the statement (`plainParts_remainingAt`).

The statement map `toEpoch1` from full public statements to epoch-1 instances is a parameter.

## The span map

The epoch-1 verifier draws the member coefficients of the cycle reduction as one challenge, and
Rust draws them with no prover message between the native coefficients and the family
coefficients (`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:204`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:168`). The epoch-1 errors
price the `k`-th priced draw of a path at row `k` of the compressed ledger, and that ledger lists
the native row at the position of the joint challenge: the number of rows before the cycle
reduction. So the joint challenge is the priced draw at that position on every path.

The span map `jointSpanFrom 0 J k` gives the priced draw at position `J` the `k` rows of the joint
draw and every other priced draw one row. With `J` the number of full ledger rows before the cycle
reduction and `k` the rows of the joint draw (`reductionLeadEvents`: the native row and one row
per family group with a claim), it is the joint span of the cycle reduction on the whole wire.

## Main definitions

* `jointSpanFrom`: `k` rows for the priced draw at position `J`, one row for each other one.
* `plainParts`: today's protocol as full protocol parts.

## Main results

* `plainParts_remainingAt`: at a plain shape the parts' verifier after the witness message is
  `plainRemaining`.
* `plainParts_wire`: at a plain shape the parts' wire is the epoch-1 wire after the sheet message.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape LedgerInputParts)
open Schedule
open BinaryJoltQed.Piop.Composition.Epoch1

/-- **The priced draw at position `J` takes `k` rows; every other priced draw takes one.** The
position of a node is `base` plus the number of priced draws above it (`challengeIndex`). Prover
messages and single-valued challenges take no row. At `base = 0` and `J` the position of the
joint draw, this is the joint span of the cycle reduction on the whole wire.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:204` (the native draw),
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:168` (the family draws) -/
def jointSpanFrom (base J k : ℕ) (p : OracleProtocolSpec) : SpanMap p := fun n =>
  if unitSpan oracleRoles p n = 1 ∧ base + challengeIndex oracleRoles p n = J then k
  else unitSpan oracleRoles p n

/-- Ledger parts with no Keccak partition, no Keccak port claim and no Xbigint record. A plain
shape reads none of them: its full ledger is the epoch-1 ledger for every parts
(`PlainLedger.schedule_eq`). -/
def plainLedgerParts : LedgerInputParts where
  keccakEarlyMembers _ := []
  keccakPort _ := ⟨0, 0, [], [], false, false⟩
  keccakPortClaims := 0
  bigint := ⟨fun _ => [], fun _ => [], fun _ => ⟨0, 0, [], [], false, false⟩, 0, 0⟩

/-- **Today's protocol as full protocol parts**, along the statement map `toEpoch1`.

* There is no hidden route and no carried value: `Route` and `Carried` are `Unit`.
* The host batches are `todayBatches` at the lane cursor `cursor` of the prime phase and at the
  public defaults (`π = 0` and the zero crossing route), read along `toEpoch1`: every host stage
  is empty and the closing script is the epoch-1 verifier after the sheet message at
  `toEpoch1 x`.
* Every extension stage is the empty step. At a plain shape none runs.
* The span map gives the joint draw of the cycle reduction its native row and one row per family
  group with a claim, and every other priced draw one row (`jointSpanFrom`).
* The honest sheets encode the run at the epoch-1 instance (`encodeSheets`).
* The ledger parts are empty (`plainLedgerParts`); a plain shape reads none of them.

At a shape that is not plain the instance says nothing: the add-ons' stages are empty steps and
the ledger parts are not Rust's there.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
def plainParts (toEpoch1 : ∀ s : Shape, PublicStatement s → Spec.Epoch1.Instance s.core)
    (cursor : Integer.LaneCursor) : FullProtocolParts where
  Route _ := Unit
  defaultRoute _ := ()
  honestRoute _ _ _ := ()
  Carried _ := Unit
  batches s := (todayBatches s cursor (fun _ => 0) UnreservedVerifier.zeroRoute).comap
    fun x => toEpoch1 s x.2
  extensions _ _ := Step.pass
  wireSpan s := jointSpanFrom 0
    (ledgerNodes (PlainLedger.fullBeforeReduction
      (s.ledgerShape (s.ledgerInputs plainLedgerParts)))).length
    (ledgerNodes (reductionLeadEvents
      (s.ledgerShape (s.ledgerInputs plainLedgerParts)))).length _
  sheets s x w := encodeSheets (toEpoch1 s x.1) w.1
  ledgerParts _ := plainLedgerParts

variable (toEpoch1 : ∀ s : Shape, PublicStatement s → Spec.Epoch1.Instance s.core)
  (cursor : Integer.LaneCursor) {s : Shape}

/-- **At a plain shape the parts' verifier after the witness message is today's.** It runs the
epoch-1 verifier after the sheet message at `toEpoch1 s x`, at `cursor` and the public defaults,
and reads the sheets of the witness message (`plainRemaining`).
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem plainParts_remainingAt (plain : PlainShape s) :
    HEq ((plainParts toEpoch1 cursor).remainingAt s ())
      (plainRemaining (toEpoch1 s) cursor (fun _ => 0) UnreservedVerifier.zeroRoute) :=
  remainingAt_eq_plainRemaining (toEpoch1 s) _ _ _ plain (plainParts toEpoch1 cursor) rfl ()
    HEq.rfl

/-- **At a plain shape the parts' wire is the epoch-1 wire after the sheet message.** -/
theorem plainParts_wire (plain : PlainShape s) :
    (plainParts toEpoch1 cursor).wire s = PublicVerifier.rest s.core := by
  let g : Unit × PublicStatement s → Spec.Epoch1.Instance s.core := fun x => toEpoch1 s x.2
  change fullWire s.derivedFacts s
    ((todayBatches s cursor (fun _ => 0) UnreservedVerifier.zeroRoute).comap g)
    (Extensions.comap g fun _ => Step.pass) = _
  rw [fullWire_comap, fullWire, fullStep_today plain]
  rfl

end BinaryJoltQed.Piop.Composition.Full
