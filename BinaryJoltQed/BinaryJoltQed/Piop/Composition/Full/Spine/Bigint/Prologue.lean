import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Inputs.Assembly
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.OuterFront
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Derived

/-!
# The sparse prologue under Xbigint

With Xbigint on, the outer stage starts with the sparse prologue of the Xbigint version of the
BitZ front (`crates/binary-jolt-verifier/src/verifier/outer.rs:70`, `verify_batch`). The
prologue has no Xbigint member and draws nothing for an Xbigint class:

* it walks the M blocks of the integer layout only, and draws a comparison, the decoder
  coefficients and a sign extension per M block
  (`crates/binary-jolt-verifier/src/bitz/sparse.rs:773`, `SparsePrologue::draw_in`);
* it rejects a decoder input of an Xbigint class, so a proof that passes has none
  (`crates/binary-jolt-verifier/src/bitz/sparse.rs:750`).

So the Xbigint part of this host stage is empty: its member list is `[]`, and the prologue is
the M prologue of the front's plan. What Xbigint changes is which front the outer stage reads:
the ledger's front under Xbigint is the front of the shape's joint plan
(`Spec.Full.Epoch1.Shape.arithmeticInput`), not the M front of the selected plan. This file
proves that the outer stage's rows price, under Xbigint, the protocol that draws the prologue of
a sparse plan that uses the joint plan.

## Main statements

* `ledgerShape_front_xbigint`: with Xbigint on and a joint plan, the ledger's BitZ front is the
  front of the joint plan.
* `ledgerShape_outerEvents_exactlyPricedBy_xbigint`: the outer stage's rows then price its
  protocol exactly.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts

open Interactive Hosted
open Verifier.Transcript (F128)
open Ledger.Epoch1 (coordinates)
open Integer.Records (SparsePlan sparseDrawProtocolSpec)
open Spec.Full.Epoch1 (Shape LedgerInputParts)

/-- **Under Xbigint the ledger's BitZ front is the front of the joint plan**, at the declared
M capacities. Without the joint plan the shape has no Xbigint front and the outer stage runs no
prologue.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:126` (`read_body`, the Xbigint
front), `crates/binary-jolt-verifier/src/bitz/piop/layout.rs:426`
(`IntegerLayout::from_bigint_plan`) -/
theorem ledgerShape_front_xbigint (s : Shape) (parts : LedgerInputParts)
    (on : s.configuration.xbigint = true) {jp : _root_.BinaryJoltQed.Full.JointPlan}
    (hplan : s.plan = some jp) :
    (s.ledgerShape (s.ledgerInputs parts)).front =
      some (jp.toFrontShape s.core.integerCapacity) := by
  have arith : s.derivedFacts.xbigintArithmetic = true :=
    (Spec.Full.Epoch1.derivedFacts_xbigintArithmetic s).mpr ⟨on, by rw [hplan]; rfl⟩
  simp only [Ledger.Full.FullShape.front, Shape.ledgerShape, on, ite_true,
    Shape.arithmeticFront, arith, Option.map_some, Shape.ledgerInputs, Shape.arithmeticInput,
    hplan, Option.getD_some]
  rfl

/-- **Under Xbigint the outer stage is exactly priced by its rows.** Take a sparse plan `sp`
that passes sparse admission and uses the joint plan's M form at the declared M capacities and
the live counts `live`. The outer stage's rows price the protocol that draws `sp`'s prologue
coefficients, then the F2 point and the hosted batch with the members `shapes`.

How to read it: Xbigint adds no member to the prologue, so the protocol is the one of the M
front, read at the joint plan. The premises `valid` and `uses` are those of
`outerEvents_exactlyPricedBy_sparse`; for the joint plan no Lean statement yet recovers a sparse
plan that meets them, as `Epoch1.PackingAdapter.sparse_admitted` does for the M plan.
`lengths` says that the members' windows have the lengths of the ledger's outer members.
`crates/binary-jolt-verifier/src/verifier/outer.rs:63` (`verify_batch`),
`crates/binary-jolt-verifier/src/bitz/sparse.rs:713` (`SparsePrologue::verify_in`) -/
theorem ledgerShape_outerEvents_exactlyPricedBy_xbigint (s : Shape) (parts : LedgerInputParts)
    (on : s.configuration.xbigint = true) {jp : _root_.BinaryJoltQed.Full.JointPlan}
    (hplan : s.plan = some jp) (sp : SparsePlan) {live : Fin Verifier.mClassCount → ℕ}
    (valid : sp.Admitted) (uses : sp.UsesPlan jp.toBitzPlan s.core.integerCapacity live)
    (shapes : List MemberShape)
    (lengths : (s.ledgerShape (s.ledgerInputs parts)).outerMembers.map List.length =
      shapes.map MemberShape.windowLength) :
    ExactlyPricedBy (s.ledgerShape (s.ledgerInputs parts)).outerEvents
      ((sparseDrawProtocolSpec sp.shape.drawCount).append fun _ =>
        OracleProtocolSpec.challenge
          (Fin (coordinates (s.ledgerShape (s.ledgerInputs parts)).base.f2Groups) → F128)
          (hostProtocolSpec (outerShape (s.ledgerShape (s.ledgerInputs parts)).base.logT)
            shapes)) :=
  outerEvents_exactlyPricedBy_sparse _ (ledgerShape_front_xbigint s parts on hplan) sp valid
    uses shapes lengths

end BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts
