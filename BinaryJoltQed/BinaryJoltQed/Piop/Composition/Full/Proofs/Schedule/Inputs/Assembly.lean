import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Inputs.Assembly
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Derived

/-!
# The stage table's facts at the ledger's inputs from the shape

The stage table reads two facts that the ledger also computes: shared ticks and the auxiliary
commitment. `sharedTicks_agrees` and `auxiliary_agrees` prove that both agree, given the premise
`FrontMatches`. This file restates them at `Shape.ledgerInputs`.

The premise `FrontMatches` reads only the Xbigint front `arithmetic`. That front stays a
parameter, so the premise stays. It reduces to two facts about the parameter, and it holds
without Xbigint.

## Main results

* `Shape.frontMatches_ledgerInputs_iff`: the premise as two facts about the parameter's front.
* `Shape.ledgerInputs_sharedTicks`, `Shape.ledgerInputs_auxiliary`: the restated agreements.
* `Shape.ledgerInputs_sharedTicks_of_xbigint_eq_false`,
  `Shape.ledgerInputs_auxiliary_of_xbigint_eq_false`: the agreements without Xbigint.
* `Shape.keccakPartition_eq`: the ledger's partition is present exactly when it is listed.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Piop.Ledger.Epoch1 (FrontShape)
open Piop.Ledger.Full (KeccakPartition)

variable (s : Shape) (parts : LedgerInputParts)

/-- **The front premise at the ledger's inputs is a premise on the parameter's front.** Under
Xbigint the front has the joint plan's forest layers, and an auxiliary commitment exactly when
the joint plan has several levels. -/
theorem Shape.frontMatches_ledgerInputs_iff :
    FrontMatches s (s.ledgerInputs parts) ↔
      (s.configuration.xbigint = true →
        Piop.Ledger.Full.forestLayers parts.arithmetic = (s.plan.map (·.forestLayers)).getD 0) ∧
      (s.configuration.xbigint = true →
        parts.arithmetic.auxiliary = (s.plan.map (·.multilevel)).getD false) :=
  ⟨fun front => ⟨front.layers, front.auxiliary⟩, fun front => ⟨front.1, front.2⟩⟩

/-- **The ledger's shared ticks are the fact `sharedTicks`** at the ledger's inputs, when the
parameter's front matches the shape. -/
theorem Shape.ledgerInputs_sharedTicks (front : FrontMatches s (s.ledgerInputs parts)) :
    (s.ledgerShape (s.ledgerInputs parts)).sharedTicks = s.derivedFacts.sharedTicks :=
  sharedTicks_agrees s _ front

/-- **The ledger's auxiliary commitment is the fact `auxiliary`** at the ledger's inputs, when
the parameter's front matches the shape. -/
theorem Shape.ledgerInputs_auxiliary (front : FrontMatches s (s.ledgerInputs parts)) :
    (((s.ledgerShape (s.ledgerInputs parts)).front.map FrontShape.auxiliary).getD false) =
      s.derivedFacts.auxiliary :=
  auxiliary_agrees s _ front

/-- **Without Xbigint the ledger's shared ticks are the fact `sharedTicks`**, for every value of
the parameters. -/
theorem Shape.ledgerInputs_sharedTicks_of_xbigint_eq_false
    (off : s.configuration.xbigint = false) :
    (s.ledgerShape (s.ledgerInputs parts)).sharedTicks = s.derivedFacts.sharedTicks :=
  s.ledgerInputs_sharedTicks parts (frontMatches_of_xbigint_eq_false s _ off)

/-- **Without Xbigint the ledger's auxiliary commitment is the fact `auxiliary`**, for every
value of the parameters. -/
theorem Shape.ledgerInputs_auxiliary_of_xbigint_eq_false (off : s.configuration.xbigint = false) :
    (((s.ledgerShape (s.ledgerInputs parts)).front.map FrontShape.auxiliary).getD false) =
      s.derivedFacts.auxiliary :=
  s.ledgerInputs_auxiliary parts (frontMatches_of_xbigint_eq_false s _ off)

/-- **The ledger reads a Keccak partition exactly when the header lists it.** -/
theorem Shape.keccakPartition_eq (sponge : Bool) (partition : KeccakPartition) :
    s.keccakPartition sponge partition =
      if s.keccakListed sponge then some partition else none :=
  rfl

end BinaryJoltQed.Spec.Full.Epoch1
