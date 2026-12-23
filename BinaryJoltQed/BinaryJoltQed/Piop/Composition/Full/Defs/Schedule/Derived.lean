import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Ledger
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.LedgerBase
import BinaryJoltQed.Piop.Composition.Defs.Epoch1.Error
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Schedule

/-!
# The stage table's facts and the ledger's shape, from the shape

The stage table (`Schedule/Order.lean`) reads five facts about a statement that the shape does not
list, the record `DerivedFacts`. The full ledger (`Ledger.Full.FullShape`) reads its own record of
dimensions. This file computes both from the specification's shape `Spec.Full.Epoch1.Shape`.

## The five facts

* `xbigintArithmetic`: Xbigint is on and the shape has a joint BitZ plan.
* `sharedTicks`: some Keccak partition is occupied and the front's exponent forest has a layer.
* `auxiliary`: the front's plan has more than one exponent level.
* `portFamilies`: some Keccak, Xbigint or crossing family has records.
* `columnClosure`: some family has records and the committed sheets exceed the trace sheets.

The front is Xbigint's joint front when Xbigint is on. Otherwise it is the M front, whose plan is
today's selected plan `Spec.Epoch1.Shape.bitzPlan` of the M capacities.

## The ledger shape

`Shape.ledgerShape` takes its base from the shape alone (`Shape.ledgerBase`). It reads the
add-ons' presence from the shape. The ledger marks some of its inputs as stand-ins for objects
that other layers define: the Keccak partitions, the Xbigint classes, the advice opening and the
Xbigint front. No Lean layer derives them from the shape yet. `LedgerInputs` carries them, and the
shape decides which of them the ledger uses.

## Main definitions

* `Full.JointPlan.forestLayers`: the layers of a joint plan's exponent forest.
* `Shape.mPlan`, `Shape.frontLayers`, `Shape.frontAuxiliary`, `Shape.familyRecords`: facts about
  the front and the family records.
* `Shape.derivedFacts`: the stage table's facts.
* `LedgerInputs`, `Shape.arithmeticFront`, `Shape.ledgerShape`: the ledger's shape.
-/

noncomputable section

namespace BinaryJoltQed.Spec.Full.Epoch1

open Piop.Composition.Full.Schedule (DerivedFacts familyOccupied)
open Piop.Ledger.Full (FullShape KeccakPartition KeccakShape BigintRecords ArithmeticFront)
open Piop.Ledger.Epoch1 (ReplayShape FrontShape WhirDraw)

/-! ### The front -/

/-- **The number of layers of a joint plan's exponent forest.** Take the largest row exponent.
With more than one level, raise it to at least 7. Round it up to an even number and halve it.
Each layer folds two row variables.

`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs:42` (`BatchGeometry::new`),
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs:72` (`BatchGeometry::layers`) -/
def _root_.BinaryJoltQed.Full.JointPlan.forestLayers (plan : _root_.BinaryJoltQed.Full.JointPlan) :
    ℕ :=
  let rows := if plan.multilevel then max plan.rMax Piop.Integer.partialRowLog else plan.rMax
  (rows + rows % 2) / 2

/-- **The BitZ plan of the M front.** It exists when the M placement reserves records and the
planner selects a plan for the M capacities. This is the plan of today's M front.

Read `s.mPlan`. The planner is `Spec.Epoch1.Shape.bitzPlan`. The reservation is the M part of
today's placement.
`crates/binary-jolt-verifier/src/statement.rs:427` (`FamilyDescriptor::record_arithmetic`) -/
def Shape.mPlan (s : Shape) : Option Spec.BitzPlan :=
  if s.core.placement.integer.isSome then s.core.bitzPlan else none

/-- **The number of layers of an M plan's exponent forest**, zero when the plan has no
exponent schedule.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs:136` (`Batch::layers`) -/
def mForestLayers (plan : Spec.BitzPlan) : ℕ :=
  (plan.toExponentSchedule.map fun schedule => schedule.layerCount).getD 0

/-- **The number of layers of the front's exponent forest**, zero without a front. Under Xbigint
the front is the joint front. Otherwise it is the M front.

Read `s.frontLayers`. Rust takes the Xbigint front first and falls back to the M front. The M
front does not run under Xbigint, so the two branches never mix.
`crates/binary-jolt-verifier/src/statement.rs:427` (`FamilyDescriptor::record_arithmetic`),
`crates/binary-jolt-verifier/src/chains.rs:79` (`Chains::has_shared_ticks`) -/
def Shape.frontLayers (s : Shape) : ℕ :=
  if s.configuration.xbigint then (s.plan.map (·.forestLayers)).getD 0
  else (s.mPlan.map mForestLayers).getD 0

/-- **Whether the front has an auxiliary commitment.** A plan with more than one exponent level
commits to an auxiliary oracle. Under Xbigint the front's plan is the joint plan. Otherwise it is
the M plan, whose auxiliary variables exist exactly with more than one level.

`crates/binary-jolt-verifier/src/verifier/outer.rs:86` (`AuxDraw::new`) -/
def Shape.frontAuxiliary (s : Shape) : Bool :=
  if s.configuration.xbigint then (s.plan.map (·.multilevel)).getD false
  else (s.mPlan.map fun plan => (Piop.Ledger.auxiliaryVariables plan).isSome).getD false

/-- **Whether some family has records for the cycle reduction.** The M family counts when its
front plan exists. Every other family counts when the header lists one of its record types.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:339`
(`FamilyMember::closure`) -/
def Shape.familyRecords (s : Shape) : Bool :=
  s.mPlan.isSome ||
    [.gfMultiply, .carrylessMultiply, .keccak, .bigint, .straddleLoad, .straddleStore].any
      (familyOccupied s)

/-- **Whether the committed sheets exceed the trace sheets.** The trace sheets are those of the
native layout. The committed sheets are those of the placement.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:217`
(`FamilyMember::grows`) -/
def Shape.sheetsGrow (s : Shape) : Bool :=
  decide (s.core.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat < s.placement.logSheets)

/-! ### The derived facts -/

/-- **The stage table's facts, computed from the shape.**

* `xbigintArithmetic`: Xbigint is on and the shape has a joint plan.
* `sharedTicks`: Keccak is occupied and the front's forest has a layer.
* `auxiliary`: the front has an auxiliary commitment.
* `portFamilies`: a Keccak, Xbigint or crossing family has records.
* `columnClosure`: a family has records and the sheets grow.

The header's records must belong to enabled families and have positive capacity, as admission
requires. Then a listed record type is an occupied family, as in Rust.

`crates/binary-jolt-verifier/src/statement/bigint.rs:165` (`FamilyDescriptor::with_bigint_counts`),
`crates/binary-jolt-verifier/src/chains.rs:79` (`Chains::has_shared_ticks`),
`crates/binary-jolt-verifier/src/verifier/outer.rs:86` (`AuxDraw::new`),
`crates/binary-jolt-verifier/src/statement/ports.rs:50` (`FamilyDescriptor::key_port_plan`),
`crates/binary-jolt-verifier/src/statement.rs:855` (`CheckedInputs::ports_present`),
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:339`
(`FamilyMember::closure`) -/
def Shape.derivedFacts (s : Shape) : DerivedFacts where
  xbigintArithmetic := s.configuration.xbigint && s.plan.isSome
  sharedTicks := familyOccupied s .keccak && decide (0 < s.frontLayers)
  auxiliary := s.frontAuxiliary
  portFamilies := [.keccak, .bigint, .straddleLoad, .straddleStore].any (familyOccupied s)
  columnClosure := s.familyRecords && s.sheetsGrow

/-! ### The ledger shape -/

/-- **The ledger's stand-in inputs.** The ledger takes these from layers that do not yet derive
them from the shape. The shape decides which of them the ledger uses.

* `arithmetic`: the plan of the BitZ front under Xbigint, in the M version's form.
* `short`, `sponge`: the two Keccak partitions.
* `keccakClaims`: the Keccak family group's claims in the cycle reduction.
* `bigint`: the occupied Xbigint classes and their counts.
* `adviceOpening`: the draws of the advice WHIR opening, from the WHIR schedule.

## What replaces each input

No module on this head computes any of these from the shape. So this record stays. Each field
is to be replaced by a function of the shape, as follows.

* `arithmetic`: a map from the joint plan `s.plan` to the front's inputs. It needs the plan in
  the M version's form, the sampler run of the joint plan, and the auxiliary opening's draws
  from the WHIR schedule. Rust builds them in
  `crates/binary-jolt-verifier/src/bitz/piop/layout.rs:426` (`IntegerLayout::from_bigint_plan`).
* `short`, `sponge`: each partition from the header's Keccak capacity. The local exponent comes
  from the capacity, `crates/binary-jolt-arith/src/keccak.rs:82` (`KeccakNative::from_local_logs`).
  The mirrors, the early members and the port family come from the Keccak link's record phase
  and the port placement.
* `keccakClaims`: the claim count of the Keccak family group in the cycle reduction.
* `bigint`: the classes are `Integer.occupiedBigint` of the header's capacities, mapped to their
  ledger shapes. A class reserved with no live call still has its entry. The live counts give
  only each class's live prefix. `Integer.LedgerFollowsCatalogue`
  (`Piop/Integer/Defs/Catalogue.lean`) states that order. The endpoints, the pushed weights, the
  increment and the family claims come from Xbigint's record phase. Rust selects the classes in
  `crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) from the header it
  places, which holds the reserved capacities.
* `adviceOpening`: the WHIR schedule of the advice commitment at the shape's advice size. -/
structure LedgerInputs where
  /-- The plan, sampler run and auxiliary opening of the BitZ front under Xbigint. -/
  arithmetic : FrontShape
  /-- The short Keccak partition. -/
  short : KeccakPartition
  /-- The sponge Keccak partition. -/
  sponge : KeccakPartition
  /-- The Keccak family group's claims. -/
  keccakClaims : ℕ
  /-- The Xbigint records. -/
  bigint : BigintRecords
  /-- The draws of the advice opening. -/
  adviceOpening : List WhirDraw

/-- **Whether the header lists an Xbigint class of one operation.** An even flavour index is a
`MULMOD` class and an odd one an `INVMOD` class. Admission gives every listed class a positive
capacity, so a listed class is a present class of the front.

Read `s.bigintOperation invmod`: `false` asks for `MULMOD`, `true` for `INVMOD`.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:426` (`IntegerLayout::from_bigint_plan`),
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:223` (`present_classes`) -/
def Shape.bigintOperation (s : Shape) (invmod : Bool) : Bool :=
  s.records.any fun entry =>
    match entry.type with
    | .bigint flavour => decide (flavour.val % 2 = if invmod then 1 else 0)
    | _ => false

/-- **The Xbigint front of the ledger**, present when Xbigint is on with a joint plan. The shape
gives the M capacities and whether some `MULMOD` or `INVMOD` class is present. The stand-in input
gives the plan, the sampler run and the auxiliary opening. Its plan has the M version's form,
since Lean has no map from the joint plan to it yet.

`crates/binary-jolt-verifier/src/statement/bigint.rs:165` (`FamilyDescriptor::with_bigint_counts`),
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:426` (`IntegerLayout::from_bigint_plan`) -/
def Shape.arithmeticFront (s : Shape) (inputs : LedgerInputs) : Option ArithmeticFront :=
  if s.derivedFacts.xbigintArithmetic then
    some ⟨{ inputs.arithmetic with capacities := s.core.integerCapacity },
      s.bigintOperation false, s.bigintOperation true⟩
  else none

/-- **A Keccak partition, when the header lists its record type.** The short partition has
record type ID 1 and the sponge partition ID 2.
`crates/binary-jolt-arith/src/keccak.rs:82` (`KeccakNative::from_local_logs`) -/
def Shape.keccakPartition (s : Shape) (sponge : Bool) (partition : KeccakPartition) :
    Option KeccakPartition :=
  if s.records.any fun entry => decide (entry.type = .keccak sponge) then some partition else none

/-- **The ledger shape of a shape.**

* `base` is the base computed from the shape, `Shape.ledgerBase`.
* `xkeccak` and `xbigint` are read from the configuration.
* `arithmetic` is the Xbigint front, `Shape.arithmeticFront`.
* `keccak` is present when Keccak is occupied, with each listed partition.
* `bigint` is present when Xbigint is occupied.
* `advice` is present with the shape's advice, with its word exponent.

Read `s.ledgerShape inputs`. The inputs supply the stand-in dimensions. -/
def Shape.ledgerShape (s : Shape) (inputs : LedgerInputs) : FullShape where
  base := s.ledgerBase
  xkeccak := s.configuration.xkeccak
  xbigint := s.configuration.xbigint
  arithmetic := s.arithmeticFront inputs
  keccak := if familyOccupied s .keccak then
      some ⟨s.keccakPartition false inputs.short, s.keccakPartition true inputs.sponge,
        inputs.keccakClaims⟩
    else none
  bigint := if familyOccupied s .bigint then some inputs.bigint else none
  advice := s.advice.map fun advice => ⟨advice.logWords, inputs.adviceOpening⟩

end BinaryJoltQed.Spec.Full.Epoch1
