import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Derived
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape

/-!
# The derived facts and the ledger shape agree

This file reads the definitions of `Defs/Schedule/Derived.lean` in words and checks them against
the stage table and the ledger.

* Each derived fact has a lemma that says when it holds.
* The ledger's add-on sections are empty exactly when the stage table skips their stages. The
  Xbigint front, the shared ticks and the auxiliary commitment agree too, under the premises that
  tie the stand-in inputs and today's ledger to the shape.
* At a plain shape the ledger shape is plain, its schedule is today's, and the facts of Keccak and
  Xbigint are off.

## Premises

Today's ledger shape `ReplayShape.ofShape` reads an admitted instance of today's shape. Without
one it has no M front. So the M front of the ledger is the shape's M front only when today's shape
has an admitted instance (`base_front`). The stand-in Xbigint front must match the joint plan for
the shared ticks and the auxiliary commitment to agree under Xbigint.

## Main results

* `derivedFacts_xbigintArithmetic`, `derivedFacts_sharedTicks`, `derivedFacts_auxiliary`,
  `derivedFacts_portFamilies`, `derivedFacts_columnClosure`: each fact in words.
* `registration_events`, `keccak_events_eq_nil`, `advice_events_eq_nil`: the add-on sections.
* `xbigintArithmetic_agrees`, `sharedTicks_agrees`, `auxiliary_agrees`: the facts against the
  ledger.
* `ledgerShape_plain`, `ledgerShape_schedule_of_plain`, `derivedFacts_of_plain`: the plain case.
-/

noncomputable section

namespace BinaryJoltQed.Spec.Full.Epoch1

open Piop.Composition.Full.Schedule (DerivedFacts familyOccupied Stage LedgerSection PlainShape
  occupied_eq_false)
open Piop.Ledger.Full (FullShape KeccakPartition KeccakShape BigintRecords lift)
open Piop.Ledger.Epoch1 (ReplayShape FrontShape WhirDraw)
open Piop.Composition.Full.Schedule.Stage (runs condition)
open Piop.Composition.Full.Schedule (Condition)
open private AdmittedShape.table AdmittedShape.selected from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape

variable (s : Shape) (inputs : LedgerInputs)

/-! ### The facts in words -/

/-- **Xbigint has an arithmetic front** exactly when Xbigint is on and the shape has a joint
plan. -/
theorem derivedFacts_xbigintArithmetic :
    s.derivedFacts.xbigintArithmetic = true ↔
      s.configuration.xbigint = true ∧ s.plan.isSome = true := by
  simp [Shape.derivedFacts]

/-- **The Keccak chain shares ticks with the front** exactly when Keccak is occupied and the
front's exponent forest has a layer. -/
theorem derivedFacts_sharedTicks :
    s.derivedFacts.sharedTicks = true ↔ familyOccupied s .keccak = true ∧ 0 < s.frontLayers := by
  simp [Shape.derivedFacts]

/-- **The front has an auxiliary commitment** exactly when its plan has more than one level.
Under Xbigint the plan is the joint plan. Otherwise it is the M plan, whose auxiliary variables
exist. -/
theorem derivedFacts_auxiliary :
    s.derivedFacts.auxiliary = true ↔
      (s.configuration.xbigint = true ∧ ∃ plan ∈ s.plan, plan.multilevel = true) ∨
        (s.configuration.xbigint = false ∧
          ∃ plan ∈ s.mPlan, (Piop.Ledger.auxiliaryVariables plan).isSome = true) := by
  unfold Shape.derivedFacts Shape.frontAuxiliary
  cases hx : s.configuration.xbigint
  · cases hm : s.mPlan <;> simp
  · cases hp : s.plan <;> simp

/-- **The port parameters are drawn** exactly when a Keccak, Xbigint or crossing family has
records. -/
theorem derivedFacts_portFamilies :
    s.derivedFacts.portFamilies = true ↔
      ∃ k ∈ ([.keccak, .bigint, .straddleLoad, .straddleStore] : List _root_.BinaryJoltQed.Full.FamilyKind),
        familyOccupied s k = true := by
  simp [Shape.derivedFacts]

/-- **The cycle reduction closes through the column opening** exactly when some family has
records and the committed sheets exceed the native trace sheets. -/
theorem derivedFacts_columnClosure :
    s.derivedFacts.columnClosure = true ↔
      s.familyRecords = true ∧
        s.core.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat < s.placement.logSheets := by
  unfold Shape.derivedFacts Shape.sheetsGrow
  simp only [Bool.and_eq_true, decide_eq_true_eq]

/-! ### The add-on sections -/

/-- **Xbigint's registration section** lists the registration of the stand-in records when the
stage table runs Xbigint's registration, and nothing otherwise. -/
theorem registration_events :
    LedgerSection.registration.events (s.ledgerShape inputs) =
      if Stage.bigintRegistration.runs s.derivedFacts s then inputs.bigint.registrationEvents
      else [] := by
  simp only [LedgerSection.events, FullShape.registrationEvents, Shape.ledgerShape, Stage.runs,
    Stage.condition, Condition.holds]
  cases familyOccupied s .bigint <;> rfl

/-- **The Keccak section is empty** exactly when the stage table skips the Keccak RAM gathers,
that is, when Keccak is not occupied. -/
theorem keccak_events_eq_nil :
    LedgerSection.keccak.events (s.ledgerShape inputs) = [] ↔
      Stage.keccakRam.runs s.derivedFacts s = false := by
  simp only [LedgerSection.events, FullShape.keccakEvents, Shape.ledgerShape, Stage.runs,
    Stage.condition, Condition.holds]
  rcases Bool.eq_false_or_eq_true (familyOccupied s .keccak) with h | h <;>
    simp [h, KeccakShape.ramEvents, Piop.Ledger.Full.plainLinear, Piop.Ledger.Full.draw,
      Piop.Ledger.group, Piop.Ledger.GroupKind.len, Piop.Ledger.Epoch1.coordinates]

/-- **The advice section is empty** exactly when the stage table skips the advice reduction,
that is, when the shape has no advice. -/
theorem advice_events_eq_nil :
    LedgerSection.advice.events (s.ledgerShape inputs) = [] ↔
      Stage.adviceReduction.runs s.derivedFacts s = false := by
  simp only [LedgerSection.events, FullShape.adviceEvents, Shape.ledgerShape, Stage.runs,
    Stage.condition, Condition.holds]
  cases s.advice <;> simp [Piop.Ledger.Full.AdviceShape.reductionEvents]

/-! ### The facts against the ledger -/

/-- **The ledger has an Xbigint front** exactly when the fact `xbigintArithmetic` holds. -/
theorem xbigintArithmetic_agrees :
    ((s.ledgerShape inputs).xbigint && (s.ledgerShape inputs).arithmetic.isSome) =
      s.derivedFacts.xbigintArithmetic := by
  simp only [Shape.ledgerShape, Shape.arithmeticFront, Shape.derivedFacts]
  rcases Bool.eq_false_or_eq_true s.configuration.xbigint with hx | hx <;>
    rcases Bool.eq_false_or_eq_true s.plan.isSome with hp | hp <;> simp [hx, hp]

/-- **Today's ledger front is the shape's M front**, when today's shape has an admitted instance.
The ledger's M front carries the M plan and today's capacities. Its sampler run and auxiliary
opening are zero, as `ReplayShape.ofShape` takes them.

The premise is needed: without an admitted instance today's ledger shape has no M front. -/
theorem base_front (admitted : Nonempty (Spec.Epoch1.Instance s.core)) :
    (ReplayShape.ofShape s.core).front =
      s.mPlan.map fun plan => ⟨plan, s.core.integerCapacity, ⟨0, 0⟩, 0, []⟩ := by
  rw [ReplayShape.ofShape, dite_eq_left_of_eq_true (eq_true admitted)]
  generalize Classical.choice admitted = i
  simp only [Piop.Composition.Epoch1.CrossingRegistration.AdmittedShape.replay, ReplayShape.front,
    AdmittedShape.table, AdmittedShape.selected, Shape.mPlan]
  by_cases hm : s.configuration.m = true <;>
    cases hp : s.core.placement.integer <;> cases hb : s.core.bitzPlan <;>
    simp [hm, Piop.Composition.Epoch1.CrossingRegistration.AdmittedShape.frontOf]

/-- **The premises that tie the ledger's front to the shape.** Under Xbigint the stand-in front
has the joint plan's forest layers and auxiliary commitment. Otherwise today's shape has an
admitted instance, so today's ledger has the shape's M front. -/
structure FrontMatches : Prop where
  /-- Under Xbigint the stand-in front has the joint plan's forest layers. -/
  layers : s.configuration.xbigint = true →
    Piop.Ledger.Full.forestLayers inputs.arithmetic = (s.plan.map (·.forestLayers)).getD 0
  /-- Under Xbigint the stand-in front has an auxiliary commitment exactly with several levels. -/
  auxiliary : s.configuration.xbigint = true →
    inputs.arithmetic.auxiliary = (s.plan.map (·.multilevel)).getD false
  /-- Without Xbigint today's shape has an admitted instance. -/
  admitted : s.configuration.xbigint = false → Nonempty (Spec.Epoch1.Instance s.core)

/-- **The ledger's shared ticks are the fact `sharedTicks`**, when the ledger's front matches the
shape. -/
theorem sharedTicks_agrees (front : FrontMatches s inputs) :
    (s.ledgerShape inputs).sharedTicks = s.derivedFacts.sharedTicks := by
  unfold FullShape.sharedTicks FullShape.front
  simp only [Shape.ledgerShape, Shape.derivedFacts, Shape.frontLayers]
  rcases Bool.eq_false_or_eq_true (familyOccupied s .keccak) with hk | hk
  swap
  · simp [hk]
  rcases Bool.eq_false_or_eq_true s.configuration.xbigint with hx | hx
  swap
  · simp only [hk, hx]
    rw [base_front s (front.admitted hx)]
    cases s.mPlan <;> simp [mForestLayers, Piop.Ledger.Full.forestLayers]
    exact decide_eq_decide.mpr Iff.rfl
  · have layers := front.layers hx
    simp only [hk, hx, Shape.arithmeticFront, Shape.derivedFacts]
    cases hp : s.plan <;> simp_all

/-- **The ledger's front has an auxiliary commitment** exactly when the fact `auxiliary` holds,
when the ledger's front matches the shape. -/
theorem auxiliary_agrees (front : FrontMatches s inputs) :
    ((s.ledgerShape inputs).front.map FrontShape.auxiliary).getD false =
      s.derivedFacts.auxiliary := by
  unfold FullShape.front
  simp only [Shape.ledgerShape, Shape.derivedFacts, Shape.frontAuxiliary]
  rcases Bool.eq_false_or_eq_true s.configuration.xbigint with hx | hx
  swap
  · simp only [hx]
    rw [base_front s (front.admitted hx)]
    cases s.mPlan <;> simp [FrontShape.auxiliary]
  · have auxiliary := front.auxiliary hx
    simp only [Shape.arithmeticFront, Shape.derivedFacts, hx]
    cases hp : s.plan <;> simp_all

/-! ### The plain case -/

section Plain

variable {core : Spec.Epoch1.Shape} {placement : _root_.BinaryJoltQed.Full.Placement}
  {plan : Option _root_.BinaryJoltQed.Full.JointPlan}

/-- **At a plain shape the ledger shape is plain**: Keccak, Xbigint and the advice are off. -/
theorem ledgerShape_plain (plain : PlainShape (shapeOf core placement plan)) :
    ((shapeOf core placement plan).ledgerShape inputs).Plain := by
  have keccak := occupied_eq_false (k := .keccak) plain.enabled plain.xkeccak
  have bigint := occupied_eq_false (k := .bigint) plain.enabled plain.xbigint
  exact ⟨plain.xkeccak, plain.xbigint, by simp [Shape.ledgerShape, keccak],
    by simp [Shape.ledgerShape, bigint], by simp [Shape.ledgerShape]⟩

/-- **At a plain shape the full ledger is today's ledger**, once the full placement projects to
today's placement. -/
theorem ledgerShape_schedule_of_plain (plain : PlainShape (shapeOf core placement plan))
    (projects : basePlacement placement = core.placement) :
    ((shapeOf core placement plan).ledgerShape inputs).schedule =
      lift (ReplayShape.ofShape core).schedule := by
  rw [FullShape.schedule_eq_of_plain (ledgerShape_plain inputs plain)]
  show lift (ReplayShape.ofShape (shapeOf core placement plan).core).schedule = _
  rw [shapeOf_core projects]

/-- **At a plain shape the facts of Keccak and Xbigint are off.** Only the crossings can place a
port family. -/
theorem derivedFacts_of_plain (plain : PlainShape (shapeOf core placement plan)) :
    let facts := (shapeOf core placement plan).derivedFacts
    facts.xbigintArithmetic = false ∧ facts.sharedTicks = false ∧
      facts.portFamilies = (familyOccupied (shapeOf core placement plan) .straddleLoad ||
        familyOccupied (shapeOf core placement plan) .straddleStore) := by
  have keccak := occupied_eq_false (k := .keccak) plain.enabled plain.xkeccak
  have bigint := occupied_eq_false (k := .bigint) plain.enabled plain.xbigint
  have xbigint : core.configuration.xbigint = false := plain.xbigint
  simp [Shape.derivedFacts, xbigint, keccak, bigint]

end Plain

end BinaryJoltQed.Spec.Full.Epoch1
