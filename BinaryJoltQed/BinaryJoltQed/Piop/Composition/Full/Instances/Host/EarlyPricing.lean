import BinaryJoltQed.Piop.Composition.Full.Instances.Host.EarlySegments
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.MFrontPricing
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.OptionalForest
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.OuterFront
import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.JointDecoders

/-!
# The front and the outer stage draw exactly their ledger rows

The host layout runs the BitZ front at `m.front` and `bigint.front` (`frontWire`) and Spartan's
outer stage at `spartan.outer` (`outerWire`), at inputs that the shape does not list
(`FrontInputs`, `OuterInputs`). This file prices both wires by their ledger rows, under the
premise that the inputs are those of the ledger's front.

* The front inputs agree with the front (`FrontInputs.Agrees`) when the prime source and the
  integer system have the plan's dimensions, the schedule is the plan's forest, and the shared
  ticks are priced. The inputs that Rust's `PinnedArithmetic::from_layout` gives agree when the
  layout has the ledger's equation slots and the shared ticks are priced
  (`pinnedInputs_agrees`, `PinnedFront.lean`). Without a front it holds vacuously.
* The outer inputs agree (`OuterInputs.Agrees`) when the sparse prologue draws nothing exactly
  when the front's prologue groups have no coordinate, and the members have the ledger's window
  lengths. Without Xbigint, the first part follows from header admission for the count of the
  sparse plan that the verifier recovers (`OuterInputs.prologue_of_recovered`). With Xbigint,
  it follows for the plan recovered from the joint plan, from the joint plan's admitted levels
  and the live counts' capacity check (`OuterInputs.prologue_of_joint`). The members built from
  the ledger's degree lists have its window lengths (`OuterInputs.ofShape_agrees`,
  `OuterMembers.lean`); their output counts and deferral flags stay inputs.

## Main results

* `frontWire_exactlyPricedBy`: the front's wire draws exactly the front's rows.
* `outerWire_exactlyPricedBy`: the outer wire draws exactly the outer stage's rows.
* `OuterInputs.prologue_of_recovered`, `OuterInputs.prologue_of_joint`: the prologue's
  agreement without and with Xbigint.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor Hosted
open Ledger (BridgePlan)
open Ledger.Epoch1 (coordinates FrontShape)
open Ledger.Full (FullShape ArithmeticFront KeccakShape lift)
open Integer (PrimeSource IntegerSystem ExponentSchedule LeafSources)
open Integer.Records (arithmeticPlan)
open Piop.Keccak.Concrete (ghashParams)

/-! ### The front -/

/-- **The front inputs are the inputs of the ledger front `front`**, a front with `equations`
equation slots under the Keccak shape `keccak`: the prime source samples when the plan's prime
does, the integer system has the plan's record slots, bits and the equation slots, the schedule
is the plan's forest when it has one, and each shared tick is exactly priced by its rows.
`crates/binary-jolt-verifier/src/bitz/front.rs:372` (`verify_arithmetic_stream`),
`crates/binary-jolt-verifier/src/bitz/front.rs:430` (`verify_exponent`) -/
structure FrontInputs.Matches (inputs : FrontInputs) (front : FrontShape) (equations : ℕ)
    (keccak : Option KeccakShape) : Prop where
  /-- Both sample the prime, or neither does. -/
  prime : primeDraws front.plan.prime = sourceDraws inputs.source
  /-- The record slots, in log. -/
  logRecords : inputs.system.logRecords = front.plan.logSlots
  /-- The bits, in log. -/
  logBits : inputs.system.logBits = front.plan.logBits
  /-- The equation slots. -/
  equations : inputs.system.equationCount = equations
  /-- A schedule is the plan's forest. -/
  forest : ∀ schedule, inputs.schedule = some schedule →
    front.plan.toExponentSchedule = some (logBits ▸ schedule)
  /-- Without a schedule, the plan has no forest. -/
  noForest : inputs.schedule = none → front.plan.toExponentSchedule = none
  /-- Each shared tick of the forest and the Keccak GKR is exactly priced by its rows. -/
  priced : ∀ schedule, inputs.schedule = some schedule → ∀ shape, keccak = some shape →
    SharedTickPriced schedule shape inputs.shared

/-- **The front inputs are those of the full shape's front**: the M front's without Xbigint, with
the M layout's equation slots, and the arithmetic front's under Xbigint, with the Xbigint
version's. The inputs from Rust's pinned arithmetic agree when the layout has those equation
slots and the shared ticks are priced (`pinnedInputs_agrees`).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109-149` (`read_body`) -/
structure FrontInputs.Agrees (inputs : FrontInputs) (full : FullShape) : Prop where
  /-- The M front's inputs. -/
  m : ∀ front, full.xbigint = false → full.front = some front →
    inputs.Matches front front.equations full.keccak
  /-- The arithmetic front's inputs. -/
  bigint : ∀ arithmetic, full.xbigint = true → full.arithmetic = some arithmetic →
    inputs.Matches arithmetic.front arithmetic.equations full.keccak

/-- Moving the schedule along an equation of bit counts keeps the whole front. -/
theorem wholeFrontProtocolSpec_cast (shared : ℕ → ℕ → OracleProtocolSpec)
    (keccak : Option KeccakShape) (source : PrimeSource) (system : IntegerSystem)
    (sources : LeafSources) {a b : ℕ} (h : a = b) (schedule : ExponentSchedule a) :
    wholeFrontProtocolSpec ghashParams shared keccak source system (h ▸ schedule) sources =
      wholeFrontProtocolSpec ghashParams shared keccak source system schedule sources := by
  subst h
  rfl

/-- Moving the schedule along an equation of bit counts keeps the shared tick pricing. -/
theorem sharedTickPriced_cast (shared : ℕ → ℕ → OracleProtocolSpec) (keccak : KeccakShape)
    {a b : ℕ} (h : a = b) (schedule : ExponentSchedule a) :
    SharedTickPriced (h ▸ schedule) keccak shared ↔ SharedTickPriced schedule keccak shared := by
  subst h
  rfl

/-- **The M front without a forest is exactly priced by its rows.** The prime phase and the
front modulo $q$ are priced as in the whole M front. The auxiliary commitment rows have no node,
and the split values are a message.
`crates/binary-jolt-verifier/src/bitz/front.rs:430` (`verify_exponent`) -/
theorem mNoForestFront_exactlyPricedBy (full : FullShape) {bridge : BridgePlan}
    (front : FrontShape) (xbigint : full.xbigint = false)
    (reserved : full.base.m = .reserved bridge front)
    (absent : front.plan.toExponentSchedule = none) (source : PrimeSource)
    (system : IntegerSystem) (sources : LeafSources) (splits : ℕ)
    (agrees : MAgrees front source system) :
    ExactlyPricedBy full.frontEvents
      (optionalForestFrontProtocolSpec source system sources splits none) := by
  rw [FullShape.mFrontEvents_eq full front xbigint reserved,
    frontForestRows_of_none full front absent, List.append_nil]
  exact ((mPrime_exactlyPricedBy front source agrees.prime).append fun _ =>
    mIntegerArgument_exactlyPricedBy front system agrees.logRecords agrees.logBits
      agrees.equations).append fun _ =>
    nodeCount_fieldValues splits _ (length_ledgerNodes_auxiliaryCommitEvents front)

/-- Rust's parameters have more than one product point. -/
private theorem ghash_productPoints : 1 < ghashParams.productPoints.card :=
  lt_of_lt_of_le (by norm_num) Piop.Keccak.Concrete.productPoints_card

/-- The front's wire with a front present, by the schedule. -/
private theorem frontWire_some (full : FullShape) (inputs : FrontInputs) {front : FrontShape}
    (hf : full.front = some front) :
    frontWire full inputs = match inputs.schedule with
      | some schedule => wholeFrontProtocolSpec ghashParams inputs.shared full.keccak
          inputs.source inputs.system schedule inputs.sources
      | none => optionalForestFrontProtocolSpec inputs.source inputs.system inputs.sources
          inputs.splits none := by
  unfold frontWire
  rw [hf]
  rfl

/-- The front's wire without a front is empty. -/
private theorem frontWire_none (full : FullShape) (inputs : FrontInputs)
    (hf : full.front = none) : frontWire full inputs = OracleProtocolSpec.done := by
  simp only [frontWire, hf, Option.isSome_none, Bool.false_eq_true, ite_false]

/-- **The front's wire draws exactly the front's rows** at inputs that agree with the front. With
a forest, the whole front (`mWholeFront_exactlyPricedBy`, `wholeFront_exactlyPricedBy`); without
one, the prime, the front modulo $q$ and the split values. Without a front the wire is empty, and
the rows are empty or the M table's empty-pointer check, which has no node.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109-149` (`read_body`) -/
theorem frontWire_exactlyPricedBy (full : FullShape) (inputs : FrontInputs)
    (agrees : inputs.Agrees full) :
    ExactlyPricedBy full.frontEvents (frontWire full inputs) := by
  cases xbigint : full.xbigint
  · cases m : full.base.m with
    | absent =>
      have hf : full.front = none := by
        simp only [FullShape.front, xbigint, Bool.false_eq_true, ite_false,
          Ledger.Epoch1.ReplayShape.front, m]
      rw [frontWire_none full inputs hf]
      simpa only [Ledger.Full.FullShape.frontEvents, xbigint, Bool.false_eq_true, ite_false, m]
        using exactlyPricedBy_done
    | empty =>
      have hf : full.front = none := by
        simp only [FullShape.front, xbigint, Bool.false_eq_true, ite_false,
          Ledger.Epoch1.ReplayShape.front, m]
      rw [frontWire_none full inputs hf]
      simp only [Ledger.Full.FullShape.frontEvents, xbigint, Bool.false_eq_true, ite_false, m]
      exact ExactlyPricedBy.of_length_eq (e := []) rfl exactlyPricedBy_done
    | reserved bridge front =>
      have hf : full.front = some front := by
        simp only [FullShape.front, xbigint, Bool.false_eq_true, ite_false,
          Ledger.Epoch1.ReplayShape.front, m]
      have mt := agrees.m front xbigint hf
      rw [frontWire_some full inputs hf]
      cases hs : inputs.schedule with
      | some schedule =>
        have priced := mWholeFront_exactlyPricedBy ghashParams inputs.shared full front xbigint m
          (mt.logBits ▸ schedule) (mt.forest schedule hs) inputs.source inputs.system
          inputs.sources ⟨mt.prime, mt.logRecords, mt.logBits, mt.equations⟩
          ghash_productPoints fun shape on =>
            (sharedTickPriced_cast _ _ _ _).2 (mt.priced schedule hs shape on)
        rwa [wholeFrontProtocolSpec_cast] at priced
      | none =>
        exact mNoForestFront_exactlyPricedBy full front xbigint m (mt.noForest hs) _ _ _ _
          ⟨mt.prime, mt.logRecords, mt.logBits, mt.equations⟩
  · cases ha : full.arithmetic with
    | none =>
      have hf : full.front = none := by
        simp only [FullShape.front, xbigint, ite_true, ha, Option.map_none]
      rw [frontWire_none full inputs hf]
      simpa only [Ledger.Full.FullShape.frontEvents, xbigint, ite_true, ha, Option.map_none,
        Option.getD_none] using exactlyPricedBy_done
    | some arithmetic =>
      have hf : full.front = some arithmetic.front := by
        simp only [FullShape.front, xbigint, ite_true, ha, Option.map_some]
      have mt := agrees.bigint arithmetic xbigint ha
      rw [frontWire_some full inputs hf]
      cases hs : inputs.schedule with
      | some schedule =>
        have priced := wholeFront_exactlyPricedBy ghashParams inputs.shared full arithmetic
          xbigint ha (mt.logBits ▸ schedule) (mt.forest schedule hs) inputs.source
          inputs.system inputs.sources ⟨mt.prime, mt.logRecords, mt.logBits, mt.equations⟩
          ghash_productPoints fun shape on =>
            (sharedTickPriced_cast _ _ _ _).2 (mt.priced schedule hs shape on)
        rwa [wholeFrontProtocolSpec_cast] at priced
      | none =>
        exact noForestFront_exactlyPricedBy full arithmetic xbigint ha (mt.noForest hs) _ _ _ _
          ⟨mt.prime, mt.logRecords, mt.logBits, mt.equations⟩

/-! ### The outer stage -/

/-- **The outer inputs are those of the full shape's outer stage.** With a front, the sparse
prologue draws no coefficient exactly when the front's prologue groups have no coordinate, as
for the sparse plan that the verifier recovers (`OuterInputs.prologue_of_recovered`). The
members have the window lengths of the ledger's outer members.
`crates/binary-jolt-verifier/src/verifier/outer.rs:63-77` (`verify_batch`) -/
structure OuterInputs.Agrees (inputs : OuterInputs) (full : FullShape) : Prop where
  /-- The prologue draws nothing exactly when its nonce row has no coordinate. -/
  prologue : ∀ front, full.front = some front →
    (inputs.sparseDraws = 0 ↔ coordinates front.prologueGroups = 0)
  /-- The members' windows have the lengths of the ledger's outer members. -/
  lengths : full.outerMembers.map List.length = inputs.members.map MemberShape.windowLength

/-- **The outer wire draws exactly the outer stage's rows** at inputs that agree with it.
`crates/binary-jolt-verifier/src/verifier/outer.rs:53` (`verify_outer_with_products`) -/
theorem outerWire_exactlyPricedBy (full : FullShape) (inputs : OuterInputs)
    (agrees : inputs.Agrees full) : ExactlyPricedBy full.outerEvents (outerWire full inputs) := by
  unfold outerWire
  refine outerEvents_exactlyPricedBy full ?_ inputs.members agrees.lengths
  cases hf : full.front with
  | none =>
    simpa only [Option.isSome_none, Bool.false_eq_true, ite_false, Option.map_none,
      Option.getD_none, Ledger.Full.lift_nil] using exactlyPricedBy_done
  | some front =>
    simp only [Option.isSome_some, ite_true, Option.map_some, Option.getD_some]
    exact sparseEvents_exactlyPricedBy front _ (agrees.prologue front hf)

/-- **Without Xbigint, the prologue's agreement follows from header admission.** With an M
reservation and a selected BitZ plan `b`, take an admitted instance `i` of the shape's epoch-1
projection. If the outer inputs draw the count of the sparse plan that the verifier recovers
from `b` at the declared capacities and live counts (`draws`), then the prologue draws nothing
exactly when the ledger front's prologue groups have no coordinate.
`crates/binary-jolt-verifier/src/verifier/outer.rs:71-77` (`verify_batch`),
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:271` (`plan_selected`) -/
theorem OuterInputs.prologue_of_recovered (s : Spec.Full.Epoch1.Shape)
    (ledger : Spec.Full.Epoch1.LedgerInputs) (off : s.configuration.xbigint = false)
    {p : Spec.IntegerPlacement} {b : Spec.BitzPlan}
    (hp : s.core.placement.integer = some p) (hb : s.core.bitzPlan = some b)
    (i : Spec.Epoch1.Instance s.core) (inputs : OuterInputs)
    (draws : ∀ sp, arithmeticPlan s.core.integerCapacity i.header.integerCount b = some sp →
      inputs.sparseDraws = sp.shape.drawCount) :
    ∀ front, (s.ledgerShape ledger).front = some front →
      (inputs.sparseDraws = 0 ↔ coordinates front.prologueGroups = 0) := by
  intro front hf
  obtain ⟨sp, recovered, _, _, valid, uses⟩ := Epoch1.PackingAdapter.sparse_admitted i hb
  rw [ledgerShape_front s ledger off hp hb, Option.some_inj] at hf
  subst hf
  rw [draws sp recovered]
  exact drawCount_eq_zero_iff sp _ valid uses

/-- **Under Xbigint, the prologue's agreement follows from the joint plan's recovery.** With
Xbigint on, the ledger's front is the joint plan's (`ledgerShape_front_xbigint`), and there is
none without a joint plan. Take live M counts `live` at most the declared M capacities
(`covered`, the capacity check of the layout binding) and a joint plan whose levels form an
admitted chain (`levels`, the field `Shape.PlanShaped.levels` of header admission). Then the
verifier recovers a sparse plan from the joint plan's M form. If the outer inputs draw that
plan's count (`draws`), the prologue draws nothing exactly when the ledger front's prologue
groups have no coordinate. Sparse admission is not assumed: it fails when no M class is
reserved (`not_admitted_of_unreserved`), and this holds with and without an M reservation.
`crates/binary-jolt-verifier/src/verifier/outer.rs:70-84` (`verify_batch`),
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:557-565` (`bind_bigint_counts`) -/
theorem OuterInputs.prologue_of_joint (s : Spec.Full.Epoch1.Shape)
    (parts : Spec.Full.Epoch1.LedgerInputParts) (on : s.configuration.xbigint = true)
    (levels : ∀ jp ∈ s.plan, jp.levelsAdmitted s.configuration.xbigint = true)
    {live : Fin Verifier.mClassCount → ℕ} (covered : ∀ j, live j ≤ s.core.integerCapacity j)
    (inputs : OuterInputs)
    (draws : ∀ jp, s.plan = some jp → ∀ sp,
      arithmeticPlan s.core.integerCapacity live jp.toBitzPlan = some sp →
        inputs.sparseDraws = sp.shape.drawCount) :
    ∀ front, (s.ledgerShape (s.ledgerInputs parts)).front = some front →
      (inputs.sparseDraws = 0 ↔ coordinates front.prologueGroups = 0) := by
  intro front hf
  cases hplan : s.plan with
  | none =>
    have arith : s.derivedFacts.xbigintArithmetic = false := by
      rw [← Bool.not_eq_true, Spec.Full.Epoch1.derivedFacts_xbigintArithmetic, hplan]
      simp
    simp only [Ledger.Full.FullShape.front, Spec.Full.Epoch1.Shape.ledgerShape, on, ite_true,
      Spec.Full.Epoch1.Shape.arithmeticFront, arith, Bool.false_eq_true, ite_false,
      Option.map_none, reduceCtorEq] at hf
  | some jp =>
    rw [Spine.BigintParts.ledgerShape_front_xbigint s parts on hplan, Option.some_inj] at hf
    subst hf
    obtain ⟨sp, recov⟩ := Option.isSome_iff_exists.mp
      (Spine.BigintParts.arithmeticPlan_jointPlan_isSome (levels jp hplan) covered)
    rw [draws jp hplan sp recov]
    exact Spine.BigintParts.drawCount_eq_zero_iff_of_uses sp _
      (Spine.BigintParts.usesPlan_of_arithmeticPlan recov)
      (Spine.BigintParts.decodersPlanned_of_arithmeticPlan recov)

end BinaryJoltQed.Piop.Composition.Full
