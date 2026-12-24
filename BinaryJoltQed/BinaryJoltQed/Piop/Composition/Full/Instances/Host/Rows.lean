import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Layout
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.ShapeAddons
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Inputs.MFormSchedule

/-!
# The ledger lists the host layout's rows in stage order

`FullProtocolParts.HostedAt` asks the ledger to list the rows of the layout's segments in stage
order, then the closing script's rows (`ledger_eq`). This file proves that field for
`hostedLayout`, at a shape that passes three header checks.

The segments of a stage that runs list the stage's rows in the layout (`FullShape.layoutRows`);
a skipped stage has no segment. So the field says that a skipped stage has no ledger row. The
ledger reads the same header as the stage table, and the proof checks this stage by stage. Three
checks of header admission tie the two:

* `valid`: the record entries are valid. The column opening runs exactly when the ledger grows
  (`Spec.Full.Epoch1.columnClosure_agrees`).
* `shaped`: the joint plan's levels are admitted. The ledger's front then has the plan's forest
  layers and auxiliary commitment (`Shape.frontMatches_arithmeticInput_of_planShaped`), which
  decide whether the Keccak chain shares the front's ticks and whether the auxiliary opening
  runs.
* `mPlaced`: the placement reserves an M table only when M is on, as
  `crates/binary-jolt-verifier/src/statement/integer.rs:52-60` (`with_integer_capacities`)
  requires. M's front and registration then run exactly when the ledger lists them. Header
  admission gives it (`mPlacedWithM_of_headerAdmitted`).

## Main results

* `mPlacedWithM_of_headerAdmitted`: header admission reserves an M table only when M is on.
* `FullShape.guardedRows_stageSegments`: a stage's guarded segments list its layout rows.
* `hostedLayout_ledger_eq`: the `ledger_eq` field of `HostedAt` for `hostedLayout`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Full (FullShape lift)
open Spec.Full.Epoch1 (Shape LedgerInputs LedgerInputParts FrontMatches)
open Schedule (Stage)

/-- **The placement reserves an M table only when M is on.** Rust places the integer records
only for a configuration with M.
`crates/binary-jolt-verifier/src/statement/integer.rs:52-60` (`with_integer_capacities`) -/
def MPlacedWithM (s : Shape) : Prop :=
  s.core.placement.integer.isSome = true → s.configuration.m = true

/-- **Header admission reserves an M table only when M is on**, for every mirror. An admitted
placement reserves an M table only for a positive M capacity
(`Full.Epoch1.PlacementAdmitted.integer`). Then the header lists an M record, and the header
reader admits a record only when the configuration enables its family.
`crates/binary-jolt-arith/src/integer/placement.rs:328` (`RecordPlacement::capacities`),
`crates/binary-jolt-verifier/src/proof/execution_header.rs:111-117` (`read_checked`) -/
theorem mPlacedWithM_of_headerAdmitted {mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors}
    {s : Shape} (admitted : s.HeaderAdmitted mirrors) : MPlacedWithM s := by
  intro core
  have integer : s.placement.integer.isSome := by
    simpa only [Shape.core, Spec.Full.Epoch1.basePlacement, Option.isSome_map] using core
  obtain ⟨inWord, padded, chosen⟩ := admitted.placementValid.integer
  rw [chosen, _root_.BinaryJoltQed.Full.Epoch1.integerReservation] at integer
  have sum : ((List.finRange 13).map fun opcode =>
      s.records.capacityOf (.m opcode)).sum ≠ 0 := by
    intro zero
    simp only [zero, ↓reduceIte, Option.isSome_none, Bool.false_eq_true] at integer
  obtain ⟨opcode, -, pos⟩ : ∃ opcode ∈ List.finRange 13,
      s.records.capacityOf (.m opcode) ≠ 0 := by
    by_contra none
    exact sum (List.sum_eq_zero fun x mem => by
      obtain ⟨opcode, inRange, rfl⟩ := List.mem_map.1 mem
      exact Classical.byContradiction fun pos => none ⟨opcode, inRange, pos⟩)
  obtain ⟨entry, mem, type⟩ := exists_mem_of_capacityOf pos
  have on := List.all_eq_true.1 admitted.records.2 entry mem
  rw [type] at on
  exact on

/-- A guarded list of segments lists `rows` when it lists them while the guard holds, and `rows`
is empty when it does not. -/
private theorem guarded_rows {α : Type*} (b : Bool) (l : List (List Ledger.Full.Event × α))
    (rows : List Ledger.Full.Event) (on : b = true → l.flatMap Prod.fst = rows)
    (off : b = false → rows = []) : (if b then l else []).flatMap Prod.fst = rows := by
  cases b
  · exact (off rfl).symm
  · exact on rfl

/-- One segment lists its rows. -/
private theorem single_rows {α : Type*} (rows : List Ledger.Full.Event) (a : α) :
    [(rows, a)].flatMap Prod.fst = rows := by
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]

section Stages

open Reduce.Cycles (TableView)

variable {s : Shape} {inputs : LedgerInputs} {admitted : Verifier.Admitted} {O : OracleBundle}
  (view : TableView admitted O) (w : StageWires s)

/-- Without M, the ledger has no M table, when the placement reserves one only with M. -/
private theorem mTable_absent (mPlaced : MPlacedWithM s) (off : s.configuration.m = false) :
    s.mTable = .absent := by
  have none : s.core.placement.integer = none := by
    cases h : s.core.placement.integer
    · rfl
    · exact absurd (off.symm.trans (mPlaced (by rw [h]; rfl))) Bool.false_ne_true
  unfold Shape.mTable
  rw [none]
  simp only [off, Bool.false_eq_true, ↓reduceIte]

/-- Without a reserved M table the base has no M bridge. -/
private theorem reserved_none (h : s.mPlan = none) : s.ledgerBase.reserved = none := by
  have same := Spec.Full.Epoch1.ledgerBase_reserved_isSome s
  rw [h] at same
  exact Option.not_isSome_iff_eq_none.1 (by rw [same]; exact Bool.false_ne_true)

private theorem mPlan_none_of_integer (h : s.core.placement.integer.isSome = false) :
    s.mPlan = none := by
  simp only [Shape.mPlan, h, Bool.false_eq_true, ↓reduceIte]

private theorem mPlan_none_of_m (mPlaced : MPlacedWithM s) (off : s.configuration.m = false) :
    s.mPlan = none :=
  mPlan_none_of_integer (Bool.eq_false_iff.2 fun h => Bool.false_ne_true (off ▸ mPlaced h))

private theorem products_nil
    (off : (Schedule.familyOccupied s .gfMultiply ||
      Schedule.familyOccupied s .carrylessMultiply) = false) :
    s.ledgerBase.products = [] :=
  List.isEmpty_iff.1 (by rw [Spec.Full.Epoch1.ledgerBase_products_isEmpty, off]; rfl)

private theorem crossings_nil (valid : s.records.valid = true)
    (off : (Schedule.familyOccupied s .straddleLoad ||
      Schedule.familyOccupied s .straddleStore) = false) :
    s.ledgerBase.crossings = [] :=
  List.isEmpty_iff.1 (by rw [Spec.Full.Epoch1.crossings_isEmpty s valid, off]; rfl)

private theorem ledgerShape_base : (s.ledgerShape inputs).base = s.ledgerBase := rfl

private theorem ledgerShape_xbigint :
    (s.ledgerShape inputs).xbigint = s.configuration.xbigint := rfl

private theorem ledgerShape_arithmetic :
    (s.ledgerShape inputs).arithmetic = s.arithmeticFront inputs := rfl

private theorem ledgerBase_m : s.ledgerBase.m = s.mTable := rfl

private theorem keccak_none (off : Schedule.familyOccupied s .keccak = false) :
    (s.ledgerShape inputs).keccak = none := by
  simp only [Shape.ledgerShape, off, Bool.false_eq_true, ↓reduceIte]

private theorem bigint_none (off : Schedule.familyOccupied s .bigint = false) :
    (s.ledgerShape inputs).bigint = none := by
  simp only [Shape.ledgerShape, off, Bool.false_eq_true, ↓reduceIte]

private theorem advice_none (off : s.advice.isSome = false) :
    (s.ledgerShape inputs).advice = none := by
  simp only [Shape.ledgerShape, Option.not_isSome_iff_eq_none.1 (by rw [off]; exact
    Bool.false_ne_true), Option.map_none]

/-- The rows of each stage in the layout, unfolded to the stage rows. -/
local macro "layout_rows" : tactic =>
  `(tactic| simp only [stageSegments, gapSegment, openingSegment, Option.toList_some,
    FullShape.layoutRows, FullShape.streamAtRead, FullShape.portBatchRows, FullShape.stageRows,
    reduceCtorEq, ↓reduceIte, or_self, or_false, or_true, single_rows, List.flatMap_nil])

/-- **A stage's guarded segments list its layout rows.** A stage that runs lists them in its
segments; a skipped stage has none, and the ledger lists no row for it. -/
theorem guardedRows_stageSegments (valid : s.records.valid = true)
    (front : FrontMatches s inputs) (mPlaced : MPlacedWithM s) (st : Stage)
    (ne : st ≠ .reduceCycles) :
    (if st.runs s.derivedFacts s then stageSegments (s.ledgerShape inputs) view w st
      else []).flatMap Prod.fst = FullShape.layoutRows (s.ledgerShape inputs) st := by
  have grows := Spec.Full.Epoch1.columnClosure_agrees s inputs valid
  have ticks := Spec.Full.Epoch1.sharedTicks_agrees s inputs front
  have aux := Spec.Full.Epoch1.auxiliary_agrees s inputs front
  refine guarded_rows _ _ _ (fun on => ?_) (fun off => ?_)
  all_goals cases st
  all_goals first
    | exact absurd rfl ne
    | (simp only [Stage.runs, Stage.condition, Schedule.Condition.holds, Bool.true_eq_false] at off
       done)
    | layout_rows
  · rw [FullShape.slotRegistrationSegments, List.append_assoc, List.take_left' (List.length_map _)]
    simp only [List.flatMap_map, FullShape.mRegistrationRows, lift, List.map_flatMap]
  · rw [FullShape.slotRegistrationSegments, List.append_assoc, List.drop_left' (List.length_map _),
      List.take_left' (List.length_map _)]
    simp only [List.flatMap_map, FullShape.productRegistrationRows, lift, List.map_flatMap]
  · rw [FullShape.slotRegistrationSegments, List.drop_left' (by simp)]
    simp only [List.flatMap_map, FullShape.crossingValuesRows, lift, List.map_flatMap]
  · rw [← memoryStreamRows_eq_streamSegments]
    simp only [FullShape.memoryStreamRows, FullShape.memoryValueRows, List.append_assoc]
  · have g : (s.ledgerShape inputs).grows = true := grows.trans on
    simp only [FullShape.columnRows, FullShape.columnOpeningRows, g, ↓reduceIte]
  · have g : (s.ledgerShape inputs).grows = false := by
      rw [grows]
      simpa [Stage.runs, Stage.condition, Schedule.Condition.holds] using on
    simp only [FullShape.sheetFoldRows, FullShape.sheetFoldOpeningRows, g, Bool.false_eq_true,
      ↓reduceIte]
  · simp only [FullShape.auxiliaryRows]
  · simp only [FullShape.adviceRows]
  · cases hx : s.configuration.xbigint
    · have hm : s.configuration.m = false := by
        simpa [Stage.runs, Stage.condition, Schedule.Condition.holds, Schedule.Addon.enabled, hx]
          using off
      simp only [ledgerShape_xbigint, hx, Bool.false_eq_true, ↓reduceIte,
        Ledger.Full.FullShape.frontEvents, ledgerShape_base, ledgerBase_m,
        mTable_absent mPlaced hm]
    · simp only [ledgerShape_xbigint, hx, ↓reduceIte]
  · cases hx : s.configuration.xbigint
    · simp only [ledgerShape_xbigint, hx, Bool.false_eq_true, ↓reduceIte]
    · have ha : s.derivedFacts.xbigintArithmetic = false := by
        simpa [Stage.runs, Stage.condition, Schedule.Condition.holds, Schedule.Addon.enabled, hx]
          using off
      simp only [ledgerShape_xbigint, hx, ↓reduceIte, Ledger.Full.FullShape.frontEvents,
        ledgerShape_arithmetic, Shape.arithmeticFront, ha, Bool.false_eq_true, Option.map_none,
        Option.getD_none]
  · exact Spec.Full.Epoch1.registration_events_eq_nil_of_skip s inputs off
  · cases hk : Schedule.familyOccupied s .keccak
    · rw [keccak_none hk]
      rfl
    · have hs : s.derivedFacts.sharedTicks = true := by
        simpa [Stage.runs, Stage.condition, Schedule.Condition.holds, hk] using off
      rw [ticks, hs]
      cases (s.ledgerShape inputs).keccak <;> rfl
  · rw [keccak_none off]
    rfl
  · simp only [FullShape.mRegistrationRows, ledgerShape_base,
      reserved_none (mPlan_none_of_m mPlaced off), Option.toList_none, List.flatMap_nil,
      Ledger.Full.lift_nil]
  · simp only [FullShape.productRegistrationRows, ledgerShape_base, products_nil off,
      List.flatMap_nil, Ledger.Full.lift_nil]
  · simp only [FullShape.crossingValuesRows, ledgerShape_base, crossings_nil valid off,
      List.flatMap_nil, Ledger.Full.lift_nil]
  · simp only [ledgerShape_base, crossings_nil valid off, List.length_nil]
    rfl
  · rw [bigint_none off]
    rfl
  · simp only [ledgerShape_base, products_nil off, List.flatMap_nil]
  · simp only [FullShape.pointerCertificateRows, ledgerShape_base,
      reserved_none (mPlan_none_of_integer off), Option.toList_none, List.flatMap_nil,
      Ledger.Full.lift_nil]
  · rw [keccak_none off]
    rfl
  · simp only [FullShape.productPreparationRows, ledgerShape_base, products_nil off,
      List.flatMap_nil, Ledger.Full.lift_nil]
  · have g : (s.ledgerShape inputs).grows = false := grows.trans off
    simp only [FullShape.columnOpeningRows, g, Bool.false_eq_true, ↓reduceIte,
      Ledger.Full.lift_nil]
  · have g : (s.ledgerShape inputs).grows = true := by
      rw [grows]
      simpa [Stage.runs, Stage.condition, Schedule.Condition.holds] using off
    simp only [FullShape.sheetFoldOpeningRows, g, ↓reduceIte, Ledger.Full.lift_nil]
  · have a := aux.trans off
    rcases hf : (s.ledgerShape inputs).front with _ | f
    · rfl
    · simp only [hf, Option.map_some, Option.getD_some] at a ⊢
      simp only [Ledger.Epoch1.FrontShape.openingEvents, a, Bool.false_eq_true, ↓reduceIte,
        Ledger.Full.lift_nil]
  · rw [advice_none off]
    rfl

/-- **The ledger lists the host layout's rows in stage order**, and the closing script's rows,
which are none. This is the `ledger_eq` field of `FullProtocolParts.HostedAt` for
`hostedLayout`, at the ledger of the parts `parts s`. The premises are three checks of header
admission (module docstring).
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`),
`crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
theorem hostedLayout_ledger_eq (parts : Shape → LedgerInputParts) (red : ReductionInputs)
    (wires : ∀ s, StageWires s) (s : Shape) (valid : s.records.valid = true)
    (shaped : s.PlanShaped) (mPlaced : MPlacedWithM s) :
    (s.ledgerShape (s.ledgerInputs (parts s))).schedule =
      (Stage.body.flatMap (reductionRowSegments ((hostedLayout parts red wires).view s)
        ((hostedLayout parts red wires).shape s) (s.ledgerShape (s.ledgerInputs (parts s)))
        ((hostedLayout parts red wires).segs s))).flatMap Prod.fst ++
      (hostedLayout parts red wires).tail s := by
  have front := s.frontMatches_arithmeticInput_of_planShaped (parts s) shaped
  rw [show (hostedLayout parts red wires).tail s = [] from rfl, List.append_nil,
    List.flatMap_assoc, ← FullShape.body_flatMap_layoutRows]
  refine List.flatMap_congr fun st _ => ?_
  by_cases reduce : st = .reduceCycles
  · subst reduce
    simp only [reductionRowSegments, ↓reduceIte, single_rows, FullShape.layoutRows,
      FullShape.streamAtRead, FullShape.portBatchRows, FullShape.stageRows, reduceCtorEq,
      or_self]
  · rw [reductionRowSegments, ite_eq_right reduce, List.flatMap_map]
    exact (guardedRows_stageSegments (red.view s) (wires s) valid front mPlaced st reduce).symm

/-- **The `ledger_eq` field of `HostedAt` for parts whose ledger parts are `parts s`.** -/
theorem FullProtocolParts.hostedLayout_ledger_eq (P : FullProtocolParts)
    (parts : Shape → LedgerInputParts) (red : ReductionInputs) (wires : ∀ s, StageWires s)
    (s : Shape) (same : P.ledgerParts s = parts s) (valid : s.records.valid = true)
    (shaped : s.PlanShaped) (mPlaced : MPlacedWithM s) :
    (P.ledger s).schedule =
      (Stage.body.flatMap (reductionRowSegments ((hostedLayout parts red wires).view s)
        ((hostedLayout parts red wires).shape s) (P.ledger s)
        ((hostedLayout parts red wires).segs s))).flatMap Prod.fst ++
      (hostedLayout parts red wires).tail s := by
  rw [FullProtocolParts.ledger, same]
  exact Full.hostedLayout_ledger_eq parts red wires s valid shaped mPlaced

end Stages

end BinaryJoltQed.Piop.Composition.Full
